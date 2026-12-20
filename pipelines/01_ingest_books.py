import os
import re
import time
import hashlib
import sqlite3
from pathlib import Path
from datetime import datetime
import pymupdf

BASE_DIR = Path(__file__).resolve().parent.parent
DND_DIR = Path(os.getenv("DND_PDF_DIR", str(BASE_DIR / "pdfs")))
DB_PATH = BASE_DIR / "data" / "dnd_intel.db"
IMG_DIR = BASE_DIR / "extracted_images"
RECEIPT_LOG = BASE_DIR / "RUN_RECEIPTS.log"

def init_db(conn):
    conn.executescript("""
    PRAGMA journal_mode=WAL;
    PRAGMA synchronous=NORMAL;

    CREATE TABLE IF NOT EXISTS books (
        book_id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        file_path TEXT UNIQUE NOT NULL,
        file_sha256 TEXT NOT NULL,
        total_pages INTEGER NOT NULL,
        last_ingested TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS sections (
        section_id INTEGER PRIMARY KEY AUTOINCREMENT,
        book_id INTEGER NOT NULL,
        page_num INTEGER NOT NULL,
        chapter TEXT,
        section_title TEXT,
        is_splash_page INTEGER DEFAULT 0,
        narrative_text TEXT,
        tables_text TEXT,
        content_sha256 TEXT NOT NULL,
        char_count INTEGER NOT NULL,
        needs_embed INTEGER DEFAULT 1,
        embedding BLOB,
        UNIQUE(book_id, page_num)
    );

    CREATE VIRTUAL TABLE IF NOT EXISTS sections_fts USING fts5(
        chapter,
        section_title,
        narrative_text,
        tables_text,
        content='sections',
        content_rowid='section_id'
    );

    CREATE TRIGGER IF NOT EXISTS sections_ai AFTER INSERT ON sections BEGIN
        INSERT INTO sections_fts(rowid, chapter, section_title, narrative_text, tables_text)
        VALUES (new.section_id, new.chapter, new.section_title, new.narrative_text, new.tables_text);
    END;

    CREATE TRIGGER IF NOT EXISTS sections_ad AFTER DELETE ON sections BEGIN
        INSERT INTO sections_fts(sections_fts, rowid, chapter, section_title, narrative_text, tables_text)
        VALUES ('delete', old.section_id, old.chapter, old.section_title, old.narrative_text, old.tables_text);
    END;

    CREATE TRIGGER IF NOT EXISTS sections_au AFTER UPDATE ON sections BEGIN
        INSERT INTO sections_fts(sections_fts, rowid, chapter, section_title, narrative_text, tables_text)
        VALUES ('delete', old.section_id, old.chapter, old.section_title, old.narrative_text, old.tables_text);
        INSERT INTO sections_fts(rowid, chapter, section_title, narrative_text, tables_text)
        VALUES (new.section_id, new.chapter, new.section_title, new.narrative_text, new.tables_text);
    END;

    CREATE TABLE IF NOT EXISTS images (
        image_id INTEGER PRIMARY KEY AUTOINCREMENT,
        book_id INTEGER NOT NULL,
        page_num INTEGER NOT NULL,
        chapter TEXT,
        section_title TEXT,
        image_type TEXT NOT NULL, -- 'splash' or 'inline'
        file_path TEXT UNIQUE NOT NULL,
        width INTEGER,
        height INTEGER,
        image_sha256 TEXT NOT NULL,
        needs_embed INTEGER DEFAULT 1,
        clip_embedding BLOB
    );
    """)
    conn.commit()

def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def clean_text(text):
    # Repair hyphenated line wraps across lines
    text = re.sub(r'([a-zA-Z]+)-\s*\n\s*([a-zA-Z]+)', r'\1\2', text)
    # Collapse single newlines inside paragraphs while preserving double newlines
    text = re.sub(r'(?<!\n)\n(?!\n)', ' ', text)
    text = re.sub(r'[ \t]{2,}', ' ', text)
    return text.strip()

def build_toc_map(doc):
    toc = doc.get_toc()
    page_meta = {}
    curr_chap = "Front Matter"
    curr_sec = "Introduction"
    toc_by_page = {}
    for lvl, title, p in toc:
        toc_by_page.setdefault(p, []).append((lvl, title.strip()))

    for p in range(1, len(doc) + 1):
        if p in toc_by_page:
            for lvl, title in toc_by_page[p]:
                if lvl == 1:
                    curr_chap = title
                    curr_sec = title
                elif lvl >= 2:
                    curr_sec = title
        page_meta[p] = (curr_chap, curr_sec)
    return page_meta

def rect_overlaps(r1, r2, margin=4.0):
    return not (
        r1[2] < r2[0] + margin or
        r1[0] > r2[2] - margin or
        r1[3] < r2[1] + margin or
        r1[1] > r2[3] - margin
    )

def extract_page_content(page):
    # 1. Detect and extract tables cleanly
    table_rects = []
    tables_md = []
    try:
        tabs = page.find_tables()
        for t in tabs.tables:
            table_rects.append(t.bbox)
            rows = t.extract()
            if rows:
                cleaned_rows = []
                for r in rows:
                    cells = [re.sub(r'\s+', ' ', (c or "")).strip() for c in r]
                    if any(cells):
                        cleaned_rows.append(" | ".join(cells))
                if cleaned_rows:
                    tables_md.append("\n".join(cleaned_rows))
    except Exception:
        pass

    # 2. Extract non-table text blocks in proper reading order
    left_col = []
    right_col = []
    banners = []
    mid_x = page.rect.width * 0.48

    for b in page.get_text("blocks"):
        x0, y0, x1, y1, text, block_no, block_type = b
        if block_type != 0:
            continue
        # Filter running page footers
        if y0 > 755:
            continue
        raw = text.strip()
        if not raw:
            continue
        # Skip text that belongs inside an extracted table
        if any(rect_overlaps((x0, y0, x1, y1), tr) for tr in table_rects):
            continue

        width = x1 - x0
        if width > page.rect.width * 0.62:
            banners.append((y0, raw))
        elif x0 < mid_x:
            left_col.append((y0, raw))
        else:
            right_col.append((y0, raw))

    banners.sort(key=lambda item: item[0])
    left_col.sort(key=lambda item: item[0])
    right_col.sort(key=lambda item: item[0])

    ordered_blocks = [t for _, t in banners] + [t for _, t in left_col] + [t for _, t in right_col]
    narrative = clean_text("\n\n".join(ordered_blocks))
    tables_str = "\n\n---\n\n".join(tables_md)
    return narrative, tables_str

def process_pdf(conn, pdf_path):
    t_start = time.perf_counter()
    book_title = pdf_path.stem
    f_hash = file_sha256(pdf_path)
    doc = pymupdf.open(pdf_path)
    total_pages = len(doc)

    cur = conn.cursor()
    cur.execute("SELECT book_id, file_sha256 FROM books WHERE file_path = ?", (str(pdf_path),))
    existing_book = cur.fetchone()

    now_iso = datetime.now().isoformat(timespec="seconds")
    if existing_book:
        book_id, old_f_hash = existing_book
        cur.execute(
            "UPDATE books SET title=?, file_sha256=?, total_pages=?, last_ingested=? WHERE book_id=?",
            (book_title, f_hash, total_pages, now_iso, book_id)
        )
    else:
        cur.execute(
            "INSERT INTO books (title, file_path, file_sha256, total_pages, last_ingested) VALUES (?, ?, ?, ?, ?)",
            (book_title, str(pdf_path), f_hash, total_pages, now_iso)
        )
        book_id = cur.lastrowid

    toc_map = build_toc_map(doc)
    book_img_dir = IMG_DIR / f"book_{book_id}"
    book_img_dir.mkdir(parents=True, exist_ok=True)

    stats = {"added": 0, "modified": 0, "unchanged": 0, "char_delta": 0, "images_new": 0, "splash_pages": 0}

    for idx in range(total_pages):
        page_num = idx + 1
        page = doc[idx]
        chapter, sec_title = toc_map.get(page_num, ("Unknown", "Unknown"))
        narrative, tables_str = extract_page_content(page)
        is_splash = 1 if (not narrative and not tables_str) else 0

        combined_payload = f"{chapter}\n{sec_title}\n{narrative}\n{tables_str}"
        c_hash = hashlib.sha256(combined_payload.encode("utf-8")).hexdigest()
        char_len = len(narrative) + len(tables_str)

        cur.execute(
            "SELECT section_id, content_sha256, char_count FROM sections WHERE book_id=? AND page_num=?",
            (book_id, page_num)
        )
        prev = cur.fetchone()

        if not prev:
            cur.execute("""
                INSERT INTO sections (book_id, page_num, chapter, section_title, is_splash_page,
                                      narrative_text, tables_text, content_sha256, char_count, needs_embed)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
            """, (book_id, page_num, chapter, sec_title, is_splash, narrative, tables_str, c_hash, char_len))
            stats["added"] += 1
            stats["char_delta"] += char_len
        else:
            sec_id, old_hash, old_chars = prev
            if old_hash != c_hash:
                cur.execute("""
                    UPDATE sections
                    SET chapter=?, section_title=?, is_splash_page=?, narrative_text=?,
                        tables_text=?, content_sha256=?, char_count=?, needs_embed=1
                    WHERE section_id=?
                """, (chapter, sec_title, is_splash, narrative, tables_str, c_hash, char_len, sec_id))
                stats["modified"] += 1
                stats["char_delta"] += (char_len - old_chars)
            else:
                stats["unchanged"] += 1

        # Image extraction (splash pages + inline non-background images)
        if is_splash:
            stats["splash_pages"] += 1
            img_file = book_img_dir / f"p{page_num:03d}_splash.png"
            if not img_file.exists():
                pix = page.get_pixmap(dpi=150)
                pix.save(str(img_file))
                img_bytes = img_file.read_bytes()
                i_hash = hashlib.sha256(img_bytes).hexdigest()
                cur.execute("""
                    INSERT OR IGNORE INTO images
                    (book_id, page_num, chapter, section_title, image_type, file_path, width, height, image_sha256, needs_embed)
                    VALUES (?, ?, ?, ?, 'splash', ?, ?, ?, ?, 1)
                """, (book_id, page_num, chapter, sec_title, str(img_file), pix.width, pix.height, i_hash))
                stats["images_new"] += 1
        else:
            seen_xrefs = set()
            for img in page.get_images(full=True):
                xref = img[0]
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)
                rects = page.get_image_rects(xref)
                # Skip full-page parchment background texture (612x792)
                if any(r.width >= 605 and r.height >= 785 for r in rects):
                    continue
                try:
                    base_img = doc.extract_image(xref)
                    ext = base_img["ext"]
                    img_bytes = base_img["image"]
                    w, h = base_img["width"], base_img["height"]
                    if w < 60 or h < 60:
                        continue
                    img_file = book_img_dir / f"p{page_num:03d}_xref{xref}.{ext}"
                    if not img_file.exists():
                        img_file.write_bytes(img_bytes)
                        i_hash = hashlib.sha256(img_bytes).hexdigest()
                        cur.execute("""
                            INSERT OR IGNORE INTO images
                            (book_id, page_num, chapter, section_title, image_type, file_path, width, height, image_sha256, needs_embed)
                            VALUES (?, ?, ?, ?, 'inline', ?, ?, ?, ?, 1)
                        """, (book_id, page_num, chapter, sec_title, str(img_file), w, h, i_hash))
                        stats["images_new"] += 1
                except Exception:
                    pass

    conn.commit()
    elapsed = time.perf_counter() - t_start
    receipt = (
        f"[{now_iso}] STAGE 1 | Book: {book_title} ({total_pages}p) | "
        f"Time: {elapsed:.2f}s ({total_pages/elapsed:.1f} pages/s) | "
        f"Added: {stats['added']} | Modified: {stats['modified']} | Unchanged: {stats['unchanged']} | "
        f"CharDelta: {stats['char_delta']:+d} | SplashPages: {stats['splash_pages']} | NewImages: {stats['images_new']}"
    )
    print(receipt)
    with open(RECEIPT_LOG, "a") as rf:
        rf.write(receipt + "\n")

def main():
    t_total = time.perf_counter()
    conn = sqlite3.connect(DB_PATH)
    init_db(conn)
    pdfs = sorted(DND_DIR.rglob("*.pdf"))
    print(f"Found {len(pdfs)} PDF(s) in {DND_DIR}...\n")
    for pdf in pdfs:
        process_pdf(conn, pdf)
    conn.close()
    print(f"\nTotal Stage 1 Wall-Clock Time: {time.perf_counter() - t_total:.2f}s")

if __name__ == "__main__":
    main()
