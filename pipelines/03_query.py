import os
os.environ["HF_HUB_OFFLINE"] = "1"

import sys
import time
import sqlite3
import subprocess
from pathlib import Path
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
import open_clip

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "dnd_intel.db"
PAGE_CACHE_DIR = BASE_DIR / "data" / "page_views"
PAGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def term_link(path_str, label=None):
    uri = Path(path_str).resolve().as_uri()
    text = label or path_str
    return f"\033]8;;{uri}\033\\{text}\033]8;;\033\\"

def write_page_dump(book_id, short_book, p_num, chap, sec, narr, tabs, page_imgs):
    out_file = PAGE_CACHE_DIR / f"book{book_id}_p{p_num:03d}.txt"
    lines = [
        "========================================================================",
        f"{short_book} — Page {p_num} | {chap} -> {sec}",
        "========================================================================",
        ""
    ]
    if page_imgs:
        lines.append("CONNECTED PAGE IMAGES:")
        for img_p, i_type in page_imgs:
            lines.append(f"  [{i_type}] {img_p}")
        lines.append("")
    if tabs:
        lines.append("TABLES:")
        lines.append("------------------------------------------------------------------------")
        lines.append(tabs)
        lines.append("")
    lines.append("NARRATIVE TEXT:")
    lines.append("------------------------------------------------------------------------")
    lines.append(narr or "(Full-Page Illustration Splash Page)")
    out_file.write_text("\n".join(lines), encoding="utf-8")
    return out_file

def query_dnd(q, top_k=5, open_media=False):
    t0 = time.perf_counter()
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # 1. Text Vector + FTS5 Hybrid Search
    t_model = SentenceTransformer("BAAI/bge-small-en-v1.5", device=DEVICE, local_files_only=True)
    if DEVICE == "cuda":
        t_model.half()
    q_vec = t_model.encode([q], normalize_embeddings=True, convert_to_numpy=True)[0].astype(np.float32)
    del t_model

    cur.execute("""
        SELECT s.section_id, s.book_id, b.title, s.page_num, s.chapter, s.section_title,
               s.narrative_text, s.tables_text, s.embedding
        FROM sections s
        JOIN books b ON s.book_id = b.book_id
        WHERE s.embedding IS NOT NULL
    """)
    sec_rows = cur.fetchall()

    fts_hits = set()
    try:
        clean_q = " OR ".join(w for w in q.replace('"', '').split() if len(w) > 2)
        if clean_q:
            cur.execute("SELECT rowid FROM sections_fts WHERE sections_fts MATCH ? LIMIT 30", (clean_q,))
            fts_hits = {r[0] for r in cur.fetchall()}
    except Exception:
        pass

    scored_secs = []
    for sec_id, book_id, b_title, p_num, chap, sec_title, narr, tabs, emb_blob in sec_rows:
        vec = np.frombuffer(emb_blob, dtype=np.float32)
        cos = float(np.dot(q_vec, vec))
        hybrid = cos + (0.06 if sec_id in fts_hits else 0.0)
        short_book = "2024 PHB" if "Players Handbook" in b_title else "2024 DMG"
        scored_secs.append((hybrid, cos, book_id, short_book, p_num, chap, sec_title, narr, tabs))

    scored_secs.sort(key=lambda x: x[0], reverse=True)

    # 2. OpenCLIP Text-to-Image Artwork Search
    clip_model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k", device=DEVICE)
    clip_model.eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    with torch.no_grad(), torch.autocast(device_type=DEVICE, enabled=(DEVICE == "cuda")):
        t_tok = tokenizer([q]).to(DEVICE)
        t_feat = clip_model.encode_text(t_tok)
        t_feat = t_feat / t_feat.norm(dim=-1, keepdim=True)
    clip_q_vec = t_feat.cpu().numpy().astype(np.float32)[0]
    del clip_model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    cur.execute("""
        SELECT i.image_id, i.book_id, b.title, i.page_num, i.chapter, i.section_title,
               i.image_type, i.file_path, i.clip_embedding
        FROM images i
        JOIN books b ON i.book_id = b.book_id
        WHERE i.clip_embedding IS NOT NULL
    """)
    img_rows = cur.fetchall()
    scored_imgs = []
    imgs_by_page = {}
    for img_id, book_id, b_title, p_num, chap, sec_title, i_type, fpath, emb_blob in img_rows:
        imgs_by_page.setdefault((book_id, p_num), []).append((fpath, i_type))
        vec = np.frombuffer(emb_blob, dtype=np.float32)
        cos = float(np.dot(clip_q_vec, vec))
        short_book = "2024 PHB" if "Players Handbook" in b_title else "2024 DMG"
        scored_imgs.append((cos, short_book, p_num, chap, sec_title, i_type, fpath))

    scored_imgs.sort(key=lambda x: x[0], reverse=True)
    conn.close()

    elapsed = time.perf_counter() - t0
    print("========================================================================")
    print(f"QUERY: \"{q}\" | Search Time: {elapsed:.2f}s (Ctrl+Click any link to open)")
    print("========================================================================")
    print("\n--- TOP RULES & LORE SECTIONS ---")

    images_to_open = []
    for idx, (hybrid, cos, book_id, book, p_num, chap, sec, narr, tabs) in enumerate(scored_secs[:top_k]):
        page_imgs = imgs_by_page.get((book_id, p_num), [])
        dump_path = write_page_dump(book_id, book, p_num, chap, sec, narr, tabs, page_imgs)
        clickable_ref = term_link(str(dump_path), f"[Open Full Page {p_num}]")
        snip = (narr or "(Illustration Splash Page)").replace("\n", " ").strip()[:190]

        print(f"[{hybrid:.3f} | cos={cos:.3f}] {book} p.{p_num} | {chap} -> {sec}  {clickable_ref}")
        print(f"    {snip}...")
        if page_imgs:
            for img_p, i_type in page_imgs:
                print(f"    -> Connected Page Art ({i_type}): {term_link(img_p, Path(img_p).name)}")
                if idx == 0:
                    images_to_open.append(img_p)

    print("\n--- TOP MATCHING ARTWORK (OPENCLIP) ---")
    for idx, (cos, book, p_num, chap, sec, i_type, fpath) in enumerate(scored_imgs[:3]):
        print(f"[clip={cos:.3f}] {book} p.{p_num} ({i_type}) | {chap} -> {sec}")
        print(f"    Image: {term_link(fpath)}")
        if idx == 0 and fpath not in images_to_open:
            images_to_open.append(fpath)

    if open_media and images_to_open:
        print(f"\nOpening {len(images_to_open)} image(s) in local viewer...")
        for img_p in images_to_open:
            subprocess.Popen(["xdg-open", img_p], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

if __name__ == "__main__":
    args = sys.argv[1:]
    open_flag = False
    if "--open" in args:
        open_flag = True
        args.remove("--open")
    elif "-o" in args:
        open_flag = True
        args.remove("-o")
    q = " ".join(args) if args else "orc paladin shield protection"
    query_dnd(q, open_media=open_flag)
