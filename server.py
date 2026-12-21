import os
os.environ["HF_HUB_OFFLINE"] = "1"

import html
import time
import sqlite3
import urllib.parse
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
import open_clip

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data" / "dnd_intel.db"
IMG_DIR = BASE_DIR / "extracted_images"
STATIC_DIR = BASE_DIR / "static"
PORT = 8105
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Summoning RTX 4060 arcane models into memory...")
t0 = time.perf_counter()
TEXT_MODEL = SentenceTransformer("BAAI/bge-small-en-v1.5", device=DEVICE, local_files_only=True)
if DEVICE == "cuda":
    TEXT_MODEL.half()

CLIP_MODEL, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k", device=DEVICE)
CLIP_MODEL.eval()
CLIP_TOKENIZER = open_clip.get_tokenizer("ViT-B-32")
print(f"Grimoire models warm on {DEVICE} in {time.perf_counter() - t0:.2f}s. Listening on http://0.0.0:{PORT}")

def short_book_name(title):
    t = title or ""
    if "Players Handbook" in t:
        return "2024 PHB"
    if "Dungeon Masters Guide" in t:
        return "2024 DMG"
    if "Tasha" in t:
        return "Tasha's Cauldron"
    if "Xanathar" in t:
        return "Xanathar's Guide"
    if "Monster" in t:
        return "Monster Manual"
    return t[:22]

def get_db():
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn

def render_tables_html(tables_text):
    if not tables_text:
        return ""
    blocks = tables_text.split("\n---\n")
    rendered = []
    for blk in blocks:
        lines = [ln.strip() for ln in blk.strip().splitlines() if ln.strip()]
        if not lines:
            continue
        rows_html = []
        for idx, ln in enumerate(lines):
            cells = [c.strip() for c in ln.split("|")]
            tag = "th" if idx == 0 else "td"
            row_cells = "".join(f"<{tag}>{html.escape(c)}</{tag}>" for c in cells)
            rows_html.append(f"<tr>{row_cells}</tr>")
        rendered.append(f'<div class="table-wrap"><table class="dnd-table">{"".join(rows_html)}</table></div>')
    return "".join(rendered)

import re
def render_narrative_html(narr_text, book_id=1):
    if not narr_text:
        return '<p class="muted"><em>(Full-Page Illuminated Splash Illustration)</em></p>'

    raw_paras = [p.strip() for p in narr_text.split("\n\n") if p.strip()]
    merged_paras = []
    for p in raw_paras:
        alnum = sum(c.isalnum() for c in p)
        if len(p) <= 14 and (alnum == 0 or (len(p) - alnum) >= alnum):
            continue
        # Drop pure Roman/OCR bar noise lines like "I I I" or "lll"
        if re.match(r'^[Il1|\s\-\.]+$', p) and len(p) <= 10:
            continue

        # Fix decorative chapter drop-cap glyphs
        p = re.sub(r'^[^A-Za-z0-9]{1,3}\s*(CHAPTER\s+\d+\s+[A-Z0-9\s\x27\-]+?)\s+HE\s+', r'\1\n\nTHE ', p)
        p = re.sub(r'^[^A-Za-z0-9]{1,3}\s*(CHAPTER\s+\d+\s+[A-Z0-9\s\x27\-]+?)\s+(?=[A-Z]{2,})', r'\1\n\n', p)
        p = re.sub(r'^T?\s*HIS\s+CHAPT\s*ER\b', 'THIS CHAPTER', p)
        p = p.replace("Crimin?.l", "Criminal").replace("M-rr.h:mt.", "Merchant").replace("Wnyfarer", "Wayfarer").replace("Enterta.,ner", "Entertainer").replace("Nub(c", "Noble")
        p = re.sub(r'^HARACTER\b', 'A CHARACTER', p)
        p = re.sub(r'^HEN\s+YOU\s+MAKE\b', 'WHEN YOU MAKE', p)
        p = re.sub(r'^HE\s+(?=[A-Z]{2,})', 'THE ', p)

        # Book-specific cleanup: Book 1 (Digital PHB) vs Book 2 (OCR DMG)
        # Global OCR smudge scrubber for decorative art overlaps (applies to both PHB & DMG)
        p = re.sub(r'[~`^\\|]{1,}', '', p)
        p = re.sub(r"""[:;.,\-'"•*]{3,}""", " ", p)
        p = re.sub(r'\s+[•\-\*;:,/\\]+\s+', ' ', p)
        p = re.sub(r'^[^A-Za-z0-9]{1,5}\s*(?=[A-Z])', '', p)
        p = p.replace("CHAPTER 3 ACTER CLASSES", "CHAPTER 3: CHARACTER CLASSES")
        p = p.replace("Sou/knife", "Soulknife").replace("me lee", "melee")
        p = p.replace("OF J DUNGEONS", "OF DUNGEONS").replace("toget her", "together").replace("Mira bella", "Mirabella").replace("game . ; in", "game in")
        p = re.sub(r'\bSTE[pP]-[bB][yY]-STE[pP]\b', 'STEP-BY-STEP', p)

        if book_id == 1:
            p = re.sub(r'\bI\s+F\b', 'IF', p)
            p = re.sub(r'\bCHAR\s+ACTER\b', 'CHARACTER', p)
            p = re.sub(r'\bSPECI\s+ES\b', 'SPECIES', p)
            p = re.sub(r'\bSELLIN\s+C\b', 'SELLING', p)
            p = re.sub(r'\bfa\s+ntastical\b', 'fantastical', p)
            p = re.sub(r'\bterri\s+ing\b', 'terrifying', p)
            p = re.sub(r'\bre-\s+alities\b', 'realities', p)
            p = p.replace("tooleither", "tool—either").replace("objectsretain", "objects retain")
        else:
            # Book 2 (2024 DMG OCR scan): strip stray punctuation/dot-leader smudges & fix OCR letter splits
            p = re.sub(r'[~`^\\|]{1,}', '', p)
            p = re.sub(r"""[:;.,\-'"]{3,}""", " ", p)
            pass
            pass
            p = re.sub(r'\b(featu|creatu|measu|treas|adventu)\s+(res?|re)\b', r'\1\2', p)
            p = re.sub(r'\b(trai|lear|war|tur|bur)\s+(ning|n|s|ed)\b', r'\1\2', p)
            p = p.replace("the OM", "the DM").replace("h,N\"\"", "have").replace("wearin~", "wearing").replace("otherw :O;,-", "otherwise").replace("spellcastu:", "spellcasting.")

        p = re.sub(r'\s{2,}', ' ', p).strip()

        for sub_p in p.split("\n\n"):
            sub_p = sub_p.strip()
            if not sub_p:
                continue
            is_new_block = bool(re.match(r'^(CHAPTER\s+\d+|Step\s+\d+:|LEVEL\s+\d+:|[+•]\s+|[A-Z][A-Z0-9\s\x27\-]{4,}$)', sub_p))
            if merged_paras and not is_new_block:
                prev = merged_paras[-1]
                prev_is_heading = bool(re.match(r'^(CHAPTER\s+\d+|[A-Z][A-Z0-9\s\x27\-]{4,}$)', prev))
                if not prev_is_heading and not re.search(r'[.!?:"\)]$', prev):
                    merged_paras[-1] = prev + " " + sub_p
                    continue
            merged_paras.append(sub_p)

    out = []
    dropcap_used = False
    for p in merged_paras:
        esc = html.escape(p)
        esc = re.sub(r'\s+(Step\s+\d+:\s*[^.]+?\.)\s+', r'</p><p><span class="t-h3">\1</span> ', esc)

        if re.match(r'^CHAPTER\s+\d+', p):
            out.append(f'<div class="blk-h1">{esc}</div>')
        elif re.match(r'^[A-Z][A-Z0-9\s\x27\-\?]{3,}$', p) and len(p) <= 60:
            out.append(f'<div class="blk-h2">{esc}</div>')
        elif (p.startswith("e ") or p.startswith("* ")) and (" e " in p or p.count("e ") >= 2):
            items = [it.strip() for it in re.split(r'(?:^\*\s+|^e\s+|\s+e\s+)', p) if it.strip()]
            for it in items:
                out.append(f'<div class="blk-bullet"><span class="b-gem">&#9670;</span> {html.escape(it)}</div>')
            continue
        elif p.startswith("+ ") or p.startswith("• "):
            clean_b = re.sub(r'^[+•]\s*', '', esc, count=1)
            out.append(f'<div class="blk-bullet"><span class="b-gem">&#9670;</span> {clean_b}</div>')
        else:
            esc = re.sub(r'(?<=[.:])\s+([A-Z][a-zA-Z\x27\-]+(?:\s+[A-Z][a-zA-Z\x27\-]+){0,3}\.)(\s+)(?=[A-Z])', r'</p><p><span class="t-term">\1</span>\2', esc)
            esc = re.sub(r'^([A-Z][A-Z0-9\s\x27\-\?]{3,}?)(?=\s+[A-Z][a-z])', r'<span class="t-h2">\1</span>', esc)
            esc = re.sub(r'^((?:Step|LEVEL)\s+\d+:\s*[^.:]+[:.])(\s*)', r'<span class="t-h3">\1</span>\2', esc)
            esc = re.sub(r'^([A-Z][A-Z0-9\s\x27\-]{3,}?)\s+(\d+(?:st|nd|rd|th)-level\s+[a-zA-Z\s]+feature)\s+', r'<span class="t-h2">\1</span> <span class="t-h3">\2</span> ', esc)
            esc = re.sub(r'^(\d+(?:st|nd|rd|th)-level\s+[a-zA-Z\s]+feature)(\s*)', r'<span class="t-h3">\1</span>\2', esc)
            esc = re.sub(r'^([A-Z][a-zA-Z\x27\-]+(?:\s+[A-Z][a-zA-Z\x27\-]+){0,3}\.)(\s+)', r'<span class="t-term">\1</span>\2', esc)
            esc = re.sub(r'(?<=[.!?])\s+([A-Z][a-z]+(?:\s+\([^)]+\))?:)\s+', r'</p><p><strong style="color:#f5c26b;">\1</strong> ', esc)
            esc = re.sub(r'^([A-Z][a-z]+(?:\s+\([^)]+\))?:)(\s+)', r'<strong style="color:#f5c26b;">\1</strong>\2', esc)

            cls = ""
            if not dropcap_used and len(p) > 85 and not re.match(r'^(Step|LEVEL)\s+\d+:', p) and not esc.startswith('<span'):
                cls = ' class="dropcap"'
                dropcap_used = True
            out.append(f'<p{cls}>{esc}</p>')
    return "\n".join(out)

def run_search(q, top_k=8):
    t_s = time.perf_counter()
    conn = get_db()
    cur = conn.cursor()

    q_vec = TEXT_MODEL.encode([q], normalize_embeddings=True, convert_to_numpy=True)[0].astype(np.float32)

    with torch.no_grad(), torch.autocast(device_type=DEVICE, enabled=(DEVICE == "cuda")):
        t_tok = CLIP_TOKENIZER([q]).to(DEVICE)
        t_feat = CLIP_MODEL.encode_text(t_tok)
        t_feat = t_feat / t_feat.norm(dim=-1, keepdim=True)
    clip_q = t_feat.cpu().numpy().astype(np.float32)[0]

    fts_hits = set()
    try:
        clean_q = " OR ".join(w for w in q.replace('"', '').split() if len(w) > 2)
        if clean_q:
            cur.execute("SELECT rowid FROM sections_fts WHERE sections_fts MATCH ? LIMIT 40", (clean_q,))
            fts_hits = {r[0] for r in cur.fetchall()}
    except Exception:
        pass

    cur.execute("""
        SELECT s.section_id, s.book_id, b.title, s.page_num, s.chapter, s.section_title,
               s.narrative_text, s.tables_text, s.embedding
        FROM sections s JOIN books b ON s.book_id = b.book_id
        WHERE s.embedding IS NOT NULL
    """)
    secs = []
    for r in cur.fetchall():
        vec = np.frombuffer(r["embedding"], dtype=np.float32)
        cos = float(np.dot(q_vec, vec))
        hybrid = cos + (0.06 if r["section_id"] in fts_hits else 0.0)
        short_book = short_book_name(r["title"])
        secs.append((hybrid, cos, r["book_id"], short_book, r["page_num"], r["chapter"], r["section_title"], r["narrative_text"], r["tables_text"]))
    secs.sort(key=lambda x: x[0], reverse=True)

    cur.execute("""
        SELECT i.image_id, i.book_id, b.title, i.page_num, i.chapter, i.section_title,
               i.image_type, i.file_path, i.clip_embedding
        FROM images i JOIN books b ON i.book_id = b.book_id
        WHERE i.clip_embedding IS NOT NULL
    """)
    imgs = []
    imgs_by_page = {}
    for r in cur.fetchall():
        rel_img = str(Path(r["file_path"]).relative_to(IMG_DIR))
        imgs_by_page.setdefault((r["book_id"], r["page_num"]), []).append((rel_img, r["image_type"]))
        vec = np.frombuffer(r["clip_embedding"], dtype=np.float32)
        cos = float(np.dot(clip_q, vec))
        short_book = short_book_name(r["title"])
        imgs.append((cos, r["book_id"], short_book, r["page_num"], r["chapter"], r["section_title"], r["image_type"], rel_img))
    imgs.sort(key=lambda x: x[0], reverse=True)

    conn.close()
    ms = (time.perf_counter() - t_s) * 1000.0
    return secs[:top_k], imgs[:6], imgs_by_page, ms

HTML_HEAD = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>The Arcane Compendium — 2024 D&amp;D Reference</title>
<style>
  :root {
    --bg-deep: #110d0a;
    --bg-vellum: #1b1512;
    --bg-vellum-alt: #231b17;
    --gold: #cfa349;
    --gold-dim: #7c5f28;
    --crimson: #8f241e;
    --crimson-bright: #b53129;
    --ink: #ede3d2;
    --ink-muted: #a69882;
    --arcane-blue: #6fb3e8;
  }
  * { box-sizing: border-box; }
  body {
    background: radial-gradient(circle at top, #1f1712 0%, var(--bg-deep) 75%);
    color: var(--ink);
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    margin: 0;
    padding: 24px 18px 60px;
    line-height: 1.62;
    min-height: 100vh;
  }
  .wrap { max-width: 1180px; margin: 0 auto; }
  h1, h2, h3, .serif {
    font-family: "Palatino Linotype", "Book Antiqua", Palatino, Georgia, serif;
    letter-spacing: 0.4px;
  }
  a { color: var(--gold); text-decoration: none; transition: color 0.15s ease; }
  a:hover { color: #f3ce7a; text-decoration: underline; }

  /* Grimoire Header Banner */
  .tome-header {
    background: linear-gradient(180deg, #241b16 0%, #17120f 100%);
    border: 1px solid var(--gold-dim);
    box-shadow: 0 0 0 3px #120e0b, 0 0 0 4px rgba(207,163,73,0.28), 0 12px 30px rgba(0,0,0,0.65);
    border-radius: 8px;
    padding: 18px 22px;
    margin-bottom: 24px;
    position: relative;
  }
  .tome-title-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    margin-bottom: 14px;
    border-bottom: 1px solid rgba(207,163,73,0.25);
    padding-bottom: 12px;
  }
  .tome-title {
    margin: 0;
    font-size: 26px;
    color: var(--gold);
    text-shadow: 0 2px 6px rgba(0,0,0,0.8);
  }
  .tome-title a { color: var(--gold); text-decoration: none; }
  .tome-sub {
    font-size: 13px;
    color: var(--ink-muted);
    font-style: italic;
    margin-left: 8px;
  }
  .tome-actions { display: flex; gap: 8px; flex-wrap: wrap; }

  /* Search Bar */
  .bar { display: flex; gap: 10px; flex-wrap: wrap; }
  input[type=text] {
    flex: 1;
    min-width: 260px;
    padding: 11px 15px;
    font-size: 16px;
    border-radius: 5px;
    border: 1px solid var(--gold-dim);
    background: #100c0a;
    color: var(--ink);
    box-shadow: inset 0 2px 6px rgba(0,0,0,0.7);
  }
  input[type=text]:focus {
    outline: none;
    border-color: var(--gold);
    box-shadow: inset 0 2px 6px rgba(0,0,0,0.7), 0 0 8px rgba(207,163,73,0.35);
  }
  button {
    padding: 11px 22px;
    font-size: 15px;
    font-family: "Palatino Linotype", Georgia, serif;
    text-transform: uppercase;
    letter-spacing: 1px;
    border-radius: 5px;
    border: 1px solid #d96b5f;
    background: linear-gradient(180deg, var(--crimson-bright) 0%, var(--crimson) 100%);
    color: #fff6ea;
    font-weight: 700;
    cursor: pointer;
    box-shadow: 0 3px 10px rgba(0,0,0,0.5);
  }
  button:hover { background: linear-gradient(180deg, #c93b32 0%, #9e261f 100%); }

  /* Parchment / Vellum Cards */
  .card {
    background: linear-gradient(180deg, var(--bg-vellum-alt) 0%, var(--bg-vellum) 100%);
    border: 1px solid rgba(207,163,73,0.32);
    border-left: 4px solid var(--crimson);
    border-radius: 6px;
    padding: 16px 20px;
    margin-bottom: 16px;
    box-shadow: 0 6px 18px rgba(0,0,0,0.45);
  }
  .section-heading {
    color: var(--gold);
    border-bottom: 1px solid rgba(207,163,73,0.3);
    padding-bottom: 6px;
    margin: 24px 0 14px;
    font-size: 20px;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .section-heading::before {
    content: "◆";
    color: var(--crimson-bright);
    font-size: 14px;
  }
  .meta { font-size: 13px; color: var(--ink-muted); margin-bottom: 8px; }
  .wax-badge {
    display: inline-block;
    background: var(--crimson);
    color: #fff3e0;
    border: 1px solid #d46a62;
    padding: 2px 9px;
    border-radius: 4px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.3px;
    margin-right: 8px;
  }
  .pill {
    display: inline-block;
    background: #261e19;
    color: #e8c77b;
    border: 1px solid var(--gold-dim);
    padding: 5px 11px;
    border-radius: 4px;
    font-size: 13px;
    margin: 4px 6px 4px 0;
    text-decoration: none;
  }
  .pill:hover {
    background: #332720;
    border-color: var(--gold);
    color: #fff;
    text-decoration: none;
  }
  .pill-pdf {
    background: #2b1615;
    border-color: #9e3b33;
    color: #f5b7b1;
  }
  .pill-pdf:hover { background: #3d1d1b; border-color: #d96b5f; }

  /* Framed Artwork Gallery */
  .gallery {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(185px, 1fr));
    gap: 14px;
    margin-bottom: 24px;
  }
  .img-card {
    background: #16110e;
    border: 1px solid var(--gold-dim);
    box-shadow: inset 0 0 0 2px #0e0b09, 0 6px 14px rgba(0,0,0,0.55);
    border-radius: 6px;
    padding: 9px;
    text-align: center;
  }
  .img-card img {
    width: 100%;
    height: 185px;
    object-fit: contain;
    background: #0a0807;
    border: 1px solid rgba(207,163,73,0.2);
    border-radius: 3px;
  }

  /* Illuminated Drop-Cap & Tables */
  .reader-prose p {
    font-family: "Palatino Linotype", "Book Antiqua", Palatino, Georgia, serif;
    font-size: 17px;
    margin: 0 0 14px;
    color: #f2eadc;
  }
  .reader-prose p.dropcap::first-letter {
    float: left;
    font-size: 54px;
    line-height: 44px;
    padding-top: 4px;
    padding-right: 4px;
    padding-left: 2px;
    color: var(--gold);
    font-weight: 700;
    text-shadow: 0 2px 6px rgba(0,0,0,0.85);
  }
  .table-wrap { overflow-x: auto; margin: 14px 0 18px; }
  .dnd-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 14px;
    background: #15100d;
    border: 1px solid var(--gold-dim);
  }
  .dnd-table th {
    background: #2d1a16;
    color: var(--gold);
    font-family: "Palatino Linotype", Georgia, serif;
    text-align: left;
    padding: 8px 12px;
    border-bottom: 2px solid var(--gold-dim);
  }
  .dnd-table td {
    padding: 7px 12px;
    border-bottom: 1px solid rgba(207,163,73,0.15);
  }
  .dnd-table tr:nth-child(even) td { background: rgba(255,255,255,0.02); }

  /* Font-Size Color Tiers */
  .blk-h1 {
    font-family: "Palatino Linotype", Georgia, serif;
    font-size: 24px;
    font-weight: 700;
    color: #f2c464;
    border-bottom: 1px solid rgba(242,196,100,0.35);
    padding-bottom: 6px;
    margin: 6px 0 16px;
    text-shadow: 0 2px 6px rgba(0,0,0,0.8);
  }
  .blk-h2 {
    font-family: "Palatino Linotype", Georgia, serif;
    font-size: 18px;
    font-weight: 700;
    color: #eb7a67;
    border-left: 3px solid #c94a38;
    padding-left: 10px;
    margin: 20px 0 10px;
    letter-spacing: 0.6px;
  }
  .t-h1 { color: #f2c464; font-weight: 700; }
  .t-h2 { color: #eb7a67; font-weight: 700; }
  .t-h3 { color: #f3b169; font-weight: 700; letter-spacing: 0.4px; }
  .t-term { color: #8ad0ee; font-weight: 700; font-style: italic; }
  .t-bold { color: #f7dfb0; font-weight: 700; }
  .t-ital { color: #cbbba2; font-style: italic; }
  .t-note { color: #a8b89a; font-size: 15px; }
  .blk-bullet {
    font-family: "Palatino Linotype", Georgia, serif;
    font-size: 16.5px;
    margin: 0 0 9px 14px;
    color: #ede3d2;
  }
  .b-gem { color: #cfa349; font-size: 12px; margin-right: 7px; }

  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; }
</style>
<link rel="stylesheet" href="/static/rpg-awesome/css/rpg-awesome.min.css">
</head>
<body><div class="wrap">
<div class="tome-header">
  <div class="tome-title-row">
    <div>
      <h1 class="tome-title"><a href="/" class="text-gradient"><i class="ra ra-crossed-swords"></i> The Arcane Compendium</a> <span class="tome-sub">2024 PHB &amp; DMG Offline Grimoire</span></h1>
    </div>
    <div class="tome-actions">
      <a class="pill pill-pdf" href="/pdf/1" target="_blank"><i class="ra ra-book"></i> 2024 Player's Handbook</a>
      <a class="pill pill-pdf" href="/pdf/2" target="_blank"><i class="ra ra-scroll-unfurled"></i> 2024 Dungeon Master's Guide</a>
    </div>
  </div>
  <form class="bar" method="GET" action="/">
    <input type="text" name="q" placeholder="Consult the tome... (e.g. paladin oath of devotion, knocking out, tiefling, grappling)" value="__Q_ESC__" autofocus>
    <button type="submit">Divinate</button>
  </form>
</div>
"""

class DndHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send_html(self, body, status=200):
        data = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def serve_file(self, file_path, ctype):
        if not file_path.exists() or not file_path.is_file():
            self.send_error(404)
            return
        size = file_path.stat().st_size
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            parts = rng.replace("bytes=", "").split("-")
            start = int(parts[0]) if parts[0] else 0
            end = int(parts[1]) if len(parts) > 1 and parts[1] else size - 1
            length = end - start + 1
            self.send_response(206)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            with open(file_path, "rb") as f:
                f.seek(start)
                self.wfile.write(f.read(length))
        else:
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(size))
            self.end_headers()
            with open(file_path, "rb") as f:
                while chunk := f.read(1024 * 256):
                    self.wfile.write(chunk)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path.startswith("/pdf/"):
            try:
                bid = int(path.split("/")[2])
                conn = get_db()
                row = conn.execute("SELECT file_path FROM books WHERE book_id=?", (bid,)).fetchone()
                conn.close()
                if row:
                    self.serve_file(Path(row["file_path"]), "application/pdf")
                    return
            except Exception:
                pass
            self.send_error(404)
            return

        if path.startswith("/static/"):
            t = (STATIC_DIR / urllib.parse.unquote(path[8:])).resolve()
            if str(t).startswith(str(STATIC_DIR.resolve())) and t.is_file():
                m = {".css":"text/css",".woff":"font/woff",".woff2":"font/woff2",".ttf":"font/ttf",".eot":"application/vnd.ms-fontobject",".svg":"image/svg+xml"}
                self.serve_file(t, m.get(t.suffix.lower(), "application/octet-stream"))
                return
            self.send_error(404)
            return

        if path.startswith("/img/"):
            rel = urllib.parse.unquote(path[len("/img/"):])
            target = (IMG_DIR / rel).resolve()
            if str(target).startswith(str(IMG_DIR.resolve())) and target.exists():
                ext = target.suffix.lower()
                ctype = "image/png" if ext == ".png" else "image/jpeg"
                self.serve_file(target, ctype)
                return
            self.send_error(404)
            return

        if path == "/page":
            bid = int(qs.get("book", ["1"])[0])
            pnum = int(qs.get("p", ["1"])[0])
            conn = get_db()
            sec = conn.execute("""
                SELECT s.*, b.title, b.total_pages FROM sections s
                JOIN books b ON s.book_id = b.book_id
                WHERE s.book_id=? AND s.page_num=?
            """, (bid, pnum)).fetchone()
            imgs = conn.execute("SELECT file_path, image_type FROM images WHERE book_id=? AND page_num=?", (bid, pnum)).fetchall()
            conn.close()
            if not sec:
                self.send_error(404)
                return
            short_book = short_book_name(sec["title"])
            prev_link = f'<a class="pill" href="/page?book={bid}&p={pnum-1}">&larr; Folio {pnum-1}</a>' if pnum > 1 else ""
            next_link = f'<a class="pill" href="/page?book={bid}&p={pnum+1}">Folio {pnum+1} &rarr;</a>' if pnum < sec["total_pages"] else ""
            pdf_link = f'<a class="pill pill-pdf" href="/pdf/{bid}#page={pnum}" target="_blank">Open Original PDF (p.{pnum}) &#8599;</a>'

            out = [HTML_HEAD.replace("__Q_ESC__", "")]
            out.append(
                f'<div class="card">'
                f'<div class="meta"><span class="wax-badge">{short_book} &bull; Page {pnum}</span> '
                f'{html.escape(sec["chapter"] or "")} &rarr; <strong>{html.escape(sec["section_title"] or "")}</strong></div>'
                f'<div style="margin-top:10px;">{prev_link}{next_link}{pdf_link}</div>'
                f'</div>'
            )

            if imgs:
                out.append('<h3 class="section-heading">Illuminations &amp; Artwork on This Page</h3><div class="gallery">')
                for im in imgs:
                    rel = str(Path(im["file_path"]).relative_to(IMG_DIR))
                    out.append(
                        f'<div class="img-card">'
                        f'<a href="/img/{urllib.parse.quote(rel)}" target="_blank">'
                        f'<img src="/img/{urllib.parse.quote(rel)}">'
                        f'<div class="meta" style="margin-top:6px;">{im["image_type"].title()} (Inspect Full Size)</div>'
                        f'</a></div>'
                    )
                out.append('</div>')

            if sec["tables_text"]:
                out.append('<h3 class="section-heading">Codified Tables &amp; Traits</h3>')
                out.append(render_tables_html(sec["tables_text"]))

            out.append('<h3 class="section-heading">Tome Text</h3>')
            body_prose = render_narrative_html(sec["narrative_text"], book_id=bid)
            out.append(f'<div class="card reader-prose">{body_prose}</div>')
            out.append("</div></body></html>")
            self.send_html("\n".join(out))
            return

        q = qs.get("q", [""])[0].strip()
        out = [HTML_HEAD.replace("__Q_ESC__", html.escape(q))]

        if not q:
            conn = get_db()
            chaps_phb = conn.execute("SELECT chapter, MIN(page_num) as p FROM sections WHERE book_id=1 GROUP BY chapter ORDER BY p").fetchall()
            chaps_dmg = conn.execute("SELECT chapter, MIN(page_num) as p FROM sections WHERE book_id=2 GROUP BY chapter ORDER BY p").fetchall()
            conn.close()

            out.append('<div class="card"><h3><i class="ra ra-heavy-shield"></i> Rook\'s Quick Reference</h3><p class="meta">Jump straight to rules &amp; lore for Rook &amp; Cassian:</p><div>')
            rook_queries = [
                ("ra-heavy-shield", "Paladin Class", "paladin features spellcasting"),
                ("ra-sun", "Oath of Devotion", "paladin oath of devotion"),
                ("ra-player-dodge", "Non-Lethal Knockouts", "knocking a creature unconscious"),
                ("ra-muscle-up", "Grappling & Shoving", "unarmed strike grapple shove"),
                ("ra-horns", "Tiefling Lore & Horns", "tiefling horns"),
                ("ra-sprout", "Orc & Half-Orc Traits", "orc relentless endurance"),
                ("ra-chicken-leg", "Cook's Utensils & Chef", "cooks utensils rations"),
                ("ra-knight-helmet", "Shields & Armor", "shield armor training"),
            ]
            for icon, label, rq in rook_queries:
                out.append(f'<a class="pill" href="/?q={urllib.parse.quote(rq)}"><i class="ra {icon} ra-fw"></i> {html.escape(label)}</a>')
            out.append('</div></div>')

            out.append('<div class="grid-2">')
            out.append('<div class="card"><h3><i class="ra ra-book"></i> 2024 Player\'s Handbook Chapters</h3><div>')
            for r in chaps_phb:
                out.append(f'<a class="pill" href="/page?book=1&p={r["p"]}">p.{r["p"]} &bull; {html.escape(r["chapter"])}</a>')
            out.append('</div></div>')

            out.append('<div class="card"><h3><i class="ra ra-scroll-unfurled"></i> 2024 Dungeon Master\'s Guide Chapters</h3><div>')
            for r in chaps_dmg:
                out.append(f'<a class="pill" href="/page?book=2&p={r["p"]}">p.{r["p"]} &bull; {html.escape(r["chapter"])}</a>')
            out.append('</div></div></div>')

            conn2 = get_db()
            extra_books = conn2.execute("SELECT book_id, title FROM books WHERE book_id > 2 ORDER BY book_id").fetchall()
            for eb in extra_books:
                eb_chaps = conn2.execute("SELECT chapter, MIN(page_num) as p FROM sections WHERE book_id=? GROUP BY chapter ORDER BY p", (eb["book_id"],)).fetchall()
                out.append(f'<div class="card" style="margin-top:16px;"><h3><i class="ra ra-cauldron"></i> {html.escape(short_book_name(eb["title"]))} Chapters</h3><div>')
                for r in eb_chaps:
                    out.append(f'<a class="pill" href="/page?book={eb["book_id"]}&p={r["p"]}">p.{r["p"]} &bull; {html.escape(r["chapter"] or "Page " + str(r["p"]))}</a>')
                out.append('</div></div>')
            conn2.close()

            out.append('</div></body></html>')
            self.send_html("\n".join(out))
            return

        secs, imgs, imgs_by_page, ms = run_search(q)
        out.append(f'<div class="meta" style="margin-bottom:16px;">Divination complete in <strong>{ms:.1f} ms</strong> via RTX 4060 CUDA</div>')

        out.append('<h2 class="section-heading">Matching Illuminations (OpenCLIP Vision)</h2><div class="gallery">')
        for cos, bid, book, pnum, chap, sec, itype, rel in imgs:
            out.append(
                f'<div class="img-card">'
                f'<a href="/img/{urllib.parse.quote(rel)}" target="_blank"><img src="/img/{urllib.parse.quote(rel)}"></a>'
                f'<div class="meta" style="margin-top:6px;"><strong>{book} p.{pnum}</strong> ({cos:.2f})<br>{html.escape(sec or "")}</div>'
                f'<a class="pill" style="font-size:11px;padding:3px 7px;" href="/page?book={bid}&p={pnum}">Folio</a>'
                f'<a class="pill pill-pdf" style="font-size:11px;padding:3px 7px;" href="/pdf/{bid}#page={pnum}" target="_blank">PDF</a>'
                f'</div>'
            )
        out.append('</div>')

        out.append('<h2 class="section-heading">Matching Rules &amp; Lore Entries</h2>')
        for hybrid, cos, bid, book, pnum, chap, sec, narr, tabs in secs:
            snip = html.escape((narr or "(Full-Page Splash Illustration)")[:340])
            page_imgs = imgs_by_page.get((bid, pnum), [])
            art_links = "".join(
                f'<a class="pill" href="/img/{urllib.parse.quote(rel)}" target="_blank"><i class="ra ra-crystal-ball"></i> View {itype.title()} Art</a>'
                for rel, itype in page_imgs
            )
            out.append(
                f'<div class="card">'
                f'<div class="meta"><span class="wax-badge">{book} &bull; p.{pnum}</span> Relevance {hybrid:.3f} &bull; {html.escape(chap or "")} &rarr; <strong>{html.escape(sec or "")}</strong></div>'
                f'<div style="margin-bottom:10px;">{snip}...</div>'
                f'<div>'
                f'<a class="pill" href="/page?book={bid}&p={pnum}"><i class="ra ra-quill-ink"></i> Read Extracted Folio</a>'
                f'<a class="pill pill-pdf" href="/pdf/{bid}#page={pnum}" target="_blank"><i class="ra ra-book"></i> Open Original PDF (p.{pnum})</a>'
                f'{art_links}'
                f'</div></div>'
            )

        out.append("</div></body></html>")
        self.send_html("\n".join(out))

if __name__ == "__main__":
    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer(("0.0.0.0", PORT), DndHandler)
    server.serve_forever()
