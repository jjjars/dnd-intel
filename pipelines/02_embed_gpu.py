import os
os.environ["HF_HUB_OFFLINE"] = "1"
import time
import sqlite3
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer
import open_clip

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "dnd_intel.db"
RECEIPT_LOG = BASE_DIR / "RUN_RECEIPTS.log"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TEXT_MODEL_NAME = "BAAI/bge-small-en-v1.5"
CLIP_ARCH = "ViT-B-32"
CLIP_PRETRAINED = "laion2b_s34b_b79k"

def embed_sections(conn):
    cur = conn.cursor()
    cur.execute("""
        SELECT section_id, chapter, section_title, narrative_text, tables_text
        FROM sections
        WHERE needs_embed = 1
        ORDER BY section_id
    """)
    rows = cur.fetchall()
    if not rows:
        print("No new/modified text sections to embed.")
        return 0, 0.0, 0.0

    t_load0 = time.perf_counter()
    model = SentenceTransformer(TEXT_MODEL_NAME, device=DEVICE, local_files_only=True)
    if DEVICE == "cuda":
        model.half()
    t_load = time.perf_counter() - t_load0

    texts = []
    sec_ids = []
    for sec_id, chap, sec, narr, tabs in rows:
        sec_ids.append(sec_id)
        payload = f"{chap or ''} | {sec or ''}\n{narr or ''}\n{tabs or ''}".strip()
        texts.append(payload if payload else f"{chap or ''} | {sec or ''} (Illustration Page)")

    t_inf0 = time.perf_counter()
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True
    ).astype(np.float32)

    for sec_id, vec in zip(sec_ids, embeddings):
        cur.execute(
            "UPDATE sections SET embedding = ?, needs_embed = 0 WHERE section_id = ?",
            (vec.tobytes(), sec_id)
        )
    conn.commit()
    t_inf = time.perf_counter() - t_inf0

    del model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    return len(rows), t_load, t_inf

def embed_images(conn):
    cur = conn.cursor()
    cur.execute("""
        SELECT image_id, file_path
        FROM images
        WHERE needs_embed = 1
        ORDER BY image_id
    """)
    rows = cur.fetchall()
    if not rows:
        print("No new/modified images to embed.")
        return 0, 0.0, 0.0

    t_load0 = time.perf_counter()
    clip_model, _, preprocess = open_clip.create_model_and_transforms(
        CLIP_ARCH, pretrained=CLIP_PRETRAINED, device=DEVICE
    )
    clip_model.eval()
    t_load = time.perf_counter() - t_load0

    t_inf0 = time.perf_counter()
    batch_size = 32
    processed = 0

    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        tensors = []
        valid_ids = []
        for img_id, fpath in batch:
            try:
                img = Image.open(fpath).convert("RGB")
                tensors.append(preprocess(img))
                valid_ids.append(img_id)
            except Exception:
                continue

        if not tensors:
            continue

        img_tensor = torch.stack(tensors).to(DEVICE)
        with torch.no_grad(), torch.autocast(device_type=DEVICE, enabled=(DEVICE == "cuda")):
            feats = clip_model.encode_image(img_tensor)
            feats = feats / feats.norm(dim=-1, keepdim=True)

        vecs = feats.cpu().numpy().astype(np.float32)
        for img_id, vec in zip(valid_ids, vecs):
            cur.execute(
                "UPDATE images SET clip_embedding = ?, needs_embed = 0 WHERE image_id = ?",
                (vec.tobytes(), img_id)
            )
            processed += 1

    conn.commit()
    t_inf = time.perf_counter() - t_inf0

    del clip_model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    return processed, t_load, t_inf

def main():
    t_total0 = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    print(f"Running Stage 2 Vectorization on {gpu_name}...\n")

    conn = sqlite3.connect(DB_PATH)
    n_sec, t_sec_load, t_sec_inf = embed_sections(conn)
    n_img, t_img_load, t_img_inf = embed_images(conn)
    conn.close()

    t_total = time.perf_counter() - t_total0
    now_iso = datetime.now().isoformat(timespec="seconds")

    sec_rate = (n_sec / t_sec_inf) if t_sec_inf > 0 else 0.0
    img_rate = (n_img / t_img_inf) if t_img_inf > 0 else 0.0

    receipt = (
        f"[{now_iso}] STAGE 2 ({gpu_name}) | "
        f"Text: {n_sec} sections (load {t_sec_load:.2f}s, infer {t_sec_inf:.2f}s @ {sec_rate:.1f} sec/s) | "
        f"Images: {n_img} imgs (load {t_img_load:.2f}s, infer {t_img_inf:.2f}s @ {img_rate:.1f} img/s) | "
        f"Total: {t_total:.2f}s"
    )
    print(receipt)
    with open(RECEIPT_LOG, "a") as rf:
        rf.write(receipt + "\n")

if __name__ == "__main__":
    main()
