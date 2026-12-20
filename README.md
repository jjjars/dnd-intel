# D&D Intel — Offline Multimodal TTRPG Rulebook & Artwork Vector Engine

A self-hosted, 100% offline Python + SQLite FTS5 + CUDA semantic search engine and local web grimoire for large tabletop RPG rulebook PDFs.

Built as a weekend side quest to turn multi-hundred-page rulebooks with complex multi-column layouts, stat tables, and full-page illustrations into an instant, searchable reference—**no cloud APIs or LLMs required**.

> **Note on Copyright:** This repository contains **only the processing pipeline and web viewer code**. No copyrighted PDFs, extracted text databases, or artwork assets are included. Bring your own legally obtained PDFs!

---

## Key Features
* **Multi-Column & Table-Aware PDF Parsing (`PyMuPDF`):** Separates full-width banners, 2-column rules prose, and 3-column index layouts while extracting stat tables and cropped table visuals.
* **SHA-256 Incremental Diffing:** Tracks file-level and page-level SHA-256 hashes in SQLite. Drop a new rulebook or revised edition into `./pdfs/` and re-run ingestion to detect `ADDED`, `MODIFIED`, and `UNCHANGED` pages—only embedding what changed.
* **Dictionary-Guided OCR & Font-Artifact Healing:** Uses `pyspellchecker` + Tesseract splash-caption OCR to repair broken line-wrap hyphens, dropped ligatures, and scan bleed-through across hundreds of pages automatically.
* **Dual GPU Vector Search (Text + Vision):**
  * **Rules & Lore (`BAAI/bge-small-en-v1.5` + SQLite FTS5):** Hybrid BM25 lexical + dense cosine similarity search across rules, classes, spells, and tables.
  * **Artwork & Illustrations (`OpenCLIP ViT-B-32`):** Text-to-image semantic search across extracted inline art and full-page chapter splash illustrations.
* **Zero-Framework Local Web Grimoire:** Pure Python `ThreadingHTTPServer` UI styled with local [RPG-Awesome](https://github.io) icons, color-coded rule hierarchy, illuminated drop-caps, and `#page=X` direct PDF deep-links.

---

## Performance Benchmarks (RTX 4060 + NVMe)
Tested across two ~388-page hardcover rulebook PDFs (775 pages, 221,800+ words, 209 extracted illustrations):
* **Stage 1 (CPU Extraction + Table Crops + SHA-256 Hashing):** ~4.8 pages/sec
* **Stage 2A (CUDA `bge-small-en-v1.5` Text Embeddings):** **295.8 pages/sec** (`2.62s` total inference)
* **Stage 2B (CUDA `OpenCLIP ViT-B-32` Artwork Embeddings):** **62.2 images/sec** (`3.36s` total inference)
* **Warm Web Search Latency:** **~40–60 ms** per multimodal query

---

## Quickstart (Bring Your Own PDFs)

### 1. Prerequisites
* Python 3.10+ with PyTorch (CUDA recommended), `pymupdf`, `sentence-transformers`, `open-clip-torch`, `pyspellchecker`, `Pillow`, and `numpy`
* Optional: `tesseract-ocr` for extracting captions baked into full-page splash illustrations

### 2. Add Your PDFs & Run the Pipeline
Place your PDFs inside `./pdfs/` (or set `export DND_PDF_DIR=/path/to/your/pdfs`):

```bash
# Stage 1: Parse layout, extract artwork/tables, and compute SHA-256 hashes
python pipelines/01_ingest_books.py

# Stage 2: Generate text + OpenCLIP image embeddings on GPU/CPU
python pipelines/02_embed_gpu.py

# Stage 3: Launch the local web grimoire on http://127.0.0.1:8105
python server.py


### 3. CLI Search & Quality Audit
```bash
# Search rules and matching artwork directly from the terminal
python pipelines/03_query.py "paladin oath of devotion"

# Run the dictionary quality audit across all indexed pages
python pipelines/04_audit_corpus.py

