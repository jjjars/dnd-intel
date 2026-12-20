========================================================================
DND-INTEL — OFFLINE D&D RULES, TABLES & ARTWORK VECTOR PIPELINE
========================================================================
Location:     ~/projects/01_active/dnd-intel
Source PDFs:  ~/Documents/DnD/ (2024 PHB + 2024 DMG)
Database:     data/dnd_intel.db (SQLite WAL + FTS5 + float32 BLOBs)
Artwork Dir:  extracted_images/ (Splash pages + inline illustrations)

PIPELINES
------------------------------------------------------------------------
  pipelines/01_ingest_books.py   CPU PyMuPDF extraction + SHA-256 diffing
  pipelines/02_embed_gpu.py      RTX 4060 BGE-small + OpenCLIP embeddings
  pipelines/03_query.py          Offline hybrid FTS5 + BGE + CLIP search

TERMINAL SHORTCUTS (~/.bashrc)
------------------------------------------------------------------------
  dnd-ingest             Scan ~/Documents/DnD/ & ingest new/changed pages
  dnd-embed              Vectorize only new/modified rows on RTX 4060
  dnd-ask "your query"   Search rules text + matching OpenCLIP artwork
========================================================================
