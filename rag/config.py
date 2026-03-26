"""
Central configuration — all paths, model names, and tunable constants live here.
Change values here to affect the entire pipeline.
"""

import os

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDF_DIR     = os.path.join(BASE_DIR, "pdf")
CHROMA_DIR  = os.path.join(BASE_DIR, "chroma_db")
ENV_FILE    = os.path.join(BASE_DIR, ".env")

# ── Chunking ──────────────────────────────────────────────────────────────────
CHUNK_SIZE    = 1000   # characters per chunk
CHUNK_OVERLAP = 200    # overlap between consecutive chunks

# ── Embedding ─────────────────────────────────────────────────────────────────
EMBEDDING_MODEL  = "all-MiniLM-L6-v2"   # sentence-transformers model
EMBEDDING_DEVICE = "cpu"

# ── Retrieval ─────────────────────────────────────────────────────────────────
TOP_K = 6   # number of chunks returned per query

# ── LLM ───────────────────────────────────────────────────────────────────────
LLM_MODEL  = "gpt-4o"
MAX_TOKENS = 2048
