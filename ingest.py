#!/usr/bin/env python3
"""
Ingest entry point — run this once to index all PDFs into the vector store.

Usage
-----
    python ingest.py           # skip if vector store already exists
    python ingest.py --force   # delete and rebuild from scratch
"""

import os
import sys
import shutil
from dotenv import load_dotenv

# Load .env before importing any module that reads env vars
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

from rag.config import CHROMA_DIR
from rag.chunking import load_and_split
from rag.vectorstore import build_vectorstore


def main() -> None:
    force = "--force" in sys.argv

    if os.path.exists(CHROMA_DIR):
        if not force:
            print(f"Vector store already exists at '{CHROMA_DIR}'.")
            print("Use  --force  to delete and rebuild from scratch.")
            return
        print(f"--force flag set — deleting existing vector store at '{CHROMA_DIR}'...")
        shutil.rmtree(CHROMA_DIR)

    print("=" * 55)
    print("  Step 1 / 2 — Chunking PDFs")
    print("=" * 55)
    chunks = load_and_split()

    print()
    print("=" * 55)
    print("  Step 2 / 2 — Embedding & indexing chunks")
    print("=" * 55)
    build_vectorstore(chunks)

    print()
    print("Ingestion complete. Run  python chatbot.py  to start chatting.")


if __name__ == "__main__":
    main()
