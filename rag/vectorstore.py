"""
Vector store — creates and loads a persistent ChromaDB collection.

Public API
----------
build_vectorstore(chunks)   -> Chroma   (index chunks and persist to disk)
load_vectorstore()          -> Chroma   (load an existing index from disk)
"""

import os
import sys
from typing import List

from langchain_chroma import Chroma
from langchain_core.documents import Document

from rag.config import CHROMA_DIR
from rag.embedding import get_embedding_model

_BATCH_SIZE = 500   # number of chunks sent to Chroma at once


def build_vectorstore(chunks: List[Document]) -> Chroma:
    """Embed *chunks* and persist them to CHROMA_DIR. Returns the Chroma instance."""
    embeddings = get_embedding_model()

    print(f"\nBuilding vector store at '{CHROMA_DIR}'")
    print(f"Indexing {len(chunks)} chunks in batches of {_BATCH_SIZE}...")

    vectorstore: Chroma | None = None
    for start in range(0, len(chunks), _BATCH_SIZE):
        batch = chunks[start : start + _BATCH_SIZE]
        end   = min(start + _BATCH_SIZE, len(chunks))
        print(f"  Embedding chunks {start + 1}–{end} / {len(chunks)}", flush=True)

        if vectorstore is None:
            vectorstore = Chroma.from_documents(
                documents=batch,
                embedding=embeddings,
                persist_directory=CHROMA_DIR,
            )
        else:
            vectorstore.add_documents(batch)

    total = vectorstore._collection.count()
    print(f"\n✓ Vector store built — {total} chunks indexed in '{CHROMA_DIR}'")
    return vectorstore


def load_vectorstore() -> Chroma:
    """Load an existing vector store from CHROMA_DIR."""
    if not os.path.exists(CHROMA_DIR):
        print("ERROR: Vector store not found.")
        print("Run  python ingest.py  first to index your PDFs.")
        sys.exit(1)

    embeddings = get_embedding_model()
    vectorstore = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )
    total = vectorstore._collection.count()
    print(f"Vector store loaded — {total} chunks available.")
    return vectorstore
