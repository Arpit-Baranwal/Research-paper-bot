"""
Chunking — loads PDFs from disk and splits them into overlapping text chunks.

Public API
----------
load_pdfs(pdf_dir)          -> List[Document]
split_documents(docs)       -> List[Document]
load_and_split(pdf_dir)     -> List[Document]   (convenience wrapper)
"""

import glob
import os
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.config import CHUNK_OVERLAP, CHUNK_SIZE, PDF_DIR


def load_pdfs(pdf_dir: str = PDF_DIR) -> List[Document]:
    """Load every PDF in *pdf_dir* and return a flat list of page-level Documents."""
    pdf_files = sorted(glob.glob(os.path.join(pdf_dir, "*.pdf")))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {pdf_dir}")

    documents: List[Document] = []
    failed: List[str] = []

    for i, path in enumerate(pdf_files, 1):
        name = Path(path).name
        print(f"[{i:3d}/{len(pdf_files)}] Loading {name}...", end=" ", flush=True)
        try:
            loader = PyPDFLoader(path)
            pages = loader.load()
            for page in pages:
                page.metadata["source"] = name
                page.metadata["arxiv_id"] = name.replace(".pdf", "")
            documents.extend(pages)
            print(f"({len(pages)} pages)")
        except Exception as exc:
            print(f"FAILED — {exc}")
            failed.append(name)

    print(f"\nLoaded {len(documents)} pages from {len(pdf_files) - len(failed)} PDFs", end="")
    if failed:
        print(f"  ({len(failed)} failed: {failed})")
    else:
        print()

    return documents


def split_documents(documents: List[Document]) -> List[Document]:
    """Split page-level Documents into smaller, overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks  "
          f"(size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    return chunks


def load_and_split(pdf_dir: str = PDF_DIR) -> List[Document]:
    """Convenience: load PDFs and return chunks in one call."""
    docs = load_pdfs(pdf_dir)
    return split_documents(docs)
