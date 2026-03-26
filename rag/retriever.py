"""
Retriever — queries the vector store and formats results for the LLM.

Public API
----------
retrieve(vectorstore, query, k) -> tuple[str, list[str]]
    Returns (formatted_context, list_of_source_strings)
"""

from typing import List, Tuple

from langchain_chroma import Chroma

from rag.config import TOP_K


def retrieve(
    vectorstore: Chroma,
    query: str,
    k: int = TOP_K,
) -> Tuple[str, List[str]]:
    """
    Find the *k* most relevant chunks for *query*.

    Returns
    -------
    context : str
        All chunks formatted with source headers, ready to inject into a prompt.
    sources : list[str]
        Deduplicated list of  "<filename> (p.<page>)"  strings for display.
    """
    docs = vectorstore.similarity_search(query, k=k)

    context_parts: List[str] = []
    sources: List[str] = []

    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        page   = doc.metadata.get("page", "?")

        context_parts.append(
            f"[Source: {source}, page {page}]\n{doc.page_content.strip()}"
        )

        label = f"{source} (p.{page})"
        if label not in sources:
            sources.append(label)

    context = "\n\n---\n\n".join(context_parts)
    return context, sources
