"""
Embedding — wraps the HuggingFace sentence-transformer model.

The model is loaded once and cached; subsequent calls to get_embedding_model()
return the same instance.

Public API
----------
get_embedding_model() -> HuggingFaceEmbeddings
"""

from langchain_huggingface import HuggingFaceEmbeddings

from rag.config import EMBEDDING_DEVICE, EMBEDDING_MODEL

_embedding_model: HuggingFaceEmbeddings | None = None


def get_embedding_model() -> HuggingFaceEmbeddings:
    """Return the (cached) embedding model instance."""
    global _embedding_model
    if _embedding_model is None:
        print(f"Loading embedding model '{EMBEDDING_MODEL}' on {EMBEDDING_DEVICE}...")
        _embedding_model = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": EMBEDDING_DEVICE},
            encode_kwargs={"normalize_embeddings": True},
        )
        print("Embedding model ready.")
    return _embedding_model
