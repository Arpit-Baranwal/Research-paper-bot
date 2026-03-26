"""
Generator — sends the conversation + retrieved context to OpenAI and returns the reply.

Public API
----------
generate(messages, context) -> str
"""

from typing import List

from openai import OpenAI

from rag.config import LLM_MODEL, MAX_TOKENS

_client: OpenAI | None = None

_SYSTEM_TEMPLATE = """\
You are a research assistant with expertise in academic papers.
You help users understand and explore research papers stored in a knowledge base.

Answer questions using ONLY the provided context excerpts. When you reference
specific information, cite the source paper (filename) and page number in
parentheses, e.g. (2503.21666v1.pdf, p.3).

If the context does not contain enough information to answer fully, say so
clearly and suggest what additional papers or topics might be relevant.

Keep answers focused, accurate, and well-structured. For complex questions,
use bullet points or numbered lists.

--- Retrieved context ---
{context}
--- End of context ---"""


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI()   # reads OPENAI_API_KEY from environment
    return _client


def generate(messages: List[dict], context: str) -> str:
    """
    Call the LLM and return its text reply.

    Parameters
    ----------
    messages : list of {"role": "user"|"assistant", "content": str}
        Full conversation history (latest user message already appended).
    context : str
        Retrieved context string produced by retriever.retrieve().
    """
    system_message = {"role": "system", "content": _SYSTEM_TEMPLATE.format(context=context)}
    api_messages   = [system_message] + [
        m for m in messages if m["role"] in ("user", "assistant")
    ]

    response = _get_client().chat.completions.create(
        model=LLM_MODEL,
        max_tokens=MAX_TOKENS,
        messages=api_messages,
    )
    return response.choices[0].message.content
