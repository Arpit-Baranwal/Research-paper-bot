"""
LangGraph pipeline — wires retriever and generator into a stateful graph.

State
-----
messages : accumulated conversation history (user + assistant turns)
context  : latest retrieved context string (replaced each turn)
sources  : latest list of source labels (replaced each turn)

Graph
-----
  [START] → retrieve → generate → [END]

Public API
----------
build_graph(vectorstore) -> CompiledGraph
"""

import operator
from typing import Annotated, List, TypedDict

from langchain_chroma import Chroma
from langgraph.graph import END, StateGraph

from rag.generator import generate as llm_generate
from rag.retriever import retrieve as vs_retrieve


# ── State ─────────────────────────────────────────────────────────────────────

class RAGState(TypedDict):
    messages: Annotated[List[dict], operator.add]  # appended each turn
    context:  str                                   # overwritten each turn
    sources:  List[str]                             # overwritten each turn


# ── Nodes ─────────────────────────────────────────────────────────────────────

def _make_retrieve_node(vectorstore: Chroma):
    """Return a retrieve node that is bound to *vectorstore*."""
    def retrieve(state: RAGState) -> dict:
        query = next(
            (m["content"] for m in reversed(state["messages"]) if m["role"] == "user"),
            "",
        )
        context, sources = vs_retrieve(vectorstore, query)
        return {"context": context, "sources": sources}
    return retrieve


def _generate_node(state: RAGState) -> dict:
    answer = llm_generate(state["messages"], state.get("context", ""))
    return {"messages": [{"role": "assistant", "content": answer}]}


# ── Graph builder ──────────────────────────────────────────────────────────────

def build_graph(vectorstore: Chroma, checkpointer=None):
    """Compile and return the RAG LangGraph app bound to *vectorstore*."""
    graph = StateGraph(RAGState)
    graph.add_node("retrieve", _make_retrieve_node(vectorstore))
    graph.add_node("generate", _generate_node)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    return graph.compile(checkpointer=checkpointer)
