#!/usr/bin/env python3
"""
Chatbot entry point — conversational interface over the indexed research papers.

Usage
-----
    python chatbot.py                       # interactive multi-turn chat
    python chatbot.py "your question here"  # single query, then exit
"""

import os
import sys
from typing import List
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

from rag.vectorstore import load_vectorstore
from rag.graph import build_graph


# ── Interactive chat ───────────────────────────────────────────────────────────

def run_chat() -> None:
    print("=" * 60)
    print("  Research Paper RAG Chatbot  (LangGraph + OpenAI gpt-4o)")
    print("=" * 60)
    print("Ask anything about the papers in your collection.")
    print("Commands:  sources  = show last retrieved sources  |  quit  = exit\n")

    vectorstore = load_vectorstore()
    app = build_graph(vectorstore)

    messages: List[dict] = []
    last_sources: List[str] = []

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if user_input.lower() == "sources":
            if last_sources:
                print("Last retrieved sources:")
                for s in last_sources:
                    print(f"  • {s}")
            else:
                print("No sources yet — ask a question first.")
            print()
            continue

        messages.append({"role": "user", "content": user_input})
        state = app.invoke({"messages": messages, "context": "", "sources": []})

        messages      = state["messages"]
        last_sources  = state.get("sources", [])

        reply = next(
            (m["content"] for m in reversed(messages) if m["role"] == "assistant"), ""
        )
        print(f"\nAssistant: {reply}")
        if last_sources:
            print(f"\n[Sources: {', '.join(last_sources)}]")
        print()


# ── Single query ───────────────────────────────────────────────────────────────

def run_single_query(question: str) -> None:
    vectorstore = load_vectorstore()
    app = build_graph(vectorstore)

    state = app.invoke({
        "messages": [{"role": "user", "content": question}],
        "context": "",
        "sources": [],
    })

    reply = next(
        (m["content"] for m in reversed(state["messages"]) if m["role"] == "assistant"), ""
    )
    print(reply)
    sources = state.get("sources", [])
    if sources:
        print(f"\n[Sources: {', '.join(sources)}]")


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_single_query(" ".join(sys.argv[1:]))
    else:
        run_chat()
