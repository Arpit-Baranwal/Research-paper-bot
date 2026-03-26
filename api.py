"""
FastAPI backend — exposes the RAG pipeline as a REST API and serves the UI.

Endpoints
---------
GET  /                            → serves the chat UI (ui/index.html)
GET  /api/health                  → liveness check
GET  /api/status                  → vector-store stats
POST /api/chat                    → single chat turn; returns reply + sources + thread_id
GET  /api/threads                 → list all threads (newest first)
GET  /api/threads/{id}/messages   → full message history for a thread
DELETE /api/threads/{id}          → delete a thread

Run
---
    uvicorn api:app --reload --port 8000
"""

import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

load_dotenv(Path(__file__).parent / ".env")

import db  # initialises SQLite + checkpointer on import
from rag.config import CHROMA_DIR
from rag.graph import build_graph
from rag.vectorstore import load_vectorstore

# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(title="Research Paper RAG", version="1.0.0")

app.mount("/static", StaticFiles(directory=Path(__file__).parent / "ui" / "static"), name="static")

# ── Graph (loaded once) ───────────────────────────────────────────────────────

_graph = None


def get_graph():
    global _graph
    if _graph is None:
        if not Path(CHROMA_DIR).exists():
            raise HTTPException(
                status_code=503,
                detail="Vector store not found. Run `python ingest.py` first.",
            )
        vs = load_vectorstore()
        _graph = build_graph(vs, checkpointer=db.checkpointer)
    return _graph


# ── Schemas ───────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    thread_id: Optional[str] = None   # omit → new thread

class ChatResponse(BaseModel):
    reply: str
    sources: List[str]
    thread_id: str

class ThreadInfo(BaseModel):
    thread_id: str
    title: str
    created_at: str
    last_updated: str


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
def serve_ui():
    return FileResponse(Path(__file__).parent / "ui" / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/status")
def status():
    vs_exists = Path(CHROMA_DIR).exists()
    count = 0
    if vs_exists:
        try:
            import chromadb
            client = chromadb.PersistentClient(path=CHROMA_DIR)
            collections = client.list_collections()
            if collections:
                count = client.get_collection(collections[0].name).count()
        except Exception:
            pass
    return {
        "vectorstore_ready": vs_exists,
        "chunks_indexed": count,
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    graph = get_graph()

    thread_id = req.thread_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    result = graph.invoke(
        {"messages": [{"role": "user", "content": req.message}], "context": "", "sources": []},
        config=config,
    )

    reply = next(
        (m["content"] for m in reversed(result["messages"]) if m["role"] == "assistant"),
        "",
    )
    sources = result.get("sources", [])

    # Persist thread metadata
    now = datetime.now().isoformat()
    title = req.message[:60]
    db.upsert_thread(thread_id, title, now, now)

    return ChatResponse(reply=reply, sources=sources, thread_id=thread_id)


@app.get("/api/threads", response_model=List[ThreadInfo])
def list_threads():
    return db.list_threads()


@app.get("/api/threads/{thread_id}/messages")
def get_thread_messages(thread_id: str):
    if not db.thread_exists(thread_id):
        raise HTTPException(status_code=404, detail="Thread not found")
    graph = get_graph()
    config = {"configurable": {"thread_id": thread_id}}
    state = graph.get_state(config)
    messages = state.values.get("messages", []) if state and state.values else []
    return {"messages": messages}


@app.delete("/api/threads/{thread_id}")
def delete_thread(thread_id: str):
    db.delete_thread(thread_id)
    return {"ok": True}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)
