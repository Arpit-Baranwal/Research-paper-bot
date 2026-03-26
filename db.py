"""
SQLite persistence layer.

- LangGraph checkpoints (full graph state per thread) via SqliteSaver
- Thread metadata (title, timestamps) in a separate `threads` table

Both live in data/rag.db so a single file backs everything.
"""

import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

DB_PATH = Path(__file__).parent / "data" / "rag.db"

# Shared connection (check_same_thread=False so FastAPI worker threads can use it)
_conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)

# ── LangGraph checkpointer ────────────────────────────────────────────────────

checkpointer = SqliteSaver(_conn)

# ── Thread-metadata table ─────────────────────────────────────────────────────

_conn.execute("""
    CREATE TABLE IF NOT EXISTS threads (
        thread_id   TEXT PRIMARY KEY,
        title       TEXT NOT NULL,
        created_at  TEXT NOT NULL,
        last_updated TEXT NOT NULL
    )
""")
_conn.commit()


def upsert_thread(thread_id: str, title: str, created_at: str, last_updated: str):
    _conn.execute("""
        INSERT INTO threads (thread_id, title, created_at, last_updated)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(thread_id) DO UPDATE SET last_updated = excluded.last_updated
    """, (thread_id, title, created_at, last_updated))
    _conn.commit()


def list_threads() -> list[dict]:
    cur = _conn.execute(
        "SELECT thread_id, title, created_at, last_updated FROM threads ORDER BY last_updated DESC"
    )
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, row)) for row in cur.fetchall()]


def delete_thread(thread_id: str):
    _conn.execute("DELETE FROM threads WHERE thread_id = ?", (thread_id,))
    _conn.commit()


def thread_exists(thread_id: str) -> bool:
    cur = _conn.execute("SELECT 1 FROM threads WHERE thread_id = ?", (thread_id,))
    return cur.fetchone() is not None
