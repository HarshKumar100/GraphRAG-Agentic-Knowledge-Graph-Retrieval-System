"""
SQLite Database Manager for GraphRAG Chatbot

Tables:
  threads  — thread metadata (id, name, pdf info, timestamps)
  messages — full chat history per thread (user + assistant)

This gives persistence across server restarts:
  - Threads list survives restart
  - Chat history survives restart
  - PDF info (filename, pages, etc.) survives restart
"""

import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional

# DB file lives next to this script (backend/)
DB_PATH = Path(__file__).parent / "graphrag_chatbot_data.db"


def _get_conn() -> sqlite3.Connection:
    """Return a SQLite connection with row_factory for dict-like rows."""
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")   # allow concurrent reads
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


# Single shared connection (thread-safe with WAL mode)
_conn = _get_conn()


def init_db() -> None:
    """Create all tables if they don't exist."""
    _conn.executescript("""
        CREATE TABLE IF NOT EXISTS threads (
            thread_id    TEXT PRIMARY KEY,
            name         TEXT NOT NULL DEFAULT 'New Chat',
            created_at   TEXT NOT NULL,
            updated_at   TEXT NOT NULL,
            pdf_filename TEXT,
            pdf_pages    INTEGER DEFAULT 0,
            pdf_chunks   INTEGER DEFAULT 0,
            pdf_entities INTEGER DEFAULT 0,
            pdf_relations INTEGER DEFAULT 0,
            cloudinary_url TEXT DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS messages (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            thread_id    TEXT NOT NULL,
            role         TEXT NOT NULL,   -- 'user' or 'assistant'
            content      TEXT NOT NULL,
            created_at   TEXT NOT NULL,
            FOREIGN KEY (thread_id) REFERENCES threads(thread_id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_messages_thread
            ON messages(thread_id, id);
    """)
    _conn.commit()
    print(f"[DB] Initialized at {DB_PATH}")


# ---------------------------------------------------------------------------
# Thread operations
# ---------------------------------------------------------------------------

def create_thread(thread_id: str, name: str = "New Chat") -> dict:
    """Insert a new thread row. Returns the created thread dict."""
    now = _now()
    _conn.execute(
        "INSERT OR IGNORE INTO threads (thread_id, name, created_at, updated_at) VALUES (?, ?, ?, ?)",
        (thread_id, name, now, now),
    )
    _conn.commit()
    return get_thread(thread_id)


def get_thread(thread_id: str) -> Optional[dict]:
    """Return a thread dict or None if not found."""
    row = _conn.execute(
        "SELECT * FROM threads WHERE thread_id = ?", (thread_id,)
    ).fetchone()
    return dict(row) if row else None


def get_all_threads() -> List[dict]:
    """Return all threads ordered by most recently updated."""
    rows = _conn.execute(
        "SELECT * FROM threads ORDER BY updated_at DESC"
    ).fetchall()
    return [dict(r) for r in rows]


def rename_thread(thread_id: str, name: str) -> None:
    """Rename a thread."""
    _conn.execute(
        "UPDATE threads SET name = ?, updated_at = ? WHERE thread_id = ?",
        (name, _now(), thread_id),
    )
    _conn.commit()


def update_thread_pdf(
    thread_id: str,
    filename: str,
    pages: int,
    chunks: int,
    entities: int,
    relations: int,
    cloudinary_url: str = "",
) -> None:
    """
    Update thread with PDF ingestion metadata.
    Also auto-names the thread after the PDF filename (without extension).
    """
    name = Path(filename).stem  # e.g. "Harsh Kumar" from "Harsh Kumar.pdf"
    _conn.execute(
        """UPDATE threads
           SET name = ?, pdf_filename = ?, pdf_pages = ?, pdf_chunks = ?,
               pdf_entities = ?, pdf_relations = ?, cloudinary_url = ?, updated_at = ?
           WHERE thread_id = ?""",
        (name, filename, pages, chunks, entities, relations, cloudinary_url, _now(), thread_id),
    )
    _conn.commit()


def delete_thread(thread_id: str) -> None:
    """Delete a thread and all its messages (CASCADE)."""
    _conn.execute("DELETE FROM threads WHERE thread_id = ?", (thread_id,))
    _conn.commit()


# ---------------------------------------------------------------------------
# Message operations
# ---------------------------------------------------------------------------

def save_message(thread_id: str, role: str, content: str) -> None:
    """
    Save a chat message.
    role: 'user' or 'assistant'
    Also creates the thread row if it doesn't exist yet.
    """
    # Ensure thread exists
    _conn.execute(
        "INSERT OR IGNORE INTO threads (thread_id, name, created_at, updated_at) VALUES (?, ?, ?, ?)",
        (thread_id, "New Chat", _now(), _now()),
    )
    _conn.execute(
        "INSERT INTO messages (thread_id, role, content, created_at) VALUES (?, ?, ?, ?)",
        (thread_id, role, content, _now()),
    )
    # Update thread's updated_at
    _conn.execute(
        "UPDATE threads SET updated_at = ? WHERE thread_id = ?",
        (_now(), thread_id),
    )
    _conn.commit()


def get_messages(thread_id: str) -> List[dict]:
    """Return all messages for a thread, oldest first."""
    rows = _conn.execute(
        "SELECT id, role, content, created_at FROM messages WHERE thread_id = ? ORDER BY id ASC",
        (thread_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def get_recent_messages(thread_id: str, limit: int = 20) -> List[dict]:
    """Return the most recent N messages for a thread."""
    rows = _conn.execute(
        """SELECT id, role, content, created_at FROM messages
           WHERE thread_id = ? ORDER BY id DESC LIMIT ?""",
        (thread_id, limit),
    ).fetchall()
    return list(reversed([dict(r) for r in rows]))


def delete_messages(thread_id: str) -> None:
    """Clear all messages for a thread (keeps thread row)."""
    _conn.execute("DELETE FROM messages WHERE thread_id = ?", (thread_id,))
    _conn.commit()


# ---------------------------------------------------------------------------
# Stats / utility
# ---------------------------------------------------------------------------

def get_all_thread_ids() -> List[str]:
    """Return just the thread_id list for all threads."""
    rows = _conn.execute(
        "SELECT thread_id FROM threads ORDER BY updated_at DESC"
    ).fetchall()
    return [r["thread_id"] for r in rows]


def thread_exists(thread_id: str) -> bool:
    """Check if a thread exists in DB."""
    row = _conn.execute(
        "SELECT 1 FROM threads WHERE thread_id = ?", (thread_id,)
    ).fetchone()
    return row is not None


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _now() -> str:
    return datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S")


# Initialize DB tables on import
init_db()
