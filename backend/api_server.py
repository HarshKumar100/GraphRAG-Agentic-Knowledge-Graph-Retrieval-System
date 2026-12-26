"""
FastAPI Server - REST API for the GraphRAG Chatbot.

All threads and chat messages are persisted in SQLite (graphrag_chatbot_data.db).
Endpoints:
  GET  /api/health                        — health check
  GET  /api/threads                       — list all threads (with metadata)
  POST /api/threads/new                   — create a new thread
  DELETE /api/threads/{thread_id}         — delete thread + its messages
  PUT  /api/threads/{thread_id}/rename    — rename a thread
  GET  /api/threads/{thread_id}/messages  — get full chat history
  POST /api/chat                          — send a message, get a response
  POST /api/upload-pdf                    — upload and ingest a PDF
  GET  /api/graph/{thread_id}             — knowledge graph visualization data
"""

# DNS patch — Python equivalent of dns.setServers(['1.1.1.1', '1.0.0.1'])
# MUST be imported before any network code
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).parent))
try:
    import dns_patch  # noqa: F401
except Exception:
    pass

import os
import uuid
import json
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_core.messages import HumanMessage, AIMessage

import sys
from pathlib import Path

current_dir = Path(__file__).resolve().parent
parent_dir  = current_dir.parent
for p in (str(current_dir), str(parent_dir)):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from backend.langgraph_graphrag import chatbot, get_graph_rag_engine
    from backend.database import (
        create_thread, get_thread, get_all_threads, rename_thread,
        update_thread_pdf, delete_thread, save_message, get_messages,
        get_all_thread_ids, thread_exists,
    )
except ImportError:
    from langgraph_graphrag import chatbot, get_graph_rag_engine
    from database import (
        create_thread, get_thread, get_all_threads, rename_thread,
        update_thread_pdf, delete_thread, save_message, get_messages,
        get_all_thread_ids, thread_exists,
    )

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(title="GraphRAG Chatbot API")

app.add_middleware(
    CORSMiddleware,
    # TODO: Restrict allow_origins to your deployed Vercel frontend URL (e.g., ["https://your-app.vercel.app"])
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

graph_rag_engine = get_graph_rag_engine()

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    thread_id: str
    message:   str

class ChatResponse(BaseModel):
    response:            str
    sources:             list = []
    graph_entities_used: list = []
    thread_name:         str = ""

class ThreadInfo(BaseModel):
    thread_id:     str
    name:          str
    created_at:    str
    updated_at:    str
    pdf_filename:  Optional[str] = None
    pdf_pages:     int = 0
    pdf_chunks:    int = 0
    pdf_entities:  int = 0
    pdf_relations: int = 0

class ThreadListResponse(BaseModel):
    threads: List[str]           # kept for frontend backward-compat

class RenameRequest(BaseModel):
    name: str

# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/health")
async def health_check():
    return {"status": "ok"}


# ── Threads ─────────────────────────────────────────────────────────────────

@app.get("/api/threads")
async def get_threads():
    """List all thread IDs (backward-compat) + full metadata."""
    threads = get_all_threads()
    ids     = [t["thread_id"] for t in threads]
    return {
        "threads":      ids,          # list of strings — frontend uses this
        "threads_meta": threads,      # full metadata for richer UIs
    }


@app.post("/api/threads/new")
async def create_new_thread():
    """Create a new thread row in SQLite and return its ID."""
    thread_id = str(uuid.uuid4())
    create_thread(thread_id, name="New Chat")
    return {"thread_id": thread_id}


@app.delete("/api/threads/{thread_id}")
async def delete_thread_endpoint(thread_id: str):
    """Delete a thread and all its messages from SQLite."""
    if not thread_exists(thread_id):
        raise HTTPException(status_code=404, detail="Thread not found.")
    delete_thread(thread_id)
    return {"success": True, "deleted": thread_id}


@app.put("/api/threads/{thread_id}/rename")
async def rename_thread_endpoint(thread_id: str, body: RenameRequest):
    """Rename a thread."""
    if not thread_exists(thread_id):
        raise HTTPException(status_code=404, detail="Thread not found.")
    rename_thread(thread_id, body.name.strip() or "New Chat")
    return {"success": True, "thread_id": thread_id, "name": body.name}


@app.get("/api/threads/{thread_id}")
async def get_thread_info(thread_id: str):
    """Get metadata for a single thread."""
    info = get_thread(thread_id)
    if not info:
        raise HTTPException(status_code=404, detail="Thread not found.")
    return info


# ── Messages ─────────────────────────────────────────────────────────────────

@app.get("/api/threads/{thread_id}/messages")
async def get_thread_messages(thread_id: str):
    """
    Get full chat history for a thread from SQLite.
    Returns list of {role, content, created_at}.
    """
    # Ensure thread exists (create silently if not, so old threads still work)
    if not thread_exists(thread_id):
        create_thread(thread_id)

    msgs = get_messages(thread_id)
    return {"messages": msgs}


# ── PDF Upload ───────────────────────────────────────────────────────────────

@app.post("/api/upload-pdf")
async def upload_pdf(file: UploadFile = File(...), thread_id: str = Form(...)):
    """
    Upload and ingest a PDF. Saves ingestion stats to SQLite.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # Ensure thread exists in DB
    if not thread_exists(thread_id):
        create_thread(thread_id)

    try:
        file_bytes = await file.read()
        result     = graph_rag_engine.ingest_pdf(
            file_bytes=file_bytes,
            thread_id=thread_id,
            filename=file.filename,
        )

        # Persist PDF metadata to SQLite
        update_thread_pdf(
            thread_id=thread_id,
            filename=result["filename"],
            pages=result["pages"],
            chunks=result["chunks"],
            entities=result["entities"],
            relations=result["relationships"],
            cloudinary_url=result.get("cloudinary_url", ""),
        )

        # Save system-style message so chat history shows the upload
        save_message(
            thread_id,
            role="assistant",
            content=(
                f"📄 PDF uploaded: **{result['filename']}** "
                f"({result['pages']} pages, {result['chunks']} chunks, "
                f"{result['entities']} entities extracted). "
                f"You can now ask questions about this document."
            ),
        )

        return {
            "success":       True,
            "status":        "success",
            "message":       f"Successfully ingested '{file.filename}'",
            "filename":      result["filename"],
            "pages":         result["pages"],
            "chunks":        result["chunks"],
            "entities":      result["entities"],
            "relationships": result["relationships"],
            "stats":         result,
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {str(e)}")


# ── Chat ─────────────────────────────────────────────────────────────────────

@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Send a message and get a response.
    Both user message and AI response are saved to SQLite.
    """
    # Ensure thread exists
    if not thread_exists(request.thread_id):
        create_thread(request.thread_id)

    # Auto-rename thread from first user message (like ChatGPT / Gemini)
    thread_info = get_thread(request.thread_id)
    current_name = (thread_info or {}).get("name", "New Chat")
    if current_name in ("New Chat", "", None):
        # Use first 50 chars of the message, cleaned up
        raw = request.message.strip()
        auto_name = raw[:50] + ("..." if len(raw) > 50 else "")
        rename_thread(request.thread_id, auto_name)

    # Persist user message immediately
    save_message(request.thread_id, "user", request.message)

    try:
        config = {"configurable": {"thread_id": request.thread_id}}

        result = chatbot.invoke(
            {"messages": [HumanMessage(content=request.message)]},
            config=config,
        )

        # PRIMARY: use final_answer from agent state (most reliable)
        ai_response = result.get("final_answer", "").strip()

        # FALLBACK: scan messages in reverse for the last AIMessage
        if not ai_response:
            for msg in reversed(result.get("messages", [])):
                if isinstance(msg, AIMessage) and msg.content and msg.content.strip():
                    ai_response = msg.content.strip()
                    break

        if not ai_response:
            ai_response = "I wasn't able to generate a response. Please try again."

        # Persist AI response to SQLite
        save_message(request.thread_id, "assistant", ai_response)

        return ChatResponse(
            response=ai_response,
            sources=[],
            graph_entities_used=[],
            thread_name=(get_thread(request.thread_id) or {}).get("name", ""),
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        err_msg = f"⚠️ Error: {str(e)}"
        save_message(request.thread_id, "assistant", err_msg)
        raise HTTPException(status_code=500, detail=f"Chat error: {str(e)}")


# ── Knowledge Graph ───────────────────────────────────────────────────────────

@app.get("/api/graph/{thread_id}")
async def get_knowledge_graph(thread_id: str):
    """Get knowledge graph nodes and edges for visualization."""
    return graph_rag_engine.get_graph_data(thread_id)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
