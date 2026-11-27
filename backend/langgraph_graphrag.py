"""
LangGraph GraphRAG Agent — 3-Tier Fallback with Proper Routing

Agent Architecture (multi-node LangGraph graph):

  START
    │
    ▼
  [rag_node]  ──── Document found? ────► YES ──► [respond_node] ──► END
    │                                                   ▲
    │ NO (no doc / no context)                          │
    ▼                                                   │
  [llm_node]  ──── LLM confident? ────► YES ───────────┘
    │
    │ NO (recent events / unknown)
    ▼
  [web_node]  ──── DuckDuckGo search ──────────────────► [respond_node] ──► END

Each node does ONE job. Routing is done by conditional edges.
Chat history is persisted via SQLite (SqliteSaver / MemorySaver).
"""

# DNS patch — MUST be first import (Python equivalent of dns.setServers(['1.1.1.1','1.0.0.1']))
try:
    import dns_patch  # noqa: F401
except ImportError:
    try:
        from backend import dns_patch  # noqa: F401
    except ImportError:
        pass  # DNS patch optional — server DNS will be used

import os
import sqlite3
import requests as _req
from typing import Annotated
from typing_extensions import TypedDict

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

# ---------------------------------------------------------------------------
# SqliteSaver with MemorySaver fallback
# ---------------------------------------------------------------------------
try:
    from langgraph.checkpoint.sqlite import SqliteSaver
except (ImportError, ModuleNotFoundError):
    try:
        from langgraph_checkpoint_sqlite import SqliteSaver
    except (ImportError, ModuleNotFoundError):
        SqliteSaver = None

import sys
from pathlib import Path

current_dir = Path(__file__).resolve().parent
parent_dir  = current_dir.parent
for p in (str(current_dir), str(parent_dir)):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from backend.graphrag_engine import GraphRAGEngine
except ImportError:
    from graphrag_engine import GraphRAGEngine

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
load_dotenv()
graph_rag_engine = GraphRAGEngine()

# ---------------------------------------------------------------------------
# Groq API caller
# ---------------------------------------------------------------------------
_GROQ_URL    = "https://api.groq.com/openai/v1/chat/completions"
_GROQ_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]


def _groq(
    user_prompt: str,
    system_prompt: str = "You are a helpful AI assistant.",
    max_tokens: int = 2048,
) -> str:
    """
    Direct Groq API call. Returns text or raises RuntimeError.

    NOTE: openai/gpt-oss-120b is a REASONING model (like DeepSeek-R1).
    It uses internal reasoning tokens before writing the final answer.
    We must set max_tokens high enough to cover reasoning + answer,
    and fall back to the 'reasoning' field if 'content' is empty.
    """
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set in .env")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type":  "application/json",
    }
    last_err = ""
    for model in _GROQ_MODELS:
        try:
            resp = _req.post(
                _GROQ_URL,
                headers=headers,
                json={
                    "model":    model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user",   "content": user_prompt},
                    ],
                    "max_tokens":  max_tokens,
                    "temperature": 0.3,
                },
                timeout=90,
            )
            if resp.status_code == 200:
                choice  = resp.json()["choices"][0]
                msg     = choice.get("message", {})
                text    = (msg.get("content") or "").strip()

                # Reasoning model fallback: if content is empty, use reasoning field
                if not text:
                    text = (msg.get("reasoning") or "").strip()
                    if text:
                        print(f"[Groq/{model}] Used 'reasoning' field as content (reasoning model)")

                # If still empty and finish_reason is 'length', model ran out of tokens
                if not text and choice.get("finish_reason") == "length":
                    print(f"[Groq/{model}] Hit token limit — retrying with higher max_tokens")
                    last_err = "hit token limit"
                    continue

                if text:
                    print(f"[Groq/{model}] ✅ {len(text)} chars")
                    return text

                print(f"[Groq/{model}] Empty response — trying next model")
                last_err = "empty response"
            elif resp.status_code == 401:
                raise RuntimeError("401 Unauthorized — GROQ_API_KEY invalid")
            elif resp.status_code == 429:
                print(f"[Groq] {model} rate-limited, trying next...")
                last_err = "rate-limited"
            else:
                print(f"[Groq] {model}: HTTP {resp.status_code}: {resp.text[:100]}")
                last_err = f"HTTP {resp.status_code}"
        except RuntimeError:
            raise
        except Exception as e:
            print(f"[Groq] {model}: {e}")
            last_err = str(e)
    raise RuntimeError(f"All Groq models failed — {last_err}")


# ---------------------------------------------------------------------------
# DuckDuckGo web search helper
# Uses DuckDuckGo Lite (HTML) parsed via HTMLParser — no impersonation needed.
# Falls back to duckduckgo_search package or langchain tool if available.
# ---------------------------------------------------------------------------

from html.parser import HTMLParser as _HTMLParser


class _DDGLiteParser(_HTMLParser):
    """Minimal HTML parser for DuckDuckGo Lite search results."""

    def __init__(self):
        super().__init__()
        self.results: list = []
        self._in_link    = False
        self._in_snippet = False
        self._current: dict = {}

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "a" and a.get("class", "") == "result-link":
            self._in_link = True
            self._current = {"title": "", "snippet": "", "url": a.get("href", "")}
        if tag == "td" and a.get("class", "") == "result-snippet":
            self._in_snippet = True

    def handle_endtag(self, tag):
        if tag == "a" and self._in_link:
            self._in_link = False
        if tag == "td" and self._in_snippet:
            self._in_snippet = False
            if self._current.get("title"):
                self.results.append(dict(self._current))
                self._current = {}

    def handle_data(self, data):
        if self._in_link:
            self._current["title"] = self._current.get("title", "") + data
        if self._in_snippet:
            self._current["snippet"] = self._current.get("snippet", "") + data


def _web_search(query: str, max_results: int = 5) -> str:
    """
    Search DuckDuckGo and return a combined text of results.

    Strategy (tries in order until one works):
      1. DuckDuckGo Lite HTML via primp.Client() — no browser impersonation needed
      2. DuckDuckGo Lite HTML via requests — plain HTTPS fallback
      3. duckduckgo_search package (DDGS) — if the package version supports it
      4. langchain DuckDuckGoSearchRun — last resort
    """

    def _ddg_lite(http_client) -> str:
        """Parse DDG Lite HTML results using the given HTTP client."""
        resp = http_client.post(
            "https://lite.duckduckgo.com/lite/",
            data={"q": query, "s": "0", "kl": "us-en"},
        )
        if hasattr(resp, "text"):
            html = resp.text
        else:
            html = resp.content.decode("utf-8", errors="replace")

        parser = _DDGLiteParser()
        parser.feed(html)

        snippets = []
        for r in parser.results[:max_results]:
            title   = r.get("title", "").strip()
            snippet = r.get("snippet", "").strip()
            if title or snippet:
                snippets.append(f"**{title}**\n{snippet}")

        return "\n\n".join(snippets)

    # --- Strategy 1: primp (already installed, works without impersonation) ---
    try:
        import primp
        client = primp.Client()
        result = _ddg_lite(client)
        if result.strip():
            print(f"[WebSearch/primp] ✅ Got {len(result)} chars")
            return result
    except Exception as e:
        print(f"[WebSearch/primp] {e}")

    # --- Strategy 2: plain requests ---
    try:
        import requests as _requests
        session = _requests.Session()
        session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        })
        result = _ddg_lite(session)
        if result.strip():
            print(f"[WebSearch/requests] ✅ Got {len(result)} chars")
            return result
    except Exception as e:
        print(f"[WebSearch/requests] {e}")

    # --- Strategy 3: duckduckgo_search package ---
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            items = list(ddgs.text(query, max_results=max_results))
        if items:
            parts = [f"**{r.get('title','')}**\n{r.get('body','')}" for r in items]
            result = "\n\n".join(parts)
            print(f"[WebSearch/DDGS] ✅ Got {len(result)} chars")
            return result
    except Exception as e:
        print(f"[WebSearch/DDGS] {e}")

    # --- Strategy 4: langchain DuckDuckGoSearchRun ---
    try:
        from langchain_community.tools import DuckDuckGoSearchRun
        result = DuckDuckGoSearchRun().run(query)
        if result:
            print(f"[WebSearch/langchain] ✅ Got {len(result)} chars")
            return result
    except Exception as e:
        print(f"[WebSearch/langchain] {e}")

    print("[WebSearch] ❌ All search strategies failed")
    return ""


# ---------------------------------------------------------------------------
# Agent State
# ---------------------------------------------------------------------------
class AgentState(TypedDict):
    # Persisted chat history (LangGraph managed)
    messages: Annotated[list[BaseMessage], add_messages]

    # Routing & context fields (reset each turn)
    user_query:     str    # latest user message text
    thread_id:      str    # current thread id
    rag_context:    str    # document context (empty if not found)
    rag_found:      bool   # True if RAG returned useful context
    llm_answer:     str    # answer generated by LLM node
    llm_confident:  bool   # True if LLM answered confidently
    web_results:    str    # raw DuckDuckGo results
    final_answer:   str    # answer going back to user
    tier_used:      str    # "rag" | "llm" | "web" | "failed"


# ---------------------------------------------------------------------------
# NODE 1 — RAG Retrieval
# Tries FAISS + Knowledge Graph. Sets rag_context and rag_found.
# ---------------------------------------------------------------------------
def rag_node(state: AgentState, config: RunnableConfig) -> dict:
    """
    Tier 1: Try to find the answer in the uploaded document.
    Sets rag_context (full text chunks) and rag_found (bool).
    """
    thread_id = config.get("configurable", {}).get("thread_id", "default")

    # Extract latest user message
    user_query = ""
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            user_query = msg.content
            break

    print(f"\n{'='*60}")
    print(f"[Agent] New query: '{user_query[:80]}'")
    print(f"[Agent] Thread: {thread_id}")

    if not user_query.strip():
        return {
            "user_query":  user_query,
            "thread_id":   thread_id,
            "rag_context": "",
            "rag_found":   False,
        }

    # Check if document is uploaded for this thread
    if not graph_rag_engine.has_document(thread_id):
        print("[Tier1/RAG] No document uploaded for this thread → skip to LLM")
        return {
            "user_query":  user_query,
            "thread_id":   thread_id,
            "rag_context": "",
            "rag_found":   False,
        }

    # Run hybrid retrieval (FAISS + Knowledge Graph)
    try:
        rag = graph_rag_engine.graph_enhanced_retrieval(user_query, thread_id)
        ctx = rag.get("context", "").strip()
        if ctx:
            print(f"[Tier1/RAG] ✅ Context found ({len(ctx)} chars)")
            meta   = graph_rag_engine.get_metadata(thread_id)
            return {
                "user_query":  user_query,
                "thread_id":   thread_id,
                "rag_context": ctx,
                "rag_found":   True,
            }
        else:
            print("[Tier1/RAG] ❌ Document exists but no relevant content found → LLM")
            return {
                "user_query":  user_query,
                "thread_id":   thread_id,
                "rag_context": "",
                "rag_found":   False,
            }
    except Exception as e:
        print(f"[Tier1/RAG] Error: {e} → fallback to LLM")
        return {
            "user_query":  user_query,
            "thread_id":   thread_id,
            "rag_context": "",
            "rag_found":   False,
        }


# ---------------------------------------------------------------------------
# NODE 2 — LLM Direct Answer
# Tries to answer from LLM knowledge. Sets llm_answer and llm_confident.
# ---------------------------------------------------------------------------

# Phrases that indicate the LLM doesn't have current/enough information
_UNCERTAINTY_PHRASES = [
    "i don't have", "i do not have", "my knowledge cutoff",
    "as of my training", "i'm not sure", "i cannot confirm",
    "i cannot provide current", "i lack real-time", "i don't know",
    "no information available", "i cannot access", "i'm unable to verify",
    "my training data", "latest information", "current data",
    "real-time", "up-to-date", "as of now", "recent events",
]


def llm_node(state: AgentState, config: RunnableConfig) -> dict:
    """
    Tier 2: Ask the LLM to answer from its own knowledge.
    If the LLM says it doesn't know / needs current data → llm_confident=False.
    """
    query = state.get("user_query", "")
    print("[Tier2/LLM] Asking LLM directly...")

    system = (
        "You are a knowledgeable AI assistant. Answer the user's question from your training knowledge.\n"
        "If the question is about very recent events (after your training cutoff), or requires "
        "real-time / live data, start your answer with the phrase: "
        "'I don't have current information about this.'\n"
        "Otherwise, give a clear and helpful answer."
    )

    try:
        answer = _groq(query, system_prompt=system, max_tokens=800)

        # Check if LLM expressed uncertainty
        answer_lower = answer.lower()
        uncertain = any(phrase in answer_lower for phrase in _UNCERTAINTY_PHRASES)

        if uncertain:
            print("[Tier2/LLM] ⚠️ LLM uncertain → routing to web search")
            return {
                "llm_answer":    answer,
                "llm_confident": False,
            }
        else:
            print(f"[Tier2/LLM] ✅ LLM confident answer ({len(answer)} chars)")
            return {
                "llm_answer":    answer,
                "llm_confident": True,
            }

    except Exception as e:
        print(f"[Tier2/LLM] ❌ Error: {e} → trying web search")
        return {
            "llm_answer":    "",
            "llm_confident": False,
        }


# ---------------------------------------------------------------------------
# NODE 3 — Web Search (DuckDuckGo)
# Fetches web results and uses LLM to summarize.
# ---------------------------------------------------------------------------
def web_node(state: AgentState, config: RunnableConfig) -> dict:
    """
    Tier 3: Search the web with DuckDuckGo and summarize results with LLM.
    """
    query = state.get("user_query", "")
    print(f"[Tier3/Web] 🌐 Searching web for: '{query[:60]}'")

    web_raw = _web_search(query)

    if not web_raw.strip():
        print("[Tier3/Web] ❌ No web results found")
        return {
            "web_results": "",
            "final_answer": (
                "I couldn't find an answer in the document, from my knowledge, "
                "or on the web. Please try rephrasing your question."
            ),
            "tier_used": "failed",
        }

    print(f"[Tier3/Web] ✅ Got web results ({len(web_raw)} chars) → summarizing...")

    # Use LLM to summarize web results into a coherent answer
    system = (
        "You are a helpful assistant. Summarize the following web search results "
        "to answer the user's question. Be concise and accurate. "
        "Mention that the answer is based on web search results."
    )
    prompt = (
        f"User question: {query}\n\n"
        f"Web search results:\n{web_raw[:3000]}\n\n"
        "Please provide a clear, concise answer based on the search results above."
    )

    try:
        summary = _groq(prompt, system_prompt=system, max_tokens=600)
        return {
            "web_results":  web_raw,
            "final_answer": summary + "\n\n🌐 *Source: Web search (DuckDuckGo)*",
            "tier_used":    "web",
        }
    except Exception as e:
        print(f"[Tier3/Web] LLM summary failed: {e} — returning raw results")
        return {
            "web_results":  web_raw,
            "final_answer": f"Web search results:\n\n{web_raw[:1500]}\n\n🌐 *Source: Web search*",
            "tier_used":    "web",
        }


# ---------------------------------------------------------------------------
# NODE 4 — Generate Final Response
# Formats the answer (from RAG or LLM) and adds source note.
# ---------------------------------------------------------------------------
def respond_node(state: AgentState, config: RunnableConfig) -> dict:
    """
    Final node: format the answer and return it as an AIMessage.
    Called after RAG (if found) or after LLM (if confident).
    """
    rag_found   = state.get("rag_found", False)
    rag_context = state.get("rag_context", "")
    llm_answer  = state.get("llm_answer", "")
    tier        = state.get("tier_used", "")

    # If we already have a final_answer (from web_node), use it
    if state.get("final_answer"):
        answer = state["final_answer"]
        print(f"[Respond] Using pre-built answer (tier={state.get('tier_used')})")
    elif rag_found and rag_context:
        # Generate answer from RAG context using LLM
        query  = state.get("user_query", "")
        meta   = graph_rag_engine.get_metadata(state.get("thread_id", ""))
        fname  = meta.get("filename", "uploaded document")

        system = (
            "You are a helpful AI assistant. Answer the user's question using ONLY "
            "the provided document context. Be specific, accurate, and concise. "
            "If the context doesn't fully answer the question, say so clearly."
        )
        prompt = (
            f"Document context:\n{rag_context}\n\n"
            f"User question: {query}\n\n"
            "Answer based on the document context above:"
        )

        try:
            answer = _groq(prompt, system_prompt=system, max_tokens=800)
            answer += f"\n\n📄 *Source: '{fname}' (document)*"
            tier    = "rag"
        except Exception as e:
            answer = f"⚠️ Could not generate answer: {e}"
            tier   = "failed"

    elif llm_answer:
        answer = llm_answer
        tier   = "llm"
    else:
        answer = "I wasn't able to generate a response. Please try again."
        tier   = "failed"

    print(f"[Respond] ✅ Tier used: {tier.upper()} | Answer length: {len(answer)} chars")
    print(f"{'='*60}\n")

    return {
        "messages":     [AIMessage(content=answer)],
        "final_answer": answer,
        "tier_used":    tier,
    }


# ---------------------------------------------------------------------------
# Routing functions (conditional edges)
# ---------------------------------------------------------------------------

def route_after_rag(state: AgentState) -> str:
    """After RAG node: if context found → respond, else → llm."""
    if state.get("rag_found"):
        print("[Router] RAG found context → respond_node")
        return "respond"
    else:
        print("[Router] RAG empty → llm_node")
        return "llm"


def route_after_llm(state: AgentState) -> str:
    """After LLM node: if confident → respond, else → web search."""
    if state.get("llm_confident"):
        print("[Router] LLM confident → respond_node")
        return "respond"
    else:
        print("[Router] LLM uncertain → web_node")
        return "web"


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

conn         = None
checkpointer = None

if SqliteSaver is not None:
    try:
        db_path      = str(Path(__file__).parent / "graphrag_chatbot.db")
        conn         = sqlite3.connect(db_path, check_same_thread=False)
        checkpointer = SqliteSaver(conn=conn)
        print(f"[LangGraph] SQLite checkpointer: {db_path}")
    except Exception as e:
        print(f"[LangGraph] SQLite failed ({e}), using MemorySaver")

if checkpointer is None:
    from langgraph.checkpoint.memory import MemorySaver
    conn         = None
    checkpointer = MemorySaver()
    print("[LangGraph] MemorySaver active")


# Build the graph
builder = StateGraph(AgentState)

# Add nodes
builder.add_node("rag",     rag_node)
builder.add_node("llm",     llm_node)
builder.add_node("web",     web_node)
builder.add_node("respond", respond_node)

# Add edges
builder.add_edge(START, "rag")                             # always start with RAG

builder.add_conditional_edges(                             # after RAG → route
    "rag",
    route_after_rag,
    {"respond": "respond", "llm": "llm"},
)

builder.add_conditional_edges(                             # after LLM → route
    "llm",
    route_after_llm,
    {"respond": "respond", "web": "web"},
)

builder.add_edge("web",     "respond")                     # web always → respond
builder.add_edge("respond", END)                           # respond → END

# Compile
chatbot = builder.compile(checkpointer=checkpointer)
print("[LangGraph] 3-Tier Agent graph compiled ✅")
print("  Flow: RAG → (found?) → LLM → (confident?) → Web → Respond")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def retrieve_all_threads() -> list:
    """Return all thread IDs from the LangGraph checkpointer."""
    try:
        threads = set()
        for checkpoint in checkpointer.list(None):
            cfg = getattr(checkpoint, "config", {})
            if isinstance(cfg, dict):
                tid = cfg.get("configurable", {}).get("thread_id")
                if tid:
                    threads.add(str(tid))
        return list(threads)
    except Exception:
        if conn is not None:
            try:
                rows = conn.execute(
                    "SELECT DISTINCT thread_id FROM checkpoints"
                ).fetchall()
                return [str(r[0]) for r in rows]
            except Exception:
                pass
        return []


def get_graph_rag_engine() -> GraphRAGEngine:
    """Return the shared GraphRAGEngine instance."""
    return graph_rag_engine
