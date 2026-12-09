# 🧠 GraphRAG Agentic Knowledge Graph Retrieval System

A production-ready, full-stack AI chatbot powered by a **hybrid GraphRAG pipeline** (Knowledge Graph + Vector Search) with a **3-tier agentic fallback system** built using **LangGraph**, **FastAPI**, and **React + Tailwind CSS**.

> Built and battle-tested with real-world constraints: no HuggingFace inference API access, DNS restrictions, Groq reasoning model quirks, and DuckDuckGo package incompatibilities — all solved.

---

## 🌟 What This Project Does

This chatbot answers user questions from **three knowledge sources**, in order:

1. **📄 Uploaded PDF Document** — via hybrid GraphRAG (FAISS vector search + Knowledge Graph BFS traversal)
2. **🧠 LLM Knowledge** — Groq's `openai/gpt-oss-120b` answers from its own training data
3. **🌐 Live Web Search** — DuckDuckGo search (via `primp` HTTP client, no API key needed)

Every question always gets an answer. The system automatically decides which source to use.

---

## 💡 Why GraphRAG Instead of Regular RAG?

Standard Vector RAG splits documents into chunks and finds them by cosine similarity. It **fails** when the answer spans multiple disconnected sections.

> **Example:** In a 1,000-page corporate manual, user asks:
> *"If I resign, what happens to my unvested stocks, and who authorizes it?"*
>
> - Page 10 → Resignation policy
> - Page 200 → Stock vesting schedule
> - Page 450 → Executive approval hierarchy
>
> ❌ **Standard RAG** retrieves isolated chunks and misses the connection.
>
> ✅ **GraphRAG** builds a Knowledge Graph: `Resignation → Stock Vesting → Approval Authority`
> then runs a **2-hop BFS traversal** to connect all relevant sections into one coherent answer.

---

## 🔄 3-Tier Answer Flow (LangGraph Agent)

```
User Question
      │
      ▼
┌─────────────────────────────────────┐
│  TIER 1: GraphRAG Document Search   │
│  FAISS vector search +              │
│  FalkorDB graph BFS                 │
└─────────────┬───────────────────────┘
              │  Context found?
        YES ──┘  → LLM generates answer from document context
              │
              NO
              ▼
┌─────────────────────────────────────┐
│  TIER 2: LLM Direct Knowledge       │
│  Groq openai/gpt-oss-120b           │
│  answers from training data         │
└─────────────┬───────────────────────┘
              │  LLM confident?
        YES ──┘  → Return LLM answer
              │
              NO (recent events / real-time data needed)
              ▼
┌─────────────────────────────────────┐
│  TIER 3: DuckDuckGo Web Search      │
│  primp HTTP client → DDG Lite HTML  │
│  LLM summarizes web results         │
└─────────────┬───────────────────────┘
              │
              ▼
        ✅ Final Answer Returned
```

---

## 🏗️ Architecture

### How Routing Works (LangGraph StateGraph)

There is **no single "decider agent"** — the routing is handled by **LangGraph conditional edges** and two routing functions:

```python
# After RAG node:
def route_after_rag(state) -> str:
    return "respond" if state["rag_found"] else "llm"

# After LLM node:
def route_after_llm(state) -> str:
    return "respond" if state["llm_confident"] else "web"
```

The LLM signals uncertainty by using phrases like *"I don't have current information"*, *"my knowledge cutoff"*, or *"real-time data"* — which the system detects to trigger web search.

This is a **deterministic graph routing** pattern — more reliable than a ReAct agent because:

- Always predictable (RAG → LLM → Web, in that order)
- No extra LLM calls just for routing
- No infinite loop risk
- Easy to debug

### Why FalkorDB?

FalkorDB is used as the primary Knowledge Graph store for this project:

- **Graph is persistent** — no rebuild after server restart, the graph stays saved in FalkorDB
- **Cypher queries make traversal fast** — even on large, multi-page documents, 2-hop traversal stays fast
- **System scales easily** — built for real-world, multi-page PDFs, not just small demos
- **Relationships are first-class** — we do not just store chunks, we store how entities are connected
- **No in-memory rebuild** — FAISS + Knowledge Graph are rebuilt from Cloudinary on startup, but FalkorDB graph persists separately

### Storage Architecture

```
PDF Files       → Cloudinary (persistent cloud, survives server restarts)
Knowledge Graph → FalkorDB (persistent graph store)
Vector Store    → FAISS (rebuilt from Cloudinary on startup)
Chat History    → SQLite (graphrag_chatbot_data.db)
LangGraph State → SQLite checkpointer (graphrag_chatbot.db)
Index File      → cloudinary_index.json (thread_id → Cloudinary URL mapping)
```

### Auto-Reload on Restart

When the server restarts, it reads `cloudinary_index.json`, downloads all PDFs from Cloudinary, and rebuilds FAISS + Knowledge Graph automatically — **no manual re-upload needed**.

---

## 📁 Project Structure

```
GraphRAG Agentic Knowledge Graph Retrieval System/
│
├── backend/
│   ├── api_server.py           # FastAPI REST API — all endpoints
│   ├── graphrag_engine.py      # Core Engine: FAISS + Graph + Cloudinary
│   ├── langgraph_graphrag.py   # LangGraph 3-tier agent (4 nodes + routing)
│   ├── database.py             # SQLite persistence (threads + messages)
│   ├── dns_patch.py            # Cloudflare DoH DNS fix (1.1.1.1 / 1.0.0.1)
│   └── __init__.py
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx                        # Main layout
│   │   ├── api.js                         # API client
│   │   └── components/
│   │       ├── Sidebar.jsx                # Thread list + PDF stats
│   │       ├── ChatWindow.jsx             # Chat interface
│   │       ├── MessageBubble.jsx          # Markdown + source badges
│   │       ├── PdfUploader.jsx            # Drag-and-drop upload modal
│   │       └── KnowledgeGraphViz.jsx      # Interactive force-directed graph
│   ├── package.json
│   └── vite.config.js                     # Proxies /api → localhost:8000
│
├── .env                        # API keys (Groq, Cloudinary, FalkorDB)
├── requirements.txt            # Python dependencies
└── README.md
```

---

## 🛠️ Tech Stack

| Layer | Technology | Notes |
|-------|-----------|-------|
| **LLM** | Groq `openai/gpt-oss-120b` | Reasoning model — via direct REST API |
| **LLM Fallback** | Groq `openai/gpt-oss-20b` | Auto-fallback if primary is rate-limited |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` | Runs locally, no API key needed |
| **Vector Search** | FAISS (`faiss-cpu`) | In-memory, rebuilt on startup |
| **Knowledge Graph** | FalkorDB | Persistent graph store, Cypher queries |
| **PDF Storage** | Cloudinary | Persistent, survives restarts |
| **Agent Framework** | LangGraph StateGraph | 4 nodes + conditional edges |
| **Chat Persistence** | SQLite | Custom DB + LangGraph checkpointer |
| **Web Search** | DuckDuckGo Lite via `primp` | No API key, no impersonation needed |
| **DNS Fix** | Cloudflare DoH (1.1.1.1) | Bypasses ISP DNS restrictions |
| **Backend** | FastAPI + Uvicorn | Python 3.11 |
| **Frontend** | React 18 + Vite + Tailwind CSS | Dev server on port 5173 |

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.11** (recommended — tested on 3.11.9)
- **Node.js 18+**
- A **Groq API key** — free at [console.groq.com](https://console.groq.com)
- A **Cloudinary account** — free tier works — [cloudinary.com](https://cloudinary.com)

---

### Step 1 — Clone & Set Up Environment

```powershell
# Navigate to the project directory
cd "GraphRAG Agentic Knowledge Graph Retrieval System"

# Create a virtual environment
python -m venv venv

# Activate it (Windows)
.\venv\Scripts\Activate

# Activate it (macOS / Linux)
source venv/bin/activate

# Install Python dependencies
pip install -r requirements.txt
```

---

### Step 2 — Configure `.env`

Create or edit the `.env` file in the project root:

```env
# ── Groq LLM (Required) ────────────────────────────────────────────────────
GROQ_API_KEY=your_groq_api_key_here

# ── HuggingFace (for embeddings metadata — not used for inference) ─────────
HUGGINGFACEHUB_API_TOKEN=your_hf_token_here
HF_TOKEN=your_hf_token_here

# ── Cloudinary PDF Storage (Required for persistence) ──────────────────────
CLOUDINARY_CLOUD_NAME=your_cloud_name
CLOUDINARY_API_KEY=your_cloudinary_api_key
CLOUDINARY_API_SECRET=your_cloudinary_api_secret

# ── FalkorDB (Required) ────────────────────────────────────────────────────
FALKORDB_HOST=your_falkordb_host
FALKORDB_PORT=6379
FALKORDB_USERNAME=
FALKORDB_PASSWORD=your_falkordb_password
FALKORDB_SSL=true
```

> **Get Groq API key:** Go to [console.groq.com](https://console.groq.com) → API Keys → Create key (free)
> **Get Cloudinary credentials:** Go to [cloudinary.com](https://cloudinary.com) → Dashboard → Cloud name, API Key, API Secret

---

### Step 3 — Start the Backend

Open **Terminal 1** and run these exact commands:

```powershell
cd "c:\Users\hk102\OneDrive\Desktop\GraphRAG Agentic Knowledge Graph Retrieval System"
.\venv\Scripts\python.exe backend/api_server.py
```

**Expected startup output:**
```
[DNS] Patch active — using Cloudflare 1.1.1.1 / 1.0.0.1 for external hostnames
[GraphRAGEngine] Loading sentence-transformers embeddings...
[GraphRAGEngine] Embeddings ready.
[Cloudinary] Configured for cloud: your_cloud_name
[FalkorDB] Connected.
[Cloudinary] No previously uploaded PDFs found. Starting fresh.
[LangGraph] SQLite checkpointer: ...graphrag_chatbot.db
[LangGraph] 3-Tier Agent graph compiled ✅
  Flow: RAG → (found?) → LLM → (confident?) → Web → Respond
INFO:     Uvicorn running on http://0.0.0.0:8000
```

Backend is live at: **`http://localhost:8000`**
Swagger API docs: **`http://localhost:8000/docs`**

> ⚠️ **Always use `.\venv\Scripts\python.exe`** — not plain `python`. Plain `python` may point to the wrong Python version and break AI libraries.

---

### Step 4 — Start the Frontend

Open **Terminal 2** (keep Terminal 1 running) and run:

```powershell
cd "c:\Users\hk102\OneDrive\Desktop\GraphRAG Agentic Knowledge Graph Retrieval System\frontend"
npm run dev
```

> Run `npm install` first if you haven't installed dependencies yet:
> ```powershell
> cd "c:\Users\hk102\OneDrive\Desktop\GraphRAG Agentic Knowledge Graph Retrieval System\frontend"
> npm install
> npm run dev
> ```

Frontend is live at: **`http://localhost:5173`**

> ⚠️ **Start the backend first**, then the frontend. If the backend is not running, API calls will fail.

---

### ✅ Quick Start Summary (copy-paste ready)

**Terminal 1 — Backend:**
```powershell
cd "c:\Users\hk102\OneDrive\Desktop\GraphRAG Agentic Knowledge Graph Retrieval System"
.\venv\Scripts\python.exe backend/api_server.py
```

**Terminal 2 — Frontend:**
```powershell
cd "c:\Users\hk102\OneDrive\Desktop\GraphRAG Agentic Knowledge Graph Retrieval System\frontend"
npm run dev
```

**Then open in browser:** `http://localhost:5173`

---

## 📖 How to Use

1. Open **`http://localhost:5173`** in your browser
2. Click **"+ New Chat"** to create a conversation
3. Click **"Upload PDF"** (top-right) → drag-and-drop or select a PDF file
   - PDF is uploaded to Cloudinary ✅
   - Entities and relationships extracted via Groq LLM ✅
   - FAISS vector index built ✅
   - Knowledge Graph (FalkorDB) populated ✅
4. **Ask questions** in the chat:
   - Questions about the PDF → answered from document (Tier 1)
   - General knowledge questions → answered by LLM (Tier 2)
   - Recent events / live data → web search result (Tier 3)
5. Click **"Graph"** (top-right) → view the interactive Knowledge Graph visualization

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Health check |
| `GET` | `/api/threads` | List all conversation threads |
| `POST` | `/api/threads/new` | Create a new thread |
| `DELETE` | `/api/threads/{thread_id}` | Delete a thread and its messages |
| `PUT` | `/api/threads/{thread_id}/rename` | Rename a thread |
| `GET` | `/api/threads/{thread_id}` | Get thread metadata |
| `GET` | `/api/threads/{thread_id}/messages` | Get full chat history |
| `POST` | `/api/chat` | Send a message, get AI response |
| `POST` | `/api/upload-pdf` | Upload and ingest a PDF |
| `GET` | `/api/graph/{thread_id}` | Knowledge graph data for visualization |
| `GET` | `/docs` | Interactive Swagger UI |

---

## 🔧 Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError` | Activate venv: `.\venv\Scripts\Activate` |
| Backend won't start | Use `.\venv\Scripts\python.exe`, not plain `python` |
| Groq API 401 error | Check `GROQ_API_KEY` in `.env` |
| Groq returns empty answer | Already fixed — `max_tokens=2048` handles reasoning model token budget |
| DuckDuckGo not working | Already fixed — uses `primp.Client()` via DDG Lite HTML (no impersonation) |
| DNS resolution fails | Already fixed — `dns_patch.py` uses Cloudflare DoH (1.1.1.1) |
| FalkorDB connection error | Check FalkorDB credentials in `.env` |
| PDF upload fails | Check Cloudinary credentials in `.env` |
| Chat returns "failed" | Restart backend — check terminal for error details |
| Frontend blank page | Ensure backend is running on port 8000 before starting frontend |

---

## 🧩 Key Engineering Decisions

### Why LangGraph over a ReAct Agent?

A **ReAct Agent** lets the LLM dynamically choose which tool to call. We chose **LangGraph StateGraph** (deterministic graph routing) instead because:

- **Predictable** — routing order is always RAG → LLM → Web
- **Cost-efficient** — no extra LLM API calls just for routing decisions
- **No infinite loops** — bounded graph, always terminates
- **Debuggable** — terminal logs show exactly which tier was used

### Why Groq instead of HuggingFace?

HuggingFace Inference API (`api-inference.huggingface.co`) requires network access that may be blocked by ISPs. Groq provides:

- Faster inference (specialized hardware)
- OpenAI-compatible API (simple `requests` call)
- Free tier available
- Models: `openai/gpt-oss-120b` (primary), `openai/gpt-oss-20b` (fallback)

### Why `dns_patch.py`?

On some networks, DNS resolvers block external hostnames like `api.groq.com`. The patch uses **Cloudflare DNS-over-HTTPS** (accessed by IP `1.1.1.1`, bypassing DNS entirely) to resolve hostnames — Python's equivalent of Node.js `dns.setServers(['1.1.1.1', '1.0.0.1'])`.

### Why `primp` for DuckDuckGo?

`duckduckgo_search` v7.x requires browser impersonation strings (`chrome_117`, `safari_18`) that are incompatible with `primp` v2.x. Instead, we directly query **DuckDuckGo Lite** (`https://lite.duckduckgo.com/lite/`) via `primp.Client()` without any impersonation, parse the HTML results, and return structured snippets — no package version conflicts, no API key.

### Why SQLite for Persistence?

Two SQLite databases:

- `graphrag_chatbot_data.db` — custom tables for `threads` and `messages` (chat history)
- `graphrag_chatbot.db` — LangGraph checkpointer (agent state per thread)

This ensures full conversation persistence across server restarts.

---

## 📊 LangGraph Agent — Node Details

```
AgentState (shared TypedDict):
  messages       → full chat history (LangGraph managed)
  user_query     → current user question
  thread_id      → current conversation thread
  rag_context    → document chunks found
  rag_found      → bool: did RAG find something?
  llm_answer     → LLM's direct answer
  llm_confident  → bool: is LLM confident?
  web_results    → raw DuckDuckGo results
  final_answer   → answer to return to user
  tier_used      → "rag" | "llm" | "web" | "failed"
```

| Node | Responsibility |
|------|---------------|
| `rag_node` | Runs FAISS vector search + graph BFS. Sets `rag_context`, `rag_found` |
| `llm_node` | Calls Groq LLM. Detects uncertainty phrases. Sets `llm_answer`, `llm_confident` |
| `web_node` | Runs DuckDuckGo search. Calls LLM to summarize results. Sets `final_answer` |
| `respond_node` | Formats final answer. Adds source attribution (📄 document / 🧠 LLM / 🌐 web) |

---

## 🔑 Environment Variables Reference

| Variable | Required | Description |
|----------|----------|-------------|
| `GROQ_API_KEY` | ✅ Yes | Groq API key for LLM calls |
| `CLOUDINARY_CLOUD_NAME` | ✅ Yes | Cloudinary cloud name |
| `CLOUDINARY_API_KEY` | ✅ Yes | Cloudinary API key |
| `CLOUDINARY_API_SECRET` | ✅ Yes | Cloudinary API secret |
| `HUGGINGFACEHUB_API_TOKEN` | Optional | HF token (not used for inference) |
| `FALKORDB_HOST` | ✅ Yes | FalkorDB host |
| `FALKORDB_PORT` | ✅ Yes | FalkorDB port (default: 6379) |
| `FALKORDB_PASSWORD` | ✅ Yes | FalkorDB password |
| `FALKORDB_SSL` | ✅ Yes | Use SSL for FalkorDB (true/false) |

---

*Built with ❤️ using LangGraph + FastAPI + React*
