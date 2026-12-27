"""
GraphRAG Engine — FalkorDB Knowledge Graph + FAISS Vector Store + Cloudinary PDF Storage

Storage Architecture:
  • PDF Files        → Cloudinary (persistent cloud storage, survives restarts)
  • Knowledge Graph  → FalkorDB (Redis graph DB, persistent cloud/local)
  • Vector Store     → FAISS (rebuilt from Cloudinary on restart)
  • Index File       → cloudinary_index.json (thread_id → Cloudinary URL mapping)

Restart Recovery Flow:
  1. __init__ reads cloudinary_index.json
  2. For each thread_id → downloads PDF bytes from Cloudinary
  3. Rebuilds FAISS vector store + FalkorDB graph automatically
  4. No manual re-upload needed!

FalkorDB Node schema:
    (:Entity {name, type, description, chunk_indices})

FalkorDB Relationship schema:
    (:Entity)-[:RELATED {relation}]->(:Entity)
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
import io
import re
import json
import time
import socket
import tempfile
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Any

import requests
from dotenv import load_dotenv

try:
    from falkordb import FalkorDB
    _FALKORDB_AVAILABLE = True
except ImportError:
    _FALKORDB_AVAILABLE = False
    FalkorDB = None

try:
    import cloudinary
    import cloudinary.uploader
    import cloudinary.api
    _CLOUDINARY_AVAILABLE = True
except ImportError:
    _CLOUDINARY_AVAILABLE = False

from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

# ---------------------------------------------------------------------------
# FastEmbed ONNX Embeddings (lightweight local ONNX, 384-dim, <512 MB RAM)
# ---------------------------------------------------------------------------
class FastEmbedEmbeddings(Embeddings):
    """Lightweight local ONNX embeddings via FastEmbed (no PyTorch, no API key)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            os.environ.setdefault("OMP_NUM_THREADS", "1")
            os.environ.setdefault("MKL_NUM_THREADS", "1")
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            from fastembed import TextEmbedding

            print(f"[FastEmbed] Loading ONNX model '{self.model_name}' (threads=1)...")
            self._model = TextEmbedding(model_name=self.model_name, threads=1)
            print("[FastEmbed] ONNX model ready.")
        return self._model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        model = self._get_model()
        return [list(map(float, v)) for v in model.embed(texts, batch_size=16)]

    def embed_query(self, text: str) -> List[float]:
        model = self._get_model()
        return list(map(float, next(iter(model.embed([text])))))

# ---------------------------------------------------------------------------
# Groq LLM caller (used for entity extraction — OpenAI-compatible API)
# ---------------------------------------------------------------------------
_GROQ_URL    = "https://api.groq.com/openai/v1/chat/completions"
_GROQ_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]

def _groq_call(prompt: str, max_tokens: int = 1024) -> str:
    """
    Call Groq API directly. Returns generated text or raises RuntimeError.

    NOTE: openai/gpt-oss-120b is a REASONING model — it uses internal
    reasoning tokens. max_tokens must be high enough for reasoning + answer.
    Falls back to 'reasoning' field if 'content' is empty.
    """
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set in .env")
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    for model in _GROQ_MODELS:
        try:
            resp = requests.post(
                _GROQ_URL,
                headers=headers,
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "temperature": 0.1,
                },
                timeout=90,
            )
            if resp.status_code == 200:
                choice = resp.json()["choices"][0]
                msg    = choice.get("message", {})
                text   = (msg.get("content") or "").strip()

                # Reasoning model fallback
                if not text:
                    text = (msg.get("reasoning") or "").strip()

                if text:
                    return text

                # Hit token limit — log and continue to next model
                if choice.get("finish_reason") == "length":
                    print(f"[Groq entity] {model}: hit token limit, trying next model")
                    continue

            elif resp.status_code == 401:
                raise RuntimeError("401 Unauthorized — GROQ_API_KEY invalid")
        except RuntimeError:
            raise
        except Exception as e:
            print(f"[Groq entity] {model}: {e}")
    raise RuntimeError("All Groq models failed for entity extraction")


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# JSON index file: stores {thread_id: {url, public_id, filename, ...}}
_INDEX_FILE = Path(__file__).parent / "cloudinary_index.json"


# ---------------------------------------------------------------------------
# Helper — sanitize thread_id for FalkorDB graph name
# ---------------------------------------------------------------------------

def _graph_name(thread_id: str) -> str:
    """Convert thread_id to a valid FalkorDB graph name."""
    return "graphrag_" + thread_id.replace("-", "_").replace(" ", "_")


# ---------------------------------------------------------------------------
# GraphRAG Engine
# ---------------------------------------------------------------------------

class GraphRAGEngine:
    """
    Core GraphRAG engine: Cloudinary PDF storage + FAISS vector search + Graph retrieval.

    Per-thread storage:
      - Cloudinary      : PDF bytes (persistent, survives restarts)
      - FAISS           : vector store (rebuilt on startup from Cloudinary)
      - FalkorDB        : knowledge graph (persistent graph database)
      - JSON index file : thread_id → Cloudinary URL mapping
    """

    def __init__(self):
        """Initialize all components. Embeddings are lazy-loaded on first PDF use for fast startup."""
        load_dotenv()

        # --- Embeddings (lazy-loaded on first use so server binds port immediately) ---
        self._embeddings = None

        # --- Cloudinary configuration ---
        self._cloudinary_ok = False
        if _CLOUDINARY_AVAILABLE:
            cld_name   = os.getenv("CLOUDINARY_CLOUD_NAME", "")
            cld_key    = os.getenv("CLOUDINARY_API_KEY", "")
            cld_secret = os.getenv("CLOUDINARY_API_SECRET", "")
            if cld_name and cld_key and cld_secret:
                cloudinary.config(
                    cloud_name=cld_name,
                    api_key=cld_key,
                    api_secret=cld_secret,
                    secure=True,
                )
                self._cloudinary_ok = True
                print(f"[Cloudinary] Configured for cloud: {cld_name}")
            else:
                print("[Cloudinary] WARNING: Missing credentials in .env — PDF persistence disabled.")
        else:
            print("[Cloudinary] WARNING: `cloudinary` package not installed — PDF persistence disabled.")

        # --- FalkorDB diagnostics & connection (5s timeout, max 2 retries) ---
        self.falkordb = None
        if _FALKORDB_AVAILABLE:
            falkor_host, falkor_port, falkor_ssl, _, _, mode_label = self._get_falkordb_config()
            self._run_falkordb_diagnostics(falkor_host, falkor_port, falkor_ssl, mode_label)
            self._connect_falkordb(max_retries=2)
        else:
            print("[FalkorDB] WARNING: `falkordb` package not installed.")

        # --- In-memory per-thread stores ---
        self._thread_vectorstores: Dict[str, FAISS]         = {}
        self._thread_chunks:       Dict[str, List[Document]] = {}
        self._thread_metadata:     Dict[str, dict]           = {}

        # --- Reload all threads from Cloudinary on startup ---
        self._reload_all_from_cloudinary()

    @property
    def embeddings(self):
        """Return shared embeddings instance (FastEmbed ONNX by default, or local sentence-transformers if USE_LOCAL_EMBEDDINGS=true)."""
        if self._embeddings is None:
            use_local = os.getenv("USE_LOCAL_EMBEDDINGS", "false").lower() in ("true", "1", "yes")
            if use_local:
                from langchain_huggingface import HuggingFaceEmbeddings
                print("[GraphRAGEngine] Loading local embeddings (USE_LOCAL_EMBEDDINGS=true)...")
                self._embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )
            else:
                print("[GraphRAGEngine] Initializing FastEmbed ONNX embeddings (lazy)...")
                self._embeddings = FastEmbedEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )
            print("[GraphRAGEngine] Embeddings ready.")
        return self._embeddings

    # -----------------------------------------------------------------------
    # Cloudinary Index helpers (persist thread → URL mapping to JSON)
    # -----------------------------------------------------------------------

    def _load_index(self) -> dict:
        """Load cloudinary_index.json → {thread_id: {url, public_id, filename, ...}}"""
        try:
            if _INDEX_FILE.exists():
                with open(_INDEX_FILE, "r", encoding="utf-8") as f:
                    return json.load(f)
        except Exception as e:
            print(f"[CloudinaryIndex] Failed to load index: {e}")
        return {}

    def _save_index(self, index: dict) -> None:
        """Save updated index dict to cloudinary_index.json."""
        try:
            with open(_INDEX_FILE, "w", encoding="utf-8") as f:
                json.dump(index, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"[CloudinaryIndex] Failed to save index: {e}")

    def _add_to_index(self, thread_id: str, entry: dict) -> None:
        """Add or update a thread entry in the index file."""
        index = self._load_index()
        index[thread_id] = entry
        self._save_index(index)

    def _remove_from_index(self, thread_id: str) -> None:
        """Remove a thread from the index (called when thread is cleared)."""
        index = self._load_index()
        if thread_id in index:
            del index[thread_id]
            self._save_index(index)

    # -----------------------------------------------------------------------
    # Cloudinary Upload / Download
    # -----------------------------------------------------------------------

    def _upload_to_cloudinary(
        self, file_bytes: bytes, filename: str, thread_id: str
    ) -> Optional[dict]:
        """
        Upload PDF bytes to Cloudinary.

        Returns:
            dict with 'url' and 'public_id', or None on failure.
        """
        if not self._cloudinary_ok:
            return None
        try:
            # Use a stable public_id so re-uploads overwrite the same file
            safe_tid = thread_id.replace("-", "_")[:40]
            safe_name = Path(filename).stem.replace(" ", "_")[:30]
            public_id = f"graphrag_pdfs/{safe_tid}_{safe_name}"

            result = cloudinary.uploader.upload(
                io.BytesIO(file_bytes),
                public_id=public_id,
                resource_type="raw",   # PDF is a raw (non-image) file
                overwrite=True,
                invalidate=True,
            )
            url = result.get("secure_url", "")
            print(f"[Cloudinary] Uploaded '{filename}' → {url}")
            return {"url": url, "public_id": result.get("public_id", public_id)}
        except Exception as e:
            print(f"[Cloudinary] Upload failed for '{filename}': {e}")
            return None

    def _download_from_cloudinary(self, url: str) -> Optional[bytes]:
        """
        Download PDF bytes from a Cloudinary URL.

        Returns:
            bytes of the PDF, or None on failure.
        """
        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            print(f"[Cloudinary] Downloaded {len(response.content):,} bytes from {url[:60]}...")
            return response.content
        except Exception as e:
            print(f"[Cloudinary] Download failed from {url[:60]}: {e}")
            return None

    # -----------------------------------------------------------------------
    # Startup — reload all threads from Cloudinary
    # -----------------------------------------------------------------------

    def _reload_all_from_cloudinary(self) -> None:
        """
        On startup: read cloudinary_index.json and rebuild FAISS + graph for each thread.
        This means PDFs don't need to be re-uploaded after a server restart.
        """
        if not self._cloudinary_ok:
            print("[Cloudinary] Skipping auto-reload (Cloudinary not configured).")
            return

        index = self._load_index()
        if not index:
            print("[Cloudinary] No previously uploaded PDFs found. Starting fresh.")
            return

        print(f"[Cloudinary] Found {len(index)} thread(s) in index. Reloading...")
        for thread_id, entry in index.items():
            url      = entry.get("url", "")
            filename = entry.get("filename", "document.pdf")
            if not url:
                continue
            print(f"[Cloudinary] Reloading thread '{thread_id}' from {url[:50]}...")
            file_bytes = self._download_from_cloudinary(url)
            if file_bytes is None:
                print(f"[Cloudinary] WARNING: Could not download PDF for thread '{thread_id}'. Skipping.")
                continue
            try:
                # Rebuild FAISS + graph (skip Cloudinary re-upload)
                self._build_stores(
                    file_bytes=file_bytes,
                    thread_id=thread_id,
                    filename=filename,
                    upload_to_cloudinary=False,   # Already stored — don't re-upload
                )
                print(f"[Cloudinary] Thread '{thread_id}' reloaded OK.")
            except Exception as e:
                print(f"[Cloudinary] WARNING: Reload failed for thread '{thread_id}': {e}")

    # -----------------------------------------------------------------------
    # PDF Ingestion (public entry point)
    # -----------------------------------------------------------------------

    def ingest_pdf(self, file_bytes: bytes, thread_id: str, filename: str = None) -> dict:
        """
        Ingest a PDF:
          1. Upload to Cloudinary (persistent storage)
          2. Save URL to cloudinary_index.json
          3. Build FAISS vector store from chunks
          4. Extract entities & relationships via LLM
          5. Write graph to FalkorDB
          6. Store everything in memory

        Returns:
            dict with filename, pages, chunks, entities, relationships, cloudinary_url
        """
        effective_filename = filename or "uploaded_document.pdf"
        return self._build_stores(
            file_bytes=file_bytes,
            thread_id=thread_id,
            filename=effective_filename,
            upload_to_cloudinary=True,
        )

    def _build_stores(
        self,
        file_bytes: bytes,
        thread_id: str,
        filename: str,
        upload_to_cloudinary: bool = True,
    ) -> dict:
        """
        Core PDF processing pipeline:
          - Loads PDF, splits chunks, builds FAISS, extracts entities, writes graph.
          - Optionally uploads PDF to Cloudinary and saves index entry.
        """
        cloudinary_url = None

        # --- Cloudinary upload (only on fresh ingest, not on reload) ---
        if upload_to_cloudinary and self._cloudinary_ok:
            cld_result = self._upload_to_cloudinary(file_bytes, filename, thread_id)
            if cld_result:
                cloudinary_url = cld_result["url"]
                # Persist to index immediately (before heavy processing)
                self._add_to_index(thread_id, {
                    "url":        cloudinary_url,
                    "public_id":  cld_result["public_id"],
                    "filename":   filename,
                    "file_hash":  hashlib.md5(file_bytes).hexdigest(),
                })
                print(f"[Cloudinary] Index saved for thread '{thread_id}'.")

        # --- Write PDF bytes to a temp file for PyPDFLoader ---
        tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
        try:
            tmp_file.write(file_bytes)
            tmp_file.close()
            tmp_path = tmp_file.name

            # 1. Load PDF pages
            loader = PyPDFLoader(tmp_path)
            pages  = loader.load()

            # 2. Split into chunks
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            chunks   = splitter.split_documents(pages)
            for i, chunk in enumerate(chunks):
                chunk.metadata["chunk_index"] = i

            # 3. Build FAISS vector store
            vectorstore = FAISS.from_documents(chunks, self.embeddings)

            # 4. Extract entities & relationships per chunk
            entity_map:        Dict[str, dict] = {}
            relationship_list: List[dict]       = []

            for i, chunk in enumerate(chunks):
                extraction = self._extract_entities_from_chunk(chunk.page_content, i)

                for entity in extraction.get("entities", []):
                    name = entity.get("name", "").strip()
                    if not name:
                        continue
                    if name in entity_map:
                        if i not in entity_map[name]["chunk_indices"]:
                            entity_map[name]["chunk_indices"].append(i)
                    else:
                        entity_map[name] = {
                            "type":          entity.get("type", "CONCEPT"),
                            "description":   entity.get("description", ""),
                            "chunk_indices": [i],
                        }

                for rel in extraction.get("relationships", []):
                    src = rel.get("source", "").strip()
                    tgt = rel.get("target", "").strip()
                    if not src or not tgt:
                        continue
                    for n in (src, tgt):
                        if n not in entity_map:
                            entity_map[n] = {"type": "CONCEPT", "description": "", "chunk_indices": [i]}
                        elif i not in entity_map[n]["chunk_indices"]:
                            entity_map[n]["chunk_indices"].append(i)
                    relationship_list.append({
                        "source":   src,
                        "target":   tgt,
                        "relation": rel.get("relation", "related_to"),
                    })

            # 5. Write graph to FalkorDB
            self._write_to_graph(thread_id, entity_map, relationship_list)

            # 6. Store in memory
            self._thread_vectorstores[thread_id] = vectorstore
            self._thread_chunks[thread_id]        = chunks
            self._thread_metadata[thread_id]      = {
                "filename":      filename,
                "pages":         len(pages),
                "chunks":        len(chunks),
                "entities":      len(entity_map),
                "relationships": len(relationship_list),
                "file_hash":     hashlib.md5(file_bytes).hexdigest(),
                "cloudinary_url": cloudinary_url or "",
            }

            result = {
                "filename":      filename,
                "pages":         len(pages),
                "chunks":        len(chunks),
                "entities":      len(entity_map),
                "relationships": len(relationship_list),
            }
            if cloudinary_url:
                result["cloudinary_url"] = cloudinary_url

            return result

        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

    # -----------------------------------------------------------------------
    # FalkorDB diagnostics & resilient connection
    # -----------------------------------------------------------------------

    @staticmethod
    def _get_falkordb_config() -> tuple:
        """
        Return (host, port, ssl, username, password, mode_label).
        If FALKORDB_HOST is empty or localhost/127.0.0.1, use embedded FalkorDB on 127.0.0.1:6379.
        Otherwise use FalkorDB Cloud from FALKORDB_* env vars.
        """
        raw_host = (os.getenv("FALKORDB_HOST") or "").strip()
        if raw_host in ("", "localhost", "127.0.0.1"):
            return ("127.0.0.1", 6379, False, None, None, "EMBEDDED")

        falkor_port     = int(os.getenv("FALKORDB_PORT", "6379"))
        falkor_ssl      = os.getenv("FALKORDB_SSL", "false").lower() in ("true", "1", "yes")
        falkor_username = os.getenv("FALKORDB_USERNAME", "") or None
        falkor_password = os.getenv("FALKORDB_PASSWORD") or None
        return (raw_host, falkor_port, falkor_ssl, falkor_username, falkor_password, "CLOUD")

    @staticmethod
    def _run_falkordb_diagnostics(host: str, port: int, ssl_enabled: bool, mode_label: str = "CLOUD") -> None:
        """Log FalkorDB mode + config (no password) and test DNS + TCP with and without dns_patch."""
        print(
            f"[FalkorDB Diag] Mode: {mode_label} | Config: FALKORDB_HOST={host} | "
            f"FALKORDB_PORT={port} | FALKORDB_SSL={ssl_enabled}"
        )

        # Retrieve original (unpatched) getaddrinfo if dns_patch is loaded
        orig_getaddrinfo = socket.getaddrinfo
        try:
            import dns_patch as _dp
            orig_getaddrinfo = getattr(_dp, "_original_getaddrinfo", socket.getaddrinfo)
        except ImportError:
            try:
                from backend import dns_patch as _dp
                orig_getaddrinfo = getattr(_dp, "_original_getaddrinfo", socket.getaddrinfo)
            except ImportError:
                pass

        for label, resolver_fn in (
            ("WITH DNS PATCH", socket.getaddrinfo),
            ("WITHOUT DNS PATCH", orig_getaddrinfo),
        ):
            resolved_ips: List[str] = []
            t_dns = time.perf_counter()
            try:
                infos = resolver_fn(host, port, 0, socket.SOCK_STREAM)
                dns_ms = (time.perf_counter() - t_dns) * 1000
                resolved_ips = list(dict.fromkeys(info[4][0] for info in infos if info and info[4]))
                print(
                    f"[FalkorDB Diag] [{label}] DNS OK: {host} -> {resolved_ips} "
                    f"({dns_ms:.1f} ms)"
                )
            except Exception as e:
                dns_ms = (time.perf_counter() - t_dns) * 1000
                print(
                    f"[FalkorDB Diag] [{label}] DNS FAILED ({dns_ms:.1f} ms): "
                    f"{type(e).__name__}: {e}"
                )
                continue

            # Raw TCP connect test (5s timeout) using first resolved IP
            target_ip = resolved_ips[0] if resolved_ips else host
            t_tcp = time.perf_counter()
            sock = None
            try:
                family = socket.AF_INET6 if ":" in target_ip else socket.AF_INET
                sock = socket.socket(family, socket.SOCK_STREAM)
                sock.settimeout(5.0)
                sock.connect((target_ip, port))
                tcp_ms = (time.perf_counter() - t_tcp) * 1000
                print(
                    f"[FalkorDB Diag] [{label}] TCP OK: {target_ip}:{port} "
                    f"({tcp_ms:.1f} ms)"
                )
            except Exception as e:
                tcp_ms = (time.perf_counter() - t_tcp) * 1000
                print(
                    f"[FalkorDB Diag] [{label}] TCP FAILED to {target_ip}:{port} "
                    f"({tcp_ms:.1f} ms): {type(e).__name__}: {e}"
                )
            finally:
                if sock is not None:
                    try:
                        sock.close()
                    except Exception:
                        pass

    def _connect_falkordb(self, max_retries: int = 2) -> bool:
        """Connect to FalkorDB (embedded or cloud) with a 5s socket timeout and up to max_retries attempts."""
        if not _FALKORDB_AVAILABLE:
            return False

        falkor_host, falkor_port, falkor_ssl, falkor_username, falkor_password, mode_label = (
            self._get_falkordb_config()
        )

        for attempt in range(1, max_retries + 1):
            t0 = time.perf_counter()
            try:
                client = FalkorDB(
                    host=falkor_host,
                    port=falkor_port,
                    password=falkor_password,
                    username=falkor_username,
                    ssl=falkor_ssl,
                    socket_connect_timeout=5,
                    socket_timeout=5,
                )
                client.select_graph("health_check").query("RETURN 1")
                elapsed_ms = (time.perf_counter() - t0) * 1000
                self.falkordb = client
                print(
                    f"[FalkorDB] Connected ({mode_label}) at {falkor_host}:{falkor_port} "
                    f"(attempt {attempt}/{max_retries}, {elapsed_ms:.1f} ms)"
                )
                return True
            except Exception as e:
                elapsed_ms = (time.perf_counter() - t0) * 1000
                print(
                    f"[FalkorDB] Connection attempt {attempt}/{max_retries} ({mode_label}) failed "
                    f"({elapsed_ms:.1f} ms): {type(e).__name__}: {e}"
                )
                self.falkordb = None

        return False

    # -----------------------------------------------------------------------
    # Graph write helpers
    # -----------------------------------------------------------------------

    def _write_to_graph(
        self,
        thread_id: str,
        entity_map: Dict[str, dict],
        relationship_list: List[dict],
    ) -> None:
        """Write entities and relationships to FalkorDB."""
        if self.falkordb is None:
            self._connect_falkordb(max_retries=2)
        if self.falkordb is None:
            raise RuntimeError("FalkorDB is not connected. Check FALKORDB_* settings and network reachability.")

        # FalkorDB
        graph_name = _graph_name(thread_id)
        try:
            self.falkordb.select_graph(graph_name).delete()
        except Exception:
            pass

        g = self.falkordb.select_graph(graph_name)
        try:
            g.query("CREATE INDEX ON :Entity(name)")
        except Exception:
            pass

        print(f"[FalkorDB] Writing {len(entity_map)} nodes + {len(relationship_list)} edges to '{graph_name}'...")
        for name, data in entity_map.items():
            try:
                g.query(
                    "CREATE (:Entity {name: $name, type: $type, description: $desc, chunk_indices: $chunks})",
                    {"name": name, "type": data["type"], "desc": data["description"], "chunks": data["chunk_indices"]},
                )
            except Exception as e:
                print(f"[FalkorDB] Node warning '{name}': {e}")

        for rel in relationship_list:
            try:
                g.query(
                    "MATCH (a:Entity {name: $src}), (b:Entity {name: $tgt}) "
                    "MERGE (a)-[:RELATED {relation: $rel}]->(b)",
                    {"src": rel["source"], "tgt": rel["target"], "rel": rel["relation"]},
                )
            except Exception as e:
                print(f"[FalkorDB] Relationship warning: {e}")

        print(f"[FalkorDB] Graph '{graph_name}' written OK.")

    # -----------------------------------------------------------------------
    # LLM-based extraction helpers
    # -----------------------------------------------------------------------

    # -----------------------------------------------------------------------
    # Robust JSON parsing & repair helpers
    # -----------------------------------------------------------------------

    @staticmethod
    def _strip_and_extract_json(text: str, expect_array: bool = False) -> str:
        """Strip markdown fences, extract JSON substring, and remove trailing commas."""
        cleaned = text.strip()
        # Remove markdown code fences (```json ... ``` or ``` ... ```)
        fence_match = re.search(r"```(?:json)?\s*\n?(.*?)```", cleaned, re.DOTALL | re.IGNORECASE)
        if fence_match:
            cleaned = fence_match.group(1).strip()
        elif cleaned.startswith("```"):
            lines = [l for l in cleaned.splitlines() if not l.strip().startswith("```")]
            cleaned = "\n".join(lines).strip()

        open_ch, close_ch = ("[", "]") if expect_array else ("{", "}")
        start = cleaned.find(open_ch)
        if start != -1:
            end = cleaned.rfind(close_ch)
            if end > start:
                cleaned = cleaned[start : end + 1]
            else:
                # Truncated before closing bracket
                cleaned = cleaned[start:]

        # Remove trailing commas before } or ]
        cleaned = re.sub(r",\s*([\]}])", r"\1", cleaned)
        return cleaned

    @staticmethod
    def _repair_truncated_json(text: str) -> Optional[Any]:
        """Attempt to repair truncated JSON by closing open strings, arrays, and objects."""
        s = text.strip()
        if not s:
            return None

        # Walk string to track quote state and bracket stack
        in_str = False
        escaped = False
        stack: List[str] = []
        for ch in s:
            if escaped:
                escaped = False
                continue
            if ch == "\\" and in_str:
                escaped = True
                continue
            if ch == '"':
                in_str = not in_str
            elif not in_str:
                if ch in ("{", "["):
                    stack.append("}" if ch == "{" else "]")
                elif ch in ("}", "]") and stack and stack[-1] == ch:
                    stack.pop()

        repaired = s
        if escaped:
            repaired = repaired[:-1]
        if in_str:
            repaired += '"'

        # Strip dangling trailing comma or colon before closing
        repaired = re.sub(r"[,:\s]+$", "", repaired)
        repaired = re.sub(r",\s*([\]}])", r"\1", repaired)

        # If dangling key without value like {"entities": [{"name": "X"
        # close remaining brackets in reverse order
        candidate = repaired + "".join(reversed(stack))
        candidate = re.sub(r",\s*([\]}])", r"\1", candidate)
        try:
            return json.loads(candidate)
        except Exception:
            pass

        # Fallback: trim back to last complete comma-separated item and close brackets
        last_comma = repaired.rfind(",")
        if last_comma > 0:
            trimmed = repaired[:last_comma]
            stack2: List[str] = []
            in_s = False
            esc = False
            for ch in trimmed:
                if esc:
                    esc = False
                    continue
                if ch == "\\" and in_s:
                    esc = True
                    continue
                if ch == '"':
                    in_s = not in_s
                elif not in_s:
                    if ch in ("{", "["):
                        stack2.append("}" if ch == "{" else "]")
                    elif ch in ("}", "]") and stack2 and stack2[-1] == ch:
                        stack2.pop()
            candidate2 = re.sub(r",\s*([\]}])", r"\1", trimmed + "".join(reversed(stack2)))
            try:
                return json.loads(candidate2)
            except Exception:
                pass
        return None

    @staticmethod
    def _salvage_entity_objects(text: str) -> Optional[dict]:
        """Salvage complete entity and relationship JSON objects from a partial response."""
        entities: List[dict] = []
        relationships: List[dict] = []

        # Extract every balanced {...} object
        objs: List[dict] = []
        depth = 0
        start_idx = -1
        in_str = False
        escaped = False
        for idx, ch in enumerate(text):
            if escaped:
                escaped = False
                continue
            if ch == "\\" and in_str:
                escaped = True
                continue
            if ch == '"':
                in_str = not in_str
            elif not in_str:
                if ch == "{":
                    if depth == 0:
                        start_idx = idx
                    depth += 1
                elif ch == "}" and depth > 0:
                    depth -= 1
                    if depth == 0 and start_idx != -1:
                        snippet = re.sub(r",\s*([\]}])", r"\1", text[start_idx : idx + 1])
                        try:
                            parsed = json.loads(snippet)
                            if isinstance(parsed, dict):
                                objs.append(parsed)
                        except Exception:
                            pass
                        start_idx = -1

        for obj in objs:
            if "entities" in obj or "relationships" in obj:
                continue
            if "name" in obj:
                entities.append(obj)
            elif "source" in obj and "target" in obj:
                relationships.append(obj)

        if entities or relationships:
            return {"entities": entities, "relationships": relationships}
        return None

    def _parse_entity_json(self, raw_text: str) -> Optional[dict]:
        """Parse entity/relationship JSON with fence stripping, repair, and object salvaging."""
        extracted = self._strip_and_extract_json(raw_text, expect_array=False)
        try:
            data = json.loads(extracted)
            if isinstance(data, dict):
                return {
                    "entities":      data.get("entities", []) or [],
                    "relationships": data.get("relationships", []) or [],
                }
        except Exception:
            pass

        repaired = self._repair_truncated_json(extracted)
        if isinstance(repaired, dict):
            return {
                "entities":      repaired.get("entities", []) or [],
                "relationships": repaired.get("relationships", []) or [],
            }

        salvaged = self._salvage_entity_objects(extracted)
        if salvaged is not None:
            print(
                f"[EntityExtract] Salvaged {len(salvaged['entities'])} entities, "
                f"{len(salvaged['relationships'])} relationships from partial JSON"
            )
            return salvaged
        return None

    def _parse_json_array(self, raw_text: str) -> List[str]:
        """Parse a JSON array of strings with fence stripping and repair."""
        extracted = self._strip_and_extract_json(raw_text, expect_array=True)
        try:
            data = json.loads(extracted)
            if isinstance(data, list):
                return [str(e) for e in data if str(e).strip()]
        except Exception:
            pass
        repaired = self._repair_truncated_json(extracted)
        if isinstance(repaired, list):
            return [str(e) for e in repaired if str(e).strip()]
        return []

    def _extract_entities_from_chunk(self, chunk_text: str, chunk_index: int) -> dict:
        """Extract entities and relationships from a text chunk using Groq LLM."""
        prompt = f"""You are an expert at extracting structured knowledge from text.
Given the following text chunk, extract all important entities and relationships.

Text:
{chunk_text}

Rules:
- Respond with STRICT valid JSON ONLY.
- No markdown code fences, no explanation text, no trailing commas.
- Keep descriptions concise (under 15 words).

Required JSON format:
{{
  "entities": [
    {{"name": "entity name", "type": "CONCEPT|PERSON|POLICY|DEPARTMENT|PROCESS|ROLE|DOCUMENT|EVENT", "description": "brief description"}}
  ],
  "relationships": [
    {{"source": "Entity1 name", "target": "Entity2 name", "relation": "describes the relationship"}}
  ]
}}"""
        raw_response = ""
        try:
            raw_response = _groq_call(prompt, max_tokens=2048)
            parsed = self._parse_entity_json(raw_response)
            if parsed is not None:
                return parsed

            print(
                f"[EntityExtract] chunk {chunk_index} JSON parse failed. "
                f"Raw response (first 2000 chars):\n{raw_response[:2000]}"
            )

            # Retry once with a correction prompt
            correction_prompt = f"""Your previous output was invalid or truncated JSON and could not be parsed.
Return STRICT valid JSON ONLY for the text below — shorter if needed (at most 8 entities and 8 relationships, short descriptions, no markdown, no explanation, no trailing commas).

Text:
{chunk_text}

Required JSON format:
{{
  "entities": [{{"name": "entity name", "type": "CONCEPT", "description": "brief"}}],
  "relationships": [{{"source": "Entity1", "target": "Entity2", "relation": "relation"}}]
}}"""
            retry_response = _groq_call(correction_prompt, max_tokens=2048)
            parsed_retry = self._parse_entity_json(retry_response)
            if parsed_retry is not None:
                print(f"[EntityExtract] chunk {chunk_index} succeeded on retry.")
                return parsed_retry

            print(
                f"[EntityExtract] chunk {chunk_index} failed after retry. "
                f"Retry raw response (first 2000 chars):\n{retry_response[:2000]}"
            )
            return {"entities": [], "relationships": []}
        except Exception as e:
            print(f"[EntityExtract] chunk {chunk_index} failed with exception: {e}")
            if raw_response:
                print(f"[EntityExtract] chunk {chunk_index} raw response (first 2000 chars):\n{raw_response[:2000]}")
            return {"entities": [], "relationships": []}

    def _extract_query_entities(self, query: str) -> List[str]:
        """Extract key entity names from the user query using Groq LLM."""
        prompt = f"""Extract the key entity names from the following query.
Return ONLY a strict JSON array of strings (no markdown, no explanation, no trailing commas).

Query: {query}

Example response: ["Entity1", "Entity2", "Entity3"]"""
        try:
            response_text = _groq_call(prompt, max_tokens=512)
            return self._parse_json_array(response_text)
        except Exception as e:
            print(f"[QueryEntityExtract] failed: {e}")
            return []

    # -----------------------------------------------------------------------
    # FalkorDB query helpers
    # -----------------------------------------------------------------------

    def _fuzzy_node_match(self, graph, entity_name: str) -> Optional[str]:
        """Find a matching node in FalkorDB (exact → contains → reverse contains)."""
        entity_lower = entity_name.lower().strip()
        if not entity_lower:
            return None
        for cypher in [
            ("MATCH (e:Entity) WHERE toLower(e.name) = $name RETURN e.name LIMIT 1", {"name": entity_lower}),
            ("MATCH (e:Entity) WHERE toLower(e.name) CONTAINS $name RETURN e.name LIMIT 1", {"name": entity_lower}),
            ("MATCH (e:Entity) WHERE $name CONTAINS toLower(e.name) AND size(e.name) > 2 RETURN e.name LIMIT 1", {"name": entity_lower}),
        ]:
            try:
                result = graph.query(cypher[0], cypher[1])
                if result.result_set:
                    return result.result_set[0][0]
            except Exception:
                pass
        return None

    def _bfs_falkordb(self, graph, start_name: str, depth: int = 2):
        """BFS traversal from start_name in FalkorDB up to depth hops."""
        chunk_indices   = set()
        traversal_paths = []
        try:
            result = graph.query("MATCH (n:Entity {name: $name}) RETURN n.chunk_indices", {"name": start_name})
            if result.result_set and result.result_set[0][0]:
                chunk_indices.update(result.result_set[0][0])
        except Exception:
            pass
        try:
            result = graph.query(
                f"MATCH (s:Entity {{name: $name}})-[*1..{depth}]-(nb:Entity) "
                "RETURN DISTINCT nb.name, nb.chunk_indices",
                {"name": start_name},
            )
            for row in result.result_set:
                if row[1]:
                    chunk_indices.update(row[1])
        except Exception as e:
            print(f"[FalkorDB] BFS warning: {e}")
        for direction, cypher in [
            ("out", "MATCH (a:Entity {name: $name})-[r:RELATED]->(b:Entity) RETURN b.name, r.relation"),
            ("in",  "MATCH (b:Entity)-[r:RELATED]->(a:Entity {name: $name}) RETURN b.name, r.relation"),
        ]:
            try:
                result = graph.query(cypher, {"name": start_name})
                for row in result.result_set:
                    rel = row[1] or "related_to"
                    if direction == "out":
                        traversal_paths.append(f"{start_name} --[{rel}]--> {row[0]}")
                    else:
                        traversal_paths.append(f"{row[0]} --[{rel}]--> {start_name}")
            except Exception:
                pass
        return chunk_indices, traversal_paths

    # -----------------------------------------------------------------------
    # Graph-enhanced retrieval (main RAG method)
    # -----------------------------------------------------------------------

    def graph_enhanced_retrieval(
        self, query: str, thread_id: str, top_k: int = 4, graph_depth: int = 2
    ) -> dict:
        """
        Hybrid retrieval: FAISS vector search + graph traversal.

        Returns:
            dict with: found, context, sources, graph_entities_used, traversal_paths
        """
        if thread_id not in self._thread_vectorstores:
            return {"found": False, "context": "", "sources": [], "graph_entities_used": [], "traversal_paths": []}

        vectorstore = self._thread_vectorstores[thread_id]
        chunks      = self._thread_chunks.get(thread_id, [])

        # Set up graph handle (lazy reconnect if FalkorDB was down at startup)
        if self.falkordb is None:
            self._connect_falkordb(max_retries=2)
        g = None
        if self.falkordb is not None:
            g = self.falkordb.select_graph(_graph_name(thread_id))

        # Step 1: Vector search
        retriever          = vectorstore.as_retriever(search_kwargs={"k": top_k})
        vector_results     = retriever.invoke(query)
        vector_chunk_idxs  = set()
        for doc in vector_results:
            idx = doc.metadata.get("chunk_index")
            if idx is not None:
                vector_chunk_idxs.add(idx)

        # Step 2: Extract query entities
        query_entities = self._extract_query_entities(query)

        # Step 3: BFS traversal
        graph_chunk_idxs = set()
        graph_entities_used = []
        traversal_paths     = []

        for entity_name in query_entities:
            if g is None:
                continue
            matched = self._fuzzy_node_match(g, entity_name)
            if matched is None:
                continue
            graph_entities_used.append(matched)
            ci_set, paths = self._bfs_falkordb(g, matched, depth=graph_depth)
            graph_chunk_idxs.update(ci_set)
            traversal_paths.extend(paths)

        # Step 4: Merge indices and build sources
        all_idxs      = vector_chunk_idxs | graph_chunk_idxs
        sources       = []
        seen_contents = set()
        for idx in sorted(all_idxs):
            if idx < len(chunks):
                doc          = chunks[idx]
                content_hash = hashlib.md5(doc.page_content.encode()).hexdigest()
                if content_hash not in seen_contents:
                    seen_contents.add(content_hash)
                    if idx in vector_chunk_idxs and idx in graph_chunk_idxs:
                        method = "vector+graph"
                    elif idx in vector_chunk_idxs:
                        method = "vector"
                    else:
                        method = "graph"
                    sources.append({
                        "content": doc.page_content,
                        "page":    doc.metadata.get("page", 0),
                        "metadata": {
                            "chunk_index":      idx,
                            "source":           doc.metadata.get("source", ""),
                            "retrieval_method": method,
                        },
                    })

        context = "\n\n---\n\n".join(s["content"] for s in sources)
        print(
            f"[GraphRAG] Graph entities used: {graph_entities_used} | "
            f"Traversal paths: {len(traversal_paths)} | Sources: {len(sources)}"
        )
        return {
            "found":               bool(context.strip()),
            "context":             context,
            "sources":             sources,
            "graph_entities_used": graph_entities_used,
            "traversal_paths":     traversal_paths,
        }

    # -----------------------------------------------------------------------
    # Graph visualization
    # -----------------------------------------------------------------------

    def get_graph_data(self, thread_id: str) -> dict:
        """Return knowledge graph as JSON for frontend visualization."""
        if self.falkordb is None:
            self._connect_falkordb(max_retries=2)
        if self.falkordb is not None:
            try:
                g           = self.falkordb.select_graph(_graph_name(thread_id))
                node_result = g.query("MATCH (n:Entity) RETURN n.name, n.type, n.description")
                nodes       = [
                    {"id": r[0], "label": r[0], "type": r[1] or "CONCEPT", "description": r[2] or ""}
                    for r in node_result.result_set
                ]
                edge_result = g.query("MATCH (a:Entity)-[r:RELATED]->(b:Entity) RETURN a.name, b.name, r.relation")
                edges       = [
                    {"source": r[0], "target": r[1], "label": r[2] or "related_to"}
                    for r in edge_result.result_set
                ]
                return {"nodes": nodes, "edges": edges}
            except Exception as e:
                print(f"[FalkorDB] get_graph_data error: {e}")

        return {"nodes": [], "edges": []}

    # -----------------------------------------------------------------------
    # Utility
    # -----------------------------------------------------------------------

    def has_document(self, thread_id: str) -> bool:
        """Check if a document has been ingested for this thread."""
        return thread_id in self._thread_vectorstores

    def get_metadata(self, thread_id: str) -> dict:
        """Get ingestion metadata for a thread."""
        return self._thread_metadata.get(thread_id, {})

    def get_all_threads(self) -> list:
        """Return all thread IDs that have an ingested document."""
        return list(self._thread_vectorstores.keys())

    def get_cloudinary_index(self) -> dict:
        """Return the full Cloudinary index (for debugging/admin)."""
        return self._load_index()

    def delete_thread(self, thread_id: str) -> None:
        """Remove all data for a thread (memory + Cloudinary index)."""
        self._thread_vectorstores.pop(thread_id, None)
        self._thread_chunks.pop(thread_id, None)
        self._thread_metadata.pop(thread_id, None)
        self._remove_from_index(thread_id)
        print(f"[GraphRAGEngine] Thread '{thread_id}' deleted.")
