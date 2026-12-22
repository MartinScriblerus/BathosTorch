"""Ollama / optional Chroma status helpers for /health and /ask/status.

Live Ask uses ``research_graph``, not the toy retrieve→analyze→synthesize
graph below (commented out — needs langchain_* packages the app does not ship).
"""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv

load_dotenv()

# LangSmith no-ops unless these are set; never required to run.
os.environ.setdefault("LANGCHAIN_TRACING_V2", os.environ.get("LANGCHAIN_TRACING_V2", "false"))
os.environ.setdefault("LANGCHAIN_PROJECT", os.environ.get("LANGCHAIN_PROJECT", "scriblerbot"))

OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_BASE = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")


def chroma_ready() -> bool:
    from pathlib import Path

    chroma_dir = Path(os.environ.get("CHROMA_DIR", "chroma_db"))
    return chroma_dir.exists() and any(chroma_dir.iterdir())


def ollama_ready() -> tuple[bool, str]:
    try:
        import httpx

        r = httpx.get(f"{OLLAMA_BASE}/api/tags", timeout=2.0)
        r.raise_for_status()
        names = [m.get("name", "") for m in r.json().get("models", [])]
        if any(OLLAMA_MODEL in n or n.startswith(OLLAMA_MODEL) for n in names):
            return True, OLLAMA_MODEL
        return False, f"Ollama is up but {OLLAMA_MODEL} is not pulled. Try: ollama pull {OLLAMA_MODEL}"
    except Exception:
        return False, "Ollama is not running. Install from https://ollama.com and run: ollama serve"


def status() -> dict[str, Any]:
    ollama_ok, ollama_detail = ollama_ready()
    coverage = {"ready": False, "embedded": 0, "rows": 0, "tables": []}
    try:
        from database import SessionLocal
        import scriblerus_search

        db = SessionLocal()
        try:
            coverage = scriblerus_search.embedding_coverage(db)
        finally:
            db.close()
    except Exception as e:
        coverage["error"] = str(e)
    return {
        "postgres_vectors": coverage,
        "chroma": chroma_ready(),
        "ollama": ollama_ok,
        "ollama_detail": ollama_detail,
        "model": OLLAMA_MODEL,
        "langsmith": os.environ.get("LANGCHAIN_TRACING_V2", "false").lower() == "true",
    }
