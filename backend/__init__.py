"""ScriblerBot Python backend modules (API, search, LangGraph, embedder, corpus)."""

from pathlib import Path
import sys

_BACKEND_DIR = str(Path(__file__).resolve().parent)
_REPO_ROOT = str(Path(__file__).resolve().parents[1])
for _p in (_BACKEND_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
