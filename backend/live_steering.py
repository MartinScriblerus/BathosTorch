"""Live Contrary foil steering: what the reader has kept or dropped RIGHT NOW.

The UI posts a full snapshot (not a delta) whenever a Keep / Drop changes, so an
undo is just a smaller snapshot. A running search reads the snapshot between
steps, which lets a Drop stop work that has not happened yet (verify, retrieve)
instead of waiting for the next "Search again".

Contrary only. Nothing here is read for Similar. In-memory and session-scoped:
the append-only event log stays the durable record; this is only the live view.
Keyed by (window id, Ask) so several open windows never steer each other.
"""

from __future__ import annotations

import re
import threading
import time
from typing import Any

_TTL_S = 2 * 60 * 60
_lock = threading.Lock()
_store: dict[tuple[str, str], dict[str, Any]] = {}


def ask_key(ask: str) -> str:
    """Whole-phrase key; case and whitespace never split one Ask in two."""
    return re.sub(r"\s+", " ", str(ask or "").strip()).lower()


def _clean(words: Any) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for w in words or []:
        s = " ".join(str(w or "").split()).strip()
        if s and s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
    return out


def _prune(now: float) -> None:
    for k in [k for k, v in _store.items() if now - float(v.get("at") or 0) > _TTL_S]:
        _store.pop(k, None)


def set_steer(
    window_id: str | None, ask: str, banned: Any = None, locked: Any = None
) -> dict[str, list[str]]:
    """Replace the snapshot for this window + Ask."""
    key = (str(window_id or ""), ask_key(ask))
    snap = {"banned": _clean(banned), "locked": _clean(locked)}
    now = time.time()
    with _lock:
        _prune(now)
        if snap["banned"] or snap["locked"]:
            _store[key] = {**snap, "at": now}
        else:
            _store.pop(key, None)
    return snap


def get_steer(window_id: str | None, *asks: str) -> dict[str, list[str]]:
    """Snapshot for this window under any of the given Ask spellings."""
    wid = str(window_id or "")
    if not wid:
        return {"banned": [], "locked": []}
    banned: list[str] = []
    locked: list[str] = []
    with _lock:
        for a in asks:
            rec = _store.get((wid, ask_key(a)))
            if rec:
                banned.extend(rec["banned"])
                locked.extend(rec["locked"])
    return {"banned": _clean(banned), "locked": _clean(locked)}


def clear() -> None:
    with _lock:
        _store.clear()
