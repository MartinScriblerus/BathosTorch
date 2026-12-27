"""Append-only log of human steering on Contrary foils (Lock In / Kick Out).

Contrary only. Similar never reaches this module: ``record_event`` refuses any
relation other than opposite/contrary, so the Similar path cannot write here
even by mistake.

Nothing in the search pipeline reads this file. It is annotation data for
offline export (training/hitl_contrary_export.py, later phase) and for the
opt-in ablations. Default searches are identical with or without it.

Design notes
- One JSON object per line, written in a single locked append, so several
  browser windows can annotate at once without interleaving.
- Rows are never edited. A reason typed later is a new ``annotate`` row that
  points at the original row's ``event_id``. Readers join them with
  ``merged_events``.
- No word lists live here. Reason tags are free strings chosen by the UI;
  the log does not validate them against a vocabulary.
"""

from __future__ import annotations

import json
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:  # POSIX file locking; absent on Windows.
    import fcntl  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[1]
EVENTS_PATH = ROOT / "training" / "hitl_contrary_events.jsonl"

SCHEMA_VERSION = 1

# What the human (or the fallback) did. ``annotate`` attaches a late reason.
ACTIONS = frozenset(
    {
        "lock_in",
        "kick_out",
        "zero_held_fallback",
        "propose",
        "final_retrieve",
        "annotate",
        # The reader took a Keep or Drop back (a mis-click). Retracts the
        # earlier decision for that foil in that window; nothing is deleted.
        "undo",
    }
)

_CONTRARY_RELATIONS = frozenset({"opposite", "contrary"})
_WRITE_LOCK = threading.Lock()


def is_contrary_relation(relation: Any) -> bool:
    """The UI says ``opposite``; older backend code says ``contrary``. Same path."""
    return str(relation or "").strip().lower() in _CONTRARY_RELATIONS


def ask_key(ask: str) -> str:
    """Normalized Ask used to scope bans and to split train/eval by Ask.

    Uses the pipeline's own ``_interest_label`` when importable so "I'm
    interested in pretensions" and "pretensions" share one key.
    """
    text = str(ask or "").strip()
    try:
        from research_graph import _interest_label  # type: ignore[import-not-found]

        text = _interest_label(text)
    except Exception:
        pass
    return re.sub(r"\s+", " ", text).strip().lower()


def _short(value: Any, limit: int) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text[:limit] if text else None


def _str_list(value: Any, *, limit: int, item: int = 80) -> list[str]:
    if not isinstance(value, (list, tuple)):
        return []
    out: list[str] = []
    for raw in value:
        s = _short(raw, item)
        if s:
            out.append(s)
        if len(out) >= limit:
            break
    return out


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


_CLIENT_EVENT_ID = re.compile(r"^[0-9a-f]{32}$")


def _client_event_id(value: Any) -> str | None:
    text = str(value or "").strip().lower()
    return text if _CLIENT_EVENT_ID.fullmatch(text) else None


def _append(row: dict[str, Any], *, dedupe: bool = False) -> dict[str, Any]:
    EVENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, ensure_ascii=False) + "\n"
    with _WRITE_LOCK:
        with EVENTS_PATH.open("a+", encoding="utf-8") as f:
            if fcntl is not None:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                if dedupe:
                    f.seek(0)
                    event_id = str(row.get("event_id") or "")
                    for existing_line in f:
                        if event_id not in existing_line:
                            continue
                        try:
                            existing = json.loads(existing_line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(existing, dict) and existing.get("event_id") == event_id:
                            return existing
                    f.seek(0, 2)
                f.write(line)
                f.flush()
            finally:
                if fcntl is not None:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    return row


def record_event(entry: dict[str, Any]) -> dict[str, Any]:
    """Append one steering event. Raises ValueError on unusable input."""
    if not is_contrary_relation(entry.get("relation") or "opposite"):
        raise ValueError("HITL events are Contrary only.")
    action = str(entry.get("action") or "").strip().lower()
    if action not in ACTIONS:
        raise ValueError(f"Unknown action: {action or '(empty)'}")
    ask = str(entry.get("ask") or "").strip()
    if not ask:
        raise ValueError("ask is required")

    if action == "annotate":
        ref = _short(entry.get("ref_event_id"), 64)
        if not ref:
            raise ValueError("annotate needs ref_event_id")
    elif action == "undo":
        ref = _short(entry.get("ref_event_id"), 64)  # the decision taken back
    else:
        ref = None

    supplied_id = _client_event_id(entry.get("event_id"))
    row: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "event_id": supplied_id or uuid.uuid4().hex,
        "ts": datetime.now(timezone.utc).isoformat(),
        "relation": "contrary",
        "action": action,
        "ask": ask,
        "ask_key": ask_key(ask),
        "ref_event_id": ref,
        "thread_id": _short(entry.get("thread_id"), 64),
        "window_id": _short(entry.get("window_id"), 64),
        "proposal_id": _short(entry.get("proposal_id"), 64),
        "slot_index": _int_or_none(entry.get("slot_index")),
        "foils_target": _int_or_none(entry.get("foils_target")),
        "held_count": _int_or_none(entry.get("held_count")),
        "concept": _short(entry.get("concept"), 120),
        "contrast_axis": _short(entry.get("contrast_axis"), 200),
        "rationale": _short(entry.get("rationale"), 400),
        "cues": _str_list(entry.get("cues"), limit=8),
        # Where the foil came from (ollama, wordnet, periodize, ...). Free text.
        "source": _short(entry.get("source"), 60),
        "via": _short(entry.get("via"), 120),
        "period_from": _short(entry.get("period_from"), 120),
        "banned_foils_snapshot": _str_list(entry.get("banned_foils_snapshot"), limit=60),
        "locked_foils_snapshot": _str_list(entry.get("locked_foils_snapshot"), limit=20),
        # Optional human reason. Never required; can arrive later via annotate.
        "reason": _short(entry.get("reason"), 400),
        "reason_tags": _str_list(entry.get("reason_tags"), limit=8, item=40),
        # Which pipeline produced the proposal (default / ablation id).
        "pipeline": _short(entry.get("pipeline"), 80),
        "decide_ms": _int_or_none(entry.get("decide_ms")),
        # final_retrieve: what was shown and how many lines each foil held.
        "paths": _paths_summary(entry.get("paths")),
    }
    stored = _append(row, dedupe=supplied_id is not None)
    return {"ok": True, "event_id": stored["event_id"], "recorded": stored}


def _paths_summary(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, (list, tuple)):
        return []
    out: list[dict[str, Any]] = []
    for p in value[:12]:
        if not isinstance(p, dict):
            continue
        pole = _short(p.get("pole"), 120)
        if not pole:
            continue
        out.append(
            {
                "pole": pole,
                "held": _int_or_none(p.get("held")),
                "origin": _short(p.get("origin"), 60),
                "via": _short(p.get("via"), 120),
                "contrast_axis": _short(p.get("contrast_axis"), 200),
                "state": _short(p.get("state"), 20),  # locked | kicked | untouched
            }
        )
    return out


def load_events(path: Path | None = None) -> list[dict[str, Any]]:
    """Every parseable row, in file order. Skips blank or damaged lines."""
    p = path or EVENTS_PATH
    if not p.exists():
        return []
    rows: list[dict[str, Any]] = []
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def merged_events(path: Path | None = None) -> list[dict[str, Any]]:
    """Events with late ``annotate`` rows folded into their target.

    The newest annotation wins for ``reason``; tags are unioned. Annotation
    rows themselves are not returned.
    """
    rows = load_events(path)
    base = [r for r in rows if r.get("action") != "annotate"]
    by_id = {r.get("event_id"): dict(r) for r in base if r.get("event_id")}
    for r in rows:
        if r.get("action") != "annotate":
            continue
        target = by_id.get(r.get("ref_event_id"))
        if target is None:
            continue
        if r.get("reason"):
            target["reason"] = r["reason"]
        tags = list(target.get("reason_tags") or [])
        for t in r.get("reason_tags") or []:
            if t not in tags:
                tags.append(t)
        target["reason_tags"] = tags
    return [by_id[r["event_id"]] if r.get("event_id") in by_id else r for r in base]


HELDOUT_PATH = ROOT / "training" / "hitl_heldout_asks.txt"


def load_heldout(path: Path | None = None) -> set[str]:
    """Ask keys reserved for eval. Steering events on these must never train."""
    p = path or HELDOUT_PATH
    if not p.exists():
        return set()
    keys: set[str] = set()
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            keys.add(ask_key(line))
    return keys


STEERING_ACTIONS = frozenset({"lock_in", "kick_out", "zero_held_fallback"})


def summarize(
    path: Path | None = None, heldout_path: Path | None = None
) -> dict[str, Any]:
    """Per-Ask counts and eval-hygiene warnings. Not used by search."""
    rows = merged_events(path)
    heldout = load_heldout(heldout_path)
    asks: dict[str, dict[str, Any]] = {}
    for r in rows:
        key = str(r.get("ask_key") or "")
        if not key:
            continue
        a = asks.setdefault(
            key,
            {
                "ask": r.get("ask"),
                "lock_in": 0,
                "kick_out": 0,
                "zero_held_fallback": 0,
                "undo": 0,
                "runs": 0,
                "untouched": 0,
                "reasons": 0,
                "heldout": key in heldout,
            },
        )
        act = str(r.get("action"))
        if act in STEERING_ACTIONS:
            a[act] += 1
            if r.get("reason") or r.get("reason_tags"):
                a["reasons"] += 1
        elif act == "undo":
            a["undo"] += 1
        elif act == "final_retrieve":
            a["runs"] += 1
            a["untouched"] += sum(
                1 for p in (r.get("paths") or []) if p.get("state") == "untouched"
            )
    steered = [k for k, a in asks.items() if not a["heldout"] and _steered(a)]
    leaks = [k for k, a in asks.items() if a["heldout"] and _steered(a)]
    return {
        "asks": asks,
        "steered_asks": len(steered),
        "heldout_listed": len(heldout),
        "heldout_leaks": leaks,
    }


def _steered(a: dict[str, Any]) -> bool:
    return any(a[k] for k in STEERING_ACTIONS)


def event_stats(path: Path | None = None) -> dict[str, Any]:
    """Cheap counts for the lab view. Not used by search."""
    rows = merged_events(path)
    by_action: dict[str, int] = {}
    asks: set[str] = set()
    for r in rows:
        by_action[str(r.get("action"))] = by_action.get(str(r.get("action")), 0) + 1
        if r.get("ask_key"):
            asks.add(str(r["ask_key"]))
    return {"events": len(rows), "asks": len(asks), "by_action": by_action}


# ---- decisions -> labels (shared by the export and the replay toggle) -------


def _concept_key(concept: Any) -> str:
    return re.sub(r"[\s_\-/]+", " ", str(concept or "").strip().lower())


def final_labels(
    events: list[dict[str, Any]] | None = None,
    *,
    exclude_asks: set[str] | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """One label per (Ask, foil): ``keep`` (1), ``drop`` (0) or ``disputed``.

    The reader's LAST decision in each window counts. An ``undo`` retracts it,
    so a mis-click leaves no label. Two windows that disagree
    make the pair ``disputed``; disputed pairs are never trained on or replayed.
    Asks in ``exclude_asks`` (the held-out list) are left out entirely.
    """
    rows = merged_events() if events is None else events
    skip = exclude_asks or set()
    last: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in rows:
        if r.get("action") not in {"lock_in", "kick_out", "undo"}:
            continue
        ak = r.get("ask_key") or ask_key(r.get("ask") or "")
        ck = _concept_key(r.get("concept"))
        if not ak or not ck or ak in skip:
            continue
        slot_key = (ak, ck, str(r.get("window_id") or ""))
        if r["action"] == "undo":
            last.pop(slot_key, None)  # retracted: no label from this window
        else:
            last[slot_key] = r  # file order = time order
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for (ak, ck, _w), r in last.items():
        slot = out.setdefault(ak, {}).setdefault(
            ck, {"votes": set(), "row": r, "concept": r.get("concept")}
        )
        slot["votes"].add("keep" if r["action"] == "lock_in" else "drop")
        slot["row"] = r
    for ak, per in out.items():
        for ck, slot in per.items():
            votes = slot.pop("votes")
            slot["label"] = next(iter(votes)) if len(votes) == 1 else "disputed"
    return out


def replay_decisions(ask: str, path: Path | None = None) -> dict[str, list[str]]:
    """Past agreed Keeps / Drops for this Ask. ORACLE: for ablations only.

    Never returns anything for a held-out Ask, so a replay run can not see the
    labels it is later scored against.
    """
    key = ask_key(ask)
    if key in load_heldout():
        return {"locked": [], "banned": []}
    per = final_labels(merged_events(path), exclude_asks=load_heldout()).get(key, {})
    return {
        "locked": [s["concept"] for s in per.values() if s["label"] == "keep"],
        "banned": [s["concept"] for s in per.values() if s["label"] == "drop"],
    }
