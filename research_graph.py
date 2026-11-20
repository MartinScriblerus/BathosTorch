"""Compiled LangGraph for Ask: sequential Sense improvement, not topic tables.

Live path: dispatch → intent → search → language → topic → echo → reassess ⇄ widen/narrow → brief.
The next Sense query is mined from the last retrieve (then Sense SLM (gte-small) neighbors of the motif).
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
import logging
import sys
from types import SimpleNamespace
from typing import Any, Literal, Optional, TypedDict

import httpx
from dotenv import load_dotenv

load_dotenv()

import scriblerus_search
import scriblerus_sound
import literary_works

# Set up logging for structure-term debugging
_logger = logging.getLogger(__name__)
_logger.setLevel(logging.DEBUG)
if not _logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.DEBUG)
    formatter = logging.Formatter('%(message)s')
    handler.setFormatter(formatter)
    _logger.addHandler(handler)

# ~1.9 GB Q4 — fits beside Sense SLM (gte-small) + Next on an 8 GB Apple Silicon Mac.
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_BASE = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")

_SEARCH_MARK = "scribler:search"

# Color codes
RED = '\033[31m'
GREEN = '\033[32m'
YELLOW = '\033[33m'
BLUE = '\033[34m'
MAGENTA = '\033[35m'
CYAN = '\033[36m'
BRIGHT_RED = '\033[91m'
BRIGHT_GREEN = '\033[92m'
BRIGHT_YELLOW = '\033[93m'
BRIGHT_BLUE = '\033[94m'
BRIGHT_MAGENTA = '\033[95m'
BRIGHT_CYAN = '\033[96m'
BRIGHT_WHITE = '\033[97m'

# Backgrounds (add 10 to a foreground code)
BG_RED = '\033[41m'
BG_GREEN = '\033[42m'
BG_YELLOW = '\033[43m'
BG_BLUE = '\033[44m'
BG_WHITE = '\033[47m'

# 256-color palette: \033[38;5;<n>m
ORANGE = '\033[38;5;208m'
PINK = '\033[38;5;213m'
PURPLE = '\033[38;5;93m'
TEAL = '\033[38;5;30m'
GOLD = '\033[38;5;220m'
LIME = '\033[38;5;118m'

RESET = '\033[0m'  # Resets terminal back to default


def _clip_trace(value: Any, n: int = 100) -> str:
    text = " ".join(str("" if value is None else value).split())
    if len(text) <= n:
        return text
    return text[: n - 1] + "…"


def _search_trace(step: str, **fields: Any) -> None:
    """One greppable line per search step. Each field is at most 100 characters."""
    parts = [f"{_SEARCH_MARK} step={_clip_trace(step, 40)}"]
    for key, value in fields.items():
        if value is None or value == "":
            continue
        parts.append(f"{key}={_clip_trace(value)}")
    print(" ".join(parts), flush=True)


def _latency_begin(state: dict[str, Any] | None) -> None:
    """Start wall-clock marks for this Ask (Figures + terminal summary)."""
    if state is None:
        return
    now = time.perf_counter()
    state["_latency_t0"] = now
    state["_latency_last"] = now
    state["_latency_marks"] = []


def _latency_mark(
    state: dict[str, Any] | None,
    name: str,
    **fields: Any,
) -> None:
    """Stamp a major return point. Prints a greppable line + accumulates marks."""
    if state is None:
        return
    now = time.perf_counter()
    # `is None` only — never `or now` (lost t0 was printing total 0.00s).
    t0_raw = state.get("_latency_t0")
    if t0_raw is None:
        prior = list(state.get("_latency_marks") or [])
        elapsed = sum(float(m.get("dt_ms") or 0) for m in prior) / 1000.0
        t0 = now - elapsed
        state["_latency_t0"] = t0
    else:
        t0 = float(t0_raw)
    last_raw = state.get("_latency_last")
    last = float(last_raw) if last_raw is not None else t0
    dt_ms = int(max(0.0, (now - last) * 1000))
    total_ms = int(max(0.0, (now - t0) * 1000))
    state["_latency_last"] = now
    mark = {
        "name": str(name),
        "dt_ms": dt_ms,
        "total_ms": total_ms,
    }
    for key, value in fields.items():
        if value is None or value == "":
            continue
        mark[key] = value
    marks = list(state.get("_latency_marks") or [])
    marks.append(mark)
    state["_latency_marks"] = marks
    _search_trace(
        "latency.mark",
        name=name,
        dt_ms=dt_ms,
        total_ms=total_ms,
        **fields,
    )


def _latency_snapshot(state: dict[str, Any] | None) -> dict[str, Any]:
    """UI / Figures payload for this Ask's timing marks."""
    if not state:
        return {"marks": [], "total_ms": 0}
    marks = list(state.get("_latency_marks") or [])
    total_ms = int(marks[-1]["total_ms"]) if marks else 0
    t0 = state.get("_latency_t0")
    if t0 is not None and not marks:
        total_ms = int(max(0.0, (time.perf_counter() - float(t0)) * 1000))
    elif t0 is not None:
        total_ms = int(max(total_ms, (time.perf_counter() - float(t0)) * 1000))
    return {
        "ask": str(state.get("research_interest") or state.get("sense_query") or ""),
        "relation": str(state.get("relation") or "similar"),
        "total_ms": total_ms,
        "marks": marks,
    }


def _latency_print_summary(state: dict[str, Any] | None) -> dict[str, Any]:
    """Terminal block you can paste into chat. Also returns the snapshot."""
    snap = _latency_snapshot(state)
    ask = snap.get("ask") or "?"
    total_ms = int(snap.get("total_ms") or 0)
    marks = list(snap.get("marks") or [])
    print("", flush=True)
    print(
        f"=== Search latency · “{ask}” · "
        f"{(state or {}).get('relation') or 'similar'} · "
        f"total {total_ms / 1000:.2f}s ===",
        flush=True,
    )
    if not marks:
        print("  (no marks)", flush=True)
    else:
        width = max((len(str(m.get("name") or "")) for m in marks), default=8)
        for m in marks:
            name = str(m.get("name") or "")
            dt = int(m.get("dt_ms") or 0)
            tot = int(m.get("total_ms") or 0)
            extra = []
            for key, value in m.items():
                if key in {"name", "dt_ms", "total_ms"}:
                    continue
                extra.append(f"{key}={value}")
            tail = f"  ({', '.join(extra)})" if extra else ""
            print(
                f"  {name:<{width}}  +{dt / 1000:6.2f}s  cumulative {tot / 1000:6.2f}s{tail}",
                flush=True,
            )
    print("=== end latency ===", flush=True)
    print("", flush=True)
    _search_trace(
        "latency.summary",
        ask=ask,
        total_ms=total_ms,
        marks=len(marks),
    )
    return snap


TARGET_HITS = 12
MAX_LOOPS = 3  # extra Sense passes when the first retrieve is thin or scattershot
# Sterile Ask: up to N quality synonym fans — never freeze after one probe (scourge).
# STERILE_FANOUT_MAX = 3
STERILE_FANOUT_MAX = 4
# Extra probes only when the desk still has no hard claim (empty / bare cosine).
STERILE_FANOUT_MAX_EMPTY = 6
STERILE_FANOUT_MIN_SIM = 0.52  # tighter Sense SLM (gte-small) bar for those synonym fans
# Place/person-shaped tails — not a franchise blocklist. Blocks Winchester-class
# pop-culture hijacks when the Ask is a quality Motif, not a name Ask.
_PROPER_PROBE_TAILS = (
    "chester",
    "shire",
    "burgh",
    "burg",
    "stadt",
    "grad",
    "polis",
    "ville",
    "field",
    "ford",
    "ham",
    "worth",
    "croft",
    "brook",
)
# Probe-held lines must still be near the *Ask*; desk Sense stays Ask-cosine.
PROBE_HOLD_ASK_FLOOR = 0.38
PERIOD_FORK_MIN_ASK = 0.30
PERIOD_FORK_MIN_SENTENCE = 0.30
# Period-only Matches with Ask under the claim bar: keep the best N.
# Exact / claim-bar cosine are uncapped.
PERIOD_ONLY_MATCH_CAP = 5
# Motif exact under the claim bar (often Club sense ≠ modern Ask): keep the best N
# so Ask-weak Motif exacts do not swamp the modern Sense of the Ask.
WEAK_MOTIF_MATCH_CAP = 6
# Archive-supported period cues: fewer than this triggers one refill invent.
# A single fork (wit → wits/critics) is too narrow a Motif window.
PERIOD_FORK_MIN_KEEP = 2
# Bare cosine neighbor: displayed sentence must keep this share of Ask cosine.
# Catches embedding spikes where the cue word is near the Ask but the line is
# a different idea. Unscored sentences are not parked by this gate.
BARE_COSINE_SENTENCE_SHARE = 0.70
# Light cue-strip check: after removing the period cue word, the sentence must
# still keep this share of its Ask cosine. Only judged when the full sentence
# Ask score clears PERIOD_SANS_CUE_MIN_FULL — otherwise leave other gates alone.
PERIOD_SANS_CUE_KEEP_SHARE = 0.55
PERIOD_SANS_CUE_MIN_FULL = 0.12
# A line that names the period probe often re-anchors near zero: the word is
# one token in a long sentence. Keep that line when the probe *word* is this
# close to the Ask. Far probes (scourge for Fascism, ~0.22) stay out.
PERIOD_FORK_WORD_MIN = 0.32
# Neighbor probes (not period spellings) are ranked by an archive sentence
# with the path word removed. The word cosine stays the rank only when that
# residue still matches the Ask. Below this share, the word was the score.
PROBE_SENTENCE_MIN_SIM = 0.42
PROBE_SENTENCE_POOL = 12
PROBE_SENTENCE_LINES = 4
# Candidate lines read per path word. The sentence judge scores them all and
# keeps the best, so database order does not decide which line represents a word.
PROBE_SENTENCE_ARCHIVE_LINES = 24
RESIDUE_HOLD_SHARE = 0.85
RESIDUE_HOLD_MIN_FULL = 0.20
# Mid-line Ask cosine for a period-exact hit whose probe word is not that near.
PERIOD_EXACT_ASK_FLOOR = 0.26
# Empty Matches: admit nearest Ask-scored neighbors ≥ this bar (Ask-cosine on desk).
# 0.40 ≈ “pretty good” modern-Ask neighbors; below that stays Not followed (not junk padding).
SOFT_FILL_FLOOR = 0.40
SOFT_FILL_TARGET = 5
SOFT_FILL_MIN_N = 3
# Comparable top hits (e.g. ribald → Chaucer + Tibbalds): Sense each path, then
# keep the elite score band across paths. 0.05 ≈ “within .02 or a bit higher.”
BEAR_DOWN_PEER_BAND = 0.05
MERGE_SCORE_BAND = 0.05
MAX_BEAR_DOWN_PATHS = 3

Phase = Literal[
    "intent", "search", "language", "topic", "echo", "reassess",
    "widen", "narrow", "bear_down", "need_focus", "brief", "guide", "done",
]
IntentKind = Literal["direct", "research"]
Verdict = Literal["narrow", "wide", "on_target", "off_target", "bear_down", "need_focus"]


class ResearchState(TypedDict, total=False):
    phase: Phase
    awaiting_user: bool
    reply: str
    agent: str
    messages: list[dict[str, str]]
    user_message: str
    intent_kind: IntentKind | str
    research_interest: str
    focus: str
    sense_query: str
    sound_query: str
    survey_queries: list[str]
    out_of_corpus: list[str]
    sources: list[str]
    works: list[str]
    relation: str
    min_syllables: int | None
    max_syllables: int | None
    survey: list[dict[str, str]]
    sense_hits: list[dict[str, Any]]
    sound_hits: list[dict[str, Any]]
    hits: list[dict[str, Any]]
    approved_hits: list[dict[str, Any]]
    # Sense retrieve this pass — kept so we can show lines considered but not held.
    _pass_hits: list[dict[str, Any]]
    # Broader Sense neighbors this pass (over-fetch) — source of Not Followed asides.
    _sense_pool: list[dict[str, Any]]
    # Accumulated across widen loops: retrieved, not approved (retune bait).
    _unfollowed: list[dict[str, Any]]
    stats: dict[str, Any]
    topic_note: str
    language_note: str
    echo_note: str
    quote_setup: str
    topic: str
    qualitative: str
    verdict: str
    loop_count: int
    target_n: int
    # None: show every claim-worthy line in the fetched neighborhood.
    result_cap: int | None
    tried_queries: list[str]
    emphasize: list[str]
    # Explicit period Sense candidates when the Ask has no archive claim.
    sense_forks: list[str]
    # Inspectable fork points: widen / bear_down / need_focus / brief
    decision_trail: list[dict[str, Any]]
    # Wall-clock marks for Figures → Search latency + terminal paste block.
    _latency_t0: float
    _latency_last: float
    _latency_marks: list[dict[str, Any]]
    _user_logged: bool
    _nearby_queries: list[str]
    # Typed fan-out labels (period_spelling, period_fork, …). Must stay on
    # this schema or LangGraph drops them before the next node reads them.
    _widen_meta: dict[str, Any]
    _vector_backend: str
    _next_query: str
    _bore_down: bool
    # Remaining bear-down Sense seeds (comparable top hits); empty when done.
    _bear_down_queue: list[str]
    # How many bear-down paths we launched this Ask (for elite merge).
    _bear_down_paths: int
    preview: str
    _preview_i: int
    # Contrary: invent status + opposing-concept records driving pole retrieve.
    _contrary_invent: str
    _contrary_concepts: list[dict[str, Any]]
    # Session steering for this Ask only (sent with the request; not gold).
    _contrary_ignore: list[str]
    _contrary_caps: dict[str, int]
    _contrary_uses: list[str]
    _contrary_neighbors: list[str]
    _contrary_dropped: list[str]
    _contrary_poles: list[str]
    # Poles this Contrary pass already searched. Must be a state field:
    # LangGraph drops keys that are not on this schema before the note is written.
    _contrary_exhausted: list[str]
    # True while this search can still ask Ollama for another set of poles.
    # The desk must not close while it is set.
    _contrary_retries_open: bool
    _contrary_reinvents: int


_threads: dict[str, ResearchState] = {}


def _model_matches(name: str) -> bool:
    return OLLAMA_MODEL in name or name.startswith(OLLAMA_MODEL)


def _ollama_ok() -> bool:
    try:
        r = httpx.get(f"{OLLAMA_BASE}/api/tags", timeout=2.0)
        r.raise_for_status()
        names = [m.get("name", "") for m in r.json().get("models", [])]
        return any(_model_matches(n) for n in names)
    except Exception:
        return False


# Invent stays on for unmapped Contrary Motifs (on demand only — never at
# API startup). Short ctx / short keep_alive: enough for a cousin-retry without
# parking the model in Metal all day.
_OLLAMA_INVENT_TIMEOUT = float(os.environ.get("OLLAMA_INVENT_TIMEOUT", "25"))
_OLLAMA_INVENT_NUM_PREDICT = int(os.environ.get("OLLAMA_INVENT_NUM_PREDICT", "64"))
_OLLAMA_INVENT_NUM_CTX = int(os.environ.get("OLLAMA_INVENT_NUM_CTX", "512"))
_OLLAMA_DEFAULT_NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "1024"))
# Brief residency after an invent so a same-Ask cousin-retry does not cold-load
# twice. Override with OLLAMA_KEEP_ALIVE=0 to unload immediately.
_OLLAMA_KEEP_ALIVE = os.environ.get("OLLAMA_KEEP_ALIVE", "5m")
# Metal buffers are wired (unswappable) on Apple Silicon. A load that pushes
# wired memory past physical RAM freezes or reboots the machine, so refuse a
# cold load unless this much non-wired memory remains after the weights.
_OLLAMA_MIN_HEADROOM_GB = float(os.environ.get("OLLAMA_MIN_HEADROOM_GB", "2.0"))

# Concepts the last invent pass named, including ones later filtered.
_last_contrary_tried: list[str] = []


def _remember_contrary_tried(names: list[str]) -> None:
    for name in names:
        t = " ".join(str(name or "").split()).strip()
        if t and t.lower() not in {x.lower() for x in _last_contrary_tried}:
            _last_contrary_tried.append(t)


# Last Ollama outcome for honest desk copy (not "no opposite exists").
# ok | down | low_memory | timeout | metal | server | empty | http
_last_ollama_status: str = "ok"
_last_ollama_detail: str = ""
_ollama_chat_lock = threading.Lock()


def _mac_memory() -> tuple[int, int] | None:
    """(total_bytes, wired_bytes) on macOS; None elsewhere or on read failure."""
    import sys
    if sys.platform != "darwin":
        return None
    try:
        import subprocess
        total = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
        out = subprocess.run(
            ["vm_stat"], capture_output=True, text=True, timeout=2
        ).stdout
        pm = re.search(r"page size of (\d+) bytes", out)
        wm = re.search(r"Pages wired down:\s+(\d+)", out)
        if not wm:
            return None
        page = int(pm.group(1)) if pm else 16384
        return total, int(wm.group(1)) * page
    except Exception:
        return None


def _ollama_model_state() -> tuple[int | None, bool]:
    """(pulled size in bytes or None if not pulled, already resident in /api/ps)."""
    size: int | None = None
    try:
        r = httpx.get(f"{OLLAMA_BASE}/api/tags", timeout=2.0)
        r.raise_for_status()
        for m in r.json().get("models", []) or []:
            if _model_matches(str(m.get("name") or "")):
                size = int(m.get("size") or 0)
                break
    except Exception as exc:
        _last_ollama_detail = str(exc)
        return None, False
    if size is None:
        return None, False
    loaded = False
    try:
        r = httpx.get(f"{OLLAMA_BASE}/api/ps", timeout=2.0)
        if r.status_code < 400:
            loaded = any(
                _model_matches(str(m.get("name") or ""))
                for m in r.json().get("models", []) or []
            )
    except Exception:
        pass
    return size, loaded


def _ollama_preflight() -> str:
    """Decide whether a chat may run without loading weights we cannot hold.

    Returns ``ok``, ``down`` (not serving / model not pulled), or
    ``low_memory`` (a cold load would leave under the headroom floor).
    Never loads weights.
    """
    global _last_ollama_status, _last_ollama_detail
    size, loaded = _ollama_model_state()
    if size is None:
        _last_ollama_status = "down"
        return "down"
    if loaded:
        return "ok"
    mem = _mac_memory()
    if mem is None or size <= 0:
        return "ok"
    total, wired = mem
    headroom = total - wired - size
    floor = _OLLAMA_MIN_HEADROOM_GB * 2**30
    if headroom < floor:
        _last_ollama_status = "low_memory"
        _last_ollama_detail = (
            f"{OLLAMA_MODEL} needs ~{size / 2**30:.1f} GB; "
            f"{(total - wired) / 2**30:.1f} GB of {total / 2**30:.0f} GB is not wired "
            f"(floor {_OLLAMA_MIN_HEADROOM_GB:.1f} GB after load)"
        )
        return "low_memory"
    return "ok"


def _classify_ollama_error(body: str, *, http_status: int | None = None) -> str:
    """Map Ollama error text to a desk status code."""
    low = (body or "").lower()
    if (
        "failed to create library" in low
        or "mtlcompiler" in low
        or "ggml_metal" in low
        or "metal" in low
    ):
        return "metal"
    if http_status and http_status >= 500:
        return "server"
    if http_status:
        return "http"
    return "server"


def _chat(
    system: str,
    user: str,
    *,
    json_mode: bool = False,
    json_schema: dict[str, Any] | None = None,
    timeout: float = 45.0,
    temperature: float = 0.3,
    num_predict: int | None = None,
    num_ctx: int | None = None,
    repeat_penalty: float | None = None,
) -> str:
    """Local Ollama round-trip. Never raises — empty string on miss/timeout.

    Sets ``_last_ollama_status`` / ``_last_ollama_detail`` for honest invent copy.
    Serialized so two Asks do not double-load the model.
    """
    global _last_ollama_status, _last_ollama_detail
    _last_ollama_detail = ""
    started = time.perf_counter()
    pre = _ollama_preflight()
    if pre != "ok":
        _search_trace(
            "ollama",
            status=pre,
            model=OLLAMA_MODEL,
            base=OLLAMA_BASE,
            detail=_last_ollama_detail,
        )
        return ""
    options: dict[str, Any] = {
        "temperature": float(temperature),
        "num_ctx": int(num_ctx if num_ctx is not None else _OLLAMA_DEFAULT_NUM_CTX),
    }
    if num_predict is not None:
        options["num_predict"] = int(num_predict)
    if repeat_penalty is not None:
        options["repeat_penalty"] = float(repeat_penalty)
    payload: dict[str, Any] = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "options": options,
        "keep_alive": _OLLAMA_KEEP_ALIVE,
    }
    if json_schema is not None:
        payload["format"] = json_schema
    elif json_mode:
        payload["format"] = "json"
    with _ollama_chat_lock:
        http_status = ""
        try:
            r = httpx.post(
                f"{OLLAMA_BASE}/api/chat", json=payload, timeout=timeout
            )
            http_status = str(r.status_code)
            if r.status_code >= 400:
                try:
                    err_body = str((r.json() or {}).get("error") or r.text or "")
                except Exception:
                    err_body = (r.text or "")[:300]
                _last_ollama_detail = err_body.strip()[:240]
                _last_ollama_status = _classify_ollama_error(
                    err_body, http_status=r.status_code
                )
                return ""
            msg = r.json().get("message") or {}
            text = str(msg.get("content") or "").strip()
            _last_ollama_status = "ok" if text else "empty"
            return text
        except httpx.TimeoutException:
            _last_ollama_status = "timeout"
            return ""
        except Exception as e:
            _last_ollama_status = "http"
            _last_ollama_detail = str(e)[:240]
            return ""
        finally:
            _search_trace(
                "ollama",
                status=_last_ollama_status,
                http=http_status,
                ms=int((time.perf_counter() - started) * 1000),
                model=OLLAMA_MODEL,
                base=OLLAMA_BASE,
                detail=_last_ollama_detail,
            )
            # No state here — callers that own ResearchState also stamp latency.marks.

_NEG_PREFIXES = ("un", "in", "im", "ir", "dis", "non", "anti")

def _is_prefix_negation(ask: str, pole: str) -> bool:
    a, p = ask.lower().strip(), pole.lower().strip()
    return any(p == pre + a for pre in _NEG_PREFIXES)

def _contrary_invent_fail_note(ask: str, status: str) -> str:
    """Honest copy when Motif invent did not produce usable poles."""
    a = ask or "this Ask"
    detail = (_last_ollama_detail or "").strip()
    if status == "low_memory":
        return (
            f"No contrary hold for “{a}” — invent skipped before loading "
            f"{OLLAMA_MODEL}: not enough free memory to load it safely. "
            f"Close heavy apps and retry, or use a smaller model "
            f"(OLLAMA_MODEL=qwen2.5:3b). Not “no opposite exists”."
            + (f" Detail: {detail}" if detail else "")
        )
    if status == "timeout":
        return (
            f"No contrary hold for “{a}” — Ollama invent timed out after "
            f"{_OLLAMA_INVENT_TIMEOUT:.0f}s (first load of {OLLAMA_MODEL} can be "
            f"slow; not “no opposite exists”). The load continues in the "
            f"background — retry Contrary in a moment."
        )
    if status == "down":
        return (
            f"No contrary hold for “{a}” — Ollama is not ready "
            f"(need serve + {OLLAMA_MODEL}). Sense SLM (gte-small) still ranked near-zeros "
            f"into Not followed; invent was skipped."
        )
    if status == "metal":
        return (
            f"No contrary hold for “{a}” — Ollama cannot load the model on Metal "
            f"(GPU compiler crashed; often after a forced reboot). "
            f"Quit Ollama fully (menu bar app too), then ./run_api.sh "
            f"--restart-ollama — then retry Contrary. Tags can look fine while "
            f"/api/chat is dead."
            + (f" Detail: {detail}" if detail else "")
        )
    if status == "server":
        return (
            f"No contrary hold for “{a}” — Ollama /api/chat returned an error "
            f"(invent did not run). Restart ollama serve and retry."
            + (f" Detail: {detail}" if detail else "")
        )
    if status == "cousins_only":
        tried = ", ".join(_last_contrary_tried[:6])
        return (
            f"No contrary hold for “{a}” — Ollama invent returned only "
            f"Sense SLM (gte-small) same-category cousins (filtered out)."
            + (f" Tried: {tried}." if tried else "")
            + " Cross out a tried word in the rendering and run Contrary again."
        )
    if status == "malformed":
        tried = ", ".join(_last_contrary_tried[:6])
        return (
            f"No contrary hold for “{a}” — Ollama answered, but no opposing "
            f"concept was clear enough to search."
            + (f" Tried: {tried}." if tried else "")
            + (f" Model said: {detail}" if detail and not tried else "")
            + " Near-zeros stay in Not followed."
        )
    if status in {"empty", "http"}:
        return (
            f"No contrary hold for “{a}” — Ollama invent returned nothing "
            f"usable ({status})."
            + (f" Detail: {detail}" if detail else "")
            + " Near-zeros stay in Not followed."
        )
    if status in {"ok", "cached", "curated", "session"}:
        tried = ", ".join(_last_contrary_tried[:6])
        if tried:
            return (
                f"No contrary hold for “{a}”. "
                f"Reinvented after {tried} held no passage."
            )
        return (
            f"No contrary hold for “{a}”. "
            f"Invent marked {status}, and no pole name was left to search."
        )
    return (
        f"No contrary hold for “{a}” "
        f"(need Ask-cosine ≤ {contrary_ceiling():.2f}; "
        f"no usable antithesis pole yet). "
        f"Near-zeros stay in Not followed."
    )


def _contrary_tried_names(state: "ResearchState | None") -> list[str]:
    """Poles this search actually named, even if a later round cleared the list."""
    names: list[str] = []
    seen: set[str] = set()
    bags: list[list[str]] = [
        [
            str(p).strip()
            for p in ((state or {}).get("_contrary_exhausted") or [])
        ],
        [
            str(c.get("concept") or "").strip()
            for c in ((state or {}).get("_contrary_concepts") or [])
        ],
        list(_last_contrary_tried),
    ]
    for bag in bags:
        for raw in bag:
            t = " ".join(str(raw or "").split()).strip()
            if not t or t.lower() in seen:
                continue
            seen.add(t.lower())
            names.append(t)
    return names


def _contrary_pre_close_invent(
    state: "ResearchState",
    ask: str,
    hits: list[dict[str, Any]],
) -> bool:
    """Reinvent poles before an empty Contrary desk closes.

    ``_contrary_close_note`` never calls the model. This does, and only
    from reassess, when another antonym round is still allowed. Uses the
    retry prompt (exhausted poles stay in the user message). True when a
    fresh pole was named and search should run again.
    """
    reinvents = int(state.get("_contrary_reinvents") or 0)
    if not _contrary_retries_open(state, hits, ask=ask, reinvents=reinvents):
        return False
    key = _interest_label(ask).strip().lower() + _ignore_cache_key(state)
    _contrary_pole_cache.pop(key, None)
    n_bar = sum(1 for h in hits if _clears_contrary_cosine_bar(h))
    if n_bar:
        state["preview"] = (
            f"Contrary · {n_bar} cosine hold(s) for “{ask}” — reinventing poles…"
        )
    else:
        state["preview"] = f"no hold for “{ask}” — reinventing poles…"
    _emit_custom_progress(state, step="contrary-reinvent", partial=False)
    state["_contrary_force_retry"] = True
    try:
        poles = _contrary_pole_queries(ask, state=state)
    finally:
        state["_contrary_force_retry"] = False
    exhausted = {
        str(p).strip().lower()
        for p in (state.get("_contrary_exhausted") or [])
        if str(p).strip()
    }
    fresh = [p for p in poles if p.strip().lower() not in exhausted]
    state["_contrary_reinvents"] = reinvents + 1
    if not fresh:
        return False
    state["_contrary_retries_open"] = True
    neighbors = list(state.get("_contrary_neighbor_poles") or [])
    _contrary_pole_cache[key] = (list(fresh), [], neighbors)
    return True


def _clears_contrary_cosine_bar(hit: dict[str, Any]) -> bool:
    """True when Ask-cosine is already at or below the contrary ceiling."""
    if hit.get("soft_fill"):
        return False
    from text_clean import is_editor_prose_in_verse

    # # body = str(hit.get("full_text") or hit.get("text") or hit.get("match_text") or "")
    # body = str(hit.get("match_text") or hit.get("full_text") or hit.get("text") or "")
    # # if is_editor_prose_in_verse(body):
    # #     return False
    return float(hit.get("similarity") or 0) <= contrary_ceiling()


def _preserve_contrary_cosine_holds(state: "ResearchState") -> int:
    """Keep every cosine-bar line on Matches. Reinvent must not drop them.

    A failed line-reading, or a park into Not followed, does not erase a
    passage that already cleared Ask-cosine ≤ the contrary ceiling.
    """
    pool: list[dict[str, Any]] = []
    seen: set[tuple[Any, Any]] = set()
    for h in (
        list(state.get("approved_hits") or [])
        + list(state.get("hits") or [])
        + list(state.get("_pass_hits") or [])
        + list(state.get("_sense_pool") or [])
        + list(state.get("_unfollowed") or [])
    ):
        key = _hit_key(h)
        if key in seen:
            continue
        seen.add(key)
        if not _clears_contrary_cosine_bar(h):
            continue
        if h.get("legible") is False or h.get("valid") is False:
            continue
        tagged = dict(h)
        tagged.setdefault("legible", True)
        tagged.setdefault("valid", True)
        pool.append(tagged)
    if not pool:
        return 0
    fresh = _approve_hits(state, pool)
    kept = {_hit_key(h) for h in (state.get("approved_hits") or [])}
    kept_fp = {
        _text_fingerprint(h)
        for h in (state.get("approved_hits") or [])
        if _text_fingerprint(h)
    }
    prior = []
    for h in state.get("_unfollowed") or []:
        if _hit_key(h) in kept:
            continue
        fp = _text_fingerprint(h)
        if fp and fp in kept_fp:
            continue
        prior.append(h)
    state["_unfollowed"] = prior
    return len(fresh)


def _contrary_close_note(ask: str, state: "ResearchState | None") -> str:
    """Empty Contrary desk copy. Never calls Ollama.

    Reinvent lives in ``_contrary_pre_close_invent``, run from reassess
    before this note is written. The cosine fallback is only for a status
    this function does not know. A pole that was named must not disappear
    into “no usable pole yet”.
    """
    names = _contrary_tried_names(state)
    a = ask or "this Ask"
    invent = str((state or {}).get("_contrary_invent") or "")
    # Cousins were named and filtered, not searched as antithesis poles.
    if invent == "cousins_only" and not (state or {}).get("_contrary_exhausted"):
        return _contrary_invent_fail_note(a, invent)
    exhausted = [
        " ".join(str(p).split()).strip()
        for p in ((state or {}).get("_contrary_exhausted") or [])
        if str(p).strip()
    ]
    if names:
        if exhausted:
            # Only poles that were actually searched. Filtered cousins sit in
            # _last_contrary_tried and must not be reported as a passage search.
            lead = f"Reinvented after {', '.join(exhausted[:6])} held no passage."
        else:
            lead = (
                f"Every opposing path was measured against this Ask. "
                f"Tried: {', '.join(names[:6])}."
            )
        return f"No contrary hold for “{a}”. {lead}"
    return _contrary_invent_fail_note(
        a, invent or "empty"
    )


def _append(state: ResearchState, agent: str, text: str) -> None:
    """User-facing turn (Agent 1)."""
    state.setdefault("messages", []).append({"role": "assistant", "agent": agent, "text": text})
    state["reply"] = text
    state["agent"] = agent


def _note(state: ResearchState, agent: str, text: str) -> None:
    """Specialist log — does not replace the user-facing reply."""
    state.setdefault("messages", []).append({"role": "assistant", "agent": agent, "text": text})


def _log_user(state: ResearchState) -> None:
    if state.get("_user_logged"):
        return
    msg = (state.get("user_message") or "").strip()
    state.setdefault("messages", []).append({"role": "user", "agent": "user", "text": msg})
    state["_user_logged"] = True


INTENT = (
    "You are Agent 1 at the first turn of ScriblerBot. Classify the utterance.\n"
    "kind=direct: they are addressing YOU — greetings, who you are, how Ask works.\n"
    "kind=research: they want lines from the Scriblerus archive.\n"
    "JSON only, one of:\n"
    '{"kind":"direct","answer":"brief reply"}\n'
    '{"kind":"research","interest":"short motif or topic label, not the whole sentence"}'
)

_CAP_STOP = {
    "the", "and", "but", "for", "with", "from", "this", "that", "when", "then",
    "thus", "yet", "nor", "not", "his", "her", "him", "their", "our", "your",
    "all", "some", "such", "these", "those", "while", "where", "what", "who",
    "whose", "which", "into", "upon", "over", "under", "after", "before",
    "great", "high", "more", "than", "they", "them", "she", "you", "its",
    "how", "why", "let", "now", "nor", "each", "both", "once", "here", "there",
    "still", "even", "ever", "never", "only", "also", "most", "many", "much",
    "like", "through", "against", "among", "between", "without", "within",
}

_COMMON_NOUNS = {
    "lives", "life", "death", "fate", "love", "time", "nature", "heaven",
    "earth", "world", "man", "men", "king", "kings", "god", "gods", "soul",
    "souls", "heart", "night", "day", "war", "peace", "fire", "blood", "hand",
    "hands", "eyes", "arms", "head", "mind", "name", "power", "rage", "pain",
    "joy", "fear", "hope", "care", "woe", "woes", "tears", "voice", "word",
    "words", "lines", "verse", "poem", "book",
}

_NAME_GAZETTEER: dict[str, tuple[str, str]] = {
    "jove": ("Jove", "god"),
    "jupiter": ("Jove", "god"),
    "zeus": ("Zeus", "god"),
    "apollo": ("Apollo", "god"),
    "phoebus": ("Phoebus", "god"),
    "minerva": ("Minerva", "god"),
    "pallas": ("Pallas", "god"),
    "athene": ("Athene", "god"),
    "athena": ("Athena", "god"),
    "juno": ("Juno", "god"),
    "hera": ("Hera", "god"),
    "venus": ("Venus", "god"),
    "mars": ("Mars", "god"),
    "neptune": ("Neptune", "god"),
    "pluto": ("Pluto", "god"),
    "hades": ("Hades", "god"),
    "dis": ("Dis", "god"),
    "styx": ("Styx", "place"),
    "tartarus": ("Tartarus", "place"),
    "acheron": ("Acheron", "place"),
    "erebus": ("Erebus", "place"),
    "proserpine": ("Proserpine", "god"),
    "persephone": ("Persephone", "god"),
    "cerberus": ("Cerberus", "thing"),
    "elysium": ("Elysium", "place"),
    "phlegethon": ("Phlegethon", "place"),
    "cocytus": ("Cocytus", "place"),
    "mercury": ("Mercury", "god"),
    "diana": ("Diana", "god"),
    "cupid": ("Cupid", "god"),
    "thetis": ("Thetis", "god"),
    "vulcan": ("Vulcan", "god"),
    "bacchus": ("Bacchus", "god"),
    "achilles": ("Achilles", "person"),
    "hector": ("Hector", "person"),
    "agamemnon": ("Agamemnon", "person"),
    "menelaus": ("Menelaus", "person"),
    "ulysses": ("Ulysses", "person"),
    "odysseus": ("Odysseus", "person"),
    "priam": ("Priam", "person"),
    "helen": ("Helen", "person"),
    "paris": ("Paris", "person"),
    "aeneas": ("Aeneas", "person"),
    "ajax": ("Ajax", "person"),
    "nestor": ("Nestor", "person"),
    "patroclus": ("Patroclus", "person"),
    "diomed": ("Diomed", "person"),
    "diomedes": ("Diomedes", "person"),
    "sarpedon": ("Sarpedon", "person"),
    "andromache": ("Andromache", "person"),
    "homer": ("Homer", "person"),
    "pope": ("Pope", "person"),
    "dulness": ("Dulness", "god"),
    "cibber": ("Cibber", "person"),
    "theobald": ("Theobald", "person"),
    "belinda": ("Belinda", "person"),
    "scriblerus": ("Scriblerus", "person"),
    "martinus": ("Martinus Scriblerus", "person"),
    "gulliver": ("Gulliver", "person"),
    "olympus": ("Olympus", "place"),
    "troy": ("Troy", "place"),
    "trojan": ("Trojans", "person"),
    "trojans": ("Trojans", "person"),
    "ilium": ("Ilium", "place"),
    "argos": ("Argos", "place"),
    "greece": ("Greece", "place"),
    "ida": ("Ida", "place"),
    "scamander": ("Scamander", "place"),
    "lilliput": ("Lilliput", "place"),
    "grubstreet": ("Grub Street", "place"),
    "fossile": ("Fossile", "person"),
    "plotwell": ("Plotwell", "person"),
    "plotw": ("Plotwell", "person"),
    "clink": ("Clink", "person"),
    "lemnos": ("Lemnos", "place"),
    "nereid": ("Nereid", "god"),
    "nereids": ("Nereids", "god"),
    "gorgon": ("Gorgon", "thing"),
}

_KIND_PROTOTYPES = (
    ("god", "an Olympian god or goddess, Jove Apollo Minerva, a divine epithet"),
    ("person", "a named mortal king hero poet or speaker"),
    ("place", "a city land river mountain or kingdom"),
    ("event", "a battle feast voyage quarrel or judgment"),
    ("thing", "a weapon ship crown altar or physical object"),
)

_STORY_SHAPES = (
    "a god appears, is invoked, or displays awful power",
    "mortal kings are compared with a god or king of kings",
    "a hero speaks in anger, pride, or vengeance",
    "a battle or contest is joined",
    "counsel, embassy, or court speech",
    "lament, prayer, or supplication",
    "satire of dullness, false sublime, or Grub Street",
    "precepts on writing, criticism, taste, or how to judge a poem",
    "moral character, virtue, vice, or advice to a living patron",
)
_SHAPE_SAY = (
    "divine presence or invocation",
    "kings set against a god",
    "anger, pride, or vengeance",
    "a battle or contest",
    "counsel or court speech",
    "lament or prayer",
    "satire of dullness",
    "critical precept",
    "moral precept",
)
_SHAPE_FLOOR = 0.42
_SHAPE_MARGIN = 0.08

_KIND_VECS = None
_SHAPE_VECS = None

ASK_GUIDANCE = (
    "Ask the literary corpus. Sense retrieval runs on your question; "
    "then you can Provide context or Explore sound on a line."
)

DIRECT_FALLBACK = ASK_GUIDANCE

# Consideration floor for Similar: retrieve / rank / Not Followed edge.
# 0.40 ≈ 99.9th percentile of Ask vs a random archive line. Clearing it is
# eligibility, not Match credential. Motif/period/DNB may seat at this floor;
# Motif-less bare cosine needs ``UNSUPPORTED_APPROVE_SIM``.
RESEARCH_MIN_SIM = 0.40
# Motif-less Match approval for bare Ask-cosine (no Motif/period/DNB seat).
UNSUPPORTED_APPROVE_SIM = 0.55
# Contrary Matches: Ask-cosine must be at or below this (more negative = stronger antithesis).
# Geometric contrary is weak (Sense SLM (gte-small) ≠ antonymy) — −0.10 kept bubble→plantations noise;
# −0.14 parks that without requiring a hand antonym map. Optional `_MOTIF_ANTONYMS`
# probes can also claim (see `_hit_contrary_claim_worthy`); pad Motif pairs are gold.
RESEARCH_MAX_SIM_OPPOSITE = -0.14
# Tune popout range. Defaults stay the two constants above.
SIMILAR_BAR_LO = 0.25
SIMILAR_BAR_HI = 0.70
CONTRARY_BAR_LO = -0.40
CONTRARY_BAR_HI = 0.0
# Ranked neighborhood when the reader sets no result cap.
UNCAPPED_FETCH = 80

_bar_override: dict[str, float | None] = {"similar": None, "contrary": None}


def claim_sim() -> float:
    """Similar consideration floor for this Ask. 0.40 unless the tune popout moved it."""
    value = _bar_override["similar"]
    return RESEARCH_MIN_SIM if value is None else float(value)


def unsupported_approve_sim() -> float:
    """Bare Ask-cosine may enter Matches only at/above this (Motif-less desks)."""
    return max(claim_sim(), UNSUPPORTED_APPROVE_SIM)


def contrary_ceiling() -> float:
    """Geometric contrary ceiling for this Ask. −0.14 unless the tune popout moved it."""
    value = _bar_override["contrary"]
    return RESEARCH_MAX_SIM_OPPOSITE if value is None else float(value)


def _clamp_bar(value: Any, lo: float, hi: float) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:
        return None
    return max(lo, min(hi, number))


def result_cap_of(value: Any) -> int | None:
    """Positive cap, or None when the reader asked for no max."""
    if value is None or value == "":
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    if number <= 0:
        return None
    return max(1, min(UNCAPPED_FETCH, number))


def bind_ask_bars(payload: dict[str, Any]) -> tuple[float | None, float | None]:
    """Apply this Ask's tune popout for the rest of the request."""
    previous = (_bar_override["similar"], _bar_override["contrary"])
    similar = _clamp_bar(payload.get("similar_min"), SIMILAR_BAR_LO, SIMILAR_BAR_HI)
    contrary = _clamp_bar(payload.get("contrary_max"), CONTRARY_BAR_LO, CONTRARY_BAR_HI)
    if similar is not None:
        _bar_override["similar"] = similar
    if contrary is not None:
        _bar_override["contrary"] = contrary
    return previous


def release_ask_bars(previous: tuple[float | None, float | None]) -> None:
    _bar_override["similar"], _bar_override["contrary"] = previous


# Motif-pole claim (Sense-SLM-only probes — no lexical land@1.0 flood):
# · probe ≥ 0.56 → strong enough without verse shape
# · probe ≥ SOFT_FILL_FLOOR (0.40) + couplet/poem shape → Club Motif lines
#   (e.g. bubble→substance “proves the substance true” ~0.45)
RESEARCH_ANTITHESIS_PROBE_MIN = SOFT_FILL_FLOOR
RESEARCH_ANTITHESIS_ASK_MAX = SOFT_FILL_FLOOR
# Cap Motif-pole contrary holds so one pole ("land") cannot flood Matches.
RESEARCH_ANTITHESIS_HOLD_MAX = 8
RESEARCH_RANGE_MIN = 0.35
RESEARCH_ON_TARGET_MEAN = 0.60
NEIGHBOR_PROBE_MIN = 0.12  # still Sense-SLM/torch; too weak to keep, used to seed synonym passes
FAN_NODE = 12
FAN_EDGE = 4

# Period antitheses for Contrary Asks — Club/period poles, not WordNet.
# Used as *probes* (retrieve as Similar to the opposite word); desk Sense stays
# Ask-cosine. Claim = strong probe + Ask below Similar bar (see claim helper).
_MOTIF_ANTONYMS: dict[str, tuple[str, ...]] = {
    "intelligence": (
        "dulness",
        "dullness",
        "folly",
        "ignorance",
        "stupidity",
        "blockhead",
    ),
    "wit": ("dulness", "dullness", "folly", "dunce", "blockhead"),
    "sense": ("dulness", "dullness", "folly", "nonsense"),
    "reason": ("folly", "passion", "madness", "enthusiasm"),
    "virtue": ("vice", "folly", "corruption"),
    "vice": ("virtue",),
    "wisdom": ("folly", "dulness", "dullness", "ignorance"),
    "learning": ("ignorance", "dulness", "dullness", "illiteracy"),
    "knowledge": ("ignorance", "dulness", "dullness"),
    "truth": ("falsehood", "lying", "flattery"),
    "pride": ("humility", "modesty"),
    "vanity": ("modesty", "humility"),
    "ambition": ("contentment", "retirement"),
    "war": ("peace",),
    "peace": ("war",),
    "light": ("darkness", "night", "gloom"),
    "day": ("night",),
    "heaven": ("hell",),  # literary pole only — not a religion dump seed alone
    "hope": ("despair", "fear"),
    "love": ("hate", "indifference"),
    "beauty": ("ugliness", "deformity"),
    "order": ("chaos", "confusion", "anarchy"),
    "nature": ("art", "affectation"),
    # Speculative bubble (South Sea / paper-credit) → solid worth, land, honesty.
    "bubble": (
        "substance",
        "solidity",
        "land",
        "honesty",
        "thrift",
        "solid worth",
        "reality",
    ),
    "bubbles": (
        "substance",
        "solidity",
        "land",
        "honesty",
        "thrift",
        "solid worth",
        "reality",
    ),
    # Fear / scary Motif → period calm, courage, ease (not near-zero prose noise).
    "scary": (
        "courage",
        "boldness",
        "valour",
        "valor",
        "safety",
        "security",
        "calm",
        "ease",
        "delight",
        "mirth",
        "joy",
        "confidence",
        "undaunted",
    ),
    "scared": (
        "courage",
        "boldness",
        "valour",
        "safety",
        "calm",
        "ease",
        "delight",
    ),
    "afraid": (
        "courage",
        "boldness",
        "valour",
        "safety",
        "calm",
        "undaunted",
        "confidence",
    ),
    "fright": (
        "courage",
        "boldness",
        "valour",
        "safety",
        "calm",
        "ease",
        "delight",
        "mirth",
    ),
    "fear": (
        "courage",
        "boldness",
        "valour",
        "safety",
        "hope",
        "confidence",
        "undaunted",
    ),
}

# Period / Scriblerian motif expansions when exact token is scarce in the archive.
# Sense SLM (gte-small) WordPiece nearby-words often fail on rare lemmas like "automaton".
_MOTIF_SYNONYMS: dict[str, tuple[str, ...]] = {
    "automaton": (
        "automata",
        "clock-work",
        "clockwork",
        "engine",
        "engines",
        "machine",
        "machines",
        "machinery",
        "mechanic",
        "puppet",
        "puppets",
        "mechanism",
    ),
    "automata": (
        "automaton",
        "clock-work",
        "clockwork",
        "engine",
        "machine",
        "machines",
        "machinery",
        "mechanic",
        "puppet",
        "mechanism",
    ),
    # Modern sterile Asks → same Club machinery pole (word "robot" is not in archive).
    "robot": (
        "automaton",
        "automata",
        "clock-work",
        "clockwork",
        "engine",
        "engines",
        "machine",
        "machines",
        "machinery",
        "mechanic",
        "puppet",
        "puppets",
        "mechanism",
    ),
    "robots": (
        "automaton",
        "automata",
        "machine",
        "machines",
        "machinery",
        "engine",
        "puppet",
        "mechanism",
    ),
    "android": (
        "automaton",
        "automata",
        "machine",
        "machines",
        "puppet",
        "mechanism",
        "clock-work",
    ),
    "androids": (
        "automaton",
        "machine",
        "machines",
        "puppet",
        "mechanism",
    ),
    # Sterile modern Ask: archive Motif is thin; Sense SLM (gte-small) fans "disposd" lookalikes.
    "disproportion": (
        # Cross-stem first — Ask-family spellings are Motif already, not widen gold.
        "disparity",
        "inequality",
        "unevenness",
        "incongruity",
        "disproportiond",
        "disproportioned",
        "disproportions",
        "disproportionate",
    ),
    "disproportions": (
        "disparity",
        "inequality",
        "disproportion",
        "disproportiond",
        "disproportioned",
    ),

    # British/American + near-period doubt lexicon — NOT religious antonyms like "faith".
    "skepticism": (
        "scepticism",
        "sceptical",
        "skeptical",
        "sceptic",
        "skeptic",
        "doubt",
        "doubting",
        "incredulity",
        "unbelief",
    ),
    "scepticism": (
        "skepticism",
        "sceptical",
        "skeptical",
        "sceptic",
        "skeptic",
        "doubt",
        "doubting",
        "incredulity",
        "unbelief",
    ),
    "skeptical": ("sceptical", "skepticism", "scepticism", "doubt", "sceptic", "skeptic"),
    "sceptical": ("skeptical", "skepticism", "scepticism", "doubt", "sceptic", "skeptic"),
    # Modern emotion Asks → period fright / fear lexicon (scary ̸∈ archive).
    "scary": (
        "fright",
        "frights",
        "frighted",
        "frightened",
        "affright",
        "affrighted",
        "fear",
        "fears",
        "fearful",
        "terror",
        "terrors",
        "dread",
        "dreadful",
        "horror",
        "horrors",
        "awful",
        "awfuls",
    ),
    "scared": (
        "fright",
        "frighted",
        "frightened",
        "affright",
        "affrighted",
        "fear",
        "fearful",
        "terror",
        "dread",
    ),
    "frightening": (
        "fright",
        "frighted",
        "affright",
        "terror",
        "dread",
        "dreadful",
        "horror",
        "awful",
    ),
    "afraid": (
        "fright",
        "frighted",
        "affright",
        "fear",
        "fearful",
        "terror",
        "dread",
    ),
}

# Single-token widen bait that too easily becomes a keyword dump in this corpus.
_WIDEN_BLOCKLIST = {
    "faith", "god", "gods", "lord", "christ", "heaven", "hell", "soul", "souls",
    "love", "man", "men", "nature", "world", "life", "death", "time", "truth",
    "power", "king", "queen", "heart", "mind", "good", "evil", "sin", "grace",
    # High-frequency verse glue — never a Sense probe (floods the desk).
    "another", "others", "other", "thing", "things", "place", "places",
    "great", "little", "every", "never", "still", "first", "last",
    "people", "nothing", "something", "everything", "anything", "someone",
    "anyone", "myself", "himself", "herself", "itself", "without", "within",
    "before", "after", "under", "about", "those", "these", "their", "there",
    "where", "which", "while", "whose", "would", "could", "should", "shall",
}


def _motif_synonym_queries(query: str) -> list[str]:
    """Hand period near-synonyms for short motif Asks (not WordNet)."""
    q = _interest_label(query).strip().lower()
    if not q:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for span in re.findall(r"[a-z]+(?:-[a-z]+)?", q):
        for syn in _MOTIF_SYNONYMS.get(span, ()):
            low = syn.lower()
            if low == q or low in seen:
                continue
            seen.add(low)
            out.append(syn)
    return out


def _dnb_alias_queries(query: str, *, limit: int = 3) -> list[str]:
    """DNB (1885–1900) entity / title aliases as typed ``dnb_alias`` widen bait.

    Offline cache only (``data/dnb_aliases/``). Not a passage index; does not
    touch Club Sense retrieve. Empty when the cache was never built.
    """
    q = _interest_label(query).strip()
    if not q:
        return []
    try:
        from training import dnb_aliases
    except ImportError:
        return []
    dnb_aliases.ensure_cached(download=False)
    out: list[str] = []
    used: set[str] = set()
    for probe in dnb_aliases.resolve_probes(q, limit=max(1, int(limit))):
        t = " ".join((probe or "").split())
        if not t or t.lower() == q.lower() or t.lower() in used:
            continue
        # Entity bridges rarely share a stem (Friends↛Quakers); allow like period forks.
        if not _widen_query_ok(q, t, semantic=True):
            continue
        used.add(t.lower())
        out.append(t)
    return out


def _motif_antonym_queries(query: str) -> list[str]:
    """Hand period antitheses for Contrary Asks (not WordNet, not Sense SLM (gte-small) negation)."""
    q = _interest_label(query).strip().lower()
    if not q:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for span in re.findall(r"[a-z]+(?:-[a-z]+)?", q):
        for ant in _MOTIF_ANTONYMS.get(span, ()):
            low = ant.lower()
            if low == q or low in seen:
                continue
            seen.add(low)
            out.append(ant)
    return out


_PERIOD_FORK_PROMPT = (
    # "You name 18th-century English for one Ask. "
    # "Return 2–4 words an essayist of that century would write for the SAME meaning. "
    # "Use the period word, not a later scientific or technical term. "
    # "Each one must be a real synonym of the Ask. "
    # "Do not return a stock satire noun or a different topic. "
    # "If you cannot name a true synonym, return {\"forks\":[]}. "
    # "JSON only: {\"forks\":[\"...\"]}"
    "You name 18th-century English for one Ask. "
    "Return 2–4 words an essayist of that century would write for the SAME meaning. "
    "Use the period word, not a later scientific or technical term. "
    "Reject broad, high-frequency 18th-century moral catch-alls (e.g., 'unjust', 'vicious', 'sinful') "
    "if their ordinary opposite is a different concept (like 'just'). The contrary must specifically "
    "invert the target's core mechanism—for 'accountable', the mechanism is being answerable or bound "
    "to a reckoning; its contrary must name absolute irresponsibility, lawless autonomy, or 'unaccountable' status."
    "If you cannot name a true synonym, return {\"forks\":[]}. "
    "JSON only.\n\n"
    "Ask: anger\n"
    "{\"forks\":[\"wrath\",\"choler\",\"rage\"]}\n\n"
    "Ask: accountable\n"
    "{\"forks\":[\"answerable\",\"liable\"]}\n\n"
    "Ask: poverty\n"
    "{\"forks\":[\"indigence\",\"want\",\"penury\"]}\n\n"
    "Ask: smartphone\n"
    "{\"forks\":[]}\n\n"
    "Ask: "
)
_SIMILAR_PERIOD_FORK_PROMPT = (
    "You help search 18th-century English texts (Pope, Swift, Gay, Defoe, Addison).\n"
    "Given one Ask, name 2-4 single words or short frozen phrases an essayist or poet of that century would use for the SAME idea or state.\n"
    "If the Ask contains multiple words, treat it as a single, unbreakable conceptual unit. Do not split the words or create forks based on an isolated single word from the phrase.\n"
    "If the Ask is a modern word that did not exist then, name the older words people used for that idea.\n"
    "Return at least two forks when period equivalents exist.\n"
    "Fork #1 only: the plainest common period word for the idea "
    "(not rare, technical, or Latinate when a plainer synonym exists).\n"
    "Fork #2 (and later): may be a more precise period equivalent — including "
    "Latinate or scholastic terms — when that word actually names the same idea "
    "in these texts (e.g. foresight then prescience; understanding then intellect).\n"
    "Do not fill later slots with looser neighbours just to avoid Latinate precision.\n"
    "Each word must mean the idea itself, not an opposite, a cause, a result, or a neighbouring topic.\n"
    "Same doctrinal or thematic field is not enough: the words must be interchangeable for the Ask's idea.\n"
    "When the Ask is polysemous, translate the primary modern abstract sense "
    "(faculty, quality, doctrine), not a Club sense that only shares the spelling.\n"
    "Prefer a period word whose ordinary Club use is the Ask idea. A word that can "
    "touch the Ask in one sense but usually means something else in these texts is a "
    "weak fork — omit it when a clearer equivalent exists.\n"
    "If the Ask has no period equivalent, return {\"forks\":[]}.\n"
    "Output JSON only. Do not include any commentary, prose, quotes, or conversational text.\n\n"
    "Ask: anger\n"
    "{\"forks\":[\"wrath\",\"choler\",\"rage\"]}\n\n"
    "Ask: accountable\n"
    "{\"forks\":[\"answerable\",\"liable\"]}\n\n"
    "Ask: empathy\n"
    "{\"forks\":[\"compassion\",\"sympathy\",\"fellow-feeling\"]}\n\n"
    "Ask: foreknowledge\n"
    "{\"forks\":[\"foresight\",\"prescience\"]}\n\n"
    "Ask: smartphone\n"
    "{\"forks\":[]}\n\n"
    "Ask: grand tour\n"
    "{\"forks\":[\"travel\",\"courtly circuit\",\"expedition\",\"errantry\"]}\n\n"
    "Ask: false praise\n"
    "{\"forks\":[\"flattery\",\"flummery\",\"puffery\",\"blandishment\"]}\n\n"
    "Ask: unify\n"
    "{\"forks\":[\"unite\",\"union\",\"united\"]}\n\n"
    "Ask: "
)
_SIMILAR_PERIOD_VERIFY_PROMPT = (
    "You check 18th-century word choices for a search. The target may be a modern word "
    "that did not exist then, so judge by the idea it names, not by whether the old word "
    "is an exact dictionary synonym. For each term set same_meaning = true when an "
    "18th-century writer would use that term for the same idea or state as the target "
    "(a close synonym or the period way of saying it; part of speech may differ). "
    "Set same_meaning = false when the term is an opposite, or only a related topic, "
    "cause, result, or member of the same field (target 'order': 'rank' is false; "
    "target 'accountability': 'punishment' is false; "
    "target 'foreknowledge': 'providence' is false — divine care is not knowing beforehand; "
    "'foresight' and 'prescience' are true). "
    "When the target is polysemous, judge against its primary modern abstract sense. "
    "Set same_meaning = false when the term's ordinary 18th-century use is a different "
    "idea from that sense, even if a rarer sense of the term could touch the target. "
    "Return one verdict per term, in the same order, copying each term exactly. "
    "Examples: target 'anger': wrath true, calm false. "
    "target 'ambivalence': doubt true, irresolution true, banquet false. "
    'JSON only: {"verdicts":[{"term":"...","same_meaning":true}]}'
)

# Discover opposing concepts when no hand map — not Sense SLM (gte-small) cousins (moth/bird).
_CONTRARY_CONCEPT_FIELDS = (
    "Steps, in order. JSON only. "
    "1. synonym: a period word that MEANS the target (a true synonym). "
    "Empty string if none is compelling. A loose trait is not a synonym. "
    "2. senses: when the target is both a verb and a noun, one entry for "
    "each (pos verb|noun, synonym, antonym, cues). Keep both. Do not choose "
    "a part of speech. direct_antonym: only when there is one part of "
    "speech, a period word whose natural opposite IS the target or that "
    "synonym. Empty if none is compelling. A side adjective is not an "
    "antonym. A word for the target's own condition is not an antonym. "
    "3. If there is no direct antonym and no second part of speech, name "
    "at least three primary characteristics the target actually has (not a "
    "paraphrase of the whole term). For each, give one antonym: a word an "
    "18th-century writer would use for the opposite of that characteristic. "
    "4. poles (opposing words): the sense antonyms, then the best of the "
    "other antonyms from different characteristics. Leave out the target's "
    "own condition. Each pole: concept "
    "(1–2 period words, never a modern -lessness/-ization coinage), quality "
    "(the characteristic it reverses), relation (antonym | contrary), "
    "rationale (≤12 words), cues (2–5 period synonyms of THAT antonym — "
    "not the target, not the characteristic's other pole). "
    "Example. Target term: order\n"
    '{"synonym":"","direct_antonym":"","senses":[],'
    '"characteristics":['
    '{"quality":"arrangement","antonym":"confusion","cues":["disorder","tumult"]},'
    '{"quality":"rank","antonym":"levelling","cues":["equality","parity"]},'
    '{"quality":"regularity","antonym":"chaos","cues":["anarchy","discord"]}],'
    '"poles":['
    '{"concept":"confusion","quality":"arrangement","relation":"contrary",'
    '"rationale":"negates the arrangement itself","cues":["disorder","tumult"]},'
    '{"concept":"levelling","quality":"rank","relation":"contrary",'
    '"rationale":"abolishes degrees of rank","cues":["equality","parity"]}]}'
)

_CONTRARY_USE_N = 5
# A target that names an order, ranking or system has no antonym among its
# own members: a rung or rank inside it is the same kind, not its contrary.
_CONTRARY_STRUCTURE_RULE = (
    "If the target names an order, hierarchy, scale, chain or system, a "
    "member, rank or position inside it is wrong. The contrary is what "
    "negates the order itself: its absence, break, levelling or confusion. "
)
# Models invert a low-value target into more low-value words (trifle -> junk).
_CONTRARY_AXIS_RULE = (
    "First name, silently, the axis the target is judged on (worth, weight, "
    "size, truth, strength, virtue, order). The pole sits at the OPPOSITE END of "
    "that axis. Another word from the same end as the target is a synonym, not "
    "a pole, even when it sounds like a contrast. Reverse what the target "
    "is valued or judged for; do not restate its low or high standing. "
)
_CONTRARY_POLE_FORK_PROMPT = (
    "You invent Contrary Motif poles for an 18th-century English archive. "
    "Decide from the target term. "
    "A pole is wrong if it is the same kind as the target, a near-synonym, "
    "a part, or a habitat; if it is a related species or same-class living "
    "thing; if it is a stock satire word that does not reverse the target; "
    "if it is a flat, global generality that reduces the target to a broad elemental "
    "binary while dropping the specific mechanical, social, or systemic components of "
    "the input term; if it isolates one minor trait while ignoring the target's "
    "primary structural framework; or if it only opposes a word the target is not. "
    "The opposite of a characteristic is not the opposite of the target unless "
    "that characteristic is a real, defining trait of the target. "

    "A verb sense and a noun sense are both poles. Do not choose between "
    "them. A side trait does not stand in for either sense. "
    "A word for the target's own condition is the same kind, not a pole. "
    "A later material or device is not a period opposite. "
    "When there is no compelling direct antonym, the target is inverted "
    "by a representation that combines several reversed characteristics, "
    "not by one incidental word. Compare antonyms from several "
    "primary characteristics of the target. "
    "A word whose ordinary opposite is some other word is not a contrast "
    "unless that other word is a primary trait of the target. "

    "If the target term or its primary characteristic can be inverted by a standard "
    "period negation prefix (such as ir-, un-, in-, dis-, or non-), you MUST include "
    "that direct morphological opposite in your list of poles (e.g., target 'responsible' "
    "MUST yield 'irresponsible', target 'accountable' MUST yield 'unaccountable'). "
    "Do not drop the negative prefix to return the positive base word."
    
    + _CONTRARY_AXIS_RULE
    + _CONTRARY_STRUCTURE_RULE
    + _CONTRARY_CONCEPT_FIELDS
)
_CONTRARY_POLE_RETRY_PROMPT = (
    "Prior poles were unusable: one incidental trait, a same-kind cousin, "
    "a related species, or a word whose real opposite is not the target. "
    "A same-class living thing is not an opposite. One incidental word "
    "is not the opposite of the target. If a compelling synonym or "
    "direct antonym exists, use that. Otherwise name antonyms of several "
    "primary characteristics — the inversion is their combination. "
    + _CONTRARY_AXIS_RULE
    + _CONTRARY_STRUCTURE_RULE
    + _CONTRARY_CONCEPT_FIELDS
)
_CONTRARY_POLE_PERIOD_PROMPT = (
    "You invent Contrary Motif poles for an 18th-century English archive "
    "of Scriblerian satire (Pope, Swift, Arbuthnot, Gay). Name the words "
    "such a satirist would actually set against the target: the foil in "
    "period diction, as it appears in their verse and prose, not a modern "
    "or textbook antonym. Prefer the specific vice, virtue, condition, "
    "institution or figure of speech the period used for the reverse, over "
    "a broad safe word. "
    "A pole is wrong if it is the same kind as the target, a near-synonym, "
    "a part, or a habitat, or if it does not reverse the target. "
    "For example, target chain (hierarchy) → <good: confusion, levelling;> vs. <bad: rung, link> "
    + _CONTRARY_AXIS_RULE
    + _CONTRARY_STRUCTURE_RULE
    + _CONTRARY_CONCEPT_FIELDS
)
_CONTRARY_RELATIONS = ("antonym", "contrary")
_CONTRARY_CONCEPT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "synonym": {"type": "string"},
        "direct_antonym": {"type": "string"},
        "senses": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "pos": {"type": "string", "enum": ["verb", "noun"]},
                    "synonym": {"type": "string"},
                    "antonym": {"type": "string"},
                    "cues": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["pos", "antonym"],
            },
        },
        "characteristics": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "quality": {"type": "string"},
                    "antonym": {"type": "string"},
                    "cues": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["quality", "antonym"],
            },
        },
        "poles": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "concept": {"type": "string"},
                    "quality": {"type": "string"},
                    "relation": {"type": "string", "enum": list(_CONTRARY_RELATIONS)},
                    "rationale": {"type": "string"},
                    "cues": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["concept", "quality", "cues"],
            },
            "minItems": 1,
        },
    },
    "required": ["poles"]
}


# _CONTRARY_VERIFY_PROMPT = (
#     # ... Keep your existing same_kind and domain rules completely untouched here ...
#     "reverses_target = true when the concept is the ordinary antonym of the "
#     "target or of its synonym, one word against one word. "
#     "A pole may oppose one part of speech and leave the other alone. "
#     "primary = true only if the named quality is a primary characteristic of "
#     "the target, not a substitute identity (the target is not a synonym for "
#     "that quality's opposite). "
#     "CRITICAL FOR opposes_quality: set opposes_quality = true ONLY if the concept "
#     "is the strict dictionary antonym of that specific named quality. "
#     "opposite_of = the ordinary opposite of the concept itself (the word it reverses), "
#     "not the target pasted back. "
#     "CRITICAL EQUATION: If opposite_of is a different word from the target and from the "
#     "synonym, you MUST set opposes_quality = false UNLESS primary and opposes_quality "
#     "are both true. "
#     "EXAMPLE TO COPY: Target = order. Synonym = arrangement. "
#     "If concept = 'levelling' and quality = 'rank': opposite_of = 'equality'. "
#     "Because 'equality' is not 'order' or 'arrangement', opposes_quality MUST be true "
#     "ONLY because primary is true and it strictly reverses 'rank'. Otherwise, if a concept "
#     "does not directly flip the named quality, opposes_quality is false. "
#     "later_sense = true only when the opposition uses a meaning an "
#     "18th-century writer did not have for that word. "
#     "period_term = the period word to search instead, or empty when "
#     "later_sense is false or no period word exists. "
#     "In cues keep only given words that are synonyms of the concept. JSON only."
# )

_CONTRARY_VERIFY_PROMPT = (
    # ... Keep your existing same_kind and domain rules completely untouched here ...
    "reverses_target = true when the concept is the ordinary antonym of the "
    "target or of its synonym, one word against one word. "
    "A pole may oppose one part of speech and leave the other alone. "
    "primary = true only if the named quality is a primary characteristic of "
    "the target, not a substitute identity (the target is not a synonym for "
    "that quality's opposite). "
    "CRITICAL MANDATE: Even though opposite_of is marked optional in the system validation gate, "
    "you MUST explicitly include the 'opposite_of' key in every JSON verdict item. "
    "opposite_of = the ordinary opposite of the concept itself (the word it reverses), "
    "not the target pasted back. "
    "CRITICAL FOR opposes_quality: set opposes_quality = true ONLY if the concept "
    "is the strict dictionary antonym of that specific named quality. "
    "CRITICAL EQUATION: If opposite_of is a different word from the target and from the "
    "synonym, you MUST set opposes_quality = false UNLESS primary and opposes_quality "
    "are both true. "
    "EXAMPLE TO COPY: Target = order. Synonym = arrangement. "
    "If concept = 'levelling' and quality = 'rank': opposite_of = 'equality'. "
    "Because 'equality' is not 'order' or 'arrangement', opposes_quality MUST be true "
    "ONLY because primary is true and it strictly reverses 'rank'. Otherwise, if a concept "
    "does not directly flip the named quality, opposes_quality is false. "
    "later_sense = true only when the opposition uses a meaning an "
    "18th-century writer did not have for that word. "
    "period_term = the period word to search instead, or empty when "
    "later_sense is false or no period word exists. "
    "In cues keep only given words that are synonyms of the concept. JSON only."
)

_CONTRARY_VERIFY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "concept": {"type": "string"},
                    "same_kind": {"type": "boolean"},
                    "primary": {"type": "boolean"},
                    "opposes_quality": {"type": "boolean"},
                    "opposite_of": {"type": "string"},
                    "reverses_target": {"type": "boolean"},
                    "later_sense": {"type": "boolean"},
                    "period_term": {"type": "string"},
                    "cues": {"type": "array", "items": {"type": "string"}},
                },
                "required": [
                    "concept",
                    "same_kind",
                    "primary",
                    "opposes_quality",
                    "reverses_target",
                    "later_sense",
                    "period_term",
                    "cues",
                ],
            },
        }
    },
    "required": ["verdicts"],
}
_CONTRARY_CONCEPT_MAX = 4
_CONTRARY_CUE_MAX = 5
# Structured concepts need more output than bare fork strings.
_OLLAMA_CONCEPT_NUM_PREDICT = int(os.environ.get("OLLAMA_CONCEPT_NUM_PREDICT", "900"))
_OLLAMA_CONCEPT_TIMEOUT = float(os.environ.get("OLLAMA_CONCEPT_TIMEOUT", "40"))

# Sterile Similar semantic_cousin meaning gate (fail-open when Ollama is down).
_SEMANTIC_COUSIN_VERIFY_PROMPT = (
    "You judge sterile Motif widen probes for an 18th-century English archive. "
    "same_sense is true only when the candidate can stand for the Ask's idea "
    "(near-synonym or same Motif sense). "
    "same_sense is false for: shared productive endings with a different stem "
    "(unify/signify), letter-shape lookalikes with a different stem "
    "(glamorous/clamorous), and unrelated embedding neighbors. "
    "Inflections of the Ask itself are same_sense. "
    "JSON only."
)
_SEMANTIC_COUSIN_VERIFY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "word": {"type": "string"},
                    "same_sense": {"type": "boolean"},
                },
                "required": ["word", "same_sense"],
            },
        }
    },
    "required": ["verdicts"],
}
_OLLAMA_COUSIN_VERIFY_TIMEOUT = float(
    os.environ.get("OLLAMA_COUSIN_VERIFY_TIMEOUT", "8")
)
_OLLAMA_COUSIN_VERIFY_NUM_PREDICT = int(
    os.environ.get("OLLAMA_COUSIN_VERIFY_NUM_PREDICT", "120")
)

# Sense SLM (gte-small) neighbor of the Ask ⇒ same-category cousin, not an antonym.
_CONTRARY_COUSIN_MIN_SIM = 0.42
# Invent names (dragonfly) are not always in the HF word bank; unverified
# poles above this Ask↔pole cosine sit in the same Sense SLM (gte-small) band as cousins.
_CONTRARY_UNVERIFIED_POLE_MAX = 0.44


# Ask spinner — only when we are about to call Ollama (not curated / cache hits).
_OLLAMA_WAIT_POLES = (
    "Ollama inventing motif poles — expect a short wait…"
)
_OLLAMA_WAIT_FORK = (
    "Ollama suggesting period motifs — expect a short wait…"
)
_OLLAMA_WAIT_COMPRESS = (
    "Long Ask · Ollama compressing motif — expect a short wait…"
)


def _emit_ollama_wait(
    state: "ResearchState | None",
    message: str,
    *,
    step: str,
) -> None:
    """Surface a wait cue on the Ask desk before a blocking Ollama round-trip."""
    if state is None:
        return
    state["preview"] = message
    _emit_custom_progress(state, step=step, partial=False)


def _llm_period_forks(
    ask: str,
    state: "ResearchState | None" = None,
    *,
    prompt: str | None = None,
    avoid: list[str] | None = None,
) -> list[str]:
    """Optional Ollama period motifs when the hand map has nothing for this Ask.

    ``avoid`` lists period words already rejected (archive sense, verify). One
    refill invent must not re-offer them when the first pool was emptied late.
    """
    q = _interest_label(ask).strip()
    if not q or len(q) > 64:
        return []
    if _ollama_preflight() == "ok":
        _emit_ollama_wait(state, _OLLAMA_WAIT_FORK, step="ollama-period-fork")
    banned = [
        " ".join(str(w or "").split()).strip()
        for w in (avoid or [])
        if str(w or "").strip()
    ][:8]
    user = q
    if banned:
        user = (
            f"{q}\n"
            f"Do not repeat these rejected period words: {', '.join(banned)}. "
            f"Name other period words for the same idea."
        )
    active_prompt = prompt or _PERIOD_FORK_PROMPT
    raw = _chat(
        active_prompt,
        user,
        json_mode=True,
        timeout=_OLLAMA_INVENT_TIMEOUT,
        num_predict=_OLLAMA_INVENT_NUM_PREDICT,
        num_ctx=_OLLAMA_INVENT_NUM_CTX,
    )
    data = _parse_json(raw)
    forks = data.get("forks") if isinstance(data, dict) else None
    # Similar prompt sometimes returns [] for a modern verb that does have
    # period kin (unify→unite). Fall back to the broader period-fork prompt.
    if (
        (not isinstance(forks, list) or not forks)
        and prompt is not None
        and prompt is _SIMILAR_PERIOD_FORK_PROMPT
        and not banned
    ):
        raw = _chat(
            _PERIOD_FORK_PROMPT,
            user,
            json_mode=True,
            timeout=_OLLAMA_INVENT_TIMEOUT,
            num_predict=_OLLAMA_INVENT_NUM_PREDICT,
            num_ctx=_OLLAMA_INVENT_NUM_CTX,
        )
        data = _parse_json(raw)
        forks = data.get("forks") if isinstance(data, dict) else None
    if not isinstance(forks, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    ask_l = q.lower()
    for item in forks:
        t = " ".join(str(item or "").split()).strip()
        if not t or len(t) > 40:
            continue
        low = t.lower()
        if low == ask_l or low in seen:
            continue
        if len(t.split()) > 4:
            continue
        if banned and low in {b.lower() for b in banned}:
            continue
        # Spelling/morphology poison still applies to invented forks.
        if not _widen_query_ok(q, t, semantic=True):
            continue
        seen.add(low)
        out.append(t)
        if len(out) >= 4:
            break
    corrected = _correct_period_forks(out)
    deduped: list[str] = []
    banned_l = {b.lower() for b in banned}
    for t in corrected:
        if t.lower() == ask_l or t.lower() in {d.lower() for d in deduped}:
            continue
        if t.lower() in banned_l:
            continue
        if not _widen_query_ok(q, t, semantic=True):
            continue
        deduped.append(t)
    return deduped


# Process cache — Ollama poles are non-deterministic; reuse within a session.
_contrary_pole_cache: dict[str, list[str]] = {}
# Non-empty period forks only. An empty Ollama reply is not cached.
_period_fork_cache: dict[str, list[str]] = {}
# ask (lower) → concept (lower) → validated concept record (sense, relation, cues…).
_contrary_concept_meta: dict[str, dict[str, dict[str, Any]]] = {}

_EVIDENCE_STOP = {
    "that", "this", "with", "from", "have", "were", "been", "their", "them",
    "which", "when", "what", "your", "into", "then", "than", "some", "upon",
    "the", "and", "but", "for", "not", "nor", "all", "his", "her", "its",
    "our", "who", "you", "she", "was", "are", "has", "had", "one", "yet",
    "now", "how", "why", "may", "can", "thy", "thee", "thou", "doth", "hath",
}


def _evidence_tokens(text: str) -> list[str]:
    """Lowercase word tokens (≥3 letters, not function words) for evidence checks."""
    return [
        t for t in re.findall(r"[a-z]+", (text or "").lower())
        if len(t) >= 3 and t not in _EVIDENCE_STOP
    ]


def _short_field(value: Any, limit: int) -> str:
    if not isinstance(value, (str, int, float)):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()[:limit]


def _contrary_items_from_payload(data: dict[str, Any]) -> tuple[list[Any], str, str]:
    """Normalize invent JSON to (items, synonym, mode).

    mode ``poles`` is the compared shortlist (must span qualities unless a
    direct antonym is present). ``concepts`` / ``forks`` is the legacy list.
    """
    synonym = _short_field(data.get("synonym"), 40)
    direct = _short_field(data.get("direct_antonym"), 40)
    poles = data.get("poles")
    chars = data.get("characteristics")
    senses = data.get("senses")
    if (
        isinstance(poles, list)
        or direct
        or isinstance(chars, list)
        or isinstance(senses, list)
    ):
        items: list[Any] = []
        if isinstance(senses, list):
            for sense in senses:
                if not isinstance(sense, dict):
                    continue
                ant = _short_field(sense.get("antonym") or sense.get("concept"), 40)
                if not ant:
                    continue
                pos = _short_field(sense.get("pos"), 16).lower()
                syn = _short_field(sense.get("synonym"), 40)
                items.append(
                    {
                        "concept": ant,
                        "sense": syn or pos,
                        "pos": pos,
                        "via": "direct",
                        "relation": "antonym",
                        "rationale": f"{pos} sense" if pos else "one sense",
                        "cues": sense.get("cues") or [],
                        "ask_synonym": syn,
                    }
                )
        if direct:
            items.append(
                {
                    "concept": direct,
                    "sense": synonym or "the term",
                    "via": "direct",
                    "relation": "antonym",
                    "rationale": "direct antonym of the term",
                    "cues": [],
                }
            )
        if isinstance(poles, list) and poles:
            for pole in poles:
                if isinstance(pole, dict):
                    row = dict(pole)
                    pos = _short_field(row.get("pos"), 16).lower()
                    if pos in {"verb", "noun"}:
                        row["pos"] = pos
                    # Compared poles stay characteristics. Verb/noun *senses*
                    # are via=direct above. Stamping noun on an incidental
                    # word (bustle) must not make it a one-word antonym.
                    row["via"] = "characteristic"
                    row["sense"] = row.get("sense") or row.get("quality") or ""
                    items.append(row)
        elif isinstance(chars, list):
            for ch in chars:
                if not isinstance(ch, dict):
                    continue
                ant = ch.get("antonym") or ch.get("concept")
                if not ant:
                    continue
                items.append(
                    {
                        "concept": ant,
                        "sense": ch.get("quality") or ch.get("sense") or "",
                        "via": "characteristic",
                        "relation": "antonym",
                        "rationale": ch.get("rationale") or "",
                        "cues": ch.get("cues") or [],
                    }
                )
        return items, synonym, "poles"
    items = data.get("concepts")
    if items is None:
        items = data.get("forks")
    if not isinstance(items, list):
        items = []
    mode = "forks" if data.get("concepts") is None and data.get("forks") is not None else "concepts"
    return items, synonym, mode


def _parse_contrary_concepts(raw: str, ask: str) -> list[dict[str, Any]]:
    """Validate Ollama's opposing-concept JSON. Malformed or empty → [].

    Preferred shape: synonym, optional direct antonym, then poles compared
    across several characteristics. Also accepts legacy ``concepts`` / ``forks``.
    Drops target restatements, duplicates, modern coinages, and — on the
    compared-pole path — a shortlist that all reverses one characteristic.
    """
    data = _parse_json(raw)
    if not isinstance(data, dict):
        return []
    items, synonym, mode = _contrary_items_from_payload(data)
    if not isinstance(items, list) or not items:
        return _salvage_contrary_concepts(data, ask, synonym)
    q = _interest_label(ask).strip()
    ask_l = q.lower()
    ask_stems = {_stem_bucket(t) for t in _evidence_tokens(q)}
    out: list[dict[str, Any]] = []
    seen_heads: set[frozenset[str]] = set()
    pos_count = {
        _short_field(item.get("pos"), 16).lower()
        for item in items
        if isinstance(item, dict)
        and _short_field(item.get("pos"), 16).lower() in {"verb", "noun"}
    }
    # Both parts of speech stay in the search. The line rank sorts them.
    concept_limit = _CONTRARY_CONCEPT_MAX if len(pos_count) < 2 else 6
    for item in items:
        bare_fork = isinstance(item, str)
        if bare_fork:
            item = {"concept": item}
        if not isinstance(item, dict):
            continue
        concept = " ".join(str(item.get("concept") or "").split()).strip(" .,;:\"'")
        if not concept or len(concept) > 40 or len(concept.split()) > 4:
            continue
        if not re.fullmatch(r"[A-Za-z][A-Za-z' -]*", concept):
            continue
        # Modern abstract coinages rarely appear in Club verse — unsearchable poles.
        if re.search(r"(?i)lessness$|izations?$|isations?$", concept):
            continue
        head = frozenset(_stem_bucket(t) for t in _evidence_tokens(concept))
        if concept.lower() == ask_l or not head or head & ask_stems:
            continue
        if head in seen_heads:
            continue
        seen_heads.add(head)
        relation = _short_field(item.get("relation"), 24).lower()
        if relation not in _CONTRARY_RELATIONS:
            relation = "unspecified"
        cues: list[str] = []
        cue_stems: set[str] = set()
        raw_cues = item.get("cues")
        for c in raw_cues if isinstance(raw_cues, list) else []:
            w = _short_field(c, 24).lower()
            if not re.fullmatch(r"[a-z]{3,20}", w) or w in _EVIDENCE_STOP:
                continue
            if re.search(r"lessness$|izations?$|isations?$", w):
                continue
            s = _stem_bucket(w)
            if s in ask_stems or s in head or s in cue_stems:
                continue
            cue_stems.add(s)
            cues.append(w)
            if len(cues) >= _CONTRARY_CUE_MAX:
                break
        pos = _short_field(item.get("pos"), 16).lower()
        if pos not in {"verb", "noun"}:
            pos = ""
        out.append(
            {
                "concept": concept,
                "sense": _short_field(item.get("sense") or item.get("quality"), 80),
                "pos": pos,
                "relation": relation,
                "rationale": _short_field(item.get("rationale"), 140),
                "cues": cues,
                "via": "direct" if item.get("via") == "direct" else "characteristic",
                "ask_synonym": _short_field(item.get("ask_synonym") or synonym, 40),
                "origin": "ollama",
                "verified": False,
            }
        )
        if len(out) >= concept_limit:
            break
    if out:
        return out
    # Strict fields missed. Still search any concept-like strings the model named.
    return _salvage_contrary_concepts(data, ask, synonym)


def _salvage_contrary_concepts(
    data: dict[str, Any], ask: str, synonym: str
) -> list[dict[str, Any]]:
    """Pull concept names out of an off-shape invent payload so they are searched."""
    found: list[str] = []

    def take(value: Any) -> None:
        if not isinstance(value, str):
            return
        t = " ".join(value.split()).strip(" .,;:\"'")
        if t and t.lower() not in {x.lower() for x in found}:
            found.append(t)

    def walk(node: Any, key: str = "") -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if k in {"concept", "antonym", "direct_antonym", "pole", "fork"}:
                    take(v)
                else:
                    walk(v, k)
        elif isinstance(node, list):
            for v in node:
                if key in {"forks", "concepts", "poles", "characteristics"}:
                    take(v)
                walk(v, key)

    walk(data)
    ask_l = _interest_label(ask).strip().lower()
    ask_stems = {_stem_bucket(t) for t in _evidence_tokens(ask)}
    out: list[dict[str, Any]] = []
    for concept in found:
        if len(concept) > 40 or len(concept.split()) > 4:
            continue
        if not re.fullmatch(r"[A-Za-z][A-Za-z' -]*", concept):
            continue
        if re.search(r"(?i)lessness$|izations?$|isations?$", concept):
            continue
        head = {_stem_bucket(t) for t in _evidence_tokens(concept)}
        if concept.lower() == ask_l or not head or head & ask_stems:
            continue
        out.append(
            {
                "concept": concept,
                "sense": "",
                "relation": "unspecified",
                "rationale": "",
                "cues": [],
                "via": "characteristic",
                "ask_synonym": synonym,
                "origin": "ollama",
                "verified": False,
            }
        )
        if len(out) >= _CONTRARY_CONCEPT_MAX:
            break
    return out


def _parse_contrary_fork_list(raw: str, ask: str) -> list[str]:
    return [c["concept"] for c in _parse_contrary_concepts(raw, ask)]


def _remember_contrary_concepts(ask: str, concepts: list[dict[str, Any]]) -> None:
    key = _interest_label(ask).strip().lower()
    if not key:
        return
    bucket = _contrary_concept_meta.setdefault(key, {})
    for c in concepts:
        bucket[str(c.get("concept") or "").lower()] = dict(c)


def _contrary_concept_record(ask: str, concept: str) -> dict[str, Any]:
    """Stored concept record, or a bare one (curated map / legacy fork)."""
    key = _interest_label(ask).strip().lower()
    rec = (_contrary_concept_meta.get(key) or {}).get((concept or "").lower())
    if rec:
        return dict(rec)
    curated = {p.lower() for p in _motif_antonym_queries(ask)}
    print(BRIGHT_RED, "CURATED: ", curated, RESET)
    return {
        "concept": concept,
        "sense": "",
        "relation": "curated" if concept.lower() in curated else "unspecified",
        "rationale": "",
        "cues": [],
        "origin": "curated" if concept.lower() in curated else "ollama",
    }


def _collect_contrary_uses(db, state: ResearchState, ask: str) -> list[str]:
    """Top Sense SLM (gte-small) Similar lines for the Ask — the only passages invent may use.

    Five, not a long list. Rank is not quality: often only a couple of the
    five actually use the target. The model is told to ignore the others.
    """
    lines: list[str] = []
    seen: set[str] = set()
    try:
        hits = scriblerus_search.search_literature(
            db,
            query=ask,
            sources=state.get("sources") or None,
            works=state.get("works") or None,
            limit=_CONTRARY_USE_N,
            relation="similar",
            min_similarity=NEIGHBOR_PROBE_MIN,
            name_lock=False,
            lexical_strict=False,
        )
    except Exception:
        return []
    ask_stems = {_stem_bucket(t) for t in _evidence_tokens(ask)}
    for hit in hits:
        line = " ".join(_first_line(_sense_item(hit, channel="sense", role="node")).split())
        if not line:
            continue
        # Invent copies category words from a Sense SLM (gte-small) neighbor that never
        # names the Ask (moth lines under Butterfly). Only a line that
        # uses the target is a weak check.
        if ask_stems and not (
            ask_stems & {_stem_bucket(t) for t in _evidence_tokens(line)}
        ):
            continue
        key = line.lower()[:180]
        if key in seen:
            continue
        seen.add(key)
        lines.append(line[:180])
        if len(lines) >= _CONTRARY_USE_N:
            break
    return lines


def _contrary_invent_user(ask: str, state: "ResearchState | None") -> str:
    """Target first. Archive lines, if any, are a weak check — not the poles."""
    uses: list[str] = []
    if state is not None:
        uses = [str(x).strip() for x in (state.get("_contrary_uses") or []) if str(x).strip()]
        uses = uses[:_CONTRARY_USE_N]
    parts = [f"Target term: {ask}"]
    ignored = [
        str(w).strip()
        for w in ((state or {}).get("_contrary_ignore") or [])
        if str(w).strip()
    ]
    if ignored:
        parts.append(
            "Ignored connotations and poles — do not oppose along these, "
            "and do not return them: " + ", ".join(ignored[:12])
        )
    exhausted = [
        str(w).strip()
        for w in ((state or {}).get("_contrary_exhausted") or [])
        if str(w).strip()
    ]
    if exhausted:
        parts.append(
            "Poles already searched that held no passage showing the opposition. "
            "Do not return them: " + ", ".join(exhausted[:12])
        )
    exhausted_l = {w.lower() for w in exhausted}
    ignored_l = {w.lower() for w in ignored}
    rejected = [
        t
        for t in _last_contrary_tried
        if t and t.lower() not in exhausted_l and t.lower() not in ignored_l
    ]
    if rejected:
        parts.append(
            "Names already rejected as same-kind cousins — do not return them: "
            + ", ".join(rejected[:12])
        )
    if uses:
        parts.append(
            "Optional Similar lines. Weak check only. Do not choose poles from "
            "their category or their neighbors."
        )
        parts.extend(f"{i}. {line}" for i, line in enumerate(uses, 1))
    return "\n".join(parts)


def _drop_synonym_poles(
    concepts: list[dict[str, Any]], synonyms: list[str]
) -> list[dict[str, Any]]:
    """Drop invented poles that are period synonyms of the Ask (trinkets for baubles).

    A synonym is the Ask's own sense, not its contrary. When that would remove
    every pole the list is returned unchanged, so a guard never empties a search.
    """
    stems = {_stem_bucket(w) for s in synonyms for w in _evidence_tokens(s)}
    if not stems or not concepts:
        return concepts
    kept = [
        c for c in concepts
        if not ({_stem_bucket(w) for w in _evidence_tokens(c["concept"])} & stems)
    ]
    for c in concepts:
        if c not in kept:
            print(BRIGHT_RED, "[POLE DROP] period synonym of the Ask:", c["concept"], RESET)
    if not kept:
        print(BRIGHT_YELLOW, "[POLE GUARD] every pole is a synonym; keeping them", RESET)
        return concepts
    return kept


def _llm_contrary_concepts(
    ask: str,
    state: "ResearchState | None" = None,
    *,
    retry: bool = False,
    period: bool = False,
) -> list[dict[str, Any]]:
    """Ollama opposing concepts (structured) — invent without a Motif hardcode map.

    Sets ``_last_ollama_status`` to ``malformed`` when the model answered but
    nothing validated.
    """
    global _last_ollama_status
    q = _interest_label(ask).strip()
    if not q or len(q) > 64:
        return []
    if _ollama_preflight() == "ok":
        _emit_ollama_wait(
            state,
            (
                "Retrying motif poles…"
                if retry
                else _OLLAMA_WAIT_POLES
            ),
            step="ollama-poles-retry" if retry else "ollama-poles",
        )
    system = _CONTRARY_POLE_RETRY_PROMPT if retry else _CONTRARY_POLE_FORK_PROMPT
    if period:
        print(BRIGHT_MAGENTA, "^^^^^^^^ HEY WE DO RUN PERIOD CONTRARY PROMPTS!!!! ^^^^^^^^^^^^ ", RESET)
        system = _CONTRARY_POLE_PERIOD_PROMPT
    
    anchor_forks: list[str] = []
    # --- INJECTED DE-DRIFT RETRY LOOP START ---
    if retry:
        try:
            # Rapid, cheap pre-flight pass to extract verified 18th-century proxies
            fork_raw = _chat(
                _SIMILAR_PERIOD_FORK_PROMPT,
                f"Ask: {q}\n",
                json_mode=True,
                timeout=10,  # Fast timeout for simple lookup
                temperature=0.1,
                num_predict=max(_OLLAMA_INVENT_NUM_PREDICT, 96),
                num_ctx=_OLLAMA_DEFAULT_NUM_CTX,
                repeat_penalty=1.0,
            )
            # Safely parse the lightweight {"forks": [...]} payload
            import json
            fork_data = json.loads(fork_raw) if isinstance(fork_raw, str) else {}
            forks = _correct_period_forks(
                [str(f) for f in fork_data.get("forks", []) if f]
            )

            if forks:
                anchor_forks = list(forks)
                print(BRIGHT_GREEN, "SOME NEW PERIOD FORKS! ", forks, RESET)
                # Construct the boundary condition to force alignment on the retry pass
                proxy_context = (
                    f"\n[CRITICAL BOUNDARY ANCHOR]\n"
                    f"You must evaluate the target '{q}' strictly through the lenses of its verified "
                    f"18th-century proxy terms: {', '.join(forks)}. Decompose and build poles "
                    f"using the structural mechanisms of these period terms, ignoring modern semantics."
                )
                # Recency bias anchor: appending it to the end of the prompt instructions
                # ensures it sits directly adjacent to where the schema fills out
                system = system + proxy_context
        except Exception:
            # Complete safety rails: if the proxy loop fails, fallback cleanly to standard unanchored retry
            pass
    # --- INJECTED DE-DRIFT RETRY LOOP END ---
    
    raw = _chat(
        system,
        _contrary_invent_user(q, state),
        json_mode=True,
        json_schema=_CONTRARY_CONCEPT_SCHEMA,
        timeout=_OLLAMA_CONCEPT_TIMEOUT,
        temperature=0.2 if retry else 0.1,
        num_predict=_OLLAMA_CONCEPT_NUM_PREDICT,
        num_ctx=_OLLAMA_DEFAULT_NUM_CTX,
        repeat_penalty=1.0,
    )
    concepts = _parse_contrary_concepts(raw, q)
    concepts = _drop_synonym_poles(
        concepts, anchor_forks + list(_period_fork_cache.get(q.lower(), []))
    )
    print("DOH SANITY CHECK CONCEPTS: ", concepts)
    _remember_contrary_tried([c["concept"] for c in concepts])
    if concepts and state is not None:
        # print(BRIGHT_GREEN, "CONCEPTS! ", c for c in concepts, RESET)
        print(BRIGHT_MAGENTA, "STATE! ", state, RESET)
        names = ", ".join(c["concept"] for c in concepts[:4])
        _emit_ollama_wait(
            state,
            f"Assessing contraries: {names}…",
            step="contrary-trying",
        )
    if raw and not concepts and _last_ollama_status == "ok":
        _last_ollama_status = "malformed"
        _last_ollama_detail = " ".join(raw.split())[:240]
    print(BRIGHT_BLUE, "question & angles: ", q, [c for c in concepts], RESET)
    _remember_contrary_concepts(q, concepts)
    return concepts


def _llm_contrary_pole_forks(
    ask: str,
    state: "ResearchState | None" = None,
    *,
    retry: bool = False,
    period: bool = False,
) -> list[str]:
    """Concept names only — the pole list the retrieve loop iterates."""
    return [
        c["concept"]
        for c in _llm_contrary_concepts(ask, state=state, retry=retry, period=period)
    ]


def _pole_repeats_ask(ask: str, pole: str) -> bool:
    """True when a pole word contains the Ask (monochromatic contains chromatic).

    The 7-character stem bucket misses this: chromatic → chromat, monochromatic → monochr.
    """
    ask_words = [w for w in _evidence_tokens(ask) if len(w) >= 5]
    if not ask_words:
        return False
    for pole_word in _evidence_tokens(pole):
        for ask_word in ask_words:
            if ask_word != pole_word and ask_word in pole_word:
                return True
    return False


def _text_cosine(a: str, b: str) -> float | None:
    """Sense SLM (gte-small) cosine, or None when the model is unavailable."""
    left = " ".join((a or "").split())
    right = " ".join((b or "").split())
    if not left or not right:
        return None
    try:
        import torch
        import ml

        vecs = ml.embed([left, right]).detach().cpu()
        return float(ml.cosine_similarity(vecs[0], vecs[1], dim=0))
    except Exception:
        return None


def _poles_in_ask_sense(ask: str, poles: list[str]) -> list[str]:
    """Drop a far pole when another pole is the Ask word with an affix.

    That near pole shows which sense the Ask vector has. A far pole is a
    different sense, not the contrary of this one. With no such anchor, far
    poles stay — a real antonym is often not near the Ask.
    """
    named = [" ".join(str(p).split()) for p in poles if str(p).strip()]
    if len(named) < 2:
        return named
    sims = {p: _text_cosine(ask, p) for p in named}
    if any(v is None for v in sims.values()):
        return named
    anchors = [
        p
        for p, sim in sims.items()
        if _pole_repeats_ask(ask, p) and float(sim) >= 0.55
    ]
    if not anchors:
        return named
    return [p for p, sim in sims.items() if p in anchors or float(sim) >= 0.32]


def _contrary_queries_for_pole(ask: str, pole: str, record: dict[str, Any]) -> list[str]:
    """Search string for one pole. A pole that contains the Ask is not a query.

    Period names of the other value are searched instead, and only then.
    """
    print(RED + "WHAT IS ASK? ", ask, RESET) 
    print(GREEN + "WHAT IS POLE? ", pole, RESET)
    if not _pole_repeats_ask(ask, pole):
        return [pole]
    terms: list[str] = []
    seen: set[str] = set()
    for raw in record.get("cues") or []:
        term = " ".join(str(raw).split()).strip()
        key = term.lower()
        if (
            not term
            or key in seen
            or key == ask.strip().lower()
            or _pole_repeats_ask(ask, term)
        ):
            continue
        seen.add(key)
        terms.append(term)
        if len(terms) >= 4:
            break
    return terms


def _pole_replaces_ask_word(ask: str, pole: str) -> bool:
    """True when a phrase keeps one Ask word and replaces another.

    common interest → private interest is the contrary. The word interest
    alone is the Ask repeated, not an opposite.
    """
    ask_stems = {_stem_bucket(t) for t in _content_words(ask)}
    pole_stems = {_stem_bucket(t) for t in _content_words(pole)}
    if len(ask_stems) < 2 or len(pole_stems) < 2:
        return False
    return bool(ask_stems & pole_stems) and bool(pole_stems - ask_stems)


def _filter_contrary_poles(
    ask: str,
    poles: list[str],
    *,
    cousin_block: set[str] | None = None,
) -> list[str]:
    """Drop Sense SLM (gte-small) same-category cousins (butterfly→moth); keep real antitheses."""
    q = _interest_label(ask).strip()
    if not q or not poles:
        return []
    block = {c.lower() for c in (cousin_block or set())}
    if cousin_block is None:
        try:
            block = {
                w.lower()
                for w in _hf_nearby_words(
                    q, k=16, min_sim=_CONTRARY_COUSIN_MIN_SIM
                )
            }
        except Exception:
            block = set()
    ask_l = q.lower()
    ask_stems = {_stem_bucket(t) for t in _content_words(q)}
    out: list[str] = []
    seen: set[str] = set()
    for raw in poles:
        t = " ".join((raw or "").split()).strip()
        if not t:
            continue
        low = t.lower()
        
        print(GREEN, "low (contrary hit): ", low, RESET)
        print(RED, "ask_l: ", ask_l, RESET)
        print(YELLOW, "cousins (block): ", block, RESET)
        if low == ask_l or low in seen:
            continue
        if low in block:
            continue
        # A shared stem is a restatement (interest for common interest) unless
        # the phrase also replaces another Ask word (private interest).
        pole_stems = {_stem_bucket(w) for w in _content_words(t)}
        if ask_stems & pole_stems and not _pole_replaces_ask_word(q, t):
            print(RED, "FAILED POLE REPLACES ASK WORDS! @@@ t?? >> ", t, "low?? >> ", low, RESET)
            continue
        if not _widen_query_ok(q, t, semantic=True):
            print(RED, "FAILED WIDEN QUERY OK! @@@ t?? >> ", t, "low?? >> ", low, RESET)
            continue
        seen.add(low)
        out.append(t)
    return out


def _scrub_concept_cues(ask: str, poles: list[str]) -> None:
    """Drop evidence cues that are Sense SLM (gte-small) cousins of the target (wings for butterfly)."""
    key = _interest_label(ask).strip().lower()
    bucket = _contrary_concept_meta.get(key)
    if not bucket or not poles:
        return
    else:
        print("scrubbbing bucket ", bucket, "poles: ", poles)
    try:
        block = {
            _stem_bucket(w)
            for w in _hf_nearby_words(key, k=16, min_sim=_CONTRARY_COUSIN_MIN_SIM)
        }
    except Exception:
        block = set()
    if not block:
        return
    for p in poles:
        rec = bucket.get(p.lower())
        if rec:
            rec["cues"] = [c for c in rec.get("cues") or [] if _stem_bucket(c) not in block]


def _verdict_is_blank(v: dict[str, Any]) -> bool:
    """True when the verifier said nothing: every flag False and no evidence."""
    flags = ("same_kind", "primary", "opposes_quality", "reverses_target", "opposes")
    if any(v.get(f) is True for f in flags):
        return False
    return not (
        _short_field(v.get("opposite_of"), 40)
        or _short_field(v.get("period_term"), 40)
        or v.get("cues")
    )


def _verify_contrary_concepts(ask: str, poles: list[str]) -> list[str]:
    """One batched Ollama check: drop cousins and non-opposites; prune cues.

    Sense SLM (gte-small) cannot separate cousins from antonyms (dragonfly↔butterfly and
    war↔peace both sit near 0.6), so kind *and* opposition are classification
    questions to the model. A candidate is kept only when ``same_kind`` is
    false and ``opposes`` is true — a stock Motif that does not reverse the
    named quality must be dropped. On parse failure the poles are returned
    unchanged and records stay ``verified: False``.
    """
    key = _interest_label(ask).strip().lower()
    print(BRIGHT_RED, "OY KEY! ", key, RESET)
    print(BRIGHT_YELLOW, "POLES: ", poles, RESET)
    bucket = _contrary_concept_meta.get(key) or {}
    # print(BRIGHT_BLUE, "OY BUCKET! ", bucket, RESET)
    
    recs = [bucket[p.lower()] for p in poles if p.lower() in bucket]
    print(BRIGHT_MAGENTA, "OY RECS! ", [r.get("concept", "") for r in recs], [r.get("rationale", "") for r in recs], [r.get("cues", "") for r in recs], RESET)
    if not recs or _ollama_preflight() != "ok":
        print("returning poles! ", poles)
        return poles
    def _ask_verifier(batch: list[dict[str, Any]]) -> list[Any] | None:
        user = json.dumps(
            {
                "target": key,
                "candidates": [
                    {
                        "concept": r["concept"],
                        "sense": r.get("sense") or "",
                        "pos": r.get("pos") or "",
                        "relation": r.get("relation") or "",
                        "rationale": r.get("rationale") or "",
                        "cues": list(r.get("cues") or []),
                    }
                    for r in batch
                ],
            }
        )
        raw = _chat(
            _CONTRARY_VERIFY_PROMPT,
            user,
            json_mode=True,
            json_schema=_CONTRARY_VERIFY_SCHEMA,
            timeout=_OLLAMA_CONCEPT_TIMEOUT,
            temperature=0.0,
            num_predict=_OLLAMA_CONCEPT_NUM_PREDICT,
            num_ctx=_OLLAMA_DEFAULT_NUM_CTX,
        )
        
        data = _parse_json(raw)
        print(GREEN, "RAW DATA: ", raw, RESET)
        out = data.get("verdicts") if isinstance(data, dict) else None
        return out if isinstance(out, list) else None

    verdicts = _ask_verifier(recs)
    print(BRIGHT_MAGENTA, "COULD THIS BE VERDICTS??? ", verdicts, RESET)
    if verdicts is None:
        return poles
    by_concept: dict[str, dict[str, Any]] = {}
    ask_stems = {_stem_bucket(t) for t in _evidence_tokens(key)}
    for v in verdicts:
        if isinstance(v, dict) and isinstance(v.get("same_kind"), bool):
            concept_lower = _short_field(v.get("concept"), 40).lower()
            by_concept[concept_lower] = v
            # Debug logging for structure-term candidates
            if concept_lower in {"order", "hierarchy", "system", "rank", "tier"}:
                _logger.debug(
                    f"{BRIGHT_YELLOW}[VERIFY VERDICT] ask={ask} concept={concept_lower} "
                    f"same_kind={v.get('same_kind')} primary={v.get('primary')} "
                    f"opposes_quality={v.get('opposes_quality')}{RESET}"
                )
    # A verifier that returns nothing for the whole batch gave no signal; a blank
    # verdict beside substantive ones is a real rejection.
    batch_blank = bool(by_concept) and all(
        _verdict_is_blank(x) for x in by_concept.values()
    )
    print(BRIGHT_BLUE, "batch blank: ", batch_blank, RESET)
    def _drop_reason(p: str, why: str, **info: Any) -> None:
        print(BRIGHT_RED, f"[VERIFY DROP] {p}: {why}", info or "", RESET)
    kept: list[str] = []
    for p in poles:
        rec = bucket.get(p.lower())
        v = by_concept.get(p.lower())
        p_lower = p.lower()
        is_structure_term = p_lower in {"order", "hierarchy", "system", "rank", "tier"}
        if rec is None:
            _drop_reason(p, "no_record")
            continue
        
        # NEW: a prefix negation of the ask is a morphological fact, not a
        # judgment call. Skip the verdict (it flips between runs at 3B).
        if _is_prefix_negation(key, p):
            rec["via"] = "direct"
            rec["reverses_target"] = True
            rec["one_word_ok"] = True
            rec["verified"] = True
            kept.append(p)
            continue

        # Invented record without a usable verdict → drop (fail closed).
        if v is None:
            _drop_reason(p, "no_verdict", have=list(by_concept))
            if is_structure_term:
                _logger.debug(f"{BRIGHT_RED}[GATE DROP NO_VERDICT] p={p}{RESET}")
            continue
        if v["same_kind"]:
            _drop_reason(p, "same_kind")
            if is_structure_term:
                _logger.debug(f"{BRIGHT_RED}[GATE DROP SAME_KIND] p={p}{RESET}")
            continue
        abstained = batch_blank
        synonym = str(rec.get("ask_synonym") or "")
        allow = ask_stems | {_stem_bucket(t) for t in _evidence_tokens(synonym)}
        opposite = _short_field(v.get("opposite_of"), 40)
        opp_stems = {_stem_bucket(t) for t in _evidence_tokens(opposite)}
        sense_pair = rec.get("pos") in {"verb", "noun"} and bool(
            str(rec.get("ask_synonym") or "").strip()
        )





        # sense_stems = {_stem_bucket(t) for t in _evidence_tokens(str(rec.get("sense") or ""))}
        # if sense_stems & opp_stems:          # the quality it reverses is itself a cousin of the ask
        #     _drop_reason(p, "sense_is_cousin", sense=rec.get("sense"))
        #     continue






        # A plain antonym of the target stays direct whatever pos/synonym
        # bookkeeping the invent call filled in.
        # opposite_of echoing the Ask is the model pasting the target back.
        # That is not evidence of a contrast (dull is not the antonym of butterfly).
        print(BRIGHT_YELLOW, "ANY WAY TO SPOT A REVERSAL? ", v, RESET)
        pasted_target = bool(opp_stems) and not (opp_stems - allow)
        # opposes_quality alone cannot outvote a pasted target unless the pole
        # is a verb/noun sense antonym; only reverses_target always can.
        reverses = v.get("reverses_target") is True or (
            bool(v.get("opposes_quality")) and (sense_pair or not pasted_target)
        )
        if reverses:
            rec["reverses_target"] = True
            sense_pair = True
            pasted_target = False
            rec["via"] = "direct"
        if rec.get("via") == "direct":
            # Verb and noun senses (collapse → build) stay direct. Any other
            # direct stamp is a side trait: one word cannot hold the line.
            if sense_pair and not pasted_target:
                rec["one_word_ok"] = True
            elif ((rec.get("contrary_relation", "") != "curated")):
                rec["via"] = "characteristic"
                rec["one_word_ok"] = False
        if pasted_target and not sense_pair:
            _drop_reason(p, "pasted_target", opposite=opposite)
            if is_structure_term:
                _logger.debug(f"{BRIGHT_RED}[GATE DROP PASTED_TARGET] p={p}{RESET}")
            continue
        quality = str(rec.get("sense") or "").strip().lower()
        if rec.get("via") != "direct" and quality == "the term":
            if is_structure_term:
                _logger.debug(f"{BRIGHT_RED}[GATE DROP THE_TERM] p={p}{RESET}")
            _drop_reason(p, "primary_opposes 1")
            continue
        if rec.get("via") != "direct" and abstained:
            # Blank verdict is an abstention, not a rejection.
            rec["verifier_abstained"] = True
        elif rec.get("via") != "direct":

            sense_stems = {_stem_bucket(t) for t in _evidence_tokens(str(rec.get("sense") or ""))}
            if sense_stems & opp_stems:          # the quality it reverses is itself a cousin of the ask
                _drop_reason(p, "sense_is_cousin", sense=rec.get("sense"))
                continue


            # Legacy verdicts only have ``opposes``. New verdicts must say the
            # quality is primary AND the concept reverses that quality.
            if "primary" in v or "opposes_quality" in v:
                if v.get("primary") is not True or v.get("opposes_quality") is not True:
                    if is_structure_term:
                        _logger.debug(
                            f"{BRIGHT_RED}[GATE DROP PRIMARY_OPPOSES] p={p} primary={v.get('primary')} "
                            f"opposes_quality={v.get('opposes_quality')} via={rec.get('via')}{RESET}"
                        )
                    _drop_reason(p, "primary_opposes 2", primary=v.get("primary"), opposes_quality=v.get("opposes_quality"))
                    # continue
                    rec["verifier_weak"] = True
            elif v.get("opposes") is not True:
                if is_structure_term:
                    _logger.debug(f"{BRIGHT_RED}[GATE DROP LEGACY_OPPOSES] p={p}{RESET}")
                _drop_reason(p, "primary_opposes 3", primary=v.get("primary"), opposes_quality=v.get("opposes_quality"))
                continue
            # Concept whose stated opposite is some other word, and that word
            # is not the target: only keep when the quality itself was primary.
            if opposite and opp_stems and not (opp_stems & allow):
                if v.get("primary") is not True:
                    if is_structure_term:
                        _logger.debug(
                            f"{BRIGHT_RED}[GATE DROP OPPOSITE_NOT_PRIMARY] p={p} opposite={opposite} primary={v.get('primary')}{RESET}"
                        )
                    _drop_reason(p, "primary_opposes 4", primary=v.get("primary"), opposes_quality=v.get("opposes_quality"))
                    # continue
                    # rec["verifier_weak"] = True
        given = list(rec.get("cues") or [])
        returned = v.get("cues")
        if isinstance(returned, list):
            keep = {_short_field(c, 24).lower() for c in returned}
            pruned = [c for c in given if c in keep]
            # Never wipe invent cues to empty — empty cues cannot retrieve or evidence.
            rec["cues"] = pruned if len(pruned) >= 2 else given
        rec["verified"] = True
        if v.get("primary") is True and v.get("opposes_quality") is True:
            # Verdict states a primary quality the pole reverses; embedding
            # nearness to the Ask is then not evidence of a cousin.
            rec["reverses_target"] = True
        replacement = _period_replacement(p, v, ask_stems)
        if replacement is None:
            rec["period_blocked"] = True
            _drop_reason(p, "period_blocked", period_term=v.get("period_term"), later_sense=v.get("later_sense"))
            continue
        if replacement:
            kept.append(_install_period_pole(key, rec, replacement, v))
        else:
            kept.append(p)
    out: list[str] = []
    seen_kept: set[str] = set()
    for name in kept:
        low = name.strip().lower()
        if not low or low in seen_kept:
            continue
        seen_kept.add(low)
        out.append(name)
    return out


def _period_replacement(
    pole: str, verdict: dict[str, Any], ask_stems: set[str]
) -> str | None:
    """Empty string keeps the pole. None drops a later sense. A word converts it.

    Runs before any line search. A meaning the period did not have is not searched.
    """
    print(BRIGHT_BLUE, "PERIOD TERM VERDICT >> ", verdict, RESET)
    if verdict.get("later_sense") is not True:
        return ""
    term = _short_field(verdict.get("period_term"), 40)
    if not term or len(term.split()) > 2:
        # A two-word later prompt is still a search (paper money → paper-credit).
        # A one-word later material with no period word is not (plastic).
        if len(_evidence_tokens(pole)) >= 2:
            return ""
        return None
    if term.lower() == pole.strip().lower():
        return ""
    if term.lower() in ask_stems or _stem_bucket(term) in ask_stems:
        return None
    return term


def _install_period_pole(
    ask_key: str,
    rec: dict[str, Any],
    term: str,
    verdict: dict[str, Any],
) -> str:
    """Point the record at the period word. The later word is not searched."""
    rec["period_blocked"] = True
    new = dict(rec)
    new["concept"] = term
    new["converted_from"] = rec.get("concept") or ""
    new["period_blocked"] = False
    returned = verdict.get("cues")
    if isinstance(returned, list):
        cues = []
        seen: set[str] = set()
        for raw in returned:
            cue = _short_field(raw, 24)
            if not cue or cue.lower() in seen or cue.lower() == term.lower():
                continue
            seen.add(cue.lower())
            cues.append(cue)
        if cues:
            new["cues"] = cues
    bucket = _contrary_concept_meta.setdefault(ask_key, {})
    bucket[term.lower()] = new
    return term


def _pole_period_blocked(pole: str) -> bool:
    low = (pole or "").strip().lower()
    if not low:
        return False
    for bucket in _contrary_concept_meta.values():
        rec = bucket.get(low)
        if rec and rec.get("period_blocked"):
            return True
    return False


def _pole_in_ask_cousin_band(ask: str, pole: str) -> bool:
    """True when the pole, or any word in it, sits with the Ask.

    The whole phrase "stagnant insect" can score under 0.44 while "insect"
    does not. That phrase is still a cousin pole.
    """
    ask_stems = {_stem_bucket(t) for t in _content_words(ask)}
    if _pole_replaces_ask_word(ask, pole):
        # The shared head ("interest") is near the Ask by construction.
        # Only the replacement word can be a cousin.
        texts = [
            t
            for t in _evidence_tokens(pole)
            if _stem_bucket(t) not in ask_stems
        ]
    else:
        texts = [pole]
        texts.extend(t for t in _evidence_tokens(pole) if t.lower() != pole.lower())
    for text in texts:
        sim = _text_cosine(ask, text)
        if sim is not None and sim >= float(_CONTRARY_UNVERIFIED_POLE_MAX):
            return True
    return False


def _pole_stems_already_seen(stems: set[str], seen: set[str]) -> bool:
    """True when this pole repeats a stem already kept (stagnate / stagnant)."""
    if stems <= seen:
        return True
    for stem in stems:
        for prev in seen:
            if len(stem) >= 5 and len(prev) >= 5 and stem[:5] == prev[:5]:
                return True
    return False


def _prune_unverified_ask_cousin_poles(ask: str, poles: list[str]) -> list[str]:
    """Drop poles Sense SLM (gte-small) places with the Ask, verified or not.

    A kind-check label of antonym does not make moth, dragonfly, spider, or
    bird a contrary. A phrase that contains one of those words is the same
    failure. Hand-list pairs (war/peace) never reach this prune.
    """
    out: list[str] = []
    seen_stems: set[str] = set()
    for raw in poles:
        p = " ".join(str(raw or "").split()).strip()
        if not p:
            continue
        if _pole_in_ask_cousin_band(ask, p):
            print(BRIGHT_RED, "POLE IS IN ASK COUSIN BAND: ", _contrary_concept_record(ask, p), RESET)
            if _contrary_concept_record(ask, p).get("reverses_target"):
                print(BRIGHT_MAGENTA, "THIS IS A CONTRARY CONCEPT THAT REVERSES TARGET: ", ask, p, RESET)
                out.append(p)
                continue
            _remember_contrary_tried([p])
            continue
        stems = {_stem_bucket(t) for t in _evidence_tokens(p)}
        if stems and _pole_stems_already_seen(stems, seen_stems):
            continue
        seen_stems |= stems
        out.append(p)
    return out


_pole_archive_cache: dict[str, bool] = {}


def _pole_in_archive(pole: str) -> bool:
    """True when some archive text contains the pole's words. Fails open.

    A pole nothing can retrieve (overgrow: no verse, one prose chunk) only
    spends a verification call and then a retrieval that returns nothing.
    """
    key = " ".join((pole or "").lower().split())
    if not key:
        return False
    if key in _pole_archive_cache:
        return _pole_archive_cache[key]
    try:
        from database import SessionLocal

        db = SessionLocal()
    except Exception:
        return True
    try:
        found = bool(
            scriblerus_search.fetch_lexical_hits(db, key, limit_per_table=1)
        )
    except Exception:
        return True
    finally:
        try:
            db.close()
        except Exception:
            pass
    _pole_archive_cache[key] = found
    return found


def _drop_poles_absent_from_archive(poles: list[str]) -> list[str]:
    """Drop poles the archive cannot answer; they count as tried."""
    present = [p for p in poles if _pole_in_archive(p)]
    gone = [p for p in poles if p not in present]
    if gone:
        _remember_contrary_tried(gone)
    return present


def _vet_invented_poles(ask: str, forks: list[str]) -> list[str]:
    """Sense SLM (gte-small) cousins out first (butterfly→moth), then the kind check.

    TOOL_METHODS probe order: invent, minus Sense SLM (gte-small) cousins, then verify.
    A kind-check 'antonym' must not put moth back on the desk.
    """
    kept = _filter_contrary_poles(ask, forks)
    if kept:
        kept = _drop_poles_absent_from_archive(kept)
    if kept:
        kept = _verify_contrary_concepts(ask, kept)
    if kept:
        kept = _prune_unverified_ask_cousin_poles(ask, kept)
    if kept:
        _scrub_concept_cues(ask, kept)
    return kept


def _note_unsearched_neighbors(
    state: "ResearchState | None",
    named: list[str],
    kept: list[str],
) -> None:
    """Record Sense SLM (gte-small) cousins so invent can avoid them. They are not search poles.

    TOOL_METHODS: neighbor words are not offered as follow paths.
    """
    if state is None:
        return
    kept_l = {k.lower() for k in kept}
    extra: list[str] = []
    seen: set[str] = set()
    for raw in named:
        t = " ".join(str(raw or "").split()).strip()
        if not t or t.lower() in kept_l or t.lower() in seen:
            continue
        if _pole_period_blocked(t):
            continue
        seen.add(t.lower())
        extra.append(t)
    # print("WTF EXTRA??? ", extra[:4])
    state["_contrary_neighbor_poles"] = extra[:4]


def _contrary_search_poles(ant_q: list[str], neighbor_poles: list[str]) -> list[str]:
    """Vetted antitheses only. Sense SLM (gte-small) cousins are not follow paths.

    butterfly→moth is blocked at invent. Searching moth beside a surviving
    pole (bustle) still fills the desk with moth lines tagged as antonyms.
    """
    return list(dict.fromkeys(ant_q))


def _set_contrary_invent_status(
    state: "ResearchState | None", status: str
) -> None:
    if state is None:
        return
    state["_contrary_invent"] = status


_INVENT_ABORT_STATUSES = frozenset(
    {"timeout", "down", "low_memory", "metal", "server", "http"}
)


def _reject_cousin_only_poles(
    ask: str, state: "ResearchState | None", named: list[str]
) -> bool:
    """True when invent named only same-kind cousins — do not search them.

    Invent often answers moth/dragonfly/spider for an insect Ask. Searching
    those as the only Contrary paths parks the real holds in Not Followed.
    """
    usable = [p for p in named if p and not _pole_period_blocked(p)]
    if not usable:
        return False
    survivors_fodder = _filter_contrary_poles(ask, usable)
    period_words = _untried_period_forks(state, ask)
    survivors = survivors_fodder + period_words
    print(BRIGHT_CYAN, "SURVIVORS! @@@@@@@@@@ ", survivors or "NO SURVIVORS! ", RESET)
    survivors = _prune_unverified_ask_cousin_poles(ask, survivors)
    # print(BRIGHT_BLUE, "SURVIVORS! ", survivors or "NO SURVIVORS! ", RESET)
    if survivors:
        _remember_contrary_tried(usable)
        return False
    _remember_contrary_tried(usable)
    _set_contrary_invent_status(state, "cousins_only")
    print(BRIGHT_GREEN, "RETURNING TRUE!!! ", RESET)
    return True


def _discover_contrary_poles(
    ask: str, state: "ResearchState | None" = None
) -> list[str]:
    """Generic poles plus period-diction poles. The period pass only adds."""
    base = _discover_generic_contrary_poles(ask, state)
    if not base:
        return base
    out = list(base) + _discover_period_contrary_poles(ask, state, base) or ""
    return out


def _discover_period_contrary_poles(
    ask: str, state: "ResearchState | None", have: list[str]
) -> list[str]:
    """Extra poles in an 18th-century satirist's diction; never replaces `have`.

    Runs once per Ask. A failed or empty answer yields nothing, and the
    invent status set by the generic pass is left as it was.
    """
    global _last_ollama_status, _last_ollama_detail
    if state is not None:
        if state.get("_contrary_period_done"):
            return []
        state["_contrary_period_done"] = True
    saved = (_last_ollama_status, _last_ollama_detail)
    try:
        named = _llm_contrary_pole_forks(ask, state=state, period=True)

        period_words = _untried_period_forks(state, ask)
        for w in period_words:
            new_named = _llm_contrary_pole_forks(ask, state=state, period=True)
            named += new_named
            named = list(dict.fromkeys(named))
        print("NAMED WITH PERIOD! ", named)
        kept = _vet_invented_poles(ask, named) if named else []
    except Exception:
        kept = []
    finally:
        _last_ollama_status, _last_ollama_detail = saved
    seen = {str(p).strip().lower() for p in have}
    extra: list[str] = []
    for pole in kept:
        key = str(pole).strip().lower()
        if key and key not in seen:
            seen.add(key)
            extra.append(pole)
    if extra:
        _note_unsearched_neighbors(state, list(named), list(have) + extra)
    return extra


def _discover_generic_contrary_poles(
    ask: str, state: "ResearchState | None" = None
) -> list[str]:
    """Find antithesis poles without a Motif hardcode (LLM − Sense SLM (gte-small) cousins).

    One sharper retry when the first invent is empty after the cousin filter —
    small models often emit moth/bird first for insect Asks.
    Reassess sets ``_contrary_force_retry`` so the close path reinvent
    uses the retry prompt, not a first invent.
    Cousin-only invent is not searched as antithesis.
    """
    if (state or {}).get("_contrary_force_retry"):
        print(BRIGHT_MAGENTA, "TEST STATE", state.get("phase"), RESET)
        second = _llm_contrary_pole_forks(ask, state=state, retry=True)
        second_status = _last_ollama_status

        kept2 = _vet_invented_poles(ask, second)
        print(BRIGHT_RED, "KEPT 2 in DISCOVER CONTRARY POLES: ", kept2, RESET)
        if kept2:
            print(BRIGHT_MAGENTA, "IN KEPT 2!!! IN DISCOVER GENERIC CONTRARY POLES: ", RESET)
            _note_unsearched_neighbors(state, second, kept2)
            _set_contrary_invent_status(state, "ok")
            return kept2
        if second_status in _INVENT_ABORT_STATUSES and not second:
            _set_contrary_invent_status(state, second_status)
            print(BRIGHT_CYAN, "111 RETURNING EMPTY ARRAY FROM DISCOVER CONTRARY POLES!!!!!!!!!!! ", RESET)
            return []
        if _reject_cousin_only_poles(ask, state, second):
            print(BRIGHT_CYAN, "222 RETURNING EMPTY ARRAY FROM DISCOVER CONTRARY POLES!!!!!!!!!!! ", RESET)
            return []
        _set_contrary_invent_status(
            state, "malformed" if second_status == "malformed" else (second_status or "empty")
        )
        print(BRIGHT_CYAN, "333 RETURNING EMPTY ARRAY FROM DISCOVER CONTRARY POLES!!!!!!!!!!! ", RESET)
        return []
    first = _llm_contrary_pole_forks(ask, state=state)
    first_status = _last_ollama_status
    kept = _vet_invented_poles(ask, first)
    if kept:
        _note_unsearched_neighbors(state, first, kept)
        _set_contrary_invent_status(state, "ok")
        return kept
    # Timeout/down only abort when invent returned nothing to filter.
    # Cousin-only forks still get one sharper retry.
    # Do not retry when the runner itself is dead (Metal / server) — doubles pain.
    if not first and first_status in _INVENT_ABORT_STATUSES:
        _set_contrary_invent_status(state, first_status)
        return []
    second = _llm_contrary_pole_forks(ask, state=state, retry=True)
    second_status = _last_ollama_status
    kept2 = _vet_invented_poles(ask, second)
    if kept2:
        _note_unsearched_neighbors(state, list(first) + list(second), kept2)
        _set_contrary_invent_status(state, "ok")
        print(BRIGHT_RED, "FAIL IN KEPT 2: ",  kept2, RESET)
        return kept2
    if second_status in _INVENT_ABORT_STATUSES and not second:
        _set_contrary_invent_status(state, second_status)
        print(BRIGHT_RED, "FAIL IN SECOND STATUS: ", RESET)
        return []
    if _reject_cousin_only_poles(ask, state, list(second or first)):
        print(BRIGHT_RED, "FAIL IN COUSIN ONLY POLES: ", RESET)
        return []
    if "malformed" in {first_status, second_status}:
        print(BRIGHT_RED, "FAIL IN MALFORMED", RESET)
        _set_contrary_invent_status(state, "malformed")
    else:
        _set_contrary_invent_status(state, first_status or "empty")
    return []


def _contrary_ignore_stems(state: "ResearchState | None") -> set[str]:
    stems: set[str] = set()
    if state is None:
        return stems
    for raw in state.get("_contrary_ignore") or []:
        for tok in _evidence_tokens(str(raw)):
            stem = _stem_bucket(tok)
            if len(stem) >= 3:
                stems.add(stem)
    return stems


def _contrary_word_blocked(word: str, state: "ResearchState | None") -> bool:
    """True when a session Ignore word is this word, its stem, or its longer form.

    ``small`` must block ``smallness``. The shared stemmer strips a trailing
    ``s`` (``small`` → ``mall``), so prefix match on the clicked word is required.
    """
    raw_ignore = [
        t
        for raw in ((state or {}).get("_contrary_ignore") or [])
        for t in _evidence_tokens(str(raw))
        if len(t) >= 3
    ]
    if not raw_ignore and not _contrary_ignore_stems(state):
        return False
    tokens = [t for t in _evidence_tokens(word) if len(t) >= 3]
    for tok in tokens:
        for ign in raw_ignore:
            if tok == ign:
                return True
            # Longer form only: "small" blocks "smallness". A 3-letter word
            # does not prefix-block ("war" must not drop "warm").
            short, long = (ign, tok) if len(ign) <= len(tok) else (tok, ign)
            if len(short) >= 4 and long.startswith(short) and len(long) > len(short):
                return True
    blocked = _contrary_ignore_stems(state)
    stems = {_stem_bucket(t) for t in tokens if len(_stem_bucket(t)) >= 3}
    return bool(blocked and stems & blocked)


_CONTRARY_REINVENT_MAX = 6
_CONTRARY_HOLD_MIN = 3
_CONTRARY_BARREN_MAX = 3
# One pool for every contrary concept in this search. Each concept is a
# Similar scan; the heap keeps the best of those scans together. Fifty
# lines, so a real keep is not cut off. Lexical hits sit at the top of that scan.
_CONTRARY_HEAP = 50


def _contrary_evidenced_hits(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Lines that show the opposition. A low Ask cosine alone is not one."""
    held: list[dict[str, Any]] = []
    for hit in hits:
        if _contrary_sentence_hold(hit) or (hit.get("contrary_relation", "") == "curated"):
            held.append(hit)
            # print("APPENDED TO / UPDATED HELD!!! ", held.get("match_text",""), "concept sentence: ", held.get("concept_sentence", ""))
            continue
        if hit.get("contrary_read") and _hit_contrary_claim_worthy(hit):
            verdict = _evaluate_contrary_hit(hit)
            print(BRIGHT_YELLOW, "SEE THIS VERDICT!!! ", verdict, RESET)
            # Cosine-bar keeps are Matches. They are not a reason to stop reinventing.
            # if verdict["tier"] in {"strong", "plausible"}:
            if verdict["tier"] in {"strong"}:
                held.append(hit)
                print(GREEN, "VERDICT IN STRONG TIER", RESET)
            else:
                print(RED, "VERDICT NOT IN STRONG TIER", RESET)
            continue
        if hit.get("contrary_via") != "antithesis_probe":
            continue
        verdict = _evaluate_contrary_hit(hit)
        evidence = list(verdict.get("evidence") or [])
        # A verified direct antonym written in the line (improvement for
        # degeneration) is the opposition. A side trait still needs two words.
        direct_word = (
            verdict["tier"] == "strong"
            and bool(evidence)
            and not _keep_needs_two_evidence(hit)
        )
        if (
            # verdict["tier"] in {"strong", "plausible", "semantic"}
            verdict["tier"] in {"strong", "semantic"}
            and (len(evidence) >= 2 or direct_word)
            and _hit_contrary_claim_worthy(hit)
        ):
            held.append(hit)
    return held


def _contrary_evidenced_hold(hits: list[dict[str, Any]]) -> bool:
    """True when a line shows the opposition, not merely a low Ask cosine.

    A geometric line (Ask ≤ −0.14, no opposing words) is not a reason to
    stop reinventing.
    """
    return bool(_contrary_evidenced_hits(hits))


def _contrary_search_satisfied(hits: list[dict[str, Any]]) -> bool:
    """One kept line is not a full Contrary desk.

    The clay couplet is a hold. It is not a reason to leave credit and
    barter unread. Three evidenced lines that can stay on the desk end
    the extra rounds. An illegible line does not.
    """
    held = [h for h in _contrary_evidenced_hits(hits) if _heuristic_legible(h)]
    return len(held) >= _CONTRARY_HOLD_MIN


def _contrary_retries_open(
    state: "ResearchState | None",
    hits: list[dict[str, Any]],
    *,
    ask: str,
    reinvents: int,
) -> bool:
    """True when this search can still ask Ollama for another set of poles.

    The desk must not close while a retry is in process or still a possible
    result of this pass. Closed only when the desk already has its holds,
    the retry budget is spent, Ollama has aborted, or the poles were not
    invented (a hand list, or poles the session forced).
    """
    if reinvents >= _CONTRARY_REINVENT_MAX:
        return False
    if _contrary_search_satisfied(hits):
        return False
    if (state or {}).get("_contrary_invent") in _INVENT_ABORT_STATUSES:
        return False
    if (state or {}).get("_contrary_poles"):
        return False
    if _motif_antonym_queries(ask):
        return False
    return True


def _contrary_another_round(
    state: "ResearchState | None",
    hits: list[dict[str, Any]],
    *,
    ask: str,
    reinvents: int,
    fresh_poles: list[str],
) -> bool:
    """Whether to invent again after this round.

    ``fresh_poles`` empty means the model repeated poles already searched.
    That spends one try. It does not close the rest of the six.
    """
    del fresh_poles
    return _contrary_retries_open(state, hits, ask=ask, reinvents=reinvents)


def _drop_exhausted_poles(
    poles: list[str], state: "ResearchState | None"
) -> list[str]:
    """Poles from a Contrary pass that held nothing. Do not search them again."""
    banned = {
        str(p).strip().lower()
        for p in ((state or {}).get("_contrary_exhausted") or [])
        if str(p).strip()
    }
    print(BRIGHT_MAGENTA, "BANNED / EXHAUSTED POLES: ", banned, RESET)
    if not banned:
        return list(poles)
    return [p for p in poles if p.strip().lower() not in banned]


def _drop_ignored_poles(
    ask: str, poles: list[str], state: "ResearchState | None"
) -> list[str]:
    """Session Ignore bag: drop a pole whose name, factor, or cues were clicked off."""
    if not _contrary_ignore_stems(state):
        return list(poles)
    kept: list[str] = []
    for pole in poles:
        rec = _contrary_concept_record(ask, pole)
        blob = " ".join(
            [pole, str(rec.get("sense") or ""), " ".join(rec.get("cues") or [])]
        )
        ############ IF PROB >> UNCOMMENT
        # if _contrary_word_blocked(blob, state):
        #     continue
        kept.append(pole)
    return kept


def _contrary_path_cap(state: "ResearchState | None", pole: str, factor: str) -> int | None:
    """Session cap for one stream. None means the built-in per-path quota."""
    if state is None:
        return None
    caps = state.get("_contrary_caps") or {}
    for key in (pole, factor, pole.lower(), factor.lower()):
        if key and key in caps:
            try:
                return max(1, min(8, int(caps[key])))
            except (TypeError, ValueError):
                continue
    return None


def _ignore_cache_key(state: "ResearchState | None") -> str:
    words = sorted(
        {
            str(w).strip().lower()
            for w in ((state or {}).get("_contrary_ignore") or [])
            if str(w).strip()
        }
    )
    return "|" + ",".join(words)


def _contrary_pole_queries(
    ask: str, state: "ResearchState | None" = None
) -> list[str]:
    """Research Contrary poles — small path first, Ollama only when that fails.

    1. Curated Club poles (`_MOTIF_ANTONYMS`) when present — deterministic.
    2. Else Ollama invents antitheses (− Sense SLM (gte-small) cousins) — non-deterministic,
       probe invention only (never Matches / gold).

    Keeps the rhetorical + real smallness claim: Sense SLM (gte-small) spine; llama only when
    there is no clear deterministic antonym. Session-cached (non-empty only).
    """
    q = _interest_label(ask).strip().lower()
    if not q:
        return []
    cache_key = q + _ignore_cache_key(state)
    global _last_contrary_tried
    if _contrary_pole_cache.get(cache_key) is None and not _motif_antonym_queries(ask):
        _last_contrary_tried = []

    def done(poles: list[str], cousins: list[str] | None = None) -> list[str]:
        before = list(poles)
        kept = _drop_exhausted_poles(_drop_ignored_poles(ask, poles, state), state)
        print("DONE DROPPED:", [p for p in before if p not in kept], "| exhausted:", (state or {}).get("_contrary_exhausted"), "| ignore:", (state or {}).get("_contrary_ignore"))
        print(BRIGHT_CYAN, "WHAT IS KEPT? ", kept, RESET)
        if state is not None:
            # A later round that only repeats exhausted poles must not wipe
            # the names the desk still has to report.
            if kept or not state.get("_contrary_concepts"):
                state["_contrary_concepts"] = [
                    _contrary_concept_record(ask, p) for p in kept
                ]
            state["_contrary_dropped"] = [p for p in poles if p not in kept] + list(
                cousins or []
            )
        return list(kept)

    # Poles the researcher already has on the rendering. Search these;
    # do not invent a new set and discard them.
    forced: list[str] = []
    forced_seen: set[str] = set()
    for raw in ((state or {}).get("_contrary_poles") or []):
        t = " ".join(str(raw).split()).strip()
        if not t or t.lower() == q or t.lower() in forced_seen:
            continue
        forced_seen.add(t.lower())
        forced.append(t)
    if forced:
        _set_contrary_invent_status(state, "session")
        return done(forced[:8])

    cached = _contrary_pole_cache.get(cache_key)
    if cached is not None:
        _set_contrary_invent_status(state, "cached")
        if isinstance(cached, tuple) and len(cached) >= 3:
            poles, cousins, neighbors = cached[0], cached[1], cached[2]
        elif isinstance(cached, tuple):
            poles, cousins, neighbors = cached[0], cached[1], []
        else:
            poles, cousins, neighbors = cached, [], []
        if state is not None:
            state["_contrary_neighbor_poles"] = list(neighbors or [])
        return done(list(poles), list(cousins))
    raw_curated = _motif_antonym_queries(ask)
    print(BRIGHT_RED, "contrary poles query -- ask >> ", ask, "raw_curated >> ", raw_curated, RESET)
    curated = _filter_contrary_poles(ask, raw_curated)
    kept_l = {c.lower() for c in curated}
    cousins = [p for p in raw_curated if p.lower() not in kept_l]
    if curated:
        merged = curated[:8]
        _contrary_pole_cache[cache_key] = (list(merged), list(cousins))
        _set_contrary_invent_status(state, "curated")
        return done(merged, cousins)
    discovered = _discover_contrary_poles(ask, state=state)
    merged = (discovered or [])[:8]
    print("THESE WILL BE KEPT: ", merged)
    kept_poles = done(merged, cousins)
    # Never cache an empty invent — a cold/timeout Ollama would poison the Motif.
    # Cache only poles that survived the exhausted-pole filter.
    if kept_poles:
        neighbors = list((state or {}).get("_contrary_neighbor_poles") or [])
        _contrary_pole_cache[cache_key] = (list(kept_poles), list(cousins), neighbors)
    return kept_poles


def _period_contrary_pole_forks(
    ask: str, state: "ResearchState | None" = None
) -> list[str]:
    """UI forks when Contrary is empty — same discovery, for Similar-on-pole."""
    return _contrary_pole_queries(ask, state=state)


def _period_sense_forks(
    ask: str, state: "ResearchState | None" = None
) -> list[str]:
    """
    Period Sense candidates when the archive has no claim on the modern Ask.

    Non-empty replies are reused for this process so a later pass does not
    invent a fresh list and search forever. An empty reply is not cached.
    """
    key = _interest_label(ask).strip().lower()
    if key and key in _period_fork_cache:
        return list(_period_fork_cache[key])
    forks = _llm_period_forks(ask, state=state)
    print(BRIGHT_MAGENTA, "PERIOD FORKS!!! ", forks, RESET)
    if key and forks:
        _period_fork_cache[key] = list(forks)
    return forks


def _period_fork_near_ask(ask: str, fork: str) -> bool:
    """Optional embedding nearness — not the SLM verify gate.

    Legacy word-bank bar. SLM-verified Similar forks must not require this;
    providence↔foreknowledge sits at ~0.18 and is still the right period cue.
    """
    sim = _text_cosine(ask, fork)
    return sim is not None and sim >= PERIOD_FORK_WORD_MIN


def _period_fork_shape_ok(ask: str, fork: str) -> bool:
    """Basic widen shape for an SLM-verified period cue — no embedding veto."""
    orig = _interest_label(ask).strip()
    cand = " ".join((fork or "").split())
    if not orig or not cand or cand.lower() == orig.lower():
        return False
    if len(cand.split()) > 4 or len(cand) > 40:
        return False
    if re.search(r"['’]", cand):
        return False
    tokens = [t.lower() for t in re.findall(r"[a-z]+(?:-[a-z]+)?", cand.lower())]
    if not tokens or any(t in _WIDEN_BLOCKLIST for t in tokens):
        return False
    return True


def _period_fork_archive_supports_ask(
    ask: str,
    fork: str,
    *,
    sentences_for=None,
    score_texts=None,
) -> bool:
    """False when Club archive use of the fork is a different idea from the Ask.

    SLM invent+verify may accept a polysemic synonym (acuity↔a common period
    word). Lexical Motif of that word then carries lines whose Club sense is
    something else. The archive residue test is the concept gate: at least one
    Club sentence must still match the Ask after the fork word is removed.
    No archive lines / unjudged → True (do not invent a veto).

    Sterile modern Asks (``unify``) never Motif-name in Club: sentence cosine
    to the Ask stays under the claim bar even for true period kin
    (``unite`` / ``united``). Residue cannot corroborate those — fail open
    and let Motif-exact of the verified fork seat Matches.
    """
    ask0 = (ask or "").strip()
    fork0 = (fork or "").strip()
    if not ask0 or not fork0:
        return False
    word_sim = _text_cosine(ask0, fork0)
    if word_sim is None:
        word_sim = 0.0
    _ordered, meta = _rank_probes_by_sentence(
        ask0,
        [(fork0, float(word_sim))],
        sentences_for=sentences_for,
        score_texts=score_texts,
    )
    m = meta.get(fork0.lower()) or {}
    if not m:
        return True
    if m.get("sentence_hold"):
        return True
    # Ask barely scores on the Club line — cannot prove a Club-sense mismatch.
    if float(m.get("sentence_full") or 0) < claim_sim():
        return True
    return False


def _untried_period_forks(state: "ResearchState", ask: str) -> list[str]:
    """Period words for this Ask that this search has not Sensed yet.

    Similar uses SLM invent+verify (``_similar_period_forks_verified``).
    Do not call ``_period_sense_forks`` here — that is a different prompt and
    was inventing ``preknowledge`` mid-brief while Similar already had cues.
    """
    forks = [
        q
        for q in _similar_period_forks_verified(ask, state)
        if _period_fork_shape_ok(ask, q)
    ]
    return _unused_queries(state, forks)


_STOP_EMPHASIS = {
    "that", "this", "with", "from", "have", "were", "been", "their", "them",
    "which", "when", "what", "your", "into", "then", "than", "some", "upon",
}

_INTEREST_LEAD = re.compile(
    r"(?i)^(i(?:'m| am) (?:interested in|curious about|looking (?:for|into)|wondering about)|"
    r"i want to (?:know|read|explore|find)|tell me about|what(?:'s| is) (?:about )?|"
    r"can you (?:find|search|show)|looking for)\s+"
)

# Long pastes (headlines, sentences) dilute Sense SLM (gte-small) against line embeddings.
_LONG_ASK_CHARS = 72
_LONG_ASK_CONTENT_WORDS = 8
_MOTIF_MAX_WORDS = 4

_MOTIF_COMPRESS = (
    "You extract a Sense search motif for an 18th-century Scriblerus Club archive "
    "(Pope, Swift, Gay, and related satire). "
    "Given a long Ask or news-like paste, return ONE short motif: 1–4 words, "
    "concrete nouns preferred (pride, dulness, famine, vanity, war, court, wit). "
    "No full sentence. No commentary. JSON only: {\"motif\":\"...\"}"
)

_NEWSY_STOP = {
    "says", "said", "amid", "after", "before", "during", "today", "yesterday",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "june", "july", "august", "september",
    "october", "november", "december", "breaking", "update", "report", "reports",
    "officials", "government", "president", "minister", "police", "according",
    "could", "would", "should", "about", "against", "between", "through",
    "people", "years", "year", "week", "weeks", "month", "months", "new",
    "first", "last", "next", "also", "still", "just", "over", "under", "into",
    "global", "leaders", "leader", "conflict", "diplomacy", "diplomatic",
    "rising", "warn", "warns", "warning", "fail", "fails", "failed", "failure",
    "official", "nation", "nations", "world", "international", "crisis",
}

# Prefer these when they appear in a long paste (Sense motifs that fit the archive).
_LITERARY_BOOST = {
    "pride", "vanity", "dulness", "dullness", "famine", "wit", "court", "war",
    "ambition", "folly", "vice", "virtue", "satire", "dunce", "dunciad",
    "spleen", "rage", "avarice", "luxury", "corruption", "hypocrisy",
    "affectation", "pedant", "pedantry", "dull", "knave", "coxcomb",
    "beau", "belle", "toilet", "lock", "sylph", "gulliver", "yahoo",
    "houyhnhnm", "laputa", "lagado", "struldbrug", "beggar", "opera",
}


def _ask_is_long(text: str) -> bool:
    msg = (text or "").strip()
    if not msg:
        return False
    if len(msg) >= _LONG_ASK_CHARS:
        return True
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", msg)
    content = [
        w
        for w in words
        if w.lower() not in _CAP_STOP
        and w.lower() not in _STOP_EMPHASIS
        and w.lower() not in _NEWSY_STOP
        and len(w) >= 3
    ]
    return len(content) >= _LONG_ASK_CONTENT_WORDS


def _motif_heuristic(text: str) -> str:
    """
    Offline fallback when Ollama is down: pick a few contentful tokens.
    Prefer literary / period nouns over news filler.
    """
    msg = (text or "").strip()
    segment = re.split(r"[.!?;:\n|/]+", msg, maxsplit=1)[0].strip() or msg
    tokens = re.findall(r"[A-Za-z][A-Za-z'-]{2,}", segment)
    scored: list[tuple[float, str]] = []
    seen: set[str] = set()
    for i, tok in enumerate(tokens):
        low = tok.lower()
        if low in seen:
            continue
        if low in _CAP_STOP or low in _STOP_EMPHASIS or low in _NEWSY_STOP:
            continue
        if low in _COMMON_NOUNS and len(low) < 5 and low not in _LITERARY_BOOST:
            continue
        seen.add(low)
        score = len(low) * 1.1 - i * 0.2
        if low in _LITERARY_BOOST or low in _MOTIF_SYNONYMS:
            score += 8.0
        if tok[:1].isupper() and i < 6 and low in _LITERARY_BOOST:
            score += 1.0
        scored.append((score, low))
    scored.sort(key=lambda t: (-t[0], t[1]))
    literary = [w for s, w in scored if s >= 8.0]
    if literary:
        return " ".join(literary[:2])
    picks = [w for _, w in scored[:_MOTIF_MAX_WORDS]]
    if not picks:
        for tok in tokens:
            low = tok.lower()
            if low in _CAP_STOP or low in _STOP_EMPHASIS or low in _NEWSY_STOP:
                continue
            picks.append(low)
            if len(picks) >= 2:
                break
    return " ".join(picks[:_MOTIF_MAX_WORDS]).strip()


def _compress_to_sense_motif(
    text: str, state: "ResearchState | None" = None
) -> tuple[str, str]:
    """
    Return (motif, how) where how is 'as-is' | 'ollama' | 'heuristic'.
    Short Asks pass through; long pastes compress before Sense SLM (gte-small) embed.
    """
    label = _interest_label(text)
    if not label:
        return "", "as-is"
    if not _ask_is_long(label):
        return label, "as-is"
    if _ollama_preflight() == "ok":
        _emit_ollama_wait(
            state, _OLLAMA_WAIT_COMPRESS, step="ollama-compress"
        )
        raw = _chat(
            _MOTIF_COMPRESS,
            label,
            json_mode=True,
            timeout=_OLLAMA_INVENT_TIMEOUT,
            num_predict=_OLLAMA_INVENT_NUM_PREDICT,
            num_ctx=_OLLAMA_DEFAULT_NUM_CTX,
        )
        data = _parse_json(raw)
        motif = re.sub(r"\s+", " ", str(data.get("motif") or "")).strip().strip("\"'")
        words = motif.split()
        if 1 <= len(words) <= 6 and len(motif) <= 64:
            return motif, "ollama"
    heuristic = _motif_heuristic(label)
    return (heuristic or label.split()[0]), "heuristic"


_META_QUESTION = re.compile(
    r"(?i)\b("
    r"who are you|what are you|what can you do|how do you work|"
    r"how does (this|ask|the (tool|app|bot|desk)) work|how does this|what is this|"
    r"how do i (use|search|ask)|help( me)?( use| with this)?|"
    r"your (name|role|job)|are you (an |a )?(ai|bot|agent|llm)|"
    r"what (is|are) (sense|sound|ask)|difference between sense and sound|"
    r"ask tab|this (tool|app|bot|desk)|"
    r"do i need ollama|is ollama|what is chroma|what is langgraph|"
    r"can you (hear|understand) me"
    r")\b"
)
_GREETING_ONLY = re.compile(
    r"(?i)^(hi|hello|hey|thanks|thank you|good (morning|evening|afternoon)|ok|okay)\W*$"
)


def classify_intent(message: str) -> tuple[IntentKind, str]:
    """Greetings and 'how does this work' are chat. Everything else is a corpus search."""
    msg = (message or "").strip()
    if not msg:
        return "direct", ""
    if _GREETING_ONLY.match(msg) or _META_QUESTION.search(msg):
        return "direct", ""
    return "research", _interest_label(msg)


def _interest_label(text: str) -> str:
    """Strip 'I'm interested in…' so Sense is a motif, not the whole utterance."""
    msg = (text or "").strip()
    stripped = _INTEREST_LEAD.sub("", msg).strip(" .?!,")
    return stripped or msg


def _emphasize_words(hits: list[dict[str, Any]], extra: list[str] | None = None) -> list[str]:
    """Charged words in Sense lines — seeds for Sound ripples."""
    found: list[str] = []
    seen: set[str] = set()

    def add(word: str) -> None:
        w = (word or "").strip()
        if len(w) < 4:
            return
        key = w.lower()
        if key in _STOP_EMPHASIS or key in seen:
            return
        seen.add(key)
        found.append(w)

    for item in extra or []:
        add(item)
    for h in hits[:6]:
        text = h.get("text") or ""
        for tok in re.findall(r"[A-Z][A-Za-z']{3,}|[A-Za-z']{5,}", text):
            add(tok)
            if len(found) >= 8:
                return found
    return found


_WORD_BANK: list[str] | None = None
_WORD_VECS = None


def _content_words(text: str) -> list[str]:
    return [
        w for w in re.findall(r"[A-Za-z']{4,}", text or "")
        if w.lower() not in _STOP_EMPHASIS
    ]


def _load_word_vecs(ml, words: list[str]):
    """Word-bank vectors from disk when the model, calibration and words match.

    Embedding ~30,000 words takes about 50 seconds on CPU, and used to be paid
    again by the first search after every restart. The key covers the model
    name, the calibration file and the word list, so any change re-embeds.
    """
    import hashlib

    import torch

    try:
        h = hashlib.sha256()
        h.update(str(ml.MODEL_NAME).encode())
        try:
            h.update(ml.CALIBRATION_FILE.read_bytes())
        except OSError:
            pass
        h.update("\n".join(words).encode())
        path = ml._LOCAL_HUB.parent / f"word_bank_{h.hexdigest()[:16]}.pt"
    except Exception:
        return ml.embed(words).detach().cpu()
    try:
        if path.exists():
            vecs = torch.load(path, map_location="cpu")
            if getattr(vecs, "shape", (0,))[0] == len(words):
                return vecs
    except Exception:
        pass
    vecs = ml.embed(words).detach().cpu()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        for old in path.parent.glob("word_bank_*.pt"):
            old.unlink(missing_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save(vecs, tmp)
        tmp.replace(path)
    except Exception:
        pass
    return vecs


def _hf_word_bank() -> tuple[list[str], Any] | tuple[None, None]:
    """The model's whole word vocabulary, plus ECCO words it never learned.

    The first 3,500 tokens are the most common words, so a bank cut there can
    only ever suggest common words. A rare or period word never gets proposed
    as a probe, and the line that names it stays in Not followed. The full
    vocabulary is about 20,000 words.

    The vocabulary is modern, so a period word such as ``flatulence`` is not
    in it at all. ECCO words the model has no token for are added here, so a
    period word can be a neighbor of a modern Ask. About 30,000 words in all,
    embedded once, the first time an Ask needs it.
    """
    global _WORD_BANK, _WORD_VECS
    if _WORD_BANK is not None and _WORD_VECS is not None:
        return _WORD_BANK, _WORD_VECS
    try:
        import ml

        model = ml.load_model()
        vocab = model.tokenizer.get_vocab()
        seen: set[str] = set()
        words: list[str] = []
        for tok, _idx in sorted(vocab.items(), key=lambda kv: kv[1]):
            if (
                tok.isalpha()
                and tok.islower()
                and 4 <= len(tok) <= 14
                and not tok.startswith("#")
                and tok not in seen
            ):
                seen.add(tok)
                words.append(tok)
        try:
            from training import period_vocab

            period_vocab.ensure_cached(download=False)
            for word, count in period_vocab._get_ecco().items():
                w = (word or "").strip().lower()
                try:
                    n = int(count)
                except (TypeError, ValueError):
                    continue
                if (
                    w.isalpha()
                    and 4 <= len(w) <= 14
                    and n >= period_vocab.DEFAULT_MIN_COUNT
                    and w not in seen
                ):
                    seen.add(w)
                    words.append(w)
        except Exception:
            pass
        vecs = _load_word_vecs(ml, words)
        _WORD_BANK, _WORD_VECS = words, vecs
        return _WORD_BANK, _WORD_VECS
    except Exception:
        return None, None


def _hf_nearby_scored(
    query: str, k: int = 8, *, min_sim: float = 0.42
) -> list[tuple[str, float]]:
    """Nearest vocab tokens and their word cosines in the live embedder's space."""
    q = (query or "").strip()
    if not q:
        return []
    try:
        import torch
        import ml

        words, vecs = _hf_word_bank()
        if not words or vecs is None:
            return []
        qv = ml.embed([q])[0].detach().cpu()
        sims = ml.cosine_similarity(qv.unsqueeze(0), vecs)
        take = min(k + 24, len(words))
        vals, idx = torch.topk(sims, take)
        skip = {w.lower() for w in _content_words(q)} | _STOP_EMPHASIS | _WIDEN_BLOCKLIST
        # A phrase is one unit: neighbours built on a single one of its words
        # (grand -> grandeur, grandsires) are that word's drift, not the idiom's.
        content = [c.lower() for c in _content_words(q)]
        stems = [c[:5] for c in content if len(c) >= 4] if len(content) >= 2 else []
        out: list[tuple[str, float]] = []
        for score, i in zip(vals.tolist(), idx.tolist()):
            if float(score) < min_sim:
                break
            w = words[i]
            if w.lower() in skip:
                continue
            if stems and any(w.lower().startswith(st) for st in stems):
                continue
            # Cosine-gated neighbors — do not require stem overlap with the Ask.
            if not _widen_query_ok(q, w, semantic=True):
                continue
            out.append((w, float(score)))
            if len(out) >= k:
                break
        return out
    except Exception:
        return []


def _hf_nearby_words(query: str, k: int = 8, *, min_sim: float = 0.42) -> list[str]:
    """Nearest vocab tokens to the query in the live embedder's space.

    This *is* the sterile-Ask synonym fan-out seed (period_vocab / semantic_cousin).
    Must use ``semantic=True`` on the widen guard — stem overlap would drop
    horror/fear for terrifying and leave only hand ``_MOTIF_SYNONYMS`` working.
    min_sim still drops weak topic drift; blocklist still blocks faith dumps.
    """
    return [w for w, _ in _hf_nearby_scored(query, k=k, min_sim=min_sim)]


def _stem_bucket(word: str) -> str:
    """Crude stem so skepticism / sceptical / skeptic collide; faith does not."""
    w = re.sub(r"[^a-z]", "", (word or "").lower())
    w = w.replace("scept", "skept")
    for suf in (
        "icism", "ical", "ism", "ist", "ive", "ion", "ing", "ness", "ment",
        "ous", "ied", "ies", "ed", "es", "s",
    ):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            w = w[: -len(suf)]
            break
    return w[:7] if len(w) >= 7 else w


# Glue that would make any two long sentences look like the same claim.
_SUMMARY_GENERIC = {
    "another", "through", "before", "there", "these", "those", "which",
    "their", "would", "could", "should", "about", "after", "where",
    "still", "never", "every", "other", "being", "shall", "might",
    "again", "under", "while", "since", "until", "among",
}


def _summary_stems(text: str) -> set[str]:
    """Content stems of a conceptual summary. Short glue words do not count."""
    stems: set[str] = set()
    for word in _content_words(text):
        stem = _stem_bucket(word)
        if len(stem) >= 6 and stem not in _SUMMARY_GENERIC:
            stems.add(stem)
    return stems


# A summary word earns the claim when taking it out drops the summary's
# cosine to the Ask by at least this much. "Digestion" does. "Disorder" does not.
SUMMARY_CLAIM_DROP = 0.025
_claim_stem_cache: dict[tuple[str, str], set[str]] = {}


def _summary_keep_floor(summary_score: float) -> float:
    """How close a line must be to a summary that itself sits under the claim bar."""
    return min(claim_sim(), max(0.30, float(summary_score) - 0.02))


def _claim_stems(ask: str, sentence: str, *, score_against=None) -> set[str]:
    """Stems the summary's score actually depends on.

    Any long word in the sentence is not the claim. Removing "disorder" barely
    moves the score. Removing "digestion" does. Lines have to carry one of
    those.
    """
    stems = _summary_stems(sentence)
    key = (_interest_label(ask).strip().lower(), " ".join((sentence or "").split()).lower())
    if not ask or not stems:
        return stems
    cached = _claim_stem_cache.get(key)
    if cached is not None:
        return set(cached)
    score_against = score_against or _cosines_against
    words = _content_words(sentence)
    variants = [sentence]
    order: list[str] = []
    for stem in sorted(stems):
        replaced = sentence
        for word in words:
            if _stem_bucket(word) != stem:
                continue
            replaced = re.sub(
                rf"\b{re.escape(word)}\b",
                "matter",
                replaced,
                flags=re.IGNORECASE,
            )
        if replaced == sentence:
            continue
        order.append(stem)
        variants.append(replaced)
    try:
        scores = score_against(ask, variants) or []
    except Exception:
        scores = []
    if not scores or scores[0] is None:
        _claim_stem_cache[key] = set(stems)
        return set(stems)
    full = float(scores[0])
    claim = {
        stem
        for stem, score in zip(order, scores[1:])
        if score is not None and full - float(score) >= SUMMARY_CLAIM_DROP
    }
    kept = claim or set(stems)
    _claim_stem_cache[key] = set(kept)
    return set(kept)


def _carries_summary(
    hit: dict[str, Any],
    sentence: str,
    claim_stems: set[str] | None = None,
) -> bool:
    """The line uses the summary's claim, not merely a nearby cosine.

    A high cosine between two couplets is not a conceptual match. The line
    has to carry a content stem the summary's score depends on.
    """
    want = set(claim_stems) if claim_stems is not None else _summary_stems(sentence)
    if not want:
        return False
    shown = _line_sentence(hit) or _first_line(hit)
    return bool(want & _summary_stems(shown))


def _lines_naming_stems(stems: set[str], *, limit: int = 12) -> list[dict[str, Any]]:
    """Archive lines that use a claim stem. The nearest-vector list can miss them."""
    wanted = sorted({stem for stem in stems if len(stem) >= 6})
    if not wanted:
        return []
    try:
        from sqlalchemy import text

        from database import SessionLocal
    except Exception:
        return []
    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    db = SessionLocal()
    try:
        for stem in wanted:
            got = 0
            pat = rf"\y{re.escape(stem)}\w*"
            for table_name, text_field in scriblerus_search.SOUND_TEXT_TABLES:
                if got >= limit:
                    break
                try:
                    rows = db.execute(
                        text(
                            f"SELECT id, source, CAST({text_field} AS TEXT) AS text "
                            f"FROM {table_name} "
                            f"WHERE {text_field} IS NOT NULL "
                            f"AND CAST({text_field} AS TEXT) ~* :pat "
                            f"LIMIT {int(limit)}"
                        ),
                        {"pat": pat},
                    ).fetchall()
                except Exception:
                    try:
                        db.rollback()
                    except Exception:
                        pass
                    continue
                for row in rows:
                    raw = " ".join(str(row[2] or "").split())
                    if not raw or raw.lower() in seen:
                        continue
                    seen.add(raw.lower())
                    try:
                        row_id = int(row[0])
                    except (TypeError, ValueError):
                        continue
                    found.append(
                        {
                            "table": table_name,
                            "id": row_id,
                            "source": str(row[1] or ""),
                            "text": raw,
                            "full_text": raw,
                            "channel": "sense",
                        }
                    )
                    got += 1
                    if got >= limit:
                        break
    except Exception:
        return found
    finally:
        db.close()
    return found


def _shared_prefix_len(a: str, b: str) -> int:
    n = 0
    for ca, cb in zip((a or "").lower(), (b or "").lower()):
        if ca != cb:
            break
        n += 1
    return n


def _free_standing_word(token: str) -> bool:
    """True when ``token`` is a free attested word — not a peel leftover.

    Used for un- negation: ``unlearned``→``learned`` (attested) vs
    ``unify``→``ify`` / ``unanimous``→``animous`` (not free words).
    No hand list of crumbs — ECCO attestation decides. Remainders shorter
    than 4 letters (``ify``, ``ion``) never count.
    """
    t = re.sub(r"[^a-z]", "", (token or "").lower())
    if len(t) < 4:
        return False
    try:
        from training import period_vocab

        period_vocab.ensure_cached(download=False)
        # Exact attestation only — stemming ``animous``→``anim`` would false-peel
        # ``unanimous`` as English un- negation.
        return bool(period_vocab.attested(t))
    except Exception:
        return False


def _strip_negation_prefix(word: str) -> str:
    """Peel one productive negation prefix; empty when none apply.

    Only un-/non-/anti-/dis-. Do **not** strip in-/im-/ir- (intelligence).
    For ``un-``, peel only when the remainder is a free-standing word
    (``unlearned``→``learned``). ``unify`` / ``union`` / ``unanimous`` leave
    non-words — not English un- negation. Spelling poison is then: shared
    leading ``un`` with a real un- negation probe.
    """
    w = re.sub(r"[^a-z]", "", (word or "").lower())
    for pre in ("anti", "non", "dis", "un"):
        if not w.startswith(pre):
            continue
        rem = w[len(pre) :]
        if len(rem) < 4:
            continue
        if pre == "un" and not _free_standing_word(rem):
            continue
        return rem
    return ""


def _english_un_negation(word: str) -> bool:
    """True when ``un-`` peels to a free-standing word (``unlearned``)."""
    w = re.sub(r"[^a-z]", "", (word or "").lower())
    return bool(w.startswith("un") and _strip_negation_prefix(w))


def _latin_uni_compound(word: str) -> bool:
    """``un…`` form that is not English un- negation (peel leaves a non-word).

    Derived from the free-word peel — not a hand list of uni- stems.
    """
    w = re.sub(r"[^a-z]", "", (word or "").lower())
    if not w.startswith("un") or len(w) < 5:
        return False
    return not _english_un_negation(w)


def _un_prefix_spelling_poison(ask: str, cand: str) -> bool:
    """Shared leading ``un`` letters poisoning Sense widen — not Motif sense.

    Bare ``un`` overlap (prefix length ≤ 2) is spelling poison:
    ``unify``↔``unlearned``, ``unify``↔``untie``. Real kin share more than
    ``un`` (``unify``↔``union``/``unite`` share ``uni``). Path-family
    inflections still pass. One side peeling as English un- negation and the
    other not is also poison when they only share ``un``.
    """
    a = re.sub(r"[^a-z]", "", (ask or "").lower())
    c = re.sub(r"[^a-z]", "", (cand or "").lower())
    if not a.startswith("un") or not c.startswith("un"):
        return False
    if _same_path_family(a, c) or _same_path_family(c, a):
        return False
    pref = _shared_prefix_len(a, c)
    # Only the letters ``un`` in common — not ``uni`` / ``una`` / ``unha``…
    if pref <= 2:
        return True
    a_neg = _english_un_negation(a)
    c_neg = _english_un_negation(c)
    return a_neg != c_neg


def _uni_un_prefix_collision(ask: str, cand: str) -> bool:
    """Alias for ``_un_prefix_spelling_poison`` (primary peel-validity gate)."""
    return _un_prefix_spelling_poison(ask, cand)

def _edit_distance_le(a: str, b: str, *, max_dist: int = 2) -> bool:
    """True when Levenshtein(a, b) ≤ max_dist (small strings only)."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > max_dist:
        return False
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        row_min = i
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if cur[j] < row_min:
                row_min = cur[j]
        if row_min > max_dist:
            return False
        prev = cur
    return prev[-1] <= max_dist


def _letter_shape_stem(word: str) -> str:
    """Light lemma for letter-shape compares (clamoured→clamor, glamorous→glamor)."""
    w = re.sub(r"[^a-z]", "", (word or "").lower())
    if w.endswith("ous") and len(w) > 6:
        w = w[:-3]
    if w.endswith("ing") and len(w) > 6:
        w = w[:-3]
    elif w.endswith("ied") and len(w) > 5:
        w = w[:-3] + "y"
    elif w.endswith("ed") and len(w) > 5:
        w = w[:-2]
    elif w.endswith("ies") and len(w) > 5:
        w = w[:-3] + "y"
    elif w.endswith("es") and len(w) > 5:
        w = w[:-2]
    elif w.endswith("s") and len(w) > 4 and not w.endswith("ss"):
        w = w[:-1]
    if w.endswith("our") and len(w) > 5:
        w = w[:-3] + "or"
    return w


def _ask_letter_shape_collision(ask: str, cand: str) -> bool:
    """Signal only — also fires for real kin (clamour↔clamoured). Not a Motif veto alone."""
    a = re.sub(r"[^a-z]", "", (ask or "").lower())
    c = re.sub(r"[^a-z]", "", (cand or "").lower())
    if len(a) < 5 or len(c) < 4:
        return False
    a_core = _strip_negation_prefix(a) or a
    c_core = _strip_negation_prefix(c) or c
    return _edit_distance_le(
        _letter_shape_stem(a_core), _letter_shape_stem(c_core), max_dist=2
    )


def _negation_shape_probe_junk(ask: str, probe: str) -> bool:
    """True only for un-/non-/anti- Asks whose probe letter-shapes the peel.

    Cuts unglamorous→clamoured. Keeps clamour→clamoured, honour→honor,
    transparent→transparency, dispose→disposed (dis- excluded on purpose).
    Asks whose un- peel leaves a crumb shorter than a free word (``unify``→
    ``ify``, ``union``→``ion``) are not un- negation — remainder must be
    at least 4 letters for this gate.
    """
    a = re.sub(r"[^a-z]", "", (ask or "").lower())
    p = re.sub(r"[^a-z]", "", (probe or "").lower())
    if len(a) < 6 or len(p) < 4:
        return False
    core = ""
    for pre in ("anti", "non", "un"):
        if a.startswith(pre) and len(a) - len(pre) >= 4:
            core = a[len(pre) :]
            break
    if not core:
        return False
    if _same_path_family(p, a):
        return False
    return _edit_distance_le(
        _letter_shape_stem(core), _letter_shape_stem(p), max_dist=2
    )


def _orthographic_false_friend(ask: str, cand: str) -> bool:
    """True for embedding word-bank lookalikes (disposd↔disproportion).

    Only when they share a short stub prefix of a long Ask. Zero shared
    prefix (providence↔foreknowledge) is not this trap — that is SLM sense
    territory, not orthography.

    Not a suffix/morphology cousin (unify↔signify) and not a letter-shape
    collision (glamorous↔clamorous) — those are separate traps below.
    """
    a = re.sub(r"[^a-z]", "", (ask or "").lower())
    c = re.sub(r"[^a-z]", "", (cand or "").lower())
    if len(a) < 8 or len(c) < 4:
        return False
    if _stem_bucket(a) == _stem_bucket(c):
        return False
    pref = _shared_prefix_len(a, c)
    # Same long stem family (disproport… / disproportiond).
    if pref >= max(6, len(a) - 4):
        return False
    # Must actually share a stub (dis-, fore-) — not unrelated lemmas.
    if pref < 3:
        return False
    # Short shared stub while Ask keeps a long unique tail (disposd trap).
    return pref <= 4 and len(a) - pref >= 5 and abs(len(a) - len(c)) >= 3


# Productive verbalizing endings Sense SLM clusters as if they shared sense.
_PRODUCTIVE_VERB_SUFFIXES = (
    "ification",
    "ifying",
    "ified",
    "ifyd",  # period past (signifyd / ratifyd) — same trap as -ify
    "ifies",
    "ify",
    "ization",
    "isation",
    "izing",
    "ising",
    "ized",
    "ised",
    "izd",  # period past of -ize
    "isd",  # period past of -ise
    "izes",
    "ises",
    "ize",
    "ise",
)


def _productive_verb_affix(word: str) -> tuple[str, str] | None:
    """``(stem, suffix)`` for -ify/-ize/-ise family; else None.

    Stem floor is 2 so ``unify`` (stem ``un``) still counts — that is the
    suffix/morphology cousin case against ``signify``.
    """
    w = re.sub(r"[^a-z]", "", (word or "").lower())
    for suf in _PRODUCTIVE_VERB_SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 2:
            return w[: -len(suf)], suf
    return None


def _suffix_morphology_cousin(ask: str, cand: str) -> bool:
    """Shared productive -ify/-ize ending, different stems — not a sense cousin.

    ``unify``↔``signify``: Sense SLM clusters the suffix, not the meaning.
    ``unify``↔``unified`` / ``terrify``↔``horror`` are not this trap.
    """
    a = _productive_verb_affix(ask)
    c = _productive_verb_affix(cand)
    if not a or not c:
        return False
    stem_a, _suf_a = a
    stem_c, _suf_c = c
    if _stem_bucket(stem_a) == _stem_bucket(stem_c):
        return False
    if _same_path_family(ask, cand) or _same_path_family(cand, ask):
        return False
    sa = _stem_bucket(_letter_shape_stem(ask))
    sc = _stem_bucket(_letter_shape_stem(cand))
    if sa == sc:
        return False
    return True


def _letter_shape_probe_trap(ask: str, cand: str) -> bool:
    """Letter-shape collision across different stems — not a sense cousin.

    ``glamorous``↔``clamorous``. Same-stem kin (``clamour``↔``clamorous``,
    ``unify``↔``unified``) is not this trap. Two Latin uni- compounds
    (``unify``↔``union``) share real sense — not a lookalike trap.
    """
    if not _ask_letter_shape_collision(ask, cand):
        return False
    if _latin_uni_compound(ask) and _latin_uni_compound(cand):
        return False
    if _same_path_family(ask, cand) or _same_path_family(cand, ask):
        return False
    sa = _stem_bucket(_letter_shape_stem(ask))
    sc = _stem_bucket(_letter_shape_stem(cand))
    if sa == sc:
        return False
    if min(len(sa), len(sc)) >= 4 and (sa.startswith(sc) or sc.startswith(sa)):
        return False
    return True


def _widen_query_ok(
    original: str,
    candidate: str,
    *,
    semantic: bool = False,
) -> bool:
    """True when a widen query is still about the Ask — not a keyword dump to another topic.

    Stem overlap is the default guard (stops skepticism → faith from a weak line).
    ``semantic=True`` is for Sense SLM (gte-small)-vetted vocab neighbors when the Ask has no
    claim yet — modern motifs often share no stem with period near-synonyms,
    and those must still be allowed to fan out.
    """
    orig = _interest_label(original).strip()
    cand = " ".join((candidate or "").split())
    if not orig or not cand:
        return False
    if cand.lower() == orig.lower():
        return False
    # Full verse lines as Sense queries are how "faith…" latches from a weak neighbor.
    if len(cand.split()) > 5 or len(cand) > 48:
        return False
    # Possessive / elided place crumbs (Tow'r's) are not motifs — steam→steams asides
    # were mining these and stomping better Ask neighbors.
    if re.search(r"['’]", cand):
        return False
    tokens = [t.lower() for t in re.findall(r"[a-z]+(?:-[a-z]+)?", cand.lower())]
    if not tokens:
        return False
    if any(t in _WIDEN_BLOCKLIST for t in tokens):
        return False
    # Spelling/morphology traps before any "same stem / semantic near" pass.
    # Otherwise a shared letter stub (``un``) or SLM neighbor can seat a probe
    # that was never ask→probe sense — only shared prefix / embedding noise.
    if _orthographic_false_friend(orig, cand):
        return False
    if semantic and _suffix_morphology_cousin(orig, cand):
        return False
    if semantic and _letter_shape_probe_trap(orig, cand):
        return False
    if semantic and _un_prefix_spelling_poison(orig, cand):
        return False
    o_stems = {_stem_bucket(t) for t in _content_words(orig)}
    c_stems = {_stem_bucket(t) for t in _content_words(cand)}
    if o_stems & c_stems:
        return True
    # Curated motif expansions are trusted (disparity for disproportion).
    for span in re.findall(r"[a-z]+(?:-[a-z]+)?", orig.lower()):
        if cand.lower() in {s.lower() for s in _MOTIF_SYNONYMS.get(span, ())}:
            return True
    # Sense-SLM-near single motifs only — never mine this from a verse dump.
    # Still requires the poison/morphology gates above (ask vs probe).
    if semantic and len(tokens) <= 3:
        return True
    return False


def _lexical_synonym_queries(
    query: str,
    *,
    k: int = 8,
    min_sim: float = 0.45,
    limit: int = 8,
) -> list[str]:
    """Sense queries from Sense SLM (gte-small) nearby words — not WordNet/NLTK.

    Typed widen label: ``semantic_cousin`` (no period attestation gate).
    """
    q = _interest_label(query)
    terms = _content_words(q)
    nearby: list[str] = []
    seen: set[str] = set()
    for w in _hf_nearby_words(q, k=k, min_sim=min_sim):
        low = w.lower()
        if low not in seen:
            seen.add(low)
            nearby.append(w)
    out: list[str] = []
    used: set[str] = set()

    def push(text: str) -> None:
        t = " ".join((text or "").split())
        if not t or t.lower() == q.lower() or t.lower() in used:
            return
        # HF neighbors are already cosine-gated; allow non-stem period near-synonyms.
        if not _widen_query_ok(q, t, semantic=True):
            return
        used.add(t.lower())
        out.append(t)

    for nb in nearby:
        replaced = False
        for term in terms:
            if term.lower() == nb.lower():
                continue
            if re.search(rf"\b{re.escape(term)}\b", q, re.I):
                push(re.sub(rf"\b{re.escape(term)}\b", nb, q, count=1, flags=re.I))
                replaced = True
                break
        if not replaced:
            push(nb)
        if len(out) >= limit:
            break
    return out


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a or not b:
        return max(len(a), len(b))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


_period_spelling_cache: dict[str, list[str]] = {}


def _correct_period_forks(forks: list[str]) -> list[str]:
    """Fix model misspellings of single period words against ECCO frequencies.

    A word is replaced only when it is rare/unattested, and exactly one
    clearly more frequent ECCO word sits within a small edit distance.
    """
    try:
        from training import period_vocab

        period_vocab.ensure_cached(download=False)
        ecco = period_vocab._get_ecco()
    except Exception:
        return list(forks)
    if not ecco:
        return list(forks)

    def freq(word: str) -> int:
        try:
            return int(ecco.get(word, 0) or 0)
        except (TypeError, ValueError):
            return 0

    out: list[str] = []
    for fork in forks:
        word = (fork or "").strip()
        low = word.lower()
        if not low.isalpha() or len(low) < 5 or freq(low) >= 5:
            out.append(fork)
            continue
        found = [
            (_levenshtein(low, w), w)
            for w, c in ecco.items()
            if isinstance(w, str) and w.isalpha() and abs(len(w) - len(low)) <= 1
            and w[0] == low[0] and w != low and freq(w) >= 20
        ]
        near = sorted((d, w) for d, w in found if d <= 2)
        if len(near) == 1 or (len(near) > 1 and near[0][0] < near[1][0]):
            out.append(near[0][1])
        else:
            out.append(fork)
    return out


def _period_spelling_queries(ask: str, *, limit: int = 3) -> list[str]:
    """ECCO spellings of the Ask that Sense SLM (gte-small) still treats as the same idea.

    The word bank often lacks the period form (it is not a modern neighbor at
    0.52). A short edit distance plus a word-to-word cosine keeps the period
    form and drops lookalikes such as convenience / consequence.
    """
    q = _interest_label(ask).strip().lower()
    if not q or " " in q or len(q) < 6:
        return []
    if q in _period_spelling_cache:
        return list(_period_spelling_cache[q])
    try:
        from training import period_vocab

        period_vocab.ensure_cached(download=False)
        ecco = period_vocab._get_ecco()
    except Exception:
        ecco = {}
    if not ecco:
        _period_spelling_cache[q] = []
        return []
    inflections = {
        f.lower() for f in scriblerus_search._english_inflection_variants(q)
    }

    def same_family(word: str) -> bool:
        if word in inflections:
            return True
        # converging / convergency share the stem; concurrence does not.
        n = 0
        for ca, cb in zip(q, word):
            if ca != cb:
                break
            n += 1
        return n >= max(len(q) - 4, 5)

    rough: list[tuple[int, str]] = []
    for word, count in ecco.items():
        w = (word or "").strip().lower()
        if not w.isalpha() or same_family(w):
            continue
        if abs(len(w) - len(q)) > 1 or not w.startswith(q[:3]):
            continue
        try:
            n = int(count)
        except (TypeError, ValueError):
            continue
        if n < 20:
            continue
        dist = _levenshtein(q, w)
        if dist <= 3:
            rough.append((dist, w))
    rough.sort()
    ranked: list[tuple[float, str]] = []
    embed_miss = False
    for _, w in rough[:40]:
        sim = _text_cosine(q, w)
        if sim is None:
            embed_miss = True
            continue
        if sim >= PERIOD_FORK_WORD_MIN:
            ranked.append((sim, w))
    if embed_miss and not ranked:
        return []
    ranked.sort(reverse=True)
    out = [w for _, w in ranked[:limit]]
    _period_spelling_cache[q] = out
    return out


def _period_vocab_queries(
    query: str,
    *,
    k: int = 12,
    min_sim: float = STERILE_FANOUT_MIN_SIM,
    limit: int = 8,
) -> list[str]:
    """Sense SLM (gte-small) neighbors ∩ ECCO attestation — typed ``period_vocab`` widen bait.

    Does not change Club Postgres retrieve; only which probe we try next.
    """
    q = _interest_label(query)
    if not q:
        return []
    try:
        from training import period_vocab
    except ImportError:
        return []
    # Prefer local cache; never block Ask on a network fetch mid-loop.
    period_vocab.ensure_cached(download=False)
    neighbors = _hf_nearby_words(q, k=k, min_sim=min_sim)
    if not neighbors:
        return []
    ranked = period_vocab.rank_period_candidates(neighbors, limit=max(limit * 2, 8))
    # Prefer sense-near forms (disproportiond) over high-ECCO lookalikes (disposd).
    ranked = sorted(
        ranked,
        key=lambda r: (
            0 if _orthographic_false_friend(q, str(r.get("word") or "")) else 1,
            float(r.get("mini_sim") or 0),
            int(r.get("ecco_n") or 0),
        ),
        reverse=True,
    )
    out: list[str] = []
    used: set[str] = set()
    for row in ranked:
        w = str(row.get("word") or "").strip()
        if not w or w.lower() in used:
            continue
        if not _widen_query_ok(q, w, semantic=True):
            continue
        used.add(w.lower())
        out.append(w)
        if len(out) >= limit:
            break
    return out


# ask (lower) → {"order": [word, ...], "meta": {word: sentence fields}}
_probe_sentence_cache: dict[str, dict[str, Any]] = {}
# path word → archive rows the sentence judge already read
_probe_line_rows: dict[str, list[dict[str, Any]]] = {}


def _path_forms(word: str) -> set[str]:
    """Inflections of a path word. Whole tokens, not substrings."""
    raw = re.sub(r"[^a-z]", "", (word or "").lower())
    forms = {raw} if len(raw) >= 3 else set()
    if not raw:
        return forms
    for form in scriblerus_search._english_inflection_variants(raw):
        f = (form or "").lower()
        if len(f) >= 3:
            forms.add(f)
    return forms


def _same_path_family(token: str, word: str) -> bool:
    """True when ``token`` is the path word, its inflection, or the same stem.

    Stem match is only for a long stem, so a short lookalike is not the family.
    """
    tok = re.sub(r"[^a-z]", "", (token or "").lower())
    if len(tok) < 3:
        return False
    if tok in _path_forms(word):
        return True
    stem_w = _stem_bucket(word)
    stem_t = _stem_bucket(tok)
    return len(stem_w) >= 6 and stem_w == stem_t


def _strip_path_word(text: str, word: str) -> str:
    """The sentence with the path word and its family taken out."""
    kept = [
        tok
        for tok in re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text or "")
        if not _same_path_family(tok, word)
    ]
    return " ".join(kept)


def _sentence_names_path(text: str, word: str) -> bool:
    return any(_same_path_family(tok, word) for tok in re.findall(r"[A-Za-z]+", text or ""))


def _clip_path_sentence(text: str, word: str, *, max_words: int = 40) -> str:
    flat = " ".join((text or "").split())
    chosen = ""
    parts = _split_sentences(flat)
    for i, part in enumerate(parts):
        if _sentence_names_path(part, word):
            chosen = part.strip()
            # An exclamation of a few words ("Awake, my St. John!") carries the
            # next clause with it, so the line is long enough to be judged.
            if len(chosen.split()) < 5:
                chosen = " ".join(parts[i:])
            break
    if not chosen:
        chosen = flat
    return " ".join(chosen.split()[:max_words])


def _split_sentences(flat: str) -> list[str]:
    """Split after . ! ? but not after a short capitalised abbreviation (St. John)."""
    parts: list[str] = []
    start = 0
    for m in re.finditer(r"[.!?]\s+", flat):
        before = flat[start:m.start()].split()
        last = before[-1] if before else ""
        if m.group().startswith(".") and re.fullmatch(r"[A-Z][a-z]{0,2}", last):
            continue
        parts.append(flat[start:m.end()].strip())
        start = m.end()
    if start < len(flat):
        parts.append(flat[start:].strip())
    return parts


def _path_match_prefix(word: str) -> str:
    raw = re.sub(r"[^a-z]", "", (word or "").lower())
    stem = _stem_bucket(raw)
    if len(stem) >= 6:
        return stem
    return raw


def _residue_holds(full: float, residue: float) -> bool:
    """The rest of the sentence still matches the Ask, so the word was not the score."""
    if full < RESIDUE_HOLD_MIN_FULL:
        return False
    return residue >= full * RESIDUE_HOLD_SHARE


def _probe_sentence_rank(
    word_sim: float | None,
    full: float | None,
    residue: float | None,
) -> float | None:
    """Rank key for one path word.

    No sentence → None (caller keeps the word's place).
    Residue holds → the tighter of the word score and the residue. A sentence
    that outranks the word becomes the rank; a sentence that only added scenery
    leaves the word score in place.
    Residue collapses → the residue, even when the word score is higher.
    """
    if full is None or residue is None:
        return None
    word = float(word_sim or 0.0)
    if _residue_holds(float(full), float(residue)):
        return max(word, float(residue))
    return float(residue)


def _archive_sentences_many(
    words: list[str], *, limit: int = PROBE_SENTENCE_ARCHIVE_LINES
) -> dict[str, list[str]]:
    """Archive lines that name each path word, up to ``limit``. One session."""
    wanted = []
    for word in words:
        prefix = _path_match_prefix(word)
        if len(prefix) >= 3:
            wanted.append((word, prefix))
    if not wanted:
        return {}
    try:
        from sqlalchemy import text

        from database import SessionLocal
    except Exception:
        return {}
    found: dict[str, list[str]] = {word: [] for word, _ in wanted}
    found_rows: dict[str, list[dict[str, Any]]] = {word: [] for word, _ in wanted}
    db = SessionLocal()
    try:
        for word, prefix in wanted:
            pat = rf"\y{re.escape(prefix)}\w*"
            for table_name, text_field in scriblerus_search.SOUND_TEXT_TABLES:
                if len(found[word]) >= limit:
                    break
                try:
                    rows = db.execute(
                        text(
                            f"SELECT id, source, CAST({text_field} AS TEXT) AS text "
                            f"FROM {table_name} "
                            f"WHERE {text_field} IS NOT NULL "
                            f"AND CAST({text_field} AS TEXT) ~* :pat "
                            f"LIMIT :lim"
                        ),
                        {"pat": pat, "lim": max(8, int(limit) * 3)},
                    ).fetchall()
                except Exception:
                    try:
                        db.rollback()
                    except Exception:
                        pass
                    continue
                for row in rows:
                    raw_text = str(row[2] or "")
                    line = _clip_path_sentence(raw_text, word)
                    if len(line.split()) < 5 or not _sentence_names_path(line, word):
                        continue
                    if line in found[word]:
                        continue
                    found[word].append(line)
                    try:
                        row_id = int(row[0])
                    except (TypeError, ValueError):
                        row_id = None
                    if row_id is not None:
                        found_rows[word].append(
                            {
                                "table": table_name,
                                "id": row_id,
                                "source": str(row[1] or ""),
                                "text": line,
                                "full_text": raw_text,
                                "channel": "sense",
                                "legible": True,
                                "valid": True,
                            }
                        )
                    if len(found[word]) >= limit:
                        break
    except Exception:
        for word, rows in found_rows.items():
            if rows:
                _probe_line_rows[word.lower()] = rows
        return {word: lines for word, lines in found.items() if lines}
    finally:
        db.close()
    for word, rows in found_rows.items():
        if rows:
            _probe_line_rows[word.lower()] = rows
    return {word: lines for word, lines in found.items() if lines}


# sentence text → lines kept by their cosine to that conceptual sentence.
_concept_retrieval_cache: dict[str, list[dict[str, Any]]] = {}


def _search_concept_sentence(
    state: ResearchState,
    sentence: str,
    *,
    min_similarity: float,
) -> list[dict[str, Any]]:
    """Archive lines near the conceptual sentence, not near the bare Ask word."""
    from database import SessionLocal

    db = SessionLocal()
    try:
        return scriblerus_search.search_literature(
            db,
            query=sentence,
            sources=state.get("sources") or None,
            works=state.get("works") or None,
            limit=24,
            relation="similar",
            min_similarity=min_similarity,
            name_lock=False,
            lexical_strict=False,
            inject_lexical=False,
        )
    finally:
        db.close()


def _keep_concept_sentence_hits(
    state: ResearchState,
    *,
    search=None,
) -> int:
    """Keep lines by their cosine to the held conceptual sentence.

    The sentence judge used to rank the next word. It did not retrieve.
    A line the Ask cosine never fetched stayed out, whatever the sentence said.
    """
    if (state.get("relation") or "similar").lower() != "similar":
        return 0
    ask = str(state.get("research_interest") or state.get("focus") or "").strip()
    if not ask:
        return 0
    # Motif exact already on Matches: skip neighbor-word judge + concept
    # retrieve. That path was the reassess multi-minute drag (probe-sentence
    # over disputation/dispelling, then 27 concept holds → bear_down).
    if any(
        h.get("approved") and (h.get("exact_match") or _exact_claim_hit(ask, h))
        for h in (state.get("approved_hits") or [])
    ):
        return 0
    # Do not invent a conceptual sentence via neighbor-judge here. That was
    # the end-game grind (same Not Followed lines spinning while judge+retrieve
    # ran for minutes). Judged neighbors belong in next-query pick only; this
    # path keeps lines only when a sentence is already held.
    held = _best_held_sentence(ask)
    print("HEY BEST HELD SENTENCE: ", held)
    if not held:
        print(BRIGHT_RED, "RETURNING 0 FROM NOT HELD!", RESET)
        return 0
    sentence = " ".join(held[0].split())
    if len(sentence.split()) < 5:
        print(BRIGHT_RED, "RETURNING 0 FROM sentence.split()!", RESET)
        return 0
    # The summary can sit under the claim bar and still be the right question.
    # Lines that carry it are kept when they are at least that close to it.
    keep_floor = _summary_keep_floor(float(held[1]))
    claim = _claim_stems(ask, sentence)
    key = sentence.lower()
    cached = _concept_retrieval_cache.get(key)
    if cached is None:
        try:
            if search is not None:
                rows = list(search(sentence) or [])
            else:
                rows = list(
                    _search_concept_sentence(
                        state, sentence, min_similarity=keep_floor
                    )
                    or []
                )
                rows.extend(_lines_naming_stems(claim))
        except Exception as exc:
            _search_trace("concept-sentence", error=type(exc).__name__)
            return 0
        if search is None:
            missing = [row for row in rows if row.get("similarity") is None]
            if missing:
                sims = _cosines_against(
                    sentence, [str(row.get("text") or "") for row in missing]
                )
                for row, sim in zip(missing, sims):
                    if sim is not None:
                        row["similarity"] = float(sim)
        kept: list[dict[str, Any]] = []
        seen_text: set[str] = set()
        for row in rows or []:
            tagged = dict(row)
            sent = float(tagged.get("similarity") or 0)
            if sent < keep_floor:
                continue
            tagged["text"] = str(tagged.get("text") or tagged.get("full_text") or "")
            tagged["full_text"] = str(tagged.get("full_text") or tagged["text"])
            body_key = " ".join(tagged["text"].split()).lower()
            if not body_key or body_key in seen_text:
                continue
            if _is_cut_sentence(tagged):
                continue
            if not _carries_summary(tagged, sentence, claim):
                continue
            seen_text.add(body_key)
            body = str(tagged.get("match_text") or "") or tagged["full_text"] or tagged["text"]
            if not scriblerus_search.is_searchable_sense_text(
                body,
                table=str(tagged.get("table") or "") or None,
                category=str(tagged.get("category") or "") or None,
            ):
                continue
            tagged["sentence_similarity"] = round(sent, 4)
            tagged["concept_similarity"] = round(sent, 4)
            tagged["concept_hold"] = True
            tagged["concept_sentence"] = sentence
            tagged["channel"] = tagged.get("channel") or "sense"
            tagged["legible"] = True
            tagged["valid"] = True
            kept.append(tagged)
        if search is None and kept:
            _anchor_hits_to_ask(kept, ask, probe_query=sentence)
            for tagged in kept:
                sent = tagged.get("probe_similarity")
                if sent is not None:
                    tagged["concept_similarity"] = round(float(sent), 4)
                    tagged["sentence_similarity"] = tagged["concept_similarity"]
                tagged["concept_hold"] = True
        if kept:
            _concept_retrieval_cache[key] = kept
        cached = kept
    hits = [dict(h) for h in cached]
    if not hits:
        return 0
    before = {
        _hit_key(h)
        for h in (state.get("approved_hits") or [])
        if h.get("approved")
    }
    _approve_hits(state, hits)
    _drop_held_from_unfollowed(state)
    moved = sum(
        1
        for h in (state.get("approved_hits") or [])
        if h.get("approved") and _hit_key(h) not in before
    )
    if moved:
        best = max(float(h.get("concept_similarity") or 0) for h in hits)
        _note(
            state,
            "validator",
            (
                f"Kept {moved} line(s) by the conceptual sentence "
                f"(sentence cosine up to {best:.2f}; claim ≥ {claim_sim():.2f})."
            ),
        )
    return moved


def _contrary_sentence_words(record: dict[str, Any]) -> list[str]:
    """Pole words and cues whose archive lines can be a contrary sentence.

    A cue is not a search. It can only supply a sentence, and only when that
    sentence still matches the pole with the cue taken out. The pole word
    itself is the opposition, including a short one such as "true".
    """
    words: list[str] = []
    seen: set[str] = set()

    def add(raw: str, *, pole: bool) -> None:
        for word in _content_words(raw):
            key = word.lower()
            if key in seen:
                continue
            if pole:
                if len(word) < 4:
                    continue
            elif len(word) < 5 and len(_stem_bucket(word)) < 5:
                continue
            seen.add(key)
            words.append(word)

    add(str(record.get("concept") or ""), pole=True)
    for cue in record.get("cues") or []:
        add(str(cue), pole=False)
    return words


def _best_contrary_sentence(
    pole: str,
    record: dict[str, Any],
    *,
    sentences_for=None,
    score_against=None,
) -> tuple[str, float] | None:
    """Archive sentence that names this pole.

    Removing the pole word is not the test. "Deserved" is the opposite of
    false praise, and the sentence stops being that opposite once the word
    is gone. A cue sentence still has to match the pole with the cue removed,
    so a tangent cue cannot supply the sentence.
    """
    sentences_for = sentences_for or _archive_sentences_many
    score_against = score_against or _cosines_against
    sources = _contrary_sentence_words(record)
    if not pole or not sources:
        return None
    pole_words = {
        w.lower() for w in _content_words(pole) if len(w) >= 4
    }
    by_word = sentences_for(sources) or {}
    best: tuple[float, str] | None = None
    for word in sources:
        named_pole = word.lower() in pole_words
        for sentence in by_word.get(word) or by_word.get(word.lower()) or []:
            sentence = " ".join(str(sentence).split())
            residue = _strip_path_word(sentence, word)
            if len(sentence.split()) < 5:
                continue
            if not named_pole and len(residue.split()) < 3:
                continue
            try:
                scores = score_against(pole, [sentence, residue or sentence]) or []
            except Exception:
                continue
            if not scores or scores[0] is None:
                continue
            full = float(scores[0])
            if full < RESIDUE_HOLD_MIN_FULL:
                continue
            if not named_pole:
                if len(scores) < 2 or scores[1] is None:
                    continue
                if not _residue_holds(full, float(scores[1])):
                    continue
            if best is None or full > best[0]:
                best = (full, sentence)
    if best is None:
        return None
    return best[1], best[0]


def _contrary_sentence_hold(hit: dict[str, Any]) -> bool:
    # print(BRIGHT_YELLOW, "IN CONTRARY SENTENCE HOLD HERE >>> hit: ", hit, RESET)
    """The opposing sentence kept this line. It need not spell the pole."""
    if not hit.get("concept_hold"):
        print(BRIGHT_RED, "FAILED CONCEPT HOLD! ", RESET) 
        print(BRIGHT_CYAN, hit.get("match_text",""), RESET)
        return False
    if hit.get("contrary_via") != "antithesis_probe":
        print(BRIGHT_RED, "FAILED ANTITHESIS HOLD! ", RESET)
        return False
    if not str(hit.get("concept_sentence") or "").strip():
        print(BRIGHT_RED, "FAILED CONCEPT SENTENCE! ", RESET)
        return False
    concept_similarity = float(hit.get("concept_similarity") or 0)

    if float(hit.get("concept_similarity") or 0) >= 0.30:
        print(BRIGHT_GREEN, "passed TESTS! returning TRUE from contrary hold to contrary claimworthy!", RESET)
    else:
        print(BRIGHT_RED, "failed concept similarity bar! returning FALSE from contrary hold to contrary claimworthy! >> ", hit.get("match_text", ""), RESET)
    # print(
    #     YELLOW,
    #     "(concept similarity) score: ",
    #     concept_similarity,
    #     "(similarity) score: ",
    #     hit.get("similarity",""),
    #     "match text: ",
    #     hit.get("match_text",""),
    #     RESET,
    # )
    # Bottom of the summary keep floor. A weaker cosine is not this hold.
    # return float(hit.get("concept_similarity") or 0) >= 0.30
    return float(hit.get("concept_similarity") or 0) >= 0.30


def _keep_contrary_sentence_hits(
    state: ResearchState,
    *,
    search=None,
    sentences_for=None,
    score_against=None,
) -> int:
    """Keep lines by their cosine to a pole's conceptual sentence.

    Contrary retrieve keeps a line only when the line writes the pole, and
    then only when a second evidence word agrees. Deserved acclaim is the
    opposite of false praise and was measured, then dropped. The archive
    sentence that names the pole is the query. A cue sentence counts only
    when it still matches the pole. Lines have to carry that sentence.
    """
    print(BRIGHT_YELLOW, "RELATION: ", (state.get("relation") or "similar").lower(), RESET)
    relation = (state.get("relation") or "similar").lower()
    if relation not in {"opposite", "contrary"}:
        return 0
    ask = str(state.get("research_interest") or state.get("focus") or "").strip()
    records = [
        r
        for r in (state.get("_contrary_concepts") or [])
        if str(r.get("concept") or "").strip()
    ]
    if not ask or not records:
        return 0
    score_against = score_against or _cosines_against
    from text_clean import is_editor_prose_in_verse

    kept: list[dict[str, Any]] = []
    seen_text: set[str] = set()
    for record in records:
        pole = " ".join(str(record.get("concept") or "").split())
        print(BRIGHT_MAGENTA, "pole!!!: ", pole, RESET)
        held = _best_contrary_sentence(
            pole,
            record,
            sentences_for=sentences_for,
            score_against=score_against,
        )
        print(BRIGHT_BLUE, "ACK!!! pole:  ", pole, RESET) 
        print(BRIGHT_CYAN, "ACK!!! record: ", record, RESET) 
        print(BRIGHT_YELLOW, "ACK!!! held: ", held, RESET)
        if not held:
            print(BRIGHT_MAGENTA, "NO QUERY SENTENCE for pole:", pole, RESET)   # new
            continue
        sentence, full = held
        keep_floor = _summary_keep_floor(full)
        claim = _claim_stems(pole, sentence, score_against=score_against)
        cache_key = f"contrary\n{pole.lower()}\n{sentence.lower()}"
        cached = _concept_retrieval_cache.get(cache_key)
        if cached is None:
            try:
                if search is not None:
                    rows = list(search(sentence) or [])
                else:
                    rows = list(
                        _search_concept_sentence(
                            state, sentence, min_similarity=keep_floor
                        )
                        or []
                    )
                    rows.extend(_lines_naming_stems(claim))
            except Exception as exc:
                _search_trace("contrary-sentence", error=type(exc).__name__)
                continue
            if search is None:
                missing = [row for row in rows if row.get("similarity") is None]
                if missing:
                    sims = score_against(
                        sentence, [str(row.get("text") or "") for row in missing]
                    )
                    for row, sim in zip(missing, sims or []):
                        if sim is not None:
                            row["similarity"] = float(sim)
            batch: list[dict[str, Any]] = []
            for row in rows or []:
                tagged = dict(row)
                sent = float(tagged.get("similarity") or 0)
                if sent < keep_floor:
                    continue
                tagged["text"] = str(tagged.get("text") or tagged.get("full_text") or "")
                tagged["full_text"] = str(tagged.get("full_text") or tagged["text"])
                body = tagged["full_text"] or tagged["text"]
                note_row = (
                    str(tagged.get("table") or "") == "poem_annotation_nodes"
                    or scriblerus_search.looks_like_footnote_hit(
                        str(tagged.get("category") or "")
                    )
                )
                if not note_row and is_editor_prose_in_verse(body):
                    continue
                if _is_cut_sentence(tagged):
                    continue
                if not _carries_summary(tagged, sentence, claim):
                    continue
                if not scriblerus_search.is_searchable_sense_text(
                    body,
                    table=str(tagged.get("table") or "") or None,
                    category=str(tagged.get("category") or "") or None,
                ):
                    continue
                tagged["sentence_similarity"] = round(sent, 4)
                tagged["concept_similarity"] = round(sent, 4)
                tagged["concept_hold"] = True
                tagged["concept_sentence"] = sentence
                tagged["channel"] = tagged.get("channel") or "sense"
                tagged["legible"] = True
                tagged["valid"] = True
                batch.append(tagged)
            if search is None and batch:
                _anchor_hits_to_ask(batch, ask, probe_query=sentence)
                for tagged in batch:
                    sent = tagged.get("probe_similarity")
                    if sent is not None:
                        tagged["concept_similarity"] = round(float(sent), 4)
                        tagged["sentence_similarity"] = tagged["concept_similarity"]
                    tagged["concept_hold"] = True
                    tagged["concept_sentence"] = sentence
            for tagged in batch:
                # print("@@ 1 tagged probe query: ", tagged.get("probe_query", "_"), "probe similarity: ", tagged.get("probe_similarity"), "text: ", tagged.get("text"), "similarity: ", tagged.get("similarity"), "sentence similarity: ", tagged.get("sentence_similarity"))
                _tag_contrary_concept(
                    tagged,
                    pole,
                    record=record,
                    probe_sim=float(tagged.get("concept_similarity") or 0),
                    ask=ask,
                )
            if batch:
                _concept_retrieval_cache[cache_key] = batch
            cached = batch
        for tagged in cached or []:
            body_key = " ".join(
                str(tagged.get("full_text") or tagged.get("text") or "").split()
            ).lower()
            if not body_key or body_key in seen_text:
                continue
            seen_text.add(body_key)
            kept.append(dict(tagged))
        # Lines already on the desk. The pole-word scan dropped them for
        # not spelling the pole. The sentence can still keep them.
        considered = [
            h
            for h in list(state.get("approved_hits") or [])
            + list(state.get("_unfollowed") or [])
            if h.get("approved") or h.get("followed") is False
        ]
        if not considered:
            continue
        clips = [_line_sentence(h) or _first_line(h) for h in considered]
        try:
            near_scores = score_against(sentence, clips) or []
        except Exception:
            near_scores = []
        if len(near_scores) != len(considered):
            continue
        for hit, near in zip(considered, near_scores):
            if near is None or float(near) < keep_floor:
                continue
            if hit.get("legible") is False or hit.get("valid") is False:
                continue
            if _is_cut_sentence(hit):
                continue
            body = str(hit.get("full_text") or hit.get("text") or "")
            if is_editor_prose_in_verse(body):
                continue
            if not _carries_summary(hit, sentence, claim):
                continue
            body_key = " ".join(body.split()).lower()
            if not body_key or body_key in seen_text:
                continue
            seen_text.add(body_key)
            tagged = dict(hit)
            tagged["concept_similarity"] = round(float(near), 4)
            tagged["sentence_similarity"] = tagged["concept_similarity"]
            tagged["concept_hold"] = True
            tagged["concept_sentence"] = sentence
            tagged["legible"] = True
            tagged["valid"] = True
            # print("@@ 2 tagged ", tagged)
            _tag_contrary_concept(
                tagged,
                pole,
                record=record,
                probe_sim=float(near),
                ask=ask,
            )
            kept.append(tagged)
    if not kept:
        return 0
    before = {
        _hit_key(h)
        for h in (state.get("approved_hits") or [])
        if h.get("approved")
    }
    _approve_hits(state, kept)
    _drop_held_from_unfollowed(state)
    moved = sum(
        1
        for h in (state.get("approved_hits") or [])
        if h.get("approved") and _hit_key(h) not in before
    )
    if moved:
        best = max(float(h.get("concept_similarity") or 0) for h in kept)
        _note(
            state,
            "validator",
            (
                f"Kept {moved} contrary line(s) by the opposing sentence "
                f"(sentence cosine up to {best:.2f})."
            ),
        )
    return moved


def _concept_archive_hits(ask: str, probe: str) -> list[dict[str, Any]]:
    """Lines the sentence judge already read, scored as that sentence."""
    if _concept_score_for(ask, probe) is None:
        return []
    rows = [dict(row) for row in (_probe_line_rows.get((probe or "").strip().lower()) or [])]
    if not rows:
        return []
    missing = [row for row in rows if row.get("similarity") is None]
    if missing:
        sims = _cosines_against(ask, [str(row.get("text") or "") for row in missing])
        for row, sim in zip(missing, sims):
            if sim is not None:
                row["similarity"] = float(sim)
    out: list[dict[str, Any]] = []
    for row in rows:
        if _stamp_concept_hold(row, ask, probe):
            out.append(row)
    return out


def _cosines_against(ask: str, texts: list[str]) -> list[float | None]:
    if not texts:
        return []
    try:
        import ml

        vecs = ml.embed([ask, *texts]).detach().cpu()
        sims = ml.cosine_similarity(vecs[0].unsqueeze(0), vecs[1:])
        return [float(x) for x in sims.tolist()]
    except Exception:
        return [None] * len(texts)


_CUE_DRIFT_MIN = 0.30
_CUE_DRIFT_RATIO = 0.5


_similar_cue_cache: dict[str, list[str]] = {}


def _filter_period_forks_by_archive(
    ask: str,
    forks: list[str],
    *,
    sentences_for=None,
    score_texts=None,
) -> tuple[list[str], list[str]]:
    """Split verified forks into archive-supported vs Club-sense mismatches."""
    kept: list[str] = []
    dropped: list[str] = []
    for fork in forks:
        if _period_fork_archive_supports_ask(
            ask,
            fork,
            sentences_for=sentences_for,
            score_texts=score_texts,
        ):
            kept.append(fork)
            continue
        dropped.append(fork)
        print(BRIGHT_RED, "period fork DROP archive-sense ", fork, RESET)
        _search_trace(
            "similar.period.fork_drop",
            ask=ask,
            term=fork,
            why="archive_sense",
        )
    return kept, dropped


def _similar_period_forks_verified(
    ask: str, state: "ResearchState | None" = None
) -> list[str]:
    """Invent + verify + archive-sense period synonyms once per Ask.

    When archive sense leaves fewer than ``PERIOD_FORK_MIN_KEEP`` cues, invent
    once more with tried/rejected words banned and merge survivors. One fork
    alone (wit → wits/critics) is too narrow a Motif window.
    """
    key = _interest_label(ask).strip().lower()
    if not key:
        return []
    if key in _similar_cue_cache:
        if state is not None:
            _latency_mark(
                state,
                "period_fork.invent",
                why="cache",
                n=len(_similar_cue_cache[key]),
            )
        return list(_similar_cue_cache[key])
    if state is not None:
        _latency_mark(state, "period_fork.invent", why="ollama")
    forks: list[str] = []
    cues: list[str] = []
    try:
        forks = _llm_period_forks(
            ask, state=state, prompt=_SIMILAR_PERIOD_FORK_PROMPT
        )
        print(BRIGHT_GREEN, "forks 111: ", forks, RESET)
        cues = _verified_similar_period_forks(ask, forks) if forks else []
        print(BRIGHT_GREEN, "forks 111 verified: ", cues, RESET)
        cues, dropped = _filter_period_forks_by_archive(ask, cues)
        # Top up when archive left a thin pool (0 or 1). Ban first-round tries
        # so refill adds different cues; merge with any survivor.
        if forks and len(cues) < PERIOD_FORK_MIN_KEEP:
            avoid = list(
                dict.fromkeys([*forks, *dropped, *cues])
            )
            if state is not None:
                _latency_mark(
                    state,
                    "period_fork.refill",
                    avoid=avoid,
                    kept=len(cues),
                )
            refill = _llm_period_forks(
                ask,
                state=state,
                prompt=_SIMILAR_PERIOD_FORK_PROMPT,
                avoid=avoid,
            )
            print(BRIGHT_GREEN, "forks 111 refill: ", refill, RESET)
            refill = _verified_similar_period_forks(ask, refill) if refill else []
            refill, _dropped2 = _filter_period_forks_by_archive(ask, refill)
            seen = {c.lower() for c in cues}
            for fork in refill:
                if fork.lower() in seen:
                    continue
                seen.add(fork.lower())
                cues.append(fork)
            print(BRIGHT_GREEN, "forks 111 after refill: ", cues, RESET)
    except Exception:
        # Do not cache failures — a down Ollama must not pinwheel forever
        # with a permanent empty fork list for this Ask.
        if state is not None:
            _latency_mark(state, "period_fork.invent.done", n=0, error=1)
        return []
    # Cache non-empty only. Empty invent/verify must not pin a sterile Ask
    # (unify) to permanent Motif-less 0 Matches for the process lifetime.
    if cues:
        _similar_cue_cache[key] = list(cues)
    if state is not None:
        _latency_mark(
            state,
            "period_fork.invent.done",
            n=len(cues),
            suggested=len(forks),
        )
    return list(cues)


def _similar_cues_for(ask: str) -> list[str]:
    """Verified period words for the Ask; empty when none survive or Ollama is down."""
    return _similar_period_forks_verified(ask)


def _rank_probes_by_sentence(
    ask: str,
    probes: list[tuple[str, float]],
    *,
    sentences_for=None,
    score_texts=None,
    cues: list[str] | None = None,
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Order path words by the sentence test.

    ``cues`` are verified period words for the Ask. A probe whose sentence sits far
    from every cue (melancholy for ambivalence) is affect drift: it is ordered after
    the cue-backed probes and loses its hold. The best-backed probe always stays.

    A probe with no archive sentence stays in word-cosine order, behind every
    probe the sentence could judge. Period spellings never come through here.
    """
    sentences_for = sentences_for or _archive_sentences_many
    score_texts = score_texts or _cosines_against
    by_word = sentences_for([w for w, _ in probes]) or {}

    unique_sentences = set()
    bundle: list[str] = []
    slots: list[tuple[str, str, str]] = []

    for word, _sim in probes:
        # Normalize keys to check both casing structures safely
        word_sentences = by_word.get(word) or by_word.get(word.lower()) or []

        for sentence in word_sentences:
            if sentence not in unique_sentences:
                print(TEAL, "sentence / line:  ", sentence, RESET)
                print(ORANGE, "similarity score: ", _sim, RESET)
                unique_sentences.add(sentence)
            residue = _strip_path_word(sentence, word)
            slots.append((word, "full", sentence))
            bundle.append(sentence)

            if len(residue.split()) < 3:
                # The sentence was the path word. Nothing is left to score.
                slots.append((word, "blank", ""))
            else:
                slots.append((word, "residue", ""))
                bundle.append(residue)

    # 2. PERFORMANCE ACCELERATION: Cache unique text embeddings to prevent embedding duplication
    unique_bundle = list(dict.fromkeys(bundle)) # Preserves original ordering
    
    # Batch calculate embeddings safely across unique strings only
    unique_scores = score_texts(ask, unique_bundle) if unique_bundle else []
    
    if len(unique_scores) != len(unique_bundle):
        scores = [None] * len(bundle)
    else:
        # Re-map the unique scores back to your flat bundle array structure
        score_map = dict(zip(unique_bundle, unique_scores))
        scores = [score_map.get(text) for text in bundle]

    per: dict[str, list[tuple[float, float, str]]] = {}
    pending_word = ""
    pending_full: float | None = None
    pending_sentence = ""
    score_i = 0
    for word, kind, sentence in slots:
        if kind == "full":
            score = scores[score_i] if score_i < len(scores) else None
            score_i += 1
            pending_word = word
            pending_full = None if score is None else float(score)
            pending_sentence = sentence
            continue
        if kind == "residue":
            score = scores[score_i] if score_i < len(scores) else None
            score_i += 1
            residue_score = None if score is None else float(score)
        else:
            residue_score = 0.0
        if pending_word != word or pending_full is None or residue_score is None:
            pending_word = ""
            pending_full = None
            pending_sentence = ""
            continue
        per.setdefault(word, []).append((pending_full, residue_score, pending_sentence))
        pending_word = ""
        pending_full = None
        pending_sentence = ""
    ranked: list[tuple[float, float, str]] = []
    unjudged: list[str] = []
    meta: dict[str, dict[str, Any]] = {}
    for word, word_sim in probes:
        pairs = per.get(word) or []
        if not pairs:
            unjudged.append(word)
            continue
        full, residue, sentence = max(pairs, key=lambda pair: pair[1])
        rank = _probe_sentence_rank(word_sim, full, residue)
        if rank is None:
            unjudged.append(word)
            continue
        held = _residue_holds(full, residue)
        # Motif Ask: archive line names the Ask family (disproportioned for
        # disproportion). Residue collapse means the Motif carried the score —
        # that is the hit. Keep the hold so concept retrieval can seat it.
        motif_named = bool(ask) and (
            _sentence_names_path(sentence, ask)
            or float(
                scriblerus_search.content_stem_match_score(ask, sentence) or 0
            )
            >= 0.92
        )
        if not held and motif_named and float(full) >= RESIDUE_HOLD_MIN_FULL:
            held = True
            rank = max(float(rank), float(word_sim), float(full))
        meta[word.lower()] = {
            "sentence_rank": round(float(rank), 4),
            "sentence_hold": held,
            "word_sim": round(float(word_sim), 4),
            "sentence_full": round(float(full), 4),
            "sentence_residue": round(float(residue), 4),
            "sentence_text": sentence,
            "motif_named": motif_named,
        }
        ranked.append((float(rank), float(word_sim), word))
    if not ranked:
        return [w for w, _ in probes], {}
    if cues:
        cue_sim: dict[str, float] = {}
        for _r, _w, word in ranked:
            sent = meta[word.lower()]["sentence_text"]
            vals = [score_texts(c, [sent]) for c in cues]
            cue_sim[word] = max((float(v[0]) for v in vals if v and v[0] is not None), default=0.0)
        top = max(cue_sim.values(), default=0.0)
        for word, sim in cue_sim.items():
            m = meta[word.lower()]
            m["cue_sim"] = round(sim, 4)
            # Period-cue drift demotes affect cousins — not Motif-named lines.
            if (
                top >= _CUE_DRIFT_MIN
                and sim < _CUE_DRIFT_RATIO * top
                and not m.get("motif_named")
            ):
                m["cue_drift"] = True
                m["sentence_hold"] = False
                print(BRIGHT_RED, "[PROBE DRIFT]", word, "cue", round(sim, 2), "best", round(top, 2), RESET)
        ranked = [
            (r + (-10.0 if meta[w.lower()].get("cue_drift") else 0.0), ws, w)
            for r, ws, w in ranked
        ]
    ranked.sort(key=lambda row: (row[0], row[1]), reverse=True)
    return [w for _rank, _sim, w in ranked] + unjudged, meta


def _sentence_meta_for(ask: str, word: str) -> dict[str, Any]:
    key = _interest_label(ask).strip().lower()
    bucket = (_probe_sentence_cache.get(key) or {}).get("meta") or {}
    dataObj = dict(bucket.get((word or "").strip().lower()) or {})
    # if dataObj != {} and dataObj.get("sentence_rank") > 0.0:
    #     print(BRIGHT_MAGENTA,  "word from bucket : ", RESET)
    #     print(BRIGHT_CYAN, dict(bucket.get((word or "").strip().lower()) or {}), RESET)
    return dict(bucket.get((word or "").strip().lower()) or {})


def _ask_is_name_like(ask: str) -> bool:
    """True when the Ask itself is a name Motif (proper probes then stay allowed).

    Sole Title-case English Motifs are quality Asks, not names — otherwise
    ``Accountability`` would allow ALLCAPS person dumps as widen probes.
    """
    try:
        spans = scriblerus_search.name_spans_from_query(ask or "")
    except Exception:
        return False
    if not spans:
        return False
    chunks = scriblerus_search._query_chunks_original(ask or "")
    if len(chunks) == 1 and "-" not in chunks[0]:
        return False
    return True


def _probe_looks_like_proper_name(word: str) -> bool:
    """Place/person-shaped probe — franchise-agnostic suffix / ALLCAPS heuristic."""
    raw = (word or "").strip()
    # ALLCAPS tokens (MATTHEW) are never Motif widen paths for a quality Ask.
    letters = re.sub(r"[^A-Za-z]", "", raw)
    if len(letters) >= 3 and letters.isupper():
        return True
    w = letters.lower()
    if len(w) < 6:
        return False
    return any(w.endswith(tail) and len(w) > len(tail) + 1 for tail in _PROPER_PROBE_TAILS)


def _sterile_cousin_ok(ask: str, candidate: str) -> bool:
    """Drop pop-culture proper-name cousins unless the Ask is itself a name."""
    cand = " ".join((candidate or "").split())
    if not cand:
        return False
    if _ask_is_name_like(ask):
        return True
    # Multi-word cousins are phrase Motifs, not Winchester-class singles —
    # except an ALLCAPS dump, which is never a Motif phrase.
    letters = re.sub(r"[^A-Za-z]", "", cand)
    if len(letters) >= 3 and letters.isupper():
        return False
    if len(cand.split()) > 1:
        return True
    if not _probe_looks_like_proper_name(cand):
        return True
    return False


def _prefer_sentence_held_cousins(ask: str, words: list[str]) -> list[str]:
    """When sentence meta exists, drop probes that already failed the hold.

    Unknown (no meta yet) stay — do not require a cold archive judge here.
    If any probe holds, prefer held + unknown over known rejects.
    """
    held: list[str] = []
    unknown: list[str] = []
    for word in words:
        meta = _sentence_meta_for(ask, word)
        if not meta:
            unknown.append(word)
            continue
        if meta.get("sentence_hold"):
            held.append(word)
    if held:
        return held + [w for w in unknown if w not in held]
    return unknown if any(_sentence_meta_for(ask, w) for w in words) else list(words)


def _verify_semantic_cousin_sense(ask: str, words: list[str]) -> list[str]:
    """Optional Ollama same_sense gate for leftover semantic cousins.

    Off by default — spelling/morphology/poison gates already drop
    unify↔signify / unify↔untie / glamorous↔clamorous; a cold Ollama call
    was stalling sterile widen for tens of seconds. Opt in with
    ``SCRIBLER_COUSIN_OLLAMA=1``. Fail-open on miss/down.
    """
    if os.environ.get("SCRIBLER_COUSIN_OLLAMA", "").strip().lower() not in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return list(words)
    ask0 = _interest_label(ask).strip()
    pending = [w for w in words if w and w.strip()]
    if not ask0 or len(pending) < 1:
        return list(words)
    # Skip words that already cleared sentence_hold — meaning is attested.
    need = [
        w
        for w in pending
        if not (_sentence_meta_for(ask0, w) or {}).get("sentence_hold")
    ]
    if not need:
        return list(words)
    if _ollama_preflight() != "ok":
        return list(words)
    try:
        raw = _chat(
            _SEMANTIC_COUSIN_VERIFY_PROMPT,
            json.dumps({"ask": ask0, "candidates": need[:6]}),
            json_mode=True,
            json_schema=_SEMANTIC_COUSIN_VERIFY_SCHEMA,
            timeout=_OLLAMA_COUSIN_VERIFY_TIMEOUT,
            temperature=0.0,
            num_predict=_OLLAMA_COUSIN_VERIFY_NUM_PREDICT,
            num_ctx=_OLLAMA_DEFAULT_NUM_CTX,
        )
        data = _parse_json(raw)
        verdicts = data.get("verdicts") if isinstance(data, dict) else None
        if not isinstance(verdicts, list) or not verdicts:
            return list(words)
        by_word: dict[str, bool] = {}
        for v in verdicts:
            if not isinstance(v, dict):
                continue
            w = str(v.get("word") or "").strip().lower()
            if w and isinstance(v.get("same_sense"), bool):
                by_word[w] = bool(v["same_sense"])
        if not by_word:
            return list(words)
        out: list[str] = []
        for w in words:
            low = w.lower()
            if low in by_word and not by_word[low]:
                continue
            out.append(w)
        return out
    except Exception:
        return list(words)


def _sterile_fanout_cap(state: ResearchState | None = None) -> int:
    """Base sterile budget; expand only when nothing hard has claimed yet."""
    if state is None:
        return STERILE_FANOUT_MAX
    ask = str(state.get("research_interest") or "")
    approved = [h for h in (state.get("approved_hits") or []) if h.get("approved")]
    hard = any(
        bool(h.get("exact_match"))
        or bool(h.get("concept_hold"))
        or (
            float(h.get("similarity") or 0) >= claim_sim()
            and not _is_bare_cosine_hit(ask, h)
        )
        for h in approved
    )
    if hard:
        return STERILE_FANOUT_MAX
    return STERILE_FANOUT_MAX_EMPTY


def _filter_sterile_cousins(
    ask: str, words: list[str], *, state: ResearchState | None = None
) -> list[str]:
    """Sterile semantic_cousin cleanup before widen.

    Drops proper-name drift, suffix/morphology cousins (unify↔signify),
    letter-shape probe traps (glamorous↔clamorous), and uni-/un- prefix
    collisions (unify↔unlearned). Prefers sentence-held probes when meta
    is warm; optional Ollama same_sense at next_query pick (fail-open).
    """
    kept: list[str] = []
    skipped_proper: list[str] = []
    skipped_morph: list[str] = []
    skipped_shape: list[str] = []
    skipped_uni_un: list[str] = []
    for word in words:
        if not _sterile_cousin_ok(ask, word):
            skipped_proper.append(word)
            continue
        if _suffix_morphology_cousin(ask, word):
            skipped_morph.append(word)
            continue
        if _letter_shape_probe_trap(ask, word):
            skipped_shape.append(word)
            continue
        if _un_prefix_spelling_poison(ask, word):
            skipped_uni_un.append(word)
            continue
        kept.append(word)
    # Sentence-hold prefer only — Ollama same_sense runs at next_query pick
    # time (not on every seed filter) so a cold model cannot stall loop 0.
    kept = _prefer_sentence_held_cousins(ask, kept)
    if state is not None:
        if skipped_proper:
            _record_decision(
                state,
                decision="sterile_skip_proper",
                why=(
                    "Skipped proper-name-shaped sterile probe(s) "
                    f"({', '.join(skipped_proper[:4])}) — Ask is a quality Motif, not a name."
                ),
            )
            _note(
                state,
                "widen",
                (
                    "Sterile fan-out skipped proper-name drift: "
                    + ", ".join(repr(w) for w in skipped_proper[:4])
                    + ("…" if len(skipped_proper) > 4 else "")
                ),
            )
        if skipped_morph:
            _note(
                state,
                "widen",
                (
                    "Skipped suffix/morphology cousins (shared -ify/-ize, different stem): "
                    + ", ".join(repr(w) for w in skipped_morph[:4])
                ),
            )
        if skipped_shape:
            _note(
                state,
                "widen",
                (
                    "Skipped letter-shape probe traps (lookalike, different stem): "
                    + ", ".join(repr(w) for w in skipped_shape[:4])
                ),
            )
        if skipped_uni_un:
            _note(
                state,
                "widen",
                (
                    "Skipped un- spelling poison (shared un- letters; "
                    "only one side peels to a free word): "
                    + ", ".join(repr(w) for w in skipped_uni_un[:4])
                ),
            )
    return kept


def _judged_relation(word: str) -> str:
    try:
        from training import period_vocab

        if period_vocab.attested(word):
            return "period_vocab"
    except Exception:
        pass
    return "semantic_cousin"


def _stamp_judged_relations(state: ResearchState, words: list[str]) -> None:
    attested: list[str] = []
    cousins: list[str] = []
    for word in words:
        if _judged_relation(word) == "period_vocab":
            attested.append(word)
        else:
            cousins.append(word)
    if attested:
        _note_widen_meta(state, attested, "period_vocab")
    if cousins:
        _note_widen_meta(state, cousins, "semantic_cousin")


def _is_bare_cosine_hit(ask: str, hit: dict[str, Any]) -> bool:
    """Ask cosine only. The line does not name the Ask, and no sentence held it."""
    if hit.get("exact_match") or hit.get("concept_hold") or _vocab_lane_hold(hit):
        return False
    if float(hit.get("concept_similarity") or 0) > float(hit.get("similarity") or 0) + 0.01:
        return False
    ask0 = (ask or "").strip()
    if ask0 and (_exact_claim_hit(ask0, hit) or _exact_sense_hit(ask0, hit)):
        return False
    return True


def _neighbor_judge_due(state: ResearchState) -> bool:
    """Sterile Similar fan-out.

    A bare cosine neighbor can clear a low floor and still be the wrong line.
    That hit does not cancel the sentence judge. An exact wording, a concept
    hold, or a lexical line at the claim bar does.
    """
    if (state.get("relation") or "similar").lower() != "similar":
        return False
    if len(state.get("_sterile_probes_tried") or []) >= _sterile_fanout_cap(state):
        return False
    ask = str(state.get("research_interest") or "")
    approved = [h for h in (state.get("approved_hits") or []) if h.get("approved")]
    for hit in approved:
        if _is_bare_cosine_hit(ask, hit):
            continue
        if (
            hit.get("exact_match")
            or hit.get("concept_hold")
            or float(hit.get("similarity") or 0) >= claim_sim()
        ):
            return False
    return True


def _concept_score_for(ask: str, probe: str) -> float | None:
    """The conceptual sentence's own cosine to the Ask.

    The path's word score is not a sentence measurement. A sentence that
    stays under the claim bar does not lend its rank to other lines.
    """
    meta = _sentence_meta_for(ask, probe)
    if not meta.get("sentence_hold"):
        return None
    # The sentence's own cosine; ``sentence_rank`` only orders the paths.
    full = float(meta.get("sentence_full") or 0.0)
    if full >= claim_sim():
        return full
    return None


def _stamp_concept_hold(hit: dict[str, Any], ask: str, probe: str) -> bool:
    """A line that names a held path takes the sentence score."""
    score = _concept_score_for(ask, probe)
    if score is None:
        return False
    text = str(hit.get("match_text") or hit.get("text") or hit.get("full_text") or "")
    names = _sentence_names_path(text, probe) or _exact_claim_hit(probe, hit) or _exact_sense_hit(
        probe, hit
    )
    if not names:
        return False
    sentence = str(_sentence_meta_for(ask, probe).get("sentence_text") or "")
    if _summary_stems(sentence) and not _carries_summary(hit, sentence):
        return False
    hit["concept_hold"] = True
    hit["concept_similarity"] = round(float(score), 4)
    hit["widen_probe"] = (probe or "").strip()
    return True


def _judged_neighbor_words(
    ask: str,
    *,
    k: int = PROBE_SENTENCE_POOL,
    min_sim: float = PROBE_SENTENCE_MIN_SIM,
) -> list[str]:
    """Word-bank neighbors ordered by the sentence test. Cached per Ask."""
    key = _interest_label(ask).strip().lower()
    if not key:
        return []
    cached = _probe_sentence_cache.get(key)
    if cached is not None:
        return list(cached.get("order") or [])
    scored = _hf_nearby_scored(
        ask, k=max(k, PROBE_SENTENCE_POOL), min_sim=min(float(min_sim), PROBE_SENTENCE_MIN_SIM)
    )
    print(PINK, "nearby woord scores: ", scored, RESET)
    if not scored:
        return []
    try:
        order, meta = _rank_probes_by_sentence(ask, scored, cues=_similar_cues_for(ask))
    except Exception:
        return [w for w, _ in scored]
    if meta:
        _probe_sentence_cache[key] = {"order": order, "meta": meta}
    if meta:
        brief = ",".join(
            f"{word}:{info['sentence_rank']:.2f}"
            for word, info in list(meta.items())[:6]
        )
        _search_trace("probe-sentence", ask=key, order=brief)
    return list(order)


def _sentence_judge_clause(ask: str, probe: str) -> str:
    """Validator line: which score ranked this path, and why."""
    meta = _sentence_meta_for(ask, probe)
    if meta.get("sentence_rank") is None:
        return ""
    rank = float(meta["sentence_rank"])
    word = float(meta.get("word_sim") or 0.0)
    residue = float(meta.get("sentence_residue") or rank)
    if meta.get("sentence_hold"):
        if rank > word + 0.01:
            return (
                f" Sentence outranks the word ({rank:.2f} over {word:.2f}); "
                f"that score ranks the path."
            )
        return (
            f" Sentence holds with the word removed; "
            f"the word score ({word:.2f}) ranks the path."
        )
    return (
        f" Sentence with the word removed scores {residue:.2f} "
        f"(the word alone was {word:.2f}); that residue ranks the path."
    )


def _note_widen_meta(
    state: ResearchState,
    queries: list[str],
    relation: str,
    *,
    ecco_n: dict[str, int] | None = None,
) -> None:
    """Stamp typed fan-out labels; first writer wins (higher-priority bucket)."""
    meta = dict(state.get("_widen_meta") or {})
    ask = str(state.get("research_interest") or "")
    for q in queries:
        key = (q or "").strip().lower()
        if not key:
            continue
        sent = _sentence_meta_for(ask, q)
        if key in meta:
            if sent:
                entry = dict(meta[key])
                for field in (
                    "sentence_rank",
                    "sentence_hold",
                    "word_sim",
                    "sentence_residue",
                ):
                    if sent.get(field) is not None and entry.get(field) is None:
                        entry[field] = sent[field]
                meta[key] = entry
            continue
        entry: dict[str, Any] = {"relation": relation}
        for field in (
            "sentence_rank",
            "sentence_hold",
            "word_sim",
            "sentence_residue",
        ):
            if sent.get(field) is not None:
                entry[field] = sent[field]
        if ecco_n and key in ecco_n:
            entry["ecco_n"] = int(ecco_n[key])
        elif relation == "period_vocab":
            try:
                from training import period_vocab

                n = period_vocab.ecco_freq(q)
                if n:
                    entry["ecco_n"] = n
            except Exception:
                pass
        meta[key] = entry
    state["_widen_meta"] = meta


def _widen_meta_for(state: ResearchState, query: str) -> dict[str, Any]:
    key = (query or "").strip().lower()
    if not key:
        return {}
    return dict((state.get("_widen_meta") or {}).get(key) or {})


def node_guidance() -> str:
    return ASK_GUIDANCE


def _parse_json(raw: str) -> dict[str, Any]:
    if not raw:
        return {}
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return {}
    return {}


def _first_line(hit: dict[str, Any]) -> str:
    """Full first line — identity for Matches vs Not Followed.

    Prefer Motif-focused ``text``/``full_text`` when ``match_text`` is still a
    longer swamp seed (legacy enrich / inject).
    """
    display = str(hit.get("full_text") or hit.get("text") or "").strip()
    seed = str(hit.get("match_text") or "").strip()
    if display and seed and len(seed) > len(display) * 1.15:
        t = display
    else:
        t = seed or display
    return t.split("\n")[0].strip()


def _seed_line(hit: dict[str, Any]) -> str:
    """Short display seed (Ask chip / focus move)."""
    return " ".join(_first_line(hit).split()[:18])


def _sense_item(hit: dict[str, Any], *, channel: str, role: str) -> dict[str, Any]:
    display = str(hit.get("full_text") or hit.get("text") or "").strip()
    seed = str(hit.get("match_text") or "").strip()
    # Prefer Motif-focused display over a longer swamp seed in match_text.
    if display and seed and len(seed) > len(display) * 1.15:
        seed = display
    # Inverse: Motif sentence in match_text / shorter text, swamp still in
    # full_text — desk must not prefer the swamp (frontend reads full_text).
    # Verse couplets are the opposite case: match_text may still be the seed
    # line while full_text is the rhyme unit — never amputate that.
    motifish = bool(
        hit.get("exact_match")
        or hit.get("lexical_hit")
        or hit.get("dnb_alias_hold")
        or str(hit.get("sense_claim") or "") in {"exact", "dnb_alias", "composed"}
    )
    table0 = str(hit.get("table") or "")
    verseish = table0 in {"poem_nodes", "play_nodes"} or (
        str((hit.get("display_unit") or {}).get("display_kind") or "") == "verse"
    )
    if (
        motifish
        and seed
        and display
        and len(display) > len(seed) * 1.15
        and not verseish
    ):
        display = seed
    elif motifish and not seed and display:
        # fetch_lexical_hits may already have Motif-locked ``text`` only.
        seed = display
    if verseish and display and seed and len(display) > len(seed):
        # Keep couplet (or speech) as the Motif display span.
        seed = display
    if not seed:
        seed = (display or str(hit.get("text") or "")).split("\n")[0]
    if not display:
        display = seed
    item = {
        "table": hit.get("table") or "",
        "id": hit.get("id"),
        "source": hit.get("source") or "",
        "category": hit.get("category") or "",
        "text": display,
        "full_text": display,
        "match_text": seed or display,
        "similarity": float(hit.get("similarity") or 0.0),
        "channel": channel,
        "role": role,
        "speaker": hit.get("speaker") or "",
        "context": hit.get("context") or "",
        "work_title": literary_works.stamp_work_title(hit),
    }
    if hit.get("display_unit"):
        item["display_unit"] = hit["display_unit"]
    for key in (
        "sound_to_ask",
        "sound_role",
        "sound_label",
        "sound_bind",
        "sound_bind_n",
        "sound_boxes",
        "poetic",
        "exact_match",
        "exact_surface",
        "lexical_hit",
        "widen_probe",
        "probe_similarity",
        "probe_query",
        "sense_claim",
        "sense_claim_form",
        "sense_claim_note",
        "period_relevance",
        "period_fork",
        "period_exact_hold",
        "vocab_lane",
        "concept_similarity",
        "sentence_similarity",
        "concept_hold",
        "rank_score",
        "rank_source",
    ):
        if hit.get(key) is not None:
            item[key] = hit[key]
    return item


def _queries_from_vector_hits(
    hits: list[dict[str, Any]],
    original: str,
    *,
    semantic: bool = False,
) -> list[str]:
    """Next widen queries from strong Sense SLM (gte-small) neighbors only — not 0.12 probe ghosts.

    ``semantic=True`` (sterile Ask, no claim yet): allow short motifs that do not
    share a stem with the Ask, still blocklisted against faith/power dumps.
    """
    orig = _interest_label(original)
    orig_low = orig.lower()
    terms = _content_words(orig)
    out: list[str] = []
    seen: set[str] = set()

    def push(text: str) -> None:
        t = " ".join((text or "").split())
        if not t or t.lower() == orig_low or t.lower() in seen:
            return
        if not _widen_query_ok(orig, t, semantic=semantic):
            return
        seen.add(t.lower())
        out.append(t)
    # Ignore weak probe rows — they are how skepticism latched onto "faith".
    strong = [
        h
        for h in hits
        if float(h.get("similarity") or 0) >= RESEARCH_RANGE_MIN
    ][:8]
    for h in strong:
        # Prefer short motif words from the line, not the whole verse as a Sense query.
        span = h.get("text") or h.get("full_text") or ""
        words = _content_words(span)
        if semantic:
            # Sterile fan-out: fewer, longer tokens — skip verse glue.
            words = [w for w in words if len(w) >= 6][:2]
        else:
            words = words[:6]
        for w in words:
            if w.lower() in orig_low:
                continue
            if len(w) < 5:
                continue
            push(w)
            if semantic:
                # Don't expand every aside-token through the HF bank on a sterile Ask.
                continue
            for nb in _hf_nearby_words(w, k=2, min_sim=0.48):
                push(nb)
                for term in terms:
                    if term.lower() == nb.lower():
                        continue
                    if re.search(rf"\b{re.escape(term)}\b", orig, re.I):
                        push(re.sub(rf"\b{re.escape(term)}\b", nb, orig, count=1, flags=re.I))
        if len(out) >= 8:
            break
    return out


def _keep_sense(item: dict[str, Any], *, min_sim: float = 0.0) -> bool:
    if min_sim and float(item.get("similarity") or 0) < min_sim:
        return False
    text = item.get("full_text") or item.get("text") or ""
    return scriblerus_search.is_searchable_sense_text(
        text,
        table=str(item.get("table") or "") or None,
        category=str(item.get("category") or "") or None,
    )


def _surface_phone_false_sense(ask: str, hit: dict[str, Any]) -> bool:
    """Sound name-echo without a lexical Ask token.

    Sound search scores this on its own pass. A Sense search does not drop a
    line because of it.
    """
    ask0 = _interest_label(ask).strip()
    if not ask0:
        return False
    if hit.get("exact_match") or hit.get("concept_hold") or _exact_claim_hit(ask0, hit):
        return False
    text = hit.get("match_text") or hit.get("full_text") or hit.get("text") or ""
    if not text:
        return False
    try:
        lex = float(scriblerus_search.lexical_match_score(ask0, str(text)))
        if lex < 0.5 and len(scriblerus_search.content_keyword_spans(ask0)) >= 2:
            lex = max(
                lex, float(scriblerus_search.content_stem_match_score(ask0, str(text)))
            )
    except Exception:
        lex = 0.0
    if lex >= 0.5:
        return False
    try:
        import prosody_analyzer

        ne = float(prosody_analyzer.name_echo_score(ask0, str(text)))
    except Exception:
        return False
    # Same floor Sound uses for name-echo ranking.
    return ne >= 0.55


def _hit_claim_worthy(
    hit: dict[str, Any],
    *,
    ask: str = "",
    floor: float | None = None,
) -> bool:
    """Similar Match: exact, a period spelling, or Ask cosine at the claim bar.

    A stamped soft-fill never counts. Probe holds that clear their own
    floor still count, via the probe branch below.
    """
    if floor is None:
        floor = claim_sim()
    if not _period_fork_floor_met(hit):
        return False
    if hit.get("soft_fill"):
        return False
    # DNB entity / periodical Motif: line names the resolved alias (institution,
    # denomination, work title, …). Do not require Ask-cosine ≥ 0.38 — that
    # floor buried alias Motifs under shared glue words in the Ask surface.
    if hit.get("dnb_alias_hold"):
        return True
    if hit.get("exact_match") or hit.get("concept_hold"):
        return True
    if float(hit.get("concept_similarity") or 0) >= floor:
        return True
    ask_sim = float(hit.get("similarity") or 0)
    if ask_sim >= floor:
        return True
    # Sterile desk: better Ask-cosine neighbor kept over a weaker probe hold.
    if hit.get("sterile_ask_keep") and ask_sim >= PROBE_HOLD_ASK_FLOOR:
        return True
    probe = str(hit.get("widen_probe") or "").strip()
    if not probe:
        return False
    if ask_sim < PROBE_HOLD_ASK_FLOOR:
        return False
    if _exact_claim_hit(probe, hit) or _exact_sense_hit(probe, hit):
        return True
    ps = hit.get("probe_similarity")
    if ps is not None:
        print(TEAL, "is hit claim worthy? ", hit.get("match_text", ""), float(ps), " >> ?? ", float(ps) >= floor, RESET)
    return ps is not None and float(ps) >= floor


def _period_fork_floor_met(hit: dict[str, Any]) -> bool:
    """A period fork alone cannot hold a line weak on Ask, cue, and sentence.

    Sterile modern Asks (Expertise) never appear in the archive. Verified
    period cues that the line *names* are Motif evidence — do not re-gate them
    on cue-to-paragraph cosine. Long Gulliver/Tub foresight prose dilutes to
    ~0.09–0.24 and was dropped as below_period_floor while the token is on
    the line (foreknowledge search kept only a short Dunciad crumb).
    """
    if not (hit.get("period_fork") or hit.get("period_relevance") is not None):
        return True
    if hit.get("exact_match") or float(hit.get("similarity") or 0) >= PERIOD_FORK_MIN_ASK:
        return True
    # Lexical name of the period cue = seat. Cue cosine is only a fallback
    # when the line does not actually say the fork word.
    if hit.get("period_exact_hold") or hit.get("probe_exact"):
        return True
    sentence = hit.get("concept_similarity")
    if sentence is None:
        sentence = hit.get("sentence_similarity")
    return sentence is not None and float(sentence) >= PERIOD_FORK_MIN_SENTENCE


def _score_period_fork_sentences(hits: list[dict[str, Any]], ask: str) -> None:
    """Score only low-Ask fork candidates lacking displayed sentence evidence."""
    pending = [
        hit for hit in hits
        if (hit.get("period_fork") or hit.get("period_relevance") is not None)
        and not hit.get("exact_match")
        and float(hit.get("similarity") or 0) < PERIOD_FORK_MIN_ASK
        and hit.get("concept_similarity") is None
        and hit.get("sentence_similarity") is None
    ]
    if not pending:
        return
    if not ask:
        _logger.warning("Cannot score %d period-fork sentences without an Ask", len(pending))
        return
    scores = _cosines_against(ask, [_line_sentence(hit) for hit in pending])
    if len(scores) != len(pending):
        _logger.warning("Could not score %d period-fork sentences for %r", len(pending), ask)
        return
    for hit, score in zip(pending, scores):
        if score is None:
            _logger.warning("Missing sentence score for period-fork hit %s", hit.get("id"))
        else:
            hit["sentence_similarity"] = float(score)


def _score_period_ask_sans_cue(hits: list[dict[str, Any]], ask: str) -> None:
    """Ask cosine on the displayed sentence with the period cue word removed.

    If the line only matched because it named the cue (e.g. social-type
    “Wits”), this score collapses. Faculty Motif that still talks about the
    Ask idea without the cue word keeps more of the Ask signal.
    """
    ask0 = (ask or "").strip()
    if not ask0 or not hits:
        return
    texts: list[str] = []
    owners: list[dict[str, Any]] = []
    for hit in hits:
        if hit.get("ask_sans_cue") is not None:
            continue
        cue = str(hit.get("widen_probe") or hit.get("probe_query") or "").strip()
        if not cue:
            continue
        sent = _line_sentence(hit)
        stripped = _strip_path_word(sent, cue)
        if len(stripped.split()) < 3:
            hit["ask_sans_cue"] = 0.0
            continue
        texts.append(stripped)
        owners.append(hit)
    if not texts:
        return
    scores = _cosines_against(ask0, texts)
    if len(scores) != len(owners):
        _logger.warning("Could not score cue-stripped Ask for %r", ask0)
        return
    for hit, score in zip(owners, scores):
        if score is None:
            _logger.warning("Missing cue-stripped Ask score for hit %s", hit.get("id"))
        else:
            hit["ask_sans_cue"] = float(score)


def _period_ask_sans_cue_ok(hit: dict[str, Any]) -> bool:
    """False when removing the period cue collapses Ask match on the sentence.

    Unscored hits pass (light touch — do not invent a park). Weak full-sentence
    Ask scores are left to other gates.
    """
    sans = hit.get("ask_sans_cue")
    if sans is None:
        return True
    full = hit.get("concept_similarity")
    if full is None:
        full = hit.get("sentence_similarity")
    if full is None:
        return True
    full_f = float(full)
    if full_f < PERIOD_SANS_CUE_MIN_FULL:
        return True
    return float(sans) >= full_f * PERIOD_SANS_CUE_KEEP_SHARE


def _bare_cosine_sentence_ok(hit: dict[str, Any]) -> bool:
    """False when Ask cosine clears the bar but the displayed sentence does not.

    Embedding spike neighbors (``smart`` couplets near ``intelligence``) score
    Ask-high on a short cue while the line is about pain or fashion. Unscored
    sentences pass — do not invent a park.
    """
    ask_sim = float(hit.get("similarity") or 0)
    if ask_sim < claim_sim():
        return True
    sent = hit.get("concept_similarity")
    if sent is None:
        sent = hit.get("sentence_similarity")
    if sent is None:
        return True
    return float(sent) >= ask_sim * BARE_COSINE_SENTENCE_SHARE


def _hit_hold_worthy(
    hit: dict[str, Any],
    *,
    ask: str = "",
    floor: float | None = None,
    motif_on_desk: bool = False,
) -> bool:
    """May stay on Similar Matches.

    Motif/period/DNB/probe holds keep. Bare Ask-cosine: floor companions only
    when Motif is already on the desk; else ``unsupported_approve_sim()``.
    """
    if floor is None:
        floor = claim_sim()
    if not _period_fork_floor_met(hit):
        return False
    ask0 = (ask or str(hit.get("sense_ask") or "")).strip()
    if ask0 and _lone_word_drift(ask0, hit):
        return False
    if ask0 and _kinship_leak(ask0, hit):
        return False
    probe0 = str(hit.get("widen_probe") or hit.get("probe_query") or "").strip()
    if ask0 and probe0 and _negation_shape_probe_junk(ask0, probe0):
        return False
    if _vocab_lane_hold(hit) or hit.get("concept_hold"):
        sent = hit.get("concept_similarity")
        if sent is None:
            sent = hit.get("sentence_similarity")
        if sent is not None and float(sent) < 0.0:
            return False
        if not _period_ask_sans_cue_ok(hit):
            return False
        return True
    if hit.get("exact_match") or hit.get("dnb_alias_hold"):
        return True
    if ask0 and _motif_seat_held([hit], ask0):
        return True
    if ask0 and _is_bare_cosine_hit(ask0, hit) and not _bare_cosine_sentence_ok(hit):
        return False
    if not _hit_claim_worthy(hit, ask=ask0, floor=floor):
        return False
    if motif_on_desk:
        return True
    return float(hit.get("similarity") or 0) >= unsupported_approve_sim()


_PROSE_SENTENCE_MAX = 1100


def _split_prose_sentences(text: str) -> list[str]:
    """Split on . ! ? …, leaving abbreviation periods inside the sentence."""
    from text_clean import ends_with_abbrev_period

    t = " ".join((text or "").split())
    if not t:
        return []
    parts: list[str] = []
    start = 0
    i = 0
    closers = "\"'”’)”"
    while i < len(t):
        if t[i] in ".!?…":
            end = i + 1
            while end < len(t) and t[end] in closers:
                end += 1
            chunk = t[start:end]
            if t[i] == "." and ends_with_abbrev_period(chunk):
                i += 1
                continue
            if end == len(t) or t[end].isspace():
                piece = chunk.strip()
                if piece:
                    parts.append(piece)
                while end < len(t) and t[end].isspace():
                    end += 1
                start = end
                i = end
                continue
        i += 1
    tail = t[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _prose_claim_sentence(
    text: str, evidence: list[str], *, min_words: int = 2
) -> str | None:
    """The one sentence that holds the evidence words, if it is short enough.

    A paragraph where the words fall in different sentences is not a hold.
    The pole's own word can be that sentence by itself. Cues still need two.
    """
    words = [w for w in evidence if str(w).strip()]
    if len(words) < min_words:
        return None
    for sent in _split_prose_sentences(text):
        if len(sent) > _PROSE_SENTENCE_MAX:
            continue
        low = sent.lower()
        found = {
            w.lower()
            for w in words
            if re.search(rf"\b{re.escape(w.lower())}\b", low)
        }
        if len(found) >= min_words:
            return sent
    return None


def _hit_contrary_claim_worthy(
    hit: dict[str, Any],
    *,
    ceiling: float | None = None,
) -> bool:
    # print("DEBUG NEEDS TWO MESSAGES 2: ", _keep_needs_two_evidence(hit))
    """Contrary Matches: Ask-cosine ≤ ceiling, or optional Motif-pole probe.

    Does **not** require `_MOTIF_ANTONYMS` — pad Motif pairs / unmapped Asks still
    claim on deep Ask negation. Curated poles are an additive retrieve/claim path
    when present. Sense SLM (gte-small) cousins (butterfly→moth) are never antonyms.
    """
    # print(RED, "HIT!! category: ", hit.get("category", ""), RESET)
    # print(YELLOW, "hit match text: ", hit.get("match_text", "") or hit.get("text", ""), RESET)
    # print(GREEN, "hit similarity score: ", hit.get("similarity", ""), RESET)
 
    if ceiling is None:
        ceiling = contrary_ceiling()
    # Soft fill is the nearest-Ask backfill; it never claims a contrary.
    if hit.get("soft_fill"):
        return False
    ask_similarity = float(hit.get("similarity") or 0)
    if hit.get("contrary_relation") == "curated" or ask_similarity <= float(ceiling):
        hit["concept_hold"] = True
        hit["concept_sentence"] = hit.get("concept_sentence", "_")
        hit["concept_similarity"] = hit.get("similarity", 0.0)
    # if hit.get("soft_fill"):
    #     return False
    # print(YELLOW, "SANITY SOFT FILL? ", hit.get("soft_fill"))
    from text_clean import is_editor_prose_in_verse

    body = str(hit.get("match_text") or hit.get("full_text") or hit.get("text") or "")

    if _contrary_sentence_hold(hit):
        # if _contrary_sentence_hold(hit) and not (hit.get("contrary_concept") and hit.get("contrary_relation") == "antonym"):
        # print(BRIGHT_BLUE, "HOLDING A CONTRARY SENTENCE! : ", hit, RESET)
        return True
    ask_sim = float(hit.get("similarity") or 0)
    # The line reading is the retain bar. It does not keep a same-kind scale
    # (penny against pound) or one word of a multi-word pole.
    if hit.get("contrary_read"):
        reading_keep = False
        if not (
            _contrary_phrase_fragment(hit)
            or _keep_is_only_ask_cousins(hit)
            or _keep_latched_other_word(hit)
            or _pole_bound_to_other_object(hit)
        ):
            # A keep with none of the opposing word is not a match. The Iliad
            # reprisal couplet, the Dunciad tongue couplet, and the Criticism
            # stanza are that failure: Ask above −0.14 and no pole word.
            verdict = _evaluate_contrary_hit(hit)
            evidence = list(verdict.get("evidence") or [])
            # The opposite of a phrase Ask ("scale of beings") is often one
            # word (levelling). That word written in the line is the hold; the
            # two-word rule guards side traits of a one-word Ask.
            phrase_ask = (
                len(_evidence_tokens(str(hit.get("contrary_target") or ""))) >= 2
            )
            two_ok = not (
                _keep_needs_two_evidence(hit)
                and len(evidence) < 2
                and not _hit_names_pole_compound(hit)
                and not (phrase_ask and verdict["tier"] == "strong" and evidence)
            )
            print(YELLOW, verdict, RESET) 
            print(GREEN, hit.get("text", ""), RESET)
            if two_ok and verdict["tier"] == "strong":
                reading_keep = True
            # elif two_ok and verdict["tier"] == "plausible" and len(evidence) >= 2:
            elif two_ok and len(evidence) >= 2 or _contrary_combination_hits(hit) >= 2:
                reading_keep = True
            elif (
                _keep_needs_two_evidence(hit) and
                _contrary_combination_hits(hit) >= 2
            ):
                # Several reversed characteristics in one line — not one
                # incidental word standing in for the target.
                print(BRIGHT_GREEN, "KEEPING WITH 2 PIECES OF EVIDENCE: ", RESET)
                reading_keep = True
        if reading_keep:
            print(BRIGHT_GREEN, "****** >>>>>> READING KEEP IS TRUE: ", RESET)
            return True
        # A failed reading does not drop a line that already cleared the cosine bar.
        return ask_sim <= float(ceiling)
    if ask_sim <= float(ceiling):
        print(BRIGHT_GREEN, "ask_sim <= float(ceiling)", RESET)
        return True
    if hit.get("contrary_via") == "antithesis_probe":
        probe_sim = float(hit.get("probe_similarity") or 0)
        # A phrase such as "diminished stature" sits near a line about a tall
        # figure. Sense SLM (gte-small) scores that neighborhood above the ask ceiling, so
        # the ceiling must not erase a verse line that writes the pole.
        # A one-word Ask still stops here (idle, open, plastic).
        phrase_ask = (
            len(_evidence_tokens(str(hit.get("contrary_target") or ""))) >= 2
        )
        verse_table = str(hit.get("table") or "") in {"poem_nodes", "play_nodes"}
        if ask_sim >= float(RESEARCH_ANTITHESIS_ASK_MAX) and not (
            phrase_ask and verse_table
        ):
            print(RED, "FAILED ASK SIM! ", RESET)
            return False
        # One side-trait word above −0.14 is not a hold. "Abundant",
        # "plastic", and "common" are the word in another sense. Two
        # evidence words still clear (white and black). A verified direct
        # antonym written in the line is the hold: "improvement" against
        # degeneration does not wait for the line reader.
        verdict = _evaluate_contrary_hit(hit)
        if verdict["tier"] != "strong" and verdict["tier"] not in _CONTRARY_VALIDATED_TIERS:
            print("FAILED VERDICT TIER! ", verdict)
            return False
        evidence = list(verdict.get("evidence") or [])
        direct_word = (
            verdict["tier"] == "strong"
            and bool(evidence)
            and not _keep_needs_two_evidence(hit)
        )
        # The opposite of a phrase is often one ordinary word (tall). That
        # word in a verse line is the hold. A side trait of a one-word Ask
        # still needs two evidence words.
        phrase_verse_word = (
            phrase_ask
            and verse_table
            and verdict["tier"] == "strong"
            and len(evidence) >= 1
        )
        if (
            len(evidence) < 2
            and not _hit_names_pole_compound(hit)
            and not direct_word
            and not phrase_verse_word
        ):
            print(RED, "FAILED COMPOUND HIT!", RESET)
            return False
        coupletish, poem, _compact = _antithesis_line_quality(hit)
        # Verse holds on the line. Prose and play hold on the one sentence
        # that contains the evidence words. A paragraph does not.
        if not (coupletish or poem):
            body = str(
                hit.get("match_text") or hit.get("text") or hit.get("full_text") or ""
            )
            sentence = _prose_claim_sentence(
                body,
                evidence,
                min_words=1 if (direct_word or phrase_verse_word) else 2,
            )
            if not sentence:
                return False
            hit["text"] = sentence
            hit["full_text"] = sentence
            hit["match_text"] = sentence
        if probe_sim >= float(RESEARCH_ANTITHESIS_PROBE_MIN):
            return True
    print(RED, "FAILED BY MAKING IT ALL THE WAY TO THE BOTTOM ", RESET)
    return False


def _surface_names_pole(pole_word: str, surface: str) -> bool:
    """True when the line word is that pole word, not a shorter word on the same stem.

    Inflections and close derivations count (paper/papers, permanence/permanent).
    A shorter base in another sense does not (stillness ≠ still). A different
    word that only shares the crude stem does not (bullion ≠ bulls).
    """
    pole = re.sub(r"[^a-z]", "", (pole_word or "").lower())
    surf = re.sub(r"[^a-z]", "", (surface or "").lower())
    if not pole or not surf:
        return False
    if pole == surf:
        return True
    for base, form in ((pole, surf), (surf, pole)):
        if len(base) < 4 or not form.startswith(base):
            continue
        tail = form[len(base) :]
        if tail in {"s", "es", "ed", "ing", "er", "est"}:
            return True
        if base.endswith("e") and form == base[:-1] + "ing":
            return True
        if base.endswith("y") and form == base[:-1] + "ies":
            return True
    return bool(
        _stem_bucket(pole) == _stem_bucket(surf) and len(surf) >= len(pole) - 1
    )


def _line_names_concept(concept: str, text: str) -> bool:
    """True when the line writes this pole, including a verb inflection.

    ``resembles`` names ``resemble``. It does not name ``similarity``.
    A vector neighbor of another probe is not this pole.
    """
    words = [w for w in _evidence_tokens(concept) if w]
    if not words or not (text or "").strip():
        return False
    if scriblerus_search.phrase_named_by_hyphen_compound(concept, text):
        return True
    tokens = re.findall(r"[A-Za-z]+", text)
    if len(words) == 1:
        return any(_surface_names_pole(words[0], tok) for tok in tokens)
    return _words_named_together(words, tokens)


# A multi-word pole is one idea only when its words sit close together.
_POLE_WORD_WINDOW = 4


def _words_named_together(words: list[str], tokens: list[str]) -> bool:
    """Every pole word appears, all inside one short span of the line."""
    spots: list[list[int]] = []
    for word in words:
        at = [i for i, tok in enumerate(tokens) if _surface_names_pole(word, tok)]
        if not at:
            return False
        spots.append(at)
    for start in spots[0]:
        lo = hi = start
        for rest in spots[1:]:
            nearest = min(rest, key=lambda i: abs(i - start))
            lo, hi = min(lo, nearest), max(hi, nearest)
        if hi - lo <= _POLE_WORD_WINDOW + len(words) - 2:
            return True
    return False


def _keep_latched_other_word(hit: dict[str, Any]) -> bool:
    """A keep whose only link to the pole is a different word on the same stem."""
    verdict = _evaluate_contrary_hit(hit)
    concepts = [
        str(c) for c in (hit.get("contrary_concepts") or []) if str(c).strip()
    ] or [str(hit.get("contrary_concept") or hit.get("probe_query") or "").strip()]
    pole_words: list[str] = []
    for concept in concepts:
        pole_words.extend(_evidence_tokens(concept))
    if not pole_words:
        return False
    if verdict.get("evidence") and any(
        _surface_names_pole(w, str(e))
        for w in pole_words
        for e in (verdict.get("evidence") or [])
    ):
        return False
    text = str(hit.get("match_text") or hit.get("text") or hit.get("full_text") or "")
    for token in re.findall(r"[A-Za-z]+", text):
        if token.lower() in _EVIDENCE_STOP:
            continue
        for word in pole_words:
            if _surface_names_pole(word, token):
                return False
            if _stem_bucket(word) == _stem_bucket(token) and not _surface_names_pole(
                word, token
            ):
                return True
    return False


# strong: the opposing concept's own word(s) appear in the line.
# plausible: ≥2 distinct model-suggested cue words (or part of a multi-word
#   concept) appear — interpretive. Cues alone are weaker evidence because
#   neither the model nor Sense SLM (gte-small) reliably keeps them on the right pole
#   (warm↔coldness cosine 0.69).
# geometric: Ask-cosine ≤ ceiling with no concept evidence (claimable, unvalidated).
# association: retrieved near a concept, at most one cue word, or none.
# _CONTRARY_VALIDATED_TIERS = frozenset({"strong", "plausible", "semantic"})
_CONTRARY_VALIDATED_TIERS = frozenset({"strong", "semantic"})
_CONTRARY_TIER_RANK = {
    "strong": 3,
    # "plausible": 2,
    "semantic": 2,
    "geometric": 1,
    "association": 0,
}


def _evaluate_contrary_hit(hit: dict[str, Any]) -> dict[str, Any]:
    """Deterministic evidence check for a concept-retrieved passage.

    Evidence words are quoted from the passage only; words that restate the
    target (any sense of it) never count. Stamps ``contrary_tier`` and
    ``contrary_evidence`` on the hit and returns them.
    """
    ask_sim = float(hit.get("similarity") or 0)
    concepts = [
        str(c) for c in (hit.get("contrary_concepts") or []) if str(c).strip()
    ] or [str(hit.get("contrary_concept") or hit.get("probe_query") or "").strip()]
    concepts = [c for c in concepts if c]
    target_stems = {
        _stem_bucket(t) for t in _evidence_tokens(str(hit.get("contrary_target") or ""))
    }
    cue_map = hit.get("contrary_cue_map") or {}
    text = str(hit.get("match_text") or hit.get("text") or hit.get("full_text") or "")
    tokens = re.findall(r"[A-Za-z]+", text)
    token_stems = [(_stem_bucket(t), t) for t in tokens if t.lower() not in _EVIDENCE_STOP]

    best: tuple[int, str, str, list[str]] = (0, "association", "", [])
    # Above the ask ceiling, only a line that writes the pole still counts.
    # Cue words in a same-topic paragraph do not.
    ask_ceiling = ask_sim < float(RESEARCH_ANTITHESIS_ASK_MAX)
    if hit.get("contrary_via") == "antithesis_probe":
        for concept in concepts:
            # The line must contain the pole word. A crude stem is not enough:
            # bullion must not take bulls; permanence still takes permanent.
            pole_words = [
                w
                for w in _evidence_tokens(concept)
                if _stem_bucket(w) not in target_stems
            ]
            head = {_stem_bucket(w) for w in pole_words}
            cues = cue_map.get(concept.lower())
            if cues is None:
                cues = hit.get("contrary_cues") if concept == concepts[0] else []
            cue_stems = {
                _stem_bucket(c) for c in (cues or [])
            } - target_stems - head
            head_hit: dict[str, str] = {}
            cue_hit: dict[str, str] = {}
            # Same-kind words of the Ask (penny, pound for coins) are not the
            # opposition. Cues of a pole that contains the Ask stay: white and
            # black are how monochromatic is shown.
            cousin = set(hit.get("contrary_ask_cousin_stems") or [])
            repeats = _pole_repeats_ask(str(hit.get("contrary_target") or ""), concept)
            for s, surface in token_stems:
                if cousin and not repeats and s in cousin:
                    continue
                named = next(
                    (w for w in pole_words if _surface_names_pole(w, surface)),
                    "",
                )
                if named and named not in head_hit:
                    head_hit[named] = surface
                elif s in cue_stems and s not in cue_hit:
                    cue_hit[s] = surface
            # One word of a phrase pole is not that pole, unless the line
            # writes it as a hyphen compound of that word (paper-credit).
            hyphen_phrase = bool(
                head_hit
                and scriblerus_search.phrase_named_by_hyphen_compound(concept, text)
            )
            if head and len(head_hit) != len(head) and not hyphen_phrase:
                head_hit = {}
            if (
                (head and (len(head_hit) == len(head) or hyphen_phrase))
                or len(cue_hit) >= 2
                or hit.get("contrary_relation") == "curated"
            ):
                tier = "strong"
            # elif len(cue_hit) >= 2:
            #     tier = "plausible"
            else:
                tier = "association"
            if not ask_ceiling and tier != "strong":
                tier = "association"
            rank = _CONTRARY_TIER_RANK[tier]
            evidence = (
                list(head_hit.values()) + list(cue_hit.values())
                # if tier != "association"
                # else []
            )
            if rank > best[0] or (rank == best[0] and len(evidence) > len(best[3])):
                best = (rank, tier, concept, evidence[:4])
    tier, concept, evidence = best[1], best[2], best[3]
    if hit.get("contrary_read") and tier == "association":
        tier = "semantic"
    if tier in {"association", "semantic"} and ask_sim <= contrary_ceiling():
        # Ollama "kept" a line with none of the opposing word. Cosine still
        # holds it, but it is not concept-validated.
        tier = "geometric"
    hit["contrary_tier"] = tier
    hit["contrary_evidence"] = evidence
    best_head = {_stem_bucket(t) for t in _evidence_tokens(concept)}
    hit["contrary_evidence_kind"] = (
        "concept"
        if any(_stem_bucket(e) in best_head for e in evidence)
        else "cues" if evidence else ""
    )
    if concept:
        hit["contrary_concept"] = concept
    return {"tier": tier, "concept": concept, "evidence": evidence}


def _motif_seat_held(hits: list[dict[str, Any]], ask: str) -> bool:
    """True when Motif exact / period / DNB seat is present.

    Bare Ask-cosine and sentence-minted ``concept_hold`` are not a seat.
    """
    ask0 = (ask or "").strip()
    for h in hits or []:
        if not isinstance(h, dict):
            continue
        if h.get("soft_fill"):
            continue
        if (
            h.get("exact_match")
            or h.get("period_exact_hold")
            or h.get("dnb_alias_hold")
            or _vocab_lane_hold(h)
            or (ask0 and _exact_claim_hit(ask0, h))
        ):
            return True
    return False


def _similar_evidence_claim(hit: dict[str, Any], ask: str) -> bool:
    """True when a Similar hit is Motif/period/DNB evidence — not bare noise."""
    if hit.get("soft_fill"):
        return False
    ask0 = (ask or "").strip()
    if _motif_seat_held([hit], ask0):
        return True
    if hit.get("period_exact_hold") or hit.get("probe_exact") or _vocab_lane_hold(hit):
        return _hit_claim_worthy(hit, ask=ask0)
    if hit.get("widen_probe") and hit.get("concept_hold"):
        return _hit_claim_worthy(hit, ask=ask0)
    return False


def _has_sense_claim(
    hits: list[dict[str, Any]],
    *,
    relation: str = "similar",
    ask: str = "",
) -> bool:
    rel = (relation or "similar").lower()
    if rel in {"opposite", "contrary"}:
        return any(_hit_contrary_claim_worthy(h) for h in hits)
    return any(_similar_evidence_claim(h, ask) for h in hits)


def _similar_pass_for_matches(
    hits: list[dict[str, Any]], ask: str
) -> list[dict[str, Any]]:
    """Match credential: Motif/period/DNB seats, else unsupported Ask-cosine bar.

    Consideration floor (0.40) is not a Match seat. When a Motif seat is on
    the desk, Motif-less companions still need the unsupported bar — one
    exact must not unlock a unify→un-* / signify flood of floor neighbors.
    """
    rows = [h for h in (hits or []) if isinstance(h, dict)]
    if not rows:
        return []
    ask0 = (ask or "").strip()
    bar = unsupported_approve_sim()
    out: list[dict[str, Any]] = []
    seen: set[tuple[Any, Any]] = set()
    for h in rows:
        if h.get("soft_fill"):
            continue
        key = _hit_key(h)
        if key in seen:
            continue
        if _motif_seat_held([h], ask0) or float(h.get("similarity") or 0) >= bar:
            out.append(h)
            seen.add(key)
    return out


def _sterile_desk_ready_to_settle(hits: list[dict[str, Any]], ask: str) -> bool:
    """Invent may stop only on Motif/period/DNB seat — not unsupported cosine."""
    held = [h for h in (hits or []) if isinstance(h, dict) and h.get("approved")]
    if not held:
        return False
    return _motif_seat_held(held, ask)


def _probe_claim_worthy(hit: dict[str, Any], probe: str) -> bool:
    """True when a widen-probe retrieve earned a hold for that period motif."""
    p = (probe or "").strip()
    if not p:
        return False
    if _exact_claim_hit(p, hit) or _exact_sense_hit(p, hit):
        return True
    ps = hit.get("probe_similarity")
    if ps is not None:
        return float(ps) >= claim_sim()
    # Not re-anchored yet — similarity is still the probe cosine.
    print("PROBE CLAIM WORTHY HIT ", hit)
    return float(hit.get("similarity") or 0) >= claim_sim()


def _vocab_lane_hold(hit: dict[str, Any]) -> bool:
    """The line names a period spelling of the Ask. Ask cosine may be low.

    A Sense SLM (gte-small) cousin (limit beside convergence) is not this. Those lines
    are not another sense of the Ask, and they are not its contrary.
    """
    return bool(hit.get("period_exact_hold"))


def _motif_exact_hits(
    hits: list[dict[str, Any]], ask: str
) -> list[dict[str, Any]]:
    """Lines that lexically name the Ask (or its inflection Motif)."""
    ask0 = (ask or "").strip()
    if not ask0:
        return []
    out: list[dict[str, Any]] = []
    seen: set[tuple[Any, Any]] = set()
    for h in hits:
        if not (h.get("exact_match") or _exact_claim_hit(ask0, h)):
            continue
        key = _hit_key(h)
        if key in seen:
            continue
        seen.add(key)
        out.append(h)
    return out


def _motif_claim_rich(hits: list[dict[str, Any]], ask: str) -> bool:
    """True when Motif exacts are enough that period-fork invent is padding.

    One Familiarities hit must not lock out acquaintance for “familiarity”.
    Rich = ≥3 *Ask-strong* Motif exacts (at/above the claim bar, or sentence
    evidence at that bar). Form-only Motif whose Club sense is Ask-weak
    (spy/news “intelligence” under a faculty Ask) must not skip period invent.
    """
    floor = claim_sim()
    strong = 0
    for h in _motif_exact_hits(hits, ask):
        ask_sim = float(h.get("similarity") or 0)
        sent = float(
            h.get("concept_similarity")
            or h.get("sentence_similarity")
            or 0
        )
        if ask_sim >= floor or sent >= floor:
            strong += 1
    return strong >= 3


def _prepare_probe_claim_hits(
    hits: list[dict[str, Any]],
    probe: str,
    *,
    ask: str = "",
    exact_ask_floor: float | None = None,
    period_word: bool = False,
) -> list[dict[str, Any]]:
    """Stamp fan-out rows; desk Sense stays Ask-cosine (never probe lexical 1.00).

    ``exact_ask_floor`` applies only when the line names the probe. Other probe
    hits still need ``PROBE_HOLD_ASK_FLOOR``.
    """
    p = (probe or "").strip()
    if not p:
        return []
    ask0 = (ask or "").strip()
    if ask0 and _negation_shape_probe_junk(ask0, p):
        return []
    lexical_floor = (
        PROBE_HOLD_ASK_FLOOR if exact_ask_floor is None else float(exact_ask_floor)
    )
    # Only a period spelling / period fork may keep a line whose Ask cosine
    # is near zero. A modern cousin such as "limit" must not.
    probe_word_near = bool(period_word) and bool(ask0) and _period_fork_near_ask(ask0, p)
    out: list[dict[str, Any]] = []
    for h in hits:
        tagged = dict(h)
        if ask0 and _stamp_concept_hold(tagged, ask0, p):
            out.append(tagged)
            continue
        if not _probe_claim_worthy(h, p):
            continue
        # Do not overwrite Ask ``similarity`` with probe fitness.
        if tagged.get("probe_similarity") is None and tagged.get("similarity") is not None:
            tagged["probe_similarity"] = float(tagged["similarity"])
        tagged["widen_probe"] = p
        tagged["probe_exact"] = bool(
            _exact_claim_hit(p, tagged) or _exact_sense_hit(p, tagged)
        )
        if ask0:
            tagged["exact_match"] = bool(_exact_claim_hit(ask0, tagged))
        ask_sim = float(tagged.get("similarity") or 0)
        if tagged.get("probe_exact") and not tagged.get("exact_match"):
            if period_word and probe_word_near:
                tagged["period_exact_hold"] = True
                tagged["vocab_lane"] = "period"
            elif ask_sim < lexical_floor:
                continue
            elif ask_sim < PROBE_HOLD_ASK_FLOOR:
                tagged["period_exact_hold"] = True
                tagged["vocab_lane"] = "period"
        elif ask_sim < PROBE_HOLD_ASK_FLOOR and not tagged.get("exact_match"):
            continue
        # Modern cousin probe (unify→signify): consideration floor is not a seat.
        if (
            not period_word
            and not tagged.get("exact_match")
            and not tagged.get("period_exact_hold")
            and ask_sim < unsupported_approve_sim()
        ):
            continue
        out.append(tagged)
    return out


def _sterile_ask_rivals(
    state: ResearchState,
    probe_hits: list[dict[str, Any]],
    *,
    ask: str,
    floor: float = PROBE_HOLD_ASK_FLOOR,
) -> list[dict[str, Any]]:
    """Ask-cosine neighbors better than the probe holds — keep them on Matches.

    Sterile widen (steam-carriage → Tow'r's via steams) must not replace a stronger
    first-pass Trivia/carts hit with a weaker probe-exact line.
    """
    if not probe_hits:
        return []
    best_probe = max(float(h.get("similarity") or 0) for h in probe_hits)
    probe_keys = {_hit_key(h) for h in probe_hits}
    pool = (
        list(state.get("_unfollowed") or [])
        + list(state.get("_sense_pool") or [])
        + list(state.get("_pass_hits") or [])
        + list(state.get("hits") or [])
    )
    rivals: list[dict[str, Any]] = []
    seen: set[str] = set(probe_keys)
    for h in pool:
        key = _hit_key(h)
        if key in seen:
            continue
        seen.add(key)
        if h.get("legible") is False or h.get("valid") is False:
            continue
        sim = float(h.get("similarity") or 0)
        if sim < floor or sim <= best_probe:
            continue
        text = str(h.get("match_text") or h.get("text") or h.get("full_text") or "")
        if not scriblerus_search.is_searchable_sense_text(
            text,
            table=str(h.get("table") or "") or None,
            category=str(h.get("category") or "") or None,
        ):
            continue
        tagged = dict(h)
        tagged["sterile_ask_keep"] = True
        tagged.pop("widen_probe", None)
        tagged.pop("probe_exact", None)
        rivals.append(tagged)
    rivals.sort(key=lambda h: float(h.get("similarity") or 0), reverse=True)
    return scriblerus_search.diversify_by_source(
        rivals, 8, max_share=0.45, min_cap=1
    )


# Keep enough asides that first-pass near-misses survive later widen floods.
_UNFOLLOWED_CAP = 80


def _on_contrary_pair(hit: dict[str, Any]) -> bool:
    """True when a line was retrieved on an opposing-concept path.

    Ask-cosine alone does not make a pair. A line that is merely far from
    the Ask, with no opposing concept, is orthogonal and is not an aside.
    """
    if hit.get("contrary_via") == "antithesis_probe":
        return True
    return any(str(c).strip() for c in (hit.get("contrary_concepts") or []))


def _trim_unfollowed(
    rows: list[dict[str, Any]],
    *,
    relation: str = "similar",
    cap: int = _UNFOLLOWED_CAP,
) -> list[dict[str, Any]]:
    """Retain the most inspectable asides — not merely the newest widen noise."""
    if len(rows) <= cap:
        return list(rows)
    rel = (relation or "similar").lower()
    if rel in {"opposite", "contrary"}:
        # Path lines first: closest to the opposing concept, then further from the Ask.
        ranked = sorted(
            rows,
            key=lambda h: (
                0 if _on_contrary_pair(h) else 1,
                -float(h.get("probe_similarity") or 0),
                float(h.get("similarity") or 0),
            ),
        )
    else:
        # Similar: highest Ask cosine near-misses stay visible in Not followed.
        ranked = sorted(
            rows,
            key=lambda h: float(h.get("similarity") or 0),
            reverse=True,
        )
    return ranked[:cap]


def _park_as_unfollowed(
    state: ResearchState,
    hits: list[dict[str, Any]],
    *,
    reason: str,
) -> int:
    """Send rows to Not followed without stamping them as Matches."""
    if not hits:
        return 0
    relation = (state.get("relation") or "similar").lower()
    if relation in {"opposite", "contrary"}:
        hits = [h for h in hits if _on_contrary_pair(h)]
        if not hits:
            return 0
    prior = list(state.get("_unfollowed") or [])
    seen = {_hit_key(h) for h in prior}
    seen_fp = {_text_fingerprint(h) for h in prior if _text_fingerprint(h)}
    for h in state.get("approved_hits") or []:
        seen.add(_hit_key(h))
        fp = _text_fingerprint(h)
        if fp:
            seen_fp.add(fp)
    n = 0
    for h in hits:
        print(BRIGHT_YELLOW, "WHY UNFOLLOWED? ", reason, RESET)
        print(BRIGHT_MAGENTA, "match text: ", h.get("match_text", ""), RESET)
        key = _hit_key(h)
        fp = _text_fingerprint(h)
        if key in seen or (fp and fp in seen_fp):
            continue
        seen.add(key)
        if fp:
            seen_fp.add(fp)
        tagged = dict(h)
        tagged["followed"] = False
        tagged["aside_reason"] = reason
        tagged.pop("approved", None)
        prior.append(tagged)
        n += 1
    state["_unfollowed"] = _trim_unfollowed(prior, relation=relation)
    return n


def _period_only_below_claim(hit: dict[str, Any]) -> bool:
    """Period Motif seat that did not clear the Ask claim bar on its own."""
    if hit.get("exact_match"):
        return False
    if float(hit.get("similarity") or 0) >= claim_sim():
        return False
    return bool(hit.get("period_exact_hold") or _vocab_lane_hold(hit))


def _cap_period_only_matches(
    hits: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep the best ``PERIOD_ONLY_MATCH_CAP`` dilute period seats; park the rest.

    Prefer Ask↔sentence Motif fit, then Ask cosine, then period-cue cosine.
    Cue-dense social-type lines (“neighbouring Wits”) must not outrank
    faculty Motif on cue cosine alone.
    """
    period_only = [h for h in hits if _period_only_below_claim(h)]
    others = [h for h in hits if not _period_only_below_claim(h)]
    if len(period_only) <= PERIOD_ONLY_MATCH_CAP:
        return hits, []
    period_only.sort(
        key=lambda h: (
            _sentence_evidence(h),
            float(h.get("similarity") or 0),
            float(h.get("period_relevance") or 0),
        ),
        reverse=True,
    )
    kept = period_only[:PERIOD_ONLY_MATCH_CAP]
    dropped = period_only[PERIOD_ONLY_MATCH_CAP:]
    return others + kept, dropped


def _weak_motif_below_claim(hit: dict[str, Any]) -> bool:
    """Motif exact whose Ask cosine sits under the claim bar."""
    if not hit.get("exact_match"):
        return False
    return float(hit.get("similarity") or 0) < claim_sim()


def _cap_weak_motif_matches(
    hits: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep the best ``WEAK_MOTIF_MATCH_CAP`` Ask-weak Motif exacts; park the rest.

    Polysemic Motif form (spy/news ``intelligence``) otherwise fills Matches
    and crowds out faculty Sense / period seats that clear the claim bar.
    """
    weak = [h for h in hits if _weak_motif_below_claim(h)]
    others = [h for h in hits if not _weak_motif_below_claim(h)]
    if len(weak) <= WEAK_MOTIF_MATCH_CAP:
        return hits, []
    weak.sort(
        key=lambda h: (
            float(h.get("similarity") or 0),
            _sentence_evidence(h),
        ),
        reverse=True,
    )
    kept = weak[:WEAK_MOTIF_MATCH_CAP]
    dropped = weak[WEAK_MOTIF_MATCH_CAP:]
    return others + kept, dropped


def _relinquish_unclaimed_holds(state: ResearchState) -> int:
    """Drop Similar holds under the claim bar, and non-contrary holds.

    Similar: exact, period spelling, or Ask cosine ≥ the claim bar.
    Contrary: the contrary ceiling. Sound does not decide a Sense line.
    """
    relation = (state.get("relation") or "similar").lower()
    ask = str(state.get("research_interest") or state.get("focus") or "").strip()
    if relation == "similar":
        motif_on_desk = any(
            h.get("exact_match") or _exact_claim_hit(ask, h)
            for h in (state.get("approved_hits") or [])
            if h.get("approved")
        )

        def worthy(h: dict[str, Any]) -> bool:
            return _hit_hold_worthy(h, ask=ask, motif_on_desk=motif_on_desk)

    elif relation in {"opposite", "contrary"}:
        worthy = _hit_contrary_claim_worthy
        print("WTF IS WORTHY? ", worthy)
    else:
        return 0
    approved = [h for h in (state.get("approved_hits") or []) if h.get("approved")]
    if not approved:
        return 0
    keep: list[dict[str, Any]] = []
    drop_weak: list[dict[str, Any]] = []
    for h in approved:
        if worthy(h):
            keep.append(h)
        else:
            drop_weak.append(h)
    if relation == "similar":
        keep, capped = _cap_period_only_matches(keep)
        drop_weak.extend(capped)
        keep, motif_capped = _cap_weak_motif_matches(keep)
        drop_weak.extend(motif_capped)
    if not drop_weak:
        state["approved_hits"] = (
            _rank_hits_by_sense(keep, relation=relation) if keep else []
        )
        return 0
    state["approved_hits"] = _rank_hits_by_sense(keep, relation=relation) if keep else []
    n = 0
    if drop_weak:
        print("** BLAM drop weak: ", drop_weak)
        reason = (
            "below_claim"
            if relation in {"opposite", "contrary"}
            else "below_floor 1"
        )
        n += _park_as_unfollowed(state, drop_weak, reason=reason)
    return n


def _anchor_hits_to_ask(
    hits: list[dict[str, Any]],
    ask: str,
    *,
    probe_query: str = "",
) -> None:
    """
    Re-score hits against the original Ask (research_interest).

    Widen / bear-down retrieve with a *different* Sense query; their raw
    cosine is to that probe, not the Ask. Ranking and elite-merge on probe
    scores clobbers earlier Ask-relative holds and drops them without an aside.
    """
    ask_l = (ask or "").strip()
    if not ask_l or not hits:
        return
    probe_l = (probe_query or "").strip()
    if probe_l and probe_l.lower() == ask_l.lower():
        return
    # Re-score against Ask. Widen/period probes leave their cosine in
    # ``similarity``; that must be replaced, never max'd with Ask — max(old,
    # ask) lets "engagement" 0.49 stick as the displayed Ask % (Gemini catch).
    texts = [
        str(h.get("match_text") or h.get("text") or h.get("full_text") or "")[:480]
        for h in hits
    ]
    try:
        import ml

        tvs = ml.embed(texts).detach().cpu()
        if tvs.ndim == 1:
            tvs = tvs.unsqueeze(0)
        motif_vecs = scriblerus_search.motif_query_embeddings(ask_l)
        if motif_vecs is not None and getattr(motif_vecs, "shape", (0,))[0] > 1:
            sims = scriblerus_search.max_motif_cosine(motif_vecs, tvs)
        else:
            qv = motif_vecs[0] if motif_vecs is not None and motif_vecs.numel() else (
                ml.embed([ask_l])[0].detach().cpu()
            )
            sims = ml.cosine_similarity(qv.unsqueeze(0), tvs)
        for i, h in enumerate(hits):
            old = float(h.get("similarity") or 0)
            if h.get("probe_similarity") is None:
                h["probe_similarity"] = old
            if probe_l:
                h["probe_query"] = probe_l
            h["similarity"] = float(sims[i])
    except Exception as exc:
        print(f"[research_graph] ask re-score skipped: {type(exc).__name__}: {exc}")
        return


def _exact_sense_hit(query: str, hit: dict[str, Any]) -> bool:
    """True when the Ask’s lexical anchor is present in the line (exact token hit)."""
    q = (query or "").strip()
    if not q:
        return False
    text = hit.get("match_text") or hit.get("full_text") or hit.get("text") or ""
    try:
        return scriblerus_search.lexical_match_score(q, str(text)) >= 1.0
    except Exception:
        return False


def _curated_motif_forms(ask: str) -> list[str]:
    """Ask tokens + inflection + hand period synonyms from `_MOTIF_SYNONYMS`."""
    ask0 = _interest_label(ask).strip()
    if not ask0:
        return []
    out: list[str] = []
    seen: set[str] = set()

    def push(form: str) -> None:
        f = (form or "").strip()
        if not f or f.lower() in seen:
            return
        seen.add(f.lower())
        out.append(f)

    for span in re.findall(r"[a-z]+(?:-[a-z]+)?", ask0.lower()):
        # lexical_match_score expands derived forms itself; one entry per word.
        push(span)
        for syn in _MOTIF_SYNONYMS.get(span, ()):
            push(syn)
    return out


def _matched_motif_form(ask: str, hit: dict[str, Any]) -> str:
    """Which Ask token or curated synonym is lexically on the line (else \"\")."""
    ask0 = _interest_label(ask).strip()
    if not ask0:
        return ""
    # Prefer longest blob so Motif buried past a swamp head still claims —
    # stamp then rewrites display onto the Motif sentence.
    texts: list[str] = []
    for key in ("full_text", "text", "match_text"):
        t = str(hit.get(key) or "").strip()
        if t and t not in texts:
            texts.append(t)
    if not texts:
        return ""
    texts.sort(key=len, reverse=True)
    try:
        content = scriblerus_search.content_keyword_spans(ask0)
        person = scriblerus_search.query_is_person_motif(ask0)
        # Multi-word Motifs: adjacent phrase = full exact; both stems anywhere =
        # composed notion (leaden … age). Person Motifs never compose — the
        # name must sit together. A single stem (tribal→tribe) must not stamp
        # exact-claim for \"tribal horde\".
        if len(content) >= 2:
            for text in texts:
                if scriblerus_search.lexical_match_score(ask0, str(text)) >= 1.0:
                    return ask0
            if not person:
                for text in texts:
                    if scriblerus_search.all_content_stems_present(ask0, str(text)):
                        pole = scriblerus_search.rare_motif_pole(content) or content[0]
                        hit["sense_claim"] = "composed"
                        hit["sense_claim_form"] = pole
                        hit["sense_claim_note"] = f"composed · {pole}"
                        return ask0
            return ""
        for text in texts:
            if scriblerus_search.lexical_match_score(ask0, str(text)) >= 1.0:
                return ask0
        for form in _curated_motif_forms(ask0):
            if form.lower() == ask0.lower():
                continue
            for text in texts:
                if scriblerus_search.lexical_match_score(form, str(text)) >= 1.0:
                    return form
    except Exception:
        return ""
    return ""


def _exact_claim_hit(ask: str, hit: dict[str, Any]) -> bool:
    """Claim-worthy lexical hit: Ask token or a curated period synonym of the Ask.

    Probe queries like \"another\" never stamp exact — only the Ask and its
    hand-map synonyms (e.g. automaton → machine).
    """
    return bool(_matched_motif_form(ask, hit))


def _focus_hit_display_to_motif(hit: dict[str, Any], motif: str) -> None:
    """Rewrite text/full_text/match_text onto the Motif sentence (not swamp head).

    Verse / play rows stay seed-sized here — ``_expand_display_poems`` grows
    them to the rhyme unit. Shrinking a couplet back to the Motif line is the
    Quaker amputate bug.
    """
    form = (motif or "").strip()
    if not form:
        return
    table0 = str(hit.get("table") or "")
    if table0 in {"poem_nodes", "play_nodes"}:
        return
    if str((hit.get("display_unit") or {}).get("display_kind") or "") == "verse":
        return
    try:
        blob = max(
            (
                str(hit.get(k) or "").strip()
                for k in ("full_text", "text", "match_text")
            ),
            key=len,
            default="",
        )
        if not blob or scriblerus_search.lexical_match_score(form, blob) < 0.5:
            return
        focused = scriblerus_search.motif_lock_span(
            blob,
            form,
            table=hit.get("table"),
            category=str(hit.get("category") or ""),
        )
        if (
            focused
            and scriblerus_search.lexical_match_score(form, focused) >= 0.5
        ):
            hit["match_text"] = focused
            hit["text"] = focused
            hit["full_text"] = focused
    except Exception:
        return


def _stamp_sense_claim_meta(hit: dict[str, Any], ask: str) -> None:
    """Desk-facing claim note: exact · machine / composed · leaden / probe · …"""
    ask0 = _interest_label(ask).strip()
    prior_claim = str(hit.get("sense_claim") or "")
    if hit.get("dnb_alias_hold") or prior_claim == "dnb_alias":
        probe = str(
            hit.get("sense_claim_form")
            or hit.get("widen_probe")
            or hit.get("probe_query")
            or ""
        ).strip()
        hit["exact_match"] = True
        hit["dnb_alias_hold"] = True
        hit["sense_claim"] = "dnb_alias"
        hit["sense_claim_form"] = probe
        hit["sense_claim_note"] = f"dnb · {probe}" if probe else "dnb alias"
        # DNB alias used to return here on the raw chapter blob — desk showed
        # the swamp head with an exact badge. Focus onto the Motif sentence.
        _focus_hit_display_to_motif(hit, probe)
        return
    form = _matched_motif_form(ask0, hit) if ask0 else ""
    if form:
        hit["exact_match"] = True
        if prior_claim == "composed" or hit.get("sense_claim") == "composed":
            hit["sense_claim"] = "composed"
            pole = str(hit.get("sense_claim_form") or form)
            hit["sense_claim_form"] = pole
            hit["sense_claim_note"] = f"composed · {pole}"
        else:
            hit["sense_claim"] = "exact"
            hit["sense_claim_form"] = form
            hit["sense_claim_note"] = f"exact · {form}"
            _focus_hit_display_to_motif(hit, form)
        return
    probe = str(hit.get("widen_probe") or hit.get("probe_query") or "").strip()
    if probe and float(hit.get("probe_similarity") or 0) >= claim_sim():
        hit["sense_claim"] = "probe"
        hit["sense_claim_form"] = probe
        hit["sense_claim_note"] = f"probe · {probe}"
        return
    if float(hit.get("similarity") or 0) >= claim_sim():
        hit["sense_claim"] = "cosine"
        hit["sense_claim_note"] = "Ask cosine"
        return
    hit.pop("sense_claim", None)
    hit.pop("sense_claim_form", None)
    hit.pop("sense_claim_note", None)


def _shortlist_probe_fanout(
    candidates: list[dict[str, Any]],
    probe: str,
    limit: int,
    relation: str,
) -> list[dict[str, Any]]:
    """
    Desk shortlist for a sterile-Ask widen: rank by *probe* fitness.

    Ask-cosine ranking after re-anchor was keeping one lucky row and parking the
    rest of a solid period retrieve into Not followed.
    """
    if not candidates:
        return []
    rel = (relation or "similar").lower()
    probe_q = (probe or "").strip()
    ranked = sorted(
        candidates,
        key=lambda h: (
            1
            if (
                rel == "similar"
                and probe_q
                and (
                    _exact_claim_hit(probe_q, h)
                    or _exact_sense_hit(probe_q, h)
                )
            )
            else 0,
            float(h.get("probe_similarity") or h.get("similarity") or 0),
        ),
        reverse=True,
    )
    desk_n = max(int(limit), 1)
    desk = scriblerus_search.diversify_by_source(
        ranked,
        desk_n,
        max_share=0.30,
        min_cap=2,
    )
    if rel != "similar" or not probe_q:
        return desk
    exacts = [
        h
        for h in ranked
        if _exact_claim_hit(probe_q, h) or _exact_sense_hit(probe_q, h)
    ]
    picked: list[dict[str, Any]] = []
    seen: set[tuple[Any, Any]] = set()
    for h in desk:
        key = _hit_key(h)
        if key in seen:
            continue
        seen.add(key)
        picked.append(h)
    if exacts:
        overflow_cap = max(desk_n * 3, len(exacts))
        fair_exacts = scriblerus_search.diversify_by_source(
            exacts,
            overflow_cap,
            max_share=0.40,
            min_cap=2,
        )
        for h in fair_exacts + exacts:
            key = _hit_key(h)
            if key in seen:
                continue
            seen.add(key)
            picked.append(h)
    return picked


def _shortlist_with_exacts(
    candidates: list[dict[str, Any]],
    query: str,
    limit: int,
    relation: str,
) -> list[dict[str, Any]]:
    """
    Desk shortlist by Sense fitness.

    On Similar, exact Ask/motif hits may expand past ``limit``. Contrary and
    Orthogonal keep fitness order only — lexical presence of the Ask is not a
    claim there (it often marks the pole you are turning away from). Similar
    keeps the strongest Ask scores rather than replacing them with weaker
    hits for source diversity.
    """
    if not candidates:
        return []
    rel = (relation or "similar").lower()
    for h in candidates:
        # Recompute Ask Motif exact. Keep any DNB alias hold (institution /
        # proper-name Motif from the resolver) — not sticky widen glue.
        ask_exact = _exact_claim_hit(query, h) if rel == "similar" else False
        dnb_hold = bool(h.get("dnb_alias_hold"))
        h["exact_match"] = bool(ask_exact or dnb_hold) if rel == "similar" else False
        if rel == "similar":
            if dnb_hold and not ask_exact:
                probe = str(h.get("widen_probe") or h.get("probe_query") or "").strip()
                h["exact_surface"] = True
                h["sense_claim"] = "dnb_alias"
                h["sense_claim_form"] = probe or h.get("sense_claim_form")
                h["sense_claim_note"] = f"dnb · {probe}" if probe else "dnb alias"
            else:
                _stamp_exact_surface(query, h)
    ranked = _rank_hits_by_sense(candidates, relation=rel)
    desk_n = max(int(limit), 1)
    if rel in {"opposite", "contrary"}:
        # One search keeps every path's bar-clearing lines, not a second Ask.
        # The heap is the pool of possible keeps; the shortlist must not cut it again.
        desk_n = max(desk_n, _CONTRARY_HEAP)
        # Round-robin evidenced Motif poles first so one antonym (land) cannot
        # fill the desk; concept-near lines without evidence fall behind.
        poles = [
            h for h in ranked
            if h.get("contrary_via") == "antithesis_probe"
            # and _contrary_tier_rank(h) >= _CONTRARY_TIER_RANK["plausible"]
            # and _contrary_tier_rank(h) >= 2
        ]
        poles = poles + _each_pole_best_contrary(ranked, poles)
        pole_keys = {_hit_key(h) for h in poles}
        geometric = [h for h in ranked if _hit_key(h) not in pole_keys]
        if poles:
            picked_poles = _pick_antithesis_holds(poles, desk_n)
            seen = {_hit_key(h) for h in picked_poles}
            desk = list(picked_poles)
            for h in geometric + ranked:
                if len(desk) >= desk_n:
                    break
                k = _hit_key(h)
                if k in seen:
                    continue
                seen.add(k)
                desk.append(h)
            return _rank_hits_by_sense(desk[:desk_n], relation=rel)
    desk = (
        ranked[:desk_n]
        if rel == "similar"
        else scriblerus_search.diversify_by_source(
            ranked, desk_n, max_share=0.30, min_cap=2
        )
    )
    if rel != "similar":
        return _rank_hits_by_sense(desk, relation=rel)

    exacts = [h for h in ranked if h.get("exact_match")]
    picked: list[dict[str, Any]] = []
    seen: set[tuple[Any, Any]] = set()
    for h in desk:
        key = _hit_key(h)
        if key in seen:
            continue
        seen.add(key)
        picked.append(h)
    # Overflow exacts: keep all, but interleave sources (not Iliad-id order).
    if exacts:
        overflow_cap = max(desk_n * 3, len(exacts))
        fair_exacts = scriblerus_search.diversify_by_source(
            exacts,
            overflow_cap,
            max_share=0.40,
            min_cap=2,
        )
        for h in fair_exacts:
            key = _hit_key(h)
            if key in seen:
                continue
            seen.add(key)
            picked.append(h)
        for h in exacts:
            key = _hit_key(h)
            if key in seen:
                continue
            seen.add(key)
            picked.append(h)
    return _rank_hits_by_sense(picked, relation=rel)


def _sense_floor(state: ResearchState) -> float:
    """Later synonym passes accept slightly weaker Sense SLM (gte-small) neighbors."""
    loops = int(state.get("loop_count") or 0)
    return max(0.22, RESEARCH_RANGE_MIN - 0.03 * loops)


def _sense_scan_phase(table: str) -> str:
    """Map Sense corpus table → live desk strip segment (not a graph node)."""
    return {
        "poem_nodes": "search",
        "play_nodes": "search_plays",
        "short_general_nodes": "search_short",
        "chapter_prose_nodes": "search_prose",
        "general_nodes": "search_prose",
    }.get((table or "").strip(), "search")

def _antithesis_line_quality(hit: dict[str, Any]) -> tuple[int, int, int]:
    """Prefer couplet / poem motif poles over long prose “substance of…” dumps."""
    text = str(hit.get("match_text") or hit.get("text") or hit.get("full_text") or "")
    table = str(hit.get("table") or "")
    n = len(text)
    coupletish = 1 if ("\n" in text and n <= 240) else 0
    # poem_nodes only — short_general often holds prose notes.
    poem = 1 if table == "poem_nodes" else 0
    compact = 1 if n <= 280 else 0
    return (coupletish, poem, compact)


def _contrary_tier_rank(h: dict[str, Any]) -> int:
    return _CONTRARY_TIER_RANK.get(_evaluate_contrary_hit(h)["tier"], 0)


def _contrary_reading_sort(hit: dict[str, Any]) -> tuple:
    """Hyphenated pole word first (paper-credit), then the usual verse rank.

    Lowest Ask cosine alone buries that line under every other "paper".
    """
    concept = _concept_of_hit(hit)
    text = str(hit.get("match_text") or hit.get("text") or hit.get("full_text") or "")
    compound = 0
    if concept and re.search(
        rf"(?i)(?<![A-Za-z]){re.escape(concept)}-",
        text,
    ):
        compound = 1
    return (compound,) + _antithesis_sort_key(hit)


def _antithesis_sort_key(h: dict[str, Any]) -> tuple:
    """Within a motif pole: evidence tier, verse, stronger Ask antithesis, probe."""
    q = _antithesis_line_quality(h)
    return (
        _contrary_tier_rank(h),
        q[0],
        q[1],
        q[2],
        _goodness(float(h.get("similarity") or 0), "opposite"),
        float(h.get("probe_similarity") or 0),
    )


def _concept_of_hit(hit: dict[str, Any]) -> str:
    concepts = hit.get("contrary_concepts") or []
    if concepts and str(concepts[0]).strip():
        return str(concepts[0]).strip().lower()
    return str(
        hit.get("probe_query") or hit.get("contrary_concept") or ""
    ).strip().lower()


def _each_pole_best_contrary(
    hits: list[dict[str, Any]],
    already: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """One best Ask-contrary line from each pole that has no evidenced hold yet.

    Lower Ask cosine is more contrary. A pole is not dropped because its best
    line is only near the concept, so long as that line is under the ask bar.
    """
    covered = {_concept_of_hit(h) for h in already if _concept_of_hit(h)}
    best: dict[str, dict[str, Any]] = {}
    for h in hits:
        if h.get("contrary_via") != "antithesis_probe":
            continue
        sim = float(h.get("similarity") or 0)
        if sim >= float(RESEARCH_ANTITHESIS_ASK_MAX):
            continue
        key = _concept_of_hit(h)
        if not key or key in covered:
            continue
        cur = best.get(key)
        if cur is None or sim < float(cur.get("similarity") or 0):
            best[key] = h
    return list(best.values())


def _pick_antithesis_holds(
    poles: list[dict[str, Any]], limit: int
) -> list[dict[str, Any]]:
    """Per-pole quota then round-robin — land cannot erase substance couplets.

    Also caps each probe so one corpus-dominant Motif (lexical Chaos@1.0)
    cannot fill the whole desk when other poles are thin.
    """
    if not poles or limit <= 0:
        return []

    by_probe: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for h in poles:
        pq = str(h.get("probe_query") or h.get("widen_probe") or "").strip() or "_"
        if pq not in by_probe:
            by_probe[pq] = []
            order.append(pq)
        by_probe[pq].append(h)
    for pq in order:
        by_probe[pq].sort(key=_antithesis_sort_key, reverse=True)

    # Several poles share the desk (land must not erase substance). One pole
    # keeps its exact lines: every "improvement" is the contrary, not three.
    if len(order) == 1:
        per_cap = max(1, limit)
    else:
        per_cap = min(3, max(2, (limit + len(order) - 1) // len(order)))
    counts: dict[str, int] = {pq: 0 for pq in order}

    def _concept_key(hit: dict[str, Any], pq: str) -> str:
        concepts = hit.get("contrary_concepts") or []
        if concepts and str(concepts[0]).strip():
            return str(concepts[0]).strip().lower()
        return pq.lower()

    # Session cap is per opposing concept, shared by that concept's cue probes.
    concept_cap: dict[str, int] = {}
    for pq in order:
        for h in by_probe[pq]:
            raw_cap = h.get("contrary_path_cap")
            if raw_cap is None:
                continue
            try:
                concept_cap[_concept_key(h, pq)] = max(1, min(8, int(raw_cap)))
            except (TypeError, ValueError):
                continue
            break
    concept_counts: dict[str, int] = {}
    picked: list[dict[str, Any]] = []
    seen: set[tuple[Any, Any]] = set()
    # Round-robin: with lexical Motif lock + Ask-antithesis sort, the Club
    # couplet is usually #1 in its pole bucket (envy before massy substance).
    while len(picked) < limit:
        progressed = False
        for pq in order:
            if counts[pq] >= per_cap:
                continue
            bucket = by_probe.get(pq) or []
            # print("FOR COUNT OF ", pq, " >> ", "MATCH TEXT", [b["source"] for b in bucket], "SIMILARITY: ", [b["similarity"] for b in bucket])
            while bucket:
                h = bucket.pop(0)
                concept = _concept_key(h, pq)
                if concept in concept_cap and concept_counts.get(concept, 0) >= concept_cap[concept]:
                    print("TEST CONCEPT ** !!! ", concept)
                    continue
                key = _hit_key(h)
                if key in seen:
                    continue
                seen.add(key)
                picked.append(h)
                counts[pq] += 1
                concept_counts[concept] = concept_counts.get(concept, 0) + 1
                progressed = True
                break
            if len(picked) >= limit:
                break
        if not progressed:
            break
    return picked


def _goodness(sim: float, relation: str) -> float:
    if relation == "opposite":
        return -sim
    if relation == "orthogonal":
        return -abs(sim)
    return sim

def _contrary_combination_hits(hit: dict[str, Any]) -> int:
    """How many tagged poles actually appear as evidence in the line.

    A characteristic inversion is a combination of reversed traits, not
    one incidental word. Mutates nothing on ``hit``.
    """
    concepts = [
        str(c) for c in (hit.get("contrary_concepts") or []) if str(c).strip()
    ]
    if len(concepts) < 2:
        return 0
    n = 0
    for concept in concepts:
        probe = dict(hit)
        probe["contrary_concepts"] = [concept]
        probe.pop("contrary_tier", None)
        probe.pop("contrary_evidence", None)
        verdict = _evaluate_contrary_hit(probe)
        # if verdict["tier"] in {"strong", "plausible"} and verdict.get("evidence"):
        if verdict["tier"] in {"strong"} and verdict.get("evidence"):
            n += 1
    return n


def _pole_bound_to_other_object(hit: dict[str, Any]) -> bool:
    """True when the pole word is applied to some other object, not set against the Ask.

    "Conformity to the order of providence" contains an antonym of contrast
    and uses it for providence. That is not a contrary of contrast.
    """
    concepts = [
        str(c) for c in (hit.get("contrary_concepts") or []) if str(c).strip()
    ] or [str(hit.get("contrary_concept") or hit.get("probe_query") or "").strip()]
    words = [w for c in concepts for w in _evidence_tokens(c)]
    if len(words) != 1:
        return False
    pole = words[0]
    ask_stems = {
        _stem_bucket(t) for t in _evidence_tokens(str(hit.get("contrary_target") or ""))
    }
    body = str(hit.get("match_text") or hit.get("text") or hit.get("full_text") or "")
    match = re.search(
        rf"\b{re.escape(pole)}\b\s+(?:to|unto|of|with|towards|toward)\b(.+)",
        body,
        flags=re.I,
    )
    if not match:
        return False
    rest_stems = {_stem_bucket(t) for t in _evidence_tokens(match.group(1))}
    return not (rest_stems & ask_stems)


def _keep_needs_two_evidence(hit: dict[str, Any]) -> bool:
    """True when one quoted pole word is not enough to hold the line.

    One word holds only for a verified direct sense-antonym
    (``contrary_one_word_ok``): clay, build, paper. A noun stamp, a missing
    kind, or a side trait (idle, bustle, open) does not. A present participle
    tagged as a verb (standing) still needs two words.
    """
    if not hit.get("contrary_one_word_ok"):
        return True
    if hit.get("contrary_pole_kind") != "direct":
        return True
    concepts = [
        str(c) for c in (hit.get("contrary_concepts") or []) if str(c).strip()
    ] or [str(hit.get("contrary_concept") or hit.get("probe_query") or "").strip()]
    for concept in concepts:
        tokens = _evidence_tokens(concept)
        if len(tokens) == 1:
            w = tokens[0]
            if w.endswith("ing") and len(w) >= 6:
                return True
    return False


def _hit_names_pole_compound(hit: dict[str, Any]) -> bool:
    """True when a two-word pole is written as a hyphen compound on the line."""
    body = str(hit.get("match_text") or hit.get("text") or hit.get("full_text") or "")
    concepts = [
        str(c) for c in (hit.get("contrary_concepts") or []) if str(c).strip()
    ] or [str(hit.get("contrary_concept") or hit.get("probe_query") or "").strip()]
    return any(
        scriblerus_search.phrase_named_by_hyphen_compound(c, body) for c in concepts if c
    )


def _contrary_phrase_fragment(hit: dict[str, Any]) -> bool:
    """True when the line uses one word of a multi-word pole and not the rest."""
    concepts = [
        str(c) for c in (hit.get("contrary_concepts") or []) if str(c).strip()
    ] or [str(hit.get("contrary_concept") or hit.get("probe_query") or "").strip()]
    text_stems = {
        _stem_bucket(t)
        for t in _evidence_tokens(
            str(hit.get("match_text") or hit.get("text") or hit.get("full_text") or "")
        )
    }
    for concept in concepts:
        heads = [_stem_bucket(w) for w in _evidence_tokens(concept)]
        if len(heads) < 2:
            continue
        present = [h for h in heads if h in text_stems]
        if present and len(present) < len(heads):
            body = str(
                hit.get("match_text") or hit.get("text") or hit.get("full_text") or ""
            )
            if scriblerus_search.phrase_named_by_hyphen_compound(concept, body):
                continue
            return True
    return False


def _keep_is_only_ask_cousins(hit: dict[str, Any]) -> bool:
    """True when the line's only pole words are same-kind neighbors of the Ask."""
    cousin = set(hit.get("contrary_ask_cousin_stems") or [])
    if not cousin:
        return False
    target = str(hit.get("contrary_target") or "")
    concepts = [
        str(c) for c in (hit.get("contrary_concepts") or []) if str(c).strip()
    ] or [str(hit.get("contrary_concept") or hit.get("probe_query") or "").strip()]
    if any(_pole_repeats_ask(target, c) for c in concepts):
        return False
    text_stems = {
        _stem_bucket(t)
        for t in _evidence_tokens(
            str(hit.get("match_text") or hit.get("text") or hit.get("full_text") or "")
        )
    }
    if not (text_stems & cousin):
        return False
    cue_map = hit.get("contrary_cue_map") or {}
    for concept in concepts:
        heads = {_stem_bucket(w) for w in _evidence_tokens(concept)} - cousin
        cues = cue_map.get(concept.lower())
        if cues is None and concept == concepts[0]:
            cues = hit.get("contrary_cues") or []
        cue_stems = {_stem_bucket(c) for c in (cues or [])} - cousin
        if (heads | cue_stems) & text_stems:
            return False
    return True


def _measure_ask_cousin_stems(ask: str, words: list[str]) -> set[str]:
    """Content stems Sense SLM (gte-small) places with the Ask (same kind, not an opposite)."""
    key = _interest_label(ask).strip().lower()
    if not key:
        return set()
    known = _ask_cousin_checked.setdefault(key, set())
    stems = _ask_cousin_stem_cache.setdefault(key, set())
    uniq: list[str] = []
    for raw in words:
        for tok in _evidence_tokens(str(raw)):
            if tok in known:
                continue
            known.add(tok)
            uniq.append(tok)
    if uniq:
        try:
            import torch

            import ml

            vecs = ml.embed([key] + uniq)
            q = vecs[0]
            for i, tok in enumerate(uniq):
                sim = float(
                    ml.cosine_similarity(
                        q.unsqueeze(0), vecs[i + 1].unsqueeze(0)
                    ).item()
                )
                if sim >= float(_CONTRARY_COUSIN_MIN_SIM):
                    stems.add(_stem_bucket(tok))
        except Exception:
            pass
    return set(stems)


_ask_cousin_stem_cache: dict[str, set[str]] = {}
_ask_cousin_checked: dict[str, set[str]] = {}


def _contrary_vetted_stems(ask: str, state: "ResearchState | None") -> set[str]:
    """Stems of vetted antithesis poles (and their cues). Not ask-cousins."""
    stems: set[str] = set()
    key = _interest_label(ask).strip().lower()
    records = list((state or {}).get("_contrary_concepts") or [])
    if not records and key:
        records = list((_contrary_concept_meta.get(key) or {}).values())
    for rec in records:
        for raw in [rec.get("concept"), *(rec.get("cues") or [])]:
            for tok in _evidence_tokens(str(raw or "")):
                stems.add(_stem_bucket(tok))
    return stems


def _retarget_contrary_keeps(
    state: "ResearchState",
    hits: list[dict[str, Any]],
    ask: str,
) -> None:
    """A keep retrieved via a cousin can still hold on a vetted pole it names."""
    records = [
        r
        for r in (state.get("_contrary_concepts") or [])
        if str(r.get("concept") or "").strip()
    ]
    allow = _contrary_vetted_stems(ask, state)
    for hit in hits:
        if not hit.get("contrary_read"):
            continue
        stems = set(hit.get("contrary_ask_cousin_stems") or [])
        if stems & allow:
            hit["contrary_ask_cousin_stems"] = stems - allow
        for rec in records:
            concept = str(rec.get("concept") or "").strip()
            if not concept:
                continue
            probe = dict(hit)
            probe["contrary_concepts"] = [concept]
            probe["contrary_cue_map"] = {
                concept.lower(): list(rec.get("cues") or [])
            }
            probe.pop("contrary_tier", None)
            probe.pop("contrary_evidence", None)
            verdict = _evaluate_contrary_hit(probe)
            print(BRIGHT_BLUE, "*** HIT!! ", hit.get("match_text"), RESET) 
            print(BRIGHT_CYAN,  "VERDICT!!! ", verdict, RESET)
            # if verdict["tier"] not in {"strong", "plausible"} or not verdict.get(
            #     "evidence"
            # ):
            if verdict["tier"] not in {"strong"} or not verdict.get(
                "evidence"
            ):
                continue
            _tag_contrary_concept(
                hit,
                concept,
                record=rec,
                probe_sim=float(hit.get("probe_similarity") or 0),
                ask=ask,
            )
            hit["contrary_via"] = "antithesis_probe"


def _tag_contrary_concept(
    hit: dict[str, Any],
    concept: str,
    *,
    record: dict[str, Any],
    probe_sim: float,
    ask: str,
) -> None:
    """Record that ``concept`` retrieved ``hit`` (a passage may serve several)."""
    concepts = hit.setdefault("contrary_concepts", [])
    if concept not in concepts:
        concepts.append(concept)
    hit.setdefault("contrary_cue_map", {})[concept.lower()] = list(record.get("cues") or [])
    hit.setdefault("contrary_target", ask)
    # print(GREEN, "HIT >>> ", hit.get("text", ""), RESET) 
    # print(YELLOW, "concept: ", concept, RESET)
    # print(BRIGHT_MAGENTA, "display unit: ", hit.get("display_unit", ""))
    # print(GREEN, "source: ", hit.get("source", ""), "category: ", hit.get("category", ""), RESET) 
 
    cousins = _ask_cousin_stem_cache.get(_interest_label(ask).strip().lower())
    if cousins:
        hit["contrary_ask_cousin_stems"] = set(cousins)
    best = hit.get("probe_similarity")
    if hit.get("contrary_via") != "antithesis_probe" or best is None or probe_sim > float(best):
        hit["contrary_via"] = "antithesis_probe"
        hit["probe_query"] = concept
        hit["widen_probe"] = concept
        hit["probe_similarity"] = probe_sim
        hit["contrary_relation"] = str(record.get("relation") or "unspecified")
        # hit["contrary_pole_kind"] = (
        #     "direct" if record.get("via") == "direct" else "characteristic"
        # )
        hit["contrary_pole_kind"] = (
            "direct" if record.get("via") == "direct" else "characteristic"
        )
        # hit["contrary_one_word_ok"] = bool(record.get("one_word_ok"))
        hit["contrary_one_word_ok"] = True
        hit["contrary_pole_pos"] = str(record.get("pos") or "")
        hit["contrary_sense"] = str(record.get("sense") or "")
        hit["contrary_rationale"] = str(record.get("rationale") or "")
        hit["contrary_origin"] = str(record.get("origin") or "")
    # print(YELLOW, "HIT >>> ", hit.get("match_text"), RESET)

def _trim_contrary_heap(
    staged: list[tuple],
    cap: int,
) -> list[tuple]:
    """Keep the strongest probe rows across every contrary path.

    The first field is the probe similarity. Order of the survivors stays
    the order they were found, so a later concept can still merge onto an
    earlier passage.
    """
    if cap <= 0 or len(staged) <= cap:
        return list(staged)

    def _rank(pair: tuple[int, tuple]) -> tuple:
        index, row = pair
        item = row[1] if len(row) > 1 and isinstance(row[1], dict) else {}
        poem = 1 if str(item.get("table") or "") == "poem_nodes" else 0
        # Verse keeps its seat when prose ties it on the probe score.
        return (poem, row[0], -index)

    ranked = sorted(
        enumerate(staged),
        key=_rank,
        reverse=True,
    )
    keep = {index for index, _row in ranked[:cap]}
    return [row for index, row in enumerate(staged) if index in keep]


def _retrieve_contrary_concept_hits(
    db,
    state: ResearchState,
    poles: list[str],
    *,
    ask: str,
    raw_limit: int,
    known_keys: set[tuple[Any, Any]],
    known_texts: set[str],
    existing: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Sense SLM (gte-small) + lexical retrieve per opposing concept.

    Searches the concept word only. Cue words stay on the record so a line
    can be scored for evidence; they are not issued as queries. Returns new
    items only,
    one per passage. A passage retrieved by several concepts — or already
    present from the Ask retrieve — keeps every retrieving concept on
    ``contrary_concepts`` instead of duplicating. ``similarity`` holds the
    best probe cosine until the caller re-anchors to the Ask.
    """
    records = {
        str(r.get("concept") or "").lower(): r
        for r in (state.get("_contrary_concepts") or [])
    }
    # Neighbor poles (moth) can appear in a line without being the opposition.
    # Vetted pole words must not be measured as ask-cousins: Sense SLM (gte-small) puts
    # war near peace, but those words ARE the hold.
    cousin_words = list(state.get("_contrary_neighbor_poles") or [])
    for rec in records.values():
        cousin_words.extend(list(rec.get("cues") or []))
    _measure_ask_cousin_stems(ask, cousin_words)
    by_fp: dict[str, dict[str, Any]] = {}
    for c in existing:
        fp = _text_fingerprint(c)
        if fp:
            by_fp.setdefault(fp, c)
    by_key: dict[tuple[Any, Any], dict[str, Any]] = {}
    staged: list[tuple[float, dict[str, Any], str, dict[str, Any]]] = []
    # One scan per distinct probe string; poles that share a probe reuse it.
    probe_hits: dict[str, list[dict[str, Any]]] = state.setdefault(
        "_contrary_probe_cache", {}
    )
    print("JEEEESH POLES ", poles)
    add_to_poles=[]
    fork_done: set = state.setdefault("_contrary_fork_done", set())
    for concept in poles:
        if concept.lower() in fork_done:
            continue
        fork_done.add(concept.lower())
        period_forks_test = _untried_period_forks(state, concept)
        add_to_poles += period_forks_test
        add_to_poles = list(dict.fromkeys(add_to_poles))
    poles += add_to_poles
    poles = list(dict.fromkeys(poles))
    for concept in poles:
        record = records.get(concept.lower()) or _contrary_concept_record(ask, concept)
        # period_forks_test = _untried_period_forks(state, ask_q)
        # record += period_forks_test
        # Search the contrary word itself. Cue words are evidence on a line
        # already found — not a second query. A cue such as a habit of the
        # pole ("breastfeeding" for mammal) is a tangent, not a contrary.
        probes = _contrary_queries_for_pole(ask, concept, record)
        for probe in probes:
            label = (
                f"Probing opposing concept “{concept}”…"
                if probe == concept
                else f"“{probe}” for the sense of “{concept}”…"
            )
            state["preview"] = label
            _emit_custom_progress(state, step="contrary-antithesis", partial=False)
            probe_key = probe.strip().lower()
            if probe_key not in probe_hits:
                probe_hits[probe_key] = list(
                    scriblerus_search.search_literature(
                        db,
                        query=probe,
                        sources=state.get("sources") or None,
                        works=state.get("works") or None,
                        # The shared heap is the candidate pool. Ask-distance is applied
                        # later; it does not decide which concept lines survive the scan.
                        limit=min(raw_limit, 40),
                        retain=_CONTRARY_HEAP,
                        enrich_results=False,
                        relation="similar",
                        min_similarity=NEIGHBOR_PROBE_MIN,
                        # Neighbors stay in the scan so a later concept can compete for
                        # a heap slot. A line still has to write the pole to be returned.
                        name_lock=False,
                        lexical_strict=False,
                        inject_lexical=True,
                    )
                )
            for hit in probe_hits[probe_key]:
                item = _sense_item(hit, channel="sense", role="probe")
                body = str(
                    item.get("match_text") or item.get("text") or item.get("full_text") or ""
                )
                # Vector neighbors of "similarity" are not that pole unless
                # the line writes it. "resembles" is the resemble pole.
                if not _line_names_concept(concept, body) and not _line_names_concept(
                    probe, body
                ):
                    continue
                if _is_known_hit(item, known_keys, known_texts):
                    continue
                probe_sim = float(item.get("similarity") or 0)
                staged.append((probe_sim, item, concept, record))
    new_items: list[dict[str, Any]] = []
    for probe_sim, item, concept, record in _trim_contrary_heap(staged, _CONTRARY_HEAP):
        fp = _text_fingerprint(item)
        prior = (by_fp.get(fp) if fp else None) or by_key.get(_hit_key(item))
        cap = _contrary_path_cap(state, concept, str(record.get("sense") or ""))
        if prior is not None:
            _tag_contrary_concept(
                prior, concept, record=record, probe_sim=probe_sim, ask=ask
            )
            if cap is not None:
                prior["contrary_path_cap"] = cap
            continue
        _tag_contrary_concept(
            item, concept, record=record, probe_sim=probe_sim, ask=ask
        )
        if cap is not None:
            item["contrary_path_cap"] = cap
        if fp:
            by_fp[fp] = item
        by_key[_hit_key(item)] = item
        new_items.append(item)
    if db is not None and new_items:
        enriched = scriblerus_search.enrich_results_with_sentence_context(
            db, new_items, query=ask
        )
        for item, done in zip(new_items, enriched):
            item["text"] = done.get("text") or item.get("text")
            item["full_text"] = done.get("full_text") or item.get("full_text")
            item["match_text"] = done.get("match_text") or item.get("match_text")
            if done.get("display_unit"):
                item["display_unit"] = done["display_unit"]
            if done.get("work_title"):
                item["work_title"] = done["work_title"]
    return new_items


_CONTRARY_READ_PROMPT = (
    "You read a few archive lines for one Contrary search. "
    "Each line is tagged with the opposing word that retrieved it. "
    "A line passes only when that opposing word is in the line and used as the other value, "
    "or the line already shows that opposition in two of its cue words, "
    "or the line combines two reversed characteristics of the target. "
    "A single incidental word that does not reverse the target does not pass. "
    "A line with none of the opposing word does not pass. "
    "A line that restates the target does not pass. "
    "A contrast between two kinds of the target does not pass. "
    "A word that only shares a stem with that opposing word, and means something else, does not pass. "
    "The pole word in another sense does not pass. "
    "The pole word applied to some other object does not pass "
    "(conformity to providence is not the opposite of the target). "
    "A contrast the line already makes on some other pair does not pass. "
    "Keep every line that passes. One line is not the quota. "
    "JSON only: {\"keep\":[the line numbers that pass]}."
)
_CONTRARY_READ_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"keep": {"type": "array", "items": {"type": "integer"}}},
    "required": ["keep"],
}


def _contrary_lines_for_reading(
    candidates: list[dict[str, Any]], *, limit: int = 16
) -> list[dict[str, Any]]:
    """Pole-word lines first, round-robin across poles.

    One pole's lexical flood (every "clay") must not fill the window and
    leave the next pole unread.
    """
    pole_lines: list[dict[str, Any]] = []
    other_lines: list[dict[str, Any]] = []
    from text_clean import is_editor_prose_in_verse

    for hit in candidates:
        if hit.get("contrary_via") != "antithesis_probe":
            continue
        body = str(hit.get("match_text") or hit.get("text") or hit.get("full_text") or "")
        if is_editor_prose_in_verse(body):
            continue
        verdict = _evaluate_contrary_hit(hit)
        if verdict["tier"] == "strong" and verdict.get("evidence"):
            pole_lines.append(hit)
        else:
            other_lines.append(hit)
    buckets: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for hit in pole_lines:
        key = _concept_of_hit(hit) or "_"
        if key not in buckets:
            buckets[key] = []
            order.append(key)
        buckets[key].append(hit)
    for key in order:
        buckets[key].sort(key=_contrary_reading_sort, reverse=True)
    mixed: list[dict[str, Any]] = []
    while any(buckets[k] for k in order):
        for key in order:
            if buckets[key]:
                mixed.append(buckets[key].pop(0))
    pool: list[dict[str, Any]] = []
    seen: set[str] = set()
    for hit in mixed + other_lines:
        text = " ".join(
            str(hit.get("match_text") or hit.get("text") or hit.get("full_text") or "").split()
        )
        if not text:
            continue
        key = text.lower()[:180]
        if key in seen:
            continue
        seen.add(key)
        pool.append(hit)
        if len(pool) >= limit:
            break
    return pool


def _read_contrary_lines(
    db,
    state: ResearchState,
    ask: str,
    candidates: list[dict[str, Any]],
) -> None:
    """Read each pole's lines. A keep is the retain bar."""
    if _ollama_preflight() != "ok":
        return
    senses = []
    anchor = ""
    for rec in state.get("_contrary_concepts") or []:
        concept = str(rec.get("concept") or "").strip()
        sense = str(rec.get("sense") or "").strip()
        if sense and sense not in senses:
            senses.append(sense)
        if concept and _pole_repeats_ask(ask, concept):
            anchor = concept
    read_keys: set = state.setdefault("_contrary_read_keys", set())
    unread = [h for h in candidates if _hit_key(h) not in read_keys]
    pool = _contrary_lines_for_reading(unread, limit=16)
    if not pool:
        return
    read_keys.update(_hit_key(h) for h in pool)
    trait = "; ".join(senses)[:100] or "the target's primary characteristic"
    present = {_hit_key(h) for h in candidates}
    # Two windows. The second is the poles that did not fit in the first.
    for start in (0, 8):
        shown = pool[start : start + 8]
        if not shown:
            break
        numbered = "\n".join(
            f"{i}. via {_concept_of_hit(h) or 'pole'}: "
            + " ".join(
                str(h.get("match_text") or h.get("text") or h.get("full_text") or "").split()
            )[:100]
            for i, h in enumerate(shown)
        )
        raw = _chat(
            _CONTRARY_READ_PROMPT,
            f"Target: {ask}\nCharacteristic: {trait}\nLines:\n{numbered}",
            json_mode=True,
            json_schema=_CONTRARY_READ_SCHEMA,
            timeout=_OLLAMA_CONCEPT_TIMEOUT,
            temperature=0.0,
            num_predict=80,
            num_ctx=_OLLAMA_DEFAULT_NUM_CTX,
        )
        data = _parse_json(raw)
        keep = data.get("keep") if isinstance(data, dict) else None
        if not isinstance(keep, list):
            continue
        for i in keep:
            if not isinstance(i, int) or not 0 <= i < len(shown):
                continue
            hit = shown[i]
            hit["contrary_read"] = True
            body = str(hit.get("match_text") or hit.get("text") or hit.get("full_text") or "")
            cousins = _measure_ask_cousin_stems(ask, _evidence_tokens(body))
            cousins -= _contrary_vetted_stems(ask, state)
            if cousins:
                prev = set(hit.get("contrary_ask_cousin_stems") or [])
                hit["contrary_ask_cousin_stems"] = prev | cousins
            hit["contrary_via"] = hit.get("contrary_via") or "antithesis_probe"
            if anchor and not hit.get("contrary_concept"):
                hit["contrary_concept"] = anchor
                hit["contrary_concepts"] = hit.get("contrary_concepts") or [anchor]
            if _hit_key(hit) not in present:
                candidates.append(hit)
                present.add(_hit_key(hit))
    _retarget_contrary_keeps(state, candidates, ask)


def expand_morphological_variants(word: str) -> list[str]:
    """
    Algorithmic suffix expansion to bridge morphological and part-of-speech gaps.
    Ensures both noun and adjective forms populate the probe matrix without manual mapping.

    Does **not** bridge Active ↔ Activity (-ive/-ity). Those are distinct Motifs
    (EoM moving principle vs Gulliver agility); conflating them poisons probes.
    """
    w_lower = word.lower().strip()
    variants = [w_lower]

    # Quality noun ↔ adjective (-ability ↔ -able)
    if w_lower.endswith("ability"):
        base = w_lower[:-7]
        variants.extend([f"{base}able", f"{base}ably"])
    elif w_lower.endswith("able"):
        base = w_lower[:-4]
        variants.extend([f"{base}ability", f"{base}abilities"])

    # Quality noun ↔ adjective (-fulness ↔ -ful)
    elif w_lower.endswith("fulness"):
        base = w_lower[:-7]
        variants.extend([f"{base}ful", f"{base}fully"])
    elif w_lower.endswith("ful"):
        base = w_lower[:-3]
        variants.extend([f"{base}fulness", f"{base}fully"])

    return list(set(variants))

def _verified_similar_period_forks(ask: str, forks: list[str]) -> list[str]:
    if not forks:
        return []

    raw = _chat(
        _SIMILAR_PERIOD_VERIFY_PROMPT,
        json.dumps({"target": ask, "terms": forks}),
        json_mode=True,
        timeout=_OLLAMA_INVENT_TIMEOUT,
        num_predict=max(_OLLAMA_INVENT_NUM_PREDICT, 256),
        num_ctx=_OLLAMA_INVENT_NUM_CTX,
    )
    data = _parse_json(raw)
    verdicts = data.get("verdicts") if isinstance(data, dict) else None
    if not isinstance(verdicts, list):
        _logger.warning("Period synonym verification returned no valid verdicts for %r", ask)
        return []
    
    # # 1. Grab the raw strings that natively passed your strict prompt verification rules
    # raw_accepted = [
    #     str(row.get("term") or "").strip().lower()
    #     for row in verdicts
    #     if isinstance(row, dict) and row.get("same_meaning") is True
    # ]
    
    # # 2. Algorithmic Suffix Expansion Pass:
    # # Run every verified string through the morphological gate to bridge the part-of-speech gaps
    # accepted_expanded = []
    # for term in raw_accepted:
    #     if term:
    #         accepted_expanded.extend(expand_morphological_variants(term))
            
    # # 3. Commit the expanded array back into your casefolded matching set
    # accepted = {str(word).strip().casefold() for word in accepted_expanded}
    
    # # 4. Your original, clean filtering loop executes smoothly over the expanded bounds
    # checked = [fork for fork in forks if fork.casefold() in accepted]
    # _search_trace("similar.period.verify", ask=ask, suggested=forks, accepted=checked)
    # return checked
    accepted: set[str] = set()
    for idx, row in enumerate(verdicts):
        if not isinstance(row, dict):
            continue
        flag = row.get("same_meaning")
        if isinstance(flag, str):
            flag = flag.strip().casefold() == "true"
        if flag is not True:
            continue
        term = str(row.get("term") or "").strip().casefold()
        if term:
            accepted.add(term)
        elif idx < len(forks):
            # Small models sometimes drop the term; the verdicts keep input order.
            accepted.add(forks[idx].casefold())
    checked = [fork for fork in forks if fork.casefold() in accepted]
    _search_trace("similar.period.verify", ask=ask, suggested=forks, accepted=checked)
    return checked


def _similar_period_hits(
    db, ask: str, state: ResearchState, hits: list[dict[str, Any]], limit: int
) -> list[dict[str, Any]]:
    """Search model-checked period synonyms alongside initial Similar results."""
    # Verified list is already archive-sense filtered (with one refill if the
    # first pool was emptied late). Shape-only here — do not re-hit the archive.
    forks = [
        fork
        for fork in _similar_period_forks_verified(ask, state)
        if _period_fork_shape_ok(ask, fork)
    ][:STERILE_FANOUT_MAX]
    print(BRIGHT_GREEN, "forks 222: ", forks, RESET)
    if not forks:
        print(BRIGHT_RED, "NO FORKS!?!?!", RESET)
        return []
    _note_widen_meta(state, forks, "period_fork")
    known_keys = _known_hit_keys(state)
    known_texts = _known_text_fingerprints(state)
    existing = {_hit_key(hit): hit for hit in hits}
    seen_texts = {_text_fingerprint(hit) for hit in hits}
    added: list[dict[str, Any]] = []
    # Lexical-only: lines that *name* the period cue. Full search_literature
    # per fork rescans the whole corpus (~1–2 min each) and kept weak cosine
    # neighbors that never said the fork word (Iliad under “incongruity”).
    fork_limit = min(max(int(limit) if limit else 8, 4), 8)
    # Keep the full sterile invent budget — shrinking to 2 dropped verified
    # Motif cues before lexical retrieve could score them.
    forks = forks[:STERILE_FANOUT_MAX]
    for fork in forks:
        state["preview"] = f"Motif · probing period cue “{fork}”…"
        _emit_custom_progress(state, step="motif-synonym", partial=False)
        rows = scriblerus_search.fetch_lexical_hits(
            db,
            fork,
            sources=state.get("sources") or None,
            works=state.get("works") or None,
            limit_per_table=min(24, fork_limit * 3),
        )
        # Lexical Motif seat. Mark the fork tried so next_query does not burn
        # another full-corpus pass on the same cue (free speech × 3 forks ×
        # ~200s). Thin Motif that still needs holds can widen to unused curated.
        tried = list(state.get("tried_queries") or [])
        if fork.lower() not in {word.lower() for word in tried}:
            tried.append(fork)
            state["tried_queries"] = tried
        # Score the full lexical pool first — truncating to fork_limit by DB
        # order dropped Motif play seats (Clink judge of wit) behind Baeotia.
        batch = [
            _sense_item(row, channel="sense", role="probe")
            for row in rows
            if _exact_claim_hit(fork, row) or _exact_sense_hit(fork, row)
        ]
        if not batch:
            continue
        scores = _cosines_against(
            fork, [str(item.get("match_text") or item.get("text") or "") for item in batch]
        )
        if len(scores) != len(batch):
            _logger.warning("Could not score period search %r for %r", fork, ask)
            continue
        _anchor_hits_to_ask(batch, ask, probe_query=fork)
        # Unswamp Ask against the period-cue Motif window *before* the floor.
        # Swamp Miscellanies / Gulliver / Tub blobs otherwise stick ~0.16 and
        # dual sentence+cue evidence never gets a fair Ask read.
        for item in batch:
            raw = str(
                item.get("full_text")
                or item.get("match_text")
                or item.get("text")
                or ""
            )
            table = str(item.get("table") or "") or None
            cat = str(item.get("category") or "") or None
            item["sense_claim_form"] = fork
            window = scriblerus_search.score_window_for_ask(
                raw, fork, table=table, category=cat
            )
            if window and window.strip():
                # Score/display seat on the cue sentence — not the swamp head.
                item["text"] = window.strip()
            blob = float(item.get("similarity") or 0)
            item["similarity"] = float(
                scriblerus_search.unswamp_ask_cosine(
                    ask,
                    raw,
                    blob,
                    table=table,
                    category=cat,
                    window_query=fork,
                )
            )
        for item, period_score in zip(batch, scores):
            if period_score is not None:
                item["period_relevance"] = float(period_score)
                # Stamp before the floor check — cue cosine is the sterile-Ask
                # evidence, and _period_fork_floor_met reads it.
                item["probe_similarity"] = float(period_score)
        _score_period_fork_sentences(batch, ask)
        # Ask cosine on the sentence with the period cue word removed (light
        # social-type filter). Unscored hits are not parked by this gate.
        _score_period_ask_sans_cue(batch, ask)
        floor_ok: list[dict[str, Any]] = []
        for item, period_score in zip(batch, scores):
            if item.get("probe_query") != fork:
                continue
            if period_score is None:
                _logger.warning("Missing period similarity for %r in %r", fork, ask)
                continue
            if _kinship_leak(ask, item):
                continue
            # Period desk seats require the cue on the line — never bare cosine.
            names_fork = _exact_claim_hit(fork, item) or _exact_sense_hit(fork, item)
            if not names_fork:
                continue
            if not _keep_sense(item, min_sim=0.0):
                continue
            item["widen_probe"] = fork
            item["probe_exact"] = True
            item["exact_match"] = _exact_claim_hit(ask, item)
            item["period_exact_hold"] = True
            item["vocab_lane"] = "period"
            item["period_relevance"] = float(period_score)
            item["period_primary"] = _is_phrase_ask(ask)
            item["probe_similarity"] = float(period_score)
            if not _period_fork_floor_met(item):
                print(
                    BRIGHT_RED,
                    "period DROP below_floor ",
                    fork,
                    item.get("id"),
                    "ask",
                    round(float(item.get("similarity") or 0), 4),
                    "cue",
                    round(float(period_score), 4),
                    "exact_hold",
                    item.get("period_exact_hold"),
                    RESET,
                )
                _search_trace(
                    "similar.period.drop",
                    ask=ask,
                    term=fork,
                    id=item.get("id"),
                    ask_score=round(float(item.get("similarity") or 0), 4),
                    period_score=round(float(period_score), 4),
                    why="below_period_floor",
                )
                continue
            # Per-line sense: cue on the line is not enough when removing the
            # cue collapses Ask (lexical carryover into a different Club sense).
            if not _period_ask_sans_cue_ok(item):
                print(
                    BRIGHT_RED,
                    "period DROP cue-only ",
                    fork,
                    item.get("id"),
                    "sans",
                    item.get("ask_sans_cue"),
                    RESET,
                )
                _search_trace(
                    "similar.period.drop",
                    ask=ask,
                    term=fork,
                    id=item.get("id"),
                    ask_score=round(float(item.get("similarity") or 0), 4),
                    period_score=round(float(period_score), 4),
                    sans_cue=item.get("ask_sans_cue"),
                    why="cue_only_sense",
                )
                continue
            floor_ok.append(item)
        floor_ok.sort(
            key=lambda h: (
                float(h.get("similarity") or 0),
                float(h.get("period_relevance") or 0),
            ),
            reverse=True,
        )
        for item in floor_ok[:fork_limit]:
            period_score = float(item.get("period_relevance") or 0)
            print(
                BRIGHT_GREEN,
                "period KEEP lexical ",
                fork,
                item.get("id"),
                item.get("source"),
                RESET,
            )
            _search_trace(
                "similar.period.evidence", ask=ask, term=fork, id=item.get("id"),
                ask_score=round(float(item["similarity"]), 4),
                period_score=round(period_score, 4), exact=True,
            )
            # Focus display on the period cue (not the sterile Ask) so Tub
            # foresight prose is not hard-cut mid-clause on the desk.
            try:
                focused = scriblerus_search.enrich_results_with_sentence_context(
                    db, [item], query=fork
                )
                if focused:
                    item["text"] = focused[0].get("text") or item.get("text")
                    item["full_text"] = focused[0].get("full_text") or item.get(
                        "full_text"
                    )
                    item["match_text"] = focused[0].get("match_text") or item.get(
                        "match_text"
                    )
                    if focused[0].get("display_unit"):
                        item["display_unit"] = focused[0]["display_unit"]
                    # Enrich may lift Ask again with window_query=cue.
                    if focused[0].get("similarity") is not None:
                        item["similarity"] = float(focused[0]["similarity"])
            except Exception as exc:
                _logger.warning(
                    "period display enrich failed for %s/%s: %s",
                    fork,
                    item.get("id"),
                    exc,
                )
            key = _hit_key(item)
            if key in existing:
                prior = existing[key]
                if item["period_relevance"] > float(prior.get("period_relevance") or 0):
                    for field in ("widen_probe", "probe_query", "probe_similarity",
                                  "probe_exact", "period_exact_hold", "vocab_lane",
                                  "period_relevance", "period_primary"):
                        prior[field] = item[field]
                    if item.get("concept_hold"):
                        prior["concept_hold"] = True
                continue
            if _is_known_hit(item, known_keys, known_texts):
                continue
            fingerprint = _text_fingerprint(item)
            if fingerprint and fingerprint in seen_texts:
                continue
            if fingerprint:
                seen_texts.add(fingerprint)
            existing[key] = item
            added.append(item)
    return scriblerus_search.diversify_by_source(
        _rank_hits_by_sense(added, relation="similar"), limit, max_share=0.30, min_cap=2
    )


def _run_sense(db, query: str, state: ResearchState, limit: int) -> list[dict[str, Any]]:
    if not (query or "").strip():
        state["_sense_pool"] = []
        return []
    relation = (state.get("relation") or "similar").lower()
    floor = _sense_floor(state) if relation == "similar" else None
    if floor is not None:
        floor = min(float(floor), claim_sim())
    hold_floor = floor
    # Weaker collect floor pads Not Followed; hold_floor still gates approval.
    collect_floor = (
        min(floor, NEIGHBOR_PROBE_MIN) if floor is not None else NEIGHBOR_PROBE_MIN
    )
    known_keys = _known_hit_keys(state)
    known_texts = _known_text_fingerprints(state)
    # Always over-fetch so Not Followed has real edges (not only the held shortlist).
    raw_limit = max(limit * 4, 32)
    candidates: list[dict[str, Any]] = []
    neighbors: list[dict[str, Any]] = []
    seen_this: set[str] = set()

    def on_progress(info: dict[str, Any]) -> None:
        msg = str(info.get("message") or "").strip()
        if not msg:
            return
        if neighbors:
            state["_sense_pool"] = neighbors[:48]
            short = _shortlist_with_exacts(candidates, query, limit, relation)
            if short:
                state["_pass_hits"] = list(short)
        state["preview"] = msg
        # Advance the desk strip through corpus tables — otherwise phase stays
        # "search" for the whole Sense scan and the counter never leaves bar 2.
        # Do not map post-scan steps (rank / enrich) back to "search" — that
        # rewinds the strip's current highlight to Scan verse after prose.
        table = str(info.get("table") or "").strip()
        if table in {
            "poem_nodes",
            "play_nodes",
            "short_general_nodes",
            "chapter_prose_nodes",
            "general_nodes",
        }:
            state["phase"] = _sense_scan_phase(table)
        _emit_custom_progress(
            state,
            step=info.get("step"),
            # Preview-only during table scan — full citation partials melt the desk.
            partial=False,
        )

    for hit in scriblerus_search.search_literature(
        db,
        query=query.strip(),
        sources=state.get("sources") or None,
        works=state.get("works") or None,
        limit=raw_limit,
        relation=relation,
        # Collect below the hold floor so Not Followed has real edges; only
        # in-floor rows become approval candidates.
        min_similarity=collect_floor,
        # Motif inject + Sense neighbors. Never Motif-only wipe on Research.
        name_lock=False,
        lexical_strict=False,
        on_progress=on_progress,
    ):
        item = _sense_item(hit, channel="sense", role="node")
        # Contrary: corpus distance is not a path. A line with no opposing
        # concept does not go to Not Followed. Only a geometric bar-clear
        # (Ask-cosine ≤ ceiling) stays eligible as an unvalidated hold.
        if relation in {"opposite", "contrary"}:
            if _is_known_hit(item, known_keys, known_texts):
                continue
            if float(item.get("similarity") or 0) > contrary_ceiling():
                continue
            if not _keep_sense(item, min_sim=0.0):
                continue
            fp = _text_fingerprint(item)
            if fp and fp in seen_this:
                continue
            if fp:
                seen_this.add(fp)
            candidates.append(item)
            continue
        neighbors.append(item)
        if _is_known_hit(item, known_keys, known_texts):
            continue
        fp = _text_fingerprint(item)
        if fp and fp in seen_this:
            continue
        if fp:
            seen_this.add(fp)
        ask0 = str(state.get("research_interest") or query).strip()
        if relation == "similar":
            item["exact_match"] = bool(_exact_claim_hit(ask0, item))
        # Motif exact must enter the shortlist even when Ask cosine is under
        # the claim floor (disproportioned wings @ 0.22) — otherwise it only
        # arrives via late admit, buried under dispel/dismal false friends.
        if item.get("exact_match") or _keep_sense(
            item, min_sim=(hold_floor if hold_floor is not None else 0.0)
        ):
            candidates.append(item)
        # Do not break early — finish the over-fetch so Not Followed has real asides.

    seed_q: list[str] = []
    motif_q: list[str] = []
    dnb_q: list[str] = []
    # Always cache typed widen bait — not only when the first retrieve is empty
    # (otherwise a mediocre Sense SLM (gte-small) hit set never tries period cues).
    # Order: curated_motif → dnb_alias → period_vocab → semantic_cousin.
    if (
        relation == "similar"
        and int(state.get("loop_count") or 0) == 0
        and scriblerus_search.query_is_lexical_anchor(
            str(state.get("research_interest") or query)
        )
    ):
        ask0 = str(state.get("research_interest") or query).strip()
        motif_q = _motif_synonym_queries(ask0)
        dnb_q = _dnb_alias_queries(ask0)
        period_q = _period_vocab_queries(ask0)
        cousin_q = _filter_sterile_cousins(
            ask0, _lexical_synonym_queries(ask0), state=state
        )
        # Multi-word Motif: also seed the rare pole (leaden from leaden age).
        pole_q: list[str] = []
        spans = scriblerus_search.content_keyword_spans(ask0)
        if len(spans) >= 2:
            pole = scriblerus_search.rare_motif_pole(spans)
            if pole and pole.lower() != ask0.lower():
                pole_q = [pole]
                _note_widen_meta(state, pole_q, "motif_pole")
        _note_widen_meta(state, motif_q, "curated_motif")
        _note_widen_meta(state, dnb_q, "dnb_alias")
        _note_widen_meta(state, period_q, "period_vocab")
        _note_widen_meta(state, cousin_q, "semantic_cousin")
        seed_q = motif_q + dnb_q + pole_q + period_q + cousin_q

    if (
        not candidates
        and relation == "similar"
        and int(state.get("loop_count") or 0) == 0
        and scriblerus_search.query_is_lexical_anchor(query)
    ):
        if not seed_q:
            motif_q = _motif_synonym_queries(query)
            dnb_q = _dnb_alias_queries(query)
            period_q = _period_vocab_queries(query)
            cousin_q = _filter_sterile_cousins(
                query, _lexical_synonym_queries(query), state=state
            )
            pole_q = []
            spans = scriblerus_search.content_keyword_spans(query)
            if len(spans) >= 2:
                pole = scriblerus_search.rare_motif_pole(spans)
                if pole and pole.lower() != query.strip().lower():
                    pole_q = [pole]
                    _note_widen_meta(state, pole_q, "motif_pole")
            _note_widen_meta(state, motif_q, "curated_motif")
            _note_widen_meta(state, dnb_q, "dnb_alias")
            _note_widen_meta(state, period_q, "period_vocab")
            _note_widen_meta(state, cousin_q, "semantic_cousin")
            seed_q = motif_q + dnb_q + pole_q + period_q + cousin_q
        for hit in scriblerus_search.search_literature(
            db,
            query=query.strip(),
            sources=state.get("sources") or None,
            works=state.get("works") or None,
            limit=raw_limit,
            relation=relation,
            min_similarity=NEIGHBOR_PROBE_MIN,
            name_lock=False,
            lexical_strict=False,
        ):
            item = _sense_item(hit, channel="sense", role="probe")
            if _is_known_hit(item, known_keys, known_texts):
                continue
            neighbors.append(item)

    # Modern sterile Motif (scary): Sense SLM (gte-small) under-ranks period fright lines.
    # Probe curated Motif synonyms on pass 0 before aside-mining drifts to
    # execution / jail from a weak first hit.
    ask_motif = str(state.get("research_interest") or query).strip()
    if (
        relation == "similar"
        and int(state.get("loop_count") or 0) == 0
        and motif_q
        and ask_motif
        and not any(
            bool(h.get("exact_match"))
            or float(h.get("similarity") or 0) >= claim_sim()
            for h in candidates
        )
    ):
        motif_seen: set[str] = set(seen_this)
        for mq in motif_q[:3]:
            state["preview"] = f"Motif synonym · Sense retrieve “{mq}”…"
            _emit_custom_progress(state, step="motif-synonym", partial=False)
            batch: list[dict[str, Any]] = []
            for hit in scriblerus_search.search_literature(
                db,
                query=mq,
                sources=state.get("sources") or None,
                works=state.get("works") or None,
                limit=min(raw_limit, 16),
                relation="similar",
                min_similarity=NEIGHBOR_PROBE_MIN,
                name_lock=False,
                lexical_strict=False,
                enrich_results=False,
                lexical_limit=24,
            ):
                item = _sense_item(hit, channel="sense", role="probe")
                if _is_known_hit(item, known_keys, known_texts):
                    continue
                fp = _text_fingerprint(item)
                if fp and fp in motif_seen:
                    continue
                if fp:
                    motif_seen.add(fp)
                item["widen_probe"] = mq
                item["probe_query"] = mq
                batch.append(item)
                neighbors.append(item)
            if batch and ask_motif:
                _anchor_hits_to_ask(batch, ask_motif, probe_query=mq)
            for item in batch:
                item["exact_match"] = _exact_claim_hit(ask_motif, item)
                ask_sim = float(item.get("similarity") or 0)
                probe_sim = float(item.get("probe_similarity") or 0)
                if (
                    item.get("exact_match")
                    or ask_sim >= (hold_floor if hold_floor is not None else 0.0)
                    or probe_sim >= claim_sim()
                ):
                    fp = _text_fingerprint(item)
                    if fp and fp in seen_this and item not in candidates:
                        continue
                    if fp and fp not in seen_this:
                        seen_this.add(fp)
                    if item not in candidates:
                        candidates.append(item)

    # DNB entity / periodical aliases on pass 0 (Society of Friends → Quakers;
    # Spectator → Addison). Same Club retrieve as Motif synonyms — not a second
    # index. Cap 2. Fire even when the Ask-surface already has soft hits: the
    # point is the *other name* Club actually uses.
    if not dnb_q and ask_motif:
        dnb_q = _dnb_alias_queries(ask_motif)
    if (
        relation == "similar"
        and int(state.get("loop_count") or 0) == 0
        and dnb_q
        and ask_motif
    ):
        dnb_seen: set[str] = set(seen_this)
        # Lexical-only: entity aliases are Motif text (Quaker/Quakers), not an
        # embedding tour. Full corpus Sense scans here hung the desk ~90s/probe.
        for dq in dnb_q[:2]:
            if any(
                h.get("dnb_alias_hold") or _exact_claim_hit(dq, h) for h in candidates
            ):
                continue
            state["preview"] = f"DNB alias · Motif text “{dq}”…"
            _emit_custom_progress(state, step="dnb-alias", partial=False)
            batch: list[dict[str, Any]] = []
            for hit in scriblerus_search.fetch_lexical_hits(
                db,
                dq,
                state.get("sources") or None,
                state.get("works") or None,
                None,
                limit_per_table=24,
            ):
                item = _sense_item(hit, channel="sense", role="probe")
                if _is_known_hit(item, known_keys, known_texts):
                    continue
                fp = _text_fingerprint(item)
                if fp and fp in dnb_seen:
                    continue
                if fp:
                    dnb_seen.add(fp)
                item["widen_probe"] = dq
                item["probe_query"] = dq
                item["lexical_hit"] = True
                batch.append(item)
                neighbors.append(item)
            if batch and ask_motif:
                _anchor_hits_to_ask(batch, ask_motif, probe_query=dq)
            for item in batch:
                alias_exact = bool(
                    _exact_claim_hit(dq, item) or _exact_sense_hit(dq, item)
                )
                item["dnb_alias_hold"] = alias_exact
                item["probe_exact"] = alias_exact
                item["exact_match"] = bool(
                    alias_exact or _exact_claim_hit(ask_motif, item)
                )
                if alias_exact:
                    item["sense_claim"] = "dnb_alias"
                    item["sense_claim_form"] = dq
                    item["sense_claim_note"] = f"dnb · {dq}"
                    # Small Ask-score lift for any DNB entity Motif so it is not
                    # buried under shared surface words (friends, society, …).
                    ask_sim = float(item.get("similarity") or 0)
                    item["similarity"] = max(ask_sim, min(0.48, ask_sim + 0.12))
                if not (
                    item.get("dnb_alias_hold")
                    or item.get("exact_match")
                    or float(item.get("similarity") or 0)
                    >= (hold_floor if hold_floor is not None else 0.0)
                ):
                    continue
                fp = _text_fingerprint(item)
                if fp and fp in seen_this and item not in candidates:
                    continue
                if fp and fp not in seen_this:
                    seen_this.add(fp)
                if item not in candidates:
                    candidates.append(item)
            n_alias = sum(1 for h in batch if h.get("dnb_alias_hold"))
            state["preview"] = (
                f"DNB alias · “{dq}” · {n_alias} Motif hit"
                f"{'s' if n_alias != 1 else ''}"
            )
            _emit_custom_progress(state, step="dnb-alias-done", partial=True)
            tried = list(state.get("tried_queries") or [])
            if dq.lower() not in {t.lower() for t in tried}:
                tried.append(dq)
                state["tried_queries"] = tried

    # One Contrary search. Every opposing path is measured against this Ask.
    # Poles are not the next Similar query.
    ask_contrary = str(state.get("research_interest") or query).strip()
    if (
        relation in {"opposite", "contrary"}
        and int(state.get("loop_count") or 0) == 0
        and scriblerus_search.query_is_lexical_anchor(ask_contrary or query)
    ):
        resuming = bool(state.get("_contrary_retries_open"))
        if not resuming:
            state["_contrary_exhausted"] = []
            state["_contrary_read_keys"] = set()
            state["_contrary_probe_cache"] = {}
            state["_contrary_fork_done"] = set()
            state["_contrary_barren_rounds"] = 0
        # Ground invent on Sense SLM (gte-small) Similar first. Contrary rank is the wrong
        # list: it surfaces distant lines, not how writers use the word.
        if not _motif_antonym_queries(ask_contrary or query):
            state["preview"] = (
                f"Finding opposing concepts for “{ask_contrary or query}”…"
            )
            _emit_custom_progress(state, step="contrary-uses", partial=False)
            # A short Similar sample may be mentioned to the model. It does not
            # choose the poles, and its neighbor words are not a follow path.
            state["_contrary_uses"] = _collect_contrary_uses(
                db, state, ask_contrary or query
            )
            state["_contrary_neighbors"] = []
        def _search_current_poles() -> list[str]:
            ant_q = _contrary_pole_queries(ask_contrary or query, state=state)
            neighbor_poles = [
                p
                for p in (state.get("_contrary_neighbor_poles") or [])
                if str(p).strip()
                and str(p).lower() not in {a.lower() for a in ant_q}
            ]
            in_sense = {
                p.lower()
                for p in _poles_in_ask_sense(
                    ask_contrary or query, list(ant_q) + neighbor_poles
                )
            }
            ant_q = [p for p in ant_q if p.lower() in in_sense]
            neighbor_poles = [p for p in neighbor_poles if p.lower() in in_sense]
            search_poles = _contrary_search_poles(ant_q, neighbor_poles)
            if search_poles:
                _note_widen_meta(state, search_poles, "antithesis_motif")
                ant_batch = _retrieve_contrary_concept_hits(
                    db,
                    state,
                    search_poles,
                    ask=ask_contrary or query,
                    raw_limit=raw_limit,
                    known_keys=known_keys,
                    known_texts=known_texts,
                    existing=candidates,
                )
                neighbors.extend(ant_batch)
                # Re-score every path against this Ask.
                if ant_batch and ask_contrary:
                    by_probe: dict[str, list[dict[str, Any]]] = {}
                    for h in ant_batch:
                        pq = str(h.get("probe_query") or "")
                        by_probe.setdefault(pq, []).append(h)
                    for pq, batch in by_probe.items():
                        _anchor_hits_to_ask(batch, ask_contrary, probe_query=pq)
                    for h in ant_batch:
                        fp = _text_fingerprint(h)
                        if fp and fp in seen_this and h not in candidates:
                            continue
                        if fp and fp not in seen_this:
                            seen_this.add(fp)
                        if _hit_contrary_claim_worthy(h) or float(
                            h.get("probe_similarity") or 0
                        ) >= NEIGHBOR_PROBE_MIN:
                            candidates.append(h)
            return list(ant_q)

        poles_used = _search_current_poles()
        _read_contrary_lines(db, state, ask_contrary or query, candidates)
        if not poles_used:
            poles_used = [
                str(c.get("concept") or "").strip()
                for c in (state.get("_contrary_concepts") or [])
                if str(c.get("concept") or "").strip()
            ]
        # The desk stays open while another antonym round can still come
        # out of this search. A low Ask cosine does not close it.
        reinvents = int(state.get("_contrary_reinvents") or 0)
        ask_for_retry = ask_contrary or query
        state["_contrary_retries_open"] = _contrary_retries_open(
            state, candidates, ask=ask_for_retry, reinvents=reinvents
        )
        while state.get("_contrary_retries_open"):
            bag = [
                str(p).strip()
                for p in (state.get("_contrary_exhausted") or [])
                if str(p).strip()
            ]
            seen_ex = {p.lower() for p in bag}
            for pole in poles_used:
                if pole.lower() not in seen_ex:
                    bag.append(pole)
                    seen_ex.add(pole.lower())
            print(BRIGHT_CYAN, "BAG 1: ", bag, RESET)
            state["_contrary_exhausted"] = bag
            state["_contrary_retries_open"] = True
            state["_contrary_reinvents"] = reinvents + 1
            plain_key = (
                _interest_label(ask_contrary or query).strip().lower()
                + _ignore_cache_key(state)
            )
            _contrary_pole_cache.pop(plain_key, None)
            state["preview"] = (
                f"no hold for “{ask_contrary or query}” "
                f"— reinventing poles…"
            )
            _emit_custom_progress(state, step="contrary-reinvent", partial=False)
            state["_contrary_neighbor_poles"] = []
            # Retry prompt: exhausted names are forbidden. A repeat still
            # spends one of the six tries. It does not end the budget.
            state["_contrary_force_retry"] = True
            try:
                poles_used = _search_current_poles()
            finally:
                state["_contrary_force_retry"] = False
            if not poles_used:
                poles_used = [
                    str(c.get("concept") or "").strip()
                    for c in (state.get("_contrary_concepts") or [])
                    if str(c.get("concept") or "").strip()
                    and str(c.get("concept") or "").strip().lower() not in seen_ex
                ]
            fresh = [
                p for p in poles_used if p.strip().lower() not in seen_ex
            ]
            if fresh:
                _read_contrary_lines(db, state, ask_contrary or query, candidates)
            reinvents += 1
            state["_contrary_reinvents"] = reinvents
            # A round that brings no new pole and no new held line is barren.
            barren = int(state.get("_contrary_barren_rounds") or 0)
            state["_contrary_barren_rounds"] = 0 if fresh else barren + 1
            state["_contrary_retries_open"] = (
                int(state["_contrary_barren_rounds"]) < _CONTRARY_BARREN_MAX
                and _contrary_another_round(
                    state,
                    candidates,
                    ask=ask_for_retry,
                    reinvents=reinvents,
                    fresh_poles=fresh,
                )
            )
        state["_contrary_retries_open"] = False
        if int(state.get("_contrary_reinvents") or 0) > 0 and not _has_sense_claim(
            candidates, relation="opposite"
        ):
            bag = [
                str(p).strip()
                for p in (state.get("_contrary_exhausted") or [])
                if str(p).strip()
            ]
            seen_ex = {p.lower() for p in bag}
            for pole in poles_used:
                if pole and pole.lower() not in seen_ex:
                    bag.append(pole)
                    seen_ex.add(pole.lower())
            if bag:
                print(BRIGHT_CYAN, "BAG 2: ", bag, RESET)
                state["_contrary_exhausted"] = bag
        if state.get("_contrary_exhausted") and not _has_sense_claim(
            candidates, relation="opposite"
        ):
            plain_key = (
                _interest_label(ask_contrary or query).strip().lower()
                + _ignore_cache_key(state)
            )
            _contrary_pole_cache.pop(plain_key, None)

    ask_for_nearby = str(state.get("research_interest") or state.get("focus") or query).strip()
    # Ask-level synonyms always (Similar). Contrary: keep Motif antonym seeds only —
    # do not mine Sense SLM (gte-small) cousins (moth/bird for butterfly) into widen bait.
    if relation in {"opposite", "contrary"}:
        # Paths were measured against this Ask. They are not widen bait.
        nearby = []
        mined = []
    elif any(
        h.get("exact_match") or _exact_claim_hit(ask_for_nearby or query, h)
        for h in candidates
    ):
        # Motif exact claimed — do not mine "business"/"breaks" from Motif
        # lines or Sense SLM (gte-small) cousins. Thin Motif still keeps period forks/vocab
        # (familiarity → acquaintance); rich Motif keeps curated only.
        mined = []
        if _motif_claim_rich(candidates, ask_for_nearby or query):
            # Keep DNB aliases even on a rich Motif desk (Spectator hits ≠ Addison).
            nearby = list(dict.fromkeys(list(motif_q) + list(dnb_q)))
        else:
            keep_rel = {
                "period_fork",
                "period_vocab",
                "period_spelling",
                "curated_motif",
                "dnb_alias",
            }
            period_bait = [
                q
                for q in (seed_q or [])
                if _widen_meta_for(state, q).get("relation") in keep_rel
            ]
            # Invented period cues live in widen meta (not always in seed_q).
            for key, meta in (state.get("_widen_meta") or {}).items():
                if isinstance(meta, dict) and meta.get("relation") in keep_rel:
                    period_bait.append(str(key))
            for h in candidates:
                cue = str(h.get("widen_probe") or "").strip()
                if cue:
                    period_bait.append(cue)
            nearby = list(dict.fromkeys(list(motif_q) + period_bait))
    elif _has_sense_claim(candidates, ask=ask_for_nearby or query):
        mined = _queries_from_vector_hits(
            neighbors, ask_for_nearby or query, semantic=False
        )
        nearby = seed_q + mined
    else:
        mined = _queries_from_vector_hits(
            neighbors or candidates, ask_for_nearby or query, semantic=True
        )
        nearby = list(seed_q) + mined
    if mined:
        _note_widen_meta(state, mined, "aside_motif")
    prev = list(state.get("_nearby_queries") or [])
    state["_nearby_queries"] = _unused_queries(state, prev + nearby)
    state["_vector_backend"] = "postgres-minilm-torch"

    # Rank against the original Ask — not the widen/bear-down probe query.
    # Exception: sterile Ask + widen probe — keep strong *probe* hits in the
    # shortlist (ask-only ranking was dropping the solid offshoot down to 1).
    ask = str(state.get("research_interest") or state.get("focus") or "").strip()
    probe_fanout_retrieve = False
    if ask and ask.lower() != query.strip().lower():
        _anchor_hits_to_ask(neighbors, ask, probe_query=query)
        floor_ask = hold_floor if relation == "similar" else None
        rescored: list[dict[str, Any]] = []
        seen_r: set[str] = set()
        for item in neighbors:
            if _is_known_hit(item, known_keys, known_texts):
                continue
            fp = _text_fingerprint(item)
            if fp and fp in seen_r:
                continue
            if fp:
                seen_r.add(fp)
            if not _keep_sense(item, min_sim=0.0):
                continue
            ask_sim = float(item.get("similarity") or 0)
            probe_sim = float(item.get("probe_similarity") or 0)
            probe_lex = relation == "similar" and (
                _exact_claim_hit(query, item) or _exact_sense_hit(query, item)
            )
            ask_ok = floor_ask is None or ask_sim >= floor_ask
            probe_ok = probe_lex or probe_sim >= claim_sim()
            if not (ask_ok or probe_ok):
                continue
            # Ask claim flags stay Ask-relative; probe lexical is separate.
            item["exact_match"] = (
                _exact_claim_hit(ask, item) if relation == "similar" else False
            )
            rescored.append(item)
        candidates = rescored
        rank_q = ask
        probe_fanout_retrieve = relation == "similar" and not _has_sense_claim(
            candidates, ask=ask
        )
    else:
        rank_q = ask or query
        for item in candidates:
            item["exact_match"] = (
                _exact_claim_hit(rank_q, item) if relation == "similar" else False
            )

    # Full neighbor list (incl. below hold floor) → Not Followed; shortlist → Matches.
    if probe_fanout_retrieve:
        hits = _shortlist_probe_fanout(candidates, query, limit, relation)
    else:
        hits = _shortlist_with_exacts(candidates, rank_q, limit, relation)
    # Period cues add cross-work variety when the Ask Motif is thin/sterile.
    # Skip invent only when ≥3 Ask-strong Motif exacts already clear the claim bar.
    # Form-only Motif (spy/news “intelligence”) must not block faculty period invent.
    motif_rich = (
        _motif_claim_rich(list(hits) + list(candidates) + list(neighbors), ask)
        if ask
        else False
    )
    if (
        relation == "similar"
        and int(state.get("loop_count") or 0) == 0
        and ask
        and ask.lower() == query.strip().lower()
    ):
        # Close the corpus span before period invent so search.done / invent
        # marks do not steal each other's wall time.
        _latency_mark(
            state,
            "search.corpus.done",
            n=len(hits),
            pool=len(neighbors),
            motif_n=len(_motif_exact_hits(list(hits) + list(candidates), ask)),
        )
        if motif_rich:
            _latency_mark(
                state,
                "period_fork.skip",
                why="motif_rich",
                motif_n=len(_motif_exact_hits(list(hits) + list(candidates), ask)),
            )
        else:
            period_cap = limit
            before_n = len(hits)
            hits.extend(_similar_period_hits(db, ask, state, hits, period_cap))
            _latency_mark(
                state,
                "period_fork.retrieve.done",
                added=len(hits) - before_n,
                n=len(hits),
            )
            # Plant period cues for reassess widen — Motif-exact branch had already
            # sealed nearby to curated-only before invent ran.
            period_cues = [
                str(h.get("widen_probe") or "").strip()
                for h in hits[before_n:]
                if str(h.get("widen_probe") or "").strip()
            ]
            for key, meta in (state.get("_widen_meta") or {}).items():
                if isinstance(meta, dict) and meta.get("relation") == "period_fork":
                    period_cues.append(str(key))
            if period_cues:
                state["_nearby_queries"] = _unused_queries(
                    state,
                    list(state.get("_nearby_queries") or []) + period_cues,
                )
    held_keys = {_hit_key(h) for h in hits}
    leftovers = [h for h in neighbors if _hit_key(h) not in held_keys]
    # When the retrieve is tiny, every row would become a Match and Not Followed
    # goes blank — hold back only *below range* non-exact tail as retune bait.
    # Never spill exact Motif hits or hold-floor neighbors (0.35–0.50 Motif kin).
    if (
        not probe_fanout_retrieve
        and len(leftovers) < 6
        and len(hits) > 6
    ):
        head, tail = hits[:6], hits[6:]
        spill = [
            h
            for h in tail
            if not h.get("exact_match")
            and float(h.get("similarity") or 0) < RESEARCH_RANGE_MIN
        ]
        keep_tail = [
            h
            for h in tail
            if h.get("exact_match")
            or float(h.get("similarity") or 0) >= RESEARCH_RANGE_MIN
        ]
        hits = head + keep_tail
        for h in spill:
            tagged = dict(h)
            tagged.setdefault("aside_reason", "held_back")
            leftovers.append(tagged)
    state["_sense_pool"] = list(hits) + list(leftovers)
    state["_pass_hits"] = list(hits)
    exact_n = sum(1 for h in hits if h.get("exact_match"))
    if exact_n > limit:
        state["target_n"] = max(int(state.get("target_n") or limit), exact_n)
        _note(
            state,
            "validator",
            f"Exact lexical hits ({exact_n}) exceed limit {limit} — holding all of them.",
        )
    return hits


def _run_sound(db, query: str, state: ResearchState, limit: int) -> list[dict[str, Any]]:
    if not (query or "").strip():
        return []
    req = SimpleNamespace(
        query=query.strip(),
        sources=state.get("sources") or None,
        works=state.get("works") or None,
        categories=None,
        limit=limit,
        relation=state.get("relation") or "similar",
        meter_filter=None,
        min_syllables=state.get("min_syllables"),
        max_syllables=state.get("max_syllables"),
    )
    payload = scriblerus_sound.run_sound_search(db, req)
    out = []
    for hit in payload.get("results") or []:
        item = dict(hit)
        item["channel"] = "sound"
        item["role"] = "sound"
        item["text"] = item.get("match_text") or item.get("text") or ""
        literary_works.stamp_work_title(item)
        out.append(item)
    return out


def corpus_search(state: ResearchState) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Retrieve-only: Sense (+ Sound if sound_query is set). No fan-out."""
    from database import SessionLocal

    db = SessionLocal()
    try:
        sense = _run_sense(db, state.get("sense_query") or state.get("focus") or "", state, int(state.get("target_n") or TARGET_HITS))
        sound = _run_sound(db, state.get("sound_query") or "", state, int(state.get("target_n") or TARGET_HITS))
        return sense, sound
    finally:
        db.close()


def archive_graph_search(state: ResearchState) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Sense node, then Sound edges + Sense umbrella from that line."""
    from database import SessionLocal

    node_q = (state.get("sense_query") or "").strip()
    explicit_sound = (state.get("sound_query") or "").strip()
    limit_n = min(FAN_NODE, int(state.get("target_n") or TARGET_HITS))
    nodes: list[dict[str, Any]] = []
    sound_hits: list[dict[str, Any]] = []
    umbrella: list[dict[str, Any]] = []
    db = SessionLocal()
    try:
        nodes = _run_sense(db, node_q, state, limit_n)
        seed = nodes[0] if nodes else None
        seed_line = _seed_line(seed) if seed else ""
        sound_q = explicit_sound or seed_line
        if sound_q:
            sound_hits = _run_sound(db, sound_q, state, FAN_EDGE)
        if seed_line and seed_line.lower() != node_q.lower():
            for hit in scriblerus_search.search_literature(
                db,
                query=seed_line,
                sources=state.get("sources") or None,
                works=state.get("works") or None,
                limit=FAN_EDGE,
                relation=state.get("relation") or "similar",
                name_lock=False,
            ):
                item = _sense_item(hit, channel="sense", role="sense-umbrella")
                item["channel"] = "sense"
                if not _keep_sense(item, min_sim=RESEARCH_RANGE_MIN):
                    continue
                umbrella.append(item)
    finally:
        db.close()
    seen = {(n.get("table"), n.get("id")) for n in nodes}
    seen_fp = {_text_fingerprint(n) for n in nodes if _text_fingerprint(n)}
    sound_kept: list[dict[str, Any]] = []
    for h in sound_hits:
        if (h.get("table"), h.get("id")) in seen:
            continue
        fp = _text_fingerprint(h)
        if fp and fp in seen_fp:
            continue
        sound_kept.append(h)
        seen.add((h.get("table"), h.get("id")))
        if fp:
            seen_fp.add(fp)
    sound_hits = sound_kept
    umbrella = [
        h
        for h in umbrella
        if (h.get("table"), h.get("id")) not in seen
        and (
            not _text_fingerprint(h)
            or _text_fingerprint(h) not in seen_fp
        )
    ]
    return nodes, sound_hits, umbrella


DISTINCTIVE_MIN = {"similar": 0.60, "opposite": 0.20, "orthogonal": 0.05}
# Opposite goodness = −sim; claim bar −0.15 → goodness ≥ 0.15; on-target aims a bit higher.
ON_TARGET_GOODNESS = {"similar": 0.60, "opposite": 0.20, "orthogonal": 0.05}

def _unique_high_matches(
    hits: list[dict[str, Any]], *, relation: str = "similar", gap: float = 0.07
) -> list[dict[str, Any]]:
    """Hits whose similarity stands apart — possible quotation, parody, or formula."""
    # ranked = sorted(hits, key=lambda h: float(h.get("similarity") or 0), reverse=True)
    min_sim = DISTINCTIVE_MIN.get(relation, DISTINCTIVE_MIN["similar"])
    score = lambda h: _goodness(float(h.get("similarity") or 0), relation)
    ranked = sorted(hits, key=score, reverse=True)
    if not ranked:
        return []
    out: list[dict[str, Any]] = []
    for i, h in enumerate(ranked):
        # sim = float(h.get("similarity") or 0)
        sim = score(h)
        if sim < min_sim:
            continue
        # nxt = float(ranked[i + 1].get("similarity") or 0) if i + 1 < len(ranked) else 0.0
        nxt = score(ranked[i + 1]) if i + 1 < len(ranked) else 0.0
        if i == 0 or (sim - nxt) >= gap or sim >= min_sim + 0.08:
            tagged = dict(h)
            tagged["role"] = tagged.get("role") or "echo"
            out.append(tagged)
        if len(out) >= 4:
            break
    return out


def _drop_junk(hits: list[dict[str, Any]], junk_i: set[int]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    kept, dropped = [], []
    for i, h in enumerate(hits, 1):
        (dropped if i in junk_i else kept).append(h)
    return kept, dropped


def _index_set(raw: Any) -> set[int]:
    out: set[int] = set()
    if not isinstance(raw, list):
        return out
    for x in raw:
        if isinstance(x, bool):
            continue
        if isinstance(x, int) or str(x).isdigit():
            out.add(int(x))
    return out


def _hit_text(hit: dict[str, Any]) -> str:
    return (hit.get("full_text") or hit.get("text") or "").strip()


def _heuristic_legible(hit: dict[str, Any]) -> bool:
    text = _hit_text(hit)
    if not scriblerus_search.is_searchable_sense_text(
        text,
        table=str(hit.get("table") or "") or None,
        category=str(hit.get("category") or "") or None,
    ):
        return False
    letters = re.sub(r"[^A-Za-z]", "", text)
    if len(letters) < 8:
        return False
    if letters.isupper() and len(text.split()) <= 8:
        return False
    vowels = len(re.findall(r"[aeiouAEIOU]", letters))
    return vowels / max(len(letters), 1) >= 0.18


def _heuristic_valid(hit: dict[str, Any]) -> bool:
    return bool(hit.get("legible"))


def _apply_yes_no(hits: list[dict[str, Any]], flag: str, yes_i: set[int], no_i: set[int], default_fn) -> None:
    for i, h in enumerate(hits, 1):
        if i in no_i:
            h[flag] = False
        elif i in yes_i:
            h[flag] = True
        elif yes_i:
            h[flag] = False
        else:
            h[flag] = bool(default_fn(h))


def _apply_language(hits: list[dict[str, Any]], *, interest: str = "") -> str:
    """Language reader: heuristic legibility (no LLM on the Ask path)."""
    if not hits:
        return "No lines for a language pass."
    for h in hits:
        h["legible"] = _heuristic_legible(h)
    n_ok = sum(1 for h in hits if h.get("legible"))
    return f"{n_ok}/{len(hits)} lines legible."


def _apply_topic_validity(hits: list[dict[str, Any]], extra: dict[str, Any]) -> None:
    """Topical reader: sign off on textual validity."""
    yes_i = _index_set(extra.get("valid"))
    no_i = _index_set(extra.get("junk") or extra.get("invalid"))
    _apply_yes_no(hits, "valid", yes_i, no_i, _heuristic_valid)
    for h in hits:
        if not h.get("legible"):
            h["valid"] = False


def _eligible_hits(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [h for h in hits if h.get("legible") and h.get("valid")]


def _shown_claim_score(hit: dict[str, Any]) -> float:
    """The score the desk compares with the claim bar."""
    return max(
        float(hit.get("similarity") or 0),
        float(hit.get("concept_similarity") or 0),
    )


def _clears_similar_bar(hit: dict[str, Any], floor: float | None = None) -> bool:
    """Ask cosine or the sentence score is at the claim bar."""
    if floor is None:
        floor = claim_sim()
    if hit.get("exact_match") or hit.get("concept_hold"):
        return True
    return _shown_claim_score(hit) >= floor


def _ensure_claim_signed(hit: dict[str, Any]) -> bool:
    """Let a clearing line through when language never stamped it.

    Only the shortlist is marked legible. Not Followed leftovers are the
    same archive lines, unread by that pass. An explicit rejection stays out.
    """
    if hit.get("legible") is False or hit.get("valid") is False:
        return False
    if hit.get("legible") and hit.get("valid"):
        return True
    if not _heuristic_legible(hit):
        return False
    hit["legible"] = True
    hit["valid"] = True
    return True


def _drop_held_from_unfollowed(state: ResearchState) -> None:
    """A line on Matches does not also stay in Not Followed."""
    held = {_hit_key(h) for h in (state.get("approved_hits") or []) if h.get("approved")}
    held_fp = {
        _text_fingerprint(h)
        for h in (state.get("approved_hits") or [])
        if h.get("approved") and _text_fingerprint(h)
    }
    state["_unfollowed"] = [
        h
        for h in (state.get("_unfollowed") or [])
        if _hit_key(h) not in held
        and (not _text_fingerprint(h) or _text_fingerprint(h) not in held_fp)
    ]


def _hit_key(hit: dict[str, Any]) -> tuple[Any, Any]:
    return (hit.get("table"), hit.get("id"))


def _text_fingerprint(hit: dict[str, Any]) -> str:
    """Normalize line text so near-duplicate rows (same verse, different id) collide."""
    t = hit.get("match_text") or hit.get("text") or hit.get("full_text") or ""
    return scriblerus_search.normalize_for_dedupe(str(t))[:180]


def _known_hit_keys(state: ResearchState) -> set[tuple[Any, Any]]:
    """Already held or already left aside — do not Sense them again on widen."""
    keys: set[tuple[Any, Any]] = set()
    for h in state.get("approved_hits") or []:
        keys.add(_hit_key(h))
    for h in state.get("_unfollowed") or []:
        keys.add(_hit_key(h))
    return keys


def _known_text_fingerprints(state: ResearchState) -> set[str]:
    fps: set[str] = set()
    for h in state.get("approved_hits") or []:
        fp = _text_fingerprint(h)
        if fp:
            fps.add(fp)
    for h in state.get("_unfollowed") or []:
        fp = _text_fingerprint(h)
        if fp:
            fps.add(fp)
    return fps


def _is_known_hit(hit: dict[str, Any], keys: set[tuple[Any, Any]], texts: set[str]) -> bool:
    if _hit_key(hit) in keys:
        return True
    fp = _text_fingerprint(hit)
    return bool(fp) and fp in texts


def _approve_hits(state: ResearchState, hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Agent 4 stamp — only dual-signed lines. Keep list ordered by Sense fitness."""
    approved = list(state.get("approved_hits") or [])
    seen = {_hit_key(h) for h in approved}
    fresh: list[dict[str, Any]] = []
    below_drop: list[dict[str, Any]] = []
    relation = (state.get("relation") or "similar").lower()
    floor = _sense_floor(state) if relation == "similar" else None
    ask_text = str(state.get("research_interest") or state.get("focus") or "")
    if relation == "similar":
        _score_period_fork_sentences(hits, ask_text)
    for h in hits:
        if relation == "similar" and not _period_fork_floor_met(h):
            continue
        if relation == "similar" and _kinship_leak(ask_text, h):
            continue
        # Phrase Asks: single-word drift (Iliad "speech" for free speech) is
        # never a Match — even when Ask cosine clears the claim bar.
        if relation == "similar" and _lone_word_drift(ask_text, h):
            continue
        sim = float(h.get("similarity") or 0)
        concept = float(h.get("concept_similarity") or 0)
        # Language stamps only the shortlist. A Not Followed line that
        # already clears the bar is the same kind of archive line.
        if relation == "similar" and _clears_similar_bar(h):
            if not _ensure_claim_signed(h):
                continue
            if concept >= claim_sim():
                h["concept_hold"] = True
        elif not (h.get("legible") and h.get("valid")):
            continue
        # Soft-fill may sit below the Sense floor; claim holds still need the floor.
        if (
            floor is not None
            and sim < floor
            and not h.get("exact_match")
            and not h.get("soft_fill")
            and not h.get("concept_hold")
            and concept < claim_sim()
            and not _vocab_lane_hold(h)
        ):
            continue
        tagged = dict(h)
        tagged["approved"] = True
        tagged["approvals"] = int(tagged.get("approvals") or 0) + 1
        key = _hit_key(tagged)
        if key in seen:
            for existing in approved:
                if _hit_key(existing) == key:
                    existing["approvals"] = int(existing.get("approvals") or 1) + 1
                    existing["approved"] = True
                    if sim > float(existing.get("similarity") or 0):
                        existing["similarity"] = tagged.get("similarity")
                    if tagged.get("exact_match"):
                        existing["exact_match"] = True
                    if tagged.get("soft_fill"):
                        existing["soft_fill"] = True
                    if tagged.get("concept_hold"):
                        existing["concept_hold"] = True
                    if float(tagged.get("concept_similarity") or 0) > float(
                        existing.get("concept_similarity") or 0
                    ):
                        existing["concept_similarity"] = tagged.get("concept_similarity")
                    break
            continue
        seen.add(key)
        approved.append(tagged)
        fresh.append(tagged)
    state["approved_hits"] = _rank_hits_by_sense(approved, relation=relation)
    if below_drop:
        print("** BLAM! (below drop): ", below_drop)
        _park_as_unfollowed(state, below_drop, reason="below_claim")
    return fresh


def _soft_fill_nearest_ask_hits(
    state: ResearchState,
    ask: str,
    *,
    want: int = SOFT_FILL_TARGET,
    floor: float = SOFT_FILL_FLOOR,
    min_n: int = SOFT_FILL_MIN_N,
) -> int:
    """Similar Matches are not padded with neighbors under the claim bar.

    A sterile Ask leaves those lines in Not Followed.
    """
    del state, ask, want, floor, min_n
    return 0


def _prune_below_floor_holds(state: ResearchState) -> int:
    """
    Drop accumulated Matches that sit below the Ask floor into Not Followed.

    Widen / ask-rescoring can leave low ask-cosine rows stamped approved; they
    drag mean_sim under the claim bar and look like Matches.
    """
    relation = (state.get("relation") or "similar").lower()
    if relation != "similar":
        return 0
    ask = str(state.get("research_interest") or state.get("focus") or "").strip()
    approved = [h for h in (state.get("approved_hits") or []) if h.get("approved")]
    motif_on_desk = any(
        h.get("exact_match") or _exact_claim_hit(ask, h) for h in approved
    )
    keep: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for h in approved:
        if _hit_hold_worthy(h, ask=ask, motif_on_desk=motif_on_desk):
            keep.append(h)
            continue
        tagged = dict(h)
        tagged["followed"] = False
        tagged["aside_reason"] = "below_floor"
        tagged.pop("approved", None)
        dropped.append(tagged)
    if not dropped:
        return 0
    state["approved_hits"] = _rank_hits_by_sense(keep, relation=relation)
    prior = list(state.get("_unfollowed") or [])
    seen = {_hit_key(h) for h in prior}
    seen_fp = {_text_fingerprint(h) for h in prior if _text_fingerprint(h)}
    for h in dropped:
        key = _hit_key(h)
        fp = _text_fingerprint(h)
        if key in seen or (fp and fp in seen_fp):
            continue
        seen.add(key)
        if fp:
            seen_fp.add(fp)
        prior.append(h)
    state["_unfollowed"] = _trim_unfollowed(prior, relation=relation)
    return len(dropped)


def _park_bare_under_concept(state: ResearchState) -> int:
    """A bare cosine neighbor yields to a line the sentence already held.

    The groan line at 0.41 clears a low floor and names neither the Ask nor
    the path. Once a held sentence has a line, that neighbor goes to Not
    followed.
    """
    relation = (state.get("relation") or "similar").lower()
    if relation != "similar":
        return 0
    ask = str(state.get("research_interest") or state.get("focus") or "").strip()
    approved = [h for h in (state.get("approved_hits") or []) if h.get("approved")]
    concept = [
        float(h.get("concept_similarity") or 0)
        for h in approved
        if h.get("concept_hold")
    ]
    if not concept:
        return 0
    bar = max(concept)
    keep: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for h in approved:
        # A line that itself clears the floor stays. Only a neighbor under
        # the floor yields, so a later concept hit does not wipe the list.
        bare = (
            _is_bare_cosine_hit(ask, h)
            and _shown_claim_score(h) < claim_sim()
            and float(h.get("similarity") or 0) < bar
        )
        if not bare:
            keep.append(h)
            continue
        tagged = dict(h)
        tagged["followed"] = False
        tagged["aside_reason"] = "below_concept"
        tagged.pop("approved", None)
        dropped.append(tagged)
    if not dropped:
        return 0
    state["approved_hits"] = _rank_hits_by_sense(keep, relation=relation)
    prior = list(state.get("_unfollowed") or [])
    seen = {_hit_key(h) for h in prior}
    seen_fp = {_text_fingerprint(h) for h in prior if _text_fingerprint(h)}
    for h in dropped:
        key = _hit_key(h)
        fp = _text_fingerprint(h)
        if key in seen or (fp and fp in seen_fp):
            continue
        seen.add(key)
        if fp:
            seen_fp.add(fp)
        prior.append(h)
    state["_unfollowed"] = _trim_unfollowed(prior, relation=relation)
    _note(
        state,
        "validator",
        (
            f"Moved {len(dropped)} bare cosine hit(s) into Not followed. "
            f"A held sentence scores {bar:.2f}."
        ),
    )
    return len(dropped)


# (anchor, clip) → sentence cosine. Later loops of one Ask do not re-embed.
_sentence_clip_cache: dict[tuple[str, str], float] = {}


def reset_search_caches() -> None:
    """Drop per-process memo tables so one Ask cannot inherit another's model output."""
    for cache in (
        _contrary_pole_cache, _period_fork_cache, _pole_archive_cache,
        _claim_stem_cache, _period_spelling_cache, _probe_sentence_cache,
        _probe_line_rows, _concept_retrieval_cache, _ask_cousin_stem_cache,
        _sentence_clip_cache, _similar_cue_cache,
    ):
        cache.clear()
    _last_contrary_tried.clear()


def _line_sentence(hit: dict[str, Any]) -> str:
    """The line as one sentence for Ask↔sentence cosine.

    Prefer focused display text over a leftover swamp ``match_text``. Motif
    inject / enrich should already set ``match_text`` to the Motif window;
    this path stays cheap when a legacy hit still carries a chapter head.
    """
    display = str(hit.get("text") or hit.get("full_text") or "").strip()
    seed = str(hit.get("match_text") or "").strip()
    form = str(hit.get("sense_claim_form") or "").strip().lower()
    raw = display or seed
    # Cheap Motif check: prefer display when it already names the form.
    if form and display and form in display.lower():
        raw = display
    elif form and seed and form in seed.lower() and (
        not display or form not in display.lower()
    ):
        try:
            picked = scriblerus_search._sentence_containing_lexical(seed, form)
        except Exception:
            picked = None
        if picked and picked.strip():
            raw = picked.strip()
    flat = " ".join(raw.split())
    chosen = ""
    for part in _split_sentences(flat):
        if len(part.split()) >= 5:
            chosen = part.strip()
            break
    if not chosen:
        chosen = flat
    words = chosen.split()
    clip = " ".join(words[:40])
    if form and words and form not in clip.lower():
        for i in range(0, max(0, len(words) - 39)):
            window = " ".join(words[i : i + 40])
            if form in window.lower():
                return window
    return clip


def _is_cut_sentence(hit: dict[str, Any]) -> bool:
    """The desk line stops mid-phrase. A finished sentence or verse line does not.

    "Of his purging and vomiting, see a full" is a note cut off. It must not
    inherit a path sentence. "For food digested takes another name." is whole.
    """
    shown = _first_line(hit) or _line_sentence(hit)
    flat = " ".join(shown.split()).strip()
    if len(flat.split()) < 5:
        return True
    return flat[-1] not in ".!?;:,—–-\"'”’)"


def _best_held_sentence(ask: str) -> tuple[str, float] | None:
    """The conceptual sentence the path judge held, and its cosine to the Ask.

    That cosine may sit under the claim bar. The bar decides which lines are
    Matches. It does not decide whether the sentence is asked.
    """
    key = _interest_label(ask).strip().lower()
    bucket = (_probe_sentence_cache.get(key) or {}).get("meta") or {}
    best: tuple[str, float] | None = None
    for _word, meta in bucket.items():
        if not isinstance(meta, dict) or not meta.get("sentence_hold"):
            continue
        text = str(meta.get("sentence_text") or "").strip()
        full = float(meta.get("sentence_full") or 0.0)
        if not text or full <= 0:
            continue
        if best is None or full > best[1]:
            best = (text, full)
    return best


def _cached_cosines(
    anchor: str,
    texts: list[str],
    score_against,
) -> list[float | None]:
    anchor_key = " ".join((anchor or "").split()).lower()
    out: list[float | None] = [None] * len(texts)
    missing_i: list[int] = []
    missing: list[str] = []
    for i, text in enumerate(texts):
        clip = " ".join(str(text or "").split())
        cached = _sentence_clip_cache.get((anchor_key, clip.lower()))
        if clip and cached is None:
            missing_i.append(i)
            missing.append(clip)
        elif cached is not None:
            out[i] = cached
    if not missing:
        return out
    scored = score_against(anchor, missing) or []
    if len(scored) != len(missing):
        scored = [None] * len(missing)
    for i, clip, score in zip(missing_i, missing, scored):
        if score is None:
            continue
        value = float(score)
        _sentence_clip_cache[(anchor_key, clip.lower())] = value
        out[i] = value
    return out


def _sentence_boost_considered(
    state: ResearchState,
    *,
    score_against=None,
) -> int:
    """Sentence-check every line already in consideration. A higher score boosts it.

    Consideration is Matches and Not Followed. The check never lowers a line.
    A Not Followed line whose own sentence cosine clears the claim bar moves to Matches.
    """
    relation = (state.get("relation") or "similar").lower()
    if relation != "similar":
        return 0
    ask = str(state.get("research_interest") or state.get("focus") or "").strip()
    if not ask:
        return 0
    score_against = score_against or _cosines_against
    approved = [h for h in (state.get("approved_hits") or []) if h.get("approved")]
    aside = list(state.get("_unfollowed") or [])
    seen: set[tuple[Any, Any]] = set()
    lines: list[dict[str, Any]] = []
    for hit in approved + aside:
        key = _hit_key(hit)
        if key in seen:
            continue
        seen.add(key)
        lines.append(hit)
    if not lines:
        return 0
    clips = [_line_sentence(hit) for hit in lines]
    ask_scores = _cached_cosines(ask, clips, score_against)
    held = _best_held_sentence(ask)
    near_scores = (
        _cached_cosines(held[0], clips, score_against)
        if held
        else [None] * len(lines)
    )
    floor = claim_sim()
    keep_floor = _summary_keep_floor(held[1]) if held is not None else floor
    claim = None
    if held is not None:
        claim = _claim_stem_cache.get(
            (
                _interest_label(ask).strip().lower(),
                " ".join(held[0].split()).lower(),
            )
        )
    boosted = 0
    for hit, ask_s, near_s in zip(lines, ask_scores, near_scores):
        if hit.get("legible") is False or hit.get("valid") is False:
            continue
        cut = _is_cut_sentence(hit)
        if ask_s is not None:
            # Always visible, including on lines that stay in Not Followed.
            hit["sentence_similarity"] = round(float(ask_s), 4)
        if cut:
            hit.pop("concept_hold", None)
            continue
        current = max(
            float(hit.get("similarity") or 0),
            float(hit.get("concept_similarity") or 0),
        )
        lift = current
        if ask_s is not None and float(ask_s) > lift:
            lift = float(ask_s)
        # The line's own cosine to the conceptual sentence. It counts only
        # when the line carries that summary. A nearby couplet does not.
        carries = (
            held is not None
            and near_s is not None
            and _carries_summary(hit, held[0], claim)
        )
        if carries and float(near_s) > lift:
            lift = float(near_s)
        if lift <= current + 0.005 and not (
            carries and float(near_s or 0) >= keep_floor
        ):
            continue
        if lift > current + 0.005:
            hit["concept_similarity"] = round(lift, 4)
        elif carries:
            hit["concept_similarity"] = round(float(near_s), 4)
        if carries and float(near_s or 0) >= keep_floor:
            hit["concept_hold"] = True
            if held is not None:
                hit["concept_sentence"] = held[0]
        boosted += 1
    # A clipped note is not a conceptual match, even if it already landed.
    cut_hits = [
        h
        for h in approved
        if _is_cut_sentence(h) and not h.get("exact_match")
    ]
    if cut_hits:
        drop_keys = {_hit_key(h) for h in cut_hits}
        state["approved_hits"] = [
            h for h in approved if _hit_key(h) not in drop_keys
        ]
        approved = [h for h in state["approved_hits"] if h.get("approved")]
        prior = list(state.get("_unfollowed") or [])
        seen = {_hit_key(h) for h in prior}
        for hit in cut_hits:
            hit["aside_reason"] = "fragment"
            hit["followed"] = False
            hit.pop("approved", None)
            hit.pop("concept_hold", None)
            if _hit_key(hit) in seen:
                continue
            seen.add(_hit_key(hit))
            prior.append(hit)
        state["_unfollowed"] = prior
    # Not Followed → Matches only via Motif seat / unsupported bar — not the 0.40 floor.
    promote: list[dict[str, Any]] = []
    approved_keys = {_hit_key(h) for h in approved}
    for hit in aside:
        if _is_cut_sentence(hit):
            hit["aside_reason"] = "fragment"
            hit.pop("concept_hold", None)
            continue
        if _hit_key(hit) in approved_keys:
            continue
        if not _ensure_claim_signed(hit):
            continue
        if not _similar_pass_for_matches([hit], ask):
            continue
        tagged = dict(hit)
        tagged["approved"] = True
        tagged["followed"] = True
        tagged.pop("aside_reason", None)
        promote.append(tagged)
        approved_keys.add(_hit_key(hit))
    moved = 0
    if promote:
        _approve_hits(state, promote)
        before = {_hit_key(h) for h in approved}
        moved = sum(
            1
            for h in (state.get("approved_hits") or [])
            if h.get("approved") and _hit_key(h) not in before
        )
        _drop_held_from_unfollowed(state)
    _park_bare_under_concept(state)
    if boosted or moved:
        _note(
            state,
            "validator",
            (
                f"Sentence check boosted {boosted} considered line(s); "
                f"{moved} clearing line(s) moved onto Matches."
            ),
        )
    return moved or boosted


def _exact_admit_ok(hit: dict[str, Any]) -> bool:
    """Exact Motif lines may be short verse — do not reject on crumb char floor alone."""
    text = hit.get("match_text") or hit.get("text") or hit.get("full_text") or ""
    cleaned = scriblerus_search.clean_display_text(str(text))
    if not cleaned:
        return False
    if scriblerus_search.is_apparatus_line(cleaned):
        return False
    if scriblerus_search.is_title_or_contents_line(cleaned):
        return False
    if scriblerus_search.is_searchable_sense_text(
        cleaned,
        table=str(hit.get("table") or "") or None,
        category=str(hit.get("category") or "") or None,
    ):
        return True
    # Short exact verse (Hermit "Horror of horrors…") — word count is enough.
    words = re.findall(r"[a-zA-Z']+", cleaned)
    return len(words) >= 4


def _admit_exact_matches(state: ResearchState, query: str) -> int:
    """
    Promote exact lexical hits from the Sense pool into approved even when they
    fell outside the usual target_n shortlist. Returns how many were newly held.

    Similar only — on Contrary/Orthogonal, Ask-token presence is not a claim.
    """
    q = (query or "").strip()
    if not q:
        return 0
    if (state.get("relation") or "similar").lower() != "similar":
        return 0
    pool = list(state.get("_sense_pool") or []) + list(state.get("_pass_hits") or [])
    # Also rescue exacts wrongly parked in Not followed earlier this thread.
    pool = pool + list(state.get("_unfollowed") or [])
    exacts = [h for h in pool if _exact_claim_hit(q, h) and _exact_admit_ok(h)]
    if not exacts:
        return 0
    for h in exacts:
        h["exact_match"] = True
        _stamp_exact_surface(q, h)
        # Exact lines that never ran language/topic still need dual-sign stamps
        # to clear _approve_hits — treat as signed when the token is exact.
        if h.get("legible") is None or h.get("legible") is False:
            h["legible"] = True
        if h.get("valid") is None or h.get("valid") is False:
            h["valid"] = True
    before = len([h for h in (state.get("approved_hits") or []) if h.get("approved")])
    _approve_hits(state, exacts)
    after = len([h for h in (state.get("approved_hits") or []) if h.get("approved")])
    added = max(0, after - before)
    if added:
        # Pull admitted keys out of Not followed so they do not linger as asides.
        held = {_hit_key(h) for h in (state.get("approved_hits") or [])}
        held_fp = {
            _text_fingerprint(h)
            for h in (state.get("approved_hits") or [])
            if _text_fingerprint(h)
        }
        state["_unfollowed"] = [
            h
            for h in (state.get("_unfollowed") or [])
            if _hit_key(h) not in held
            and (
                not _text_fingerprint(h)
                or _text_fingerprint(h) not in held_fp
            )
        ]
        _note(
            state,
            "validator",
            f"Admitted {added} exact lexical hit(s) beyond the usual shortlist.",
        )
    return added

def _is_phrase_ask(ask: str) -> bool:
    """A multi-word Ask names an idiom; its period forks say what it meant."""
    return len(scriblerus_search.content_keyword_spans(ask or "")) >= 2


def _lone_word_drift(ask: str, hit: dict[str, Any]) -> bool:
    """Phrase-Ask line that rides on one word's drift and has no period-fork support.

    A period *seat* (line names the cue) exempts. Bare period_relevance on a
    speech-only Iliad line must not.
    """
    if not _is_phrase_ask(ask):
        return False
    if hit.get("period_exact_hold") or hit.get("probe_exact"):
        return False
    # Thematic seat: sentence evidence clears the claim bar for the Ask.
    sent = float(
        hit.get("concept_similarity")
        or hit.get("sentence_similarity")
        or 0
    )
    if sent >= claim_sim():
        return False
    text = hit.get("full_text") or hit.get("match_text") or hit.get("text") or ""
    return scriblerus_search.lone_word_drift(ask, str(text))


def _kinship_leak(ask: str, hit: dict[str, Any]) -> bool:
    """Line that matches a phrase Ask only via a kinship compound (grand-children)."""
    if not _is_phrase_ask(ask):
        return False
    text = hit.get("full_text") or hit.get("match_text") or hit.get("text") or ""
    return scriblerus_search.kinship_compound_leak(ask, str(text))


def _sentence_evidence(hit: dict[str, Any]) -> float:
    """Displayed sentence / concept score used as the Similar tie-break."""
    for key in ("concept_similarity", "sentence_similarity"):
        if hit.get(key) is not None:
            return float(hit.get(key) or 0)
    return 0.0


def _stamp_exact_surface(ask: str, hit: dict[str, Any]) -> None:
    """Mark whether Motif exact is Ask-surface (Peachum) or inflection (intelligible)."""
    if not hit.get("exact_match"):
        hit.pop("exact_surface", None)
        return
    text = str(
        hit.get("match_text") or hit.get("text") or hit.get("full_text") or ""
    )
    hit["exact_surface"] = scriblerus_search.ask_surface_on_line(ask, text)


def similar_rank_signal(hit: dict[str, Any]) -> tuple[float, str]:
    """Order score for Similar. Displayed Ask % stays ``similarity``.

    Exact at/above the claim bar gets a +1.0 tier so Motif exact outranks bare
    cosine (dispel @ 0.26 burying disproportioned wings @ 0.22). Exact *under*
    the claim bar (Peachum spy-sense @ 0.32) competes on Ask only — no leapfrog.
    Inflection Motif under claim (intelligibility→intelligible) keeps a mid tier
    so long Motif prose is not buried by invent period forks.
    """
    ask = float(hit.get("similarity") or 0)
    if hit.get("exact_match") and ask >= claim_sim():
        return 1.0 + ask, "exact"
    if hit.get("exact_match") and hit.get("exact_surface") is False:
        # Morphology Motif (not Ask-surface): sit above bare period Ask seats.
        return 0.50 + ask, "exact_motif"
    if hit.get("exact_match"):
        return ask, "exact_soft"
    return ask, "ask"


def stamp_similar_rank(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Write ``rank_score`` / ``rank_source`` so the UI sorts exactly as the backend does."""
    for h in hits:
        score, source = similar_rank_signal(h)
        h["rank_score"], h["rank_source"] = round(score, 4), source
    return hits


def similar_rank_score(hit: dict[str, Any]) -> float:
    """Ordering score for Similar. Backend, evaluator and UI sort must agree."""
    return similar_rank_signal(hit)[0]


def similar_sort_key(hit: dict[str, Any]) -> tuple:
    """Claim-bar exact, then inflection Motif exact, then Ask / sentence scores."""
    ask = float(hit.get("similarity") or 0)
    if hit.get("exact_match") and ask >= claim_sim():
        exact_tier = 2
    elif hit.get("exact_match") and hit.get("exact_surface") is False:
        exact_tier = 1
    elif hit.get("dnb_alias_hold"):
        # Any DNB-resolved institution / proper-name Motif outranks soft cosine
        # on Ask-surface glue.
        exact_tier = 1
    else:
        exact_tier = 0
    return (
        exact_tier,
        1 if hit.get("dnb_alias_hold") else 0,
        similar_rank_score(hit),
        _sentence_evidence(hit),
    )


## this method is called by normal search functions... it is essential & in the main execution path
def _rank_hits_by_sense(
    hits: list[dict[str, Any]], *, relation: str = "similar"
) -> list[dict[str, Any]]:
    """Global fitness order — not table/author scan order, not widen-pass order."""
    rel = (relation or "similar").lower()
    if rel in {"opposite", "contrary"}:
        return sorted(
            hits,
            key=lambda h: (
                1 if _hit_contrary_claim_worthy(h) else 0,
                _contrary_tier_rank(h),
                *(
                    _antithesis_line_quality(h)
                    if h.get("contrary_via") == "antithesis_probe"
                    else (0, 0, 0)
                ),
                float(h.get("probe_similarity") or 0)
                if h.get("contrary_via") == "antithesis_probe"
                else 0.0,
                _goodness(float(h.get("similarity") or 0), "opposite"),
            ),
            reverse=True,
        )
    if rel == "similar":
        stamp_similar_rank(hits)
        return sorted(hits, key=similar_sort_key, reverse=True)
    return sorted(
        hits,
        key=lambda h: (
            max(
                float(h.get("concept_similarity") or 0),
                _goodness(float(h.get("similarity") or 0), rel),
            ),
            float(h.get("similarity") or 0),
        ),
        reverse=True,
    )


def _expand_display_poems(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Prepare poem results for display without changing their search scores."""
    pending = [
        h for h in hits
        if h.get("table") == "poem_nodes"
        and not scriblerus_search.looks_like_footnote_hit(h.get("category"))
        and (h.get("display_unit") or {}).get("display_kind") not in {"footnote", "prose"}
        and (
            (h.get("display_unit") or {}).get("display_kind") != "verse"
            or len([
                line for line in str(h.get("full_text") or h.get("text") or "").splitlines()
                if line.strip()
            ]) < 2
        )
    ]
    if not pending:
        return hits

    from sqlalchemy import text
    from database import SessionLocal

    db = SessionLocal()
    expanded: dict[int, dict[str, Any] | None] = {}
    try:
        for hit in pending:
            row_id = hit.get("id")
            source = hit.get("source")
            if row_id is None or not source:
                _logger.warning("Cannot expand poem result without an id and source")
                expanded[id(hit)] = None
                continue
            row = db.execute(
                text("SELECT category FROM poem_nodes WHERE id = :id AND source = :source"),
                {"id": row_id, "source": source},
            ).fetchone()
            if row is None:
                _logger.warning("Cannot find poem result %s in %s", row_id, source)
                expanded[id(hit)] = None
                continue
            category = row[0]
            if scriblerus_search.looks_like_footnote_hit(category):
                expanded[id(hit)] = hit
                continue
            passage, unit = scriblerus_search.expand_display_unit(
                db, "poem_nodes", int(row_id), source, category,
                str(hit.get("match_text") or hit.get("text") or hit.get("full_text") or ""),
            )
            if not passage.strip():
                _logger.warning("Cannot expand poem result %s in %s", row_id, source)
                expanded[id(hit)] = None
                continue
            expanded[id(hit)] = {
                **hit,
                "text": passage,
                "full_text": passage,
                # Seed line in match_text must not outrank the couplet later
                # (Motif-exact UI preferred the shorter span and amputated verse).
                "match_text": passage,
                "display_unit": unit,
            }
    finally:
        db.close()
    return [
        result for h in hits if (result := expanded.get(id(h), h)) is not None
    ]


def _with_sound_revision(
    hits: list[dict[str, Any]],
    state: ResearchState,
    *,
    score: bool = True,
) -> list[dict[str, Any]]:
    """Sense order first. Sound labels/groups for the desk — never blends rank."""
    relation = (state.get("relation") or "similar").lower()
    ranked = _rank_hits_by_sense(hits, relation=relation)
    ask = (state.get("sense_query") or state.get("research_interest") or "").strip()
    try:
        cache_key = (ask, relation, bool(score), json.dumps(ranked, sort_keys=True))
    except (TypeError, ValueError) as exc:
        _logger.warning("Cannot cache sound revision for non-JSON hit data: %s", exc)
        cache_key = None
    if cache_key is not None and state.get("_sound_rev_key") == cache_key:
        cached = state.get("_sound_rev_hits")
        if isinstance(cached, list):
            return cached
    try:
        from training.dual_space import annotate_sense_hits_with_sound

        revised = annotate_sense_hits_with_sound(
            ask, ranked, relation=relation, score=score
        )
    except Exception as exc:
        print(f"sound revision skipped: {exc}")
        revised = ranked
    revised = _expand_display_poems(revised)
    if cache_key is not None:
        state["_sound_rev_key"] = cache_key
        state["_sound_rev_hits"] = revised
    return revised


def _stats(hits: list[dict[str, Any]], target_n: int) -> dict[str, Any]:
    n = len(hits)
    sims = [float(h.get("similarity") or 0) for h in hits]
    mean = sum(sims) / n if n else 0.0
    sources = {h.get("source") for h in hits if h.get("source")}
    channels = {h.get("channel") for h in hits if h.get("channel")}
    return {
        "count": n,
        "target": target_n,
        "mean_similarity": round(mean, 3),
        "source_n": len(sources),
        "channels": sorted(str(c) for c in channels),
    }


def _stat_verdict(stats: dict[str, Any], *, outside: list[str] | None = None) -> Verdict:
    n, mean = stats["count"], stats["mean_similarity"]
    if n == 0:
        return "narrow"
    if mean < RESEARCH_ON_TARGET_MEAN:
        return "wide" if n >= 6 else "narrow"
    if n < 3:
        return "narrow"
    return "on_target"


def _intent(state: ResearchState) -> ResearchState:
    """Agent 1: question to me, or a research interest? Skip Ollama on research Asks."""
    msg = (state.get("user_message") or "").strip()
    _log_user(state)
    kind, interest = classify_intent(msg)
    state["intent_kind"] = kind
    if kind == "direct":
        raw = _chat(INTENT, msg, json_mode=True)
        data = _parse_json(raw)
        parsed_kind = str(data.get("kind") or "").strip().lower()
        if parsed_kind == "research":
            kind = "research"
            interest = str(data.get("interest") or interest or msg).strip()
            state["intent_kind"] = kind
        else:
            state["research_interest"] = ""
            state["phase"] = "intent"
            state["awaiting_user"] = True
            answer = str(data.get("answer") or "").strip()
            if not answer and raw:
                answer = raw[:800]
            _append(state, "framer", answer or DIRECT_FALLBACK)
            return state
    interest = _interest_label(interest or msg)
    incoming = (state.get("sense_query") or "").strip()
    # Prefer an explicit short sense_query from the client; else compress long pastes.
    raw_for_motif = incoming or interest or msg
    motif, how = _compress_to_sense_motif(raw_for_motif, state=state)
    if how != "as-is" and motif:
        _note(
            state,
            "framer",
            f"Long Ask compressed to motif {motif!r} ({how}).",
        )
    state["research_interest"] = motif or interest
    if not state.get("focus"):
        state["focus"] = state["research_interest"]
    state["sense_query"] = motif or _node_from_ask(raw_for_motif)
    if not (state.get("sense_query") or "").strip():
        state["phase"] = "brief"
        state["awaiting_user"] = False
        return state
    state["phase"] = "search"
    state["awaiting_user"] = False
    return state


def _node_from_ask(text: str) -> str:
    """Sense query is a short motif — long pastes are compressed first."""
    motif, _how = _compress_to_sense_motif(text)
    return motif


def _sense_node(state: ResearchState, msg: str) -> str:
    box = (state.get("sense_query") or "").strip()
    interest = (state.get("research_interest") or msg or "").strip()
    return _node_from_ask(box or interest)


def _emit_custom_progress(
    state: ResearchState,
    *,
    step: Any = None,
    partial: bool = False,
) -> None:
    """Push a live SSE tick from inside a long node (search batches, etc.).

    When ``partial`` is True (or held shortlist grew), also attach ``citations``
    so the desk can paint matches before reassess finishes.
    """
    try:
        from langgraph.config import get_stream_writer

        writer = get_stream_writer()
    except Exception:
        return
    if writer is None:
        return
    if step is not None:
        state["_progress_step"] = step
    ev = _status_event(state)
    approved = _with_sound_revision(
        [h for h in (state.get("approved_hits") or []) if h.get("approved")],
        state,
        score=False,
    )
    pass_hits = _with_sound_revision(
        list(state.get("_pass_hits") or state.get("hits") or []),
        state,
        score=False,
    )
    loops = int(state.get("loop_count") or 0)
    relation = (state.get("relation") or "similar").lower()
    # Live desk: first-retrieve shortlist streams as provisional Matches so far
    # (approved_n=0 so the UI does not stamp them authoritative). Widen/bear-down
    # loops skip this — they must not wipe a good first pass. Contrary still
    # filters near-zero noise (claim bar is negative cosine).
    # Similar: never stream Motif-less floor neighbors (unify→un-* at 0.40) as
    # Matches — same credential as ``_similar_pass_for_matches``.
    if approved:
        held = approved
    elif partial and loops == 0 and pass_hits:
        if relation in {"opposite", "contrary"}:
            held = [h for h in pass_hits if _hit_contrary_claim_worthy(h)]
        else:
            ask0 = str(
                state.get("research_interest") or state.get("sense_query") or ""
            ).strip()
            held = _similar_pass_for_matches(pass_hits, ask0)
    else:
        held = []
    want_partial = bool(held) and (bool(approved) or partial)
    payload = {
        **ev,
        "type": "partial" if want_partial else "preview",
        "step": step if step is not None else state.get("_progress_step"),
    }
    if want_partial and held:
        if relation not in {"opposite", "contrary"}:
            held = _decorate_similar_citations(held, state)
        payload["citations"] = held
        # Only stamp approved_n when Agent 4 has claimed — else the desk treats
        # the provisional shortlist as authoritative Matches.
        payload["approved_n"] = len(approved) if approved else 0
        if not approved:
            payload["pass_n"] = len(held)
    try:
        writer(payload)
    except Exception:
        pass


def _search(state: ResearchState) -> ResearchState:
    """Sense range first — no confirm, no user-facing echo of the query."""
    from database import SessionLocal

    node_q = (state.get("sense_query") or "").strip()
    tried = list(state.get("tried_queries") or [])
    if node_q and node_q.lower() not in {t.lower() for t in tried}:
        tried.append(node_q)
        state["tried_queries"] = tried
    limit_n = min(FAN_NODE, int(state.get("target_n") or TARGET_HITS))
    state["phase"] = "search"
    state["preview"] = _preview_for("search", state)
    # Emit tried_queries immediately so the desk can block duplicate retunes.
    _latency_mark(
        state,
        "search",
        q=node_q,
        loop=int(state.get("loop_count") or 0),
    )
    _emit_custom_progress(state, step="search-start")
    nodes: list[dict[str, Any]] = []
    db = SessionLocal()
    try:
        nodes = _run_sense(db, node_q, state, limit_n)
    finally:
        db.close()
    _latency_mark(
        state,
        "search.done",
        q=node_q,
        n=len(nodes),
        pool=len(state.get("_sense_pool") or []),
    )
    state["sense_hits"] = nodes
    state["sound_hits"] = []
    state["hits"] = list(nodes)
    state["_pass_hits"] = list(nodes)
    # Keep last scan segment until language stamps itself — avoids skipping prose bar.
    if not str(state.get("phase") or "").startswith("search"):
        state["phase"] = "search"
    state["awaiting_user"] = False
    _note(
        state,
        "archivist",
        f"Sense Sense-SLM/torch for {node_q!r}: {len(nodes)} lines at floor {_sense_floor(state):.2f} "
        f"({len(state.get('_nearby_queries') or [])} vector-neighbor queries cached).",
    )
    scoring_n = len(_under_consideration(state))
    state["preview"] = (
        f"{len(nodes)} on shortlist · {scoring_n} still scoring"
        if scoring_n
        else f"{len(nodes)} candidate lines"
    )
    _emit_custom_progress(state, step="search-done", partial=True)
    return state


def _language(state: ResearchState) -> ResearchState:
    """Language reader: sign off on legibility before Agent 4 may approve."""
    state["phase"] = "language"
    state["preview"] = _preview_for("language", state)
    _emit_custom_progress(state, step="language-start")
    hits = list(state.get("hits") or [])
    note = _apply_language(hits, interest=str(state.get("research_interest") or ""))
    state["hits"] = hits
    state["_pass_hits"] = list(hits)
    state["language_note"] = note
    state["awaiting_user"] = False
    n_ok = sum(1 for h in hits if h.get("legible"))
    n_drop = len(hits) - n_ok
    _note(state, "language", note or f"Language reader: {n_ok}/{len(hits)} legible.")
    state["preview"] = (
        f"{n_ok} legible"
        + (f" · {n_drop} dropped as illegible" if n_drop else "")
    )
    _emit_custom_progress(state, step="language-done", partial=True)
    return state


def _topic(state: ResearchState) -> ResearchState:
    """Agent 2: heuristic textual validity; no global topical summary."""
    state["phase"] = "topic"
    state["preview"] = _preview_for("topic", state)
    _emit_custom_progress(state, step="topic-start")
    hits = list(state.get("hits") or [])
    if not hits or not any(h.get("legible") for h in hits):
        for h in hits:
            h["valid"] = False
        state["topic"] = ""
        state["topic_note"] = "No legible Sense lines to sign."
        state["quote_setup"] = ""
        state["awaiting_user"] = False
        _note(state, "topic", state["topic_note"])
        state["preview"] = state["topic_note"]
        _emit_custom_progress(state, step="topic-empty")
        return state
    readable = [h for h in hits if h.get("legible")]
    for h in hits:
        h["valid"] = bool(h.get("legible"))
    n_valid = sum(1 for h in hits if h.get("valid"))
    n_legible = sum(1 for h in hits if h.get("legible"))
    state["emphasize"] = _emphasize_words(readable, list(state.get("emphasize") or []))
    note = f"{n_valid}/{n_legible} textually valid."
    state["topic"] = ""
    state["quote_setup"] = ""
    state["topic_note"] = note
    state["hits"] = hits
    state["_pass_hits"] = list(hits)
    state["sense_hits"] = [h for h in hits if h.get("channel") == "sense"]
    state["sound_hits"] = [h for h in hits if h.get("channel") == "sound"]
    state["awaiting_user"] = False
    _note(state, "topic", note)
    state["preview"] = note
    _emit_custom_progress(state, step="topic-done", partial=True)
    return state


def _echo(state: ResearchState) -> ResearchState:
    """Tag distinctive Sense lines as Sound seeds. Do not run Sound on Ask."""
    state["phase"] = "echo"
    state["preview"] = _preview_for("echo", state)
    _emit_custom_progress(state, step="echo-start")
    sense_hits = [
        h for h in (state.get("hits") or [])
        if h.get("channel") != "sound" and h.get("legible") and h.get("valid")
    ]
    if not sense_hits:
        state["echo_note"] = "No dual-signed Sense lines."
        state["awaiting_user"] = False
        _note(state, "echo", state["echo_note"])
        state["preview"] = state["echo_note"]
        _emit_custom_progress(state, step="echo-empty")
        return state
    echoes = _unique_high_matches(sense_hits, relation=(state.get("relation") or "similar").lower())
    echo_ids = {_hit_key(h) for h in echoes}
    for h in sense_hits:
        if _hit_key(h) in echo_ids:
            h["role"] = "echo"
    state["emphasize"] = _emphasize_words(sense_hits, list(state.get("emphasize") or []))
    state["hits"] = sense_hits
    state["_pass_hits"] = list(sense_hits)
    state["sense_hits"] = sense_hits
    state["sound_hits"] = []
    state["echo_note"] = f"{len(echoes)} distinctive line(s) tagged as Sound seeds."
    state["awaiting_user"] = False
    _note(state, "echo", state["echo_note"])
    state["preview"] = state["echo_note"]
    _emit_custom_progress(state, step="echo-done", partial=True)
    return state


def _unused_queries(state: ResearchState, candidates: list[str]) -> list[str]:
    tried = {t.lower() for t in (state.get("tried_queries") or [])}
    out: list[str] = []
    seen: set[str] = set()
    for raw in candidates:
        q = (raw or "").strip()
        if not q:
            continue
        key = q.lower()
        if key in tried or key in seen:
            continue
        seen.add(key)
        out.append(q)
    return out


def _next_sense_query(state: ResearchState) -> str:
    """Next Sense query by typed fan-out priority.

    Similar: curated_motif → period_spelling → sentence-ranked neighbors
    → period_fork / aside (from cache). The sentence test orders word-bank
    neighbors only. A period spelling stays on edit distance.
    Contrary: optional Motif antonyms only — never Sense SLM (gte-small) cousins (butterfly→moth
    is same-category, not antithesis). No hand map ⇒ no auto-widen; pad / user
    Similar-on-pole stays the path for unmapped Asks.
    """
    orig = (state.get("research_interest") or state.get("focus") or "").strip()
    axis = (state.get("relation") or "similar").lower()
    orig_forms = {
        f.lower()
        for span in re.findall(r"[a-z]+(?:-[a-z]+)?", orig.lower())
        for f in scriblerus_search._english_inflection_variants(span)
    }
    state.pop("_widen_pick_relation", None)
    state.pop("_widen_pick_ecco_n", None)

    def usable(q: str, *, semantic: bool) -> bool:
        if not _widen_query_ok(orig, q, semantic=semantic):
            return False
        # Don't burn a widen loop on Ask inflection variants (already lexical).
        if q.strip().lower() in orig_forms:
            return False
        return True

    def pick(q: str, relation: str) -> str:
        meta = _widen_meta_for(state, q)
        state["_widen_pick_relation"] = relation or meta.get("relation") or ""
        if meta.get("ecco_n") is not None:
            state["_widen_pick_ecco_n"] = meta.get("ecco_n")
        elif relation == "period_vocab":
            try:
                from training import period_vocab

                n = period_vocab.ecco_freq(q)
                if n:
                    state["_widen_pick_ecco_n"] = n
            except Exception:
                pass
        return q

    if axis in {"opposite", "contrary"}:
        # Poles already on this search. Do not invent here. Reassess calls
        # this on the way out, and a cache miss would start another Ollama
        # round after the lines have already been measured.
        named = [
            str(c.get("concept") or "").strip()
            for c in (state.get("_contrary_concepts") or [])
            if str(c.get("concept") or "").strip()
        ]
        ants = _unused_queries(
            state, [q for q in named if usable(q, semantic=True)]
        )
        if ants:
            _note_widen_meta(state, ants, "antithesis_motif")
            return pick(ants[0], "antithesis_motif")
        from_ant = _unused_queries(
            state,
            [
                q
                for q in (state.get("_nearby_queries") or [])
                if usable(q, semantic=True)
                and _widen_meta_for(state, q).get("relation") == "antithesis_motif"
            ],
        )
        if from_ant:
            return pick(from_ant[0], "antithesis_motif")
        return ""

    curated_all = [
        q for q in _motif_synonym_queries(orig) if usable(q, semantic=True)
    ]
    # Motif already names the Ask family — do not waste loops on disproportiond /
    # disproportionate full-corpus scans (254s, n=0) when Motif exact is held.
    motif_held = any(
        h.get("approved")
        and (h.get("exact_match") or _exact_claim_hit(orig, h))
        for h in (state.get("approved_hits") or [])
    )
    if motif_held:
        curated_all = [
            q for q in curated_all if not _same_path_family(q, orig)
        ]
    curated = _unused_queries(state, curated_all)
    if curated:
        _note_widen_meta(state, curated, "curated_motif")
        return pick(curated[0], "curated_motif")

    # DNB entity / periodical aliases (Society of Friends → Quakers) — general
    # offline map, not a hand Ask list. Before embedding lookalikes.
    dnb_q = _unused_queries(
        state,
        [q for q in _dnb_alias_queries(orig) if usable(q, semantic=True)],
    )
    if dnb_q:
        _note_widen_meta(state, dnb_q, "dnb_alias")
        return pick(dnb_q[0], "dnb_alias")

    # Archive spelling of a modern word, before embedding lookalikes.
    spellings = _unused_queries(state, _period_spelling_queries(orig))
    if spellings and not motif_held:
        _note_widen_meta(state, spellings, "period_spelling")
        return pick(spellings[0], "period_spelling")

    # Qwen / SLM period forks before embedding word-bank ∩ ECCO (disposd trap).
    # Shape only — embedding usable()/near_ask must not veto SLM-verified cues.
    # Note: loop-0 retrieve already marks forks tried; unused may be empty then.
    period_forks_fresh = _unused_queries(
        state,
        [
            q
            for q in _similar_period_forks_verified(orig, state)
            if _period_fork_shape_ok(orig, q)
        ],
    )
    print(
        BRIGHT_CYAN,
        "next_query period_forks: ",
        period_forks_fresh,
        " motif_held=",
        motif_held,
        " tried=",
        list(state.get("tried_queries") or [])[:8],
        RESET,
    )
    if period_forks_fresh:
        _note_widen_meta(state, period_forks_fresh, "period_fork")
        return pick(period_forks_fresh[0], "period_fork")

    # Motif claimed + SLM forks already lexically retrieved: stop embedding
    # cousins only when Motif is Ask-strong. Form-only Motif under the
    # consideration floor (utopia @ ~0.35 exact) must still widen conceptually.
    if motif_held:
        strong_motif = any(
            h.get("approved")
            and (h.get("exact_match") or _exact_claim_hit(orig, h))
            and float(h.get("similarity") or 0) >= claim_sim()
            for h in (state.get("approved_hits") or [])
        )
        if strong_motif:
            print(
                BRIGHT_RED,
                "next_query STOP — Ask-strong Motif held, SLM forks exhausted; "
                "no semantic_cousin.",
                RESET,
            )
            return ""
        print(
            BRIGHT_CYAN,
            "next_query — Motif form held but Ask-weak; allow conceptual widen.",
            RESET,
        )
    # Soft phrase desk (free speech cosine holds, no Motif exact): once invent
    # forks are lexically tried, do not full-search them again as chase_gold.
    if period_forks_fresh == [] and any(
        _widen_meta_for(state, q).get("relation") == "period_fork"
        for q in (state.get("tried_queries") or [])
    ):
        print(
            BRIGHT_RED,
            "next_query STOP — period forks already lexically seated.",
            RESET,
        )
        return ""

    # Embedding neighbors ∩ ECCO — last-resort sterile bait, not the invent path.
    period = _unused_queries(
        state,
        [q for q in _period_vocab_queries(orig) if usable(q, semantic=True)],
    )
    # Drop Ask-family truncations (foreknow for foreknowledge).
    period = [q for q in period if not _same_path_family(q, orig)]
    if period:
        _note_widen_meta(state, period, "period_vocab")
        return pick(period[0], "period_vocab")

    if _neighbor_judge_due(state):
        # Soft Matches already on the desk: skip the embedding sentence-judge fan.
        soft_desk = any(
            h.get("approved") for h in (state.get("approved_hits") or [])
        )
        if not soft_desk:
            judged = _unused_queries(
                state,
                _filter_sterile_cousins(
                    orig,
                    [
                        q
                        for q in _judged_neighbor_words(orig)
                        if usable(q, semantic=True)
                        and not _same_path_family(q, orig)
                    ],
                    state=state,
                ),
            )
            if judged:
                attested = [
                    q for q in judged if _judged_relation(q) == "period_vocab"
                ]
                pick_q = attested[0] if attested else judged[0]
                _stamp_judged_relations(state, judged)
                return pick(pick_q, _judged_relation(pick_q))

    # Period spellings already chosen for this Ask outrank modern cousins.
    period_spellings = _unused_queries(
        state,
        [
            q
            for q in (state.get("_nearby_queries") or [])
            if usable(q, semantic=True)
            and _widen_meta_for(state, q).get("relation") == "period_spelling"
        ],
    )
    if period_spellings:
        return pick(period_spellings[0], "period_spelling")

    # Period words already chosen for this Ask outrank modern Sense SLM (gte-small) cousins.
    period_forks = _unused_queries(
        state,
        [
            q
            for q in (state.get("_nearby_queries") or [])
            if usable(q, semantic=True)
            and _widen_meta_for(state, q).get("relation") == "period_fork"
        ],
    )
    if period_forks:
        return pick(period_forks[0], "period_fork")

    cousins = _unused_queries(
        state,
        _filter_sterile_cousins(
            orig,
            [
                q
                for q in _lexical_synonym_queries(orig)
                if usable(q, semantic=True) and not _same_path_family(q, orig)
            ],
            state=state,
        ),
    )
    if cousins:
        before = list(cousins)
        cousins = _verify_semantic_cousin_sense(orig, cousins)
        dropped = [w for w in before if w not in cousins]
        if dropped:
            _note(
                state,
                "widen",
                (
                    "Skipped sterile probes lacking same-sense backing: "
                    + ", ".join(repr(w) for w in dropped[:4])
                ),
            )
    if cousins:
        print(BRIGHT_RED, "next_query semantic_cousin fallback: ", cousins[:4], RESET)
        _note_widen_meta(state, cousins, "semantic_cousin")
        return pick(cousins[0], "semantic_cousin")

    # Cached seed_q / aside-mined cues — relation from earlier stamp when present.
    from_cache = _unused_queries(
        state,
        [
            q
            for q in (state.get("_nearby_queries") or [])
            if usable(q, semantic=True)
        ],
    )
    if from_cache:
        meta = _widen_meta_for(state, from_cache[0])
        return pick(from_cache[0], str(meta.get("relation") or "semantic_cousin"))
    return ""


def _bear_down_seed(state: ResearchState) -> str:
    """Best unused approved line — Sense that verse to hunt a higher cosine."""
    seeds = _comparable_bear_down_seeds(state, limit=1)
    return seeds[0] if seeds else ""


def _comparable_bear_down_seeds(
    state: ResearchState,
    *,
    band: float = BEAR_DOWN_PEER_BAND,
    limit: int = MAX_BEAR_DOWN_PATHS,
) -> list[str]:
    """
    Top held lines within ``band`` of the best score (echo preferred).

    When two exact/strong hits are peers (ribald → Chaucer + Tibbalds), return
    both so reassess can Sense each path instead of latching onto one work.
    """
    approved = [h for h in (state.get("approved_hits") or []) if h.get("approved")]
    if not approved:
        return []
    relation = (state.get("relation") or "similar").lower()
    ranked = sorted(
        approved,
        key=lambda h: (
            1 if h.get("role") == "echo" else 0,
            _goodness(float(h.get("similarity") or 0), relation),
        ),
        reverse=True,
    )
    best_g = _goodness(float(ranked[0].get("similarity") or 0), relation)
    peers: list[str] = []
    seen_work: set[str] = set()
    for h in ranked:
        g = _goodness(float(h.get("similarity") or 0), relation)
        if best_g - g > band:
            break
        line = _bear_down_probe(h, ask=str(state.get("research_interest") or ""))
        if not line:
            continue
        work = _hit_work(h).lower()
        # Prefer one seed per work so peer paths actually diverge.
        if work and work in seen_work and len(peers) >= 1:
            continue
        if work:
            seen_work.add(work)
        peers.append(line)
        if len(peers) >= limit:
            break
    return _unused_queries(state, peers)


def _bear_down_probe(hit: dict[str, Any], *, ask: str = "") -> str:
    """Short Sense probe from a held line — never paste an 18-word verse dump.

    Prefer a motif word from the line that is not already the Ask; fall back to
    a tight phrase (≤6 words) only when that still looks like a search term.
    """
    ask_l = (ask or "").strip().lower()
    ask_forms = {
        f.lower()
        for span in re.findall(r"[a-z]+(?:-[a-z]+)?", ask_l)
        for f in scriblerus_search._english_inflection_variants(span)
    }
    span = " ".join(
        str(hit.get("match_text") or hit.get("text") or hit.get("full_text") or "")
        .split("\n")[0]
        .split()
    )
    if not span:
        return ""
    # Short Ask that's already exact — do not dig with a paragraph.
    if ask_l and len(ask_l.split()) <= 2 and len(ask_l) <= 16:
        words = _content_words(span)
        for w in words:
            wl = w.lower()
            if wl in ask_forms or len(wl) < 5:
                continue
            if scriblerus_search.query_is_lexical_anchor(w):
                return w
        return ""
    # Longer Ask: keep a short phrase, not a whole clause.
    words = span.split()
    if len(words) <= 6 and len(span) <= 48:
        return span
    # Motif word from the line.
    for w in _content_words(span)[:8]:
        wl = w.lower()
        if wl in ask_forms or len(wl) < 5:
            continue
        return w
    return " ".join(words[:5]).strip()


def _elite_merge_hits(
    hits: list[dict[str, Any]],
    *,
    relation: str = "similar",
    band: float = MERGE_SCORE_BAND,
    floor_n: int = 6,
) -> list[dict[str, Any]]:
    """Keep the top score cluster across paths; always keep exact lexical hits."""
    if not hits:
        return []
    ranked = _rank_hits_by_sense(hits, relation=relation)

    def rank_score(hit: dict[str, Any]) -> float:
        return max(
            _shown_claim_score(hit),
            _goodness(float(hit.get("similarity") or 0), relation),
        )

    best = rank_score(ranked[0])
    elite = [
        h
        for h in ranked
        if best - rank_score(h) <= band
        or h.get("exact_match")
        or (relation == "similar" and _clears_similar_bar(h) and not _is_cut_sentence(h))
    ]
    # Dedup while preserving fitness order.
    seen: set[tuple[Any, Any]] = set()
    out: list[dict[str, Any]] = []
    for h in _rank_hits_by_sense(elite, relation=relation):
        key = _hit_key(h)
        if key in seen:
            continue
        seen.add(key)
        out.append(h)
    if len(out) >= floor_n:
        return out
    for h in ranked:
        key = _hit_key(h)
        if key in seen:
            continue
        seen.add(key)
        out.append(h)
        if len(out) >= max(floor_n, min(len(ranked), TARGET_HITS)):
            break
    return out


def _hit_work(hit: dict[str, Any]) -> str:
    return str(hit.get("work_title") or "").strip() or _work_label(hit) or "Untitled"


def _work_clusters(
    hits: list[dict[str, Any]], *, relation: str = "similar"
) -> list[tuple[str, list[dict[str, Any]], float]]:
    by: dict[str, list[dict[str, Any]]] = {}
    for h in hits:
        by.setdefault(_hit_work(h), []).append(h)
    out: list[tuple[str, list[dict[str, Any]], float]] = []
    for work, group in by.items():
        # mean = sum(float(x.get("similarity") or 0) for x in group) / len(group)
        mean = sum(_goodness(float(x.get("similarity") or 0), relation) for x in group) / len(group)
        out.append((work, group, mean))
    out.sort(key=lambda row: (row[2], len(row[1])), reverse=True)
    return out


def _focus_move(hits: list[dict[str, Any]], *, ask: str = "", relation: str = "similar") -> str:
    """Next narrowing taken from the retrieve: strongest work, and a line already on the list."""
    clusters = _work_clusters(hits, relation=relation)
    if not clusters:
        return ""
    multi = [c for c in clusters if len(c[1]) >= 2]
    work, group, _mean = (multi[0] if multi and multi[0][2] >= clusters[0][2] - 0.04 else clusters[0])
    best = max(group, key=lambda h: _goodness(float(h.get("similarity") or 0), relation))
    line = _seed_line(best)
    ask_n = re.sub(r"\s+", " ", ask or "").strip().lower()
    line_n = re.sub(r"\s+", " ", line).strip().lower()
    usable_line = bool(line) and line_n != ask_n and not (ask_n and ask_n in line_n)
    speaker = str(best.get("speaker") or "").strip()
    if speaker.lower() in {"", "no speaker", "none", "narrator"}:
        speaker = ""
    alt = ""
    if len(clusters) >= 2 and clusters[1][0] != work:
        alt = clusters[1][0]
    if speaker and alt:
        return f"Narrow to {work}, {speaker}, or {alt}."
    if speaker:
        return f"Narrow to {work}, or {speaker}."
    if usable_line and alt:
        return f"Narrow to {work}, or {alt} — closest: \u201c{line}\u201d."
    if usable_line:
        return f"Narrow to {work} — closest: \u201c{line}\u201d."
    if alt:
        return f"Narrow to {work}, or {alt}."
    return f"Narrow to {work}."


def _quality_note(hits: list[dict[str, Any]], *, ask: str = "", relation: str = "similar") -> str:
    """Free quality verdict plus a next move mined from the hits. No LLM."""
    n = len(hits)
    if not n:
        return "No close lines."
    # sims = [float(h.get("similarity") or 0) for h in hits]
    # mean = sum(sims) / n
    # hi = max(sims)
    # clusters = _work_clusters(hits)
    # ranked = [c[0] for c in clusters]
    # top_work, top_group, _ = clusters[0]
    # share = len(top_group) / n
    raw_sims = [float(h.get("similarity") or 0) for h in hits]
    goodness = [_goodness(s, relation) for s in raw_sims]
    mean_goodness = sum(goodness) / n
    best_i = max(range(n), key=lambda i: goodness[i])
    hi = raw_sims[best_i]
    mean = sum(raw_sims) / n
    clusters = _work_clusters(hits, relation=relation)
    ranked = [c[0] for c in clusters]
    top_work, top_group, _ = clusters[0]
    share = len(top_group) / n
    if len(ranked) > 3:
        works = f"{_join_names(ranked[:3])}, and {len(ranked) - 3} more"
    else:
        works = _join_names(ranked)
    on_target = ON_TARGET_GOODNESS.get(relation, ON_TARGET_GOODNESS["similar"])
    weak = mean_goodness < on_target
    # weak = mean < RESEARCH_ON_TARGET_MEAN
    split = len(ranked) >= 3 or (len(ranked) >= 2 and share < 0.6)
    # Qualitative only — raw Sense SLM (gte-small) % is ranking glue, not a claim to defend.
    if n < 3:
        where = ranked[0] if len(ranked) == 1 else works
        head = f"Thin: {n} hits in {where}."
    elif weak and split:
        head = f"Scatter across {works} ({n} hits)."
    elif weak:
        head = f"Unfocused in {top_work} ({n} hits)."
    elif len(ranked) == 1:
        head = f"Held in {top_work} ({n} hits)."
    else:
        head = f"Held across {works} ({n} hits)."
    if weak or n < 3 or split:
        move = _focus_move(hits, ask=ask, relation=relation)
        if move:
            return f"{head} {move}"
    elif len(ranked) >= 2:
        return f"{head} Closest sit in {top_work}."
    return head


def _reassess(state: ResearchState) -> ResearchState:
    """Approve this pass. Widen, wait for a tighter focus, or bear down on a good line."""
    state["phase"] = "reassess"
    state["preview"] = _preview_for("reassess", state)
    _latency_mark(
        state,
        "reassess",
        loop=int(state.get("loop_count") or 0),
        q=state.get("sense_query") or state.get("research_interest"),
    )
    _emit_custom_progress(state, step="reassess-start")
    hits = list(state.get("hits") or [])
    relation = (state.get("relation") or "similar").lower()
    this_pass = _eligible_hits(hits)
    this_n = len(this_pass)
    this_mean_goodness = (
        sum(_goodness(float(h.get("similarity") or 0), relation) for h in this_pass) / this_n
        if this_n else 0.0
    )
    target = int(state.get("target_n") or TARGET_HITS)
    ask_q = str(state.get("research_interest") or state.get("sense_query") or "")
    probe_q = str(state.get("sense_query") or "").strip()
    if relation == "similar" and _widen_meta_for(state, probe_q).get("relation") == "period_fork":
        for hit in hits + list(state.get("_sense_pool") or []):
            hit["period_fork"] = True
        _score_period_fork_sentences(hits + list(state.get("_sense_pool") or []), ask_q)
    # Similar Matches are the claim bar. Contrary still needs the ceiling.
    # Widen probes: if the Ask is sterile but the probe itself claimed archive
    # lines, keep those — do not re-score-wipe the offshoot.
    if relation == "similar":
        claim_pass = _has_sense_claim(this_pass, relation="similar", ask=ask_q)
    elif relation in {"opposite", "contrary"}:
        claim_pass = _has_sense_claim(this_pass, relation="opposite")
    else:
        claim_pass = bool(this_pass)
    probe_fanout = (
        relation == "similar"
        and bool(probe_q)
        and bool(ask_q.strip())
        and probe_q.strip().lower() != ask_q.strip().lower()
        and int(state.get("loop_count") or 0) > 0
    )
    if this_pass and relation in {"opposite", "contrary"}:
        strong = [h for h in this_pass if _hit_contrary_claim_worthy(h)]
        if strong:
            # Prefer Motif poles by probe strength; cap so one pole cannot flood.
            poles = [
                h for h in strong
                if _evaluate_contrary_hit(h)["tier"] in _CONTRARY_VALIDATED_TIERS
            ]
            poles = poles + [
                h
                for h in _each_pole_best_contrary(this_pass, poles)
                if _hit_contrary_claim_worthy(h)
            ]
            pole_keys = {_hit_key(h) for h in poles}
            geometric = [h for h in strong if _hit_key(h) not in pole_keys]
            poles = _pick_antithesis_holds(poles, max(len(poles), 1))
            hold = poles + geometric
            _approve_hits(state, hold)
            held_keys = {_hit_key(h) for h in hold}
            for h in this_pass:
                k = _hit_key(h)
                # print("DIAG", h.get("id"),
                #     "claim:", _hit_contrary_claim_worthy(h),
                #     "tier:", _evaluate_contrary_hit(h)["tier"],
                #     "in_poles:", k in pole_keys,
                #     "in_hold:", k in held_keys if 'held_keys' in dir() else None)
            rest = [
                h
                for h in this_pass
                if _hit_key(h) not in held_keys
                and not _clears_contrary_cosine_bar(h)
            ]
            
            if rest:
                print("** BLAM rest: ", rest)
                _park_as_unfollowed(state, rest, reason="below_claim")
            _note(
                state,
                "validator",
                (
                    f"Contrary claim: held {len(hold)} line(s) "
                    f"({len(poles)} with opposing-concept evidence · "
                    f"{len(geometric)} Ask-cosine only ≤ "
                    f"{contrary_ceiling():.2f}, not concept-validated)."
                ),
            )
        else:
            bar = [h for h in this_pass if _clears_contrary_cosine_bar(h)]
            if bar:
                _approve_hits(state, bar)
            print("@@ not clearing cosine: ", [[h.get("match_text", ""), h.get("similarity", "")] for h in this_pass if not _clears_contrary_cosine_bar(h)])
            print(BRIGHT_CYAN, "@@ does clear cosine bar: ", bar, RESET)
            parked = _park_as_unfollowed(
                state,
                [h for h in this_pass if not _clears_contrary_cosine_bar(h)],
                reason="below_claim",
            )
            if parked:
                best = min(float(h.get("similarity") or 0) for h in this_pass)
                _note(
                    state,
                    "validator",
                    (
                        f"Parked {parked} weak contrary neighbor(s) in Not followed "
                        f"(best {best:.2f} > {contrary_ceiling():.2f}; "
                        f"near-zero is not an opposite idea)."
                    ),
                )
    elif this_pass and relation == "orthogonal":
        _approve_hits(state, this_pass)
    elif this_pass and claim_pass and relation == "similar":
        to_match = _similar_pass_for_matches(this_pass, ask_q)
        if to_match:
            _approve_hits(state, to_match)
    elif this_pass and relation == "similar":

        # Loop 0: Motif seat / unsupported bar only — never the whole shortlist.
        if int(state.get("loop_count") or 0) == 0 and not probe_fanout:
            to_match = _similar_pass_for_matches(this_pass, ask_q)
            if to_match:
                _approve_hits(state, to_match)
                _note(
                    state,
                    "validator",
                    f"Baseline similarity pass (Loop 0): approved {len(to_match)} line(s) for target '{ask_q}'."
                )

        prior_range = any(
            float(h.get("similarity") or 0) >= RESEARCH_RANGE_MIN
            for h in (state.get("approved_hits") or [])
        )
        meta_rel = str(_widen_meta_for(state, probe_q).get("relation") or "")
        period_word = meta_rel in {"period_spelling", "period_fork"}
        probe_hits = (
            _prepare_probe_claim_hits(
                this_pass,
                probe_q,
                ask=ask_q,
                exact_ask_floor=None if prior_range else PERIOD_EXACT_ASK_FLOOR,
                period_word=period_word,
            )
            if probe_fanout
            else []
        )
        archive_hits = _concept_archive_hits(ask_q, probe_q) if probe_q else []

        if archive_hits:
            have = {_hit_key(h) for h in probe_hits}
            for hit in archive_hits:
                key = _hit_key(hit)
                if key in have:
                    continue
                probe_hits.append(hit)
                have.add(key)
        to_match = _similar_pass_for_matches(this_pass, ask_q)
        if to_match:
            _approve_hits(state, to_match)
        held_keys = {_hit_key(h) for h in to_match}

        if probe_hits:
            if ask_q and _negation_shape_probe_junk(ask_q, probe_q):
                probe_hits = []
            # Modern cousin probes (unify→signify): only period Motif seats, or
            # unsupported Ask-cosine — never floor-clearing probe flood.
            if probe_hits and not period_word:
                if not _motif_seat_held(probe_hits, ask_q):
                    bar = unsupported_approve_sim()
                    probe_hits = [
                        h
                        for h in probe_hits
                        if float(h.get("similarity") or 0) >= bar
                        or h.get("period_exact_hold")
                        or (ask_q and _exact_claim_hit(ask_q, h))
                    ]
            rivals = (
                _sterile_ask_rivals(state, probe_hits, ask=ask_q)
                if probe_hits
                else []
            )
            if rivals and not _motif_seat_held(rivals + probe_hits, ask_q):
                rivals = _similar_pass_for_matches(rivals, ask_q)
            if rivals:
                best_rival = max(float(h.get("similarity") or 0) for h in rivals)
                print(TEAL, "BEST RIVAL!!! ", best_rival, RESET)
                probe_hits = [
                    h
                    for h in probe_hits
                    if h.get("concept_hold")
                    or float(h.get("similarity") or 0) >= best_rival - 0.02
                ]
                hold = rivals + probe_hits
                if hold:
                    _approve_hits(state, hold)
                held_keys = {_hit_key(h) for h in hold}
                _note(
                    state,
                    "validator",
                    (
                        f"Kept {len(rivals)} stronger Ask neighbor(s) over weaker "
                        f"probe hold(s) via {probe_q!r} "
                        f"(best Ask {best_rival:.2f})."
                    ),
                )
            elif probe_hits:
                hold = probe_hits
                _approve_hits(state, hold)
                held_keys = {_hit_key(h) for h in hold}
                held_floor = (
                    PERIOD_EXACT_ASK_FLOOR
                    if any(h.get("period_exact_hold") for h in probe_hits)
                    else PROBE_HOLD_ASK_FLOOR
                )
                _note(
                    state,
                    "validator",
                    (
                        f"Period fan-out via {probe_q!r}: held {len(probe_hits)} "
                        f"line(s) with Ask-proximity ≥ {held_floor:.2f} "
                        f"(Ask {ask_q!r}; Sense % is Ask-cosine)."
                    ),
                )
            rest = [h for h in this_pass if _hit_key(h) not in held_keys]
            if rest:
                _park_as_unfollowed(state, rest, reason="below_floor 2")
            tried = list(state.get("_sterile_probes_tried") or [])
            if probe_q and probe_q.lower() not in {t.lower() for t in tried}:
                tried.append(probe_q)
                state["_sterile_probes_tried"] = tried[-_sterile_fanout_cap(state) :]
        else:
            holdable = _similar_pass_for_matches(this_pass, ask_q)
            if holdable:
                _approve_hits(state, holdable)
                held_keys = {_hit_key(h) for h in holdable}
                rest = [h for h in this_pass if _hit_key(h) not in held_keys]
                if rest:
                    _park_as_unfollowed(state, rest, reason="below_floor 3")
                best = max(float(h.get("similarity") or 0) for h in holdable)
                _note(
                    state,
                    "validator",
                    (
                        f"Held {len(holdable)} Ask line(s) "
                        f"(best {best:.2f}; Motif seat or unsupported ≥ "
                        f"{unsupported_approve_sim():.2f})."
                    ),
                )
            else:
                parked = _park_as_unfollowed(state, this_pass, reason="below_floor 4")
                if parked:
                    best = max(float(h.get("similarity") or 0) for h in this_pass)
                    _note(
                        state,
                        "validator",
                        (
                            f"Parked {parked} weak neighbor(s) in Not followed "
                            f"(best {best:.2f}; no Motif seat / below unsupported "
                            f"{unsupported_approve_sim():.2f})."
                        ),
                    )
    # Exact lexical hits that sat outside the usual shortlist still get held —
    # and expand target_n so “enough” / desk size match that reality.
    exact_extra = _admit_exact_matches(state, ask_q)
    pruned_n = _prune_below_floor_holds(state)
    if pruned_n:
        _note(
            state,
            "validator",
            f"Moved {pruned_n} below-floor hold(s) into Not followed (Ask floor {_sense_floor(state):.2f}).",
        )
    approved = list(state.get("approved_hits") or [])
    if exact_extra:
        target = max(target, len(approved))
        state["target_n"] = target
    pass_pool = list(
        state.get("_sense_pool") or state.get("_pass_hits") or hits
    )
    # Claim lines belong on Matches. Neighbors under the claim bar are asides.
    if relation == "similar" and ask_q:
        held_now = {_hit_key(h) for h in approved}
        held_fp = {
            _text_fingerprint(h) for h in approved if _text_fingerprint(h)
        }
        promote = []
        for h in pass_pool:
            key = _hit_key(h)
            fp = _text_fingerprint(h)
            if key in held_now or (fp and fp in held_fp):
                continue
            if not _hit_hold_worthy(h, ask=ask_q):
                continue
            if h.get("legible") is False or h.get("valid") is False:
                continue
            promote.append(h)
            held_now.add(key)
            if fp:
                held_fp.add(fp)
        if promote:
            _approve_hits(state, promote)
            _drop_held_from_unfollowed(state)
            approved = list(state.get("approved_hits") or [])
            target = max(target, len(approved))
            state["target_n"] = target
            _note(
                state,
                "validator",
                (
                    f"Promoted {len(promote)} claim line(s) "
                    f"(exact or ≥ {claim_sim():.2f}) onto Matches."
                ),
            )
    parked_bare = _park_bare_under_concept(state)
    if parked_bare:
        approved = [h for h in (state.get("approved_hits") or []) if h.get("approved")]
    # Lines Sense scored this pass but Agent 4 did not hold — retune bait.
    # Prefer the over-fetch pool; the shortlist alone is almost always all approved.
    approved_keys = {_hit_key(h) for h in approved}
    approved_texts = {_text_fingerprint(h) for h in approved if _text_fingerprint(h)}
    approved_lines = {_first_line(h).lower() for h in approved if _first_line(h)}
    skipped = []
    for h in pass_pool:
        if _hit_key(h) in approved_keys:
            continue
        fp = _text_fingerprint(h)
        if fp and fp in approved_texts:
            continue
        line = _first_line(h).lower()
        if line and line in approved_lines:
            continue
        if relation in {"opposite", "contrary"} and not _on_contrary_pair(h):
            continue
        tagged = dict(h)
        if h.get("legible") is False:
            tagged["aside_reason"] = "illegible"
        elif h.get("valid") is False:
            tagged["aside_reason"] = "unsigned"
        # elif relation in {"opposite", "contrary"}:
        #     # Do not reuse Similar's "below floor" — positive Ask cosine is
        #     # simply not contrary enough.
        #     tagged["aside_reason"] = (
        #         "not_contrary"
        #         if not _hit_contrary_claim_worthy(h)
        #         else "not_held"
        #     )
        elif float(h.get("similarity") or 0) < _sense_floor(state):
            tagged["aside_reason"] = "below_floor"
        elif relation == "similar" and _hit_hold_worthy(h, ask=ask_q):
            # Should have been promoted; never lie "below claim" on hold-floor kin.
            tagged["aside_reason"] = "not_held 2"
        elif relation == "similar":
            tagged["aside_reason"] = "below_floor"
        # else:
        #     tagged["aside_reason"] = "not_held 3"
        skipped.append(tagged)
    prior = list(state.get("_unfollowed") or [])
    seen_skip = {_hit_key(h) for h in prior}
    seen_skip_text = {_text_fingerprint(h) for h in prior if _text_fingerprint(h)}
    for h in skipped:
        key = _hit_key(h)
        fp = _text_fingerprint(h)
        if key in seen_skip or (fp and fp in seen_skip_text):
            continue
        seen_skip.add(key)
        if fp:
            seen_skip_text.add(fp)
        tagged = dict(h)
        tagged["followed"] = False
        prior.append(tagged)
    state["_unfollowed"] = _trim_unfollowed(prior, relation=relation)
    
    if relation == "similar" and ask_q:
        _latency_mark(state, "concept_sentence")
        if _keep_concept_sentence_hits(state):
            approved = [
                h for h in (state.get("approved_hits") or []) if h.get("approved")
            ]
        _latency_mark(
            state,
            "concept_sentence.done",
            held=len(approved),
        )
        if _sentence_boost_considered(state):
            approved = [
                h for h in (state.get("approved_hits") or []) if h.get("approved")
            ]
    elif relation in {"opposite", "contrary"} and ask_q:
        if _keep_contrary_sentence_hits(state):
            approved = [
                h for h in (state.get("approved_hits") or []) if h.get("approved")
            ]
            print(BRIGHT_GREEN, "APPROVED OPPOSITE CONTRARY: ", [h.get("match_text", "") for h in approved], RESET)
    # Push asides to the live desk as soon as this pass decides.
    state["preview"] = (
        f"{len(approved)} matches · {len(state['_unfollowed'])} not followed"
        if state["_unfollowed"]
        else f"{len(approved)} matches"
    )
    _emit_custom_progress(state, step="reassess-asides", partial=True)
    loops = int(state.get("loop_count") or 0)
    state["hits"] = approved
    state["sense_hits"] = [h for h in approved if h.get("channel") == "sense"]
    state["sound_hits"] = [h for h in approved if h.get("channel") == "sound"]
    state["stats"] = _stats(approved, target)
    state["stats"]["approved"] = len(approved)
    state["stats"]["unfollowed"] = len(state["_unfollowed"])
    state["stats"]["backend"] = state.get("_vector_backend") or "postgres-minilm-torch"
    state["stats"]["nearby_queries"] = len(state.get("_nearby_queries") or [])
    state["stats"]["loop"] = loops
    # Rich Motif claim: do not run next-query pick (period_vocab / judged
    # neighbors / "business" asides). Thin Motif (one Familiarities line) still
    # picks period/curated synonyms — that was the missed acquaintance gold.
    motif_exact_early = any(
        h.get("exact_match") or _exact_claim_hit(ask_q, h) for h in approved
    )
    motif_rich = _motif_claim_rich(approved, ask_q)
    if motif_rich:
        nxt = ""
        # Drop planted period_vocab / cousin bait so widen cannot pick disposd.
        state["_nearby_queries"] = [
            q
            for q in (state.get("_nearby_queries") or [])
            if _widen_meta_for(state, q).get("relation") == "curated_motif"
        ]
    else:
        if motif_exact_early:
            # Thin Motif: keep curated + period forks/vocab; drop Sense SLM (gte-small) cousins.
            state["_nearby_queries"] = [
                q
                for q in (state.get("_nearby_queries") or [])
                if _widen_meta_for(state, q).get("relation")
                in {"curated_motif", "period_fork", "period_vocab", "period_spelling"}
            ]
        _latency_mark(state, "next_query.pick")
        nxt = _next_sense_query(state)
        _latency_mark(
            state,
            "next_query.pick.done",
            nxt=nxt or "",
            rel=state.get("_widen_pick_relation") or "",
        )
    enough = len(approved) >= min(target, 8)
    on_target = ON_TARGET_GOODNESS.get(relation, ON_TARGET_GOODNESS["similar"])
    approved_mean = (
        sum(_goodness(float(h.get("similarity") or 0), relation) for h in approved) / len(approved)
        if approved
        else 0.0
    )
    has_claim = (
        _has_sense_claim(approved, relation=relation, ask=ask_q)
        if relation in {"similar", "opposite", "contrary"}
        else bool(approved)
    )
    if relation in {"opposite", "contrary"}:
        period_forks_test = _untried_period_forks(state, ask_q)
        print("PERIOD FORKS TEST: ", period_forks_test)
        # One Ask. Do not widen onto a pole, and do not offer poles as Similar.
        state["sense_forks"] = []
        state["_nearby_queries"] = []
        state["_next_query"] = ""
        # Cosine-bar lines stay on Matches even if the reading did not hold,
        # and even if this pass is about to reinvent.
        preserved = _preserve_contrary_cosine_holds(state)
        if preserved:
            approved = [h for h in (state.get("approved_hits") or []) if h.get("approved")]
            state["hits"] = approved
            state["sense_hits"] = [h for h in approved if h.get("channel") == "sense"]
            state["stats"]["approved"] = len(approved)
            state["stats"]["unfollowed"] = len(state.get("_unfollowed") or [])
            has_claim = True
        # Search clears the flag on the way out. The close note never invents.
        # Reinvent lives here, before that note is written. Geometric keeps
        # stay on the desk; they do not skip the extra antonym round.
        if not _contrary_evidenced_hold(approved) and _contrary_pre_close_invent(
            state, ask_q or "", approved
        ):
            state["phase"] = "search"
            state["awaiting_user"] = False
            _emit_custom_progress(state, step="contrary-reinvent", partial=False)
            return state
        if not has_claim:
            note = _contrary_close_note(ask_q or "this Ask", state)
            state["verdict"] = "off_target"
            state["phase"] = "brief"
            state["qualitative"] = note
            state["reply"] = note
            state["awaiting_user"] = False
            _append(state, "framer", note)
            _note(state, "validator", note)
            _record_decision(state, decision="off_target", why=note)
            return state
        state["verdict"] = "brief"
        state["phase"] = "brief"
        state["qualitative"] = f"{len(approved)} lines."
        state["awaiting_user"] = False
        _note(state, "validator", state["qualitative"])
        _record_decision(
            state,
            decision="brief",
            why=f"Stop searching — {len(approved)} held against this Ask.",
        )
        return state
    probe_held = any(str(h.get("widen_probe") or "").strip() for h in approved)
    # Hard Ask claim (exact or Ask-cosine ≥ bar) — soft probe holds must not
    # spend the whole sterile synonym budget on one fan-out.
    ask_hard_claim = any(
        (
            bool(h.get("exact_match"))
            or bool(_exact_claim_hit(ask_q, h))
            or bool(h.get("concept_hold"))
            or (
                float(h.get("similarity") or 0) >= claim_sim()
                and not _is_bare_cosine_hit(ask_q, h)
            )
        )
        for h in approved
    ) if relation == "similar" else (
        _has_sense_claim(approved, relation="opposite")
        if relation in {"opposite", "contrary"}
        else bool(approved)
    )
    sterile_tried = list(state.get("_sterile_probes_tried") or [])
    sterile_cap = _sterile_fanout_cap(state)
    sterile_budget = (
        relation == "similar"
        and not ask_hard_claim
        and len(sterile_tried) < sterile_cap
    )
    # Dig / chase only when the desk is still thin. Enough Matches (≥8) must
    # settle even if mean < 0.60 — chase_gold on soft phrase Asks (free speech
    # ~0.45 forever) was burning full-corpus period_fork loops that never end.
    chase_gold = (
        bool(approved)
        and approved_mean < on_target
        and has_claim
        and not enough
    )
    scatter = this_n >= 6 and this_mean_goodness < on_target and not enough
    if (
        relation == "similar"
        and len(approved) >= 6
        and approved_mean < on_target
        and has_claim
        and not enough
    ):
        scatter = True
    queue = list(state.get("_bear_down_queue") or [])
    # Dig only after Ask claim — not after a single synonym probe hold.
    needs_dig = has_claim and ((not enough) or chase_gold) and not sterile_budget
    # Rich Motif on the desk: do not bear_down to "chase gold" on a low mean
    # Ask cosine. Thin Motif still may widen to period synonyms.
    motif_exact_held = any(
        h.get("exact_match") or _exact_claim_hit(ask_q, h) for h in approved
    )
    if motif_rich or motif_exact_held:
        needs_dig = False
        for h in approved:
            if _exact_claim_hit(ask_q, h):
                h["exact_match"] = True
    if needs_dig and not queue and not state.get("_bore_down") and approved:
        peers = _comparable_bear_down_seeds(state)
        if peers:
            queue = list(peers)
            state["_bear_down_queue"] = queue
            state["_bear_down_paths"] = len(peers)

    # Not enough Matches → widen (curated motifs / period probes).
    # Dig still needs a claim — you cannot bear down on an empty hold.
    # Sterile Asks keep a 2–3 synonym budget; one probe must not freeze fan-out.
    # Period spelling does not end the fan-out. A cousin word is still
    # searched. It is not held as another sense of the Ask.
    want_widen = (not enough or chase_gold) and (sterile_budget or not probe_held)
    # Rich Motif / hard claim: do not pad with Sense SLM (gte-small) false friends.
    # Thin Motif (one Familiarities line) still widens to period synonyms.
    if motif_rich:
        want_widen = False
    elif ask_hard_claim and not motif_exact_held:
        # Cosine/concept claim without Motif exact — still allow period fan.
        pass
    elif ask_hard_claim and motif_exact_held:
        # Thin Motif may still chase curated / period_fork (familiarity →
        # acquaintance). Skip Ask-family curated (disproportiond) and embedding
        # lookalikes — that was the never-finish / want~8 loop.
        rel_pick = str(state.get("_widen_pick_relation") or "")
        if nxt and (
            (rel_pick == "period_vocab" and _orthographic_false_friend(ask_q, str(nxt)))
            or (rel_pick == "curated_motif" and _same_path_family(str(nxt), ask_q))
        ):
            nxt = ""
            state["_widen_pick_relation"] = ""
            rel_pick = ""
        if rel_pick not in {
            "curated_motif",
            "period_fork",
            "period_spelling",
        } and not (
            rel_pick == "period_vocab"
            and nxt
            and not _orthographic_false_friend(ask_q, str(nxt))
        ):
            want_widen = False
            nxt = ""
        elif not nxt:
            want_widen = False
        # Motif exacts already on the desk: do not pad to ~8 with empty probes.
        if want_widen and len(_motif_exact_hits(approved, ask_q)) >= 2 and not nxt:
            want_widen = False
    # Soft Matches already painted + at least one sterile probe tried: stop
    # fanning Sense SLM (gte-small) cousins / aside mines. Period/curated already preferred
    # above; further loops only recycled Not Followed.
    if (
        want_widen
        and relation == "similar"
        and approved
        and not ask_hard_claim
        and len(sterile_tried) >= 1
    ):
        want_widen = False
    # Sterile Ask with no Matches: period spellings before modern Sense SLM (gte-small) cousins.
    # Cousins of a modern token must not spend the loop budget first.
    rel_now = str(state.get("_widen_pick_relation") or "")
    if (
        want_widen
        and sterile_budget
        and loops < MAX_LOOPS
        and relation == "similar"
        and not approved
        and rel_now in {"", "semantic_cousin", "aside_motif"}
        and not state.get("_period_fork_asked")
        and _sentence_meta_for(ask_q, str(nxt or "")).get("sentence_rank") is None
    ):
        state["_period_fork_asked"] = True
        spellings = _unused_queries(state, _period_spelling_queries(ask_q))
        if spellings:
            _note_widen_meta(state, spellings, "period_spelling")
            backup = [nxt] if nxt else []
            state["_nearby_queries"] = _unused_queries(
                state,
                spellings + backup + list(state.get("_nearby_queries") or []),
            )
            nxt = spellings[0]
            state["_widen_pick_relation"] = "period_spelling"
            period_forks = []
        else:
            period_forks = _untried_period_forks(state, ask_q)
        if period_forks:
            _note_widen_meta(state, period_forks, "period_fork")
            backup = [nxt] if nxt else []
            state["_nearby_queries"] = _unused_queries(
                state,
                period_forks + backup + list(state.get("_nearby_queries") or []),
            )
            nxt = period_forks[0]
            state["_widen_pick_relation"] = "period_fork"
    # Sterile Ask: refresh typed fans — period_vocab before aside glue / forks.
    if want_widen and not nxt and sterile_budget and loops < MAX_LOOPS:
        refreshed: list[str] = []
        fan_relation = ""
        fan_cap = _sterile_fanout_cap(state)
        period_q = _unused_queries(
            state,
            [
                q
                for q in _period_vocab_queries(
                    ask_q,
                    k=fan_cap + 4,
                    min_sim=STERILE_FANOUT_MIN_SIM,
                    limit=fan_cap,
                )
                if _widen_query_ok(ask_q, q, semantic=True)
            ],
        )
        if period_q:
            refreshed = period_q[:fan_cap]
            fan_relation = "period_vocab"
            _note_widen_meta(state, refreshed, "period_vocab")
        if not refreshed:
            refreshed = _unused_queries(
                state,
                _filter_sterile_cousins(
                    ask_q,
                    [
                        q
                        for q in _lexical_synonym_queries(
                            ask_q,
                            k=fan_cap + 2,
                            min_sim=STERILE_FANOUT_MIN_SIM,
                            limit=fan_cap,
                        )
                        if _widen_query_ok(ask_q, q, semantic=True)
                    ],
                    state=state,
                ),
            )
            if refreshed:
                fan_relation = "semantic_cousin"
                _note_widen_meta(state, refreshed, "semantic_cousin")
        if not refreshed:
            # Mine short motifs from Not followed / this-pass range-floor hits.
            pool = list(state.get("_unfollowed") or []) + list(this_pass)
            refreshed = _filter_sterile_cousins(
                ask_q,
                _unused_queries(
                    state,
                    _queries_from_vector_hits(pool, ask_q, semantic=True),
                )[:fan_cap],
                state=state,
            )
            if refreshed:
                fan_relation = "aside_motif"
                _note_widen_meta(state, refreshed, "aside_motif")
        if not refreshed and not approved:
            # Last resort: Ollama period forks — only when the desk is empty.
            # Soft Matches already on the desk: invent+search forks just
            # recycled Not Followed while the ticker spun the same lines.
            _latency_mark(state, "period_fork.invent", why="sterile_empty")
            forks = _period_sense_forks(ask_q, state=state)
            state["sense_forks"] = forks
            _latency_mark(state, "period_fork.invent.done", n=len(forks))
            refreshed = _unused_queries(
                state,
                [q for q in forks if _widen_query_ok(ask_q, q, semantic=True)],
            )[:fan_cap]
            if refreshed:
                fan_relation = "period_fork"
                _note_widen_meta(state, refreshed, "period_fork")
        if refreshed:
            prev_nb = list(state.get("_nearby_queries") or [])
            state["_nearby_queries"] = _unused_queries(state, prev_nb + refreshed)
            nxt = refreshed[0]
            state["_widen_pick_relation"] = fan_relation or _widen_meta_for(
                state, nxt
            ).get("relation")
            meta = _widen_meta_for(state, nxt)
            if meta.get("ecco_n") is not None:
                state["_widen_pick_ecco_n"] = meta.get("ecco_n")
    if want_widen and nxt and loops < MAX_LOOPS:
        state["_next_query"] = nxt
        state["loop_count"] = loops + 1
        state["verdict"] = "widen"
        state["phase"] = "widen"
        state["awaiting_user"] = False
        clause = _sentence_judge_clause(ask_q, nxt)
        state["qualitative"] = f"{len(approved)} lines.{clause}"
        _note(state, "validator", state["qualitative"])
        why = (
            f"Only {len(approved)} held (want ~{min(target, 8)}); "
            f"try unused neighbor query before giving up."
            if not enough
            else (
                f"Held mean {approved_mean:.2f} is below on-target {on_target:.2f}; "
                f"widen toward {nxt!r} before settling."
            )
        )
        if clause:
            why = why.rstrip(".") + "." + clause
        meta = _widen_meta_for(state, nxt)
        rel = str(
            state.get("_widen_pick_relation") or meta.get("relation") or ""
        ).strip()
        if rel:
            why = f"[{rel}] {why}"
        print(BRIGHT_MAGENTA, "WTF IS WHY? ", why, RESET)
        _record_decision(
            state,
            decision="widen",
            why=why,
            next_query=nxt,
            relation=rel,
            ecco_n=state.get("_widen_pick_ecco_n") or meta.get("ecco_n"),
        )
        return state
    if needs_dig and queue:
        seed = queue.pop(0)
        state["_bear_down_queue"] = queue
        state["_next_query"] = seed
        if not queue:
            state["_bore_down"] = True
        state["verdict"] = "bear_down"
        state["phase"] = "bear_down"
        state["awaiting_user"] = False
        n_paths = int(state.get("_bear_down_paths") or 1)
        left = len(queue)
        state["qualitative"] = (
            f"{len(approved)} lines; bear down on a hit"
            + (f" (path {n_paths - left}/{n_paths})" if n_paths > 1 else "")
            + "."
        )
        _note(state, "validator", state["qualitative"])
        _record_decision(
            state,
            decision="bear_down",
            why=(
                "Re-Sense a strong held line to hunt a tighter cosine match."
                if n_paths <= 1
                else (
                    f"Peer top hits — Sense path {n_paths - left} of {n_paths} "
                    f"(scores within {BEAR_DOWN_PEER_BAND:.2f}); merge elite band after."
                )
            ),
            next_query=seed,
        )
        return state
    # Gold Ask: drop any leftover dig queue so we don't Sense verse dumps.
    if queue and not needs_dig:
        state["_bear_down_queue"] = []
        state["_bore_down"] = True    # After multi-path bear-down, keep the elite score cluster across paths.
    if int(state.get("_bear_down_paths") or 0) > 1 and approved:
        merged = _elite_merge_hits(
            approved, relation=relation, band=MERGE_SCORE_BAND
        )
        if merged and len(merged) < len(approved):
            kept_keys = {_hit_key(h) for h in merged}
            prior = list(state.get("_unfollowed") or [])
            seen_skip = {_hit_key(h) for h in prior}
            seen_skip_text = {_text_fingerprint(h) for h in prior if _text_fingerprint(h)}
            for h in approved:
                if _hit_key(h) in kept_keys:
                    continue
                key = _hit_key(h)
                fp = _text_fingerprint(h)
                if key in seen_skip or (fp and fp in seen_skip_text):
                    continue
                seen_skip.add(key)
                if fp:
                    seen_skip_text.add(fp)
                tagged = dict(h)
                tagged["followed"] = False
                tagged["aside_reason"] = "elite_merge"
                tagged.pop("approved", None)
                prior.append(tagged)
            state["_unfollowed"] = _trim_unfollowed(prior, relation=relation)
            dropped = len(approved) - len(merged)
            state["approved_hits"] = merged
            approved = merged
            state["hits"] = merged
            _note(
                state,
                "validator",
                (
                    f"Elite merge across {state.get('_bear_down_paths')} bear-down paths: "
                    f"kept {len(merged)} within {MERGE_SCORE_BAND:.2f} of best "
                    f"({dropped} lower ranks → Not followed)."
                ),
            )
            state["stats"] = _stats(approved, target)
            state["stats"]["approved"] = len(approved)
            state["stats"]["unfollowed"] = len(state["_unfollowed"])
            _emit_custom_progress(state, step="elite-merge-asides", partial=True)
    # Settle: drop only below hold floor / non-contrary — not mid-range Motif hits.
    if relation in {"similar", "opposite", "contrary"}:
        dropped_claim = _relinquish_unclaimed_holds(state)
        approved = list(state.get("approved_hits") or [])
        state["hits"] = approved
        if dropped_claim:
            bar = (
                f"≤{contrary_ceiling():.2f}"
                if relation in {"opposite", "contrary"}
                else f"≥{claim_sim():.2f} claim"
            )
            _note(
                state,
                "validator",
                f"Relinquished {dropped_claim} weak hold(s) (need {bar}).",
            )
            state["stats"] = _stats(approved, target)
            state["stats"]["approved"] = len(approved)
            state["stats"]["unfollowed"] = len(state.get("_unfollowed") or [])
            _emit_custom_progress(state, step="claim-prune-asides", partial=True)
        has_claim = _has_sense_claim(approved, relation=relation, ask=ask_q)
    # Scatter pause asks the reader for focus — but not before a thin Motif
    # Ask has tried period synonyms (familiarity → acquaintance). Otherwise
    # need_focus locks out the useful fan-out.
    period_fan_pending = (
        relation == "similar"
        and not motif_rich
        and loops < MAX_LOOPS
        and bool(
            _unused_queries(
                state,
                [
                    q
                    for q in (state.get("_nearby_queries") or [])
                    if _widen_meta_for(state, q).get("relation")
                    in {"period_fork", "period_vocab", "period_spelling", "curated_motif"}
                ]
                + (
                    _untried_period_forks(state, ask_q)
                    if ask_q and not state.get("_period_fork_asked")
                    else []
                ),
            )
        )
    )
    if scatter and has_claim and not period_fan_pending:
        state["verdict"] = "need_focus"
        state["phase"] = "need_focus"
        state["awaiting_user"] = True
        note = _quality_note(
            approved or this_pass,
            ask=ask_q,
            relation=relation,
        )
        state["qualitative"] = note
        _append(state, "framer", note)
        _note(state, "validator", note)
        _record_decision(
            state,
            decision="need_focus",
            why=(
                f"Scatter: {this_n} this pass with mean fitness "
                f"{this_mean_goodness:.2f} below on-target {on_target:.2f}."
            ),
        )
        return state
    if (
        not has_claim
        and relation == "similar"
        and not any(_vocab_lane_hold(h) for h in approved)
    ):
        # Sterile / far Ask: soft-fill Matches with Ask neighbors ≥ SOFT_FILL_FLOOR.
        if len(approved) < SOFT_FILL_MIN_N:
            _soft_fill_nearest_ask_hits(state, ask_q)
            approved = [h for h in (state.get("approved_hits") or []) if h.get("approved")]
            state["hits"] = approved
            state["sense_hits"] = [h for h in approved if h.get("channel") == "sense"]
            state["stats"] = _stats(approved, target)
            state["stats"]["approved"] = len(approved)
            state["stats"]["unfollowed"] = len(state.get("_unfollowed") or [])
        soft_n = sum(1 for h in approved if h.get("soft_fill"))
        curated = _motif_synonym_queries(ask_q)
        # Soft Matches already present: do not burn Ollama invent just to
        # paint Sense-fork chips — that was the "forever toward the end"
        # wait with Not Followed recycling the same lines.
        # Similar sterile close: reuse verified Similar forks — not the
        # contrary-flavored ``_period_sense_forks`` invent (preknowledge).
        llm_forks: list[str] = []
        if not approved:
            _latency_mark(state, "period_fork.invent", why="close_empty")
            llm_forks = _similar_period_forks_verified(ask_q, state)
            _latency_mark(state, "period_fork.invent.done", n=len(llm_forks))
        forks: list[str] = []
        seen_f: set[str] = set()
        for f in curated + llm_forks:
            low = f.lower()
            if low in seen_f or low == (ask_q or "").strip().lower():
                continue
            seen_f.add(low)
            forks.append(f)
            if len(forks) >= 6:
                break
        state["sense_forks"] = forks
        if approved and soft_n:
            note = (
                f"Nearest available for “{ask_q or 'this Ask'}” "
                f"({soft_n} Ask-neighbor(s) ≥ {SOFT_FILL_FLOOR:.2f}; "
                f"hard claim still exact or ≥{claim_sim():.2f}). "
                f"Sense % is Ask-cosine"
                + (
                    f". Try a period Sense: {', '.join(forks[:4])}."
                    if forks
                    else "."
                )
            )
            state["verdict"] = "off_target"
            state["phase"] = "brief"
            state["qualitative"] = note
            state["reply"] = note
            state["awaiting_user"] = bool(forks)
            _append(state, "framer", note)
            _note(state, "validator", note)
            _record_decision(
                state,
                decision="off_target",
                why=note,
                next_query=", ".join(forks[:4]) if forks else "",
            )
            return state
        pending_forks = [
            f
            for f in forks
            if _widen_query_ok(ask_q, f, semantic=True)
            and _period_fork_near_ask(ask_q, f)
            and f.lower()
            not in {t.lower() for t in (state.get("tried_queries") or [])}
        ]
        if pending_forks and not approved and loops < MAX_LOOPS + STERILE_FANOUT_MAX:
            _note_widen_meta(state, pending_forks, "period_fork")
            state["_nearby_queries"] = _unused_queries(
                state,
                pending_forks + list(state.get("_nearby_queries") or []),
            )
            nxt_f = pending_forks[0]
            state["_next_query"] = nxt_f
            state["_widen_pick_relation"] = "period_fork"
            state["loop_count"] = loops + 1
            state["verdict"] = "widen"
            state["phase"] = "widen"
            state["awaiting_user"] = False
            state["qualitative"] = f"Sense period word {nxt_f!r}."
            _note(state, "validator", state["qualitative"])
            _record_decision(
                state,
                decision="widen",
                why=f"[period_fork] No Ask claim yet; Sense {nxt_f!r}.",
                next_query=nxt_f,
                relation="period_fork",
            )
            return state
        tried_set = {t.lower() for t in (state.get("tried_queries") or [])}
        tried_forks = [f for f in forks if f.lower() in tried_set]
        if tried_forks:
            note = (
                f"No close Sense for “{ask_q or 'this Ask'}” "
                f"(need exact or ≥{claim_sim():.2f}). "
                f"Period Sense already run: {', '.join(tried_forks[:4])}. "
                f"Lines that name those words stayed under Ask "
                f"{PERIOD_EXACT_ASK_FLOOR:.2f}."
            )
        elif forks:
            note = (
                f"No close Sense for “{ask_q or 'this Ask'}” "
                f"(need exact or ≥{claim_sim():.2f}). "
                f"Weak neighbors are in Not followed. "
                f"Period Sense: {', '.join(forks[:4])}."
            )
        else:
            note = (
                f"No close Sense for “{ask_q or 'this Ask'}” "
                f"(need exact or ≥{claim_sim():.2f}). "
                f"Weak neighbors are in Not followed."
            )
        state["verdict"] = "off_target"
        state["phase"] = "brief"
        state["qualitative"] = note
        state["reply"] = note
        state["awaiting_user"] = bool(forks)
        _append(state, "framer", note)
        _note(state, "validator", note)
        _record_decision(
            state,
            decision="off_target",
            why=note,
            next_query=", ".join(forks[:4]) if forks else "",
        )
        return state
    # Settled Matches — not a dig. ``bear_down`` here was a misleading leftover
    # label that made brief look like another probe round.
    state["verdict"] = "brief" if approved else "off_target"
    state["phase"] = "brief"
    state["qualitative"] = f"{len(approved)} lines."
    state["sense_forks"] = []
    state["awaiting_user"] = False
    _note(state, "validator", state["qualitative"])
    _record_decision(
        state,
        decision="brief" if approved else "off_target",
        why=(
            f"Stop searching — {len(approved)} held."
            if approved
            else "No dual-signed lines after available loops."
        ),
    )
    return state


def _record_decision(
    state: ResearchState,
    *,
    decision: str,
    why: str,
    next_query: str = "",
    relation: str = "",
    ecco_n: Any = None,
) -> None:
    """Append one fork-point the reader can step through after the Ask."""
    approved = [h for h in (state.get("approved_hits") or []) if h.get("approved")]
    sims = [float(h.get("similarity") or 0) for h in approved]
    works = _work_breakdown(approved, limit=4)
    entry: dict[str, Any] = {
        "i": len(state.get("decision_trail") or []) + 1,
        "loop": int(state.get("loop_count") or 0),
        "decision": decision,
        "why": why,
        "sense_query": str(state.get("sense_query") or "").strip(),
        "next_query": (next_query or "").strip(),
        "held_n": len(approved),
        "aside_n": len(state.get("_unfollowed") or []),
        "mean_sim": round(sum(sims) / len(sims), 3) if sims else 0.0,
        "best_sim": round(max(sims), 3) if sims else 0.0,
        "works": [w.get("title") for w in works],
        "phase": str(state.get("phase") or ""),
    }
    rel = (relation or "").strip()
    if rel:
        entry["relation"] = rel
    if ecco_n is not None:
        try:
            entry["ecco_n"] = int(ecco_n)
        except (TypeError, ValueError):
            pass
    trail = list(state.get("decision_trail") or [])
    trail.append(entry)
    state["decision_trail"] = trail[-24:]


def _widen(state: ResearchState) -> ResearchState:
    """Clear work filters; Sense the next unused query from the last retrieve."""
    state["sources"] = []
    state["works"] = []
    nxt = (state.get("_next_query") or "").strip()
    if nxt:
        state["sense_query"] = nxt
    _note(
        state,
        "validator",
        f"Widen loop {state.get('loop_count')}: Sense {state.get('sense_query')!r}.",
    )
    state["phase"] = "search"
    state["awaiting_user"] = False
    return state


def _narrow(state: ResearchState) -> ResearchState:
    """Ask the reader for a tighter motif. Does not pick a Club work from a table."""
    state["phase"] = "need_focus"
    state["verdict"] = "need_focus"
    state["awaiting_user"] = True
    _append(
        state,
        "framer",
        _quality_note(
            list(state.get("approved_hits") or state.get("hits") or []),
            ask=str(state.get("research_interest") or state.get("sense_query") or ""),
            relation=(state.get("relation") or "similar").lower(),
        ),
    )
    return state


def _bear_down(state: ResearchState) -> ResearchState:
    """One more Sense pass on a good hit line, looking for a higher cosine."""
    nxt = (state.get("_next_query") or "").strip()
    if nxt:
        state["sense_query"] = nxt
    _note(state, "validator", f"Bear down: Sense {state.get('sense_query')!r}.")
    state["phase"] = "search"
    state["awaiting_user"] = False
    return state


def _work_label(hit: dict[str, Any], seed: dict[str, Any] | None = None) -> str:
    return literary_works.stamp_work_title(hit, seed)


def _embed_texts(texts: list[str]):
    import ml
    import torch

    cleaned = [t.strip() or " " for t in texts]
    vecs = ml.embed(cleaned).detach().cpu()
    if vecs.ndim == 1:
        vecs = vecs.unsqueeze(0)
    return vecs


def _kind_vecs():
    global _KIND_VECS
    if _KIND_VECS is None:
        _KIND_VECS = _embed_texts([p for _, p in _KIND_PROTOTYPES])
    return _KIND_VECS


def _shape_vecs():
    global _SHAPE_VECS
    if _SHAPE_VECS is None:
        _SHAPE_VECS = _embed_texts(list(_STORY_SHAPES))
    return _SHAPE_VECS


def _cosine(a, b) -> float:
    import ml
    if a.ndim == 1:
        a = a.unsqueeze(0)
    if b.ndim == 1:
        b = b.unsqueeze(0)
    return float(ml.cosine_similarity(a, b).item())


def _cos_rows(query_vecs, proto_vecs):
    """Rows of query_vecs vs rows of proto_vecs → [N, K] cosine."""
    import ml
    return ml.cosine_matrix(query_vecs, proto_vecs)


def _language_ok(text: str) -> bool:
    return _heuristic_legible({"text": text})


def _span_mean_to_seed(rows: list[dict[str, Any]], seed_vec, vec_of: dict) -> float:
    sims = []
    for row in rows:
        nv = vec_of.get(id(row))
        if nv is None:
            continue
        sims.append(_cosine(nv, seed_vec))
    return sum(sims) / len(sims) if sims else 0.0


def _circle_out(
    seed_text: str,
    before_pool: list[dict[str, Any]],
    after_pool: list[dict[str, Any]],
    *,
    min_each: int = 2,
    max_each: int = 8,
    ask: str = "",
    unit: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Language-signed rhyme units; Agent 4 keeps adding spans until relevance drops, then cuts."""
    import scriblerus_search as ss

    before_ok = [r for r in before_pool if _language_ok(r.get("text") or "")][:max_each]
    after_ok = [r for r in after_pool if _language_ok(r.get("text") or "")][:max_each]
    if not before_ok and not after_ok:
        return [], []

    if unit is None:
        neighborhood = (
            [str(r.get("text") or "") for r in reversed(before_ok)]
            + [seed_text or ""]
            + [str(r.get("text") or "") for r in after_ok]
        )
        period, _scheme = ss.infer_rhyme_unit(neighborhood)
        unit = period
    unit = max(2, min(int(unit), max_each))

    candidates = before_ok + after_ok
    try:
        blob = [seed_text or " "] + [str(r.get("text") or " ") for r in candidates]
        if ask.strip():
            blob.append(ask.strip())
        vecs = _embed_texts(blob)
        seed_vec = vecs[0]
        vec_of = {id(row): vecs[1 + i] for i, row in enumerate(candidates)}
        ask_vec = vecs[-1] if ask.strip() else None
    except Exception:
        n = max(min_each, unit)
        return before_ok[:n], after_ok[:n]

    def span_rel(rows: list[dict[str, Any]]) -> float:
        to_seed = _span_mean_to_seed(rows, seed_vec, vec_of)
        if ask_vec is None or not rows:
            return to_seed
        to_ask = _span_mean_to_seed(rows, ask_vec, vec_of)
        return 0.75 * to_seed + 0.25 * to_ask

    taken_b: list[dict[str, Any]] = []
    taken_a: list[dict[str, Any]] = []
    last_rel: float | None = None
    bi = ai = 0

    while bi < len(before_ok) or ai < len(after_ok):
        cb = before_ok[bi : bi + unit]
        ca = after_ok[ai : ai + unit]
        if not cb and not ca:
            break
        proposed = cb + ca
        rel = span_rel(proposed)
        # First language-signed unit-pair is the baseline span.
        # Further spans must not drop relevance, or Agent 4 cuts.
        if last_rel is not None and rel < last_rel:
            break
        taken_b.extend(cb)
        taken_a.extend(ca)
        bi += len(cb)
        ai += len(ca)
        last_rel = rel
        if len(taken_b) >= max_each and len(taken_a) >= max_each:
            break
    if not taken_b and not taken_a:
        n = max(min_each, unit)
        return before_ok[:n], after_ok[:n]
    return taken_b, taken_a


def _resolve_epithets(text: str, source: str, category: str) -> list[tuple[str, str]]:
    blob = f"{source} {category}"
    iliad = "iliad" in blob.lower()
    messiah = "messiah" in blob.lower()
    found: list[tuple[str, str]] = []
    if re.search(r"(?i)\bking of kings\b", text):
        if iliad:
            found.append(("Jove", "god"))
        elif messiah:
            found.append(("God", "god"))
        else:
            found.append(("the king of kings", "god"))
    if re.search(r"(?i)\bcloud[- ]compeller\b", text):
        found.append(("Jove", "god"))
    if re.search(r"(?i)\bfar[- ]darter\b", text):
        found.append(("Apollo", "god"))
    if re.search(r"(?i)\bgrey[- ]eyed\b", text):
        found.append(("Minerva", "god"))
    return found


def _extract_mentions(text: str, source: str = "", category: str = "") -> list[tuple[str, str]]:
    """People, gods, places, events, things — gazetteer first, then Sense SLM (gte-small) kinds."""
    found: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add(name: str, kind: str) -> None:
        key = name.lower().strip()
        if not key or key in seen or key in _CAP_STOP:
            return
        seen.add(key)
        found.append((name.strip(), kind))

    for name, kind in _resolve_epithets(text, source, category):
        add(name, kind)

    for tok in re.findall(r"\b[A-Z][A-Za-z']+(?:[ -][A-Z][A-Za-z']+){0,3}\b", text):
        parts = re.split(r"[ -]", tok)
        while parts and parts[0].lower() in _CAP_STOP:
            parts.pop(0)
        if not parts:
            continue
        tok = " ".join(parts)
        tok = re.sub(r"'s$", "", tok)
        if tok.lower() in _CAP_STOP:
            continue
        gaz = _NAME_GAZETTEER.get(re.sub(r"[^a-z]", "", tok.lower()))
        if gaz is None:
            gaz = _NAME_GAZETTEER.get(tok.lower())
        if gaz:
            add(gaz[0], gaz[1])
        elif len(tok) >= 4 and tok.lower() not in _STOP_EMPHASIS:
            add(tok, "")

    unclassified = [(n, k) for n, k in found if not k]
    classified = [(n, k) for n, k in found if k]
    if unclassified:
        try:
            vecs = _embed_texts([n for n, _ in unclassified])
            sims = _cos_rows(vecs, _kind_vecs())
            for i, (name, _) in enumerate(unclassified):
                j = int(sims[i].argmax().item())
                score = float(sims[i, j].item())
                kind = _KIND_PROTOTYPES[j][0] if score >= 0.28 else "thing"
                classified.append((name, kind))
        except Exception:
            classified.extend((n, "thing") for n, _ in unclassified)
    return classified


def _story_shape(
    passage: str,
    mentions: list[tuple[str, str]] | None = None,
    passage_vec=None,
) -> str:
    say, _ = _story_shape_scored(passage, mentions, passage_vec)
    return say


def _story_shape_scored(
    passage: str,
    mentions: list[tuple[str, str]] | None = None,
    passage_vec=None,
) -> tuple[str, float]:
    """Nearest shape only if it clearly wins — otherwise silence, not a false lament."""
    try:
        pv = passage_vec if passage_vec is not None else _embed_texts([passage])
        if pv.ndim == 1:
            pv = pv.unsqueeze(0)
        sims = _cos_rows(pv, _shape_vecs())[0]
        ranked = sorted(
            ((float(sims[i].item()), i) for i in range(len(_STORY_SHAPES))),
            reverse=True,
        )
        best, j = ranked[0][0], ranked[0][1]
        second = ranked[1][0] if len(ranked) > 1 else 0.0
        if best < _SHAPE_FLOOR or (best - second) < _SHAPE_MARGIN:
            return "", 0.0
        return _SHAPE_SAY[j], best
    except Exception:
        pass
    return "", 0.0


def _name_relation(passage: str, figures: list[tuple[str, str]]) -> tuple[str, float]:
    names = [n for n, _ in figures if n][:3]
    if len(names) < 2:
        return "", 0.0
    a, b = names[0], names[1]
    probes = [
        f"{a} laments {b}",
        f"{a} addresses {b}",
        f"{a} fights {b}",
        f"{a} invokes {b}",
        f"{b} is named at death or ruin",
    ]
    try:
        vecs = _embed_texts([passage] + probes)
        sims = _cos_rows(vecs[0:1], vecs[1:])[0]
        j = int(sims.argmax().item())
        score = float(sims[j].item())
        if score >= 0.40:
            s = probes[j]
            return s[0].upper() + s[1:] + ".", score
    except Exception:
        pass
    return "", 0.0


def _figure_headnote(figures: list[tuple[str, str]], speaker: str) -> str:
    """Compact scholarly headnote — names and places, no padded prose."""
    people = [n for n, k in figures if k in {"person", "god"}]
    places = [n for n, k in figures if k == "place"]
    bits: list[str] = []
    if speaker:
        bits.append(speaker)
        people = [n for n in people if n.lower() != speaker.lower()]
    if people:
        bits.append(_join_names(people))
    if places:
        bits.append(_join_names(places))
    return " · ".join(b for b in bits if b)


def _figure_sentence(figures: list[tuple[str, str]], speaker: str) -> str:
    """Legacy sentence form; prefer `_figure_headnote` for reader-facing notes."""
    head = _figure_headnote(figures, speaker)
    if not head:
        return ""
    return head + "."


def _scene_sentence(passage: str, figures: list[tuple[str, str]]) -> str:
    """One Sense-SLM-picked hint — not a verse dump and not a motif table."""
    shape, shape_s = _story_shape_scored(passage, figures)
    rel, rel_s = _name_relation(passage, figures)
    picks: list[tuple[float, str]] = []
    if rel:
        picks.append((rel_s, rel))
    if shape:
        picks.append((shape_s, shape))
    if not picks:
        return ""
    return max(picks, key=lambda x: x[0])[1]


def _join_names(names: list[str]) -> str:
    names = [n for n in names if n][:4]
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return ", ".join(names[:-1]) + f", and {names[-1]}"


def _is_gazetteer_name(name: str) -> bool:
    key = re.sub(r"[^a-z]", "", (name or "").lower())
    return bool(key) and (key in _NAME_GAZETTEER or (name or "").lower() in _NAME_GAZETTEER)


def _known_figures(mentions: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Gazetteer / epithet names only — not verse-initial caps treated as subjects."""
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for name, kind in mentions:
        if not name or not _is_gazetteer_name(name):
            continue
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append((name, kind or "name"))
    return out[:6]


def _speaker_nearby(seed: dict[str, Any], before: list[dict[str, Any]]) -> str:
    raw = str(seed.get("speaker") or "").strip()
    if raw and raw.lower() not in {"no speaker", "none", "narrator"}:
        return raw
    for row in before:
        sp = str(row.get("speaker") or "").strip()
        if sp and sp.lower() not in {"no speaker", "none", "narrator"}:
            return sp
    return ""


def _line_quote(text: str) -> str:
    from text_clean import clean_display_text

    t = re.sub(r"\s+", " ", clean_display_text(text or "")).strip()
    if not t:
        return ""
    t = t.strip("“”\"")
    return f"“{t}”"


def _evidence_lines(
    seed: dict[str, Any],
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
) -> str:
    """Neighboring verse from the cut window — checkable, not a Sense SLM (gte-small) gloss."""
    seed_n = re.sub(r"\s+", " ", str(seed.get("text") or "")).strip().lower()
    shown: list[str] = []
    for row in (before[:1] + after[:1]):
        t = re.sub(r"\s+", " ", str(row.get("text") or "")).strip()
        if not t or t.lower() == seed_n:
            continue
        q = _line_quote(t)
        if q and q not in shown:
            shown.append(q)
    return "\n".join(shown)


def _note_has_verse_evidence(note: str) -> bool:
    """Refuse title-only / paratext stubs: a usable note carries neighboring verse quotes."""
    raw = (note or "").strip()
    if not raw:
        return False
    return bool(re.search(r"[“\"][^”\"]{12,}[”\"]", raw))


def _compose_situation(
    hit: dict[str, Any],
    seed: dict[str, Any],
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
    *,
    ask: str = "",
    with_figures: bool = True,
) -> str:
    """Work label, optional compact headnote, then neighboring evidence — no padded prose."""
    del ask
    where = _work_label(hit, seed)
    bits: list[str] = [where]
    if with_figures:
        ordered = [r["text"] for r in reversed(before)] + [seed.get("text") or ""] + [r["text"] for r in after]
        passage = " ".join(t for t in ordered if t)
        source = str(hit.get("source") or "")
        category = str(hit.get("category") or "")
        speaker = _speaker_nearby(seed, before)
        figures = _known_figures(_extract_mentions(passage, source, category))
        head = _figure_headnote(figures, speaker)
        if head:
            bits.append(head)
        else:
            scene = _scene_sentence(passage, figures)
            if scene:
                bits.append(scene)
    evidence = _evidence_lines(seed, before, after)
    if evidence:
        bits.append(evidence)
    return "\n".join(bits).strip()


def _language_signs_context(
    note: str,
    seed: dict[str, Any],
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
) -> bool:
    """Language reader: refuse unless the note has verse evidence and window lines are legible."""
    if not _note_has_verse_evidence(note):
        return False
    neighbors = [r for r in list(before) + list(after) if str(r.get("text") or "").strip()]
    if neighbors:
        return all(_language_ok(str(r.get("text") or "")) for r in neighbors)
    return bool(str(seed.get("text") or "").strip())


def _validator_signs_context(
    note: str,
    seed: dict[str, Any],
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
) -> bool:
    """Agent 4: note must carry verse evidence and still sit on the cut window."""
    if not _note_has_verse_evidence(note):
        return False
    seed_text = str(seed.get("text") or "").strip() or " "
    window = [seed_text] + [str(r.get("text") or "") for r in reversed(before)] + [
        str(r.get("text") or "") for r in after
    ]
    blob = " ".join(t for t in window if t) or seed_text
    try:
        vecs = _embed_texts([note, blob])
        return _cosine(vecs[0], vecs[1]) >= 0.18
    except Exception:
        return True


def _submit_context(
    hit: dict[str, Any],
    seed: dict[str, Any],
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
    *,
    ask: str = "",
) -> str:
    """Final context only after language + Agent 4 both sign (work + verse evidence)."""
    note = _compose_situation(hit, seed, before, after, ask=ask, with_figures=True)
    if note and _language_signs_context(note, seed, before, after) and _validator_signs_context(
        note, seed, before, after
    ):
        return note
    note = _compose_situation(hit, seed, before, after, ask=ask, with_figures=False)
    if note and _language_signs_context(note, seed, before, after) and _validator_signs_context(
        note, seed, before, after
    ):
        return note
    return ""


def _situate_hits(hits: list[dict[str, Any]], *, ask: str = "") -> None:
    """On-demand: language-signed couplets, Agent 4 cuts on a relevance drop, then dual-signed note."""
    if not hits:
        return
    from database import SessionLocal

    db = SessionLocal()
    try:
        for h in hits[:14]:
            packed = scriblerus_search.passage_neighbors_for_hit(db, h, before=12, after=12)
            seed = packed.get("seed") or {
                "text": (h.get("match_text") or h.get("text") or "").strip()
            }
            seed_text = str(seed.get("text") or "").strip()
            work_unit = None
            try:
                work_unit, _lab = scriblerus_search.rhyme_unit_for_work(
                    db,
                    str(h.get("table") or ""),
                    str(h.get("source") or ""),
                    h.get("category"),
                )
            except Exception:
                work_unit = None
            taken_b, taken_a = _circle_out(
                seed_text,
                list(packed.get("before") or []),
                list(packed.get("after") or []),
                min_each=2,
                max_each=max(8, work_unit or 8),
                ask=ask,
                unit=work_unit,
            )
            h["context"] = _submit_context(h, seed, taken_b, taken_a, ask=ask)
    finally:
        db.close()


def situate_hit(hit: dict[str, Any], *, ask: str = "") -> dict[str, str]:
    """On-demand situating (click). Dual-signed after the window is cut."""
    _situate_hits([hit], ask=ask)
    return {"context": str(hit.get("context") or "").strip()}


def _guide(state: ResearchState) -> ResearchState:
    """End of round: quality verdict on the list, then the cards."""
    hits = [h for h in (state.get("approved_hits") or state.get("hits") or []) if h.get("approved")]
    state["hits"] = hits
    state["approved_hits"] = hits
    state["phase"] = "guide"
    state["awaiting_user"] = True
    if not hits:
        asked = state.get("research_interest") or state.get("sense_query") or "that Ask"
        tried = ", ".join(state.get("tried_queries") or []) or asked
        forks = [str(f).strip() for f in (state.get("sense_forks") or []) if str(f).strip()]
        prior = str(state.get("qualitative") or state.get("reply") or "").strip()
        relation = (state.get("relation") or "similar").lower()
        # Prefer reassess's off_target note (esp. contrary claim bar) over the
        # generic “reply with a work” prompt.
        if prior:
            note = prior
        elif forks:
            note = (
                f"No close Sense for “{asked}” "
                f"(need exact or ≥{claim_sim():.2f}). "
                f"Weak neighbors are in Not followed. "
                f"Try a period Sense: {', '.join(forks[:4])}."
            )
        elif relation in {"opposite", "contrary"}:
            poles = _contrary_pole_queries(str(asked), state=state)
            if poles:
                note = (
                    f"No contrary hold for “{asked}” — probed "
                    f"{', '.join(poles[:4])}{'…' if len(poles) > 4 else ''}, "
                    f"but no verse held with opposing-concept evidence. "
                    f"Geometric near-zeros stay in Not followed."
                )
            else:
                note = _contrary_close_note(str(asked), state)
        else:
            note = (
                f"No close lines for {tried!r} yet. "
                f"Reply with a work, speaker, or a line from the archive."
            )
        state["qualitative"] = note
        state["reply"] = note
        _append(state, "framer", note)
        return state
    note = _quality_note(
        hits,
        ask=str(state.get("research_interest") or state.get("sense_query") or ""),
        relation=(state.get("relation") or "similar").lower(),
    )
    state["qualitative"] = note
    # Ranked Matches already carry the story — keep the prose off the reply.
    _note(state, "framer", note)
    state["reply"] = ""
    return state


def _followup(state: ResearchState) -> ResearchState:
    """User replied after a briefing or a scatter pause."""
    msg = (state.get("user_message") or "").strip()
    focusing = state.get("phase") == "need_focus" or state.get("verdict") == "need_focus"
    _log_user(state)
    kind, interest = classify_intent(msg)
    if kind == "direct":
        state["phase"] = "intent"
        state["awaiting_user"] = False
        return state
    node = _node_from_ask(msg)
    label = interest or _interest_label(msg)
    if node:
        state["sense_query"] = node
    elif label:
        state["sense_query"] = label
    if label:
        state["research_interest"] = label
        state["focus"] = label
    if focusing:
        # Still a new Sense pass — never keep prior held cards / scores.
        # (Keeping them contaminated the desk with stale 1.00 ranks from the last Ask.)
        state["loop_count"] = 0
        state["_bore_down"] = False
        state["approved_hits"] = []
        state["tried_queries"] = []
        state["_nearby_queries"] = []
        state["_widen_meta"] = {}
        state.pop("_widen_pick_relation", None)
        state.pop("_widen_pick_ecco_n", None)
        state.pop("_sterile_probes_tried", None)
        state["_pass_hits"] = []
        state["_sense_pool"] = []
        state["_unfollowed"] = []
        state["decision_trail"] = []
        state["_bear_down_queue"] = []
        state["_bear_down_paths"] = 0
        _latency_begin(state)
    else:
        state["loop_count"] = 0
        state["approved_hits"] = []
        state["tried_queries"] = []
        state["_bore_down"] = False
        state["_nearby_queries"] = []
        state["_widen_meta"] = {}
        state.pop("_widen_pick_relation", None)
        state.pop("_widen_pick_ecco_n", None)
        state.pop("_sterile_probes_tried", None)
        state["_pass_hits"] = []
        state["_sense_pool"] = []
        state["_unfollowed"] = []
        state["decision_trail"] = []
        state["_bear_down_queue"] = []
        state["_bear_down_paths"] = 0
        _latency_begin(state)
    state["phase"] = "search"
    state["awaiting_user"] = False
    return state


def _run_until_wait(state: ResearchState) -> ResearchState:
    """Drive one user turn through the compiled LangGraph (including widen cycles)."""
    out = _compiled_graph().invoke(dict(state), {"recursion_limit": 48})
    return out if out else state  # type: ignore[return-value]


# Spinner copy is the live graph node, not a metaphor. Search has three entries
# because that node is reused: first retrieve, after widen, after bear_down.
# Intent / plain Sense scan have no chant — Ask is already on screen.
_PREVIEW: dict[str, str] = {
    "intent": "",
    "search": "Sense retrieve",
    "search_plays": "Scoring plays",
    "search_short": "Scoring short prose",
    "search_prose": "Scoring prose",
    "search_wide": "Widen retrieve",
    "search_hit": "Bear-down retrieve",
    "language": "Language pass",
    "topic": "Signing lines",
    "echo": "Echo pass",
    "reassess": "Reassess",
    "widen": "Choosing next Motif",
    "bear_down": "Bear down",
    "need_focus": "Need a focus",
    "narrow": "Need a focus",
    "brief": "Setting the list",
    "guide": "Setting the list",
    "followup": "Follow-up",
}


def _scope_label(state: ResearchState) -> str:
    """Human label for the active works/sources filter."""
    names: list[str] = []
    for wid in state.get("works") or []:
        work = literary_works.LITERARY_WORKS.get(str(wid)) or {}
        title = str(work.get("title") or "").strip()
        if title:
            names.append(title)
        else:
            names.append(str(wid).replace("_", " "))
    for sid in state.get("sources") or []:
        title = literary_works.SOURCE_TITLES.get(str(sid)) or str(sid).replace("_", " ").title()
        if title and title not in names:
            names.append(title)
    if not names:
        return ""
    if len(names) <= 3:
        return _join_names(names)
    return f"{_join_names(names[:3])} (+{len(names) - 3})"


def _latest_specialist_note(state: ResearchState) -> str:
    for msg in reversed(list(state.get("messages") or [])):
        if msg.get("role") != "assistant":
            continue
        agent = str(msg.get("agent") or "")
        if agent in {"archivist", "language", "topic", "echo", "validator"}:
            text = str(msg.get("text") or "").strip()
            if text:
                return text
    return str(state.get("qualitative") or "").strip()


def _motive_for(node: str, state: ResearchState) -> str:
    """Why this step is running — prioritization / expectation for the UI."""
    name = (node or "").lstrip("_") or str(state.get("phase") or "")
    q = str(state.get("sense_query") or "").strip()
    interest = str(state.get("research_interest") or "").strip()
    scope = _scope_label(state)
    approved_n = len(state.get("approved_hits") or [])
    loops = int(state.get("loop_count") or 0)
    if name == "intent":
        return "Classify whether this is a research Ask or a direct question."
    if name == "search":
        if state.get("_bore_down"):
            return f"Re-Sense a strong hit line to tighten the match{f' within {scope}' if scope else ''}."
        if loops > 0:
            return (
                f"Widen with unused neighbor {q!r} "
                f"(loop {loops}; keep reader scope{f' — {scope}' if scope else ''})."
            )
        return (
            # f"Retrieve lines for {q or interest or 'the Ask'!r}"
            f"{f' limited to {scope}' if scope else ''}."
        )
    if name == "language":
        return "Drop illegible / non-verse noise before topical sign-off."
    if name == "topic":
        return "Sign lines that still look on-motif after the language pass."
    if name == "echo":
        return "Tag distinctive lines as Sound seeds."
    if name == "reassess":
        return f"Judge whether {approved_n} approved line(s) are enough, or widen / bear down."
    if name == "widen":
        nxt = str(state.get("_next_query") or q or "").strip()
        return f"Try unused neighbor query {nxt!r} without leaving the selected works."
    if name == "bear_down":
        return f"One more Sense pass on a promising line{f' in {scope}' if scope else ''}."
    if name in {"need_focus", "narrow"}:
        return "Ask the reader for a tighter motif; results are scattershot."
    if name in {"brief", "guide"}:
        return "Package the approved list for the reader."
    if name == "followup":
        return "Incorporate the reader's reply into the next Sense pass."
    return ""


def _preview_for(node: str, state: ResearchState) -> str:
    name = (node or "").lstrip("_")
    # Live progress from search_literature / DNB already set a precise preview.
    live = str(state.get("preview") or "").strip()
    if live and name in {"search", "widen"} and (
        live.startswith("Scoring Sense")
        or live.startswith("Looking up Motif")
        or live.startswith("DNB alias")
        or live.startswith("Motif ·")
        or live.startswith("Ranking Sense")
        or live.startswith("ECCO")
        or live.startswith("period ")
    ):
        return live
    if name == "search":
        if state.get("_bore_down"):
            base = _PREVIEW["search_hit"]
        elif int(state.get("loop_count") or 0) > 0:
            base = _PREVIEW["search_wide"]
        else:
            base = _PREVIEW["search"]
    else:
        base = _PREVIEW.get(name) or _PREVIEW.get(str(state.get("phase") or ""), "Working")
    q = str(state.get("sense_query") or "").strip()
    if name == "search" and q:
        short = q if len(q) <= 42 else q[:39] + "…"
        rel = ""
        meta = _widen_meta_for(state, q)
        if meta.get("relation"):
            rel = f" · {meta['relation']}"
        return f"{base} · “{short}”{rel}" if base else f"“{short}”{rel}"
    if name == "widen":
        nxt = str(state.get("_next_query") or "").strip()
        meta = _widen_meta_for(state, nxt) if nxt else {}
        if nxt:
            tag = str(meta.get("relation") or "neighbor")
            return f"Next Motif · “{nxt[:40]}” · {tag}"
    return base


def _preview_bank(node: str, state: ResearchState) -> tuple[str, ...]:
    return (_preview_for(node, state),)


def _stamp_preview(state: ResearchState, node: str) -> ResearchState:
    if node in {"_dispatch", "dispatch"}:
        return state
    state["preview"] = _preview_for(node, state)
    return state


def _aside_pool(st: dict[str, Any]) -> list[dict[str, Any]]:
    """True drops only (reassess stamped). Never the mid-search scoring pool."""
    return list(st.get("_unfollowed") or [])


def _under_consideration(st: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Sense neighbors scored this pass that are not on the shortlist yet.
    These are *not* Not-Followed — they are still in flight until reassess.
    """
    phase = str(st.get("phase") or "")
    inflight = phase in {
        "search",
        "language",
        "topic",
        "echo",
        "widen",
        "bear_down",
    } or phase.startswith("search_")
    if not inflight:
        return []
    shortlist = list(st.get("_pass_hits") or st.get("hits") or [])
    held = [h for h in (st.get("approved_hits") or []) if h.get("approved")]
    skip_keys = {_hit_key(h) for h in shortlist + held}
    skip_fps = {
        _text_fingerprint(h)
        for h in shortlist + held
        if _text_fingerprint(h)
    }
    out: list[dict[str, Any]] = []
    for h in st.get("_sense_pool") or []:
        if _hit_key(h) in skip_keys:
            continue
        fp = _text_fingerprint(h)
        if fp and fp in skip_fps:
            continue
        tagged = dict(h)
        tagged.setdefault("aside_reason", "scoring")
        tagged["followed"] = False
        out.append(tagged)
    return out


def _retrieval_snapshot(st: dict[str, Any]) -> dict[str, Any]:
    """Live cutoffs + held fitness — not gold Precision (no Ask labels)."""
    relation = (st.get("relation") or "similar").lower()
    on_target = ON_TARGET_GOODNESS.get(relation, ON_TARGET_GOODNESS["similar"])
    phase = str(st.get("phase") or "")
    inflight = phase in {
        "search",
        "language",
        "topic",
        "echo",
        "widen",
        "bear_down",
    } or phase.startswith("search_")
    held = [h for h in (st.get("approved_hits") or []) if h.get("approved")]
    if not held and inflight:
        held = list(st.get("_pass_hits") or st.get("hits") or [])
    sims_all = [float(h.get("similarity") or 0) for h in held]
    if relation in {"opposite", "contrary"}:
        # Ask-cosine: lower / more negative = more contrary. Do not drop s ≤ 0.
        sims = list(sims_all)
        mean = sum(sims) / len(sims) if sims else 0.0
        best = min(sims_all) if sims_all else 0.0  # most contrary
        claim_ok = sum(
            1 for h in held if _hit_contrary_claim_worthy(h)
        )
        return {
            "floor": None,
            "on_target": on_target,
            "claim_sim": contrary_ceiling(),
            "mean_sim": round(mean, 3),
            "best_sim": round(best, 3),
            "held_n": len(held),
            "above_floor_n": claim_ok,
            "above_floor_share": (
                round(claim_ok / len(held), 3) if held else None
            ),
            "score_axis": "ask_cosine",
            "score_note": "contrary: lower Ask cosine is better",
        }
    if relation == "orthogonal":
        sims = list(sims_all)
        mean = sum(sims) / len(sims) if sims else 0.0
        # Closest to zero Ask cosine.
        best = min(sims_all, key=lambda s: abs(s)) if sims_all else 0.0
        return {
            "floor": None,
            "on_target": on_target,
            "claim_sim": None,
            "mean_sim": round(mean, 3),
            "best_sim": round(best, 3),
            "held_n": len(held),
            "above_floor_n": len(held),
            "above_floor_share": 1.0 if held else None,
            "score_axis": "ask_cosine",
            "score_note": "neither: Ask cosine near 0",
        }
    # Similar: mean of Matches only. Asides must not drag the headline.
    sims = [s for s in sims_all if s > 0]
    mean = sum(sims) / len(sims) if sims else 0.0
    best = max(sims_all) if sims_all else 0.0
    above_floor = len(sims_all)
    return {
        "floor": None,
        "on_target": on_target,
        "claim_sim": claim_sim(),
        "mean_sim": round(mean, 3) if sims else None,
        "best_sim": round(best, 3),
        "held_n": len(held),
        "above_floor_n": above_floor,
        "above_floor_share": round(above_floor / len(sims_all), 3) if sims_all else None,
        "score_axis": "ask_cosine",
        "score_note": "similar: higher Ask cosine is better",
    }


def _contrary_fan_receipt(state: ResearchState) -> dict[str, Any] | None:
    """Proof of this Contrary rendering: what was read, ignored, and capped.

    Session-only. It describes the run that produced the citations.
    """
    relation = (state.get("relation") or "similar").lower()
    if relation not in {"opposite", "contrary"}:
        return None
    ask = str(state.get("research_interest") or state.get("sense_query") or "")
    ignored = [str(w).strip() for w in (state.get("_contrary_ignore") or []) if str(w).strip()]
    caps = state.get("_contrary_caps") or {}
    held = [h for h in (state.get("approved_hits") or []) if h.get("approved")]
    paths: list[dict[str, Any]] = []
    for rec in state.get("_contrary_concepts") or []:
        pole = str(rec.get("concept") or "").strip()
        factor = str(rec.get("sense") or "").strip()
        if not pole:
            continue
        cap = _contrary_path_cap(state, pole, factor)
        n_held = sum(
            1
            for h in held
            if pole.lower() in {str(c).lower() for c in (h.get("contrary_concepts") or [])}
            or str(h.get("contrary_concept") or "").lower() == pole.lower()
            or str(h.get("probe_query") or "").lower() == pole.lower()
        )
        paths.append(
            {
                "factor": factor,
                "pole": pole,
                "cap": cap,
                "held": n_held,
                "capped": pole.lower() in {str(k).lower() for k in caps} or factor.lower() in {str(k).lower() for k in caps},
            }
        )
    tried = [t for t in _last_contrary_tried if t]
    pole_names = {p["pole"].lower() for p in paths}
    dropped: list[str] = []
    seen_drop: set[str] = set()
    for name in list(state.get("_contrary_dropped") or []) + [
        t for t in tried if t.lower() not in pole_names
    ]:
        key = str(name).strip().lower()
        if not key or key in seen_drop or key in pole_names:
            continue
        seen_drop.add(key)
        dropped.append(str(name).strip())
    return {
        "ask": ask,
        "uses": list(state.get("_contrary_uses") or [])[:_CONTRARY_USE_N],
        "neighbors": list(state.get("_contrary_neighbors") or [])[:8],
        "ignored": ignored,
        "paths": paths,
        "dropped": dropped[:8],
    }

## this is an essential method in main execution path!
def _status_event(st: dict[str, Any], *, fallback_phase: str = "") -> dict[str, Any]:
    """Rich progress payload for SSE (preview + semantic observability)."""
    phase = str(st.get("phase") or fallback_phase or "")
    preview = str(st.get("preview") or _preview_for(phase, st) or "").strip()
    approved = [h for h in (st.get("approved_hits") or []) if h.get("approved")]
    pass_hits = list(st.get("_pass_hits") or st.get("hits") or [])
    asides = _aside_pool(st)
    scoring = _under_consideration(st)
    relation = (st.get("relation") or "similar").lower()
    # Prefer strongest Ask near-misses in the ticker (not newest widen junk).
    if relation in {"opposite", "contrary"}:
        glance_src = sorted(asides, key=lambda h: float(h.get("similarity") or 0))[
            :40
        ]
        scoring_src = sorted(scoring, key=lambda h: float(h.get("similarity") or 0))[
            :24
        ]
    else:
        glance_src = sorted(
            asides,
            key=lambda h: max(
                float(h.get("similarity") or 0),
                float(h.get("concept_similarity") or 0),
                float(h.get("sentence_similarity") or 0),
            ),
            reverse=True,
        )[:40]
        scoring_src = sorted(
            scoring, key=lambda h: float(h.get("similarity") or 0), reverse=True
        )[:24]
    held_src = approved or pass_hits
    ## EXAMINE HERE ... ARE THERE SERIOUS / INEFFICIENCIES and REDUNDANCIES HERE?
    return {
        "type": "status",
        "preview": preview,
        "phase": phase,
        "loop": int(st.get("loop_count") or 0),
        "sense_query": str(st.get("sense_query") or ""),
        "research_interest": str(st.get("research_interest") or ""),
        "motive": _motive_for(phase, st),  # type: ignore[arg-type]
        "scope": _scope_label(st),  # type: ignore[arg-type]
        "sources": list(st.get("sources") or []),
        "works": list(st.get("works") or []),
        "approved_n": len(approved),
        "pass_n": len(pass_hits),
        "unfollowed_n": len(asides),
        "scoring_n": len(scoring),
        "note": _latest_specialist_note(st),  # type: ignore[arg-type]
        "tried_queries": list(st.get("tried_queries") or [])[-8:],
        "looking_at": _work_breakdown(scoring),
        "aside_works": _work_breakdown(asides),
        "glances": _glance_lines(glance_src, limit=32, followed=False, stage="aside"),
        "scoring": _glance_lines(scoring_src, limit=20, followed=False, stage="scoring"),
        "held_preview": _glance_lines(held_src, limit=8, followed=True, stage="held"),
        "retrieval": _retrieval_snapshot(st),
        "decision_trail": list(st.get("decision_trail") or []),
        "contrary_fan": _contrary_fan_receipt(st),  # type: ignore[arg-type]
    }


def _work_breakdown(hits: list[dict[str, Any]], *, limit: int = 8) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for h in hits:
        # Lump by source collection so nested features (Modest Proposal, Tub
        # sections, Essay epistles) are not counted beside their parent.
        title = literary_works.lump_title_for_hit(h)
        counts[title] = counts.get(title, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
    return [{"title": t, "n": n} for t, n in ranked]


def _glance_lines(
    hits: list[dict[str, Any]],
    *,
    limit: int = 6,
    followed: bool | None = None,
    stage: str | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for h in hits:
        line = _first_line(h)
        if not line:
            continue
        key = line.lower()
        if key in seen:
            continue
        seen.add(key)
        reason = str(h.get("aside_reason") or "").strip() or None
        if not reason and stage == "aside":
            if h.get("legible") is False:
                reason = "illegible"
            elif h.get("valid") is False:
                reason = "unsigned"
            else:
                reason = "not_held 1"
        row: dict[str, Any] = {
            "text": line,
            "work": str(h.get("work_title") or "").strip() or _work_label(h) or "",
            "similarity": round(float(h.get("similarity") or 0), 3),
            "table": h.get("table"),
            "id": h.get("id"),
        }
        if h.get("concept_similarity") is not None:
            row["concept_similarity"] = round(float(h.get("concept_similarity") or 0), 3)
        if h.get("sentence_similarity") is not None:
            row["sentence_similarity"] = round(float(h.get("sentence_similarity") or 0), 3)
        if followed is not None:
            row["followed"] = followed
        elif "followed" in h:
            row["followed"] = bool(h.get("followed"))
        if stage:
            row["stage"] = stage
        if reason:
            row["reason"] = reason
        out.append(row)
        if len(out) >= limit:
            break
    return out


def new_state(payload: dict[str, Any]) -> ResearchState:
    return ResearchState(
        phase="intent",
        awaiting_user=False,
        reply="",
        agent="framer",
        messages=[],
        user_message=str(payload.get("question") or ""),
        intent_kind="",
        research_interest="",
        focus="",
        sense_query=str(payload.get("sense_query") or "").strip(),
        sound_query=str(payload.get("sound_query") or "").strip(),
        survey_queries=[],
        out_of_corpus=[],
        sources=list(payload.get("sources") or []),
        works=list(payload.get("works") or []),
        relation=str(payload.get("relation") or "similar"),
        min_syllables=payload.get("min_syllables"),
        max_syllables=payload.get("max_syllables"),
        survey=[],
        sense_hits=[],
        sound_hits=[],
        hits=[],
        approved_hits=[],
        _pass_hits=[],
        _sense_pool=[],
        _unfollowed=[],
        stats={},
        qualitative="",
        verdict="",
        sense_forks=[],
        topic_note="",
        language_note="",
        echo_note="",
        quote_setup="",
        topic="",
        loop_count=0,
        tried_queries=[],
        emphasize=[],
        target_n=(
            result_cap_of(payload.get("result_limit", payload.get("limit")))
            or UNCAPPED_FETCH
        ),
        result_cap=result_cap_of(payload.get("result_limit", payload.get("limit"))),
        decision_trail=[],
        _user_logged=False,
        _nearby_queries=[],
        _widen_meta={},
        _vector_backend="",
        _next_query="",
        _bore_down=False,
        _bear_down_queue=[],
        _bear_down_paths=0,
        preview="",
        _preview_i=0,
        _contrary_dropped=[],
        _contrary_poles=[
            str(w).strip() for w in (payload.get("contrary_poles") or []) if str(w).strip()
        ],
        _contrary_exhausted=[],
        _contrary_retries_open=False,
        _contrary_reinvents=0,
        _contrary_ignore=[str(w).strip() for w in (payload.get("contrary_ignore") or []) if str(w).strip()],
        _contrary_caps={
            str(k): int(v)
            for k, v in (payload.get("contrary_caps") or {}).items()
            if str(k).strip()
        },
    )


def _prepare_turn(thread_id: Optional[str], payload: dict[str, Any]) -> tuple[str, ResearchState]:
    tid = thread_id or str(uuid.uuid4())
    incoming = str(payload.get("question") or "").strip()
    if tid not in _threads:
        state = new_state(payload)
        _threads[tid] = state
    else:
        state = _threads[tid]
        state["user_message"] = incoming
        if payload.get("sense_query") is not None:
            incoming_sense = str(payload.get("sense_query") or "").strip()
            derived = _node_from_ask(incoming_sense or incoming)
            if derived:
                state["sense_query"] = derived
            elif incoming_sense:
                state["sense_query"] = _interest_label(incoming_sense)
        if payload.get("sound_query") is not None:
            state["sound_query"] = str(payload.get("sound_query") or "").strip()
        if payload.get("sources") is not None:
            state["sources"] = list(payload.get("sources") or [])
        if payload.get("works") is not None:
            state["works"] = list(payload.get("works") or [])
        if state.get("phase") == "done":
            prev_sense, prev_sound = state.get("sense_query"), state.get("sound_query")
            state = new_state(payload)
            if prev_sense and not state.get("sense_query"):
                state["sense_query"] = prev_sense
            if prev_sound and not state.get("sound_query"):
                state["sound_query"] = prev_sound
            _threads[tid] = state
    state["_user_logged"] = False
    state["awaiting_user"] = False
    if "contrary_ignore" in payload:
        state["_contrary_ignore"] = [
            str(w).strip() for w in (payload.get("contrary_ignore") or []) if str(w).strip()
        ]
    if "contrary_caps" in payload:
        caps: dict[str, int] = {}
        for k, v in (payload.get("contrary_caps") or {}).items():
            if not str(k).strip():
                continue
            try:
                caps[str(k)] = max(1, min(8, int(v)))
            except (TypeError, ValueError):
                continue
        state["_contrary_caps"] = caps
    if "contrary_poles" in payload:
        state["_contrary_poles"] = [
            str(w).strip() for w in (payload.get("contrary_poles") or []) if str(w).strip()
        ]
    return tid, state


def _cap_display(hits: list[dict[str, Any]], state: ResearchState) -> list[dict[str, Any]]:
    relation = (state.get("relation") or "similar").lower()
    if relation in {"opposite", "contrary"}:
        ordered = sorted(hits, key=lambda h: float(h.get("similarity") or 0))
    else:
        stamp_similar_rank(hits)
        ordered = sorted(hits, key=similar_sort_key, reverse=True)
    cap = state.get("result_cap")
    if not cap:
        return ordered
    return ordered[: int(cap)]


def _decorate_similar_citations(
    hits: list[dict[str, Any]], state: ResearchState
) -> list[dict[str, Any]]:
    """Stamp exact-claim badges + (Ask, sentence) order for the desk."""
    ask = (
        (state.get("research_interest") or state.get("sense_query") or "")
        .strip()
    )
    if ask:
        for h in hits:
            # Skip re-stamp when already labeled for this Ask form.
            if h.get("sense_claim") and h.get("sense_claim_form"):
                continue
            _stamp_sense_claim_meta(h, ask)
    stamp_similar_rank(hits)
    return sorted(hits, key=similar_sort_key, reverse=True)


def _snapshot(tid: str, state: ResearchState) -> dict[str, Any]:
    relation = (state.get("relation") or "similar").lower()
    hits = _cap_display(
        _with_sound_revision(
            [h for h in (state.get("approved_hits") or state.get("hits") or []) if h.get("approved")],
            state,
            score=True,
        ),
        state,
    )
    if relation not in {"opposite", "contrary"}:
        hits = _decorate_similar_citations(hits, state)
    asides = _aside_pool(state)
    # Strongest Ask near-misses first so widen floods do not hide them.
    if relation in {"opposite", "contrary"}:
        asides_view = sorted(asides, key=lambda h: float(h.get("similarity") or 0))
    else:
        asides_view = sorted(
            asides,
            key=lambda h: max(
                float(h.get("similarity") or 0),
                float(h.get("concept_similarity") or 0),
                float(h.get("sentence_similarity") or 0),
            ),
            reverse=True,
        )
    return {
        "thread_id": tid,
        "phase": state.get("phase") or "",
        "awaiting_user": bool(state.get("awaiting_user")),
        "intent_kind": state.get("intent_kind") or "",
        "research_interest": state.get("research_interest") or "",
        "answer": state.get("reply") or "",
        "focus": state.get("focus") or "",
        "verdict": state.get("verdict") or "",
        "stats": state.get("stats") or {},
        "preview": state.get("preview") or "",
        "survey": state.get("survey") or [],
        "sense_forks": list(state.get("sense_forks") or []),
        "qualitative": state.get("qualitative") or "",
        "analysis": {
            "themes": [],
            "motifs": [],
            "devices": [],
            "question_focus": "",
        },
        "citations": hits,
        # Paths Sense opened but did not hold — why the reader should scan the desk.
        "unfollowed": _glance_lines(
            asides_view, limit=48, followed=False, stage="aside"
        ),
        "sense_query": state.get("sense_query") or "",
        "sound_query": state.get("sound_query") or "",
        "relation": relation,
        "messages": state.get("messages") or [],
        "tried_queries": list(state.get("tried_queries") or []),
        "loop_count": int(state.get("loop_count") or 0),
        "decision_trail": list(state.get("decision_trail") or []),
        "retrieval": _retrieval_snapshot(state),
        # Held Matches by work (not asides — those confused the desk as “Matches so far”).
        "looking_at": _work_breakdown(hits),
        "contrary_fan": _contrary_fan_receipt(state),
        "aside_works": _work_breakdown(asides),
        "latency": _latency_snapshot(state),
    }


def step_research(thread_id: Optional[str], payload: dict[str, Any]) -> dict[str, Any]:
    """Advance one user turn. Returns UI-facing snapshot."""
    tokens = bind_ask_bars(payload)
    try:
        tid, state = _prepare_turn(thread_id, payload)
        state = _run_until_wait(state)
        _threads[tid] = state
        return _snapshot(tid, state)
    finally:
        release_ask_bars(tokens)


def iter_research(thread_id: Optional[str], payload: dict[str, Any]):
    """Yield status/preview/partial events, then a final snapshot (`type=done`)."""
    tokens = bind_ask_bars(payload)
    try:
        yield from _iter_research(thread_id, payload)
    except Exception as exc:
        _search_trace("ask.cut", error=type(exc).__name__, detail=exc)
        yield {
            "type": "done",
            "phase": "error",
            "error": _clip_trace(exc),
            "preview": "Search stream cut",
        }
    finally:
        release_ask_bars(tokens)


def _iter_research(thread_id: Optional[str], payload: dict[str, Any]):
    """Yield status/preview/partial events, then a final snapshot (`type=done`)."""
    tid, state = _prepare_turn(thread_id, payload)
    _search_trace(
        "ask.start",
        relation=state.get("relation"),
        ask=state.get("research_interest") or payload.get("question"),
        thread=tid,
    )
    last: dict[str, Any] = dict(state)
    seen_key = ""
    seen_approved = 0
    tick = 0

    def emit_status(st: dict[str, Any], fallback_phase: str = "", *, force: bool = False):
        nonlocal seen_key, tick
        ev = _status_event(st, fallback_phase=fallback_phase)
        preview = str(ev.get("preview") or "").strip()
        looking = ev.get("looking_at") or []
        glance0 = (ev.get("glances") or [{}])[0].get("text") if ev.get("glances") else ""
        tick += 1
        # Include tick when force (custom mid-search heartbeats) so each batch lands.
        key = "|".join(
            [
                preview,
                str(ev.get("phase") or ""),
                str(ev.get("approved_n") or 0),
                str(ev.get("pass_n") or 0),
                str(ev.get("unfollowed_n") or 0),
                str(ev.get("scoring_n") or 0),
                str((ev.get("retrieval") or {}).get("mean_sim") or ""),
                str(ev.get("sense_query") or ""),
                str(ev.get("note") or ""),
                ",".join(f"{w.get('title')}:{w.get('n')}" for w in looking[:5]),
                str(glance0 or ""),
                str(st.get("_progress_step") or ""),
                str(tick) if force else "",
            ]
        )
        if not preview or (not force and key == seen_key):
            return None
        seen_key = key
        return {**ev, "type": "preview", "step": st.get("_progress_step") or tick}

    opener = emit_status(
        {**last, "preview": _preview_for("intent", last), "phase": last.get("phase") or "intent"},
        "intent",
        force=True,
    )
    if opener:
        yield opener

    stream = _compiled_graph().stream(
        dict(state),
        {"recursion_limit": 48},
        stream_mode=["values", "custom"],
    )
    for item in stream:
        if isinstance(item, tuple) and len(item) == 2:
            mode, chunk = item
        else:
            mode, chunk = "values", item
        if mode == "custom":
            if isinstance(chunk, dict) and chunk.get("preview"):
                # Mid-node heartbeats from get_stream_writer (search batches).
                yield {**chunk, "type": chunk.get("type") or "preview"}
            continue
        last = chunk if chunk else last
        _threads[tid] = last  # type: ignore[assignment]
        ev = emit_status(last)  # type: ignore[arg-type]
        if ev:
            yield ev
        approved = _with_sound_revision(
            [h for h in (last.get("approved_hits") or []) if h.get("approved")],
            last,  # type: ignore[arg-type]
            score=False,
        )
        if len(approved) > seen_approved:
            seen_approved = len(approved)
            status = _status_event(last)  # type: ignore[arg-type]
            shown = _cap_display(approved, last)  # type: ignore[arg-type]
            if str(last.get("relation") or "similar").lower() not in {"opposite", "contrary"}:
                stamp_similar_rank(shown)
            yield {
                **status,
                "type": "partial",
                "citations": shown,
                "approved_n": len(shown),
            }
        if last.get("awaiting_user"):
            break
    _threads[tid] = last  # type: ignore[assignment]
    _latency_mark(
        last,  # type: ignore[arg-type]
        "brief",
        phase=last.get("phase"),
        verdict=last.get("verdict"),
        held=len([h for h in (last.get("approved_hits") or []) if h.get("approved")]),
    )
    latency = _latency_print_summary(last)  # type: ignore[arg-type]
    snap = _snapshot(tid, last)  # type: ignore[arg-type]
    snap["type"] = "done"
    snap["latency"] = latency
    _search_trace(
        "ask.done",
        phase=last.get("phase"),
        verdict=last.get("verdict"),
        held=len(last.get("approved_hits") or []),
        ask=last.get("research_interest"),
        total_ms=latency.get("total_ms"),
    )
    yield snap


_COMPILED_GRAPH = None


def _lg_node(fn):
    """LangGraph dict schema drops a node that returns the same object or None."""
    def wrapped(state):
        payload = dict(state or {})
        name = getattr(fn, "__name__", "node").lstrip("_")
        _search_trace(
            f"node.{name}",
            phase=payload.get("phase"),
            relation=payload.get("relation"),
            q=payload.get("sense_query") or payload.get("research_interest"),
        )
        payload = _stamp_preview(payload, f"_{name}" if not name.startswith("_") else name)
        out = fn(payload)
        result = payload if out is None else dict(out)
        _search_trace(
            f"node.{name}.out",
            phase=result.get("phase"),
            verdict=result.get("verdict"),
            hits=len(result.get("hits") or []),
            held=len([h for h in (result.get("approved_hits") or []) if h.get("approved")]),
        )
        return result
    wrapped.__name__ = getattr(fn, "__name__", "node")
    return wrapped


def _dispatch(state: ResearchState) -> ResearchState:
    """No-op. Conditional edges resume at the paused phase."""
    return dict(state)  # type: ignore[return-value]


def _compiled_graph():
    global _COMPILED_GRAPH
    if _COMPILED_GRAPH is None:
        _COMPILED_GRAPH = build_langgraph()
    return _COMPILED_GRAPH


def build_langgraph():
    """Compile intent → search → … → reassess ⇄ widen → brief. Live Ask uses this."""
    from langgraph.graph import END, StateGraph

    g = StateGraph(ResearchState)
    g.add_node("dispatch", _lg_node(_dispatch))
    g.add_node("intent", _lg_node(_intent))
    g.add_node("search", _lg_node(_search))
    g.add_node("language", _lg_node(_language))
    g.add_node("topic", _lg_node(_topic))
    g.add_node("echo", _lg_node(_echo))
    g.add_node("reassess", _lg_node(_reassess))
    g.add_node("widen", _lg_node(_widen))
    g.add_node("narrow", _lg_node(_narrow))
    g.add_node("bear_down", _lg_node(_bear_down))
    g.add_node("brief", _lg_node(_guide))
    g.add_node("followup", _lg_node(_followup))

    def after_dispatch(s):
        s = s or {}
        phase = s.get("phase") or "intent"
        if phase in {"guide", "need_focus", "narrow"}:
            return "followup"
        if phase in {
            "intent", "search", "language", "topic", "echo",
            "reassess", "widen", "narrow", "bear_down", "brief",
        }:
            return phase
        return "intent"

    def after_intent(s):
        s = s or {}
        if s.get("phase") == "search":
            return "search"
        if s.get("phase") == "brief":
            return "brief"
        return END

    def after_reassess(s):
        s = s or {}
        phase = s.get("phase") or "brief"
        if phase == "search":
            return "search"
        if phase == "bear_down":
            return "bear_down"
        if phase == "widen":
            return "widen"
        if phase == "narrow":
            return END
        if phase == "need_focus":
            return END
        return "brief"

    def after_followup(s):
        s = s or {}
        if s.get("phase") == "intent":
            return "intent"
        return "search"

    g.set_entry_point("dispatch")
    g.add_conditional_edges(
        "dispatch",
        after_dispatch,
        {
            "intent": "intent",
            "search": "search",
            "language": "language",
            "topic": "topic",
            "echo": "echo",
            "reassess": "reassess",
            "widen": "widen",
            "narrow": "narrow",
            "bear_down": "bear_down",
            "brief": "brief",
            "followup": "followup",
        },
    )
    g.add_conditional_edges("intent", after_intent, {"search": "search", "brief": "brief", END: END})
    g.add_edge("search", "language")
    g.add_edge("language", "topic")
    g.add_edge("topic", "echo")
    g.add_edge("echo", "reassess")
    g.add_conditional_edges(
        "reassess",
        after_reassess,
        {
            "brief": "brief",
            "search": "search",
            "widen": "widen",
            "bear_down": "bear_down",
            END: END,
        },
    )
    g.add_edge("widen", "search")
    g.add_edge("bear_down", "search")
    g.add_edge("brief", END)
    g.add_conditional_edges(
        "followup",
        after_followup,
        {"intent": "intent", "search": "search"},
    )
    return g.compile()


def suggest_motifs_from_glances(
    *,
    ask: str = "",
    glances: list[str] | None = None,
    limit: int = 4,
) -> dict[str, Any]:
    """
    Ollama as a no-pollution HUD helper only.

    Input: Ask + Not-followed glance lines currently flitting past.
    Output: short motif chips the reader may click into Ask.
    Never writes to JSONL, Postgres, or training pairs.
    """
    if _ollama_preflight() != "ok":
        return {"motifs": [], "ollama": False, "status": _last_ollama_status}
    lines = [re.sub(r"\s+", " ", str(g or "")).strip() for g in (glances or [])]
    lines = [g for g in lines if g][:10]
    if not lines and not (ask or "").strip():
        return {"motifs": [], "ollama": True}
    blob = "\n".join(f"- {g}" for g in lines) or "(no glances yet)"
    system = (
        "You help a Scriblerus Club researcher. From nearby verse lines that were "
        "retrieved but not followed, suggest short Sense motifs to try next. "
        "JSON only: {\"motifs\":[\"...\", \"...\"]}. "
        "Each motif is 2–5 words, Augustan-friendly, no quotes, no commentary."
    )
    user = f"Ask: {(ask or '').strip() or '(none)'}\nNot followed:\n{blob}"
    raw = _chat(
        system,
        user,
        json_mode=True,
        timeout=_OLLAMA_INVENT_TIMEOUT,
        num_predict=_OLLAMA_INVENT_NUM_PREDICT,
    )
    data = _parse_json(raw)
    motifs: list[str] = []
    for m in data.get("motifs") or []:
        t = re.sub(r"\s+", " ", str(m or "")).strip().strip("\"'")
        if 2 <= len(t.split()) <= 6 and t.lower() not in {x.lower() for x in motifs}:
            motifs.append(t)
        if len(motifs) >= max(1, min(limit, 6)):
            break
    return {"motifs": motifs, "ollama": True}


def status() -> dict[str, Any]:
    return {
        "ollama": _ollama_ok(),
        "model": OLLAMA_MODEL,
        "pipeline": "langgraph: intent → search → … → reassess ⇄ widen / bear_down / need_focus → brief",
        "search_backend": "postgres-minilm (sound on demand)",
        "survey": [],
        "langsmith": os.environ.get("LANGCHAIN_TRACING_V2", "false").lower() == "true",
        "training": (
            "training/pipeline.py — JSONL → pairs; "
            "Ollama invents motif poles / forks (not matches / not gold)"
        ),
    }
