"""Persist Sense feedback (dismiss + rank prefs). No hardcoded query fixes.

Append-only JSONL under training/out/ — later: pairwise re-ranker / precision
sketches / DB. Never rewrites the corpus or MiniLM index.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "training" / "out"
FEEDBACK_PATH = OUT_DIR / "sense_feedback.jsonl"

# negative = dismiss / not a match
# rank_too_high = does not deserve this rank (should move down)
# rank_too_low = should be higher
ALLOWED_LABELS = frozenset({"negative", "rank_too_high", "rank_too_low", "positive"})

LABEL_DISPLAY = {
    "negative": "Not a match",
    "rank_too_high": "Ranked too high",
    "rank_too_low": "Should be higher",
    "positive": "Sense gold (keep)",
}


def _load_rows() -> list[dict[str, Any]]:
    if not FEEDBACK_PATH.exists():
        return []
    rows: list[dict[str, Any]] = []
    with FEEDBACK_PATH.open(encoding="utf-8") as f:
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


def record_sense_feedback(entry: dict[str, Any]) -> dict[str, Any]:
    """Append one feedback row. Returns a small summary for the UI."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    label = str(entry.get("label") or "negative").strip() or "negative"
    if label not in ALLOWED_LABELS:
        label = "negative"
    row: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "label": label,
        "ask": str(entry.get("ask") or "").strip(),
        "table": entry.get("table"),
        "id": entry.get("id"),
        "source": entry.get("source"),
        "work_title": entry.get("work_title"),
        "text": str(entry.get("text") or "")[:500],
        "similarity": entry.get("similarity"),
        "channel": entry.get("channel") or "sense",
        # Ranking context — for a future pairwise re-ranker
        "rank": entry.get("rank"),
        "list_size": entry.get("list_size"),
        "neighbor_table": entry.get("neighbor_table"),
        "neighbor_id": entry.get("neighbor_id"),
        "neighbor_text": str(entry.get("neighbor_text") or "")[:240] or None,
        "neighbor_rank": entry.get("neighbor_rank"),
        # Exploration mode tag — local JSONL now; user/public DB later
        "mode": str(entry.get("mode") or "local").strip() or "local",
        # Sense gold scope: primary = in searchable corpus; external = other verse
        "corpus": str(entry.get("corpus") or "primary").strip() or "primary",
        "author": (str(entry.get("author") or "").strip() or None),
        "work": (str(entry.get("work") or entry.get("work_title") or "").strip() or None),
        "relation": str(entry.get("relation") or "similar").lower() or "similar",
    }
    with FEEDBACK_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"ok": True, "path": str(FEEDBACK_PATH.relative_to(ROOT)), "recorded": row}


def feedback_stats() -> dict[str, Any]:
    """Cheap aggregates for a future precision / preference sketch."""
    rows = _load_rows()
    if not rows:
        return {
            "ok": True,
            "n": 0,
            "by_label": {},
            "asks": 0,
            "rank_prefs": 0,
            "store": "jsonl",
            "path": str(FEEDBACK_PATH.relative_to(ROOT)),
        }
    by_label: dict[str, int] = {}
    asks: set[str] = set()
    rank_prefs = 0
    for row in rows:
        lab = str(row.get("label") or "negative")
        by_label[lab] = by_label.get(lab, 0) + 1
        if lab in {"rank_too_high", "rank_too_low"}:
            rank_prefs += 1
        ask = str(row.get("ask") or "").strip()
        if ask:
            asks.add(ask.lower())
    return {
        "ok": True,
        "n": len(rows),
        "by_label": by_label,
        "asks": len(asks),
        "rank_prefs": rank_prefs,
        "store": "jsonl",
        "path": str(FEEDBACK_PATH.relative_to(ROOT)),
    }


def _sim_bins(sims: list[float]) -> list[dict[str, Any]]:
    edges = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01]
    labels = ["<.3", ".3–.4", ".4–.5", ".5–.6", ".6–.7", ".7–.8", ".8+"]
    counts = [0] * len(labels)
    for s in sims:
        for i in range(len(edges) - 1):
            if edges[i] <= s < edges[i + 1]:
                counts[i] += 1
                break
    return [{"label": labels[i], "n": counts[i]} for i in range(len(labels))]


def feedback_chart(
    *,
    ask: str | None = None,
    mode: str | None = None,
    limit: int = 500,
) -> dict[str, Any]:
    """
    Chart-ready payload from the persistent feedback store.

    JSONL today; same shape can be filled from Postgres / Redis later for
    user vs public exploration modes without changing the Figures UI.
    """
    rows = _load_rows()
    ask_f = (ask or "").strip().lower()
    mode_f = (mode or "").strip().lower()
    if ask_f:
        rows = [r for r in rows if str(r.get("ask") or "").strip().lower() == ask_f]
    if mode_f and mode_f != "all":
        rows = [
            r
            for r in rows
            if str(r.get("mode") or "local").strip().lower() == mode_f
        ]
    if limit > 0 and len(rows) > limit:
        rows = rows[-limit:]

    by_label_c: Counter[str] = Counter()
    neg_sims: list[float] = []
    rank_sims: list[float] = []
    work_neg: Counter[str] = Counter()
    rank_pressure: dict[int, dict[str, int]] = defaultdict(
        lambda: {"too_high": 0, "too_low": 0}
    )
    cumulative: list[dict[str, Any]] = []
    n_neg = n_up = n_down = 0
    asks: set[str] = set()

    for i, row in enumerate(rows, start=1):
        lab = str(row.get("label") or "negative")
        by_label_c[lab] += 1
        ask_s = str(row.get("ask") or "").strip()
        if ask_s:
            asks.add(ask_s.lower())
        sim = row.get("similarity")
        try:
            sim_f = float(sim) if sim is not None else None
        except (TypeError, ValueError):
            sim_f = None
        if lab == "negative":
            n_neg += 1
            if sim_f is not None:
                neg_sims.append(sim_f)
            wt = str(row.get("work_title") or "").strip() or "Untitled"
            work_neg[wt] += 1
        elif lab == "rank_too_high":
            n_down += 1
            if sim_f is not None:
                rank_sims.append(sim_f)
            try:
                rk = int(row.get("rank") or 0)
            except (TypeError, ValueError):
                rk = 0
            if rk > 0:
                rank_pressure[rk]["too_high"] += 1
        elif lab == "rank_too_low":
            n_up += 1
            if sim_f is not None:
                rank_sims.append(sim_f)
            try:
                rk = int(row.get("rank") or 0)
            except (TypeError, ValueError):
                rk = 0
            if rk > 0:
                rank_pressure[rk]["too_low"] += 1

        ts = str(row.get("ts") or "")
        cumulative.append(
            {
                "i": i,
                "ts": ts[:19] if ts else None,
                "n": i,
                "neg": n_neg,
                "rank_up": n_up,
                "rank_down": n_down,
            }
        )

    by_label = [
        {
            "label": lab,
            "display": LABEL_DISPLAY.get(lab, lab),
            "n": by_label_c.get(lab, 0),
        }
        for lab in ("negative", "rank_too_high", "rank_too_low")
    ]

    works_dismissed = [
        {
            "label": (w[:22] + "…") if len(w) > 22 else w,
            "full": w,
            "n": n,
        }
        for w, n in work_neg.most_common(8)
    ]

    pressure_rows = [
        {
            "rank": rk,
            "too_high": vals["too_high"],
            "too_low": vals["too_low"],
            "n": vals["too_high"] + vals["too_low"],
        }
        for rk, vals in sorted(rank_pressure.items())
        if rk <= 20
    ]

    # Thin cumulative for chart (keep last ~40 points evenly)
    cum_out = cumulative
    if len(cum_out) > 40:
        step = max(1, len(cum_out) // 40)
        cum_out = cum_out[::step]
        if cumulative and cum_out[-1] is not cumulative[-1]:
            cum_out.append(cumulative[-1])

    return {
        "ok": True,
        "store": "jsonl",
        "path": str(FEEDBACK_PATH.relative_to(ROOT)),
        "mode": mode_f or "all",
        "ask_filter": ask or None,
        "n": len(rows),
        "asks": len(asks),
        "by_label": by_label,
        "dismissed_sim_bins": _sim_bins(neg_sims),
        "rank_sim_bins": _sim_bins(rank_sims),
        "works_dismissed": works_dismissed,
        "rank_pressure": pressure_rows,
        "cumulative": cum_out,
        "summary": {
            "negative": n_neg,
            "rank_too_high": n_down,
            "rank_too_low": n_up,
            "mean_dismissed_sim": (
                round(sum(neg_sims) / len(neg_sims), 3) if neg_sims else None
            ),
        },
        # Swap store backend later without changing the Figures client contract.
        "note": (
            "Persistent prefs from Not a match / ↑↓ / Keep as Sense gold. JSONL now; "
            "same payload from DB/cache for user or public exploration."
        ),
    }


def export_sense_pairs(
    *,
    out_path: Path | None = None,
    corpus: str | None = None,
) -> dict[str, Any]:
    """
    Materialize Ask↔line Sense gold from feedback JSONL → sense_pairs.jsonl.

    positive → pair_type positive; negative rows become hard-negative stubs (optional).
    Tags corpus primary|external when present on the feedback row.
    """
    rows = _load_rows()
    pairs: list[dict[str, Any]] = []
    for row in rows:
        lab = str(row.get("label") or "")
        ask = str(row.get("ask") or "").strip()
        line = str(row.get("text") or "").strip()
        if not ask or not line:
            continue
        corp = str(row.get("corpus") or "primary").strip() or "primary"
        if corpus and corp != corpus:
            continue
        if lab == "positive":
            pairs.append(
                {
                    "pair_type": "positive",
                    "channel": "sense",
                    "relation": str(row.get("relation") or "similar").lower(),
                    "axis": {
                        "similar": "s1_similar",
                        "opposite": "s2_contrary",
                        "orthogonal": "not_s1_orthogonal",
                    }.get(str(row.get("relation") or "similar").lower(), "s1_similar"),
                    "motif": ask,
                    "line_text": line,
                    "table": row.get("table"),
                    "id": row.get("id"),
                    "work": row.get("work") or row.get("work_title"),
                    "author": row.get("author"),
                    "corpus": corp,
                    "source": "sense_feedback",
                }
            )
        elif lab == "negative":
            pairs.append(
                {
                    "pair_type": "negative",
                    "channel": "sense",
                    "relation": str(row.get("relation") or "similar").lower(),
                    "motif": ask,
                    "line_text": line,
                    "table": row.get("table"),
                    "id": row.get("id"),
                    "work": row.get("work") or row.get("work_title"),
                    "author": row.get("author"),
                    "corpus": corp,
                    "source": "sense_feedback",
                }
            )

    dest = out_path or (OUT_DIR / "sense_pairs.jsonl")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    n_pos = sum(1 for p in pairs if p.get("pair_type") == "positive")
    n_pri = sum(1 for p in pairs if p.get("corpus") == "primary")
    return {
        "ok": True,
        "path": str(dest.relative_to(ROOT)),
        "n": len(pairs),
        "n_positive": n_pos,
        "n_negative": len(pairs) - n_pos,
        "n_primary": n_pri,
        "n_external": len(pairs) - n_pri,
        "note": (
            "Human Ask↔line pairs for Sense@k. Prefer corpus=primary (searchable dump). "
            "Never LLM-label these rows."
        ),
    }
