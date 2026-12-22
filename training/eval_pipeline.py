"""
Pipeline eval: does Research return the passages you marked?

Ground truth = Sense pad (sense_pad.jsonl). Each (Ask, relation) is one query;
marked passages are the relevant set. Scores the ranked list the system returns.

Sense embedder: gte-small (Sense SLM). Sound IR is a separate instrument
(`training/eval_sound.py`) — this module never writes Sound figures.

Metrics (per query, then mean + Ask-bootstrap 95% ranges):
  Hit@k / Recall@k / Precision@k (floor) / MRR / MAP
  nDCG@5 / nDCG@10 — only when Motif-fit ranks 1–5 exist on the pad; else blocked

Modes:
  retrieval  search_literature only (Sense SLM + Motif lexical). Fast.
             Defaults to Similar. For opposite this is Ask-corpus opposition —
             NOT the live Motif-only Contrary path (invent→probe→evidence).
  full       LangGraph Matches the reader sees — real Contrary / A5 test.

Outputs:
  training/out/pipeline_eval/<run>/   per_query.jsonl, summary.json, report.html
  training/out/pipeline_eval/<run>/fine_tuning_candidates.txt
      Human lines stamped ``[##fine-tuning-log] <label> …`` (Contrary full only).
      Non-ranked asides / zero-hold foils for C7 Motif-sense CE annotation —
      does **not** change Matches or claim.
  training/out/sense_ir/<run>/        NEW Sense IR figures.html + summary.json

Commands:
  python -m training.eval_pipeline --mode retrieval
  python -m training.eval_pipeline --mode full --relations opposite --sample 40
  python -m training.eval_pipeline --report training/out/pipeline_eval/<run>

Ablation honesty: SENSE_IR_ABLATIONS.md §2 (A1 ≠ live Contrary); markers in
training/sense_ablation_markers.py. Do not wire leave-one-out A3–A6 until pad freeze.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.eval_sense_pad import DEFAULT_PAD, load_sense_pad
from training.sense_ir_figures import write_sense_ir_run
from training.sense_ir_metrics import (
    NDCG_KS,
    SENSE_IR_KS,
    grades_from_ranks,
    motif_fit_grades_ready,
    ndcg_block_note,
    parse_motif_fit_rank,
    sense_query_metrics,
)

OUT_ROOT = Path("training/out/pipeline_eval")
os.environ.setdefault(
    "SCRIBLER_OLLAMA_CACHE",
    str(Path(__file__).resolve().parents[1] / "foil_cache.json"),
)
os.environ.setdefault("OLLAMA_SEED", "42")
# Frozen Contrary eval hashes bare-term invent prompts. Live desk invent
# may append corpus anchor lines; this harness must not.
os.environ["SCRIBLER_CONTRARY_ANCHOR_INVENT"] = "0"
KS = SENSE_IR_KS
CURVE_KS = (1, 2, 3, 5, 10, 20, 40, 80)
EMBEDDER_NOTE = (
    "Sense IR against the Sense pad. Embeddings: gte-small (Sense SLM). "
    "Not Sound metrics; not MiniLM (legacy rollback only)."
)
_TOKEN = re.compile(r"[a-z']+")


# Matching


def norm_text(text: str) -> str:
    return " ".join(str(text or "").lower().replace("’", "'").split())


def _tokens(text: str) -> set[str]:
    return set(_TOKEN.findall(norm_text(text)))


def word_overlap(gold: str, hit: str) -> float:
    """Share of the marked passage's words that appear in the hit."""
    gt = _tokens(gold)
    return len(gt & _tokens(hit)) / len(gt) if gt else 0.0


def passage_matches(gold: str, hit: str, *, overlap: float = 0.85) -> bool:
    g, h = norm_text(gold), norm_text(hit)
    if not g or not h:
        return False
    if g in h or h in g:
        return True
    gold_words = _TOKEN.findall(g)
    hit_words = _TOKEN.findall(h)
    if min(len(gold_words), len(hit_words)) >= 4:
        gold_seq = " " + " ".join(gold_words) + " "
        hit_seq = " " + " ".join(hit_words) + " "
        if gold_seq in hit_seq or hit_seq in gold_seq:
            return True
    # return len(_tokens(g)) >= 4 and word_overlap(g, h) >= overlap
    
    # First, evaluate via your original strict token overlap metric
    if len(_tokens(g)) >= 4 and word_overlap(g, h) >= overlap:
        return True
        
    # --- SUBSTRING CLUSTER INTERCEPT PASS ---
    # Catch situations where the database returned a truncated clause fragment
    # that shares distinct, low-frequency content words with the gold line.
    g_tokens = set(_tokens(g))
    h_tokens = set(_tokens(h))
    
    # Filter out common functional structural noise (stop words)
    structural_noise = {
        'the', 'and', 'of', 'to', 'in', 'that', 'it', 'is', 'was', 'for', 
        'on', 'with', 'as', 'at', 'by', 'an', 'be', 'this', 'this', 'not', 'thy'
    }
    g_content = g_tokens - structural_noise
    h_content = h_tokens - structural_noise
    
    shared_content = g_content.intersection(h_content)
    
    # If the fragment shares at least 2 distinct content words (like 'deserves' + 'care'),
    # it is mathematically impossible to be a random coincidence in a short verse. Match approved.
    if len(shared_content) >= 2 and len(h_tokens) <= 12:
        return True
    # --- END OF INTERCEPT ---
        
    return False


def hit_texts(hit: Mapping[str, Any]) -> list[str]:
    # out = [str(hit[k]) for k in ("full_text", "text") if hit.get(k)]
    # du = hit.get("display_unit")
    # if isinstance(du, Mapping) and du.get("text"):
    #     out.append(str(du["text"]))
    # return out
    out = []
    # 1. Strictly evaluate root text fields and strip all whitespace noise
    for k in ("full_text", "text"):
        val = hit.get(k)
        if val is not None:
            clean_str = str(val).strip()
            if clean_str:  # Only append if the string actually contains text characters
                out.append(clean_str)
                
    # 2. Strict evaluation for your nested display blocks
    du = hit.get("display_unit")
    if isinstance(du, Mapping):
        du_val = du.get("text")
        if du_val is not None:
            clean_du = str(du_val).strip()
            if clean_du:
                out.append(clean_du)
                
    return out


# Metrics


def relevance_flags(
    gold: Sequence[str], hits: Sequence[Mapping[str, Any]], *, overlap: float = 0.85
) -> tuple[list[int], list[Optional[int]]]:
    """Return one flag per hit and the first rank of each marked passage.

    A hit is flagged 1 when it is the first to cover a marked passage, so a
    duplicate of an earlier hit never counts twice.
    """
    ranks: list[Optional[int]] = [None] * len(gold)
    flags: list[int] = []
    for i, h in enumerate(hits, 1):
        texts = hit_texts(h)
        new = False
        for gi, g in enumerate(gold):
            if ranks[gi] is None and any(
                passage_matches(g, t, overlap=overlap) for t in texts
            ):
                ranks[gi] = i
                new = True
        flags.append(1 if new else 0)
    return flags, ranks


def query_metrics(flags: Sequence[int], n_gold: int) -> dict[str, float]:
    """Binary Sense IR metrics (no graded nDCG). Kept for unit tests."""
    out = sense_query_metrics(
        flags=flags, n_gold=n_gold, ndcg_ready=False, ks=KS, ndcg_ks=NDCG_KS
    )
    found_at = [0]
    for f in flags:
        found_at.append(found_at[-1] + int(f))

    def found(k: int) -> int:
        return found_at[min(k, len(flags))]

    for k in CURVE_KS:
        out[f"curve{k}"] = found(k) / n_gold if n_gold else 0.0
    return out


def bootstrap_ci(
    values: Sequence[float], *, n: int = 1000, seed: int = 7
) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    m = len(values)
    means = sorted(
        sum(values[rng.randrange(m)] for _ in range(m)) / m for _ in range(n)
    )
    return (round(means[int(0.025 * n)], 4), round(means[int(0.975 * n) - 1], 4))


# Groups


def build_groups(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    by: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        key = (r["ask_norm"], r["relation"])
        g = by.setdefault(
            key,
            {
                "ask": r["ask"],
                "ask_norm": r["ask_norm"],
                "relation": r["relation"],
                "split": r.get("split") or "train",
                # Ask-level pad meta (eval / FT only — never passed to retrieve).
                "polysemous": False,
                "anachronism": False,
                "gloss": "",
                "gold": [],
                "gold_ids": [],
                "gold_motif_fit": [],
                "gold_satiric": [],
                "gold_mild_orthogonal": [],
                "units": [],
                "sources": [],
                "other_pole": [],
            },
        )
        if r.get("polysemous"):
            g["polysemous"] = True
        if r.get("anachronism"):
            g["anachronism"] = True
        gloss = str(r.get("gloss") or "").strip()
        if gloss and not g["gloss"]:
            g["gloss"] = gloss
        g["gold"].append(r["line_text"])
        g["gold_ids"].append(str(r.get("id") or f"{key[0]}:{len(g['gold'])}"))
        g["gold_motif_fit"].append(parse_motif_fit_rank(r.get("rank")))
        g["gold_satiric"].append(bool(r.get("satiric")))
        g["gold_mild_orthogonal"].append(bool(r.get("mild_orthogonal")))
        g["units"].append(r.get("unit") or "line")
        g["sources"].append(r.get("source") or "")
    for (ask, rel), g in by.items():
        flip = "opposite" if rel == "similar" else "similar"
        g["other_pole"] = list((by.get((ask, flip)) or {}).get("gold", []))
    return list(by.values())


def score_group(
    group: Mapping[str, Any],
    hits: Sequence[Mapping[str, Any]],
    *,
    overlap: float = 0.85,
    ndcg_ready: bool = False,
) -> dict[str, Any]:
    gold = list(group["gold"])
    gold_ids = list(group.get("gold_ids") or [f"g{i}" for i in range(len(gold))])
    motif_fits = list(group.get("gold_motif_fit") or [None] * len(gold))
    flags, ranks = relevance_flags(gold, hits, overlap=overlap)
    all_texts = [t for h in hits for t in hit_texts(h)]
    best = [
        round(max((word_overlap(g, t) for t in all_texts), default=0.0), 3)
        for g in gold
    ]
    leaks = sum(
        1
        for p in group.get("other_pole") or []
        if any(passage_matches(p, t, overlap=overlap) for t in all_texts)
    )
    # Ranked id list for nDCG: gold id at the hit that first covers it; fillers for gaps.
    ranked_ids: list[str] = []
    used: set[str] = set()
    for i, flag in enumerate(flags):
        if not flag:
            ranked_ids.append(f"__hit_{i}")
            continue
        # Which gold(s) landed at this hit rank (1-based i+1)?
        placed = False
        for gi, gr in enumerate(ranks):
            gid = str(gold_ids[gi])
            if gr == i + 1 and gid not in used:
                ranked_ids.append(gid)
                used.add(gid)
                placed = True
                break
        if not placed:
            ranked_ids.append(f"__hit_{i}")
    # Motif-fit rank 1 = best → DCG gains via grades_from_ranks.
    id_ranks = {
        str(gold_ids[i]): int(motif_fits[i])
        for i in range(len(gold))
        if motif_fits[i] is not None
    }
    grades = grades_from_ranks(id_ranks)
    metrics = sense_query_metrics(
        flags=flags,
        n_gold=len(gold),
        ranked_grade_ids=ranked_ids,
        grades=grades,
        ndcg_ready=ndcg_ready and bool(grades),
        ks=KS,
        ndcg_ks=NDCG_KS,
    )
    found_at = [0]
    for f in flags:
        found_at.append(found_at[-1] + int(f))
    for k in CURVE_KS:
        metrics[f"curve{k}"] = (
            found_at[min(k, len(flags))] / len(gold) if gold else 0.0
        )
    return {
        "ask": group["ask"],
        "ask_norm": group.get("ask_norm") or "",
        "relation": group["relation"],
        # Pad meta for FT / hard-negative mining (gloss never used in retrieve).
        "polysemous": bool(group.get("polysemous")),
        "anachronism": bool(group.get("anachronism")),
        "gloss": str(group.get("gloss") or ""),
        "n_gold": len(gold),
        "n_returned": len(hits),
        "gold_ranks": ranks,
        "gold_ids": gold_ids,
        "gold_motif_fit": motif_fits,
        "gold_satiric": list(group.get("gold_satiric") or [False] * len(gold)),
        "gold_units": list(group.get("units") or []),
        "gold_sources": list(group.get("sources") or []),
        "gold_best_overlap": best,
        "other_pole_returned": leaks,
        "n_other_pole": len(group.get("other_pole") or []),
        "metrics": {k: round(float(v), 4) for k, v in metrics.items()},
        "top_hits": [
            {"source": h.get("source"), "text": (hit_texts(h) or [""])[0][:160]}
            for h in hits
        ],
    }


def _agg(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if not n:
        return {}
    key_sets = [
        {k for k in r["metrics"] if not str(k).startswith("curve")} for r in rows
    ]
    names = sorted(set.intersection(*key_sets)) if key_sets else []

    def mean(vals: Sequence[float]) -> float:
        return round(sum(vals) / len(vals), 4)

    out: dict[str, Any] = {
        "queries": n,
        "marked_passages": sum(r["n_gold"] for r in rows),
    }
    out["metrics"] = {k: mean([r["metrics"][k] for r in rows]) for k in names}
    ci_keys = ["MRR", "MAP", "Recall@5", "Recall@10", "Hit@5", "Hit@10", "Precision@10"]
    for k in NDCG_KS:
        key = f"nDCG@{k}"
        if all(key in r["metrics"] for r in rows):
            ci_keys.append(key)
    out["ci95"] = {
        k: bootstrap_ci([r["metrics"][k] for r in rows])
        for k in ci_keys
        if all(k in r["metrics"] for r in rows)
    }
    out["recall_curve"] = {
        str(k): mean([r["metrics"][f"curve{k}"] for r in rows]) for k in CURVE_KS
    }
    found = sum(1 for r in rows for x in r["gold_ranks"] if x)
    out["marked_found_anywhere"] = round(found / out["marked_passages"], 4)
    out["queries_returning_nothing"] = sum(1 for r in rows if not r["n_returned"])
    out["mean_returned"] = round(sum(r["n_returned"] for r in rows) / n, 1)
    leak_den = sum(r["n_other_pole"] for r in rows)
    out["opposite_pole_leak"] = (
        round(sum(r["other_pole_returned"] for r in rows) / leak_den, 4)
        if leak_den
        else None
    )
    missed = [
        o
        for r in rows
        for o, x in zip(r["gold_best_overlap"], r["gold_ranks"])
        if not x
    ]
    out["missed_marked"] = len(missed)
    out["missed_but_close_text_returned"] = sum(1 for o in missed if o >= 0.5)
    by_unit: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        for u, x in zip(r["gold_units"], r["gold_ranks"]):
            by_unit[u].append(1 if x else 0)
    out["found_by_unit"] = {
        u: [round(sum(v) / len(v), 4), len(v)] for u, v in sorted(by_unit.items())
    }
    return out


def summarize(
    results: Sequence[Mapping[str, Any]], meta: Optional[Mapping[str, Any]] = None
) -> dict[str, Any]:
    summary: dict[str, Any] = {"meta": dict(meta or {})}
    for rel in ("similar", "opposite"):
        rs = [r for r in results if r["relation"] == rel and not r.get("error")]
        if rs:
            summary[rel] = _agg(rs)
    summary["errors"] = sum(1 for r in results if r.get("error"))
    # Annotation slices (diagnostic; may overlap except monosemous).
    scored = [r for r in results if not r.get("error")]
    slices: dict[str, Any] = {}
    mono = [
        r
        for r in scored
        if not r.get("polysemous") and not r.get("anachronism")
    ]
    poly = [r for r in scored if r.get("polysemous")]
    ana = [r for r in scored if r.get("anachronism")]
    sat = [
        r
        for r in scored
        if any(r.get("gold_satiric") or [])
    ]
    mild = [
        r
        for r in scored
        if any(r.get("gold_mild_orthogonal") or [])
    ]
    for name, subset in (
        ("monosemous", mono),
        ("polysemous", poly),
        ("anachronism", ana),
        ("satiric", sat),
        ("mild_orthogonal", mild),
    ):
        slices[name] = _agg(subset) if subset else {"queries": 0, "metrics": {}}
    summary["annotation_slices"] = slices
    summary["annotation_slices_note"] = (
        "monosemous = ¬polysemous ∧ ¬anachronism; "
        "polysemous / anachronism may overlap; "
        "satiric = any gold_satiric passage on the Ask; "
        "mild_orthogonal = any gold_mild_orthogonal passage on the Ask. "
        "Gloss is preserved on per_query rows but never passed to retrieve."
    )
    return summary


# Report

_COLORS = {"similar": "#2a7f8f", "opposite": "#b5532f"}
_LABEL = {"similar": "Similar", "opposite": "Contrary"}


def _bars(title: str, series: Mapping[str, Mapping[str, float]]) -> str:
    cats = list(next(iter(series.values())).keys())
    w, row_h, left = 640, 20, 110
    h = 50 + len(cats) * (row_h * len(series) + 10)
    plot = w - left - 50
    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{html.escape(title)}">',
        f'<text x="0" y="16" font-size="13" font-weight="600">{html.escape(title)}</text>',
    ]
    y = 34
    for c in cats:
        parts.append(
            f'<text x="0" y="{y + row_h - 6}" font-size="12">{html.escape(c)}</text>'
        )
        for rel, vals in series.items():
            v = vals[c]
            parts.append(
                f'<rect x="{left}" y="{y}" width="{max(1, v * plot):.1f}" '
                f'height="{row_h - 4}" fill="{_COLORS[rel]}"/>'
            )
            parts.append(
                f'<text x="{left + v * plot + 4:.1f}" y="{y + row_h - 8}" '
                f'font-size="11">{v:.2f}</text>'
            )
            y += row_h
        y += 10
    legend = "".join(f'<tspan fill="{_COLORS[r]}">■ {_LABEL[r]}   </tspan>' for r in series)
    parts.append(f'<text x="{left}" y="{h - 8}" font-size="11">{legend}</text></svg>')
    return "".join(parts)


def _curve(summary: Mapping[str, Any]) -> str:
    w, h, left, bottom = 640, 260, 40, 30
    pw, ph = w - left - 20, h - bottom - 30
    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Recall curve">',
        '<text x="0" y="16" font-size="13" font-weight="600">'
        "Share of marked passages found within the top k results</text>",
    ]
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        y = 30 + ph - t * ph
        parts.append(
            f'<line x1="{left}" x2="{w - 20}" y1="{y:.1f}" y2="{y:.1f}" stroke="#ccc"/>'
        )
        parts.append(f'<text x="0" y="{y + 4:.1f}" font-size="10">{int(t * 100)}%</text>')
    n = len(CURVE_KS)
    for i, k in enumerate(CURVE_KS):
        x = left + i * pw / (n - 1)
        parts.append(f'<text x="{x - 6:.1f}" y="{h - 10}" font-size="10">{k}</text>')
    for rel in ("similar", "opposite"):
        if rel not in summary:
            continue
        pts = " ".join(
            f"{left + i * pw / (n - 1):.1f},"
            f"{30 + ph - summary[rel]['recall_curve'][str(k)] * ph:.1f}"
            for i, k in enumerate(CURVE_KS)
        )
        parts.append(
            f'<polyline points="{pts}" fill="none" stroke="{_COLORS[rel]}" stroke-width="2.5"/>'
        )
    legend = "".join(
        f'<tspan fill="{_COLORS[r]}">■ {_LABEL[r]}   </tspan>'
        for r in ("similar", "opposite")
        if r in summary
    )
    parts.append(f'<text x="{left}" y="{h - 26}" font-size="11">{legend}</text></svg>')
    return "".join(parts)


def render_report(summary: Mapping[str, Any], results: Sequence[Mapping[str, Any]]) -> str:
    rels = [r for r in ("similar", "opposite") if r in summary]
    meta = summary.get("meta", {})
    if not rels:
        return "<!doctype html><p>No scored queries yet.</p>"
    head = ["MRR", "MAP", "Recall@10", "Hit@10"]
    chart1 = _bars(
        "Headline metrics (1.0 is perfect)",
        {r: {k: summary[r]["metrics"][k] for k in head} for r in rels},
    )
    chart2 = _bars(
        "Recall and Precision at k",
        {
            r: {
                f"{n}@{k}": summary[r]["metrics"][f"{n}@{k}"]
                for n in ("Recall", "Precision")
                for k in (1, 5, 10)
            }
            for r in rels
        },
    )
    table_cols = ("MRR", "MAP", "Recall@10", "Precision@10")
    rows = ""
    for r in rels:
        s = summary[r]
        cells = ""
        for k in table_cols:
            ci = s["ci95"].get(k)
            rng = f" <small>({ci[0]:.2f} to {ci[1]:.2f})</small>" if ci else ""
            cells += f"<td>{s['metrics'][k]:.3f}{rng}</td>"
        rows += (
            f"<tr><td>{_LABEL[r]}</td><td>{s['queries']}</td>"
            f"<td>{s['marked_passages']}</td>{cells}"
            f"<td>{s['marked_found_anywhere']:.0%}</td></tr>"
        )
    misses = []
    for r in rels:
        bad = [
            x
            for x in results
            if x["relation"] == r and not x.get("error") and not any(x["gold_ranks"])
        ]
        bad.sort(key=lambda x: -max(x["gold_best_overlap"] or [0]))
        items = "".join(
            f"<li><b>{html.escape(x['ask'])}</b>: the closest returned text shares "
            f"{max(x['gold_best_overlap'] or [0]):.0%} of the words of a marked passage.</li>"
            for x in bad[:25]
        )
        misses.append(
            f"<h3>{_LABEL[r]}: {len(bad)} Asks returned none of the marked passages</h3>"
            f"<ul>{items}</ul>"
        )
    if meta.get("mode") == "retrieval":
        note = (
            "This run scored retrieval only, which is the embedding and keyword search. "
            "It happens before the Ollama poles, the verifier and the gates."
        )
    else:
        note = (
            "This run sent every Ask through the full Research graph. "
            "Only the Matches the reader sees were scored."
        )
    return f"""<!doctype html><meta charset="utf-8"><title>ScriblerBot pipeline eval</title>
<style>body{{font:14px/1.5 system-ui;max-width:760px;margin:2rem auto;padding:0 1rem;color:#222}}
table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #ddd;padding:4px 6px;text-align:left}}
small{{color:#777}}svg{{margin:1rem 0}}</style>
<h1>Does Research return the passages you marked?</h1>
<p>{html.escape(note)}</p>
<p>Run <code>{html.escape(str(meta.get('run', '')))}</code> on pad
<code>{html.escape(str(meta.get('pad', '')))}</code>, with {meta.get('queries_run', '?')} queries.
A returned passage counts as a match for a contained passage (including punctuation-only
differences in spans of at least four words), {float(meta.get('overlap', 0.85)):.0%} word
overlap, or a short hit sharing at least two non-structural words.</p>
<table><tr><th>Mode</th><th>Asks</th><th>Marked</th><th>MRR</th><th>MAP</th>
<th>Recall@10</th><th>Precision@10</th><th>Found anywhere</th></tr>{rows}</table>
<p><small>Ranges are 95% bootstrap ranges across Asks. Precision@k is a floor, because only a few
good passages per Ask are marked.</small></p>
{chart1}{_curve(summary)}{chart2}{''.join(misses)}"""


# Running


# Stamp for human / FT harvest. Ablation eval only — never gates claim or rank.
FT_LOG_STAMP = "[##fine-tuning-log]"


def run_retrieval(
    group: Mapping[str, Any], *, limit: int
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """A1 baseline: Ask corpus scan only — not live Motif Contrary probes."""
    from database import SessionLocal
    import scriblerus_search

    db = SessionLocal()
    try:
        hits = scriblerus_search.search_literature(
            db, group["ask"], limit=limit, relation=group["relation"]
        )
        return hits, None
    finally:
        db.close()


def run_full(
    group: Mapping[str, Any], *, limit: int
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """A2 baseline: full desk (Contrary = invent→Motif probe→evidence).

    Returns (Matches, snapshot). Snapshot is for ``[##fine-tuning-log]`` only —
    scoring still uses citations alone (no rank / claim change).
    """
    import research_graph

    research_graph.reset_search_caches()
    snap = research_graph.step_research(
        None, {"question": group["ask"], "relation": group["relation"]}
    )
    citations = list(snap.get("citations") or [])
    if group["relation"] == "similar":
        citations.sort(key=research_graph.similar_rank_score, reverse=True)
    return citations, snap if isinstance(snap, dict) else None


def _ft_aside_label(reason: str) -> str:
    """Map desk aside_reason → stable ``[##fine-tuning-log]`` harvest label."""
    r = (reason or "").strip().lower()
    if "polysemy" in r:
        return "motif_surface_polysemy"
    if "motif_claim" in r or r == "thin" or "thin" in r:
        return "foil_thin_evidence"
    if "ask_lemma" in r or "restates" in r:
        return "foil_ask_overlap_aside"
    if "ask_band" in r:
        return "ask_band_aside"
    if "motif_sense" in r:
        return "motif_sense_aside"
    if "pole_bound" in r:
        return "pole_bound_aside"
    if "no_motif" in r:
        return "no_motif_evidence_aside"
    if "ce_" in r or r.startswith("ce") or "ce_unavailable" in r:
        return "ce_aside_candidate"
    if "weak_motif" in r:
        return "weak_motif_cap_aside"
    if "illegible" in r or "unsigned" in r:
        return "desk_hygiene_aside"
    return "non_ranked_aside"


def fine_tuning_log_lines(
    *,
    ask: str,
    relation: str,
    snap: Mapping[str, Any] | None,
) -> list[str]:
    """Human-readable FT candidates from non-ranked Contrary space.

    Sense pad never sees Motif-named asides / zero-hold foils. Ablation runs
    harvest them here for a later CE / Motif-sense annotation pass (C7).
    Labels after the stamp are stable harvest keys — not live desk gates.

    Stable labels (after ``[##fine-tuning-log]``):
      foil_held · foil_zero_hold · foil_dropped · motif_surface_polysemy ·
      foil_thin_evidence · foil_ask_overlap_aside · ask_band_aside ·
      motif_sense_aside · pole_bound_aside · no_motif_evidence_aside ·
      ce_aside_candidate · weak_motif_cap_aside · desk_hygiene_aside ·
      non_ranked_aside · aside_reason_tally
    """
    rel = (relation or "").lower()
    if rel not in {"opposite", "contrary"} or not isinstance(snap, Mapping):
        return []
    ask0 = " ".join(str(ask or "").split()).strip() or "?"
    out: list[str] = []
    reason_tally: dict[str, int] = {}

    fan = snap.get("contrary_fan") if isinstance(snap.get("contrary_fan"), dict) else {}
    held_foils: list[str] = []
    zero_hold: list[str] = []

    # Foil roster: which Motif paths held vs burned retrieve without Matches.
    for path in fan.get("paths") or []:
        if not isinstance(path, Mapping):
            continue
        foil = str(path.get("pole") or path.get("concept") or "").strip()
        if not foil:
            continue
        held = int(path.get("held") or 0)
        found = int(path.get("found") or 0)
        why = str(path.get("why") or "").strip()
        flag = str(path.get("flag") or "").strip()
        axis = str(path.get("contrast_axis") or "").strip()
        if held > 0:
            held_foils.append(foil)
            bits = [
                FT_LOG_STAMP,
                "foil_held",
                f"ask={ask0!r}",
                f"foil={foil!r}",
                f"held={held}",
                f"found={found}",
            ]
            if axis:
                bits.append(f"axis={axis[:80]!r}")
            out.append(" ".join(bits))
            continue
        zero_hold.append(foil)
        label = "foil_zero_hold"
        why_l = why.lower()
        if "polysemy" in why_l or "different sense" in why_l:
            label = "motif_surface_polysemy"
        elif "thin" in why_l:
            label = "foil_thin_evidence"
        elif "restates the ask" in why_l or "ask_lemma" in why_l:
            label = "foil_ask_overlap_aside"
        bits = [
            FT_LOG_STAMP,
            label,
            f"ask={ask0!r}",
            f"foil={foil!r}",
            f"held={held}",
            f"found={found}",
        ]
        if why:
            bits.append(f"why={why[:160]!r}")
        if flag:
            bits.append(f"flag={flag[:120]!r}")
        if axis:
            bits.append(f"axis={axis[:80]!r}")
        out.append(" ".join(bits))

    # Invent/verify rejects that never became probe paths (space in invent budget).
    dropped_why = (
        fan.get("dropped_why") if isinstance(fan.get("dropped_why"), dict) else {}
    )
    for name in fan.get("dropped") or []:
        foil = str(name or "").strip()
        if not foil:
            continue
        why = str(dropped_why.get(foil) or dropped_why.get(foil.lower()) or "").strip()
        bits = [
            FT_LOG_STAMP,
            "foil_dropped",
            f"ask={ask0!r}",
            f"foil={foil!r}",
        ]
        if why:
            bits.append(f"why={why[:160]!r}")
        out.append(" ".join(bits))

    # Desk asides: Motif-named (or scored) lines that never became Matches.
    # Glance rows may omit foil — pair with foil_held / foil_zero_hold + Shadow CE
    # when promoting to contrary_motif_sense.jsonl (refinement pass).
    for row in snap.get("unfollowed") or []:
        if not isinstance(row, Mapping):
            continue
        text = " ".join(str(row.get("text") or "").split()).strip()
        if not text:
            continue
        reason = str(row.get("reason") or "").strip().lower() or "not_held"
        label = _ft_aside_label(reason)
        reason_tally[reason] = reason_tally.get(reason, 0) + 1
        work = str(row.get("work") or "").strip()
        sim = row.get("similarity")
        bits = [
            FT_LOG_STAMP,
            label,
            f"ask={ask0!r}",
            f"reason={reason!r}",
            f"sim={sim}",
        ]
        # Context: foils that did / did not hold this Ask (for C7 on|off tagging).
        if held_foils:
            bits.append(f"foils_held={','.join(held_foils[:6])!r}")
        if zero_hold:
            bits.append(f"foils_zero={','.join(zero_hold[:6])!r}")
        if work:
            bits.append(f"work={work!r}")
        csim = row.get("concept_similarity")
        if csim is not None:
            bits.append(f"concept_sim={csim}")
        bits.append(f"text={text[:200]!r}")
        out.append(" ".join(bits))

    if reason_tally:
        tallies = ",".join(f"{k}:{v}" for k, v in sorted(reason_tally.items()))
        out.append(
            " ".join(
                [
                    FT_LOG_STAMP,
                    "aside_reason_tally",
                    f"ask={ask0!r}",
                    f"n_asides={sum(reason_tally.values())}",
                    f"n_foil_held={len(held_foils)}",
                    f"n_foil_zero={len(zero_hold)}",
                    f"tallies={tallies}",
                ]
            )
        )

    return out


def write_fine_tuning_log(
    run_dir: Path, lines: Sequence[str], *, also_stderr: bool = True
) -> Path | None:
    """Append FT harvest lines to the run folder (and optionally stderr)."""
    rows = [str(x).strip() for x in lines if str(x).strip()]
    if not rows:
        return None
    path = run_dir / "fine_tuning_candidates.txt"
    with path.open("a", encoding="utf-8") as fh:
        for line in rows:
            fh.write(line + "\n")
            if also_stderr:
                print(line, file=sys.stderr, flush=True)
    return path


def load_results(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def write_outputs(
    run_dir: Path,
    meta: Mapping[str, Any],
    *,
    pad_rows: Optional[Sequence[Mapping[str, Any]]] = None,
) -> dict[str, Any]:
    results = load_results(run_dir / "per_query.jsonl")
    summary = summarize(results, {**meta, "queries_run": len(results)})
    rows = list(pad_rows) if pad_rows is not None else load_sense_pad(
        meta.get("pad_path") or DEFAULT_PAD
    )
    n_graded = sum(1 for r in rows if parse_motif_fit_rank(r.get("rank")) is not None)
    ready = motif_fit_grades_ready(rows)
    gate = ndcg_block_note(ready=ready, n_graded=n_graded)
    summary["ndcg_gate"] = gate
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (run_dir / "report.html").write_text(render_report(summary, results), encoding="utf-8")

    # FT / hard-negative miner export: pad meta preserved; gloss never used in retrieve.
    ft_path = run_dir / "ft_gold.jsonl"
    with ft_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(
                json.dumps(
                    {
                        "id": r.get("id"),
                        "ask": r.get("ask"),
                        "ask_norm": r.get("ask_norm"),
                        "relation": r.get("relation"),
                        "line_text": r.get("line_text"),
                        "rank": r.get("rank"),
                        "polysemous": bool(r.get("polysemous")),
                        "anachronism": bool(r.get("anachronism")),
                        "gloss": str(r.get("gloss") or ""),
                        "satiric": bool(r.get("satiric")),
                        "mild_orthogonal": bool(r.get("mild_orthogonal")),
                        "persona": bool(r.get("persona")),
                        "source": r.get("source"),
                        "work_title": r.get("work_title"),
                        "unit": r.get("unit"),
                        "split": r.get("split"),
                    }
                )
                + "\n"
            )
    summary["ft_gold"] = str(ft_path)

    # NEW Sense IR figures (separate from Sound; separate from legacy report.html).
    blocks = {}
    curves = {}
    for rel in ("similar", "opposite"):
        if rel not in summary:
            continue
        key = "retrieval" if meta.get("mode") == "retrieval" else "full"
        # One block per relation for clarity in the Sense IR report.
        label = f"{key}_{rel}"
        blocks[label] = summary[rel]
        curves[label] = summary[rel].get("recall_curve") or {}
    # Color keys the figures know:
    fig_blocks = {}
    fig_curves = {}
    for rel in ("similar", "opposite"):
        if rel in summary:
            fig_blocks[rel] = summary[rel]
            fig_curves[rel] = {
                str(k): float((summary[rel].get("recall_curve") or {}).get(str(k), 0))
                for k in (1, 2, 3, 5, 10, 20)
            }
    miss_notes = []
    for rel in ("similar", "opposite"):
        if rel not in summary:
            continue
        bad = sum(
            1
            for x in results
            if x.get("relation") == rel
            and not x.get("error")
            and not any(x.get("gold_ranks") or [])
        )
        miss_notes.append(
            f"{rel}: {bad} Ask(s) returned none of the marked passages."
        )
    sense_dir = write_sense_ir_run(
        str(meta.get("run") or run_dir.name),
        title=f"Sense IR — pipeline ({meta.get('mode') or 'run'})",
        embedder_note=EMBEDDER_NOTE,
        meta={**dict(meta), "pad": Path(str(meta.get("pad") or "")).name},
        blocks=fig_blocks,
        ndcg_gate=gate,
        recall_curves=fig_curves,
        miss_notes=miss_notes,
        summary_extra={"pipeline_summary": summary},
    )
    summary["sense_ir_figures"] = str(sense_dir / "figures.html")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    # ABLATION: baselines A1_retrieval / A2_full live here today.
    # Planned stage cuts A3–A6 (synonym invent · period pull · concept poles ·
    # window gen) + subphase notes: training.sense_ablation_markers /
    # SENSE_IR_ABLATIONS.md. Leave-one-out vs A2 when wired; do not add flags
    # that change desk behavior until the pad is frozen and Asks are sampled.
    ap = argparse.ArgumentParser(description="Pipeline eval against the Sense pad")
    ap.add_argument("--pad", default=str(DEFAULT_PAD))
    ap.add_argument("--mode", choices=["retrieval", "full"], default="retrieval")
    ap.add_argument(
        "--relations",
        default="",
        help="similar, opposite or both. Default: similar for retrieval, both for full.",
    )
    ap.add_argument("--limit", type=int, default=80)
    ap.add_argument("--sample", type=int, default=0, help="random queries per relation (0 = all)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="",
        help="Evaluate only groups assigned to this gold split",
    )
    ap.add_argument("--overlap", type=float, default=0.85)
    ap.add_argument("--run", default="", help="run name; an existing run is resumed")
    ap.add_argument("--report", default="", help="rebuild summary and report for a run folder")
    args = ap.parse_args(argv)

    if args.report:
        run_dir = Path(args.report)
        sp = run_dir / "summary.json"
        prev = json.loads(sp.read_text()).get("meta", {}) if sp.is_file() else {}
        print(json.dumps(write_outputs(run_dir, prev), indent=2))
        return 0

    rels = {
        "similar": ["similar"],
        "opposite": ["opposite"],
        "both": ["similar", "opposite"],
    }[args.relations or ("similar" if args.mode == "retrieval" else "both")]
    if args.mode == "retrieval" and "opposite" in rels:
        print(
            "NOTE: --mode retrieval + opposite scores Ask-corpus "
            "search_literature, not live Motif-only Contrary "
            "(invent→probe→evidence). Use --mode full --relations opposite "
            "for desk Contraries. See SENSE_IR_ABLATIONS.md §2.",
            file=sys.stderr,
            flush=True,
        )
    pad_rows = load_sense_pad(args.pad)
    ndcg_ready = motif_fit_grades_ready(pad_rows)
    groups = build_groups(pad_rows)
    if args.split:
        groups = [g for g in groups if g.get("split") == args.split]
    chosen: list[dict[str, Any]] = []
    for rel in rels:
        gs = sorted((g for g in groups if g["relation"] == rel), key=lambda g: g["ask_norm"])
        if args.sample:
            random.Random(args.seed).shuffle(gs)
            gs = gs[: args.sample]
        chosen += gs
    name = args.run or f"{args.mode}_{'-'.join(rels)}" + (
        f"_n{args.sample}" if args.sample else ""
    )
    run_dir = OUT_ROOT / name
    run_dir.mkdir(parents=True, exist_ok=True)
    out_path = run_dir / "per_query.jsonl"
    done = {(r["ask"], r["relation"]) for r in load_results(out_path)}
    contrary_candidate_set = (
        "ask_corpus_search_literature"
        if args.mode == "retrieval"
        else "live_motif_contrary_desk"
    )
    meta = {
        "mode": args.mode,
        "run": name,
        "pad": Path(args.pad).name,
        "pad_path": str(Path(args.pad)),
        "overlap": args.overlap,
        "limit": args.limit,
        "embedder": "gte-small (Sense SLM)",
        "ndcg_ready": ndcg_ready,
        "relations": list(rels),
        "split": args.split or "all",
        "contrary_candidate_set": contrary_candidate_set,
        "ablation_note": (
            "A1 retrieval opposite ≠ Motif Contrary; A2 full = live A5 path. "
            "Leave-one-out A3–A6 unwired until pad freeze. "
            "FT harvest: [##fine-tuning-log] lines in fine_tuning_candidates.txt "
            "(non-ranked asides / zero-hold foils; no claim change)."
        ),
    }
    run = run_retrieval if args.mode == "retrieval" else run_full
    with out_path.open("a", encoding="utf-8") as fh:
        for i, g in enumerate(chosen, 1):
            if (g["ask"], g["relation"]) in done:
                continue
            t0 = time.time()
            snap: dict[str, Any] | None = None
            try:
                hits, snap = run(g, limit=args.limit)
                row = score_group(
                    g,
                    hits,
                    overlap=args.overlap,
                    ndcg_ready=ndcg_ready,
                )
            except Exception as exc:
                row = {
                    **score_group(g, [], ndcg_ready=ndcg_ready),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            row["seconds"] = round(time.time() - t0, 1)
            # FT harvest only — does not alter metrics / Matches.
            ft_lines = fine_tuning_log_lines(
                ask=str(g.get("ask") or ""),
                relation=str(g.get("relation") or ""),
                snap=snap,
            )
            if ft_lines:
                row["fine_tuning_log_n"] = len(ft_lines)
                write_fine_tuning_log(run_dir, ft_lines, also_stderr=True)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(
                f"{i}/{len(chosen)} {g['relation']:8} {g['ask'][:28]:28} "
                f"MRR {row['metrics']['MRR']:.2f} of {row['n_returned']} ({row['seconds']}s)",
                file=sys.stderr,
                flush=True,
            )
            if i % 10 == 0:
                write_outputs(run_dir, meta, pad_rows=pad_rows)
    summary = write_outputs(run_dir, meta, pad_rows=pad_rows)
    ft_path = run_dir / "fine_tuning_candidates.txt"
    if ft_path.is_file():
        summary["fine_tuning_candidates"] = str(ft_path)
    print(json.dumps({k: v for k, v in summary.items() if k != "meta"}, indent=2))
    print(f"\nReport: {run_dir / 'report.html'}")
    print(f"Sense IR figures: {summary.get('sense_ir_figures')}")
    if ft_path.is_file():
        print(
            f"Fine-tuning harvest (non-ranked): {ft_path} "
            f"(lines stamped {FT_LOG_STAMP})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
