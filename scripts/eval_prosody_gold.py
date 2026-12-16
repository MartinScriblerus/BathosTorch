#!/usr/bin/env python3
"""Read confirmed prosody gold and report NDCG, MRR, and bad-markup rate.

Does not write the gold file and does not change the scorer. Ablation
passes are optional and only use phonetic_similarity's existing
sound_weights and defer_inline arguments.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
for entry in (str(ROOT), str(BACKEND)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from training.prosody_review_store import (  # noqa: E402
    SPLIT_WORKS,
    grade_of,
    is_non_verse_structural_line,
    load_corpus,
    load_gold,
    load_queue,
    mean,
    mrr,
    ndcg_at_k,
    record_is_non_verse_structural,
)

KS = (3, 5, 10)
FEATURES = ("rhyme", "internal_rhyme", "partial_phone", "meter")


def _groups(rows: Sequence[dict]) -> dict[str, dict[str, list[dict]]]:
    grouped: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[str(row.get("split") or "")][str(row.get("seed_id") or "")].append(row)
    return grouped


def _metrics(rows: Sequence[dict], *, score_of) -> dict[str, float | int]:
    grouped = _groups(rows)
    report: dict[str, float | int] = {}
    for split in list(SPLIT_WORKS) + ["all"]:
        if split == "all":
            seeds = {sid: marks for block in grouped.values() for sid, marks in block.items()}
        else:
            seeds = grouped.get(split) or {}
        ndcgs = {k: [] for k in KS}
        rrs = []
        judgments = 0
        bad = 0
        for marks in seeds.values():
            ordered = sorted(marks, key=lambda row: -float(score_of(row)))
            grades = [grade_of(str(row.get("human_tier") or "")) for row in ordered]
            for k in KS:
                ndcgs[k].append(ndcg_at_k(grades, k))
            rrs.append(mrr(grades))
            judgments += len(marks)
            bad += sum(1 for row in marks if row.get("bad_markup"))
        block = {
            "seeds": len(seeds),
            "judgments": judgments,
            "MRR": round(mean(rrs), 4),
            "bad_markup_rate": round((bad / judgments) if judgments else 0.0, 4),
        }
        for k in KS:
            block[f"NDCG@{k}"] = round(mean(ndcgs[k]), 4)
        report[split] = block
    return report


def _print_block(title: str, report: dict) -> None:
    print(title)
    for split, block in report.items():
        ndcg = "  ".join(f"NDCG@{k} {block[f'NDCG@{k}']:.4f}" for k in KS)
        print(
            f"  {split}: seeds {block['seeds']}  judgments {block['judgments']}  "
            f"MRR {block['MRR']:.4f}  {ndcg}  bad markup {block['bad_markup_rate']:.4f}"
        )


def _ablated_scores(drop: str) -> dict[tuple[str, str], float]:
    import prosody_analyzer

    queue = load_queue()
    texts = {}
    analyses = {}
    for seed in queue.get("seeds") or []:
        sid = seed["seed_id"]
        texts[sid] = seed.get("text") or ""
        analyses[sid] = prosody_analyzer.analyze_prosody(texts[sid])
        for cand in seed.get("candidates") or []:
            texts[cand["candidate_id"]] = cand.get("text") or ""
    weights = None
    defer = False
    if drop == "defer_inline":
        defer = True
    elif drop in FEATURES:
        weights = {name: (0.0 if name == drop else 1.0) for name in FEATURES}
    else:
        raise SystemExit(f"unknown ablation {drop}; choices: {', '.join(FEATURES)}, defer_inline")
    scores = {}
    for seed in queue.get("seeds") or []:
        sid = seed["seed_id"]
        for cand in seed.get("candidates") or []:
            cid = cand["candidate_id"]
            scores[(sid, cid)] = float(
                prosody_analyzer.phonetic_similarity(
                    analyses[sid],
                    texts[cid],
                    poetic=True,
                    sound_weights=weights,
                    defer_inline=defer,
                )
            )
    return scores


def _structural_non_verse_ids(
    queue: Mapping[str, Any] | None = None,
) -> set[str]:
    """Line ids that are speaker/cast/argument headers (queue + corpus)."""
    found: set[str] = set()
    for seed in (queue or {}).get("seeds") or []:
        sid = str(seed.get("seed_id") or "")
        if sid and record_is_non_verse_structural(seed):
            found.add(sid)
        for cand in seed.get("candidates") or []:
            cid = str(cand.get("candidate_id") or "")
            if cid and record_is_non_verse_structural(cand):
                found.add(cid)
    try:
        records = load_corpus()
    except FileNotFoundError:
        records = []
    for rec in records:
        if rec.get("record_type") != "line":
            continue
        rid = str(rec.get("id") or "")
        if not rid or rid in found:
            continue
        if is_non_verse_structural_line(
            str(rec.get("text") or ""),
            feet=rec.get("feet"),
            meter=rec.get("meter"),
        ):
            found.add(rid)
    return found


def _verse_gold_rows(rows: Sequence[dict], queue: Mapping[str, Any] | None = None) -> list[dict]:
    """Drop judgments whose seed or candidate is a structural non-verse line.

    Does not rewrite ``prosody_confirmed_gold.jsonl`` — headings already graded
    stay on disk; metrics use verse-only pairs.
    """
    banned = _structural_non_verse_ids(queue)
    kept = []
    skipped = 0
    for row in rows:
        sid = str(row.get("seed_id") or "")
        cid = str(row.get("candidate_id") or "")
        if sid in banned or cid in banned:
            skipped += 1
            continue
        kept.append(row)
    if skipped:
        print(f"skipped {skipped} judgments on non-verse structural lines (gold file unchanged)")
    return kept


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate confirmed prosody gold.")
    parser.add_argument(
        "--ablate",
        action="append",
        default=[],
        help="Feature to zero via phonetic_similarity(sound_weights=...), or defer_inline. Repeatable. 'all' runs every feature.",
    )
    args = parser.parse_args(argv)
    rows = load_gold()
    try:
        queue = load_queue()
    except FileNotFoundError:
        queue = {"seeds": []}
    rows = _verse_gold_rows(rows, queue)
    if not rows:
        print("no confirmed judgments in data/prosody_confirmed_gold.jsonl")
        _print_block("stored scores", _metrics([], score_of=lambda row: 0))
        return
    _print_block("stored scores", _metrics(rows, score_of=lambda row: row.get("system_score") or 0))

    drops = []
    for name in args.ablate:
        if name == "all":
            drops.extend([*FEATURES, "defer_inline"])
        else:
            drops.append(name)
    for drop in drops:
        scores = _ablated_scores(drop)
        _print_block(
            f"ablate {drop}",
            _metrics(rows, score_of=lambda row, scores=scores: scores.get((row["seed_id"], row["candidate_id"]), 0.0)),
        )


if __name__ == "__main__":
    main()
