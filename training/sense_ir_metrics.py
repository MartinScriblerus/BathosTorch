"""Sense IR metrics shared by pad hermetic eval and pipeline eval.

Sound eval (`training/eval_sound.py`) stays separate — do not import or mutate
Sound nDCG / Sound figures from here.

Motif-fit ``rank`` on the Sense pad follows IR practice: **1 = best** among
that Ask’s Similar (or Contrary) marks. Scale is **1…N** where N is how many
marks exist for that Ask+pole — not a hardcoded 1–5. Unranked marks stay null
(reward not inventing weak extras).

Graded nDCG@k is **blocked** until at least one rank exists; binary Hit /
Recall / Precision / MRR / MAP always run. For DCG, rank is converted to a
relevance *gain* (best rank → highest gain).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence

SENSE_IR_KS = (1, 3, 5, 10, 20)
NDCG_KS = (5, 10)
# Pad UI allows 1…99; eval accepts the same (1 = best).
MAX_MOTIF_FIT_RANK = 99


def parse_motif_fit_rank(raw: Any) -> Optional[int]:
    """Return Motif-fit rank 1…N (1 = best), or None when absent / invalid."""
    if raw is None or raw == "":
        return None
    try:
        n = int(raw)
    except (TypeError, ValueError):
        return None
    return n if 1 <= n <= MAX_MOTIF_FIT_RANK else None


def motif_fit_grades_ready(rows: Sequence[Mapping[str, Any]]) -> bool:
    """True when the pad has at least one Motif-fit rank for graded nDCG."""
    return any(parse_motif_fit_rank(r.get("rank")) is not None for r in rows)


def rank_to_relevance_gain(
    rank: int,
    *,
    max_rank_in_query: Optional[int] = None,
) -> float:
    """Convert IR rank (1 = best) to a non-increasing DCG gain.

    If the query’s worst assigned rank is known, gain = max_rank - rank + 1
    (rank 1 → highest). Otherwise use a reciprocal-style gain so lone rank-1
    marks still contribute without inventing a fake 1…5 scale.
    """
    r = int(rank)
    if r < 1:
        return 0.0
    if max_rank_in_query is not None and max_rank_in_query >= r:
        return float(max_rank_in_query - r + 1)
    return 1.0 / float(r)


def grades_from_ranks(
    id_to_rank: Mapping[str, int],
) -> dict[str, float]:
    """Map passage id → DCG gain from Motif-fit ranks (1 = best)."""
    ranks = {str(i): int(r) for i, r in id_to_rank.items() if int(r) >= 1}
    if not ranks:
        return {}
    ceiling = max(ranks.values())
    return {
        i: rank_to_relevance_gain(r, max_rank_in_query=ceiling)
        for i, r in ranks.items()
    }


def ndcg_block_note(*, ready: bool, n_graded: int = 0) -> dict[str, Any]:
    if ready:
        return {
            "ndcg_status": "ok",
            "n_graded_marks": n_graded,
            "note": (
                "Graded nDCG uses Sense-pad Motif-fit ranks (1 = best, "
                "scale 1…N per Ask+pole)."
            ),
        }
    return {
        "ndcg_status": "blocked_no_motif_fit_ranks",
        "n_graded_marks": 0,
        "note": (
            "nDCG@5 / nDCG@10 blocked until Sense-pad marks carry Motif-fit "
            "ranks (1 = best among that Ask’s Similar or Contrary marks). "
            "Hit / Recall / Precision (floor) / MRR / MAP still run."
        ),
    }


def graded_ndcg_at_k(
    ranked_ids: Sequence[str],
    grades: Mapping[str, float],
    k: int,
) -> float:
    """nDCG@k with graded relevance gains. Missing ids grade 0."""
    if k <= 0 or not grades:
        return 0.0

    def dcg(ids: Sequence[str]) -> float:
        s = 0.0
        for i, lid in enumerate(ids[:k], start=1):
            rel = float(grades.get(str(lid), 0.0) or 0.0)
            if rel > 0:
                s += rel / math.log2(i + 1)
        return s

    ideal_ids = sorted(
        (str(i) for i, g in grades.items() if float(g or 0) > 0),
        key=lambda i: float(grades[i]),
        reverse=True,
    )
    ideal = dcg(ideal_ids)
    if ideal <= 0:
        return 0.0
    return dcg([str(x) for x in ranked_ids]) / ideal


def binary_ndcg_at_k(
    ranked_ids: Sequence[str],
    relevant: set[str],
    k: int,
) -> float:
    """Binary-grade nDCG (relevant=1). Prefer graded_ndcg when Motif-fit exists."""
    grades = {str(i): 1.0 for i in relevant}
    return graded_ndcg_at_k(ranked_ids, grades, k)


def sense_query_metrics(
    *,
    flags: Sequence[int],
    n_gold: int,
    ranked_grade_ids: Optional[Sequence[str]] = None,
    grades: Optional[Mapping[str, float]] = None,
    ndcg_ready: bool = False,
    ks: Sequence[int] = SENSE_IR_KS,
    ndcg_ks: Sequence[int] = NDCG_KS,
) -> dict[str, float]:
    """Hit / Recall / Precision / MRR / MAP; nDCG only when ``ndcg_ready``."""
    found_at = [0]
    for f in flags:
        found_at.append(found_at[-1] + int(f))

    def found(k: int) -> int:
        return found_at[min(k, len(flags))]

    out: dict[str, float] = {}
    for k in ks:
        out[f"Hit@{k}"] = 1.0 if found(k) else 0.0
        out[f"Recall@{k}"] = found(k) / n_gold if n_gold else 0.0
        out[f"Precision@{k}"] = found(k) / k
    first = next((i for i, f in enumerate(flags, 1) if f), None)
    out["MRR"] = 1.0 / first if first else 0.0
    precisions = [found_at[i] / i for i, f in enumerate(flags, 1) if f]
    out["MAP"] = sum(precisions) / n_gold if n_gold else 0.0
    if ndcg_ready and grades and ranked_grade_ids is not None:
        for k in ndcg_ks:
            out[f"nDCG@{k}"] = round(
                graded_ndcg_at_k(ranked_grade_ids, grades, k), 6
            )
    return out
