"""
Cross-channel eval: does Sound calibration help Sense retrieval?

Two questions (do not conflate):

1) Separability — Sense@k on *Sound* gold (rhyme/echo links).
   Expect LOW under Sense SLM (gte-small) alone. That is the dual-space thesis:
   phonetic partners are often meaning-distant.

2) Fusion lift — Sense@k on *Sense* gold (Ask↔line / sense_pairs.jsonl).
   Compare Sense SLM (gte-small) alone vs late fusion with default Sound vs calibrated Sound.
   This is the only fair test of “did prosody training improve meaning retrieve?”

If you only have Sound links, we still run (1) plus a diagnostic fusion on
Sound gold (labeled as such — not evidence that Sense got smarter).
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F

import ml
import prosody_analyzer
from training.eval_sound import (
    DEFAULT_KS,
    _is_verse_line,
    _line_index_from_pairs,
    average_precision,
    ndcg_at_k,
    qrels_from_pairs,
    recall_at_k,
    reciprocal_rank,
)


def _embed_texts(texts: list[str]) -> torch.Tensor:
    if not texts:
        return torch.zeros((0, 384))
    return ml.embed(texts).detach().cpu()


def rank_by_sense(
    seed_text: str,
    candidates: Sequence[Mapping[str, Any]],
    *,
    seed_id: str = "",
) -> list[tuple[str, float]]:
    texts = [seed_text] + [str(c.get("text") or "") for c in candidates]
    ids = [seed_id] + [str(c.get("id") or "") for c in candidates]
    vecs = _embed_texts(texts)
    if vecs.shape[0] < 2:
        return []
    q = vecs[0]
    sims = F.cosine_similarity(q.unsqueeze(0), vecs[1:])
    ranked = sorted(
        [
            (ids[i + 1], float(sims[i]))
            for i in range(len(sims))
            if ids[i + 1] and ids[i + 1] != seed_id
        ],
        key=lambda t: t[1],
        reverse=True,
    )
    return ranked


def rank_by_sound(
    seed: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    *,
    sound_weights: Optional[Mapping[str, Any]] = None,
) -> list[tuple[str, float]]:
    from training.eval_sound import rank_candidates

    return rank_candidates(seed, candidates, sound_weights=sound_weights)


def _score_maps(
    ranked: Sequence[tuple[str, float]],
) -> dict[str, float]:
    return {i: s for i, s in ranked}


def fuse_ranks(
    sense_ranked: Sequence[tuple[str, float]],
    sound_ranked: Sequence[tuple[str, float]],
    *,
    sense_weight: float = 0.7,
    sound_weight: float = 0.3,
) -> list[tuple[str, float]]:
    """Late fusion on min-max normalized scores within each list."""

    def norm(m: dict[str, float]) -> dict[str, float]:
        if not m:
            return {}
        vals = list(m.values())
        lo, hi = min(vals), max(vals)
        if hi - lo < 1e-9:
            return {k: 0.5 for k in m}
        return {k: (v - lo) / (hi - lo) for k, v in m.items()}

    s = norm(_score_maps(sense_ranked))
    u = norm(_score_maps(sound_ranked))
    keys = set(s) | set(u)
    fused = [
        (
            k,
            sense_weight * s.get(k, 0.0) + sound_weight * u.get(k, 0.0),
        )
        for k in keys
    ]
    fused.sort(key=lambda t: t[1], reverse=True)
    return fused


def _aggregate(
    qrels: Mapping[str, set[str]],
    lines: Mapping[str, Mapping[str, Any]],
    rank_fn,
    *,
    ks: Sequence[int] = DEFAULT_KS,
    max_queries: int = 60,
) -> dict[str, Any]:
    seeds = [sid for sid in qrels if sid in lines and _is_verse_line(lines[sid])][:max_queries]
    if not seeds:
        return {"n_queries": 0, "metrics": {}, "note": "No seeds"}

    pool = [lines[i] for i in lines if _is_verse_line(lines[i])]
    mrrs, maps = [], []
    per_k = {k: {"recall": [], "ndcg": []} for k in ks}

    for sid in seeds:
        ranked = rank_fn(sid, lines[sid], pool)
        ranked_ids = [i for i, _ in ranked]
        rel = qrels[sid]
        mrrs.append(reciprocal_rank(ranked_ids, rel))
        maps.append(average_precision(ranked_ids, rel))
        for k in ks:
            per_k[k]["recall"].append(recall_at_k(ranked_ids, rel, k))
            per_k[k]["ndcg"].append(ndcg_at_k(ranked_ids, rel, k))

    def mean(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    metrics: dict[str, float] = {"MRR": round(mean(mrrs), 4), "MAP": round(mean(maps), 4)}
    for k in ks:
        metrics[f"Recall@{k}"] = round(mean(per_k[k]["recall"]), 4)
        metrics[f"nDCG@{k}"] = round(mean(per_k[k]["ndcg"]), 4)
    return {"n_queries": len(seeds), "n_candidates": len(pool), "metrics": metrics}


def sense_pairs_to_qrels(sense_pairs: Sequence[Mapping[str, Any]]) -> tuple[dict[str, set[str]], dict[str, dict[str, Any]]]:
    """
    sense_pairs.jsonl rows: motif + line_text (+ optional ids).
    Build a tiny line index keyed by synthetic ids; motif is the query text.
    """
    lines: dict[str, dict[str, Any]] = {}
    qrels: dict[str, set[str]] = {}
    for i, p in enumerate(sense_pairs):
        if p.get("pair_type") and p.get("pair_type") != "positive":
            continue
        if p.get("channel") and p.get("channel") != "sense":
            continue
        motif = str(p.get("motif") or p.get("ask") or "").strip()
        line = str(p.get("line_text") or (p.get("b") or {}).get("text") or "").strip()
        if not motif or not line:
            continue
        qid = f"sense_q:{i}"
        lid = f"sense_l:{i}"
        lines[qid] = {"id": qid, "text": motif, "kind": "verse"}
        lines[lid] = {"id": lid, "text": line, "kind": "verse"}
        qrels.setdefault(qid, set()).add(lid)
    return qrels, lines


def run_cross_eval(
    sound_pairs: Sequence[Mapping[str, Any]],
    *,
    calibrated_weights: Mapping[str, Any],
    sense_pairs: Optional[Sequence[Mapping[str, Any]]] = None,
    test_sound_pairs: Optional[Sequence[Mapping[str, Any]]] = None,
) -> dict[str, Any]:
    """
    Returns separability + optional Sense-gold fusion lift.
    """
    try:
        ml.load_model()
    except Exception as e:
        return {
            "ok": False,
            "error": f"Sense SLM (gte-small) unavailable for cross-eval ({e})",
            "note": (
                "Sound@k eval does not need MiniLM. Re-run when thenlper/gte-small (Sense SLM) "
                "is cached locally to get Sense×Sound separability / fusion lift."
            ),
            "headline": {
                "sense_lift_verdict": "Cross-eval skipped — Sense embedder unavailable",
            },
        }

    pairs_for_sound_gold = test_sound_pairs if test_sound_pairs is not None else [
        p for p in sound_pairs if p.get("pair_type") == "positive" and not p.get("prior_only")
    ]
    lines = _line_index_from_pairs(list(sound_pairs) + list(pairs_for_sound_gold))
    sound_qrels = qrels_from_pairs(pairs_for_sound_gold)

    def sense_only(sid, seed, pool):
        return rank_by_sense(str(seed.get("text") or ""), pool, seed_id=sid)

    def sound_cal(sid, seed, pool):
        return rank_by_sound(seed, pool, sound_weights=calibrated_weights)

    def sound_default(sid, seed, pool):
        return rank_by_sound(seed, pool, sound_weights=None)

    def fusion_cal(sid, seed, pool):
        return fuse_ranks(
            rank_by_sense(str(seed.get("text") or ""), pool, seed_id=sid),
            rank_by_sound(seed, pool, sound_weights=calibrated_weights),
            sense_weight=0.65,
            sound_weight=0.35,
        )

    def fusion_default(sid, seed, pool):
        return fuse_ranks(
            rank_by_sense(str(seed.get("text") or ""), pool, seed_id=sid),
            rank_by_sound(seed, pool, sound_weights=None),
            sense_weight=0.65,
            sound_weight=0.35,
        )

    separability = {
        "gold": "sound_links",
        "hypothesis": (
            "Sense SLM (gte-small) Sense@k on rhyme/echo gold should stay low if channels are separate. "
            "Fusion lifting this is Sound doing the work — not ‘better Sense’."
        ),
        "sense_only": _aggregate(sound_qrels, lines, sense_only),
        "sound_defaults": _aggregate(sound_qrels, lines, sound_default),
        "sound_calibrated": _aggregate(sound_qrels, lines, sound_cal),
        "fusion_defaults": _aggregate(sound_qrels, lines, fusion_default),
        "fusion_calibrated": _aggregate(sound_qrels, lines, fusion_cal),
    }

    sense_lift: dict[str, Any] = {
        "gold": "sense_pairs",
        "available": False,
        "note": (
            "Add sense_pairs.jsonl (Ask↔line human pairs) to test whether "
            "Sound calibration improves meaning retrieve. Absent that, "
            "separability above is the honest cross-check."
        ),
    }

    if sense_pairs:
        primary = [p for p in sense_pairs if str(p.get("corpus") or "primary") == "primary"]
        external = [p for p in sense_pairs if str(p.get("corpus") or "primary") != "primary"]
        use_pairs = primary or list(sense_pairs)
        sq, slines = sense_pairs_to_qrels(use_pairs)
        cand_lines = {i: r for i, r in slines.items() if i.startswith("sense_l:")}
        query_lines = {i: r for i, r in slines.items() if i.startswith("sense_q:")}
        all_lines = {**query_lines, **cand_lines}

        def sense_only_s(sid, seed, pool):
            return rank_by_sense(str(seed.get("text") or ""), list(cand_lines.values()), seed_id=sid)

        def fusion_cal_s(sid, seed, pool):
            fake_seed = {"id": sid, "text": seed.get("text"), "kind": "verse"}
            return fuse_ranks(
                rank_by_sense(str(seed.get("text") or ""), list(cand_lines.values()), seed_id=sid),
                rank_by_sound(fake_seed, list(cand_lines.values()), sound_weights=calibrated_weights),
                sense_weight=0.75,
                sound_weight=0.25,
            )

        def fusion_def_s(sid, seed, pool):
            fake_seed = {"id": sid, "text": seed.get("text"), "kind": "verse"}
            return fuse_ranks(
                rank_by_sense(str(seed.get("text") or ""), list(cand_lines.values()), seed_id=sid),
                rank_by_sound(fake_seed, list(cand_lines.values()), sound_weights=None),
                sense_weight=0.75,
                sound_weight=0.25,
            )

        so = _aggregate(sq, all_lines, sense_only_s)
        fd = _aggregate(sq, all_lines, fusion_def_s)
        fc = _aggregate(sq, all_lines, fusion_cal_s)
        m_so = (so.get("metrics") or {}).get("MRR") or 0
        m_fc = (fc.get("metrics") or {}).get("MRR") or 0
        sense_lift = {
            "gold": "sense_pairs",
            "available": True,
            "n_sense_pairs": len(use_pairs),
            "n_primary": len(primary),
            "n_external": len(external),
            "scope": "primary" if primary else "all",
            "sense_only": so,
            "fusion_defaults": fd,
            "fusion_calibrated": fc,
            "delta_MRR_calibrated_minus_sense": round(m_fc - m_so, 4),
            "verdict": (
                "Sound calibration helps Sense@k"
                if m_fc > m_so + 0.02
                else (
                    "No meaningful Sense@k lift from Sound fusion"
                    if abs(m_fc - m_so) <= 0.02
                    else "Fusion hurts Sense@k vs Sense SLM (gte-small) alone"
                )
            ),
            "note": (
                "Headline uses corpus=primary pairs when any exist (searchable dump). "
                f"External gold held aside ({len(external)} rows) — report separately, "
                "not as ‘Ask got better’. Prefer human Ask↔held-line pairs."
            ),
        }

    sep_sense = (separability["sense_only"].get("metrics") or {}).get("MRR")
    sep_sound = (separability["sound_calibrated"].get("metrics") or {}).get("MRR")
    return {
        "ok": True,
        "separability": separability,
        "sense_lift": sense_lift,
        "headline": {
            "sense_MRR_on_sound_gold": sep_sense,
            "sound_MRR_on_sound_gold": sep_sound,
            "channels_look_separate": (
                sep_sense is not None
                and sep_sound is not None
                and sep_sound > sep_sense + 0.05
            ),
            "sense_lift_verdict": sense_lift.get("verdict") or sense_lift.get("note"),
        },
    }
