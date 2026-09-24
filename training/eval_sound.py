"""
Sound IR evaluation — Recall@k, MRR, MAP, nDCG@k on labeled prosody pairs.

What “good return” means here
-----------------------------
Gold = human (or Chicago-scheme) Sound links: line A should retrieve partner B.
We rank candidates by phonetic_similarity under a weight policy and ask whether
gold partners land high.

Primary metrics for this instrument
  • Recall@k  — coverage: did any / all gold partners appear in top k?
  • MRR       — how high is the first gold partner? (single-partner rhyme fits well)
  • MAP       — average precision when a seed has several gold partners
  • nDCG@k    — graded ranking quality (binary grades here: gold=1)

Prefer poem-held-out split over random 80/20 of pairs (avoids couplet leakage).
Fall back to pair-level holdout when only one poem_id is present.

Poetry vs prose
---------------
Sound qrels are verse-line links. Prose paragraphs are not Sound gold; Sense
handles motif retrieval over the mixed archive. Eval skips non-verse candidates
when a `kind` / meter / line-shaped text heuristic says prose.
"""

from __future__ import annotations

import math
import random
import re
from collections import defaultdict
from typing import Any, Iterable, Mapping, Optional, Sequence

import prosody_analyzer

DEFAULT_KS = (1, 3, 5, 10)
# Couplet headline leans tight; R@10 kept for false-positive / long-tail inspection.
HEADLINE_METRICS = ("MRR", "Recall@1", "Recall@3", "Recall@5", "Recall@10", "MAP")


def _is_verse_line(row: Mapping[str, Any]) -> bool:
    """Conservative gate: Sound gold / candidates should look like verse cells."""
    kind = str(row.get("kind") or row.get("genre") or "").lower()
    if kind in {"prose", "paragraph", "letter", "paratext"}:
        return False
    if kind in {"verse", "poetry", "line", "couplet"}:
        return True
    if row.get("meter") or row.get("feet") or row.get("contour"):
        return True
    text = str(row.get("text") or "").strip()
    if not text:
        return False
    # Short line-ish cells; long paragraphs are prose archive noise for Sound@k.
    words = text.split()
    if len(words) > 28:
        return False
    if "\n" in text and len(words) > 40:
        return False
    return True


def split_positive_pairs(
    pairs: Sequence[Mapping[str, Any]],
    *,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """
    Hold out test positives for eval; train positives for weight calibration.

    Policy:
      1. If ≥2 poem_ids among positives → hold out ~test_ratio of poems (all their pairs).
      2. Else → random pair holdout at test_ratio.
    """
    positives = [
        dict(p)
        for p in pairs
        if p.get("pair_type") == "positive" and p.get("channel") == "sound"
    ]
    if not positives:
        return [], [], "empty"

    by_poem: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in positives:
        poem = (
            str(p.get("poem_id") or "")
            or str((p.get("a") or {}).get("poem_id") or "")
            or str((p.get("b") or {}).get("poem_id") or "")
            or "unknown"
        )
        p = {**p, "poem_id": poem}
        by_poem[poem].append(p)

    rng = random.Random(seed)
    poems = sorted(by_poem.keys())

    if len(poems) >= 2:
        rng.shuffle(poems)
        n_test = max(1, int(round(len(poems) * test_ratio)))
        n_test = min(n_test, len(poems) - 1)
        test_poems = set(poems[:n_test])
        train, test = [], []
        for poem, rows in by_poem.items():
            (test if poem in test_poems else train).extend(rows)
        return train, test, f"poem_held_out:{','.join(sorted(test_poems))}"

    shuffled = list(positives)
    rng.shuffle(shuffled)
    n_test = max(1, int(round(len(shuffled) * test_ratio))) if len(shuffled) >= 5 else max(
        1, len(shuffled) // 5
    )
    n_test = min(n_test, len(shuffled) - 1) if len(shuffled) > 1 else 0
    if n_test <= 0:
        # Too few pairs: evaluate on all, calibrate on all (leak noted).
        return shuffled, list(shuffled), "all_as_train_and_test_leak"
    return shuffled[n_test:], shuffled[:n_test], "pair_holdout"


def _line_index_from_pairs(pairs: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for p in pairs:
        if p.get("prior_only"):
            continue
        for side in ("a", "b"):
            row = p.get(side) or {}
            lid = str(row.get("id") or "")
            if lid and lid not in out:
                out[lid] = dict(row)
    return out


def qrels_from_pairs(
    pairs: Sequence[Mapping[str, Any]],
) -> dict[str, set[str]]:
    """seed_line_id → set of relevant partner ids (symmetric)."""
    qrels: dict[str, set[str]] = defaultdict(set)
    for p in pairs:
        if p.get("pair_type") != "positive" or p.get("prior_only"):
            continue
        a = p.get("a") or {}
        b = p.get("b") or {}
        aid, bid = str(a.get("id") or ""), str(b.get("id") or "")
        if not aid or not bid or aid == bid:
            continue
        if not _is_verse_line(a) or not _is_verse_line(b):
            continue
        qrels[aid].add(bid)
        qrels[bid].add(aid)
    return dict(qrels)


def recall_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hit = sum(1 for i in ranked_ids[:k] if i in relevant)
    return hit / len(relevant)


def reciprocal_rank(ranked_ids: Sequence[str], relevant: set[str]) -> float:
    for i, lid in enumerate(ranked_ids, start=1):
        if lid in relevant:
            return 1.0 / i
    return 0.0


def average_precision(ranked_ids: Sequence[str], relevant: set[str]) -> float:
    if not relevant:
        return 0.0
    hit = 0
    sum_prec = 0.0
    for i, lid in enumerate(ranked_ids, start=1):
        if lid in relevant:
            hit += 1
            sum_prec += hit / i
    return sum_prec / len(relevant) if hit else 0.0


def ndcg_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0

    def dcg(ids: Sequence[str]) -> float:
        s = 0.0
        for i, lid in enumerate(ids[:k], start=1):
            rel = 1.0 if lid in relevant else 0.0
            if rel:
                s += rel / math.log2(i + 1)
        return s

    ideal = dcg(list(relevant)[:k] if len(relevant) >= k else list(relevant))
    # Ideal order: all relevants first
    ideal_ids = list(relevant) + [x for x in ranked_ids if x not in relevant]
    ideal = dcg(ideal_ids)
    if ideal <= 0:
        return 0.0
    return dcg(ranked_ids) / ideal


def rank_candidates(
    seed: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    *,
    sound_weights: Optional[Mapping[str, Any]] = None,
    rhyme_prior: Optional[Mapping[str, Any]] = None,
) -> list[tuple[str, float]]:
    """Return (id, score) sorted descending, excluding the seed id."""
    seed_id = str(seed.get("id") or "")
    text = str(seed.get("text") or "").strip()
    if not text:
        return []
    analysis = prosody_analyzer.analyze_prosody(text, include_phoneme_sequence=True)
    scored: list[tuple[str, float]] = []
    for cand in candidates:
        cid = str(cand.get("id") or "")
        if not cid or cid == seed_id:
            continue
        if not _is_verse_line(cand):
            continue
        ctext = str(cand.get("text") or "").strip()
        if not ctext:
            continue
        score = prosody_analyzer.phonetic_similarity(
            analysis,
            ctext,
            candidate_stress_notation=cand.get("stress_notation"),
            candidate_syllables=cand.get("syllable_count") or cand.get("syllables"),
            candidate_meter=cand.get("meter"),
            poetic=True,
            sound_weights=sound_weights,
            rhyme_prior=rhyme_prior,
        )
        scored.append((cid, float(score)))
    scored.sort(key=lambda t: t[1], reverse=True)
    return scored


def _pool_for_seed(
    seed: Mapping[str, Any],
    lines: Mapping[str, Mapping[str, Any]],
    *,
    pool_mode: str,
) -> list[dict[str, Any]]:
    """same_poem = fair couplet test; corpus = tradition / author-soup harder pool."""
    if pool_mode == "same_poem":
        poem = str(seed.get("poem_id") or "")
        if poem:
            return [
                lines[i]
                for i in lines
                if str(lines[i].get("poem_id") or "") == poem and _is_verse_line(lines[i])
            ]
    return [lines[i] for i in lines if _is_verse_line(lines[i])]


def _sense_band(cos: float) -> str:
    """Bucket gold partner vs seed for Greimas-ish strata (not Ask relation labels)."""
    if cos >= 0.45:
        return "similar"
    if cos >= 0.18:
        return "orthogonal"
    return "contrary"


def _sense_cosines(
    seed_text: str, partner_texts: Mapping[str, str]
) -> dict[str, float]:
    if not partner_texts:
        return {}
    try:
        import ml
        import torch.nn.functional as F

        ml.load_model()
        keys = list(partner_texts.keys())
        texts = [seed_text] + [partner_texts[k] for k in keys]
        vecs = ml.embed(texts).detach().cpu()
        q = vecs[0]
        sims = F.cosine_similarity(q.unsqueeze(0), vecs[1:])
        return {keys[i]: float(sims[i]) for i in range(len(keys))}
    except Exception:
        return {}


def _gold_rhyme_rarity(
    seed: Mapping[str, Any],
    partner: Mapping[str, Any],
    rhyme_prior: Optional[Mapping[str, Any]],
) -> str:
    """Classify gold pair as expected vs rare using Chicago rhyme-class table."""
    prior = rhyme_prior or {}
    expected = set(prior.get("expected_classes") or [])
    rarity_map = prior.get("class_rarity") or {}
    if not rarity_map and not expected:
        return "unknown"
    try:
        words = re.findall(r"\b\w+\b", str(seed.get("text") or "").lower())
        if not words:
            return "unknown"
        rp = prosody_analyzer.get_rhyme_phones(words[-1])
        if not rp:
            return "unknown"
        if rp in expected:
            return "expected"
        rar = float(rarity_map.get(rp, 0.5))
        return "rare" if rar >= 0.55 else "expected"
    except Exception:
        return "unknown"


def evaluate_policy(
    qrels: Mapping[str, set[str]],
    lines: Mapping[str, Mapping[str, Any]],
    *,
    sound_weights: Optional[Mapping[str, Any]] = None,
    rhyme_prior: Optional[Mapping[str, Any]] = None,
    ks: Sequence[int] = DEFAULT_KS,
    pool_mode: str = "corpus",
    max_queries: int = 80,
    with_sense_strata: bool = True,
) -> dict[str, Any]:
    """
    Rank every seed in qrels against the candidate pool; aggregate IR metrics.

    MRR is rank-aware (1/rank of first gold). Recall@k is set-coverage in top k
    (also depends on the ranked list — both need ranking; they answer different
    questions). Headline for couplets: MRR + R@1/@3/@5; keep R@10 for FP audit.
    """
    seeds = [sid for sid in qrels if sid in lines and _is_verse_line(lines[sid])]
    seeds = seeds[:max_queries]
    if not seeds:
        return {
            "n_queries": 0,
            "metrics": {},
            "pool_mode": pool_mode,
            "note": "No verse seeds in qrels — need Sound links on line records.",
        }

    per_k = {k: {"recall": [], "ndcg": []} for k in ks}
    mrrs: list[float] = []
    maps: list[float] = []
    examples: list[dict[str, Any]] = []
    strata_mrr: dict[str, list[float]] = defaultdict(list)
    rarity_mrr: dict[str, list[float]] = defaultdict(list)
    n_cand_total = 0

    # Optional Sense bands for gold partners (batch per seed)
    for sid in seeds:
        seed = lines[sid]
        candidates = _pool_for_seed(seed, lines, pool_mode=pool_mode)
        n_cand_total += len(candidates)
        relevant = qrels[sid]
        ranked = rank_candidates(
            seed, candidates, sound_weights=sound_weights, rhyme_prior=rhyme_prior
        )
        ranked_ids = [i for i, _ in ranked]
        rr = reciprocal_rank(ranked_ids, relevant)
        mrrs.append(rr)
        maps.append(average_precision(ranked_ids, relevant))
        for k in ks:
            per_k[k]["recall"].append(recall_at_k(ranked_ids, relevant, k))
            per_k[k]["ndcg"].append(ndcg_at_k(ranked_ids, relevant, k))

        # Rarity of first gold partner
        first_gold = next((g for g in ranked_ids if g in relevant), None)
        if first_gold and first_gold in lines:
            band_r = _gold_rhyme_rarity(seed, lines[first_gold], rhyme_prior)
            rarity_mrr[band_r].append(rr)

        if with_sense_strata and relevant:
            partners = {
                gid: str(lines[gid].get("text") or "")
                for gid in relevant
                if gid in lines
            }
            cos = _sense_cosines(str(seed.get("text") or ""), partners)
            # Use mean band of gold set
            if cos:
                mean_c = sum(cos.values()) / len(cos)
                strata_mrr[_sense_band(mean_c)].append(rr)

        if len(examples) < 5:
            gold_ranks = {
                gid: (ranked_ids.index(gid) + 1 if gid in ranked_ids else None)
                for gid in list(relevant)[:3]
            }
            examples.append(
                {
                    "seed_id": sid,
                    "seed_text": (seed.get("text") or "")[:120],
                    "n_gold": len(relevant),
                    "gold_ranks": gold_ranks,
                    "pool_size": len(candidates),
                    "top3": [
                        {
                            "id": i,
                            "score": round(s, 4),
                            "text": (lines.get(i) or {}).get("text", "")[:80],
                        }
                        for i, s in ranked[:3]
                    ],
                }
            )

    def mean(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    metrics: dict[str, float] = {
        "MRR": round(mean(mrrs), 4),
        "MAP": round(mean(maps), 4),
    }
    for k in ks:
        metrics[f"Recall@{k}"] = round(mean(per_k[k]["recall"]), 4)
        metrics[f"nDCG@{k}"] = round(mean(per_k[k]["ndcg"]), 4)

    sense_strata = {
        band: {"MRR": round(mean(vals), 4), "n": len(vals)}
        for band, vals in sorted(strata_mrr.items())
        if vals
    }
    rarity_strata = {
        band: {"MRR": round(mean(vals), 4), "n": len(vals)}
        for band, vals in sorted(rarity_mrr.items())
        if vals
    }

    return {
        "n_queries": len(seeds),
        "n_candidates_mean": round(n_cand_total / max(len(seeds), 1), 1),
        "pool_mode": pool_mode,
        "metrics": metrics,
        "sense_strata_MRR": sense_strata,
        "rhyme_rarity_MRR": rarity_strata,
        "examples": examples,
        "authoritative": list(HEADLINE_METRICS),
        "note": (
            "MRR = rank of first gold (1/rank). Recall@k = fraction of gold in top k "
            "(also uses the ranked list). Headlines: MRR + R@1/@3/@5; R@10 for "
            "false-positive / long-tail audit. Sense strata = MiniLM band of gold "
            "vs seed (contrary couplets are a feature). Rarity from Chicago classes."
        ),
    }


def compare_policies(
    pairs_train: Sequence[Mapping[str, Any]],
    pairs_test: Sequence[Mapping[str, Any]],
    *,
    calibrated_weights: Mapping[str, Any],
    all_pairs_for_index: Optional[Sequence[Mapping[str, Any]]] = None,
    rhyme_prior: Optional[Mapping[str, Any]] = None,
    ks: Sequence[int] = DEFAULT_KS,
) -> dict[str, Any]:
    """
    Rank test qrels under defaults / equal / Chicago couplet / calibrated,
    for both same_poem and corpus pools.
    """
    index_src = list(all_pairs_for_index or []) + list(pairs_train) + list(pairs_test)
    lines = _line_index_from_pairs(index_src)
    qrels = qrels_from_pairs(pairs_test)

    policies = {
        "defaults": None,
        "equal": {"rhyme": 33, "partial_phone": 33, "meter": 34},
        "chicago_couplet_prior": {"rhyme": 70, "partial_phone": 20, "meter": 10},
        "calibrated": calibrated_weights,
    }

    by_pool: dict[str, Any] = {}
    for pool_mode in ("same_poem", "corpus"):
        results = {}
        for name, weights in policies.items():
            results[name] = evaluate_policy(
                qrels,
                lines,
                sound_weights=weights,
                rhyme_prior=rhyme_prior,
                ks=ks,
                pool_mode=pool_mode,
                with_sense_strata=(name == "calibrated"),
            )
        by_pool[pool_mode] = {
            "policies": results,
            "headline": _headline(results),
        }

    # Primary headline = same_poem (fair couplet); corpus reported alongside.
    primary = by_pool["same_poem"]
    return {
        "split": {
            "n_train_positives": sum(
                1 for p in pairs_train if p.get("pair_type") == "positive"
            ),
            "n_test_positives": sum(
                1 for p in pairs_test if p.get("pair_type") == "positive"
            ),
            "n_test_queries": (primary.get("policies") or {})
            .get("calibrated", {})
            .get("n_queries", 0),
        },
        "pools": by_pool,
        # Back-compat for UI expecting policies at top level → same_poem
        "policies": primary.get("policies"),
        "headline": primary.get("headline"),
        "corpus_headline": by_pool["corpus"].get("headline"),
        "primary_pool": "same_poem",
        "rhyme_prior_classes": len((rhyme_prior or {}).get("class_rarity") or {}),
    }


def _headline(results: Mapping[str, Any]) -> dict[str, Any]:
    rows = []
    for name, block in results.items():
        m = (block or {}).get("metrics") or {}
        if not m:
            continue
        rows.append(
            {
                "policy": name,
                "MRR": m.get("MRR"),
                "Recall@1": m.get("Recall@1"),
                "Recall@3": m.get("Recall@3"),
                "Recall@5": m.get("Recall@5"),
                "Recall@10": m.get("Recall@10"),
                "MAP": m.get("MAP"),
                "nDCG@5": m.get("nDCG@5"),
            }
        )
    # Tie-break: MRR, then R@1, then R@3
    rows.sort(
        key=lambda r: (
            r.get("MRR") or 0,
            r.get("Recall@1") or 0,
            r.get("Recall@3") or 0,
        ),
        reverse=True,
    )
    cal = (results.get("calibrated") or {})
    return {
        "ranked_by_MRR": rows,
        "winner": rows[0]["policy"] if rows else None,
        "sense_strata_MRR": cal.get("sense_strata_MRR"),
        "rhyme_rarity_MRR": cal.get("rhyme_rarity_MRR"),
    }


def run_eval_from_sound_pairs(
    sound_pairs: Sequence[Mapping[str, Any]],
    *,
    calibrated_weights: Mapping[str, Any],
    test_ratio: float = 0.2,
    seed: int = 42,
    chicago_prior_pairs: Optional[Sequence[Mapping[str, Any]]] = None,
    rhyme_prior: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """
    Full path used by Calibrate Sound ingest:
      split → compare policies on test (same_poem + corpus) with Chicago rarity prior.
    """
    train, test, split_name = split_positive_pairs(
        [p for p in sound_pairs if p.get("pair_type") == "positive"],
        test_ratio=test_ratio,
        seed=seed,
    )
    comparison = compare_policies(
        train,
        test,
        calibrated_weights=calibrated_weights,
        all_pairs_for_index=list(sound_pairs) + list(chicago_prior_pairs or []),
        rhyme_prior=rhyme_prior,
    )
    comparison["split"]["policy"] = split_name
    comparison["split"]["test_ratio"] = test_ratio
    comparison["chicago_prior_pairs"] = len(chicago_prior_pairs or [])
    return comparison
