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

A partner not present in the poem's line list is hidden, not a miss. Ranking
the famous second line when it is the only other indexed line is Sense.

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


def poem_id_of(pair: Mapping[str, Any]) -> str:
    return (
        str(pair.get("poem_id") or "")
        or str((pair.get("a") or {}).get("poem_id") or "")
        or str((pair.get("b") or {}).get("poem_id") or "")
        or "unknown"
    )


def positives_for_sound_mix(
    positives: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """
    Research mix comes from poems that marked end-rhyme / echo / slant.
    Poems with only assonance/consonance/internal (blank verse) are quiz-only
    so they do not drown Pope-and-circle couplets.
    """
    by_poem: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in positives:
        row = dict(p)
        row["poem_id"] = poem_id_of(row)
        by_poem[row["poem_id"]].append(row)
    mix_poems = [
        poem
        for poem, rows in by_poem.items()
        if any(str(r.get("feature") or "") == "rhyme" for r in rows)
    ]
    quiz_only = [poem for poem in by_poem if poem not in set(mix_poems)]
    if not mix_poems:
        return [dict(p) for p in positives], sorted(by_poem), []
    src = [p for poem in mix_poems for p in by_poem[poem]]
    return src, sorted(mix_poems), sorted(quiz_only)


def _slot1_tied(policies: Mapping[str, Any]) -> bool:
    vals = []
    for block in policies.values():
        m = (block or {}).get("metrics") or {}
        if m:
            vals.append(float(m.get("Recall@1") or 0))
    if len(vals) < 2:
        return True
    return max(vals) - min(vals) < 0.051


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


def _line_index_from_records(records: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for r in records:
        if r.get("record_type") != "line":
            continue
        lid = str(r.get("id") or "")
        if lid:
            out[lid] = dict(r)
    return out


def _lines_rhyme(a: str, b: str) -> bool:
    try:
        import prosody_analyzer

        return bool(prosody_analyzer.lines_rhyme(a, b))
    except Exception:
        return False


def rhyme_chime_exam(
    qrels: Mapping[str, set[str]],
    lines: Mapping[str, Mapping[str, Any]],
    *,
    poem_id: str,
    sound_weights: Optional[Mapping[str, Any]] = None,
    sound_ranker: Optional[Mapping[str, Any]] = None,
    scansion_prior: Optional[Mapping[str, Any]] = None,
    max_queries: int = 80,
) -> dict[str, Any]:
    """
    Couplet Sound vs “fill in dance because you know the quotation.”

    Gold is still the desk partner. That partner can be *hidden* (not in the
    poem's line list). A hidden partner is not a miss — there is nothing to
    retrieve.

    Sound: among lines that are present, does a last-word chime (desk partner
    or CMU rhyming-part) beat lines that do not chime? “ants” vs “dance” only
    arises when another chime is in the pool; picking *dance* then is this
    couplet, not the rhyme class.
    """
    seeds = [
        sid
        for sid in qrels
        if sid in lines
        and _is_verse_line(lines[sid])
        and poem_id_of({"a": lines[sid]}) == poem_id
    ][:max_queries]
    n_hidden = n_used = n_chime_over_mute = n_mute_ok = 0
    n_multi_chime = n_partner_among_chimes = n_only_chime = 0
    for sid in seeds:
        seed = lines[sid]
        gold = set(qrels.get(sid) or ())
        pool = [
            c
            for c in _pool_for_seed(seed, lines, pool_mode="same_poem")
            if str(c.get("id") or "") != sid
        ]
        pool_ids = {str(c.get("id") or "") for c in pool}
        in_pool = gold & pool_ids
        hidden = gold - pool_ids
        n_hidden += len(hidden)
        if not in_pool:
            continue
        n_used += 1
        seed_text = str(seed.get("text") or "")
        chime_ids: set[str] = set(in_pool)
        for c in pool:
            cid = str(c.get("id") or "")
            if cid in chime_ids:
                continue
            if _lines_rhyme(seed_text, str(c.get("text") or "")):
                chime_ids.add(cid)
        mute_ids = pool_ids - chime_ids
        ranked = rank_candidates(
            seed,
            pool,
            sound_weights=sound_weights,
            sound_ranker=sound_ranker,
            scansion_prior=scansion_prior,
        )
        order = [i for i, _ in ranked]
        scores = {i: s for i, s in ranked}
        chime_scores = [scores[i] for i in chime_ids if i in scores]
        mute_scores = [scores[i] for i in mute_ids if i in scores]
        if chime_scores and mute_scores:
            n_mute_ok += 1
            if max(chime_scores) > max(mute_scores):
                n_chime_over_mute += 1
        if len(chime_ids) == 1:
            n_only_chime += 1
        elif len(chime_ids) >= 2:
            n_multi_chime += 1
            chime_rank = [i for i in order if i in chime_ids]
            if chime_rank and chime_rank[0] in in_pool:
                n_partner_among_chimes += 1

    return {
        "n_seeds": len(seeds),
        "n_with_partner_in_pool": n_used,
        "n_hidden_partner_ids": n_hidden,
        "chime_beats_nonrhyme": _rate(n_chime_over_mute, n_mute_ok) if n_mute_ok else None,
        "n_compared_to_nonrhyme": n_mute_ok,
        "n_only_one_chime_in_poem": n_only_chime,
        "n_other_chimes_in_poem": n_multi_chime,
        "this_couplet_first_among_chimes": (
            _rate(n_partner_among_chimes, n_multi_chime) if n_multi_chime else None
        ),
        "note": (
            "Hidden partner = marked line missing from the poem lines (not a miss). "
            "Chime vs non-rhyme is Sound. This-couplet vs other chimes is not Sense, "
            "but it is not ‘any rhyme’ either — only scored when another chime is present."
        ),
    }


def _rate(num: int, den: int) -> Optional[float]:
    if den <= 0:
        return None
    return round(num / den, 4)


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


def _merge_line_index(
    pairs: Sequence[Mapping[str, Any]],
    corpus_lines: Optional[Sequence[Mapping[str, Any]]] = None,
) -> dict[str, dict[str, Any]]:
    """Every verse line in the file, not only sides of marked pairs."""
    lines = _line_index_from_records(corpus_lines or [])
    for lid, row in _line_index_from_pairs(pairs).items():
        if lid not in lines:
            lines[lid] = row
            continue
        for k, v in row.items():
            if v is not None and v != "":
                lines[lid].setdefault(k, v)
    return lines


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


def hit_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    """Binary query-level success when any acceptable target is in the top k."""
    return float(any(lid in relevant for lid in ranked_ids[:k]))


def multi_target_qrels(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, set[str]]:
    """Build query→acceptable-target IDs from Sound gold records.

    Supported target fields are ``acceptable_targets``, ``targets``,
    ``target_ids``; a scalar ``target``/``target_id`` also works. Target
    dictionaries may use ``id``, ``target_id``, or ``text``.
    """
    qrels: dict[str, set[str]] = defaultdict(set)
    for record in records:
        query_id = str(
            record.get("query_id")
            or record.get("query")
            or record.get("id")
            or ""
        ).strip()
        if not query_id:
            continue
        raw = (
            record.get("acceptable_targets")
            or record.get("targets")
            or record.get("target_ids")
            or record.get("target")
            or record.get("target_id")
            or []
        )
        values = raw if isinstance(raw, (list, tuple, set)) else [raw]
        for value in values:
            if isinstance(value, Mapping):
                target = (
                    value.get("id")
                    or value.get("target_id")
                    or value.get("text")
                )
            else:
                target = value
            if str(target or "").strip():
                qrels[query_id].add(str(target))
    return dict(qrels)


def split_sound_gold_by_poem(
    records: Sequence[Mapping[str, Any]],
    *,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Hold out complete poems; never split a poem across train and test."""
    rows = [dict(row) for row in records]
    poems = sorted(
        {
            str(row.get("poem_id") or "").strip()
            for row in rows
            if str(row.get("poem_id") or "").strip()
        }
    )
    if len(poems) < 2:
        return rows, [], []
    shuffled = list(poems)
    random.Random(seed).shuffle(shuffled)
    n_test = max(1, int(round(len(shuffled) * test_ratio)))
    n_test = min(n_test, len(shuffled) - 1)
    test_poems = sorted(shuffled[:n_test])
    held = set(test_poems)
    train = [r for r in rows if str(r.get("poem_id") or "") not in held]
    test = [r for r in rows if str(r.get("poem_id") or "") in held]
    return train, test, test_poems


def evaluate_multi_target_rankings(
    records: Sequence[Mapping[str, Any]],
    rankings: Mapping[str, Sequence[Any]],
    *,
    ks: Sequence[int] = (1, 3, 5),
    test_ratio: float = 0.2,
    seed: int = 42,
    test_poems: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Evaluate precomputed rankings against multi-target query gold.

    Ranking values may be IDs, ``(ID, score)`` tuples, or hit dictionaries.
    Complete poems are held out unless ``test_poems`` is explicitly supplied.
    """
    rows = [dict(row) for row in records]
    if test_poems is None:
        _train, test_rows, held_poems = split_sound_gold_by_poem(
            rows, test_ratio=test_ratio, seed=seed
        )
        if not test_rows:
            test_rows = rows
            held_poems = []
    else:
        held_poems = sorted(str(p) for p in test_poems)
        held = set(held_poems)
        test_rows = [
            row for row in rows if str(row.get("poem_id") or "") in held
        ]

    qrels = multi_target_qrels(test_rows)

    def ranked_id(value: Any) -> str:
        if isinstance(value, Mapping):
            return str(value.get("id") or value.get("target_id") or "")
        if isinstance(value, (tuple, list)) and value:
            return str(value[0])
        return str(value)

    per_query: list[dict[str, Any]] = []
    rr: list[float] = []
    hit_values = {k: [] for k in ks}
    for query_id, relevant in qrels.items():
        ranked_ids = [
            ranked_id(value)
            for value in rankings.get(query_id, [])
            if ranked_id(value)
        ]
        query_rr = reciprocal_rank(ranked_ids, relevant)
        rr.append(query_rr)
        metrics = {"query_id": query_id, "MRR": round(query_rr, 4)}
        for k in ks:
            value = hit_at_k(ranked_ids, relevant, k)
            hit_values[k].append(value)
            metrics[f"Hit@{k}"] = value
        per_query.append(metrics)

    metrics = {"MRR": round(sum(rr) / len(rr), 4) if rr else 0.0}
    for k in ks:
        values = hit_values[k]
        metrics[f"Hit@{k}"] = (
            round(sum(values) / len(values), 4) if values else 0.0
        )
    return {
        "n_queries": len(per_query),
        "held_out_poems": held_poems,
        "split": "poem_holdout" if held_poems else "all_gold_fallback",
        "metrics": metrics,
        "per_query": per_query,
    }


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


def paired_bootstrap(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 7,
    alpha: float = 0.05,
    clusters: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """
    Paired bootstrap on per-query scores: is policy A really above policy B?

    Same seeds score under both policies, so resample seed indices (not scores)
    and recompute the mean difference. Returns the CI of that difference and a
    two-sided p-value. With 10-40 gold couplets a 0.05 MRR gap is usually noise;
    this is what stops the desk calling that a "winner".
    """
    n = min(len(a_vals), len(b_vals))
    if n < 2:
        return {
            "n": n,
            "delta": None,
            "significant": False,
            "note": "Too few shared queries to test — add gold links.",
        }
    diffs = [float(a_vals[i]) - float(b_vals[i]) for i in range(n)]
    observed = sum(diffs) / n
    rng = random.Random(seed)
    means: list[float] = []
    n_at_or_below_zero = 0
    # Both ends of a couplet are seeds, and seeds from one poem share a style.
    # With clusters, whole poems are resampled so the interval is not too tight.
    groups: Optional[list[list[float]]] = None
    if clusters is not None and len(clusters) >= n:
        by_cluster: dict[str, list[float]] = {}
        for i in range(n):
            by_cluster.setdefault(str(clusters[i]), []).append(diffs[i])
        if len(by_cluster) >= 2:
            groups = list(by_cluster.values())
    for _ in range(n_resamples):
        if groups is not None:
            drawn = [groups[rng.randrange(len(groups))] for _ in groups]
            flat = [d for block in drawn for d in block]
            m = sum(flat) / len(flat)
        else:
            total = 0.0
            for _ in range(n):
                total += diffs[rng.randrange(n)]
            m = total / n
        means.append(m)
        if (observed > 0 and m <= 0) or (observed < 0 and m >= 0):
            n_at_or_below_zero += 1
    means.sort()
    lo_i = max(0, int((alpha / 2) * len(means)) - 1)
    hi_i = min(len(means) - 1, int((1 - alpha / 2) * len(means)))
    ci_low, ci_high = means[lo_i], means[hi_i]
    p_value = min(1.0, 2.0 * n_at_or_below_zero / max(1, n_resamples))
    significant = ci_low > 0 or ci_high < 0
    return {
        "n": n,
        "delta": round(observed, 4),
        "ci95": [round(ci_low, 4), round(ci_high, 4)],
        "p_value": round(p_value, 4),
        "resampled": "poems" if groups is not None else "queries",
        "n_poems": len(groups) if groups is not None else None,
        "significant": bool(significant),
        "note": (
            "95% CI of the paired difference excludes 0 — the gap survives resampling."
            if significant
            else "95% CI spans 0 — treat this gap as noise, not an improvement."
        ),
    }


def mean_ci(
    vals: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 7,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Bootstrap CI for one metric — how much the score itself could move."""
    n = len(vals)
    if n < 2:
        return {"n": n, "mean": round(sum(vals) / n, 4) if n else None, "ci95": None}
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(n):
            total += float(vals[rng.randrange(n)])
        means.append(total / n)
    means.sort()
    lo_i = max(0, int((alpha / 2) * len(means)) - 1)
    hi_i = min(len(means) - 1, int((1 - alpha / 2) * len(means)))
    return {
        "n": n,
        "mean": round(sum(vals) / n, 4),
        "ci95": [round(means[lo_i], 4), round(means[hi_i], 4)],
    }


def rank_candidates(
    seed: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    *,
    sound_weights: Optional[Mapping[str, Any]] = None,
    rhyme_prior: Optional[Mapping[str, Any]] = None,
    sound_ranker: Optional[Mapping[str, Any]] = None,
    scansion_prior: Optional[Mapping[str, Any]] = None,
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
            query_feet=seed.get("feet"),
            candidate_feet=cand.get("feet"),
            sound_ranker=sound_ranker,
            scansion_prior=scansion_prior,
            query_line=seed,
            candidate_line=cand,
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


QUERY_SAMPLE_SEED = 20261020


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
    sound_ranker: Optional[Mapping[str, Any]] = None,
    scansion_prior: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """
    Rank every seed in qrels against the candidate pool; aggregate IR metrics.

    Gold is the desk partner, and only if that line is in the candidate pool.
    A marked partner missing from the poem file is hidden — skip, not Recall=0.
    """
    seeds = [sid for sid in qrels if sid in lines and _is_verse_line(lines[sid])]
    if len(seeds) > max_queries:
        # Not seeds[:max_queries]: that takes the first lines of the poem and
        # nothing from the rest. A fixed-seed random draw, kept in poem order.
        import random

        keep = set(random.Random(QUERY_SAMPLE_SEED).sample(seeds, max_queries))
        seeds = [sid for sid in seeds if sid in keep]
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
    # Per-seed scores keep the paired bootstrap honest (policy A vs B on same seeds).
    per_query: list[dict[str, Any]] = []
    examples: list[dict[str, Any]] = []
    strata_mrr: dict[str, list[float]] = defaultdict(list)
    rarity_mrr: dict[str, list[float]] = defaultdict(list)
    n_cand_total = 0
    n_hidden_gold = 0
    n_skipped_hidden = 0
    n_trivial_pool = 0

    for sid in seeds:
        seed = lines[sid]
        candidates = _pool_for_seed(seed, lines, pool_mode=pool_mode)
        pool_ids = {str(c.get("id") or "") for c in candidates} - {sid}
        relevant_all = set(qrels[sid])
        hidden = relevant_all - pool_ids
        n_hidden_gold += len(hidden)
        relevant = relevant_all & pool_ids
        if not relevant:
            n_skipped_hidden += 1
            continue
        n_cand_total += len(pool_ids)
        if len(pool_ids) <= 1:
            n_trivial_pool += 1
        ranked = rank_candidates(
            seed,
            candidates,
            sound_weights=sound_weights,
            rhyme_prior=rhyme_prior,
            sound_ranker=sound_ranker,
            scansion_prior=scansion_prior,
        )
        ranked_ids = [i for i, _ in ranked]
        rr = reciprocal_rank(ranked_ids, relevant)
        mrrs.append(rr)
        maps.append(average_precision(ranked_ids, relevant))
        row_k: dict[str, float] = {}
        for k in ks:
            r_k = recall_at_k(ranked_ids, relevant, k)
            per_k[k]["recall"].append(r_k)
            per_k[k]["ndcg"].append(ndcg_at_k(ranked_ids, relevant, k))
            row_k[f"Recall@{k}"] = round(r_k, 4)
        per_query.append(
            {
                "seed_id": sid,
                "poem_id": str(seed.get("poem_id") or ""),
                "MRR": round(rr, 4),
                "MAP": round(maps[-1], 4),
                **row_k,
            }
        )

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
                    "pool_size": len(pool_ids),
                    "n_hidden_gold": len(hidden),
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

    if not mrrs:
        return {
            "n_queries": 0,
            "n_seeds_seen": len(seeds),
            "n_hidden_gold": n_hidden_gold,
            "n_skipped_all_gold_hidden": n_skipped_hidden,
            "n_trivial_pool": n_trivial_pool,
            "metrics": {},
            "pool_mode": pool_mode,
            "note": (
                "Every marked partner was missing from the poem lines — "
                "not a miss, and not a Sound score."
            ),
        }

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

    n_used = len(mrrs)
    return {
        "n_queries": n_used,
        "n_seeds_seen": len(seeds),
        "n_hidden_gold": n_hidden_gold,
        "n_skipped_all_gold_hidden": n_skipped_hidden,
        "n_trivial_pool": n_trivial_pool,
        "n_candidates_mean": round(n_cand_total / max(n_used, 1), 1),
        "pool_mode": pool_mode,
        "metrics": metrics,
        "metrics_ci": {
            "MRR": mean_ci(mrrs),
            "Recall@1": mean_ci(per_k[ks[0]]["recall"]) if ks else None,
        },
        "per_query": per_query,
        "sense_strata_MRR": sense_strata,
        "rhyme_rarity_MRR": rarity_strata,
        "examples": examples,
        "authoritative": list(HEADLINE_METRICS),
        "note": (
            "Gold = marked partner in the poem's line list. Hidden partners are not "
            "misses. Recall@1 among all lines is tautological when the pool is only "
            "the marked pair — that is not a Sound exam."
        ),
    }


def compare_policies(
    pairs_train: Sequence[Mapping[str, Any]],
    pairs_test: Sequence[Mapping[str, Any]],
    *,
    calibrated_weights: Mapping[str, Any],
    all_pairs_for_index: Optional[Sequence[Mapping[str, Any]]] = None,
    corpus_lines: Optional[Sequence[Mapping[str, Any]]] = None,
    rhyme_prior: Optional[Mapping[str, Any]] = None,
    ks: Sequence[int] = DEFAULT_KS,
    pool_modes: Sequence[str] = ("same_poem",),
    sound_ranker: Optional[Mapping[str, Any]] = None,
    scansion_prior: Optional[Mapping[str, Any]] = None,
    max_queries: int = 80,
) -> dict[str, Any]:
    """
    Rank test pairs under defaults / equal / Chicago couplet / calibrated.
    Calibrated is the fitted Sound ranker when sound_ranker is set.
    corpus_lines is the poem's verse (JSONL) so unmarked lines stay in the pool.
    """
    index_src = list(all_pairs_for_index or []) + list(pairs_train) + list(pairs_test)
    lines = _merge_line_index(index_src, corpus_lines)
    qrels = qrels_from_pairs(pairs_test)

    policies = {
        "defaults": None,
        "equal": {
            "rhyme": 25,
            "internal_rhyme": 25,
            "partial_phone": 25,
            "meter": 25,
        },
        "chicago_couplet_prior": {
            "rhyme": 70,
            "internal_rhyme": 0,
            "partial_phone": 20,
            "meter": 10,
        },
        "calibrated": calibrated_weights,
    }

    by_pool: dict[str, Any] = {}
    for pool_mode in pool_modes:
        results = {}
        for name, weights in policies.items():
            use_ranker = sound_ranker if name == "calibrated" else None
            results[name] = evaluate_policy(
                qrels,
                lines,
                sound_weights=None if use_ranker else weights,
                rhyme_prior=rhyme_prior,
                ks=ks,
                pool_mode=pool_mode,
                with_sense_strata=False,
                sound_ranker=use_ranker,
                scansion_prior=scansion_prior,
                max_queries=max_queries,
            )
        by_pool[pool_mode] = {
            "policies": results,
            "headline": _headline(results),
        }

    primary = by_pool.get("same_poem") or next(iter(by_pool.values()), {})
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
        "policies": primary.get("policies"),
        "headline": primary.get("headline"),
        "corpus_headline": (by_pool.get("corpus") or {}).get("headline"),
        "primary_pool": "same_poem" if "same_poem" in by_pool else next(iter(by_pool), None),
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
    winner = rows[0]["policy"] if rows else None

    # A raw MRR lead means nothing on 12 couplets. Test calibrated vs defaults
    # (and vs the top rival) on the seeds both policies actually scored.
    def _aligned(name_a: str, name_b: str) -> tuple[list[float], list[float], list[str]]:
        pa = {r["seed_id"]: r for r in ((results.get(name_a) or {}).get("per_query") or [])}
        pb = {r["seed_id"]: r for r in ((results.get(name_b) or {}).get("per_query") or [])}
        shared = [s for s in pa if s in pb]
        return (
            [float(pa[s].get("MRR") or 0) for s in shared],
            [float(pb[s].get("MRR") or 0) for s in shared],
            [str(pa[s].get("poem_id") or "") for s in shared],
        )

    significance: dict[str, Any] = {}
    if results.get("calibrated") and results.get("defaults"):
        a, b, poems = _aligned("calibrated", "defaults")
        significance["calibrated_vs_defaults_MRR"] = paired_bootstrap(a, b, clusters=poems)
    runner_up = next((r["policy"] for r in rows if r["policy"] != winner), None)
    if winner and runner_up:
        a, b, poems = _aligned(winner, runner_up)
        significance[f"{winner}_vs_{runner_up}_MRR"] = paired_bootstrap(a, b, clusters=poems)

    top_test = significance.get(f"{winner}_vs_{runner_up}_MRR") if runner_up else None
    winner_is_real = bool((top_test or {}).get("significant"))
    return {
        "ranked_by_MRR": rows,
        "winner": winner,
        "winner_significant": winner_is_real,
        "verdict": (
            f"{winner} ranks first, and the gap over {runner_up} is larger than resampling noise."
            if winner_is_real
            else (
                f"{winner} ranks first, but its lead over {runner_up} is within resampling noise, "
                "so it should not be treated as an improvement until more partners are marked."
                if runner_up
                else "Only one mix was scored, so there is nothing to compare it with."
            )
        ),
        "significance": significance,
        "MRR_ci95": ((cal.get("metrics_ci") or {}).get("MRR") or {}).get("ci95"),
        "sense_strata_MRR": cal.get("sense_strata_MRR"),
        "rhyme_rarity_MRR": cal.get("rhyme_rarity_MRR"),
    }


def _poem_quiz_row(
    *,
    poem: str,
    test: Sequence[Mapping[str, Any]],
    mix_poems: Sequence[str],
    cmp: Mapping[str, Any],
    chime: Mapping[str, Any],
) -> dict[str, Any]:
    policies = cmp.get("policies") or {}
    cal = policies.get("calibrated") or {}
    cal_m = cal.get("metrics") or {}
    return {
        "poem_id": poem,
        "n_positives": len(test),
        "n_rhyme": sum(1 for p in test if str(p.get("feature") or "") == "rhyme"),
        "in_mix": poem in set(mix_poems),
        "n_queries": cal.get("n_queries") or 0,
        "n_pool_mean": cal.get("n_candidates_mean"),
        "n_trivial_pool": cal.get("n_trivial_pool") or 0,
        "n_hidden_gold": cal.get("n_hidden_gold") or 0,
        "n_skipped_all_gold_hidden": cal.get("n_skipped_all_gold_hidden") or 0,
        "Recall@1": cal_m.get("Recall@1"),
        "Recall@3": cal_m.get("Recall@3"),
        "tied": _slot1_tied(policies),
        "ranked_by_MRR": ((cmp.get("headline") or {}).get("ranked_by_MRR") or []),
        "chime_beats_nonrhyme": chime.get("chime_beats_nonrhyme"),
        "n_compared_to_nonrhyme": chime.get("n_compared_to_nonrhyme") or 0,
        "n_other_chimes_in_poem": chime.get("n_other_chimes_in_poem") or 0,
        "this_couplet_first_among_chimes": chime.get("this_couplet_first_among_chimes"),
        "n_only_one_chime_in_poem": chime.get("n_only_one_chime_in_poem") or 0,
        "n_hidden_partner_ids": chime.get("n_hidden_partner_ids") or 0,
    }


def run_eval_from_sound_pairs(
    sound_pairs: Sequence[Mapping[str, Any]],
    *,
    calibrated_weights: Mapping[str, Any],
    test_ratio: float = 0.2,
    seed: int = 42,
    chicago_prior_pairs: Optional[Sequence[Mapping[str, Any]]] = None,
    rhyme_prior: Optional[Mapping[str, Any]] = None,
    sound_ranker: Optional[Mapping[str, Any]] = None,
    corpus_lines: Optional[Sequence[Mapping[str, Any]]] = None,
    scansion_prior: Optional[Mapping[str, Any]] = None,
    leave_one_out: bool = False,
    loo_max_queries: int = 200,
) -> dict[str, Any]:
    """
    Score each poem against every verse line in that poem (JSONL), not only
    marked pair sides. Hidden marked partners are not misses.
    """
    records = list(corpus_lines or [])
    positives = [p for p in sound_pairs if p.get("pair_type") == "positive"]
    mix_pairs, mix_poems, quiz_only = positives_for_sound_mix(positives)
    by_poem: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in positives:
        row = dict(p)
        row["poem_id"] = poem_id_of(row)
        by_poem[row["poem_id"]].append(row)
    poems = sorted(by_poem)

    def _exam(poem: str, test: Sequence[Mapping[str, Any]], cmp: Mapping[str, Any]):
        lines = _merge_line_index(test, records)
        return rhyme_chime_exam(
            qrels_from_pairs(test),
            lines,
            poem_id=poem,
            sound_weights=None if sound_ranker else calibrated_weights,
            sound_ranker=sound_ranker,
            scansion_prior=scansion_prior,
        )

    if len(poems) < 2:
        train, test, split_name = split_positive_pairs(
            positives, test_ratio=test_ratio, seed=seed
        )
        comparison = compare_policies(
            train,
            test,
            calibrated_weights=calibrated_weights,
            all_pairs_for_index=positives,
            corpus_lines=records,
            rhyme_prior=rhyme_prior,
            pool_modes=("same_poem",),
            sound_ranker=sound_ranker,
            scansion_prior=scansion_prior,
        )
        pid = poems[0] if poems else "unknown"
        chime = _exam(pid, test, comparison)
        comparison["split"]["policy"] = split_name
        comparison["split"]["test_ratio"] = test_ratio
        comparison["split"]["mix_from"] = mix_poems or poems
        comparison["split"]["quiz_only"] = quiz_only
        comparison["chicago_prior_pairs"] = len(chicago_prior_pairs or [])
        comparison["by_poem"] = [
            _poem_quiz_row(
                poem=pid,
                test=test,
                mix_poems=mix_poems or poems,
                cmp=comparison,
                chime=chime,
            )
        ]
        return comparison

    by_poem_rows: list[dict[str, Any]] = []
    cmps: dict[str, dict[str, Any]] = {}
    for poem in poems:
        test = by_poem[poem]
        cmp = compare_policies(
            mix_pairs or positives,
            test,
            calibrated_weights=calibrated_weights,
            all_pairs_for_index=test,
            corpus_lines=records,
            rhyme_prior=rhyme_prior,
            pool_modes=("same_poem",),
            sound_ranker=sound_ranker,
            scansion_prior=scansion_prior,
        )
        cmps[poem] = cmp
        chime = _exam(poem, test, cmp)
        by_poem_rows.append(
            _poem_quiz_row(
                poem=poem,
                test=test,
                mix_poems=mix_poems,
                cmp=cmp,
                chime=chime,
            )
        )

    mix_rows = [r for r in by_poem_rows if r.get("in_mix")]
    pick_from = mix_rows or by_poem_rows
    primary = max(
        pick_from,
        key=lambda r: (int(r.get("n_rhyme") or 0), int(r.get("n_queries") or 0)),
    )
    primary_poem = str(primary.get("poem_id") or "")
    primary_cmp = cmps[primary_poem]

    out = dict(primary_cmp)
    out["split"] = {
        **(out.get("split") or {}),
        "policy": "per_poem",
        "test_ratio": test_ratio,
        "mix_from": mix_poems,
        "quiz_only": quiz_only,
        "primary_poem": primary_poem,
    }
    out["by_poem"] = by_poem_rows
    out["chicago_prior_pairs"] = len(chicago_prior_pairs or [])
    if leave_one_out:
        try:
            out["leave_one_poem_out"] = leave_one_poem_out(
                sound_pairs,
                corpus_lines=records,
                rhyme_prior=rhyme_prior,
                scansion_prior=scansion_prior,
                max_queries=loo_max_queries,
            )
        except Exception as e:  # the main quiz is still worth keeping
            out["leave_one_poem_out"] = {"ok": False, "error": str(e)}
    return out


LOO_POLICIES = ("defaults", "equal", "chicago_couplet_prior", "calibrated")
LOO_COMPARISONS = (
    ("calibrated", "equal"),
    ("calibrated", "defaults"),
    ("equal", "defaults"),
    ("chicago_couplet_prior", "defaults"),
)


def leave_one_poem_out(
    sound_pairs: Sequence[Mapping[str, Any]],
    *,
    corpus_lines: Optional[Sequence[Mapping[str, Any]]] = None,
    rhyme_prior: Optional[Mapping[str, Any]] = None,
    scansion_prior: Optional[Mapping[str, Any]] = None,
    max_queries: int = 200,
    ks: Sequence[int] = DEFAULT_KS,
) -> dict[str, Any]:
    """
    Hold out each mix poem in turn; fit the calibrated policy on the others.

    Uses only the gold already marked. The live Sound tool is the ridge
    ranker, so each fold refits ridge WITHOUT the test poem. The other three
    policies have nothing to fit and are scored on the same queries.

    The interval resamples poems (one block per poem), so it is as wide as
    the number of poems allows. With six poems that is wide, and it should be.
    """
    from training.round import calibrate_sound_weights
    from training.sound_ranker import display_weights

    positives = [p for p in sound_pairs if p.get("pair_type") == "positive"]
    mix_pairs, mix_poems, _ = positives_for_sound_mix(positives)
    by_poem: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in mix_pairs:
        row = dict(p)
        row["poem_id"] = poem_id_of(row)
        by_poem[row["poem_id"]].append(row)
    records = list(corpus_lines or [])

    poem_rows: list[dict[str, Any]] = []
    # (poem, seed) -> policy -> MRR, so every policy is compared on the same query
    pooled: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for poem in sorted(by_poem):
        test = by_poem[poem]
        train = [r for q, rows in by_poem.items() if q != poem for r in rows]
        if not train or not test:
            continue
        weights = calibrate_sound_weights(train)
        ranker = None
        try:
            contrasts = build_sound_contrast_matrix(
                train, scansion_prior=scansion_prior
            )
            ranker = fit_ridge_sound_ranker_from_contrasts(
                contrasts,
                alpha=100.0,
                scheme="unweighted",
            )
            if ranker:
                weights = display_weights(ranker)
        except Exception:
            ranker = None
        cmp = compare_policies(
            train,
            test,
            calibrated_weights=weights,
            all_pairs_for_index=test,
            corpus_lines=records,
            rhyme_prior=rhyme_prior,
            pool_modes=("same_poem",),
            sound_ranker=ranker,
            scansion_prior=scansion_prior,
            ks=ks,
            max_queries=max_queries,
        )
        results = cmp.get("policies") or {}
        row: dict[str, Any] = {
            "poem_id": poem,
            "n_train_positives": len(train),
            "n_test_positives": len(test),
            "n_queries": (results.get("calibrated") or {}).get("n_queries", 0),
            "ranker_fitted": bool(ranker),
            "calibrated_weights": weights,
            "policies": {},
        }
        for name in LOO_POLICIES:
            block = results.get(name) or {}
            m = block.get("metrics") or {}
            row["policies"][name] = {
                "MRR": m.get("MRR"),
                "Recall@1": m.get("Recall@1"),
                "Recall@3": m.get("Recall@3"),
            }
            for q in block.get("per_query") or []:
                pooled[(poem, str(q.get("seed_id")))][name] = float(q.get("MRR") or 0.0)
        poem_rows.append(row)

    complete = {
        key: vals
        for key, vals in pooled.items()
        if all(name in vals for name in LOO_POLICIES)
    }
    keys = sorted(complete)
    clusters = [k[0] for k in keys]
    series = {name: [complete[k][name] for k in keys] for name in LOO_POLICIES}

    summary: dict[str, Any] = {}
    for name in LOO_POLICIES:
        poem_means = [
            r["policies"][name]["MRR"]
            for r in poem_rows
            if r["policies"][name]["MRR"] is not None
        ]
        summary[name] = {
            "MRR_pooled_queries": (
                round(sum(series[name]) / len(series[name]), 4) if keys else None
            ),
            "MRR_mean_of_poems": (
                round(sum(poem_means) / len(poem_means), 4) if poem_means else None
            ),
            "poems_best": sum(
                1
                for r in poem_rows
                if r["policies"][name]["MRR"] is not None
                and r["policies"][name]["MRR"]
                >= max(
                    (v["MRR"] or 0.0) for v in r["policies"].values()
                )
            ),
        }

    tests: dict[str, Any] = {}
    for a, b in LOO_COMPARISONS:
        if keys:
            tests[f"{a}_vs_{b}_MRR"] = paired_bootstrap(
                series[a], series[b], clusters=clusters
            )
    return {
        "ok": bool(poem_rows),
        "method": (
            "Leave one poem out: each mix poem is the test set once; the live ridge "
            "ranker is refit on the other poems only. Same gold as the ordinary quiz, "
            "no new marking."
        ),
        "n_poems": len(poem_rows),
        "n_queries": len(keys),
        "max_queries_per_poem": max_queries,
        "by_poem": poem_rows,
        "summary": summary,
        "significance": tests,
    }


# ---------------------------------------------------------------------------
# Leave-one-poem-out Ridge (Sound feature channels)
# ---------------------------------------------------------------------------

ADDISON_POEM_ID = "addison_campaign"
# Non-Addison club verse in the Sound mix (macro “Scriblerian-k”).
SCRIBLERIAN_POEM_IDS = (
    "pope_rol",
    "gay_shep_monday",
    "gay_shep_prol",
    "swift_shower",
    "pope_eoc",
    "epistle_arbuthnot",
)
RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)
RIDGE_SCHEMES = ("unweighted", "poem_balanced", "scriblerian_emphasized")
RIDGE_METRIC_KEYS = (
    "MRR",
    "Recall@1",
    "Recall@3",
    "Recall@5",
    "nDCG@5",
    "MAP",
)


def _policy_metric_block(block: Mapping[str, Any]) -> dict[str, Any]:
    m = (block or {}).get("metrics") or {}
    return {k: m.get(k) for k in RIDGE_METRIC_KEYS}


def _sound_corpus_lines(
    records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Line folds: drop link rows and anything without poem_id.

    Stamps ``enjambment=True`` on lines that open an enjambment desk link
    (annotated.jsonl stores joins as links, not line flags).
    """
    enjamb_from: set[str] = set()
    for r in records:
        if str(r.get("record_type") or "") != "link":
            continue
        if "enjamb" not in str(r.get("type") or "").lower():
            continue
        spans = r.get("spans") or []
        if not spans:
            continue
        lid = str((spans[0] or {}).get("line_id") or "")
        if lid:
            enjamb_from.add(lid)
    out: list[dict[str, Any]] = []
    for r in records:
        if str(r.get("record_type") or "") == "link":
            continue
        if not r.get("poem_id"):
            continue
        row = dict(r)
        if not row.get("kind"):
            row["kind"] = "verse"
        if str(row.get("id") or "") in enjamb_from:
            row["enjambment"] = True
        out.append(row)
    return out


def _ridge_pair_weights(
    poem_ids: Sequence[str],
    *,
    scheme: str,
    addison_scale: float = 0.35,
) -> list[float]:
    """
    Per-contrast weights from the positive pair's poem.

    unweighted: 1
    poem_balanced: 1 / n_pairs(poem) so each poem's total mass is 1
    scriblerian_emphasized: poem_balanced, then multiply Addison by addison_scale
    """
    counts: dict[str, int] = defaultdict(int)
    for p in poem_ids:
        counts[p] += 1
    weights: list[float] = []
    for p in poem_ids:
        n = max(counts.get(p, 1), 1)
        if scheme == "unweighted":
            w = 1.0
        else:
            w = 1.0 / float(n)
            if scheme == "scriblerian_emphasized" and p == ADDISON_POEM_ID:
                w *= float(addison_scale)
        weights.append(w)
    return weights


def _feature_vec_for_keys(
    parts: Mapping[str, Any], keys: Sequence[str]
) -> Any:
    import numpy as np

    return np.array([float(parts.get(k) or 0.0) for k in keys], dtype=np.float64)


def drop_contrast_feature(
    contrasts: Mapping[str, Any], *, drop: str = "end_rhyme"
) -> Optional[dict[str, Any]]:
    """Copy a contrast matrix with one channel removed (rhyme-out ablation)."""
    import numpy as np

    keys = list(contrasts.get("feature_keys") or [])
    if drop not in keys:
        return dict(contrasts)
    idx = keys.index(drop)
    X = contrasts.get("X")
    if X is None:
        return None
    keep = [i for i in range(len(keys)) if i != idx]
    return {
        **dict(contrasts),
        "X": np.asarray(X)[:, keep],
        "feature_keys": [keys[i] for i in keep],
        "dropped_feature": drop,
    }


def build_sound_contrast_matrix(
    positives: Sequence[Mapping[str, Any]],
    *,
    seed: int = 0,
    neg_k: int = 3,
    scansion_prior: Optional[Mapping[str, Any]] = None,
    feature_keys: Optional[Sequence[str]] = None,
) -> Optional[dict[str, Any]]:
    """
    Pairwise feature deltas (gold partner − same-poem non-partner) for Ridge.

    Reuses the active CMU / return_parts channels from ``training.sound_ranker``.
    """
    import random

    from training.sound_ranker import FEATURE_KEYS

    keys = list(feature_keys) if feature_keys is not None else list(FEATURE_KEYS)

    pos_rows: list[dict[str, Any]] = []
    by_poem: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_line: set[str] = set()
    feature_counts: dict[str, int] = defaultdict(int)
    for p in positives:
        if p.get("pair_type") and p.get("pair_type") != "positive":
            continue
        a = dict(p.get("a") or {})
        b = dict(p.get("b") or {})
        if not str(a.get("text") or "").strip() or not str(b.get("text") or "").strip():
            continue
        poem = poem_id_of(p)
        row = {**dict(p), "a": a, "b": b, "poem_id": poem}
        pos_rows.append(row)
        feature_counts[str(p.get("feature") or "") or "unknown"] += 1
        for side in (a, b):
            lid = str(side.get("id") or "")
            if lid and lid not in seen_line:
                seen_line.add(lid)
                by_poem[poem].append(side)

    if len(pos_rows) < 4:
        return None

    cache: dict[str, dict[str, Any]] = {}

    def analysis(side: Mapping[str, Any]) -> dict[str, Any]:
        key = str(side.get("id") or "") or str(side.get("text") or "")[:120]
        if key not in cache:
            text = str(side.get("text") or "")
            cache[key] = prosody_analyzer.analyze_prosody(
                text, include_phoneme_sequence=True
            )
        return cache[key]

    def parts_for(seed_side: Mapping[str, Any], cand: Mapping[str, Any]) -> dict[str, Any]:
        q = analysis(seed_side)
        got = prosody_analyzer.phonetic_similarity(
            q,
            str(cand.get("text") or ""),
            candidate_stress_notation=cand.get("stress_notation"),
            candidate_meter=cand.get("meter"),
            poetic=True,
            query_feet=seed_side.get("feet"),
            candidate_feet=cand.get("feet"),
            scansion_prior=scansion_prior,
            return_parts=True,
            query_line=seed_side,
            candidate_line=cand,
        )
        return got if isinstance(got, dict) else {}

    rng = random.Random(seed)
    deltas: list[Any] = []
    delta_poems: list[str] = []
    for p in pos_rows:
        a, b = p["a"], p["b"]
        pool = [
            row
            for row in by_poem.get(p["poem_id"], [])
            if str(row.get("id") or "")
            not in {str(a.get("id") or ""), str(b.get("id") or "")}
        ]
        if not pool:
            continue
        negs = rng.sample(pool, k=min(neg_k, len(pool)))
        try:
            fp = _feature_vec_for_keys(parts_for(a, b), keys)
            fp_ba = _feature_vec_for_keys(parts_for(b, a), keys)
        except Exception:
            continue
        for n in negs:
            try:
                fn = _feature_vec_for_keys(parts_for(a, n), keys)
                fn_b = _feature_vec_for_keys(parts_for(b, n), keys)
            except Exception:
                continue
            deltas.append(fp - fn)
            delta_poems.append(p["poem_id"])
            deltas.append(fp_ba - fn_b)
            delta_poems.append(p["poem_id"])

    if len(deltas) < 8:
        return None

    import numpy as np

    return {
        "X": np.stack(deltas),
        "poem_ids": list(delta_poems),
        "feature_keys": list(keys),
        "n_pairs": len(pos_rows),
        "n_contrasts": len(deltas),
        "feature_counts": dict(feature_counts),
        "pairs_by_poem": {
            poem: sum(1 for r in pos_rows if r["poem_id"] == poem)
            for poem in sorted({r["poem_id"] for r in pos_rows})
        },
    }


def fit_ridge_sound_ranker_from_contrasts(
    contrasts: Mapping[str, Any],
    *,
    alpha: float,
    scheme: str,
    addison_scale: float = 0.35,
) -> Optional[dict[str, Any]]:
    """Closed-form weighted Ridge on cached pairwise deltas → sound_ranker dict."""
    import numpy as np

    X = contrasts.get("X")
    poem_ids = list(contrasts.get("poem_ids") or [])
    keys = list(contrasts.get("feature_keys") or [])
    if X is None or not keys or len(poem_ids) != len(X):
        return None
    sw = np.asarray(
        _ridge_pair_weights(poem_ids, scheme=scheme, addison_scale=addison_scale),
        dtype=np.float64,
    )
    if float(sw.sum()) <= 0:
        return None
    y = np.ones(len(X), dtype=np.float64)
    # β = (X'WX + αI)^{-1} X'Wy
    wx = X * sw[:, None]
    xtwx = X.T @ wx
    dim = xtwx.shape[0]
    xtwy = X.T @ (sw * y)
    reg = float(alpha) * np.eye(dim)
    try:
        w = np.linalg.solve(xtwx + reg, xtwy)
    except np.linalg.LinAlgError:
        w = np.linalg.lstsq(xtwx + reg, xtwy, rcond=None)[0]
    return {
        "kind": "linear",
        "channel": "sound",
        "fit": "ridge",
        "feature_keys": keys,
        "weights": {k: round(float(w[i]), 6) for i, k in enumerate(keys)},
        "bias": 0.0,
        "alpha": float(alpha),
        "scheme": scheme,
        "addison_scale": float(addison_scale) if scheme == "scriblerian_emphasized" else None,
        "n_pairs": contrasts.get("n_pairs"),
        "n_contrasts": contrasts.get("n_contrasts"),
        "sample_weight_sum": round(float(sw.sum()), 4),
        "note": (
            "L2 Ridge on CMU/Line-Tape feature deltas (pos−neg). "
            "Scored via phonetic_similarity sound_ranker path."
        ),
    }


def _macro_mean(rows: Sequence[Mapping[str, Any]], key: str) -> Optional[float]:
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    if not vals:
        return None
    return round(sum(vals) / len(vals), 4)


def _pooled_from_per_query(
    per_query: Sequence[Mapping[str, Any]], key: str
) -> Optional[float]:
    vals = [float(q.get(key) or 0.0) for q in per_query]
    if not vals:
        return None
    return round(sum(vals) / len(vals), 4)


def _zero_mix_rhyme(weights: Mapping[str, Any]) -> dict[str, int]:
    """Force Mix-bar rhyme to 0 and renormalize the other three bars to 100."""
    w = {
        "rhyme": 0,
        "internal_rhyme": int(weights.get("internal_rhyme") or 0),
        "partial_phone": int(weights.get("partial_phone") or 0),
        "meter": int(weights.get("meter") or 0),
    }
    s = w["internal_rhyme"] + w["partial_phone"] + w["meter"]
    if s <= 0:
        return {"rhyme": 0, "internal_rhyme": 34, "partial_phone": 33, "meter": 33}
    return {
        "rhyme": 0,
        "internal_rhyme": int(round(100 * w["internal_rhyme"] / s)),
        "partial_phone": int(round(100 * w["partial_phone"] / s)),
        "meter": int(round(100 * w["meter"] / s)),
    }


def _mask_ranker_end_rhyme(ranker: Mapping[str, Any]) -> dict[str, Any]:
    """Drop ``end_rhyme`` from a fitted sound_ranker pack (rhyme-out ablation)."""
    return _mask_ranker_features(ranker, drop=("end_rhyme",), flag="end_rhyme_ablated")


def _mask_ranker_features(
    ranker: Mapping[str, Any],
    *,
    drop: Sequence[str],
    flag: str = "features_ablated",
) -> dict[str, Any]:
    """Drop named channels from a fitted sound_ranker pack."""
    out = dict(ranker)
    drop_set = {str(k) for k in drop if str(k).strip()}
    weights = dict(out.get("weights") or {})
    keys = [
        k
        for k in (out.get("feature_keys") or list(weights))
        if k not in drop_set
    ]
    out["feature_keys"] = keys
    out["weights"] = {k: float(weights.get(k) or 0.0) for k in keys}
    out[flag] = sorted(drop_set)
    return out


def leave_one_poem_out_ridge(
    sound_pairs: Sequence[Mapping[str, Any]],
    *,
    corpus_lines: Optional[Sequence[Mapping[str, Any]]] = None,
    rhyme_prior: Optional[Mapping[str, Any]] = None,
    scansion_prior: Optional[Mapping[str, Any]] = None,
    max_queries: int = 200,
    alphas: Sequence[float] = RIDGE_ALPHAS,
    schemes: Sequence[str] = RIDGE_SCHEMES,
    addison_scale: float = 0.35,
    ks: Sequence[int] = DEFAULT_KS,
    seed: int = 0,
    exclude_end_rhyme: bool = False,
    exclude_feature_keys: Optional[Sequence[str]] = None,
    eval_exclude_pair_features: Optional[Sequence[str]] = None,
    mode_label: str = "rhyme-in",
    include_baselines: bool = True,
    include_feature_slices: bool = True,
) -> dict[str, Any]:
    """
    Leave-one-poem-out Ridge over Sound feature channels (one fold per poem).

    Also scores Defaults and Calibrated (count-blend + logistic ranker when it
    fits) on the same held-out queries for a side-by-side report.

    ``exclude_end_rhyme``: drop ``end_rhyme`` from Ridge features / mask it on
    calibrated rankers / zero Mix-bar rhyme on weight policies (rhyme-out).
    ``exclude_feature_keys``: additional ``return_parts`` channels to drop from
    Ridge / calibrated rankers (e.g. ``internal_rhyme`` leave-one-feature-out).
    ``eval_exclude_pair_features``: omit those gold ``feature`` labels from the
    held-out qrels (rhyme-out uses ``("rhyme",)``).
    ``include_baselines`` / ``include_feature_slices``: set False for fast LOFO
    prune passes (Ridge-only; skips Defaults/Calibrated and per-feature slices).
    """
    from training.round import calibrate_sound_weights
    from training.sound_ranker import FEATURE_KEYS, display_weights, fit_sound_ranker

    exclude_feats = {
        str(f).strip().lower()
        for f in (eval_exclude_pair_features or [])
        if str(f).strip()
    }
    drop_keys = [
        str(k).strip()
        for k in (exclude_feature_keys or [])
        if str(k).strip()
    ]
    if exclude_end_rhyme and "end_rhyme" not in drop_keys:
        drop_keys = ["end_rhyme", *drop_keys]

    positives = [p for p in sound_pairs if p.get("pair_type") == "positive"]
    mix_pairs, mix_poems, _ = positives_for_sound_mix(positives)
    by_poem: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in mix_pairs:
        row = dict(p)
        row["poem_id"] = poem_id_of(row)
        by_poem[row["poem_id"]].append(row)
    records = _sound_corpus_lines(list(corpus_lines or []))

    fold_rows: list[dict[str, Any]] = []
    # Collect per-query MRR for pooled; per-poem metrics for macro
    ridge_cells: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    baseline_cells: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ridge_weights_by_fold: dict[str, Any] = {}
    slice_cells: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )

    import time as _time

    poems_sorted = sorted(by_poem)
    n_folds = len(poems_sorted)
    for fold_i, poem in enumerate(poems_sorted, start=1):
        _fold_t0 = _time.time()
        print(
            f"  [{mode_label}] fold {fold_i}/{n_folds}: hold-out `{poem}` …",
            flush=True,
        )
        test_all = by_poem[poem]
        test = [
            r
            for r in test_all
            if str(r.get("feature") or "").strip().lower() not in exclude_feats
        ]
        train = [r for q, rows in by_poem.items() if q != poem for r in rows]
        if not train or not test:
            continue
        contrasts = build_sound_contrast_matrix(
            train, seed=seed, scansion_prior=scansion_prior
        )
        if contrasts is not None:
            for dk in drop_keys:
                contrasts = drop_contrast_feature(contrasts, drop=dk)
                if contrasts is None:
                    break
        fold: dict[str, Any] = {
            "poem_id": poem,
            "n_train_positives": len(train),
            "n_test_positives": len(test),
            "n_test_positives_before_filter": len(test_all),
            "scriblerian_held_out": poem in SCRIBLERIAN_POEM_IDS,
            "feature_counts_train": (contrasts or {}).get("feature_counts"),
            "pairs_by_poem_train": (contrasts or {}).get("pairs_by_poem"),
            "baselines": {},
            "ridge": {},
            "feature_slices": {},
        }

        # Defaults + calibrated on the same held-out poem (skip equal/chicago).
        lines_idx = _merge_line_index(test, records)
        qrels = qrels_from_pairs(test)
        if include_baselines:
            cal_weights = calibrate_sound_weights(train)
            cal_ranker = None
            try:
                cal_ranker = fit_sound_ranker(train, scansion_prior=scansion_prior)
                if cal_ranker:
                    cal_weights = display_weights(cal_ranker)
            except Exception:
                cal_ranker = None
            if drop_keys and cal_ranker:
                cal_ranker = _mask_ranker_features(cal_ranker, drop=drop_keys)
                cal_weights = display_weights(cal_ranker)
            if exclude_end_rhyme:
                cal_weights = _zero_mix_rhyme(cal_weights)
            default_weights = (
                _zero_mix_rhyme(
                    {
                        "rhyme": 25,
                        "internal_rhyme": 25,
                        "partial_phone": 25,
                        "meter": 25,
                    }
                )
                if exclude_end_rhyme
                else None
            )
            if drop_keys and "internal_rhyme" in drop_keys and default_weights is None:
                # Leave-one-feature-out on Mix bar: zero internal, renormalize others.
                default_weights = {
                    "rhyme": 34,
                    "internal_rhyme": 0,
                    "partial_phone": 33,
                    "meter": 33,
                }
            base_runs = {
                "defaults": evaluate_policy(
                    qrels,
                    lines_idx,
                    sound_weights=default_weights,
                    rhyme_prior=rhyme_prior,
                    ks=ks,
                    pool_mode="same_poem",
                    with_sense_strata=False,
                    scansion_prior=scansion_prior,
                    max_queries=max_queries,
                ),
                "calibrated": evaluate_policy(
                    qrels,
                    lines_idx,
                    sound_weights=None if cal_ranker else cal_weights,
                    sound_ranker=cal_ranker,
                    rhyme_prior=rhyme_prior,
                    ks=ks,
                    pool_mode="same_poem",
                    with_sense_strata=False,
                    scansion_prior=scansion_prior,
                    max_queries=max_queries,
                ),
            }
            for name, block in base_runs.items():
                metrics = _policy_metric_block(block)
                fold["baselines"][name] = {
                    **metrics,
                    "n_queries": block.get("n_queries"),
                    "calibrated_weights": cal_weights if name == "calibrated" else None,
                    "ranker_fitted": bool(cal_ranker) if name == "calibrated" else False,
                }
                baseline_cells[name].append(
                    {
                        "poem_id": poem,
                        **metrics,
                        "n_queries": block.get("n_queries") or 0,
                        "per_query": block.get("per_query") or [],
                    }
                )

        if contrasts is None:
            fold["ridge_error"] = "insufficient_contrasts"
            fold_rows.append(fold)
            continue

        for scheme in schemes:
            fold["ridge"][scheme] = {}
            for alpha in alphas:
                ranker = fit_ridge_sound_ranker_from_contrasts(
                    contrasts,
                    alpha=float(alpha),
                    scheme=scheme,
                    addison_scale=addison_scale,
                )
                if not ranker:
                    continue
                ev = evaluate_policy(
                    qrels,
                    lines_idx,
                    sound_ranker=ranker,
                    rhyme_prior=rhyme_prior,
                    ks=ks,
                    pool_mode="same_poem",
                    with_sense_strata=False,
                    scansion_prior=scansion_prior,
                    max_queries=max_queries,
                )
                metrics = _policy_metric_block(ev)
                cell = {
                    "poem_id": poem,
                    "alpha": float(alpha),
                    "scheme": scheme,
                    **metrics,
                    "n_queries": ev.get("n_queries") or 0,
                    "weights": ranker.get("weights"),
                    "display_weights": __import__(
                        "training.sound_ranker", fromlist=["display_weights"]
                    ).display_weights(ranker),
                    "per_query": ev.get("per_query") or [],
                }
                fold["ridge"][scheme][str(alpha)] = {
                    k: cell[k]
                    for k in (
                        *RIDGE_METRIC_KEYS,
                        "n_queries",
                        "weights",
                        "display_weights",
                    )
                }
                ridge_cells[(scheme, float(alpha))].append(cell)
                ridge_weights_by_fold.setdefault(poem, {}).setdefault(scheme, {})[
                    str(alpha)
                ] = {
                    "weights": ranker.get("weights"),
                    "display_weights": cell["display_weights"],
                    "n_contrasts": ranker.get("n_contrasts"),
                    "sample_weight_sum": ranker.get("sample_weight_sum"),
                }
        fold_rows.append(fold)
        print(
            f"  [{mode_label}] fold {fold_i}/{n_folds}: `{poem}` done "
            f"in {_time.time() - _fold_t0:.0f}s",
            flush=True,
        )

    def _aggregate(cells: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        scribs = [c for c in cells if c.get("poem_id") in SCRIBLERIAN_POEM_IDS]
        all6 = list(cells)
        pooled_q = [q for c in cells for q in (c.get("per_query") or [])]

        def block(subset: Sequence[Mapping[str, Any]], queries: Sequence[Mapping[str, Any]]):
            return {
                "MRR_macro": _macro_mean(subset, "MRR"),
                "Sound@1_macro": _macro_mean(subset, "Recall@1"),
                "Sound@3_macro": _macro_mean(subset, "Recall@3"),
                "Sound@5_macro": _macro_mean(subset, "Recall@5"),
                "nDCG@5_macro": _macro_mean(subset, "nDCG@5"),
                "MRR_pooled": _pooled_from_per_query(queries, "MRR"),
                "Sound@1_pooled": _pooled_from_per_query(queries, "Recall@1"),
                "Sound@3_pooled": _pooled_from_per_query(queries, "Recall@3"),
                "Sound@5_pooled": _pooled_from_per_query(queries, "Recall@5"),
                "n_poems": len(subset),
                "n_queries": len(queries),
            }

        scribs_q = [q for c in scribs for q in (c.get("per_query") or [])]
        return {
            "scriblerian_5": block(scribs, scribs_q),
            "all_6": block(all6, pooled_q),
            "per_poem": [
                {
                    "poem_id": c.get("poem_id"),
                    **{k: c.get(k) for k in RIDGE_METRIC_KEYS},
                    "n_queries": c.get("n_queries"),
                }
                for c in sorted(cells, key=lambda r: str(r.get("poem_id") or ""))
            ],
        }

    baselines_summary = {
        name: _aggregate(rows) for name, rows in baseline_cells.items()
    }
    ridge_grid: dict[str, Any] = {}
    best_by_scheme: dict[str, Any] = {}
    for scheme in schemes:
        ridge_grid[scheme] = {}
        best = None
        for alpha in alphas:
            cells = ridge_cells.get((scheme, float(alpha))) or []
            if not cells:
                continue
            agg = _aggregate(cells)
            # Mean learned weights across folds (for the report)
            weight_rows = [c.get("weights") or {} for c in cells]
            keys = sorted({k for w in weight_rows for k in w})
            mean_w = {
                k: round(
                    sum(float(w.get(k) or 0.0) for w in weight_rows) / len(weight_rows),
                    6,
                )
                for k in keys
            }
            entry = {
                "alpha": float(alpha),
                **agg,
                "mean_feature_weights": mean_w,
            }
            ridge_grid[scheme][str(alpha)] = entry
            score = (agg.get("scriblerian_5") or {}).get("MRR_macro")
            if score is None:
                score = (agg.get("all_6") or {}).get("MRR_macro") or -1.0
            if best is None or float(score) > float(best["score"]):
                best = {
                    "score": float(score),
                    "alpha": float(alpha),
                    "entry": entry,
                    "mean_feature_weights": mean_w,
                    "mean_display_weights": {
                        k: round(
                            sum(
                                float((c.get("display_weights") or {}).get(k) or 0.0)
                                for c in cells
                            )
                            / len(cells),
                            2,
                        )
                        for k in ("rhyme", "internal_rhyme", "partial_phone", "meter")
                    },
                }
        if best:
            best_by_scheme[scheme] = {
                "alpha": best["alpha"],
                "selection": "max Scriblerian-5 macro MRR across alphas",
                "mean_feature_weights": best["mean_feature_weights"],
                "mean_display_weights": best["mean_display_weights"],
                "scriblerian_5": best["entry"]["scriblerian_5"],
                "all_6": best["entry"]["all_6"],
                "per_poem": best["entry"]["per_poem"],
            }

    # Global feature counts on all mix positives (for internal_rhyme scarcity note)
    global_feat: dict[str, int] = defaultdict(int)
    for p in mix_pairs:
        global_feat[str(p.get("feature") or "") or "unknown"] += 1

    # Per-feature held-out slices (internal_rhyme / partial_phone / meter).
    # Uses Defaults + Calibrated + best unweighted Ridge when present.
    slice_features = ("internal_rhyme", "partial_phone", "meter")
    primary_scheme = "unweighted" if "unweighted" in best_by_scheme else (
        next(iter(best_by_scheme), None)
    )
    primary_alpha = (
        (best_by_scheme.get(primary_scheme) or {}).get("alpha")
        if primary_scheme
        else None
    )
    if not include_feature_slices:
        poems_for_slices: list[str] = []
    else:
        poems_for_slices = sorted(by_poem)
    for poem in poems_for_slices:
        train = [r for q, rows in by_poem.items() if q != poem for r in rows]
        test_all = [
            r
            for r in by_poem[poem]
            if str(r.get("feature") or "").strip().lower() not in exclude_feats
        ]
        if not train or not test_all:
            continue
        cal_weights = calibrate_sound_weights(train)
        cal_ranker = None
        try:
            cal_ranker = fit_sound_ranker(train, scansion_prior=scansion_prior)
            if cal_ranker:
                cal_weights = display_weights(cal_ranker)
        except Exception:
            cal_ranker = None
        if drop_keys and cal_ranker:
            cal_ranker = _mask_ranker_features(cal_ranker, drop=drop_keys)
            cal_weights = display_weights(cal_ranker)
        if exclude_end_rhyme:
            cal_weights = _zero_mix_rhyme(cal_weights)
        default_weights = (
            _zero_mix_rhyme(
                {
                    "rhyme": 25,
                    "internal_rhyme": 25,
                    "partial_phone": 25,
                    "meter": 25,
                }
            )
            if exclude_end_rhyme
            else None
        )
        if drop_keys and "internal_rhyme" in drop_keys and default_weights is None:
            default_weights = {
                "rhyme": 34,
                "internal_rhyme": 0,
                "partial_phone": 33,
                "meter": 33,
            }
        ridge_pack = None
        if primary_scheme and primary_alpha is not None:
            w = (
                (ridge_weights_by_fold.get(poem) or {})
                .get(primary_scheme, {})
                .get(str(float(primary_alpha)))
                or (ridge_weights_by_fold.get(poem) or {})
                .get(primary_scheme, {})
                .get(str(primary_alpha))
            )
            if w and w.get("weights"):
                keys = list(w["weights"])
                ridge_pack = {
                    "kind": "linear",
                    "channel": "sound",
                    "fit": "ridge",
                    "feature_keys": keys,
                    "weights": w["weights"],
                    "bias": 0.0,
                }
        for feat in slice_features:
            subset = [
                r
                for r in test_all
                if str(r.get("feature") or "").strip().lower() == feat
            ]
            if not subset:
                slice_cells[feat]["defaults"].append(
                    {"poem_id": poem, "MRR": None, "Recall@5": None, "n_queries": 0}
                )
                continue
            lines_idx = _merge_line_index(subset, records)
            qrels = qrels_from_pairs(subset)
            slice_runs = {
                "defaults": evaluate_policy(
                    qrels,
                    lines_idx,
                    sound_weights=default_weights,
                    rhyme_prior=rhyme_prior,
                    ks=ks,
                    pool_mode="same_poem",
                    with_sense_strata=False,
                    scansion_prior=scansion_prior,
                    max_queries=max_queries,
                ),
                "calibrated": evaluate_policy(
                    qrels,
                    lines_idx,
                    sound_weights=None if cal_ranker else cal_weights,
                    sound_ranker=cal_ranker,
                    rhyme_prior=rhyme_prior,
                    ks=ks,
                    pool_mode="same_poem",
                    with_sense_strata=False,
                    scansion_prior=scansion_prior,
                    max_queries=max_queries,
                ),
            }
            if ridge_pack:
                slice_runs["ridge"] = evaluate_policy(
                    qrels,
                    lines_idx,
                    sound_ranker=ridge_pack,
                    rhyme_prior=rhyme_prior,
                    ks=ks,
                    pool_mode="same_poem",
                    with_sense_strata=False,
                    scansion_prior=scansion_prior,
                    max_queries=max_queries,
                )
            for pol, block in slice_runs.items():
                m = _policy_metric_block(block)
                slice_cells[feat][pol].append(
                    {
                        "poem_id": poem,
                        **m,
                        "n_queries": block.get("n_queries") or 0,
                        "per_query": block.get("per_query") or [],
                    }
                )

    feature_slices: dict[str, Any] = {}
    for feat in slice_features:
        feature_slices[feat] = {
            pol: _aggregate(rows)
            for pol, rows in (slice_cells.get(feat) or {}).items()
            if rows
        }
        feature_slices[feat]["n_gold_pairs"] = int(global_feat.get(feat) or 0)

    drop_set = set(drop_keys)
    return {
        "ok": bool(fold_rows),
        "mode": mode_label,
        "exclude_end_rhyme": bool(exclude_end_rhyme),
        "exclude_feature_keys": list(drop_keys),
        "eval_exclude_pair_features": sorted(exclude_feats),
        "method": (
            "Leave-one-poem-out Ridge over phonetic_similarity return_parts "
            f"channels; mode={mode_label}; alphas={list(alphas)}; "
            f"schemes={list(schemes)}; scriblerian Addison scale={addison_scale}."
        ),
        "n_poems": len(fold_rows),
        "max_queries_per_poem": max_queries,
        "alphas": [float(a) for a in alphas],
        "schemes": list(schemes),
        "addison_scale": addison_scale,
        "scriblerian_poems": list(SCRIBLERIAN_POEM_IDS),
        "feature_counts_all_positives": dict(global_feat),
        "feature_keys_used": [k for k in FEATURE_KEYS if k not in drop_set],
        "baselines": baselines_summary,
        "ridge_grid": ridge_grid,
        "best_by_scheme": best_by_scheme,
        "feature_slices": feature_slices,
        "by_poem": fold_rows,
        "weights_by_fold": ridge_weights_by_fold,
    }


def write_ridge_lopo_artifacts(
    report: Mapping[str, Any],
    *,
    out_dir: Any,
    freeze_defaults_mrr_pooled: Optional[float] = 0.4956,
) -> dict[str, Any]:
    """Write JSON + markdown table under training/out/prosody/ridge_lopo/v1/."""
    from pathlib import Path

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    def _strip_queries(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {
                k: _strip_queries(v)
                for k, v in obj.items()
                if k != "per_query"
            }
        if isinstance(obj, list):
            return [_strip_queries(x) for x in obj]
        return obj

    slim = _strip_queries(dict(report))
    (dest / "report.json").write_text(
        __import__("json").dumps(slim, indent=2, default=str), encoding="utf-8"
    )

    def fmt(x: Any) -> str:
        if x is None:
            return "—"
        if isinstance(x, float):
            return f"{x:.4f}"
        return str(x)

    rows: list[dict[str, Any]] = []
    # Defaults / calibrated from this run
    for name, label in (
        ("defaults", "Defaults"),
        ("calibrated", "Calibrated"),
    ):
        block = (report.get("baselines") or {}).get(name) or {}
        s5 = block.get("scriblerian_5") or {}
        a6 = block.get("all_6") or {}
        rows.append(
            {
                "policy": label,
                "alpha": "—",
                "s5_MRR": s5.get("MRR_macro"),
                "s5_Sound@1": s5.get("Sound@1_macro"),
                "s5_Sound@5": s5.get("Sound@5_macro"),
                "s5_nDCG@5": s5.get("nDCG@5_macro"),
                "a6_MRR": a6.get("MRR_macro"),
                "a6_Sound@5": a6.get("Sound@5_macro"),
                "a6_nDCG@5": a6.get("nDCG@5_macro"),
                "pooled_MRR": a6.get("MRR_pooled"),
                "pooled_Sound@5": a6.get("Sound@5_pooled"),
                "freeze_ref_MRR_pooled": (
                    freeze_defaults_mrr_pooled if name == "defaults" else None
                ),
            }
        )
    for scheme, best in (report.get("best_by_scheme") or {}).items():
        s5 = best.get("scriblerian_5") or {}
        a6 = best.get("all_6") or {}
        rows.append(
            {
                "policy": f"Ridge/{scheme}",
                "alpha": best.get("alpha"),
                "s5_MRR": s5.get("MRR_macro"),
                "s5_Sound@1": s5.get("Sound@1_macro"),
                "s5_Sound@5": s5.get("Sound@5_macro"),
                "s5_nDCG@5": s5.get("nDCG@5_macro"),
                "a6_MRR": a6.get("MRR_macro"),
                "a6_Sound@5": a6.get("Sound@5_macro"),
                "a6_nDCG@5": a6.get("nDCG@5_macro"),
                "pooled_MRR": a6.get("MRR_pooled"),
                "pooled_Sound@5": a6.get("Sound@5_pooled"),
                "freeze_ref_MRR_pooled": None,
                "mean_feature_weights": best.get("mean_feature_weights"),
                "mean_display_weights": best.get("mean_display_weights"),
            }
        )

    (dest / "side_by_side.json").write_text(
        __import__("json").dumps(rows, indent=2), encoding="utf-8"
    )

    md: list[str] = []
    md.append("# Sound LOPO Ridge v1")
    md.append("")
    md.append(
        f"Feature counts (all positives): "
        f"`{report.get('feature_counts_all_positives')}`"
    )
    md.append("")
    md.append(
        "| Policy | α | Scriblerian-5 MRR | Sound@1 | Sound@5 | nDCG@5 | "
        "All-6 MRR | Sound@5 | nDCG@5 | Pooled MRR | Pooled Sound@5 |"
    )
    md.append(
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    for r in rows:
        md.append(
            "| {policy} | {alpha} | {s5_MRR} | {s5_Sound1} | {s5_Sound5} | "
            "{s5_nDCG} | {a6_MRR} | {a6_Sound5} | {a6_nDCG} | {p_MRR} | {p_S5} |".format(
                policy=r["policy"],
                alpha=fmt(r.get("alpha")),
                s5_MRR=fmt(r.get("s5_MRR")),
                s5_Sound1=fmt(r.get("s5_Sound@1")),
                s5_Sound5=fmt(r.get("s5_Sound@5")),
                s5_nDCG=fmt(r.get("s5_nDCG@5")),
                a6_MRR=fmt(r.get("a6_MRR")),
                a6_Sound5=fmt(r.get("a6_Sound@5")),
                a6_nDCG=fmt(r.get("a6_nDCG@5")),
                p_MRR=fmt(r.get("pooled_MRR")),
                p_S5=fmt(r.get("pooled_Sound@5")),
            )
        )
    md.append("")
    md.append("## Best Ridge feature weights (mean across folds)")
    for scheme, best in (report.get("best_by_scheme") or {}).items():
        md.append(f"### {scheme} (α={best.get('alpha')})")
        md.append(f"- Mix bars: `{best.get('mean_display_weights')}`")
        md.append(f"- Channels: `{best.get('mean_feature_weights')}`")
        md.append("")
    scheme_names = list(report.get("schemes") or RIDGE_SCHEMES)
    md.append("## Per-poem held-out MRR (best α per scheme)")
    md.append("| Poem | Defaults | Calibrated | " + " | ".join(scheme_names) + " |")
    md.append("|---|" + "---:|" * (2 + len(scheme_names)))
    poems = sorted(
        {
            r.get("poem_id")
            for r in ((report.get("baselines") or {}).get("defaults") or {}).get(
                "per_poem"
            )
            or []
        }
    )
    def_map = {
        r["poem_id"]: r
        for r in ((report.get("baselines") or {}).get("defaults") or {}).get(
            "per_poem"
        )
        or []
    }
    cal_map = {
        r["poem_id"]: r
        for r in ((report.get("baselines") or {}).get("calibrated") or {}).get(
            "per_poem"
        )
        or []
    }
    for poem in poems:
        cells = [
            poem,
            fmt((def_map.get(poem) or {}).get("MRR")),
            fmt((cal_map.get(poem) or {}).get("MRR")),
        ]
        for scheme in scheme_names:
            best = (report.get("best_by_scheme") or {}).get(scheme) or {}
            pmap = {r["poem_id"]: r for r in best.get("per_poem") or []}
            cells.append(fmt((pmap.get(poem) or {}).get("MRR")))
        md.append("| " + " | ".join(cells) + " |")

    (dest / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return {"out_dir": str(dest), "side_by_side": rows}


def write_rhyme_ablation_artifacts(
    rhyme_in: Mapping[str, Any],
    rhyme_out: Mapping[str, Any],
    *,
    out_dir: Any,
    freeze_s5_mrr: Optional[float] = 0.694,
) -> dict[str, Any]:
    """
    Side-by-side rhyme-in vs rhyme-out under
    ``training/out/prosody/ridge_ablation_rhyme/v1/``.
    """
    import json
    from pathlib import Path

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    def _strip_queries(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {
                k: _strip_queries(v)
                for k, v in obj.items()
                if k != "per_query"
            }
        if isinstance(obj, list):
            return [_strip_queries(x) for x in obj]
        return obj

    (dest / "rhyme_in.json").write_text(
        json.dumps(_strip_queries(dict(rhyme_in)), indent=2, default=str),
        encoding="utf-8",
    )
    (dest / "rhyme_out.json").write_text(
        json.dumps(_strip_queries(dict(rhyme_out)), indent=2, default=str),
        encoding="utf-8",
    )

    def fmt(x: Any) -> str:
        if x is None:
            return "—"
        if isinstance(x, float):
            return f"{x:.4f}"
        return str(x)

    def _pick(report: Mapping[str, Any], policy: str) -> dict[str, Any]:
        if policy == "defaults":
            block = (report.get("baselines") or {}).get("defaults") or {}
            s5 = block.get("scriblerian_5") or {}
            a6 = block.get("all_6") or {}
            return {
                "policy": "Defaults",
                "alpha": None,
                "s5_MRR": s5.get("MRR_macro"),
                "s5_Sound@5": s5.get("Sound@5_macro"),
                "a6_MRR": a6.get("MRR_macro"),
                "a6_Sound@5": a6.get("Sound@5_macro"),
                "pooled_MRR": a6.get("MRR_pooled"),
            }
        if policy == "calibrated":
            block = (report.get("baselines") or {}).get("calibrated") or {}
            s5 = block.get("scriblerian_5") or {}
            a6 = block.get("all_6") or {}
            return {
                "policy": "Calibrated",
                "alpha": None,
                "s5_MRR": s5.get("MRR_macro"),
                "s5_Sound@5": s5.get("Sound@5_macro"),
                "a6_MRR": a6.get("MRR_macro"),
                "a6_Sound@5": a6.get("Sound@5_macro"),
                "pooled_MRR": a6.get("MRR_pooled"),
            }
        # Ridge best unweighted (primary) else first scheme
        best = (report.get("best_by_scheme") or {}).get("unweighted") or {}
        if not best:
            schemes = list((report.get("best_by_scheme") or {}).keys())
            best = (report.get("best_by_scheme") or {}).get(schemes[0], {}) if schemes else {}
        s5 = best.get("scriblerian_5") or {}
        a6 = best.get("all_6") or {}
        return {
            "policy": "Ridge LOPO",
            "alpha": best.get("alpha"),
            "s5_MRR": s5.get("MRR_macro"),
            "s5_Sound@5": s5.get("Sound@5_macro"),
            "a6_MRR": a6.get("MRR_macro"),
            "a6_Sound@5": a6.get("Sound@5_macro"),
            "pooled_MRR": a6.get("MRR_pooled"),
            "mean_feature_weights": best.get("mean_feature_weights"),
            "mean_display_weights": best.get("mean_display_weights"),
        }

    side: list[dict[str, Any]] = []
    for pol in ("defaults", "calibrated", "ridge"):
        left = _pick(rhyme_in, pol)
        right = _pick(rhyme_out, pol)
        side.append(
            {
                "policy": left["policy"],
                "rhyme_in": left,
                "rhyme_out": right,
                "delta_s5_MRR": (
                    None
                    if left.get("s5_MRR") is None or right.get("s5_MRR") is None
                    else round(float(right["s5_MRR"]) - float(left["s5_MRR"]), 4)
                ),
            }
        )

    # Per-feature slices: Defaults / Calibrated / Ridge for each mode
    slice_rows: list[dict[str, Any]] = []
    for feat in ("internal_rhyme", "partial_phone", "meter"):
        for mode_name, report in (("rhyme-in", rhyme_in), ("rhyme-out", rhyme_out)):
            slices = (report.get("feature_slices") or {}).get(feat) or {}
            row: dict[str, Any] = {
                "feature": feat,
                "mode": mode_name,
                "n_gold_pairs": slices.get("n_gold_pairs"),
            }
            for pol in ("defaults", "calibrated", "ridge"):
                block = slices.get(pol) or {}
                a6 = block.get("all_6") or block
                row[f"{pol}_MRR"] = a6.get("MRR_macro") or a6.get("MRR")
                row[f"{pol}_Sound@5"] = a6.get("Sound@5_macro") or a6.get("Sound@5")
            slice_rows.append(row)

    (dest / "side_by_side.json").write_text(
        json.dumps({"overall": side, "feature_slices": slice_rows}, indent=2),
        encoding="utf-8",
    )

    md: list[str] = []
    md.append("# Sound end_rhyme ablation (rhyme-in vs rhyme-out) v1")
    md.append("")
    md.append(
        f"- **rhyme-in**: full `FEATURE_KEYS` incl. `end_rhyme`; all Mix positives "
        f"(freeze ref Scriblerian-5 MRR ≈ {freeze_s5_mrr})."
    )
    md.append(
        "- **rhyme-out**: drop `end_rhyme` from Ridge/Calibrated features; zero Mix "
        "`rhyme` bar; exclude gold `feature=rhyme` from held-out qrels."
    )
    md.append(
        f"- rhyme-in feature counts: `{rhyme_in.get('feature_counts_all_positives')}`"
    )
    md.append(
        f"- rhyme-out feature counts (train still all positives; eval excludes rhyme): "
        f"`{rhyme_out.get('feature_counts_all_positives')}`"
    )
    md.append(
        f"- rhyme-out feature_keys: `{rhyme_out.get('feature_keys_used')}`"
    )
    md.append("")
    md.append("## Overall (Scriblerian-5 / All-6)")
    md.append("")
    md.append(
        "| Policy | Mode | α | S5 MRR | S5 Sound@5 | All-6 MRR | All-6 Sound@5 | Pooled MRR |"
    )
    md.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for row in side:
        for mode_key, label in (("rhyme_in", "rhyme-in"), ("rhyme_out", "rhyme-out")):
            cell = row.get(mode_key) or {}
            md.append(
                "| {policy} | {mode} | {alpha} | {s5} | {s5s} | {a6} | {a6s} | {p} |".format(
                    policy=row["policy"],
                    mode=label,
                    alpha=fmt(cell.get("alpha")),
                    s5=fmt(cell.get("s5_MRR")),
                    s5s=fmt(cell.get("s5_Sound@5")),
                    a6=fmt(cell.get("a6_MRR")),
                    a6s=fmt(cell.get("a6_Sound@5")),
                    p=fmt(cell.get("pooled_MRR")),
                )
            )
        if row.get("delta_s5_MRR") is not None:
            md.append(
                f"| {row['policy']} | Δ (out−in) | — | {fmt(row['delta_s5_MRR'])} | — | — | — | — |"
            )
    md.append("")
    md.append("## Feature slices (held-out positives only)")
    md.append("")
    md.append(
        "| Feature | Mode | n | Defaults MRR | Defaults Sound@5 | "
        "Calibrated MRR | Calib Sound@5 | Ridge MRR | Ridge Sound@5 |"
    )
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in slice_rows:
        md.append(
            "| {feature} | {mode} | {n} | {d_m} | {d_s} | {c_m} | {c_s} | {r_m} | {r_s} |".format(
                feature=r["feature"],
                mode=r["mode"],
                n=fmt(r.get("n_gold_pairs")),
                d_m=fmt(r.get("defaults_MRR")),
                d_s=fmt(r.get("defaults_Sound@5")),
                c_m=fmt(r.get("calibrated_MRR")),
                c_s=fmt(r.get("calibrated_Sound@5")),
                r_m=fmt(r.get("ridge_MRR")),
                r_s=fmt(r.get("ridge_Sound@5")),
            )
        )
    md.append("")
    md.append("## Best Ridge weights")
    for mode_name, report in (("rhyme-in", rhyme_in), ("rhyme-out", rhyme_out)):
        best = (report.get("best_by_scheme") or {}).get("unweighted") or {}
        md.append(f"### {mode_name} unweighted α={best.get('alpha')}")
        md.append(f"- Mix: `{best.get('mean_display_weights')}`")
        md.append(f"- Channels: `{best.get('mean_feature_weights')}`")
        md.append("")

    (dest / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return {
        "out_dir": str(dest),
        "side_by_side": side,
        "feature_slices": slice_rows,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run leave-one-poem-out on a saved round (needs its sound_pairs + corpus)."""
    import argparse
    import json
    from pathlib import Path

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument(
        "round_id",
        nargs="?",
        default=None,
        help="Saved round id. Default: active_round.json, else sound-corpus-7.",
    )
    ap.add_argument("--max-queries", type=int, default=200)
    ap.add_argument(
        "--write",
        action="store_true",
        help="save eval_sound_loo.json and add it to the round's eval_sound.json",
    )
    ap.add_argument(
        "--ridge-lopo",
        action="store_true",
        help="Run Ridge LOPO sweep; write training/out/prosody/ridge_lopo/v1/",
    )
    ap.add_argument(
        "--ablate-end-rhyme",
        "--rhyme-ablation",
        dest="ablate_end_rhyme",
        action="store_true",
        help=(
            "Run rhyme-in vs rhyme-out 6-fold LOPO Ridge ablation; write "
            "training/out/prosody/ridge_ablation_rhyme/v1/ (or --ablation-version)"
        ),
    )
    ap.add_argument(
        "--with-rhythm-pairs",
        action="store_true",
        help=(
            "Rebuild sound pairs with Line Tape meter positives; prefer repo "
            "sound_corpus.jsonl (else annotated.jsonl). Write under the ablation "
            "version dir (never overwrite corpus-6 sound_pairs)."
        ),
    )
    ap.add_argument(
        "--ablate-internal-rhyme",
        action="store_true",
        help=(
            "Also run leave-one-feature-out on return_parts internal_rhyme "
            "(with vs without) after rhyme-in/out; write ir_lofo.json."
        ),
    )
    ap.add_argument(
        "--ablate-assonance-vowel",
        action="store_true",
        help=(
            "v4 LOFO: compare rhyme-in with assonance dropped vs vowel dropped; "
            "write av_lofo.json and drop the worse channel for the reported run."
        ),
    )
    ap.add_argument(
        "--ablation-version",
        default=None,
        help="Ablation artifact folder under ridge_ablation_rhyme/ (default v1; v2/v3 with --with-rhythm-pairs)",
    )
    ap.add_argument(
        "--addison-scale",
        type=float,
        default=0.35,
        help="Addison downweight for scriblerian_emphasized (default 0.35)",
    )
    args = ap.parse_args(argv)

    root = Path(__file__).resolve().parent
    round_id = args.round_id
    if not round_id:
        active_path = root / "out" / "active_round.json"
        if active_path.exists():
            try:
                round_id = str(
                    (json.loads(active_path.read_text(encoding="utf-8")) or {}).get(
                        "round_id"
                    )
                    or ""
                ).strip() or None
            except json.JSONDecodeError:
                round_id = None
        if not round_id:
            round_id = (
                "sound-corpus-7"
                if (root / "out" / "sound-corpus-7").exists()
                else "corpus-6-20261010T144659Z"
            )
    args.round_id = round_id
    out_dir = root / "out" / args.round_id
    data_dir = root / "data" / args.round_id

    def read_jsonl(path: Path) -> list[dict[str, Any]]:
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    pairs = read_jsonl(out_dir / "sound_pairs.jsonl")
    # Prefer sound_corpus.jsonl when present; else annotated.jsonl line folds.
    corpus_path = out_dir / "sound_corpus.jsonl"
    if not corpus_path.exists():
        corpus_path = data_dir / "sound_corpus.jsonl"
    if not corpus_path.exists():
        corpus_path = data_dir / "annotated.jsonl"
    corpus = read_jsonl(corpus_path)
    scansion_path = out_dir / "scansion_prior.json"
    scansion = (
        json.loads(scansion_path.read_text(encoding="utf-8"))
        if scansion_path.exists()
        else None
    )
    from training.chicago_rhyme import load_chicago_prior

    prior = load_chicago_prior(author="pope", limit=400).get("rhyme_prior") or {}

    if args.ablate_end_rhyme:
        abl_ver = str(
            args.ablation_version
            or ("v2" if args.with_rhythm_pairs else "v1")
        ).strip() or "v1"
        abl_dir = root / "out" / "prosody" / "ridge_ablation_rhyme" / abl_ver
        abl_dir.mkdir(parents=True, exist_ok=True)
        if args.with_rhythm_pairs:
            from training.pipeline import build_sound_pairs, write_jsonl

            # Prefer shared Sound gold (7-poem bag); never touch corpus-6 pairs.
            repo_root = root.parent
            source_candidates = [
                repo_root / "sound_corpus.jsonl",
                repo_root / "scribler-bot" / "public" / "sound_corpus.jsonl",
                data_dir / "annotated.jsonl",
                corpus_path,
            ]
            src_path = next((p for p in source_candidates if p.exists()), None)
            if src_path is None:
                raise SystemExit("No sound_corpus.jsonl / annotated.jsonl found for --with-rhythm-pairs")
            ann_records = read_jsonl(src_path)
            pairs = build_sound_pairs(ann_records, with_rhythm_pairs=True)
            write_jsonl(abl_dir / "sound_pairs.jsonl", pairs)
            corpus = ann_records
            corpus_path = src_path
            feat_counts: dict[str, int] = defaultdict(int)
            poem_counts: dict[str, int] = defaultdict(int)
            for p in pairs:
                if p.get("pair_type") == "positive":
                    feat_counts[str(p.get("feature") or "")] += 1
                    poem_counts[str(p.get("poem_id") or "")] += 1
            print(
                f"with-rhythm-pairs: source={src_path} wrote {abl_dir / 'sound_pairs.jsonl'} "
                f"n={len(pairs)} positives_by_feature={dict(feat_counts)} "
                f"positives_by_poem={dict(sorted(poem_counts.items()))}"
            )
        common = dict(
            corpus_lines=corpus,
            rhyme_prior=prior if prior.get("ok") else None,
            scansion_prior=scansion,
            max_queries=args.max_queries,
            addison_scale=args.addison_scale,
        )

        # v4: reuse v3 pairs when present (feature prune only; same gold).
        # Prefer repo sound_corpus.jsonl so held-out poems (e.g. Arbuthnot)
        # have a full same-poem candidate pool — not just gold pair sides.
        if abl_ver == "v4":
            repo_corpus = root.parent / "sound_corpus.jsonl"
            if not repo_corpus.exists():
                repo_corpus = (
                    root.parent / "scribler-bot" / "public" / "sound_corpus.jsonl"
                )
            if repo_corpus.exists():
                corpus = read_jsonl(repo_corpus)
                corpus_path = repo_corpus
                print(f"v4: corpus={repo_corpus} (n={len(corpus)})")
            if not args.with_rhythm_pairs:
                v3_pairs = (
                    root
                    / "out"
                    / "prosody"
                    / "ridge_ablation_rhyme"
                    / "v3"
                    / "sound_pairs.jsonl"
                )
                if v3_pairs.exists() and not (abl_dir / "sound_pairs.jsonl").exists():
                    import shutil

                    shutil.copy2(v3_pairs, abl_dir / "sound_pairs.jsonl")
                    pairs = read_jsonl(abl_dir / "sound_pairs.jsonl")
                    print(f"v4: copied pairs from {v3_pairs}")
                elif (abl_dir / "sound_pairs.jsonl").exists():
                    pairs = read_jsonl(abl_dir / "sound_pairs.jsonl")
                    print(f"v4: using existing {abl_dir / 'sound_pairs.jsonl'}")

        av_report = None
        run_av = bool(args.ablate_assonance_vowel) or abl_ver == "v4"
        if run_av:
            import training.sound_ranker as sound_ranker_mod

            print("")
            print(
                "assonance vs vowel leave-one-feature-out "
                "(Ridge-only, unweighted α=100, max_queries=80)…",
                flush=True,
            )
            # Cheap LOFO: one α, no Defaults/Calibrated/slices.
            lofo_common = {
                **common,
                "max_queries": min(80, int(common.get("max_queries") or 80)),
                "alphas": (100.0,),
                "schemes": ("unweighted",),
                "include_baselines": False,
                "include_feature_slices": False,
            }
            ason_out = leave_one_poem_out_ridge(
                pairs,
                exclude_end_rhyme=False,
                exclude_feature_keys=("assonance",),
                mode_label="assonance-out",
                **lofo_common,
            )
            print("  …assonance-out done; starting vowel-out…", flush=True)
            vowel_out = leave_one_poem_out_ridge(
                pairs,
                exclude_end_rhyme=False,
                exclude_feature_keys=("vowel",),
                mode_label="vowel-out",
                **lofo_common,
            )

            def _sk_mrr(report: Mapping[str, Any]) -> Optional[float]:
                cell = (
                    (report.get("best_by_scheme") or {})
                    .get("unweighted", {})
                    .get("scriblerian_5")
                    or {}
                )
                v = cell.get("MRR_macro")
                return float(v) if v is not None else None

            ason_mrr = _sk_mrr(ason_out)
            vowel_mrr = _sk_mrr(vowel_out)
            # Higher Scrib MRR when a channel is dropped → that channel hurts; drop it.
            drop_channel = "assonance"
            if ason_mrr is not None and vowel_mrr is not None:
                drop_channel = "assonance" if ason_mrr >= vowel_mrr else "vowel"
            elif vowel_mrr is None:
                drop_channel = "assonance"
            else:
                drop_channel = "vowel"
            keep_channel = "vowel" if drop_channel == "assonance" else "assonance"
            sound_ranker_mod.FEATURE_KEYS = tuple(
                k for k in sound_ranker_mod.FEATURE_KEYS if k != drop_channel
            )
            av_report = {
                "drop_assonance": {
                    "scriblerian_MRR": ason_mrr,
                    "scriblerian": (ason_out.get("best_by_scheme") or {})
                    .get("unweighted", {})
                    .get("scriblerian_5"),
                    "all": (ason_out.get("best_by_scheme") or {})
                    .get("unweighted", {})
                    .get("all_6"),
                    "alpha": (ason_out.get("best_by_scheme") or {})
                    .get("unweighted", {})
                    .get("alpha"),
                    "feature_keys_used": ason_out.get("feature_keys_used"),
                },
                "drop_vowel": {
                    "scriblerian_MRR": vowel_mrr,
                    "scriblerian": (vowel_out.get("best_by_scheme") or {})
                    .get("unweighted", {})
                    .get("scriblerian_5"),
                    "all": (vowel_out.get("best_by_scheme") or {})
                    .get("unweighted", {})
                    .get("all_6"),
                    "alpha": (vowel_out.get("best_by_scheme") or {})
                    .get("unweighted", {})
                    .get("alpha"),
                    "feature_keys_used": vowel_out.get("feature_keys_used"),
                },
                "dropped": drop_channel,
                "kept": keep_channel,
                "feature_keys_after": list(sound_ranker_mod.FEATURE_KEYS),
            }
            print(
                f"  drop assonance → Sk_MRR={ason_mrr}; "
                f"drop vowel → Sk_MRR={vowel_mrr}; "
                f"dropping `{drop_channel}` (keep `{keep_channel}`)"
            )
            (abl_dir / "av_lofo.json").write_text(
                json.dumps(av_report, indent=2, default=str),
                encoding="utf-8",
            )

        # Full ablation: skip Defaults/Calibrated (Ridge drives the report).
        # v4 uses a leaner unweighted α grid so the 7-poem run finishes.
        ridge_common = {
            **common,
            "include_baselines": False,
        }
        if abl_ver == "v4":
            ridge_common["schemes"] = ("unweighted",)
            ridge_common["alphas"] = (1.0, 100.0)
        print(
            f"rhyme-in Ridge LOPO "
            f"(schemes={list(ridge_common.get('schemes') or common.get('schemes') or [])}, "
            f"alphas={list(ridge_common.get('alphas') or [])})…",
            flush=True,
        )
        rhyme_in = leave_one_poem_out_ridge(
            pairs,
            exclude_end_rhyme=False,
            mode_label="rhyme-in",
            **ridge_common,
        )
        print("rhyme-out Ridge LOPO…", flush=True)
        rhyme_out = leave_one_poem_out_ridge(
            pairs,
            exclude_end_rhyme=True,
            eval_exclude_pair_features=("rhyme",),
            mode_label="rhyme-out",
            **ridge_common,
        )
        art = write_rhyme_ablation_artifacts(
            rhyme_in,
            rhyme_out,
            out_dir=abl_dir,
            freeze_s5_mrr=0.694,
        )
        scrib_n = len(SCRIBLERIAN_POEM_IDS)
        print(
            f"Rhyme ablation: {rhyme_in.get('n_poems')} poems; "
            f"Scriblerian-{scrib_n}={list(SCRIBLERIAN_POEM_IDS)}; "
            f"corpus={corpus_path.name}; wrote {art['out_dir']}"
        )
        print(
            f"  rhyme-in features={rhyme_in.get('feature_keys_used')}"
        )
        print(
            f"  rhyme-out features={rhyme_out.get('feature_keys_used')}"
        )
        print(
            f"  counts={rhyme_in.get('feature_counts_all_positives')}"
        )
        print("")
        print(
            f"{'Policy':<14} {'Mode':<10} {'α':>6} {'Sk_MRR':>8} "
            f"{'Sk@5':>8} {'All_MRR':>8} {'All@5':>8}"
        )
        for row in art["side_by_side"]:
            for mode_key, label in (
                ("rhyme_in", "rhyme-in"),
                ("rhyme_out", "rhyme-out"),
            ):
                cell = row.get(mode_key) or {}
                print(
                    f"{row['policy']:<14} {label:<10} "
                    f"{str(cell.get('alpha') if cell.get('alpha') is not None else '—'):>6} "
                    f"{cell.get('s5_MRR')!s:>8} "
                    f"{cell.get('s5_Sound@5')!s:>8} "
                    f"{cell.get('a6_MRR')!s:>8} "
                    f"{cell.get('a6_Sound@5')!s:>8}"
                )
            if row.get("delta_s5_MRR") is not None:
                print(
                    f"{row['policy']:<14} {'Δ out−in':<10} "
                    f"{'—':>6} {row['delta_s5_MRR']!s:>8}"
                )
        print("")
        print("Feature slices:")
        print(
            f"{'feature':<16} {'mode':<10} {'n':>4} "
            f"{'def_MRR':>8} {'def@5':>8} "
            f"{'cal_MRR':>8} {'cal@5':>8} "
            f"{'rid_MRR':>8} {'rid@5':>8}"
        )
        for r in art["feature_slices"]:
            print(
                f"{r['feature']:<16} {r['mode']:<10} "
                f"{str(r.get('n_gold_pairs') or 0):>4} "
                f"{r.get('defaults_MRR')!s:>8} {r.get('defaults_Sound@5')!s:>8} "
                f"{r.get('calibrated_MRR')!s:>8} {r.get('calibrated_Sound@5')!s:>8} "
                f"{r.get('ridge_MRR')!s:>8} {r.get('ridge_Sound@5')!s:>8}"
            )

        def _ridge_cell(payload: Mapping[str, Any], mode: str) -> dict:
            for row in payload.get("overall") or []:
                if row.get("policy") == "Ridge LOPO":
                    return dict(row.get(mode) or {})
            return {}

        def _poem_held_out(report: Mapping[str, Any], poem_id: str) -> dict[str, Any]:
            best = (report.get("best_by_scheme") or {}).get("unweighted") or {}
            for row in best.get("per_poem") or []:
                if row.get("poem_id") == poem_id:
                    return dict(row)
            for row in ((report.get("baselines") or {}).get("defaults") or {}).get(
                "per_poem"
            ) or []:
                if row.get("poem_id") == poem_id:
                    return {"defaults": row}
            return {}

        arb = _poem_held_out(rhyme_in, "epistle_arbuthnot")
        arb_out = _poem_held_out(rhyme_out, "epistle_arbuthnot")
        if arb or arb_out:
            print("")
            print("epistle_arbuthnot held-out (Ridge unweighted best α):")
            print(
                f"  rhyme-in  MRR={arb.get('MRR')} Sound@5={arb.get('Recall@5')} "
                f"n={arb.get('n_queries')}"
            )
            print(
                f"  rhyme-out MRR={arb_out.get('MRR')} Sound@5={arb_out.get('Recall@5')} "
                f"n={arb_out.get('n_queries')}"
            )

        best_in = (rhyme_in.get("best_by_scheme") or {}).get("unweighted") or {}
        mw = best_in.get("mean_feature_weights") or {}
        print("")
        print("rhyme-in Ridge mean feature weights:")
        for k in (
            "end_rhyme",
            "internal_rhyme",
            "assonance",
            "consonance",
            "unique_rhythm",
            "demotions",
            "contour",
            "caesura",
            "enjambment",
        ):
            if k in mw:
                print(f"  {k}={mw.get(k)}")

        # internal_rhyme leave-one-feature-out (optional / default on for v3)
        run_ir = bool(args.ablate_internal_rhyme) or abl_ver == "v3"
        ir_report = None
        if run_ir:
            print("")
            print("internal_rhyme leave-one-feature-out (rhyme-in folds)…")
            ir_out = leave_one_poem_out_ridge(
                pairs,
                exclude_end_rhyme=False,
                exclude_feature_keys=("internal_rhyme",),
                mode_label="internal-rhyme-out",
                **common,
            )
            ir_report = {
                "with_internal_rhyme": {
                    "mode": "rhyme-in",
                    "scriblerian": (rhyme_in.get("best_by_scheme") or {})
                    .get("unweighted", {})
                    .get("scriblerian_5"),
                    "all": (rhyme_in.get("best_by_scheme") or {})
                    .get("unweighted", {})
                    .get("all_6"),
                    "internal_rhyme_slice": (
                        (rhyme_in.get("feature_slices") or {}).get("internal_rhyme")
                        or {}
                    ).get("ridge"),
                    "alpha": (rhyme_in.get("best_by_scheme") or {})
                    .get("unweighted", {})
                    .get("alpha"),
                },
                "without_internal_rhyme": {
                    "mode": "internal-rhyme-out",
                    "scriblerian": (ir_out.get("best_by_scheme") or {})
                    .get("unweighted", {})
                    .get("scriblerian_5"),
                    "all": (ir_out.get("best_by_scheme") or {})
                    .get("unweighted", {})
                    .get("all_6"),
                    "internal_rhyme_slice": (
                        (ir_out.get("feature_slices") or {}).get("internal_rhyme")
                        or {}
                    ).get("ridge"),
                    "alpha": (ir_out.get("best_by_scheme") or {})
                    .get("unweighted", {})
                    .get("alpha"),
                    "feature_keys_used": ir_out.get("feature_keys_used"),
                },
            }
            with_mrr = ((ir_report["with_internal_rhyme"].get("scriblerian") or {}).get(
                "MRR_macro"
            ))
            without_mrr = (
                (ir_report["without_internal_rhyme"].get("scriblerian") or {}).get(
                    "MRR_macro"
                )
            )
            with_slice = (
                (ir_report["with_internal_rhyme"].get("internal_rhyme_slice") or {})
                .get("all_6")
                or ir_report["with_internal_rhyme"].get("internal_rhyme_slice")
                or {}
            )
            without_slice = (
                (ir_report["without_internal_rhyme"].get("internal_rhyme_slice") or {})
                .get("all_6")
                or ir_report["without_internal_rhyme"].get("internal_rhyme_slice")
                or {}
            )
            print(
                f"  with    Sk_MRR={with_mrr}  IR-slice_MRR="
                f"{with_slice.get('MRR_macro') or with_slice.get('MRR')}"
            )
            print(
                f"  without Sk_MRR={without_mrr}  IR-slice_MRR="
                f"{without_slice.get('MRR_macro') or without_slice.get('MRR')}"
            )
            if with_mrr is not None and without_mrr is not None:
                print(
                    f"  Δ Sk_MRR (with−without)={round(float(with_mrr)-float(without_mrr), 4)}"
                )
            (abl_dir / "ir_lofo.json").write_text(
                json.dumps(ir_report, indent=2, default=str),
                encoding="utf-8",
            )

        # Compare to prior ablation version when present.
        prev_name = (
            "v3"
            if abl_ver == "v4"
            else ("v2" if abl_ver == "v3" else ("v1" if abl_ver != "v1" else None))
        )
        if prev_name:
            prev_side = (
                root
                / "out"
                / "prosody"
                / "ridge_ablation_rhyme"
                / prev_name
                / "side_by_side.json"
            )
            if prev_side.exists():
                try:
                    prev = json.loads(prev_side.read_text(encoding="utf-8"))
                except Exception:
                    prev = None
                if prev:
                    print("")
                    print(f"{prev_name} vs {abl_ver} (Ridge LOPO unweighted):")
                    print(
                        f"{'ver':<6} {'Sk_MRR':>8} {'Sk@5':>8} "
                        f"{'out_Sk':>8} {'out@5':>8}"
                    )
                    prev_in = _ridge_cell(prev, "rhyme_in")
                    prev_out = _ridge_cell(prev, "rhyme_out")
                    cur_in = _ridge_cell(
                        {"overall": art["side_by_side"]}, "rhyme_in"
                    )
                    cur_out = _ridge_cell(
                        {"overall": art["side_by_side"]}, "rhyme_out"
                    )
                    for label, cin, cout in (
                        (prev_name, prev_in, prev_out),
                        (abl_ver, cur_in, cur_out),
                    ):
                        print(
                            f"{label:<6} {cin.get('s5_MRR')!s:>8} "
                            f"{cin.get('s5_Sound@5')!s:>8} "
                            f"{cout.get('s5_MRR')!s:>8} "
                            f"{cout.get('s5_Sound@5')!s:>8}"
                        )
                    report_name = (
                        f"{prev_name.upper()}_VS_{abl_ver.upper()}.md"
                    )
                    md_lines = [
                        f"# Ablation {abl_ver} vs {prev_name}",
                        "",
                        f"Scriblerian macro poems ({scrib_n}): `{list(SCRIBLERIAN_POEM_IDS)}`",
                        "",
                        "| ver | Scrib MRR (in) | Sound@5 (in) | Scrib MRR (out) | Sound@5 (out) |",
                        "|---|---:|---:|---:|---:|",
                        (
                            f"| {prev_name} | {prev_in.get('s5_MRR')} | {prev_in.get('s5_Sound@5')} "
                            f"| {prev_out.get('s5_MRR')} | {prev_out.get('s5_Sound@5')} |"
                        ),
                        (
                            f"| {abl_ver} | {cur_in.get('s5_MRR')} | {cur_in.get('s5_Sound@5')} "
                            f"| {cur_out.get('s5_MRR')} | {cur_out.get('s5_Sound@5')} |"
                        ),
                        "",
                        "## epistle_arbuthnot held-out (rhyme-in Ridge)",
                        "",
                        f"- MRR: `{arb.get('MRR')}`",
                        f"- Sound@5: `{arb.get('Recall@5')}`",
                        f"- n_queries: `{arb.get('n_queries')}`",
                        "",
                        "## rhyme-in Ridge mean weights",
                        "",
                        *[f"- `{k}`: `{mw.get(k)}`" for k in sorted(mw)],
                        "",
                        f"- feature_counts: `{rhyme_in.get('feature_counts_all_positives')}`",
                        f"- feature_keys: `{rhyme_in.get('feature_keys_used')}`",
                        "",
                    ]
                    if ir_report:
                        md_lines.extend(
                            [
                                "## internal_rhyme leave-one-feature-out",
                                "",
                                f"- with: `{ir_report['with_internal_rhyme']}`",
                                f"- without: `{ir_report['without_internal_rhyme']}`",
                                "",
                            ]
                        )
                    if av_report:
                        md_lines.extend(
                            [
                                "## assonance vs vowel leave-one-feature-out",
                                "",
                                f"- drop assonance Sk_MRR: `{av_report['drop_assonance'].get('scriblerian_MRR')}`",
                                f"- drop vowel Sk_MRR: `{av_report['drop_vowel'].get('scriblerian_MRR')}`",
                                f"- dropped: `{av_report['dropped']}` (kept `{av_report['kept']}`)",
                                f"- FEATURE_KEYS after: `{av_report['feature_keys_after']}`",
                                "",
                            ]
                        )
                    # Explicit Scrib-5 (original) vs Scrib-6 macros for v3/v4.
                    scrib5_ids = (
                        "pope_rol",
                        "pope_eoc",
                        "gay_shep_monday",
                        "gay_shep_prol",
                        "swift_shower",
                    )

                    def _macro_from_per(report: Mapping[str, Any], ids: Sequence[str]):
                        rows = (
                            (report.get("best_by_scheme") or {})
                            .get("unweighted", {})
                            .get("per_poem")
                            or []
                        )
                        by = {r["poem_id"]: r for r in rows if r.get("poem_id")}
                        mrrs = [by[i]["MRR"] for i in ids if i in by and by[i].get("MRR") is not None]
                        s5s = [
                            by[i]["Recall@5"]
                            for i in ids
                            if i in by and by[i].get("Recall@5") is not None
                        ]
                        if not mrrs:
                            return None, None
                        return (
                            round(sum(mrrs) / len(mrrs), 4),
                            round(sum(s5s) / len(s5s), 4) if s5s else None,
                        )

                    if abl_ver in ("v3", "v4") and prev_name:
                        prev_ri = (
                            root
                            / "out"
                            / "prosody"
                            / "ridge_ablation_rhyme"
                            / prev_name
                            / "rhyme_in.json"
                        )
                        if prev_ri.exists():
                            try:
                                prev_report = json.loads(
                                    prev_ri.read_text(encoding="utf-8")
                                )
                            except Exception:
                                prev_report = None
                            if prev_report:
                                p5_m, p5_s = _macro_from_per(prev_report, scrib5_ids)
                                c5_m, c5_s = _macro_from_per(rhyme_in, scrib5_ids)
                                scrib6_ids = (*scrib5_ids, "epistle_arbuthnot")
                                p6_m, p6_s = _macro_from_per(prev_report, scrib6_ids)
                                c6_m, c6_s = _macro_from_per(rhyme_in, scrib6_ids)
                                md_lines.extend(
                                    [
                                        "## Scrib-5 vs Scrib-6 (rhyme-in unweighted)",
                                        "",
                                        "| ver | Scrib-5 MRR | Scrib-5 @5 | Scrib-6 MRR | Scrib-6 @5 |",
                                        "|---|---:|---:|---:|---:|",
                                        f"| {prev_name} | {p5_m} | {p5_s} | {p6_m} | {p6_s} |",
                                        f"| {abl_ver} | {c5_m} | {c5_s} | {c6_m} | {c6_s} |",
                                        "",
                                    ]
                                )
                                print("")
                                print("Scrib-5 / Scrib-6 rhyme-in macros:")
                                print(
                                    f"  {prev_name}: Scrib-5 MRR={p5_m} @5={p5_s}; "
                                    f"Scrib-6 MRR={p6_m} @5={p6_s}"
                                )
                                print(
                                    f"  {abl_ver}: Scrib-5 MRR={c5_m} @5={c5_s}; "
                                    f"Scrib-6 MRR={c6_m} @5={c6_s}"
                                )
                    (abl_dir / report_name).write_text(
                        "\n".join(md_lines), encoding="utf-8"
                    )
        ok = bool(rhyme_in.get("ok") and rhyme_out.get("ok"))
        return 0 if ok else 1

    if args.ridge_lopo:
        report = leave_one_poem_out_ridge(
            pairs,
            corpus_lines=corpus,
            rhyme_prior=prior if prior.get("ok") else None,
            scansion_prior=scansion,
            max_queries=args.max_queries,
            addison_scale=args.addison_scale,
        )
        art = write_ridge_lopo_artifacts(
            report,
            out_dir=root / "out" / "prosody" / "ridge_lopo" / "v1",
            freeze_defaults_mrr_pooled=0.4956,
        )
        print(
            f"Ridge LOPO: {report.get('n_poems')} poems; "
            f"corpus={corpus_path.name}; wrote {art['out_dir']}"
        )
        print(
            f"feature_counts={report.get('feature_counts_all_positives')}"
        )
        for row in art["side_by_side"]:
            print(
                f"  {row['policy']:<32} α={row.get('alpha')!s:<6} "
                f"S5_MRR={row.get('s5_MRR')}  All6_MRR={row.get('a6_MRR')}  "
                f"pooled_MRR={row.get('pooled_MRR')}"
            )
        for scheme, best in (report.get("best_by_scheme") or {}).items():
            print(
                f"  weights[{scheme}] α={best.get('alpha')}: "
                f"{best.get('mean_display_weights')} | "
                f"{best.get('mean_feature_weights')}"
            )
        return 0 if report.get("ok") else 1

    report = leave_one_poem_out(
        pairs,
        corpus_lines=corpus,
        rhyme_prior=prior if prior.get("ok") else None,
        scansion_prior=scansion,
        max_queries=args.max_queries,
    )
    print(f"{report['n_poems']} poems, {report['n_queries']} queries")
    for row in report["by_poem"]:
        cells = " ".join(
            f"{n[:9]}={row['policies'][n]['MRR']}" for n in LOO_POLICIES
        )
        print(f"  {row['poem_id']:<22} q={row['n_queries']:<4} {cells}")
    for n, s in report["summary"].items():
        print(f"  {n:<22} pooled {s['MRR_pooled_queries']}  mean-of-poems {s['MRR_mean_of_poems']}")
    for k, t in report["significance"].items():
        print(f"  {k}: delta {t.get('delta')} CI {t.get('ci95')} ({t.get('resampled')})")
    if args.write:
        (out_dir / "eval_sound_loo.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        saved = out_dir / "eval_sound.json"
        if saved.exists():
            data = json.loads(saved.read_text(encoding="utf-8"))
            data["leave_one_poem_out"] = report
            saved.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
