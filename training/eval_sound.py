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

    Uses only the gold already marked. The calibrated weights and the fitted
    Sound ranker are refit WITHOUT the test poem, so \"calibrated\" is never
    scored on a poem it learned from (the by_poem rows of the ordinary quiz
    fit on all mix poems, test poem included). The other three policies have
    nothing to fit and are scored on the same queries.

    The interval resamples poems (one block per poem), so it is as wide as
    the number of poems allows. With six poems that is wide, and it should be.
    """
    from training.round import calibrate_sound_weights
    from training.sound_ranker import display_weights, fit_sound_ranker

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
            ranker = fit_sound_ranker(train, scansion_prior=scansion_prior)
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
            "Leave one poem out: each mix poem is the test set once; the calibrated "
            "weights and ranker are refit on the other poems only. Same gold as the "
            "ordinary quiz, no new marking."
        ),
        "n_poems": len(poem_rows),
        "n_queries": len(keys),
        "max_queries_per_poem": max_queries,
        "by_poem": poem_rows,
        "summary": summary,
        "significance": tests,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run leave-one-poem-out on a saved round (needs its sound_pairs + corpus)."""
    import argparse
    import json
    from pathlib import Path

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("round_id", help="e.g. corpus-6-20261010T144659Z")
    ap.add_argument("--max-queries", type=int, default=200)
    ap.add_argument(
        "--write",
        action="store_true",
        help="save eval_sound_loo.json and add it to the round's eval_sound.json",
    )
    args = ap.parse_args(argv)

    root = Path(__file__).resolve().parent
    out_dir = root / "out" / args.round_id
    data_dir = root / "data" / args.round_id

    def read_jsonl(path: Path) -> list[dict[str, Any]]:
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    pairs = read_jsonl(out_dir / "sound_pairs.jsonl")
    corpus = read_jsonl(data_dir / "annotated.jsonl")
    scansion_path = out_dir / "scansion_prior.json"
    scansion = (
        json.loads(scansion_path.read_text(encoding="utf-8"))
        if scansion_path.exists()
        else None
    )
    from training.chicago_rhyme import load_chicago_prior

    prior = load_chicago_prior(author="pope", limit=400).get("rhyme_prior") or {}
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
