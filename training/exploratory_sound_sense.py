"""Exploratory mid-line sound–sense pass. The reserved fifth is not read."""

from __future__ import annotations

import random
import zlib
from collections import defaultdict
from typing import Any, Optional

import numpy as np

from training.sound_sense_hypothesis import (
    D_BAR,
    DRAW_SEED,
    E4_SHUFFLES,
    ILIAD_SOURCE,
    MIN_KEPT,
    MIN_POEM_SEEDS,
    N_BOOT,
    N_LINE_DRAWS,
    N_SHUFFLE,
    P_BAR,
    PERCENTILE_RULE,
    PRIMARY_CONDITION,
    VerseIndex,
    _band_words,
    _end_freq_window,
    _length_window,
    cluster_bootstrap_se,
    distinct_seed_couplets,
    draw_scored_lines,
    embed_seed_matrix,
    exclusion_set,
    lemma_forms,
    line_draw_key,
    line_weights_of,
    seed_couplet_lines,
    stat_block,
    weighted_mean,
)

AUGUSTAN_MARKS = (
    "pope",
    "iliad",
    "dunciad",
    "essay_on_man",
    "moral",
    "gay",
    "volume_one",
    "elwin",
    "windsor",
    "parnell",
)


def is_augustan(source: str) -> bool:
    text = (source or "").lower()
    return any(mark in text for mark in AUGUSTAN_MARKS)


def _rng(label: str) -> random.Random:
    return random.Random(zlib.crc32(label.encode()))


def _mean(xs: list[float]) -> Optional[float]:
    if not xs:
        return None
    return sum(xs) / len(xs)


def _poem_key(index: VerseIndex, i: int) -> str:
    ln = index.lines[i]
    return f"{ln.source}|{ln.category}|{ln.book}"


def _invert(index: VerseIndex) -> dict[str, list[int]]:
    inv: dict[str, list[int]] = defaultdict(list)
    for ln in index.lines:
        for tok in ln.tokens:
            inv[tok].append(ln.i)
    return inv


def _lemma_mask(word: str, inv: dict[str, list[int]], n: int) -> np.ndarray:
    mask = np.zeros(n, dtype=bool)
    for form in lemma_forms(word):
        for i in inv.get(form, ()):
            mask[i] = True
    return mask


def _prepare(index: VerseIndex, good: np.ndarray) -> dict[str, Any]:
    end_ids: dict[str, int] = {}
    end_id = np.zeros(len(index.lines), dtype=np.int32)
    for i, ln in enumerate(index.lines):
        key = ln.end_word or ""
        if key not in end_ids:
            end_ids[key] = len(end_ids) + 1
        end_id[i] = end_ids[key]
    return {
        "n_chars": np.asarray([ln.n_chars for ln in index.lines], dtype=np.int32),
        "freq": np.asarray(
            [index.end_counts[ln.end_word] if ln.end_word else 0 for ln in index.lines],
            dtype=np.int32,
        ),
        "end_id": end_id,
        "end_ids": end_ids,
        "iliad": np.asarray([ln.source == ILIAD_SOURCE for ln in index.lines]),
        "good": good,
    }


def _sample(rng: random.Random, pool: np.ndarray, k: int) -> list[int]:
    if k <= 0 or pool.size == 0:
        return []
    if pool.size <= k:
        return [int(i) for i in pool]
    picked = rng.sample(range(int(pool.size)), k)
    return [int(pool[i]) for i in picked]


def _baseline(
    index: VerseIndex,
    prep: dict[str, Any],
    word: str,
    picks: list[dict[str, Any]],
    lemma: np.ndarray,
    blocked: set[int],
    draw: int,
    drop_iliad: bool,
) -> list[int]:
    if not picks:
        return []
    lines = [int(pick["line"]) for pick in picks]
    lo, hi = _length_window(index, lines)
    flo, fhi = _end_freq_window(index, lines)
    partner_ids = [prep["end_ids"].get(str(pick["partner"]), 0) for pick in picks]
    mask = prep["good"] & ~lemma & ~prep["iliad"] if drop_iliad else prep["good"] & ~lemma
    if blocked:
        mask[list(blocked)] = False
    mask[lines] = False
    mask &= ~np.isin(prep["end_id"], partner_ids)
    chars = prep["n_chars"]
    freq = prep["freq"]
    mask &= (chars >= lo) & (chars <= hi) & (freq >= flo) & (freq <= fhi)
    pool = np.flatnonzero(mask)
    label = f"{DRAW_SEED}|baseline|{draw}|{int(drop_iliad)}|{word}"
    return _sample(_rng(label), pool, len(lines))


def _gap_of(
    sims: np.ndarray,
    picks: list[dict[str, Any]],
    baseline: list[int],
) -> tuple[Optional[float], list[float], list[float], list[int]]:
    if len(picks) < MIN_KEPT or len(baseline) < MIN_KEPT:
        return (None, [], [], [])
    n = min(len(picks), len(baseline))
    picks = picks[:n]
    baseline = baseline[:n]
    weights = line_weights_of(picks)
    gaps = [float(sims[int(pick["line"])] - sims[base]) for pick, base in zip(picks, baseline)]
    return (
        weighted_mean(gaps, weights),
        gaps,
        weights,
        [int(pick["line"]) for pick in picks],
    )


def _percentiles(sims: np.ndarray, ref: np.ndarray, lines: list[int], weights: list[float]) -> Optional[float]:
    if ref.size == 0 or not lines:
        return None
    order = np.sort(sims[ref])
    n = int(order.size)
    pcts = []
    for i in lines:
        value = float(sims[i])
        below = int(np.searchsorted(order, value, side="left"))
        right = int(np.searchsorted(order, value, side="right"))
        pcts.append((below + 0.5 * (right - below)) / n * 100.0)
    return weighted_mean(pcts, weights)


def _line_cluster_se(
    values: list[float],
    weights: list[float],
    clusters: list[str],
    rng: random.Random,
) -> Optional[float]:
    if len(values) < 2 or len(values) != len(clusters):
        return None
    by: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for value, weight, cluster in zip(values, weights, clusters):
        by[cluster].append((value, weight))
    keys = list(by)
    if len(keys) < 2:
        return None
    means = []
    for _ in range(N_BOOT):
        drawn = [keys[rng.randrange(len(keys))] for _key in keys]
        num = 0.0
        den = 0.0
        for key in drawn:
            for value, weight in by[key]:
                num += weight * value
                den += weight
        if den > 0:
            means.append(num / den)
    if len(means) < 2:
        return None
    center = sum(means) / len(means)
    var = sum((item - center) ** 2 for item in means) / (len(means) - 1)
    return var ** 0.5


def _pack_seeds(index: VerseIndex) -> tuple[list[dict[str, Any]], int, int]:
    inv = _invert(index)
    iliad = set()
    for ln in index.lines:
        if ln.source == ILIAD_SOURCE:
            iliad.update(ln.tokens)
    n = len(index.lines)
    packs = []
    removed_n = 0
    never = 0
    for word in _band_words(index):
        types = distinct_seed_couplets(index, word)
        removed: set[int] = set()
        draws = []
        for draw in range(N_LINE_DRAWS):
            draws.append(
                draw_scored_lines(
                    index,
                    word,
                    draw,
                    PRIMARY_CONDITION,
                    types,
                    removed if draw == 0 else None,
                )
            )
        if not draws[0]:
            continue
        removed_n += len(removed)
        if word not in iliad:
            never += 1
        packs.append(
            {
                "word": word,
                "draws": draws,
                "in_iliad": word in iliad,
                "lemma": _lemma_mask(word, inv, n),
                "blocked": exclusion_set(index, word) | seed_couplet_lines(index, word),
            }
        )
    return packs, removed_n, never


def _draw_rows(
    index: VerseIndex,
    prep: dict[str, Any],
    packs: list[dict[str, Any]],
    mat: np.ndarray,
    vectors: np.ndarray,
    draw: int,
) -> dict[str, Any]:
    seed_gaps: list[float] = []
    seed_pct: list[float] = []
    open_gaps: list[float] = []
    never_gaps: list[float] = []
    line_gaps: list[float] = []
    line_w: list[float] = []
    line_poems: list[str] = []
    line_ids: list[str] = []
    seed_poem: list[str] = []
    seed_partner: list[str] = []
    stored = []
    for row_i, pack in enumerate(packs):
        picks = pack["draws"][draw]
        sims = mat @ vectors[row_i]
        base = _baseline(index, prep, pack["word"], picks, pack["lemma"], pack["blocked"], draw, False)
        gap, gaps, weights, lines = _gap_of(sims, picks, base)
        if lines:
            pct = _percentiles(sims, np.flatnonzero(prep["good"] & ~pack["lemma"]), lines, weights)
        else:
            pct = None
        if gap is not None and pct is not None:
            seed_gaps.append(gap)
            seed_pct.append(pct)
            line_gaps.extend(gaps)
            line_w.extend(weights)
            line_poems.extend(_poem_key(index, i) for i in lines)
            line_ids.extend(str(index.lines[i].id) for i in lines)
            top = int(np.argmax(weights))
            seed_poem.append(_poem_key(index, lines[top]))
            seed_partner.append(str(index.lines[lines[top]].id))
            if draw == 0:
                stored.append(
                    {
                        "row": row_i,
                        "lines": lines,
                        "weights": weights,
                        "base": [float(sims[i]) for i in base[: len(lines)]],
                    }
                )
        open_picks = [
            pick for pick in picks if index.lines[int(pick["line"])].source != ILIAD_SOURCE
        ]
        open_base = _baseline(
            index, prep, pack["word"], open_picks, pack["lemma"], pack["blocked"], draw, True
        )
        open_gap, _g, _w, _l = _gap_of(sims, open_picks, open_base)
        if open_gap is not None:
            open_gaps.append(open_gap)
        if not pack["in_iliad"] and gap is not None:
            never_gaps.append(gap)
    rng = random.Random(DRAW_SEED + 3 + draw)
    block = stat_block(seed_gaps, rng)
    open_block = stat_block(open_gaps, rng)
    never_block = stat_block(never_gaps, rng)
    open_block["bar"] = bool(
        int(open_block["n"]) >= MIN_POEM_SEEDS
        and isinstance(open_block["mean"], float)
        and open_block["mean"] > 0
        and isinstance(open_block["ci_low"], float)
        and open_block["ci_low"] > 0
    )
    return {
        "draw": draw,
        "n": block["n"],
        "cosine_gap": block["mean"],
        "percentile": _mean(seed_pct),
        "d": block["d"],
        "p": block["p"],
        "ci_low": block["ci_low"],
        "ci_high": block["ci_high"],
        "se_poem_group": cluster_bootstrap_se(seed_gaps, seed_poem, rng),
        "se_partner_line": cluster_bootstrap_se(seed_gaps, seed_partner, rng),
        "se_line_poem": _line_cluster_se(line_gaps, line_w, line_poems, rng),
        "se_line_partner": _line_cluster_se(line_gaps, line_w, line_ids, rng),
        "without_iliad": {key: val for key, val in open_block.items()},
        "never_iliad": {key: val for key, val in never_block.items()},
        "_stored": stored,
        "_seed_gaps": seed_gaps,
    }


def _frequency_bands(index: VerseIndex) -> tuple[np.ndarray, list[np.ndarray]]:
    freqs = np.asarray(
        [index.end_counts[ln.end_word] if ln.end_word else 0 for ln in index.lines],
        dtype=np.int32,
    )
    positive = freqs[freqs > 0]
    bands = np.zeros(len(index.lines), dtype=np.int32)
    if positive.size:
        lo, hi = np.quantile(positive, [1 / 3, 2 / 3])
        bands[freqs > lo] = 1
        bands[freqs > hi] = 2
    members = [np.flatnonzero(bands == band) for band in range(3)]
    return bands, members


def _e4(
    packs: list[dict[str, Any]],
    mat: np.ndarray,
    vectors: np.ndarray,
    bands: np.ndarray,
    members: list[np.ndarray],
    stored: list[dict[str, Any]],
    observed: Optional[float],
) -> dict[str, Any]:
    """Draw 0 scored lines are replaced inside their end-word frequency tertile."""
    del packs
    usable = [row for row in stored if row["lines"] and row["base"]]
    nulls: list[float] = []
    if usable:
        width = max(len(row["lines"]) for row in usable)
        n = len(usable)
        band_of = np.zeros((n, width), dtype=np.int32)
        weights = np.zeros((n, width), dtype=np.float64)
        base = np.zeros((n, width), dtype=np.float64)
        active = np.zeros((n, width), dtype=bool)
        for i, row in enumerate(usable):
            length = min(len(row["lines"]), len(row["base"]), len(row["weights"]))
            band_of[i, :length] = bands[row["lines"][:length]]
            weights[i, :length] = row["weights"][:length]
            base[i, :length] = row["base"][:length]
            active[i, :length] = True
        vecs = np.stack([vectors[row["row"]] for row in usable]).astype(np.float32)
        rng = np.random.default_rng(DRAW_SEED + 7)
        den = weights.sum(axis=1)
        for shuffle_i in range(E4_SHUFFLES):
            if shuffle_i and shuffle_i % 100 == 0:
                print(f"e4 {shuffle_i}", flush=True)
            null_idx = np.zeros((n, width), dtype=np.int32)
            for band, pool in enumerate(members):
                if pool.size == 0:
                    continue
                mask = active & (band_of == band)
                count = int(mask.sum())
                if count:
                    null_idx[mask] = pool[rng.integers(0, pool.size, size=count)]
            num = np.zeros(n, dtype=np.float64)
            for start in range(0, n, 400):
                stop = min(n, start + 400)
                cos = np.einsum("skd,sd->sk", mat[null_idx[start:stop]], vecs[start:stop])
                num[start:stop] = ((cos - base[start:stop]) * weights[start:stop]).sum(axis=1)
            gaps = np.divide(num, den, out=np.zeros(n), where=den > 0)
            if n >= MIN_POEM_SEEDS:
                nulls.append(float(gaps.mean()))
    ge = 0
    if isinstance(observed, float):
        ge = sum(1 for item in nulls if item >= observed)
    return {
        "shuffles": E4_SHUFFLES,
        "n_null": len(nulls),
        "observed_draw": 0,
        "observed_gap": observed,
        "null_mean": _mean(nulls),
        "null_max": max(nulls) if nulls else None,
        "null_min": min(nulls) if nulls else None,
        "above_every_null": bool(isinstance(observed, float) and nulls and observed > max(nulls)),
        "empirical_p": (ge + 1) / (len(nulls) + 1) if nulls else None,
    }


def _e7(index: VerseIndex, mat: np.ndarray, good: np.ndarray) -> dict[str, Any]:
    rhyme_vals: list[float] = []
    rhyme_groups: list[str] = []
    rhyme_aug: list[bool] = []
    seen: set[tuple[int, int]] = set()
    for left, right in index.couplets:
        if not good[left] or not good[right]:
            continue
        pair = (min(left, right), max(left, right))
        if pair in seen:
            continue
        seen.add(pair)
        rhyme_vals.append(float(mat[left] @ mat[right]))
        rhyme_groups.append(_poem_key(index, left))
        rhyme_aug.append(is_augustan(index.lines[left].source))
    adj_vals: list[float] = []
    adj_groups: list[str] = []
    adj_aug: list[bool] = []
    for group in index.groups:
        ordered = list(group)
        for pos, i in enumerate(ordered):
            left = index.lines[i]
            if left.line_number is None or not good[i]:
                continue
            for j in ordered[pos + 1 : pos + 4]:
                right = index.lines[j]
                if right.line_number is None or not good[j]:
                    continue
                gap = right.line_number - left.line_number
                if gap < 1 or gap > 2:
                    break
                if index.partner.get(i) == j:
                    continue
                adj_vals.append(float(mat[i] @ mat[j]))
                adj_groups.append(_poem_key(index, i))
                adj_aug.append(is_augustan(left.source))
                break
    return {
        "rhyming_n": len(rhyme_vals),
        "adjacent_n": len(adj_vals),
        "rhyming_mean": _mean(rhyme_vals),
        "adjacent_mean": _mean(adj_vals),
        "gap": None if not rhyme_vals or not adj_vals else _mean(rhyme_vals) - _mean(adj_vals),
        "d": _cohens_d_two(rhyme_vals, adj_vals),
        "se_poem_group": _e7_se(rhyme_vals, rhyme_groups, adj_vals, adj_groups),
        "augustan": _e7_slice(rhyme_vals, rhyme_aug, adj_vals, adj_aug, True),
        "other": _e7_slice(rhyme_vals, rhyme_aug, adj_vals, adj_aug, False),
    }


def _e7_slice(rhyme, rhyme_flag, adj, adj_flag, want: bool) -> dict[str, Any]:
    rv = [v for v, flag in zip(rhyme, rhyme_flag) if flag is want]
    av = [v for v, flag in zip(adj, adj_flag) if flag is want]
    return {
        "rhyming_n": len(rv),
        "adjacent_n": len(av),
        "rhyming_mean": _mean(rv),
        "adjacent_mean": _mean(av),
        "gap": None if not rv or not av else _mean(rv) - _mean(av),
        "d": _cohens_d_two(rv, av),
    }


def _e7_se(rhyme, rhyme_g, adj, adj_g) -> Optional[float]:
    r_by: dict[str, list[float]] = defaultdict(list)
    a_by: dict[str, list[float]] = defaultdict(list)
    for value, group in zip(rhyme, rhyme_g):
        r_by[group].append(value)
    for value, group in zip(adj, adj_g):
        a_by[group].append(value)
    keys = list(set(r_by) | set(a_by))
    if len(keys) < 2:
        return None
    rng = random.Random(DRAW_SEED + 11)
    means = []
    for _ in range(N_BOOT):
        drawn = [keys[rng.randrange(len(keys))] for _key in keys]
        rv = [item for key in drawn for item in r_by.get(key, ())]
        av = [item for key in drawn for item in a_by.get(key, ())]
        if rv and av:
            means.append(sum(rv) / len(rv) - sum(av) / len(av))
    if len(means) < 2:
        return None
    center = sum(means) / len(means)
    var = sum((item - center) ** 2 for item in means) / (len(means) - 1)
    return var ** 0.5


def _cohens_d_two(a: list[float], b: list[float]) -> Optional[float]:
    if len(a) < 2 or len(b) < 2:
        return None
    ma = sum(a) / len(a)
    mb = sum(b) / len(b)
    va = sum((x - ma) ** 2 for x in a) / (len(a) - 1)
    vb = sum((x - mb) ** 2 for x in b) / (len(b) - 1)
    pooled = ((len(a) - 1) * va + (len(b) - 1) * vb) / (len(a) + len(b) - 2)
    if pooled <= 1e-18:
        return None
    return (ma - mb) / (pooled ** 0.5)


def exploratory_report(index: VerseIndex, mat: np.ndarray, good: np.ndarray) -> dict[str, Any]:
    """E1 for draws 0–4, E4 on draw 0, E7. Exploratory poems only."""
    print("packing seeds", flush=True)
    packs, removed_n, never_n = _pack_seeds(index)
    print(f"packed {len(packs)} removed {removed_n} never {never_n}", flush=True)
    embedded = embed_seed_matrix([pack["word"] for pack in packs])
    vectors = np.stack([embedded[pack["word"]] for pack in packs]).astype(np.float32)
    prep = _prepare(index, good)
    draws = []
    for draw in range(N_LINE_DRAWS):
        print(f"draw {draw}", flush=True)
        draws.append(_draw_rows(index, prep, packs, mat, vectors, draw))
        print(
            f"draw {draw} n {draws[-1]['n']} gap {draws[-1]['cosine_gap']}",
            flush=True,
        )
    print("e4", flush=True)
    bands, members = _frequency_bands(index)
    e4 = _e4(packs, mat, vectors, bands, members, draws[0]["_stored"], draws[0]["cosine_gap"])
    print("e7", flush=True)
    for block in draws:
        block.pop("_stored", None)
        block.pop("_seed_gaps", None)
    return {
        "status": "exploratory",
        "confirmation_scored": False,
        "line_draw_key": "DRAW_SEED|draw|<seed>",
        "line_draw_key_note": (
            "The random line is keyed on DRAW_SEED, the draw index, and the seed word. "
            "It is not keyed on the partner word, so it was not rekeyed."
        ),
        "line_draw_key_example": line_draw_key("cat", 0),
        "percentile_rule": PERCENTILE_RULE,
        "lemma_lines_removed": removed_n,
        "primary_seeds": len(packs),
        "never_iliad_seeds": never_n,
        "thresholds": {
            "p_bar": P_BAR,
            "d_bar": D_BAR,
            "min_poem_seeds": MIN_POEM_SEEDS,
            "min_kept": MIN_KEPT,
            "shuffle_constant_unchanged": N_SHUFFLE,
            "e4_shuffles": E4_SHUFFLES,
        },
        "draws": draws,
        "e4": e4,
        "e7": _e7(index, mat, good),
    }
