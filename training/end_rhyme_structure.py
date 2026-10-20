"""End-rhyme versus sense, after couplet and sentence structure.

Exploratory poems only. The reserved fifth is not read. Existing pass
thresholds are not used and are not changed.

Sound, in this file, means the end word only. Slant rhyme, eye rhyme,
interior rhyme, alliteration, assonance, stress, and meter are not computed.
"""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from typing import Any, Optional

import numpy as np

# Declared before any cosine in this design is read.
# Supported only if, for that rhyme definition, the cross-couplet effect has a
# poem-cluster 95% interval above zero, a standardized effect of at least 0.05,
# those two facts still hold with the Iliad left out, and the real effect is
# above at least 95% of the within-poem permutation nulls.
MIN_EFFECT_SD = 0.05
MIN_RHYME_PAIRS = 2000
N_PERM = 1000
N_BOOT = 1000
PAIR_WINDOW = 12
AUDIT_N = 30
FAMILY_FLAG = 0.50
RUN_SEED = 18102026 + 41

SOUND_LIMIT = (
    "Sound here is the end word only. Slant rhyme, eye rhyme, interior rhyme, "
    "alliteration, assonance, stress, and meter are not computed."
)
CLOSING = (
    "This design cannot say whether rhyme itself, apart from couplet and sentence "
    "structure, drives meaning: within a couplet, rhyme and couplet membership are "
    "the same fact, and a rhyme across couplets is a coincidence inside a common "
    "rhyme family. It also cannot say whether any sound feature beyond end-word "
    "rhyme matters. Those features are not measured until the scansion desk is wired in."
)

_SENT_END = re.compile(r"""[.!?…]['"”’)\]]*\s*$""")
_VOWEL = re.compile(r"^([A-Z]+)([012])$")


def sentence_ends(text: str) -> bool:
    return bool(_SENT_END.search(text or ""))


def split_rhyme_run(idxs: list[int]) -> list[list[int]]:
    """A run of 2 is a couplet. A run of 3 is a triplet. Longer runs split from the front."""
    units: list[list[int]] = []
    i = 0
    while i < len(idxs):
        left = len(idxs) - i
        if left >= 4 or left == 2:
            units.append(idxs[i : i + 2])
            i += 2
        elif left == 3:
            units.append(idxs[i : i + 3])
            i += 3
        else:
            break
    return units


def classify_pair(
    *,
    r1: bool,
    r2: bool,
    same_word: bool,
    vowel_a: Optional[str],
    vowel_b: Optional[str],
    coda_a: tuple[str, ...],
    coda_b: tuple[str, ...],
) -> str:
    """Rhyme, identical end word, near-rhyme, buffered control, or unknown pronunciation."""
    if same_word:
        return "same_end_word"
    if r1:
        return "r1"
    if r2:
        return "r2"
    if not vowel_a or not vowel_b:
        return "unpronounced"
    share_vowel = vowel_a == vowel_b
    share_coda = bool(coda_a) and coda_a == coda_b
    if share_vowel or share_coda:
        return "near"
    return "control"


def _phone_parts(phones: Optional[str]) -> tuple[Optional[str], tuple[str, ...]]:
    if not phones:
        return None, ()
    vowel = None
    vowel_at = None
    parts = phones.split()
    for i, phone in enumerate(parts):
        match = _VOWEL.match(phone)
        if match and match.group(2) in {"1", "2"}:
            vowel = match.group(1)
            vowel_at = i
    if vowel_at is None:
        for i, phone in enumerate(parts):
            match = _VOWEL.match(phone)
            if match:
                vowel = match.group(1)
                vowel_at = i
    if vowel_at is None:
        return None, ()
    coda = tuple(phone for phone in parts[vowel_at + 1 :] if not _VOWEL.match(phone))
    return vowel, coda


def content_overlap(tokens_a: set[str], tokens_b: set[str], end_a: str, end_b: str, stops: set[str]) -> int:
    left = {tok for tok in tokens_a if tok not in stops and tok != end_a}
    right = {tok for tok in tokens_b if tok not in stops and tok != end_b}
    return len(left & right)


def _pack(
    sense: np.ndarray,
    rhyme: np.ndarray,
    dist: np.ndarray,
    sent: np.ndarray,
    poem: np.ndarray,
) -> list[dict[str, Any]]:
    """One cell per poem, distance, and sentence, and only where both arms are present."""
    if sense.size == 0:
        return []
    key = poem.astype(np.int64) * 64 + dist.astype(np.int64) * 2 + sent.astype(np.int64)
    order = np.argsort(key, kind="mergesort")
    sense = sense[order]
    rhyme = rhyme[order].astype(bool)
    poem = poem[order]
    key = key[order]
    cuts = np.flatnonzero(np.diff(key)) + 1
    starts = np.concatenate(([0], cuts))
    ends = np.concatenate((cuts, [sense.size]))
    cells = []
    for start, end in zip(starts, ends):
        rh = rhyme[start:end]
        k = int(rh.sum())
        n = end - start
        if k == 0 or k == n:
            continue
        block = sense[start:end]
        cells.append(
            {
                "poem": int(poem[start]),
                "sense": block,
                "k": k,
                "diff": float(block[rh].mean() - block[~rh].mean()),
                "weight": (2.0 * k * (n - k)) / n,
            }
        )
    return cells


def _effect_from_cells(cells: list[dict[str, Any]], sense_size: int, sd: Optional[float]) -> dict[str, Any]:
    if not cells:
        return _empty_effect()
    weights = np.array([cell["weight"] for cell in cells], dtype=np.float64)
    diffs = np.array([cell["diff"] for cell in cells], dtype=np.float64)
    den = float(weights.sum())
    effect = float(np.dot(weights, diffs) / den) if den > 0 else None
    n_r = int(sum(cell["k"] for cell in cells))
    n_c = int(sum(cell["sense"].size - cell["k"] for cell in cells))
    effect_sd = None if effect is None or not sd else effect / sd
    return {
        "effect": effect,
        "effect_sd": effect_sd,
        "sd": sd,
        "n_rhyme": n_r,
        "n_control": n_c,
        "n_pairs": sense_size,
        "low_power": n_r < MIN_RHYME_PAIRS,
    }


def matched_effect(
    sense: np.ndarray,
    rhyme: np.ndarray,
    dist: np.ndarray,
    sent: np.ndarray,
    poem: np.ndarray,
) -> dict[str, Any]:
    """Within poem, distance, and sentence: mean rhyme cosine minus mean control cosine."""
    if sense.size == 0:
        return _empty_effect()
    sd = float(np.std(sense, ddof=1)) if sense.size > 1 else None
    return _effect_from_cells(_pack(sense, rhyme, dist, sent, poem), int(sense.size), sd)


def _empty_effect() -> dict[str, Any]:
    return {
        "effect": None,
        "effect_sd": None,
        "sd": None,
        "n_rhyme": 0,
        "n_control": 0,
        "n_pairs": 0,
        "low_power": True,
    }


def _poem_index(poem: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    poems = np.unique(poem)
    groups = [np.flatnonzero(poem == item) for item in poems]
    return poems, groups


def cluster_bootstrap(
    sense: np.ndarray,
    rhyme: np.ndarray,
    dist: np.ndarray,
    sent: np.ndarray,
    poem: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, Any]:
    cells = _pack(sense, rhyme, dist, sent, poem)
    sd = float(np.std(sense, ddof=1)) if sense.size > 1 else None
    point = _effect_from_cells(cells, int(sense.size), sd)
    by_poem: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for cell in cells:
        by_poem[cell["poem"]].append(cell)
    poems = list(by_poem)
    if len(poems) < 2 or point["effect"] is None:
        point["ci_low"] = None
        point["ci_high"] = None
        return point
    buckets = [by_poem[item] for item in poems]
    draws = np.empty(N_BOOT, dtype=np.float64)
    n = len(poems)
    filled = 0
    for _ in range(N_BOOT):
        pick = rng.integers(0, n, size=n)
        num = 0.0
        den = 0.0
        for i in pick:
            for cell in buckets[i]:
                num += cell["weight"] * cell["diff"]
                den += cell["weight"]
        if den > 0:
            draws[filled] = num / den
            filled += 1
    if filled < 20:
        point["ci_low"] = None
        point["ci_high"] = None
        return point
    point["ci_low"] = float(np.percentile(draws[:filled], 2.5))
    point["ci_high"] = float(np.percentile(draws[:filled], 97.5))
    return point


def permutation_null(
    sense: np.ndarray,
    rhyme: np.ndarray,
    dist: np.ndarray,
    sent: np.ndarray,
    poem: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Shuffle rhyme labels inside each poem, among pairs with the same distance and sentence."""
    cells = _pack(sense, rhyme, dist, sent, poem)
    sd = float(np.std(sense, ddof=1)) if sense.size > 1 else None
    observed = _effect_from_cells(cells, int(sense.size), sd)["effect"]
    if observed is None or not cells:
        return {"observed": observed, "n_perm": 0, "percentile": None, "p_ge": None, "holds": False}
    weights = np.array([cell["weight"] for cell in cells], dtype=np.float64)
    den = float(weights.sum())
    values = [cell["sense"] for cell in cells]
    ks = [cell["k"] for cell in cells]
    nulls = np.empty(N_PERM, dtype=np.float64)
    for draw in range(N_PERM):
        num = 0.0
        for block, k, weight in zip(values, ks, weights):
            choice = rng.choice(block.size, size=k, replace=False)
            picked = float(block[choice].sum())
            total = float(block.sum())
            n = block.size
            diff = picked / k - (total - picked) / (n - k)
            num += weight * diff
        nulls[draw] = num / den
    below = int(np.sum(nulls < observed))
    ge = int(np.sum(nulls >= observed))
    n = N_PERM
    return {
        "observed": observed,
        "n_perm": n,
        "null_mean": float(nulls.mean()),
        "percentile": 100.0 * below / n,
        "p_ge": (ge + 1) / (n + 1),
        "holds": below / n >= 0.95,
    }


def _ols_tightness(y: np.ndarray, tight: np.ndarray, sent: np.ndarray, dist: np.ndarray, same: np.ndarray) -> Optional[float]:
    if y.size < 8 or float(np.std(tight)) < 1e-8:
        return None
    x = np.column_stack(
        [
            tight.astype(np.float64),
            sent.astype(np.float64),
            dist.astype(np.float64),
            same.astype(np.float64),
            np.ones(y.size),
        ]
    )
    beta, *_ = np.linalg.lstsq(x, y.astype(np.float64), rcond=None)
    return float(beta[0])


def dose_response(
    sense: np.ndarray,
    tight: np.ndarray,
    sent: np.ndarray,
    dist: np.ndarray,
    same: np.ndarray,
    poem: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, Any]:
    coef = _ols_tightness(sense, tight, sent, dist, same)
    sd = float(np.std(sense, ddof=1)) if sense.size > 1 else None
    poems, groups = _poem_index(poem)
    draws = []
    if poems.size >= 2 and coef is not None:
        n = poems.size
        for _ in range(N_BOOT):
            pick = rng.integers(0, n, size=n)
            idx = np.concatenate([groups[i] for i in pick])
            fit = _ols_tightness(sense[idx], tight[idx], sent[idx], dist[idx], same[idx])
            if fit is not None:
                draws.append(fit)
    ci_low = float(np.percentile(draws, 2.5)) if len(draws) >= 20 else None
    ci_high = float(np.percentile(draws, 97.5)) if len(draws) >= 20 else None
    return {
        "n": int(sense.size),
        "coef": coef,
        "coef_sd": None if coef is None or not sd else coef / sd,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "note": (
            "CMUdict mismatches on period rhymes make this tightness partly a measure "
            "of dictionary error. " + SOUND_LIMIT
        ),
    }


def _supported(row: dict[str, Any], perm: dict[str, Any], iliad: dict[str, Any]) -> bool:
    def ok(block: dict[str, Any]) -> bool:
        return (
            isinstance(block.get("ci_low"), float)
            and block["ci_low"] > 0
            and isinstance(block.get("effect_sd"), float)
            and block["effect_sd"] >= MIN_EFFECT_SD
        )

    return ok(row) and ok(iliad) and bool(perm.get("holds"))


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _rhyme_units(index, rhyme_of) -> tuple[dict[frozenset[str], int], dict[int, int]]:
    """Direct couplet and triplet pairings. No chain from partner to partner.

    A repeated line number can interleave two poems. That duplicate does not
    count as a line between a couplet. A real intervening line number does.
    """
    partners: set[frozenset[str]] = set()
    unit_of: dict[int, int] = {}
    next_unit = 1
    for group in index.groups:
        ordered = [i for i in group if index.lines[i].line_number is not None]
        numbers = {i: index.lines[i].line_number for i in ordered}
        keys = {i: rhyme_of(index.lines[i].end_word) for i in ordered}
        used: set[int] = set()
        for start, i in enumerate(ordered):
            if i in used or keys[i] is None:
                continue
            run = [i]
            last_pos = start
            last_num = numbers[i]
            for pos in range(start + 1, len(ordered)):
                j = ordered[pos]
                gap = numbers[j] - last_num
                if gap > 2:
                    break
                if gap < 1 or j in used or keys[j] != keys[i]:
                    continue
                if any(last_num < numbers[ordered[k]] < numbers[j] for k in range(last_pos + 1, pos)):
                    continue
                run.append(j)
                last_pos = pos
                last_num = numbers[j]
            used.update(run)
            for unit in split_rhyme_run(run):
                words = [index.lines[line].end_word for line in unit]
                for a in range(len(words)):
                    for b in range(a + 1, len(words)):
                        if words[a] and words[b] and words[a] != words[b]:
                            partners.add(frozenset((words[a], words[b])))
                for line in unit:
                    unit_of[line] = next_unit
                next_unit += 1
    return {pair: 1 for pair in partners}, unit_of


def _features(end_word: str, rhyme_key, phones_for) -> tuple[Optional[str], Optional[str], tuple[str, ...]]:
    from training.sound_sense_hypothesis import rhyme_surface

    surface = rhyme_surface(end_word or "")
    key = rhyme_key(end_word)
    phones = phones_for(surface) or phones_for(end_word or "")
    vowel, coda = _phone_parts(phones)
    return key, vowel, coda


def build_pairs(index, mat: np.ndarray, good: Optional[np.ndarray] = None):
    import prosody_analyzer
    from training.sound_sense_hypothesis import FUNCTION_WORDS, ILIAD_SOURCE, rhyme_key

    phones_for_word_safe = prosody_analyzer.phones_for_word_safe

    cache: dict[str, tuple] = {}

    def features(word: str):
        if word not in cache:
            cache[word] = _features(word, rhyme_key, phones_for_word_safe)
        return cache[word]

    _partner_flag, unit_of = _rhyme_units(index, lambda word: features(word)[0])
    partner_set = set(_partner_flag)
    stops = set(FUNCTION_WORDS)
    rows: list[dict[str, Any]] = []
    counts = Counter()
    for group in index.groups:
        ordered = [i for i in group if index.lines[i].line_number is not None]
        ends = [sentence_ends(index.lines[i].text) for i in ordered]
        prefix = np.cumsum(ends)
        for left, i in enumerate(ordered):
            a = index.lines[i]
            key_a, vowel_a, coda_a = features(a.end_word)
            for right in range(left + 1, len(ordered)):
                b = index.lines[ordered[right]]
                dist = b.line_number - a.line_number
                if dist > PAIR_WINDOW:
                    break
                if dist < 1:
                    continue
                if good is not None and not (good[i] and good[ordered[right]]):
                    continue
                key_b, vowel_b, coda_b = features(b.end_word)
                same_word = bool(a.end_word) and a.end_word == b.end_word
                r2 = bool(key_a) and key_a == key_b
                r1 = frozenset((a.end_word, b.end_word)) in partner_set and not same_word
                kind = classify_pair(
                    r1=r1,
                    r2=r2,
                    same_word=same_word,
                    vowel_a=vowel_a,
                    vowel_b=vowel_b,
                    coda_a=coda_a,
                    coda_b=coda_b,
                )
                counts[kind] += 1
                same_couplet = unit_of.get(i, -1) > 0 and unit_of.get(i) == unit_of.get(ordered[right])
                same_sentence = int(prefix[right - 1] - (prefix[left - 1] if left else 0)) == 0
                rows.append(
                    {
                        "i": i,
                        "j": ordered[right],
                        "poem": a.group,
                        "iliad": int(a.source == ILIAD_SOURCE),
                        "dist": dist,
                        "sent": int(same_sentence),
                        "same_couplet": int(same_couplet),
                        "kind": kind,
                        "r1": int(kind == "r1"),
                        "r2": int(kind in {"r1", "r2"}),
                        "sense": float(mat[i] @ mat[ordered[right]]),
                        "overlap": content_overlap(a.tokens, b.tokens, a.end_word, b.end_word, stops),
                        "key": key_a if kind in {"r1", "r2"} else "",
                        "end_a": a.end_word,
                        "end_b": b.end_word,
                        "text_a": a.text,
                        "text_b": b.text,
                    }
                )
    return rows, counts


def _arrays(rows: list[dict], sense_key: str = "sense"):
    poem_ids = {}
    for row in rows:
        poem_ids.setdefault(row["poem"], len(poem_ids))
    return {
        "sense": np.array([row[sense_key] for row in rows], dtype=np.float64),
        "dist": np.array([row["dist"] for row in rows], dtype=np.int16),
        "sent": np.array([row["sent"] for row in rows], dtype=np.int8),
        "poem": np.array([poem_ids[row["poem"]] for row in rows], dtype=np.int32),
        "iliad": np.array([row["iliad"] for row in rows], dtype=np.bool_),
    }


def _cross(rows: list[dict], positive: str) -> list[dict]:
    out = []
    for row in rows:
        if row["same_couplet"] or row["kind"] == "same_end_word":
            continue
        if positive == "r1" and row["kind"] == "r1":
            out.append(row)
        elif positive == "r2" and row["kind"] in {"r1", "r2"}:
            out.append(row)
        elif row["kind"] == "control":
            out.append(row)
    return out


def _label(rows: list[dict], positive: str) -> np.ndarray:
    if positive == "r1":
        return np.array([row["kind"] == "r1" for row in rows], dtype=bool)
    return np.array([row["kind"] in {"r1", "r2"} for row in rows], dtype=bool)


def _analyze(rows: list[dict], positive: str, rng: np.random.Generator, sense_key: str = "sense") -> dict[str, Any]:
    sample = _cross(rows, positive)
    if sense_key != "sense":
        sample = [row for row in sample if sense_key in row]
    data = _arrays(sample, sense_key)
    rhyme = _label(sample, positive)
    full = cluster_bootstrap(data["sense"], rhyme, data["dist"], data["sent"], data["poem"], rng)
    keep = ~data["iliad"]
    iliad = cluster_bootstrap(
        data["sense"][keep], rhyme[keep], data["dist"][keep], data["sent"][keep], data["poem"][keep], rng
    )
    perm = permutation_null(data["sense"], rhyme, data["dist"], data["sent"], data["poem"], rng)
    return {"full": full, "iliad": iliad, "perm": perm, "supported": _supported(full, perm, iliad)}


def _cell_table(rows: list[dict], rng: np.random.Generator, sense_key: str = "sense") -> list[dict]:
    chosen = [
        row
        for row in rows
        if row["dist"] in (1, 2) and row["kind"] in {"r1", "r2", "control", "same_end_word"} and sense_key in row
    ]
    if not chosen:
        return []
    data = _arrays(chosen, sense_key)
    status = np.array(
        ["R1" if row["kind"] == "r1" else "R2 only" if row["kind"] == "r2" else "control" if row["kind"] == "control" else "same end word" for row in chosen]
    )
    couplet = np.array([row["same_couplet"] for row in chosen])
    labels = sorted({(int(c), int(s), int(d), name) for c, s, d, name in zip(couplet, data["sent"], data["dist"], status)})
    poems, groups = _poem_index(data["poem"])
    boots = {label: [] for label in labels}
    point = {}
    for label in labels:
        c, s, d, name = label
        mask = (couplet == c) & (data["sent"] == s) & (data["dist"] == d) & (status == name)
        values = data["sense"][mask]
        point[label] = (float(values.mean()) if values.size else None, int(values.size))
    n = poems.size
    if n >= 2:
        for _ in range(N_BOOT):
            pick = rng.integers(0, n, size=n)
            idx = np.concatenate([groups[i] for i in pick])
            for label in labels:
                c, s, d, name = label
                mask = (couplet[idx] == c) & (data["sent"][idx] == s) & (data["dist"][idx] == d) & (status[idx] == name)
                if int(mask.sum()) == 0:
                    continue
                boots[label].append(float(data["sense"][idx][mask].mean()))
    table = []
    for label in labels:
        mean, count = point[label]
        draws = boots[label]
        table.append(
            {
                "same_couplet": label[0],
                "same_sentence": label[1],
                "distance": label[2],
                "rhyme": label[3],
                "n": count,
                "mean": mean,
                "ci_low": float(np.percentile(draws, 2.5)) if len(draws) >= 20 else None,
                "ci_high": float(np.percentile(draws, 97.5)) if len(draws) >= 20 else None,
            }
        )
    return table


def _audit(rows: list[dict], rng: random.Random) -> list[str]:
    lines = [SOUND_LIMIT, ""]
    rhyme = [row for row in rows if row["kind"] in {"r1", "r2"} and not row["same_couplet"]]
    control = [row for row in rows if row["kind"] == "control" and not row["same_couplet"]]
    lines.append(f"Cross-couplet rhyming pairs available for the audit: {len(rhyme)}")
    lines.append(f"Cross-couplet buffered non-rhyming pairs available: {len(control)}")
    lines.append("")
    lines.append("Thirty rhyming cross-couplet pairs")
    for row in rng.sample(rhyme, min(AUDIT_N, len(rhyme))):
        lines.append(_pair_line(row))
    lines.append("")
    lines.append("Thirty buffered non-rhyming cross-couplet pairs")
    for row in rng.sample(control, min(AUDIT_N, len(control))):
        lines.append(_pair_line(row))
    lines.append("")
    all_rhyme = [row for row in rows if row["kind"] in {"r1", "r2"}]
    keys = Counter(row["key"] for row in all_rhyme if row["key"])
    total = sum(keys.values())
    top = keys.most_common(5)
    share = (sum(count for _, count in top) / total) if total else 0.0
    lines.append("Five largest rhyme families among rhyming pairs")
    for key, count in top:
        lines.append(f"  {key}: {count} ({count / total:.1%})")
    flag = "FLAG: these five families are more than half of the rhyming pairs." if share > FAMILY_FLAG else "These five families are not more than half."
    lines.append(f"Share: {share:.1%}. {flag}")
    return lines


def _pair_line(row: dict) -> str:
    return (
        f"  d={row['dist']} sent={row['sent']} overlap={row['overlap']} "
        f"sense={row['sense']:.3f} {row['kind']} {row['end_a']}/{row['end_b']} | "
        f"{row['text_a'][:90]} || {row['text_b'][:90]}"
    )


def _effect_lines(title: str, result: dict[str, Any]) -> list[str]:
    full = result["full"]
    iliad = result["iliad"]
    perm = result["perm"]
    verdict = "supported" if result["supported"] else "not supported"
    power = " LOW POWER: fewer than 2,000 matched rhyming pairs." if full["low_power"] else ""
    return [
        title,
        SOUND_LIMIT,
        (
            f"  matched effect {_fmt(full['effect'])} cosine, {_fmt(full['effect_sd'])} SD "
            f"(CI {_fmt(full['ci_low'])} to {_fmt(full['ci_high'])})"
        ),
        f"  matched rhyming pairs {full['n_rhyme']}, matched control pairs {full['n_control']}.{power}",
        (
            f"  Iliad excluded: {_fmt(iliad['effect'])} cosine, {_fmt(iliad['effect_sd'])} SD "
            f"(CI {_fmt(iliad['ci_low'])} to {_fmt(iliad['ci_high'])}); "
            f"matched rhyming pairs {iliad['n_rhyme']}."
            + (" LOW POWER: fewer than 2,000 matched rhyming pairs." if iliad["low_power"] else "")
        ),
        (
            f"  permutation: real effect at percentile {_fmt(perm['percentile'], 1)}, "
            f"one-sided p {_fmt(perm['p_ge'])}, null mean {_fmt(perm.get('null_mean'))}, "
            f"{perm['n_perm']} shuffles"
        ),
        f"  Pre-declared criterion: {verdict}.",
        "",
    ]


def _table_lines(title: str, table: list[dict]) -> list[str]:
    lines = [title, SOUND_LIMIT, "  couplet  sentence  distance  rhyme          N      mean     CI"]
    for row in table:
        lines.append(
            f"  {row['same_couplet']:7d}  {row['same_sentence']:8d}  {row['distance']:8d}  "
            f"{row['rhyme']:<13} {row['n']:6d}  {_fmt(row['mean']):>8}  "
            f"{_fmt(row['ci_low'])} to {_fmt(row['ci_high'])}"
        )
    lines.append("")
    return lines


def _mask_lines(index) -> dict[int, str]:
    from training.sound_sense_hypothesis import tokens_of

    masked = {}
    for i, line in enumerate(index.lines):
        tokens = tokens_of(line.text)
        if len(tokens) < 2:
            continue
        masked[i] = " ".join(tokens[:-1])
    return masked


def _attach_ablation(rows: list[dict], index, masked_vec: dict[int, np.ndarray]) -> None:
    for row in rows:
        left = masked_vec.get(row["i"])
        right = masked_vec.get(row["j"])
        if left is None or right is None:
            continue
        row["sense_masked"] = float(left @ right)


def run_report(index, mat: np.ndarray, good: Optional[np.ndarray] = None, progress=None) -> str:
    def say(message: str) -> None:
        if progress:
            progress(message)

    say("Tagging line pairs.")
    rows, counts = build_pairs(index, mat, good)
    rng_py = random.Random(RUN_SEED)
    rng = np.random.default_rng(RUN_SEED)
    parts = [
        "Exploratory poems only. The reserved fifth is not in this run.",
        SOUND_LIMIT,
        "",
        "Pair universe: same poem, line numbers at most 12 apart. Notes and Latin rows are already dropped.",
        (
            f"Tagged pairs {len(rows)}. same end word {counts['same_end_word']} "
            f"(excluded from the main analyses). near-rhymes excluded from the control: {counts['near']}. "
            f"unpronounced pairs also kept out of the control: {counts['unpronounced']}."
        ),
        f"R1 pairs {counts['r1']}. R2-only pairs {counts['r2']}. buffered control pairs {counts['control']}.",
        "",
    ]
    parts.extend(_audit(rows, rng_py))
    parts.append("")
    say("Cross-couplet tests.")
    r1 = _analyze(rows, "r1", rng)
    r2 = _analyze(rows, "r2", rng)
    parts.append("A. Cross-couplet, matched on distance and sentence, poem fixed by matching.")
    parts.append("A non-rhyming pair fails both R1 and R2 and shares neither the final stressed vowel nor the final consonant cluster.")
    parts.extend(_effect_lines("R1, archive couplet or triplet partners, direct pairing only.", r1))
    parts.extend(_effect_lines("R2, same CMUdict rhyme from the last stressed vowel.", r2))

    say("Within-couplet tightness.")
    structural = [row for row in rows if row["same_couplet"]]
    dose = _dose(structural, rng)
    parts.extend(
        [
            "B. Within couplets and triplets, sense on R2 tightness.",
            SOUND_LIMIT,
            dose["note"],
            (
                f"  N {dose['n']}. tightness coefficient {_fmt(dose['coef'])} cosine per tightness unit, "
                f"{_fmt(dose['coef_sd'])} SD (CI {_fmt(dose['ci_low'])} to {_fmt(dose['ci_high'])})."
            ),
            "  Controls in the regression: same sentence, distance, identical end word.",
            "",
        ]
    )
    say("Structure table.")
    parts.extend(
        _table_lines(
            "C. Mean sense at distances 1 and 2. This is where the earlier 0.021 rhyme-versus-adjacent gap splits into couplet and sentence structure.",
            _cell_table(rows, rng),
        )
    )
    parts.append("D. The permutation result is printed with each rhyme definition in A.")
    parts.append("")
    say("Masking end words and embedding again.")
    _ablate(rows, index, say)
    ab_r1 = _analyze(rows, "r1", rng, "sense_masked")
    ab_r2 = _analyze(rows, "r2", rng, "sense_masked")
    parts.append("E. End word removed from the line, sense recomputed. Stored embeddings are unchanged.")
    parts.extend(_effect_lines("Ablated R1.", ab_r1))
    parts.extend(_effect_lines("Ablated R2.", ab_r2))
    parts.extend(_table_lines("Ablated structure table.", _cell_table(rows, rng, "sense_masked")))
    parts.append(CLOSING)
    parts.append(SOUND_LIMIT)
    return "\n".join(parts)


def _dose(rows: list[dict], rng: np.random.Generator) -> dict[str, Any]:
    from training.sound_sense_hypothesis import phonetic_score

    cache: dict[tuple[str, str], float] = {}

    def tight(a: str, b: str) -> float:
        key = (a, b)
        if key not in cache:
            cache[key] = float(phonetic_score(a, b, cache))
        return cache[key]

    if not rows:
        return dose_response(
            np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), rng
        )
    data = _arrays(rows)
    tightness = np.array([tight(row["end_a"], row["end_b"]) for row in rows], dtype=np.float64)
    same = np.array([row["kind"] == "same_end_word" for row in rows], dtype=np.float64)
    return dose_response(data["sense"], tightness, data["sent"], data["dist"], same, data["poem"], rng)


def _ablate(rows: list[dict], index, say) -> None:
    import ml

    texts = _mask_lines(index)
    keys = list(texts)
    vectors: dict[int, np.ndarray] = {}
    batch = 256
    for start in range(0, len(keys), batch):
        chunk = keys[start : start + batch]
        encoded = ml.embed([texts[i] for i in chunk]).detach().cpu().numpy()
        norms = np.linalg.norm(encoded, axis=1, keepdims=True)
        norms[norms == 0] = 1
        encoded = encoded / norms
        for i, vec in zip(chunk, encoded):
            vectors[i] = vec
        if start % 2048 == 0:
            say(f"Masked embeddings {start + len(chunk)} of {len(keys)}.")
    _attach_ablation(rows, index, vectors)


def main() -> None:
    from db import SessionLocal
    from training.rhyme_pair_sense import load_explore

    db = SessionLocal()
    try:
        index, mat, good, n_rows, n_explore = load_explore(db)
    finally:
        db.close()
    print(f"Exploratory rows {n_explore} of {n_rows}. Indexed lines {len(index.lines)}.", flush=True)
    print(run_report(index, mat, good, progress=print), flush=True)


if __name__ == "__main__":
    main()
