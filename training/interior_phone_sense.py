"""Interior phones against stored MiniLM, end word removed.

The stored 120-number phoneme block is not the score. It keeps the rhyme
word, it stops at the first twenty phones, and it cannot be turned back
into the transcription. This run builds that same CMU transcription from
the line, drops the end word and the function words, and keeps phone
bigrams inside the remaining words.

A neighbor shares at least two of those bigrams, shares no content word,
and does not share the end-word rhyme key. A control shares none of the
bigrams under the same limits. Sense is the stored MiniLM cosine. The
reserved fifth is not loaded.

One place: the same book. A line from the Dunciad is not paired with a line from the Iliad.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any, Optional

import numpy as np

from training.sound_sense_hypothesis import FUNCTION_WORDS, lemma_forms, tokens_of

N_BOOT = 1000
RUN_SEED = 18102026 + 51
MIN_SHARED = 2
STOP_DF_FRAC = 0.02
MIN_DF = 2
OTHER_TRIES = 40
EXAMPLE_N = 8

_STRESS = re.compile(r"[0-2]")


def interior_words(text: str, end_word: str) -> list[str]:
    end = (end_word or "").lower()
    return [
        tok
        for tok in tokens_of(text)
        if tok not in FUNCTION_WORDS and tok != end and len(tok) > 2
    ]


def stem_set(words: list[str]) -> frozenset[str]:
    """Inflections count as the same word, so lock/locks is not an interior chime."""
    found: set[str] = set()
    for word in words:
        found.update(lemma_forms(word))
    return frozenset(found)


def _phone_seq(word: str) -> tuple[str, ...]:
    import prosody_analyzer

    phones = prosody_analyzer.phones_for_word_safe(word)
    if not phones:
        return ()
    return tuple(_STRESS.sub("", part) for part in phones.split() if part)


def word_phone_seqs(words: list[str]) -> tuple[tuple[str, ...], ...]:
    return tuple(seq for seq in (_phone_seq(word) for word in words) if len(seq) >= 3)


def same_phone_stem(
    one: tuple[tuple[str, ...], ...],
    other: tuple[tuple[str, ...], ...],
) -> bool:
    """poet/poetry and soft/softer share a phone prefix. That is the word, not a chime."""
    for left in one:
        for right in other:
            n = min(len(left), len(right))
            if n >= 3 and left[:n] == right[:n]:
                return True
    return False


def phone_bigrams(words: list[str]) -> frozenset[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for word in words:
        seq = _phone_seq(word)
        for left, right in zip(seq, seq[1:]):
            if left and right:
                found.add((left, right))
    return frozenset(found)


def _idf_cosine(
    one: frozenset[tuple[str, str]],
    other: frozenset[tuple[str, str]],
    idf: dict[tuple[str, str], float],
    norm_one: float,
    norm_other: float,
) -> tuple[float, int]:
    if norm_one <= 0 or norm_other <= 0:
        return 0.0, 0
    shared = one & other
    n_shared = len(shared)
    if n_shared < MIN_SHARED:
        return 0.0, n_shared
    dot = 0.0
    for gram in shared:
        weight = idf.get(gram) or 0.0
        dot += weight * weight
    return dot / (norm_one * norm_other), n_shared


def _norm(grams: frozenset[tuple[str, str]], idf: dict[tuple[str, str], float]) -> float:
    total = 0.0
    for gram in grams:
        weight = idf.get(gram) or 0.0
        total += weight * weight
    return math.sqrt(total)


def _too_near(index, seed: int, other: int) -> bool:
    """The couplet partner sits one or two lines away. Leave that pair out."""
    one = index.lines[seed]
    two = index.lines[other]
    if one.group != two.group:
        return False
    if one.line_number is None or two.line_number is None:
        return False
    return abs(int(one.line_number) - int(two.line_number)) <= 2


def _eligible(
    seed: int,
    other: int,
    *,
    content: list[frozenset[str]],
    rhyme: list[Optional[str]],
    tokens: list[frozenset[str]],
    index=None,
    phones: Optional[list] = None,
) -> bool:
    if seed == other:
        return False
    if tokens[seed] == tokens[other]:
        return False
    if content[seed] & content[other]:
        return False
    key_s, key_o = rhyme[seed], rhyme[other]
    if key_s and key_o and key_s == key_o:
        return False
    if index is not None and _too_near(index, seed, other):
        return False
    if phones is not None and same_phone_stem(phones[seed], phones[other]):
        return False
    return True


def _control(
    seed: int,
    pool: list[int],
    grams: list[frozenset[tuple[str, str]]],
    content: list[frozenset[str]],
    rhyme: list[Optional[str]],
    tokens: list[frozenset[str]],
    rng: np.random.Generator,
    index=None,
    block_source: Optional[str] = None,
    phones: Optional[list] = None,
) -> Optional[int]:
    if len(pool) < 2:
        return None
    for _ in range(OTHER_TRIES):
        other = int(pool[int(rng.integers(0, len(pool)))])
        if block_source and index is not None and index.lines[other].source == block_source:
            continue
        if not _eligible(
            seed,
            other,
            content=content,
            rhyme=rhyme,
            tokens=tokens,
            index=index,
            phones=phones,
        ):
            continue
        if grams[seed] & grams[other]:
            continue
        return other
    return None


def _bootstrap(by_group: dict[int, list[float]], rng: np.random.Generator) -> dict[str, Any]:
    keys = [key for key, rows in by_group.items() if rows]
    if not keys:
        return {"n": 0, "gap": None, "ci95": None}
    observed = [value for key in keys for value in by_group[key]]
    draws = []
    n_keys = len(keys)
    for _ in range(N_BOOT):
        pick = rng.choice(n_keys, size=n_keys, replace=True)
        vals = []
        for slot in pick:
            vals.extend(by_group[keys[int(slot)]])
        if vals:
            draws.append(float(np.mean(vals)))
    draws.sort()
    lo = draws[int(0.025 * (len(draws) - 1))]
    hi = draws[int(0.975 * (len(draws) - 1))]
    return {
        "n": len(observed),
        "n_groups": n_keys,
        "sense_gap": round(float(np.mean(observed)), 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "neighbor_mean": None,
        "control_mean": None,
    }


def _means(rows: list[dict[str, float]]) -> tuple[Optional[float], Optional[float]]:
    if not rows:
        return None, None
    return (
        round(float(np.mean([row["neighbor"] for row in rows])), 4),
        round(float(np.mean([row["control"] for row in rows])), 4),
    )


def compare(index, mat: np.ndarray, good: np.ndarray, rhyme_of) -> dict[str, Any]:
    n = len(index.lines)
    raw: list[frozenset[tuple[str, str]]] = []
    content: list[frozenset[str]] = []
    rhyme: list[Optional[str]] = []
    tokens: list[frozenset[str]] = []
    phones: list[tuple[tuple[str, ...], ...]] = []
    for i, line in enumerate(index.lines):
        tokens.append(line.tokens)
        if not good[i] or not line.end_word:
            raw.append(frozenset())
            content.append(frozenset())
            rhyme.append(None)
            phones.append(())
            continue
        words = interior_words(line.text, line.end_word)
        raw.append(phone_bigrams(words))
        content.append(stem_set(words))
        rhyme.append(rhyme_of(line.end_word))
        phones.append(word_phone_seqs(words))

    df: Counter[tuple[str, str]] = Counter()
    for grams in raw:
        df.update(grams)
    stop_at = max(40, int(STOP_DF_FRAC * n))
    idf = {
        gram: math.log((n + 1) / (count + 1))
        for gram, count in df.items()
        if MIN_DF <= count <= stop_at
    }
    grams = [frozenset(gram for gram in bag if gram in idf) for bag in raw]
    norms = [_norm(bag, idf) for bag in grams]

    rng = np.random.default_rng(RUN_SEED)
    places = {
        "same_book": {"gaps": defaultdict(list), "rows": [], "examples": []},
    }

    for i, line in enumerate(index.lines):
        if not grams[i] or not good[i]:
            continue
        group_controls = [
            j for j in index.groups[line.group] if j != i and good[j]
        ]
        group_candidates = [j for j in group_controls if grams[j]]
        jobs = (("same_book", group_candidates, group_controls),)
        for place, candidates, controls in jobs:
            best_j = None
            best_s = 0.0
            best_n = 0
            for j in candidates:
                if index.lines[j].group != line.group:
                    continue
                if not _eligible(
                    i,
                    j,
                    content=content,
                    rhyme=rhyme,
                    tokens=tokens,
                    index=index,
                    phones=phones,
                ):
                    continue
                score, n_shared = _idf_cosine(grams[i], grams[j], idf, norms[i], norms[j])
                if score > best_s:
                    best_s = score
                    best_j = j
                    best_n = n_shared
            if best_j is None:
                continue
            control = _control(
                i,
                controls,
                grams,
                content,
                rhyme,
                tokens,
                rng,
                index,
                None,
                phones,
            )
            if control is None:
                continue
            neighbor_sense = float(mat[i] @ mat[best_j])
            control_sense = float(mat[i] @ mat[control])
            gap = neighbor_sense - control_sense
            bucket = places[place]
            bucket["gaps"][line.group].append(gap)
            bucket["rows"].append({"neighbor": neighbor_sense, "control": control_sense})
            bucket["examples"].append(
                {
                    "phone": round(best_s, 4),
                    "shared_bigrams": best_n,
                    "sense_neighbor": round(neighbor_sense, 4),
                    "sense_control": round(control_sense, 4),
                    "seed": line.text,
                    "neighbor": index.lines[best_j].text,
                    "shared": sorted(
                        f"{a}-{b}" for a, b in (grams[i] & grams[best_j])
                    )[:8],
                }
            )

    out = {}
    for offset, (place, bucket) in enumerate(places.items()):
        block = _bootstrap(bucket["gaps"], np.random.default_rng(RUN_SEED + 1 + offset))
        neighbor_mean, control_mean = _means(bucket["rows"])
        block["neighbor_mean"] = neighbor_mean
        block["control_mean"] = control_mean
        examples = sorted(bucket["examples"], key=lambda row: -row["phone"])[:EXAMPLE_N]
        block["examples"] = examples
        out[place] = block
    out["note"] = (
        "Interior CMU phone bigrams, end word and function words removed. "
        "Neighbor shares at least two bigrams, no content word or inflection, "
        "and no word whose phones are a prefix of a word on the other line. "
        "End-word rhyme keys differ. Control shares no kept bigram. "
        "Both lines are in the same book. A different work is not a pair. "
        "Sense is stored MiniLM. The reserved fifth is not in this run. "
        "The stored 120-number phoneme block is not read."
    )
    out["n_lines"] = n
    out["n_bigram_types"] = len(idf)
    return out


def main() -> None:
    import json

    from db import SessionLocal
    from training.rhyme_pair_sense import load_explore
    from training.sound_sense_hypothesis import rhyme_key

    db = SessionLocal()
    try:
        index, mat, good, n_rows, n_explore = load_explore(db)
    finally:
        db.close()
    print(
        f"Exploratory verse lines {n_explore} of {n_rows}. Reserved fifth not scored.",
        flush=True,
    )
    report = compare(index, mat, good, rhyme_key)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
