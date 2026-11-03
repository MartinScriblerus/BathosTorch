"""Do two rhyming lines share more sense than two lines whose sounds do not match?

Exploratory poems only. The reserved fifth is not read. This is not the
mid-line seed gap. It compares the two lines of a rhyming couplet with
lines that sit in the same place in the poem but do not rhyme, and with
lines whose end-sounds do not match at all.
"""

from __future__ import annotations

import random
from typing import Any, Optional

import numpy as np

from training.sound_sense_hypothesis import (
    DRAW_SEED,
    LENGTH_SLACK,
    VerseIndex,
    rhyme_surface,
)

PAIR_SEED = DRAW_SEED + 17


def _rhyme_key(index: VerseIndex, i: int) -> Optional[str]:
    word = index.lines[i].end_word
    if not word:
        return None
    key = index.rhyme_fn(rhyme_surface(word))
    return str(key) if key else None


def _usable(index: VerseIndex, i: int, good: np.ndarray) -> bool:
    ln = index.lines[i]
    return bool(good[i]) and ln.line_number is not None and bool(ln.end_word)


def rhyming_pairs(index: VerseIndex, good: np.ndarray) -> list[tuple[int, int]]:
    seen: set[tuple[int, int]] = set()
    out: list[tuple[int, int]] = []
    for left, right in index.couplets:
        if not _usable(index, left, good) or not _usable(index, right, good):
            continue
        pair = (min(left, right), max(left, right))
        if pair in seen:
            continue
        seen.add(pair)
        out.append(pair)
    return out


def adjacent_unmatched(
    index: VerseIndex, good: np.ndarray
) -> list[tuple[int, int]]:
    """Next line in the poem, one or two lines away, end-sounds different."""
    out: list[tuple[int, int]] = []
    for group in index.groups:
        ordered = list(group)
        for pos, i in enumerate(ordered):
            if not _usable(index, i, good):
                continue
            key_i = _rhyme_key(index, i)
            if not key_i:
                continue
            left_no = index.lines[i].line_number
            for j in ordered[pos + 1 : pos + 4]:
                if not _usable(index, j, good):
                    continue
                right_no = index.lines[j].line_number
                gap = right_no - left_no
                if gap > 2:
                    break
                if gap < 1:
                    continue
                key_j = _rhyme_key(index, j)
                if not key_j or key_j == key_i:
                    continue
                out.append((i, j))
                break
    return out


def _length_ok(index: VerseIndex, i: int, j: int) -> bool:
    a = max(index.lines[i].n_chars, 1)
    b = index.lines[j].n_chars
    return abs(a - b) / a <= LENGTH_SLACK


def unmatched_elsewhere(
    index: VerseIndex,
    good: np.ndarray,
    anchors: list[int],
) -> list[tuple[int, int]]:
    """One other line per anchor. Different poem, similar length, different end-sound."""
    by_group: dict[int, list[int]] = {}
    for i, ln in enumerate(index.lines):
        if _usable(index, i, good) and _rhyme_key(index, i):
            by_group.setdefault(ln.group, []).append(i)
    groups = list(by_group)
    out: list[tuple[int, int]] = []
    for anchor in anchors:
        key = _rhyme_key(index, anchor)
        if not key:
            continue
        gid = index.lines[anchor].group
        rng = random.Random(f"{PAIR_SEED}|elsewhere|{index.lines[anchor].id}")
        order = groups[:]
        rng.shuffle(order)
        chosen = None
        for other in order:
            if other == gid:
                continue
            pool = [
                j
                for j in by_group[other]
                if _rhyme_key(index, j) != key and _length_ok(index, anchor, j)
            ]
            if not pool:
                continue
            chosen = pool[rng.randrange(len(pool))]
            break
        if chosen is not None:
            out.append((anchor, chosen))
    return out


def pair_cosines(mat: np.ndarray, pairs: list[tuple[int, int]]) -> np.ndarray:
    if not pairs:
        return np.zeros(0, dtype=np.float64)
    left = np.asarray([a for a, _b in pairs], dtype=np.int64)
    right = np.asarray([b for _a, b in pairs], dtype=np.int64)
    return np.einsum("ij,ij->i", mat[left], mat[right]).astype(np.float64)


def summarize(values: np.ndarray) -> dict[str, Any]:
    if values.size == 0:
        return {"n": 0, "mean": None, "p10": None, "p50": None, "p90": None}
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "p10": float(np.percentile(values, 10)),
        "p50": float(np.percentile(values, 50)),
        "p90": float(np.percentile(values, 90)),
    }


def rhyme_comparisons(
    index: VerseIndex, mat: np.ndarray, good: np.ndarray
) -> dict[str, Any]:
    """Rhyming couplets, nearby lines that do not rhyme, and unmatched lines."""
    rhymes = rhyming_pairs(index, good)
    near = adjacent_unmatched(index, good)
    anchors = [left for left, _right in rhymes]
    far = unmatched_elsewhere(index, good, anchors)
    rhyme_cos = pair_cosines(mat, rhymes)
    near_cos = pair_cosines(mat, near)
    far_cos = pair_cosines(mat, far)
    return {
        "status": "exploratory",
        "confirmation_scored": False,
        "rhyming_couplet": summarize(rhyme_cos),
        "adjacent_unmatched_sound": summarize(near_cos),
        "other_poem_unmatched_sound": summarize(far_cos),
        "rhyme_minus_adjacent": (
            None
            if rhyme_cos.size == 0 or near_cos.size == 0
            else float(rhyme_cos.mean() - near_cos.mean())
        ),
        "rhyme_minus_other_poem": (
            None
            if rhyme_cos.size == 0 or far_cos.size == 0
            else float(rhyme_cos.mean() - far_cos.mean())
        ),
    }


def _mean(values: list[float]) -> Optional[float]:
    if not values:
        return None
    return float(sum(values) / len(values))


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: (values[i], i))
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            out[order[k]] = rank
        i = j + 1
    return out


def _rank_corr(left: list[float], right: list[float]) -> Optional[float]:
    n = len(left)
    if n < 3 or n != len(right):
        return None
    a = _ranks(left)
    b = _ranks(right)
    ma = sum(a) / n
    mb = sum(b) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    da = sum((x - ma) ** 2 for x in a) ** 0.5
    db = sum((y - mb) ** 2 for y in b) ** 0.5
    if da <= 1e-12 or db <= 1e-12:
        return None
    return float(num / (da * db))


_BAND_LABELS = ("loosest", "looser", "middle", "closer", "closest")


def summarize_hops(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Sense of a sound hop, split by how closely the end words match.

    The closest band is the check for an inadvertent sense match: if those
    hops are also the closer meanings, picking the best soundalike has
    already picked a sense neighbor.
    """
    usable = [row for row in rows if row.get("sound") is not None and row.get("sense") is not None]
    usable.sort(key=lambda row: (float(row["sound"]), str(row.get("pair") or "")))
    n = len(usable)
    bands: list[dict[str, Any]] = []
    if n:
        for b in range(5):
            lo = b * n // 5
            hi = (b + 1) * n // 5
            chunk = usable[lo:hi]
            bands.append(
                {
                    "band": b + 1,
                    "label": _BAND_LABELS[b],
                    "n": len(chunk),
                    "sound_mean": _mean([float(row["sound"]) for row in chunk]),
                    "sense_mean": _mean([float(row["sense"]) for row in chunk]),
                }
            )
    loosest = bands[0]["sense_mean"] if bands else None
    closest = bands[-1]["sense_mean"] if bands else None
    best_by_pair: dict[str, dict[str, Any]] = {}
    for row in usable:
        key = str(row.get("pair") or "")
        prev = best_by_pair.get(key)
        if prev is None or float(row["sound"]) > float(prev["sound"]):
            best_by_pair[key] = row
    examples = sorted(best_by_pair.values(), key=lambda row: -float(row["sound"]))[:12]
    return {
        "n": n,
        "bands": bands,
        "closest_minus_loosest": (
            None if closest is None or loosest is None else float(closest - loosest)
        ),
        "sound_sense_rank_corr": _rank_corr(
            [float(row["sound"]) for row in usable],
            [float(row["sense"]) for row in usable],
        ),
        "examples": [
            {
                "pair": row.get("pair"),
                "sound": row.get("sound"),
                "sense": row.get("sense"),
                "source": row.get("source"),
                "left": row.get("left"),
                "right": row.get("right"),
            }
            for row in examples
        ],
    }


def sound_hops(index: VerseIndex, mat: np.ndarray, good: np.ndarray) -> dict[str, Any]:
    """Each rhyming couplet is one sound hop. Sound is the end-word match."""
    from training.sound_sense_hypothesis import phonetic_score

    cache: dict[tuple[str, str], float] = {}
    rows: list[dict[str, Any]] = []
    for left, right in rhyming_pairs(index, good):
        a = index.lines[left]
        b = index.lines[right]
        sound = phonetic_score(a.end_word, b.end_word, cache)
        sense = float(mat[left] @ mat[right])
        rows.append(
            {
                "pair": "/".join(sorted((a.end_word, b.end_word))),
                "sound": sound,
                "sense": sense,
                "source": a.source,
                "left": {
                    "end_word": a.end_word,
                    "line_number": a.line_number,
                    "text": a.text,
                },
                "right": {
                    "end_word": b.end_word,
                    "line_number": b.line_number,
                    "text": b.text,
                },
            }
        )
    report = summarize_hops(rows)
    report["status"] = "exploratory"
    report["confirmation_scored"] = False
    return report


def _print_block(label: str, block: dict[str, Any]) -> None:
    if not block.get("n"):
        print(f"{label}: none")
        return
    print(
        f"{label}: n={block['n']} mean={block['mean']:.4f} "
        f"p10={block['p10']:.4f} p50={block['p50']:.4f} p90={block['p90']:.4f}"
    )


def load_explore(db: Any):
    """Exploratory poem lines and their stored vectors. The reserved fifth stays out."""
    from training.sound_sense_hypothesis import (
        attach_embeddings,
        build_index,
        is_confirmation_row,
        load_poem_rows,
        rhyme_key,
    )

    rows = load_poem_rows(db)
    explore = [row for row in rows if not is_confirmation_row(row)]
    by_id = {int(row["id"]): row.get("embedding") for row in explore}
    index = build_index(explore, rhyme_key)
    mat, good = attach_embeddings(index, [by_id.get(ln.id) for ln in index.lines])
    return index, mat, good, len(rows), len(explore)


def iter_rhyme_tests(db: Any):
    """The eye-opening runs: rhyming lines, then the closest sound hops."""
    yield {"type": "status", "preview": "Reading verse lines from the archive…"}
    index, mat, good, n_rows, n_explore = load_explore(db)
    yield {
        "type": "status",
        "preview": f"Scoring rhyming lines against lines whose sound does not match ({n_explore} of {n_rows} verse rows)…",
    }
    rhyme = rhyme_comparisons(index, mat, good)
    yield {"type": "rhyme", "rhyme": rhyme}
    yield {"type": "status", "preview": "Scoring how close each rhyme sounds, and the sense of that hop…"}
    hops = sound_hops(index, mat, good)
    yield {"type": "sound_hops", "sound_hops": hops}
    yield {"type": "done"}


def iter_seed_test(db: Any):
    """The long seed battery. Exploratory poems only."""
    from training.exploratory_sound_sense import exploratory_report

    yield {
        "type": "status",
        "preview": "Reading verse lines. The seed test takes several minutes and does not score the reserved fifth…",
    }
    index, mat, good, _rows, _explore = load_explore(db)
    yield {"type": "status", "preview": "Scoring mid-line seeds, the shuffles, and the rhyme comparison…"}
    report = exploratory_report(index, mat, good)
    yield {"type": "exploratory", "exploratory": report}
    yield {"type": "done"}


def main() -> None:
    from db import SessionLocal
    from training.sound_sense_hypothesis import (
        attach_embeddings,
        build_index,
        is_confirmation_row,
        load_poem_rows,
        rhyme_key,
    )

    db = SessionLocal()
    try:
        rows = load_poem_rows(db)
    finally:
        db.close()
    explore = [row for row in rows if not is_confirmation_row(row)]
    by_id = {int(row["id"]): row.get("embedding") for row in explore}
    print(f"rows {len(rows)} explore {len(explore)}", flush=True)
    index = build_index(explore, rhyme_key)
    mat, good = attach_embeddings(index, [by_id.get(ln.id) for ln in index.lines])
    print(f"verse {len(index.lines)} couplets {len(index.couplets)}", flush=True)
    report = rhyme_comparisons(index, mat, good)
    print("exploratory rhyme comparison. confirmation fifth not scored.", flush=True)
    _print_block("rhyming couplet", report["rhyming_couplet"])
    _print_block("adjacent, sound does not match", report["adjacent_unmatched_sound"])
    _print_block("other poem, sound does not match", report["other_poem_unmatched_sound"])
    print(f"rhyme minus adjacent: {report['rhyme_minus_adjacent']}")
    print(f"rhyme minus other poem: {report['rhyme_minus_other_poem']}")
    hops = sound_hops(index, mat, good)
    print(
        f"sound hop closest minus loosest: {hops['closest_minus_loosest']} "
        f"rank corr {hops['sound_sense_rank_corr']}"
    )
    for band in hops["bands"]:
        print(
            f"  {band['label']}: n={band['n']} sound={band['sound_mean']:.3f} "
            f"sense={band['sense_mean']:.4f}"
        )


if __name__ == "__main__":
    main()
