"""Repeated-couplet gap. The end word is deleted. Words inside the line stay.

Exploratory verse only. The reserved fifth is not loaded.

Either-line score: each line takes the max cosine against the other couplet's
two lines, those two maxes are averaged, and the two directions are averaged.
The line choice is a max. The couplet score is a mean.

The end word is removed because sharing it was the rule that grouped the
lines. A repeated word inside the line is part of the couplet and is kept.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Callable, Optional

import numpy as np

from training.couplet_pair_sense import (
    CONTROLS,
    NEAR_COPY,
    _couplet_content,
    _either,
    couplet_instances,
    leave_off,
    reprint_kind,
    token_overlap,
)

N_BOOT = 1000
RUN_SEED = 18102026 + 45
HIGH_COSINE = 0.70
TOP_N = 30
ILIAD = "pope_iliad"

Stratum = Callable[[int, float], bool]
STRATA: tuple[tuple[str, str, Stratum], ...] = (
    ("all", "End word deleted, other words kept", lambda shared, jac: True),
)
PLACES = (
    ("same_book", "Same book"),
    ("same_work", "Another book of the same work"),
    ("cross", "A different work"),
)


def content_overlap(left: dict, right: dict) -> tuple[int, float]:
    """Non-end-word content overlap of two couplets."""
    one = _couplet_content(left)
    other = _couplet_content(right)
    shared = len(one & other)
    union = len(one | other)
    if union == 0:
        return shared, 0.0
    return shared, shared / union


def pair_place(left: dict, right: dict) -> str:
    if left["group"] == right["group"]:
        return "same_book"
    if left["source"] == right["source"]:
        return "same_work"
    return "cross"


def _decorate(index, instances: list[dict]) -> None:
    for item in instances:
        numbers = {}
        book = None
        for word, line in item["lines"].items():
            rec = index.lines[line]
            numbers[word] = rec.line_number
            book = rec.book
        item["line_numbers"] = numbers
        item["book"] = book


def _by_word(instances: list[dict]) -> dict[frozenset[str], list[dict]]:
    found: dict[str, list[dict]] = defaultdict(list)
    for item in instances:
        for word in item["words"]:
            found[word].append(item)
    return found


def _one_word(query: dict, by_word: dict[str, list[dict]]) -> list[dict]:
    seen: set[int] = set()
    found = []
    for word in query["words"]:
        for other in by_word[word]:
            if other["words"] == query["words"]:
                continue
            if len(other["words"] & query["words"]) != 1:
                continue
            mark = id(other)
            if mark in seen:
                continue
            seen.add(mark)
            found.append(other)
    return found


def _sample(pool: list[dict], rng: np.random.Generator) -> list[dict]:
    if not pool:
        return []
    take = min(CONTROLS, len(pool))
    choice = rng.choice(len(pool), size=take, replace=False)
    return [pool[int(i)] for i in np.atleast_1d(choice)]


DISTANCE_EDGES = (10, 50, 200)


def line_distance(left: dict, right: dict) -> Optional[int]:
    """Lines between two couplets of one book: the closest pair of their lines."""
    a = [n for n in (left.get("line_numbers") or {}).values() if n is not None]
    b = [n for n in (right.get("line_numbers") or {}).values() if n is not None]
    if not a or not b:
        return None
    return min(abs(int(x) - int(y)) for x in a for y in b)


def distance_bin(distance: Optional[int]) -> str:
    if distance is None:
        return "unknown"
    for edge in DISTANCE_EDGES:
        if distance <= edge:
            return f"d<={edge}"
    return f"d>{DISTANCE_EDGES[-1]}"


def _bin_of(place: str, left: dict, right: dict) -> str:
    """Only a same-book pair has a line distance. Pair and control share the bins."""
    if place != "same_book":
        return "all"
    return distance_bin(line_distance(left, right))


def _shared_line_reprint(item: dict, other: dict) -> bool:
    """A control couplet whose shared end-word line is one printing of the same line."""
    word = next(iter(item["words"] & other["words"]))
    return token_overlap(item["text"][word], other["text"][word]) >= NEAR_COPY


def collect(instances: list[dict], rng: np.random.Generator, *, near_copies: bool = True) -> dict[str, Any]:
    """Pair links and one-end-word draws. Scores are filled in later.

    A pair that is one couplet printed twice is set aside (``near_copies``
    widens that to a word or two changed). A one-end-word control is drawn from
    the same place as the pair it is compared with: the same book, another book
    of the same work, or another work. The control is treated like the pair: its
    shared line is not a reprint.
    """
    by_type: dict[frozenset[str], list[dict]] = defaultdict(list)
    by_word = _by_word(instances)
    for item in instances:
        by_type[item["words"]].append(item)
    full = []
    controls: dict[str, list[dict]] = {key: [] for key, _label, _fn in STRATA}
    set_aside: Counter = Counter()
    repeated = 0
    for words, group in by_type.items():
        if len(group) < 2:
            continue
        repeated += 1
        type_groups = {item["group"] for item in group}
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                left, right = group[i], group[j]
                if leave_off(left, right):
                    set_aside["left_off"] += 1
                    continue
                kind = reprint_kind(left, right, NEAR_COPY if near_copies else None)
                if kind:
                    set_aside[f"{kind}_reprint"] += 1
                    continue
                shared, jac = content_overlap(left, right)
                full.append(
                    {
                        "words": words,
                        "place": pair_place(left, right),
                        "shared": shared,
                        "jaccard": jac,
                        "g1": left["group"],
                        "g2": right["group"],
                        "bin": _bin_of(pair_place(left, right), left, right),
                        "left": left,
                        "right": right,
                    }
                )
        pools: dict[int, dict[str, list[dict]]] = {}
        for item in group:
            here: dict[str, list[dict]] = {key: [] for key, _label in PLACES}
            pools[id(item)] = here
            for other in _one_word(item, by_word):
                if leave_off(item, other):
                    continue
                if other["group"] != item["group"] and other["group"] in type_groups:
                    continue
                if near_copies and _shared_line_reprint(item, other):
                    continue
                shared, jac = content_overlap(item, other)
                place = pair_place(item, other)
                here[place].append(
                    {
                        "words": words,
                        "place": place,
                        "shared": shared,
                        "jaccard": jac,
                        "g": item["group"],
                        "bin": _bin_of(place, item, other),
                        "left": item,
                        "right": other,
                    }
                )
        for key, _label, pred in STRATA:
            for item in group:
                for place, _place_label in PLACES:
                    kept = [row for row in pools[id(item)][place] if pred(row["shared"], row["jaccard"])]
                    # Draw inside each distance bin so a same-book control can sit as far
                    # from the couplet as the pair does. Other places have one bin.
                    by_bin: dict[str, list[dict]] = defaultdict(list)
                    for row in kept:
                        by_bin[row["bin"]].append(row)
                    for name in sorted(by_bin):
                        controls[key].extend(_sample(by_bin[name], rng))
    return {
        "full": full,
        "controls": controls,
        "set_aside": set_aside,
        "couplets": len(instances),
        "repeated": repeated,
    }


def score_links(bundle: dict[str, Any], mat: np.ndarray) -> None:
    for row in bundle["full"]:
        row["score"] = _either(mat, row["left"], row["right"])
    for rows in bundle["controls"].values():
        for row in rows:
            row["score"] = _either(mat, row["left"], row["right"])


def _pair_weight(counts: Counter, g1: int, g2: int) -> int:
    if g1 == g2:
        return int(counts[g1])
    return int(counts[g1]) * int(counts[g2])


def _wmean(rows: list[dict], counts: Optional[Counter], *, pair: bool) -> Optional[float]:
    num = 0.0
    den = 0.0
    for row in rows:
        if counts is None:
            weight = 1
        elif pair:
            weight = _pair_weight(counts, row["g1"], row["g2"])
        else:
            weight = int(counts[row["g"]])
        if not weight:
            continue
        num += weight * float(row["score"])
        den += weight
    if den == 0:
        return None
    return num / den


def _usable(full: list[dict], controls: list[dict], pred: Stratum, place: str) -> list[tuple[list[dict], list[dict]]]:
    by_full: dict[frozenset[str], list[dict]] = defaultdict(list)
    by_ctrl: dict[frozenset[str], list[dict]] = defaultdict(list)
    for row in full:
        if row["place"] == place and pred(row["shared"], row["jaccard"]):
            by_full[row["words"]].append(row)
    for row in controls:
        if row["place"] == place and pred(row["shared"], row["jaccard"]):
            by_ctrl[row["words"]].append(row)
    found = []
    for words, pairs in by_full.items():
        drawn = by_ctrl.get(words) or []
        if pairs and drawn:
            found.append((pairs, drawn))
    return found


def _pair_mass(rows: list[dict], counts: Optional[Counter]) -> float:
    if counts is None:
        return float(len(rows))
    return float(sum(_pair_weight(counts, row["g1"], row["g2"]) for row in rows))


def _type_values(
    pairs: list[dict], drawn: list[dict], counts: Optional[Counter]
) -> Optional[tuple[float, float]]:
    """Pair mean and control mean for one end-word pair, matched by distance bin.

    Inside each bin the pairs and the controls are averaged. A bin counts as
    much as the share of the pairs that sit in it. A bin with pairs and no
    control, or a control and no pairs, is dropped from both sides.
    """
    bins: dict[str, tuple[list[dict], list[dict]]] = {}
    for row in pairs:
        bins.setdefault(row.get("bin", "all"), ([], []))[0].append(row)
    for row in drawn:
        bins.setdefault(row.get("bin", "all"), ([], []))[1].append(row)
    num_left = num_right = mass_total = 0.0
    for in_pairs, in_ctrl in bins.values():
        if not in_pairs or not in_ctrl:
            continue
        left = _wmean(in_pairs, counts, pair=True)
        right = _wmean(in_ctrl, counts, pair=False)
        mass = _pair_mass(in_pairs, counts)
        if left is None or right is None or not mass:
            continue
        num_left += mass * left
        num_right += mass * right
        mass_total += mass
    if not mass_total:
        return None
    return num_left / mass_total, num_right / mass_total


def _gap(
    usable: list[tuple[list[dict], list[dict]]], counts: Optional[Counter], *, by_pairs: bool = False
) -> Optional[float]:
    """Mean gap over end-word pairs. ``by_pairs`` weights each pair by how many times it was compared."""
    gaps = []
    weights = []
    for pairs, drawn in usable:
        values = _type_values(pairs, drawn, counts)
        if values is None:
            continue
        gaps.append(values[0] - values[1])
        weights.append(_pair_mass(pairs, counts))
    if not gaps:
        return None
    if by_pairs and sum(weights) > 0:
        return float(np.average(gaps, weights=weights))
    return float(np.mean(gaps))


def _side(usable: list[tuple[list[dict], list[dict]]], *, control: bool) -> Optional[float]:
    means = []
    for pairs, drawn in usable:
        values = _type_values(pairs, drawn, None)
        if values is not None:
            means.append(values[1] if control else values[0])
    if not means:
        return None
    return float(np.mean(means))


def group_interval(
    full: list[dict],
    controls: list[dict],
    pred: Stratum,
    place: str,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Type-level gap. The interval resamples poem groups, not couplet types."""
    usable = _usable(full, controls, pred, place)
    point = _gap(usable, None)
    groups: list[int] = []
    seen: set[int] = set()
    n_pairs = 0
    n_controls = 0
    for pairs, drawn in usable:
        n_pairs += len(pairs)
        n_controls += len(drawn)
        for row in pairs:
            for group in (row["g1"], row["g2"]):
                if group not in seen:
                    seen.add(group)
                    groups.append(group)
        for row in drawn:
            if row["g"] not in seen:
                seen.add(row["g"])
                groups.append(row["g"])
    out = {
        "n_types": len(usable),
        "n_pairs": n_pairs,
        "n_controls": n_controls,
        "n_groups": len(groups),
        "both": _side(usable, control=False),
        "one": _side(usable, control=True),
        "gap": point,
        "gap_by_pairs": _gap(usable, None, by_pairs=True),
        "ci_low": None,
        "ci_high": None,
    }
    if point is None or len(groups) < 2:
        return out
    draws = []
    n = len(groups)
    for _ in range(N_BOOT):
        pick = rng.choice(n, size=n, replace=True)
        counts: Counter = Counter(groups[int(i)] for i in pick)
        gap = _gap(usable, counts)
        if gap is not None:
            draws.append(gap)
    if len(draws) >= 20:
        out["ci_low"] = float(np.percentile(draws, 2.5))
        out["ci_high"] = float(np.percentile(draws, 97.5))
    return out


def highest_pairs(full: list[dict], floor: float = HIGH_COSINE, limit: int = TOP_N) -> tuple[int, list[dict]]:
    above = [row for row in full if float(row.get("score") or 0) > floor]
    above.sort(key=lambda row: (-float(row["score"]), row["shared"], "/".join(sorted(row["words"]))))
    return len(above), above[:limit]


def _line(item: dict, word: str) -> str:
    text = " ".join(str(item["text"][word]).split())
    number = item.get("line_numbers", {}).get(word)
    where = f"L{number}" if number is not None else "L?"
    return f"{where} {word}: {text}"


def _fmt(value: Optional[float]) -> str:
    if value is None:
        return "—"
    return f"{value:.4f}"


def _print_pairs(rows: list[dict], total: int) -> None:
    print(f"Pairs above {HIGH_COSINE:.2f}: {total}. Showing {len(rows)}.", flush=True)
    for rank, row in enumerate(rows, start=1):
        left, right = row["left"], row["right"]
        print(
            f"{rank:2}  {_fmt(row['score'])}  shared {row['shared']}  "
            f"jaccard {row['jaccard']:.2f}  {row['place']}  "
            f"{left['source']} book {left.get('book')}  /  {right['source']} book {right.get('book')}  "
            f"{'/'.join(sorted(row['words']))}",
            flush=True,
        )
        for word in sorted(left["words"]):
            print(f"    {_line(left, word)}", flush=True)
            print(f"    {_line(right, word)}", flush=True)


def without_source(bundle: dict[str, Any], source: str) -> dict[str, Any]:
    """The same bundle with every pair and control that touches one work removed."""

    def keep(row: dict) -> bool:
        return row["left"]["source"] != source and row["right"]["source"] != source

    return {
        **bundle,
        "full": [row for row in bundle["full"] if keep(row)],
        "controls": {key: [row for row in rows if keep(row)] for key, rows in bundle["controls"].items()},
    }


def place_rows(bundle: dict[str, Any], rng: np.random.Generator) -> list[dict[str, Any]]:
    """One row per place. The gap interval resamples poem groups, not couplet types."""
    key, _label, pred = STRATA[0]
    rows = []
    for place, place_label in PLACES:
        block = group_interval(bundle["full"], bundle["controls"][key], pred, place, rng)
        low = block["ci_low"]
        rows.append(
            {
                "place": place_label,
                "both": block["both"],
                "one": block["one"],
                "neither": None,
                "gap": block["gap"],
                "gap_by_pairs": block["gap_by_pairs"],
                "ci_low": low,
                "ci_high": block["ci_high"],
                "types": block["n_types"],
                "pairs": block["n_pairs"],
                "controls": block["n_controls"],
                "groups": block["n_groups"],
                "significant": bool(isinstance(low, float) and low > 0),
            }
        )
    return rows


def section(section_id: str, title: str, note: str, bundle: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    return {
        "id": section_id,
        "title": title,
        "note": note,
        "couplets": bundle.get("couplets"),
        "repeated": bundle.get("repeated"),
        "set_aside": dict(bundle.get("set_aside") or {}),
        "rows": place_rows(bundle, rng),
    }


def main() -> None:
    """The highest-cosine pairs, stored vectors and end words deleted. The table is in couplet_pair_sense."""
    from db import SessionLocal
    from training.couplet_pair_sense import masked_matrix
    from training.rhyme_pair_sense import load_explore
    from training.sound_sense_hypothesis import rhyme_key

    db = SessionLocal()
    try:
        index, mat, good, n_rows, n_explore = load_explore(db)
        print(f"Exploratory rows {n_explore} of {n_rows}.", flush=True)
        instances = couplet_instances(index, rhyme_key, good)
        _decorate(index, instances)
        print(f"Two-line couplets {len(instances)}.", flush=True)
        bundle = collect(instances, np.random.default_rng(RUN_SEED))
        print(f"Set aside: {dict(bundle['set_aside'])}", flush=True)
        score_links(bundle, mat)
        total, rows = highest_pairs(bundle["full"])
        print("Stored vectors, rhyme words still in the line.", flush=True)
        _print_pairs(rows, total)
        masked = masked_matrix(index, instances)
        score_links(bundle, masked)
        masked_total, masked_rows = highest_pairs(bundle["full"])
        print("End words deleted, other words kept.", flush=True)
        _print_pairs(masked_rows, masked_total)
    finally:
        db.close()


if __name__ == "__main__":
    main()
