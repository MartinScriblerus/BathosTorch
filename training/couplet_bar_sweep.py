"""Where a repeated couplet clears, as the Similar bar moves.

One line from a Pope poem is the query. The other instance of that couplet
is the line that matters. The curve counts how often that line's cosine
clears each bar, and how many other lines clear with it. Stored MiniLM
vectors only, with the end words still in the line, because that is what Ask
reads. This measures what the Similar bar would surface. It is not the
couplet-sense test, which deletes the end words. The reserved families stay
out. Search is not called.

The comparison is matched. A repeated couplet takes the best of its partners
in one place. The control takes the best of the same number of one-end-word
couplets from that same place, so a type with many partners does not win by
having more draws. Reprints of one line are set aside, as in the couplet test.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from training.couplet_pair_sense import CONTROLS, couplet_instances, leave_off, reprint_kind, token_overlap, NEAR_COPY

RUN_SEED = 18102026 + 44
BARS = (0.20, 0.30, 0.40, 0.50, 0.56, 0.70, 0.80)

POPE_POEMS = frozenset(
    {
        "elwin_popeworks",
        "rape_of_the_lock",
        "volume_one",
        "essay_on_man_1751",
        "moral_essays",
        "dunciad",
        "peri_bathous",
    }
)
ILIAD = "pope_iliad"

PLACES = (
    ("same_book", "Same book"),
    ("same_work", "Another book of the same work"),
    ("same_poet", "Another of Pope's poems"),
    ("iliad", "Pope's Iliad"),
    ("club", "Another Club writer"),
)


def place(query_source: str, query_group: int, partner_source: str, partner_group: int) -> str:
    if query_group == partner_group:
        return "same_book"
    if query_source == partner_source:
        return "same_work"
    if query_source in POPE_POEMS and partner_source in POPE_POEMS:
        return "same_poet"
    if query_source == ILIAD or partner_source == ILIAD:
        return "iliad"
    return "club"


def _line_score(mat: np.ndarray, query_line: int, item: dict) -> float:
    return max(float(mat[query_line] @ mat[other]) for other in item["lines"].values())


def _queries(instances: list[dict]) -> list[dict]:
    by_type: dict[frozenset[str], list[dict]] = defaultdict(list)
    for item in instances:
        by_type[item["words"]].append(item)
    found = []
    for words, group in by_type.items():
        if len(group) < 2:
            continue
        poems = [item for item in group if item["source"] in POPE_POEMS]
        if not poems:
            continue
        query = min(poems, key=lambda item: min(item["lines"].values()))
        partners = [
            item
            for item in group
            if item is not query and reprint_kind(query, item) is None and not leave_off(query, item)
        ]
        if not partners:
            continue
        query_line = min(query["lines"].values())
        found.append(
            {
                "words": words,
                "query": query,
                "query_line": query_line,
                "own": set(query["lines"].values()),
                "partners": partners,
            }
        )
    return found


def sweep(instances: list[dict], mat: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    queries = _queries(instances)
    place_best: dict[str, list[float]] = {key: [] for key, _label in PLACES}
    place_n: dict[str, int] = {key: 0 for key, _label in PLACES}
    control_reps: dict[str, list[float]] = {key: [] for key, _label in PLACES}
    scores = None
    by_word: dict[str, list[dict]] = defaultdict(list)
    for other in instances:
        for word in other["words"]:
            by_word[word].append(other)
    if queries:
        scores = np.stack([mat[item["query_line"]] for item in queries]) @ mat.T
        for i, item in enumerate(queries):
            for line in item["own"]:
                scores[i, line] = -1.0
            query = item["query"]
            seen: dict[str, float] = {}
            counts: dict[str, int] = defaultdict(int)
            for partner in item["partners"]:
                key = place(query["source"], query["group"], partner["source"], partner["group"])
                score = _line_score(mat, item["query_line"], partner)
                seen[key] = max(seen.get(key, score), score)
                counts[key] += 1
            words = item["words"]
            pools: dict[str, list[dict]] = defaultdict(list)
            marked: set[int] = set()
            for word in words:
                for other in by_word[word]:
                    if id(other) in marked or other is query or len(other["words"] & words) != 1:
                        continue
                    if leave_off(query, other):
                        continue
                    shared = next(iter(query["words"] & other["words"]))
                    if token_overlap(query["text"][shared], other["text"][shared]) >= NEAR_COPY:
                        continue
                    marked.add(id(other))
                    pools[place(query["source"], query["group"], other["source"], other["group"])].append(other)
            for key, _label in PLACES:
                if key not in seen:
                    continue
                place_n[key] += 1
                place_best[key].append(seen[key])
                pool = pools.get(key) or []
                if not pool:
                    continue
                take = min(counts[key], len(pool))
                for _ in range(CONTROLS):
                    choice = rng.choice(len(pool), size=take, replace=False)
                    control_reps[key].append(
                        max(_line_score(mat, item["query_line"], pool[int(pick)]) for pick in np.atleast_1d(choice))
                    )
    places = []
    for key, label in PLACES:
        best = np.asarray(place_best[key], dtype=np.float64)
        control = np.asarray(control_reps[key], dtype=np.float64)
        rates = {}
        controls = {}
        for bar in BARS:
            mark = f"{bar:.2f}"
            rates[mark] = float(np.mean(best >= bar)) if best.size else None
            controls[mark] = float(np.mean(control >= bar)) if control.size else None
        places.append(
            {
                "id": key,
                "place": label,
                "types": place_n[key],
                "rates": rates,
                "control": controls,
            }
        )
    crowd = {f"{bar:.2f}": None for bar in BARS}
    if scores is not None:
        for bar in BARS:
            crowd[f"{bar:.2f}"] = float(np.mean(np.sum(scores >= bar, axis=1)))
    return {
        "queries": len(queries),
        "couplets": len(instances),
        "bars": [f"{bar:.2f}" for bar in BARS],
        "places": places,
        "crowd": crowd,
        "default_bar": "0.56",
    }


def iter_bar_sweep(db: Any):
    from training.rhyme_pair_sense import load_explore
    from training.sound_sense_hypothesis import rhyme_key

    yield {"type": "status", "preview": "Reading the exploratory verse…"}
    index, mat, good, n_rows, n_explore = load_explore(db)
    instances = couplet_instances(index, rhyme_key, good)
    yield {
        "type": "status",
        "preview": f"{len(instances)} couplets. Sweeping the Similar bar…",
    }
    report = sweep(instances, mat, np.random.default_rng(RUN_SEED))
    report["poem_rows"] = n_rows
    report["exploratory"] = n_explore
    yield {"type": "bar_sweep", "bar_sweep": report}
    yield {"type": "done"}


def _print(report: dict) -> None:
    print(
        f"Pope-poem queries {report['queries']} of {report['couplets']} couplets.",
        flush=True,
    )
    bars = report["bars"]
    print("place\ttypes\t" + "\t".join(bars), flush=True)
    for row in report["places"]:
        cells = []
        for bar in bars:
            rate = row["rates"].get(bar)
            control = row["control"].get(bar)
            left = "—" if rate is None else f"{rate:.2f}"
            right = "—" if control is None else f"{control:.2f}"
            cells.append(f"{left}/{right}")
        print(f"{row['place']}\t{row['types']}\t" + "\t".join(cells), flush=True)
    crowd = report["crowd"]
    print(
        "lines clearing\t"
        + "\t".join("—" if crowd.get(bar) is None else f"{crowd[bar]:.1f}" for bar in bars),
        flush=True,
    )


if __name__ == "__main__":
    from db import SessionLocal

    db = SessionLocal()
    try:
        for event in iter_bar_sweep(db):
            if event.get("type") == "bar_sweep":
                _print(event["bar_sweep"])
    finally:
        db.close()
