"""Write the highest stored couplet pairs for the Figures page.

Exploratory verse only. Stored MiniLM cosine, rhyme words still in the line.
Either-line score: max against the other couplet's two lines, then the mean
of those maxes, then the mean of both directions.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from training.couplet_overlap import content_overlap, pair_place
from training.couplet_pair_sense import _either, _norm, couplet_instances

OUT = Path(__file__).resolve().parents[1] / "scribler-bot" / "public" / "high_couplet_pairs.json"
FLOOR = 0.70


def _decorate(index, instances: list[dict]) -> None:
    for item in instances:
        numbers = {}
        book = None
        category = None
        for word, line in item["lines"].items():
            rec = index.lines[line]
            numbers[word] = rec.line_number
            book = rec.book
            category = rec.category
        item["line_numbers"] = numbers
        item["book"] = book
        item["category"] = category
        item["norm"] = tuple(sorted(_norm(item["text"][word]) for word in item["words"]))


def _blob(item: dict) -> str:
    return " ".join(str(item["text"][word]) for word in item["words"]).lower()


_OMIT = "omit"


def _reading(left: dict, right: dict) -> tuple[str, str]:
    """Name a couplet the same printing says again. A second edition is left off."""
    blob = _blob(left) + " " + _blob(right)
    if "saber shield" in blob:
        return (_OMIT, "")
    cats = {str(left["category"]), str(right["category"])}
    if any(cat.startswith("threebk_dunciad") for cat in cats) and any(
        cat.startswith("fourbk_dunciad") for cat in cats
    ):
        return (_OMIT, "")
    if left["source"] == "rape_of_the_lock" and "rol_poem" in cats:
        return (_OMIT, "")
    same_place = left["source"] == right["source"] and left["category"] == right["category"] and left["book"] == right["book"]
    if (
        same_place
        and left["source"] == "gay_shepherds_week"
        and left["words"] == frozenset(("around", "ground"))
        and "turn me thrice" in blob
    ):
        return (
            "Thursday refrain",
            "Gay’s Thursday burden. The sayings are one refrain, so the list keeps a single row.",
        )
    if same_place:
        return ("said again in the same book", "The same printing says the couplet twice.")
    if left["source"] == right["source"]:
        return ("said again in another book", "The same printing says the couplet in two books.")
    return ("another work", "The couplet is quoted in a different work.")


def _side(item: dict, word: str) -> dict:
    return {
        "source": item["source"],
        "category": item["category"],
        "book": item["book"],
        "line_number": item["line_numbers"].get(word),
        "end_word": word,
        "text": " ".join(str(item["text"][word]).split()),
    }


def build(index, mat, good, rhyme_of) -> dict:
    instances = couplet_instances(index, rhyme_of, good)
    _decorate(index, instances)
    repeats: Counter = Counter()
    by_type: dict = defaultdict(list)
    for item in instances:
        repeats[(item["source"], item["category"], item["book"], item["norm"])] += 1
        by_type[item["words"]].append(item)
    found = []
    counts: Counter = Counter()
    for group in by_type.values():
        if len(group) < 2:
            continue
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                left, right = group[i], group[j]
                if left["norm"] == right["norm"] and left["text"] == right["text"]:
                    continue
                score = _either(mat, left, right)
                if score <= FLOOR:
                    continue
                shared, jac = content_overlap(left, right)
                label, detail = _reading(left, right)
                if label == _OMIT:
                    continue
                counts[label] += 1
                words = sorted(left["words"])
                found.append(
                    {
                        "score": round(score, 4),
                        "shared": shared,
                        "jaccard": round(jac, 2),
                        "place": pair_place(left, right),
                        "label": label,
                        "detail": detail,
                        "words": "/".join(words),
                        "left": [_side(left, word) for word in words],
                        "right": [_side(right, word) for word in words],
                    }
                )
    found.sort(key=lambda row: (-row["score"], row["words"]))
    shown = _show(found, by_type)
    cross = [row for row in found if row["label"] == "another work"]
    return {
        "floor": FLOOR,
        "above": len(found),
        "labels": dict(counts),
        "cross_edition": cross[:8],
        "note": (
            "Stored MiniLM cosine, rhyme words still in the line. "
            "These are couplets the same printing says again. "
            "A second edition of The Rape of the Lock is left off, and so is the four-book "
            "Dunciad where it rewrites the three-book ending. "
            "Gay’s Thursday refrain is one row. "
            "The Similar bar is a floor, so these lines still clear 0.56 and 0.70. "
            "Sound here is the end word only. "
            "The reserved fifth is not scored."
        ),
        "pairs": shown,
    }


_SHOW_ORDER = (
    "said again in the same book",
    "said again in another book",
    "Thursday refrain",
)


def _show(found: list[dict], by_type: dict) -> list[dict]:
    """The high pairs a reader can check, with the refrain kept once."""
    high = [row for row in found if row["score"] >= 0.993]
    refrain_n = 0
    for item in by_type.get(frozenset(("around", "ground")), ()):
        if item["source"] != "gay_shepherds_week" or item["category"] != "shepherds_thursday":
            continue
        if "turn me thrice" in _blob(item):
            refrain_n += 1
    kept = []
    saw_refrain = False
    for row in high:
        if row["label"] == "Thursday refrain":
            if saw_refrain:
                continue
            saw_refrain = True
            row = dict(row)
            row["label"] = f"Thursday refrain, {refrain_n} times"
            row["detail"] = (
                f"The burden occurs {refrain_n} times in Thursday. "
                "Those sayings are one refrain, so they take one row."
            )
        kept.append(row)
    rank = {name: i for i, name in enumerate(_SHOW_ORDER)}
    kept.sort(key=lambda row: (rank.get(row["label"].split(",")[0], 9), -row["score"], row["words"]))
    return kept


def main() -> None:
    from db import SessionLocal
    from training.sound_sense_hypothesis import (
        attach_embeddings,
        build_index,
        is_poem_group_confirmation,
        load_poem_rows,
        rhyme_key,
    )

    db = SessionLocal()
    try:
        rows = load_poem_rows(db)
    finally:
        db.close()
    explore = [row for row in rows if not is_poem_group_confirmation(row)]
    by_id = {int(row["id"]): row.get("embedding") for row in explore}
    index = build_index(explore, rhyme_key)
    mat, good = attach_embeddings(index, [by_id.get(ln.id) for ln in index.lines])
    report = build(index, mat, good, rhyme_key)
    report["exploratory_rows"] = len(explore)
    report["poem_rows"] = len(rows)
    report["split"] = "poem group (edition, text, and book). The text-family reserved rows are not in this list and are not scored."
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Pairs above {FLOOR:.2f}: {report['above']}. Labels {report['labels']}.", flush=True)
    print(f"Wrote {OUT}", flush=True)
    for row in report.get("cross_edition") or []:
        print(
            f"cross-edition {row['score']:.4f} {row['words']} "
            f"{row['left'][0]['source']} {row['left'][0]['category']} / "
            f"{row['right'][0]['source']} {row['right'][0]['category']}",
            flush=True,
        )
    for rank, row in enumerate(report["pairs"], start=1):
        print(
            f"{rank:2} {row['score']:.4f} {row['label']} {row['words']} "
            f"{row['left'][0]['source']} {row['left'][0]['category']} book {row['left'][0]['book']} / "
            f"{row['right'][0]['source']} {row['right'][0]['category']} book {row['right'][0]['book']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
