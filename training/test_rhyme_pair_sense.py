"""Rhyming lines are kept apart from lines whose end-sounds do not match."""

from training.rhyme_pair_sense import adjacent_unmatched, rhyming_pairs, summarize_hops
from training.sound_sense_hypothesis import LineRec, VerseIndex

import numpy as np


def _line(i: int, number: int, end: str, group: int = 0) -> LineRec:
    return LineRec(
        i=i,
        id=i + 1,
        source="poem",
        category="verse",
        book=1,
        line_number=number,
        text=f"line {number} {end}",
        end_word=end,
        rhyme=None,
        group=group,
        pos=i,
        n_chars=20,
        tokens=frozenset({"line", end}),
    )


def _index(lines: list[LineRec], couplets: list[tuple[int, int]]) -> VerseIndex:
    keys = {"day": "EY", "bay": "EY", "night": "AYT", "light": "AYT", "man": "AE"}

    def rhyme_fn(word: str):
        return keys.get(word)

    index = VerseIndex(
        lines=lines,
        groups=[[ln.i for ln in lines]],
        rhyme_of={},
        end_rhyme={},
        counts={},
        rhyme_fn=rhyme_fn,
        couplets=couplets,
    )
    return index


def test_adjacent_unmatched_skips_the_rhyming_pair():
    lines = [
        _line(0, 1, "day"),
        _line(1, 2, "bay"),
        _line(2, 3, "man"),
    ]
    index = _index(lines, [(0, 1)])
    good = np.ones(3, dtype=bool)
    assert rhyming_pairs(index, good) == [(0, 1)]
    assert adjacent_unmatched(index, good) == [(0, 2), (1, 2)]


def test_closest_sound_hops_are_reported_apart_from_loose_ones():
    rows = []
    for i in range(12):
        rows.append(
            {
                "pair": f"loose/{i}",
                "sound": 0.1,
                "sense": 0.10,
                "source": "poem",
                "left": {"text": "loose left", "end_word": "loose", "line_number": i},
                "right": {"text": "loose right", "end_word": str(i), "line_number": i + 1},
            }
        )
    for i in range(12):
        rows.append(
            {
                "pair": f"close/{i}",
                "sound": 0.9,
                "sense": 0.40,
                "source": "poem",
                "left": {"text": "close left", "end_word": "close", "line_number": i},
                "right": {"text": "close right", "end_word": str(i), "line_number": i + 1},
            }
        )
    report = summarize_hops(rows)
    assert report["bands"][0]["label"] == "loosest"
    assert report["bands"][-1]["label"] == "closest"
    assert abs(report["closest_minus_loosest"] - 0.30) < 1e-9
    assert report["sound_sense_rank_corr"] > 0.9
    assert len(report["examples"]) == 12
    assert all(str(row["pair"]).startswith("close/") for row in report["examples"])
