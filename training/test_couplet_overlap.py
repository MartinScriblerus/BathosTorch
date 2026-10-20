"""Overlap, the either-line mean of maxes, and poem-group intervals."""

import numpy as np

from training.couplet_overlap import (
    content_overlap,
    group_interval,
    highest_pairs,
)
from training.couplet_pair_sense import _either


def _couplet(group, source, content, lines, text=None):
    words = frozenset(lines)
    return {
        "group": group,
        "source": source,
        "words": words,
        "lines": lines,
        "content": content,
        "text": text or {word: word for word in words},
    }


def test_overlap_ignores_the_rhyme_word():
    left = _couplet(
        1,
        "dunciad",
        {"breath": frozenset({"lamb", "field"}), "death": frozenset({"sleep"})},
        {"breath": 0, "death": 1},
    )
    right = _couplet(
        2,
        "dunciad",
        {"breath": frozenset({"field"}), "death": frozenset({"grave"})},
        {"breath": 2, "death": 3},
    )
    none = _couplet(
        3,
        "gulliver",
        {"breath": frozenset({"coin"}), "death": frozenset({"purse"})},
        {"breath": 4, "death": 5},
    )
    shared, jac = content_overlap(left, right)
    assert shared == 1
    assert jac == 1 / 4
    assert content_overlap(left, none) == (0, 0.0)


def test_either_line_is_the_mean_of_per_line_maxes():
    mat = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.9, 0.2],
            [0.1, 0.4],
        ],
        dtype=np.float64,
    )
    left = {"lines": {"breath": 0, "death": 1}}
    right = {"lines": {"breath": 2, "death": 3}}
    # Per line, the better of the two partners is 0.9 and 0.4. Mean of those maxes is 0.65.
    # The max of the four dots is 0.9. The mean of the four dots is 0.4.
    score = _either(mat, left, right)
    assert abs(score - 0.65) < 1e-9
    assert abs(score - 0.9) > 0.1
    assert abs(score - 0.4) > 0.1


def test_group_interval_drops_a_poem_that_was_not_drawn():
    full = [
        {"words": frozenset(("a", "b")), "place": "same_book", "shared": 0, "jaccard": 0.0,
         "g1": 1, "g2": 1, "score": 1.0},
        {"words": frozenset(("c", "d")), "place": "same_book", "shared": 0, "jaccard": 0.0,
         "g1": 2, "g2": 2, "score": 0.0},
    ]
    controls = [
        {"words": frozenset(("a", "b")), "place": "same_book", "shared": 0, "jaccard": 0.0,
         "g": 1, "score": 0.0},
        {"words": frozenset(("c", "d")), "place": "same_book", "shared": 0, "jaccard": 0.0,
         "g": 2, "score": 0.0},
    ]
    block = group_interval(
        full,
        controls,
        lambda shared, jac: shared == 0,
        "same_book",
        np.random.default_rng(0),
    )
    assert block["n_types"] == 2
    assert block["n_groups"] == 2
    assert abs(block["gap"] - 0.5) < 1e-9
    assert block["ci_low"] is not None


def test_highest_pairs_keep_only_those_above_the_floor():
    rows = [
        {"score": 0.9, "shared": 1, "words": frozenset(("a", "b"))},
        {"score": 0.7, "shared": 0, "words": frozenset(("c", "d"))},
        {"score": 0.8, "shared": 2, "words": frozenset(("e", "f"))},
    ]
    total, kept = highest_pairs(rows, floor=0.7, limit=1)
    assert total == 2
    assert kept[0]["score"] == 0.9
