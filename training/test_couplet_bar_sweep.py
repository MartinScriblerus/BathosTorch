"""Bar sweep bins and rates, without the archive."""

import numpy as np

from training.couplet_bar_sweep import place, sweep


def _item(source, group, lines, words, text):
    return {
        "source": source,
        "group": group,
        "lines": lines,
        "words": frozenset(words),
        "text": text,
    }


def test_place_splits_pope_from_his_iliad_and_the_club():
    assert place("dunciad", 1, "dunciad", 1) == "same_book"
    assert place("dunciad", 1, "dunciad", 2) == "same_work"
    assert place("dunciad", 1, "essay_on_man_1751", 3) == "same_poet"
    assert place("dunciad", 1, "pope_iliad", 4) == "iliad"
    assert place("dunciad", 1, "gulliver", 5) == "club"


def test_sweep_clears_a_close_partner_and_counts_the_crowd():
    # Line 0 is the query. Line 1 is its couplet mate. Line 2 matches the query.
    # Line 3 is a one-word couplet, orthogonal. Line 4 is noise at 0.5.
    mat = np.eye(5, dtype=np.float64)
    mat[2] = mat[0]
    mat[4] = np.array([0.3, 0.0, 0.0, 0.0, np.sqrt(1.0 - 0.09)])
    query = _item(
        "dunciad",
        1,
        {"breath": 0, "death": 1},
        ("breath", "death"),
        {"breath": "A breath", "death": "A death"},
    )
    partner = _item(
        "essay_on_man_1751",
        2,
        {"breath": 2, "death": 3},
        ("breath", "death"),
        {"breath": "Her breath", "death": "Her death"},
    )
    # Partner's death line is index 3, which is orthogonal, so either-line
    # score is the breath line at index 2, cosine 1.
    instances = [query, partner]
    report = sweep(instances, mat, np.random.default_rng(0))
    row = next(item for item in report["places"] if item["id"] == "same_poet")
    assert report["queries"] == 1
    assert row["types"] == 1
    assert row["rates"]["0.56"] == 1.0
    assert row["rates"]["0.80"] == 1.0
    # The query's own two lines are excluded. Line 2 is the partner and clears.
    assert report["crowd"]["0.56"] == 1.0
    assert report["crowd"]["0.20"] == 2.0


def test_control_takes_the_best_of_as_many_draws_as_the_couplet_had_partners():
    """A type with five partners must meet a control with five draws, not a mean of four."""
    mat = np.eye(16, dtype=np.float64)
    query = _item(
        "dunciad", 1, {"a": 0, "b": 1}, ("a", "b"), {"a": "red sea a", "b": "blue hill b"}
    )
    partners = [
        _item(
            "dunciad", 10 + k, {"a": 2 + 2 * k, "b": 3 + 2 * k}, ("a", "b"),
            {"a": f"north {k} road a", "b": f"south {k} lane b"},
        )
        for k in range(5)
    ]
    # Twelve one-end-word couplets from the same work. One of them is a perfect match for the query line.
    controls = []
    for k in range(12):
        controls.append(
            _item(
                "dunciad", 40 + k, {"a": 12 + (k % 3), "z": 12 + (k % 3)}, ("a", "z"),
                {"a": f"east {k} wind a", "z": f"west {k} gale z"},
            )
        )
    mat[12] = mat[0]
    report = sweep([query, *partners, *controls], mat, np.random.default_rng(0))
    row = next(item for item in report["places"] if item["id"] == "same_work")
    assert row["types"] == 1
    # Best-of-five from a pool where about a third are perfect clears 0.80 in most replicates.
    assert row["control"]["0.80"] is not None
    assert row["control"]["0.80"] > 0.5
