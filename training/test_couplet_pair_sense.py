"""The couplet, fed/led, is the unit. No archive numbers."""

import numpy as np

from training.couplet_overlap import collect, score_links, without_source
from training.couplet_pair_sense import (
    _either,
    couplet_instances,
    leave_off,
    reprint_kind,
    token_overlap,
)


class _Line:
    def __init__(self, end_word, line_number, group, source, text):
        self.end_word = end_word
        self.line_number = line_number
        self.group = group
        self.source = source
        self.text = text


class _Index:
    def __init__(self, lines, groups):
        self.lines = lines
        self.groups = groups


def _index():
    lines = [
        _Line("fed", 1, 0, "one", "The flock was fed"),
        _Line("led", 2, 0, "one", "The lamb was led"),
        _Line("fed", 1, 1, "two", "Another flock was fed"),
        _Line("led", 2, 1, "two", "Another lamb was led"),
        _Line("fed", 1, 2, "three", "A third flock was fed"),
        _Line("dead", 2, 2, "three", "The third flock was dead"),
        _Line("night", 1, 3, "four", "All the long night"),
        _Line("light", 2, 3, "four", "A little light"),
        _Line("bright", 3, 3, "four", "Still more bright"),
    ]
    groups = [[0, 1], [2, 3], [4, 5], [6, 7, 8]]
    keys = {"fed": "ED", "led": "ED", "dead": "ED", "night": "AYT", "light": "AYT", "bright": "AYT"}
    return _Index(lines, groups), keys.get


def test_repeated_couplet_is_the_pair_not_one_word_or_a_triplet():
    index, rhyme_of = _index()
    found = couplet_instances(index, rhyme_of)
    kinds = {frozenset(item["words"]) for item in found}
    assert frozenset(("fed", "led")) in kinds
    assert frozenset(("fed", "dead")) in kinds
    assert frozenset(("night", "light")) not in kinds
    assert all(len(item["lines"]) == 2 for item in found)
    mat = np.eye(9, dtype=np.float64)
    mat[2] = mat[0]
    mat[3] = mat[1]
    bundle = collect(found, np.random.default_rng(0))
    score_links(bundle, mat)
    pairs = [row for row in bundle["full"] if row["words"] == frozenset(("fed", "led"))]
    assert [row["score"] for row in pairs] == [1.0]
    assert pairs[0]["place"] == "cross"
    drawn = [row for row in bundle["controls"]["all"] if row["words"] == frozenset(("fed", "led"))]
    assert drawn and all(row["score"] < 0.01 for row in drawn)
    assert bundle["set_aside"]["exact_reprint"] == 0


def test_leave_off_second_editions_and_the_dunciad_rewrite():
    rol = {"source": "elwin_popeworks", "category": "rol_poem", "text": {"hair": "lock", "swear": "swear"}}
    assert leave_off(rol, rol)
    three = {"source": "dunciad", "category": "threebk_dunciad", "text": {"die": "die", "fly": "fly"}}
    four = {"source": "dunciad", "category": "fourbk_dunciad", "text": {"die": "die", "fly": "fly"}}
    assert leave_off(three, four)
    iliad = {"source": "pope_iliad", "category": "book_05", "text": {"fall": "fall", "wall": "wall"}}
    iliad_b = {"source": "pope_iliad", "category": "book_15", "text": {"fall": "fall", "wall": "wall"}}
    assert not leave_off(iliad, iliad_b)
    saber = {"source": "pope_iliad", "category": "book_08", "text": {"wield": "saber shield", "field": "field"}}
    assert leave_off(saber, iliad)


def test_either_line_can_match_the_other_side():
    mat = np.eye(4, dtype=np.float64)
    left = {"lines": {"breath": 0, "death": 1}}
    right = {"lines": {"breath": 2, "death": 3}}
    mat[2] = mat[1]
    mat[3] = mat[0]
    assert _either(mat, left, right) == 1.0


def _printing(first, second, words=("exceed", "speed")):
    return {"words": frozenset(words), "text": {words[0]: first, words[1]: second}}


def test_a_line_printed_twice_is_a_reprint_even_when_punctuation_differs():
    one = _printing("(Rich were the man whose ample stores exceed", "The prizes purchased by their winged speed;)")
    two = _printing("(Rich were the man, whose ample stores exceed", "The prizes purchased by their winged speed;)")
    assert reprint_kind(one, two) == "exact"
    assert reprint_kind(one, two, near_at=None) == "exact"


def test_a_word_or_two_changed_is_a_near_reprint_and_a_new_couplet_is_not():
    one = _printing("The brave live glorious or lamented die", "On valour's side the odds of combat lie")
    changed = _printing("The brave live glorious or lamented die", "On valour's side the odds of battle lie")
    other = _printing("A lamb was called to die", "Beneath a distant sky they lie")
    assert reprint_kind(one, changed) == "near"
    assert reprint_kind(one, changed, near_at=None) is None
    assert reprint_kind(one, other) is None
    assert token_overlap("Ill fits a chief", "ill fits a chief") == 1.0


def _item(group, source, lines, texts):
    words = frozenset(lines)
    return {
        "group": group,
        "source": source,
        "category": "",
        "words": words,
        "lines": lines,
        "content": {word: frozenset() for word in words},
        "text": texts,
    }


def test_controls_come_from_the_same_place_as_the_pair():
    """Another book of one work is compared with one-word couplets from that work, not from anywhere."""
    pair = ("a", "b")
    items = [
        _item(1, "work", {"a": 0, "b": 1}, {"a": "red sea a", "b": "blue hill b"}),
        _item(2, "work", {"a": 2, "b": 3}, {"a": "green moss a", "b": "gold cup b"}),
        _item(3, "work", {"a": 4, "c": 5}, {"a": "pale road a", "c": "dark wood c"}),
        _item(4, "other", {"a": 6, "d": 7}, {"a": "slow wind a", "d": "fast cloud d"}),
    ]
    bundle = collect(items, np.random.default_rng(0))
    drawn = [row for row in bundle["controls"]["all"] if row["words"] == frozenset(pair)]
    for row in drawn:
        if row["place"] == "same_work":
            assert row["right"]["source"] == row["left"]["source"]
            assert row["right"]["group"] != row["left"]["group"]
        if row["place"] == "cross":
            assert row["right"]["source"] != row["left"]["source"]
    assert {row["place"] for row in drawn} == {"same_work", "cross"}


def test_one_work_can_be_left_out_of_every_pair_and_control():
    items = [
        _item(1, "pope_iliad", {"a": 0, "b": 1}, {"a": "red sea a", "b": "blue hill b"}),
        _item(2, "pope_iliad", {"a": 2, "b": 3}, {"a": "green moss a", "b": "gold cup b"}),
        _item(3, "gay", {"a": 4, "b": 5}, {"a": "pale road a", "b": "dark wood b"}),
        _item(4, "gay", {"a": 6, "c": 7}, {"a": "slow wind a", "c": "fast cloud c"}),
    ]
    bundle = collect(items, np.random.default_rng(0))
    kept = without_source(bundle, "pope_iliad")
    assert all("pope_iliad" not in (row["left"]["source"], row["right"]["source"]) for row in kept["full"])
    for rows in kept["controls"].values():
        assert all("pope_iliad" not in (row["left"]["source"], row["right"]["source"]) for row in rows)
    assert len(bundle["full"]) > len(kept["full"])


def test_same_book_controls_are_matched_by_line_distance():
    from training.couplet_overlap import _type_values, distance_bin, line_distance

    left = {"line_numbers": {"a": 10, "b": 11}}
    right = {"line_numbers": {"a": 410, "b": 411}}
    assert line_distance(left, right) == 399
    assert distance_bin(399) == "d>200"
    assert distance_bin(3) == "d<=10"
    assert distance_bin(None) == "unknown"
    # Pairs: three far apart, scoring 0.4. One close, scoring 0.8.
    pairs = [
        {"bin": "d>200", "score": 0.4, "g1": 1, "g2": 1},
        {"bin": "d>200", "score": 0.4, "g1": 1, "g2": 1},
        {"bin": "d>200", "score": 0.4, "g1": 1, "g2": 1},
        {"bin": "d<=10", "score": 0.8, "g1": 1, "g2": 1},
    ]
    # Controls: near ones agree at 0.6. Far ones agree at 0.2. A mix pooled across distance reads 0.4.
    controls = [
        {"bin": "d<=10", "score": 0.6, "g": 1},
        {"bin": "d<=10", "score": 0.6, "g": 1},
        {"bin": "d>200", "score": 0.2, "g": 1},
        {"bin": "d>200", "score": 0.2, "g": 1},
    ]
    left_mean, right_mean = _type_values(pairs, controls, None)
    # Three quarters of the pairs are far, so the far control counts three quarters.
    assert abs(left_mean - 0.5) < 1e-9
    assert abs(right_mean - (0.75 * 0.2 + 0.25 * 0.6)) < 1e-9
    # A bin with pairs and no control drops out of both sides.
    left_only, right_only = _type_values(pairs, controls[2:], None)
    assert abs(left_only - 0.4) < 1e-9
    assert abs(right_only - 0.2) < 1e-9


def test_collect_tags_each_same_book_pair_and_control_with_a_distance_bin():
    def book_item(lines, numbers, texts, words):
        item = _item(1, "work", dict(zip(words, lines)), texts)
        item["line_numbers"] = dict(zip(words, numbers))
        return item

    one = book_item((0, 1), (10, 11), {"a": "red sea a", "b": "blue hill b"}, ("a", "b"))
    two = book_item((2, 3), (410, 411), {"a": "green moss a", "b": "gold cup b"}, ("a", "b"))
    near = book_item((4, 5), (14, 15), {"a": "pale road a", "c": "dark wood c"}, ("a", "c"))
    bundle = collect([one, two, near], np.random.default_rng(0))
    assert [row["bin"] for row in bundle["full"]] == ["d>200"]
    assert {row["bin"] for row in bundle["controls"]["all"]} == {"d<=10", "d>200"}
