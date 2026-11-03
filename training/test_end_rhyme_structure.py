"""Pair rules for the end-rhyme structure test. No archive numbers."""

from training.end_rhyme_structure import (
    _rhyme_units,
    classify_pair,
    content_overlap,
    matched_effect,
    sentence_ends,
    split_rhyme_run,
)
import numpy as np


class _Line:
    def __init__(self, end_word, line_number):
        self.end_word = end_word
        self.line_number = line_number


class _Index:
    def __init__(self, lines):
        self.lines = lines
        self.groups = [list(range(len(lines)))]


def test_runs_split_from_the_front():
    assert split_rhyme_run([0, 1]) == [[0, 1]]
    assert split_rhyme_run([0, 1, 2]) == [[0, 1, 2]]
    assert split_rhyme_run([0, 1, 2, 3]) == [[0, 1], [2, 3]]
    assert split_rhyme_run([0, 1, 2, 3, 4]) == [[0, 1], [2, 3, 4]]
    assert split_rhyme_run([0]) == []


def test_r1_does_not_chain_across_couplets():
    keys = {"night": "AYT", "light": "AYT", "bright": "AYT", "day": "EY"}
    lines = [
        _Line("night", 1),
        _Line("light", 2),
        _Line("day", 3),
        _Line("light", 4),
        _Line("bright", 5),
    ]
    partners, units = _rhyme_units(_Index(lines), keys.get)
    assert frozenset(("night", "light")) in partners
    assert frozenset(("light", "bright")) in partners
    assert frozenset(("night", "bright")) not in partners
    assert units[0] == units[1]
    assert units[3] == units[4]
    assert units[0] != units[3]


def test_repeated_line_number_does_not_split_a_couplet():
    keys = {"part": "AART", "heart": "AART", "air": "EHR", "hair": "EHR", "night": "AYT", "day": "EY", "light": "AYT"}
    interleaved = [
        _Line("part", 103),
        _Line("air", 103),
        _Line("heart", 104),
        _Line("hair", 104),
    ]
    partners, units = _rhyme_units(_Index(interleaved), keys.get)
    assert frozenset(("part", "heart")) in partners
    assert frozenset(("air", "hair")) in partners
    assert units[0] == units[2]
    assert units[1] == units[3]
    assert units[0] != units[1]
    apart = [_Line("night", 1), _Line("day", 2), _Line("light", 3)]
    partners, units = _rhyme_units(_Index(apart), keys.get)
    assert frozenset(("night", "light")) not in partners
    assert 0 not in units


def test_near_rhyme_is_not_control():
    assert classify_pair(
        r1=False, r2=False, same_word=False, vowel_a="AY", vowel_b="AY", coda_a=("T",), coda_b=("D",)
    ) == "near"
    assert classify_pair(
        r1=False, r2=False, same_word=False, vowel_a="AY", vowel_b="OW", coda_a=("T",), coda_b=("T",)
    ) == "near"
    assert classify_pair(
        r1=False, r2=False, same_word=False, vowel_a="AY", vowel_b="OW", coda_a=("T",), coda_b=("D",)
    ) == "control"
    assert classify_pair(
        r1=False, r2=False, same_word=False, vowel_a="AY", vowel_b="OW", coda_a=(), coda_b=()
    ) == "control"
    assert classify_pair(
        r1=True, r2=True, same_word=True, vowel_a="AY", vowel_b="AY", coda_a=("T",), coda_b=("T",)
    ) == "same_end_word"


def test_sentence_end_is_end_punctuation():
    assert sentence_ends("So tall, so awful, and almost divine!")
    assert sentence_ends('He spoke."')
    assert not sentence_ends("Of aspen tall,")
    assert not sentence_ends("He spoke;")
    overlap = content_overlap(
        frozenset({"of", "aspen", "tall"}),
        frozenset({"the", "aspen", "tree"}),
        "tall",
        "tree",
        {"of", "the"},
    )
    assert overlap == 1


def test_matched_effect_keeps_the_poem_cell():
    sense = np.array([0.40, 0.20, 0.50, 0.10], dtype=float)
    rhyme = np.array([True, False, True, False])
    dist = np.array([3, 3, 3, 3])
    sent = np.array([1, 1, 0, 0])
    poem = np.array([0, 0, 1, 1])
    effect = matched_effect(sense, rhyme, dist, sent, poem)
    assert abs(effect["effect"] - 0.30) < 1e-9
    assert effect["n_rhyme"] == 2
    assert effect["low_power"]
