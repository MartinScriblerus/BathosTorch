"""Cross-couplet rules. No archive numbers."""

import numpy as np

from training.cross_couplet_rhyme import (
    MIN_EFFECT_SD,
    choose_canonical,
    cluster_reprints,
    design_supported,
    distance_bin,
    effect_holds,
    frequency_band,
    grammar_pair,
    grammar_suffix,
    length_match,
    permute_labels,
    same_lemma,
)


def test_grammar_excludes_lemma_and_suffix_not_a_short_stem():
    assert same_lemma("die", "dies")
    assert same_lemma("slay", "slain")
    assert same_lemma("die", "died")
    assert grammar_pair("walked", "talked")
    assert grammar_suffix("king") is None
    assert not grammar_pair("fed", "led")
    assert not grammar_pair("red", "bed")


def test_distance_and_length_gates():
    assert distance_bin(2) is None
    assert distance_bin(3) == 0
    assert distance_bin(40) == 2
    assert distance_bin(41) == 3
    assert length_match(8, 10, 9, 12)
    assert not length_match(8, 10, 8, 13)
    assert frequency_band(1) == 0
    assert frequency_band(100) == 4


def test_reprint_keeps_the_earlier_line():
    signatures = [("a", "b"), ("a", "b"), ("c",)]
    contents = [frozenset({"a"}), frozenset({"a"}), frozenset({"c"})]
    keys = [("m", 2), ("m", 1), ("m", 3)]
    good = np.array([True, True, True])
    keep = cluster_reprints(signatures, contents, [], [], keys, good)
    assert list(keep) == [False, True, True]
    assert choose_canonical([0, 1], keys) == 1


def test_label_shuffle_stays_inside_the_frequency_band():
    labels = np.array([1, 1, 2, 9])
    bands = np.array([0, 0, 0, 1])
    shuffled = permute_labels(labels, bands, np.random.default_rng(0))
    assert sorted(shuffled[:3]) == [1, 1, 2]
    assert shuffled[3] == 9


def test_criterion_needs_both_definitions_and_the_effect_bar():
    def block(effect, low):
        return {"effect_sd": effect, "ci_low": low, "n_pairs": 10, "n_families": 2, "n_groups": 4}

    good = {
        "A": block(MIN_EFFECT_SD, 0.01),
        "B": block(MIN_EFFECT_SD, 0.01),
        "B_tercile": block(MIN_EFFECT_SD, 0.01),
        "C_iliad": block(MIN_EFFECT_SD, 0.01),
        "C_overlap": block(MIN_EFFECT_SD, 0.01),
        "D": {"holds": True},
    }
    assert design_supported({"R1": good, "R2": good})
    thin = {**good, "A": block(0.04, 0.01)}
    assert not design_supported({"R1": thin, "R2": good})
    assert not effect_holds({"effect_sd": 0.2, "ci_low": -0.01})
