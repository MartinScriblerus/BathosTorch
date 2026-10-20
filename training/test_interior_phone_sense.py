"""Interior phone bigrams leave out the end word, and one shared bigram is not a neighbor."""

from training.interior_phone_sense import (
    MIN_SHARED,
    _eligible,
    _idf_cosine,
    interior_words,
    phone_bigrams,
    same_phone_stem,
    stem_set,
    word_phone_seqs,
)


def test_end_word_and_function_words_are_out():
    words = interior_words("The bright garden light", "light")
    assert words == ["bright", "garden"]
    assert "light" not in words
    assert "the" not in words


def test_end_word_phones_do_not_enter_the_bag():
    kept = phone_bigrams(interior_words("The bright garden light", "light"))
    assert kept == phone_bigrams(["bright", "garden"])
    assert ("L", "AY") not in kept


def test_one_shared_bigram_is_not_a_neighbor():
    gram = ("B", "R")
    other = ("IH", "T")
    extra = ("G", "AA")
    idf = {gram: 1.0, other: 1.0, extra: 1.0}
    score, n_shared = _idf_cosine(
        frozenset({gram, extra}),
        frozenset({gram, other}),
        idf,
        1.0,
        1.0,
    )
    assert n_shared < MIN_SHARED
    assert score == 0.0


def test_phone_prefix_is_the_same_word():
    poet = word_phone_seqs(["poet", "poetry"])
    assert same_phone_stem(poet[:1], poet[1:])
    soft = word_phone_seqs(["soft", "softer"])
    assert same_phone_stem(soft[:1], soft[1:])
    assert not same_phone_stem(
        word_phone_seqs(["pillory"]),
        word_phone_seqs(["every"]),
    )


def test_inflection_is_the_same_word():
    assert stem_set(["locks"]) & stem_set(["lock"])
    assert stem_set(["individuals"]) & stem_set(["individual"])
    assert not (stem_set(["pillory"]) & stem_set(["every"]))


def test_shared_content_word_is_rejected():
    content = [frozenset({"garden"}), frozenset({"garden", "wall"})]
    rhyme = ["AY T", "OW L"]
    tokens = [frozenset({"garden"}), frozenset({"garden", "wall"})]
    assert not _eligible(0, 1, content=content, rhyme=rhyme, tokens=tokens)


def test_same_rhyme_key_is_rejected():
    content = [frozenset({"garden"}), frozenset({"wall"})]
    rhyme = ["AY T", "AY T"]
    tokens = [frozenset({"garden", "light"}), frozenset({"wall", "bright"})]
    assert not _eligible(0, 1, content=content, rhyme=rhyme, tokens=tokens)
