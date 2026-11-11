"""Token Jaccard for the holdout leak check."""

from training.holdout_leak import _leak_kind, token_jaccard


def test_jaccard_is_one_for_the_same_tokens():
    left = frozenset({"close", "meads", "flowers"})
    assert token_jaccard(left, left) == 1.0
    assert token_jaccard(left, frozenset({"close", "meads"})) == 2 / 3


def test_text_family_keeps_a_work_together():
    from training.sound_sense_hypothesis import is_confirmation_row, text_family_key

    iliads_one = {"source": "pope_iliad", "category": "book_01", "book": 1}
    iliads_eight = {"source": "pope_iliad", "category": "book_08", "book": 8}
    assert text_family_key(iliads_one) == text_family_key(iliads_eight) == "pope_iliad|iliad"
    assert is_confirmation_row(iliads_one) == is_confirmation_row(iliads_eight)
    lock_one = {"source": "rape_of_the_lock", "category": "rol_poem", "book": 1}
    lock_three = {"source": "rape_of_the_lock", "category": "rol_poem", "book": 3}
    assert text_family_key(lock_one) == text_family_key(lock_three)
    other_edition = {"source": "volume_one", "category": "rol_poem", "book": 1}
    assert text_family_key(lock_one) != text_family_key(other_edition)


def test_leak_kind_names_the_split():
    reserved = {"source": "rape_of_the_lock", "category": "rol_poem", "book": 1}
    assert _leak_kind(reserved, {"source": "volume_one", "category": "rol_poem", "book": 1}) == "different edition"
    assert _leak_kind(reserved, {"source": "rape_of_the_lock", "category": "rol_1712_poem", "book": 1}) == "same edition, different text"
    assert _leak_kind(reserved, {"source": "rape_of_the_lock", "category": "rol_poem", "book": 3}) == "same text, different book"
