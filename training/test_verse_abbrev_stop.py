"""Verse Sense display: abbreviation periods are not strong stops."""

from __future__ import annotations

from scriblerus_search import (
    _strong_verse_stop,
    _verse_image_span,
    ensure_sentence_unit,
)


def test_cent_not_strong_verse_stop():
    assert not _strong_verse_stop("In one abundant shower of cent.")
    assert _strong_verse_stop("In one abundant shower of rain.")
    assert _strong_verse_stop("Universal Darkness buries All.")
    assert not _strong_verse_stop("Said Mr.")
    assert _strong_verse_stop("Gore;")  # closed-couplet stop


def test_semicolon_line_keeps_the_picture_through_the_period():
    """A couplet pause is not the end of the description."""
    lines = [
        "First, dire Chimaera's conquest was enjoin'd;",
        "A mingled monster of no mortal kind!",
        "Behind, a dragon's fiery tail was spread;",
        "A goat's rough body bore a lion's head;",
        "Her pitchy nostrils flaky flames expire;",
        "Her gaping throat emits infernal fire.",
        '"This pest he slaughter\'d, (for he read the skies,',
    ]
    assert _verse_image_span(lines, 2) == (1, 6)
    assert _verse_image_span(["The feast was done."], 0) is None


def test_ensure_sentence_skips_cent_abbrev():
    t = (
        "'Till all the demon makes his full descent\n"
        "In one abundant shower of cent. per cent.,"
    )
    # Still open (comma) — must not amputate at ``cent.``
    out = ensure_sentence_unit(t)
    assert "per cent" in out
    assert out.startswith("'Till all the demon")


def test_ensure_sentence_does_not_cut_at_essay_colon():
    """Prose intro + quote: colon is not the sentence end."""
    t = (
        "thus wrote to the unknown author, on the first publication of the "
        'said Essay: "I must own, after the reception which the vilest and '
        "most immoral ribaldry hath lately met with, I was surprised to see "
        'what I had long despaired, a performance deserving the name of a poet.'
    )
    out = ensure_sentence_unit(t)
    assert "I must own" in out
    assert out.rstrip().endswith("poet.")
    assert not out.rstrip().endswith("Essay:")


if __name__ == "__main__":
    test_cent_not_strong_verse_stop()
    test_semicolon_line_keeps_the_picture_through_the_period()
    test_ensure_sentence_skips_cent_abbrev()
    print("ok")


def test_lexical_sentence_keeps_dr_title_with_name():
    import scriblerus_search as s

    t = "Naut. Much joy to the learned Dr. Fossile. To have a mummy, all in one day."
    assert s._sentence_containing_lexical(t, "Fossile") == "Much joy to the learned Dr. Fossile."
