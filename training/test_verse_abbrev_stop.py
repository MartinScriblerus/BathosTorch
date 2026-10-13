"""Verse Sense display: abbreviation periods are not strong stops."""

from __future__ import annotations

from scriblerus_search import _strong_verse_stop, ensure_sentence_unit


def test_cent_not_strong_verse_stop():
    assert not _strong_verse_stop("In one abundant shower of cent.")
    assert _strong_verse_stop("In one abundant shower of rain.")
    assert _strong_verse_stop("Universal Darkness buries All.")
    assert not _strong_verse_stop("Said Mr.")
    assert _strong_verse_stop("Gore;")  # closed-couplet stop


def test_ensure_sentence_skips_cent_abbrev():
    t = (
        "'Till all the demon makes his full descent\n"
        "In one abundant shower of cent. per cent.,"
    )
    # Still open (comma) — must not amputate at ``cent.``
    out = ensure_sentence_unit(t)
    assert "per cent" in out
    assert out.startswith("'Till all the demon")


if __name__ == "__main__":
    test_cent_not_strong_verse_stop()
    test_ensure_sentence_skips_cent_abbrev()
    print("ok")
