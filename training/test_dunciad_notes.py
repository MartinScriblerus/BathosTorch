import dunciad_notes as dn
import scrapers


def test_group_and_author():
    rows = [
        (1, 1, 5, "A note begins."),
        (2, 1, 5, "It continues. Scribl."),
        (3, 1, 6, "Other note."),
    ]
    out = dn.group_note_fragments(rows)
    assert len(out) == 2
    assert out[0][0:2] == (1, 5) and out[0][3] == "Scriblerus"
    assert out[1][3] is None


def test_ver_marker_starts_a_new_note_under_one_line_number():
    import dunciad_notes as dn

    rows = [
        (0, 4, 0, "The Book has a long remark."),
        (1, 4, 0, "It goes on."),
        (2, 4, 0, "Ver. 55. Chromatic tortures] That species of music."),
        (3, 4, 0, "It was languid."),
        (4, 4, 0, "Ver . 71. Fame's posterior Trumpet] Her second mouth."),
    ]
    out = dn.group_note_fragments(rows)
    assert len(out) == 3
    assert out[1][2].startswith("Ver. 55. Chromatic") and "languid" in out[1][2]
    assert out[2][2].startswith("Ver . 71.")


def test_parse_dunciad_footnote_uses_head_lemma_not_body_ver():
    """Wikisource ``Ver . 517`` must not lose to ``Invocation ver. 5``."""
    myst = (
        "Ver . 517. With that a Wizard old, &c .] Here beginneth the celebration "
        "of the greater Mysteries of the Goddess, which the Poet in his "
        "Invocation ver. 5. promised to sing. For when now each Aspirant…"
        "initiateth the Assembly… Hierophant… Initiation into the Mysteries…"
    )
    cup = (
        "Ver . 517, his Cup,—Which whoso tastes, &c .] The Cup of Self-love , "
        "which causes a total oblivion… From ver. 520 to 528."
    )
    sun = (
        "Ver . 11, 12. Sick was the Sun,–The moon-struck Prophet ] The Poet "
        "introduceth this…"
    )
    line, body, remark = scrapers._parse_dunciad_footnote(myst)
    assert line == 517 and not remark and body.startswith("Ver . 517.")
    line, body, remark = scrapers._parse_dunciad_footnote(cup)
    assert line == 517 and not remark
    line, body, remark = scrapers._parse_dunciad_footnote(sun)
    assert line == 11 and not remark

    # Tight period forms still work (three-book style heads).
    line, _, _ = scrapers._parse_dunciad_footnote(
        "Ver. 55. Chromatic tortures] That species of music."
    )
    assert line == 55

    # Book IV opening remark is not a verse cue.
    line, _, remark = scrapers._parse_dunciad_footnote(
        "The Dunciad, Book IV.] This Book may properly be distinguished…"
    )
    assert remark and line is None


def test_book4_html_scrape_keeps_mysteries_initiation_note():
    """Local Book 4 dump must yield the Scriblerus Mysteries note at line 517."""
    import asyncio
    from pathlib import Path

    cache = Path(__file__).resolve().parents[1] / "html_sources" / "dunciad_book4.html"
    if not cache.exists() or cache.stat().st_size < 1000:
        import pytest

        pytest.skip("dunciad_book4.html cache missing")

    out = asyncio.run(scrapers.scraper_dunciad_book4(None, None))
    ftns = out["fourbk_dunciad"]["dunciad_ftns"]
    myst = [
        n
        for n in ftns
        if "initiateth" in (n.text or "").lower()
        or "Hierophant" in (n.text or "")
    ]
    assert len(myst) == 1
    note = myst[0]
    assert note.line_number == 517
    assert note.book_number == 4
    assert "Initiation into the Mysteries" in note.text
    assert getattr(note, "author", None) == "Scriblerus"
    # Cup note is a second seat on the same verse cue — both must survive.
    cup = [n for n in ftns if "Cup of Self-love" in (n.text or "")]
    assert len(cup) == 1 and cup[0].line_number == 517
