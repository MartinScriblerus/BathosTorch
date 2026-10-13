"""text_clean: ECCO soft hyphens and verse crumb coalesce."""

from __future__ import annotations

from text_clean import (
    clean_display_text,
    coalesce_verse_crumbs,
    ends_with_abbrev_period,
    looks_like_index_blob,
    should_join_verse_crumb,
)


def test_ascii_pipe_soft_hyphen():
    assert clean_display_text("Foun|dation of my Friends") == "Foundation of my Friends"
    assert "hu|mour" not in clean_display_text("best hu|mour, and so")
    assert clean_display_text("best hu|mour, and so") == "best humour, and so"
    # Bare pipe as apparatus stays apparatus-ish; word pipes join.
    assert "|" not in clean_display_text("seem|ingly-uncharitable")


def test_coalesce_dunciad_fleet_ditch_crumbs():
    crumbs = [
        "(As morning-pray'r and flagellation end)",
        "To where",
        "Fleet-ditch",
        "with disemboguing streams",
        "Rolls the large tribute of dead dogs to",
        "Thames,",
        "The King of dykes! than whom no sluice of mud",
        "With deeper sable blots the silver flood.",
    ]
    joined = coalesce_verse_crumbs(crumbs)
    assert any("dead dogs to Thames" in L for L in joined)
    assert any("To where Fleet-ditch with disemboguing streams" in L for L in joined)
    assert should_join_verse_crumb(
        "Rolls the large tribute of dead dogs to", "Thames,"
    )


def test_index_blob_detector():
    blob = (
        "Fleet-ditch Its Nymphs 308 Smedley s Dis coveries there ibid G "
        "Good nature of our Author Instances of it in this work 258 "
        "Good Sense Grammar and desired to give place"
    )
    assert looks_like_index_blob(blob)
    assert not looks_like_index_blob("Rolls the large tribute of dead dogs to Thames,")


def test_cent_abbrev_period_not_crumb_barrier():
    """Sir Balaam: ``cent.`` must not amputate ``per cent.``."""
    assert ends_with_abbrev_period("In one abundant shower of cent.")
    assert not ends_with_abbrev_period("In one abundant shower of rain.")
    assert should_join_verse_crumb(
        "In one abundant shower of cent.",
        "per cent.,",
    )
    joined = coalesce_verse_crumbs(
        [
            "'Till all the demon makes his full descent",
            "In one abundant shower of cent.",
            "per cent.,",
        ]
    )
    assert any("cent. per cent" in L for L in joined)


if __name__ == "__main__":
    test_ascii_pipe_soft_hyphen()
    test_coalesce_dunciad_fleet_ditch_crumbs()
    test_index_blob_detector()
    test_cent_abbrev_period_not_crumb_barrier()
    print("ok")
