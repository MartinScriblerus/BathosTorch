"""text_clean: ECCO soft hyphens and verse crumb coalesce."""

from __future__ import annotations

from text_clean import (
    clean_display_text,
    coalesce_verse_crumbs,
    ends_with_abbrev_period,
    is_editor_prose_in_verse,
    looks_like_index_blob,
    should_join_verse_crumb,
    strip_annotator_attribution,
)


def test_peri_bathous_split_n_rejoins():
    """A soft-wrap that ate the letter n comes back as the word."""
    from training import period_vocab

    period_vocab.set_freq_dicts(
        {
            "me": 5000,
            "tion": 330,
            "mention": 10520,
            "whe": 1,
            "ever": 8000,
            "whenever": 5207,
            "the": 100000,
            "next": 4000,
            "in": 100000,
            "deed": 5000,
            "indeed": 8000,
            "to": 100000,
            "gue": 2,
            "tongue": 9000,
        }
    )
    try:
        assert (
            clean_display_text(
                "Of styles we shall me tion only the principal"
            )
            == "Of styles we shall mention only the principal"
        )
        assert clean_display_text("whe ever they thrust") == "whenever they thrust"
        assert clean_display_text("mother to gue") == "mother tongue"
        # The two-character sequence backslash-n inside a word.
        assert clean_display_text("me\\ntion") == "mention"
        assert clean_display_text("the next day") == "the next day"
        assert clean_display_text("in deed") == "in deed"
    finally:
        period_vocab.reset_cache()


def test_dropped_leading_n_restores_nuptial():
    """Gay's nuptial bed lost its opening n. Real words keep theirs."""
    from training import period_vocab

    period_vocab.set_freq_dicts(
        {
            "uptial": 0,
            "nuptial": 899,
            "ightly": 0,
            "nightly": 723,
            "atures": 0,
            "natures": 1008,
            "umber": 0,
            "number": 31890,
            "omen": 579,
            "nomen": 472,
            "ever": 8000,
            "never": 9000,
            "ether": 191,
            "nether": 341,
            "in": 100000,
            "oxious": 0,
            "noxious": 916,
            "innoxious": 400,
            "or": 100000,
            "atus": 0,
            "natus": 179,
            "ornatus": 200,
        }
    )
    try:
        assert (
            clean_display_text(
                "One only daughter blest his uptial bed,\n"
                "Who from her infant hand the poultry fed:"
            )
            == "One only daughter blest his nuptial bed,\n"
            "Who from her infant hand the poultry fed:"
        )
        assert clean_display_text("o'er the ightly dew") == "o'er the nightly dew"
        assert clean_display_text("Calm ature's image") == "Calm nature's image"
        assert clean_display_text("Whose umber\u2019d arms") == "Whose umber\u2019d arms"
        assert clean_display_text("With words of omen") == "With words of omen"
        assert clean_display_text("for ever") == "for ever"
        assert clean_display_text("this ether world") == "this ether world"
        assert (
            clean_display_text("The good man walked in oxious through his age.")
            == "The good man walked innoxious through his age."
        )
        assert clean_display_text("crines or atus amaro") == "crines ornatus amaro"
        period_vocab.set_freq_dicts(
            {
                "atus": 0,
                "natus": 179,
                "or": 100000,
            }
        )
        assert clean_display_text("crines or atus amaro") == "crines or atus amaro"
    finally:
        period_vocab.reset_cache()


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


def test_short_exclamation_joins_its_own_line():
    """A two-word stop is not the couplet when the next row continues in lowercase."""
    assert should_join_verse_crumb("Blest paper-credit!", "last and best supply!")
    assert not should_join_verse_crumb(
        "Universal Darkness buries All.",
        "the next couplet must not stick.",
    )
    joined = coalesce_verse_crumbs(
        [
            "Blest paper-credit!",
            "last and best supply!",
            "That lends corruption lighter wings to fly!",
        ]
    )
    assert joined[0] == "Blest paper-credit! last and best supply!"
    assert "fly" in joined[1]
    assert not should_join_verse_crumb("Virg.", "ibid.")
    assert not should_join_verse_crumb("F. Stop!", "stop!")
    assert not should_join_verse_crumb(
        "Ye gods! shall Cibber's son, without rebuke!",
        "sit crowned with honours.",
    )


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


def test_editor_prose_in_verse_rejects_elwin_philips():
    from text_clean import is_volume_one_poem_line_leak

    assert is_editor_prose_in_verse(
        "Inferior to the Pastorals of Pope in polish and versification, "
        "the Pastorals of Philips are, on the whole, superior in their substance."
    )
    assert is_editor_prose_in_verse(
        "He is a warbler who whistles an old tune, but he is not without a few "
        "notes which have a semblance of originality, and these are wanting in his accuser."
    )
    assert is_editor_prose_in_verse("[Pg 247]")
    assert not is_editor_prose_in_verse(
        "Soon as the flocks shook off the nightly dews,"
    )
    # Couplets / Motif-pole prose must stay searchable (length alone ≠ editor leak).
    couplet = (
        "Where slaves once more their native land behold,\n"
        "No fiends torment, no christians thirst for gold!"
    )
    assert len(couplet) > 95
    assert not is_editor_prose_in_verse(couplet)
    assert is_volume_one_poem_line_leak(couplet)
    assert is_editor_prose_in_verse(
        "Ver . 473. Make Nature still ] This relates to such as being ashamed "
        "to assert a mere Mechanic Cause, and have had recourse to a certain "
        "Plastic Nature, Elastic Fluid, Subtile Matter, &c."
    )


def test_shepherd_week_keeps_real_n():
    """Newline-as-n repair must not turn when/sonnets into whe/so nets."""
    samples = [
        "Now write my sonnets in a Book,",
        "Sweet is my toil when Blouzelind is near,",
        "When Sparabella pensive and forlorn,",
        "Had snatch'd Queen Anne to Elizabeth,",
        "Oh, may'st thou henceforth sweetly sleep.",
        "Yon Emperor's packets be delay'd;",
    ]
    for sample in samples:
        assert clean_display_text(sample) == sample


def test_strip_annotator_attribution():
    assert (
        strip_annotator_attribution(
            "And hung with humid pearls the lowly shrub appears.—Wakefield."
        )
        == "And hung with humid pearls the lowly shrub appears."
    )


def test_split_exclamation_expands_and_a_finished_line_stays():
    """Display join heals a short !/? shard. A line that already searches is left alone."""
    import pytest
    from sqlalchemy import text

    try:
        from db import SessionLocal
        from scriblerus_search import expand_display_unit, is_searchable_sense_text
    except Exception as exc:
        pytest.skip(f"search stack unavailable: {exc}")
    db = SessionLocal()
    try:
        paper, _meta = expand_display_unit(
            db,
            "poem_nodes",
            22254,
            "moral_essays",
            "epistle_to_bathurst",
            "Blest paper-credit!",
        )
        assert paper.startswith("Blest paper-credit!")
        assert "last and best supply" in paper
        assert "lighter wings" not in paper
        assert is_searchable_sense_text(paper)

        short = db.execute(
            text(
                """
                WITH ordered AS (
                    SELECT id, source, category, line,
                           lead(line) OVER (
                               PARTITION BY source, category ORDER BY id
                           ) AS nxt
                    FROM poem_nodes
                    WHERE line IS NOT NULL
                )
                SELECT id, source, category, line, nxt
                FROM ordered
                WHERE line ~ '[!?][^A-Za-z]*$'
                  AND line !~ '^[0-9]'
                  AND line !~ '^[A-Z]\\. '
                  AND line !~* 'inline'
                  AND nxt ~ '^[a-z]'
                  AND length(nxt) < 28
                ORDER BY id
                LIMIT 1
                """
            )
        ).first()
        if short is not None:
            healed, _meta = expand_display_unit(
                db,
                "poem_nodes",
                short.id,
                short.source,
                short.category,
                short.line,
            )
            assert short.nxt.strip().split()[0] in healed

        row = db.execute(
            text(
                """
                SELECT id, source, category, line
                FROM poem_nodes
                WHERE line ~ '![^a-zA-Z]*$'
                  AND length(line) > 80
                ORDER BY id
                LIMIT 1
                """
            )
        ).first()
        assert row is not None
        seed = (row.line or "").strip()
        shown, _meta = expand_display_unit(
            db, "poem_nodes", row.id, row.source, row.category, seed
        )
        nxt = db.execute(
            text(
                """
                SELECT line FROM poem_nodes
                WHERE source = :source
                  AND category IS NOT DISTINCT FROM :category
                  AND id > :id
                  AND line IS NOT NULL
                ORDER BY id
                LIMIT 1
                """
            ),
            {"source": row.source, "category": row.category, "id": row.id},
        ).scalar()
        nxt = (nxt or "").strip()
        hit = [line for line in shown.split("\n") if seed[:40] in line]
        assert hit, shown
        if nxt:
            assert nxt[:40] not in hit[0]
    finally:
        db.close()


if __name__ == "__main__":
    test_ascii_pipe_soft_hyphen()
    test_coalesce_dunciad_fleet_ditch_crumbs()
    test_index_blob_detector()
    test_cent_abbrev_period_not_crumb_barrier()
    test_editor_prose_in_verse_rejects_elwin_philips()
    test_shepherd_week_keeps_real_n()
    test_strip_annotator_attribution()
    print("ok")
