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


def test_memoirs_ecco_inline_page_break_clean_and_stitch():
    """ECCO Memoirs page continuations: strip ``inline``, stitch mid-cut seats."""
    from scrapers import (
        _clean_memoirs_prose,
        _memoirs_is_page_continuation,
    )

    assert (
        _clean_memoirs_prose("inline and astonishing Views, of worlds")
        == "and astonishing Views, of worlds"
    )
    assert "inline" not in _clean_memoirs_prose(
        'cries out, inline" Happy, thrice happy day!'
    )
    head = (
        "since to this we owe such immense discoveries, not only of Oceans, "
        "Continents, Islands, with all their Inhabitants, minute, gigantick, "
        "mortal, and immortal; but those yet more enlarged"
    )
    cont_raw = (
        'inline and astonishing Views, of worlds philosophical, physical, '
        'moral, intelligible, and unintelligible!"'
    )
    cont = _clean_memoirs_prose(cont_raw)
    assert _memoirs_is_page_continuation(cont_raw, cont, head)
    assert not _memoirs_is_page_continuation(
        "And here therefore we end.",
        "And here therefore we end.",
        head + " and astonishing Views.",
    )


def test_strip_inline_html_leak_from_dunciad_verse():
    """CSS class ``inline`` must not ride the couplet (Balance / Virg. cite)."""
    assert (
        clean_display_text(
            "Where, in nice balance, truth with gold she weighs, inline Virg."
        )
        == "Where, in nice balance, truth with gold she weighs,"
    )
    assert (
        clean_display_text(
            "By his broad shoulders known, and length of ears, inline Virg."
        )
        == "By his broad shoulders known, and length of ears,"
    )
    assert "inline" not in clean_display_text('inline"Charles Johnson, famous')
    assert "inline" not in clean_display_text(
        "where the Angel inline To nobler sights"
    )
    # Real word stays.
    assert "inline" in clean_display_text("an inline gloss is rare here")


def test_non_latin_standins_marked_real_greek_kept():
    """ECCO gaps become [Gk.] (not deleted); real Νοῦς stays."""
    from text_clean import clean_display_text

    albertus = (
        "we excel them in the 〈 in non-Latin alphabet 〉 "
        "〈 in non-Latin alphabet 〉 , or the art of Tumbling."
    )
    out = clean_display_text(albertus)
    assert "non-Latin" not in out
    assert "〈" not in out
    assert "[Gk.]" in out
    assert "in the [Gk.], or the art of Tumbling" in out
    assert "[Gk.]" in clean_display_text("lost glyph 〈◊〉 here")
    kept = clean_display_text("Divinity without a Νοῦς remains")
    assert "Νοῦς" in kept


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


def test_historical_long_s_normalizes_to_s():
    assert clean_display_text(
        "perſwaded, ſpeak, moſt, reaſon, Parſons"
    ) == "perswaded, speak, most, reason, Parsons"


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


def test_coalesce_gildon_rest_howard_over_word_cap():
    """Mashed couplet + lowercase wrap must join even past the crumb word cap."""
    left = (
        "Safe, where no Critics damn, no duns molest, "
        "Where wretched Withers, Banks, and Gildon"
    )
    right = "rest, And high-born Howard, more majestic sire,"
    assert should_join_verse_crumb(left, right)
    joined = coalesce_verse_crumbs(
        [
            left,
            right,
            "Impatient waits, till ** grace the quire.",
        ]
    )
    assert joined[0].startswith("Safe,")
    assert "Gildon rest," in joined[0]
    assert "Howard" in joined[0]
    assert joined[1].startswith("Impatient waits")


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


def test_epistle_to_a_lady_exclamation_continuation():
    """Scrape split on ! — rejoin before the all/ball couplet displays mid-line."""
    assert should_join_verse_crumb("The same for ever!", "and described by all")
    joined = coalesce_verse_crumbs(
        [
            "Which Heaven has varnished out, and made a",
            "Queen",
            ".",
            "The same for ever!",
            "and described by all",
            "With truth and goodness, as with crown and ball.",
        ]
    )
    assert any("made a Queen." in L for L in joined)
    assert any(
        L.startswith("The same for ever! and described by all") for L in joined
    )
    assert joined[-1].startswith("With truth and goodness")


def test_pope_letter_mr_abbrev_not_sentence_stop():
    """Pope letters: NLTK cut ``…than Mr.`` / ``Gay and…`` — keep one period."""
    from text_clean import (
        should_merge_abbrev_sentence_crumb,
        split_sentences,
    )

    left = (
        "Pray put Mr. Congreve in mind that he has one on this side of the World "
        "who loves him; and that there are more Men and Women in the Universe, than Mr."
    )
    right = (
        "Gay and my Lady Dutchess of M. There are Ladies in and about Richmond "
        "that pretend to value him and yourself; and one of 'em at least may be "
        "thought to do it without Affectation, namely Mrs. Howard."
    )
    assert ends_with_abbrev_period(left)
    assert should_merge_abbrev_sentence_crumb(left, right)
    assert not should_merge_abbrev_sentence_crumb("I am, Your, &c.", "Dear Sir,")
    parts = split_sentences(left + " " + right)
    assert any("than Mr. Gay" in p for p in parts)
    assert not any(p.rstrip().endswith("than Mr.") for p in parts)
    assert should_merge_abbrev_sentence_crumb("As for Mrs.", "Blounts (whom you mercifully")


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


def test_ver_abbrev_keeps_warburton_verse_cue():
    """Warburton / Dunciad notes: ``from ver. 19`` is not a sentence stop."""
    from text_clean import split_sentences

    assert ends_with_abbrev_period("…is next considered, from ver.")
    blob = (
        "Vice is a monster, &c.] There is another error, an error of practice, "
        "which hath more general and hurtful effects; and is next considered, "
        "from ver. 19 to 26."
    )
    parts = split_sentences(blob)
    joined = " ".join(parts)
    assert "from ver. 19 to 26" in joined
    assert not any(p.rstrip().endswith("from ver.") for p in parts)


def test_ie_abbrev_does_not_clip_warburton_lemma():
    """``… &c. ] i.e. Those who…`` must stay one note — not stop at ``i.e.``."""
    from text_clean import split_sentences

    assert ends_with_abbrev_period("Alike in ignorance, &c. ] i.e.")
    assert ends_with_abbrev_period("Of all who blindly creep, &c.] e.g.")
    blob = (
        "Alike in ignorance, &c. ] i.e. Those who only follow the blind "
        "guidance of their passions; or those who leave behind them "
        "common sense and sober reason."
    )
    parts = split_sentences(blob)
    assert parts, "expected at least one sentence"
    assert not any(p.rstrip().endswith("i.e.") for p in parts)
    assert "i.e. Those who only follow" in " ".join(parts)


def test_page_break_word_join_requires_evidence():
    from training import period_vocab
    from text_clean import should_join_split_word

    period_vocab.set_freq_dicts(
        {
            "tell": 5000,
            "you": 5000,
            "tellyou": 0,
            "pre": 1,
            "ferment": 200,
            "preferment": 500,
        }
    )
    try:
        assert not should_join_split_word("tell", "you my opinion")
        assert should_join_split_word("pre", "ferment")
        assert should_join_split_word("well-","founded")
        from scrapers import _misc_should_glue_words

        assert not _misc_should_glue_words("tell", "you my opinion")
        assert _misc_should_glue_words("well-", "founded")
    finally:
        period_vocab.reset_cache()


def test_prose_display_restores_sentence_start_and_word_boundary():
    from types import SimpleNamespace

    from scriblerus_search import expand_display_unit

    records = [
        {
            "id": 814,
            "source": "pope_letters",
            "category": "letters",
            "text": "If I had met with any fault in your performance, "
            "I should freely now tell",
        },
        {
            "id": 815,
            "source": "pope_letters",
            "category": "letters",
            "text": "you my opinion; which I have frequently ventur'd to give you, "
            "rather in compliance with your desires than that I could think it "
            "reasonable.",
        },
        {
            "id": 8678,
            "source": "memoirs_scriblerus",
            "category": "memoirs",
            "text": "His stature was tall; his brows were",
        },
        {
            "id": 8679,
            "source": "memoirs_scriblerus",
            "category": "memoirs",
            "text": "black and even; his countenance was grave.",
        },
    ]

    class FakeResult:
        def __init__(self, rows):
            self.rows = rows

        def fetchall(self):
            return [SimpleNamespace(_mapping={"text": row["text"]}) for row in self.rows]

    class FakeDb:
        def execute(self, statement, params):
            sql = str(statement)
            matches = [
                row
                for row in records
                if row["source"] == params["source"]
                and row["category"] == params.get("category")
            ]
            if "id < :id" in sql:
                matches = [row for row in matches if row["id"] < params["id"]]
                matches.sort(key=lambda row: row["id"], reverse=True)
            else:
                matches = [row for row in matches if row["id"] > params["id"]]
                matches.sort(key=lambda row: row["id"])
            return FakeResult(matches[: params["lim"]])

    db = FakeDb()
    letter, _ = expand_display_unit(
        db,
        "short_general_nodes",
        814,
        "pope_letters",
        "letters",
        records[0]["text"],
    )
    assert "tell you my opinion" in letter
    assert "tellyou" not in letter

    memoir, _ = expand_display_unit(
        db,
        "chapter_prose_nodes",
        8679,
        "memoirs_scriblerus",
        "memoirs",
        records[3]["text"],
    )
    assert memoir.startswith("His stature was tall")
    assert memoir.endswith("grave.")


def test_long_unterminated_prose_is_not_clipped_mid_sentence():
    from scriblerus_search import clip_to_sentence_end

    text = "An unfinished prose passage " * 90
    assert clip_to_sentence_end(text, soft_max=100, hard_max=200) == text.strip()


def test_split_sentences_does_not_break_on_bang_before_lowercase():
    """Gulliver ``views! that a prince…`` is one period, not two."""
    from text_clean import split_sentences

    blob = (
        "A strange effect of narrow principles and views! that a prince possessed "
        "of every quality which procures veneration, love, and esteem; of strong "
        "parts, great wisdom, and profound learning, endowed with admirable talents, "
        "and almost adored by his subjects, should, from a nice, unnecessary scruple, "
        "whereof in Europe we can have no conception, let slip an opportunity put "
        "into his hands that would have made him absolute master of the lives, the "
        "liberties, and the fortunes of his people!"
    )
    parts = split_sentences(blob)
    assert len(parts) == 1
    assert parts[0].startswith("A strange effect")
    assert "that a prince" in parts[0]
    # Capitalized continuation after ! is still a new sentence.
    assert split_sentences("Hello! That was odd.") == ["Hello!", "That was odd."]


def test_focus_prose_does_not_open_mid_sentence_after_exclamation():
    from scriblerus_search import focus_prose_unit

    blob = (
        "A strange effect of narrow principles and views! that a prince possessed "
        "of every quality which procures veneration, love, and esteem; of strong "
        "parts, great wisdom, and profound learning, endowed with admirable talents, "
        "and almost adored by his subjects, should, from a nice, unnecessary scruple, "
        "whereof in Europe we can have no conception, let slip an opportunity put "
        "into his hands that would have made him absolute master of the lives, the "
        "liberties, and the fortunes of his people!"
    )
    focused = focus_prose_unit(blob, soft_max=420, hard_max=720, contain_query="liberties")
    assert focused[:1].isupper()
    assert focused.startswith("A strange effect")
    assert not focused.startswith("that a prince")


def test_peri_bathous_mid_clause_heals_with_blank_category():
    """Sense items often pass category=''; — still back-expand to sentence start."""
    import pytest

    try:
        from db import SessionLocal
        from scriblerus_search import expand_to_period
    except Exception as exc:
        pytest.skip(f"search stack unavailable: {exc}")
    seed = (
        "which is fine by being new, and has this happiness attending it, "
        "that it is as durable and extensive as the poem itself."
    )
    db = SessionLocal()
    try:
        out = expand_to_period(
            db,
            "short_general_nodes",
            6525,
            "peri_bathous",
            "",
            seed,
            max_extra_lines=4,
        )
    finally:
        db.close()
    assert out[:1].isupper()
    assert out.startswith("The Alamode Style")
    assert "durable and extensive" in out
    assert not out.startswith("which is fine")


def test_dunciad_title_crumb_joins_dangling_than():
    """Appendix split ``…no other than`` / ``The DUNCIAD.`` must heal on display."""
    import pytest

    try:
        from db import SessionLocal
        from scriblerus_search import (
            _prose_closing_title_crumb,
            expand_to_period,
        )
    except Exception as exc:
        pytest.skip(f"search stack unavailable: {exc}")

    seed = (
        "Hence also we learn the true title of the poem; which with the same "
        "certainty as we call that of Homer the Iliad, of Virgil the Æneid, "
        "of Camoens the Lusiad, we may pronounce could have been, and can be "
        "no other than"
    )
    assert _prose_closing_title_crumb(seed, "The DUNCIAD.")
    assert not _prose_closing_title_crumb(seed + ".", "The DUNCIAD.")
    assert not _prose_closing_title_crumb(
        seed,
        "It is styled Heroic, as being doubly so; not only with respect to "
        "its nature.",
    )
    db = SessionLocal()
    try:
        out = expand_to_period(
            db,
            "general_nodes",
            12614,
            "dunciad",
            "fourbk_dunciad.appendix_1",
            seed,
            max_extra_lines=2,
        )
    finally:
        db.close()
    assert out.rstrip().endswith("The DUNCIAD.")
    assert "no other than The DUNCIAD." in out


def test_pope_letters_exclamation_mid_clause_heals():
    """NLTK ``!`` + lowercase ``which`` split — absorb the ``!`` opener, don't wall on it."""
    import pytest

    try:
        from db import SessionLocal
        from scriblerus_search import expand_display_unit, expand_to_period
    except Exception as exc:
        pytest.skip(f"search stack unavailable: {exc}")
    seed = (
        "which gives us the\nhardiness of speaking well of those whom\n"
        "envy oppresses ev'n after death."
    )
    db = SessionLocal()
    try:
        from sqlalchemy import text

        row = db.execute(
            text(
                "SELECT id FROM short_general_nodes "
                "WHERE source = :source "
                "AND CAST(text AS TEXT) ILIKE '%May I be ever guilty%' "
                "ORDER BY id LIMIT 1"
            ),
            {"source": "pope_letters"},
        ).first()
        if row is None:
            pytest.skip("Pope Letters hardiness fixture is not present")
        fixture_id = int(row.id)
        out = expand_to_period(
            db,
            "short_general_nodes",
            fixture_id,
            "pope_letters",
            "pope_letters",
            seed,
            max_extra_lines=4,
        )
        shown, _meta = expand_display_unit(
            db,
            "short_general_nodes",
            fixture_id,
            "pope_letters",
            "pope_letters",
            seed,
        )
    finally:
        db.close()
    assert out[:1].isupper()
    assert "hardiness of speaking" in out
    assert not out.lstrip().startswith("which gives")
    assert shown[:1].isupper()
    assert "hardiness of speaking" in shown
    assert not shown.lstrip().startswith("which gives")


def test_verse_display_does_not_attach_next_line_to_closed_seed():
    from unittest.mock import patch

    from scriblerus_search import expand_verse_rhyme_unit

    with (
        patch("scriblerus_search.rhyme_unit_for_work", return_value=(2, "couplet")),
        patch(
            "scriblerus_search._fetch_line_run",
            return_value=([], ["Another line follows,"], "A closed seed line."),
        ),
    ):
        shown, meta = expand_verse_rhyme_unit(
            object(), "poem_nodes", 1, "test_work", "test_category", "A closed seed line."
        )

    assert shown.splitlines() == ["A closed seed line."]
    assert meta["line_count"] == 1


def test_verse_expansion_keeps_short_rows_and_pairs_closed_line(monkeypatch):
    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import Session

    import scriblerus_search as ss

    engine = create_engine("sqlite://")
    monkeypatch.setattr(ss, "rhyme_unit_for_work", lambda *args: (2, "couplet"))
    rows = [
        (1, "As things seem large which we through mists descry,"),
        (2, "Dulness is ever apt to magnify."),
        (3, "Some foreign writers,"),
        (4, "some our own despise;"),
        (5, "The ancients only, or the moderns prize."),
    ]
    try:
        with Session(engine) as db:
            db.execute(text(
                "CREATE TABLE poem_nodes "
                "(id INTEGER, source TEXT, category TEXT, line TEXT, "
                "book_number INTEGER, line_number INTEGER)"
            ))
            for row_id, line in rows:
                db.execute(
                    text("INSERT INTO poem_nodes (id, source, category, line) "
                         "VALUES (:id, 'work', 'verse', :line)"),
                    {"id": row_id, "line": line},
                )
            result, _ = ss.expand_display_unit(
                db, "poem_nodes", 2, "work", "verse", rows[1][1]
            )
            adjacent, _ = ss.expand_display_unit(
                db, "poem_nodes", 3, "work", "verse", rows[2][1]
            )
        assert result.splitlines() == [rows[0][1], rows[1][1]]
        assert "Some foreign writers, some our own despise;" in adjacent
    finally:
        engine.dispose()


def test_unpaired_closed_verse_survives_final_display_expansion(monkeypatch):
    import database
    import research_graph as rg
    import scriblerus_search as ss

    class FakeResult:
        def fetchone(self):
            return ("verse",)

    class FakeDb:
        def execute(self, *_args, **_kwargs):
            return FakeResult()

        def close(self):
            pass

    monkeypatch.setattr(database, "SessionLocal", FakeDb)
    monkeypatch.setattr(
        ss, "expand_display_unit",
        lambda *_args, **_kwargs: ("A complete line stands alone.", {"display_kind": "verse"}),
    )
    hit = {
        "id": 1, "table": "poem_nodes", "source": "work",
        "text": "A complete line stands alone.",
    }

    assert rg._expand_display_poems([hit])[0]["text"] == hit["text"]


def test_verse_couplet_uses_alternative_rhyme_pronunciation():
    from unittest.mock import patch

    from scriblerus_search import expand_verse_rhyme_unit

    before = ["Most strength the moving principle requires;"]
    seed = "Active its task, it prompts, impels, inspires."
    after = ["Sedate and quiet the comparing lies,"]
    with (
        patch("scriblerus_search.rhyme_unit_for_work", return_value=(2, "couplet")),
        patch("scriblerus_search._fetch_line_run", return_value=(before, after, seed)),
    ):
        shown, meta = expand_verse_rhyme_unit(
            object(), "poem_nodes", 1, "test_work", "test_category", seed
        )
    assert shown.splitlines() == before + [seed]
    assert meta["line_count"] == 2


def test_motif_embedding_reuses_the_query_vector():
    from unittest.mock import patch

    import torch

    from scriblerus_search import content_keyword_spans, motif_query_embeddings

    query_vector = torch.tensor([1.0, 0.0])
    token_vector = torch.tensor([0.0, 1.0])
    query = "tribal horde"
    with patch("scriblerus_search.embed_text", return_value=token_vector) as embed:
        vectors = motif_query_embeddings(query, query_embedding=query_vector)

    assert embed.call_count == len(content_keyword_spans(query))
    assert torch.equal(vectors[0], query_vector)


def test_motif_embedding_includes_morphology_inflection_forms():
    """Ask-noun Motif exacts often write the adjective — rank must embed that form."""
    from unittest.mock import patch

    import torch

    from scriblerus_search import motif_query_embeddings

    query_vector = torch.tensor([1.0, 0.0, 0.0])
    forms = {}

    def fake_embed(text):
        key = str(text).lower()
        if key not in forms:
            forms[key] = torch.tensor([0.0, float(len(forms) + 1), 0.0])
        return forms[key]

    with patch("scriblerus_search.embed_text", side_effect=fake_embed):
        vectors = motif_query_embeddings(
            "accountability", query_embedding=query_vector
        )

    assert vectors.shape[0] >= 2
    assert torch.equal(vectors[0], query_vector)
    assert "accountable" in forms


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
        # Verse displays as its whole couplet; the sentence finishes on line two.
        assert paper.rstrip().endswith("lighter wings to fly!")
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
        if row is None:
            # Snapshot without a long bang-terminated verse line — paper-credit
            # half above already locks expand/searchable. Skip the stay-put check.
            return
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


def test_clean_display_text_heals_contents_artifacts():
    from text_clean import clean_display_text

    out = clean_display_text(
        "H Appiness ill defined by the philosophers , ver . 19. That\u200b it is"
    )
    assert out == "Happiness ill defined by the philosophers, ver. 19. That it is"
    assert clean_display_text("A Man is here .") == "A Man is here."




def test_broken_page_continuation_join_helper():
    from text_clean import is_broken_page_continuation

    assert is_broken_page_continuation(
        "I ever must set the highest value upon men of truly great,",
        "that is honest Principles, with equal capacities.",
    )
    assert is_broken_page_continuation(
        "not the extent",
        "of the capacity: Friendship here is an emanation",
    )


def test_warburton_note_keeps_verse_number_and_text_link():
    import scrapers

    data = scrapers._warburton_from_elwin()
    rows = data["warburton_essay_on_eoc"]
    matches = [
        r for r in rows
        if "The critic acts in two capacities" in str(r.text)
    ]
    assert matches
    row = matches[0]
    assert str(row.identifier) == "561"
    assert "Ver. 561." in str(row.text)



def test_soup_node_supports_paragraph_selection():
    from bs4 import BeautifulSoup
    from html_cache import SoupNode

    tag = BeautifulSoup(
        "<div><p>First paragraph.</p><p>Second paragraph.</p></div>",
        "html.parser",
    ).div
    wrapper = SoupNode(tag)
    paragraphs = wrapper.select("p")
    assert [
        p.get_text(" ", strip=True) for p in paragraphs
    ] == ["First paragraph.", "Second paragraph."]


def test_verse_line_keeps_standalone_initial_words_apart():
    from scrapers import _clean_verse_line
    assert _clean_verse_line("O may the muse inspire").startswith("O may")
    assert _clean_verse_line("A youth came posting").startswith("A youth")
    assert _clean_verse_line("W hoever thou art").startswith("Whoever")


def test_verse_display_finishes_partner_line_mid_sentence():
    from unittest.mock import patch

    from scriblerus_search import expand_verse_rhyme_unit

    after = [
        "The lights and shades, whose well-accorded strife",
        "Gives all the strength and colour of our life.",
        "Next sentence begins here.",
    ]
    with (
        patch("scriblerus_search.rhyme_unit_for_work", return_value=(2, "couplet")),
        patch(
            "scriblerus_search._fetch_line_run",
            return_value=([], after, "Make and maintain the balance of the mind:"),
        ),
    ):
        shown, _ = expand_verse_rhyme_unit(
            object(), "poem_nodes", 1, "w", "c", "Make and maintain the balance of the mind:"
        )

    assert shown.splitlines()[-1] == "Gives all the strength and colour of our life."
    assert "Next sentence" not in shown
