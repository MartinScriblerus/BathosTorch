"""DNB alias extraction / lookup — fixtures only, no network."""

from __future__ import annotations

from training import dnb_aliases as dnb


def setup_function() -> None:
    dnb.reset_cache()


def teardown_function() -> None:
    dnb.reset_cache()


FOX_LEAD = """
<section begin=Fox, George (1624-1691)/>[[Author:George Fox|'''FOX''', GEORGE]] (1624–1691), founder of the Society of Friends, son of Christopher Fox.
Bennet retorted upon Fox and Fretwell the name of ‘quakers.’ The term got into the House of Commons.
<section end=Fox, George (1624-1691)/>
"""

ADDISON_LEAD = """
<section begin=Addison, Joseph/>'''ADDISON''', JOSEPH (1672–1719), essayist, was born.
The first ‘Spectator’ appeared on the following March 1. Addison wrote 274 ‘Spectators’.
The ‘Spectator’ carefully abstained from politics.
<section end=Addison, Joseph/>
"""

DICKINSON_LEAD = """
<section begin=Dickinson, James/>'''DICKINSON''', JAMES (1659–1741), quaker, born in 1659.
He was a minister of the Society of Friends for many years.
<section end=Dickinson, James/>
"""


def test_fox_society_of_friends_to_quakers():
    edges = dnb.extract_edges_from_article("Fox, George (1624-1691)", FOX_LEAD)
    rows = edges.get("society of friends") or []
    probes = {r["probe"].lower() for r in rows}
    assert "quakers" in probes
    assert any("fox" in p for p in probes)
    # Identity bridge outranks the founder person for Ask-time order.
    dnb.set_alias_index({"society of friends": rows})
    assert dnb.resolve_probes("Society of Friends")[0].lower() == "quakers"


def test_addison_spectator_work_title():
    edges = dnb.extract_edges_from_article("Addison, Joseph", ADDISON_LEAD)
    rows = edges.get("spectator") or []
    assert rows
    assert all(r.get("kind") == "work_title" for r in rows)
    probes = " ".join(r["probe"].lower() for r in rows)
    assert "addison" in probes


def test_quaker_role_links_society():
    edges = dnb.extract_edges_from_article("Dickinson, James", DICKINSON_LEAD)
    probes = {r["probe"].lower() for r in edges.get("society of friends", [])}
    assert "quakers" in probes
    # Member bios must not dump the person name as the Society alias.
    assert not any("dickinson" in p for p in probes)


def test_lookup_prefers_alias_kinds_and_skips_missing_cache():
    dnb.set_alias_index(
        {
            "society of friends": [
                {"probe": "George Fox", "kind": "headword", "headword": "Fox, George"},
                {"probe": "Quakers", "kind": "cooccur", "headword": "Fox, George"},
            ],
            "spectator": [
                {"probe": "Addison", "kind": "work_title", "headword": "Addison, Joseph"},
            ],
        }
    )
    assert dnb.resolve_probes("Society of Friends")[0].lower() == "quakers"
    assert "addison" in dnb.resolve_probes("Spectator")[0].lower()
    assert dnb.resolve_probes("no such entity") == []


def test_single_quoted_mention_without_cue_is_not_a_work_title():
    edges = dnb.extract_edges_from_article(
        "Galliard, John Ernest",
        "'''GALLIARD''', JOHN ERNEST wrote about music and quoted ‘Harmony’ once.",
    )
    assert "harmony" not in edges


def test_single_spectator_citation_is_not_authorship():
    edges = dnb.extract_edges_from_article(
        "Galliard, John Ernest",
        "'''GALLIARD''', JOHN ERNEST. He admired the ‘Spectator’ once in passing.",
    )
    assert "spectator" not in edges


def test_utopia_drops_bare_robinson_surname_keeps_thomas_more():
    """Ralph Robinson translated Utopia — bare Robinson must not flood Club."""
    dnb.set_alias_index(
        {
            "utopia": [
                {
                    "probe": "Thomas More",
                    "kind": "work_title",
                    "headword": "More, Thomas",
                },
                {
                    "probe": "More",
                    "kind": "work_title",
                    "headword": "More, Thomas",
                },
                {
                    "probe": "Ralph, fl. Robinson",
                    "kind": "work_title",
                    "headword": "Robinson, Ralph, fl.",
                },
                {
                    "probe": "Robinson",
                    "kind": "work_title",
                    "headword": "Robinson, Ralph, fl.",
                },
            ]
        }
    )
    got = [p.lower() for p in dnb.resolve_probes("Utopia", limit=6)]
    assert "robinson" not in got
    assert "more" not in got
    assert "thomas more" in got
    assert "ralph robinson" in got


def test_latin_uni_is_not_un_negation():
    import research_graph as rg

    # Peel validity: remainder must be a free attested word — no stem list.
    assert rg._strip_negation_prefix("unify") == ""  # ify is not a word
    assert rg._strip_negation_prefix("union") == ""  # ion too short / not free
    assert rg._strip_negation_prefix("unanimous") == ""  # animous not attested
    assert rg._strip_negation_prefix("unlearned") == "learned"
    assert rg._english_un_negation("unlearned")
    assert not rg._english_un_negation("unify")
    assert not rg._english_un_negation("union")
    assert not rg._english_un_negation("unanimous")
    assert rg._latin_uni_compound("unify")
    assert not rg._negation_shape_probe_junk("unify", "signify")
    # Len-based peel still catches unglamorous→clamoured letter-shape junk.
    assert rg._negation_shape_probe_junk("unglamorous", "clamoured")
    # Suffix/morphology neighbor — not a false friend, not a letter-shape trap.
    assert rg._suffix_morphology_neighbor("unify", "signify")
    assert not rg._orthographic_false_friend("unify", "signify")
    assert not rg._letter_shape_probe_trap("unify", "signify")
    assert not rg._widen_query_ok("unify", "signify", semantic=True)
    # Bare ``un`` overlap is spelling poison (not ``uni`` kin).
    assert rg._un_prefix_spelling_poison("unify", "unlearned")
    assert rg._un_prefix_spelling_poison("unify", "untie")
    assert rg._un_prefix_spelling_poison("union", "unlearned")
    assert not rg._widen_query_ok("unify", "unlearned", semantic=True)
    assert not rg._widen_query_ok("unify", "untie", semantic=True)
    assert "unlearned" not in rg._filter_sterile_neighbors(
        "unify", ["unlearned", "untie", "horror"]
    )
    # unify↔union share ``uni`` — keep as sense kin.
    assert not rg._letter_shape_probe_trap("unify", "union")
    assert not rg._un_prefix_spelling_poison("unify", "union")
    assert not rg._un_prefix_spelling_poison("unify", "unite")
    assert rg._widen_query_ok("unify", "union", semantic=True)
    # Letter-shape probe trap — glamorous↔clamorous (different stems).
    assert rg._letter_shape_probe_trap("glamorous", "clamorous")
    assert not rg._suffix_morphology_neighbor("glamorous", "clamorous")
    assert not rg._widen_query_ok("glamorous", "clamorous", semantic=True)
    # Same-stem kin must still widen.
    assert not rg._letter_shape_probe_trap("clamour", "clamorous")
    assert not rg._suffix_morphology_neighbor("unify", "unified")
    # Sense neighbors without shared suffix/shape still pass the spelling gates.
    assert not rg._suffix_morphology_neighbor("terrifying", "horror")
    assert not rg._letter_shape_probe_trap("terrifying", "horror")
    assert rg._filter_sterile_neighbors(
        "unify", ["signify", "horror", "MATTHEW"]
    ) == ["horror"]
    # Period -ifyd past is the same morphology trap as modern -ify.
    assert rg._suffix_morphology_neighbor("unify", "signifyd")
    assert rg._suffix_morphology_neighbor("unify", "ratifyd")
    assert not rg._widen_query_ok("unify", "signifyd", semantic=True)
    assert "signifyd" not in rg._filter_sterile_neighbors(
        "unify", ["signifyd", "ratifyd", "unite", "horror"]
    )
    # Match floor is the 0.40 Consider floor, with or without a Motif seat.
    junk = [
        {
            "table": "poem_nodes",
            "id": i,
            "similarity": sim,
            "match_text": text,
            "text": text,
        }
        for i, (sim, text) in enumerate(
            [
                (0.49, "Alike unheard, unpitied, and forlorn."),
                (0.44, "And fought united, and united died."),
                (0.40, "And universal darkness buries all."),
                (0.56, "A real Motif-less high cosine line."),
                (0.39, "A line just under the floor."),
            ]
        )
    ]
    kept = rg._similar_pass_for_matches(junk, "unify")
    assert rg.unsupported_approve_sim() == rg.claim_sim() == 0.40
    assert {h["id"] for h in kept} == {0, 1, 2, 3}
    # A Motif exact does not move the floor either way.
    junk[0]["exact_match"] = True
    junk[0]["match_text"] = "They seek to unify the scattered clubs."
    junk[0]["text"] = junk[0]["match_text"]
    kept2 = rg._similar_pass_for_matches(junk, "unify")
    assert {h["id"] for h in kept2} == {0, 1, 2, 3}


def test_thomas_more_does_not_lock_on_thomas_alone():
    """``more`` is a stopword — must not collapse the person Motif to first name."""
    import scriblerus_search as ss
    import research_graph as rg

    assert ss.query_is_person_motif("Thomas More")
    assert ss.content_keyword_spans("Thomas More") == ["thomas", "more"]
    for text in (
        "By Curl and Mrs. Thomas, 12mo.",
        "Mr Thomas Herne, who had no way aggrieved our Poet",
        "Thomas, Thomas!",
        "Mr. Thomas Cooke, after much blemishing our author's Homer",
        # forename-hyphen compound is not Thomas More (was locking via rare pole)
        "honest Thomas-a-Kempis as prim and polite as any preacher at court.",
        # composed-anywhere stems are not a person Motif
        "Sir Thomas, keep up vanity; they express more amity than before.",
    ):
        assert ss.lexical_match_score("Thomas More", text) < 0.5, text
        assert not rg._exact_claim_hit(
            "Thomas More", {"text": text, "match_text": text}
        ), text
    assert (
        ss.lexical_match_score("Thomas More", "Sir Thomas More wrote Utopia") >= 0.5
    )
    # Gulliver sextumvirate — real Motif; stamp must show the Motif sentence
    swamp = (
        "The governor, at my request, gave the sign for Cæsar and Brutus to advance "
        "towards us. I was struck with a profound veneration at the sight of Brutus, "
        "and could easily discover the most consummate virtue. I had the honour to "
        "have much conversation with Brutus; and was told, 'that his ancestor Junius, "
        "Socrates, Epaminondas, Cato the younger, Sir Thomas More, and himself were "
        "perpetually together:' a sextumvirate, to which all the ages of the world "
        "cannot add a seventh."
    )
    assert ss.lexical_match_score("Thomas More", swamp) >= 0.5
    hit = {
        "table": "chapter_prose_nodes",
        "source": "gulliver",
        "text": swamp,
        "match_text": swamp,
        "full_text": swamp,
    }
    rg._stamp_sense_claim_meta(hit, "Thomas More")
    assert hit.get("exact_match")
    assert hit.get("sense_claim") == "exact"
    shown = str(hit.get("match_text") or "")
    assert "Sir Thomas More" in shown
    assert "sextumvirate" in shown.lower()
    # Must not leave the desk on the swamp head before the Motif
    assert not shown.startswith("The governor")
    # paper-credit Motif still locks via rare hyphen head
    assert ss.phrase_named_by_hyphen_compound("paper money", "Blest paper-credit!")


def test_research_graph_dnb_alias_queries_uses_index(monkeypatch):
    import research_graph as rg

    dnb.set_alias_index(
        {
            "society of friends": [
                {"probe": "Quakers", "kind": "cooccur", "headword": "Fox, George"},
            ]
        }
    )
    got = rg._dnb_alias_queries("Society of Friends")
    assert got[0] == "Quakers"
    assert "Quaker" in got  # singular for Club lines that say Quaker
