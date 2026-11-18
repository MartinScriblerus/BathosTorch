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
