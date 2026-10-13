"""Sense claim: Ask + curated motifs; Triplet bind is aaa only."""

from __future__ import annotations

from research_graph import (
    PROBE_HOLD_ASK_FLOOR,
    RESEARCH_MAX_SIM_OPPOSITE,
    RESEARCH_MIN_SIM,
    RESEARCH_RANGE_MIN,
    SOFT_FILL_FLOOR,
    SOFT_FILL_MIN_N,
    _exact_claim_hit,
    _has_sense_claim,
    _hit_claim_worthy,
    _hit_contrary_claim_worthy,
    _hit_hold_worthy,
    _prepare_probe_claim_hits,
    _probe_claim_worthy,
    _queries_from_vector_hits,
    _relinquish_unclaimed_holds,
    _soft_fill_nearest_ask_hits,
    _sterile_ask_rivals,
    _surface_phone_false_sense,
    _widen_query_ok,
)
from training.dual_space import sound_bind_of


def test_curated_motif_claims_synonym_not_glue():
    """Hand-map Motif (automaton) claims machine; widen still blocks glue."""
    assert _exact_claim_hit(
        "automaton",
        {"text": "The machine moves by clock-work springs within"},
    )
    assert not _exact_claim_hit(
        "automaton",
        {"text": "Teach me to feel another's woe, To hide the fault I see"},
    )
    assert not _widen_query_ok("automaton", "another")
    assert not _widen_query_ok("automaton", "another", semantic=True)


def test_scary_motif_claims_period_fright():
    """Modern Ask \"scary\" must Motif-claim archive fright / frighted lines."""
    from research_graph import _matched_motif_form, _motif_synonym_queries

    syns = {s.lower() for s in _motif_synonym_queries("scary")}
    assert "fright" in syns or "frighted" in syns
    fright_line = "And frighted Troy within her walls, retired,"
    assert _exact_claim_hit("scary", {"text": fright_line})
    assert _matched_motif_form("scary", {"text": fright_line}).lower() in {
        "fright",
        "frighted",
        "frightened",
        "affright",
        "affrighted",
    }
    # Jail / execution alone is not Motif for scary.
    assert not _exact_claim_hit(
        "scary",
        {"text": "As men from jails to execution go;"},
    )


def test_al_adjective_ask_claims_related_noun_lemma():
    """Motif Ask in -al must lock archive noun (tribal→tribe), not only ±s."""
    from scriblerus_search import _english_inflection_variants, lexical_match_score

    forms = _english_inflection_variants("tribal")
    assert "tribe" in forms
    assert "tribes" in forms
    assert lexical_match_score(
        "tribal", "Then came the smallest tribe I yet had seen;"
    ) >= 0.5
    assert _exact_claim_hit(
        "tribal",
        {"text": "Then came the smallest tribe I yet had seen;"},
    )
    assert _exact_claim_hit(
        "tribal",
        {"text": "A tribe, with weeds and shells fantastic crown'd,"},
    )
    # Still whole-token — not demon⊂demonstrate style.
    assert lexical_match_score("demon", "demonstrate the truth") < 0.5


def test_multiword_motif_no_stem_latch_to_exact_one():
    """\"tribal horde\": tribe-alone must not exact-claim or lock-wipe."""
    from scriblerus_search import content_stem_match_score, lexical_match_score

    tribe_line = "Then came the smallest tribe I yet had seen;"
    assert lexical_match_score("tribal", tribe_line) >= 0.5
    # AND lock score — tribe alone must not wipe embedding neighbors.
    assert lexical_match_score("tribal horde", tribe_line) < 0.5
    # Stem helper still sees tribe; claim must not latch on it alone.
    assert content_stem_match_score("tribal horde", tribe_line) >= 0.5
    assert not _exact_claim_hit("tribal horde", {"text": tribe_line})
    both = "the tribal horde advances on the plain"
    assert lexical_match_score("tribal horde", both) >= 0.92
    assert _exact_claim_hit("tribal horde", {"text": both})


def test_semantic_widen_allows_non_stem_near_synonym():
    # Sterile Ask: MiniLM neighbors need not share a stem with the Ask.
    assert _widen_query_ok("anachronism", "novelty", semantic=True)
    assert not _widen_query_ok("anachronism", "novelty")  # stem guard still default
    # Blocklist still wins even when semantic.
    assert not _widen_query_ok("skepticism", "faith", semantic=True)
    assert not _widen_query_ok("skepticism", "power", semantic=True)
    assert not _widen_query_ok("anachronism", "people", semantic=True)
    assert not _widen_query_ok("anachronism", "nothing", semantic=True)
    # Range-floor asides can seed sterile fan-out; glue / faith stay blocked.
    mined = _queries_from_vector_hits(
        [
            {
                "similarity": 0.40,
                "text": "Novelty must sit, till custom find a tongue",
            }
        ],
        "anachronism",
        semantic=True,
    )
    assert "Novelty" in mined or "novelty" in {m.lower() for m in mined}
    assert not any(m.lower() == "faith" for m in mined)


def test_hf_nearby_words_does_not_require_stem_or_motif_map():
    """Sterile modern Asks (terrifying) must get MiniLM cousins without hand Motif."""
    import pytest
    from research_graph import _hf_nearby_words, _hf_word_bank, _lexical_synonym_queries

    words, _vecs = _hf_word_bank()
    if not words:
        pytest.skip("MiniLM word bank unavailable in this environment")
    # Stem-only guard would empty this list (horror/fear share no stem).
    near = _hf_nearby_words("terrifying", k=8, min_sim=0.45)
    assert near, "expected MiniLM neighbors for terrifying"
    low = {w.lower() for w in near}
    assert low & {"horror", "fear", "scared", "afraid", "danger", "dangerous"}
    cousins = _lexical_synonym_queries("terrifying", min_sim=0.45)
    assert cousins, "semantic_cousin fan-out must not be empty for terrifying"


def test_unfollowed_trim_keeps_strongest_ask_near_misses():
    """Widen floods must not erase stronger first-pass asides from Not followed."""
    from research_graph import _trim_unfollowed

    rows = [
        {"table": "poem_nodes", "id": i, "text": f"line {i}", "similarity": sim}
        for i, sim in enumerate(
            [0.41, 0.40, 0.39, 0.12, 0.11, 0.10, 0.09, 0.08] + [0.05] * 20
        )
    ]
    kept = _trim_unfollowed(rows, relation="similar", cap=8)
    sims = [float(h["similarity"]) for h in kept]
    assert sims == sorted(sims, reverse=True)
    assert sims[0] == 0.41
    assert 0.39 in sims
    assert len(kept) == 8


def test_short_exact_horror_verse_is_admitted():
    """Double lexical 'Horror of horrors' must not die on a 40-char crumb floor."""
    from research_graph import _admit_exact_matches, _exact_admit_ok
    from scriblerus_search import is_searchable_sense_text

    text = "Horror of horrors! what! his only son!"
    assert _exact_claim_hit("horror", {"text": text})
    assert _exact_admit_ok({"text": text})
    # May still be under the old crumb char floor — admit path must allow it.
    state = {
        "relation": "similar",
        "research_interest": "horror",
        "approved_hits": [],
        "_sense_pool": [],
        "_pass_hits": [],
        "_unfollowed": [
            {
                "table": "poem_nodes",
                "id": 99,
                "text": text,
                "similarity": 1.0,
                "source": "the_hermit",
                "legible": True,
                "valid": True,
                "aside_reason": "not_held",
            }
        ],
    }
    added = _admit_exact_matches(state, "horror")
    assert added >= 1
    held = [h for h in state["approved_hits"] if h.get("approved")]
    assert any("Horror of horrors" in (h.get("text") or "") for h in held)
    assert not any(
        "Horror of horrors" in (h.get("text") or "") for h in state["_unfollowed"]
    )


def test_probe_fanout_keeps_ask_proximity_on_desk():
    # Probe surfaces the line; desk Sense % stays Ask-cosine (not probe 1.00).
    hit = {
        "text": "Dulness o'er all possessed her ancient right",
        "similarity": 0.42,  # ask-anchored
        "probe_similarity": 0.92,
        "probe_query": "Dulness",
        "legible": True,
        "valid": True,
    }
    assert _probe_claim_worthy(hit, "Dulness")
    assert not _hit_claim_worthy(
        {"similarity": 0.32, "text": hit["text"]}
    )  # ask-only, below floors
    prepared = _prepare_probe_claim_hits([hit], "Dulness", ask="anachronism")
    assert len(prepared) == 1
    assert prepared[0]["widen_probe"] == "Dulness"
    assert float(prepared[0]["similarity"]) == 0.42
    assert float(prepared[0]["probe_similarity"]) == 0.92
    assert not prepared[0].get("exact_match")  # Ask-relative, not probe token
    assert _hit_claim_worthy(prepared[0])


def test_probe_fanout_rejects_far_ask_even_with_probe_exact():
    # scourge-in-line must not stamp Sense 1.00 when Ask cosine is weak.
    hit = {
        "text": "The scourge and ruin of my realm and race",
        "similarity": 0.22,
        "probe_similarity": 1.0,
        "legible": True,
        "valid": True,
    }
    assert _probe_claim_worthy(hit, "scourge")
    prepared = _prepare_probe_claim_hits([hit], "scourge", ask="Fascism")
    assert prepared == []
    assert 0.22 < PROBE_HOLD_ASK_FLOOR


def test_mid_cosine_neighbor_stays_on_matches():
    """0.37–0.45 Motif neighbors are holdable — claim bar must not strip them."""
    assert RESEARCH_RANGE_MIN <= 0.37
    mid = {
        "table": "poem_nodes",
        "id": 7,
        "text": "A waking dream that cheats the cheated mind with airy forms enough.",
        "similarity": 0.42,
        "legible": True,
        "valid": True,
        "approved": True,
        "channel": "sense",
    }
    assert not _hit_claim_worthy(mid, ask="hallucination")
    assert _hit_hold_worthy(mid, ask="hallucination")
    low = dict(mid, id=8, similarity=0.37)
    assert _hit_hold_worthy(low, ask="hallucination")
    state = {
        "relation": "similar",
        "research_interest": "hallucination",
        "approved_hits": [mid, low],
        "_unfollowed": [],
    }
    assert _relinquish_unclaimed_holds(state) == 0
    assert len(state["approved_hits"]) == 2


def test_hold_floor_pool_not_labeled_below_claim():
    """Pool neighbors at ~0.40 must promote to Matches — never 'below claim' asides."""
    from research_graph import _reassess

    pool = [
        {
            "table": "poem_nodes",
            "id": i,
            "text": (
                f"On painted ceilings you devoutly stare line {i} "
                f"with enough words for a Motif neighbor."
            ),
            "similarity": sim,
            "legible": True,
            "valid": True,
            "channel": "sense",
            "source": "essay_on_criticism",
        }
        for i, sim in enumerate([0.41, 0.40, 0.39, 0.22])
    ]
    state = {
        "relation": "similar",
        "research_interest": "hallucination",
        "sense_query": "hallucination",
        "hits": list(pool[:3]),
        "_pass_hits": list(pool[:3]),
        "_sense_pool": list(pool),
        "approved_hits": [],
        "_unfollowed": [],
        "loop_count": 0,
        "target_n": 12,
        "decision_trail": [],
        "specialist_notes": [],
    }
    out = _reassess(state)
    held = [h for h in (out.get("approved_hits") or []) if h.get("approved")]
    held_sims = {round(float(h["similarity"]), 2) for h in held}
    assert {0.41, 0.40, 0.39} <= held_sims
    asides = out.get("_unfollowed") or []
    assert not any(
        float(h.get("similarity") or 0) >= 0.39
        and str(h.get("aside_reason") or "") == "below_claim"
        for h in asides
    )
    assert all(
        float(h.get("similarity") or 0) < RESEARCH_RANGE_MIN
        or str(h.get("aside_reason") or "") != "below_claim"
        for h in asides
    )


def test_soft_fill_admits_neighbors_at_or_above_floor():
    # Sterile Ask: ≥ 0.40 neighbors land on Matches; weaker asides stay out.
    state = {
        "relation": "similar",
        "approved_hits": [],
        "_unfollowed": [
            {
                "table": "poem_nodes",
                "id": i,
                "text": f"A measurable verse line number {i} with enough words here.",
                "similarity": sim,
                "legible": True,
                "valid": True,
                "channel": "sense",
            }
            for i, sim in enumerate([0.48, 0.44, 0.41, 0.35, 0.28, 0.12])
        ],
        "_sense_pool": [],
        "_pass_hits": [],
    }
    n = _soft_fill_nearest_ask_hits(state, "hallucination")
    assert n >= SOFT_FILL_MIN_N
    held = state["approved_hits"]
    assert len(held) >= SOFT_FILL_MIN_N
    assert all(h.get("soft_fill") for h in held)
    assert all(float(h["similarity"]) >= SOFT_FILL_FLOOR for h in held)
    assert all(not _hit_claim_worthy(h, ask="hallucination") for h in held)
    assert SOFT_FILL_FLOOR == 0.40


def test_probe_fanout_shortlist_keeps_several_strong_probe_hits():
    from research_graph import _shortlist_probe_fanout

    rows = [
        {
            "table": "poem_nodes",
            "id": i,
            "text": f"Dulness line {i}",
            "similarity": 0.28 + i * 0.001,  # weak ask scores
            "probe_similarity": 0.70 - i * 0.01,  # strong probe scores
            "source": f"src{i % 3}",
        }
        for i in range(8)
    ]
    picked = _shortlist_probe_fanout(rows, "Dulness", limit=6, relation="similar")
    assert len(picked) >= 6
    assert all(float(h["probe_similarity"]) >= 0.30 for h in picked[:6])


def test_triplet_bind_requires_aaa_not_line_count():
    assert sound_bind_of(
        {
            "full_text": "a\nb\nc\nd\ne\nf\ng\nh",
            "display_unit": {"rhyme_scheme": "8-line (ababcdcd)", "line_count": 8},
        }
    ) == ("line", 1)
    assert sound_bind_of(
        {
            "full_text": "One.\nTwo.\nThree.",
            "display_unit": {"rhyme_scheme": "triplet", "line_count": 3},
        }
    ) == ("triplet", 3)
    assert sound_bind_of(
        {
            "full_text": "Oil, though it stink, they drop by drop impart,\n"
            "But souse the cabbage with a bounteous heart.",
            "display_unit": {"rhyme_scheme": "couplet", "line_count": 2},
        }
    ) == ("couplet", 2)


def test_contrary_claim_rejects_near_zero_noise():
    # Mild negatives (−0.07…) are unrelated prose, not antithesis of the Motif.
    weak = {"similarity": -0.04, "text": "Not Neptune's self from all his streams receives"}
    slop = {"similarity": -0.07, "text": "Both must alike from heav'n derive their light"}
    border = {"similarity": -0.10, "text": "Who swell with tributary urns his flood"}
    strong = {"similarity": -0.22, "text": "Idleness is the refuge of weak minds"}
    assert RESEARCH_MAX_SIM_OPPOSITE == -0.10
    assert not _hit_contrary_claim_worthy(weak)
    assert not _hit_contrary_claim_worthy(slop)
    assert _hit_contrary_claim_worthy(border)
    assert _hit_contrary_claim_worthy(strong)
    assert not _has_sense_claim([weak, slop], relation="opposite")
    assert _has_sense_claim([weak, border], relation="opposite")
    # Soft fill never claims contrary.
    assert not _hit_contrary_claim_worthy(
        {"similarity": -0.40, "soft_fill": True, "text": strong["text"]}
    )


def test_scary_contrary_probe_does_not_bypass_ask_ceiling():
    """Antonym Motif probes retrieve; near-zero Ask cosine still fails claim."""
    from research_graph import _motif_antonym_queries

    ants = {a.lower() for a in _motif_antonym_queries("scary")}
    assert "courage" in ants or "boldness" in ants or "calm" in ants
    # courage-on-line + positive Ask ≠ contrary Match
    probe_slop = {
        "similarity": 0.03,
        "probe_similarity": 0.72,
        "probe_query": "courage",
        "contrary_via": "antithesis_probe",
        "text": "With courage fir'd, and with a thirst of blood",
    }
    assert not _hit_contrary_claim_worthy(probe_slop)
    assert not _hit_contrary_claim_worthy(
        {"similarity": -0.08, "text": probe_slop["text"]}
    )
    # Real Ask negation still claims (probe optional).
    assert _hit_contrary_claim_worthy(
        {
            **probe_slop,
            "similarity": -0.18,
        }
    )


def test_widen_rejects_possessive_place_crumbs():
    # steam-carriage asides were probing Tow'r's and stomping better neighbors.
    assert not _widen_query_ok("steam-carriage", "Tow'r's", semantic=True)
    assert not _widen_query_ok("steam-carriage", "Tower's", semantic=True)
    assert _widen_query_ok("steam-carriage", "carriage", semantic=True)


def test_sterile_ask_rivals_beat_weaker_probe_hold():
    # First-pass Trivia carts @0.44 must outrank Tow'r's/steams probe @0.41.
    carts = {
        "table": "poem_nodes",
        "id": 1,
        "text": "To cross the way where carts and coaches roll:",
        "similarity": 0.44,
        "legible": True,
        "valid": True,
        "source": "gay_trivia",
        "channel": "sense",
    }
    towers = {
        "table": "poem_nodes",
        "id": 2,
        "text": "To the Tow'r's moated walls? Here steams ascend",
        "similarity": 0.41,
        "probe_similarity": 0.90,
        "legible": True,
        "valid": True,
        "source": "gay_trivia",
        "channel": "sense",
    }
    probe_hits = _prepare_probe_claim_hits([towers], "Tow'r's", ask="steam-carriage")
    # Possessive probe may be empty after widen guard; stamp manually if needed.
    if not probe_hits:
        tagged = dict(towers)
        tagged["widen_probe"] = "steams"
        tagged["probe_similarity"] = 0.90
        probe_hits = [tagged]
    state = {
        "relation": "similar",
        "_unfollowed": [carts],
        "_sense_pool": [],
        "_pass_hits": [],
        "hits": [],
    }
    rivals = _sterile_ask_rivals(state, probe_hits, ask="steam-carriage")
    assert rivals
    assert float(rivals[0]["similarity"]) == 0.44
    assert rivals[0].get("sterile_ask_keep")
    assert _hit_claim_worthy(rivals[0], ask="steam-carriage")
    assert not _hit_claim_worthy(towers, ask="steam-carriage")  # no probe stamp


def test_name_echo_not_motif_blocks_sense_claim():
    # smithereens ≈ Smithfield is Sound name-echo, not Sense motif.
    smithfield = {
        "text": "Should wag two serpent-tails in Smithfield",
        "similarity": 0.64,
        "legible": True,
        "valid": True,
    }
    assert not _exact_claim_hit("smithereens", smithfield)
    assert _surface_phone_false_sense("smithereens", smithfield)
    assert not _hit_claim_worthy(smithfield, ask="smithereens")
    assert not _has_sense_claim([smithfield], ask="smithereens")
    # Real token / name still claims.
    jenny = {
        "text": "Macheath . Ah Jenny ! thou art a dear Slut.",
        "similarity": 0.70,
        "legible": True,
        "valid": True,
    }
    assert _exact_claim_hit("Jenny", jenny)
    assert not _surface_phone_false_sense("Jenny", jenny)
    assert _hit_claim_worthy(jenny, ask="Jenny")
    # Soft fill may hold ≥0.40 neighbors, but not name-echo false Sense.
    state = {
        "relation": "similar",
        "approved_hits": [],
        "_unfollowed": [
            {**smithfield, "table": "poem_nodes", "id": 1, "channel": "sense"},
            {
                "table": "poem_nodes",
                "id": 2,
                "text": "A measurable verse line with enough words for soft fill here.",
                "similarity": 0.45,
                "legible": True,
                "valid": True,
                "channel": "sense",
            },
        ],
        "_sense_pool": [],
        "_pass_hits": [],
    }
    n = _soft_fill_nearest_ask_hits(state, "smithereens")
    assert n >= 1
    held = state["approved_hits"]
    assert all(not _surface_phone_false_sense("smithereens", h) for h in held)
    assert all(float(h["similarity"]) >= SOFT_FILL_FLOOR for h in held)


if __name__ == "__main__":
    test_curated_motif_claims_synonym_not_glue()
    test_al_adjective_ask_claims_related_noun_lemma()
    test_semantic_widen_allows_non_stem_near_synonym()
    test_probe_fanout_keeps_ask_proximity_on_desk()
    test_probe_fanout_rejects_far_ask_even_with_probe_exact()
    test_soft_fill_admits_neighbors_at_or_above_floor()
    test_probe_fanout_shortlist_keeps_several_strong_probe_hits()
    test_triplet_bind_requires_aaa_not_line_count()
    test_contrary_claim_rejects_near_zero_noise()
    test_widen_rejects_possessive_place_crumbs()
    test_sterile_ask_rivals_beat_weaker_probe_hold()
    test_name_echo_not_motif_blocks_sense_claim()
    print("ok")
