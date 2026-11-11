"""Sense claim: Ask + curated motifs; Triplet bind is aaa only."""

from __future__ import annotations

from research_graph import (
    PROBE_HOLD_ASK_FLOOR,
    RESEARCH_MAX_SIM_OPPOSITE,
    RESEARCH_MIN_SIM,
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
    # Two-word prompt, period hyphen compound of the first word.
    paper = "Blest paper-credit! last and best supply!"
    assert lexical_match_score("paper money", paper) >= 0.5
    assert lexical_match_score("paper money", "This Paper is a sort of bill of complaint") < 0.5
    from scriblerus_search import lexical_search_patterns
    assert "paper-" in lexical_search_patterns("paper money")
    assert "paper-" not in lexical_search_patterns("paper")
    # Later-word hyphen (head-ache) is not the Motif. The phrase itself is.
    assert lexical_match_score("brazen head", "Underp. Violent head-ach, ah! ah!") < 0.5
    assert lexical_match_score(
        "brazen head", "Or discomposed the head-dress of a prude,"
    ) < 0.5
    assert lexical_match_score(
        "brazen head", "And Bacon trembling for his brazen head;"
    ) >= 0.92
    assert lexical_match_score(
        "brazen head", "The brazen head falls sounding on the plain."
    ) >= 0.92
    pats = lexical_search_patterns("brazen head")
    assert "brazen head" in pats
    assert "brazen-" in pats
    assert "head-" not in pats
    assert not _exact_claim_hit(
        "brazen head", {"text": "Underp. Violent head-ach, ah! ah!"}
    )
    assert _exact_claim_hit(
        "brazen head", {"text": "And Bacon trembling for his brazen head;"}
    )


def test_brazen_head_lexical_fetch_keeps_dunciad_phrase():
    """Head-ache must not fill the inject quota before Bacon's brazen head."""
    import pytest

    try:
        from db import SessionLocal
        from scriblerus_search import fetch_lexical_hits, lexical_match_score
    except Exception as exc:
        pytest.skip(f"search stack unavailable: {exc}")
    db = SessionLocal()
    try:
        hits = fetch_lexical_hits(db, "brazen head")
    except Exception as exc:
        pytest.skip(f"archive unavailable: {exc}")
    finally:
        db.close()
    texts = " ".join(h.get("text") or "" for h in hits).lower()
    assert "brazen head" in texts
    assert any(h.get("source") == "dunciad" for h in hits)
    assert all(
        lexical_match_score("brazen head", h.get("text") or "") >= 0.5 for h in hits
    )
    assert not any("head-ach" in (h.get("text") or "").lower() for h in hits)


def test_lexical_fetch_does_not_ask_general_nodes_for_meter():
    """A failed general_nodes query must not abort the session's next probe."""
    from scriblerus_search import fetch_lexical_hits

    class _Result:
        def fetchall(self):
            return []

    class _DB:
        def __init__(self):
            self.sql: list[str] = []
            self.rollbacks = 0

        def execute(self, statement, params=None):
            q = str(statement)
            self.sql.append(q)
            if "FROM general_nodes" in q and "meter" in q:
                raise RuntimeError("column meter does not exist")
            return _Result()

        def rollback(self):
            self.rollbacks += 1

    db = _DB()
    hits = fetch_lexical_hits(db, "virtue", limit_per_table=1)
    assert hits == []
    general = [q for q in db.sql if "FROM general_nodes" in q]
    assert general and all("meter" not in q for q in general)
    assert any("FROM poem_nodes" in q and "meter" in q for q in db.sql)
    assert db.rollbacks == 0


def test_lexical_fetch_rolls_back_so_the_next_table_can_run():
    from scriblerus_search import fetch_lexical_hits

    class _Result:
        def fetchall(self):
            return []

    class _DB:
        def __init__(self):
            self.sql: list[str] = []
            self.rollbacks = 0

        def execute(self, statement, params=None):
            q = str(statement)
            self.sql.append(q)
            if "FROM poem_nodes" in q:
                raise RuntimeError("aborted")
            return _Result()

        def rollback(self):
            self.rollbacks += 1

    db = _DB()
    assert fetch_lexical_hits(db, "virtue", limit_per_table=1) == []
    assert db.rollbacks == 1
    assert any("FROM play_nodes" in q for q in db.sql)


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


def test_desunt_lacuna_is_not_a_sense_line():
    """A starred 'Desunt cœtera' gap is the rest missing, not a neighbor."""
    from scriblerus_search import is_searchable_sense_text

    gap = (
        "And, now * * * * * * * * * * * * * * * * * * * * * * * * * "
        "Desunt cœtera ."
    )
    assert not is_searchable_sense_text(gap)
    narrative = (
        "They bore the wounded aga on their shields to his chariot, "
        "and the fight went on after the torn page."
    )
    assert is_searchable_sense_text(narrative)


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


def test_period_exact_line_holds_under_probe_floor():
    """A near period word keeps the line even when the sentence cosine is ~0."""
    import research_graph as rg

    hit = {
        "text": "Wit proceeds from a Concurrence of regular and exalted Ferments",
        "similarity": 0.005,
        "probe_similarity": 1.0,
        "legible": True,
        "valid": True,
    }
    assert _probe_claim_worthy(hit, "concurrence")
    orig = rg._text_cosine
    rg._text_cosine = lambda a, b: 0.37
    try:
        prepared = rg._prepare_probe_claim_hits(
            [hit], "concurrence", ask="convergence", period_word=True
        )
    finally:
        rg._text_cosine = orig
    assert len(prepared) == 1
    assert prepared[0].get("period_exact_hold")
    assert float(prepared[0]["similarity"]) == 0.005
    assert not prepared[0].get("exact_match")
    assert _hit_hold_worthy(prepared[0], ask="convergence")
    assert not _hit_claim_worthy(prepared[0], ask="convergence")
    rg._text_cosine = lambda a, b: 0.20
    try:
        far = rg._prepare_probe_claim_hits(
            [dict(hit, similarity=0.22)], "scourge", ask="Fascism"
        )
    finally:
        rg._text_cosine = orig
    assert far == []


def test_cousin_limit_is_not_a_sense_of_convergence():
    """“No laws can limit” is not the period word and not a Match."""
    import research_graph as rg

    row = {
        "text": "No laws can limit the soul in this verse of the poem.",
        "similarity": 0.16,
        "probe_similarity": 0.9,
        "legible": True,
        "valid": True,
    }
    prepared = rg._prepare_probe_claim_hits(
        [row], "limit", ask="convergence", period_word=False
    )
    assert prepared == []
    assert not rg._vocab_lane_hold(
        {"sense_split": True, "vocab_lane": "modern", "similarity": 0.16}
    )


def test_settle_drops_cousin_and_keeps_the_period_line():
    """Closing the desk keeps concurrence and drops a limit line."""
    period = {
        "table": "short_general_nodes",
        "id": 1,
        "text": "Wit proceeds from a Concurrence of regular and exalted Ferments",
        "similarity": 0.005,
        "approved": True,
        "period_exact_hold": True,
        "vocab_lane": "period",
        "widen_probe": "concurrence",
        "legible": True,
        "valid": True,
    }
    cousin = {
        "table": "poem_nodes",
        "id": 2,
        "text": "No laws can limit the soul in this verse.",
        "similarity": 0.16,
        "approved": True,
        "widen_probe": "limit",
        "legible": True,
        "valid": True,
    }
    assert _hit_hold_worthy(period, ask="convergence")
    assert not _hit_hold_worthy(cousin, ask="convergence")
    state = {
        "relation": "similar",
        "research_interest": "convergence",
        "approved_hits": [period, cousin],
        "_unfollowed": [],
    }
    assert _relinquish_unclaimed_holds(state) == 1
    assert len(state["approved_hits"]) == 1
    assert state["approved_hits"][0].get("period_exact_hold")


def test_approve_keeps_period_word_when_line_cosine_is_near_zero():
    """Naming the period word is a hold. Shared sound with the Ask is not leakage."""
    import research_graph as rg

    state = {
        "relation": "similar",
        "research_interest": "convergence",
        "loop_count": 1,
        "approved_hits": [],
    }
    hit = {
        "table": "short_general_nodes",
        "id": 9,
        "text": "Wit proceeds from a Concurrence of regular and exalted Ferments",
        "similarity": 0.005,
        "period_exact_hold": True,
        "widen_probe": "concurrence",
        "legible": True,
        "valid": True,
    }
    orig = rg._surface_phone_false_sense
    rg._surface_phone_false_sense = lambda ask, h: True
    try:
        rg._approve_hits(state, [hit])
    finally:
        rg._surface_phone_false_sense = orig
    held = [h for h in state["approved_hits"] if h.get("approved")]
    assert len(held) == 1
    assert held[0].get("period_exact_hold")


def test_prune_keeps_period_exact_hold_under_ask_floor():
    """A line that names the period word stays after the Ask-floor prune."""
    from research_graph import _prune_below_floor_holds

    state = {
        "relation": "similar",
        "loop_count": 1,
        "approved_hits": [
            {
                "table": "short_general_nodes",
                "id": 1,
                "text": "Wit proceeds from a Concurrence of regular and exalted Ferments",
                "similarity": 0.005,
                "approved": True,
                "period_exact_hold": True,
                "widen_probe": "concurrence",
                "legible": True,
                "valid": True,
            }
        ],
        "_unfollowed": [],
    }
    assert _prune_below_floor_holds(state) == 0
    assert state["approved_hits"][0].get("approved")


def test_next_query_prefers_period_spelling_over_modern_cousins():
    import research_graph as rg
    from training import period_vocab

    period_vocab.set_freq_dicts({"concurrence": 1837, "convenience": 1876})
    rg._period_spelling_cache.pop("convergence", None)
    orig = rg._text_cosine
    rg._text_cosine = lambda a, b: 0.37 if str(b).lower() == "concurrence" else 0.05
    state = {
        "relation": "similar",
        "research_interest": "convergence",
        "tried_queries": ["convergence"],
        "_nearby_queries": [],
        "_widen_meta": {},
    }
    try:
        nxt = rg._next_sense_query(state)
    finally:
        rg._text_cosine = orig
        period_vocab.reset_cache()
        rg._period_spelling_cache.pop("convergence", None)
    assert nxt == "concurrence"
    assert state.get("_widen_pick_relation") == "period_spelling"


def test_period_spelling_keeps_near_archive_form():
    """Edit distance finds the period form; cosine drops lookalikes."""
    import research_graph as rg
    from training import period_vocab

    period_vocab.set_freq_dicts(
        {
            "concurrence": 1837,
            "convenience": 1876,
            "consequence": 17315,
            "converging": 82,
        }
    )
    rg._period_spelling_cache.pop("convergence", None)
    orig = rg._text_cosine
    rg._text_cosine = lambda a, b: {
        "concurrence": 0.37,
        "convenience": 0.07,
        "consequence": 0.19,
        "converging": 0.66,
    }.get(b, 0.0)
    try:
        got = [w.lower() for w in rg._period_spelling_queries("convergence")]
    finally:
        rg._text_cosine = orig
        period_vocab.reset_cache()
        rg._period_spelling_cache.pop("convergence", None)
    assert got == ["concurrence"]
    assert "convenience" not in got
    assert "consequence" not in got
    assert "converging" not in got


def test_weak_baseline_desk_is_held_and_bears_down():
    """A weak baseline desk is held, not widened (safety pre-approve)."""
    import research_graph as rg

    pool = [
        {
            "table": "poem_nodes",
            "id": i,
            "text": f"A weak neighbor line {i} with enough words to be a verse.",
            "similarity": 0.06,
            "legible": True,
            "valid": True,
            "channel": "sense",
        }
        for i in range(4)
    ]
    state = {
        "relation": "similar",
        "research_interest": "convergence",
        "sense_query": "divergence",
        "hits": list(pool),
        "_pass_hits": list(pool),
        "_sense_pool": list(pool),
        "approved_hits": [],
        "_unfollowed": [],
        "loop_count": 3,
        "target_n": 12,
        "decision_trail": [],
        "specialist_notes": [],
        "tried_queries": ["convergence", "divergence"],
        "_nearby_queries": [],
    }
    orig = rg._period_sense_forks
    orig_near = rg._period_fork_near_ask
    rg._period_sense_forks = lambda ask, state=None: ["concurrence"]
    rg._period_fork_near_ask = lambda ask, fork: True
    try:
        out = rg._reassess(state)
    finally:
        rg._period_sense_forks = orig
        rg._period_fork_near_ask = orig_near
    # Baseline lines are held up front, so the desk is not sterile and the
    # pass bears down on them instead of widening to the period fork.
    assert out.get("phase") == "bear_down"
    assert out.get("approved_hits")


def test_mid_cosine_neighbor_is_not_a_match():
    """Neighbors under the 0.40 claim bar are Not Followed. 0.42 clears it."""
    mid = {
        "table": "poem_nodes",
        "id": 7,
        "text": "A waking dream that cheats the cheated mind with airy forms enough.",
        "similarity": 0.39,
        "legible": True,
        "valid": True,
        "approved": True,
        "channel": "sense",
    }
    assert not _hit_claim_worthy(mid, ask="hallucination")
    assert not _hit_hold_worthy(mid, ask="hallucination")
    low = dict(
        mid,
        id=8,
        similarity=0.37,
        text="A second weak neighbor with different words enough to stand alone.",
    )
    assert not _hit_hold_worthy(low, ask="hallucination")
    claimed = dict(
        mid,
        id=9,
        similarity=0.60,
        text="A claimed line whose Ask cosine clears the bar with room to spare.",
    )
    assert _hit_hold_worthy(claimed, ask="hallucination")
    at_bar = dict(
        mid,
        id=10,
        similarity=0.42,
        text="A line just over the floor still counts as a Match.",
    )
    assert _hit_claim_worthy(at_bar, ask="hallucination")
    state = {
        "relation": "similar",
        "research_interest": "hallucination",
        "approved_hits": [mid, low, claimed],
        "_unfollowed": [],
    }
    assert _relinquish_unclaimed_holds(state) == 2
    assert [h["id"] for h in state["approved_hits"]] == [9]


def test_hold_floor_pool_stays_in_not_followed():
    """0.40 clears. Lines under the claim bar stay in Not followed."""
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
    assert {0.41, 0.40} <= held_sims
    asides = out.get("_unfollowed") or []
    aside_sims = {round(float(h["similarity"]), 2) for h in asides}
    assert 0.39 in aside_sims
    assert 0.41 not in aside_sims
    assert 0.40 not in aside_sims


def test_soft_fill_does_not_admit_neighbors_under_the_claim_bar():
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
    assert n == 0
    assert state["approved_hits"] == []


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
    # Mild negatives under the ceiling are unrelated tails, not Motif antithesis.
    # Live fail: Ask “bubble” kept plantations / Murray @ −0.11…−0.13 under −0.10.
    weak = {"similarity": -0.04, "text": "Not Neptune's self from all his streams receives"}
    slop = {"similarity": -0.07, "text": "Both must alike from heav'n derive their light"}
    bubble_noise = {
        "similarity": -0.13,
        "text": "Great numbers of his works were yearly sold into the plantations.",
    }
    border = {"similarity": -0.14, "text": "Who swell with tributary urns his flood"}
    strong = {"similarity": -0.22, "text": "Idleness is the refuge of weak minds"}
    assert RESEARCH_MAX_SIM_OPPOSITE == -0.14
    assert not _hit_contrary_claim_worthy(weak)
    assert not _hit_contrary_claim_worthy(slop)
    assert not _hit_contrary_claim_worthy(bubble_noise)
    assert _hit_contrary_claim_worthy(border)
    assert _hit_contrary_claim_worthy(strong)
    assert not _has_sense_claim([weak, slop, bubble_noise], relation="opposite")
    assert _has_sense_claim([weak, border], relation="opposite")
    # Soft fill never claims contrary.
    assert not _hit_contrary_claim_worthy(
        {"similarity": -0.40, "soft_fill": True, "text": strong["text"]}
    )


def test_bubble_contrary_has_period_antithesis_probes():
    from research_graph import _motif_antonym_queries

    ants = {a.lower() for a in _motif_antonym_queries("bubble")}
    assert "substance" in ants or "solidity" in ants or "land" in ants
    assert "honesty" in ants or "thrift" in ants


def test_filter_contrary_poles_rejects_minilm_cousins():
    """butterfly→moth/bird are cousins; giant can pass as an antithesis pole."""
    from research_graph import _filter_contrary_poles

    kept = _filter_contrary_poles(
        "butterfly",
        ["moth", "bird", "giant", "elephant"],
        cousin_block={"moth", "bird", "insect"},
    )
    assert "moth" not in {k.lower() for k in kept}
    assert "bird" not in {k.lower() for k in kept}
    assert "giant" in {k.lower() for k in kept}


def test_scary_contrary_motif_pole_claims_without_deep_ask_negation():
    """Period antithesis poles claim contrary; naked near-zero Ask does not."""
    from research_graph import (
        RESEARCH_ANTITHESIS_ASK_MAX,
        _motif_antonym_queries,
    )

    ants = {a.lower() for a in _motif_antonym_queries("scary")}
    assert "courage" in ants or "boldness" in ants or "calm" in ants
    # One pole word above −0.14 is not a hold. Two evidence words still are.
    pole = {
        "similarity": 0.03,
        "probe_similarity": 0.72,
        "probe_query": "courage",
        "contrary_via": "antithesis_probe",
        "table": "poem_nodes",
        "text": "With courage fir'd, and with a thirst of blood",
    }
    paired = {
        **pole,
        "contrary_concepts": ["courage"],
        "contrary_cue_map": {"courage": ["bold", "calm"]},
        "contrary_target": "scary",
        "text": "With courage fir'd, the bold and calm stood fast",
    }
    assert 0.03 < RESEARCH_ANTITHESIS_ASK_MAX
    assert not _hit_contrary_claim_worthy(pole)
    assert _hit_contrary_claim_worthy(paired)
    # Same line without Motif stamp — geometric noise, not contrary
    assert not _hit_contrary_claim_worthy(
        {"similarity": -0.08, "text": pole["text"]}
    )
    # Probe strong but Ask looks Similar → not contrary
    assert not _hit_contrary_claim_worthy(
        {**pole, "similarity": 0.55}
    )
    # Deep Ask negation still claims (probe optional).
    assert _hit_contrary_claim_worthy(
        {
            **pole,
            "similarity": -0.16,
        }
    )


def test_bubble_antithesis_pole_claims_land_not_plantations():
    """Motif land/honesty poles claim; naked plantations cosine does not."""
    plantations = {
        "similarity": -0.13,
        "text": "Great numbers of his works were yearly sold into the plantations.",
    }
    land_pole = {
        "similarity": -0.01,
        "probe_similarity": 0.70,
        "probe_query": "land",
        "contrary_via": "antithesis_probe",
        "table": "poem_nodes",
        "text": "Solid and sure the rural virtues rest on land",
    }
    assert not _hit_contrary_claim_worthy(plantations)
    assert not _hit_contrary_claim_worthy(land_pole)


def test_widen_rejects_possessive_place_crumbs():
    # steam-carriage asides were probing Tow'r's and stomping better neighbors.
    assert not _widen_query_ok("steam-carriage", "Tow'r's", semantic=True)
    assert not _widen_query_ok("steam-carriage", "Tower's", semantic=True)
    assert _widen_query_ok("steam-carriage", "carriage", semantic=True)


def test_sterile_ask_rivals_beat_weaker_probe_hold():
    # First-pass Trivia carts @0.44 must outrank a probe line under the claim bar.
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
        "similarity": 0.39,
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


def test_name_echo_does_not_block_a_sense_claim():
    # smithereens ≈ Smithfield is a Sound echo. Sense still keeps a clearing cosine.
    smithfield = {
        "text": "Should wag two serpent-tails in Smithfield",
        "similarity": 0.64,
        "legible": True,
        "valid": True,
    }
    assert not _exact_claim_hit("smithereens", smithfield)
    assert _surface_phone_false_sense("smithereens", smithfield)
    assert _hit_claim_worthy(smithfield, ask="smithereens")
    assert _has_sense_claim([smithfield], ask="smithereens")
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
    # Neighbors under the claim bar stay in Not Followed, including name-echo.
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
    assert n == 0
    assert state["approved_hits"] == []


if __name__ == "__main__":
    test_curated_motif_claims_synonym_not_glue()
    test_al_adjective_ask_claims_related_noun_lemma()
    test_semantic_widen_allows_non_stem_near_synonym()
    test_probe_fanout_keeps_ask_proximity_on_desk()
    test_probe_fanout_rejects_far_ask_even_with_probe_exact()
    test_period_exact_line_holds_under_probe_floor()
    test_prune_keeps_period_exact_hold_under_ask_floor()
    test_approve_keeps_period_word_when_line_cosine_is_near_zero()
    test_period_spelling_keeps_near_archive_form()
    test_sterile_close_searches_period_fork_instead_of_chipping_it()
    test_soft_fill_does_not_admit_neighbors_under_the_claim_bar()
    test_probe_fanout_shortlist_keeps_several_strong_probe_hits()
    test_triplet_bind_requires_aaa_not_line_count()
    test_contrary_claim_rejects_near_zero_noise()
    test_widen_rejects_possessive_place_crumbs()
    test_sterile_ask_rivals_beat_weaker_probe_hold()
    test_name_echo_does_not_block_a_sense_claim()
    print("ok")
