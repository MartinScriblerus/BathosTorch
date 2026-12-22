"""Sentence judge for widen probes. No model, no database."""

from __future__ import annotations

import research_graph as rg


def test_residue_collapse_ranks_below_the_word():
    assert rg._probe_sentence_rank(0.57, 0.40, 0.10) == 0.10


def test_residue_that_holds_keeps_the_tighter_word_score():
    assert rg._probe_sentence_rank(0.70, 0.50, 0.46) == 0.70


def test_residue_that_holds_and_outranks_the_word_becomes_the_rank():
    assert rg._probe_sentence_rank(0.40, 0.55, 0.50) == 0.50


def test_weak_sentence_cannot_count_as_a_hold():
    assert rg._probe_sentence_rank(0.60, 0.10, 0.09) == 0.09


def test_missing_sentence_is_not_a_rank():
    assert rg._probe_sentence_rank(0.50, None, 0.20) is None


def test_strip_removes_the_stem_family_and_leaves_the_rest():
    stripped = rg._strip_path_word(
        "Flatulency is wind pent up in the belly",
        "flatulence",
    )
    assert "flatulency" not in stripped.lower()
    assert "belly" in stripped.lower()
    other = rg._strip_path_word("Call for the farce and the farthing", "farce")
    assert "farce" not in other.lower().split()
    assert "farthing" in other.lower()
    kept = rg._strip_path_word("credit and credence differ here now", "credit")
    assert "credit" not in kept.lower().split()
    assert "credence" in kept.lower()


def test_long_stem_is_the_archive_prefix_and_a_short_one_is_not():
    assert rg._path_match_prefix("flatulence") == "flatule"
    assert rg._path_match_prefix("farce") == "farce"


def test_collapsed_word_sorts_below_a_sentence_that_stays():
    probes = [
        ("beta", 0.57),
        ("gamma", 0.48),
        ("delta", 0.52),
        ("fear", 0.70),
        ("echo", 0.90),
    ]
    sentences = {
        "beta": ["The beta was a public entertainment on the stage"],
        "gamma": ["Gamma is wind pent in the belly and the bowels"],
        "delta": ["A delta is a small copper coin in the purse"],
        "fear": ["Fear is a great dread of harm and danger"],
    }

    def score(_ask, texts):
        out = []
        for text in texts:
            low = text.lower()
            if "entertainment" in low and "beta" in low:
                out.append(0.40)
            elif "entertainment" in low:
                out.append(0.10)
            elif "bowels" in low and "gamma" in low:
                out.append(0.47)
            elif "bowels" in low:
                out.append(0.33)
            elif "copper" in low and "delta" in low:
                out.append(0.27)
            elif "copper" in low:
                out.append(0.08)
            elif "dread" in low and "fear" in low:
                out.append(0.50)
            elif "dread" in low:
                out.append(0.46)
            else:
                out.append(0.0)
        return out

    order, meta = rg._rank_probes_by_sentence(
        "alpha",
        probes,
        sentences_for=lambda _words: sentences,
        score_texts=score,
    )
    assert order == ["fear", "gamma", "beta", "delta", "echo"]
    assert meta["fear"]["sentence_hold"] is True
    assert meta["gamma"]["sentence_hold"] is False
    assert meta["gamma"]["sentence_rank"] == 0.33
    assert meta["beta"]["sentence_rank"] == 0.10
    assert "echo" not in meta


def test_no_sentences_keeps_word_order():
    order, meta = rg._rank_probes_by_sentence(
        "alpha",
        [("beta", 0.5), ("gamma", 0.4)],
        sentences_for=lambda _words: {},
        score_texts=lambda _ask, texts: [0.0 for _ in texts],
    )
    assert order == ["beta", "gamma"]
    assert meta == {}


def test_motif_named_sentence_holds_when_residue_collapses():
    """disproportioned wings: Motif is the score — still a conceptual hold."""
    rg.reset_search_caches()
    wings = (
        "It had a large body, two little disproportioned wings, "
        "a prodigious tail, but no head."
    )
    sents = {"disproportions": [wings]}

    def score(ask, texts):
        out = []
        for t in texts:
            low = t.lower()
            if "disproportioned" in low:
                out.append(0.55)
            elif "wings" in low and "disproportioned" not in low:
                out.append(0.12)  # residue without the Motif word
            else:
                out.append(0.0)
        return out

    _order, meta = rg._rank_probes_by_sentence(
        "disproportion",
        [("disproportions", 0.90)],
        sentences_for=lambda _ws: sents,
        score_texts=score,
        cues=["incongruity"],
    )
    assert meta["disproportions"]["sentence_hold"] is True
    assert meta["disproportions"].get("motif_named") is True
    # Period-cue distance must not strip a Motif-named archive line.
    assert "cue_drift" not in meta["disproportions"]
    key = rg._interest_label("disproportion").strip().lower()
    rg._probe_sentence_cache[key] = {
        "order": ["disproportions"],
        "meta": meta,
    }
    held = rg._best_held_sentence("disproportion")
    assert held is not None and "disproportioned" in held[0]


def test_next_query_follows_the_sentence_order(monkeypatch):
    monkeypatch.setattr(rg, "_motif_synonym_queries", lambda *_a, **_k: [])
    monkeypatch.setattr(rg, "_period_spelling_queries", lambda *_a, **_k: [])
    monkeypatch.setattr(rg, "_dnb_alias_queries", lambda *_a, **_k: [])
    monkeypatch.setattr(rg, "_similar_period_forks_verified", lambda *_a, **_k: [])
    monkeypatch.setattr(rg, "_period_vocab_queries", lambda *_a, **_k: [])
    monkeypatch.setattr(rg, "_judged_neighbor_words", lambda *_a, **_k: ["gamma", "beta"])
    monkeypatch.setattr(rg, "_judged_relation", lambda _word: "period_vocab")
    state = {
        "relation": "similar",
        "research_interest": "alpha",
        "tried_queries": ["alpha"],
        "_nearby_queries": [],
        "_widen_meta": {},
        "approved_hits": [],
    }
    assert rg._next_sense_query(state) == "gamma"
    assert state.get("_widen_pick_relation") == "period_vocab"


def test_period_spelling_still_wins_before_the_sentence():
    """A judged neighbor must not jump a period spelling."""
    monkeypatch_state = {
        "relation": "similar",
        "research_interest": "convergence",
        "tried_queries": ["convergence"],
        "_nearby_queries": [],
        "_widen_meta": {},
        "approved_hits": [],
    }
    called = {"judge": False}

    def boom(*_a, **_k):
        called["judge"] = True
        return ["limit"]

    import research_graph as graph
    from training import period_vocab

    period_vocab.set_freq_dicts({"concurrence": 1837})
    graph._period_spelling_cache.pop("convergence", None)
    orig = graph._text_cosine
    orig_judge = graph._judged_neighbor_words
    graph._text_cosine = lambda a, b: 0.37 if str(b).lower() == "concurrence" else 0.05
    graph._judged_neighbor_words = boom
    try:
        nxt = graph._next_sense_query(monkeypatch_state)
    finally:
        graph._text_cosine = orig
        graph._judged_neighbor_words = orig_judge
        period_vocab.reset_cache()
        graph._period_spelling_cache.pop("convergence", None)
    assert nxt == "concurrence"
    assert called["judge"] is False


def _held_meta(**extra):
    meta = {
        "sentence_hold": True,
        "sentence_full": 0.34,
        "sentence_rank": 0.48,
        "sentence_residue": 0.29,
        "word_sim": 0.48,
    }
    meta.update(extra)
    return meta


def test_bare_cosine_hit_does_not_cancel_the_sentence_judge(monkeypatch):
    monkeypatch.setattr(rg, "_motif_synonym_queries", lambda *_a, **_k: [])
    monkeypatch.setattr(rg, "_period_spelling_queries", lambda *_a, **_k: [])
    monkeypatch.setattr(rg, "_surface_phone_false_sense", lambda *_a, **_k: False)
    monkeypatch.setattr(rg, "_judged_neighbor_words", lambda *_a, **_k: ["gamma"])
    monkeypatch.setattr(rg, "_judged_relation", lambda _word: "semantic_neighbor")
    # Period-fork invent runs before the sentence-judge neighbor pick.
    monkeypatch.setattr(rg, "_similar_period_forks_verified", lambda *_a, **_k: [])
    monkeypatch.setattr(rg, "_period_vocab_queries", lambda *_a, **_k: [])
    monkeypatch.setattr(rg, "_dnb_alias_queries", lambda *_a, **_k: [])
    monkeypatch.setattr(rg, "_motif_synonym_queries", lambda *_a, **_k: [])
    state = {
        "relation": "similar",
        "research_interest": "alpha",
        "tried_queries": ["alpha"],
        "_nearby_queries": [],
        "_widen_meta": {},
        # Soft desk with no Motif exact — sentence judge may still run.
        "approved_hits": [],
    }
    assert rg._next_sense_query(state) == "gamma"


def test_sentence_that_clears_is_the_concept_score():
    rg._probe_sentence_cache["alpha"] = {
        "order": ["gamma"],
        "meta": {"gamma": _held_meta(sentence_full=0.47, sentence_residue=0.40)},
    }
    try:
        assert rg._concept_score_for("alpha", "gamma") == 0.47
    finally:
        rg._probe_sentence_cache.pop("alpha", None)


def test_word_score_is_not_a_concept_score_when_the_sentence_stays_under_the_bar():
    rg._probe_sentence_cache["alpha"] = {
        "order": ["gamma"],
        "meta": {"gamma": _held_meta()},
    }
    try:
        assert rg._concept_score_for("alpha", "gamma") is None
    finally:
        rg._probe_sentence_cache.pop("alpha", None)


def test_collapsed_sentence_is_not_a_concept_score():
    rg._probe_sentence_cache["alpha"] = {
        "order": ["beta"],
        "meta": {
            "beta": {
                "sentence_hold": False,
                "sentence_full": 0.47,
                "sentence_rank": 0.21,
                "sentence_residue": 0.21,
                "word_sim": 0.57,
            }
        },
    }
    try:
        assert rg._concept_score_for("alpha", "beta") is None
    finally:
        rg._probe_sentence_cache.pop("alpha", None)


def test_held_sentence_keeps_the_line_that_names_the_path():
    rg._probe_sentence_cache["alpha"] = {
        "order": ["gamma"],
        "meta": {
            "gamma": _held_meta(sentence_full=0.47, sentence_residue=0.40),
        },
    }
    try:
        prepared = rg._prepare_probe_claim_hits(
            [
                {
                    "table": "poem_nodes",
                    "id": 3,
                    "text": "Gamma is wind pent in the belly and the bowels",
                    "similarity": 0.22,
                    "legible": True,
                    "valid": True,
                }
            ],
            "gamma",
            ask="alpha",
        )
    finally:
        rg._probe_sentence_cache.pop("alpha", None)
    assert len(prepared) == 1
    assert prepared[0]["concept_hold"] is True
    assert prepared[0]["concept_similarity"] == 0.47
    assert rg._hit_hold_worthy(prepared[0], ask="alpha")


def test_bare_cosine_hit_yields_to_the_sentence():
    state = {
        "relation": "similar",
        "research_interest": "alpha",
        "approved_hits": [
            {
                "approved": True,
                "table": "poem_nodes",
                "id": 1,
                "text": "Headlong deep echoing groan the thickets brown",
                "similarity": 0.31,
            },
            {
                "approved": True,
                "concept_hold": True,
                "concept_similarity": 0.48,
                "table": "poem_nodes",
                "id": 3,
                "text": "Gamma is wind pent in the belly and the bowels.",
                "similarity": 0.22,
                "widen_probe": "gamma",
            },
        ],
        "_unfollowed": [],
    }
    assert rg._park_bare_under_concept(state) == 1
    held = [h for h in state["approved_hits"] if h.get("approved")]
    assert [h["id"] for h in held] == [3]
    assert any(h.get("id") == 1 for h in state["_unfollowed"])


def test_floor_clearing_line_stays_beside_a_concept_hit():
    state = {
        "relation": "similar",
        "research_interest": "alpha",
        "approved_hits": [
            {
                "approved": True,
                "table": "poem_nodes",
                "id": 1,
                "text": "Headlong deep echoing groan the thickets brown.",
                "similarity": 0.41,
            },
            {
                "approved": True,
                "concept_hold": True,
                "concept_similarity": 0.48,
                "table": "poem_nodes",
                "id": 3,
                "text": "Gamma is wind pent in the belly and the bowels.",
                "similarity": 0.22,
                "widen_probe": "gamma",
            },
        ],
        "_unfollowed": [],
    }
    assert rg._park_bare_under_concept(state) == 0
    held = [h for h in state["approved_hits"] if h.get("approved")]
    assert {h["id"] for h in held} == {1, 3}


def test_not_followed_line_is_boosted_by_its_sentence():
    """Sentence lift stamps concept_similarity; Matches still need unsupported bar."""
    rg._sentence_clip_cache.clear()
    state = {
        "relation": "similar",
        "research_interest": "alpha",
        "approved_hits": [],
        "_unfollowed": [
            {
                "table": "poem_nodes",
                "id": 9,
                "text": "For food digested takes another name in the body.",
                "similarity": 0.30,
                "legible": True,
                "valid": True,
            }
        ],
    }
    n = rg._sentence_boost_considered(
        state, score_against=lambda _anchor, texts: [0.46 for _ in texts]
    )
    assert n == 1
    assert state["approved_hits"] == []
    aside = state["_unfollowed"]
    assert [h["id"] for h in aside] == [9]
    assert aside[0]["concept_similarity"] == 0.46


def test_sentence_check_does_not_lower_a_line():
    """Lower sentence scores never reduce Ask cosine; below the floor stays aside."""
    rg._sentence_clip_cache.clear()
    state = {
        "relation": "similar",
        "research_interest": "alpha",
        "approved_hits": [],
        "_unfollowed": [
            {
                "table": "poem_nodes",
                "id": 4,
                "text": "A line already scored above its sentence stays put here.",
                "similarity": 0.50,
                "legible": True,
                "valid": True,
            },
            {
                "table": "poem_nodes",
                "id": 5,
                "text": "A weaker line stays aside when its sentence is lower too.",
                "similarity": 0.30,
                "legible": True,
                "valid": True,
            },
        ],
    }
    n = rg._sentence_boost_considered(
        state, score_against=lambda _anchor, texts: [0.20 for _ in texts]
    )
    # 0.50 clears the 0.40 Match floor on its own Ask cosine; 0.30 does not.
    assert n == 1
    approved = state["approved_hits"]
    assert [h["id"] for h in approved] == [4]
    assert approved[0]["similarity"] == 0.50
    assert "concept_similarity" not in approved[0]
    aside = state["_unfollowed"]
    assert [h["id"] for h in aside] == [5]
    assert aside[0]["similarity"] == 0.30
    assert "concept_similarity" not in aside[0]


def test_unsigned_floor_clear_moves_onto_matches():
    """Unsigned Not Followed promotes only at/above unsupported Ask-cosine bar."""
    rg._sentence_clip_cache.clear()
    state = {
        "relation": "similar",
        "research_interest": "alpha",
        "approved_hits": [],
        "_unfollowed": [
            {
                "table": "poem_nodes",
                "id": 8,
                "text": "Headlong deep echoing groan the thickets brown and deep.",
                "similarity": 0.56,
            }
        ],
    }
    n = rg._sentence_boost_considered(
        state, score_against=lambda _anchor, texts: [0.20 for _ in texts]
    )
    assert n == 1
    held = [h for h in state["approved_hits"] if h.get("approved")]
    assert [h["id"] for h in held] == [8]
    assert held[0]["legible"] is True
    assert state["_unfollowed"] == []


def test_phrase_ask_floor_survives_drift_filter_and_sentence_promotion():
    rg._sentence_clip_cache.clear()
    state = {
        "relation": "similar",
        "research_interest": "madness and dulness",
        "approved_hits": [],
        "_unfollowed": [
            {
                "table": "poem_nodes",
                "id": 81,
                "text": "Dulness is ever apt to magnify.",
                "similarity": 0.63,
            },
            {
                "table": "poem_nodes",
                "id": 82,
                "text": "Dulness, good Queen, repeats the jest again.",
                "similarity": 0.57,
            },
            {
                "table": "poem_nodes",
                "id": 83,
                "text": "Their madness continued during the long night.",
                "similarity": 0.39,
            },
            {
                "table": "poem_nodes",
                "id": 84,
                "text": "His madness was explicitly judged illegible here.",
                "similarity": 0.65,
                "legible": False,
            },
        ],
    }

    rg._sentence_boost_considered(
        state, score_against=lambda _anchor, texts: [0.20 for _ in texts]
    )

    assert {h["id"] for h in state["approved_hits"]} == {81, 82}
    assert {h["id"] for h in state["_unfollowed"]} == {83, 84}


def test_phrase_ask_floor_promotion_in_reassess(monkeypatch):
    rg._sentence_clip_cache.clear()
    monkeypatch.setattr(rg, "_keep_concept_sentence_hits", lambda state: 0)
    monkeypatch.setattr(rg, "_next_sense_query", lambda state: "")
    monkeypatch.setattr(rg, "_cosines_against", lambda _anchor, texts: [0.2] * len(texts))
    period = {
        "table": "poem_nodes",
        "id": 91,
        "text": "The council assembled before the break of day.",
        "similarity": 0.19,
        "concept_similarity": 0.69,
        "concept_hold": True,
        "period_relevance": 0.69,
        "legible": True,
        "valid": True,
    }
    above_floor = {
        "table": "poem_nodes",
        "id": 92,
        "text": "Her courage carried her through the long night.",
        "similarity": 0.63,
    }
    state = {
        "relation": "similar",
        "research_interest": "courage and wisdom",
        "sense_query": "courage and wisdom",
        "hits": [period],
        "_sense_pool": [period, above_floor],
        "approved_hits": [],
        "_unfollowed": [],
        "loop_count": 0,
        "target_n": 2,
        "decision_trail": [],
        "specialist_notes": [],
    }

    rg._reassess(state)

    # Period concept_hold seats; Motif-less bare 0.63 is parked under it.
    assert {h["id"] for h in state["approved_hits"]} == {91}
    assert 92 in {h["id"] for h in state["_unfollowed"]}


def test_period_fork_floor_and_ask_order_survive_reassess(monkeypatch):
    rg._sentence_clip_cache.clear()
    monkeypatch.setattr(rg, "_keep_concept_sentence_hits", lambda state: 0)
    monkeypatch.setattr(rg, "_next_sense_query", lambda state: "")
    monkeypatch.setattr(rg, "_cosines_against", lambda _anchor, texts: [0.19] * len(texts))
    weak = {
        "id": 101, "table": "poem_nodes", "text": "Folly clouds the mind of everyone.",
        "similarity": 0.19, "sentence_similarity": 0.19,
        "probe_similarity": 0.69, "legible": True, "valid": True,
    }
    strong = {
        "id": 102, "table": "poem_nodes", "text": "Dulness gives her page the word.",
        "similarity": 0.55, "concept_similarity": 0.41,
        "legible": True, "valid": True,
    }
    state = {
        "relation": "similar",
        "research_interest": "madness and dulness",
        "sense_query": "folly",
        "_widen_meta": {"folly": {"relation": "period_fork"}},
        "hits": [weak, strong],
        "_sense_pool": [weak, strong],
        "approved_hits": [], "_unfollowed": [],
        "loop_count": 1, "target_n": 2,
        "decision_trail": [], "specialist_notes": [],
    }

    rg._reassess(state)

    assert [h["id"] for h in state["approved_hits"]] == [102]
    assert state["approved_hits"][0]["rank_score"] == 0.55
    assert 101 in {h["id"] for h in state["_unfollowed"]}


def test_direct_high_ask_verse_survives_reassess_and_sentence_check(monkeypatch):
    rg._sentence_clip_cache.clear()
    monkeypatch.setattr(rg, "_keep_concept_sentence_hits", lambda state: 0)
    monkeypatch.setattr(rg, "_next_sense_query", lambda state: "")
    monkeypatch.setattr(rg, "_best_held_sentence", lambda ask: None)
    monkeypatch.setattr(rg, "_cosines_against", lambda _anchor, texts: [0.41] * len(texts))
    line = "And dies, when Dulness gives her Page the word."
    hit = {
        "id": 44348, "table": "poem_nodes",
        "match_text": line,
        "text": "Gasps, as they straiten at each end the cord,\n" + line,
        "similarity": 0.553327,
        "legible": True, "valid": True,
    }
    state = {
        "relation": "similar",
        "research_interest": "madness and dulness",
        "sense_query": "madness and dulness",
        "hits": [hit], "_sense_pool": [hit],
        "approved_hits": [], "_unfollowed": [],
        "loop_count": 0, "target_n": 1,
        "decision_trail": [], "specialist_notes": [],
    }
    rg._reassess(state)
    assert [h["id"] for h in state["approved_hits"]] == [44348]
    assert not state["_unfollowed"]


def test_similar_shortlist_keeps_strong_ask_over_weaker_source_seats():
    scored = [
        (28676, "elwin_popeworks", 0.633),
        (41893, "dunciad", 0.605),
        (22456, "moral_essays", 0.593),
        (28700, "elwin_popeworks", 0.589),
        (42498, "dunciad", 0.584),
        (25084, "moral_essays", 0.579),
        (27029, "moral_essays", 0.578),
        (42397, "dunciad", 0.575),
        (12523, "dunciad", 0.571),
        (41539, "dunciad", 0.563),
        (44348, "dunciad", 0.553327),
        (42326, "dunciad", 0.549),
        (9213, "pope_iliad", 0.540),
        (10641, "tale_of_a_tub", 0.507),
        (47164, "parnell_hermit", 0.485),
        (11161, "miscellanies", 0.456),
    ]
    hits = [
        {
            "id": row_id, "table": "poem_nodes", "source": source,
            "text": (
                "And dies, when Dulness gives her Page the word."
                if row_id == 44348 else f"A distinct passage numbered {row_id}."
            ),
            "similarity": score,
        }
        for row_id, source, score in scored
    ]
    selected = rg._shortlist_with_exacts(hits, "Madness and Dulness", 12, "similar")

    assert [h["id"] for h in selected] == [row_id for row_id, _, _ in scored[:12]]


def test_snapshot_refreshes_when_approved_hits_or_scores_change(monkeypatch):
    import training.dual_space as dual_space

    calls = []

    def annotate(_ask, hits, **_kwargs):
        calls.append(len(hits))
        return [dict(hit) for hit in hits]

    monkeypatch.setattr(dual_space, "annotate_sense_hits_with_sound", annotate)
    monkeypatch.setattr(rg, "_expand_display_poems", lambda hits: hits)
    hits = [
        {
            "id": i, "table": "poem_nodes", "source": "work",
            "text": f"A distinct passage for the reader number {i}.",
            "similarity": 0.9 - i * 0.001, "approved": True,
        }
        for i in range(32)
    ]
    state = {
        "relation": "similar", "research_interest": "madness and dulness",
        "approved_hits": hits, "_unfollowed": [],
    }
    assert len(rg._snapshot("test", state)["citations"]) == 32
    target = {
        "id": 44348, "table": "poem_nodes", "source": "dunciad",
        "text": "And dies, when Dulness gives her Page the word.",
        "similarity": 0.553327, "approved": True,
    }
    state["approved_hits"].append(target)
    citations = rg._snapshot("test", state)["citations"]
    assert len(citations) == 33
    assert any(h["id"] == 44348 for h in citations)

    target["similarity"] = 0.56
    target["text"] = "And dies, when Dulness gives her Page the word!"
    citations = rg._snapshot("test", state)["citations"]
    revised = next(h for h in citations if h["id"] == 44348)
    assert revised["similarity"] == 0.56
    assert revised["text"].endswith("!")
    rg._snapshot("test", state)
    assert calls == [32, 33, 33]


def test_sound_revision_skips_cache_for_non_json_hit_data(monkeypatch, caplog):
    import training.dual_space as dual_space

    calls = []

    def annotate(_ask, hits, **_kwargs):
        calls.append(len(hits))
        return [dict(hit) for hit in hits]

    monkeypatch.setattr(dual_space, "annotate_sense_hits_with_sound", annotate)
    monkeypatch.setattr(rg, "_expand_display_poems", lambda hits: hits)
    state = {"relation": "similar", "research_interest": "dulness"}
    hit = {"id": 1, "table": "poem_nodes", "similarity": 0.5, "extra": {"x"}}
    rg._with_sound_revision([hit], state, score=False)
    hit["similarity"] = 0.6
    revised = rg._with_sound_revision([hit], state, score=False)
    assert revised[0]["similarity"] == 0.6
    assert calls == [1, 1]
    assert "Cannot cache sound revision" in caplog.text


def test_phrase_drift_still_rejects_below_ask_floor_despite_sentence_score(monkeypatch):
    """concept_hold may keep a thin Ask cosine; Motif-less bare under unsupported does not hold."""
    monkeypatch.setitem(rg._bar_override, "similar", 0.5)
    state = {"relation": "similar", "research_interest": "courage and wisdom"}
    hit = {
        "table": "poem_nodes",
        "id": 93,
        "text": "Her courage carried her through the long night.",
        "similarity": 0.49,
        "concept_similarity": 0.7,
        "concept_hold": True,
        "legible": True,
        "valid": True,
    }
    assert len(rg._approve_hits(state, [hit])) == 1
    assert rg._hit_hold_worthy(hit, ask="courage and wisdom")
    bare = {
        "table": "poem_nodes",
        "id": 94,
        "text": "A quiet meadow after rain with no Ask tokens here.",
        "similarity": 0.49,
        "legible": True,
        "valid": True,
    }
    # Matches credential (not soft _approve_hits stamp) requires unsupported bar.
    assert not rg._hit_hold_worthy(bare, ask="courage and wisdom")


def test_unsigned_sentence_clear_moves_onto_matches():
    """Sentence lift may stamp concept_hold; Matches still need unsupported bar."""
    rg._sentence_clip_cache.clear()
    state = {
        "relation": "similar",
        "research_interest": "alpha",
        "approved_hits": [],
        "_unfollowed": [
            {
                "table": "poem_nodes",
                "id": 12,
                "text": "For food digested takes another name in the body.",
                "similarity": 0.30,
            }
        ],
    }
    n = rg._sentence_boost_considered(
        state, score_against=lambda _anchor, texts: [0.46 for _ in texts]
    )
    assert n == 1
    assert state["approved_hits"] == []
    aside = state["_unfollowed"]
    assert aside[0]["id"] == 12
    assert aside[0].get("concept_similarity") == 0.46


def test_illegible_line_stays_aside_even_above_the_bar():
    rg._sentence_clip_cache.clear()
    state = {
        "relation": "similar",
        "research_interest": "alpha",
        "approved_hits": [],
        "_unfollowed": [
            {
                "table": "poem_nodes",
                "id": 13,
                "text": "This line was already rejected as not readable verse",
                "similarity": 0.55,
                "legible": False,
                "valid": False,
            }
        ],
    }
    n = rg._sentence_boost_considered(
        state, score_against=lambda _anchor, texts: [0.60 for _ in texts]
    )
    assert n == 0
    assert state["approved_hits"] == []
    assert state["_unfollowed"][0]["id"] == 13


def test_summary_carry_keeps_digestion_and_drops_the_smell_failures():
    """A high cosine is not the summary. The line has to carry its claim."""
    summary = (
        "Sense, past through him, no longer is the same; "
        "For food digested takes another name."
    )
    nurse = (
        "No, Nurse, thou must certainly have eaten some meats of ill "
        "digestion the day before, and that was the real cause of his disorder."
    )
    assert rg._carries_summary({"text": nurse}, summary)
    assert rg._carries_summary({"text": summary}, summary)
    for text in (
        "With crumbled bread I thicken'd well thy mess.",
        "Sprung it from piety, or from despair?",
        "Disorder'd stops to shun the danger near, "
        "Then walks with faintness on, and looks with fear;",
        "Madam, said the Doctor, all these are strong symptoms, "
        "but there remain a few more.",
        "And but more relish'd as the more distress'd:",
    ):
        assert not rg._carries_summary({"text": text}, summary)
    assert rg._carries_summary({"text": summary}, nurse)


def test_line_keeps_its_own_cosine_to_the_conceptual_sentence():
    rg._sentence_clip_cache.clear()
    rg._probe_sentence_cache["alpha"] = {
        "order": ["gamma"],
        "meta": {
            "gamma": _held_meta(
                sentence_full=0.47,
                sentence_residue=0.40,
                sentence_text="Food digested in the belly takes another name.",
            )
        },
    }
    state = {
        "relation": "similar",
        "research_interest": "alpha",
        "approved_hits": [],
        "_unfollowed": [
            {
                "table": "poem_nodes",
                "id": 11,
                "text": "Digested food takes a new name once the meal is done.",
                "similarity": 0.31,
                "legible": True,
                "valid": True,
            },
            {
                "table": "poem_nodes",
                "id": 12,
                "text": "Sprung it from piety, or from despair?",
                "similarity": 0.18,
                "legible": True,
                "valid": True,
            },
        ],
    }

    def score(anchor, texts):
        if "digested" in str(anchor).lower():
            return [0.55 if "digested" in t.lower() else 0.22 for t in texts]
        return [0.31 if "digested" in t.lower() else 0.18 for t in texts]

    try:
        n = rg._sentence_boost_considered(state, score_against=score)
    finally:
        rg._probe_sentence_cache.pop("alpha", None)
        rg._sentence_clip_cache.clear()
    # Lift stamps concept_similarity; Ask 0.31 is below unsupported Matches bar.
    assert n == 1
    assert state["approved_hits"] == []
    aside = {h["id"]: h for h in state["_unfollowed"]}
    assert 11 in aside and 12 in aside
    assert aside[11]["concept_similarity"] == 0.55
    assert aside[12].get("concept_similarity") != 0.47


def test_cut_sentence_does_not_become_a_concept_match():
    rg._sentence_clip_cache.clear()
    rg._probe_sentence_cache["alpha"] = {
        "order": ["gamma"],
        "meta": {
            "gamma": _held_meta(
                sentence_full=0.47,
                sentence_residue=0.40,
                sentence_text="Gamma is wind pent in the belly and the bowels.",
            )
        },
    }
    state = {
        "relation": "similar",
        "research_interest": "alpha",
        "approved_hits": [
            {
                "approved": True,
                "concept_hold": True,
                "concept_similarity": 0.48,
                "table": "poem_nodes",
                "id": 2,
                "text": "Of his purging and vomiting, see a full",
                "similarity": 0.30,
                "legible": True,
                "valid": True,
            }
        ],
        "_unfollowed": [],
    }

    def score(_anchor, texts):
        return [0.60 for _ in texts]

    try:
        rg._sentence_boost_considered(state, score_against=score)
    finally:
        rg._probe_sentence_cache.pop("alpha", None)
        rg._sentence_clip_cache.clear()
    assert state["approved_hits"] == []
    aside = state["_unfollowed"]
    assert aside[0]["id"] == 2
    assert aside[0]["aside_reason"] == "fragment"
    assert aside[0].get("concept_hold") is not True
    assert aside[0]["sentence_similarity"] == 0.60


def test_summary_line_survives_a_speaker_name_echo():
    """A speaker name that phones with the Ask does not drop a summary line."""
    state = {
        "relation": "similar",
        "research_interest": "alpha",
        "approved_hits": [],
    }
    hit = {
        "table": "play_nodes",
        "id": 68,
        "text": (
            "Foss. My disorder now begins to dissipate: it was only a little "
            "flatulency, occasion'd by something hard of digestion."
        ),
        "similarity": 0.37,
        "concept_similarity": 0.71,
        "concept_hold": True,
        "legible": True,
        "valid": True,
    }
    orig = rg._surface_phone_false_sense
    rg._surface_phone_false_sense = lambda *_a, **_k: True
    try:
        rg._approve_hits(state, [hit])
        worthy = rg._hit_claim_worthy(hit, ask="alpha")
    finally:
        rg._surface_phone_false_sense = orig
    held = [h for h in state["approved_hits"] if h.get("approved")]
    assert [h["id"] for h in held] == [68]
    assert worthy is True


def test_under_bar_summary_is_still_the_conceptual_query():
    """A summary under the claim bar is still asked. Lines that carry it are kept."""
    rg._concept_retrieval_cache.clear()
    rg._claim_stem_cache.clear()
    rg._probe_sentence_cache["alpha"] = {
        "order": ["gamma"],
        "meta": {
            "gamma": _held_meta(
                sentence_full=0.34,
                sentence_residue=0.29,
                sentence_text="Gamma is food digested in the belly today.",
            )
        },
    }
    held = rg._best_held_sentence("alpha")
    assert held is not None
    assert held[1] == 0.34
    assert rg._concept_score_for("alpha", "gamma") is None

    def search(sentence):
        assert "digested" in sentence
        return [
            {
                "table": "poem_nodes",
                "id": 9,
                "text": "For food digested takes another name.",
                "similarity": 0.35,
                "source": "donne",
            },
            {
                "table": "poem_nodes",
                "id": 8,
                "text": "Disorder'd stops to shun the danger near, and looks with fear.",
                "similarity": 0.40,
                "source": "hermit",
            },
        ]

    state = {
        "relation": "similar",
        "research_interest": "alpha",
        "approved_hits": [],
        "_unfollowed": [],
    }
    orig_claim = rg._claim_stems
    rg._claim_stems = lambda *_a, **_k: {"digest"}
    try:
        n = rg._keep_concept_sentence_hits(state, search=search)
    finally:
        rg._claim_stems = orig_claim
        rg._probe_sentence_cache.pop("alpha", None)
        rg._concept_retrieval_cache.clear()
        rg._claim_stem_cache.clear()
    assert n == 1
    matches = [h for h in state["approved_hits"] if h.get("approved")]
    assert [h["id"] for h in matches] == [9]
    assert matches[0]["concept_similarity"] == 0.35
    assert matches[0]["concept_hold"] is True


def test_claim_stems_are_the_words_the_summary_score_depends_on():
    rg._claim_stem_cache.clear()
    sentence = "My disorder comes from hard digestion today."

    def score(_ask, texts):
        return [0.29 if "digestion" not in t.lower() else 0.34 for t in texts]

    try:
        stems = rg._claim_stems("alpha", sentence, score_against=score)
    finally:
        rg._claim_stem_cache.clear()
    assert "digest" in stems
    assert "disorde" not in stems


def test_conceptual_sentence_keeps_lines_the_ask_cosine_missed():
    """The held sentence is the query. A line near it is kept at that cosine."""
    rg._concept_retrieval_cache.clear()
    rg._claim_stem_cache.clear()
    rg._probe_sentence_cache["alpha"] = {
        "order": ["gamma"],
        "meta": {
            "gamma": _held_meta(
                sentence_full=0.51,
                sentence_text="Food digested in the belly takes another name.",
            )
        },
    }
    seen: dict[str, str] = {}

    def search(sentence):
        seen["q"] = sentence
        return [
            {
                "table": "poem_nodes",
                "id": 9,
                "text": "For food digested takes another name.",
                "full_text": "For food digested takes another name.",
                "similarity": 0.52,
                "source": "donne",
            },
            {
                "table": "poem_nodes",
                "id": 8,
                "text": "Sprung it from piety, or from despair?",
                "similarity": 0.55,
                "source": "eloisa",
            },
            {
                "table": "poem_nodes",
                "id": 2,
                "text": "Of his purging and vomiting, see a full",
                "similarity": 0.61,
                "source": "dunciad",
            },
            {
                "table": "poem_nodes",
                "id": 4,
                "text": "A line too far from the conceptual sentence here.",
                "similarity": 0.20,
                "source": "misc",
            },
        ]

    state = {
        "relation": "similar",
        "research_interest": "alpha",
        "approved_hits": [],
        "_unfollowed": [],
    }
    orig_claim = rg._claim_stems
    rg._claim_stems = lambda *_a, **_k: {"digest"}
    try:
        n = rg._keep_concept_sentence_hits(state, search=search)
    finally:
        rg._claim_stems = orig_claim
        rg._probe_sentence_cache.pop("alpha", None)
        rg._concept_retrieval_cache.clear()
        rg._claim_stem_cache.clear()
    assert seen["q"] == "Food digested in the belly takes another name."
    assert n == 1
    held = [h for h in state["approved_hits"] if h.get("approved")]
    assert [h["id"] for h in held] == [9]
    assert held[0]["concept_hold"] is True
    assert held[0]["concept_similarity"] == 0.52
    assert all(h.get("id") != 8 for h in held)
    assert all(h.get("id") != 2 for h in state.get("_unfollowed") or [])
