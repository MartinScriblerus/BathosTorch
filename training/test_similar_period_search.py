import json

import pytest

import research_graph as rg
from training import eval_pipeline


def test_period_hits_preserve_existing_results_and_ask_scores(monkeypatch):
    searches = []
    direct = {
        "table": "poem_nodes", "id": 1, "source": "poem",
        "text": "Accountability is the subject of this passage.",
        "similarity": 0.43,
    }
    rows = [
        {
            "table": "poem_nodes", "id": 2, "source": "poem",
            "text": "He stands answerable for all his deeds.",
            "similarity": 0.71,
        },
        {
            "table": "poem_nodes", "id": 3, "source": "poem",
            "text": "This related passage does not name the period word.",
            "similarity": 0.65,
        },
    ]
    monkeypatch.setattr(
        rg, "_llm_period_forks",
        lambda ask, state=None, *, prompt=None, avoid=None: ["answerable", "unrelated"],
    )
    monkeypatch.setattr(rg, "_widen_query_ok", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        rg, "_verified_similar_period_forks",
        lambda ask, forks: [fork for fork in forks if fork == "answerable"],
    )
    monkeypatch.setattr(rg, "_cosines_against", lambda ask, texts: [0.55, 0.2])
    monkeypatch.setattr(rg, "_emit_custom_progress", lambda *args, **kwargs: None)
    monkeypatch.setattr(rg, "_sense_item", lambda hit, **kwargs: dict(hit))
    monkeypatch.setattr(rg, "_keep_sense", lambda *args, **kwargs: True)

    def lexical(db, query, **kwargs):
        searches.append(query)
        return rows

    def anchor(batch, ask, *, probe_query):
        for item in batch:
            item["probe_similarity"] = item["similarity"]
            item["probe_query"] = probe_query
            item["similarity"] = 0.08

    monkeypatch.setattr(rg.scriblerus_search, "fetch_lexical_hits", lexical)
    monkeypatch.setattr(
        rg, "_exact_claim_hit",
        lambda q, hit: "answerable" in str(hit.get("text") or "").lower()
        if (q or "").lower() == "answerable"
        else False,
    )
    monkeypatch.setattr(rg, "_exact_sense_hit", lambda q, hit: False)
    # Period cue score and Ask-sentence floor evidence (both ≥ 0.30).
    monkeypatch.setattr(rg, "_cosines_against", lambda ask, texts: [0.55] * len(texts))
    monkeypatch.setattr(rg, "_anchor_hits_to_ask", anchor)
    state = {"relation": "similar", "research_interest": "accountability"}
    added = rg._similar_period_hits(object(), "accountability", state, [direct], 10)

    assert searches == ["answerable"]
    assert direct["similarity"] == 0.43
    assert [hit["id"] for hit in added] == [2]
    assert added[0]["similarity"] == 0.08
    assert added[0]["probe_similarity"] == 0.55
    assert added[0]["period_relevance"] == 0.55
    assert rg._hit_hold_worthy(added[0], ask="accountability")
    assert rg._rank_hits_by_sense([direct, added[0]])[0]["id"] == 1


@pytest.mark.parametrize(
    ("ask_score", "sentence_score", "exact_hold", "floor_ok"),
    [
        # Lexical seat of the period cue clears the period floor even when dilute.
        (0.19, 0.19, True, True),
        (0.05, 0.05, True, True),
        # Without lexical seat, either Ask or sentence must clear 0.30.
        (0.19, 0.19, False, False),
        (0.20, 0.299, False, False),
        (0.299, 0.299, False, False),
        (0.30, 0.19, False, True),
        (0.19, 0.30, False, True),
    ],
)
def test_period_fork_floor_is_inclusive_at_either_boundary(
    ask_score, sentence_score, exact_hold, floor_ok
):
    hit = {
        "id": 81, "table": "poem_nodes",
        "text": "The reader considers this substantial passage.",
        "similarity": ask_score, "sentence_similarity": sentence_score,
        "period_relevance": 0.69, "period_exact_hold": exact_hold,
        "period_fork": True,
        "legible": True, "valid": True,
    }
    assert rg._period_fork_floor_met(hit) is floor_ok
    if exact_hold:
        assert rg._hit_hold_worthy(hit) is True
        state = {"relation": "similar", "research_interest": "a literary theme"}
        assert rg._approve_hits(state, [hit])
    elif not floor_ok:
        assert rg._hit_hold_worthy(hit) is False


def test_period_search_keeps_lexical_cue_seats(monkeypatch):
    """Lines that name the period cue stay — cue cosine no longer gates them."""
    rows = [
        {"table": "poem_nodes", "id": 1, "text": "Folly clouds the mind of everyone.", "similarity": 0.69},
        {"table": "poem_nodes", "id": 2, "text": "Folly tempts the mind to wander.", "similarity": 0.69},
    ]
    monkeypatch.setattr(rg, "_llm_period_forks", lambda *args, **kwargs: ["folly"])
    monkeypatch.setattr(rg, "_verified_similar_period_forks", lambda ask, forks: forks)
    # Avoid live Ollama refill when the suite has a warm Ollama sidecar.
    monkeypatch.setattr(rg, "_similar_period_forks_verified", lambda *a, **k: ["folly"])
    monkeypatch.setattr(rg, "_widen_query_ok", lambda *args, **kwargs: True)
    monkeypatch.setattr(rg, "_emit_custom_progress", lambda *args, **kwargs: None)
    monkeypatch.setattr(rg, "_sense_item", lambda hit, **kwargs: dict(hit))
    monkeypatch.setattr(rg, "_keep_sense", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        rg.scriblerus_search,
        "enrich_results_with_sentence_context",
        lambda db, items, query=None: items,
    )
    monkeypatch.setattr(rg.scriblerus_search, "fetch_lexical_hits", lambda *args, **kwargs: rows)
    monkeypatch.setattr(
        rg, "_exact_claim_hit",
        lambda q, hit: "folly" in str(hit.get("text") or "").lower()
        if (q or "").lower() == "folly"
        else False,
    )
    monkeypatch.setattr(rg, "_exact_sense_hit", lambda q, hit: False)

    def score(query, texts):
        if query == "folly":
            return [0.69] * len(texts)
        return [0.19, 0.30][: len(texts)]

    def anchor(batch, ask, *, probe_query):
        for item in batch:
            item.update(similarity=0.25, probe_query=probe_query, probe_similarity=0.69)

    monkeypatch.setattr(rg, "_cosines_against", score)
    monkeypatch.setattr(rg, "_anchor_hits_to_ask", anchor)
    hits = rg._similar_period_hits(
        object(), "madness and dulness", {"relation": "similar"}, [], 10
    )
    assert {h["id"] for h in hits} == {1, 2}
    assert all(h.get("period_exact_hold") for h in hits)


def test_period_floor_keeps_lexical_seat_in_approval_pruning():
    """period_exact_hold survives Ask-floor prune; bare weak fork does not."""
    lexical = {
        "id": 1, "table": "poem_nodes", "text": "A complete passage about folly.",
        "similarity": 0.19, "sentence_similarity": 0.19,
        "period_relevance": 0.69, "period_exact_hold": True,
        "period_fork": True,
        "legible": True, "valid": True,
    }
    weak_fork = {
        "id": 3, "table": "poem_nodes", "text": "A complete passage about nothing.",
        "similarity": 0.19, "sentence_similarity": 0.19,
        "period_relevance": 0.69, "period_exact_hold": False,
        "period_fork": True,
        "legible": True, "valid": True,
    }
    strong = {
        "id": 2, "table": "poem_nodes", "text": "A complete passage about dulness.",
        "similarity": 0.55, "concept_similarity": 0.41,
        "legible": True, "valid": True,
    }
    state = {
        "relation": "similar", "research_interest": "madness and dulness",
        "approved_hits": [], "_unfollowed": [],
    }
    rg._approve_hits(state, [lexical, weak_fork, strong])
    ids = {h["id"] for h in state["approved_hits"]}
    assert 1 in ids and 2 in ids and 3 not in ids
    state["approved_hits"].append(dict(weak_fork, approved=True))
    assert rg._prune_below_floor_holds(state) == 1
    kept = {h["id"] for h in state["approved_hits"]}
    assert 1 in kept and 2 in kept and 3 not in kept


def test_missing_period_sentence_score_still_holds_with_lexical_seat(monkeypatch, caplog):
    """Lexical period seat does not need a sentence cosine to hold."""
    hit = {
        "id": 103, "table": "poem_nodes",
        "text": "A complete passage about an old word.",
        "similarity": 0.19, "period_relevance": 0.69,
        "period_exact_hold": True, "period_fork": True,
        "legible": True, "valid": True,
    }
    monkeypatch.setattr(rg, "_cosines_against", lambda _ask, texts: [None] * len(texts))
    state = {"relation": "similar", "research_interest": "a literary theme"}
    assert rg._approve_hits(state, [hit])
    assert rg._hit_hold_worthy(hit)
    bare = dict(hit, period_exact_hold=False, id=104)
    state2 = {"relation": "similar", "research_interest": "a literary theme"}
    assert rg._approve_hits(state2, [bare]) == []
    assert "Missing sentence score for period-fork hit 104" in caplog.text


@pytest.mark.parametrize(
    ("ask", "period", "passage"),
    [
        ("sorrow", "grief", "She bears her grief through every passing year."),
        ("freedom", "liberty", "They sought their liberty beyond the sea."),
        ("courage", "valour", "Their valour held the line against the foe."),
    ],
)
def test_period_search_and_mrr_generalize_across_concepts(
    monkeypatch, ask, period, passage
):
    searches = []

    def chat(system, user, **kwargs):
        if system.startswith(rg._SIMILAR_PERIOD_VERIFY_PROMPT):
            return json.dumps({"verdicts": [{"term": period, "same_meaning": True}]})
        return json.dumps({"forks": [period]})

    def lexical(db, query, **kwargs):
        searches.append(query)
        return [{"table": "poem_nodes", "id": 1, "source": "poem",
                 "text": passage, "similarity": 0.6}]

    def anchor(batch, query, *, probe_query):
        for item in batch:
            item["probe_query"] = probe_query
            item["probe_similarity"] = item["similarity"]
            item["similarity"] = 0.1

    monkeypatch.setattr(rg, "_ollama_preflight", lambda: "offline")
    monkeypatch.setattr(rg, "_chat", chat)
    monkeypatch.setattr(rg, "_correct_period_forks", lambda forks: forks)
    monkeypatch.setattr(rg, "_widen_query_ok", lambda *args, **kwargs: True)
    monkeypatch.setattr(rg, "_cosines_against", lambda query, texts: [0.6])
    monkeypatch.setattr(rg, "_emit_custom_progress", lambda *args, **kwargs: None)
    monkeypatch.setattr(rg, "_sense_item", lambda hit, **kwargs: dict(hit))
    monkeypatch.setattr(rg, "_keep_sense", lambda *args, **kwargs: True)
    monkeypatch.setattr(rg, "_anchor_hits_to_ask", anchor)
    monkeypatch.setattr(rg.scriblerus_search, "fetch_lexical_hits", lexical)
    monkeypatch.setattr(
        rg, "_exact_claim_hit",
        lambda fork, hit: period.lower() in str(hit.get("text") or "").lower(),
    )
    monkeypatch.setattr(rg, "_exact_sense_hit", lambda fork, hit: False)

    hits = rg._similar_period_hits(
        object(), ask, {"relation": "similar", "research_interest": ask}, [], 10
    )
    assert searches == [period]
    assert len(hits) == 1
    assert hits[0]["period_relevance"] == 0.6
    result = eval_pipeline.score_group(
        {"ask": ask, "relation": "similar", "gold": [passage]}, hits
    )
    assert result["gold_ranks"] == [1]
    assert result["metrics"]["MRR"] == 1.0


def test_period_hit_does_not_duplicate_existing_result(monkeypatch):
    existing = {
        "table": "poem_nodes", "id": 1, "source": "poem",
        "text": "He stands answerable for all his deeds.",
        "similarity": 0.42,
    }
    monkeypatch.setattr(
        rg, "_llm_period_forks",
        lambda ask, state=None, *, prompt=None, avoid=None: ["answerable"],
    )
    monkeypatch.setattr(rg, "_widen_query_ok", lambda *args, **kwargs: True)
    monkeypatch.setattr(rg, "_verified_similar_period_forks", lambda ask, forks: forks)
    monkeypatch.setattr(rg, "_cosines_against", lambda ask, texts: [0.55])
    monkeypatch.setattr(rg, "_emit_custom_progress", lambda *args, **kwargs: None)
    monkeypatch.setattr(rg, "_sense_item", lambda hit, **kwargs: dict(hit))
    monkeypatch.setattr(rg, "_keep_sense", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        rg.scriblerus_search, "fetch_lexical_hits",
        lambda *args, **kwargs: [dict(existing, similarity=0.7)],
    )
    monkeypatch.setattr(
        rg, "_exact_claim_hit",
        lambda fork, hit: "answerable" in str(hit.get("text") or "").lower(),
    )
    monkeypatch.setattr(rg, "_exact_sense_hit", lambda fork, hit: False)

    def anchor(batch, ask, *, probe_query):
        for item in batch:
            item["probe_similarity"] = item["similarity"]
            item["probe_query"] = probe_query
            item["similarity"] = 0.2

    monkeypatch.setattr(rg, "_anchor_hits_to_ask", anchor)
    added = rg._similar_period_hits(
        object(), "accountability", {"relation": "similar"}, [existing], 10
    )

    assert added == []
    assert existing["similarity"] == 0.42
    assert existing["period_relevance"] == 0.55


def test_initial_similar_search_skips_period_forks_when_motif_rich(monkeypatch):
    """≥3 Motif exacts — skip period invent. One Motif exact still fans out."""
    directs = [
        {
            "table": "poem_nodes",
            "id": i,
            "source": "poem",
            "text": f"Accountability line {i} of this passage.",
            "similarity": 0.65,
            "exact_match": True,
        }
        for i in (1, 2, 3)
    ]
    searches = []
    lex_queries = []

    def search(db, **kwargs):
        searches.append(kwargs["query"])
        return list(directs)

    def lexical(db, query, **kwargs):
        lex_queries.append(query)
        return []

    monkeypatch.setattr(rg.scriblerus_search, "search_literature", search)
    monkeypatch.setattr(rg.scriblerus_search, "fetch_lexical_hits", lexical)
    monkeypatch.setattr(rg.scriblerus_search, "query_is_lexical_anchor", lambda query: False)
    monkeypatch.setattr(rg, "_sense_item", lambda hit, **kwargs: dict(hit))
    monkeypatch.setattr(rg, "_keep_sense", lambda *args, **kwargs: True)
    monkeypatch.setattr(rg, "_emit_custom_progress", lambda *args, **kwargs: None)
    monkeypatch.setattr(rg, "_motif_synonym_queries", lambda ask: [])
    monkeypatch.setattr(rg, "_period_vocab_queries", lambda *args, **kwargs: [])
    monkeypatch.setattr(rg, "_lexical_synonym_queries", lambda ask: [])
    monkeypatch.setattr(rg, "_queries_from_vector_hits", lambda *args, **kwargs: [])
    monkeypatch.setattr(rg, "_similar_period_forks_verified", lambda *a, **k: ["answerable"])
    monkeypatch.setattr(
        rg, "_exact_claim_hit",
        lambda q, hit: "accountability" in str(hit.get("text") or "").lower(),
    )
    monkeypatch.setattr(rg, "_exact_sense_hit", lambda q, hit: False)
    state = {
        "relation": "similar", "research_interest": "accountability",
        "sense_query": "accountability", "loop_count": 0,
    }

    hits = rg._run_sense(object(), "accountability", state, 10)

    assert searches == ["accountability"]
    assert lex_queries == []
    assert {hit["id"] for hit in hits} == {1, 2, 3}


def test_period_verifier_requires_explicit_same_meaning(monkeypatch):
    calls = []

    def chat(*args, **kwargs):
        calls.append(kwargs)
        return (
            '{"verdicts":[{"term":"answerable","same_meaning":true},'
            '{"term":"dishonest","same_meaning":false}]}'
        )

    monkeypatch.setattr(
        rg, "_chat", chat,
    )
    assert rg._verified_similar_period_forks(
        "accountability", ["answerable", "dishonest", "unmentioned"]
    ) == ["answerable"]
    assert calls[0]["num_predict"] >= 256


def test_period_hit_must_name_the_fork_word(monkeypatch):
    """Unnamed cosine neighbors of a fork must not take desk seats."""
    monkeypatch.setattr(
        rg, "_llm_period_forks", lambda ask, state=None, *, prompt=None, avoid=None: ["responsibility"]
    )
    monkeypatch.setattr(rg, "_verified_similar_period_forks", lambda ask, forks: forks)
    monkeypatch.setattr(rg, "_widen_query_ok", lambda *args, **kwargs: True)
    monkeypatch.setattr(rg, "_emit_custom_progress", lambda *args, **kwargs: None)
    monkeypatch.setattr(rg, "_sense_item", lambda hit, **kwargs: dict(hit))
    monkeypatch.setattr(rg, "_keep_sense", lambda *args, **kwargs: True)
    monkeypatch.setattr(rg, "_cosines_against", lambda ask, texts: [0.51])
    monkeypatch.setattr(
        rg.scriblerus_search, "fetch_lexical_hits",
        lambda *args, **kwargs: [
            {"table": "poem_nodes", "id": 1, "source": "poem",
             "text": "Care for those entrusted to your keeping.", "similarity": 0.51},
        ],
    )
    monkeypatch.setattr(rg, "_exact_claim_hit", lambda fork, hit: False)
    monkeypatch.setattr(rg, "_exact_sense_hit", lambda fork, hit: False)

    def anchor(batch, ask, *, probe_query):
        for item in batch:
            item["probe_similarity"] = item["similarity"]
            item["probe_query"] = probe_query
            item["similarity"] = 0.1

    monkeypatch.setattr(rg, "_anchor_hits_to_ask", anchor)
    hits = rg._similar_period_hits(
        object(), "accountability", {"relation": "similar"}, [], 10
    )
    assert hits == []


def test_period_fork_spelling_corrects_only_unambiguous_unattested_words(monkeypatch):
    from training import period_vocab

    monkeypatch.setattr(
        period_vocab, "_get_ecco",
        lambda: {"responsible": 30, "liable": 25, "olde": 1,
                 "oldes": 20, "light": 20, "night": 20},
    )
    assert rg._correct_period_forks(
        ["responisble", "liable", "olde", "xight", "xyzzzz"]
    ) == ["responsible", "liable", "olde", "xight", "xyzzzz"]


def test_period_fork_correction_precedes_model_verification(monkeypatch):
    from training import period_vocab

    monkeypatch.setattr(period_vocab, "_get_ecco", lambda: {"responsible": 30})
    monkeypatch.setattr(rg, "_ollama_preflight", lambda: "ok")
    monkeypatch.setattr(rg, "_chat", lambda *args, **kwargs: '{"forks":["responisble"]}')
    assert rg._llm_period_forks("responsibility") == ["responsible"]


def test_contrary_retry_anchors_on_same_meaning_period_prompt(monkeypatch):
    calls = []

    def chat(system, user, **kwargs):
        calls.append((system, user))
        return '{"forks":["vigorous"]}' if len(calls) == 1 else "{}"

    monkeypatch.setattr(rg, "_ollama_preflight", lambda: "offline")
    monkeypatch.setattr(rg, "_chat", chat)
    monkeypatch.setattr(rg, "_correct_period_forks", lambda forks: forks)
    monkeypatch.setattr(rg, "_parse_contrary_concepts", lambda raw, ask: [])
    monkeypatch.setattr(rg, "_remember_contrary_tried", lambda concepts: None)
    monkeypatch.setattr(rg, "_remember_contrary_concepts", lambda ask, concepts: None)

    rg._llm_contrary_concepts("active", retry=True)

    assert calls[0][0] == rg._SIMILAR_PERIOD_FORK_PROMPT
    assert "vigorous" in calls[1][0]


def test_similar_rank_names_the_signal_that_ordered_each_hit():
    hits = [
        {"id": 1, "similarity": 0.30},
        {"id": 2, "similarity": 0.20, "concept_similarity": 0.55},
        {"id": 3, "similarity": 0.25, "concept_similarity": 0.25, "period_relevance": 0.62},
    ]
    ranked = rg._rank_hits_by_sense(hits, relation="similar")
    assert [(h["id"], h["rank_source"]) for h in ranked] == [
        (1, "ask"), (3, "ask"), (2, "ask"),
    ]
    assert [h["rank_score"] for h in ranked] == [0.30, 0.25, 0.20]
    assert rg.similar_rank_score(hits[0]) == 0.30


def test_reset_search_caches_clears_ask_state():
    rg._period_fork_cache["x"] = ["a"]
    rg._concept_retrieval_cache["x"] = [{"id": 1}]
    rg._probe_sentence_cache["x"] = {"order": [], "meta": {}}
    rg._last_contrary_tried.append("x")
    rg._contrary_concept_meta["ask"] = {"pole": {"concept": "pole"}}
    rg._contrary_contrast_log.append({"ask": "x"})
    rg._ask_neighbor_checked["ask"] = {"tok"}
    rg.reset_search_caches()
    assert not (rg._period_fork_cache or rg._concept_retrieval_cache
                or rg._probe_sentence_cache or rg._last_contrary_tried
                or rg._contrary_concept_meta or rg._contrary_contrast_log
                or rg._ask_neighbor_checked)


def test_stamp_similar_rank_matches_score():
    hits = [{"similarity": 0.2, "period_relevance": 0.7}]
    rg.stamp_similar_rank(hits)
    assert hits[0]["rank_score"] == 0.2 and hits[0]["rank_source"] == "ask"


def test_probe_ranking_demotes_cue_drift_but_never_empties():
    sents = {
        "doubt": ["we doubt of God"],
        "melancholy": ["the melancholy train"],
    }
    table = {
        ("ambivalence", "we doubt of God"): 0.25,
        ("ambivalence", "the melancholy train"): 0.30,
        ("doubt", "we doubt of God"): 0.55,
        ("doubt", "the melancholy train"): 0.15,
    }

    def score(ask, texts):
        return [table.get((ask, t), 0.0) for t in texts]

    order, meta = rg._rank_probes_by_sentence(
        "ambivalence", [("melancholy", 0.5), ("doubt", 0.4)],
        sentences_for=lambda ws: sents, score_texts=score, cues=["doubt"],
    )
    assert order[0] == "doubt"
    assert meta["melancholy"]["cue_drift"] and not meta["melancholy"]["sentence_hold"]
    assert "cue_drift" not in meta["doubt"]

    order, meta = rg._rank_probes_by_sentence(
        "ambivalence", [("melancholy", 0.5)],
        sentences_for=lambda ws: sents, score_texts=score, cues=["doubt"],
    )
    assert order == ["melancholy"]


def test_probe_pool_is_larger_than_kept_lines_and_best_line_represents_word():
    assert rg.PROBE_SENTENCE_POOL > rg.PROBE_SENTENCE_LINES
    lines = [f"filler line number {i} with awake" for i in range(10)]
    lines.append("sleepless lovers just at twelve awake")
    table = {("restless", t): 0.1 for t in lines}
    table[("restless", "sleepless lovers just at twelve")] = 0.6
    table[("restless", "sleepless lovers just at twelve awake")] = 0.62

    def score(ask, texts):
        return [table.get((ask, t), 0.1) for t in texts]

    _, meta = rg._rank_probes_by_sentence(
        "restless", [("awake", 0.7)],
        sentences_for=lambda ws: {"awake": lines}, score_texts=score,
    )
    assert meta["awake"]["sentence_text"] == "sleepless lovers just at twelve awake"


def test_clip_path_sentence_does_not_split_at_abbreviation():
    text = "Awake, my St. John! leave all meaner things\nTo low ambition."
    assert rg._clip_path_sentence(text, "awake").startswith("Awake, my St. John!")


def test_kinship_compound_does_not_name_a_phrase_ask():
    import scriblerus_search as ss

    assert ss.kinship_compound_leak("grand tour", "Her grand-children came to see the tour.")
    assert ss.kinship_compound_leak("grand tour", "My grand-mother took a tour.")
    assert ss.lexical_match_score("grand tour", "My grand-mother took a tour.") < 1.0
    assert not ss.kinship_compound_leak("grand tour", "He made the grand tour of France.")
    assert ss.lexical_match_score("grand tour", "He made the grand tour of France.") == 1.0
    assert ss.lexical_match_score("paper money", "paper-credit sinks") >= 1.0
    assert not ss.kinship_compound_leak("grandmother", "My grand-mother sat.")


def test_phrase_ask_ranks_by_ask_not_period_fork():
    hits = [
        {"id": 1, "similarity": 0.60, "period_relevance": 0.40, "period_primary": True},
        {"id": 2, "similarity": 0.30, "period_relevance": 0.55, "period_primary": True},
        {"id": 3, "similarity": 0.50},
    ]
    ranked = rg._rank_hits_by_sense(hits, relation="similar")
    assert [h["id"] for h in ranked] == [1, 3, 2]
    assert all(h["rank_source"] == "ask" for h in ranked)


def test_prose_fragments_and_headings_are_not_sentences():
    import scriblerus_search as ss

    f = ss.is_prose_fragment_or_heading
    assert f("Of the first sort, nothing so much conduces to the bathos, as the", "short_general_nodes")
    assert f("Another source of the bathos is,", "short_general_nodes")
    assert f("That there is an art of the bathos, or profund .", "short_general_nodes")
    assert not f("These are the chief characteristics of the bathos, and in each we are blessed.", "short_general_nodes")
    assert not f("Repairs her smiles, awakens ev'ry grace,", "poem_nodes")


def test_motif_lexical_stitches_linebroken_dedicatory_prose():
    """Rape dedicatory scrapes mid-sentence — Motif must still claim familiarities."""
    import scriblerus_search as ss
    from db import SessionLocal

    db = SessionLocal()
    try:
        hits = ss.fetch_lexical_hits(db, "familiarity", limit_per_table=80)
    finally:
        db.close()
    rol = [
        h
        for h in hits
        if h.get("source") == "rape_of_the_lock"
        and "familiarities" in (h.get("text") or "").lower()
    ]
    assert rol, "epistle dedicatory Motif hit missing"
    text = rol[0]["text"]
    assert "intimate familiarities" in text.lower()
    assert "chastity" in text.lower()
    assert not ss.is_prose_fragment_or_heading(text, "short_general_nodes")


def test_phrase_ask_neighbours_drop_single_word_drift(monkeypatch):
    import torch
    import ml

    words = ["grandeur", "grandsires", "peregrination", "voyage"]
    vecs = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.8, 0.2], [0.7, 0.3]])
    monkeypatch.setattr(rg, "_hf_word_bank", lambda: (words, vecs))
    monkeypatch.setattr(ml, "embed", lambda texts: torch.tensor([[1.0, 0.0]] * len(texts)))
    monkeypatch.setattr(rg, "_widen_query_ok", lambda *a, **k: True)
    phrase = [w for w, _ in rg._hf_nearby_scored("grand tour", k=8, min_sim=0.1)]
    assert phrase == ["peregrination", "voyage"] or set(phrase) == {"peregrination", "voyage"}
    single = [w for w, _ in rg._hf_nearby_scored("grand", k=8, min_sim=0.1)]
    assert "grandeur" in single


def test_lone_word_drift_is_not_a_phrase_hit():
    import scriblerus_search as ss

    assert ss.lone_word_drift("grand tour", "As apes our grandsires, in their doublets drest.")
    assert ss.lone_word_drift("grand tour", "The grandeur of the court.")
    assert not ss.lone_word_drift("grand tour", "He made the grand tour of France.")
    assert not ss.lone_word_drift("grand tour", "Yet travel made them what they were.")
    assert not ss.lone_word_drift("grandeur", "The grandeur of the court.")
    hit = {"text": "Her great grandsire wore a ring.", "period_relevance": 0.0}
    assert rg._lone_word_drift("grand tour", hit)
    # Bare period_relevance no longer exempts; the line must name the cue.
    assert rg._lone_word_drift("grand tour", {**hit, "period_relevance": 0.4})
    assert not rg._lone_word_drift(
        "grand tour", {**hit, "period_relevance": 0.4, "period_exact_hold": True}
    )


def test_free_speech_drops_single_word_drift_above_claim_bar():
    """Phrase Ask must not keep Iliad speech-only / free-born lines at ≥0.40."""
    import scriblerus_search as ss

    # Rare-pole hyphen Motif (paper-credit) still locks; common-word free-* does not.
    assert ss.phrase_named_by_hyphen_compound("paper money", "paper-credit sinks")
    assert not ss.phrase_named_by_hyphen_compound("free speech", "free-born citizen")
    assert ss.lexical_match_score("paper money", "paper-credit sinks") >= 1.0
    assert ss.lexical_match_score("free speech", "Is this free-born?") < 0.5

    junk = [
        "Whose speech you took, and gave it to a friend?",
        "Is this what you call to be free-born?",
        "through whose free-opening gate",
        "Left free the human will.",
        "Soft moving speech, and pleasing outward show,",
        "We cannot too earnestly recommend the abuse of speech.",
    ]
    gold = [
        "He defended free speech against the crown.",
        "Yes, the last pen for freedom let me draw, When truth stands trembling on the edge of law;",
        "freedom of speech is a right",
        "In free debate, my friends, your sentence speak;",
        "To whom Pelides: From thy inmost soul Speak what thou knowst, and speak without control.",
    ]
    for t in junk:
        hit = {
            "table": "poem_nodes",
            "id": hash(t) % 100000,
            "text": t,
            "match_text": t,
            "similarity": 0.55,
            "sentence_similarity": 0.30,
            "legible": True,
            "valid": True,
        }
        assert ss.lone_word_drift("free speech", t), t
        assert not rg._hit_hold_worthy(hit, ask="free speech"), t
        state = {
            "relation": "similar",
            "research_interest": "free speech",
            "approved_hits": [],
        }
        assert rg._approve_hits(state, [hit]) == [], t

    for t in gold:
        hit = {
            "table": "poem_nodes",
            "id": hash(t) % 100000,
            "text": t,
            "match_text": t,
            "similarity": 0.56,  # Motif-less bare cosine needs unsupported bar
            "legible": True,
            "valid": True,
        }
        assert not ss.lone_word_drift("free speech", t), t
        assert rg._hit_hold_worthy(hit, ask="free speech"), t


def test_derived_forms_match_whole_tokens_only():
    import scriblerus_search as ss

    assert ss.lexical_match_score("travel", "wonderful is the knowledge of a Traveller.") == 1.0
    assert ss.lexical_match_score("travel", "He travelled far.") == 1.0
    assert ss.lexical_match_score("carry", "A carrier came.") == 1.0
    assert ss.lexical_match_score("man", "the manner of it") == 0.0
    forms = ss._english_inflection_variants("travel")
    assert {"traveller", "travelling", "traveled"} <= set(forms)


def test_exact_under_claim_does_not_leapfrog_ask_cosine():
    """Peachum-class surface exact @ 0.32 must not outrank a claim-bar cosine neighbor."""
    soft_exact = {
        "id": 1, "exact_match": True, "exact_surface": True, "similarity": 0.32,
        "legible": True, "valid": True,
    }
    claim_cosine = {
        "id": 2, "similarity": 0.43,
        "legible": True, "valid": True,
    }
    hard_exact = {
        "id": 3, "exact_match": True, "exact_surface": True, "similarity": 0.48,
        "legible": True, "valid": True,
    }
    ranked = rg._rank_hits_by_sense(
        [soft_exact, claim_cosine, hard_exact], relation="similar"
    )
    assert [h["id"] for h in ranked] == [3, 2, 1]
    assert ranked[0]["rank_source"] == "exact"
    assert ranked[1]["rank_source"] == "ask"
    assert ranked[2]["rank_source"] == "exact_soft"


def test_inflection_motif_exact_outranks_period_ask_seats():
    """intelligibility→intelligible Motif must not lose to invent period forks."""
    motif = {
        "id": 9766,
        "exact_match": True,
        "exact_surface": False,
        "similarity": 0.23,
        "text": "astonishing Views … moral, intelligible, and unintelligible!",
        "legible": True,
        "valid": True,
    }
    period = {
        "id": 99,
        "similarity": 0.34,
        "period_exact_hold": True,
        "period_fork": True,
        "text": "strong Comprehension, Quickness of Conception",
        "legible": True,
        "valid": True,
    }
    ranked = rg._rank_hits_by_sense([period, motif], relation="similar")
    assert [h["id"] for h in ranked] == [9766, 99]
    assert ranked[0]["rank_source"] == "exact_motif"


def test_period_seat_with_negative_sentence_is_not_hold_worthy():
    """Settle/Wits-class: period cue named but sentence cosine anti-Motif."""
    hit = {
        "id": 9901,
        "similarity": 0.22,
        "sentence_similarity": -0.06,
        "period_relevance": 0.23,
        "period_exact_hold": True,
        "period_fork": True,
        "legible": True,
        "valid": True,
    }
    assert rg._period_fork_floor_met(hit) is True
    assert rg._hit_hold_worthy(hit, ask="intelligence") is False


def test_cap_period_only_matches_prefers_sentence_then_ask():
    """Dilute period flood: keep top N by sentence, then Ask — not cue cosine."""
    hits = []
    for i, (ask, period, sent) in enumerate(
        [
            (0.25, 0.50, 0.30),  # keep — best sentence
            (0.23, 0.43, 0.19),  # keep
            (0.29, 0.41, 0.16),  # drop — Ask high, sentence weak
            (0.24, 0.39, 0.24),  # keep
            (0.26, 0.36, 0.13),  # drop
            (0.19, 0.28, 0.17),  # keep
            (0.18, 0.20, 0.09),  # drop
            (0.25, 0.24, 0.25),  # keep — strong sentence, weak cue
        ]
    ):
        hits.append(
            {
                "id": i + 1,
                "similarity": ask,
                "sentence_similarity": sent,
                "period_relevance": period,
                "period_exact_hold": True,
                "approved": True,
                "legible": True,
                "valid": True,
            }
        )
    # Claim-bar cosine is uncapped.
    hits.append(
        {
            "id": 99,
            "similarity": 0.43,
            "approved": True,
            "legible": True,
            "valid": True,
        }
    )
    kept, dropped = rg._cap_period_only_matches(hits)
    assert 99 in {h["id"] for h in kept}
    assert len([h for h in kept if h["id"] != 99]) == rg.PERIOD_ONLY_MATCH_CAP
    assert {h["id"] for h in kept if h["id"] != 99} == {1, 2, 4, 6, 8}
    assert {h["id"] for h in dropped} == {3, 5, 7}


def test_cue_stripped_ask_parks_when_cue_carried_the_match():
    """Social-type cue line: Ask score collapses once the cue word is removed."""
    hit = {
        "id": 88,
        "similarity": 0.21,
        "sentence_similarity": 0.21,
        "ask_sans_cue": 0.08,  # < 0.21 * PERIOD_SANS_CUE_KEEP_SHARE
        "period_exact_hold": True,
        "widen_probe": "wit",
        "legible": True,
        "valid": True,
    }
    assert rg._period_ask_sans_cue_ok(hit) is False
    assert rg._hit_hold_worthy(hit, ask="intelligence") is False


def test_cue_stripped_ask_keeps_when_sentence_still_matches():
    """Faculty Motif: enough Ask signal remains without the cue word."""
    hit = {
        "id": 89,
        "similarity": 0.23,
        "sentence_similarity": 0.20,
        "ask_sans_cue": 0.12,  # >= 0.20 * PERIOD_SANS_CUE_KEEP_SHARE
        "period_exact_hold": True,
        "widen_probe": "wit",
        "legible": True,
        "valid": True,
    }
    assert rg._period_ask_sans_cue_ok(hit) is True
    assert rg._hit_hold_worthy(hit, ask="intelligence") is True


def test_cue_stripped_ask_unscored_does_not_invent_a_park():
    hit = {
        "id": 90,
        "similarity": 0.005,
        "period_exact_hold": True,
        "legible": True,
        "valid": True,
    }
    assert rg._period_ask_sans_cue_ok(hit) is True
    assert rg._hit_hold_worthy(hit, ask="convergence") is True


def test_motif_claim_rich_needs_ask_strong_exacts():
    """Ask-weak Motif exacts (Club sense ≠ Ask) must not skip period invent."""
    weak = [
        {
            "id": i,
            "exact_match": True,
            "similarity": 0.22 + i * 0.02,
            "text": f"They sent the king immediate intelligence of event {i}.",
        }
        for i in range(5)
    ]
    assert rg._motif_claim_rich(weak, "intelligence") is False
    strong = [
        {
            "id": i,
            "exact_match": True,
            "similarity": 0.45,
            "text": f"Accountability line {i} of this passage.",
        }
        for i in range(3)
    ]
    assert rg._motif_claim_rich(strong, "accountability") is True


def test_bare_cosine_sentence_gate_parks_embedding_spike():
    """Ask-high / sentence-low neighbor is not a Match (cue carried the score)."""
    hit = {
        "id": 91,
        "similarity": 0.49,
        "sentence_similarity": 0.28,
        "text": "Then raging with intolerable smart, He writhes his body.",
        "legible": True,
        "valid": True,
    }
    assert rg._is_bare_cosine_hit("intelligence", hit) is True
    assert rg._bare_cosine_sentence_ok(hit) is False
    assert rg._hit_hold_worthy(hit, ask="intelligence") is False


def test_bare_cosine_sentence_gate_keeps_supported_neighbor():
    hit = {
        "id": 92,
        "similarity": 0.56,
        "sentence_similarity": 0.45,  # ≥ 0.70 × Ask cosine
        "text": "And joined, this intellectual scene compose.",
        "legible": True,
        "valid": True,
    }
    assert rg._bare_cosine_sentence_ok(hit) is True
    assert rg._hit_hold_worthy(hit, ask="intelligence") is True


def test_cap_weak_motif_matches_limits_polysemic_swamp():
    hits = [
        {
            "id": i,
            "exact_match": True,
            "similarity": 0.20 + i * 0.01,
            "sentence_similarity": 0.15,
            "approved": True,
            "legible": True,
            "valid": True,
        }
        for i in range(10)
    ]
    hits.append(
        {
            "id": 99,
            "exact_match": True,
            "similarity": 0.52,
            "approved": True,
            "legible": True,
            "valid": True,
        }
    )
    kept, dropped = rg._cap_weak_motif_matches(hits)
    assert 99 in {h["id"] for h in kept}
    weak_kept = [h for h in kept if h["id"] != 99]
    assert len(weak_kept) == rg.WEAK_MOTIF_MATCH_CAP
    assert len(dropped) == 10 - rg.WEAK_MOTIF_MATCH_CAP


def test_period_fork_archive_drops_when_club_sense_mismatches(monkeypatch):
    """Polysemic fork: Club lines only match Ask via the cue word → drop fork."""
    line = "Then raging with intolerable smart, he writhes his body."

    def sentences_for(words, **_kw):
        return {words[0]: [line]}

    def score_texts(ask, texts):
        out = []
        for t in texts:
            # Full line rides the cue; residue is pain/body — not the Ask idea.
            out.append(0.40 if "smart" in t.lower() else 0.10)
        return out

    monkeypatch.setattr(rg, "_text_cosine", lambda *_a, **_k: 0.45)
    assert (
        rg._period_fork_archive_supports_ask(
            "intelligence",
            "smart",
            sentences_for=sentences_for,
            score_texts=score_texts,
        )
        is False
    )


def test_period_fork_archive_keeps_when_residue_matches_ask(monkeypatch):
    """Good period cue: Club sentence still near Ask after the cue is stripped."""
    line = "The solid power of understanding fails when warm imagination plays."

    def sentences_for(words, **_kw):
        return {words[0]: [line]}

    def score_texts(ask, texts):
        # Full and residue both near the Ask idea.
        return [0.42 if t else 0.0 for t in texts]

    monkeypatch.setattr(rg, "_text_cosine", lambda *_a, **_k: 0.50)
    assert (
        rg._period_fork_archive_supports_ask(
            "intelligence",
            "understanding",
            sentences_for=sentences_for,
            score_texts=score_texts,
        )
        is True
    )


def test_period_fork_archive_unjudged_does_not_invent_a_veto():
    assert (
        rg._period_fork_archive_supports_ask(
            "intelligence",
            "wit",
            sentences_for=lambda words, **_kw: {},
            score_texts=lambda ask, texts: [],
        )
        is True
    )


def test_period_forks_refill_when_archive_empties_pool(monkeypatch):
    """If archive sense drops the only verified forks, invent once more without them."""
    rg._similar_cue_cache.clear()
    invent_calls: list[dict] = []

    def invent(ask, state=None, *, prompt=None, avoid=None):
        invent_calls.append({"avoid": list(avoid or [])})
        if avoid:
            return ["understanding", "intellect"]
        return ["smart"]

    def archive_ok(ask, fork, **_kw):
        return fork.lower() != "smart"

    monkeypatch.setattr(rg, "_llm_period_forks", invent)
    monkeypatch.setattr(rg, "_verified_similar_period_forks", lambda ask, forks: list(forks))
    monkeypatch.setattr(rg, "_period_fork_archive_supports_ask", archive_ok)
    monkeypatch.setattr(rg, "_search_trace", lambda *_a, **_k: None)

    cues = rg._similar_period_forks_verified("intelligence")
    assert cues == ["understanding", "intellect"]
    assert len(invent_calls) == 2
    assert invent_calls[0]["avoid"] == []
    assert "smart" in invent_calls[1]["avoid"]


def test_period_forks_refill_tops_up_single_survivor(monkeypatch):
    """One archive-ok fork is too narrow — refill for a second Motif window."""
    rg._similar_cue_cache.clear()
    invent_calls = []

    def invent(ask, state=None, *, prompt=None, avoid=None):
        invent_calls.append(list(avoid or []))
        if avoid:
            return ["understanding", "intellect"]
        return ["wit", "smart"]

    def archive_ok(ask, fork, **_kw):
        return fork.lower() in {"wit", "understanding", "intellect"}

    monkeypatch.setattr(rg, "_llm_period_forks", invent)
    monkeypatch.setattr(rg, "_verified_similar_period_forks", lambda ask, forks: list(forks))
    monkeypatch.setattr(rg, "_period_fork_archive_supports_ask", archive_ok)
    monkeypatch.setattr(rg, "_search_trace", lambda *_a, **_k: None)

    cues = rg._similar_period_forks_verified("intelligence")
    assert cues[0] == "wit"
    assert "understanding" in cues or "intellect" in cues
    assert len(cues) >= rg.PERIOD_FORK_MIN_KEEP
    assert len(invent_calls) == 2
    assert "wit" in invent_calls[1]
    assert "smart" in invent_calls[1]


def test_period_forks_no_refill_when_pool_already_wide(monkeypatch):
    rg._similar_cue_cache.clear()
    invent_calls = []

    def invent(ask, state=None, *, prompt=None, avoid=None):
        invent_calls.append(list(avoid or []))
        return ["understanding", "wit", "intellect"]

    monkeypatch.setattr(rg, "_llm_period_forks", invent)
    monkeypatch.setattr(rg, "_verified_similar_period_forks", lambda ask, forks: list(forks))
    monkeypatch.setattr(rg, "_period_fork_archive_supports_ask", lambda *_a, **_k: True)
    monkeypatch.setattr(rg, "_search_trace", lambda *_a, **_k: None)

    cues = rg._similar_period_forks_verified("intelligence")
    assert cues == ["understanding", "wit", "intellect"]
    assert len(invent_calls) == 1
