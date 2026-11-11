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
        lambda ask, state=None, *, prompt=None: ["answerable", "unrelated"],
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

    def search(db, **kwargs):
        assert kwargs["inject_lexical"] is True
        searches.append(kwargs["query"])
        return rows

    def anchor(batch, ask, *, probe_query):
        for item in batch:
            item["probe_similarity"] = item["similarity"]
            item["probe_query"] = probe_query
            item["similarity"] = 0.08

    monkeypatch.setattr(rg.scriblerus_search, "search_literature", search)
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
    ("ask_score", "sentence_score", "kept"),
    [(0.19, 0.19, False), (0.20, 0.299, False),
     (0.299, 0.299, False), (0.30, 0.19, True),
     (0.19, 0.30, True)],
)
def test_period_fork_floor_is_inclusive_at_either_boundary(
    ask_score, sentence_score, kept
):
    hit = {
        "id": 81, "table": "poem_nodes",
        "text": "The reader considers this substantial passage.",
        "similarity": ask_score, "sentence_similarity": sentence_score,
        "period_relevance": 0.69, "period_exact_hold": True,
        "legible": True, "valid": True,
    }
    state = {"relation": "similar", "research_interest": "a literary theme"}
    assert bool(rg._approve_hits(state, [hit])) is kept
    assert rg._hit_hold_worthy(hit) is kept


def test_period_search_scores_weak_sentences_before_admission(monkeypatch):
    rows = [
        {"table": "poem_nodes", "id": 1, "text": "Folly clouds the mind of everyone.", "similarity": 0.69},
        {"table": "poem_nodes", "id": 2, "text": "Folly tempts the mind to wander.", "similarity": 0.69},
    ]
    monkeypatch.setattr(rg, "_llm_period_forks", lambda *args, **kwargs: ["folly"])
    monkeypatch.setattr(rg, "_verified_similar_period_forks", lambda ask, forks: forks)
    monkeypatch.setattr(rg, "_widen_query_ok", lambda *args, **kwargs: True)
    monkeypatch.setattr(rg, "_emit_custom_progress", lambda *args, **kwargs: None)
    monkeypatch.setattr(rg, "_sense_item", lambda hit, **kwargs: dict(hit))
    monkeypatch.setattr(rg, "_keep_sense", lambda *args, **kwargs: True)
    monkeypatch.setattr(rg.scriblerus_search, "search_literature", lambda *args, **kwargs: rows)
    calls = []

    def score(query, texts):
        calls.append((query, len(texts)))
        return [0.69, 0.69] if query == "folly" else [0.19, 0.30]

    def anchor(batch, ask, *, probe_query):
        for item in batch:
            item.update(similarity=0.25, probe_query=probe_query, probe_similarity=0.69)

    monkeypatch.setattr(rg, "_cosines_against", score)
    monkeypatch.setattr(rg, "_anchor_hits_to_ask", anchor)
    hits = rg._similar_period_hits(
        object(), "madness and dulness", {"relation": "similar"}, [], 10
    )
    assert [h["id"] for h in hits] == [2]
    assert hits[0]["sentence_similarity"] == 0.30
    assert calls == [("folly", 2), ("madness and dulness", 2)]


def test_period_floor_applies_in_approval_pruning_and_ranking():
    weak = {
        "id": 1, "table": "poem_nodes", "text": "A complete passage about folly.",
        "similarity": 0.19, "sentence_similarity": 0.19,
        "period_relevance": 0.69, "period_exact_hold": True,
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
    rg._approve_hits(state, [weak, strong])
    assert [h["id"] for h in state["approved_hits"]] == [2]
    state["approved_hits"].append(dict(weak, approved=True))
    assert rg._prune_below_floor_holds(state) == 1
    assert [h["id"] for h in state["approved_hits"]] == [2]
    assert [h["id"] for h in state["_unfollowed"]] == [1]
    assert [h["id"] for h in rg._rank_hits_by_sense([weak, strong])] == [2, 1]


def test_missing_period_sentence_score_is_reported_and_cannot_hold(monkeypatch, caplog):
    hit = {
        "id": 103, "table": "poem_nodes",
        "text": "A complete passage about an old word.",
        "similarity": 0.19, "period_relevance": 0.69,
        "period_exact_hold": True, "legible": True, "valid": True,
    }
    monkeypatch.setattr(rg, "_cosines_against", lambda _ask, texts: [None] * len(texts))
    state = {"relation": "similar", "research_interest": "a literary theme"}
    assert rg._approve_hits(state, [hit]) == []
    assert "Missing sentence score for period-fork hit 103" in caplog.text
    assert rg._approve_hits(state, [dict(hit, exact_match=True)])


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

    def search(db, **kwargs):
        searches.append((kwargs["query"], kwargs["inject_lexical"]))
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
    monkeypatch.setattr(rg.scriblerus_search, "search_literature", search)

    hits = rg._similar_period_hits(
        object(), ask, {"relation": "similar", "research_interest": ask}, [], 10
    )
    assert searches == [(period, True)]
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
        lambda ask, state=None, *, prompt=None: ["answerable"],
    )
    monkeypatch.setattr(rg, "_widen_query_ok", lambda *args, **kwargs: True)
    monkeypatch.setattr(rg, "_verified_similar_period_forks", lambda ask, forks: forks)
    monkeypatch.setattr(rg, "_cosines_against", lambda ask, texts: [0.55])
    monkeypatch.setattr(rg, "_emit_custom_progress", lambda *args, **kwargs: None)
    monkeypatch.setattr(rg, "_sense_item", lambda hit, **kwargs: dict(hit))
    monkeypatch.setattr(rg, "_keep_sense", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        rg.scriblerus_search, "search_literature",
        lambda *args, **kwargs: [dict(existing, similarity=0.7)],
    )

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


def test_initial_similar_search_adds_period_hits_even_with_direct_match(monkeypatch):
    direct = {
        "table": "poem_nodes", "id": 1, "source": "poem",
        "text": "Accountability is the subject of this passage.",
        "similarity": 0.65,
    }
    period = {
        "table": "poem_nodes", "id": 2, "source": "poem",
        "text": "He stands answerable for all his deeds.",
        "similarity": 0.71,
    }
    searches = []

    def search(db, **kwargs):
        searches.append(kwargs["query"])
        return [direct] if kwargs["query"] == "accountability" else [period]

    def anchor(batch, ask, *, probe_query):
        for item in batch:
            item["probe_similarity"] = item["similarity"]
            item["probe_query"] = probe_query
            item["similarity"] = 0.08

    monkeypatch.setattr(rg.scriblerus_search, "search_literature", search)
    monkeypatch.setattr(rg.scriblerus_search, "query_is_lexical_anchor", lambda query: False)
    monkeypatch.setattr(rg, "_sense_item", lambda hit, **kwargs: dict(hit))
    monkeypatch.setattr(rg, "_keep_sense", lambda *args, **kwargs: True)
    monkeypatch.setattr(rg, "_emit_custom_progress", lambda *args, **kwargs: None)
    monkeypatch.setattr(rg, "_motif_synonym_queries", lambda ask: [])
    monkeypatch.setattr(rg, "_period_vocab_queries", lambda *args, **kwargs: [])
    monkeypatch.setattr(rg, "_lexical_synonym_queries", lambda ask: [])
    monkeypatch.setattr(rg, "_queries_from_vector_hits", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        rg, "_llm_period_forks",
        lambda ask, state=None, *, prompt=None: ["answerable"],
    )
    monkeypatch.setattr(rg, "_widen_query_ok", lambda *args, **kwargs: True)
    monkeypatch.setattr(rg, "_verified_similar_period_forks", lambda ask, forks: forks)
    monkeypatch.setattr(rg, "_cosines_against", lambda ask, texts: [0.55])
    monkeypatch.setattr(rg, "_anchor_hits_to_ask", anchor)
    state = {
        "relation": "similar", "research_interest": "accountability",
        "sense_query": "accountability", "loop_count": 0,
    }

    hits = rg._run_sense(object(), "accountability", state, 10)

    assert searches == ["accountability", "answerable"]
    assert {hit["id"] for hit in hits} == {1, 2}
    for hit in hits:
        hit["legible"] = True
        hit["valid"] = True
    rg._approve_hits(state, hits)
    rg._prune_below_floor_holds(state)
    assert {hit["id"] for hit in state["approved_hits"]} == {1, 2}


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


def test_period_semantic_hit_need_not_name_synonym(monkeypatch):
    monkeypatch.setattr(
        rg, "_llm_period_forks", lambda ask, state=None, *, prompt=None: ["responsibility"]
    )
    monkeypatch.setattr(rg, "_verified_similar_period_forks", lambda ask, forks: forks)
    monkeypatch.setattr(rg, "_widen_query_ok", lambda *args, **kwargs: True)
    monkeypatch.setattr(rg, "_emit_custom_progress", lambda *args, **kwargs: None)
    monkeypatch.setattr(rg, "_sense_item", lambda hit, **kwargs: dict(hit))
    monkeypatch.setattr(rg, "_keep_sense", lambda *args, **kwargs: True)
    monkeypatch.setattr(rg, "_cosines_against", lambda ask, texts: [0.51, 0.12])
    monkeypatch.setattr(
        rg.scriblerus_search, "search_literature",
        lambda *args, **kwargs: [
            {"table": "poem_nodes", "id": 1, "source": "poem",
             "text": "Care for those entrusted to your keeping.", "similarity": 0.51},
            {"table": "poem_nodes", "id": 2, "source": "poem",
             "text": "The wind blows past the distant hills.", "similarity": 0.12},
        ],
    )

    def anchor(batch, ask, *, probe_query):
        for item in batch:
            item["probe_similarity"] = item["similarity"]
            item["probe_query"] = probe_query
            item["similarity"] = 0.1

    monkeypatch.setattr(rg, "_anchor_hits_to_ask", anchor)
    hits = rg._similar_period_hits(
        object(), "accountability", {"relation": "similar"}, [], 10
    )
    assert [hit["id"] for hit in hits] == [1]
    assert hits[0]["similarity"] == 0.1
    assert hits[0]["period_relevance"] == 0.51
    assert hits[0]["concept_hold"] is True
    assert hits[0]["probe_exact"] is False
    hits[0]["legible"] = True
    hits[0]["valid"] = True
    state = {"relation": "similar", "research_interest": "accountability"}
    rg._approve_hits(state, hits)
    rg._prune_below_floor_holds(state)
    assert [hit["id"] for hit in state["approved_hits"]] == [1]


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
    rg.reset_search_caches()
    assert not (rg._period_fork_cache or rg._concept_retrieval_cache
                or rg._probe_sentence_cache or rg._last_contrary_tried)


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
    assert not rg._lone_word_drift("grand tour", {**hit, "period_relevance": 0.4})


def test_derived_forms_match_whole_tokens_only():
    import scriblerus_search as ss

    assert ss.lexical_match_score("travel", "wonderful is the knowledge of a Traveller.") == 1.0
    assert ss.lexical_match_score("travel", "He travelled far.") == 1.0
    assert ss.lexical_match_score("carry", "A carrier came.") == 1.0
    assert ss.lexical_match_score("man", "the manner of it") == 0.0
    forms = ss._english_inflection_variants("travel")
    assert {"traveller", "travelling", "traveled"} <= set(forms)
