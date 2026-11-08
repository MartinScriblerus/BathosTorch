import research_graph as rg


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
    assert rg._rank_hits_by_sense([direct, added[0]])[0]["id"] == 2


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
    monkeypatch.setattr(
        rg, "_chat",
        lambda *args, **kwargs: (
            '{"verdicts":[{"term":"answerable","same_meaning":true},'
            '{"term":"dishonest","same_meaning":false}]}'
        ),
    )
    assert rg._verified_similar_period_forks(
        "accountability", ["answerable", "dishonest", "unmentioned"]
    ) == ["answerable"]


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
