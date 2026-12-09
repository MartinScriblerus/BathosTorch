import math

import pytest

from training import eval_pipeline as ep


def H(t):
    return {"full_text": t}


def test_perfect_ranking_scores_one():
    gold = ["alpha beta gamma delta", "epsilon zeta eta theta"]
    flags, ranks = ep.relevance_flags(gold, [H(gold[0]), H(gold[1])])
    m = ep.query_metrics(flags, 2)
    assert ranks == [1, 2]
    assert m["MRR"] == 1.0 and m["MAP"] == 1.0 and m["Recall@10"] == 1.0


def test_known_map_recall_precision():
    # Marked passages sit at ranks 2 and 4 of five hits; one more marked passage is never found.
    flags = [0, 1, 0, 1, 0]
    m = ep.query_metrics(flags, 3)
    assert m["MRR"] == 0.5
    assert math.isclose(m["MAP"], (1 / 2 + 2 / 4) / 3)
    assert math.isclose(m["Recall@5"], 2 / 3)
    assert math.isclose(m["Precision@5"], 2 / 5)


def test_duplicate_hits_are_not_counted_twice():
    g = "the quick brown fox jumps"
    flags, _ = ep.relevance_flags([g], [H(g), H(g)])
    assert flags == [1, 0]


def test_matching_by_containment_and_overlap():
    g = "the quick brown fox jumps over the lazy dog"
    assert ep.passage_matches(g, "He said: " + g + " and left.")
    assert ep.passage_matches(g, "the quick brown fox jumps over the lazy cat", overlap=0.8)
    assert not ep.passage_matches(g, "an unrelated sentence about poets and dunces")


def test_punctuation_differences_do_not_hide_contiguous_passages():
    gold = "First the speaker weighs the question; then she chooses, and finally rests."
    assert ep.passage_matches(gold, "Then she chooses; and finally rests.")
    assert not ep.passage_matches(
        gold, "She chooses, stars dance over distant seas; tomorrow poets gather near a bridge."
    )


@pytest.mark.parametrize("relation", ["similar", "opposite"])
@pytest.mark.parametrize(
    ("gold", "returned"),
    [
        ("Before the storm the sailors paused; their lanterns shone across the harbour.",
         "Their lanterns shone, across the harbour!"),
        ("The river carries fallen leaves; beneath the bridge the water flows.",
         "Beneath the bridge, the water flows."),
        ("The bells are ringing over the town.",
         "At dusk: the bells are ringing, over the town; then silence follows."),
    ],
)
def test_normalized_passages_credit_their_actual_rank_for_both_relations(
    relation, gold, returned
):
    group = {"ask": "example", "relation": relation, "gold": [gold]}
    results = [
        H("Many distant travellers crossed an empty field while a cold wind blew."),
        {"display_unit": {"text": returned}},
    ]
    row = ep.score_group(group, results)
    assert row["gold_ranks"] == [2]
    assert row["metrics"]["MRR"] == 0.5


@pytest.mark.parametrize(
    ("relation", "expected_rank"),
    [("similar", 1), ("opposite", 2)],
)
def test_full_evaluation_uses_displayed_ranking(monkeypatch, relation, expected_rank):
    import research_graph

    gold = "The shepherd watches over all the flock."
    # Similar sorts by Ask cosine (similar_rank_score). Contrary keeps citation order.
    hits = [
        {"full_text": "The distant mountains rise beyond the river.",
         "similarity": 0.35, "concept_similarity": 0.35},
        {"full_text": gold, "similarity": 0.72, "concept_similarity": 0.70},
    ]
    monkeypatch.setattr(research_graph, "step_research", lambda *args: {"citations": hits})
    group = {"ask": "example", "relation": relation, "gold": [gold]}

    results, snapshot = ep.run_full(group, limit=80)
    assert snapshot["citations"] is hits
    row = ep.score_group(group, results)
    assert row["gold_ranks"] == [expected_rank]
    assert row["metrics"]["MRR"] == 1 / expected_rank


def test_pole_leak_and_best_overlap_are_recorded():
    group = {
        "ask": "x",
        "relation": "similar",
        "gold": ["one two three four five"],
        "units": ["line"],
        "sources": ["s"],
        "other_pole": ["six seven eight nine ten"],
    }
    row = ep.score_group(group, [H("six seven eight nine ten")])
    assert row["other_pole_returned"] == 1
    assert row["gold_ranks"] == [None]
    assert row["gold_best_overlap"] == [0.0]


def test_summary_reports_each_relation(tmp_path):
    rows = [
        {"id": "1", "ask": "a", "ask_norm": "a", "relation": "similar",
         "line_text": "one two three four five", "unit": "line", "source": "s"},
        {"id": "2", "ask": "a", "ask_norm": "a", "relation": "opposite",
         "line_text": "six seven eight nine ten", "unit": "line", "source": "s"},
    ]
    groups = ep.build_groups(rows)
    results = [ep.score_group(g, [H(g["gold"][0])]) for g in groups]
    s = ep.summarize(results, {"mode": "retrieval"})
    assert s["similar"]["metrics"]["MRR"] == 1.0
    assert s["opposite"]["metrics"]["MAP"] == 1.0
    html = ep.render_report(s, results)
    assert "<svg" in html and "Contrary" in html
