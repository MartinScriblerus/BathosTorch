"""Sense IR metrics — graded nDCG gate; does not touch Sound eval."""

from __future__ import annotations

import math

from training.sense_ir_metrics import (
    graded_ndcg_at_k,
    motif_fit_grades_ready,
    ndcg_block_note,
    parse_motif_fit_rank,
    sense_query_metrics,
)


def test_parse_and_gate_motif_fit_ranks():
    from training.sense_ir_metrics import grades_from_ranks, rank_to_relevance_gain

    assert parse_motif_fit_rank(3) == 3
    assert parse_motif_fit_rank("12") == 12  # 1…N, not hardcoded 1–5
    assert parse_motif_fit_rank(0) is None
    assert parse_motif_fit_rank(None) is None
    assert not motif_fit_grades_ready([{"rank": None}, {"rank": ""}])
    assert motif_fit_grades_ready([{"rank": 2}])
    # IR: rank 1 = best → highest DCG gain
    assert rank_to_relevance_gain(1, max_rank_in_query=3) > rank_to_relevance_gain(
        3, max_rank_in_query=3
    )
    gains = grades_from_ranks({"a": 1, "b": 2})
    assert gains["a"] > gains["b"]
    blocked = ndcg_block_note(ready=False)
    assert blocked["ndcg_status"] == "blocked_no_motif_fit_ranks"
    assert "nDCG" in blocked["note"]


def test_sense_query_metrics_omits_ndcg_until_ready():
    flags = [0, 1, 0, 1]
    m = sense_query_metrics(flags=flags, n_gold=2, ndcg_ready=False)
    assert m["MRR"] == 0.5
    assert "nDCG@5" not in m
    assert m["Hit@5"] == 1.0
    assert math.isclose(m["Precision@5"], 2 / 5)


def test_graded_ndcg_prefers_best_rank_early():
    from training.sense_ir_metrics import grades_from_ranks

    # Rank 1 = best → higher gain than rank 2
    grades = grades_from_ranks({"a": 1, "b": 2})
    perfect = graded_ndcg_at_k(["a", "b", "x"], grades, 5)
    swapped = graded_ndcg_at_k(["b", "a", "x"], grades, 5)
    assert perfect > swapped
    assert math.isclose(perfect, 1.0)


def test_pipeline_score_group_blocks_ndcg_without_grades():
    from training import eval_pipeline as ep

    group = {
        "ask": "innocence",
        "relation": "similar",
        "gold": ["makes his innocence plainly to appear upon his trial here"],
        "gold_ids": ["g1"],
        "gold_motif_fit": [None],
        "units": ["sentence"],
        "sources": ["gulliver"],
        "other_pole": [],
    }
    hits = [{"full_text": group["gold"][0]}]
    row = ep.score_group(group, hits, ndcg_ready=False)
    assert "nDCG@5" not in row["metrics"]
    assert row["metrics"]["MRR"] == 1.0
    assert row["metrics"]["Hit@5"] == 1.0


def test_pipeline_score_group_includes_ndcg_when_graded():
    from training import eval_pipeline as ep

    group = {
        "ask": "innocence",
        "relation": "similar",
        "gold": ["makes his innocence plainly to appear upon his trial here"],
        "gold_ids": ["g1"],
        "gold_motif_fit": [1],  # 1 = best
        "units": ["sentence"],
        "sources": ["gulliver"],
        "other_pole": [],
    }
    hits = [{"full_text": group["gold"][0]}]
    row = ep.score_group(group, hits, ndcg_ready=True)
    assert row["metrics"]["nDCG@5"] == 1.0
    assert row["metrics"]["nDCG@10"] == 1.0


def test_sense_ir_figures_write_without_touching_sound(tmp_path, monkeypatch):
    from training import sense_ir_figures as fig

    monkeypatch.setattr(fig, "OUT_ROOT", tmp_path / "sense_ir")
    gate = ndcg_block_note(ready=False)
    path = fig.write_sense_ir_run(
        "unit_test",
        title="Sense IR unit",
        embedder_note="gte-small (Sense SLM)",
        meta={"run": "unit_test", "pad": "pad.jsonl"},
        blocks={
            "similar": {
                "metrics": {
                    "Hit@5": 0.8,
                    "Hit@10": 0.9,
                    "MRR": 0.7,
                    "MAP": 0.6,
                    "Recall@5": 0.5,
                    "Recall@10": 0.55,
                    "Precision@10": 0.2,
                },
                "ci95": {},
            }
        },
        ndcg_gate=gate,
        recall_curves={"similar": {"1": 0.2, "5": 0.5, "10": 0.55}},
    )
    html = (path / "figures.html").read_text(encoding="utf-8")
    assert "Sense IR" in html
    assert "blocked" in html.lower() or "omitted" in html.lower()
    assert "Sound" in html  # caption says Sound is separate
    assert "nDCG@5" not in html or "omitted" in html.lower()
