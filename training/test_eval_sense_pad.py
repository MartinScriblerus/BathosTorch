"""Hermetic Sense@k pad eval — load, Ask holdout, metrics (no Sense SLM (gte-small) required)."""

from __future__ import annotations

import json
from pathlib import Path

from training.eval_sense_pad import (
    axis_separation_diagnostic,
    hard_negative_diagnostic,
    holdout_asks,
    load_sense_pad,
    normalize_ask,
    pad_inventory,
    pair_class_separation,
    qrels_for_asks,
    run_hermetic_sense_k,
    score_qrels,
)


def _row(i: int, ask: str, rel: str, text: str) -> dict:
    return {
        "record_type": "sense_gold",
        "id": f"sg_{i}",
        "ask": ask,
        "relation": rel,
        "line_text": text,
        "unit": "line",
        "figurative": False,
        "fanout_notes": "",
        "split": "train",
        "created_at": "2026-01-01T00:00:00Z",
    }


def test_normalize_ask_casefolds():
    assert normalize_ask("  Scale of Beings ") == "scale of beings"
    assert normalize_ask("Humility") == normalize_ask("humility")


def test_load_skips_orthogonal(tmp_path: Path):
    p = tmp_path / "pad.jsonl"
    rows = [
        _row(1, "Wit", "similar", "True wit is nature to advantage dressed"),
        _row(2, "Wit", "orthogonal", "The cat sat on the mat"),
        _row(3, "Dulness", "opposite", "And universal darkness buries all"),
        _row(4, "Dulness", "contrary", "Light and order reign"),  # alias
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    loaded = load_sense_pad(p)
    assert len(loaded) == 3
    assert {r["relation"] for r in loaded} == {"similar", "opposite"}
    assert all(r["ask_norm"] for r in loaded)
    # Legacy rows without ask-meta default cleanly.
    assert all(r["polysemous"] is False for r in loaded)
    assert all(r["anachronism"] is False for r in loaded)
    assert all(r["gloss"] == "" for r in loaded)
    assert all(r["mild_orthogonal"] is False for r in loaded)


def test_load_ask_meta_defaults_and_legacy_polysemy(tmp_path: Path):
    from training.eval_sense_pad import ask_annotation_meta, score_annotation_slices

    p = tmp_path / "pad.jsonl"
    rows = [
        {
            **_row(1, "Impractical", "similar", "impracticable schemes of empire"),
            "polysemy": True,  # legacy key
            "anachronism": True,
            "gloss": "18c: impracticable",
            "satiric": False,
        },
        {
            **_row(2, "Wit", "similar", "True wit is nature to advantage dressed"),
            "satiric": True,
            "mild_orthogonal": True,
        },
        {
            **_row(3, "Wit", "similar", "A flash of satire without Motif naming"),
            "satiric": True,
        },
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    loaded = load_sense_pad(p)
    by_ask = {r["ask_norm"]: r for r in loaded}
    assert by_ask["impractical"]["polysemous"] is True
    assert by_ask["impractical"]["anachronism"] is True
    assert by_ask["impractical"]["gloss"] == "18c: impracticable"
    assert by_ask["wit"]["polysemous"] is False
    assert by_ask["wit"]["anachronism"] is False
    assert by_ask["wit"]["gloss"] == ""

    meta = ask_annotation_meta(loaded)
    assert meta["impractical"]["polysemous"] and meta["impractical"]["anachronism"]
    assert meta["wit"]["gloss"] == ""

    def rank_fn(ask_text, pool):
        order = [str(c["id"]) for c in pool]
        return [(i, 1.0 - 0.05 * n) for n, i in enumerate(order)]

    slices = score_annotation_slices(
        loaded,
        ["impractical", "wit"],
        {"impractical": "Impractical", "wit": "Wit"},
        loaded,
        rank_fn,
        relation="similar",
        ks=(1, 5),
        ndcg_ready=False,
    )
    assert slices["polysemous"]["n_scored"] >= 1
    assert slices["anachronism"]["n_scored"] >= 1
    assert slices["monosemous"]["n_scored"] >= 1  # Wit
    assert slices["satiric"]["n_scored"] >= 1
    assert slices["mild_orthogonal"]["n_scored"] >= 1
    # Gloss must not be required for ranking — Ask display text only.
    assert "gloss" not in (rank_fn.__code__.co_varnames)


def test_holdout_asks_keeps_train_and_test():
    asks = [f"ask{i}" for i in range(10)]
    train, test, note = holdout_asks(asks, test_ratio=0.2, seed=42)
    assert len(test) >= 1
    assert len(train) >= 1
    assert set(train).isdisjoint(set(test))
    assert set(train) | set(test) == set(asks)
    assert "ask_holdout" in note


def test_score_qrels_similar_ranking():
    rows = [
        {"id": "g1", "ask": "Pride", "ask_norm": "pride", "relation": "similar", "line_text": "gold A"},
        {"id": "g2", "ask": "Pride", "ask_norm": "pride", "relation": "similar", "line_text": "gold B"},
        {"id": "d1", "ask": "Cats", "ask_norm": "cats", "relation": "similar", "line_text": "distractor"},
    ]
    qrels = qrels_for_asks(rows, ["pride"], relation="similar")
    assert qrels["pride"] == {"g1", "g2"}

    def rank_fn(ask_text, pool):
        # Put gold first for Pride
        order = ["g1", "d1", "g2"]
        return [(i, 1.0 - 0.1 * n) for n, i in enumerate(order)]

    block = score_qrels(qrels, {"pride": "Pride"}, rows, rank_fn, ks=(1, 3))
    assert block["n_scored"] == 1
    assert block["metrics"]["MRR"] == 1.0
    assert block["metrics"]["Recall@1"] == 0.5  # one of two golds in top1
    assert block["metrics"]["Recall@3"] == 1.0


def test_hard_negative_mid_cosine_beat():
    qrels = {"pride": {"g1"}}
    ranked = {
        "pride": [
            ("mid", 0.40),
            ("g1", 0.35),
            ("low", 0.10),
        ]
    }
    diag = hard_negative_diagnostic(qrels, {"pride": "Pride"}, [], ranked)
    assert diag["n_first_gold_beaten_by_mid_cosine"] == 1
    assert diag["rate_beaten_by_mid"] == 1.0


def test_axis_separation_similar_beats_contrary():
    similar_q = {"pride": {"sim1"}}
    contrary_q = {"pride": {"opp1"}}
    ranked = {
        "pride": [
            ("sim1", 0.55),
            ("other", 0.40),
            ("opp1", 0.12),
        ]
    }
    diag = axis_separation_diagnostic(similar_q, contrary_q, ranked)
    assert diag["n_asks_with_both_axes"] == 1
    assert diag["rate_similar_beats_contrary"] == 1.0
    assert diag["mean_gap_similar_minus_contrary"] == 0.43


def test_axis_separation_fails_when_contrary_closer():
    similar_q = {"pride": {"sim1"}}
    contrary_q = {"pride": {"opp1"}}
    ranked = {
        "pride": [
            ("opp1", 0.50),
            ("sim1", 0.20),
        ]
    }
    diag = axis_separation_diagnostic(similar_q, contrary_q, ranked)
    assert diag["rate_similar_beats_contrary"] == 0.0


def test_pair_class_separation():
    diag = pair_class_separation([0.6, 0.5, 0.55], [0.2, 0.1, 0.15])
    assert diag["mean_gap"] > 0
    assert diag["rate_similar_pair_beats_contrary_pair"] == 1.0


def test_run_skip_embed_inventory():
    rows = [
        {
            "id": "a",
            "ask": "Pride",
            "ask_norm": "pride",
            "relation": "similar",
            "line_text": "line one",
            "unit": "line",
        },
        {
            "id": "b",
            "ask": "Shame",
            "ask_norm": "shame",
            "relation": "opposite",
            "line_text": "line two",
            "unit": "sentence",
        },
        {
            "id": "c",
            "ask": "Wit",
            "ask_norm": "wit",
            "relation": "similar",
            "line_text": "line three",
            "unit": "line",
        },
    ]
    report = run_hermetic_sense_k(rows, skip_embed=True, seed=0)
    assert report["ok"] is True
    assert report["inventory"]["n_rows"] == 3
    assert report["inventory"]["n_asks"] == 3
    assert report["split"]["n_test_asks"] >= 1
    assert report["skipped"] == "embed"


def test_repo_pad_loads_if_present():
    root = Path(__file__).resolve().parents[1]
    pad = root / "sense_pad.jsonl"
    if not pad.is_file():
        return
    rows = load_sense_pad(pad)
    inv = pad_inventory(rows)
    assert inv["n_rows"] >= 1
    assert inv["n_asks"] >= 1
    assert "similar" in inv["by_relation"] or "opposite" in inv["by_relation"]
    report = run_hermetic_sense_k(rows, skip_embed=True)
    assert report["split"]["n_test_asks"] >= 1


def test_ask_bootstrap_resamples_asks_and_widens_when_asks_disagree():
    from training.eval_sense_pad import ask_bootstrap_gap, ask_bootstrap_mean

    steady = {f"a{i}": 0.5 for i in range(10)}
    mixed = {f"a{i}": (1.0 if i % 2 else 0.0) for i in range(10)}
    flat = ask_bootstrap_mean(steady)
    wide = ask_bootstrap_mean(mixed)
    assert flat == [0.5, 0.5]
    assert wide[1] - wide[0] > 0.3
    assert ask_bootstrap_mean({"only": 1.0}) is None
    sim = {f"a{i}": [0.6, 0.62] for i in range(8)}
    opp = {f"a{i}": [0.2, 0.22] for i in range(8)}
    low, high = ask_bootstrap_gap(sim, opp)
    assert low > 0.3 and high < 0.5


def test_lexical_overlap_separates_mismatch_cases_from_word_matches():
    from training.eval_sense_pad import lexical_overlap

    assert lexical_overlap("Coins", "A pocket full of coin")
    assert lexical_overlap("Chromatic", "If white and black blend, is there no chromatic scale")
    assert not lexical_overlap("Coins", "Blest paper-credit! last and best supply!")
    assert not lexical_overlap("Clockwork", "A mechanical help to the Pathetic")
