"""Design eval: late vs early fusion foil, tape ablation, Pass A/B, EoC control."""

from __future__ import annotations

import pytest

from training.eval_design import (
    EOC_VARIATION_CASES,
    eoc_variation_layer_report,
    fusion_contrast_report,
    pass_ab_sensitivity_report,
    tape_leave_one_out_report,
    tape_poetic_with_dropout,
)
from training.test_scansion import _feet, _line


def test_tape_leave_one_out_shared_trochee_credits_inversion():
    a = _line(
        "a1",
        "demo",
        "True ease in writing comes from art, not chance",
        _feet("trochee", "iamb", "iamb", "iamb", "iamb"),
    )
    b = _line(
        "a2",
        "demo",
        "As those move easiest who have learned to dance",
        _feet("trochee", "iamb", "iamb", "iamb", "iamb"),
    )
    report = tape_leave_one_out_report(a, b)
    assert report["full_poetic"] > 0
    # Dropping inversion should hurt more than dropping inline on this pair.
    assert report["delta_if_drop"]["inversion"] >= report["delta_if_drop"]["inline"]


def test_tape_dropout_unknown_track_raises():
    a = _line("a1", "demo", "hello there friend again today", _feet("iamb", "iamb"))
    b = _line("a2", "demo", "hello there friend again tonight", _feet("iamb", "iamb"))
    with pytest.raises(ValueError):
        tape_poetic_with_dropout(a, b, drop="not_a_track")


def test_pass_ab_sensitivity_reports_ranks_for_betas():
    seed = "Bright pride brings broken brass"
    survivors = [
        {"id": "soft", "text": "Soft moon along the lake tonight", "similarity": 0.70},
        {"id": "bright", "text": "Pride brightens broken proof again", "similarity": 0.55},
    ]
    report = pass_ab_sensitivity_report(seed, survivors, gold_id="bright")
    assert "0.0" in report["by_beta"]
    assert "0.25" in report["by_beta"]
    assert report["by_beta"]["0.0"]["gold_rank"] is not None
    assert report["live_beta"] == 0.25


def test_eoc_micro_set_ajax_peer_beats_smooth_control():
    assert len(EOC_VARIATION_CASES) >= 4
    report = eoc_variation_layer_report()
    assert report["peer_beats_smooth"] is True
    assert report["ajax_peer_inversion"] > report["ajax_smooth_inversion"]


def test_fusion_contrast_runs_when_embeddings_available():
    ml = pytest.importorskip("ml")
    try:
        ml.embed(["ping"])
    except Exception:
        pytest.skip("embeddings unavailable")

    seed = {
        "id": "s1",
        "text": "True ease in writing comes from art, not chance",
        "poem_id": "demo",
    }
    cands = [
        {
            "id": "gold",
            "text": "As those move easiest who have learned to dance",
            "poem_id": "demo",
        },
        {
            "id": "other",
            "text": "Soft moon along the quiet lake tonight",
            "poem_id": "demo",
        },
    ]
    report = fusion_contrast_report(seed, cands, gold_ids={"gold"})
    assert "early_fusion_MRR" in report
    assert "late_fusion_MRR" in report
    assert report["n_gold"] == 1
