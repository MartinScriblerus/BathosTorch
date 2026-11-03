from __future__ import annotations

import torch

import ml


def _cos(a, b):
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0))


def _vector_cal(mean, t=0.10):
    return {"kind": "vector", "mean": mean, "offset": t}


def test_calibration_maps_cosine_affinely_and_adds_one_dimension():
    torch.manual_seed(0)
    raw = torch.randn(40, 16) + 5.0  # a big shared offset, like gte-small's cosines
    mean = raw.mean(0)
    t = 0.10
    out = ml.calibrate(raw, _vector_cal(mean, t))
    assert out.shape == (40, 17)
    centred = torch.nn.functional.normalize(raw - mean, dim=-1)
    for i, j in ((0, 1), (2, 7), (10, 30)):
        want = (1 - t) * _cos(centred[i], centred[j]) + t
        assert abs(_cos(out[i], out[j]) - want) < 1e-5


def test_vectors_stay_unit_length():
    raw = torch.randn(5, 8)
    out = ml.calibrate(raw, _vector_cal(raw.mean(0), 0.1))
    assert torch.allclose(out.norm(dim=-1), torch.ones(5), atol=1e-5)


def _set_cal(monkeypatch, cal):
    monkeypatch.setattr(ml, "_calibration", cal)
    monkeypatch.setattr(ml, "_calibration_loaded", True)


def test_score_map_is_a_straight_line_and_keeps_ranking(monkeypatch):
    _set_cal(monkeypatch, {"kind": "score", "scale": 4.0, "shift": -3.0})
    x = torch.tensor([0.70, 0.75, 0.80, 0.90])
    y = ml.score_map(x)
    assert torch.allclose(y, x * 4.0 - 3.0)
    assert torch.equal(x.argsort(), y.argsort())
    assert abs(ml.score_map(0.8) - 0.2) < 1e-9


def test_no_calibration_leaves_cosine_alone(monkeypatch):
    _set_cal(monkeypatch, None)
    a = torch.tensor([[1.0, 0.0]])
    b = torch.tensor([[1.0, 1.0]])
    want = torch.nn.functional.cosine_similarity(a, b, dim=1)
    assert torch.allclose(ml.cosine_similarity(a, b), want)
    assert torch.allclose(ml.cosine_matrix(a, b), want.unsqueeze(1))


def test_cosine_matrix_applies_score_map(monkeypatch):
    _set_cal(monkeypatch, {"kind": "score", "scale": 2.0, "shift": -1.0})
    a = torch.tensor([[1.0, 0.0]])
    b = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    out = ml.cosine_matrix(a, b)
    assert torch.allclose(out, torch.tensor([[1.0, -1.0]]))


def test_fit_score_map_matches_mean_and_spread():
    from reembed import fit_score_map

    torch.manual_seed(1)
    mini = torch.randn(5000) * 0.09 + 0.16
    gte = torch.randn(5000) * 0.024 + 0.772
    scale, shift = fit_score_map(mini, gte)
    mapped = gte * scale + shift
    assert abs(float(mapped.mean()) - float(mini.mean())) < 1e-4
    assert abs(float(mapped.std()) - float(mini.std())) < 1e-4
