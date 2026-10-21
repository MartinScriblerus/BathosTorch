from __future__ import annotations

import numpy as np

from training.compare_embedders import score_model


def _row(i, ask, rel, text):
    return {
        "id": i,
        "ask": ask,
        "ask_norm": ask.lower(),
        "relation": rel,
        "line_text": text,
    }


def test_score_model_ranks_gold_first_when_the_encoder_agrees():
    rows = [
        _row("s1", "alpha", "similar", "red"),
        _row("o1", "alpha", "opposite", "blue"),
        _row("s2", "beta", "similar", "green"),
    ]
    vecs = {"alpha": [1, 0, 0], "red": [1, 0, 0], "blue": [0, 1, 0],
            "beta": [0, 0, 1], "green": [0, 0, 1]}

    def enc(texts):
        return np.array([vecs[t] for t in texts], dtype=float)

    out = score_model(rows, enc)
    assert out["MRR"] == 1.0
    assert out["Recall@5"] == 1.0
    assert out["pole_gap"] == 1.0
    assert out["same_ask_pole_wins"] == "1/1"
