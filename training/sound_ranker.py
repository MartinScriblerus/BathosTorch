"""
Linear Sound ranker on CMU/prosody features.

Sense stays MiniLM. This fit only uses ScansionDesk sound pairs vs
same-poem non-partners. Not an LLM, not a MiniLM fine-tune.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Optional, Sequence

import numpy as np

# Channels read from phonetic_similarity(..., return_parts=True).
# unique_rhythm = shared unusual substitutions; demotions/contour/caesura/
# enjambment are the remaining Line Tape tracks (desk annotation when present).
# v4 locked: no `internal_rhyme` channel (gold labels remain); no `assonance`
# (collinear with `vowel`; LOFO preferred vowel). See ridge_v4_final/.
FEATURE_KEYS = (
    "end_rhyme",
    "consonance",
    "phone_bigram",
    "onset",
    "phone_bag",
    "vowel",
    "repeat",
    "rare_coverage",
    "unique_rhythm",
    "demotions",
    "contour",
    "caesura",
    "enjambment",
)


def feature_vec(parts: Mapping[str, Any]) -> np.ndarray:
    return np.array([float(parts.get(k) or 0.0) for k in FEATURE_KEYS], dtype=np.float64)


def display_weights(ranker: Mapping[str, Any]) -> dict[str, int]:
    """Project learned feature weights onto the four Mix bars."""
    w = ranker.get("weights") or {}
    buckets = {
        "rhyme": abs(float(w.get("end_rhyme") or 0.0)),
        "internal_rhyme": (
            abs(float(w.get("internal_rhyme") or 0.0))
            + abs(float(w.get("assonance") or 0.0))
            + abs(float(w.get("consonance") or 0.0))
        ),
        "partial_phone": sum(
            abs(float(w.get(k) or 0.0))
            for k in (
                "phone_bigram",
                "onset",
                "phone_bag",
                "vowel",
                "repeat",
                "rare_coverage",
            )
        ),
        "meter": sum(
            abs(float(w.get(k) or 0.0))
            for k in (
                "unique_rhythm",
                "demotions",
                "contour",
                "caesura",
                "enjambment",
            )
        ),
    }
    total = sum(buckets.values()) or 1.0
    raw = {k: int(round(100 * v / total)) for k, v in buckets.items()}
    s = sum(raw.values()) or 1
    if s != 100:
        raw["partial_phone"] = int(raw["partial_phone"] + (100 - s))
    return raw


def _poem_id(pair: Mapping[str, Any]) -> str:
    return (
        str(pair.get("poem_id") or "")
        or str((pair.get("a") or {}).get("poem_id") or "")
        or str((pair.get("b") or {}).get("poem_id") or "")
        or "unknown"
    )


def fit_sound_ranker(
    positives: Sequence[Mapping[str, Any]],
    *,
    seed: int = 0,
    steps: int = 70,
    lr: float = 0.35,
    l2: float = 0.05,
    neg_k: int = 3,
    scansion_prior: Optional[Mapping[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """
    Pairwise logistic: marked partner should score above other lines
    in the same poem. Returns None if there is not enough contrast.
    """
    import random

    import prosody_analyzer

    pos_rows: list[dict[str, Any]] = []
    by_poem: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_line: set[str] = set()
    for p in positives:
        if p.get("pair_type") and p.get("pair_type") != "positive":
            continue
        a = dict(p.get("a") or {})
        b = dict(p.get("b") or {})
        if not str(a.get("text") or "").strip() or not str(b.get("text") or "").strip():
            continue
        row = {**dict(p), "a": a, "b": b, "poem_id": _poem_id(p)}
        pos_rows.append(row)
        for side in (a, b):
            lid = str(side.get("id") or "")
            if lid and lid not in seen_line:
                seen_line.add(lid)
                by_poem[row["poem_id"]].append(side)

    if len(pos_rows) < 4:
        return None

    cache: dict[str, dict[str, Any]] = {}

    def analysis(side: Mapping[str, Any]) -> dict[str, Any]:
        key = str(side.get("id") or "") or str(side.get("text") or "")[:120]
        if key not in cache:
            text = str(side.get("text") or "")
            cache[key] = prosody_analyzer.analyze_prosody(
                text, include_phoneme_sequence=True
            )
        return cache[key]

    def parts_for(seed: Mapping[str, Any], cand: Mapping[str, Any]) -> dict[str, Any]:
        q = analysis(seed)
        got = prosody_analyzer.phonetic_similarity(
            q,
            str(cand.get("text") or ""),
            candidate_stress_notation=cand.get("stress_notation"),
            candidate_meter=cand.get("meter"),
            poetic=True,
            query_feet=seed.get("feet"),
            candidate_feet=cand.get("feet"),
            scansion_prior=scansion_prior,
            return_parts=True,
            query_line=seed,
            candidate_line=cand,
        )
        if not isinstance(got, dict):
            return {}
        return got

    rng = random.Random(seed)
    deltas: list[np.ndarray] = []
    for p in pos_rows:
        a, b = p["a"], p["b"]
        pool = [
            row
            for row in by_poem.get(p["poem_id"], [])
            if str(row.get("id") or "")
            not in {str(a.get("id") or ""), str(b.get("id") or "")}
        ]
        if not pool:
            continue
        negs = rng.sample(pool, k=min(neg_k, len(pool)))
        try:
            fp = feature_vec(parts_for(a, b))
            fp_ba = feature_vec(parts_for(b, a))
        except Exception:
            continue
        for n in negs:
            try:
                fn = feature_vec(parts_for(a, n))
                fn_b = feature_vec(parts_for(b, n))
            except Exception:
                continue
            deltas.append(fp - fn)
            deltas.append(fp_ba - fn_b)

    if len(deltas) < 8:
        return None

    x = np.stack(deltas)
    w = np.zeros(len(FEATURE_KEYS), dtype=np.float64)
    bias = 0.0
    for _ in range(steps):
        s = x @ w
        prob = 1.0 / (1.0 + np.exp(-np.clip(s, -20.0, 20.0)))
        err = prob - 1.0
        w -= lr * ((x.T @ err) / len(x) + l2 * w)

    return {
        "kind": "linear",
        "channel": "sound",
        "feature_keys": list(FEATURE_KEYS),
        "weights": {k: round(float(w[i]), 4) for i, k in enumerate(FEATURE_KEYS)},
        "bias": 0.0,
        "n_pairs": len(pos_rows),
        "n_contrasts": len(deltas),
        "note": "Linear Sound ranker on CMU features. Sense Ask is still MiniLM.",
    }
