#!/usr/bin/env python3
"""Paired Review gold audit: current Sound scorer, cross-genre ablations, cached LLM.

Reads the labeled (seed, candidate) pairs from an external JSONL path. Nothing
from that gold file is copied into the repository. LLM responses cache beside
the gold file on the Desktop backup path.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional, Sequence

REPO = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path[:] = [
    path
    for path in sys.path
    if Path(path or ".").resolve() != SCRIPT_DIR
]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "backend"))

import numpy as np  # noqa: E402
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score  # noqa: E402

import httpx  # noqa: E402
import ml  # noqa: E402
import prosody_analyzer  # noqa: E402
import scriblerus_sound as sound  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

load_dotenv(REPO / ".env")
load_dotenv()


DEFAULT_DATA = Path(
    "/Users/matthewreilly/Desktop/scribler_backup/paired_review/paired_review_gold.jsonl"
)
DEFAULT_CACHE = Path(
    "/Users/matthewreilly/Desktop/scribler_backup/paired_review/paired_review_llm_cache.json"
)
DEFAULT_REPORT = Path(
    "/Users/matthewreilly/Desktop/scribler_backup/paired_review/paired_review_eval_report.json"
)
DEFAULT_OPENROUTER_CACHE = Path(
    "/Users/matthewreilly/Desktop/scribler_backup/paired_review/paired_review_openrouter_cache.json"
)
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen2.5:3b"
DEFAULT_OPENROUTER_URL = "https://openrouter.ai/api/v1"
# Same frontier IDs as the README Pareto table.
OPENROUTER_MODELS = (
    "openai/gpt-4o",
    "anthropic/claude-opus-4.5",
)
# USD per one million tokens, matching training/pareto_llm_eval.py.
OPENROUTER_PRICING: dict[str, tuple[float, float]] = {
    "openai/gpt-4o": (2.50, 10.00),
    "gpt-4o": (2.50, 10.00),
    "anthropic/claude-opus-4.5": (15.00, 75.00),
    "claude-opus-4-5": (15.00, 75.00),
}
RIDGE_ALPHA = 100.0
TAPE_FLOOR = 0.25
STRESS_TOL = 0.25
SCORE_THRESHOLD = 0.50

DIRECTION_LABELS = {
    ("verse", "verse"): "Poem to poem",
    ("verse", "prose"): "Poem to prose",
    ("prose", "prose"): "Prose to prose",
    ("prose", "verse"): "Prose to poem",
}
SENSE_HOLD = frozenset({"similar", "contrary"})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Paired Review gold pairs with the live Sound scorer."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--ollama-base-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--openrouter-cache", type=Path, default=DEFAULT_OPENROUTER_CACHE)
    parser.add_argument("--openrouter-base-url", default=DEFAULT_OPENROUTER_URL)
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Skip the cached Ollama baseline.",
    )
    parser.add_argument(
        "--skip-openrouter",
        action="store_true",
        help="Skip the cached OpenRouter frontier baselines.",
    )
    parser.add_argument(
        "--allow-llm-calls",
        action="store_true",
        help="Permit Ollama / OpenRouter calls on cache misses. Default is cache-only.",
    )
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected object")
            rows.append(value)
    return rows


def form_of(value: Any) -> str:
    return "prose" if str(value or "").strip().lower() == "prose" else "verse"


def sound_lock_label(row: Mapping[str, Any]) -> int:
    raw = str(row.get("sound_lock") or row.get("sound_label") or "").strip().lower()
    if raw in {"yes", "1", "true", "lock", "locks"}:
        return 1
    if raw in {"no", "0", "false", "nolock"}:
        return 0
    raise ValueError(f"{row.get('id')}: unlabeled sound_lock {raw!r}")


def sense_label(row: Mapping[str, Any]) -> str:
    return str(row.get("sense_of_ask") or row.get("ask_sense") or "neither").strip().lower()


def sense_match_label(row: Mapping[str, Any]) -> int:
    return 1 if sense_label(row) in SENSE_HOLD else 0


def origin_group(row: Mapping[str, Any]) -> str:
    tier = str(row.get("search_tier") or "").strip().lower()
    if tier in {"cold", "hot", "hot_sound"}:
        return "Cold/Hot Sound"
    return "Similar/Contrary"


def ask_key(ask: Any) -> str:
    text = str(ask or "").replace("”", "").replace("“", "").replace('"', "")
    return " ".join(text.split()).strip().lower()


def window_units(text: str, form: str) -> list[str]:
    body = str(text or "").strip()
    if not body:
        return []
    if form == "prose":
        clauses = sound.split_cola(body)
        return clauses or [body]
    lines = sound.verse_window_lines(body)
    return lines or [body]


def live_ranker_bundle() -> dict[str, Any]:
    req = SimpleNamespace(from_line=True, sound_ranker=None, rhyme_prior=None, scansion_prior=None)
    ranker = sound._resolve_sound_ranker(req)
    return {
        "ranker": ranker,
        "masked_ranker": sound.mask_boundary_ranker(ranker),
        "rhyme_prior": sound._resolve_rhyme_prior(req),
        "scansion_prior": sound._resolve_scansion_prior(req),
        "sound_weights": None,
    }


def unweighted_texture_rows(text: str) -> list[tuple[str, float, str]]:
    """M_texture phones with every phone weighted 1.0 (no function-word downweight)."""
    rows: list[tuple[str, float, str]] = []
    for word in prosody_analyzer._sound_words(text):
        raw = prosody_analyzer.phones_for_word_safe(word)
        if not raw:
            continue
        tokens = [tok for tok in str(raw).split() if tok]
        if not tokens:
            continue
        onset_taken = False
        for tok in tokens:
            base = re.sub(r"[0-2]", "", tok)
            if not base:
                continue
            kind = "vowel" if sound._VOWEL_PHONE.match(tok) else "cons"
            rows.append((base, 1.0, kind))
            if not onset_taken:
                rows.append((base, 1.0, "onset"))
                onset_taken = True
    return rows


def unweighted_texture_channel_scores(query_text: str, cand_text: str) -> dict[str, float]:
    q_rows = unweighted_texture_rows(query_text)
    c_rows = unweighted_texture_rows(cand_text)
    q_bag = sound._l1_weighted_bag(q_rows)
    c_bag = sound._l1_weighted_bag(c_rows)
    q_cons = sound._l1_weighted_bag(q_rows, "cons")
    c_cons = sound._l1_weighted_bag(c_rows, "cons")
    q_onset = sound._l1_weighted_bag(q_rows, "onset")
    c_onset = sound._l1_weighted_bag(c_rows, "onset")
    common = getattr(prosody_analyzer, "_COMMON_PHONES", set())
    rare_q = [
        (phone, weight)
        for phone, weight, kind in q_rows
        if kind != "onset" and phone not in common
    ]
    c_set = {phone for phone, _weight, kind in c_rows if kind != "onset"}
    if rare_q:
        denom = sum(weight for _phone, weight in rare_q) or 1.0
        coverage = sum(weight for phone, weight in rare_q if phone in c_set) / denom
    else:
        coverage = sound._float_bag_cosine(q_bag, c_bag)
    return {
        "consonance": sound._float_bag_cosine(q_cons, c_cons),
        "phone_bag": sound._float_bag_cosine(q_bag, c_bag),
        "onset": sound._float_bag_cosine(q_onset, c_onset),
        "rare_coverage": float(coverage),
    }


def mean_texture_channels(
    query_units: Sequence[str],
    cand_units: Sequence[str],
    *,
    unweighted: bool = False,
) -> dict[str, float]:
    channel_fn = (
        unweighted_texture_channel_scores if unweighted else sound.texture_channel_scores
    )
    acc = {key: 0.0 for key in sound._TEXTURE_WEIGHTS}
    n = 0
    for q_line in query_units:
        best = {key: 0.0 for key in acc}
        best_sum = -1.0
        for c_line in cand_units:
            channels = channel_fn(q_line, c_line)
            total = sum(float(channels.get(k) or 0.0) for k in acc)
            if total > best_sum:
                best_sum = total
                best = {key: float(channels.get(key) or 0.0) for key in acc}
        for key in acc:
            acc[key] += best[key]
        n += 1
    if n <= 0:
        return {key: 0.0 for key in acc}
    return {key: acc[key] / n for key in acc}


def cross_genre_score_unweighted(
    query_units: Sequence[str],
    cand_units: Sequence[str],
    *,
    sound_ranker: Optional[Mapping[str, Any]],
    scansion_prior: Optional[Mapping[str, Any]],
    prose_candidate: bool,
) -> float:
    """Same blend as cross_genre_window_score, with unweighted M_texture phones."""
    if not query_units or not cand_units:
        return 0.0
    scores: list[float] = []
    for q_line in query_units:
        analysis = prosody_analyzer.analyze_prosody(q_line, include_phoneme_sequence=True)
        query_side = sound.sound_line_side(q_line)
        line_best = 0.0
        for c_line in cand_units:
            cand_side = sound.sound_line_side(c_line)
            parts = prosody_analyzer.phonetic_similarity(
                analysis,
                c_line,
                candidate_stress_notation=cand_side.get("stress_notation"),
                candidate_syllables=cand_side.get("syllable_count"),
                candidate_meter=cand_side.get("meter"),
                poetic=True,
                sound_ranker=sound_ranker,
                scansion_prior=scansion_prior,
                query_feet=query_side.get("feet"),
                candidate_feet=cand_side.get("feet"),
                query_line=query_side,
                candidate_line=cand_side,
                return_parts=True,
            )
            if not isinstance(parts, Mapping):
                continue
            ridge = (
                float(prosody_analyzer._score_sound_ranker(parts, sound_ranker))
                if sound_ranker
                else 0.0
            )
            texture = unweighted_texture_channel_scores(q_line, c_line)
            acoustic = sum(
                float(texture.get(k) or 0.0) * w for k, w in sound._TEXTURE_WEIGHTS.items()
            )
            blended = 0.25 * ridge + 0.75 * acoustic
            if blended > line_best:
                line_best = float(blended)
        scores.append(line_best)
    base = sum(scores) / len(scores) if scores else 0.0
    if (
        prose_candidate
        and sound.seed_has_caesura_or_antithesis(query_units)
        and len([ln for ln in cand_units if str(ln).strip()]) == 2
    ):
        cadence = sound.cola_cadence_reward(cand_units)
        base = (base + sound._CADENCE_WEIGHT * cadence) / (1.0 + sound._CADENCE_WEIGHT)
    return float(base)


def apply_cross_genre_gates(
    phonetic: float,
    query_units: Sequence[str],
    cand_units: Sequence[str],
) -> tuple[float, bool, bool, float]:
    query_stress = sound.window_stress_count(query_units)
    cand_stress = sound.window_stress_count(cand_units)
    stress_ok = sound.stress_parity_ok(query_stress, cand_stress, STRESS_TOL)
    tape = sound.window_tape_cosine(query_units, cand_units)
    tape_ok = tape >= TAPE_FLOOR
    # Live cross_genre_window_score already applies the Gaussian stress decay.
    gated = float(phonetic) if tape_ok else 0.0
    return gated, bool(stress_ok), bool(tape_ok), float(tape)


def score_pair(row: Mapping[str, Any], bundle: Mapping[str, Any]) -> dict[str, Any]:
    seed_form = form_of(row.get("seed_form"))
    cand_form = form_of(row.get("candidate_form"))
    query_units = window_units(str(row.get("seed_line") or ""), seed_form)
    cand_units = window_units(str(row.get("candidate_text") or ""), cand_form)
    verse_verse = seed_form == "verse" and cand_form == "verse"
    started = time.perf_counter()
    if verse_verse:
        phonetic, _span = sound.window_mean_phonetic(
            query_units,
            cand_units,
            defer_inline=False,
            sound_weights=bundle.get("sound_weights"),
            rhyme_prior=bundle.get("rhyme_prior"),
            sound_ranker=bundle.get("ranker"),
            scansion_prior=bundle.get("scansion_prior"),
        )
        tape = sound.window_tape_cosine(query_units, cand_units)
        stress_ok = True
        tape_ok = True
        current = float(phonetic)
        cadence_free = float(phonetic)
        unweighted = float(phonetic)
        cadence = 0.0
    else:
        phonetic, _span = sound.cross_genre_window_score(
            query_units,
            cand_units,
            sound_ranker=bundle.get("masked_ranker"),
            scansion_prior=bundle.get("scansion_prior"),
            prose_candidate=(cand_form == "prose"),
        )
        cadence_free, _span = sound.cross_genre_window_score(
            query_units,
            cand_units,
            sound_ranker=bundle.get("masked_ranker"),
            scansion_prior=bundle.get("scansion_prior"),
            prose_candidate=False,
        )
        unweighted_raw = cross_genre_score_unweighted(
            query_units,
            cand_units,
            sound_ranker=bundle.get("masked_ranker"),
            scansion_prior=bundle.get("scansion_prior"),
            prose_candidate=(cand_form == "prose"),
        )
        current, stress_ok, tape_ok, tape = apply_cross_genre_gates(
            float(phonetic), query_units, cand_units
        )
        cadence_free, _, _, _ = apply_cross_genre_gates(
            float(cadence_free), query_units, cand_units
        )
        unweighted_raw *= sound.stress_length_ratio_weight(
            sound.window_stress_count(query_units),
            sound.window_stress_count(cand_units),
        )
        unweighted, _, _, _ = apply_cross_genre_gates(
            float(unweighted_raw), query_units, cand_units
        )
        cadence = (
            float(sound.cola_cadence_reward(cand_units))
            if cand_form == "prose"
            else 0.0
        )
        phonetic = float(phonetic)
    latency_ms = (time.perf_counter() - started) * 1000.0
    texture = mean_texture_channels(query_units, cand_units, unweighted=False)
    query_stress = sound.window_stress_count(query_units)
    cand_stress = sound.window_stress_count(cand_units)
    stress_ratio = 1.0
    if query_stress > 0:
        stress_ratio = 1.0 - abs(cand_stress - query_stress) / float(query_stress)
    return {
        "id": row.get("id"),
        "ask": row.get("ask"),
        "ask_key": ask_key(row.get("ask")),
        "seed_form": seed_form,
        "candidate_form": cand_form,
        "direction": DIRECTION_LABELS[(seed_form, cand_form)],
        "origin": origin_group(row),
        "search_tier": row.get("search_tier"),
        "cell": row.get("cell"),
        "sense": sense_label(row),
        "sound_lock": sound_lock_label(row),
        "verse_verse": verse_verse,
        "query_units": query_units,
        "cand_units": cand_units,
        "phonetic_ungated": float(phonetic) if not verse_verse else float(current),
        "current_score": float(current),
        "minus_cadence_score": float(cadence_free if not verse_verse else current),
        "unweighted_texture_score": float(unweighted if not verse_verse else current),
        "stress_ok": bool(stress_ok),
        "tape_ok": bool(tape_ok),
        "tape_cosine": float(tape),
        "cadence": float(cadence),
        "stress_ratio": float(stress_ratio),
        "texture": texture,
        "scorer_latency_ms": round(latency_ms, 3),
    }


def binary_metrics(y_true: Sequence[int], scores: Sequence[float]) -> dict[str, Any]:
    labels = np.asarray(list(y_true), dtype=np.int32)
    values = np.asarray(list(scores), dtype=np.float64)
    n = int(labels.size)
    n_pos = int(labels.sum()) if n else 0
    n_neg = n - n_pos
    roc = None
    pr = None
    if n_pos > 0 and n_neg > 0:
        roc = float(roc_auc_score(labels, values))
        pr = float(average_precision_score(labels, values))
    pos = values[labels == 1]
    neg = values[labels == 0]
    mean_pos = float(pos.mean()) if pos.size else None
    mean_neg = float(neg.mean()) if neg.size else None
    separation = (
        float(mean_pos - mean_neg) if mean_pos is not None and mean_neg is not None else None
    )
    return {
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "roc_auc": None if roc is None else round(roc, 4),
        "pr_auc": None if pr is None else round(pr, 4),
        "mean_pos": None if mean_pos is None else round(mean_pos, 4),
        "mean_neg": None if mean_neg is None else round(mean_neg, 4),
        "separation": None if separation is None else round(separation, 4),
    }


def stratified_metrics(
    rows: Sequence[Mapping[str, Any]],
    score_key: str,
    group_key: Optional[str] = None,
) -> dict[str, Any]:
    if group_key is None:
        return binary_metrics(
            [int(row["sound_lock"]) for row in rows],
            [float(row[score_key]) for row in rows],
        )
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row[group_key])].append(row)
    return {
        name: binary_metrics(
            [int(row["sound_lock"]) for row in group],
            [float(row[score_key]) for row in group],
        )
        for name, group in grouped.items()
    }


def sense_inflation(rows: Sequence[Mapping[str, Any]], score_key: str) -> dict[str, Any]:
    negatives = [row for row in rows if int(row["sound_lock"]) == 0]
    sense_without = [
        row for row in negatives if str(row.get("sense") or "") in SENSE_HOLD
    ]
    neither = [row for row in negatives if str(row.get("sense") or "") == "neither"]
    mean_sws = (
        float(np.mean([float(row[score_key]) for row in sense_without]))
        if sense_without
        else None
    )
    mean_neither = (
        float(np.mean([float(row[score_key]) for row in neither])) if neither else None
    )
    delta = (
        float(mean_sws - mean_neither)
        if mean_sws is not None and mean_neither is not None
        else None
    )
    return {
        "n_sound_neg": len(negatives),
        "n_sense_without_sound": len(sense_without),
        "n_neither": len(neither),
        "mean_sense_without_sound": None if mean_sws is None else round(mean_sws, 4),
        "mean_neither": None if mean_neither is None else round(mean_neither, 4),
        "inflation": None if delta is None else round(delta, 4),
        "inflated": bool(delta is not None and delta > 0.0),
    }


def attach_semantic_scores(rows: list[dict[str, Any]], gold_rows: Sequence[Mapping[str, Any]]) -> None:
    texts: list[str] = []
    for gold in gold_rows:
        texts.append(str(gold.get("seed_line") or ""))
        texts.append(str(gold.get("candidate_text") or ""))
    started = time.perf_counter()
    vectors = ml.embed(texts).detach().cpu()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    for index, row in enumerate(rows):
        seed_vec = vectors[index * 2]
        cand_vec = vectors[index * 2 + 1]
        denom = float(seed_vec.norm() * cand_vec.norm()) + 1e-9
        cosine = float((seed_vec @ cand_vec) / denom)
        row["semantic_cosine"] = cosine
        row["semantic_latency_ms"] = round(elapsed_ms / max(len(rows), 1), 3)


def acoustic_feature_vector(row: Mapping[str, Any]) -> list[float]:
    texture = row.get("texture") or {}
    return [
        float(texture.get("consonance") or 0.0),
        float(texture.get("phone_bag") or 0.0),
        float(texture.get("onset") or 0.0),
        float(texture.get("rare_coverage") or 0.0),
        float(row.get("cadence") or 0.0),
        float(row.get("tape_cosine") or 0.0),
        float(row.get("stress_ratio") or 0.0),
        float(row.get("phonetic_ungated") or 0.0),
    ]


ACOUSTIC_FEATURE_KEYS = (
    "consonance",
    "phone_bag",
    "onset",
    "rare_coverage",
    "cadence",
    "tape_cosine",
    "stress_ratio",
    "phonetic_ungated",
)


def fit_ridge(features: np.ndarray, labels: np.ndarray, alpha: float) -> np.ndarray:
    xtx = features.T @ features
    xty = features.T @ labels
    dim = xtx.shape[0]
    try:
        return np.linalg.solve(xtx + float(alpha) * np.eye(dim), xty)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(xtx + float(alpha) * np.eye(dim), xty, rcond=None)[0]


def standardize_fit(train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return mean, std


def ridge_loao(rows: Sequence[Mapping[str, Any]], alpha: float) -> dict[str, Any]:
    if len(rows) < 3:
        return {"n": len(rows), "error": "need at least 3 cross-genre pairs"}
    features = np.asarray([acoustic_feature_vector(row) for row in rows], dtype=np.float64)
    labels = np.asarray([float(row["sound_lock"]) for row in rows], dtype=np.float64)
    asks = [str(row["ask_key"]) for row in rows]
    unique_asks = sorted(set(asks))
    mean, std = standardize_fit(features)
    scaled = (features - mean) / std
    in_weights = fit_ridge(scaled, labels, alpha)
    in_scores = scaled @ in_weights
    held_scores = np.zeros(len(rows), dtype=np.float64)
    fold_rows: list[dict[str, Any]] = []
    for held_ask in unique_asks:
        train_idx = [i for i, ask in enumerate(asks) if ask != held_ask]
        test_idx = [i for i, ask in enumerate(asks) if ask == held_ask]
        if not train_idx or not test_idx:
            continue
        train_x = features[train_idx]
        fold_mean, fold_std = standardize_fit(train_x)
        train_scaled = (train_x - fold_mean) / fold_std
        test_scaled = (features[test_idx] - fold_mean) / fold_std
        weights = fit_ridge(train_scaled, labels[train_idx], alpha)
        preds = test_scaled @ weights
        held_scores[test_idx] = preds
        fold_rows.append(
            {
                "held_ask": held_ask,
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                "metrics": binary_metrics(
                    [int(labels[i]) for i in test_idx],
                    [float(preds[j]) for j in range(len(test_idx))],
                ),
            }
        )
    in_sample = binary_metrics(labels.astype(int).tolist(), in_scores.tolist())
    held_out = binary_metrics(labels.astype(int).tolist(), held_scores.tolist())
    return {
        "alpha": float(alpha),
        "n": len(rows),
        "n_asks": len(unique_asks),
        "feature_keys": list(ACOUSTIC_FEATURE_KEYS),
        "in_sample": in_sample,
        "held_out": held_out,
        "folds": fold_rows,
        "in_sample_weights": {
            key: round(float(in_weights[i]), 6)
            for i, key in enumerate(ACOUSTIC_FEATURE_KEYS)
        },
        "scores": {
            str(rows[i]["id"]): {
                "in_sample": round(float(in_scores[i]), 6),
                "held_out": round(float(held_scores[i]), 6),
            }
            for i in range(len(rows))
        },
    }


def load_cache(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"model": None, "pairs": {}}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: cache must be a JSON object")
    pairs = payload.get("pairs")
    if not isinstance(pairs, dict):
        payload["pairs"] = {}
    return payload


def save_cache(path: Path, cache: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def extract_json_object(text: str) -> dict[str, Any]:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("provider did not return a JSON object")
        value = json.loads(text[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("provider JSON response is not an object")
    return value


def as_binary(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return 1 if float(value) >= 0.5 else 0
    text = str(value or "").strip().lower()
    if text in {"1", "yes", "true", "lock", "locks", "match"}:
        return 1
    return 0


def llm_prompt(row: Mapping[str, Any]) -> str:
    return (
        "Judge one literary pair. Return strictly valid JSON with this exact shape: "
        '{"sound_lock":0,"sense_match":0}\n'
        "sound_lock is 1 only if the candidate acoustically locks to the seed "
        "(shared rhyme, cadence, consonance, or cola echo). "
        "sense_match is 1 only if the candidate holds the Ask as similar or contrary sense.\n"
        f"Ask: {row.get('ask') or ''}\n"
        f"Seed form: {row.get('seed_form')}\n"
        f"Seed:\n{row.get('seed_line') or ''}\n"
        f"Candidate form: {row.get('candidate_form')}\n"
        f"Candidate:\n{row.get('candidate_text') or ''}\n"
    )


def call_ollama(
    client: httpx.Client,
    base_url: str,
    model: str,
    prompt: str,
) -> tuple[str, int, int]:
    response = client.post(
        f"{base_url.rstrip('/')}/api/chat",
        json={
            "model": model,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0, "seed": 42},
            "messages": [
                {
                    "role": "system",
                    "content": "You judge literary Sound and Sense and return valid JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
        },
    )
    response.raise_for_status()
    payload = response.json()
    return (
        str((payload.get("message") or {}).get("content") or ""),
        int(payload.get("prompt_eval_count") or 0),
        int(payload.get("eval_count") or 0),
    )


def cache_key(row: Mapping[str, Any], model: str) -> str:
    return f"{model}::{row.get('id')}"


def estimate_cost(
    prompt_tokens: int,
    completion_tokens: int,
    input_cost_per_1m: float,
    output_cost_per_1m: float,
) -> float:
    return (
        prompt_tokens * input_cost_per_1m / 1_000_000
        + completion_tokens * output_cost_per_1m / 1_000_000
    )


def call_openrouter(
    client: httpx.Client,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
) -> tuple[str, int, int, Optional[float]]:
    response = client.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/MartinScriblerus/ScriblerBot",
            "X-Title": "ScriblerBot Paired Review eval",
        },
        json={
            "model": model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": "You judge literary Sound and Sense and return valid JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
        },
    )
    response.raise_for_status()
    payload = response.json()
    choices = payload.get("choices") or []
    message = (choices[0] or {}).get("message") if choices else {}
    content = str((message or {}).get("content") or "")
    usage = payload.get("usage") or {}
    native_cost = usage.get("cost")
    return (
        content,
        int(usage.get("prompt_tokens") or 0),
        int(usage.get("completion_tokens") or 0),
        None if native_cost is None else float(native_cost),
    )


def sound_sense_metrics(
    y_sound: Sequence[int],
    sound_scores: Sequence[float],
    sound_pred: Sequence[int],
    y_sense: Sequence[int],
    sense_pred: Optional[Sequence[int]] = None,
) -> dict[str, Any]:
    metrics = binary_metrics(y_sound, sound_scores)
    metrics["sound_f1"] = round(float(f1_score(y_sound, sound_pred, zero_division=0)), 4)
    metrics["f1"] = metrics["sound_f1"]
    if sense_pred is None:
        metrics["sense_f1"] = None
    else:
        metrics["sense_f1"] = round(
            float(f1_score(y_sense, sense_pred, zero_division=0)), 4
        )
    return metrics


def run_llm_baseline(
    gold_rows: Sequence[Mapping[str, Any]],
    scored_rows: list[dict[str, Any]],
    *,
    cache_path: Path,
    model: str,
    base_url: str,
    timeout: float,
    allow_calls: bool = False,
) -> dict[str, Any]:
    cache = load_cache(cache_path)
    cache["model"] = model
    pairs = cache.setdefault("pairs", {})
    queried = 0
    cache_hits = 0
    llm_latencies: list[float] = []
    with httpx.Client(timeout=timeout) as client:
        for gold, scored in zip(gold_rows, scored_rows):
            key = cache_key(gold, model)
            cached = pairs.get(key)
            if isinstance(cached, Mapping) and "sound_lock" in cached:
                cache_hits += 1
                scored["llm_sound_lock"] = as_binary(cached.get("sound_lock"))
                scored["llm_sense_match"] = as_binary(cached.get("sense_match"))
                scored["llm_latency_ms"] = float(cached.get("latency_ms") or 0.0)
                scored["llm_cached"] = True
                llm_latencies.append(float(scored["llm_latency_ms"]))
                continue
            if not allow_calls:
                raise SystemExit(f"{cache_path}: missing cached Ollama response for {key}")
            started = time.perf_counter()
            raw, prompt_tokens, completion_tokens = call_ollama(
                client, base_url, model, llm_prompt(gold)
            )
            latency_ms = (time.perf_counter() - started) * 1000.0
            parsed = extract_json_object(raw)
            record = {
                "id": gold.get("id"),
                "sound_lock": as_binary(parsed.get("sound_lock")),
                "sense_match": as_binary(parsed.get("sense_match")),
                "raw": raw,
                "latency_ms": round(latency_ms, 3),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            }
            pairs[key] = record
            save_cache(cache_path, cache)
            queried += 1
            scored["llm_sound_lock"] = record["sound_lock"]
            scored["llm_sense_match"] = record["sense_match"]
            scored["llm_latency_ms"] = record["latency_ms"]
            scored["llm_cached"] = False
            llm_latencies.append(float(record["latency_ms"]))
    y_true = [int(row["sound_lock"]) for row in scored_rows]
    y_sense = [sense_match_label(row) for row in gold_rows]
    llm_pred = [int(row["llm_sound_lock"]) for row in scored_rows]
    llm_sense = [int(row["llm_sense_match"]) for row in scored_rows]
    scorer_pred = [
        1 if float(row["current_score"]) >= SCORE_THRESHOLD else 0 for row in scored_rows
    ]
    scorer_ms = [float(row["scorer_latency_ms"]) for row in scored_rows]
    scorer_mean = float(np.mean(scorer_ms)) if scorer_ms else None
    llm_mean = float(np.mean(llm_latencies)) if llm_latencies else None
    return {
        "model": model,
        "cache_path": str(cache_path),
        "n": len(scored_rows),
        "cache_hits": cache_hits,
        "queried": queried,
        "llm_sound": sound_sense_metrics(
            y_true,
            [float(v) for v in llm_pred],
            llm_pred,
            y_sense,
            llm_sense,
        ),
        "scorer_sound": {
            **sound_sense_metrics(
                y_true,
                [float(row["current_score"]) for row in scored_rows],
                scorer_pred,
                y_sense,
                None,
            ),
            "threshold": SCORE_THRESHOLD,
        },
        "latency_ms": {
            "scorer_mean": None if scorer_mean is None else round(scorer_mean, 3),
            "scorer_total": round(float(np.sum(scorer_ms)), 3) if scorer_ms else None,
            "llm_mean": None if llm_mean is None else round(llm_mean, 3),
            "llm_total": round(float(np.sum(llm_latencies)), 3) if llm_latencies else None,
            "llm_over_scorer": (
                round(llm_mean / max(scorer_mean, 1e-9), 2)
                if llm_mean is not None and scorer_mean is not None
                else None
            ),
        },
    }


def run_openrouter_model(
    gold_rows: Sequence[Mapping[str, Any]],
    *,
    cache: dict[str, Any],
    cache_path: Path,
    model: str,
    api_key: str,
    base_url: str,
    timeout: float,
    allow_calls: bool = False,
) -> dict[str, Any]:
    pairs = cache.setdefault("pairs", {})
    queried = 0
    cache_hits = 0
    latencies: list[float] = []
    costs: list[float] = []
    sound_pred: list[int] = []
    sense_pred: list[int] = []
    input_rate, output_rate = OPENROUTER_PRICING.get(model, (0.0, 0.0))
    with httpx.Client(timeout=timeout) as client:
        for gold in gold_rows:
            key = cache_key(gold, model)
            cached = pairs.get(key)
            if isinstance(cached, Mapping) and "sound_lock" in cached:
                cache_hits += 1
                sound_pred.append(as_binary(cached.get("sound_lock")))
                sense_pred.append(as_binary(cached.get("sense_match")))
                latencies.append(float(cached.get("latency_ms") or 0.0))
                costs.append(float(cached.get("cost_usd") or 0.0))
                continue
            if not allow_calls:
                raise SystemExit(f"{cache_path}: missing cached OpenRouter response for {key}")
            started = time.perf_counter()
            raw, prompt_tokens, completion_tokens, native_cost = call_openrouter(
                client, base_url, api_key, model, llm_prompt(gold)
            )
            latency_ms = (time.perf_counter() - started) * 1000.0
            parsed = extract_json_object(raw)
            cost_usd = (
                float(native_cost)
                if native_cost is not None
                else estimate_cost(
                    prompt_tokens, completion_tokens, input_rate, output_rate
                )
            )
            record = {
                "id": gold.get("id"),
                "model": model,
                "sound_lock": as_binary(parsed.get("sound_lock")),
                "sense_match": as_binary(parsed.get("sense_match")),
                "raw": raw,
                "latency_ms": round(latency_ms, 3),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cost_usd": round(cost_usd, 8),
            }
            pairs[key] = record
            cache["models"] = sorted(
                {str(item.get("model") or "") for item in pairs.values() if item.get("model")}
            )
            save_cache(cache_path, cache)
            queried += 1
            sound_pred.append(record["sound_lock"])
            sense_pred.append(record["sense_match"])
            latencies.append(float(record["latency_ms"]))
            costs.append(float(record["cost_usd"]))
    y_sound = [sound_lock_label(row) for row in gold_rows]
    y_sense = [sense_match_label(row) for row in gold_rows]
    mean_latency = float(np.mean(latencies)) if latencies else None
    mean_cost = float(np.mean(costs)) if costs else None
    return {
        "model": model,
        "n": len(gold_rows),
        "cache_hits": cache_hits,
        "queried": queried,
        "metrics": sound_sense_metrics(
            y_sound,
            [float(v) for v in sound_pred],
            sound_pred,
            y_sense,
            sense_pred,
        ),
        "latency_ms": {
            "mean": None if mean_latency is None else round(mean_latency, 3),
            "total": round(float(np.sum(latencies)), 3) if latencies else None,
        },
        "cost_usd": {
            "mean_per_pair": None if mean_cost is None else round(mean_cost, 8),
            "total": round(float(np.sum(costs)), 6) if costs else None,
            "per_1000_pairs": None if mean_cost is None else round(mean_cost * 1000.0, 4),
            "input_per_1m": input_rate,
            "output_per_1m": output_rate,
        },
        "prompt_tokens": sum(
            int((pairs.get(cache_key(row, model)) or {}).get("prompt_tokens") or 0)
            for row in gold_rows
        ),
        "completion_tokens": sum(
            int((pairs.get(cache_key(row, model)) or {}).get("completion_tokens") or 0)
            for row in gold_rows
        ),
    }


def run_openrouter_baselines(
    gold_rows: Sequence[Mapping[str, Any]],
    *,
    cache_path: Path,
    base_url: str,
    timeout: float,
    allow_calls: bool = False,
) -> dict[str, Any]:
    api_key = (os.environ.get("OPENROUTER_API_KEY") or "").strip()
    if allow_calls and not api_key:
        raise SystemExit("OPENROUTER_API_KEY is required for OpenRouter baselines")
    cache = load_cache(cache_path)
    cache.setdefault("pairs", {})
    models = [
        run_openrouter_model(
            gold_rows,
            cache=cache,
            cache_path=cache_path,
            model=model,
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            allow_calls=allow_calls,
        )
        for model in OPENROUTER_MODELS
    ]
    return {
        "cache_path": str(cache_path),
        "base_url": base_url,
        "models": models,
    }


def comparison_rows(
    scored_rows: Sequence[Mapping[str, Any]],
    gold_rows: Sequence[Mapping[str, Any]],
    ollama: Optional[Mapping[str, Any]],
    openrouter: Optional[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    scorer_ms = [float(row["scorer_latency_ms"]) for row in scored_rows]
    scorer_mean = float(np.mean(scorer_ms)) if scorer_ms else 0.0
    y_sound = [int(row["sound_lock"]) for row in scored_rows]
    y_sense = [sense_match_label(row) for row in gold_rows]
    scorer_pred = [
        1 if float(row["current_score"]) >= SCORE_THRESHOLD else 0 for row in scored_rows
    ]
    rows = [
        {
            "system": "scriblerus_sound.py",
            "metrics": sound_sense_metrics(
                y_sound,
                [float(row["current_score"]) for row in scored_rows],
                scorer_pred,
                y_sense,
                None,
            ),
            "mean_latency_ms": round(scorer_mean, 3),
            "latency_ratio": 1.0,
            "cost_per_1000": 0.0,
        }
    ]
    if ollama:
        llm_mean = float((ollama.get("latency_ms") or {}).get("llm_mean") or 0.0)
        rows.append(
            {
                "system": f"{ollama.get('model') or 'qwen2.5:3b'} Local SLM",
                "metrics": ollama.get("llm_sound") or {},
                "mean_latency_ms": round(llm_mean, 3),
                "latency_ratio": round(llm_mean / max(scorer_mean, 1e-9), 2),
                "cost_per_1000": 0.0,
            }
        )
    for item in (openrouter or {}).get("models") or []:
        mean_latency = float((item.get("latency_ms") or {}).get("mean") or 0.0)
        rows.append(
            {
                "system": item.get("model"),
                "metrics": item.get("metrics") or {},
                "mean_latency_ms": round(mean_latency, 3),
                "latency_ratio": round(mean_latency / max(scorer_mean, 1e-9), 2),
                "cost_per_1000": (item.get("cost_usd") or {}).get("per_1000_pairs"),
            }
        )
    return rows


def fmt(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def metric_row(name: str, metrics: Mapping[str, Any]) -> str:
    return (
        f"| {name} | {metrics.get('n', 0)} | {metrics.get('n_pos', 0)}/"
        f"{metrics.get('n_neg', 0)} | {fmt(metrics.get('roc_auc'))} | "
        f"{fmt(metrics.get('pr_auc'))} | {fmt(metrics.get('separation'))} | "
        f"{fmt(metrics.get('mean_pos'))} | {fmt(metrics.get('mean_neg'))} |"
    )


def render_markdown(report: Mapping[str, Any]) -> str:
    audit = report["current_scorer"]
    ablation = report["cross_genre_ablations"]
    ridge = report["ridge_loao"]
    llm = report.get("llm_baseline") or {}
    comparison = report.get("llm_comparison") or []
    inflation = audit["sense_without_sound"]
    lines = [
        "# Paired Review eval",
        "",
        f"Gold: `{report['data']}` · n={report['n_pairs']} · "
        f"Sound locks {report['n_pos']} / does not lock {report['n_neg']}",
        "",
        "## 1. Current scorer audit",
        "",
        "| Slice | n | pos/neg | ROC-AUC | PR-AUC | Separation | Mean lock | Mean no-lock |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        metric_row("Overall", audit["overall"]),
    ]
    for name in (
        "Poem to poem",
        "Poem to prose",
        "Prose to prose",
        "Prose to poem",
    ):
        metrics = (audit.get("by_direction") or {}).get(name) or {"n": 0}
        lines.append(metric_row(name, metrics))
    for name in ("Similar/Contrary", "Cold/Hot Sound"):
        metrics = (audit.get("by_origin") or {}).get(name) or {"n": 0}
        lines.append(metric_row(name, metrics))
    lines.extend(
        [
            "",
            "### Sense without Sound vs Neither",
            "",
            "| Check | n | Mean current score |",
            "| --- | ---: | ---: |",
            f"| Sense without Sound | {inflation['n_sense_without_sound']} | "
            f"{fmt(inflation['mean_sense_without_sound'])} |",
            f"| Neither | {inflation['n_neither']} | {fmt(inflation['mean_neither'])} |",
            f"| Inflation (Sense−Neither) | — | {fmt(inflation['inflation'])} |",
            f"| False-positive inflation? | — | {fmt(inflation['inflated'])} |",
            "",
            "## 2. Cross-genre ablations",
            "",
            "| Scorer | n | pos/neg | ROC-AUC | PR-AUC | Separation | Mean lock | Mean no-lock |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, key in (
        ("Full cross-genre", "full"),
        ("Minus M_cola_cadence", "minus_cadence"),
        ("Unweighted M_texture", "unweighted_texture"),
        ("gte-small cosine", "semantic_cosine"),
    ):
        lines.append(metric_row(name, ablation[key]))
    grid = ablation.get("grid_2x2") or {}
    lines.extend(
        [
            "",
            "### 2×2 mean scores (cross-genre)",
            "",
            "| Cell | n | Full phonetic | gte-small cosine |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for cell in (
        "sound_and_sense",
        "sound_without_sense",
        "sense_without_sound",
        "neither",
    ):
        item = grid.get(cell) or {}
        lines.append(
            f"| {cell} | {item.get('n', 0)} | {fmt(item.get('mean_phonetic'))} | "
            f"{fmt(item.get('mean_semantic'))} |"
        )
    in_sample = ridge.get("in_sample") or {}
    held_out = ridge.get("held_out") or {}
    lines.extend(
        [
            "",
            "## Leave-one-ask-out Ridge (α=100)",
            "",
            "| Fit | n | ROC-AUC | PR-AUC | Separation |",
            "| --- | ---: | ---: | ---: | ---: |",
            f"| In-sample | {in_sample.get('n', 0)} | {fmt(in_sample.get('roc_auc'))} | "
            f"{fmt(in_sample.get('pr_auc'))} | {fmt(in_sample.get('separation'))} |",
            f"| Held-out LOAO | {held_out.get('n', 0)} | {fmt(held_out.get('roc_auc'))} | "
            f"{fmt(held_out.get('pr_auc'))} | {fmt(held_out.get('separation'))} |",
            "",
        ]
    )
    if comparison:
        lines.extend(
            [
                "## 3. LLM comparison (cached)",
                "",
                "| System | Sound ROC-AUC | Sound PR-AUC | Sound F1 | Pairwise Sense F1 | Mean Latency | Latency Ratio | Cost / 1k Pairs |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in comparison:
            metrics = row.get("metrics") or {}
            cost = row.get("cost_per_1000")
            cost_text = "—" if cost is None else f"{float(cost):.4f}"
            lines.append(
                f"| {row.get('system')} | {fmt(metrics.get('roc_auc'))} | "
                f"{fmt(metrics.get('pr_auc'))} | {fmt(metrics.get('sound_f1') or metrics.get('f1'))} | "
                f"{fmt(metrics.get('sense_f1'))} | {fmt(row.get('mean_latency_ms'))} | "
                f"{fmt(row.get('latency_ratio'))} | {cost_text} |"
            )
        lines.append("")
    elif llm:
        llm_sound = llm.get("llm_sound") or {}
        scorer_sound = llm.get("scorer_sound") or {}
        latency = llm.get("latency_ms") or {}
        lines.extend(
            [
                "## 3. LLM comparison (cached)",
                "",
                f"Model `{llm.get('model')}` · cache hits {llm.get('cache_hits')} · "
                f"queried {llm.get('queried')}",
                "",
                "| System | ROC-AUC | PR-AUC | F1 | Mean latency ms | Total latency ms |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
                f"| scriblerus_sound.py | {fmt(scorer_sound.get('roc_auc'))} | "
                f"{fmt(scorer_sound.get('pr_auc'))} | {fmt(scorer_sound.get('f1'))} | "
                f"{fmt(latency.get('scorer_mean'))} | {fmt(latency.get('scorer_total'))} |",
                f"| {llm.get('model')} Sound Lock | {fmt(llm_sound.get('roc_auc'))} | "
                f"{fmt(llm_sound.get('pr_auc'))} | {fmt(llm_sound.get('f1'))} | "
                f"{fmt(latency.get('llm_mean'))} | {fmt(latency.get('llm_total'))} |",
                "",
                f"LLM / scorer latency ratio: {fmt(latency.get('llm_over_scorer'))}",
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def grid_means(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("cell") or "unknown")].append(row)
    out: dict[str, Any] = {}
    for cell, group in grouped.items():
        out[cell] = {
            "n": len(group),
            "mean_phonetic": round(
                float(np.mean([float(row["current_score"]) for row in group])), 4
            ),
            "mean_semantic": round(
                float(np.mean([float(row["semantic_cosine"]) for row in group])), 4
            ),
        }
    return out


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def main() -> int:
    args = parse_args()
    gold_rows = load_jsonl(args.data)
    if not gold_rows:
        raise SystemExit(f"{args.data}: no pairs")
    bundle = live_ranker_bundle()
    scored_rows = [score_pair(row, bundle) for row in gold_rows]
    attach_semantic_scores(scored_rows, gold_rows)
    cross_rows = [row for row in scored_rows if not row["verse_verse"]]
    y_all = [int(row["sound_lock"]) for row in scored_rows]
    report: dict[str, Any] = {
        "data": str(args.data),
        "n_pairs": len(scored_rows),
        "n_pos": int(sum(y_all)),
        "n_neg": int(len(y_all) - sum(y_all)),
        "ranker_fit": (bundle.get("ranker") or {}).get("fit"),
        "current_scorer": {
            "overall": stratified_metrics(scored_rows, "current_score"),
            "by_direction": stratified_metrics(scored_rows, "current_score", "direction"),
            "by_origin": stratified_metrics(scored_rows, "current_score", "origin"),
            "sense_without_sound": sense_inflation(scored_rows, "current_score"),
            "cross_genre_gate_fails": {
                "stress": sum(1 for row in cross_rows if not row["stress_ok"]),
                "tape": sum(1 for row in cross_rows if not row["tape_ok"]),
            },
        },
        "cross_genre_ablations": {
            "n": len(cross_rows),
            "full": stratified_metrics(cross_rows, "current_score"),
            "minus_cadence": stratified_metrics(cross_rows, "minus_cadence_score"),
            "unweighted_texture": stratified_metrics(
                cross_rows, "unweighted_texture_score"
            ),
            "semantic_cosine": stratified_metrics(cross_rows, "semantic_cosine"),
            "grid_2x2": grid_means(cross_rows),
        },
        "ridge_loao": ridge_loao(cross_rows, RIDGE_ALPHA),
        "pairs": scored_rows,
    }
    if not args.skip_llm:
        report["llm_baseline"] = run_llm_baseline(
            gold_rows,
            scored_rows,
            cache_path=args.cache,
            model=args.model,
            base_url=args.ollama_base_url,
            timeout=args.timeout,
            allow_calls=bool(args.allow_llm_calls),
        )
    if not args.skip_openrouter:
        report["openrouter_baseline"] = run_openrouter_baselines(
            gold_rows,
            cache_path=args.openrouter_cache,
            base_url=args.openrouter_base_url,
            timeout=max(float(args.timeout), 180.0),
            allow_calls=bool(args.allow_llm_calls),
        )
    report["llm_comparison"] = comparison_rows(
        scored_rows,
        gold_rows,
        report.get("llm_baseline"),
        report.get("openrouter_baseline"),
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(json_ready(report), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(render_markdown(report), end="")
    print(f"\nWrote {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
