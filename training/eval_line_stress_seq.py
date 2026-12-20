"""Sound@k for line-stress consonance and assonance sequences.

Desk feet mark which syllables count. The phonemes of those syllables stay
in line order. This does not change the live ranker.
"""

from __future__ import annotations

import json
from pathlib import Path

from training import eval_sound as es
from training import sound_ranker

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out" / "prosody" / "ridge_line_stress_seq"
PAIRS = ROOT / "out" / "sound-corpus-7" / "sound_pairs.jsonl"
CORPUS = ROOT / "data" / "sound-corpus-7" / "annotated.jsonl"

V4_KEYS = (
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
REPLACE_KEYS = tuple(
    "line_consonance"
    if k == "consonance"
    else "line_assonance"
    if k == "vowel"
    else k
    for k in V4_KEYS
)
ADD_KEYS = V4_KEYS + ("line_consonance", "line_assonance")


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _headline(report: dict) -> dict:
    best = (report.get("best_by_scheme") or {}).get("unweighted") or {}
    s5 = best.get("scriblerian_5") or {}
    a6 = best.get("all_6") or {}
    return {
        "feature_keys_used": report.get("feature_keys_used"),
        "mean_feature_weights": best.get("mean_feature_weights"),
        "scriblerian_5_mrr": s5.get("MRR_macro"),
        "scriblerian_5_sound5": s5.get("Sound@5_macro"),
        "all_6_mrr": a6.get("MRR_macro"),
        "all_6_sound5": a6.get("Sound@5_macro"),
    }


def _run(label: str, keys: tuple[str, ...], *, rhyme_out: bool, pairs, corpus, priors) -> dict:
    print(f"\n=== {label} ===", flush=True)
    previous = sound_ranker.FEATURE_KEYS
    sound_ranker.FEATURE_KEYS = keys
    try:
        report = es.leave_one_poem_out_ridge(
            pairs,
            corpus_lines=corpus,
            rhyme_prior=priors.get("rhyme_prior"),
            scansion_prior=priors.get("scansion_prior"),
            max_queries=200,
            alphas=(100.0,),
            schemes=("unweighted",),
            exclude_end_rhyme=rhyme_out,
            eval_exclude_pair_features=("rhyme",) if rhyme_out else None,
            mode_label=label,
            include_baselines=False,
            include_feature_slices=False,
        )
    finally:
        sound_ranker.FEATURE_KEYS = previous
    summary = {"label": label, "rhyme_out": rhyme_out, **_headline(report)}
    (OUT / f"{label}.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(summary, default=str), flush=True)
    return summary


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = _read_jsonl(PAIRS)
    corpus = _read_jsonl(CORPUS)
    priors = {}
    active_path = ROOT / "out" / "active_round.json"
    if active_path.exists():
        active = json.loads(active_path.read_text(encoding="utf-8"))
        if isinstance(active.get("rhyme_prior"), dict):
            priors["rhyme_prior"] = active["rhyme_prior"]
        if isinstance(active.get("scansion_prior"), dict):
            priors["scansion_prior"] = active["scansion_prior"]

    runs = [
        ("baseline_rhyme_in", V4_KEYS, False),
        ("baseline_rhyme_out", V4_KEYS, True),
        ("replace_rhyme_in", REPLACE_KEYS, False),
        ("replace_rhyme_out", REPLACE_KEYS, True),
        ("add_rhyme_in", ADD_KEYS, False),
        ("add_rhyme_out", ADD_KEYS, True),
    ]
    summaries = []
    for label, keys, rhyme_out in runs:
        summaries.append(
            _run(
                label,
                keys,
                rhyme_out=rhyme_out,
                pairs=pairs,
                corpus=corpus,
                priors=priors,
            )
        )
    (OUT / "summary.json").write_text(
        json.dumps(summaries, indent=2, default=str), encoding="utf-8"
    )
    print("wrote", OUT / "summary.json", flush=True)


if __name__ == "__main__":
    main()
