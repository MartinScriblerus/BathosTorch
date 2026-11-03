"""
Design eval (report-only): late fusion, tape ablations, Pass A/B sensitivity.

Does **not** change live Explore / Ask / Save-mix. Use to check whether
product claims hold: compose at the path (late) vs one blended score (early);
whether each tape track earns weight; whether frame-then-inline order matters.

Essay on Criticism micro-cases supply author-labeled rhythm examples as a
*control* for the variation layer — alongside desk gold, not instead of it.

Run via tests: ``python -m pytest training/test_eval_design.py -q``
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from training.eval_cross import fuse_ranks, rank_by_sense, rank_by_sound
from training.sound_passes import PASS_B_INLINE_WEIGHT, combine_pass_a_b
from training.sound_tape import line_tape, tape_overlap

# Tracks that enter the poetic blend (leave-one-out).
TAPE_BLEND_TRACKS = ("inversion", "demotion", "contour", "syntax", "inline")


def early_fusion_rank(
    seed: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    *,
    sense_weight: float = 0.7,
    sound_weight: float = 0.3,
    sound_weights: Optional[Mapping[str, Any]] = None,
) -> list[tuple[str, float]]:
    """
    Early-fusion foil: one score per candidate from Sense+Sound in a single
    pass (no separate ranked lists, no hop labels). Contrast with
    ``fuse_ranks(rank_by_sense(...), rank_by_sound(...))`` (late).
    """
    import prosody_analyzer

    seed_text = str(seed.get("text") or "")
    seed_id = str(seed.get("id") or "")
    if not seed_text or not candidates:
        return []

    sense_map = dict(
        rank_by_sense(seed_text, candidates, seed_id=seed_id)
    )
    q = prosody_analyzer.analyze_prosody(seed_text)
    out: list[tuple[str, float]] = []
    for c in candidates:
        cid = str(c.get("id") or "")
        if not cid or cid == seed_id:
            continue
        text = str(c.get("text") or "")
        try:
            sound = float(
                prosody_analyzer.phonetic_similarity(
                    q,
                    text,
                    poetic=True,
                    sound_weights=sound_weights,
                    defer_inline=False,
                )
            )
        except Exception:
            sound = 0.0
        sense = float(sense_map.get(cid, 0.0))
        # Clamp sense to [0,1]-ish for mix (cosine can be negative).
        sense_n = max(0.0, min(1.0, (sense + 1.0) / 2.0))
        score = sense_weight * sense_n + sound_weight * sound
        out.append((cid, score))
    out.sort(key=lambda t: t[1], reverse=True)
    return out


def late_fusion_rank(
    seed: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    *,
    sense_weight: float = 0.7,
    sound_weight: float = 0.3,
    sound_weights: Optional[Mapping[str, Any]] = None,
) -> list[tuple[str, float]]:
    """Product-shaped late fusion: separate Sense and Sound ranks, then merge."""
    seed_text = str(seed.get("text") or "")
    seed_id = str(seed.get("id") or "")
    sense_r = rank_by_sense(seed_text, candidates, seed_id=seed_id)
    sound_r = rank_by_sound(seed, candidates, sound_weights=sound_weights)
    return fuse_ranks(
        sense_r, sound_r, sense_weight=sense_weight, sound_weight=sound_weight
    )


def fusion_contrast_report(
    seed: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    gold_ids: set[str],
    *,
    sound_weights: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """MRR of gold under early vs late fusion (single seed)."""
    early = early_fusion_rank(seed, candidates, sound_weights=sound_weights)
    late = late_fusion_rank(seed, candidates, sound_weights=sound_weights)

    def mrr(ranked: list[tuple[str, float]]) -> float:
        for i, (cid, _) in enumerate(ranked, start=1):
            if cid in gold_ids:
                return 1.0 / i
        return 0.0

    return {
        "early_fusion_MRR": mrr(early),
        "late_fusion_MRR": mrr(late),
        "n_candidates": len(candidates),
        "n_gold": len(gold_ids),
        "note": (
            "Late = separate Sense/Sound ranks then fuse_ranks. "
            "Early = one Sense+Sound score per candidate. "
            "Live Ask does not fuse; this is a diagnostic foil."
        ),
    }


def tape_poetic_with_dropout(
    line_a: Mapping[str, Any],
    line_b: Mapping[str, Any],
    *,
    drop: Optional[str] = None,
) -> dict[str, float]:
    """
    Recompute poetic blend with one track zeroed (leave-one-out).

    ``drop=None`` → full blend. Dropped weight is redistributed over remaining
    tracks so totals stay comparable.
    """
    ta = line_tape(line_a)
    tb = line_tape(line_b)
    parts = tape_overlap(ta, tb, defer_inline=False)
    weights = {
        "inversion": 0.28,
        "demotion": 0.24,
        "contour": 0.16,
        "syntax": 0.16,
        "inline": 0.16,
    }
    if drop:
        if drop not in weights:
            raise ValueError(f"unknown tape track: {drop}")
        weights[drop] = 0.0
        total = sum(weights.values()) or 1.0
        weights = {k: v / total for k, v in weights.items()}
    poetic = sum(weights[k] * float(parts.get(k) or 0.0) for k in weights)
    out = {k: float(parts.get(k) or 0.0) for k in TAPE_BLEND_TRACKS}
    out["poetic"] = round(float(poetic), 4)
    out["dropped"] = drop or ""
    return out


def tape_leave_one_out_report(
    line_a: Mapping[str, Any],
    line_b: Mapping[str, Any],
) -> dict[str, Any]:
    """Full poetic vs each track dropped — which layers do work on this pair."""
    full = tape_poetic_with_dropout(line_a, line_b, drop=None)
    ablations = {
        track: tape_poetic_with_dropout(line_a, line_b, drop=track)
        for track in TAPE_BLEND_TRACKS
    }
    deltas = {
        track: round(full["poetic"] - ablations[track]["poetic"], 4)
        for track in TAPE_BLEND_TRACKS
    }
    return {
        "full_poetic": full["poetic"],
        "delta_if_drop": deltas,
        "note": (
            "Positive delta ⇒ that track was carrying poetic score on this pair. "
            "Report-only; live Explore keeps all tracks."
        ),
    }


def pass_ab_sensitivity_report(
    seed_text: str,
    survivors: Sequence[Mapping[str, Any]],
    gold_id: str,
    *,
    betas: Sequence[float] = (0.0, 0.25, 0.5, 1.0),
) -> dict[str, Any]:
    """
    How Pass B inline weight moves gold rank among Pass A survivors.

    ``beta=0`` → frame only; ``beta=PASS_B_INLINE_WEIGHT`` → live default (0.25);
    ``beta=1`` → inline-only reorder (diagnostic extreme).
    """
    from training.scansion import inline_sound_score

    rows = []
    for r in survivors:
        text = str(r.get("text") or "")
        score_a = float(r.get("similarity") or r.get("pass_a") or 0.0)
        try:
            inline = float(inline_sound_score(seed_text, text))
        except Exception:
            inline = 0.0
        rows.append(
            {
                "id": str(r.get("id") or ""),
                "pass_a": score_a,
                "inline": inline,
            }
        )

    by_beta: dict[str, Any] = {}
    for beta in betas:
        ranked = sorted(
            rows,
            key=lambda x: combine_pass_a_b(x["pass_a"], x["inline"], beta=float(beta)),
            reverse=True,
        )
        rank = next(
            (i for i, x in enumerate(ranked, start=1) if x["id"] == gold_id),
            None,
        )
        by_beta[str(beta)] = {
            "gold_rank": rank,
            "top_id": ranked[0]["id"] if ranked else None,
        }

    return {
        "live_beta": PASS_B_INLINE_WEIGHT,
        "by_beta": by_beta,
        "n_survivors": len(rows),
        "note": (
            "Order/weight sensitivity for frame-then-inline. "
            "Does not change live Pass B beta."
        ),
    }


# ---------------------------------------------------------------------------
# Essay on Criticism — author-labeled rhythm micro-set (variation layer control)
# ---------------------------------------------------------------------------

EOC_VARIATION_CASES: list[dict[str, Any]] = [
    {
        "id": "eoc_ten_low_words",
        "source": "Pope, An Essay on Criticism",
        "text": "And ten low words oft creep in one dull line",
        "author_account": "monosyllabic drag — ten low words creep",
        "feet": [
            {"position": i, "foot_type": "iamb", "substitution": False}
            for i in range(1, 6)
        ],
        "expect": "slow_or_heavy",
        "note": "Author labels the sound effect; use as variation-layer control.",
    },
    {
        "id": "eoc_ajax_labours",
        "source": "Pope, An Essay on Criticism",
        "text": "When Ajax strives some rock's vast weight to throw",
        "author_account": "line labours; words move slow (Ajax / rock)",
        "feet": [
            {"position": 1, "foot_type": "iamb", "substitution": False},
            {"position": 2, "foot_type": "spondee", "substitution": True},
            {"position": 3, "foot_type": "iamb", "substitution": False},
            {"position": 4, "foot_type": "spondee", "substitution": True},
            {"position": 5, "foot_type": "iamb", "substitution": False},
        ],
        "expect": "shared_break_with_peer",
        "note": "Spondees mark strain; pair with following labour line in quizzes.",
    },
    {
        "id": "eoc_ajax_peer",
        "source": "Pope, An Essay on Criticism",
        "text": "The line too labours, and the words move slow",
        "author_account": "explicit labour / slow — peer to Ajax line",
        # Shared spondees with Ajax (feet 2 & 4) so inversion overlap is the control signal.
        "feet": [
            {"position": 1, "foot_type": "iamb", "substitution": False},
            {"position": 2, "foot_type": "spondee", "substitution": True},
            {"position": 3, "foot_type": "iamb", "substitution": False},
            {"position": 4, "foot_type": "spondee", "substitution": True},
            {"position": 5, "foot_type": "iamb", "substitution": False},
        ],
        "expect": "shared_break_with_ajax",
        "note": "Control peer for Ajax; shared unusual feet should outrank a bland iamb line.",
    },
    {
        "id": "eoc_control_smooth",
        "source": "Pope, An Essay on Criticism (control)",
        "text": "True ease in writing comes from art, not chance",
        "author_account": "smooth couplet control (not the drag examples)",
        "feet": [
            {"position": i, "foot_type": "iamb", "substitution": False}
            for i in range(1, 6)
        ],
        "expect": "regular_iamb",
        "note": "Negative control: should not share Ajax/labour breaks.",
    },
]


def eoc_lines_as_records() -> list[dict[str, Any]]:
    """Desk-shaped line records for EoC micro-set."""
    out = []
    for case in EOC_VARIATION_CASES:
        out.append(
            {
                "record_type": "line",
                "id": case["id"],
                "poem_id": "pope_eoc_micro",
                "text": case["text"],
                "meter": "iambic",
                "feet": case["feet"],
                "author_account": case.get("author_account"),
                "expect": case.get("expect"),
            }
        )
    return out


def eoc_variation_layer_report() -> dict[str, Any]:
    """
    Control check: Ajax↔labour share more inversion than Ajax↔smooth control.
    """
    by_id = {r["id"]: r for r in eoc_lines_as_records()}
    ajax = by_id["eoc_ajax_labours"]
    peer = by_id["eoc_ajax_peer"]
    smooth = by_id["eoc_control_smooth"]
    ov_peer = tape_overlap(line_tape(ajax), line_tape(peer))
    ov_smooth = tape_overlap(line_tape(ajax), line_tape(smooth))
    return {
        "ajax_peer_inversion": ov_peer.get("inversion"),
        "ajax_smooth_inversion": ov_smooth.get("inversion"),
        "peer_beats_smooth": float(ov_peer.get("inversion") or 0)
        > float(ov_smooth.get("inversion") or 0),
        "cases": [
            {"id": c["id"], "text": c["text"], "expect": c["expect"]}
            for c in EOC_VARIATION_CASES
        ],
        "note": (
            "Author-labeled Essay on Criticism rhythm cases as variation-layer "
            "control. Headline claim remains late merge / path composition; "
            "layer quality is this control, not the merge proof."
        ),
    }
