"""Pass A (frame) then Pass B (in-line chime as evidence among survivors).

Frame first: end-rhyme, meter/tape, distinctive phones admit candidates.
In-line second: assonance / consonance / internal re-rank only inside
that neighborhood — they do not open the door.
"""

from __future__ import annotations

from typing import Any, Mapping, MutableMapping, Optional, Sequence

# Share of final Explore score from in-line evidence (Pass B).
# 0.25: round start toward verse↔prose (in-line is the portable bridge).
PASS_B_INLINE_WEIGHT = 0.25


def combine_pass_a_b(
    score_a: float,
    inline: float,
    *,
    beta: float = PASS_B_INLINE_WEIGHT,
) -> float:
    """Blend frame score with in-line evidence. Inline cannot invent admissions."""
    b = max(0.0, min(1.0, float(beta)))
    return float((1.0 - b) * float(score_a) + b * float(inline or 0.0))


def apply_inline_pass_b(
    rows: Sequence[MutableMapping[str, Any]],
    seed_text: str,
    *,
    beta: float = PASS_B_INLINE_WEIGHT,
    score_key: str = "similarity",
    pass_a_key: str = "_pass_a",
    inline_key: str = "_inline",
) -> list[MutableMapping[str, Any]]:
    """
    Re-rank Pass A survivors by mid-line chime evidence.

    Expects each row already filtered by the Pass A floor. Computes whole-line
    ``inline_sound_score`` (Club lines lack desk spans). Desk-span scoring
    stays in Calibrate exams via ``span_inline_score``.
    """
    if not rows:
        return []
    try:
        from training.scansion import inline_sound_score
    except Exception:
        return list(rows)

    seed = str(seed_text or "")
    out: list[MutableMapping[str, Any]] = []
    for r in rows:
        score_a = float(r.get(score_key) or 0.0)
        text = str(r.get("text") or r.get("match_text") or "")
        try:
            inline = float(inline_sound_score(seed, text)) if seed and text else 0.0
        except Exception:
            inline = 0.0
        r[pass_a_key] = round(score_a, 4)
        r[inline_key] = round(inline, 4)
        r[score_key] = round(combine_pass_a_b(score_a, inline, beta=beta), 4)
        out.append(r)
    out.sort(key=lambda x: float(x.get(score_key) or 0), reverse=True)
    return out
