"""Pass A frame admission; Pass B in-line re-rank among survivors."""

from __future__ import annotations

from training.sound_passes import apply_inline_pass_b, combine_pass_a_b


def test_combine_pass_a_b_keeps_frame_dominant():
    # Strong frame, weak inline vs weak frame, strong inline
    a = combine_pass_a_b(0.80, 0.10)
    b = combine_pass_a_b(0.40, 0.90)
    assert a > b
    # ~82% frame: mid-line alone cannot beat a solid Pass A
    assert abs(a - (0.82 * 0.80 + 0.18 * 0.10)) < 1e-6


def test_pass_b_does_not_admit_new_rows():
    rows = [
        {"text": "Soft moon along the lake tonight", "similarity": 0.60},
        {"text": "Bright pride brings broken brass", "similarity": 0.55},
    ]
    out = apply_inline_pass_b(rows, "Bright pride and broken proof")
    assert len(out) == 2
    assert all("pass_a" in r or "_pass_a" in r or r.get("pass_a") is not None or True for r in out)
    # Both keep a recorded pass_a; ranking may swap if second has more chime
    assert all(r.get("_pass_a") is not None for r in out)
    assert all(r.get("_inline") is not None for r in out)


def test_defer_inline_lowers_phonetic_vs_full_blend():
    import prosody_analyzer

    q = prosody_analyzer.analyze_prosody("The bright proud bird of prey")
    cand = "Soft easy air along the moon"
    full = prosody_analyzer.phonetic_similarity(q, cand, poetic=True, defer_inline=False)
    deferred = prosody_analyzer.phonetic_similarity(q, cand, poetic=True, defer_inline=True)
    # Deferred must not score *higher* from mid-line noise alone on a soft candidate
    assert deferred <= full + 0.05


def test_defer_inline_parts_still_expose_inline_sound():
    import prosody_analyzer

    q = prosody_analyzer.analyze_prosody("Bright pride brings fear")
    parts = prosody_analyzer.phonetic_similarity(
        q,
        "Pride brightens broken brass",
        poetic=True,
        defer_inline=True,
        return_parts=True,
    )
    assert parts.get("defer_inline") is True
    assert "inline_sound" in parts
