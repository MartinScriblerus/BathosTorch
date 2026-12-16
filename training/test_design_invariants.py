"""
Design invariants — product rules under test.

We do not attribute CMU blends or Save-mix weights to any theorist.
These tests lock Club Sound/Sense behaviors: several representations,
default meter that does not count as kinship, frame-then-inline ranking,
path-level hops instead of one fused score.

See TOOL_METHODS.md § Design rhetoric / Design validation.
"""

from __future__ import annotations

import prosody_analyzer
from training.dual_space import (
    IRONIC_SOUND_MIN,
    ORPHAN_SOUND_MAX,
    classify_hop,
    classify_sense_hit_sound,
)
from training.sound_passes import apply_inline_pass_b, combine_pass_a_b
from training.sound_tape import line_tape, poetic_similarity, tape_overlap
from training.test_scansion import _feet, _line


# ---------------------------------------------------------------------------
# Several representations / no fused rank
# ---------------------------------------------------------------------------


def test_sense_hit_sound_labels_are_named_joins_not_one_score():
    """Path layer: lock + similar → echo_fit; lock + orthogonal → bridge."""
    role_fit, _ = classify_sense_hit_sound(
        relation="similar", sense_to_ask=0.7, sound_score=0.7
    )
    role_bridge, _ = classify_sense_hit_sound(
        relation="orthogonal", sense_to_ask=0.05, sound_score=0.7
    )
    role_mute, _ = classify_sense_hit_sound(
        relation="similar", sense_to_ask=0.7, sound_score=0.2
    )
    assert role_fit == "echo_fit"
    assert role_bridge == "bridge_out"
    assert role_mute == "sense_only"
    assert role_fit != role_bridge


def test_motif_keyword_ask_skips_sound_probe():
    """Short Motif Asks are Sense probes — no Ask↔hit phonetic theater."""
    from training.dual_space import ask_supports_sound_probe

    assert ask_supports_sound_probe("wit") is False
    assert ask_supports_sound_probe("dunce") is False
    role, _ = classify_sense_hit_sound(
        relation="opposite",
        sense_to_ask=-0.1,
        sound_score=0.9,
        sound_probe=False,
    )
    assert role == "sense_only"
    assert ask_supports_sound_probe(
        "How Laurus lay inspir'd beside a sink,"
    )


def test_strong_sound_weak_sense_is_not_echo_similar():
    """Strong Sound + distant Sense is a named hop, not fused 'similarity'."""
    v = classify_hop(
        sense_to_ask=0.05,
        sense_to_seed=0.05,
        sound_score=IRONIC_SOUND_MIN + 0.05,
    )
    assert v in {"echo_contrary", "echo_contradictory", "ironic_sound"}
    assert v != "echo_similar"


# ---------------------------------------------------------------------------
# Default meter fades; marked differences remain
# ---------------------------------------------------------------------------


def test_two_unmarked_regular_iambs_share_no_unusual_rhythm():
    """'Both iambic' is not a variation hit — inversion stays empty."""
    a = _line(
        "a1",
        "demo",
        "True ease in writing comes from art, not chance",
        _feet("iamb", "iamb", "iamb", "iamb", "iamb"),
    )
    b = _line(
        "a2",
        "demo",
        "As those move easiest who have learned to dance",
        _feet("iamb", "iamb", "iamb", "iamb", "iamb"),
    )
    ov = tape_overlap(line_tape(a), line_tape(b))
    assert ov["inversion"] == 0.0


def test_shared_first_foot_trochee_is_a_variation_hit():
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
    c = _line(
        "a3",
        "demo",
        "A little learning is a dangerous thing indeed",
        _feet("iamb", "iamb", "iamb", "iamb", "iamb"),
    )
    ov_ab = tape_overlap(line_tape(a), line_tape(b))
    ov_ac = tape_overlap(line_tape(a), line_tape(c))
    assert ov_ab["inversion"] > 0.5
    assert ov_ab["inversion"] > ov_ac["inversion"]


# ---------------------------------------------------------------------------
# Pass A (frame) then Pass B (in-line evidence)
# ---------------------------------------------------------------------------


def test_pass_a_hears_near_rhyme_and_assonance():
    """A shared coda or a shared vowel is frame evidence, including inside the line."""
    q = prosody_analyzer.analyze_prosody("Bright pride brings broken fear")
    soft = "Soft easy air along the quiet moon"
    parts = prosody_analyzer.phonetic_similarity(
        q, soft, poetic=True, defer_inline=True, return_parts=True
    )
    assert parts.get("defer_inline") is True
    assert "inline_sound" in parts
    # air / fear share the coda R. That is a near rhyme, so the frame hears it.
    assert prosody_analyzer.rhyme_grade(
        prosody_analyzer.get_rhyme_phones("air"),
        prosody_analyzer.get_rhyme_phones("fear"),
    ) == prosody_analyzer.NEAR_RHYME_GRADE


def test_pass_b_reorders_survivors_but_does_not_add_rows():
    """In-line evidence reshuffles only the Pass A neighborhood."""
    seed = "Bright pride brings broken brass"
    survivors = [
        {"id": "soft", "text": "Soft moon along the lake tonight", "similarity": 0.70},
        {"id": "bright", "text": "Pride brightens broken proof again", "similarity": 0.55},
    ]
    out = apply_inline_pass_b([dict(r) for r in survivors], seed)
    assert {r["id"] for r in out} == {"soft", "bright"}
    assert all(r.get("_pass_a") is not None for r in out)
    by_id = {r["id"]: r for r in out}
    assert by_id["bright"]["_inline"] >= by_id["soft"]["_inline"] - 1e-6
    assert combine_pass_a_b(0.80, 0.10) > combine_pass_a_b(0.40, 0.90)


def test_pass_a_poetic_similarity_ignores_inline_slot():
    """Tape Pass A keeps computing inline for later use but blends frame tracks."""
    a = "Bright pride brings fear"
    b = "Soft moon along lake"
    full = poetic_similarity(a, b, defer_inline=False)
    deferred = poetic_similarity(a, b, defer_inline=True)
    assert 0.0 <= deferred <= 1.0
    assert 0.0 <= full <= 1.0
    ov = tape_overlap(
        line_tape(text=a, meter="iambic"),
        line_tape(text=b, meter="iambic"),
        defer_inline=True,
    )
    assert ov.get("defer_inline") == 1.0
    assert "inline" in ov


# ---------------------------------------------------------------------------
# Hop thresholds stay explicit
# ---------------------------------------------------------------------------


def test_sound_lock_threshold_is_stricter_than_orphan_ceiling():
    assert IRONIC_SOUND_MIN > ORPHAN_SOUND_MAX
