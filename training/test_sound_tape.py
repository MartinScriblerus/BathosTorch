"""Sound tape: shared variation, demotions, inversion exam."""

from __future__ import annotations

from training.sound_tape import (
    intensity_exam,
    inversion_exam,
    line_tape,
    tape_overlap,
    tension_boxes,
)
from training.test_scansion import _feet, _line


def test_shared_trochee_outweighs_two_regular_iambs():
    a = _line("p1", "pope", "True ease in writing comes from art, not chance", _feet("trochee", "iamb", "iamb"))
    b = _line("p2", "pope", "As those move easiest who have learned to dance", _feet("trochee", "iamb", "iamb"))
    c = _line("p3", "pope", "A little learning is a dangerous thing", _feet("iamb", "iamb", "iamb"))
    ta, tb, tc = line_tape(a), line_tape(b), line_tape(c)
    assert tape_overlap(ta, tb)["inversion"] > 0.5
    assert tape_overlap(ta, tc)["inversion"] < tape_overlap(ta, tb)["inversion"]


def test_desk_spondee_is_a_break_not_a_demotion():
    ln = _line(
        "p1",
        "pope",
        "dummy",
        _feet("iamb", "spondee", "iamb"),
    )
    tape = line_tape(ln)
    assert tape["breaks"].get(2) == "spondee"
    assert 2 not in tape["demotions"]


def test_tension_boxes_are_tape_evidence_not_irony_gloss():
    boxes = tension_boxes(
        {"inversion": 0.6, "demotion": 0, "contour": 0, "syntax": 0, "inline": 0},
        sound_role="echo_contrary",
        sound_score=0.7,
    )
    assert "shared_break" in boxes
    assert "cadence_against_sense" not in boxes


def test_last_word_arch_is_chime_crest_not_nuance():
    a = _line(
        "p1",
        "pope",
        "True ease in writing comes from art, not chance",
        _feet("iamb", "iamb", "iamb", "iamb", "iamb"),
    )
    b = _line(
        "p2",
        "pope",
        "As those move easiest who have learned to dance",
        _feet("iamb", "iamb", "iamb", "iamb", "iamb"),
    )
    n = len(a["text"].split())
    a["contour"] = {"type": "arch", "value": "arch", "peak_word": n - 1}
    b["contour"] = {"type": "arch", "value": "arch", "peak_word": len(b["text"].split()) - 1}
    ov = tape_overlap(line_tape(a), line_tape(b))
    assert ov["chime_crest"] == 1.0
    assert ov["contour"] == 0.0
    boxes = tension_boxes(ov)
    assert "chime_stomps_line" in boxes
    assert "shared_crest" not in boxes


def test_falling_is_line_nuance_even_when_the_couplet_chimes():
    a = _line("p1", "pope", "True ease in writing comes from art, not chance", _feet("iamb", "iamb", "iamb"))
    b = _line("p2", "pope", "As those move easiest who have learned to dance", _feet("iamb", "iamb", "iamb"))
    a["contour"] = {"type": "whole", "value": "falling", "chime_aligned": True}
    b["contour"] = {"type": "whole", "value": "falling", "chime_aligned": True}
    ov = tape_overlap(line_tape(a), line_tape(b))
    assert ov["contour"] >= 0.45
    assert "shared_crest" in tension_boxes(ov)


def test_punctuated_is_multihot_with_falling():
    ln = _line("p1", "pope", "Die, and endow a college or a cat", _feet("iamb", "iamb", "iamb"))
    ln["contour"] = {"type": "whole", "value": "falling", "punctuated": True}
    flags = set(line_tape(ln)["contour_flags"])
    assert flags == {"falling", "punctuated"}


def test_inversion_exam_finds_same_poem_peer():
    recs = [
        _line("a1", "pope", "True ease in writing comes from art, not chance", _feet("trochee", "iamb", "iamb", "iamb", "iamb")),
        _line("a2", "pope", "As those move easiest who have learned to dance", _feet("trochee", "iamb", "iamb", "iamb", "iamb")),
        _line("a3", "pope", "A little learning is a dangerous thing", _feet("iamb", "iamb", "iamb", "iamb", "iamb")),
    ]
    report = inversion_exam(recs)
    assert report["available"]
    assert report["n_queries"] >= 1
    assert report["partner_first"] == 1.0


def test_intensity_exam_inventory_and_shared_crest():
    a = _line("a1", "pope", "True ease in writing comes from art, not chance", _feet("iamb", "iamb", "iamb"))
    b = _line("a2", "pope", "As those move easiest who have learned to dance", _feet("iamb", "iamb", "iamb"))
    c = _line("a3", "pope", "A little learning is a dangerous thing", _feet("iamb", "iamb", "iamb"))
    a["contour"] = {"type": "whole", "value": "falling"}
    b["contour"] = {"type": "whole", "value": "falling"}
    n = len(c["text"].split())
    c["contour"] = {"type": "arch", "value": "arch", "peak_word": n - 1}
    report = intensity_exam([a, b, c])
    assert report["available"]
    assert report["falling"] == 2
    assert report["chime_crest"] == 1
    assert report["n_queries"] >= 1
    assert report["partner_first"] == 1.0


def test_intensity_exam_hides_when_unmarked():
    recs = [
        _line("a1", "pope", "True ease in writing comes from art, not chance", _feet("iamb", "iamb")),
        _line("a2", "pope", "As those move easiest who have learned to dance", _feet("iamb", "iamb")),
    ]
    report = intensity_exam(recs)
    assert not report["available"]
