"""Named rhyme kinds + backfill: do not overwrite; classify known pairs."""

from __future__ import annotations

from training.rhyme_kinds import (
    SOUND_LINK_TYPES_RHYME,
    apply_to_records,
    classify_end_words,
    propose_for_records,
)


def test_identical_same_word():
    hit = classify_end_words("light", "light")
    assert hit and hit["kind"] == "identical_rhyme"
    assert hit["confidence"] == "high"


def test_identical_homophone():
    hit = classify_end_words("sea", "see")
    assert hit and hit["kind"] == "identical_rhyme"


def test_eye_love_move():
    hit = classify_end_words("love", "move")
    assert hit and hit["kind"] == "eye_rhyme"
    assert hit["confidence"] == "medium"


def test_perfect_masculine_stays_end_rhyme():
    assert classify_end_words("chance", "dance") is None


def test_feminine_motion_ocean():
    hit = classify_end_words("motion", "ocean")
    assert hit and hit["kind"] == "feminine_rhyme"
    assert hit["confidence"] == "high"


def test_semi_end_ending():
    hit = classify_end_words("end", "ending")
    assert hit and hit["kind"] == "semi_rhyme"


def test_slant_not_visual():
    # prove/good share neither a 3-letter spelling rhyme nor a full CMU rhyme
    hit = classify_end_words("home", "bone")
    assert hit and hit["kind"] == "slant_rhyme"


def test_apply_keeps_original_type_and_writes_new_kind():
    recs = [
        {
            "record_type": "line",
            "id": "a",
            "poem_id": "p",
            "text": "To err is human, to forgive divine.",
            "feet": [{"position": 1, "foot_type": "iamb"}],
        },
        {
            "record_type": "line",
            "id": "b",
            "poem_id": "p",
            "text": "The last word here is also divine.",
            "feet": [{"position": 1, "foot_type": "iamb"}],
        },
        {
            "record_type": "link",
            "id": "link_1",
            "type": "end_rhyme",
            "spans": [{"line_id": "a"}, {"line_id": "b"}],
        },
    ]
    new, summary = apply_to_records(recs)
    link = next(r for r in new if r.get("record_type") == "link")
    assert link["type"] == "identical_rhyme"
    assert link["type_was"] == "end_rhyme"
    assert summary["n_applied"] >= 1


def test_apply_feminine_ending_from_hypermetric_foot():
    recs = [
        {
            "record_type": "line",
            "id": "a",
            "poem_id": "p",
            "text": "A line that ends in motion,",
            "feet": [
                {"position": 1, "foot_type": "iamb"},
                {"position": 2, "foot_type": "hypermetric", "hypermetric": True},
            ],
            "phenomena": [],
        }
    ]
    new, summary = apply_to_records(recs)
    phen = new[0]["phenomena"]
    assert any(p.get("type") == "feminine_ending" for p in phen)
    assert summary["n_feminine_ending"] == 1


def test_propose_skips_already_named_kinds():
    recs = [
        {
            "record_type": "line",
            "id": "a",
            "text": "love",
        },
        {
            "record_type": "line",
            "id": "b",
            "text": "move",
        },
        {
            "record_type": "link",
            "id": "l1",
            "type": "eye_rhyme",
            "spans": [{"line_id": "a"}, {"line_id": "b"}],
        },
    ]
    assert propose_for_records(recs) == []


def test_sound_rhyme_set_includes_new_kinds():
    for t in (
        "eye_rhyme",
        "identical_rhyme",
        "slant_rhyme",
        "feminine_rhyme",
        "semi_rhyme",
        "end_rhyme",
        "echo",
    ):
        assert t in SOUND_LINK_TYPES_RHYME
