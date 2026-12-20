"""Desk line stress marks consonance and assonance as phoneme sequences."""

from __future__ import annotations

import json
from pathlib import Path

import prosody_analyzer

ROOT = Path(__file__).resolve().parent
ANNOTATED = ROOT / "data" / "sound-corpus-7" / "annotated.jsonl"


def _gold_line(line_id: str) -> dict:
    for raw in ANNOTATED.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        row = json.loads(raw)
        if row.get("id") == line_id:
            return row
    raise AssertionError(f"missing gold line {line_id}")


def test_desk_feet_mark_spondee_phones_in_order():
    line = _gold_line("addison_campaign_l005")
    bits = prosody_analyzer.line_stress_bits(line["text"], line=line, feet=line["feet"])
    seq = prosody_analyzer.line_stress_phone_sequences(
        line["text"], line=line, feet=line["feet"], meter=line.get("meter")
    )
    assert bits[:4] == [1, 1, 1, 1]
    assert len(bits) == 10
    # Spondee opening: Accept / Great are both stressed, so the sequence
    # keeps those consonants in line order.
    assert seq["consonants"][:4] == ["K", "S", "P", "T"]
    assert seq["vowels"][:3] == ["AE", "EH", "EY"]


def test_pair_side_without_words_still_uses_desk_syllables():
    line = _gold_line("addison_campaign_l005")
    side = {
        "id": line["id"],
        "text": line["text"],
        "feet": line["feet"],
        "meter": line.get("meter"),
    }
    full = prosody_analyzer.line_stress_phone_sequences(
        line["text"], line=line, feet=line["feet"]
    )
    bare = prosody_analyzer.line_stress_phone_sequences(
        side["text"], line=side, feet=side["feet"]
    )
    assert bare == full
    assert bare["consonants"]


def test_line_stress_sequence_is_order_sensitive():
    left = ["S", "L", "V", "SH", "N"]
    same = ["S", "L", "V", "SH", "N"]
    reversed_seq = list(reversed(left))
    assert prosody_analyzer.phone_sequence_score(left, same) == 1.0
    assert prosody_analyzer.phone_sequence_score(left, reversed_seq) < 1.0


def test_line_channels_are_returned_and_live_keys_stay_v4():
    from training.sound_ranker import FEATURE_KEYS

    line = _gold_line("addison_campaign_l005")
    analysis = prosody_analyzer.analyze_prosody(
        line["text"], include_phoneme_sequence=True
    )
    parts = prosody_analyzer.phonetic_similarity(
        analysis,
        line["text"],
        poetic=True,
        query_feet=line.get("feet"),
        candidate_feet=line.get("feet"),
        query_line=line,
        candidate_line=line,
        return_parts=True,
    )
    assert parts["line_consonance"] == 1.0
    assert parts["line_assonance"] == 1.0
    assert "line_consonance" not in FEATURE_KEYS
    assert "stressed_onset_seq" not in FEATURE_KEYS
    assert FEATURE_KEYS[1] == "consonance"
