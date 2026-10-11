"""Desk JSONL heal: 0-based spans → 1-based; bare link ids uniquified."""

from training.desk_jsonl import heal_desk_records


def test_lifts_zero_based_and_rewrites_ids():
    records = [
        {
            "record_type": "line",
            "id": "pope_rol_l001",
            "poem_id": "pope_rol",
            "words": [
                {"raw": "What", "syllables": ["What"]},
                {"raw": "dire", "syllables": ["dire"]},
                {"raw": "offence", "syllables": ["of", "fence"]},
            ],
        },
        {
            "record_type": "line",
            "id": "pope_rol_l002",
            "poem_id": "pope_rol",
            "words": [
                {"raw": "From", "syllables": ["From"]},
                {"raw": "amorous", "syllables": ["am", "o", "rous"]},
            ],
        },
        {
            "record_type": "link",
            "id": "link_003",
            "type": "consonance",
            "spans": [
                {"line_id": "pope_rol_l001", "position": 0, "sound": "d"},
                {"line_id": "pope_rol_l002", "position": 1, "sound": "d"},
            ],
        },
        {
            "record_type": "link",
            "id": "link_003",
            "type": "assonance",
            "spans": [
                {"line_id": "pope_rol_l001", "position": 2, "sound": "e"},
                {"line_id": "pope_rol_l002", "position": 3, "sound": "e"},
            ],
        },
    ]
    healed, stats = heal_desk_records(records)
    assert stats["file_was_0based"] == 1
    assert stats["links_lifted_0based"] == 2
    assert stats["ids_rewritten"] == 2
    assert healed[2]["id"] == "link_pope_rol_003"
    assert healed[2]["spans"][0]["position"] == 1
    assert healed[2]["spans"][1]["position"] == 2
    # second bare link_003 also lifted (file-level 0-based) + deduped id
    assert healed[3]["id"] == "link_pope_rol_003__2"
    assert healed[3]["spans"][0]["position"] == 3
    assert healed[3]["spans"][1]["position"] == 4


def test_clamps_overshoot():
    records = [
        {
            "record_type": "line",
            "id": "x_l1",
            "poem_id": "x",
            "words": [{"raw": "Hi", "syllables": ["Hi"]}],
        },
        {
            "record_type": "link",
            "id": "link_enj_x_l1",
            "type": "enjambment",
            "spans": [
                {"line_id": "x_l1", "position": 9, "sound": None},
            ],
        },
    ]
    healed, stats = heal_desk_records(records)
    assert healed[1]["spans"][0]["position"] == 1
    assert stats["spans_clamped"] == 1
    assert healed[1]["id"] == "link_enj_x_l1"
