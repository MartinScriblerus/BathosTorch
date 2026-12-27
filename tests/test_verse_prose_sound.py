"""Verse → Prose Sound: keep end-rhyme phones in texture; record the winning colon."""

from __future__ import annotations

import scriblerus_sound


SEED = (
    "The current swept the vessel along,\n"
    "The tide was rising strong,"
)
SEED_LINES = [line.strip() for line in SEED.splitlines() if line.strip()]

PROSE_UNITS = [
    "the critic sneered at the assembled crowd;",
    "the vessel rode the current along the rising tide, strong against the shore;",
    "then the town preferred noise and left the hall.",
]


class _EmptyResult:
    def fetchone(self):
        return None


class _EmptyDb:
    def execute(self, *args, **kwargs):
        return _EmptyResult()


def test_verse_to_prose_keeps_end_rhyme_phones_and_zeros_pair_weight():
    reps = scriblerus_sound.cross_genre_texture_representations(SEED)
    assert reps["vowels"].get("AO", 0.0) > 0.0
    assert reps["consonants"].get("NG", 0.0) > 0.0
    assert reps["stressed_vowels"].get("AO", 0.0) > 0.0

    query_vec = scriblerus_sound.cross_genre_query_vector(
        SEED, mask_rhyme_slot=True
    )
    vowel_off = 35
    cons_off = 35 + len(scriblerus_sound._TAPE_VOWEL_KEYS)
    stressed_off = cons_off + len(scriblerus_sound._TAPE_CONS_KEYS)
    ao = scriblerus_sound._TAPE_VOWEL_KEYS.index("AO")
    ng = scriblerus_sound._TAPE_CONS_KEYS.index("NG")
    assert float(query_vec[vowel_off + ao]) > 0.0
    assert float(query_vec[cons_off + ng]) > 0.0
    assert float(query_vec[stressed_off + ao]) > 0.0
    # Structural rhyme-slot stays masked against Prose.
    assert float(query_vec[33]) == 0.0
    assert float(query_vec[34]) == 0.0

    ranker = {
        "weights": {
            "end_rhyme": 0.9,
            "vowel": 0.05,
            "consonance": 0.05,
        }
    }
    masked = scriblerus_sound.mask_boundary_ranker(ranker)
    assert masked is not None
    assert masked["weights"]["end_rhyme"] == 0.0

    tape = scriblerus_sound.window_tape_cosine(
        SEED_LINES,
        PROSE_UNITS[:2],
        keep_line_final_phones=True,
        mask_rhyme_slot=True,
    )
    assert tape > 0.0


def test_prose_hit_records_winning_colon_span():
    ranker = scriblerus_sound.mask_boundary_ranker(
        {
            "weights": {
                "end_rhyme": 0.9,
                "vowel": 0.05,
                "consonance": 0.05,
            }
        }
    )
    picked = scriblerus_sound.winning_prose_colon(
        SEED_LINES,
        PROSE_UNITS,
        sound_ranker=ranker,
    )
    assert picked["colon_span"]
    assert picked["colon_units"]
    assert picked["colon_index"] is not None
    assert "along" in picked["colon_span"] or "strong" in picked["colon_span"]

    long_penalty = scriblerus_sound.colon_length_penalty(20, 80)
    near_penalty = scriblerus_sound.colon_length_penalty(20, 22)
    assert long_penalty < near_penalty

    rows = scriblerus_sound.expand_prose_sound_hits_to_sentences(
        _EmptyDb(),
        [
            {
                "table": "chapter_prose_nodes",
                "id": 1,
                "window_text": " ".join(PROSE_UNITS[:2]),
                "window_units": PROSE_UNITS[:2],
                "match_text": picked["colon_span"],
                "colon_span": picked["colon_span"],
                "colon_units": picked["colon_units"],
                "colon_index": picked["colon_index"],
                "text": " ".join(PROSE_UNITS),
                "similarity": 0.51,
            }
        ],
        take=1,
    )
    assert rows
    hit = rows[0]
    assert hit.get("colon_span")
    assert hit["colon_span"] == picked["colon_span"]
    assert hit.get("match_text") == picked["colon_span"]
    assert hit.get("colon_units")
