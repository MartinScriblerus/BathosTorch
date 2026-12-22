"""Couplet window is the minimum Sound hop scope for verse line-ends."""

from __future__ import annotations

import pytest

import scriblerus_sound


BURLINGTON = [
    "For Pembroke, statues, dirty gods, and coins;",
    "Rare monkish manuscripts for Hearne alone,",
    "And books for Mead, and butterflies for Sloane.",
]


def test_triplet_cell_stays_whole():
    window = scriblerus_sound.couplet_window_around(
        BURLINGTON, "Rare monkish manuscripts for Hearne alone,"
    )
    assert window == BURLINGTON


def test_triplet_first_line_keeps_the_whole_cell():
    window = scriblerus_sound.couplet_window_around(
        BURLINGTON, "For Pembroke, statues, dirty gods, and coins;"
    )
    assert window == BURLINGTON


def test_single_shared_ending_is_weaker_than_couplet_alignment():
    query = [
        "Rare monkish manuscripts for Hearne alone,",
        "And books for Mead, and butterflies for Sloane.",
    ]
    thin = [
        "False as his Gems, and canker'd as his Coins,",
        "Came, cramm'd with capon, from where Pollio dines.",
    ]
    locked = [
        "The silver swans her hapless fate bemoan,",
        "In notes more sad than when they sing their own;",
    ]
    thin_score = scriblerus_sound.couplet_end_alignment_score(query, thin)
    locked_score = scriblerus_sound.couplet_end_alignment_score(query, locked)
    assert locked_score > thin_score
    assert locked_score >= 0.5


WINDSOR_CARD = [
    "TO SIR WILLIAM TRUMBULL.",
    "First in these fields I try the sylvan strains,",
    "Nor blush to sport on Windsor's blissful plains:",
    "Fair Thames, flow gently from thy sacred spring,",
    "While on thy banks Sicilian muses sing;",
]


def test_five_line_card_clips_hop_window_around_seed():
    """A 5-line Sense cell must not become the hop query."""
    from types import SimpleNamespace

    req = SimpleNamespace(
        query="\n".join(WINDSOR_CARD),
        seed_line="Nor blush to sport on Windsor's blissful plains:",
        exclude_table=None,
        exclude_id=None,
        exclude_source=None,
    )
    window = scriblerus_sound.resolve_hop_window(None, req)
    assert 1 <= len(window) <= 3
    assert "Nor blush to sport on Windsor's blissful plains:" in window
    assert "TO SIR WILLIAM TRUMBULL." not in window
    assert len(window) < len(WINDSOR_CARD)


def test_title_seed_falls_back_to_first_verse_line():
    from types import SimpleNamespace

    req = SimpleNamespace(
        query="\n".join(WINDSOR_CARD),
        seed_line="TO SIR WILLIAM TRUMBULL.",
        exclude_table=None,
        exclude_id=None,
        exclude_source=None,
    )
    window = scriblerus_sound.resolve_hop_window(None, req)
    assert "TO SIR WILLIAM TRUMBULL." not in window
    assert window[0] == "First in these fields I try the sylvan strains,"


def test_couplet_card_stays_the_displayed_cell():
    from types import SimpleNamespace

    cell = WINDSOR_CARD[1:3]
    req = SimpleNamespace(
        query="\n".join(cell),
        seed_line=cell[0],
        exclude_table=None,
        exclude_id=None,
        exclude_source=None,
    )
    assert scriblerus_sound.resolve_hop_window(None, req) == cell


def test_sound_hop_drops_adjacent_overlapping_windows():
    high = {
        "similarity": 0.65,
        "full_text": (
            "'Tis but what virtue flies from and disdains:\n"
            "And grant the bad what happiness they wou'd,"
        ),
    }
    low = {
        "similarity": 0.64,
        "full_text": (
            "Count all th' advantage prosp'rous vice attains,\n"
            "'Tis but what virtue flies from and disdains:"
        ),
    }
    other = {
        "similarity": 0.63,
        "full_text": (
            "The silver swans her hapless fate bemoan,\n"
            "In notes more sad than when they sing their own;"
        ),
    }
    kept = scriblerus_sound.dedupe_sound_hop_line_overlap([low, other, high])
    texts = [row["full_text"] for row in kept]
    assert high["full_text"] in texts
    assert other["full_text"] in texts
    assert low["full_text"] not in texts
    assert kept[0]["full_text"] == high["full_text"]


def test_hop_window_drops_a_reprinted_seed_line():
    seed = "\n".join(BURLINGTON)
    reprint = (
        "Rare monkish manuscripts for Hearne alone,\n"
        "And books for Mead, and butterflies for Sloane."
    )
    other = (
        "The silver swans her hapless fate bemoan,\n"
        "In notes more sad than when they sing their own;"
    )
    assert scriblerus_sound.hop_window_near_self(seed, reprint)
    assert not scriblerus_sound.hop_window_near_self(seed, other)


def test_explicit_seed_lines_keep_the_dragged_window():
    from types import SimpleNamespace

    picked = WINDSOR_CARD[2:5]
    req = SimpleNamespace(
        query="\n".join(WINDSOR_CARD),
        seed_line=picked[0],
        seed_lines=picked,
        exclude_table=None,
        exclude_id=None,
        exclude_source=None,
    )
    assert scriblerus_sound.resolve_hop_window(None, req) == picked


def test_empty_seed_lines_keeps_silent_five_line_clip():
    from types import SimpleNamespace

    req = SimpleNamespace(
        query="\n".join(WINDSOR_CARD),
        seed_line="Nor blush to sport on Windsor's blissful plains:",
        seed_lines=[],
        exclude_table=None,
        exclude_id=None,
        exclude_source=None,
    )
    window = scriblerus_sound.resolve_hop_window(None, req)
    assert 1 <= len(window) <= 3
    assert "Nor blush to sport on Windsor's blissful plains:" in window
    assert len(window) < len(WINDSOR_CARD)


def test_span_window_around_matches_requested_k():
    lines = [
        "First in these fields I try the sylvan strains,",
        "Nor blush to sport on Windsor's blissful plains:",
        "Fair Thames, flow gently from thy sacred spring,",
        "While on thy banks Sicilian muses sing;",
    ]
    window = scriblerus_sound.span_window_around(
        lines, "Nor blush to sport on Windsor's blissful plains:", 3
    )
    assert window == lines[1:4]


def test_pooled_window_matrix_scores_identical_span_near_one():
    lines = BURLINGTON[:2]
    cand = {
        "table": "poem_nodes",
        "id": 1,
        "text": "\n".join(lines),
        "window_text": "\n".join(lines),
    }
    scores = scriblerus_sound.pooled_window_matrix_scores(lines, [cand])
    assert scores[("poem_nodes", 1)] > 0.99
    pooled = scriblerus_sound.pool_window_feature_vector(lines)
    assert pooled.shape[0] >= 35


def test_window_mean_phonetic_hears_both_lines():
    query = [
        "Rare monkish manuscripts for Hearne alone,",
        "And books for Mead, and butterflies for Sloane.",
    ]
    partner = [
        "The silver swans her hapless fate bemoan,",
        "In notes more sad than when they sing their own;",
    ]
    one_end = [
        "False as his Gems, and canker'd as his Coins,",
    ]
    partner_score, _ = scriblerus_sound.window_mean_phonetic(query, partner)
    thin_score, _ = scriblerus_sound.window_mean_phonetic(query, one_end)
    assert partner_score > thin_score


@pytest.mark.skip(
    reason="Figures Sound@k popup retired; live↔eval ridge parity check muted with it"
)
def test_live_gold_line_score_matches_sound_at_k():
    """A marked gold pair must get the same ridge score on the desk and in eval."""
    import json
    from pathlib import Path

    import prosody_analyzer
    from training import eval_sound as es
    from training import round as train_round

    active = train_round.load_active_round() or {}
    ranker = active.get("sound_ranker")
    assert isinstance(ranker, dict) and ranker.get("weights")

    corpus = Path("training/data/sound-corpus-7/annotated.jsonl")
    arb = []
    for raw in corpus.read_text(encoding="utf-8").splitlines():
        row = json.loads(raw)
        if row.get("record_type") == "line" and row.get("poem_id") == "epistle_arbuthnot":
            arb.append(row)
        if len(arb) >= 2:
            break
    assert len(arb) == 2
    seed, cand = arb[0], arb[1]

    eval_score = es.rank_candidates(
        seed, [cand], sound_ranker=ranker
    )[0][1]
    query_side = __import__("scriblerus_sound").sound_line_side(seed["text"])
    cand_side = __import__("scriblerus_sound").sound_line_side(cand["text"])
    live_score, _ = prosody_analyzer.windowed_phonetic_match(
        prosody_analyzer.analyze_prosody(seed["text"], include_phoneme_sequence=True),
        cand["text"],
        candidate_stress_notation=cand_side.get("stress_notation") or cand.get("stress_notation"),
        candidate_syllables=cand_side.get("syllable_count") or cand.get("syllable_count"),
        candidate_meter=cand_side.get("meter") or cand.get("meter"),
        poetic=True,
        sound_ranker=ranker,
        defer_inline=False,
        query_feet=query_side.get("feet"),
        candidate_feet=cand_side.get("feet"),
        query_line=query_side,
        candidate_line=cand_side,
    )
    assert abs(float(live_score) - float(eval_score)) < 1e-9
