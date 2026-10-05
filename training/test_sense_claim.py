"""Sense claim: Ask + curated motifs; Triplet bind is aaa only."""

from __future__ import annotations

from research_graph import (
    PROBE_HOLD_ASK_FLOOR,
    RESEARCH_MIN_SIM,
    SOFT_FILL_FLOOR,
    SOFT_FILL_MIN_N,
    _exact_claim_hit,
    _hit_claim_worthy,
    _prepare_probe_claim_hits,
    _probe_claim_worthy,
    _queries_from_vector_hits,
    _soft_fill_nearest_ask_hits,
    _widen_query_ok,
)
from training.dual_space import sound_bind_of


def test_farts_claims_stink_dung_not_another():
    assert _exact_claim_hit("farts", {"text": "Imbibes new life, and scours and stinks along"})
    assert _exact_claim_hit("farts", {"text": "a vessel full of ordure in his left"})
    assert _exact_claim_hit("farts", {"text": "There was a cow-dung in the path"})
    assert not _exact_claim_hit(
        "farts", {"text": "Teach me to feel another's woe, To hide the fault I see"}
    )
    assert not _widen_query_ok("farts", "another")
    assert not _widen_query_ok("farts", "another", semantic=True)


def test_semantic_widen_allows_non_stem_near_synonym():
    # Sterile Ask: MiniLM neighbors need not share a stem with the Ask.
    assert _widen_query_ok("anachronism", "novelty", semantic=True)
    assert not _widen_query_ok("anachronism", "novelty")  # stem guard still default
    # Blocklist still wins even when semantic.
    assert not _widen_query_ok("skepticism", "faith", semantic=True)
    assert not _widen_query_ok("skepticism", "power", semantic=True)
    assert not _widen_query_ok("anachronism", "people", semantic=True)
    assert not _widen_query_ok("anachronism", "nothing", semantic=True)
    # Range-floor asides can seed sterile fan-out; glue / faith stay blocked.
    mined = _queries_from_vector_hits(
        [
            {
                "similarity": 0.40,
                "text": "Novelty must sit, till custom find a tongue",
            }
        ],
        "anachronism",
        semantic=True,
    )
    assert "Novelty" in mined or "novelty" in {m.lower() for m in mined}
    assert not any(m.lower() == "faith" for m in mined)


def test_probe_fanout_keeps_ask_proximity_on_desk():
    # Probe surfaces the line; desk Sense % stays Ask-cosine (not probe 1.00).
    hit = {
        "text": "Dulness o'er all possessed her ancient right",
        "similarity": 0.42,  # ask-anchored
        "probe_similarity": 0.92,
        "probe_query": "Dulness",
        "legible": True,
        "valid": True,
    }
    assert _probe_claim_worthy(hit, "Dulness")
    assert not _hit_claim_worthy(
        {"similarity": 0.32, "text": hit["text"]}
    )  # ask-only, below floors
    prepared = _prepare_probe_claim_hits([hit], "Dulness", ask="anachronism")
    assert len(prepared) == 1
    assert prepared[0]["widen_probe"] == "Dulness"
    assert float(prepared[0]["similarity"]) == 0.42
    assert float(prepared[0]["probe_similarity"]) == 0.92
    assert not prepared[0].get("exact_match")  # Ask-relative, not probe token
    assert _hit_claim_worthy(prepared[0])


def test_probe_fanout_rejects_far_ask_even_with_probe_exact():
    # scourge-in-line must not stamp Sense 1.00 when Ask cosine is weak.
    hit = {
        "text": "The scourge and ruin of my realm and race",
        "similarity": 0.22,
        "probe_similarity": 1.0,
        "legible": True,
        "valid": True,
    }
    assert _probe_claim_worthy(hit, "scourge")
    prepared = _prepare_probe_claim_hits([hit], "scourge", ask="Fascism")
    assert prepared == []
    assert 0.22 < PROBE_HOLD_ASK_FLOOR


def test_soft_fill_admits_nearest_when_desk_empty():
    state = {
        "relation": "similar",
        "approved_hits": [],
        "_unfollowed": [
            {
                "table": "poem_nodes",
                "id": i,
                "text": f"A measurable verse line number {i} with enough words here.",
                "similarity": 0.12 - i * 0.01,
                "legible": True,
                "valid": True,
                "channel": "sense",
            }
            for i in range(6)
        ],
        "_sense_pool": [],
        "_pass_hits": [],
    }
    n = _soft_fill_nearest_ask_hits(state, "socialism")
    assert n >= SOFT_FILL_MIN_N
    held = state["approved_hits"]
    assert len(held) >= SOFT_FILL_MIN_N
    assert all(h.get("soft_fill") for h in held)
    assert all(not _hit_claim_worthy(h) for h in held)  # bait, not hard claim
    # Prefer ≥ 0.20 when present; here all are below — still fill from next-best.
    assert SOFT_FILL_FLOOR == 0.20
    assert float(held[0]["similarity"]) >= float(held[-1]["similarity"])


def test_probe_fanout_shortlist_keeps_several_strong_probe_hits():
    from research_graph import _shortlist_probe_fanout

    rows = [
        {
            "table": "poem_nodes",
            "id": i,
            "text": f"Dulness line {i}",
            "similarity": 0.28 + i * 0.001,  # weak ask scores
            "probe_similarity": 0.70 - i * 0.01,  # strong probe scores
            "source": f"src{i % 3}",
        }
        for i in range(8)
    ]
    picked = _shortlist_probe_fanout(rows, "Dulness", limit=6, relation="similar")
    assert len(picked) >= 6
    assert all(float(h["probe_similarity"]) >= 0.56 for h in picked[:6])


def test_triplet_bind_requires_aaa_not_line_count():
    assert sound_bind_of(
        {
            "full_text": "a\nb\nc\nd\ne\nf\ng\nh",
            "display_unit": {"rhyme_scheme": "8-line (ababcdcd)", "line_count": 8},
        }
    ) == ("line", 1)
    assert sound_bind_of(
        {
            "full_text": "One.\nTwo.\nThree.",
            "display_unit": {"rhyme_scheme": "triplet", "line_count": 3},
        }
    ) == ("triplet", 3)
    assert sound_bind_of(
        {
            "full_text": "Oil, though it stink, they drop by drop impart,\n"
            "But souse the cabbage with a bounteous heart.",
            "display_unit": {"rhyme_scheme": "couplet", "line_count": 2},
        }
    ) == ("couplet", 2)


if __name__ == "__main__":
    test_farts_claims_stink_dung_not_another()
    test_semantic_widen_allows_non_stem_near_synonym()
    test_probe_fanout_keeps_ask_proximity_on_desk()
    test_probe_fanout_rejects_far_ask_even_with_probe_exact()
    test_soft_fill_admits_nearest_when_desk_empty()
    test_probe_fanout_shortlist_keeps_several_strong_probe_hits()
    test_triplet_bind_requires_aaa_not_line_count()
    print("ok")
