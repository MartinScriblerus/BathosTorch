"""Period vocab attestation ranking — fixture freqs, no network."""

from __future__ import annotations

from training.period_vocab import (
    attested,
    ecco_freq,
    eebo_freq,
    rank_period_candidates,
    reset_cache,
    set_freq_dicts,
)


def setup_function() -> None:
    reset_cache()
    set_freq_dicts(
        ecco={
            "tyranny": 4000,
            "despotism": 900,
            "ordure": 76,
            "liberty": 20000,
            "people": 75000,  # high freq but blocklisted at widen layer
            "nothing": 50000,
            "scourge": 700,
            "novelty": 3,  # below default min_count
        },
        eebo={
            "tyranny": 1200,
            "despotism": 40,
            "ordure": 10,
            "novelty": 500,  # EEBO alone must not beat ECCO gate
        },
    )


def teardown_function() -> None:
    reset_cache()


def test_ecco_primary_attestation():
    assert ecco_freq("Tyranny") == 4000
    assert eebo_freq("tyranny") == 1200
    assert attested("tyranny")
    assert attested("ordure", min_count=5)
    assert not attested("novelty")  # ECCO 3 < default 5
    assert not attested("fascism")  # missing


def test_rank_prefers_ecco_heavy_over_eebo_only():
    ranked = rank_period_candidates(
        [
            ("novelty", 0.9),  # high MiniLM, weak ECCO
            ("despotism", 0.55),
            ("tyranny", 0.5),
            ("ordure", 0.48),
        ],
        min_count=5,
        limit=5,
    )
    words = [r["word"] for r in ranked]
    assert "novelty" not in words
    assert words[0] == "tyranny"  # highest ECCO among attested
    assert "despotism" in words
    assert "ordure" in words
    assert ranked[0]["ecco_n"] == 4000
    assert ranked[0]["eebo_n"] == 1200


def test_rank_drops_unattested_when_required():
    ranked = rank_period_candidates(
        ["fascism", "socialism", "tyranny"],
        require_attested=True,
    )
    assert [r["word"] for r in ranked] == ["tyranny"]


def test_blocklisted_glue_still_ranks_but_widen_rejects():
    """Freq census may list people/nothing; widen blocklist must still win."""
    from research_graph import _period_vocab_queries, _widen_query_ok

    ranked = rank_period_candidates(
        [("people", 0.7), ("nothing", 0.65), ("tyranny", 0.5)],
        min_count=5,
    )
    words = {r["word"] for r in ranked}
    assert "people" in words and "nothing" in words
    assert not _widen_query_ok("tyranny", "people", semantic=True)
    assert not _widen_query_ok("tyranny", "nothing", semantic=True)

    # _period_vocab_queries uses live MiniLM bank — stub via ranking path only here.
    # Ensure the helper import path is wired and returns a list under fixtures.
    # Without HF word bank neighbors it may be empty; that is fine.
    out = _period_vocab_queries("anachronism")
    assert isinstance(out, list)
    assert not any(w.lower() in {"people", "nothing", "faith"} for w in out)
