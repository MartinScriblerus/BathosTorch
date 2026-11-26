"""Tune-popout bars stay at the defaults until a request sets them."""

from research_graph import (
    bind_ask_bars,
    claim_sim,
    contrary_ceiling,
    contrary_pole_min,
    release_ask_bars,
    result_cap_of,
)


def test_defaults_hold_until_a_request_sets_them():
    assert claim_sim() == 0.40
    assert contrary_ceiling() == -0.14
    assert contrary_pole_min() == 3
    assert result_cap_of(None) is None
    assert result_cap_of(0) is None
    assert result_cap_of(12) == 12
    tokens = bind_ask_bars(
        {"similar_min": 0.3, "contrary_max": -0.05, "contrary_pole_min": 5}
    )
    try:
        assert claim_sim() == 0.3
        assert contrary_ceiling() == -0.05
        assert contrary_pole_min() == 5
    finally:
        release_ask_bars(tokens)
    assert claim_sim() == 0.40
    assert contrary_ceiling() == -0.14
    assert contrary_pole_min() == 3
    wide = bind_ask_bars({"similar_min": 0.9, "contrary_max": -0.5, "contrary_pole_min": 99})
    try:
        assert claim_sim() == 0.70
        assert contrary_ceiling() == -0.40
        assert contrary_pole_min() == 6
    finally:
        release_ask_bars(wide)
    assert contrary_pole_min() == 3
