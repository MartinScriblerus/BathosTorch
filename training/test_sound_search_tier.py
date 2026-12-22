"""Two-tier Sound search: cold thorough vs hop / Sense-card shortlist."""

from types import SimpleNamespace

from scriblerus_sound import MAX_SCORE, sound_search_tier


def test_cold_search_defaults_to_thorough():
    assert sound_search_tier(SimpleNamespace(from_line=False)) == "thorough"
    assert sound_search_tier(SimpleNamespace()) == "thorough"


def test_sense_card_shortlist_when_thorough_false():
    req = SimpleNamespace(from_line=False, thorough=False)
    assert sound_search_tier(req) == "shortlist"


def test_explore_from_line_is_hop_even_if_thorough_requested():
    req = SimpleNamespace(from_line=True, thorough=True)
    assert sound_search_tier(req) == "hop"


def test_shortlist_cap_stays_2500():
    assert MAX_SCORE == 2500
