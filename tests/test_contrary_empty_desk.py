"""Pizza Contrary desk: empty-note twins and zero-anchor invent prompt.

No live Ollama, no Postgres, and no writes to foil_cache.json.
"""

from __future__ import annotations

import research_graph as rg


def test_empty_desk_note_hides_drop_geminate_twins():
    """Drop twins stay in the exhaust bag, but the desk note names real foils."""
    exhausted = [
        "sauce",
        "ssauce",
        "vegetables",
        "vegettables",
        "vegetablles",
        "vegetabless",
    ]
    state = {
        "relation": "opposite",
        "_contrary_invent": "ok",
        "_contrary_exhausted": exhausted,
        "_contrary_banned": ["sauce", "vegetables"],
        "_contrary_invent_named": ["bread", "sauce", "vegetables"],
        "_contrary_concepts": [],
    }
    note = rg._contrary_close_note("pizza", state)
    assert "ssauce" not in note
    assert "vegettables" not in note
    assert "vegetablles" not in note
    assert "vegetabless" not in note
    assert "sauce" in note
    assert "vegetables" in note
    assert "held no passage" not in note
    assert "Dropped" in note
    # Internal exhaust still carries the twins for retrieve filtering.
    assert "ssauce" in state["_contrary_exhausted"]
    assert "vegettables" in state["_contrary_exhausted"]


def test_empty_desk_note_keeps_searched_miss_copy_for_invent_foils():
    note = rg._contrary_close_note(
        "coins",
        {
            "_contrary_invent": "ok",
            "_contrary_exhausted": ["paper", "credit", "barter"],
            "_contrary_concepts": [],
        },
    )
    assert "paper" in note and "credit" in note
    assert "held no passage" in note
    assert "Dropped" not in note


def test_zero_anchor_invent_prompt_forbids_ingredients_and_cohyponyms(monkeypatch):
    monkeypatch.delenv("FOIL_CACHE_ONLY", raising=False)
    monkeypatch.setattr(rg, "_FOIL_CACHE_ONLY", False)
    monkeypatch.setenv("SCRIBLER_CONTRARY_ANCHOR_INVENT", "1")
    user = rg._contrary_invent_user("pizza", {})
    low = user.lower()
    assert "target term: pizza" in low
    assert "corpus anchor lines" not in low
    assert "meronym" in low
    assert "co-hyponym" in low
    assert "ingredient" in low
    assert "bread, sauce, or vegetables are not opposites of pizza" in low
    assert "fasting" in low
    assert "temperance" in low
    assert "starvation" in low


def test_anchored_and_cache_only_invent_skip_zero_anchor_guardrails(monkeypatch):
    monkeypatch.delenv("FOIL_CACHE_ONLY", raising=False)
    monkeypatch.setattr(rg, "_FOIL_CACHE_ONLY", False)
    monkeypatch.setenv("SCRIBLER_CONTRARY_ANCHOR_INVENT", "1")
    anchored = rg._contrary_invent_user(
        "China",
        {
            "_contrary_anchor_lines": [
                {"text": "And mistress of herself, though China fall."},
            ]
        },
    )
    assert "Corpus anchor lines" in anchored
    assert "co-hyponym" not in anchored.lower()

    monkeypatch.setenv("FOIL_CACHE_ONLY", "1")
    monkeypatch.setattr(rg, "_FOIL_CACHE_ONLY", True)
    cached = rg._contrary_invent_user("pizza", {})
    assert cached.strip() == "Target term: pizza"
    assert "meronym" not in cached.lower()
