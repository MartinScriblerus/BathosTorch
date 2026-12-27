"""Contrary Motif poles: Ollama discovery + MiniLM neighbor filter (test loop).

Non-determinism lives in the LLM. Contracts here lock the *gates*:
neighbors out, Ask stems out, curated as filler — not the exact fork strings.
Live Ollama sample is optional (skip if daemon down).
"""

from __future__ import annotations

import os

import pytest

from research_graph import (
    _contrary_pole_cache,
    _contrary_pole_queries,
    _filter_contrary_poles,
    _hit_contrary_claim_worthy,
    _motif_antonym_queries,
    _ollama_ok,
    _pick_antithesis_holds,
)
import research_graph as rg


def _allow_size_foils(monkeypatch):
    """Stub invents often return giant/elephant; weak_anti drops them as
    associative. Waive that Motif-foil check for those two names only."""
    real = rg._contrary_pole_weak_anti_paraphrase
    monkeypatch.setattr(
        rg,
        "_contrary_pole_weak_anti_paraphrase",
        lambda ask, pole, **k: (
            False
            if str(pole).lower() in {"giant", "elephant"}
            else real(ask, pole, **k)
        ),
    )


@pytest.fixture(autouse=True)
def _clear_pole_cache():
    from research_graph import (
        _contrary_concept_meta,
        _last_contrary_tried,
        _last_contrary_verify_drop_reasons,
        _last_contrary_verify_rejected,
    )

    _contrary_pole_cache.clear()
    _contrary_concept_meta.clear()
    _last_contrary_tried[:] = []
    _last_contrary_verify_rejected.clear()
    _last_contrary_verify_drop_reasons.clear()
    yield
    _contrary_pole_cache.clear()
    _contrary_concept_meta.clear()
    _last_contrary_tried[:] = []
    _last_contrary_verify_rejected.clear()
    _last_contrary_verify_drop_reasons.clear()


def test_motif_pole_claims_mid_minilm_couplet_not_prose(monkeypatch):
    """Bare antithesis_probe lemma does not hold; cue pairs hold in verse/prose."""
    monkeypatch.setattr(rg, "_contrary_pole_weak_anti_paraphrase", lambda *a, **k: False)
    # No Motif desk stamp → not a thin Motif near-miss (scary/bubble class).
    one_word = {
        "contrary_via": "antithesis_probe",
        "probe_query": "substance",
        "probe_similarity": 0.45,
        "similarity": 0.12,
        "table": "poem_nodes",
        "text": (
            "Envy will merit, as its shade, pursue;\n"
            "But like a shadow, proves the substance true:"
        ),
    }
    couplet = {
        "contrary_via": "antithesis_probe",
        "probe_query": "monochromatic",
        "contrary_concepts": ["monochromatic"],
        "contrary_cue_map": {"monochromatic": ["white", "black"]},
        "contrary_target": "variegated",
        "probe_similarity": 1.0,
        "similarity": 0.32,
        "table": "poem_nodes",
        "text": (
            "If white and black blend, soften, or unite\n"
            "A thousand ways, is there no black or white?"
        ),
    }
    prose = {
        "contrary_via": "antithesis_probe",
        "probe_query": "monochromatic",
        "contrary_concepts": ["monochromatic"],
        "contrary_cue_map": {"monochromatic": ["white", "black"]},
        "contrary_target": "variegated",
        "probe_similarity": 1.0,
        "similarity": 0.32,
        "table": "chapter_prose_nodes",
        "text": "If white and black blend, soften, or unite in a thousand ways.",
    }
    split = {
        **prose,
        "text": (
            "White stands in the first period of this essay. "
            "Later the author turns to black."
        ),
    }
    buried = {
        **prose,
        "full_text": (
            "The preface wanders. If white and black blend, the dye is one. "
            "The chapter then resumes."
        ),
    }
    play = {
        **prose,
        "table": "play_nodes",
        "text": "She wears both white and black",
    }
    # Direct Motif cue-pairs claim by naming; Ask-staging needs the kind stamp.
    for _h in (couplet, prose, play, split, buried):
        _h.setdefault("contrary_pole_kind", "direct")
    assert not _hit_contrary_claim_worthy(one_word)
    assert _hit_contrary_claim_worthy(couplet)
    assert _hit_contrary_claim_worthy(prose)
    assert _hit_contrary_claim_worthy(play)
    # Split-sentence cue pair thin-admits (desk recall) rather than hard refuse.
    assert _hit_contrary_claim_worthy(split)
    assert split.get("contrary_gate_relaxed")
    assert _hit_contrary_claim_worthy(buried)
    assert buried["text"].startswith("If white and black")
    assert "preface" not in buried["text"]


def test_pick_antithesis_holds_round_robins_probes():
    """land flood must not erase a substance couplet on the desk."""
    poles = []
    for i in range(6):
        poles.append(
            {
                "table": "poem_nodes",
                "id": i,
                "probe_query": "land",
                "contrary_via": "antithesis_probe",
                "probe_similarity": 0.9,
                "similarity": 0.05,
                "text": f"Some land line number {i} waits here alone.",
            }
        )
    poles.append(
        {
            "table": "poem_nodes",
            "id": 99,
            "probe_query": "substance",
            "contrary_via": "antithesis_probe",
            "probe_similarity": 0.45,
            "similarity": 0.10,
            "text": (
                "Envy will merit, as its shade, pursue;\n"
                "But like a shadow, proves the substance true:"
            ),
        }
    )
    picked = _pick_antithesis_holds(poles, 4)
    probes = {str(h.get("probe_query")) for h in picked}
    assert "substance" in probes
    assert any("substance true" in (h.get("text") or "") for h in picked)


_GB = 2**30


def test_preflight_refuses_cold_load_that_would_not_fit(monkeypatch):
    """8B on an 8 GB Mac with ~2.6 GB wired: skip before any /api/chat."""
    import research_graph as rg

    monkeypatch.setattr(rg, "_ollama_model_state", lambda: (int(4.9 * _GB), False))
    monkeypatch.setattr(rg, "_mac_memory", lambda: (8 * _GB, int(2.6 * _GB)))

    def no_post(*a, **k):
        raise AssertionError("must not call /api/chat when memory is short")

    monkeypatch.setattr(rg.httpx, "post", no_post)
    assert rg._chat("sys", "user") == ""
    assert rg._last_ollama_status == "low_memory"
    note = rg._contrary_invent_fail_note("butterfly", "low_memory")
    assert "not enough free memory" in note
    assert "no opposite exists" in note


def test_preflight_allows_small_model_and_resident_model(monkeypatch):
    import research_graph as rg

    monkeypatch.setattr(rg, "_mac_memory", lambda: (8 * _GB, int(2.6 * _GB)))
    monkeypatch.setattr(rg, "_ollama_model_state", lambda: (int(1.9 * _GB), False))
    assert rg._ollama_preflight() == "ok"
    monkeypatch.setattr(rg, "_ollama_model_state", lambda: (int(4.9 * _GB), True))
    assert rg._ollama_preflight() == "ok"
    monkeypatch.setattr(rg, "_ollama_model_state", lambda: (None, False))
    assert rg._ollama_preflight() == "down"


def test_discover_does_not_retry_on_low_memory(monkeypatch):
    import research_graph as rg

    calls = {"n": 0}

    def skipped(ask: str, state=None, retry=False) -> list[str]:
        calls["n"] += 1
        rg._last_ollama_status = "low_memory"
        return []

    monkeypatch.setattr(rg, "_llm_contrary_pole_forks", skipped)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    state: dict = {}
    assert rg._discover_contrary_poles("butterfly", state) == []
    assert calls["n"] == 1
    assert state["_contrary_invent"] == "low_memory"


def test_skipped_invent_shows_no_wait_cue(monkeypatch):
    import research_graph as rg

    monkeypatch.setattr(rg, "_ollama_preflight", lambda: "low_memory")
    monkeypatch.setattr(rg, "_chat", lambda *a, **k: "")
    state: dict = {"preview": "searching"}
    assert rg._llm_contrary_pole_forks("butterfly", state=state) == []
    assert state["preview"] != rg._OLLAMA_WAIT_POLES


def test_chat_swallows_ollama_errors(monkeypatch):
    import research_graph as rg

    monkeypatch.setattr(rg, "_ollama_preflight", lambda: "ok")

    def boom(*a, **k):
        raise rg.httpx.ReadTimeout("cold start")

    monkeypatch.setattr(rg.httpx, "post", boom)
    assert rg._chat("sys", "user", timeout=1.0) == ""
    assert rg._last_ollama_status == "timeout"


def test_chat_surfaces_metal_runner_death(monkeypatch):
    import research_graph as rg

    monkeypatch.setattr(rg, "_ollama_preflight", lambda: "ok")

    class FakeResp:
        status_code = 500
        text = '{"error":"llama-server process has terminated: failed to create library"}'

        def json(self):
            return {
                "error": "llama-server process has terminated: "
                "error: failed to create library: error: failed to create library"
            }

    monkeypatch.setattr(rg.httpx, "post", lambda *a, **k: FakeResp())
    assert rg._chat("sys", "user") == ""
    assert rg._last_ollama_status == "metal"
    note = rg._contrary_invent_fail_note("butterfly", "metal")
    assert "Metal" in note
    assert "--restart-ollama" in note


def test_filter_rejects_minilm_neighbors_keeps_antithesis(monkeypatch):
    _allow_size_foils(monkeypatch)
    kept = _filter_contrary_poles(
        "butterfly",
        ["moth", "bird", "giant", "elephant", "butterfly"],
        neighbor_block={"moth", "bird", "insect", "wings"},
    )
    lows = {k.lower() for k in kept}
    assert "moth" not in lows and "bird" not in lows
    assert "butterfly" not in lows
    assert "giant" in lows


def test_contrary_poles_curated_before_ollama(monkeypatch):
    """Deterministic Club poles win; Ollama is not consulted when map hits."""
    calls = {"n": 0}

    def boom(ask: str, state=None) -> list[str]:
        calls["n"] += 1
        return ["should-not-appear"]

    monkeypatch.setattr("research_graph._llm_contrary_pole_forks", boom)
    monkeypatch.setattr("research_graph._hf_nearby_words", lambda *a, **k: [])
    poles = _contrary_pole_queries("bubble")
    assert calls["n"] == 0
    assert any(p.lower() in {"land", "substance", "honesty", "solidity"} for p in poles)
    assert "should-not-appear" not in {p.lower() for p in poles}


def _stub_invent_unit_path(monkeypatch, *, drop_neighbors: set[str] | None = None):
    """Invent contracts only — no live verify / period Ollama.

    ``drop_neighbors`` simulates verify same-kind drops (moth for butterfly);
    invent filter itself no longer auto-blocks HF neighbors.
    """
    neighbors = {c.lower() for c in (drop_neighbors or set())}

    def fake_verify(ask, poles):
        return [p for p in poles if str(p).strip().lower() not in neighbors]

    monkeypatch.setattr("research_graph._verify_contrary_concepts", fake_verify)
    monkeypatch.setattr(
        "research_graph._discover_period_contrary_poles",
        lambda *a, **k: [],
    )
    monkeypatch.setattr("research_graph._ollama_preflight", lambda: "ok")
    monkeypatch.setattr("research_graph._ollama_ok", lambda: True)
    monkeypatch.setattr("research_graph._pole_in_archive", lambda *a, **k: True)


def test_contrary_poles_ollama_only_when_no_curated(monkeypatch):
    """Unexpected Ask: no map → Ollama; neighbors still filtered at verify."""
    _allow_size_foils(monkeypatch)
    _stub_invent_unit_path(monkeypatch, drop_neighbors={"moth", "bird", "wings"})
    monkeypatch.setattr(
        "research_graph._llm_contrary_pole_forks",
        lambda ask, state=None, retry=False: ["giant", "moth", "solidity"],
    )
    monkeypatch.setattr(
        "research_graph._hf_nearby_words",
        lambda *a, **k: ["moth", "bird", "wings"],
    )
    assert not _motif_antonym_queries("butterfly")
    poles = _contrary_pole_queries("butterfly")
    lows = [p.lower() for p in poles]
    assert lows[0] == "giant"
    assert "moth" not in lows


def test_contrary_pole_session_cache(monkeypatch):
    _allow_size_foils(monkeypatch)
    _stub_invent_unit_path(monkeypatch)
    calls = {"n": 0}

    def fake_llm(ask: str, state=None, retry=False) -> list[str]:
        calls["n"] += 1
        return ["giant"]

    monkeypatch.setattr("research_graph._llm_contrary_pole_forks", fake_llm)
    monkeypatch.setattr("research_graph._hf_nearby_words", lambda *a, **k: [])
    monkeypatch.setattr("research_graph._filter_contrary_poles", lambda ask, poles, **k: list(poles))
    cache_key = "butterfly" + rg._ignore_cache_key(None)
    rg._contrary_pole_cache[cache_key] = (
        ["giant", "levity", "vastness"],
        [],
        [],
    )
    a = _contrary_pole_queries("butterfly")
    b = _contrary_pole_queries("butterfly")
    assert a == b
    assert "giant" in {p.lower() for p in a}
    assert calls["n"] == 0


def test_empty_invent_not_cached(monkeypatch):
    """Timeout / empty invent must not poison the Motif for the API process."""
    _stub_invent_unit_path(monkeypatch)
    calls = {"n": 0}

    def empty(ask: str, state=None, retry=False) -> list[str]:
        calls["n"] += 1
        return []

    monkeypatch.setattr("research_graph._llm_contrary_pole_forks", empty)
    monkeypatch.setattr("research_graph._hf_nearby_words", lambda *a, **k: [])
    assert _contrary_pole_queries("butterfly") == []
    assert _contrary_pole_queries("butterfly") == []
    assert calls["n"] >= 2


def test_neighbor_poles_are_not_searched_when_every_pole_is_near(monkeypatch):
    """Moth, bird, spider are neighbors, not antithesis poles, when nothing else survives."""
    from research_graph import _discover_contrary_poles

    neighbors = {"moth", "spider", "bird", "wings"}
    _stub_invent_unit_path(monkeypatch, drop_neighbors=neighbors)

    def named(ask: str, state=None, retry=False) -> list[str]:
        if retry:
            return ["moth", "spider", "bird"]
        return ["moth", "bird"]

    monkeypatch.setattr("research_graph._llm_contrary_pole_forks", named)
    monkeypatch.setattr(
        "research_graph._hf_nearby_words",
        lambda *a, **k: list(neighbors),
    )
    state: dict = {}
    assert _discover_contrary_poles("butterfly", state=state) == []
    assert state.get("_contrary_invent") == "neighbors_only"


def test_session_poles_skip_invent(monkeypatch):
    monkeypatch.setattr(
        "research_graph._llm_contrary_pole_forks",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("invent should not run")),
    )
    state = {"_contrary_poles": ["moth", "spider", "bird"]}
    assert _contrary_pole_queries("butterfly", state=state) == ["moth", "spider", "bird"]


@pytest.mark.parametrize("spin_max", [1, 2])
def test_discover_retries_when_neighbors_only(monkeypatch, spin_max):
    """Product budget is one spin; a second spin recovers from neighbor junk."""
    # This test covers the live product behavior.
    monkeypatch.delenv("FOIL_CACHE_ONLY", raising=False)
    monkeypatch.setenv("SCRIBLER_CONTRARY_ANCHOR_INVENT", "1")
    import research_graph as rg
    from research_graph import _discover_contrary_poles

    assert rg._CONTRARY_INVENT_SPIN_MAX == 1
    monkeypatch.setattr(rg, "_CONTRARY_INVENT_SPIN_MAX", spin_max)

    _allow_size_foils(monkeypatch)
    neighbors = {"moth", "bird", "wings"}
    _stub_invent_unit_path(monkeypatch, drop_neighbors=neighbors)
    calls = {"n": 0}

    def flaky(ask: str, state=None, retry=False) -> list[str]:
        calls["n"] += 1
        if retry:
            return ["giant", "permanence"]
        return ["moth", "bird"]

    monkeypatch.setattr("research_graph._llm_contrary_pole_forks", flaky)
    monkeypatch.setattr(
        "research_graph._hf_nearby_words",
        lambda *a, **k: list(neighbors),
    )
    poles = _discover_contrary_poles("butterfly")
    lows = {p.lower() for p in poles}
    assert "moth" not in lows
    assert calls["n"] == spin_max
    assert ("giant" in lows) is (spin_max == 2)


def test_ollama_pole_wait_preview_when_inventing(monkeypatch):
    """Ask spinner shows wait copy before blocking Ollama invent."""
    _allow_size_foils(monkeypatch)
    from research_graph import _OLLAMA_WAIT_POLES, _llm_contrary_pole_forks

    steps: list[str] = []

    def capture_progress(state, *, step=None, partial=False):
        steps.append(str(step or ""))

    monkeypatch.setattr("research_graph._emit_custom_progress", capture_progress)
    monkeypatch.setattr("research_graph._ollama_preflight", lambda: "ok")
    monkeypatch.setattr(
        "research_graph._chat",
        lambda *a, **k: '{"forks":["giant"]}',
    )
    state: dict = {"preview": ""}
    poles = _llm_contrary_pole_forks("butterfly", state=state)
    assert any(p.lower() == "giant" for p in poles)
    assert "giant" in state["preview"]
    assert "ollama-poles" in steps


def test_curated_poles_skip_ollama_wait_preview(monkeypatch):
    from research_graph import _OLLAMA_WAIT_POLES

    monkeypatch.setattr(
        "research_graph._llm_contrary_pole_forks",
        lambda ask, state=None: (_ for _ in ()).throw(
            AssertionError("Ollama should not run for curated Motifs")
        ),
    )
    monkeypatch.setattr("research_graph._hf_nearby_words", lambda *a, **k: [])
    state: dict = {"preview": "searching"}
    _contrary_pole_queries("bubble", state=state)
    assert state.get("preview") != _OLLAMA_WAIT_POLES


@pytest.mark.skipif(
    os.environ.get("SCRIBLER_LIVE_OLLAMA") != "1" or not _ollama_ok(),
    reason="live invent loads weights — opt in with SCRIBLER_LIVE_OLLAMA=1",
)
def test_live_ollama_butterfly_poles_not_neighbors():
    """Live sample: an unmapped Ask still returns poles to search."""
    import research_graph as rg

    assert not _motif_antonym_queries("butterfly")
    state: dict = {}
    poles = _contrary_pole_queries("butterfly", state=state)
    assert poles, (
        f"no poles — status {state.get('_contrary_invent')}: "
        f"{rg._contrary_invent_fail_note('butterfly', state.get('_contrary_invent', ''))}"
    )
    assert all(p.lower() != "butterfly" for p in poles)
