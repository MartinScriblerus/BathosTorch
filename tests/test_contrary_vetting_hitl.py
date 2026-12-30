"""Isolated Contrary vetting and reader Keep/Drop regression test."""

import socket
import sys
import types
from unittest.mock import Mock

import research_graph as rg


def test_contrary_vetting_and_hitl_drop(monkeypatch):
    # This test covers the live product behavior.
    monkeypatch.delenv("FOIL_CACHE_ONLY", raising=False)
    monkeypatch.setenv("SCRIBLER_CONTRARY_ANCHOR_INVENT", "1")
    def forbidden(*args, **kwargs):
        raise AssertionError("This test must not use Ollama, the database, or the network")

    monkeypatch.setattr(rg, "_chat", Mock(side_effect=forbidden))
    db = types.ModuleType("database")
    db.SessionLocal = Mock(side_effect=forbidden)
    monkeypatch.setitem(sys.modules, "database", db)
    monkeypatch.setattr(socket.socket, "connect", forbidden)

    similarities = {"odor": 0.282, "cleanliness": 0.191, "silence": 0.209}
    monkeypatch.setattr(
        rg,
        "_text_cosine",
        lambda a, b: similarities.get(b, similarities.get(a, 0.0)),
    )

    assert rg._contrary_pole_wn_taxonomic_relative("fart", "odor")
    assert not rg._contrary_pole_wn_taxonomic_relative("fart", "cleanliness")
    assert not rg._contrary_pole_wn_taxonomic_relative("fart", "silence")

    assert rg._invent_rationale_pole_mixup(
        "fart", "calm", "fart is agitation, and calm is the opposite of agitation"
    )
    assert rg._invent_rationale_pole_mixup(
        "fart", "stillness", "fart means motion, and stillness opposes motion"
    )
    assert not rg._invent_rationale_pole_mixup(
        "fart", "cleanliness", "cleanliness is the opposite of fart"
    )
    assert not rg._invent_rationale_pole_mixup(
        "fart", "silence", "silence is the opposite of fart"
    )

    steering = rg.live_steering
    monkeypatch.setattr(steering, "_store", {})
    monkeypatch.setattr(steering, "_runs", {})
    monkeypatch.setattr(rg, "_note_pole_why", lambda *a, **k: None)
    monkeypatch.setattr(rg, "_park_as_unfollowed", lambda *a, **k: None)
    monkeypatch.setattr(rg, "_emit_custom_progress", lambda *a, **k: None)

    def hit(i, *foils):
        return {
            "id": i,
            "table": "poem_nodes",
            "approved": True,
            "contrary_concepts": list(foils),
            "contrary_concept": foils[0],
            "probe_query": foils[0],
        }

    hits = [
        hit(1, "odor"),
        hit(2, "cleanliness"),
        hit(3, "silence"),
        hit(4, "odor", "silence"),
    ]
    state = {
        "relation": "opposite",
        "research_interest": "fart",
        "_hitl_window": "test-window",
        "_hitl_ask": "fart",
        "_contrary_banned": [],
        "_contrary_concepts": [
            {"concept": "odor"},
            {"concept": "cleanliness"},
            {"concept": "silence"},
        ],
        "approved_hits": [dict(h) for h in hits],
        "hits": [dict(h) for h in hits],
    }
    rg._apply_live_bans(state)
    steering.set_steer("test-window", "fart", banned=["odor"], locked=["silence"])
    assert rg._apply_live_bans(state) == ["odor"]

    for key in ("approved_hits", "hits"):
        assert [h["id"] for h in state[key]] == [2, 3, 4]
        assert state[key][2]["contrary_concepts"] == ["silence"]
        assert state[key][2]["contrary_concept"] == "silence"
    assert [c["concept"] for c in state["_contrary_concepts"]] == [
        "cleanliness",
        "silence",
    ]
    assert not state["_contrary_retries_open"]
    assert not state["_contrary_force_retry"]
    assert not rg._contrary_hit_exclusively_banned(hits[3], state)
    assert rg._contrary_hit_exclusively_banned(hits[0], state)

    # A late event from a run cancelled by Keep/Drop must not reach the desk.
    monkeypatch.setattr(rg, "_search_trace", lambda *a, **k: None)
    monkeypatch.setattr(
        rg,
        "_status_event",
        lambda st, fallback_phase="": {"preview": st.get("preview") or "working"},
    )
    monkeypatch.setattr(rg, "_preview_for", lambda *a, **k: "working")
    remembered = []
    monkeypatch.setattr(rg, "_remember_thread", lambda tid, st: remembered.append(st))

    def prepare(thread_id, payload):
        st = {
            "relation": "opposite",
            "_hitl_window": payload["hitl_window"],
            "run_id": steering.begin_run(payload["hitl_window"], payload["run_id"]),
        }
        return "test-thread", st

    monkeypatch.setattr(rg, "_prepare_turn", prepare)

    class Graph:
        def stream(self, st, *args, **kwargs):
            yield "custom", {"type": "partial", "preview": "first", "citations": [hits[1]]}
            steering.cancel_run("test-window", st["run_id"])
            yield "values", {**st, "approved_hits": [], "preview": "stale"}

    monkeypatch.setattr(rg, "_compiled_graph", lambda: Graph())
    snapshot = Mock(side_effect=forbidden)
    monkeypatch.setattr(rg, "_snapshot", snapshot)

    payload = {
        "question": "fart",
        "relation": "opposite",
        "hitl_window": "test-window",
        "run_id": 10,
    }
    events = list(rg._iter_research(None, payload))
    assert [e.get("preview") for e in events] == ["working", "first", "Search paused"]
    assert events[-1]["type"] == "done"
    assert events[-1]["phase"] == "cancelled"
    assert events[-1]["cancelled"] is True
    assert all(e["run_id"] == 10 for e in events)
    assert remembered == []
    snapshot.assert_not_called()
    stale = list(rg._iter_research(None, payload))
    assert len(stale) == 1
    assert stale[0]["type"] == "done"
    assert stale[0]["phase"] == "cancelled"
    assert stale[0]["run_id"] == 10

    # An explicit new search starts a fresh generation.
    new_id = steering.begin_run("test-window", 12)
    assert not steering.is_stale_run("test-window", new_id)
    assert steering.is_stale_run("test-window", 10)
