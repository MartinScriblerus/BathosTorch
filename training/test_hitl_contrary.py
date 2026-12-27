"""Contrary HITL log: Contrary-only, append-only, safe under concurrent windows.

No Ollama, no Postgres. The log path is redirected to a temp file.
"""

from __future__ import annotations

import json
import threading

import pytest

import research_graph as rg
from training import hitl_contrary as hitl


@pytest.fixture(autouse=True)
def _tmp_log(tmp_path, monkeypatch):
    monkeypatch.setattr(hitl, "EVENTS_PATH", tmp_path / "events.jsonl")
    monkeypatch.setattr(rg, "_contrary_corpus_anchor_lines", lambda *a, **k: [])
    yield


def test_similar_events_are_refused_and_nothing_is_written():
    with pytest.raises(ValueError):
        hitl.record_event({"action": "lock_in", "ask": "pride", "relation": "similar"})
    assert hitl.load_events() == []


def test_opposite_and_contrary_are_one_path_logged_as_contrary():
    a = hitl.record_event({"action": "lock_in", "ask": "pretensions", "relation": "opposite"})
    b = hitl.record_event({"action": "kick_out", "ask": "pretensions", "relation": "contrary"})
    assert a["recorded"]["relation"] == b["recorded"]["relation"] == "contrary"


def test_retried_client_event_id_is_logged_once():
    event = {
        "action": "lock_in",
        "ask": "president",
        "relation": "opposite",
        "concept": "lawful liberty",
        "event_id": "ab" * 16,
    }
    first = hitl.record_event(event)
    second = hitl.record_event(event)
    assert first["event_id"] == second["event_id"] == "ab" * 16
    assert len(hitl.load_events()) == 1


def test_unknown_action_and_missing_ask_rejected():
    with pytest.raises(ValueError):
        hitl.record_event({"action": "delete_everything", "ask": "x"})
    with pytest.raises(ValueError):
        hitl.record_event({"action": "lock_in", "ask": "  "})


def test_event_row_keeps_audit_fields_and_normalizes_ask_key():
    out = hitl.record_event(
        {
            "action": "kick_out",
            "ask": "  Secular   Official ",
            "concept": "ecclesiastical",
            "contrast_axis": "sacred vs lay",
            "cues": ["a", "b"],
            "source": "ollama",
            "banned_foils_snapshot": ["x", "y"],
            "foils_target": 3,
            "held_count": 0,
            "window_id": "w1",
            "slot_index": 1,
        }
    )
    row = out["recorded"]
    assert row["ask_key"] == "secular official"
    assert row["schema_version"] == hitl.SCHEMA_VERSION
    assert row["cues"] == ["a", "b"]
    assert row["banned_foils_snapshot"] == ["x", "y"]
    assert row["window_id"] == "w1" and row["slot_index"] == 1
    assert len(row["event_id"]) == 32


def test_late_reason_is_a_new_row_and_merges_without_editing_history():
    ev = hitl.record_event({"action": "kick_out", "ask": "pretensions", "concept": "disorder"})
    before = hitl.EVENTS_PATH.read_text()
    hitl.record_event(
        {
            "action": "annotate",
            "ask": "pretensions",
            "ref_event_id": ev["event_id"],
            "reason": "not about self-regard",
            "reason_tags": ["off_axis"],
        }
    )
    after = hitl.EVENTS_PATH.read_text()
    assert after.startswith(before)  # append-only: the old line is untouched
    merged = hitl.merged_events()
    assert len(merged) == 1
    assert merged[0]["reason"] == "not about self-regard"
    assert merged[0]["reason_tags"] == ["off_axis"]


def test_annotate_requires_a_target():
    with pytest.raises(ValueError):
        hitl.record_event({"action": "annotate", "ask": "x", "reason": "r"})


def test_concurrent_windows_never_interleave_lines():
    def work(i: int) -> None:
        for j in range(25):
            hitl.record_event(
                {"action": "lock_in", "ask": f"ask {i}", "concept": f"c{j}", "window_id": f"w{i}"}
            )

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    lines = [ln for ln in hitl.EVENTS_PATH.read_text().splitlines() if ln.strip()]
    assert len(lines) == 200
    assert all(isinstance(json.loads(ln), dict) for ln in lines)
    assert len({json.loads(ln)["event_id"] for ln in lines}) == 200


def test_damaged_lines_are_skipped_not_fatal():
    hitl.record_event({"action": "lock_in", "ask": "a"})
    with hitl.EVENTS_PATH.open("a") as f:
        f.write("{not json\n")
    hitl.record_event({"action": "kick_out", "ask": "a"})
    assert len(hitl.load_events()) == 2


def test_stats_count_actions_and_asks():
    hitl.record_event({"action": "lock_in", "ask": "a"})
    hitl.record_event({"action": "kick_out", "ask": "b"})
    s = hitl.event_stats()
    assert s["events"] == 2 and s["asks"] == 2
    assert s["by_action"] == {"lock_in": 1, "kick_out": 1}


def test_fan_receipt_adds_provenance_for_contrary_and_stays_none_for_similar():
    state = {
        "relation": "opposite",
        "research_interest": "pretensions",
        "_contrary_concepts": [
            {
                "concept": "unassuming",
                "sense": "modest",
                "origin": "ollama",
                "via": "period_from:modest",
                "contrast_axis": "show vs reserve",
                "cues": ["a", "b"],
            }
        ],
        "approved_hits": [],
    }
    receipt = rg._contrary_fan_receipt(state)
    path = receipt["paths"][0]
    assert path["origin"] == "ollama"
    assert path["contrast_axis"] == "show vs reserve"
    assert path["cues"] == ["a", "b"]
    assert path["period_from"] is None
    json.dumps(receipt)  # must stay JSON-safe for SSE

    state["relation"] = "similar"
    assert rg._contrary_fan_receipt(state) is None


# --- Foil bans: whole-phrase, deterministic, Ask-scoped via request state ---


def _st(*banned):
    return {"_contrary_banned": list(banned)}


def test_phrase_ban_does_not_ban_its_words_or_the_reverse():
    assert rg._pole_user_banned("secular official", _st("secular official"))
    assert rg._pole_user_banned("secular_official", _st("secular official"))
    assert rg._pole_user_banned("secular official", _st("secular_official"))
    # A phrase is one unit: neither of its words is banned by it.
    assert not rg._pole_user_banned("secular", _st("secular official"))
    assert not rg._pole_user_banned("official", _st("secular official"))
    # And a single-word ban does not ban a phrase that contains the word.
    assert not rg._pole_user_banned("secular official", _st("secular"))
    assert not rg._pole_user_banned("official duty", _st("official"))


def test_phrase_ban_matches_inflected_tokens_only_position_for_position():
    assert rg._pole_user_banned("secular officials", _st("secular official"))
    assert not rg._pole_user_banned("official secular", _st("secular official"))


def test_single_word_ban_covers_its_longer_form_but_not_short_prefixes():
    assert rg._pole_user_banned("small", _st("small"))
    assert rg._pole_user_banned("smallness", _st("small"))
    # A 3-letter word must not prefix-block ("war" vs "warm").
    assert not rg._pole_user_banned("warm", _st("war"))


def test_ban_compares_pole_name_not_its_sense_or_cues():
    assert not rg._pole_user_banned("giant", _st("small"))


def test_no_state_or_empty_bans_never_ban():
    assert not rg._pole_user_banned("humility", None)
    assert not rg._pole_user_banned("humility", {})
    assert not rg._pole_user_banned("humility", _st())


def test_ban_is_scoped_to_the_state_it_arrives_on():
    one_ask = _st("disorder")
    next_ask = {"_contrary_banned": []}  # a new Ask starts with its own list
    assert rg._is_contrary_rejected_name("disorder", state=one_ask)
    assert not rg._is_contrary_rejected_name("disorder", state=next_ask)


def test_roster_filter_drops_banned_and_keeps_the_rest():
    state = _st("disorder", "secular official")
    kept = rg._filter_contrary_rejected_names(
        ["disorder", "artless", "secular official", "secular"],
        step="test",
        state=state,
    )
    assert kept == ["artless", "secular"]


def test_pole_cache_key_changes_when_bans_change():
    a = rg._ignore_cache_key(_st())
    b = rg._ignore_cache_key(_st("disorder"))
    c = rg._ignore_cache_key(_st("disorder", "artless"))
    assert len({a, b, c}) == 3
    assert rg._ignore_cache_key(_st("secular_official")) == rg._ignore_cache_key(
        _st("Secular Official")
    )


def test_prepare_turn_replaces_bans_each_request():
    payload = {"question": "pretensions", "relation": "opposite", "contrary_banned": ["disorder"]}
    tid, state = rg._prepare_turn(None, payload)
    assert state["_contrary_banned"] == ["disorder"]
    tid2, state2 = rg._prepare_turn(tid, {**payload, "contrary_banned": []})
    assert state2["_contrary_banned"] == []


# --- Held-out Asks and the summary --------------------------------------


def test_heldout_file_ignores_comments_and_normalizes(tmp_path):
    p = tmp_path / "held.txt"
    p.write_text("# note\n\n  Secular   Official \npride\n")
    assert hitl.load_heldout(p) == {"secular official", "pride"}
    assert hitl.load_heldout(tmp_path / "missing.txt") == set()


def test_summary_counts_and_flags_steered_heldout(tmp_path):
    held = tmp_path / "held.txt"
    held.write_text("pride\n")
    hitl.record_event({"action": "lock_in", "ask": "Pretensions", "concept": "artless"})
    hitl.record_event({"action": "kick_out", "ask": "pretensions", "concept": "disorder"})
    hitl.record_event(
        {
            "action": "final_retrieve",
            "ask": "pretensions",
            "paths": [{"pole": "artless", "state": "untouched"}, {"pole": "x", "state": "locked"}],
        }
    )
    hitl.record_event({"action": "final_retrieve", "ask": "pride", "paths": []})
    s = hitl.summarize(heldout_path=held)
    a = s["asks"]["pretensions"]
    assert (a["lock_in"], a["kick_out"], a["runs"], a["untouched"]) == (1, 1, 1, 1)
    assert s["heldout_leaks"] == []  # pride was run, not steered
    hitl.record_event({"action": "kick_out", "ask": "Pride", "concept": "humility"})
    assert hitl.summarize(heldout_path=held)["heldout_leaks"] == ["pride"]


# ---- live steering: a Drop reaches a search that is already running --------

import live_steering


@pytest.fixture
def _live():
    live_steering.clear()
    yield
    live_steering.clear()


def _run_state(**kw):
    st = rg.new_state({"question": "pretensions", "relation": "opposite", "hitl_window": "w1", **kw})
    return st


def test_live_drop_bans_without_a_new_request(_live):
    st = _run_state()
    assert not rg._pole_user_banned("vanity", st)
    live_steering.set_steer("w1", "Pretensions ", banned=["vanity"], locked=[])
    assert rg._pole_user_banned("vanity", st)
    assert not rg._pole_user_banned("modesty", st)


def test_live_undo_is_a_smaller_snapshot(_live):
    st = _run_state()
    live_steering.set_steer("w1", "pretensions", banned=["vanity"])
    live_steering.set_steer("w1", "pretensions", banned=[])
    assert not rg._pole_user_banned("vanity", st)


def test_live_ban_is_scoped_to_window_and_ask(_live):
    live_steering.set_steer("w1", "pretensions", banned=["vanity"])
    assert not rg._pole_user_banned("vanity", _run_state(hitl_window="w2"))
    other = rg.new_state({"question": "pride", "relation": "opposite", "hitl_window": "w1"})
    assert not rg._pole_user_banned("vanity", other)


def test_live_ban_never_applies_to_similar(_live):
    live_steering.set_steer("w1", "pretensions", banned=["vanity"])
    st = rg.new_state({"question": "pretensions", "relation": "similar", "hitl_window": "w1"})
    assert rg._live_steer(st) == {"banned": [], "locked": []}


def test_stateless_vet_filter_sees_live_ban_through_run_context(_live):
    st = _run_state()
    live_steering.set_steer("w1", "pretensions", banned=["vanity"])
    token = rg._contrary_run_state.set(st)
    try:
        out = rg._filter_contrary_rejected_names(["vanity", "modesty"], step="t")
    finally:
        rg._contrary_run_state.reset(token)
    assert out == ["modesty"]


def test_fan_receipt_drops_live_banned_foils_and_uses_this_runs_rejects(_live):
    st = _run_state()
    st["_contrary_concepts"] = [
        {"concept": "humility", "sense": "x"},
        {"concept": "vanity", "sense": "x"},
    ]
    st["_contrary_tried_run"] = ["disdain", "vanity"]
    rg._last_contrary_tried[:] = ["someone-elses-window"]
    live_steering.set_steer("w1", "pretensions", banned=["vanity"])
    fan = rg._contrary_fan_receipt(st)
    assert [p["pole"] for p in fan["paths"]] == ["humility"]
    assert fan["dropped"] == ["disdain"]


# ---- a Kept foil is trusted as a foil; replacements fill the rest ----------


def test_kept_foil_survives_the_reject_bag_and_is_stamped_user(_live, monkeypatch):
    st = _run_state(contrary_poles=["humility"])
    monkeypatch.setattr(rg, "_contrary_rejected_poles_set", lambda state=None: {"humility"})
    out = rg._contrary_pole_queries("pretensions", state=st)
    assert out == ["humility"]
    rec = st["_contrary_concepts"][0]
    assert rec["user_kept"] is True and rec["via"] == "user" and rec["one_word_ok"] is True


def test_dropping_a_kept_foil_wins(_live):
    st = _run_state(contrary_poles=["humility"])
    live_steering.set_steer("w1", "pretensions", banned=["humility"], locked=["humility"])
    assert "humility" not in rg._contrary_pole_queries("pretensions", state=st)


def test_live_keep_pins_a_foil_the_roster_did_not_name(_live, monkeypatch):
    st = _run_state(contrary_poles=["humility"])
    live_steering.set_steer("w1", "pretensions", locked=["modesty"])
    out = rg._contrary_pole_queries("pretensions", state=st)
    assert out[0] == "modesty" and "humility" in out


def test_hit_from_a_kept_foil_is_marked_and_skips_ask_staging():
    hit = {"contrary_pole_kind": "direct", "contrary_user_kept": True}
    assert rg._contrary_invent_motif_needs_ask_stage("pretensions", "humility", None, hit) is False
    plain = {"contrary_pole_kind": "characteristic"}
    assert rg._contrary_invent_motif_needs_ask_stage("pretensions", "humility", None, plain) is True


def test_live_keep_stamps_and_promotes_asides_mid_flow(_live, monkeypatch):
    """Keep mid-Ask must trust the foil and promote claimable asides now."""
    st = _run_state()
    st["research_interest"] = "stability"
    st["_hitl_ask"] = "stability"
    st["_contrary_concepts"] = [
        {
            "concept": "inconstancy",
            "via": "characteristic",
            "origin": "ollama",
            "verified": True,
            "one_word_ok": True,
            "reverses_target": True,
        }
    ]
    line = (
        "Now as this is a plausible pretence for their inconstancy, "
        "and our author has himself afterwards approved of it."
    )
    aside = {
        "table": "poem_annotation_nodes",
        "id": 99,
        "approved": False,
        "contrary_target": "stability",
        "contrary_concept": "inconstancy",
        "contrary_concepts": ["inconstancy"],
        "contrary_via": "antithesis_probe",
        "contrary_relation": "characteristic",
        "contrary_pole_kind": "characteristic",
        "contrary_one_word_ok": True,
        "probe_query": "inconstancy",
        "probe_similarity": 0.55,
        "similarity": 0.2,
        "match_text": line,
        "text": line,
        "full_text": line,
        "contrary_evidence": ["inconstancy"],
        "contrary_evidence_kind": "concept",
        "contrary_tier": "strong",
        "contrary_read": True,
        "legible": True,
        "valid": True,
    }
    st["hits"] = [aside]
    st["_pass_hits"] = [aside]
    st["approved_hits"] = []
    # Soft sense / CE fail-open for the unit test.
    monkeypatch.setattr(rg, "_soft_contrary_motif_sense_ok", lambda *a, **k: True)
    monkeypatch.setattr(rg, "_contrary_ce_score_ok", lambda _h: None)
    monkeypatch.setattr(rg, "_emit_custom_progress", lambda *a, **k: None)
    live_steering.set_steer("w1", "stability", locked=["inconstancy"])
    stamped = rg._apply_live_keeps(st)
    assert "inconstancy" in {s.lower() for s in stamped}
    assert aside.get("contrary_user_kept") is True
    meta = (rg._contrary_concept_meta.get("stability") or {}).get("inconstancy") or {}
    assert meta.get("user_kept") is True
    rec = st["_contrary_concepts"][0]
    assert rec.get("user_kept") is True and rec.get("via") == "user"
    approved = [h for h in (st.get("approved_hits") or []) if h.get("approved")]
    assert any(rg._hit_belongs_to_pole(h, "inconstancy") for h in approved)


def test_fill_proposes_only_the_missing_slots_and_never_a_dropped_foil(_live, monkeypatch):
    st = _run_state(contrary_poles=["humility"], contrary_fill=True)
    monkeypatch.setattr(
        rg, "_contrary_pole_queries_inner",
        lambda ask, state=None: ["humility", "vanity", "disdain", "modesty"],
    )
    monkeypatch.setattr(hitl, "record_event", lambda ev: {"recorded": ev})
    live_steering.set_steer("w1", "pretensions", banned=["vanity"])
    extra = rg._propose_replacement_poles("pretensions", st, ["humility"], 2)
    assert extra == ["disdain", "modesty"]
    assert st["_contrary_poles"] == ["humility"] and st["_contrary_fill"] is True


def test_invent_spin_aborts_when_ollama_only_recycles_rejects(monkeypatch):
    """One spin only, even when invent ignores the reject bag."""
    # This test covers the live product behavior.
    monkeypatch.delenv("FOIL_CACHE_ONLY", raising=False)
    monkeypatch.setenv("SCRIBLER_CONTRARY_ANCHOR_INVENT", "1")
    calls = {"n": 0}
    rg._last_contrary_tried[:] = ["overgrowth", "negligence", "harmony"]

    def fake_llm(ask, state=None, retry=False):
        calls["n"] += 1
        return ["overgrowth", "negligence", "harmony"]

    monkeypatch.setattr(rg, "_llm_contrary_pole_forks", fake_llm)
    monkeypatch.setattr(rg, "_vet_invented_poles", lambda ask, poles: [])
    monkeypatch.setattr(rg, "_wordnet_antonym_contrary_poles", lambda *a, **k: [])
    monkeypatch.setattr(rg, "_reject_neighbor_only_poles", lambda *a, **k: False)
    st: dict = {"relation": "opposite", "phase": "search"}
    out = rg._discover_generic_contrary_poles("pruning", state=st)
    assert out == []
    assert rg._CONTRARY_INVENT_SPIN_MAX == 1
    assert calls["n"] == 1


def test_roster_scrub_preserves_user_kept_foils(_live, monkeypatch):
    """Keep/Drop pins must survive the post-roster junk scrub."""
    st = _run_state(contrary_poles=["overgrowth", "negligence"])
    live_steering.set_steer(
        "w1", "pruning", locked=["overgrowth", "negligence"], banned=["harmony"]
    )
    monkeypatch.setattr(
        rg,
        "_filter_contrary_poles",
        lambda ask, poles, **k: [],  # scrub would wipe everything
    )
    # Minimal stand-in for the scrub block inside search.
    ant_q = ["overgrowth", "negligence", "harmony"]
    user_pin = {
        n for n in rg._user_kept_names(st) if not rg._pole_user_banned(n, st)
    }
    scrubbed = rg._filter_contrary_poles("pruning", ant_q)
    have = {x.lower() for x in scrubbed}
    pinned = [p for p in ant_q if p.lower() in user_pin and p.lower() not in have]
    scrubbed = list(pinned) + list(scrubbed)
    lows = {s.lower() for s in scrubbed}
    assert "overgrowth" in lows and "negligence" in lows
    assert "harmony" not in lows


def test_fan_receipt_says_why_a_foil_held_nothing_and_why_a_candidate_was_rejected(_live):
    st = _run_state()
    st["_contrary_concepts"] = [{"concept": "humility", "sense": "x", "user_kept": True}]
    st["_unfollowed"] = [
        {"contrary_concept": "humility", "aside_reason": "ask_band_reject"},
        {"contrary_concept": "humility", "aside_reason": "ask_band_reject"},
    ]
    st["_contrary_tried_run"] = ["disdain"]
    st["_contrary_why"] = {"disdain": "Same polarity as the Ask"}
    fan = rg._contrary_fan_receipt(st)
    path = fan["paths"][0]
    assert path["held"] == 0 and path["found"] == 2 and path["user_kept"] is True
    assert "Too close to the Ask" in path["why"] and "2 of 2" in path["why"]
    assert fan["dropped_why"] == {"disdain": "Same polarity as the Ask"}


def test_filter_drops_fan_out_to_actionable_hitl_receipt(_live):
    st = _run_state()
    st["relation"] = "opposite"
    st["research_interest"] = "butterfly"

    kept = rg._filter_contrary_poles(
        "butterfly",
        ["moth", "bird", "giant"],
        neighbor_block={"moth", "bird"},
        state=st,
    )

    lows = {str(p).lower() for p in kept}
    assert "moth" not in lows
    assert "bird" not in lows
    fan = rg._contrary_fan_receipt(st)
    assert "moth" in {p.lower() for p in fan["dropped"]}
    assert "bird" in {p.lower() for p in fan["dropped"]}
    assert fan["dropped_why"]["moth"]
    assert fan["dropped_why"]["bird"]


# ---- training export + replay toggle ---------------------------------------


def _ev(action, ask, concept, window="w1", **kw):
    return hitl.record_event(
        {"action": action, "ask": ask, "concept": concept, "window_id": window, "relation": "opposite", **kw}
    )


def test_labels_use_last_decision_per_window_and_flag_disagreement():
    _ev("lock_in", "pretensions", "humility")
    _ev("kick_out", "pretensions", "humility")          # same window changed its mind
    _ev("lock_in", "pretensions", "modesty", window="w1")
    _ev("kick_out", "pretensions", "modesty", window="w2")  # windows disagree
    lab = hitl.final_labels(hitl.merged_events())["pretensions"]
    assert lab["humility"]["label"] == "drop"
    assert lab["modesty"]["label"] == "disputed"


def test_export_splits_by_ask_excludes_heldout_and_disputed(tmp_path, monkeypatch):
    from training import hitl_contrary_export as ex

    for ask in ("pretensions", "pride", "wit", "folly"):
        _ev("lock_in", ask, "a")
        _ev("kick_out", ask, "b")
    _ev("lock_in", "pride", "c", window="w1")
    _ev("kick_out", "pride", "c", window="w2")
    held = tmp_path / "held.txt"
    held.write_text("folly\n")
    monkeypatch.setattr(hitl, "HELDOUT_PATH", held)
    res = ex.build(dev_pct=50)
    rows = res["rows"]["train"] + res["rows"]["dev"]
    assert {r["ask_key"] for r in rows}.isdisjoint({"folly"})
    assert all(r["concept"] != "c" for r in rows)            # disputed never exported
    train_asks = {r["ask_key"] for r in res["rows"]["train"]}
    dev_asks = {r["ask_key"] for r in res["rows"]["dev"]}
    assert not (train_asks & dev_asks)                       # an Ask is on one side only
    assert res["manifest"]["n_disputed_excluded"] == 1
    assert ex.side_of("pretensions", 50) == ex.side_of("pretensions", 50)
    ex.write(res, tmp_path / "out")
    assert (tmp_path / "out" / "manifest.json").exists()


def test_replay_is_off_by_default_and_blind_to_heldout_asks(tmp_path, monkeypatch):
    _ev("lock_in", "pretensions", "humility")
    _ev("kick_out", "pretensions", "vanity")
    st = rg.new_state({"question": "pretensions", "relation": "opposite"})
    rg._apply_hitl_replay("pretensions", st)
    assert not st["_contrary_banned"] and not st["_contrary_poles"]   # default off
    monkeypatch.setenv("SCRIBLER_HITL_REPLAY", "1")
    rg._apply_hitl_replay("pretensions", st)
    assert st["_contrary_banned"] == ["vanity"]
    assert st["_contrary_poles"] == ["humility"] and st["_contrary_fill"] is True
    held = tmp_path / "held.txt"
    held.write_text("pretensions\n")
    monkeypatch.setattr(hitl, "HELDOUT_PATH", held)
    assert hitl.replay_decisions("pretensions") == {"locked": [], "banned": []}


def test_replay_never_touches_similar(monkeypatch):
    _ev("lock_in", "pretensions", "humility")
    monkeypatch.setenv("SCRIBLER_HITL_REPLAY", "1")
    st = rg.new_state({"question": "pretensions", "relation": "similar"})
    rg._apply_hitl_replay("pretensions", st)
    assert not st["_contrary_poles"] and not st["_contrary_banned"]


# ---- plain-English reasons; the small verifier's template echo --------------


def test_drop_codes_read_as_plain_english():
    assert rg._why_label("foreign_antonym_axis").startswith("It is the opposite of a different word")
    assert rg._why_label("not_a_word") == "Not a word"
    assert "clear contrast" in rg._why_label("salient_weak")
    assert rg._why_label("primary_opposes 3") == rg._WHY_PLAIN["primary_opposes"]
    assert rg._why_label("some_new_code") == "Some new code"   # unknown codes still readable


def test_template_echo_is_detected_only_when_one_sentence_is_reused():
    frame = "The study of language is not the study of music, but rather the study of {}."
    batch = {w: {"contrast_sentence": frame.format(w)} for w in ("cacophony", "prolixity", "harmony", "melody")}
    assert rg._template_echo_names(batch) == set(batch)
    varied = {
        "cacophony": {"contrast_sentence": "Cacophony grates where scansion soothes."},
        "prolixity": {"contrast_sentence": "Prolixity spreads what scansion measures."},
        "harmony": {"contrast_sentence": "Harmony is the end of measured sound."},
    }
    assert rg._template_echo_names(varied) == set()


def test_soft_verifier_drops_say_when_the_verifier_echoed_one_sentence():
    st = _run_state()
    st["_contrary_echo"] = {"cacophony"}
    token = rg._contrary_run_state.set(st)
    try:
        rg._note_pole_why("cacophony", "salient_weak")
        rg._note_pole_why("harmony", "foreign_antonym_axis")
    finally:
        rg._contrary_run_state.reset(token)
    assert "same sentence for every candidate" in st["_contrary_why"]["cacophony"]
    assert "same sentence" not in st["_contrary_why"]["harmony"]   # a gate, not the model


def test_user_kept_trust_can_be_ablated(_live, monkeypatch):
    monkeypatch.setenv("SCRIBLER_CONTRARY_ABLATION", "user_kept_trust")
    st = _run_state(contrary_poles=["humility"])
    monkeypatch.setattr(rg, "_contrary_rejected_poles_set", lambda state=None: {"humility"})
    out = rg._contrary_pole_queries("pretensions", state=st)
    assert "humility" not in out


# ---- a mis-clicked Drop can be taken back, and leaves no label -------------


def test_undo_retracts_a_mis_clicked_drop_from_the_labels():
    first = _ev("kick_out", "pretensions", "humility")
    _ev("undo", "pretensions", "humility", ref_event_id=first["event_id"])
    assert "humility" not in hitl.final_labels(hitl.merged_events()).get("pretensions", {})


def test_undo_then_keep_is_a_keep_and_a_later_drop_wins_again():
    _ev("kick_out", "pretensions", "humility")
    _ev("undo", "pretensions", "humility")
    _ev("lock_in", "pretensions", "humility")
    assert hitl.final_labels(hitl.merged_events())["pretensions"]["humility"]["label"] == "keep"
    _ev("kick_out", "pretensions", "humility")
    assert hitl.final_labels(hitl.merged_events())["pretensions"]["humility"]["label"] == "drop"


def test_undo_in_one_window_does_not_erase_another_windows_decision():
    _ev("kick_out", "pretensions", "humility", window="w1")
    _ev("kick_out", "pretensions", "humility", window="w2")
    _ev("undo", "pretensions", "humility", window="w1")
    assert hitl.final_labels(hitl.merged_events())["pretensions"]["humility"]["label"] == "drop"


def test_replay_ignores_a_retracted_drop(monkeypatch):
    first = _ev("kick_out", "pretensions", "humility")
    _ev("undo", "pretensions", "humility", ref_event_id=first["event_id"])
    assert hitl.replay_decisions("pretensions") == {"locked": [], "banned": []}


# ---- foreign antonym axis: a flag, not a drop -------------------------------


def _with_run(monkeypatch):
    run: dict = {}
    tok = rg._contrary_run_state.set(run)
    return run, tok


def test_foreign_axis_flags_a_foil_and_keeps_it(monkeypatch):
    monkeypatch.setattr(rg, "_contrary_pole_foreign_antonym_axis", lambda a, p: True)
    monkeypatch.delenv("SCRIBLER_CONTRARY_ABLATION", raising=False)
    monkeypatch.setattr(rg, "_FOREIGN_AXIS_HARD", False)
    run, tok = _with_run(monkeypatch)
    try:
        assert rg._foreign_axis_hard_drop("pretensions", "prudence") is False
        assert "different word" in run["_contrary_flags"]["prudence"]
    finally:
        rg._contrary_run_state.reset(tok)


def test_foreign_axis_hard_mode_restores_the_old_drop(monkeypatch):
    monkeypatch.setattr(rg, "_contrary_pole_foreign_antonym_axis", lambda a, p: True)
    monkeypatch.setattr(rg, "_FOREIGN_AXIS_HARD", True)
    assert rg._foreign_axis_hard_drop("pretensions", "prudence") is True


def test_foreign_axis_never_flags_when_the_gate_passes(monkeypatch):
    monkeypatch.setattr(rg, "_contrary_pole_foreign_antonym_axis", lambda a, p: False)
    run, tok = _with_run(monkeypatch)
    try:
        assert rg._foreign_axis_hard_drop("pretensions", "humility") is False
        assert not run.get("_contrary_flags")
    finally:
        rg._contrary_run_state.reset(tok)


# ---- hyphen / space down-check for multiword foils --------------------------


def test_alt_surface_swaps_hyphens_and_spaces():
    assert rg._pole_alt_hyphen_surface("down to earth") == "down-to-earth"
    assert rg._pole_alt_hyphen_surface("down-to-earth") == "down to earth"
    assert rg._pole_alt_hyphen_surface("humility") == ""


def test_multiword_variants_include_the_other_spelling(monkeypatch):
    monkeypatch.delenv("SCRIBLER_CONTRARY_ABLATION", raising=False)
    assert rg._pole_lexical_variants("down to earth") == ["down to earth", "down-to-earth"]
    assert rg._pole_lexical_variants("down-to-earth") == ["down-to-earth", "down to earth"]


def test_hyphen_check_can_be_ablated(monkeypatch):
    monkeypatch.setenv("SCRIBLER_CONTRARY_ABLATION", "multiword_hyphen_check")
    assert rg._pole_lexical_variants("down to earth") == ["down to earth"]


# ---- period child: nearer the foil than the Ask, no floor -------------------


def test_period_child_nearer_the_ask_is_refused(monkeypatch):
    monkeypatch.setattr(rg, "_contrary_pole_same_polarity_ask_content", lambda a, p: False)
    monkeypatch.setattr(rg, "_text_cosine", lambda a, b: 0.1 if b == "pretensions" else 0.4)
    assert rg._periodize_child_inherits_motif_end("pretensions", "down to earth", "downright") is True
    monkeypatch.setattr(rg, "_text_cosine", lambda a, b: 0.4 if b == "pretensions" else 0.1)
    assert rg._periodize_child_inherits_motif_end("pretensions", "down to earth", "vanities") is False


def test_period_child_relative_test_can_be_ablated(monkeypatch):
    monkeypatch.setenv("SCRIBLER_CONTRARY_ABLATION", "period_child_closer_to_foil")
    monkeypatch.setattr(rg, "_contrary_pole_same_polarity_ask_content", lambda a, p: False)
    monkeypatch.setattr(rg, "_text_cosine", lambda a, b: 0.1 if b == "pretensions" else 0.4)
    assert rg._periodize_child_inherits_motif_end("pretensions", "down to earth", "downright") is False


# ---- Ask-conditioned ranking: order only, never a cutoff --------------------


def test_ask_ce_query_never_uses_the_verifier_sentence():
    assert rg._contrary_ask_ce_query("pretensions", "humility") == "humility: opposite of pretensions"


def test_ask_ce_orders_lines_inside_a_band_and_never_removes_one(monkeypatch):
    monkeypatch.delenv("SCRIBLER_CONTRARY_ABLATION", raising=False)
    hits = [
        {"text": "a", "contrary_semantic_only": True},
        {"text": "b", "contrary_semantic_only": True},
        {"text": "c", "contrary_semantic_only": True},
    ]

    class FakeCrossEncoder:
        def predict(self, pairs, **_kwargs):
            assert len(pairs) == 3
            return [-9.0, -2.0, float("nan")]

    monkeypatch.setattr(rg, "_stamp_contrary_embed_scores", lambda _ask, rows: None)
    monkeypatch.setattr(rg, "_load_contrary_cross_encoder", lambda: FakeCrossEncoder())
    ordered = rg._rerank_contrary_output("ask", hits)
    assert [h["text"] for h in ordered][:2] == ["b", "a"]
    assert len(ordered) == 3
    assert {id(h) for h in ordered} == {id(h) for h in hits}
    assert [h["contrary_ce_score"] for h in hits[:2]] == [-9.0, -2.0]
    assert "contrary_ce_score" not in hits[2]


def test_ask_ce_stamp_is_skipped_when_ablated(monkeypatch):
    monkeypatch.setenv("SCRIBLER_CONTRARY_ABLATION", "ask_ce_rank")
    hits = [{"text": "x", "contrary_concept": "humility"}]
    rg._stamp_contrary_ask_ce("pretensions", hits)
    assert "contrary_ask_ce" not in hits[0]


# ---- one template sentence for every candidate is re-asked one at a time -----


def test_template_echo_is_detected_only_for_three_or_more_shared_shapes():
    by = {
        n: {"contrast_sentence": f"{n} is not pretensions in any way"}
        for n in ("humility", "modesty", "prudence")
    }
    assert rg._template_echo_names(by) == {"humility", "modesty", "prudence"}
    by["prudence"]["contrast_sentence"] = "prudence weighs the cost before it speaks"
    assert rg._template_echo_names(by) == set()


# ---- rename: cousin is now neighbor, legacy env names still honoured ---------


def test_no_cousin_identifier_left_in_backend():
    import pathlib, re
    src = pathlib.Path(rg.__file__).read_text()
    legacy = re.findall(r"cousin", src, re.I)
    # only the legacy env names are allowed to keep the old word
    assert all(
        "LEGACY" in line.upper() or "legacy" in line
        for line in src.splitlines()
        if re.search("cousin", line, re.I)
    ), legacy[:5]


def test_period_child_of_an_ask_negation_gets_no_closeness_credit(monkeypatch):
    # Ask-morph parents (unpretentiousness / misattribution) may use relative
    # closeness only when the child also clears the anti-paraphrase floor vs
    # the Ask — vanity fails that; misrepresentation passes.
    monkeypatch.setattr(rg, "_contrary_pole_same_polarity_ask_content", lambda a, p: False)
    monkeypatch.setattr(rg, "_text_cosine", lambda a, b: 0.1 if b in {"pretensions", "attribution"} else 0.4)
    monkeypatch.setattr(rg, "_contrary_pole_anti_paraphrase_score", lambda a, p: 0.05)
    assert rg._periodize_child_inherits_motif_end("pretensions", "unpretentiousness", "vanity") is False
    monkeypatch.setattr(rg, "_contrary_pole_anti_paraphrase_score", lambda a, p: 0.40)
    assert rg._periodize_child_inherits_motif_end("attribution", "misattribution", "misrepresentation") is True


# ---- shadow CE: scores only; results unchanged --------------------------------


def test_ce_shadow_does_not_change_kept_dropped_order_or_reasons(monkeypatch, tmp_path):
    """CONTRARY_CE_SHADOW stamps fields and logs; gate outcomes stay identical."""
    monkeypatch.setattr(rg, "_CONTRARY_CE_SHADOW", True)
    monkeypatch.setattr(rg, "_CONTRARY_CE_SHADOW_FLOOR", -8.8)
    monkeypatch.setattr(rg, "_CONTRARY_CE_ENABLED", False)  # skip broken gate CE
    log = tmp_path / "shadow.jsonl"
    monkeypatch.setattr(rg, "_CONTRARY_CE_SHADOW_LOG", log)

    class _Fake:
        def predict(self, pairs, show_progress_bar=False):
            # held-like vs aside-like spread around the Phase-2 floor
            return [-3.0 if i % 2 == 0 else -11.0 for i, _ in enumerate(pairs)]

    monkeypatch.setattr(rg, "_load_ask_rank_cross_encoder", lambda: _Fake())

    def hit(i, text):
        return {
            "id": i,
            "table": "poem_nodes",
            "text": text,
            "match_text": text,
            "contrary_concept": "humility",
            "probe_query": "humility",
            "contrary_target": "pretensions",
            "similarity": 0.2,
        }

    base = [hit(1, "Humility knocks at the door."), hit(2, "History was brought up by Dulness.")]
    off = [dict(h) for h in base]
    on = [dict(h) for h in base]

    monkeypatch.setattr(rg, "_CONTRARY_CE_SHADOW", False)
    out_off = rg._contrary_ce_sift_shortlist("pretensions", off, state={"decision_trail": []})
    monkeypatch.setattr(rg, "_CONTRARY_CE_SHADOW", True)
    out_on = rg._contrary_ce_sift_shortlist("pretensions", on, state={"decision_trail": []})

    def core(h):
        return {
            k: h.get(k)
            for k in (
                "id",
                "text",
                "contrary_ce_score",
                "contrary_ce_rejected",
                "aside_reason",
                "approved",
            )
        }

    assert [core(h) for h in out_off] == [core(h) for h in out_on]
    assert [h["id"] for h in out_off] == [h["id"] for h in out_on]
    assert all(h.get("ce_shadow_score") is None for h in out_off)
    assert out_on[0]["ce_shadow_score"] == -3.0
    assert out_on[0]["ce_shadow_would_drop"] is False
    assert out_on[1]["ce_shadow_score"] == -11.0
    assert out_on[1]["ce_shadow_would_drop"] is True
    assert log.is_file() and log.read_text().count("\n") == 2
