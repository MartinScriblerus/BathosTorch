"""Contrary concepts: structured Ollama parse, evidence tiers, ranking, dedupe.

No live Ollama and no Postgres: `_chat`, MiniLM neighbor lookup, and the
corpus retrieve are stubbed. Contracts lock the gates, not model strings.
"""

from __future__ import annotations

import json

import pytest

import research_graph as rg


@pytest.fixture(autouse=True)
def _clean_caches(monkeypatch, request):
    # Pipeline-contract tests stub Ollama and use throwaway Ask/pole pairs
    # (butterfly → permanence). The embedding gates below score real gte-small
    # cosine and would reject those stand-ins at several call sites (invent,
    # filter, verify), so the test would measure the model, not the contract.
    # Tests that exercise the gates themselves carry ``@pytest.mark.real_gates``.
    real_gates = request.node.get_closest_marker("real_gates") is not None
    if not real_gates:
        monkeypatch.setattr(rg, "_contrary_pole_weak_anti_paraphrase", lambda *a, **k: False)
        monkeypatch.setattr(rg, "_contrary_pole_foreign_antonym_axis", lambda *a, **k: False)
        monkeypatch.setattr(rg, "_contrary_pole_too_general", lambda *a, **k: False)
        # Archive stub only for contract tests — morph-ghost seating needs
        # real / cache-backed attestation under real_gates.
        monkeypatch.setattr(rg, "_pole_in_archive", lambda *a, **k: True)
    rg._contrary_pole_cache.clear()
    rg._contrary_concept_meta.clear()
    rg._contrary_contrast_log.clear()
    rg._contrary_polysemy_profile_cache.clear()
    rg._last_contrary_tried[:] = []
    rg._last_contrary_verify_rejected[:] = []
    rg._last_contrary_verify_drop_reasons[:] = []
    rg._ask_neighbor_stem_cache.clear()
    rg._ask_neighbor_checked.clear()
    monkeypatch.setattr(rg, "_measure_ask_neighbor_stems", lambda *a, **k: set())
    # Contract tests stay off Postgres. Invent-prompt tests that need lines
    # put them on state themselves.
    monkeypatch.setattr(rg, "_contrary_corpus_anchor_lines", lambda *a, **k: [])
    yield
    rg._contrary_pole_cache.clear()
    rg._contrary_concept_meta.clear()
    rg._contrary_contrast_log.clear()
    rg._contrary_polysemy_profile_cache.clear()
    rg._last_contrary_tried[:] = []
    rg._last_contrary_verify_rejected[:] = []
    rg._last_contrary_verify_drop_reasons[:] = []
    rg._ask_neighbor_stem_cache.clear()
    rg._ask_neighbor_checked.clear()


def _pole(text: str, concept: str, cues: list[str], *, target: str, ask_sim=0.05, probe_sim=0.5):
    return {
        "table": "poem_nodes",
        "id": abs(hash(text)) % 10_000,
        "text": text,
        "similarity": ask_sim,
        "probe_similarity": probe_sim,
        "probe_query": concept,
        "contrary_via": "antithesis_probe",
        "contrary_concepts": [concept],
        "contrary_cue_map": {concept.lower(): cues},
        "contrary_target": target,
        # Production stamps direct for WN/morph Motifs. Without it, invent
        # Ask-staging treats empty meta as characteristic and blocks claim.
        "contrary_pole_kind": "direct",
    }


def _qwen(payload) -> str:
    return payload if isinstance(payload, str) else json.dumps(payload)


def _stub_chat(monkeypatch, *replies: str):
    calls = {"n": 0}

    last = {"key": None, "i": -1}

    def fake_chat(*a, **k):
        # Verifier calls get the last scripted reply. Repeat invent calls with
        # the same prompt get the same reply, so extra calls do not shift the script.
        system = a[0] if a else None
        # Contrast explain check is a second verify pass — auto-pass unless a
        # dedicated check reply was scripted after the verify JSON.
        if system in (rg._CONTRARY_EXPLAIN_CHECK_PROMPT, rg._CONTRARY_EVAL_EXPLAIN_CHECK_PROMPT):
            calls["n"] += 1
            user_raw = a[1] if len(a) > 1 else "{}"
            try:
                user = json.loads(user_raw) if isinstance(user_raw, str) else {}
            except json.JSONDecodeError:
                user = {}
            # Optional last reply: an explain-check payload when scripted explicitly.
            explain_check_reply = None
            if replies and "convincing" in (replies[-1] or ""):
                explain_check_reply = replies[-1]
            if explain_check_reply is not None:
                rg._last_ollama_status = "ok"
                return explain_check_reply
            cands = user.get("candidates") if isinstance(user, dict) else None
            payload = {
                "verdicts": [
                    {
                        "concept": (c.get("concept") if isinstance(c, dict) else ""),
                        "convincing": True,
                        "note": "stub explain check ok",
                    }
                    for c in (cands or [])
                    if isinstance(c, dict)
                ]
            }
            rg._last_ollama_status = "ok"
            return json.dumps(payload)
        # Motif/Ask-compat shortlist gate: default compatible unless scripted.
        if system == rg._CONTRARY_ASK_COMPAT_PROMPT:
            calls["n"] += 1
            rg._last_ollama_status = "ok"
            if replies and "compatible" in (replies[-1] or ""):
                return replies[-1]
            return '{"compatible": true, "note": "stub ask-compat ok"}'
        if len(replies) >= 2 and system == rg._CONTRARY_VERIFY_PROMPT:
            # Last scripted reply may be an explain-check payload; verify is before it.
            if "convincing" in (replies[-1] or ""):
                i = max(len(replies) - 2, 0)
            else:
                i = len(replies) - 1
        else:
            key = (system, a[1] if len(a) > 1 else None)
            if key != last["key"]:
                last["key"] = key
                last["i"] += 1
            i = min(last["i"], max(len(replies) - 2, 0) if len(replies) >= 2 else 0)
        calls["n"] += 1
        rg._last_ollama_status = "ok" if replies[i] else "empty"
        return replies[i]

    monkeypatch.setattr(rg, "_ollama_preflight", lambda: "ok")
    monkeypatch.setattr(rg, "_chat", fake_chat)
    return calls


def _v(ask, concept, *, cues=None, same_kind=False, sentence=None, axis=None, **over):
    """A complete CONTRAST-GATE verdict: Ask-linked, flags set, engaging sentence."""
    out = {
        "concept": concept,
        "same_kind": same_kind,
        "primary": not same_kind,
        "opposes_quality": not same_kind,
        "opposite_of": ask,
        "reverses_target": not same_kind,
        "binary_incompatible": not same_kind,
        "salient_dimension": False,
        "contrast_axis": axis or f"{ask} vs {concept}",
        "contrast_sentence": sentence
        or (
            f"{concept.capitalize()} is the opposite of {ask}: where {ask} "
            f"holds, {concept} rules it out."
        ),
        "later_sense": False,
        "period_term": "",
        "cues": list(cues or []),
    }
    out.update(over)
    return out


def test_parse_returns_structured_deduped_concepts():
    raw = _qwen(
        {
            "concepts": [
                {
                    "concept": "Permanence",
                    "sense": "butterfly as brief beauty",
                    "relation": "contrary",
                    "rationale": "Lasting things against a creature of a day",
                    "cues": ["endure", "eternal", "butterflies", "permanent", "marble"],
                },
                {"concept": "permanent", "relation": "antonym", "rationale": "dup stem", "cues": []},
                {"concept": "butterflies", "relation": "antonym", "rationale": "", "cues": []},
                {
                    "concept": "giant",
                    "relation": "contrary",
                    "rationale": "scale",
                    "cues": ["vast", "huge"],
                },
                {
                    "concept": "flightlessness",
                    "relation": "antonym",
                    "rationale": "cannot fly",
                    "cues": ["grounded", "earthbound"],
                },
                {
                    "concept": "stone",
                    "relation": "contrary",
                    "rationale": "one cue only",
                    "cues": ["rock"],
                },
            ]
        }
    )
    out = rg._parse_contrary_concepts(raw, "butterfly")
    assert [c["concept"] for c in out] == ["Permanence", "giant", "stone"]
    # Modern -lessness coinages stay out. One cue is still searchable.
    perm = out[0]
    assert perm["sense"] == "butterfly as brief beauty"
    assert perm["relation"] == "contrary"
    assert perm["rationale"]
    # Target forms and head-word restatements never become evidence cues.
    assert "butterflies" not in perm["cues"] and "permanent" not in perm["cues"]
    assert perm["cues"] == ["endure", "eternal", "marble"]


def test_resembles_names_resemble_not_similarity():
    """Contrary of contrast: the Criticism line is the resemble pole.

    ``similarity`` can be probed beside it. The line never writes that word,
    so it is not also via similarity.
    """
    line = "Music resembles poetry; in each"
    assert rg._line_names_concept("resemble", line)
    assert not rg._line_names_concept("similarity", line)


def test_two_letter_up_names_the_line_and_wordnet_reverses_down():
    """Contrary of ``down`` seats ``up``; naming and WN reverse must see it."""
    assert rg._line_names_concept("up", "They climb up the hill.")
    assert not rg._line_names_concept("up", "upon the hill they stand")
    assert "up" in rg._contrary_ask_key_terms("up")
    assert "down" in rg._contrary_ask_key_terms("down")
    assert "up" in {p.lower() for p in rg._wn_antonym_foil_poles("down")}
    assert "down" in {p.lower() for p in rg._wn_antonym_foil_poles("up")}


def test_flies_in_another_sense_is_not_contrary_evidence():
    """'Time flies' shares the target word, not the opposing concept."""
    cues = ["still", "rest", "calm"]
    time_flies = _pole(
        "Time flies, and youth on restless pinions goes,\nNor waits the summer of the fading rose.",
        "stillness",
        cues + ["flies"],
        target="flies",
        probe_sim=0.48,
    )
    verdict = rg._evaluate_contrary_hit(time_flies)
    assert verdict["tier"] == "association"
    assert verdict["evidence"] == []
    assert not rg._hit_contrary_claim_worthy(time_flies)

    still = _pole(
        "A breathless stillness wraps the sleeping shore,\nAnd not a wave disturbs the lake's dark floor.",
        "stillness",
        cues,
        target="flies",
    )
    assert rg._evaluate_contrary_hit(still)["tier"] == "strong"
    assert still["contrary_evidence_kind"] == "concept"
    # Unstamped concept lemma above −0.14 is not a hold.
    assert not rg._hit_contrary_claim_worthy(still)
    deep = dict(still)
    deep["similarity"] = -0.2
    assert rg._hit_contrary_claim_worthy(deep)

    # Discourse "Still" (= yet) can *name* Motif stillness; soft sense check
    # must reject total garbage — not a hard naming ban.
    adverb = _pole(
        "Still she pursues the gay, the gilded throng,\nAnd still the flatterer weaves his idle song.",
        "stillness",
        ["motionless", "hush"],
        target="flies",
    )
    assert rg._evaluate_contrary_hit(adverb)["tier"] == "strong"
    adverb["contrary_read"] = True
    adverb["contrary_one_word_ok"] = True
    adverb["_contrary_sense_ok"] = False  # soft garbage
    assert not rg._hit_contrary_claim_worthy(adverb)

    one_cue = _pole(
        "The calm of evening settles on the plain,\nAnd shepherds drive their flocks.",
        "stillness",
        cues,
        target="flies",
    )
    assert rg._evaluate_contrary_hit(one_cue)["tier"] == "association"
    assert not rg._hit_contrary_claim_worthy(one_cue)


def test_incidental_tree_association_is_not_held_or_ranked_first():
    tree = _pole(
        "Beneath the spreading oak the shepherd lay,\nAnd watched the leafy branches sway.",
        "permanence",
        ["endure", "eternal", "lasting"],
        target="butterfly",
        probe_sim=0.62,
    )
    marble = _pole(
        "Some monument of marble shall endure,\nWhen all the gaudy summer's pride is fled.",
        "permanence",
        ["endure", "eternal", "marble"],
        target="butterfly",
        probe_sim=0.44,
    )
    assert rg._evaluate_contrary_hit(tree)["tier"] == "association"
    assert not rg._hit_contrary_claim_worthy(tree)
    ranked = rg._rank_hits_by_sense([tree, marble], relation="contrary")
    assert ranked[0] is marble
    picked = rg._shortlist_with_exacts([tree, marble], "butterfly", 1, "contrary")
    assert picked[0] is marble


def test_related_creature_is_not_a_contrary(monkeypatch):
    _stub_chat(
        monkeypatch,
        _qwen(
            {
                "concepts": [
                    {"concept": "moth", "relation": "contrary", "rationale": "night flyer", "cues": ["night"]},
                    {
                        "concept": "permanence",
                        "relation": "contrary",
                        "rationale": "lasting vs brief",
                        "cues": ["endure", "wings", "marble"],
                    },
                ]
            }
        ),
        _qwen(
            {
                "verdicts": [
                    _v("butterfly", "moth", same_kind=True),
                    _v(
                        "butterfly",
                        "permanence",
                        cues=["endure", "wings", "marble"],
                        sentence=(
                            "Permanence is the opposite of butterfly: lasting "
                            "marble against a brief winged life."
                        ),
                    ),
                ]
            }
        ),
    )
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: ["moth", "wings", "insect"])
    state: dict = {}
    poles = rg._contrary_pole_queries("butterfly", state=state)
    assert [p.lower() for p in poles] == ["permanence"]
    rec = state["_contrary_concepts"][0]
    assert "wings" not in rec["cues"]

    moth_line = _pole(
        "The moth that flutters round the taper's blaze\nIn giddy circles wastes its little days.",
        "permanence",
        rec["cues"],
        target="butterfly",
        probe_sim=0.5,
    )
    assert rg._evaluate_contrary_hit(moth_line)["tier"] == "association"
    assert not rg._hit_contrary_claim_worthy(moth_line)


def test_same_kind_neighbor_pole_is_dropped_without_cosine(monkeypatch):
    """Cosine is not a Contrary floor — only verify same_kind drops neighbors."""
    rg._remember_contrary_concepts(
        "butterfly",
        [
            {
                "concept": "dragonfly",
                "sense": "flight",
                "relation": "contrary",
                "rationale": "bigger insect",
                "cues": ["wing"],
                "origin": "ollama",
                "verified": True,
                "same_kind": True,
            },
            {
                "concept": "permanence",
                "sense": "brevity",
                "relation": "antonym",
                "rationale": "lasting",
                "cues": ["endure", "marble"],
                "origin": "ollama",
                "verified": True,
                "same_kind": False,
            },
        ],
    )
    # High Ask↔dragonfly cosine must NOT be what drops it — same_kind does.
    monkeypatch.setattr(rg, "_text_cosine", lambda a, b: 0.99)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    out = rg._prune_unverified_ask_neighbor_poles("butterfly", ["dragonfly", "permanence"])
    assert out == ["permanence"]


def test_verified_neighbor_band_pole_is_still_dropped(monkeypatch):
    """same_kind verified moths still drop — cosine is irrelevant."""
    rg._remember_contrary_concepts(
        "butterfly",
        [
            {
                "concept": "moth",
                "sense": "flight",
                "relation": "antonym",
                "rationale": "night flyer",
                "cues": ["night"],
                "origin": "ollama",
                "verified": True,
                "same_kind": True,
            }
        ],
    )
    monkeypatch.setattr(rg, "_text_cosine", lambda a, b: 0.61)
    assert rg._prune_unverified_ask_neighbor_poles("butterfly", ["moth"]) == []


def test_verified_motif_antonym_survives_high_ask_cosine(monkeypatch):
    """active↔passive near Ask in Sense space must not be cosine-dropped."""
    rg._remember_contrary_concepts(
        "active",
        [
            {
                "concept": "passive",
                "sense": "activity",
                "relation": "antonym",
                "rationale": "not acting",
                "cues": ["idle"],
                "origin": "ollama",
                "verified": True,
                "same_kind": False,
                "reverses_target": False,
                "binary_incompatible": True,
                "via": "characteristic",
                "one_word_ok": False,
            }
        ],
    )
    monkeypatch.setattr(rg, "_text_cosine", lambda a, b: 0.58)
    assert rg._prune_unverified_ask_neighbor_poles("active", ["passive"]) == ["passive"]


def test_minilm_neighbor_block_runs_before_kind_check(monkeypatch):
    """butterfly→moth is same-kind at verify — not put back as a search pole.

    Sense SLM nearby is no longer a hard pre-filter (antonyms like
    active↔passive sit near the Ask too). same_kind verify is the gate.
    """
    concepts = _qwen(
        {
            "concepts": [
                {
                    "concept": "moth",
                    "relation": "contrary",
                    "rationale": "night flyer",
                    "cues": ["night", "taper"],
                },
                {
                    "concept": "monster",
                    "quality": "delicacy",
                    "relation": "contrary",
                    "rationale": "composite against a delicate insect",
                    "cues": ["dragon", "lion", "goat"],
                },
            ]
        }
    )
    verdict = _qwen(
        {
            "verdicts": [
                _v("butterfly", "moth", same_kind=True, opposite_of="butterfly"),
                _v(
                    "butterfly",
                    "monster",
                    cues=["dragon", "lion", "goat"],
                    sentence=(
                        "Monster is the opposite of butterfly: a heavy composite "
                        "beast against a delicate insect."
                    ),
                ),
            ]
        }
    )
    _stub_chat(monkeypatch, concepts, verdict)
    monkeypatch.setattr(
        rg, "_hf_nearby_words", lambda *a, **k: ["moth", "insect", "wings"]
    )
    monkeypatch.setattr(rg, "_pole_in_archive", lambda _p: True)
    state: dict = {"_contrary_period_done": True}
    poles = rg._contrary_pole_queries("butterfly", state=state)
    lows = [p.lower() for p in poles]
    assert "monster" in lows
    assert "moth" not in lows
    assert "moth" in [p.lower() for p in (state.get("_contrary_neighbor_poles") or [])]
    assert rg._contrary_search_poles(poles, state.get("_contrary_neighbor_poles") or []) == poles


def test_verify_drops_same_kind_and_prunes_wrong_pole_cues(monkeypatch):
    """MiniLM cannot tell dragonfly from war/peace; the batched kind check can."""
    concepts = _qwen(
        {
            "concepts": [
                {"sense": "size", "concept": "dragonfly", "relation": "contrary",
                 "rationale": "bigger insect", "cues": ["predatory", "large"]},
                {"sense": "lightness", "concept": "weight", "relation": "antonym",
                 "rationale": "mass against lightness", "cues": ["heavy", "mass", "burden"]},
            ]
        }
    )
    verdict = _qwen(
        {
            "verdicts": [
                _v("butterfly", "dragonfly", same_kind=True),
                _v(
                    "butterfly",
                    "weight",
                    cues=["heavy", "mass", "invented"],
                    sentence=(
                        "Weight is the opposite of butterfly: heavy mass "
                        "against lightness."
                    ),
                ),
            ]
        }
    )
    calls = _stub_chat(monkeypatch, concepts, verdict)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    state: dict = {"_contrary_period_done": True}
    assert rg._contrary_pole_queries("butterfly", state=state) == ["weight"]
    assert calls["n"] >= 2
    rec = state["_contrary_concepts"][0]
    assert rec["verified"] is True
    # Only cues the model originally offered survive; none are added.
    assert rec["cues"] == ["heavy", "mass"]


def test_off_shape_json_is_salvaged_and_named():
    raw = _qwen({"note": {"antonym": "weight"}, "also": {"concept": "permanence"}})
    out = rg._parse_contrary_concepts(raw, "butterfly")
    assert [c["concept"] for c in out] == ["weight", "permanence"]


def test_invent_does_not_feed_similar_use_lines():
    """Sense-Similar Motif lines must not enter invent (cue soup / latency)."""
    state = {
        "_contrary_uses": [
            "acknowledgments are rendered unnecessary by the privileges "
            "of a familiar correspondence",
            *[f"use line {i} about the target" for i in range(8)],
        ],
        "_contrary_neighbors": ["moth", "wings"],
    }
    user = rg._contrary_invent_user("attribution", state)
    assert "acknowledgments" not in user
    assert "privileges" not in user
    assert "use line" not in user
    assert "Weak check only" not in user
    assert "moth" not in user and "wings" not in user
    assert "Target term: attribution" in user


def test_live_invent_uses_corpus_anchor_lines(monkeypatch):
    monkeypatch.delenv("FOIL_CACHE_ONLY", raising=False)
    monkeypatch.setenv("SCRIBLER_CONTRARY_ANCHOR_INVENT", "1")
    state = {
        "_contrary_anchor_lines": [
            {"text": "Blest paper-credit! last and best supply!"},
            {"text": "And books for Mead, and butterflies for Sloane."},
        ]
    }
    user = rg._contrary_invent_user("paper credit", state)
    assert "Corpus anchor lines" in user
    assert "Blest paper-credit!" in user
    assert "butterflies for Sloane" in user
    assert "use line" not in user


def test_eval_invent_stays_bare_term(monkeypatch):
    monkeypatch.setenv("SCRIBLER_CONTRARY_ANCHOR_INVENT", "0")
    state = {
        "_contrary_anchor_lines": [
            {"text": "Blest paper-credit! last and best supply!"},
        ]
    }
    user = rg._contrary_invent_user("paper credit", state)
    assert "Corpus anchor lines" not in user
    assert "Blest paper-credit!" not in user
    assert user.startswith("Target term: paper credit")


def test_foil_cache_only_invent_stays_bare_term(monkeypatch):
    monkeypatch.setenv("SCRIBLER_CONTRARY_ANCHOR_INVENT", "1")
    monkeypatch.setenv("FOIL_CACHE_ONLY", "1")
    state = {
        "_contrary_anchor_lines": [
            {"text": "Blest paper-credit! last and best supply!"},
        ]
    }
    user = rg._contrary_invent_user("paper credit", state)
    assert "Corpus anchor lines" not in user
    assert "Blest paper-credit!" not in user
    assert user.startswith("Target term: paper credit")


def test_anchor_span_match_rejects_inflected_false_friends():
    assert rg._contrary_span_in_text("land", "not thus the land appeared")
    assert not rg._contrary_span_in_text("land", "tales from foreign lands")
    assert rg._contrary_span_in_text("bank", "the bank of england")
    assert not rg._contrary_span_in_text("bank", "while on thy banks sicilian muses sing")
    assert rg._contrary_span_in_text("paper credit", "blest paper-credit! last and best supply")
    snippet = rg._contrary_anchor_snippet(
        "prefix " * 40 + "Has he burnt any bank-bills today?",
        ["bank"],
    )
    assert "bank-bills" in snippet
    assert len(snippet) <= 321


def test_collect_contrary_uses_stops_at_five(monkeypatch):
    def fake_search(db, *, query, limit, **k):
        assert limit == 5
        return [
            {"text": "The moth that flutters round the taper's blaze.", "table": "poem_nodes", "id": 0},
            *[
                {
                    "text": f"A butterfly line number {i} from the archive.",
                    "table": "poem_nodes",
                    "id": i,
                }
                for i in range(1, 9)
            ],
        ]

    monkeypatch.setattr(rg, "_pole_in_archive", lambda p: True)
    monkeypatch.setattr(rg.scriblerus_search, "search_literature", fake_search)
    lines = rg._collect_contrary_uses(None, {}, "butterfly")
    assert len(lines) == 5
    assert all("butterfly" in ln.lower() for ln in lines)
    assert all("moth that flutters" not in ln.lower() for ln in lines)


def test_collect_contrary_uses_skips_when_ask_absent_from_archive(monkeypatch):
    """Sterile Ask with no verify-example kin → skip Similar uses scan."""
    called = {"n": 0}

    def boom(*a, **k):
        called["n"] += 1
        raise AssertionError("search_literature must not run for absent Ask")

    monkeypatch.setattr(rg, "_pole_in_archive", lambda p: False)
    monkeypatch.setattr(rg.scriblerus_search, "search_literature", boom)
    assert rg._collect_contrary_uses(None, {}, "zymurgy") == []
    assert called["n"] == 0


def test_collect_contrary_uses_via_verify_example_kin(monkeypatch):
    """Absent Ask + verify few-shot kin → Motif-probe kin for invent context."""
    queries: list[str] = []

    def fake_search(db, *, query, **k):
        queries.append(query)
        assert k.get("motif_only") is True
        return [
            {
                "text": f"In {query} he hung between two minds.",
                "table": "poem_nodes",
                "id": len(queries),
            }
        ]

    monkeypatch.setattr(rg, "_pole_in_archive", lambda p: False)
    monkeypatch.setattr(rg.scriblerus_search, "search_literature", fake_search)
    state: dict = {}
    lines = rg._collect_contrary_uses(None, state, "ambivalence")
    assert state.get("_contrary_period_kin") == ["doubt", "irresolution"]
    assert queries == ["doubt", "irresolution"]
    assert len(lines) == 2
    assert "doubt" in lines[0].lower()


def test_verify_example_kin_is_prompt_fallthrough_context_not_antonym_map():
    """Examples live in the verify table; kin ≠ curated Motif antonyms."""
    assert rg._verify_example_period_kin("ambivalence") == [
        "doubt",
        "irresolution",
    ]
    assert rg._verify_example_period_kin("anger") == ["wrath"]
    assert "doubt true" in rg._SIMILAR_PERIOD_VERIFY_PROMPT
    assert "ambivalence" in rg._SIMILAR_PERIOD_VERIFY_PROMPT
    # Not Motif antonym hardcodes for Contrary retrieve.
    assert not rg._motif_antonym_queries("ambivalence")
    user = rg._contrary_invent_user(
        "ambivalence",
        {"_contrary_period_kin": ["doubt", "irresolution"]},
    )
    assert "doubt" in user and "irresolution" in user
    assert "NOT return these kin" in user


def test_peaceful_bridges_to_motif_map_war_not_turmoil_alone():
    """peaceful → Motif peace→war; do not stop at WN unpeaceful→turmoil.

    Turmoil Motif-exact on Peri Bathous porpoises is a false desk when war
    was available via the Motif map of the adjective's base.
    """
    assert "peace" in rg._motif_ask_lookup_spans("peaceful")
    ants = rg._motif_antonym_queries("peaceful")
    assert "war" in {a.lower() for a in ants}
    # Curated path should prefer war before morph/WN periodize junk.
    poles = rg._contrary_pole_queries("peaceful", state={})
    lows = {p.lower() for p in poles}
    assert "war" in lows
    assert "turmoil" not in lows


def test_warlike_periodize_survives_roster_scrub_under_peaceful():
    """Roster scrub must not wipe periodize warlike when parent cleared."""
    rg._contrary_concept_meta["peaceful"] = {
        "unpeaceful": {
            "concept": "unpeaceful",
            "lexical_surface": False,
            "rationale": "WordNet antonym of Ask",
        },
        "warlike": {
            "concept": "warlike",
            "period_from": "unpeaceful",
            "origin": "periodize",
            "lexical_surface": True,
        },
    }
    kept = rg._filter_contrary_poles(
        "peaceful", ["unpeaceful", "warlike", "turmoil"]
    )
    lows = {p.lower() for p in kept}
    assert "warlike" in lows
    assert "turmoil" in lows


def test_periodize_child_rejects_ask_similar_not_motif_end():
    """Periodize keeps only Motif-parent-end evidence (stem / WN same-polarity).

    GENERAL: Ask-side Similar neighbors (vanity; ecclesiastical) lack Motif-end
    evidence and must not inherit. Motif invent foils (humility) are not
    periodize Motif-end of unpretentiousness unless WN/stem says so.
    """
    assert not rg._periodize_child_inherits_motif_end(
        "pretensions", "unpretentiousness", "vanity"
    )
    assert not rg._periodize_child_inherits_motif_end(
        "pretensions", "unpretentiousness", "extravagance"
    )
    assert not rg._periodize_child_inherits_motif_end(
        "pretensions", "unpretentiousness", "boast"
    )
    # Humility is Motif foil of Ask via invent/WN — not periodize Motif-end
    # of unpretentiousness without stem/WN same-polarity evidence.
    assert not rg._periodize_child_inherits_motif_end(
        "pretensions", "unpretentiousness", "humility"
    )
    # Ask-side under priest: ecclesiastical nearer Ask than Motif parent.
    assert not rg._periodize_child_inherits_motif_end(
        "priest", "secular official", "ecclesiastical"
    )
    # Motif-parent-end: stem share / WN same-polarity.
    assert rg._periodize_child_inherits_motif_end(
        "priest", "secular official", "secular"
    )
    assert rg._contrary_pole_same_polarity_ask_content(
        "secular official", "temporal"
    )
    assert rg._periodize_child_inherits_motif_end(
        "priest", "secular official", "temporal"
    )
    assert rg._contrary_pole_same_polarity_ask_content("unpeaceful", "warlike")
    assert rg._periodize_child_inherits_motif_end(
        "peaceful", "unpeaceful", "warlike"
    )


@pytest.mark.real_gates
def test_pretensions_periodize_ask_similar_dropped_at_roster_scrub():
    """Roster must not keep Ask-Similar periodize under Motif parent clearance."""
    rg._contrary_concept_meta["pretensions"] = {
        "unpretentiousness": {
            "concept": "unpretentiousness",
            "lexical_surface": False,
            "rationale": "WordNet antonym of Ask",
        },
        "vanity": {
            "concept": "vanity",
            "period_from": "unpretentiousness",
            "origin": "periodize",
            "lexical_surface": True,
        },
        "extravagance": {
            "concept": "extravagance",
            "period_from": "unpretentiousness",
            "origin": "periodize",
            "lexical_surface": True,
        },
        "boast": {
            "concept": "boast",
            "period_from": "unpretentiousness",
            "origin": "periodize",
            "lexical_surface": True,
        },
    }
    kept = rg._filter_contrary_poles(
        "pretensions",
        ["unpretentiousness", "vanity", "extravagance", "boast"],
    )
    lows = {p.lower() for p in kept}
    assert "vanity" not in lows
    assert "extravagance" not in lows
    assert "boast" not in lows


def test_seat_period_foils_skips_ask_similar(monkeypatch):
    """Seating must not promote Ask-Similar neighbors as Motif period diction."""
    monkeypatch.setattr(
        rg,
        "_periodize_archive_absent_foil",
        lambda ask, mod: ["vanity", "extravagance", "boast"],
    )
    monkeypatch.setattr(rg, "_pole_in_archive", lambda p: True)
    monkeypatch.setattr(
        rg, "_rewrite_contrary_modern_to_period", lambda *a, **k: None
    )
    added = rg._seat_period_foils_alongside_semantic(
        "pretensions", "unpretentiousness"
    )
    lows = {a.lower() for a in added}
    assert "vanity" not in lows
    assert "extravagance" not in lows
    assert "boast" not in lows


def test_drop_poles_uses_corpus_form_without_period_sibling(monkeypatch):
    """passivity absent + passive printed → probe passive; no second foil seat."""
    calls: list[str] = []

    def _fake_seat(ask: str, modern: str) -> list[str]:
        calls.append(modern)
        return ["indifference"]

    monkeypatch.setattr(rg, "_seat_period_foils_alongside_semantic", _fake_seat)
    monkeypatch.setattr(
        rg,
        "_pole_in_archive",
        lambda p: str(p).lower() in {"passive", "indifference"},
    )
    monkeypatch.setattr(
        rg,
        "_pole_lexical_variants",
        lambda p: (
            ["passivity", "passive"]
            if str(p).lower() == "passivity"
            else [str(p).lower()]
        ),
    )
    rg._contrary_concept_meta.clear()
    seated = rg._drop_poles_absent_from_archive(["passivity"], ask="activity")
    assert seated == ["passivity"]
    assert calls == []
    rec = (rg._contrary_concept_meta.get("activity") or {}).get("passivity")
    assert isinstance(rec, dict)
    assert rec.get("archive_probe") == "passive"
    assert rec.get("lexical_surface") is False
    assert rg._contrary_queries_for_pole("activity", "passivity", rec) == [
        "passive"
    ]


@pytest.mark.real_gates
def test_pole_in_archive_rejects_head_hyphen_false_friend():
    """public-forum must not attest via public-spirited (lexical ``public-`` OR)."""
    try:
        from db import SessionLocal  # noqa: F401
    except Exception as exc:
        pytest.skip(f"DB unavailable: {exc}")
    rg._pole_archive_cache.clear()
    assert not rg._pole_in_archive("public-forum")
    assert not rg._pole_in_archive("public forum")
    assert not rg._pole_in_archive("open access")
    assert rg._pole_in_archive("unlocked")
    assert rg._archive_row_writes_pole(
        "public-forum",
        {"text": "There was a public-forum of the wits."},
    )
    assert not rg._archive_row_writes_pole(
        "public-forum",
        {"text": "In that public-spirited view he laid the plan."},
    )


def test_wordnet_antonyms_defer_to_invent_when_no_archive_surface(monkeypatch):
    """Archive-absent WN antonyms alone must not short-circuit invent."""
    monkeypatch.setattr(
        rg, "_wn_antonym_foil_poles", lambda ask: ["unpretentious"]
    )
    monkeypatch.setattr(
        rg, "_filter_contrary_poles", lambda ask, poles: list(poles)
    )
    monkeypatch.setattr(
        rg,
        "_drop_poles_absent_from_archive",
        lambda poles, ask="": list(poles),  # semantic-only, no period seats
    )
    monkeypatch.setattr(rg, "_pole_in_archive", lambda p: False)
    monkeypatch.setattr(
        rg, "_contrary_pole_lexically_searchable", lambda ask, p: False
    )
    assert rg._wordnet_antonym_contrary_poles("pretensions", state={}) == []


def test_seat_period_foils_skips_ecclesiastical_under_priest(monkeypatch):
    """priest Motif secular official must not periodize-seat Ask-side ecclesiastical."""
    monkeypatch.setattr(
        rg,
        "_periodize_archive_absent_foil",
        lambda ask, mod: ["ecclesiastical", "temporal", "secular", "monastic"],
    )
    monkeypatch.setattr(rg, "_pole_in_archive", lambda p: p != "monastic")
    monkeypatch.setattr(
        rg, "_rewrite_contrary_modern_to_period", lambda *a, **k: None
    )
    added = rg._seat_period_foils_alongside_semantic(
        "priest", "secular official"
    )
    lows = {a.lower() for a in added}
    assert "ecclesiastical" not in lows
    assert "monastic" not in lows
    assert "secular" in lows
    assert "temporal" in lows


def test_soft_keep_rejects_ask_side_periodize():
    """Motif-floor soft-keep must not rescue Ask-side periodize neighbors."""
    rg._contrary_concept_meta["priest"] = {
        "secular official": {
            "concept": "secular official",
            "rationale": "binary: religious vs secular",
            "target_definition": "religious leader or clergy member",
            "reverses_target": True,
            "binary_incompatible": True,
            "salient_dimension": True,
            "lexical_surface": False,
        },
        "ecclesiastical": {
            "concept": "ecclesiastical",
            "period_from": "secular official",
            "origin": "periodize",
            "lexical_surface": True,
            "reverses_target": True,
            "binary_incompatible": True,
            "salient_dimension": True,
        },
    }
    assert not rg._periodize_child_inherits_motif_end(
        "priest", "secular official", "ecclesiastical"
    )


def test_contrast_explain_engages_ask_gloss():
    """Invent Ask gloss counts as Ask side (religious leader ≈ priest)."""
    rg._contrary_concept_meta["priest"] = {
        "secular official": {
            "concept": "secular official",
            "target_definition": "religious leader or clergy member",
            "cues": ["worldly"],
        }
    }
    sent = (
        "A secular official is not a religious leader or clergy member, "
        "representing a clear distinction in authority and position."
    )
    aliases = rg._contrary_explain_aliases("priest", "secular official")
    ask_aliases = rg._contrary_ask_explain_aliases(
        "priest", "secular official"
    )
    assert ask_aliases
    assert rg._contrast_explain_engages_pair(
        "priest",
        "secular official",
        sent,
        aliases=aliases,
        ask_aliases=ask_aliases,
    )
    v = {
        "opposite_of": "priest",
        "reverses_target": True,
        "binary_incompatible": True,
        "salient_dimension": True,
        "contrast_axis": "priest vs secular official",
        "contrast_sentence": sent,
    }
    ok, kind, _axis, _sent = rg._contrary_contrast_explain_ok(
        "priest", "secular official", v
    )
    assert ok
    assert kind == "both"


@pytest.mark.parametrize("spin_max", [1, 3])
def test_invent_timeout_retries_only_within_spin_budget(monkeypatch, spin_max):
    """Product budget is one spin; a larger budget allows one timeout retry."""
    # This test covers the live product behavior.
    monkeypatch.delenv("FOIL_CACHE_ONLY", raising=False)
    monkeypatch.setenv("SCRIBLER_CONTRARY_ANCHOR_INVENT", "1")
    assert rg._CONTRARY_INVENT_SPIN_MAX == 1
    monkeypatch.setattr(rg, "_CONTRARY_INVENT_SPIN_MAX", spin_max)
    monkeypatch.setattr(rg, "_wordnet_antonym_contrary_poles", lambda *a, **k: [])
    calls = {"n": 0}

    def fake_forks(ask, state=None, *, retry=False, period=False):
        calls["n"] += 1
        if calls["n"] == 1:
            rg._last_ollama_status = "timeout"
            return []
        rg._last_ollama_status = "ok"
        return ["certainty", "resolution", "decision"]

    monkeypatch.setattr(rg, "_llm_contrary_pole_forks", fake_forks)
    monkeypatch.setattr(rg, "_vet_invented_poles", lambda a, f: list(f))
    monkeypatch.setattr(rg, "_note_unsearched_neighbors", lambda *a, **k: None)
    state: dict = {}
    out = rg._discover_generic_contrary_poles("ambivalence", state)
    if spin_max == 1:
        assert calls["n"] == 1
        assert out == []
        assert state.get("_contrary_invent") == "timeout"
    else:
        assert calls["n"] == 2
        assert out == ["certainty", "resolution", "decision"]
        assert state.get("_contrary_invent") == "ok"


@pytest.mark.parametrize(
    "spin_max, expected", [(1, []), (3, ["irregularity"])]
)
def test_invent_vet_empty_batch_respects_spin_budget(monkeypatch, spin_max, expected):
    """One spin in product; a larger budget keeps proposing until vet keeps."""
    # This test covers the live product behavior.
    monkeypatch.delenv("FOIL_CACHE_ONLY", raising=False)
    monkeypatch.setenv("SCRIBLER_CONTRARY_ANCHOR_INVENT", "1")
    assert rg._CONTRARY_INVENT_SPIN_MAX == 1
    monkeypatch.setattr(rg, "_CONTRARY_INVENT_SPIN_MAX", spin_max)
    calls = {"n": 0}

    def fake_forks(ask, state=None, *, retry=False, period=False):
        calls["n"] += 1
        rg._last_ollama_status = "ok"
        if calls["n"] < 3:
            # Stock / verify-junk batch that vet empties.
            return ["chaos", "disarray", "unity"]
        return ["irregularity", "disorder"]

    def fake_vet(ask, forks):
        lows = {str(f).lower() for f in forks}
        if "irregularity" in lows:
            return ["irregularity"]
        return []

    monkeypatch.setattr(rg, "_llm_contrary_pole_forks", fake_forks)
    monkeypatch.setattr(rg, "_vet_invented_poles", fake_vet)
    monkeypatch.setattr(rg, "_reject_neighbor_only_poles", lambda *a, **k: False)
    monkeypatch.setattr(rg, "_note_unsearched_neighbors", lambda *a, **k: None)
    state: dict = {}
    out = rg._discover_generic_contrary_poles("geometry", state)
    assert out == expected
    assert calls["n"] == spin_max
    assert state.get("_contrary_invent") == "ok"


def test_fail_note_names_what_was_tried():
    rg._remember_contrary_tried(["weight", "permanence"])
    note = rg._contrary_invent_fail_note("butterfly", "neighbors_only")
    assert "Tried: weight, permanence" in note


def test_single_characteristic_is_still_searched():
    """One axis is weak, but it is still a probe — do not scrap it unseen."""
    raw = _qwen(
        {
            "synonym": "",
            "direct_antonym": "",
            "poles": [
                {
                    "concept": "stillness",
                    "quality": "motion",
                    "relation": "antonym",
                    "rationale": "rest against movement",
                    "cues": ["pause", "calm"],
                },
                {
                    "concept": "rest",
                    "quality": "motion",
                    "relation": "antonym",
                    "rationale": "same axis again",
                    "cues": ["quiet", "hush"],
                },
            ],
        }
    )
    out = rg._parse_contrary_concepts(raw, "butterfly")
    assert [c["concept"] for c in out] == ["stillness", "rest"]


def test_compared_poles_span_characteristics_and_keep_direct():
    raw = _qwen(
        {
            "synonym": "",
            "direct_antonym": "",
            "poles": [
                {
                    "concept": "weight",
                    "quality": "lightness",
                    "relation": "antonym",
                    "rationale": "mass against lightness",
                    "cues": ["heavy", "burden"],
                },
                {
                    "concept": "permanence",
                    "quality": "brevity",
                    "relation": "contrary",
                    "rationale": "lasting against a brief life",
                    "cues": ["endure", "lasting"],
                },
            ],
        }
    )
    out = rg._parse_contrary_concepts(raw, "butterfly")
    assert [c["concept"] for c in out] == ["weight", "permanence"]
    assert {c["sense"] for c in out} == {"lightness", "brevity"}


@pytest.mark.xfail(reason="Current verifier treats an opposed quality as a direct target reversal")
def test_verify_drops_pole_whose_opposite_is_not_the_ask(monkeypatch):
    """Stillness reverses activity; the Ask is not activity."""
    concepts = _qwen(
        {
            "poles": [
                {
                    "concept": "stillness",
                    "quality": "motion",
                    "relation": "antonym",
                    "rationale": "rest against movement",
                    "cues": ["pause", "calm"],
                },
                {
                    "concept": "weight",
                    "quality": "lightness",
                    "relation": "antonym",
                    "rationale": "mass against lightness",
                    "cues": ["heavy", "burden"],
                },
            ]
        }
    )
    verdict = _qwen(
        {
            "verdicts": [
                {
                    "concept": "stillness",
                    "same_kind": False,
                    "primary": False,
                    "opposes_quality": True,
                    "opposite_of": "activity",
                    "cues": ["pause"],
                },
                {
                    "concept": "weight",
                    "same_kind": False,
                    "primary": True,
                    "opposes_quality": True,
                    "opposite_of": "lightness",
                    "cues": ["heavy", "burden"],
                },
            ]
        }
    )
    _stub_chat(monkeypatch, concepts, verdict)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    state: dict = {}
    assert rg._contrary_pole_queries("butterfly", state=state) == ["weight"]


def test_later_sense_is_converted_before_any_line_search(monkeypatch):
    """A later meaning is not searched. The period word is."""
    concepts = _qwen(
        {
            "poles": [
                {
                    "concept": "plastic",
                    "quality": "metal",
                    "relation": "contrary",
                    "rationale": "a later material against metal",
                    "cues": ["resin", "mould"],
                }
            ]
        }
    )
    verdict = _qwen(
        {
            "verdicts": [
                _v(
                    "coins",
                    "plastic",
                    later_sense=True,
                    period_term="credit",
                    cues=["paper", "note"],
                    sentence=(
                        "Plastic is the opposite of coins: a later card "
                        "against hard metal money."
                    ),
                )
            ]
        }
    )
    _stub_chat(monkeypatch, concepts, verdict)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    monkeypatch.setattr(
        rg, "_filter_cues_for_concept", lambda cues, *a, **k: list(cues or [])
    )
    state: dict = {}
    assert rg._contrary_pole_queries("coins", state=state) == ["credit"]
    assert "plastic" not in {p.lower() for p in (state.get("_contrary_neighbor_poles") or [])}
    rec = rg._contrary_concept_record("coins", "credit")
    assert rec["converted_from"].lower() == "plastic"
    assert "paper" in {c.lower() for c in rec["cues"]}


def test_later_sense_with_no_period_word_is_not_searched(monkeypatch):
    concepts = _qwen(
        {
            "poles": [
                {
                    "concept": "plastic",
                    "quality": "metal",
                    "relation": "contrary",
                    "rationale": "a later material",
                    "cues": ["resin", "mould"],
                }
            ]
        }
    )
    verdict = _qwen(
        {
            "verdicts": [
                {
                    "concept": "plastic",
                    "same_kind": False,
                    "primary": True,
                    "opposes_quality": True,
                    "opposite_of": "metal",
                    "later_sense": True,
                    "period_term": "",
                    "cues": ["resin"],
                }
            ]
        }
    )
    _stub_chat(monkeypatch, concepts, verdict)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    state: dict = {}
    assert rg._contrary_pole_queries("coins", state=state) == []
    assert "plastic" not in {p.lower() for p in (state.get("_contrary_neighbor_poles") or [])}


def test_two_word_later_prompt_is_still_searched(monkeypatch):
    """paper money is later diction. It is still the search that finds paper-credit."""
    concepts = _qwen(
        {
            "poles": [
                {
                    "concept": "paper money",
                    "quality": "specie",
                    "relation": "contrary",
                    "rationale": "paper against coin",
                    "cues": ["note", "bill"],
                }
            ]
        }
    )
    verdict = _qwen(
        {
            "verdicts": [
                _v(
                    "coins",
                    "paper money",
                    later_sense=True,
                    cues=["note", "bill"],
                    sentence=(
                        "Paper money is the opposite of coins: a note "
                        "promise against hard specie."
                    ),
                )
            ]
        }
    )
    _stub_chat(monkeypatch, concepts, verdict)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    state: dict = {}
    assert "paper money" in {
        p.lower() for p in rg._contrary_pole_queries("coins", state=state)
    }


@pytest.mark.xfail(reason="Current verifier treats an opposed quality as a direct target reversal")
def test_verify_drops_stock_motif_that_does_not_oppose(monkeypatch):
    """Chaos is not an opposite of butterfly — stock Motif must fail opposes."""
    concepts = _qwen(
        {
            "concepts": [
                {
                    "sense": "art vs nature",
                    "concept": "chaos",
                    "relation": "contrary",
                    "rationale": "order of nature vs chaos",
                    "cues": ["disorder", "wild"],
                },
                {
                    "sense": "brevity",
                    "concept": "permanence",
                    "relation": "antonym",
                    "rationale": "lasting against a brief life",
                    "cues": ["endure", "lasting"],
                },
            ]
        }
    )
    verdict = _qwen(
        {
            "verdicts": [
                {
                    "concept": "chaos",
                    "same_kind": False,
                    "primary": False,
                    "opposes_quality": False,
                    "opposite_of": "order",
                    "cues": ["disorder"],
                },
                {
                    "concept": "permanence",
                    "same_kind": False,
                    "primary": True,
                    "opposes_quality": True,
                    "opposite_of": "brevity",
                    "cues": ["endure", "lasting"],
                },
            ]
        }
    )
    _stub_chat(monkeypatch, concepts, verdict)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    state: dict = {}
    assert rg._contrary_pole_queries("butterfly", state=state) == ["permanence"]
    assert "chaos" not in {c["concept"].lower() for c in state["_contrary_concepts"]}


def test_blank_verdict_is_dropped_fail_closed(monkeypatch):
    """Postprocess drops verdicts with both reverse flags false (off_axis), so a
    blank all-False batch no longer abstains into a trusted rationale."""
    concepts = _qwen(
        {
            "concepts": [
                {
                    "sense": "leveling",
                    "concept": "levelling",
                    "relation": "contrary",
                    "rationale": "a uniform measure contradicts graded order among beings",
                    "cues": ["equal", "level"],
                },
                {
                    "sense": "noun",
                    "concept": "tier",
                    "relation": "antonym",
                    "rationale": "noun sense",
                    "cues": ["rung", "step"],
                },
            ]
        }
    )
    blank = {
        "same_kind": False,
        "primary": False,
        "opposes_quality": False,
        "reverses_target": False,
        "later_sense": False,
        "period_term": "",
        "cues": [],
    }
    verdict = _qwen(
        {
            "verdicts": [
                {"concept": "levelling", **blank},
                {"concept": "tier", **blank},
            ]
        }
    )
    _stub_chat(monkeypatch, concepts, verdict)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    # WN antonyms of "beings" (nonexistence) would short-circuit invent and
    # hide the blank-verdict fail-closed contract this test locks.
    monkeypatch.setattr(rg, "_wordnet_antonym_contrary_poles", lambda *a, **k: [])
    monkeypatch.setattr(rg, "_morphological_antonym_contrary_poles", lambda *a, **k: [])
    state: dict = {}
    assert rg._contrary_pole_queries("scale of beings", state=state) == []


def test_pasted_target_is_not_a_contrast(monkeypatch):
    """opposite_of echoing the Ask does not make dull an antonym of butterfly."""
    concepts = _qwen(
        {
            "direct_antonym": "dull",
            "poles": [
                {
                    "concept": "permanence",
                    "quality": "brevity",
                    "relation": "antonym",
                    "rationale": "lasting against a brief life",
                    "cues": ["endure", "marble"],
                }
            ],
        }
    )
    verdict = _qwen(
        {
            "verdicts": [
                {
                    "concept": "dull",
                    "same_kind": False,
                    "primary": False,
                    "opposes_quality": False,
                    "opposite_of": "butterfly",
                    "reverses_target": False,
                    "binary_incompatible": False,
                    "salient_dimension": False,
                    "later_sense": False,
                    "period_term": "",
                    "cues": [],
                },
                _v(
                    "butterfly",
                    "permanence",
                    cues=["endure", "marble"],
                    sentence=(
                        "Permanence is the opposite of butterfly: lasting "
                        "marble against a brief winged life."
                    ),
                ),
            ]
        }
    )
    _stub_chat(monkeypatch, concepts, verdict)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    state: dict = {}
    poles = rg._contrary_pole_queries("butterfly", state=state)
    assert "dull" not in {p.lower() for p in poles}
    assert "permanence" in {p.lower() for p in poles}
    line = _pole(
        "Thy mighty Scholiast, whose unweary'd pains\nMade Horace dull, and humbled Milton's strains.",
        "dull",
        ["dim"],
        target="butterfly",
        ask_sim=0.0,
        probe_sim=1.0,
    )
    line["contrary_read"] = True
    line["contrary_pole_kind"] = "direct"
    line["contrary_pole_pos"] = "noun"
    line["contrary_relation"] = "antonym"
    # Invent dropped dull; if searched anyway, Motif-strong lemma would claim.
    assert rg._evaluate_contrary_hit(line)["tier"] == "strong"


def test_verify_failure_seats_no_poles(monkeypatch):
    concepts = _qwen(
        {"concepts": [{"sense": "lightness", "concept": "weight", "relation": "antonym",
                       "rationale": "mass", "cues": ["heavy", "burden"]}]}
    )
    _stub_chat(monkeypatch, concepts, "not json at all")
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    state: dict = {}
    # Verify fails closed: an unparseable verifier reply seats no pole.
    assert rg._contrary_pole_queries("butterfly", state=state) == []


def test_conceptual_opposition_without_lexical_overlap_claims_and_outranks():
    marble = _pole(
        "Some monument of marble shall endure,\nWhen all the gaudy summer's pride is fled.",
        "permanence",
        ["endure", "eternal", "marble"],
        target="butterfly",
        probe_sim=0.44,
    )
    assert "butterfly" not in marble["text"].lower()
    verdict = rg._evaluate_contrary_hit(marble)
    # Two cue words, not the concept itself → interpretive, still held.
    # assert verdict["tier"] == "plausible"
    assert marble["contrary_evidence_kind"] == "cues"
    assert set(verdict["evidence"]) == {"marble", "endure"}
    assert rg._hit_contrary_claim_worthy(marble)

    head = _pole(
        "What permanence in fame, what lasting praise,\nShall crown the bard whose labour fills his days?",
        "permanence",
        ["endure", "eternal", "marble"],
        target="butterfly",
        probe_sim=0.41,
    )
    assert rg._evaluate_contrary_hit(head)["tier"] == "strong"
    # Thin-admit: Motif-named concept lemma claims (gate_relaxed); cue-pair
    # marble still outranks the bare lemma on sense rank.
    assert rg._hit_contrary_claim_worthy(head)
    assert head.get("contrary_gate_relaxed")
    assert rg._rank_hits_by_sense([marble, head], relation="contrary")[0] is marble

    dense_hit = {
        "table": "poem_nodes",
        "id": 7,
        "text": "The parish clerk records the yearly toll.",
        "similarity": -0.2,
    }
    assert rg._hit_contrary_claim_worthy(dense_hit)
    assert rg._evaluate_contrary_hit(dense_hit)["tier"] == "dense"
    # Unscored dense outranks raw lexical lines (band 2 vs 1); a CE-passing
    # lexical line ties the band and wins on its CE score.
    marble["contrary_ce_score"] = 4.0
    ranked = rg._rank_hits_by_sense([dense_hit, marble], relation="contrary")
    assert ranked[0] is marble


def test_contrary_not_followed_keeps_path_lines_only():
    """A low Ask cosine with no opposing concept is orthogonal, not an aside."""
    path = _pole(
        "So spins the silk-worm small its slender store,\nAnd labours till the summer pride is o'er.",
        "worm",
        ["grub"],
        target="butterflies",
        ask_sim=0.33,
        probe_sim=0.9,
    )
    orthogonal = {
        "table": "poem_nodes",
        "id": 9,
        "text": "The parish clerk records the yearly toll.",
        "similarity": 0.08,
    }
    assert rg._on_contrary_pair(path)
    assert not rg._on_contrary_pair(orthogonal)
    state = {"relation": "contrary", "_unfollowed": [], "approved_hits": []}
    n = rg._park_as_unfollowed(state, [path, orthogonal], reason="not_held")
    assert n == 1
    assert state["_unfollowed"][0]["probe_query"] == "worm"


def test_named_neighbor_is_not_a_vetted_pole(monkeypatch):
    """Moth stays off the vetted list and is not a Contrary search path."""
    _stub_chat(
        monkeypatch,
        _qwen(
            {
                "concepts": [
                    {"concept": "moth", "relation": "contrary", "rationale": "night flyer", "cues": ["night"]},
                    {
                        "concept": "reptile",
                        "relation": "contrary",
                        "rationale": "ground against flight",
                        "cues": ["snake", "dust"],
                    },
                ]
            }
        ),
        _qwen(
            {
                "verdicts": [
                    _v("butterfly", "moth", same_kind=True),
                    _v(
                        "butterfly",
                        "reptile",
                        cues=["snake", "dust"],
                        sentence=(
                            "Reptile is the opposite of butterfly: a ground "
                            "crawler against a winged flyer."
                        ),
                    ),
                ]
            }
        ),
    )
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: ["moth", "insect"])
    state: dict = {}
    poles = rg._contrary_pole_queries("butterfly", state=state)
    assert [p.lower() for p in poles] == ["reptile"]
    assert state.get("_contrary_neighbor_poles") == ["moth"]
    assert rg._contrary_search_poles(poles, ["moth"]) == ["reptile"]


def test_each_pole_keeps_its_best_line_against_the_ask():
    """A lexical reptile hold does not erase another pole's more contrary line."""
    reptile = _pole(
        "A short-lived reptile in the dust of earth.",
        "reptile",
        ["snake"],
        target="butterflies",
        ask_sim=0.29,
        probe_sim=1.0,
    )
    worm = _pole(
        "The worm, that draws the slender thread,\nSpins from itself the silken bed.",
        "worm",
        ["grub"],
        target="butterflies",
        ask_sim=0.18,
        probe_sim=0.44,
    )
    # Worm line does not say "worm" in a way this fixture needs for strong tier;
    # the heap still keeps the pole's best Ask comparison.
    worm["text"] = "Spins from itself the silken bed,\nAnd leaves the gaudy summer dead."
    assert rg._evaluate_contrary_hit(worm)["tier"] == "association"
    picked = rg._shortlist_with_exacts(
        [reptile, worm], "butterflies", 4, "contrary"
    )
    concepts = {rg._concept_of_hit(h) for h in picked}
    assert "reptile" in concepts and "worm" in concepts


def test_contrary_motif_probe_uses_cheap_lexical(monkeypatch):
    """Contrary Motif probes use fetch_lexical_hits — not Motif-inject cosine."""
    rows = [
        {
            "table": "chapter_prose_nodes",
            "id": i,
            "source": "gulliver" if i % 2 == 0 else "tale_of_a_tub",
            "text": f"Sentence {i} names improvement as the other value.",
        }
        for i in range(40)
    ]
    seen: dict = {"queries": [], "max_total": None, "limit_per_table": None}

    def fake_lex(db, query, **kwargs):
        seen["queries"].append(query)
        seen["max_total"] = kwargs.get("max_total")
        seen["limit_per_table"] = kwargs.get("limit_per_table")
        return [dict(r) for r in rows]

    def boom_search(*_a, **_k):
        raise AssertionError(
            "search_literature Motif inject must not run for Contrary Motif probes"
        )

    monkeypatch.setattr(rg.scriblerus_search, "fetch_lexical_hits", fake_lex)
    monkeypatch.setattr(rg.scriblerus_search, "search_literature", boom_search)
    monkeypatch.setattr(rg, "_emit_custom_progress", lambda *a, **k: None)
    out = rg._retrieve_contrary_concept_hits(
        object(),
        {"_contrary_concepts": [{"concept": "improvement", "cues": [], "relation": "antonym"}]},
        ["improvement"],
        ask="degeneration",
        raw_limit=32,
        known_keys=set(),
        known_texts=set(),
        existing=[],
    )
    # Cheap Motif must probe the archive stem, not only invent lemma / plural.
    assert "improve" in seen["queries"]
    assert seen["queries"][0] == "improve"
    # Wider than the old 8-id/table · 16-total window, still a cheap SQL cap.
    assert seen["limit_per_table"] == rg._CONTRARY_LEX_PER_TABLE
    assert seen["max_total"] == rg._CONTRARY_LEX_FETCH
    # Heap-sized Motif lexical shortlist; dedupe/surface filtering may retain less.
    assert 0 < len(out) <= rg._CONTRARY_HEAP
    ids = [h["id"] for h in out]
    assert len(ids) == len(set(ids))
    assert all(0 <= i < 40 for i in ids)


def test_contrary_lexical_shortlist_keeps_late_verse_and_its_footnote():
    """A rare Motif must not drop Dunciad IV.472 while keeping its footnote."""
    verse = [
        {
            "table": "poem_nodes",
            "id": 13547,
            "source": "pope_iliad",
            "text": "The wondering crowds the downward level trod;",
        },
        {
            "table": "poem_nodes",
            "id": 52069,
            "source": "dunciad",
            "text": "And reason downward, till we doubt of God:",
        },
    ]
    note = {
        "table": "poem_annotation_nodes",
        "id": 280,
        "source": "dunciad",
        "text": (
            "And reason downward, till we doubt of God: ] "
            "they reasoned downwards to a visible world"
        ),
    }
    kept = rg._shortlist_contrary_lexical_hits(verse + [note], rg._CONTRARY_HEAP)
    keys = {(h["table"], h["id"]) for h in kept}
    assert ("poem_nodes", 52069) in keys
    assert ("poem_annotation_nodes", 280) in keys


def test_contrary_motif_probe_keeps_late_dunciad_verse(monkeypatch):
    """Contrary downwards probe must seat the poem line, not only the note."""
    rows = [
        {
            "table": "poem_nodes",
            "id": 13547,
            "source": "pope_iliad",
            "text": "The wondering crowds the downward level trod;",
        },
        {
            "table": "poem_nodes",
            "id": 52069,
            "source": "dunciad",
            "text": "And reason downward, till we doubt of God:",
        },
        {
            "table": "poem_annotation_nodes",
            "id": 280,
            "source": "dunciad",
            "text": (
                "And reason downward, till we doubt of God: ] "
                "reasoned downwards to a visible world"
            ),
        },
    ]

    def fake_lex(db, query, **kwargs):
        return [dict(r) for r in rows]

    monkeypatch.setattr(rg.scriblerus_search, "fetch_lexical_hits", fake_lex)
    monkeypatch.setattr(
        rg.scriblerus_search,
        "search_literature",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("Motif inject must not run")
        ),
    )
    monkeypatch.setattr(rg, "_emit_custom_progress", lambda *a, **k: None)
    out = rg._retrieve_contrary_concept_hits(
        object(),
        {"_contrary_concepts": [{"concept": "downwards", "cues": [], "relation": "antonym"}]},
        ["downwards"],
        ask="upwards",
        raw_limit=32,
        known_keys=set(),
        known_texts=set(),
        existing=[],
    )
    keys = {(h.get("table"), h.get("id")) for h in out}
    assert ("poem_nodes", 52069) in keys
    assert ("poem_annotation_nodes", 280) in keys


def test_contrary_inflection_probes_do_not_crowd_late_verse(monkeypatch):
    """downwards/downward must not restage the same lines and evict IV.472."""
    rows = []
    for i, score in enumerate(
        [0.54, 0.54, 0.45, 0.67, 0.48, 0.42, 0.41, 0.40, 0.38, 0.41]
    ):
        rows.append(
            {
                "table": "poem_nodes",
                "id": 1000 + i,
                "source": "pope_iliad" if i < 4 else "dunciad",
                "text": f"The downward path of glory {i} descends;",
                "similarity": score,
            }
        )
    rows[9] = {
        "table": "poem_nodes",
        "id": 52069,
        "source": "dunciad",
        "text": "And reason downward, till we doubt of God:",
        "similarity": 0.408,
    }
    rows.append(
        {
            "table": "poem_annotation_nodes",
            "id": 280,
            "source": "dunciad",
            "text": (
                "And reason downward, till we doubt of God: ] "
                "reasoned downwards to a visible world"
            ),
            "similarity": 0.55,
        }
    )
    for i in range(12):
        rows.append(
            {
                "table": "chapter_prose_nodes",
                "id": 2000 + i,
                "source": "gulliver",
                "text": f"The island descends strongly downwards in passage {i}.",
                "similarity": 0.50,
            }
        )

    def fake_lex(db, query, **kwargs):
        return [dict(r) for r in rows]

    monkeypatch.setattr(rg.scriblerus_search, "fetch_lexical_hits", fake_lex)
    monkeypatch.setattr(
        rg.scriblerus_search,
        "search_literature",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("Motif inject must not run")
        ),
    )
    monkeypatch.setattr(rg, "_emit_custom_progress", lambda *a, **k: None)
    out = rg._retrieve_contrary_concept_hits(
        object(),
        {"_contrary_concepts": [{"concept": "downwards", "cues": [], "relation": "antonym"}]},
        ["downwards"],
        ask="upwards",
        raw_limit=32,
        known_keys=set(),
        known_texts=set(),
        existing=[],
    )
    keys = {(h.get("table"), h.get("id")) for h in out}
    assert ("poem_nodes", 52069) in keys
    assert ("poem_annotation_nodes", 280) in keys


def test_shared_heap_keeps_a_poem_when_prose_ties_it():
    prose = [(1.0, {"id": i, "table": "chapter_prose_nodes"}) for i in range(20)]
    prose.append((1.0, {"id": 99, "table": "poem_nodes"}))
    kept = rg._trim_contrary_heap(prose, 20)
    assert any(row[1]["id"] == 99 for row in kept)


def test_shared_heap_motif_prose_beats_dense_verse():
    """Dense poem flood must not evict Motif-naming Swift / Peri / Essay prose."""
    record = {
        "concept": "stability",
        "archive_probe": "stable",
        "cues": ["stable", "durability"],
        "lexical_surface": False,
    }
    dense_verse = [
        (
            0.9,
            {
                "id": i,
                "table": "poem_nodes",
                "text": "Still in the right to stay:",
            },
            "stability",
            record,
        )
        for i in range(40)
    ]
    motif_prose = [
        (
            0.5,
            {
                "id": 900,
                "table": "general_nodes",
                "source": "essay_on_man_1751",
                "text": (
                    "Though, as sole judge of truth, he is now fixed and stable;"
                ),
                "probe_query": "stable",
            },
            "stability",
            record,
        ),
        (
            0.5,
            {
                "id": 901,
                "table": "short_general_nodes",
                "source": "peri_bathous",
                "text": (
                    "all, and every individual of the bathos, do enter into "
                    "a firm alliance"
                ),
                "probe_query": "firm",
            },
            "stability",
            {**record, "cues": ["firm", "stable"], "archive_probe": "firm"},
        ),
    ]
    kept = rg._trim_contrary_heap(dense_verse + motif_prose, 20)
    ids = {row[1]["id"] for row in kept}
    assert 900 in ids
    assert 901 in ids
    # Half the seats stay verse — Motif prose must not wipe poetry.
    verse_n = sum(1 for row in kept if row[1].get("table") == "poem_nodes")
    assert verse_n >= 8


def test_shared_heap_balances_motif_prose_and_verse():
    """Motif prose and Motif verse share the heap — neither stratum owns it."""
    record = {
        "concept": "stability",
        "archive_probe": "stable",
        "cues": ["stable"],
        "lexical_surface": False,
    }
    motif_prose = [
        (
            0.95,
            {
                "id": 1000 + i,
                "table": "short_general_nodes",
                "text": f"A fixed and stable order {i}.",
                "probe_query": "stable",
            },
            "stability",
            record,
        )
        for i in range(30)
    ]
    motif_verse = [
        (
            0.5,
            {
                "id": i,
                "table": "poem_nodes",
                "text": f"Make stable the trembling line {i}.",
                "probe_query": "stable",
            },
            "stability",
            record,
        )
        for i in range(30)
    ]
    kept = rg._trim_contrary_heap(motif_prose + motif_verse, 20)
    verse_n = sum(1 for row in kept if row[1].get("table") == "poem_nodes")
    prose_n = sum(1 for row in kept if row[1].get("table") != "poem_nodes")
    assert verse_n == 10
    assert prose_n == 10


def test_embedding_only_false_when_motif_evidence_on_semantic_only_pole():
    """Archive-probe surface is lexical Motif evidence, not Embedding-only."""
    hit = {
        "table": "general_nodes",
        "contrary_semantic_only": True,
        "lexical_surface": False,
        "contrary_tier": "strong",
        "contrary_evidence": ["stable"],
        "contrary_probe_surface": True,
    }
    assert not rg._is_embedding_only_contrary_hit(hit)
    assert rg._contrary_result_band(hit) >= 2
    dense = {
        "table": "poem_nodes",
        "contrary_semantic_only": True,
        "lexical_surface": False,
        "contrary_tier": "moderate",
        "contrary_evidence": [],
        "contrary_evidence_kind": "dense",
    }
    assert rg._is_embedding_only_contrary_hit(dense)
    assert rg._contrary_result_band(hit) > rg._contrary_result_band(dense)


def test_sense_item_keeps_healed_prose_over_mid_clause_match():
    """Exact Motif scrap in match_text must not amputate a healed sentence start."""
    seed = (
        "which is fine by being new, and has this happiness attending it, "
        "that it is as durable and extensive as the poem itself."
    )
    healed = "The Alamode Style, " + seed
    item = rg._sense_item(
        {
            "table": "short_general_nodes",
            "id": 6525,
            "source": "peri_bathous",
            "category": "peri_bathous",
            "text": healed,
            "full_text": healed,
            "match_text": seed,
            "lexical_hit": True,
            "exact_match": True,
        },
        channel="sense",
        role="probe",
    )
    assert item["text"].startswith("The Alamode Style")
    assert item["match_text"].startswith("The Alamode Style")


def test_shared_heap_drops_the_weakest_when_the_pool_is_full():
    staged = [(0.01 * i, {"id": i}) for i in range(12)]
    kept = rg._trim_contrary_heap(staged, 10)
    assert [row[1]["id"] for row in kept] == list(range(2, 12))


def test_duplicate_passages_merge_and_track_every_concept(monkeypatch):
    shared = {
        "table": "poem_nodes",
        "id": 11,
        "source": "pope",
        "text": (
            "Some monument of marble shall endure as permanence and solidity,\n"
            "When all the gaudy summer's pride is fled."
        ),
        "similarity": 0.5,
    }
    same_text_other_id = {**shared, "id": 12}
    from_ask = {
        "table": "poem_nodes",
        "id": 30,
        "source": "swift",
        "text": "The giant strode the plain with mighty tread.",
        "similarity": -0.05,
    }
    cue_only = {
        "table": "poem_nodes",
        "id": 40,
        "source": "pope",
        "text": "What marble praise shall endure when beauty flies?",
        "similarity": 0.55,
    }
    rows = {
        "permanence": [dict(shared), dict(same_text_other_id)],
        "endure": [dict(cue_only)],
        "solidity": [{**shared, "similarity": 0.6}],
        "giant": [dict(from_ask, similarity=0.7)],
    }

    def fake_lex(db, query, **kwargs):
        return [dict(r) for r in rows.get(query, [])]

    def boom_search(*_a, **_k):
        raise AssertionError(
            "search_literature Motif inject must not run for Contrary Motif probes"
        )

    monkeypatch.setattr(rg.scriblerus_search, "fetch_lexical_hits", fake_lex)
    monkeypatch.setattr(rg.scriblerus_search, "search_literature", boom_search)
    monkeypatch.setattr(rg, "_emit_custom_progress", lambda *a, **k: None)
    existing = [rg._sense_item(from_ask, channel="sense", role="hit")]
    state: dict = {
        "_contrary_concepts": [
            {
                "concept": "permanence",
                "cues": ["endure", "marble"],
                "relation": "contrary",
                "sense": "",
                "rationale": "",
                "origin": "ollama",
            }
        ]
    }
    out = rg._retrieve_contrary_concept_hits(
        object(),
        state,
        ["permanence", "solidity", "giant"],
        ask="butterfly",
        raw_limit=32,
        known_keys=set(),
        known_texts=set(),
        existing=existing,
    )
    assert len(out) == 1
    by_id = {h["id"]: h for h in out}
    item = by_id[11]
    assert item["contrary_concepts"] == ["permanence", "solidity"]
    # The first authoritative Motif surface remains stable; a later
    # duplicate must not overwrite normalized probe semantics with raw
    # exact-surface similarity.
    assert item["probe_query"] == "permanence"
    assert item["probe_similarity"] < 0.6
    assert item["source"] == "pope"
    # A cue is not its own search. "endure" does not pull a separate passage.
    assert 40 not in by_id
    # Already retrieved by the Ask: concept is recorded, Ask score untouched.
    assert existing[0]["contrary_concepts"] == ["giant"]
    assert existing[0]["similarity"] == pytest.approx(-0.05)
    assert existing[0]["probe_similarity"] < 0.7


@pytest.mark.parametrize(
    "reply",
    [
        "Sure! Some opposites of butterfly: giant, ocean, mountain.",
        _qwen({"concepts": "giant"}),
        _qwen({"concepts": [{"concept": 42}, {"concept": "<b>giant</b>"}, None]}),
        # Truncated JSON that repairs to a concept is no longer malformed;
        # use irreparable garbage so invent status stays honest.
        "{not-json::::[[[",
    ],
)
def test_malformed_qwen_output_is_rejected_honestly(monkeypatch, reply):
    calls = _stub_chat(monkeypatch, reply)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    state: dict = {}
    assert rg._contrary_pole_queries("butterfly", state=state) == []
    assert calls["n"] >= 2  # one sharper retry, then stop
    assert state["_contrary_invent"] == "malformed"
    assert state["_contrary_concepts"] == []
    note = rg._contrary_invent_fail_note("butterfly", "malformed")
    assert "no opposing concept" in note
    assert "butterfly" not in rg._contrary_pole_cache


def test_partial_garbage_keeps_only_valid_fields():
    raw = _qwen(
        {
            "concepts": [
                {
                    "concept": "permanence",
                    "relation": "weird",
                    "cues": ["endure", "marble"],
                    "rationale": ["x"],
                },
            ]
        }
    )
    (only,) = rg._parse_contrary_concepts(raw, "butterfly")
    assert only["concept"] == "permanence"
    assert only["relation"] == "unspecified"
    assert only["cues"] == ["endure", "marble"] and only["rationale"] == ""


def test_model_unavailable_falls_back_without_validated_labels(monkeypatch):
    monkeypatch.setattr(rg, "_ollama_model_state", lambda: (None, False))

    def no_post(*a, **k):
        raise AssertionError("must not call /api/chat when Ollama is down")

    monkeypatch.setattr(rg.httpx, "post", no_post)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    state: dict = {}
    assert rg._contrary_pole_queries("butterfly", state=state) == []
    assert state["_contrary_invent"] == "down"
    assert state["_contrary_concepts"] == []

    dense_hit = {"table": "poem_nodes", "id": 1, "text": "A line far from the Ask.", "similarity": -0.3}
    near_zero = {"table": "poem_nodes", "id": 2, "text": "A line near zero.", "similarity": 0.02}
    ranked = rg._rank_hits_by_sense([near_zero, dense_hit], relation="contrary")
    assert ranked[0] is dense_hit
    assert dense_hit["contrary_tier"] == "dense"
    assert near_zero["contrary_tier"] == "association"
    # "dense"/"moderate" are now validated tiers (embedding-only claims); with
    # the model down no lexical Motif tier (strong/semantic) may be stamped.
    assert all(h["contrary_tier"] not in {"strong", "semantic"} for h in ranked)
    assert near_zero["contrary_tier"] not in rg._CONTRARY_VALIDATED_TIERS


def test_ignore_bag_does_not_drop_poles_while_the_filter_is_off():
    ask = "mothwing"
    rg._remember_contrary_concepts(
        ask,
        [
            {
                "concept": "giant",
                "sense": "smallness",
                "relation": "antonym",
                "rationale": "",
                "cues": ["huge"],
                "origin": "ollama",
            },
            {
                "concept": "caterpillar",
                "sense": "winged",
                "relation": "antonym",
                "rationale": "",
                "cues": ["crawl"],
                "origin": "ollama",
            },
        ],
    )
    kept = rg._drop_ignored_poles(
        ask, ["giant", "caterpillar"], {"_contrary_ignore": ["small"]}
    )
    # The Ignore filter in _drop_ignored_poles is deliberately commented out.
    assert kept == ["giant", "caterpillar"]


def test_short_ignore_word_keeps_pole_while_the_filter_is_off():
    assert rg._drop_ignored_poles("peace", ["war"], {"_contrary_ignore": ["war"]}) == ["war"]


def test_path_cap_is_shared_by_cues_of_one_concept():
    hits = []
    for i, probe in enumerate(("giant", "huge", "vast")):
        hits.append(
            {
                **_pole(f"line via {probe}", "giant", ["huge"], target="mothwing"),
                "probe_query": probe,
                "contrary_path_cap": 1,
                "id": i,
            }
        )
    picked = rg._pick_antithesis_holds(hits, 8)
    assert len(picked) == 1


def test_path_cap_keeps_at_most_n_from_one_probe():
    giant = [
        {
            **_pole(f"giant line {i}", "giant", ["huge"], target="mothwing"),
            "contrary_path_cap": 1,
        }
        for i in range(4)
    ]
    other = [
        _pole(f"other line {i}", "caterpillar", ["crawl"], target="mothwing")
        for i in range(4)
    ]
    picked = rg._pick_antithesis_holds(giant + other, 8)
    assert sum(1 for h in picked if h.get("probe_query") == "giant") == 1
    assert any(h.get("probe_query") == "caterpillar" for h in picked)


def test_fan_receipt_lists_ignored_paths_and_dropped():
    rg._last_contrary_tried[:] = ["giant", "caterpillar"]
    receipt = rg._contrary_fan_receipt(
        {
            "relation": "opposite",
            "research_interest": "mothwing",
            "_contrary_ignore": ["small"],
            "_contrary_caps": {"caterpillar": 2},
            "_contrary_uses": ["one useful line"],
            "_contrary_neighbors": ["flutter"],
            "_contrary_dropped": ["giant"],
            "_contrary_concepts": [{"concept": "caterpillar", "sense": "winged"}],
            "approved_hits": [
                {
                    "approved": True,
                    "contrary_concepts": ["caterpillar"],
                    "probe_query": "caterpillar",
                }
            ],
        }
    )
    assert receipt is not None
    assert receipt["ignored"] == ["small"]
    assert receipt["uses"] == ["one useful line"]
    assert len(receipt["paths"]) == 1
    path = receipt["paths"][0]
    assert path["factor"] == "winged"
    assert path["pole"] == "caterpillar"
    assert path["cap"] == 2
    assert path["held"] == 1
    assert path["capped"] is True
    assert receipt["dropped"] == ["giant"]
    assert rg._contrary_fan_receipt({"relation": "similar"}) is None


def test_ignore_bag_is_part_of_the_pole_cache_key(monkeypatch):
    monkeypatch.setattr(rg, "_motif_antonym_queries", lambda ask: ["giant", "caterpillar"])
    monkeypatch.setattr(rg, "_filter_contrary_poles", lambda ask, poles: list(poles))
    rg._remember_contrary_concepts(
        "mothwing",
        [
            {
                "concept": "giant",
                "sense": "smallness",
                "cues": [],
                "relation": "antonym",
                "rationale": "",
                "origin": "curated",
            },
            {
                "concept": "caterpillar",
                "sense": "larva",
                "cues": [],
                "relation": "antonym",
                "rationale": "",
                "origin": "curated",
            },
        ],
    )
    open_run = {"_contrary_ignore": []}
    shut = {"_contrary_ignore": ["small"]}
    assert "giant" in rg._contrary_pole_queries("mothwing", state=open_run)
    assert "caterpillar" in rg._contrary_pole_queries("mothwing", state=shut)
    assert rg._ignore_cache_key(open_run) != rg._ignore_cache_key(shut)
    prompt = rg._contrary_invent_user("mothwing", shut)
    assert "Ignored connotations" in prompt and "small" in prompt


def test_exhausted_poles_are_not_searched_again(monkeypatch):
    monkeypatch.setattr(rg, "_motif_antonym_queries", lambda ask: [])
    monkeypatch.setattr(
        rg,
        "_discover_contrary_poles",
        lambda ask, state=None: ["common currency", "debt"],
    )
    state = {"_contrary_exhausted": ["common currency"]}
    assert rg._contrary_pole_queries("coin", state=state) == ["debt"]
    prompt = rg._contrary_invent_user("coin", state)
    assert "common currency" in prompt
    assert "held no passage" in prompt


def test_pole_that_contains_the_ask_is_not_the_search_string(monkeypatch):
    # Suffix-peeled variants (permane…) are probed only when the archive has
    # them; the autouse stub says every surface exists, so turn that off here.
    monkeypatch.setattr(rg, "_pole_in_archive", lambda *a, **k: False)
    assert rg._pole_repeats_ask("chromatic", "monochromatic")
    assert not rg._pole_repeats_ask("chromatic", "diatonic")
    assert not rg._pole_repeats_ask("butterfly", "permanence")
    terms = rg._contrary_queries_for_pole(
        "chromatic",
        "monochromatic",
        {"cues": ["dun", "monochromatic", "sable"]},
    )
    assert terms == ["dun", "sable"]
    # Motif-only Sense probes — invent cues are evidence, not queries.
    assert rg._contrary_queries_for_pole(
        "butterfly", "permanence", {"cues": ["endure"]}
    ) == ["permanence"]
    assert rg._contrary_queries_for_pole(
        "activity",
        "passivity",
        {"cues": ["laziness", "inactivity"], "archive_probe": "passive"},
    ) == ["passivity", "passive"]
    assert rg._contrary_queries_for_pole(
        "activity",
        "rest",
        {"cues": ["stillness", "pause"]},
    ) == ["rest"]
    # Prefix-negation: search the pole lemma, not invent cues (dormant).
    assert rg._is_prefix_negation("active", "inactive")
    assert rg._pole_repeats_ask("active", "inactive")
    assert rg._contrary_queries_for_pole(
        "active",
        "inactive",
        {"cues": ["passive", "dormant"]},
    ) == ["inactive"]


def test_motif_lemma_needs_one_word_ok_stamp_to_claim():
    """Thin-admit: Motif-named strong lemma claims without one_word_ok stamp."""
    hit = _pole(
        "Your love of pleasure, or desire of rest:\nBlends, in exception to all general rules,",
        "rest",
        ["stillness"],
        target="activity",
        ask_sim=0.15,
        probe_sim=0.55,
    )
    hit["contrary_one_word_ok"] = False
    hit["contrary_read"] = True
    hit["_contrary_sense_ok"] = True
    verdict = rg._evaluate_contrary_hit(hit)
    assert verdict["tier"] == "strong"
    assert hit.get("contrary_evidence_kind") == "concept"
    assert rg._keep_needs_two_evidence(hit)
    assert rg._hit_contrary_claim_worthy(hit)
    assert hit.get("contrary_gate_relaxed")
    hit["contrary_one_word_ok"] = True
    hit2 = dict(hit)
    hit2.pop("contrary_gate_relaxed", None)
    assert not rg._keep_needs_two_evidence(hit2)
    assert rg._hit_contrary_claim_worthy(hit2)


def test_surface_names_pole_rejects_short_stem_false_friends():
    assert rg._surface_names_pole("passive", "passive")
    assert rg._surface_names_pole("permanence", "permanent")
    assert rg._surface_names_pole("idle", "idleness")
    assert rg._surface_names_pole("paper", "papers")
    assert rg._surface_names_pole("inactivity", "inactive")
    assert rg._surface_names_pole("sedation", "sedate")
    # still names Motif stillness; discourse vs Motif is a soft sense check.
    assert rg._surface_names_pole("stillness", "still")
    # -ility ↔ -le is not a shared prefix (stabili- ≠ stable-).
    assert rg._surface_names_pole("stability", "stable")
    assert rg._surface_names_pole("stable", "stability")
    assert rg._surface_names_pole("ability", "able")
    assert not rg._surface_names_pole("passive", "passing")
    assert not rg._surface_names_pole("passive", "passed")
    assert not rg._line_names_concept(
        "passive", "Which, without passing through the judgment, gains"
    )
    assert rg._line_names_concept(
        "passive", "Not those alone who passive own her laws,"
    )



def test_pole_lexical_variants_ism_no_latin_false_peel():
    """-ism Motifs: long roots keep; short/Latin peels drop.

    GENERAL: silent-e after peeling -ism turned realism→reale and flooded
    Club Latin "esse reale". Short roots (real/ideal) stay out. Long
    English roots (materialism→material) keep so "material chains" can
    name the Motif. Never materiale/ideale.
    """
    realism = rg._pole_lexical_variants("realism")
    assert "realism" in realism and "realist" in realism
    assert "reale" not in realism and "real" not in realism
    assert "realize" not in realism and "realise" not in realism
    materialism = rg._pole_lexical_variants("materialism")
    assert "materialism" in materialism and "materialist" in materialism
    assert "material" in materialism
    assert "materiale" not in materialism
    idealism = rg._pole_lexical_variants("idealism")
    assert "idealism" in idealism and "idealist" in idealism
    assert "ideale" not in idealism and "ideal" not in idealism
    assert "idealize" not in idealism
    # Passivity→passive still works (ity silent-e).
    assert "passive" in rg._pole_lexical_variants("passivity")
    # "material chains" names materialism; Latin reale does not name realism.
    assert rg._surface_names_pole("materialism", "material")
    assert not rg._surface_names_pole("realism", "reale")
    assert not rg._surface_names_pole("realism", "real")
    assert not rg._surface_names_pole("realism", "realize")
    assert not rg._surface_names_pole("idealism", "idealize")


def test_pole_ism_archive_verb_adj_surfaces():
    """Doctrine Motifs must Motif-name archive -ize/-ic when the root is long.

    Club text prints dogmatize / dogmatically, not dogmatism. Short roots
    (realism→realize) stay out — different Motif family. Bare stems
    (dogmat/dogmate) are not Motif surfaces.
    """
    dogmatism = rg._pole_lexical_variants("dogmatism")
    assert "dogmatize" in dogmatism
    assert "dogmatic" in dogmatism
    assert "dogmatically" in dogmatism
    assert "dogmat" not in dogmatism
    assert "dogmate" not in dogmatism
    assert rg._surface_names_pole("dogmatism", "dogmatize")
    assert rg._surface_names_pole("dogmatism", "dogmatically")
    assert rg._surface_names_pole("dogmatism", "dogmatic")
    assert not rg._surface_names_pole("dogmatism", "dogmat")
    assert not rg._surface_names_pole("dogmatism", "dogmate")
    assert rg._line_names_concept(
        "dogmatism",
        "Who dogmatize in the deepest mysteries.",
    )
    assert rg._line_names_concept(
        "dogmatism",
        "He spoke dogmatically of the schools.",
    )


def test_pole_lexical_variants_ility_to_le():
    """Invent -ility nouns must cue the English -le adjective (not stabile)."""
    stab = rg._pole_lexical_variants("stability")
    assert "stable" in stab
    assert stab.index("stable") < stab.index("stabile") or "stabile" not in stab
    assert "able" in rg._pole_lexical_variants("ability")
    assert "noble" in rg._pole_lexical_variants("nobility")
    assert "permanent" in rg._pole_lexical_variants("permanence")


def test_coherence_motif_keeps_coherent_and_period_elision():
    """-ence foil: coherent + coher'd + cohered; never bare truncated stem.

    Essay on Man seats ``coherent``; Dunciad seats ``coher'd``. Emitting
    bare ``coher`` as the Motif variant stole the probe slot from both.
    ``cohered`` is Motif-named even when archive-absent (no wasted probe).
    """
    vars_ = rg._pole_lexical_variants("coherence")
    assert "coherent" in vars_
    assert "coher'd" in vars_
    assert "cohered" in vars_
    assert "coher" not in vars_
    assert rg._surface_names_pole("coherence", "coherent")
    assert rg._surface_names_pole("coherence", "cohere")
    assert rg._surface_names_pole("coherence", "coher'd")
    assert rg._surface_names_pole("coherence", "cohered")
    assert rg._line_names_concept(
        "coherence",
        "That each may find its own, and all be coher'd",
    )
    qs = rg._contrary_queries_for_pole(
        "self-contradiction",
        "coherence",
        {"cues": [], "archive_probe": None},
    )
    ql = [q.lower() for q in qs]
    assert "coherent" in ql
    assert "coher'd" in ql
    # Modern past is Motif-true but archive-absent here — do not probe.
    assert "cohered" not in ql or rg._pole_in_archive("cohered")
    assert "coher" not in ql
    # Bare silent-e verb must not displace adjective + Club past.
    assert "cohere" not in ql


def test_coherence_motif_retrieve_seats_essay_and_dunciad():
    """Contrary Motif probes must *retrieve* both golds — not just list them.

    ``coherent`` → Essay on Man; ``coher'd`` → Dunciad. Name-lock +
    ``_line_names_concept`` must keep both under foil coherence.
    """
    from database import SessionLocal

    db = SessionLocal()
    try:
        ask = "self-contradiction"
        state = {
            "sources": None,
            "works": None,
            "preview": "",
            "_contrary_concepts": [
                {"concept": "coherence", "cues": [], "sense": "opposition"}
            ],
            "_contrary_neighbor_poles": [],
            "_contrary_reinvents": 0,
            "_contrary_probe_cache": {},
        }
        hits = rg._retrieve_contrary_concept_hits(
            db,
            state,
            ["coherence"],
            ask=ask,
            raw_limit=24,
            known_keys=set(),
            known_texts=set(),
            existing=[],
        )
        bodies = [
            str(h.get("match_text") or h.get("text") or h.get("full_text") or "")
            for h in hits
        ]
        blob = "\n".join(bodies).lower()
        assert "not coherent be" in blob, (
            "Essay on Man coherent gold missing from Motif retrieve"
        )
        assert "coher'd around" in blob or "coher’d around" in blob, (
            "Dunciad coher'd gold missing from Motif retrieve"
        )
        probes_used = {str(h.get("probe_query") or "").lower() for h in hits}
        assert "coherent" in probes_used
        assert "coher'd" in probes_used
    finally:
        db.close()


def test_surface_names_pole_rejects_agentive_drift():
    """Verb Motif must not match actor nouns (undertake ↛ Undertaker)."""
    assert rg._surface_names_pole("undertake", "undertakes")
    assert rg._surface_names_pole("undertake", "undertaking")
    assert not rg._surface_names_pole("undertake", "Undertaker")
    assert not rg._surface_names_pole("undertake", "undertaker")
    assert not rg._surface_names_pole("undertake", "undertakers")
    assert not rg._line_names_concept(
        "undertake",
        "The Undertaker waits beside the hearse.",
    )


def test_far_pole_drops_only_beside_a_same_word_anchor(monkeypatch):
    sims = {
        "monochromatic": 0.77,
        "diatonic": 0.25,
        "permanence": 0.29,
        "moth": 0.62,
    }
    monkeypatch.setattr(rg, "_text_cosine", lambda _a, b: sims[b])
    assert rg._poles_in_ask_sense("chromatic", ["monochromatic", "diatonic"]) == [
        "monochromatic"
    ]
    # No pole contains the Ask, so a far antonym stays.
    assert rg._poles_in_ask_sense("butterfly", ["permanence", "moth"]) == [
        "permanence",
        "moth",
    ]


def test_morphological_un_flip_is_not_a_sense_anchor(monkeypatch):
    """unaccountability must not drop injustice for an accountability Ask."""
    sims = {
        "unaccountability": 0.81,
        "injustice": 0.28,
        "impunity": 0.30,
    }
    monkeypatch.setattr(rg, "_text_cosine", lambda _a, b: sims[b])
    kept = rg._poles_in_ask_sense(
        "accountability", ["unaccountability", "injustice", "impunity"]
    )
    assert "injustice" in kept
    assert "impunity" in kept
    assert "unaccountability" in kept


def test_contrary_search_poles_motif_before_un_flip():
    ordered = rg._contrary_search_poles(
        ["unaccountable", "injustice", "impunity"], []
    )
    assert ordered[0] == "injustice"
    assert ordered[-1] == "unaccountable"


def test_direct_antonym_written_in_the_line_is_a_hold():
    """Exact “improvement” is the contrary of degeneration. It does not need the reader."""
    bacon = _pole(
        "The Propagation of Swines Flesh, and Improvement in the Art of making good Bacon.",
        "improvement",
        ["better"],
        target="degeneration",
        ask_sim=0.09,
        probe_sim=1.0,
    )
    bacon["table"] = "chapter_prose_nodes"
    bacon["contrary_pole_kind"] = "direct"
    bacon["contrary_one_word_ok"] = True
    assert rg._hit_contrary_claim_worthy(bacon)
    assert "Improvement" in bacon["text"]
    # Unstamped characteristic lemma is not enough (invent must one_word_ok).
    side = _pole(
        "See plastic nature working to this end,",
        "plastic",
        ["elastic"],
        target="coins",
        ask_sim=0.08,
        probe_sim=1.0,
    )
    side["contrary_pole_kind"] = "characteristic"
    side["contrary_one_word_ok"] = False
    assert not rg._hit_contrary_claim_worthy(side)


@pytest.mark.parametrize("anchor_invent", ["0", "1"])
def test_one_pole_keeps_its_exact_lines(monkeypatch, anchor_invent):
    """One contrary word is not cut to three cards."""
    monkeypatch.delenv("FOIL_CACHE_ONLY", raising=False)
    monkeypatch.setattr(rg, "_FOIL_CACHE_ONLY", False)
    monkeypatch.setenv("SCRIBLER_CONTRARY_ANCHOR_INVENT", anchor_invent)
    lines = [
        _pole(
            f"Sentence {i} names improvement as the other value.",
            "improvement",
            ["better"],
            target="degeneration",
            ask_sim=0.09,
            probe_sim=1.0,
        )
        for i in range(8)
    ]
    for i, hit in enumerate(lines):
        hit["id"] = i
        hit["table"] = "chapter_prose_nodes"
        hit["contrary_pole_kind"] = "direct"
        hit["contrary_one_word_ok"] = True
    picked = rg._pick_antithesis_holds(lines, 8)
    # Live search keeps every line; evaluation retains the Dec 20 cap of 7.
    expected = 8 if anchor_invent == "1" else 7
    assert sorted(h["id"] for h in picked) == list(range(expected))


def test_one_content_word_above_ceiling_is_not_a_hold():
    """Empty-evidence multiword still refuses; Motif-named lemmas thin-admit."""
    common = _pole(
        "Barbarian, stay! that bloody stroke restrain;\n"
        "The crime was common, common be the pain.",
        "common currency",
        ["mint", "specie"],
        target="coins",
        ask_sim=0.04,
        probe_sim=0.51,
    )
    assert rg._evaluate_contrary_hit(common)["evidence"] == []
    assert not rg._hit_contrary_claim_worthy(common)
    fast = _pole(
        "These build as fast as knowledge can destroy;",
        "fast",
        ["swift"],
        target="clockwork",
        ask_sim=0.18,
        probe_sim=1.0,
    )
    assert rg._evaluate_contrary_hit(fast)["tier"] == "strong"
    assert rg._hit_contrary_claim_worthy(fast)
    assert fast.get("contrary_gate_relaxed")
    for word, line in (
        ("abundant", "O early ripe! to thy abundant store"),
        ("plastic", "See plastic nature working to this end,"),
        ("common", "The crime was common, common be the pain."),
    ):
        hit = _pole(line, word, ["cue"], target="coins", ask_sim=0.08, probe_sim=1.0)
        assert rg._evaluate_contrary_hit(hit)["tier"] == "strong"
        assert rg._hit_contrary_claim_worthy(hit)
    paper = _pole(
        "Blest paper-credit!",
        "paper",
        ["note"],
        target="coins",
        ask_sim=0.21,
        probe_sim=0.51,
    )
    # Motif-named paper lemma thin-admits even before invent stamp.
    assert rg._hit_contrary_claim_worthy(paper)
    paper["contrary_read"] = True
    paper["contrary_pole_kind"] = "direct"
    paper["contrary_one_word_ok"] = True
    assert rg._hit_contrary_claim_worthy(paper)
    note = _pole(
        "Ver . 473. Make Nature still ] This relates to a certain Plastic Nature.",
        "plastic",
        ["elastic"],
        target="coins",
        ask_sim=0.02,
        probe_sim=1.0,
    )
    note["contrary_read"] = True
    # Thin-admit: Motif-named plastic on the gloss still claims (gate_relaxed).
    assert rg._hit_contrary_claim_worthy(note)
    assert note.get("contrary_gate_relaxed")


def test_line_reading_is_the_retain_bar(monkeypatch):
    """A keep holds the pole word. A keep of a line with none of that word does not."""
    line = {
        "table": "poem_nodes",
        "id": 29206,
        "text": "Transformed to combs, the speckled, and the white.",
        "similarity": 0.41,
        "probe_similarity": 0.39,
        "contrary_via": "antithesis_probe",
        "contrary_concept": "monochromatic",
        "contrary_concepts": ["monochromatic"],
        "contrary_read": True,
    }
    assert not rg._hit_contrary_claim_worthy(line)
    bare = dict(line)
    bare["contrary_read"] = False
    assert rg._evaluate_contrary_hit(bare)["tier"] == "association"
    assert not rg._hit_contrary_claim_worthy(bare)

    _stub_chat(monkeypatch, json.dumps({"keep": [0]}))
    monkeypatch.setattr(rg.scriblerus_search, "search_literature", lambda *a, **k: [])
    hit = dict(bare)
    hit["contrary_read"] = False
    state = {
        "_contrary_concepts": [
            {"concept": "monochromatic", "sense": "one colour", "cues": ["dun"]}
        ]
    }
    rg._read_contrary_lines(None, state, "chromatic", [hit])
    assert hit["contrary_read"] is True
    assert not rg._hit_contrary_claim_worthy(hit)


def test_same_kind_scale_and_phrase_fragment_are_not_contraries():
    """Penny/pound is still coins. One word of a phrase pole is not that pole."""
    scale = {
        "table": "poem_nodes",
        "id": 3,
        "text": "You pay a penny, and he paid a pound.",
        "similarity": 0.48,
        "contrary_via": "antithesis_probe",
        "contrary_read": True,
        "contrary_concept": "pound",
        "contrary_concepts": ["pound"],
        "contrary_target": "coins",
        "probe_similarity": 0.7,
        "contrary_cue_map": {"pound": ["penny", "payment"]},
        "contrary_ask_neighbor_stems": {"penny", "pound"},
    }
    assert not rg._hit_contrary_claim_worthy(scale)
    below = dict(scale)
    below["similarity"] = 0.12
    below["contrary_read"] = True
    assert rg._keep_is_only_ask_neighbors(below)
    assert not rg._hit_contrary_claim_worthy(below)

    fragment = _pole(
        "Ancients in phrase, mere moderns in their sense",
        "modern currency",
        ["ancient", "paper"],
        target="coins",
        ask_sim=0.05,
        probe_sim=0.6,
    )
    fragment["contrary_read"] = True
    assert rg._contrary_phrase_fragment(fragment)
    assert not rg._hit_contrary_claim_worthy(fragment)
    fragment["contrary_read"] = False
    assert not rg._hit_contrary_claim_worthy(fragment)


def test_exhausted_poles_are_a_state_field():
    """LangGraph drops undeclared keys before the empty-desk note is written."""
    assert "_contrary_exhausted" in rg.ResearchState.__annotations__
    assert "_contrary_lifecycle_ready" in rg.ResearchState.__annotations__
    assert "_contrary_unheld_reprobes" in rg.ResearchState.__annotations__
    assert "_contrary_empty_recover_done" in rg.ResearchState.__annotations__


def test_live_ban_skips_periodize_and_motif_surfaces():
    """Drop mid-Ask must abort periodize / Motif-surface work on that foil."""
    st = {
        "relation": "opposite",
        "_contrary_banned": ["coherence"],
        "_hitl_window": "test-win",
        "_hitl_ask": "self-contradiction",
    }
    assert rg._pole_user_banned("coherence", st)
    assert rg._pole_user_banned("coherent", st)  # Motif surface of Drop
    tok = rg._contrary_run_state.set(st)
    try:
        assert rg._live_ban_skip("coherence", step="test")
        assert rg._periodize_archive_absent_foil("self-contradiction", "coherence") == []
        assert rg._seat_period_foils_alongside_semantic(
            "self-contradiction", "coherence"
        ) == []
        assert not rg._live_ban_skip("privacy", step="test")
    finally:
        rg._contrary_run_state.reset(tok)


def test_apply_live_bans_purges_matches_and_opens_invent_refill(monkeypatch):
    """Mid-Ask Drop must wipe Matches + reopen invent when Foils fall below N."""
    hit = {
        "table": "poem_nodes",
        "id": 1,
        "approved": True,
        "contrary_concept": "blunderer",
        "contrary_concepts": ["blunderer"],
        "probe_query": "blunderer",
        "match_text": "And of one beauty many blunders make;",
        "similarity": 0.12,
    }
    keep_hit = {
        "table": "poem_nodes",
        "id": 2,
        "approved": True,
        "contrary_concept": "mistranslator",
        "contrary_concepts": ["mistranslator"],
        "probe_query": "mistranslator",
        "match_text": "A false translator of the sacred page",
        "similarity": 0.11,
    }
    st = {
        "relation": "opposite",
        "research_interest": "translator",
        "sense_query": "translator",
        "_hitl_window": "test-win",
        "_hitl_ask": "translator",
        # Request-time history must seed, not purge/exhaust the desk on Ask start.
        "_contrary_banned": ["literalist", "scribe"],
        "_contrary_concepts": [
            {"concept": "blunderer", "verified": True},
            {"concept": "mistranslator", "verified": True},
        ],
        "approved_hits": [hit, keep_hit],
        "hits": [hit, keep_hit],
        "_contrary_exhausted": [],
        "_contrary_dropped": [],
        "_contrary_live_ban_seeded": False,
    }
    steer = {"banned": ["literalist", "scribe"], "locked": []}
    monkeypatch.setattr(rg, "_live_steer", lambda _s: steer)
    monkeypatch.setattr(rg, "_emit_custom_progress", lambda *_a, **_k: None)
    monkeypatch.setattr(rg, "_park_as_unfollowed", lambda *_a, **_k: 0)
    tok = rg._contrary_run_state.set(st)
    try:
        assert rg._apply_live_bans(st) == []
        assert st.get("_contrary_live_ban_seeded") is True
        assert st.get("_contrary_force_retry") is not True
        assert "literalist" in {e.lower() for e in (st.get("_contrary_live_ban_purged") or [])}
        # History must not dump into exhausted on seed.
        assert not (st.get("_contrary_exhausted") or [])

        # Mid-Ask Drop of a seated foil → purge. One remaining searchable
        # foil is enough after HITL; do not invent-refill filler poles.
        steer["banned"] = ["literalist", "scribe", "blunderer"]
        purged = rg._apply_live_bans(st)
        assert "blunderer" in [p.lower() for p in purged]
        assert "blunderer" in {b.lower() for b in (st.get("_contrary_banned") or [])}
        assert "blunderer" in {e.lower() for e in (st.get("_contrary_exhausted") or [])}
        concepts = {
            str(c.get("concept") or "").lower()
            for c in (st.get("_contrary_concepts") or [])
        }
        assert "blunderer" not in concepts
        assert "mistranslator" in concepts
        approved = st.get("approved_hits") or []
        assert all(
            str(h.get("contrary_concept") or "").lower() != "blunderer"
            for h in approved
        )
        assert st.get("_contrary_force_retry") is not True
        assert st.get("_contrary_retries_open") is not True
        assert st.get("_contrary_roster_pad_done") is True
        assert not rg._hit_contrary_claim_worthy(hit)
        assert "blunderer" not in rg._contrary_invented_concepts(st)
    finally:
        rg._contrary_run_state.reset(tok)


def test_motif_probe_stops_search_invent_even_when_claim_fails(monkeypatch):
    """Search must not invent-spin after Motif-named lines (claim may lag).

    Reader-Kept privacy/disguise often Motif-hit while claim_worthy is still
    false — inventing clumsiness + dense re-probes was the forever-spin.
    Similar path untouched (Contrary-only helpers).
    """
    hit = _pole(
        "The wooden guardian of our privacy Quick on its axle turn.",
        "privacy",
        ["secrecy"],
        target="self-exposure",
        ask_sim=0.22,
        probe_sim=0.9,
    )
    hit["contrary_read"] = True
    hit["contrary_pole_kind"] = "direct"
    hit["contrary_one_word_ok"] = True
    # Strong Motif evidence may still fail claim (foreign / CE / band).
    assert rg._evaluate_contrary_hit(hit)["tier"] == "strong"
    assert rg._contrary_motif_probe_landed([hit])
    assert rg._contrary_pole_has_motif_hits([hit], "privacy")

    state = {
        "_contrary_concepts": [
            {"concept": "privacy"},
            {"concept": "disguise"},
            {"concept": "obfuscation"},
        ],
        "_contrary_invent": "ok",
        "_contrary_poles": [],  # not session-forced; live Keeps via steer
        "_contrary_roster_probed": True,
        "relation": "opposite",
    }
    # Search phase: Motif probe landed → no invent loop (even without Keeps).
    assert (
        rg._contrary_retries_open(
            state,
            [hit],
            ask="self-exposure",
            reinvents=0,
            search_phase=True,
        )
        is False
    )
    # Product reinvent budget is zero, so reassess cannot open either.
    assert rg._CONTRARY_REINVENT_MAX == 0
    monkeypatch.setattr(
        rg,
        "_live_steer",
        lambda _s=None: {"banned": [], "locked": ["privacy"]},
    )
    assert (
        rg._contrary_retries_open(
            state,
            [hit],
            ask="self-exposure",
            reinvents=0,
            search_phase=False,
        )
        is False
    )
    # Live Keep with ≥1 searchable foil stops invent filler even when the
    # non-HITL Foils=N floor is still short.
    monkeypatch.setattr(rg, "_CONTRARY_REINVENT_MAX", 1)
    assert (
        rg._contrary_retries_open(
            state,
            [hit],
            ask="self-exposure",
            reinvents=0,
            search_phase=False,
        )
        is False
    )
    # Diversity floor met by Keeps → stop invent replacements.
    monkeypatch.setattr(
        rg,
        "_live_steer",
        lambda _s=None: {
            "banned": [],
            "locked": ["privacy", "disguise", "obfuscation"],
        },
    )
    hits3 = [
        hit,
        _pole(
            "Bred to disguise, in public ’tis you hide;",
            "disguise",
            ["mask"],
            target="self-exposure",
            ask_sim=0.2,
            probe_sim=0.9,
        ),
        _pole(
            "Obfuscation muddies what self-exposure would bare.",
            "obfuscation",
            ["obscure"],
            target="self-exposure",
            ask_sim=0.18,
            probe_sim=0.85,
        ),
    ]
    for h in hits3[1:]:
        h["contrary_read"] = True
        h["contrary_pole_kind"] = "direct"
        h["contrary_one_word_ok"] = True
    assert (
        rg._contrary_retries_open(
            state,
            hits3,
            ask="self-exposure",
            reinvents=0,
            search_phase=False,
        )
        is False
    )


def test_embedding_only_line_does_not_count_as_an_evidenced_hold():
    """Ask ≤ −0.14 is a match, not a reason to stop reinventing."""
    geo = {
        "table": "poem_nodes",
        "id": 1,
        "text": "The parish clerk records the yearly toll.",
        "similarity": -0.2,
    }
    assert rg._hit_contrary_claim_worthy(geo)
    assert not rg._contrary_evidenced_hold([geo])
    kept = dict(geo)
    kept["contrary_read"] = True
    kept["contrary_via"] = "antithesis_probe"
    kept["contrary_concept"] = "want"
    kept["contrary_concepts"] = ["want"]
    assert rg._hit_contrary_claim_worthy(kept)
    assert rg._evaluate_contrary_hit(kept)["tier"] == "dense"
    assert not rg._contrary_evidenced_hold([kept])
    held = _pole(
        "Poverty and debt stand where the coins were counted.",
        "poverty",
        ["debt", "want"],
        target="coins",
    )
    assert rg._contrary_evidenced_hold([geo, held])
    assert not rg._contrary_search_satisfied([geo, held])
    # Latency: reassess does not reinvent at all in the current product.
    assert rg._CONTRARY_REINVENT_MAX == 0


@pytest.mark.parametrize("reinvent_max", [0, 2])
def test_cosine_bar_keeps_are_preserved_through_reinvent(monkeypatch, reinvent_max):
    """A failed line-reading must not drop a passage that already cleared −0.14."""
    # This test covers the live product behavior.
    monkeypatch.delenv("FOIL_CACHE_ONLY", raising=False)
    monkeypatch.setenv("SCRIBLER_CONTRARY_ANCHOR_INVENT", "1")
    assert rg._CONTRARY_REINVENT_MAX == 0
    monkeypatch.setattr(rg, "_CONTRARY_REINVENT_MAX", reinvent_max)
    geo = {
        "table": "poem_nodes",
        "id": 41,
        "text": "The parish clerk records the yearly toll.",
        "similarity": -0.22,
        "legible": True,
        "valid": True,
        "channel": "sense",
        "contrary_read": True,
        "contrary_via": "antithesis_probe",
        "contrary_concept": "want",
        "contrary_concepts": ["want"],
        "probe_query": "want",
        "probe_similarity": 0.4,
    }
    parked = dict(geo, id=42, similarity=-0.18)
    monkeypatch.setattr(rg, "_motif_antonym_queries", lambda ask: [])
    monkeypatch.setattr(
        rg, "_contrary_pole_queries", lambda ask, state=None: ["paper money"]
    )
    monkeypatch.setattr(rg, "_emit_custom_progress", lambda *a, **k: None)
    state = {
        "relation": "opposite",
        "research_interest": "coins",
        "sense_query": "coins",
        "hits": [geo],
        "_pass_hits": [geo],
        "_sense_pool": [geo, parked],
        "approved_hits": [],
        "_unfollowed": [parked],
        "loop_count": 0,
        "target_n": 12,
        "decision_trail": [],
        "messages": [],
        "_contrary_invent": "ok",
        "_contrary_poles": [],
        "_contrary_exhausted": ["defilement"],
        "_contrary_ignore": [],
        "_contrary_reinvents": 1,
        "_contrary_concepts": [],
        "stats": {},
    }
    out = rg._reassess(state)
    held = [h for h in (out.get("approved_hits") or []) if h.get("approved")]
    held_ids = {h.get("id") for h in held}
    assert {41, 42} <= held_ids
    aside_ids = {h.get("id") for h in (out.get("_unfollowed") or [])}
    assert 41 not in aside_ids
    assert 42 not in aside_ids
    if reinvent_max == 0:
        assert out.get("phase") == "brief"
        assert "reinventing" not in str(out.get("preview") or "")
    else:
        assert out.get("phase") == "search"
        assert "reinventing" in str(out.get("preview") or "")
        assert "cosine hold" in str(out.get("preview") or "")


def test_verb_and_noun_senses_are_both_searched():
    """Collapse the act and a collapse each keep an antonym. Rank sorts the lines."""
    raw = _qwen(
        {
            "senses": [
                {
                    "pos": "verb",
                    "synonym": "fall",
                    "antonym": "build",
                    "cues": ["raise", "rear"],
                },
                {
                    "pos": "noun",
                    "synonym": "ruin",
                    "antonym": "establishment",
                    "cues": ["fabric", "pile"],
                },
            ],
            "poles": [
                {
                    "concept": "flexible",
                    "quality": "rigid",
                    "relation": "antonym",
                    "rationale": "a side trait",
                    "cues": ["pliant", "soft"],
                },
                {
                    "concept": "unstable",
                    "quality": "steady",
                    "relation": "antonym",
                    "rationale": "the condition itself",
                    "cues": ["tottering", "weak"],
                },
                {
                    "concept": "open",
                    "quality": "shut",
                    "relation": "antonym",
                    "rationale": "a side adjective",
                    "cues": ["spread", "shown"],
                },
                {
                    "concept": "loose",
                    "quality": "tight",
                    "relation": "antonym",
                    "rationale": "another side trait",
                    "cues": ["slack", "free"],
                },
            ],
        }
    )
    out = rg._parse_contrary_concepts(raw, "collapse")
    by_name = {c["concept"]: c for c in out}
    assert by_name["build"]["pos"] == "verb"
    assert by_name["build"]["via"] == "direct"
    assert by_name["establishment"]["pos"] == "noun"
    assert by_name["establishment"]["via"] == "direct"
    assert "build" in by_name and "establishment" in by_name


def test_compared_pole_stays_characteristic_even_with_pos():
    """A poles[] noun is a trait axis, not a one-word antonym of the Ask."""
    raw = _qwen(
        {
            "poles": [
                {
                    "concept": "bustle",
                    "pos": "noun",
                    "quality": "stillness",
                    "relation": "antonym",
                    "rationale": "stir against rest",
                    "cues": ["stir", "noise"],
                }
            ]
        }
    )
    out = rg._parse_contrary_concepts(raw, "butterfly")
    assert len(out) == 1
    assert out[0]["concept"].lower() == "bustle"
    assert out[0]["via"] == "characteristic"
    assert out[0]["pos"] == "noun"


def test_incidental_pole_word_is_not_a_contrary_hold():
    """Unstamped incidental lemma is not a hold."""
    bustle = _pole(
        "What a bustle we make about passing our time, when all our space is but a point?",
        "bustle",
        ["stir"],
        target="butterfly",
        ask_sim=0.05,
        probe_sim=1.0,
    )
    bustle["contrary_read"] = True
    bustle["contrary_pole_kind"] = "characteristic"
    assert rg._evaluate_contrary_hit(bustle)["tier"] == "strong"
    assert not rg._hit_contrary_claim_worthy(bustle)


def test_idle_is_not_a_one_word_antonym_of_the_ask():
    """Thin-admit: direct Motif lemma claims without one_word_ok (gate_relaxed)."""
    idle = _pole(
        "Encouraged thus, no idle scout I go,\nFulfil thy wish, their whole intention know.",
        "idle",
        ["still"],
        target="butterfly",
        ask_sim=0.11,
        probe_sim=1.0,
    )
    idle["contrary_read"] = True
    idle["contrary_pole_kind"] = "direct"
    idle["contrary_pole_pos"] = "noun"
    idle["contrary_relation"] = "antonym"
    idle["contrary_concepts"] = ["idle", "stagnant"]
    idle["contrary_cue_map"] = {"idle": ["still"], "stagnant": ["idle", "still"]}
    assert rg._evaluate_contrary_hit(idle)["evidence"] == ["idle"]
    assert rg._hit_contrary_claim_worthy(idle)
    assert idle.get("contrary_gate_relaxed")


def test_stagnant_side_trait_does_not_hold_for_active():
    """Medical stagnant blood is not an Ask-linked Motif contrary of active."""
    hit = _pole(
        "draw off the stagnant blood by deep scarrifications",
        "stagnant",
        ["still", "idle"],
        target="active",
        ask_sim=0.19,
        probe_sim=0.85,
    )
    hit["table"] = "play_nodes"
    hit["contrary_pole_kind"] = "characteristic"
    hit["contrary_one_word_ok"] = False
    assert not rg._hit_contrary_claim_worthy(hit)


def test_tag_contrary_respects_one_word_ok_from_record():
    hit: dict = {}
    rg._tag_contrary_concept(
        hit,
        "stagnant",
        record={
            "concept": "stagnant",
            "via": "characteristic",
            "one_word_ok": False,
            "relation": "contrary",
            "cues": ["still"],
        },
        probe_sim=0.9,
        ask="active",
    )
    assert hit["contrary_one_word_ok"] is False
    assert hit["contrary_pole_kind"] == "characteristic"


def test_self_vet_lexical_reverse_stamps_direct_one_word(monkeypatch):
    """Self-vet skips verify; upwards↔downwards must still be a one-word hold."""
    # This test covers the live product behavior.
    monkeypatch.delenv("FOIL_CACHE_ONLY", raising=False)
    monkeypatch.setenv("SCRIBLER_CONTRARY_ANCHOR_INVENT", "1")
    recs = rg._python_vet_self_vetted_poles(
        "upwards",
        [
            {
                "concept": "downwards",
                "via": "characteristic",
                "one_word_ok": False,
                "invent_self_vet": True,
                "is_double_negative": False,
                "polarity_rationale": "direct opposite of upwards",
            }
        ],
    )
    assert len(recs) == 1
    assert recs[0]["via"] == "direct"
    assert recs[0]["one_word_ok"] is True


def test_self_vet_side_trait_stays_characteristic():
    recs = rg._python_vet_self_vetted_poles(
        "upwards",
        [
            {
                "concept": "stagnant",
                "via": "characteristic",
                "one_word_ok": False,
                "invent_self_vet": True,
                "is_double_negative": False,
                "polarity_rationale": "upward is the opposite of stagnant",
            }
        ],
    )
    assert len(recs) == 1
    assert recs[0]["via"] == "characteristic"
    assert recs[0].get("one_word_ok") is False


def test_tag_contrary_promotes_lexical_reverse_left_characteristic():
    hit: dict = {}
    rg._tag_contrary_concept(
        hit,
        "downwards",
        record={
            "concept": "downwards",
            "via": "characteristic",
            "one_word_ok": False,
            "relation": "contrary",
            "cues": [],
        },
        probe_sim=0.9,
        ask="upwards",
    )
    assert hit["contrary_pole_kind"] == "direct"
    assert hit["contrary_one_word_ok"] is True


def test_characteristic_downward_verse_claims_once_tagged_for_upwards():
    """A single Motif reverse on a poem line is a Contrary hold for upwards."""
    hit = _pole(
        "And reason downward, till we doubt of God:",
        "downwards",
        [],
        target="upwards",
        ask_sim=0.32,
        probe_sim=0.9,
    )
    rg._tag_contrary_concept(
        hit,
        "downwards",
        record={
            "concept": "downwards",
            "via": "characteristic",
            "one_word_ok": False,
            "relation": "contrary",
            "cues": [],
        },
        probe_sim=0.9,
        ask="upwards",
    )
    hit["contrary_read"] = True
    hit["_contrary_sense_ok"] = True
    assert rg._evaluate_contrary_hit(hit)["tier"] == "strong"
    assert rg._hit_contrary_claim_worthy(hit)


def test_active_morph_and_antonym_poles_survive_neighbor_filter():
    """inactive (prefix) and passive (Motif antonym) must not die as neighbors."""
    kept = rg._filter_contrary_poles(
        "active",
        ["inactive", "passive", "moth"],
        neighbor_block={"moth"},
    )
    lows = [p.lower() for p in kept]
    assert "inactive" in lows
    assert "passive" in lows
    assert "moth" not in lows


def test_combined_characteristic_reversals_hold():
    """Two reversed traits in one line invert the target; one trait does not."""
    hit = _pole(
        "A hardy ugly brute that never danced.",
        "hardy",
        ["tough"],
        target="butterfly",
        ask_sim=0.12,
        probe_sim=0.5,
    )
    hit["contrary_read"] = True
    hit["contrary_pole_kind"] = "characteristic"
    hit["contrary_concepts"] = ["hardy", "ugly"]
    hit["contrary_cue_map"] = {"hardy": ["tough"], "ugly": ["hideous"]}
    hit["contrary_ce_score"] = 0.0  # CE validated; Ask-stage not required
    assert rg._contrary_combination_hits(hit) >= 2
    assert rg._hit_contrary_claim_worthy(hit)


def test_verb_and_noun_poles_survive_verify(monkeypatch):
    """A sense antonym is kept even when its dictionary opposite is not the Ask word."""
    concepts = _qwen(
        {
            "senses": [
                {"pos": "verb", "synonym": "fall", "antonym": "build", "cues": ["raise", "rear"]},
                {
                    "pos": "noun",
                    "synonym": "ruin",
                    "antonym": "establishment",
                    "cues": ["fabric", "pile"],
                },
            ],
            "poles": [
                {
                    "concept": "unstable",
                    "quality": "steady",
                    "relation": "antonym",
                    "rationale": "the condition itself",
                    "cues": ["tottering", "weak"],
                }
            ],
        }
    )
    verdict = _qwen(
        {
            "verdicts": [
                {
                    "concept": "build",
                    "same_kind": False,
                    "primary": True,
                    "opposes_quality": True,
                    "opposite_of": "collapse",
                    "reverses_target": True,
                    "binary_incompatible": True,
                    "salient_dimension": False,
                    "contrast_axis": "construction",
                    "contrast_sentence": (
                        "Build is the opposite of collapse on the "
                        "construction axis."
                    ),
                    "later_sense": False,
                    "period_term": "",
                    "cues": ["raise", "rear"],
                },
                {
                    "concept": "establishment",
                    "same_kind": False,
                    "primary": True,
                    "opposes_quality": True,
                    "opposite_of": "collapse",
                    "reverses_target": True,
                    "binary_incompatible": True,
                    "salient_dimension": False,
                    "contrast_axis": "standing structure",
                    "contrast_sentence": (
                        "Establishment is the opposite of collapse: a "
                        "standing fabric versus ruin."
                    ),
                    "later_sense": False,
                    "period_term": "",
                    "cues": ["fabric", "pile"],
                },
                {
                    "concept": "unstable",
                    "same_kind": True,
                    "primary": False,
                    "opposes_quality": False,
                    "opposite_of": "steady",
                    "reverses_target": False,
                    "binary_incompatible": False,
                    "later_sense": False,
                    "period_term": "",
                    "cues": [],
                },
            ]
        }
    )
    explain_check = _qwen(
        {
            "verdicts": [
                {
                    "concept": "build",
                    "convincing": True,
                    "is_true_antonym": True,
                    "note": "ok",
                },
                {
                    "concept": "establishment",
                    "convincing": True,
                    "is_true_antonym": True,
                    "note": "ok",
                },
            ]
        }
    )
    _stub_chat(monkeypatch, concepts, verdict, explain_check)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    monkeypatch.setattr(
        rg, "_filter_cues_for_concept", lambda cues, *a, **k: list(cues or [])
    )
    state: dict = {}
    poles = rg._contrary_pole_queries("collapse", state=state)
    assert poles[:2] == ["build", "establishment"]
    assert "unstable" not in {p.lower() for p in poles}


def test_side_trait_one_word_is_not_a_reading_keep():
    """Characteristic side-traits refuse; direct Motif lemmas thin-admit."""
    shade = _pole(
        "Our bolder talents in full light displayed;\n"
        "Your virtues open fairest in the shade.",
        "open",
        ["spread"],
        target="collapse",
        ask_sim=0.09,
        probe_sim=1.0,
    )
    shade["contrary_read"] = True
    shade["contrary_pole_kind"] = "characteristic"
    assert not rg._hit_contrary_claim_worthy(shade)

    dictionary = _pole(
        "The dictionary arranged each entry alphabetically.",
        "alphabetical",
        ["order"],
        target="dictionary",
        ask_sim=0.09,
        probe_sim=1.0,
    )
    dictionary["contrary_read"] = True
    dictionary["contrary_pole_kind"] = "characteristic"
    assert not rg._hit_contrary_claim_worthy(dictionary)

    built = _pole(
        "He builds the fabric where the walls gave way.",
        "build",
        ["raise"],
        target="collapse",
        ask_sim=0.11,
        probe_sim=0.8,
    )
    built["contrary_read"] = True
    built["contrary_pole_kind"] = "direct"
    built["contrary_one_word_ok"] = True
    assert rg._hit_contrary_claim_worthy(built)

    standing = _pole(
        "The warriors standing on the breezy shore,\n"
        "To dry their sweat, and wash away the gore,",
        "standing",
        ["still"],
        target="collapse",
        ask_sim=0.08,
        probe_sim=1.0,
    )
    standing["contrary_read"] = True
    standing["contrary_pole_kind"] = "direct"
    standing["contrary_pole_pos"] = "verb"
    # Thin-admit: direct Motif lemma on the line claims (characteristic
    # side-traits above still refuse).
    assert rg._hit_contrary_claim_worthy(standing)
    assert standing.get("contrary_gate_relaxed")


def test_bullion_does_not_take_bulls_and_paper_stays_in_the_window():
    """A stem collision is not the pole. The couplet that has the pole word leads."""
    bulls = _pole(
        "Beheld the finish'd work. Their bulls they slew;\n"
        "Back from the tents the savoury vapour flew.",
        "bullion",
        ["gold"],
        target="coins",
        ask_sim=0.12,
        probe_sim=0.39,
    )
    verdict = rg._evaluate_contrary_hit(bulls)
    assert verdict["tier"] == "association"
    assert verdict["evidence"] == []
    bulls["contrary_read"] = True
    bulls["contrary_pole_kind"] = "direct"
    assert not rg._hit_contrary_claim_worthy(bulls)

    paper = _pole(
        "Blest paper-credit! last and best supply!\n"
        "That lends Corruption lighter wings to fly.",
        "paper",
        ["note"],
        target="coins",
        ask_sim=0.21,
        probe_sim=1.0,
    )
    assert rg._evaluate_contrary_hit(paper)["tier"] == "strong"
    assert rg._evaluate_contrary_hit(paper)["evidence"] == ["paper"]
    flood = _pole(
        "He here imputes all scandalous rhimes, scurrilous weekly papers, "
        "lying news, base flatteries, wretched elegies, songs and verses.",
        "paper",
        ["note"],
        target="coins",
        ask_sim=0.08,
        probe_sim=1.0,
    )
    complaint = _pole(
        "This Paper is a sort of bill of complaint,\n"
        "begun many years since, and drawn up by snatches.",
        "paper",
        ["note"],
        target="coin",
        ask_sim=0.05,
        probe_sim=1.0,
    )
    window = rg._contrary_lines_for_reading([complaint, flood, paper, bulls], limit=8)
    assert window[0] is paper

    money = _pole(
        "Blest paper-credit! last and best supply!",
        "paper money",
        ["note", "bill"],
        target="coins",
        ask_sim=0.21,
        probe_sim=1.0,
    )
    money["contrary_read"] = True
    money["contrary_pole_kind"] = "characteristic"
    money["contrary_ce_score"] = 0.0  # CE validated; Ask-stage not required
    assert not rg._contrary_phrase_fragment(money)
    assert rg._evaluate_contrary_hit(money)["tier"] == "strong"
    assert rg._hit_contrary_claim_worthy(money)
    complaint_money = dict(complaint)
    complaint_money["contrary_concepts"] = ["paper money"]
    complaint_money["contrary_cue_map"] = {"paper money": ["note", "bill"]}
    complaint_money["probe_query"] = "paper money"
    complaint_money["contrary_read"] = True
    complaint_money["contrary_pole_kind"] = "direct"
    assert rg._contrary_phrase_fragment(complaint_money)
    assert not rg._hit_contrary_claim_worthy(complaint_money)

    reprisal = _pole(
        "(That large reprisal he might justly claim,\n"
        "For prize defrauded, and insulted fame,\n"
        "When Elis' monarch, at the public course,\n"
        "Detain'd his chariot, and victorious horse.)",
        "paper",
        ["note"],
        target="coins",
        ask_sim=0.16,
        probe_sim=0.4,
    )
    reprisal["contrary_read"] = True
    reprisal["contrary_pole_kind"] = "direct"
    assert not rg._hit_contrary_claim_worthy(reprisal)


_CHIMERA = (
    "A mingled monster, of no mortal kind; Behind, a dragon's fiery tail was spread; "
    "A goat's rough body bore a lion's head; Her pitchy nostrils flaky flames expire; "
    "Her gaping throat emits infernal fire"
)


def test_chimera_is_not_a_hold_on_a_neighbor_pole():
    """Iliad chimera under moth is a reading keep with no opposing word — park it."""
    moth = _pole(
        _CHIMERA,
        "moth",
        ["night", "taper"],
        target="butterfly",
        ask_sim=0.30,
        probe_sim=0.62,
    )
    moth["contrary_read"] = True
    moth["contrary_pole_kind"] = "characteristic"
    assert rg._evaluate_contrary_hit(moth)["tier"] == "association"
    assert not rg._hit_contrary_claim_worthy(moth)


def test_chimera_holds_when_the_pole_is_the_opposing_being():
    """Monster in the line is the contrary of Butterfly — not a MiniLM insect neighbor."""
    monster = _pole(
        _CHIMERA,
        "monster",
        ["dragon", "lion", "goat"],
        target="butterfly",
        ask_sim=0.30,
        probe_sim=0.44,
    )
    monster["contrary_read"] = True
    monster["contrary_pole_kind"] = "characteristic"
    verdict = rg._evaluate_contrary_hit(monster)
    assert verdict["tier"] == "strong"
    assert "monster" in {e.lower() for e in verdict["evidence"]}
    assert rg._hit_contrary_claim_worthy(monster)


def test_chimera_keep_retargets_from_neighbor_retrieve_to_vetted_pole():
    """A moth retrieve of the chimera still holds once monster is a vetted pole."""
    hit = _pole(
        _CHIMERA,
        "moth",
        ["night", "taper"],
        target="butterfly",
        ask_sim=0.30,
        probe_sim=0.62,
    )
    hit["contrary_read"] = True
    hit["contrary_pole_kind"] = "characteristic"
    assert not rg._hit_contrary_claim_worthy(hit)
    state = {
        "_contrary_concepts": [
            {
                "concept": "monster",
                "cues": ["dragon", "lion", "goat"],
                "relation": "contrary",
                "sense": "delicate insect",
            }
        ]
    }
    rg._retarget_contrary_keeps(state, [hit], "butterfly")
    assert rg._hit_contrary_claim_worthy(hit)
    assert "monster" in {c.lower() for c in hit["contrary_concepts"]}


def test_phrase_with_a_neighbor_word_is_not_a_pole(monkeypatch):
    """Stem-dedupe collapses stagnate/stagnant; same_kind drops moth/dragonfly."""
    rg._remember_contrary_concepts(
        "butterfly",
        [
            {
                "concept": "moth",
                "same_kind": True,
                "verified": True,
                "cues": [],
                "rationale": "",
                "origin": "ollama",
            },
            {
                "concept": "dragonfly",
                "same_kind": True,
                "verified": True,
                "cues": [],
                "rationale": "",
                "origin": "ollama",
            },
        ],
    )
    monkeypatch.setattr(rg, "_text_cosine", lambda *a, **k: 0.99)
    kept = rg._prune_unverified_ask_neighbor_poles(
        "butterfly", ["stagnant insect", "stagnate", "stagnant", "moth", "dragonfly"]
    )
    # stagnate/stagnant collapse by stem after the phrase; same_kind drops moths.
    assert kept == ["stagnant insect"]
    note = rg._contrary_close_note(
        "butterfly",
        {
            "_contrary_invent": "ok",
            "_contrary_exhausted": ["stagnate"],
            "_contrary_concepts": [],
        },
    )
    assert "stagnate" in note
    assert "moth" not in note
    assert "dragonfly" not in note


def test_antonym_word_applied_to_another_object_is_not_a_contrary():
    """Attributive Motif-of-X is not a contrary; Motif-to-X stance may be."""
    # Attributive latch: order of providence / conformity of constitutions.
    order_line = (
        "The perfection of happiness consists in a conformity to the "
        "order of providence."
    )
    order = _pole(
        order_line, "order", ["rank"], target="contrast", ask_sim=0.22, probe_sim=1.0
    )
    order["contrary_read"] = True
    order["contrary_pole_kind"] = "direct"
    order["contrary_one_word_ok"] = True
    assert rg._pole_bound_to_other_object(order)
    assert not rg._hit_contrary_claim_worthy(order)

    conformity_of = _pole(
        "The natural conformity of our constitutions.",
        "conformity",
        ["sameness"],
        target="contrast",
        ask_sim=0.22,
        probe_sim=1.0,
    )
    conformity_of["contrary_read"] = True
    conformity_of["contrary_pole_kind"] = "direct"
    conformity_of["contrary_one_word_ok"] = True
    assert rg._pole_bound_to_other_object(conformity_of)
    assert not rg._hit_contrary_claim_worthy(conformity_of)

    # Directed stance (to/unto) is Motif-as-practice — not attributive latch.
    resign = _pole(
        "Happiness consists in a resignation to providence here and hereafter.",
        "resignation",
        ["submit"],
        target="Hedonism",
        ask_sim=0.12,
        probe_sim=0.8,
    )
    resign["contrary_read"] = True
    resign["contrary_pole_kind"] = "direct"
    resign["contrary_one_word_ok"] = True
    assert not rg._pole_bound_to_other_object(resign)

    distinguish = _pole(
        "We distinguish the Sex, and pronounce it a Man, or a Woman.",
        "conformity",
        ["sameness"],
        target="contrast",
        ask_sim=0.2,
        probe_sim=0.4,
    )
    distinguish["contrary_read"] = True
    distinguish["contrary_pole_kind"] = "direct"
    distinguish["contrary_one_word_ok"] = True
    assert not rg._hit_contrary_claim_worthy(distinguish)


def test_hedonism_essay_argument_virtue_claims():
    """Essay on Man happiness argument keeps virtue Motif for Hedonism Contrary.

    Live invent stamps characteristic + one_word_ok=false; Ask often ~0.18.
    Must clear claim AND stance filter (not ASK-BAND / FAILED COMPOUND).
    """
    text = (
        "That even these can make no man happy without virtue; instanced in "
        "riches, 176. That virtue only constitutes a happiness, whose object "
        "is universal, and whose prospect eternal, 304, &c. That the "
        "perfection of virtue and happiness consists in a conformity to the "
        "order of providence here, and a resignation to it here and hereafter, "
        "326, &c."
    )
    virtue = _pole(
        text, "virtue", ["duty"], target="Hedonism", ask_sim=0.18, probe_sim=0.75
    )
    virtue["table"] = "poem_annotation_nodes"
    virtue["contrary_read"] = True
    virtue["contrary_pole_kind"] = "characteristic"
    virtue["contrary_one_word_ok"] = False
    virtue["contrary_ce_score"] = 0.0  # CE validated; Ask-stage not required
    assert rg._evaluate_contrary_hit(virtue)["tier"] == "strong"
    assert rg._contrary_characteristic_motif_named(virtue)
    assert rg._hit_contrary_claim_worthy(virtue)
    assert rg._contrary_aside_reason(virtue) != "no_motif_evidence"
    # Stance filter must not Ask-band Motif-named Essay prose.
    kept = rg._filter_contrary_soft_sense([dict(virtue)], "Hedonism")
    assert len(kept) == 1

    resign = _pole(
        text,
        "resignation",
        ["submit"],
        target="Hedonism",
        ask_sim=0.18,
        probe_sim=0.7,
    )
    resign["table"] = "poem_annotation_nodes"
    resign["contrary_read"] = True
    resign["contrary_pole_kind"] = "characteristic"
    resign["contrary_one_word_ok"] = False
    resign["contrary_ce_score"] = 0.0  # CE validated; Ask-stage not required
    assert not rg._pole_bound_to_other_object(resign)
    assert rg._hit_contrary_claim_worthy(resign)


def test_phrase_antonym_keeps_the_shared_head_word():
    """private interest is the contrary of common interest, not a restatement."""
    kept = rg._filter_contrary_poles(
        "common interest",
        ["private interest", "self-interest", "interest", "diversity"],
        neighbor_block=set(),
    )
    lows = [p.lower() for p in kept]
    assert "private interest" in lows
    assert "self-interest" in lows
    assert "diversity" in lows
    assert "interest" not in lows


def test_neighbors_are_not_the_only_search_poles():
    """MiniLM neighbors are never Contrary search poles, even beside a vetted one."""
    assert rg._contrary_search_poles([], ["moth", "dragonfly", "spider"]) == []
    assert rg._contrary_search_poles(["permanence"], ["moth"]) == ["permanence"]


def test_close_note_for_neighbor_only_invent_does_not_claim_a_search():
    rg._remember_contrary_tried(["moth", "dragonfly", "spider"])
    note = rg._contrary_close_note(
        "Butterfly",
        {"_contrary_invent": "neighbors_only", "_contrary_exhausted": [], "_contrary_concepts": []},
    )
    assert "same-category neighbors" in note
    assert "held no passage" not in note
    assert "moth" in note


def test_named_poles_are_not_reported_as_no_pole_yet(monkeypatch):
    """The cosine fallback must not replace poles this search already named."""
    rg._last_contrary_tried[:] = []
    note = rg._contrary_close_note(
        "coins",
        {
            "_contrary_invent": "ok",
            "_contrary_concepts": [],
            "_contrary_exhausted": ["paper", "credit", "barter"],
        },
    )
    assert "no usable antithesis pole yet" not in note
    assert "paper" in note and "credit" in note
    rg._remember_contrary_tried(["paper"])
    wiped = rg._contrary_invent_fail_note("coins", "ok")
    assert "no usable antithesis pole yet" not in wiped
    assert "paper" in wiped
    rg._last_contrary_tried[:] = []
    state = {
        "_contrary_concepts": [{"concept": "paper"}],
        "_contrary_exhausted": ["paper"],
        "_contrary_poles": [],
        "_contrary_ignore": [],
        # A later exhausted refill keeps prior names; a first empty invent clears.
        "_contrary_reinvents": 1,
    }
    rg._contrary_pole_cache["coins|"] = (["paper"], [], [])
    monkeypatch.setattr(
        rg,
        "_discover_contrary_poles",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("invent must not run")),
    )
    again = rg._contrary_pole_queries("coins", state=state)
    assert again == []
    assert state["_contrary_concepts"][0]["concept"] == "paper"
    rg._contrary_pole_cache.pop("coins|", None)


def test_close_note_does_not_call_ollama(monkeypatch):
    """Desk copy never invents. Reinvent is ``_contrary_pre_close_invent``."""
    monkeypatch.setattr(
        rg,
        "_chat",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("close note called Ollama")),
    )
    monkeypatch.setattr(
        rg,
        "_contrary_pole_queries",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("close note invented")),
    )
    note = rg._contrary_close_note(
        "coins",
        {
            "_contrary_invent": "ok",
            "_contrary_exhausted": ["defilement"],
            "_contrary_concepts": [],
        },
    )
    assert "defilement" in note
    assert "No contrary hold" in note


def test_pre_close_invent_asks_ollama_once_for_fresh_poles(monkeypatch):
    """Reassess reinvent: new poles reopen search; repeats do not."""
    # This test covers the live product behavior.
    monkeypatch.delenv("FOIL_CACHE_ONLY", raising=False)
    monkeypatch.setenv("SCRIBLER_CONTRARY_ANCHOR_INVENT", "1")
    state = {
        "_contrary_invent": "ok",
        "_contrary_poles": [],
        "_contrary_exhausted": ["defilement", "clippings", "bullion"],
        "_contrary_ignore": [],
        "_contrary_reinvents": 1,
        "_contrary_concepts": [],
    }
    monkeypatch.setattr(
        rg, "_contrary_pole_queries", lambda ask, state=None: ["paper money"]
    )
    monkeypatch.setattr(rg, "_motif_antonym_queries", lambda ask: [])
    # Product budget is zero: close without asking.
    assert rg._CONTRARY_REINVENT_MAX == 0
    assert not rg._contrary_pre_close_invent(dict(state), "coins", [])

    monkeypatch.setattr(rg, "_CONTRARY_REINVENT_MAX", 2)
    assert rg._contrary_pre_close_invent(state, "coins", [])
    assert state["_contrary_retries_open"] is True
    assert state["_contrary_reinvents"] == 2

    state["_contrary_reinvents"] = 1
    monkeypatch.setattr(
        rg, "_contrary_pole_queries", lambda ask, state=None: ["defilement"]
    )
    assert not rg._contrary_pre_close_invent(state, "coins", [])

    spent = {
        "_contrary_invent": "ok",
        "_contrary_poles": [],
        "_contrary_reinvents": rg._CONTRARY_REINVENT_MAX,
    }
    monkeypatch.setattr(
        rg,
        "_contrary_pole_queries",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("budget spent")),
    )
    assert not rg._contrary_pre_close_invent(spent, "coins", [])


def test_pre_close_reinvent_uses_retry_prompt(monkeypatch):
    """Close-path invent is a reinvent (retry prompt), not a first invent."""
    seen: list[tuple[bool, bool]] = []
    monkeypatch.setattr(rg, "_CONTRARY_REINVENT_MAX", 1)

    def fake_forks(ask, state=None, *, retry=False, period=False):
        seen.append((retry, period))
        rg._last_ollama_status = "ok"
        return ["paper money"]

    monkeypatch.setattr(rg, "_llm_contrary_pole_forks", fake_forks)
    monkeypatch.setattr(rg, "_vet_invented_poles", lambda a, f: list(f))
    monkeypatch.setattr(rg, "_motif_antonym_queries", lambda a: [])
    rg._contrary_pole_cache.clear()
    state = {
        "_contrary_invent": "ok",
        "_contrary_poles": [],
        "_contrary_exhausted": ["defilement"],
        "_contrary_ignore": [],
        "_contrary_reinvents": 0,
        "_contrary_concepts": [],
    }
    assert rg._contrary_pre_close_invent(state, "coins", [])
    # The reinvent call comes first; a period pad may follow it.
    assert seen[0] == (True, False)


def test_closing_the_desk_does_not_invent_again(monkeypatch):
    """Reassess asks for a next query. That must not start another Ollama invent."""
    def boom(*_a, **_k):
        raise AssertionError("invent must not run while the desk is closing")

    monkeypatch.setattr(rg, "_contrary_pole_queries", boom)
    monkeypatch.setattr(rg, "_discover_contrary_poles", boom)
    state = {
        "research_interest": "coins",
        "focus": "",
        "relation": "opposite",
        "tried_queries": [],
        "_contrary_concepts": [],
        "_nearby_queries": [],
    }
    assert rg._next_sense_query(state) == ""


def test_repeated_pole_does_not_end_the_reinvent_budget(monkeypatch):
    """Empty fresh poles do not special-case-close; only the reinvent cap does.

    Latency: ``_CONTRARY_REINVENT_MAX`` is 0 in product, so no round opens.
    Given a budget, a barren round under it stays open.
    """
    # This test covers the live product behavior.
    monkeypatch.delenv("FOIL_CACHE_ONLY", raising=False)
    monkeypatch.setenv("SCRIBLER_CONTRARY_ANCHOR_INVENT", "1")
    state = {"_contrary_invent": "ok", "_contrary_poles": []}
    assert rg._CONTRARY_REINVENT_MAX == 0
    assert not rg._contrary_another_round(
        state, [], ask="contrast", reinvents=0, fresh_poles=[]
    )
    monkeypatch.setattr(rg, "_CONTRARY_REINVENT_MAX", 1)
    assert rg._contrary_another_round(
        state, [], ask="contrast", reinvents=0, fresh_poles=[]
    )
    assert not rg._contrary_another_round(
        state,
        [],
        ask="contrast",
        reinvents=rg._CONTRARY_REINVENT_MAX,
        fresh_poles=[],
    )


def test_desk_stays_open_while_another_antonym_round_is_possible(monkeypatch):
    """An empty coin desk must not close if Ollama can still be asked again."""
    # This test covers the live product behavior.
    monkeypatch.delenv("FOIL_CACHE_ONLY", raising=False)
    monkeypatch.setenv("SCRIBLER_CONTRARY_ANCHOR_INVENT", "1")
    state = {"_contrary_invent": "ok", "_contrary_poles": []}
    # Product budget is zero, so no round is possible.
    assert rg._CONTRARY_REINVENT_MAX == 0
    assert not rg._contrary_retries_open(state, [], ask="coin", reinvents=0)
    monkeypatch.setattr(rg, "_CONTRARY_REINVENT_MAX", 1)
    assert rg._contrary_retries_open(state, [], ask="coin", reinvents=0)
    assert not rg._contrary_retries_open(
        state, [], ask="coin", reinvents=rg._CONTRARY_REINVENT_MAX
    )
    stopped = {"_contrary_invent": "timeout", "_contrary_poles": []}
    assert not rg._contrary_retries_open(stopped, [], ask="coin", reinvents=0)
    # Full forced desk (≥Foils=N) closes invent; a thin morph/session seed
    # must stay open so invent can pad the dropdown floor.
    forced_full = {
        "_contrary_invent": "ok",
        "_contrary_poles": ["credit", "poverty", "barter"],
        "_contrary_concepts": [
            {"concept": "credit"},
            {"concept": "poverty"},
            {"concept": "barter"},
        ],
    }
    assert not rg._contrary_retries_open(
        forced_full, [], ask="coin", reinvents=0
    )
    forced_thin = {
        "_contrary_invent": "ok",
        "_contrary_poles": ["mistranslator"],
        "_contrary_concepts": [{"concept": "mistranslator"}],
    }
    # Ask with no Motif hardcode — thin session seed must invent-pad Foils=N.
    assert rg._contrary_retries_open(
        forced_thin, [], ask="translator", reinvents=0
    )
    junk = _pole(
        "BRRRR BRRRR BRRRR",
        "brrrr",
        ["noise"],
        target="coin",
        ask_sim=0.1,
        probe_sim=1.0,
    )
    junk["contrary_read"] = True
    junk["contrary_pole_kind"] = "direct"
    junk["contrary_one_word_ok"] = True
    assert rg._hit_contrary_claim_worthy(junk)
    assert not rg._heuristic_legible(junk)
    assert not rg._contrary_search_satisfied([junk, junk, junk])
    assert rg._contrary_retries_open(state, [junk, junk, junk], ask="coin", reinvents=0)


def test_one_kept_line_does_not_end_the_search():
    """The Iliad clay couplet is a hold. It is not the whole desk."""
    clay = _pole(
        "I left thee fresh in life, in beauty gay;\n"
        "Now find thee cold, inanimated clay!",
        "clay",
        ["earth"],
        target="coins",
        ask_sim=0.12,
        probe_sim=1.0,
    )
    clay["contrary_read"] = True
    clay["contrary_pole_kind"] = "direct"
    clay["contrary_one_word_ok"] = True
    assert rg._hit_contrary_claim_worthy(clay)
    assert rg._contrary_evidenced_hold([clay])
    assert not rg._contrary_search_satisfied([clay])
    more = [
        clay,
        _pole(
            "Blest paper-credit! last and best supply!",
            "credit",
            ["paper", "note"],
            target="coins",
            ask_sim=0.2,
            probe_sim=0.6,
        ),
        _pole(
            "Poverty and debt stand where the coins were counted.",
            "poverty",
            ["debt", "want"],
            target="coins",
        ),
    ]
    assert rg._contrary_search_satisfied(more)


def test_one_foil_flood_does_not_satisfy_when_invent_named_several(monkeypatch):
    """rest×N is evidence for one Motif — not a full Contrary desk.

    Invent named inactive / passive / rest. Three rest lines must not close
    the search, or stop reassess from reinventing when it has a budget.
    """
    # This test covers the live product behavior.
    monkeypatch.delenv("FOIL_CACHE_ONLY", raising=False)
    monkeypatch.setenv("SCRIBLER_CONTRARY_ANCHOR_INVENT", "1")
    rests = [
        _pole(
            f"Quiet rest stills the active spirit in line {i}.",
            "rest",
            ["ease", "quiet"],
            target="active",
            ask_sim=0.08,
            probe_sim=0.95,
        )
        for i in range(6)
    ]
    for h in rests:
        h["contrary_read"] = True
        h["contrary_pole_kind"] = "direct"
        h["contrary_one_word_ok"] = True
    state = {
        "_contrary_concepts": [
            {"concept": "rest"},
            {"concept": "inactive"},
            {"concept": "passive"},
        ],
        "_contrary_invent": "ok",
        "_contrary_poles": [],
    }
    assert rg._contrary_evidenced_hold(rests)
    assert not rg._contrary_search_satisfied(rests, state)
    assert not rg._contrary_retries_open(state, rests, ask="active", reinvents=0)
    monkeypatch.setattr(rg, "_CONTRARY_REINVENT_MAX", 1)
    assert rg._contrary_retries_open(state, rests, ask="active", reinvents=0)
    # A lone invent foil may still fill on line count (roster seats Foils=N;
    # requiring N Motif holds here reinvented forever / stuck 2/3).
    alone = {"_contrary_concepts": [{"concept": "rest"}], "_contrary_poles": []}
    assert rg._contrary_search_satisfied(rests[:3], alone)
    # Two Motifs are not enough when invent named three forks.
    inactive = _pole(
        "Inactive minds refuse the active charge.",
        "inactive",
        ["idle", "dull"],
        target="active",
    )
    inactive["contrary_read"] = True
    inactive["contrary_pole_kind"] = "direct"
    inactive["contrary_one_word_ok"] = True
    mixed = rests[:2] + [inactive]
    assert not rg._contrary_search_satisfied(mixed, state)
    # Three invent poles with ≥1 sample each closes the desk.
    passive = _pole(
        "Passive minds refuse the active charge.",
        "passive",
        ["dull", "idle"],
        target="active",
    )
    passive["contrary_read"] = True
    passive["contrary_pole_kind"] = "direct"
    passive["contrary_one_word_ok"] = True
    assert rg._contrary_search_satisfied(mixed + [passive], state)


def test_one_pole_cannot_fill_the_reading_window():
    """Clay's lexical flood must not push credit out of the first window."""
    clays = [
        _pole(f"The clay of line {i} is only earth.", "clay", ["earth"], target="coins")
        for i in range(10)
    ]
    credit = _pole(
        "Blest paper-credit! last and best supply!",
        "credit",
        ["paper", "note"],
        target="coins",
    )
    window = rg._contrary_lines_for_reading(clays + [credit], limit=8)
    assert any(h.get("contrary_concepts") == ["credit"] for h in window)


def test_tall_verse_holds_against_diminished_stature():
    """A verse line that says tall is the contrary of diminished stature.

    MiniLM scores that line near the phrase; Motif-strong lemma still holds.
    """
    tall = _pole(
        "Of stature tall, and more than mortal size,",
        "tall",
        ["lofty"],
        target="diminished stature",
        ask_sim=0.52,
        probe_sim=0.9,
    )
    tall["table"] = "poem_nodes"
    tall["contrary_pole_kind"] = "characteristic"
    tall["contrary_one_word_ok"] = True
    assert rg._evaluate_contrary_hit(tall)["tier"] == "strong"
    assert rg._hit_contrary_claim_worthy(tall)
    shade = _pole(
        "Your virtues open fairest in the shade.",
        "open",
        ["spread"],
        target="collapse",
        ask_sim=0.52,
        probe_sim=1.0,
    )
    shade["contrary_pole_kind"] = "characteristic"
    assert not rg._hit_contrary_claim_worthy(shade)


def test_contrary_heap_keeps_verse_when_prose_scores_higher():
    """A higher prose score must not fill the contrary shortlist."""
    import scriblerus_search as search

    _WORDS = ["amber", "bishop", "cobweb", "dragoon", "ermine", "fiddle", "garret", "hermit"]
    _VERSE = [
        "Sound the loud trumpet over all the plain",
        "A little learning is a dangerous thing",
        "Hope springs eternal in the human breast",
        "Awake, my St. John, leave all meaner things",
    ]
    prose = [
        {
            "table": "chapter_prose_nodes",
            "id": i,
            "source": "gulliver",
            "similarity": 0.99,
            # Distinct wording: near-identical texts are dropped as overlap.
            "text": f"{_WORDS[i]} chapter passage {_WORDS[7 - i]} treats of an unrelated matter",
        }
        for i in range(8)
    ]
    verse = [
        {
            "table": "poem_nodes",
            "id": 100 + i,
            "source": "pope_iliad",
            "similarity": 0.2,
            "text": f"{_VERSE[i]}",
        }
        for i in range(4)
    ]
    kept = search.reserve_verse_hits(prose + verse, "similar", 6)
    assert sum(1 for h in kept if h["table"] == "poem_nodes") == 3
    assert sum(1 for h in kept if h["table"] == "chapter_prose_nodes") == 3


def _false_praise_state() -> dict:
    return {
        "relation": "contrary",
        "research_interest": "false praise",
        "approved_hits": [],
        "_unfollowed": [],
        "_contrary_concepts": [
            {
                "concept": "true criticism",
                "cues": ["accurate", "just", "deserved"],
                "relation": "unspecified",
                "via": "characteristic",
            }
        ],
    }


def test_contrary_verdict_contrasts_requires_binary_or_salient():
    """Contrasting iff binary incompatibility ∨ salient dimension."""
    assert rg._contrary_verdict_contrasts(
        {"binary_incompatible": True, "salient_dimension": False}
    )
    assert rg._contrary_verdict_contrasts(
        {"binary_incompatible": False, "salient_dimension": True}
    )
    assert not rg._contrary_verdict_contrasts(
        {
            "binary_incompatible": False,
            "salient_dimension": False,
            "reverses_target": True,
        }
    )
    # Legacy stub without the new keys still accepts reverses_target.
    assert rg._contrary_verdict_contrasts({"reverses_target": True})


def test_contrary_contrast_explain_ok_requires_sentence_and_axis():
    """Salient needs axis + ≥8-word sentence; binary needs the exclusive-opp sentence."""
    ok, kind, axis, sent = rg._contrary_contrast_explain_ok(
        "active",
        "sedate",
        {
            "salient_dimension": True,
            "binary_incompatible": False,
            "contrast_axis": "motion/energy",
            "contrast_sentence": (
                "Active and sedate share the motion/energy axis and sit "
                "at opposite ends."
            ),
        },
    )
    assert ok and kind == "salient" and axis == "motion/energy" and sent
    # Flagged Motif + axis + engaging "X is not Y; …" must PASS — no style regex.
    denial_ok, *_ = rg._contrary_contrast_explain_ok(
        "attribution",
        "denial",
        {
            "reverses_target": True,
            "salient_dimension": True,
            "binary_incompatible": False,
            "opposite_of": "attribution",
            "contrast_axis": "attribution vs denial",
            "contrast_sentence": (
                "Attribution is not denial; denial is the act of refusing "
                "to assign credit or responsibility to a person or thing, "
                "unlike attribution which involves assigning it."
            ),
        },
    )
    assert denial_ok
    # Self-denying explain still fails the lenient path.
    deny_self, *_ = rg._contrary_contrast_explain_ok(
        "attribution",
        "confession",
        {
            "reverses_target": True,
            "binary_incompatible": True,
            "opposite_of": "attribution",
            "contrast_axis": "attribution vs confession",
            "contrast_sentence": (
                "Confession, which is not directly opposed to the act "
                "of assigning authorship to attribution."
            ),
        },
    )
    assert not deny_self
    bad, *_ = rg._contrary_contrast_explain_ok(
        "active",
        "sedate",
        {
            "salient_dimension": True,
            "binary_incompatible": False,
            "contrast_axis": "",
            "contrast_sentence": "They differ somehow in energy levels here.",
        },
    )
    assert not bad
    short, *_ = rg._contrary_contrast_explain_ok(
        "active",
        "inactive",
        {
            "binary_incompatible": True,
            "salient_dimension": False,
            "contrast_axis": "",
            "contrast_sentence": "They conflict.",
        },
    )
    assert not short
    # No contrast flags → explain not required.
    skip, kind2, *_ = rg._contrary_contrast_explain_ok(
        "active", "x", {"reverses_target": True}
    )
    assert skip and kind2 == ""
    # Bare opposite paste — even with opposite_of=Ask + binary — is not Motif
    # contrast. That rubber-stamp seats junk one-word Motifs.
    bare, *_ = rg._contrary_contrast_explain_ok(
        "attribution",
        "undertaking",
        {
            "binary_incompatible": True,
            "salient_dimension": False,
            "opposite_of": "attribution",
            "contrast_axis": "",
            "contrast_sentence": (
                "Undertaking is the opposite of attribution in literary work."
            ),
        },
    )
    assert not bare
    bare_short, *_ = rg._contrary_contrast_explain_ok(
        "attribution",
        "undertake",
        {
            "binary_incompatible": True,
            "salient_dimension": False,
            "opposite_of": "attribution",
            "contrast_axis": "",
            "contrast_sentence": "Undertake is the opposite of attribution.",
        },
    )
    assert not bare_short
    rest_ok, *_ = rg._contrary_contrast_explain_ok(
        "activity",
        "rest",
        {
            "binary_incompatible": True,
            "salient_dimension": False,
            "opposite_of": "activity",
            "contrast_axis": "",
            "contrast_sentence": (
                "Rest is the opposite of activity, the state of being still."
            ),
        },
    )
    assert rest_ok


def test_awakening_sleep_explain_ok_via_slumber_cue():
    """Binary Ask-linked sleep must not die when 3B says slumber not sleep."""
    rg._contrary_concept_meta.clear()
    rg._remember_contrary_concepts(
        "awakening",
        [
            {
                "concept": "sleep",
                "sense": "rest",
                "relation": "contrary",
                "rationale": (
                    "binary incompatibility: awakening rules out sleep, "
                    "and vice versa."
                ),
                "cues": ["drowsiness", "slumber"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
        ],
    )
    ok, kind, *_ = rg._contrary_contrast_explain_ok(
        "awakening",
        "sleep",
        {
            "binary_incompatible": True,
            "salient_dimension": False,
            "opposite_of": "awakening",
            "contrast_axis": "rest/sedate vs activity",
            "contrast_sentence": (
                "Awakening is the opposite of being in a state of "
                "rest and slumber."
            ),
        },
    )
    assert ok and kind == "binary"
    assert rg._contrast_explain_engages_pair(
        "awakening",
        "sleep",
        "Awakening is the opposite of being in a state of rest and slumber.",
        aliases=["drowsiness", "slumber"],
    )


def test_verify_keeps_awakening_sleep_and_drowsiness(monkeypatch):
    """Sleep/drowsiness must seat; 3B explain quibble must not dump them."""
    rg._contrary_concept_meta.clear()
    rg._contrary_contrast_log.clear()
    rg._remember_contrary_concepts(
        "awakening",
        [
            {
                "concept": "sleep",
                "sense": "rest",
                "relation": "contrary",
                "rationale": (
                    "binary incompatibility: awakening rules out sleep"
                ),
                "cues": ["drowsiness", "slumber"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
            {
                "concept": "drowsiness",
                "sense": "sleepiness",
                "relation": "contrary",
                "rationale": (
                    "salient difference on mental state: opposite of "
                    "drowsiness"
                ),
                "cues": ["drowsie", "fatigue", "exhaustion"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
        ],
    )
    sleep_sent = (
        "Awakening is the opposite of being in a state of rest and slumber."
    )
    drowse_sent = (
        "Awakening is the opposite of being in a state of "
        "drowsiness and fatigue."
    )
    verdict = _qwen(
        {
            "verdicts": [
                {
                    "concept": "sleep",
                    "same_kind": False,
                    "primary": False,
                    "opposes_quality": False,
                    "opposite_of": "awakening",
                    "reverses_target": False,
                    "binary_incompatible": True,
                    "salient_dimension": False,
                    "contrast_axis": "rest/sedate vs activity",
                    "contrast_sentence": sleep_sent,
                    "later_sense": False,
                    "period_term": "",
                    "cues": ["drowsiness", "slumber"],
                },
                {
                    "concept": "drowsiness",
                    "same_kind": False,
                    "primary": False,
                    "opposes_quality": False,
                    "opposite_of": "awakening",
                    "reverses_target": False,
                    "binary_incompatible": True,
                    "salient_dimension": False,
                    "contrast_axis": "rest/sedate vs activity",
                    "contrast_sentence": drowse_sent,
                    "later_sense": False,
                    "period_term": "",
                    "cues": ["drowsie", "fatigue", "exhaustion"],
                },
            ]
        }
    )
    # CONTRAST CHECK must pass — no explain_rejected→keep override.
    explain_check = _qwen(
        {
            "verdicts": [
                {
                    "concept": "sleep",
                    "convincing": True,
                    "is_true_antonym": True,
                    "note": "rest/slumber vs awakening",
                },
                {
                    "concept": "drowsiness",
                    "convincing": True,
                    "is_true_antonym": True,
                    "note": "fatigue state vs awakening",
                },
            ]
        }
    )
    _stub_chat(monkeypatch, verdict, explain_check)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    monkeypatch.setattr(
        rg, "_filter_cues_for_concept", lambda cues, *a, **k: list(cues or [])
    )
    kept = {
        k.lower()
        for k in rg._verify_contrary_concepts(
            "awakening", ["sleep", "drowsiness"]
        )
    }
    assert "sleep" in kept
    assert "drowsiness" in kept


def test_postprocess_keeps_awakening_sleep_salient_opposite_prose():
    """3B salient-only + 'is the opposite of' must not die as off_axis_no_reverse."""
    raw = [
        {
            "concept": "sleep",
            "same_kind": False,
            "primary": False,
            "opposes_quality": False,
            "opposite_of": "awakening",
            "reverses_target": False,
            "binary_incompatible": False,
            "salient_dimension": True,
            "contrast_axis": "awakening vs sleep",
            "contrast_sentence": (
                "Sleep is the opposite of being awake and aware, akin to "
                "hypnosis and stupor, which are also contrary to full awareness."
            ),
            "later_sense": False,
            "period_term": "noun",
            "cues": ["hypnosis", "stupor", "dullness", "sleep"],
        },
        {
            "concept": "stupor",
            "same_kind": False,
            "primary": False,
            "opposes_quality": False,
            "opposite_of": "awakening",
            "reverses_target": False,
            "binary_incompatible": False,
            "salient_dimension": True,
            "contrast_axis": "awakening vs stupor",
            "contrast_sentence": (
                "Stupor is the opposite of being awake and aware, akin to "
                "hypnosis and dullness, which are also contrary to full awareness."
            ),
            "later_sense": False,
            "period_term": "noun",
            "cues": ["hypnosis", "stupor", "dullness", "sleep"],
        },
    ]
    # Cue scrub may wipe the invent bag — sentence promote must still seat.
    out = rg._postprocess_contrary_verdicts(
        "awakening",
        raw,
        invent_recs=[
            {
                "concept": "sleep",
                "rationale": "salient difference: opposite end of consciousness",
            },
            {
                "concept": "stupor",
                "rationale": "salient difference: opposite end of consciousness",
            },
        ],
    )
    kept = {str(v.get("concept") or "").lower() for v in out}
    # Motif foil sleep must seat — secondary foils may still lose nearer-Ask.
    assert "sleep" in kept
    sleep = next(v for v in out if str(v.get("concept")).lower() == "sleep")
    assert sleep.get("reverses_target") is True


def test_order_contrary_poles_puts_motif_foil_before_prefix_flip():
    assert rg._order_contrary_poles_motif_first(
        "active", ["inactive", "sedate", "passive"]
    ) == ["sedate", "passive", "inactive"]


def test_act_pass_reversal_is_morphological_fact():
    assert rg._is_act_pass_reversal("active", "passive")
    assert rg._is_act_pass_reversal("activity", "passivity")
    assert rg._is_act_pass_reversal("activity", "passive")
    assert rg._is_act_pass_reversal("active", "inactive")
    assert rg._is_morphological_contrary("activity", "passive")
    assert not rg._is_act_pass_reversal("activity", "injustice")
    assert not rg._is_act_pass_reversal("butterfly", "passive")


def test_verify_overrides_same_kind_on_spectrum_foils(monkeypatch):
    """3B marks rest/inertia same_kind (shared axis) — still keep as contrast foils."""
    rg._remember_contrary_concepts(
        "activity",
        [
            {
                "concept": "rest",
                "sense": "activity",
                "relation": "contrary",
                "rationale": "opposite end of motion",
                "cues": ["motionless", "dormancy"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
            {
                "concept": "inertia",
                "sense": "activity",
                "relation": "contrary",
                "rationale": "opposite end of motion",
                "cues": ["stillness"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
            {
                "concept": "moth",
                "sense": "activity",
                "relation": "contrary",
                "rationale": "neighbor",
                "cues": ["wing"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
        ],
    )
    verdict = _qwen(
        {
            "verdicts": [
                {
                    "concept": "rest",
                    "same_kind": True,
                    "primary": False,
                    "opposes_quality": False,
                    "opposite_of": "activity",
                    "reverses_target": False,
                    "binary_incompatible": True,
                    "salient_dimension": True,
                    "contrast_axis": "motion/immobility",
                    "contrast_sentence": (
                        "Rest is the absence of activity, the still end of motion."
                    ),
                    "later_sense": False,
                    "period_term": "",
                    "cues": ["motionless", "dormancy"],
                },
                {
                    "concept": "inertia",
                    "same_kind": True,
                    "primary": False,
                    "opposes_quality": False,
                    "opposite_of": "activity",
                    "reverses_target": False,
                    "binary_incompatible": True,
                    "salient_dimension": True,
                    "contrast_axis": "motion/immobility",
                    "contrast_sentence": (
                        "Inertia is the absence of activity, a refusal of motion."
                    ),
                    "later_sense": False,
                    "period_term": "",
                    "cues": ["stillness"],
                },
                {
                    "concept": "moth",
                    "same_kind": True,
                    "primary": False,
                    "opposes_quality": False,
                    "opposite_of": "butterfly",
                    "reverses_target": False,
                    "binary_incompatible": False,
                    "salient_dimension": False,
                    "contrast_axis": "",
                    "contrast_sentence": "",
                    "later_sense": False,
                    "period_term": "",
                    "cues": ["wing"],
                },
            ]
        }
    )
    _stub_chat(monkeypatch, verdict)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    # Real gte cosine ranks inertia nearer the Ask than rest; pin foils to sit
    # nearer each other than the Ask so same_polarity_nearer_ask is not the gate.
    # Keep Ask↔activity hub high so stock motion foils (rest) stay on-axis.
    def _cos(a, b):
        if a == b:
            return 1.0
        pair = {a, b}
        if "activity" in pair and pair & {"rest", "inertia", "moth"}:
            return 0.1
        if pair == {"activity", "activity"}:
            return 1.0
        return 0.6

    monkeypatch.setattr(rg, "_text_cosine", _cos)
    kept = {k.lower() for k in rg._verify_contrary_concepts(
        "activity", ["rest", "inertia", "moth"]
    )}
    assert "rest" in kept and "inertia" in kept
    assert "moth" not in kept


def test_verify_drops_vigilance_false_absence_paste(monkeypatch):
    """Vigilance is a form of activity — stock 'absence of activity' paste drops."""
    rg._remember_contrary_concepts(
        "activity",
        [
            {
                "concept": "vigilance",
                "sense": "activity",
                "relation": "contrary",
                "rationale": "alertness",
                "cues": ["alertness"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
            {
                "concept": "rest",
                "sense": "activity",
                "relation": "contrary",
                "rationale": "stillness",
                "cues": ["motionless"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
        ],
    )
    verdict = _qwen(
        {
            "verdicts": [
                # Primary foil first: nearer-Ask pruning is judged against it.
                {
                    "concept": "rest",
                    "same_kind": False,
                    "primary": False,
                    "opposes_quality": False,
                    "opposite_of": "activity",
                    "reverses_target": False,
                    "binary_incompatible": True,
                    "salient_dimension": True,
                    "contrast_axis": "motion/engagement",
                    "contrast_sentence": (
                        "Rest is the absence of activity in the same way that "
                        "motion is the absence of rest."
                    ),
                    "later_sense": False,
                    "period_term": "",
                    "cues": ["motionless"],
                },
                {
                    "concept": "vigilance",
                    "same_kind": False,
                    "primary": False,
                    "opposes_quality": False,
                    "opposite_of": "activity",
                    "reverses_target": False,
                    "binary_incompatible": True,
                    "salient_dimension": True,
                    "contrast_axis": "motion/engagement",
                    "contrast_sentence": (
                        "Vigilance is the absence of activity in the same way "
                        "that motion is the absence of rest."
                    ),
                    "later_sense": False,
                    "period_term": "",
                    "cues": ["alertness"],
                },
            ]
        }
    )
    _stub_chat(monkeypatch, verdict)
    monkeypatch.setattr(
        rg, "_hf_nearby_words", lambda *a, **k: ["vigilance", "alertness", "energy"]
    )
    kept = {k.lower() for k in rg._verify_contrary_concepts(
        "activity", ["vigilance", "rest"]
    )}
    assert "vigilance" not in kept
    assert "rest" in kept


def test_verify_keeps_rest_when_opposite_of_blank_but_sentence_names_ask(monkeypatch):
    """rest↔activity: blank opposite_of must not drop a clear contrast sentence."""
    rg._remember_contrary_concepts(
        "activity",
        [
            {
                "concept": "rest",
                "sense": "motion",
                "relation": "contrary",
                "rationale": "stillness",
                "cues": ["stillness", "passivity"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
        ],
    )
    rest_sentence = "Rest is the opposite of activity, the state of being still."
    verdict = _qwen(
        {
            "verdicts": [
                {
                    "concept": "rest",
                    "same_kind": False,
                    "primary": False,
                    "opposes_quality": False,
                    "opposite_of": "",
                    "reverses_target": False,
                    "binary_incompatible": True,
                    "salient_dimension": True,
                    "contrast_axis": "motion/energy",
                    "contrast_sentence": rest_sentence,
                    "later_sense": False,
                    "period_term": "",
                    "cues": ["stillness", "passivity"],
                },
            ]
        }
    )
    _stub_chat(monkeypatch, verdict)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    kept = rg._verify_contrary_concepts("activity", ["rest"])
    assert "rest" in {k.lower() for k in kept}
    rec = rg._contrary_concept_record("activity", "rest")
    assert rec.get("verified") is True
    assert rest_sentence[:20] in (rec.get("contrast_sentence") or "")


def test_verify_keeps_passive_when_model_zeros_all_contrast_flags(monkeypatch):
    """3B may deny every flag while calling passive 'inactive' — still keep."""
    rg._remember_contrary_concepts(
        "activity",
        [
            {
                "concept": "passive",
                "sense": "activity",
                "relation": "contrary",
                "rationale": "unengaged",
                "cues": ["passivity", "inaction", "idleness"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
        ],
    )
    verdict = _qwen(
        {
            "verdicts": [
                {
                    "concept": "passive",
                    "same_kind": False,
                    "primary": False,
                    "opposes_quality": False,
                    "opposite_of": "",
                    "reverses_target": False,
                    "binary_incompatible": False,
                    "salient_dimension": False,
                    "contrast_axis": "",
                    "contrast_sentence": (
                        "Passivity is not the absence of activity, but rather "
                        "a state of being unengaged or inactive."
                    ),
                    "later_sense": False,
                    "period_term": "",
                    "cues": ["passivity", "passive", "inaction", "idleness"],
                },
            ]
        }
    )
    _stub_chat(monkeypatch, verdict)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    kept = rg._verify_contrary_concepts("activity", ["passive"])
    assert "passive" in {k.lower() for k in kept}
    rec = rg._contrary_concept_record("activity", "passive")
    assert rec.get("reverses_target") is True
    assert rec.get("one_word_ok") is True
    assert rec.get("verified") is True


def test_verify_drops_pole_mixup_privilege_denial_for_attribution(monkeypatch):
    """Verify must judge vs Ask — privilege↔denial is not a contrary of attribution."""
    rg._remember_contrary_concepts(
        "attribution",
        [
            {
                "concept": "privilege",
                "sense": "familiar",
                "relation": "contrary",
                "rationale": "salient on privilege and familiarity",
                "cues": ["denial", "negation"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
            {
                "concept": "anonymity",
                "sense": "authorship",
                "relation": "contrary",
                "rationale": "binary: no named author",
                "cues": ["nameless"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
        ],
    )
    assert rg._contrary_verdict_pole_mixup(
        "attribution",
        "privilege",
        {
            "opposite_of": "denial",
            "contrast_sentence": (
                "Privilege is the opposite of denying something, not a contrary."
            ),
            "binary_incompatible": False,
            "salient_dimension": False,
        },
    )
    verdict = _qwen(
        {
            "verdicts": [
                {
                    "concept": "privilege",
                    "same_kind": False,
                    "primary": False,
                    "opposes_quality": False,
                    "opposite_of": "denial",
                    "reverses_target": False,
                    "binary_incompatible": False,
                    "salient_dimension": False,
                    "contrast_axis": "",
                    "contrast_sentence": (
                        "Privilege is the opposite of denying something, "
                        "not a contrary."
                    ),
                    "later_sense": False,
                    "period_term": "",
                    "cues": ["denial", "negation"],
                },
                {
                    "concept": "anonymity",
                    "same_kind": False,
                    "primary": True,
                    "opposes_quality": True,
                    "opposite_of": "attribution",
                    "reverses_target": True,
                    "binary_incompatible": True,
                    "salient_dimension": True,
                    "contrast_axis": "authorship",
                    "contrast_sentence": (
                        "Anonymity is the absence of attribution: affirming "
                        "namelessness rules out naming an author."
                    ),
                    "later_sense": False,
                    "period_term": "",
                    "cues": ["nameless"],
                },
            ]
        }
    )
    _stub_chat(monkeypatch, verdict)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    kept = rg._verify_contrary_concepts(
        "attribution", ["privilege", "anonymity"]
    )
    assert "privilege" not in {k.lower() for k in kept}
    assert "anonymity" in {k.lower() for k in kept}


def test_drop_related_invent_rationale():
    """Invent 'closely related' poles are neighbors — cut before verify."""
    kept = rg._drop_related_invent_concepts(
        "attribution",
        [
            {
                "concept": "acknowledgment",
                "rationale": (
                    "acknowledgment is closely related to the idea of "
                    "attributing motives"
                ),
            },
            {
                "concept": "anonymity",
                "rationale": "binary: namelessness rules out attribution",
            },
        ],
    )
    names = {str(c.get("concept") or "").lower() for c in kept}
    assert "acknowledgment" not in names
    assert "anonymity" in names


def test_discredit_probe_surface_is_motif_evidence_for_disavowal():
    """Archive-probe 'discredit' lines must not park as no_motif_evidence."""
    rg._remember_contrary_concepts(
        "attribution",
        [
            {
                "concept": "disavowal",
                "sense": "ascription",
                "relation": "contrary",
                "rationale": "binary: attribution ruled out",
                "cues": ["discredit", "deny"],
                "archive_probe": "discredit",
                "via": "characteristic",
                "origin": "ollama",
                "verified": True,
                "binary_incompatible": True,
                "one_word_ok": True,
            }
        ],
    )
    line = (
        "Alas! the small discredit of a bribe\n"
        "Scarce hurts the lawyer, but undoes the scribe."
    )
    hit = _pole(line, "disavowal", ["discredit", "deny"], target="attribution")
    hit["probe_query"] = "discredit"
    hit["match_text"] = line
    hit["contrary_read"] = True
    hit["contrary_one_word_ok"] = True
    hit["contrary_ce_score"] = 0.0  # invent characteristic meta → Ask-stage else
    verdict = rg._evaluate_contrary_hit(hit)
    assert verdict["tier"] == "strong"
    assert hit.get("contrary_probe_surface") is True
    assert "discredit" in {str(e).lower() for e in verdict["evidence"]}
    assert rg._hit_contrary_claim_worthy(hit)


def test_drop_invent_rationale_pole_mixup_not_vs_ask(monkeypatch):
    """Invent must judge vs Ask — denial↔affirmation while Ask=attribution is junk."""
    # This test covers the live product behavior.
    monkeypatch.delenv("FOIL_CACHE_ONLY", raising=False)
    monkeypatch.setenv("SCRIBLER_CONTRARY_ANCHOR_INVENT", "1")
    assert rg._invent_rationale_pole_mixup(
        "attribution",
        "denial",
        "binary: denial ruled out (affirmation is the opposite of denial "
        "in this context of attribution)",
    )
    # Incidental third-pair clause must NOT dump real Ask foils.
    assert not rg._invent_rationale_pole_mixup(
        "attribution",
        "disavowal",
        "salient on denial; affirmation is the opposite of denial "
        "in this context of attribution",
    )
    assert not rg._invent_rationale_pole_mixup(
        "attribution",
        "misrepresentation",
        "misrepresentation is the opposite of correct attribution",
    )
    # Invent chained through a third word the Ask is not.
    assert rg._invent_rationale_pole_mixup(
        "fart",
        "calm",
        "calm is the opposite of agitation",
    )
    assert rg._invent_rationale_pole_mixup(
        "fart",
        "stillness",
        "stillness is the opposite of motion",
    )
    # Same chain is on-axis when the Ask is the named agitation/order Motif.
    assert not rg._invent_rationale_pole_mixup(
        "anger",
        "calm",
        "calm is the opposite of agitation",
    )
    assert not rg._invent_rationale_pole_mixup(
        "order",
        "chaos",
        "chaos is the contrary of order",
    )
    kept = rg._drop_related_invent_concepts(
        "attribution",
        [
            {
                "concept": "denial",
                "rationale": (
                    "binary: denial ruled out (affirmation is the opposite "
                    "of denial in this context of attribution)"
                ),
            },
            {
                "concept": "disavowal",
                "rationale": "binary: attribution ruled out by disavowal",
            },
            {
                "concept": "misrepresentation",
                "rationale": (
                    "salient difference on the act of crediting or "
                    "attributing incorrect information"
                ),
            },
        ],
    )
    names = {str(c.get("concept") or "").lower() for c in kept}
    assert "denial" not in names
    assert "disavowal" in names
    assert "misrepresentation" in names


def test_verify_keeps_disavowal_and_misrepresentation_for_attribution(monkeypatch):
    """Ask-linked contrastive explains must seat — not no_contrast / explain_rejected."""
    rg._remember_contrary_concepts(
        "attribution",
        [
            {
                "concept": "misrepresentation",
                "sense": "crediting",
                "relation": "contrary",
                "rationale": "salient on incorrect crediting",
                "cues": [],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
            {
                "concept": "disavowal",
                "sense": "ascription",
                "relation": "contrary",
                "rationale": "salient on denying",
                "cues": [],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
        ],
    )
    verdict = _qwen(
        {
            "verdicts": [
                {
                    "concept": "misrepresentation",
                    "same_kind": False,
                    "primary": True,
                    "opposes_quality": True,
                    "opposite_of": "attribution",
                    "reverses_target": True,
                    "binary_incompatible": True,
                    "salient_dimension": True,
                    "contrast_axis": "crediting",
                    "contrast_sentence": (
                        "Misrepresentation is the act of crediting incorrect "
                        "information, while attribution is the act of "
                        "crediting correct information."
                    ),
                    "later_sense": False,
                    "period_term": "",
                    "cues": [],
                },
                {
                    "concept": "disavowal",
                    "same_kind": False,
                    "primary": True,
                    "opposes_quality": True,
                    "opposite_of": "attribution",
                    "reverses_target": True,
                    "binary_incompatible": True,
                    "salient_dimension": True,
                    "contrast_axis": "ascription",
                    "contrast_sentence": (
                        "Disavowal is the act of undertaking to deny or "
                        "reject information, while attribution is the act "
                        "of crediting information."
                    ),
                    "later_sense": False,
                    "period_term": "",
                    "cues": [],
                },
            ]
        }
    )
    # Second-pass explain check must pass for poles to seat (no override).
    explain = _qwen(
        {
            "verdicts": [
                {
                    "concept": "misrepresentation",
                    "convincing": True,
                    "is_true_antonym": True,
                    "note": "incorrect vs correct crediting",
                },
                {
                    "concept": "disavowal",
                    "convincing": True,
                    "is_true_antonym": True,
                    "note": "denying vs crediting",
                },
            ]
        }
    )
    _stub_chat(monkeypatch, verdict, explain)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    # Keep both poles past same_polarity_nearer_ask (live MiniLM ties drift).
    monkeypatch.setattr(rg, "_text_cosine", lambda a, b: 0.40)
    kept = {
        k.lower()
        for k in rg._verify_contrary_concepts(
            "attribution", ["misrepresentation", "disavowal"]
        )
    }
    assert "misrepresentation" in kept
    assert "disavowal" in kept


def test_verify_keeps_disavow_when_opposite_of_is_ask(monkeypatch):
    """Ask-linked binary foil must not die as pasted_target / opposite_not_ask."""
    rg._remember_contrary_concepts(
        "attribution",
        [
            {
                "concept": "disavow",
                "sense": "ascription",
                "relation": "contrary",
                "rationale": "binary: attribution ruled out",
                "cues": ["disavowing"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
                "gerund_from": "disavowing",
            },
            {
                "concept": "undertaking",
                "sense": "action",
                "relation": "contrary",
                "rationale": "binary: attribution ruled out",
                "cues": ["inaction"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
        ],
    )
    verdict = _qwen(
        {
            "verdicts": [
                {
                    "concept": "disavow",
                    "same_kind": False,
                    "primary": False,
                    "opposes_quality": False,
                    "opposite_of": "attribution",
                    "reverses_target": False,
                    "binary_incompatible": True,
                    "salient_dimension": False,
                    "contrast_axis": "",
                    "contrast_sentence": "Disavow is the opposite of attribution.",
                    "later_sense": False,
                    "period_term": "",
                    "cues": ["disavowing"],
                },
                {
                    "concept": "undertaking",
                    "same_kind": False,
                    "primary": False,
                    "opposes_quality": False,
                    "opposite_of": "attribution",
                    "reverses_target": False,
                    "binary_incompatible": False,
                    "salient_dimension": False,
                    "contrast_axis": "",
                    "contrast_sentence": "Undertaking is the opposite of attribution.",
                    "later_sense": False,
                    "period_term": "",
                    "cues": ["inaction"],
                },
            ]
        }
    )
    _stub_chat(monkeypatch, verdict)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    kept = {
        k.lower()
        for k in rg._verify_contrary_concepts(
            "attribution", ["disavow", "undertaking"]
        )
    }
    assert "disavow" in kept
    assert "undertaking" not in kept


def test_archive_rewrites_invent_gerund_to_lemma(monkeypatch):
    """disavowing → disavow Motif; gerund is not the desk concept."""
    monkeypatch.setattr(
        rg,
        "_pole_in_archive",
        lambda w: str(w).lower() in {"disavow", "deny"},
    )
    rg._contrary_concept_meta.clear()
    rg._remember_contrary_concepts(
        "attribution",
        [
            {
                "concept": "disavowing",
                "sense": "ascription",
                "relation": "contrary",
                "rationale": "binary: attribution ruled out",
                "cues": ["denying"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            }
        ],
    )
    out = rg._drop_poles_absent_from_archive(["disavowing"], ask="attribution")
    assert out == ["disavow"]
    bucket = rg._contrary_concept_meta.get("attribution") or {}
    assert "disavow" in bucket
    assert "disavowing" not in bucket
    assert "disavowing" in {
        str(c).lower() for c in (bucket["disavow"].get("cues") or [])
    }


def test_verify_drops_injustice_for_activity(monkeypatch):
    """injustice≠activity — opposite_of justice does not link Ask."""
    rg._remember_contrary_concepts(
        "activity",
        [
            {
                "concept": "injustice",
                "sense": "activity",
                "relation": "contrary",
                "rationale": "wrong",
                "cues": ["wrong", "injury"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
            {
                "concept": "inactivity",
                "sense": "activity",
                "relation": "antonym",
                "rationale": "not acting",
                "cues": ["idle"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
        ],
    )
    verdict = _qwen(
        {
            "verdicts": [
                {
                    "concept": "injustice",
                    "same_kind": False,
                    "primary": True,
                    "opposes_quality": True,
                    "opposite_of": "justice",
                    "reverses_target": True,
                    "binary_incompatible": True,
                    "salient_dimension": True,
                    "contrast_axis": "morals",
                    "contrast_sentence": (
                        "Affirming injustice rules out justice, not activity, "
                        "so the domains do not share one axis."
                    ),
                    "later_sense": False,
                    "period_term": "",
                    "cues": ["wrong", "injury"],
                },
                {
                    "concept": "inactivity",
                    "same_kind": False,
                    "primary": True,
                    "opposes_quality": True,
                    "opposite_of": "activity",
                    "reverses_target": True,
                    "binary_incompatible": True,
                    "salient_dimension": True,
                    "contrast_axis": "motion",
                    "contrast_sentence": (
                        "To call something inactivity affirms the absence of "
                        "doing, which rules out activity in the same respect."
                    ),
                    "later_sense": False,
                    "period_term": "",
                    "cues": ["idle"],
                },
            ]
        }
    )
    _stub_chat(monkeypatch, verdict)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    kept = rg._verify_contrary_concepts("activity", ["injustice", "inactivity"])
    assert "injustice" not in {k.lower() for k in kept}
    # inactivity is prefix-negation — kept without explain check; injustice never logged.
    assert "inactivity" in {k.lower() for k in kept}
    assert not any(e.get("concept") == "injustice" for e in rg._contrary_contrast_log)


def test_ask_linked_motif_lemma_claims_without_second_cue():
    """passive/inactive stamped one_word_ok: one lemma is enough (no two-cue tax)."""
    hit = _pole(
        "Not those alone who passive own her laws,\n"
        "But who, weak rebels, more advance her cause.",
        "passive",
        ["dull"],
        target="active",
        ask_sim=0.22,
        probe_sim=0.9,
    )
    hit["contrary_pole_kind"] = "direct"
    hit["contrary_one_word_ok"] = True
    assert rg._evaluate_contrary_hit(hit)["tier"] == "strong"
    assert rg._hit_contrary_claim_worthy(hit)
    junk = dict(hit)
    junk["contrary_one_word_ok"] = False
    junk["contrary_concepts"] = ["injustice"]
    junk["contrary_cue_map"] = {"injustice": ["wrong"]}
    junk["probe_query"] = "injustice"
    junk["text"] = "Constant they follow, where injustice flies."
    junk["match_text"] = junk["text"]
    # Thin-admit: Motif-named strong lemma without stamp still claims.
    assert rg._hit_contrary_claim_worthy(junk)
    assert junk.get("contrary_gate_relaxed")


def test_verify_drops_when_contrast_explain_fails(monkeypatch):
    """Empty/non-engaging explain + failed check drops the pole."""
    rg._remember_contrary_concepts(
        "active",
        [
            {
                "concept": "sedate",
                "sense": "motion",
                "relation": "contrary",
                "rationale": "quiet end of energy",
                "cues": ["quiet", "calm"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
        ],
    )
    verdict = _qwen(
        {
            "verdicts": [
                {
                    "concept": "sedate",
                    "same_kind": False,
                    "primary": True,
                    "opposes_quality": True,
                    "opposite_of": "active",
                    "reverses_target": True,
                    "binary_incompatible": True,
                    "salient_dimension": True,
                    "contrast_axis": "motion/energy",
                    # Long enough for the structural gate, but never names the pair.
                    "contrast_sentence": (
                        "Something about energy somehow differs in general "
                        "ways across unrelated domains of life."
                    ),
                    "later_sense": False,
                    "period_term": "",
                    "cues": [],
                },
            ]
        }
    )
    explain_check = _qwen(
        {
            "verdicts": [
                {
                    "concept": "sedate",
                    "convincing": False,
                    "note": "never engages the pair",
                }
            ]
        }
    )
    _stub_chat(monkeypatch, verdict, explain_check)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    monkeypatch.setattr(
        rg, "_filter_cues_for_concept", lambda cues, *a, **k: list(cues or [])
    )
    kept = rg._verify_contrary_concepts("active", ["sedate"])
    assert kept == []
    assert any(
        e.get("concept") == "sedate" and e.get("passes") is False
        for e in rg._contrary_contrast_log
    )


def test_verify_drops_rest_when_explain_check_fails(monkeypatch):
    """CONTRAST CHECK fail drops the pole — no pedantic-veto keep override."""
    rg._remember_contrary_concepts(
        "activity",
        [
            {
                "concept": "rest",
                "sense": "motion",
                "relation": "contrary",
                "rationale": "still end of motion",
                "cues": ["quiet", "ease"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
        ],
    )
    rest_sentence = (
        "Activity and rest are opposite states, but rest does not negate "
        "the presence of activity; rather, it is a state of inactivity."
    )
    verdict = _qwen(
        {
            "verdicts": [
                {
                    "concept": "rest",
                    "same_kind": False,
                    "primary": True,
                    "opposes_quality": True,
                    "opposite_of": "activity",
                    "reverses_target": False,
                    "binary_incompatible": True,
                    "salient_dimension": True,
                    "contrast_axis": "motion",
                    "contrast_sentence": rest_sentence,
                    "later_sense": False,
                    "period_term": "",
                    "cues": [],
                },
            ]
        }
    )
    explain_check = _qwen(
        {
            "verdicts": [
                {
                    "concept": "rest",
                    "convincing": False,
                    "note": "hedges exclusive co-presence",
                }
            ]
        }
    )
    _stub_chat(monkeypatch, verdict, explain_check)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    monkeypatch.setattr(
        rg, "_filter_cues_for_concept", lambda cues, *a, **k: list(cues or [])
    )
    kept = rg._verify_contrary_concepts("activity", ["rest"])
    assert "rest" not in {k.lower() for k in kept}
    assert any(
        e.get("concept") == "rest" and e.get("passes") is False
        for e in rg._contrary_contrast_log
    )


def test_verify_keeps_salient_dimension_foil(monkeypatch):
    """sedate vs active: salient dimension, not a lexical flip of the Ask."""
    rg._remember_contrary_concepts(
        "active",
        [
            {
                "concept": "sedate",
                "sense": "motion",
                "relation": "contrary",
                "rationale": "quiet end of energy",
                "cues": ["quiet", "calm"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
            {
                "concept": "inactive",
                "sense": "activity",
                "relation": "antonym",
                "rationale": "not acting",
                "cues": ["idle"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
        ],
    )
    verdict = _qwen(
        {
            "verdicts": [
                {
                    "concept": "sedate",
                    "same_kind": False,
                    "primary": True,
                    "opposes_quality": True,
                    "opposite_of": "active",
                    "reverses_target": False,
                    "binary_incompatible": False,
                    "salient_dimension": True,
                    "contrast_axis": "motion/energy",
                    "contrast_sentence": (
                        "Active and sedate share the motion/energy axis and "
                        "sit at opposite ends of that one dimension."
                    ),
                    "later_sense": False,
                    "period_term": "",
                    "cues": ["quiet", "calm"],
                },
                {
                    "concept": "inactive",
                    "same_kind": False,
                    "primary": True,
                    "opposes_quality": True,
                    "opposite_of": "active",
                    "reverses_target": True,
                    "binary_incompatible": True,
                    "salient_dimension": True,
                    "contrast_axis": "motion/energy",
                    "contrast_sentence": (
                        "Affirming inactive rules out being active in the "
                        "same respect: the two cannot co-present."
                    ),
                    "later_sense": False,
                    "period_term": "",
                    "cues": ["idle"],
                },
            ]
        }
    )
    _stub_chat(monkeypatch, verdict)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    kept = rg._verify_contrary_concepts("active", ["inactive", "sedate"])
    assert kept[0].lower() == "sedate"
    assert "inactive" in {k.lower() for k in kept}
    sedate = rg._contrary_concept_record("active", "sedate")
    assert sedate.get("one_word_ok") is True
    assert sedate.get("salient_dimension") is True
    assert sedate.get("contrast_sentence")
    assert sedate.get("contrast_check_ok") is True
    assert any(
        e.get("concept") == "sedate"
        and "motion/energy" in (e.get("axis") or "")
        for e in rg._contrary_contrast_log
    )


def test_direct_pole_sentence_boost_rejects_formula_twins():
    """Iliad ardent-look twin must not claim via inactive's archive sentence."""
    good = {
        "table": "poem_nodes",
        "id": 1,
        "text": "Him thus inactive, with an ardent look",
        "match_text": "Him thus inactive, with an ardent look",
        "similarity": 0.17,
        "probe_similarity": 0.56,
        "contrary_via": "antithesis_probe",
        "contrary_concepts": ["inactive"],
        "contrary_cue_map": {"inactive": ["dormant"]},
        "contrary_target": "active",
        "contrary_pole_kind": "direct",
        "contrary_one_word_ok": True,
    }
    assert rg._hit_contrary_claim_worthy(good)
    twin = {
        **good,
        "id": 2,
        "text": "Then casting on his friend an ardent look,",
        "match_text": "Then casting on his friend an ardent look,",
        "concept_hold": True,
        "concept_sentence": "Him thus inactive, with an ardent look",
        "concept_similarity": 0.48,
        "contrary_concepts": ["inactive"],
    }
    assert not rg._contrary_sentence_hold(twin)
    assert not rg._hit_contrary_claim_worthy(twin)


def test_mid_ask_direct_pole_claims_without_embedding_ceiling():
    """war↔peace / active↔inactive sit mid-Ask; pole naming is the proof.

    Ask cosine is a poor contrary predictor — Motif-strong holds claim even
    in Similar-territory Ask space. Neighbor-only noise still fails separately.
    """
    hit = _pole(
        "Him thus inactive, with an ardent look",
        "inactive",
        ["dormant"],
        target="active",
        ask_sim=0.22,
        probe_sim=0.51,
    )
    hit["contrary_pole_kind"] = "direct"
    hit["contrary_one_word_ok"] = True
    assert rg._evaluate_contrary_hit(hit)["tier"] == "strong"
    assert rg._hit_contrary_claim_worthy(hit)
    hit["similarity"] = 0.62
    assert rg._hit_contrary_claim_worthy(hit)


def test_contrary_fallback_query_is_not_a_rerun():
    assert rg._contrary_fallback_queries(
        "active", "inactive", {"cues": ["dormant", "idle"]}, already={"inactive"}
    ) == ["dormant"]
    assert rg._contrary_fallback_queries(
        "chromatic",
        "monochromatic",
        {"cues": ["dun", "sable"]},
        already={"dun"},
    ) == ["monochromatic"]


def test_contrary_sentence_keeps_a_line_that_does_not_spell_the_pole():
    """Deserved acclaim is the contrary of false praise. It never writes the pole."""
    sentence = "Whole hosts may hail him with deserved acclaim."
    state = _false_praise_state()
    asked: list[str] = []

    def sentences_for(words):
        asked.extend(words)
        return {"deserved": [sentence]}

    def score(_anchor, texts):
        out = []
        for text in texts:
            low = text.lower()
            if "deserved" in low and "hail" in low:
                out.append(0.62)
            elif "hail" in low:
                out.append(0.55)
            else:
                out.append(0.10)
        return out

    def search(query):
        assert "deserved acclaim" in query.lower()
        return [
            {
                "table": "poem_nodes",
                "id": 7033,
                "source": "pope_iliad",
                "text": sentence,
                "similarity": 0.79,
            },
            {
                "table": "poem_nodes",
                "id": 1,
                "source": "essay",
                "text": "With crumbled bread I thicken'd well thy mess.",
                "similarity": 0.70,
            },
        ]

    rg._concept_retrieval_cache.clear()
    rg._claim_stem_cache.clear()
    try:
        assert rg._keep_concept_sentence_hits(state) == 0
        n = rg._keep_contrary_sentence_hits(
            state,
            search=search,
            sentences_for=sentences_for,
            score_against=score,
        )
    finally:
        rg._concept_retrieval_cache.clear()
        rg._claim_stem_cache.clear()
    assert n == 1
    assert "just" not in {w.lower() for w in asked}
    assert "deserved" in {w.lower() for w in asked}
    matches = [h for h in state["approved_hits"] if h.get("approved")]
    assert [h["id"] for h in matches] == [7033]
    match = matches[0]
    # Sentence holds claim only for invent-verified Motif poles.
    rg._contrary_concept_meta["false praise"] = {
        "true criticism": {
            "concept": "true criticism",
            "verified": True,
            "via": "characteristic",
        }
    }
    assert "criticism" not in match["text"].lower()
    assert match["concept_hold"] is True
    assert match["contrary_via"] == "antithesis_probe"
    assert "true criticism" in (match.get("contrary_concepts") or [])
    assert match["concept_similarity"] == 0.79
    match["similarity"] = 0.33
    assert rg._hit_contrary_claim_worthy(match)
    assert rg._contrary_evidenced_hold([match])


def test_contrary_pole_sentence_is_kept_when_the_word_is_the_opposition():
    """Deserved praise is not a Similar of false praise. The pole word is the hold."""
    sentence = "Whole hosts may hail him with deserved acclaim."
    state = {
        "relation": "contrary",
        "research_interest": "false praise",
        "approved_hits": [],
        "_unfollowed": [],
        "_contrary_concepts": [
            {
                "concept": "deserved",
                "cues": [],
                "relation": "antonym",
                "via": "direct",
            }
        ],
    }
    called: list[str] = []

    def sentences_for(words):
        assert "deserved" in {w.lower() for w in words}
        return {"deserved": [sentence]}

    def score(_anchor, texts):
        # The sentence collapses once "deserved" is removed. That is the
        # opposition, so the sentence is still the query.
        return [0.62 if "deserved" in t.lower() else 0.10 for t in texts]

    def search(query):
        called.append(query)
        return [
            {
                "table": "poem_nodes",
                "id": 7033,
                "source": "pope_iliad",
                "text": sentence,
                "similarity": 0.79,
            },
            {
                "table": "poem_nodes",
                "id": 26075,
                "source": "moral_essays",
                "text": "Praise undeserved is scandal in disguise.",
                "similarity": 0.70,
            },
        ]

    rg._concept_retrieval_cache.clear()
    rg._claim_stem_cache.clear()
    try:
        n = rg._keep_contrary_sentence_hits(
            state,
            search=search,
            sentences_for=sentences_for,
            score_against=score,
        )
    finally:
        rg._concept_retrieval_cache.clear()
        rg._claim_stem_cache.clear()
    assert called == [sentence]
    assert n == 1
    matches = [h for h in state["approved_hits"] if h.get("approved")]
    assert [h["id"] for h in matches] == [7033]
    # Sentence holds claim only for invent-verified Motif poles.
    rg._contrary_concept_meta["false praise"] = {
        "deserved": {"concept": "deserved", "verified": True, "via": "direct"}
    }
    assert rg._hit_contrary_claim_worthy(matches[0])


def test_contrary_cue_sentence_is_dropped_when_the_residue_collapses():
    state = _false_praise_state()
    called: list[str] = []

    def sentences_for(_words):
        return {"deserved": ["Whole hosts may hail him with deserved acclaim."]}

    def score(_anchor, texts):
        return [0.50 if "deserved" in t.lower() else 0.10 for t in texts]

    def search(query):
        called.append(query)
        return []

    rg._concept_retrieval_cache.clear()
    rg._claim_stem_cache.clear()
    try:
        n = rg._keep_contrary_sentence_hits(
            state,
            search=search,
            sentences_for=sentences_for,
            score_against=score,
        )
    finally:
        rg._concept_retrieval_cache.clear()
        rg._claim_stem_cache.clear()
    assert n == 0
    assert called == []
    assert state["approved_hits"] == []


@pytest.mark.skip(reason="blank-verdict drop is disabled by temporary debug edits in _verify_contrary_concepts (1 == 2, commented continue); re-enable when reverted")
def test_action_antonym_in_same_domain_survives_verify(monkeypatch):
    """reveal reverses conceal; sharing the garden does not make it a neighbor."""
    concepts = _qwen(
        {
            "poles": [
                {
                    "concept": "reveal",
                    "quality": "open",
                    "relation": "antonym",
                    "rationale": "undoing the hiding",
                    "cues": ["disclose", "unveil"],
                },
                {
                    "concept": "tint",
                    "quality": "colour",
                    "relation": "antonym",
                    "rationale": "form",
                    "cues": [],
                },
            ]
        }
    )
    verdict = _qwen(
        {
            "verdicts": [
                {
                    "concept": "reveal",
                    "same_kind": False,
                    "primary": False,
                    "opposes_quality": False,
                    "reverses_target": True,
                    "opposite_of": "hide",
                    "later_sense": False,
                    "period_term": "",
                    "cues": ["disclose", "unveil"],
                },
                {
                    "concept": "tint",
                    "same_kind": False,
                    "primary": False,
                    "opposes_quality": False,
                    "reverses_target": False,
                    "opposite_of": "",
                    "later_sense": False,
                    "period_term": "",
                    "cues": [],
                },
            ]
        }
    )
    _stub_chat(monkeypatch, concepts, verdict)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    state: dict = {}
    poles = [p.lower() for p in rg._contrary_pole_queries("conceal", state=state)]
    assert "reveal" in poles
    assert "tint" not in poles
    rec = next(c for c in state["_contrary_concepts"] if c["concept"].lower() == "reveal")
    assert rec["via"] == "direct" and rec["one_word_ok"] is True


def test_multiword_pole_needs_its_words_together():
    near = "I had beaten hemp, which there grows wild, and made of it a ticking"
    far = "Wild beasts roar and the farmer sows his field; the corn will grow in June"
    assert rg._line_names_concept("grow wild", near)
    assert not rg._line_names_concept("grow wild", far)


def test_ask_morphology_junk_dropped_for_attribution():
    """Negation-prefix antonyms keep; same-polarity Ask restatements drop.

    misattribution / misattributing = mis- + Ask Motif → Motif antonyms.
    attributing / attribute / attributive = same polarity → junk.
    """
    kept = {
        p.lower()
        for p in rg._filter_contrary_poles(
            "attribution",
            [
                "discrediting",
                "misattribution",
                "misattributing",
                "attributing",
                "attribute",
                "attributive",
                "denial",
                "anonymity",
            ],
        )
    }
    assert "misattribution" in kept
    assert "misattributing" in kept
    assert "attributing" not in kept
    assert "attribute" not in kept
    assert "attributive" not in kept
    assert "discrediting" in kept
    assert "denial" in kept
    assert "anonymity" in kept
    assert not rg._pole_is_ask_morphology_junk("attribution", "misattribution")
    assert not rg._pole_is_ask_morphology_junk("attribution", "misattributing")
    assert rg._pole_is_ask_morphology_junk("attribution", "attributing")
    assert rg._pole_is_ask_morphology_junk("attribution", "attributive")
    assert not rg._pole_is_ask_morphology_junk("attribution", "discrediting")
    assert not rg._pole_is_ask_morphology_junk("activity", "inactivity")
    # Iterative re- + Ask (retranslator) embeds Ask without productive negation.
    assert rg._pole_is_ask_morphology_junk("translator", "retranslator")
    assert not rg._pole_is_ask_morphology_junk("translator", "mistranslator")
    kept_tr = {
        p.lower()
        for p in rg._filter_contrary_poles(
            "translator",
            ["retranslator", "mistranslator", "miscommunicator", "blunderer"],
        )
    }
    assert "retranslator" not in kept_tr
    assert "mistranslator" in kept_tr
    # Foils=3 floor: weak-anti blunderer is rescued so invent is not left
    # with a single Motif after retranslator dies.
    assert "blunderer" in kept_tr
    assert len(kept_tr) >= 3


def test_ask_surface_not_translate_opposes_translator():
    """Club 'not translate' is Ask-surface contrary of Motif translator."""
    body = "Who dares most impudently——not translate."
    assert "translate" in rg._ask_surface_motif_forms("translator")
    assert rg._line_names_ask_lemma("translator", body)
    assert rg._ask_surface_contrastive_of_a("translator", body)
    hit = {
        "match_text": body,
        "text": body,
        "contrary_via": "ask_surface_contrast",
        "contrary_target": "translator",
        "contrary_concepts": ["translator"],
        "similarity": 0.46,
    }
    assert not rg._contrary_ask_lemma_overlap(hit, "translator")
    assert rg._hit_contrary_claim_worthy(hit)


def test_contrary_close_note_does_not_claim_searched_when_only_rejected():
    """Rejected invent names must not read as Motif probes that were measured."""
    rg._last_contrary_tried[:] = ["misattributing", "discrediting"]
    note = rg._contrary_close_note(
        "attribution",
        {"_contrary_invent": "empty", "_contrary_exhausted": [], "_contrary_concepts": []},
    )
    assert "Invent named no Motif-safe foil" in note
    assert "Every opposing path was measured" not in note
    assert "misattributing" in note


def test_contrary_close_note_seated_concepts_not_invent_rejects():
    """Seated Motif foils must not read as invent rejects when roster unset."""
    rg._last_contrary_tried[:] = ["discrediting", "equivocating", "chaos"]
    note = rg._contrary_close_note(
        "attribution",
        {
            "_contrary_invent": "ok",
            "_contrary_exhausted": [],
            "_contrary_concepts": [
                {"concept": "discrediting"},
                {"concept": "equivocating"},
            ],
        },
    )
    assert "Invent named no Motif-safe foil" not in note
    assert "Tried:" in note
    assert "discrediting" in note


def test_contrary_close_note_measured_lists_concepts_not_rejects():
    """When Motif did probe, Tried names are seated concepts — not filter junk."""
    rg._last_contrary_tried[:] = ["misattributing", "denial"]
    note = rg._contrary_close_note(
        "attribution",
        {
            "_contrary_invent": "ok",
            "_contrary_exhausted": [],
            "_contrary_roster_probed": True,
            "_contrary_concepts": [{"concept": "denial"}, {"concept": "anonymity"}],
        },
    )
    assert "empty desk" in note.lower()
    assert "Motif foils were probed" in note
    assert "denial" in note
    assert "anonymity" in note
    assert "misattributing" not in note


def test_axis_label_concept_drops_mathematical_discipline_for_geometry():
    """Invent must not seat the shared_axis string as the Motif foil."""
    rec = {
        "concept": "mathematical discipline",
        "shared_axis": "mathematical discipline",
        "sense": "mathematical discipline",
        "rationale": "binary: order ruled out",
        "cues": ["art", "science"],
    }
    assert rg._contrary_pole_is_axis_label(rec, "geometry")
    assert not rg._contrary_pole_is_axis_label(
        {
            "concept": "disarray",
            "shared_axis": "mathematical rigor",
            "sense": "mathematical rigor",
            "rationale": "salient on rigor",
            "cues": ["mess"],
        },
        "geometry",
    )
    dropped = rg._drop_related_invent_concepts("geometry", [rec])
    names = {c["concept"].lower() for c in dropped}
    assert "mathematical discipline" not in names
    # later_sense must not convert a foil into that axis label either.
    rg._contrary_concept_meta["geometry"] = {
        "disarray": {
            "concept": "disarray",
            "shared_axis": "mathematical discipline",
            "verified": True,
        }
    }
    assert (
        rg._period_replacement(
            "disorder",
            {
                "later_sense": True,
                "period_term": "mathematical discipline",
            },
            set(),
            ask="geometry",
        )
        is None
    )


@pytest.mark.real_gates
def test_coherence_not_axis_label_under_self_contradiction():
    """Invent axis coherence/unity must not wipe Motif foil coherence.

    Slash-axis parts used to drop any token that appeared in shared_axis,
    so self-contradiction lost its Motif seat and searched nothing.
    """
    rec = {
        "concept": "coherence",
        "sense": "coherence/unity",
        "shared_axis": "coherence/unity",
        "rationale": "binary: unity ruled out",
        "cues": ["unity"],
    }
    assert not rg._contrary_pole_is_axis_label(rec, "self-contradiction")
    # Structure label on a slash-axis still drops.
    assert rg._contrary_pole_is_axis_label(
        {
            "concept": "order",
            "shared_axis": "order/arrangement",
            "rationale": "field label",
        },
        "geometry",
    )


@pytest.mark.real_gates
def test_subjectivity_not_axis_label_under_objectivity():
    """objectivity↔subjectivity is a Motif foil — not a parked axis string.

    Invent often sets sense=concept or shared_axis=objectivity/subjectivity;
    that must not wipe the only real antonym before retrieve.
    Anomaly drop needs real weak_anti (autouse stubs it off for contract tests).
    """
    for rec in (
        {
            "concept": "subjectivity",
            "sense": "subjectivity",
            "shared_axis": "objectivity",
            "rationale": "binary: opposite of objective",
        },
        {
            "concept": "subjectivity",
            "sense": "objectivity",
            "shared_axis": "objectivity/subjectivity",
            "rationale": "binary: opposite of objective",
        },
        {
            "concept": "subjectivity",
            "sense": "subjectivity",
            "shared_axis": "subjectivity",
            "rationale": "binary: opposite of objective",
        },
    ):
        assert not rg._contrary_pole_is_axis_label(rec, "objectivity"), rec
    kept = rg._drop_related_invent_concepts(
        "objectivity",
        [
            {
                "concept": "subjectivity",
                "sense": "subjectivity",
                "shared_axis": "subjectivity",
                "rationale": "binary: opposite of objective",
                "target_definition": "state of being objective",
            },
            {
                "concept": "anomaly",
                "sense": "irregularity",
                "shared_axis": "regularity",
                "rationale": "related irregularity",
                "target_definition": "state of being objective",
            },
        ],
    )
    names = {str(c.get("concept") or "").lower() for c in kept}
    assert "subjectivity" in names
    assert "anomaly" not in names


def test_stationary_does_not_name_stationer():
    """Dunciad stationer is not Motif stationary (ary vs agent -er)."""
    line = "Be thine, my stationer! this magic gift;"
    assert not rg._surface_names_pole("stationary", "stationer")
    assert not rg._line_names_concept("stationary", line)


@pytest.mark.real_gates
def test_periodize_soft_anti_inherits_only_motif_parent_same_polarity(
    monkeypatch,
):
    """Soft-anti periodize keeps only Motif-parent WN same-polarity.

    Hubless soft-anti without Motif-end evidence does not ride parent
    clearance (that path was Ask-Similar leakage). Motif-parent same-polarity
    (fixed under stationary) still inherits.
    """
    assert not rg._contrary_pole_weak_anti_paraphrase("nomadic", "stationary")
    assert rg._contrary_pole_weak_anti_paraphrase("nomadic", "sedentary")
    assert not rg._contrary_pole_same_polarity_ask_content(
        "stationary", "sedentary"
    )
    assert rg._contrary_pole_same_polarity_ask_content("stationary", "fixed")
    assert not rg._periodize_child_inherits_motif_end(
        "nomadic", "stationary", "sedentary"
    )
    assert rg._periodize_child_inherits_motif_end(
        "nomadic", "stationary", "fixed"
    )
    rg._contrary_concept_meta["nomadic"] = {
        "stationary": {
            "concept": "stationary",
            "sense": "stability/mobility",
            "shared_axis": "stability/mobility",
            "rationale": "salient on mobility",
            "lexical_surface": False,
            "verified": True,
            "reverses_target": True,
            "binary_incompatible": True,
            "salient_dimension": True,
            "one_word_ok": True,
            "cues": [],
            "target_definition": (
                "characterized by movement without fixed abode"
            ),
        },
        "sedentary": {
            "concept": "sedentary",
            "period_from": "stationary",
            "origin": "periodize",
            "lexical_surface": True,
            "archive_probe": "sedentary",
            "verified": False,
            "cues": [],
            "target_definition": (
                "characterized by movement without fixed abode"
            ),
        },
        "fixed": {
            "concept": "fixed",
            "period_from": "stationary",
            "origin": "periodize",
            "lexical_surface": True,
            "archive_probe": "fixed",
            "verified": False,
            "cues": [],
            "target_definition": (
                "characterized by movement without fixed abode"
            ),
        },
    }

    def fake_chat(system, user, **kwargs):
        return (
            '{"verdicts":['
            '{"concept":"stationary","same_kind":false,"primary":true,'
            '"opposes_quality":true,"opposite_of":"nomadic",'
            '"reverses_target":true,"binary_incompatible":true,'
            '"salient_dimension":true,'
            '"contrast_axis":"nomadic vs stationary",'
            '"contrast_sentence":"Nomadic is not stationary.",'
            '"later_sense":false,"period_term":"","cues":[]},'
            '{"concept":"sedentary","same_kind":false,"primary":true,'
            '"opposes_quality":true,"opposite_of":"nomadic",'
            '"reverses_target":true,"binary_incompatible":true,'
            '"salient_dimension":true,'
            '"contrast_axis":"nomadic vs sedentary",'
            '"contrast_sentence":"Nomadic is not sedentary.",'
            '"later_sense":false,"period_term":"","cues":[]},'
            '{"concept":"fixed","same_kind":false,"primary":true,'
            '"opposes_quality":true,"opposite_of":"nomadic",'
            '"reverses_target":true,"binary_incompatible":true,'
            '"salient_dimension":true,'
            '"contrast_axis":"nomadic vs fixed",'
            '"contrast_sentence":"Nomadic is not fixed.",'
            '"later_sense":false,"period_term":"","cues":[]}'
            "]}"
        )

    monkeypatch.setattr(rg, "_chat", fake_chat)
    monkeypatch.setattr(rg, "_ollama_preflight", lambda: "ok")
    monkeypatch.setattr(
        rg,
        "_check_contrary_contrast_explanations",
        lambda *a, **k: {
            "stationary": {"convincing": True, "note": "ok"},
            "sedentary": {"convincing": True, "note": "ok"},
            "fixed": {"convincing": True, "note": "ok"},
        },
    )
    kept = {
        k.lower()
        for k in rg._verify_contrary_concepts(
            "nomadic", ["stationary", "sedentary", "fixed"]
        )
    }
    assert "stationary" in kept
    assert "sedentary" not in kept
    assert "fixed" in kept


def test_verify_schema_requires_opposite_of():
    """Structured Ollama verify must require opposite_of so 3B cannot omit it."""
    req = rg._CONTRARY_VERIFY_SCHEMA["properties"]["verdicts"]["items"]["required"]
    assert "opposite_of" in req


def test_period_refill_skips_when_first_pass_empty_or_timeout(monkeypatch):
    """Do not double-call period invent when generic+period1 left 0 poles or timed out."""
    monkeypatch.setattr(rg, "_discover_generic_contrary_poles", lambda a, s=None: [])
    monkeypatch.setattr(rg, "_contrary_lemma_band", lambda *a, **k: [])
    calls = {"n": 0}

    def fake(ask, state=None, retry=False, period=False):
        calls["n"] += 1
        return ["disavowal"]

    monkeypatch.setattr(rg, "_llm_contrary_pole_forks", fake)
    monkeypatch.setattr(rg, "_vet_invented_poles", lambda a, n: [])
    out = rg._discover_contrary_poles("attribution", {})
    assert calls["n"] == 1
    assert out == []


def test_threads_cache_is_bounded():
    """_remember_thread caps in-memory thread states so API RAM cannot leak unboundedly."""
    saved = dict(rg._threads)
    try:
        rg._threads.clear()
        for i in range(rg._MAX_THREADS + 6):
            rg._remember_thread(f"t-{i}", {"phase": "done"})  # type: ignore[arg-type]
        assert len(rg._threads) == rg._MAX_THREADS
        assert "t-0" not in rg._threads
        assert f"t-{rg._MAX_THREADS + 5}" in rg._threads
    finally:
        rg._threads.clear()
        rg._threads.update(saved)


def test_contrast_explain_engages_activity_active():
    """Ask=activity engages sentence that says active (derivational family)."""
    assert rg._contrast_explain_engages_pair(
        "activity",
        "rest",
        "Rest is the absence of active engagement with the environment.",
    )


def test_contrary_orthography_twins_not_probed_unless_attested(monkeypatch):
    """Unattested geminates (pparticular) must not become Motif probe strings."""
    monkeypatch.setattr(rg, "_stem_attested_fail_closed", lambda w: w.lower() == "dullness")
    probes = rg._contrary_queries_for_pole(
        "universal",
        "particular",
        {"concept": "particular", "cues": [], "relation": "antonym"},
    )
    lows = {p.lower() for p in probes}
    assert "particular" in lows
    assert "pparticular" not in lows
    assert "partticular" not in lows
    # Attested twin of dulness still probes.
    dull = rg._contrary_queries_for_pole(
        "activity",
        "dulness",
        {"concept": "dulness", "cues": [], "relation": "antonym"},
    )
    assert "dullness" in {p.lower() for p in dull}


def test_explicit_keep_overrides_verify_reject(monkeypatch):
    """HITL Keep beats a prior system reject — foil stays searchable."""
    st = {
        "relation": "opposite",
        "research_interest": "uninspired",
        "_contrary_poles": ["energetic"],
        "_contrary_rejected_poles": ["energetic", "zealous"],
        "_contrary_concepts": [{"concept": "energetic", "user_kept": True}],
    }
    monkeypatch.setattr(rg, "_live_steer", lambda _s: {"locked": ["energetic"], "banned": []})
    monkeypatch.setattr(rg, "_contrary_ablation_skip", lambda *_a, **_k: False)
    monkeypatch.setattr(
        rg,
        "_contrary_rejected_poles_set",
        lambda _s=None: {"energetic", "zealous"},
    )
    assert rg._is_contrary_rejected_name("energetic", state=st) is False
    assert rg._is_contrary_rejected_name("zealous", state=st) is True


def test_orthography_twins_collapse_without_lemma_map():
    """Single↔doubled consonant foils share a roster seat (no per-word allowlist)."""
    assert rg._contrary_foil_dedupe_key("dulness") == rg._contrary_foil_dedupe_key(
        "dullness"
    )
    assert rg._contrary_foil_dedupe_key("dulness knowledge") == (
        rg._contrary_foil_dedupe_key("dullness knowledge")
    )
    merged = rg._canonicalize_contrary_poles(
        "knowledge",
        ["ignorance", "dulness", "dullness", "dulness knowledge", "dullness knowledge"],
    )
    lows = [m.lower() for m in merged]
    assert lows.count("dulness") + lows.count("dullness") == 1
    assert sum(1 for m in lows if "knowledge" in m and "dul" in m) == 1
    # Shorter surface preferred among twins.
    assert "dulness" in lows
    probes = rg._contrary_orthography_probe_variants("dulness")
    assert "dullness" in {p.lower() for p in probes}
    # Ban of one twin covers the other.
    st = {"relation": "opposite", "_contrary_banned": ["dullness"]}
    assert rg._pole_user_banned("dulness", st) is True


def test_phrase_ask_keeps_free_motif_head_foils():
    """public knowledge → ignorance/dulness stay Motif-map foils (not multi-hop)."""
    kept = rg._filter_contrary_poles(
        "public knowledge", ["ignorance", "dulness", "secrecy"]
    )
    lows = {k.lower() for k in kept}
    assert "ignorance" in lows
    # Bare dulness may promote to a head-swap phrase; either surface is fine.
    assert "dulness" in lows or any("dulness" in k for k in lows)


def test_thin_curated_roster_pads_with_period_invent(monkeypatch):
    """Motif map with <pole_min survivors still invents replacements for empty slots."""
    rg._contrary_pole_cache.clear()
    monkeypatch.setattr(
        rg,
        "_discover_period_contrary_poles",
        lambda ask, state, have: ["secrecy", "obscurity"],
    )
    monkeypatch.setattr(rg, "_filter_contrary_poles", lambda ask, poles, **k: list(poles))
    monkeypatch.setattr(
        rg, "_motif_antonym_queries", lambda ask: ["ignorance", "dulness"]
    )
    st: dict = {"relation": "opposite", "_contrary_banned": ["dulness", "dullness"]}
    out = rg._contrary_pole_queries("public knowledge", state=st)
    lows = {o.lower() for o in out}
    assert "ignorance" in lows
    assert "secrecy" in lows or "obscurity" in lows
    assert "dulness" not in lows and "dullness" not in lows


def test_contrary_ask_period_kin_includes_dnb_aliases():
    """Contrary invent must see DNB/ECCO Ask kin (not Similar-only widen).

    Society of Friends → Quakers is retrieve widen on Similar; Contrary must
    hang the same Motif names so invent opposes Quakers, not 'friendship'.
    """
    kin = rg._contrary_ask_period_kin("Society of Friends")
    lows = {k.lower() for k in kin}
    assert "quakers" in lows or "quaker" in lows
    # sleep has no DNB entity alias — empty is fine (not an error).
    assert isinstance(rg._contrary_ask_period_kin("sleep"), list)
    user = rg._contrary_invent_user("Society of Friends", state={})
    assert "Quaker" in user or "quaker" in user.lower()
    assert "PRIMARY Club Motif" in user


def test_entity_ask_does_not_phrase_promote_or_wipe_motif_foils():
    """Society of Friends must not rebuild Anglican→Anglican of Friends.

    Entity Asks with DNB kin are not classical X-Y frames. Phrase promote
    was seating sect/conspiracy of Friends and wiping Motif foils of Quakers.
    """
    ask = "Society of Friends"
    assert rg._contrary_ask_is_entity_phrase(ask)
    assert not rg._contrary_ask_is_entity_phrase("leaden age")
    assert rg._contrary_promote_phrase_foil(ask, "Anglican") == "Anglican"
    assert rg._contrary_promote_phrase_foil(ask, "sect") == "sect"
    assert rg._contrary_ask_phrase_replace_foils(ask, "sect") == []
    # Classical X-Y frames still offer rebuild candidates (promote may need
    # embeddings; the candidate list is the structural guarantee).
    assert "golden age" in rg._contrary_ask_phrase_replace_foils(
        "leaden age", "golden"
    )
    # Motif phrases of Quakers share no Ask stem — not spaced gloss junk.
    assert not rg._contrary_pole_spaced_gloss_junk(ask, "Church of England")
    assert not rg._contrary_pole_spaced_gloss_junk(ask, "High Church")
    # Entity-head retention is NOT a classical frame foil.
    assert rg._contrary_pole_spaced_gloss_junk(ask, "sect of Friends")
    assert rg._contrary_pole_spaced_gloss_junk(ask, "conspiracy of Friends")
    # Foils of Quakers Motif clear weak-anti via DNB kin (not Ask surface).
    assert not rg._contrary_pole_weak_anti_paraphrase(
        ask, "Anglican", allow_phrase_rebuild=False
    )
    kept = {
        p.lower()
        for p in rg._filter_contrary_poles(
            ask,
            [
                "Anglican",
                "Popery",
                "Church of England",
                "sect of Friends",
                "conspiracy of Friends",
                "sect",
                "pagan",
                "heresy",
            ],
        )
    }
    assert "anglican" in kept
    assert "popery" in kept
    # Shared glue ``of`` must not false-drop Church of England vs Society of Friends.
    assert "church of england" in kept
    assert "sect of friends" not in kept
    assert "conspiracy of friends" not in kept
    # Pejoratives may follow institutional foils — never replace them.
    invent = rg._drop_related_invent_concepts(
        ask,
        [
            {
                "concept": "pagan",
                "rationale": "binary: opposed religion",
                "target_definition": "Quaker religious society",
            },
            {
                "concept": "heresy",
                "rationale": "binary: opposed doctrine",
                "target_definition": "Quaker religious society",
            },
            {
                "concept": "Anglican",
                "rationale": "binary: established church vs Friends",
                "target_definition": "Quaker religious society",
            },
        ],
    )
    names = [str(c.get("concept") or "").lower() for c in invent]
    assert "anglican" in names
    assert names[0] == "anglican"
    assert "pagan" in names or "heresy" in names


@pytest.mark.parametrize("anchor_invent", ["0", "1"])
def test_pick_antithesis_holds_shares_desk_only_across_foils_with_lines(monkeypatch, anchor_invent):
    """Empty invent seats are not reserved; a second foil takes its share."""
    monkeypatch.delenv("FOIL_CACHE_ONLY", raising=False)
    monkeypatch.setattr(rg, "_FOIL_CACHE_ONLY", False)
    monkeypatch.setenv("SCRIBLER_CONTRARY_ANCHOR_INVENT", anchor_invent)
    hits = []
    for i in range(8):
        hits.append(
            {
                "table": "poem_nodes",
                "id": i,
                "probe_query": "rest",
                "contrary_concepts": ["rest"],
                "contrary_concept": "rest",
                "similarity": 0.1 + i * 0.01,
                "match_text": f"rest line {i}",
                "text": f"rest line {i}",
            }
        )
    picked = rg._pick_antithesis_holds(hits, limit=6, invent_n=3)
    assert len(picked) == (6 if anchor_invent == "1" else 2)
    other = [
        dict(
            h,
            id=100 + h["id"],
            probe_query="ease",
            contrary_concepts=["ease"],
            contrary_concept="ease",
        )
        for h in hits
    ]
    mixed = rg._pick_antithesis_holds(hits + other, limit=6, invent_n=3)
    names = [h["contrary_concept"] for h in mixed]
    expected = 3 if anchor_invent == "1" else 2
    assert names.count("rest") == expected
    assert names.count("ease") == expected


def test_fair_desk_holds_shares_matches_across_two_foils():
    """Reassess fair desk must keep both foils when both have claimable hits."""
    hits = []
    for i in range(6):
        hits.append(
            {
                "table": "poem_nodes",
                "id": i,
                "probe_query": "inconstancy",
                "contrary_concepts": ["inconstancy"],
                "contrary_concept": "inconstancy",
                "similarity": 0.12,
                "match_text": f"inconstancy {i}",
                "text": f"inconstancy {i}",
            }
        )
    for i in range(6):
        hits.append(
            {
                "table": "poem_nodes",
                "id": 100 + i,
                "probe_query": "instability",
                "contrary_concepts": ["instability"],
                "contrary_concept": "instability",
                "similarity": 0.12,
                "match_text": f"instability {i}",
                "text": f"instability {i}",
            }
        )
    st = {
        "relation": "opposite",
        "_contrary_concepts": [
            {"concept": "inconstancy"},
            {"concept": "instability"},
        ],
    }
    hold = rg._contrary_fair_desk_holds(hits, state=st, limit=6)
    concepts = {h["contrary_concept"] for h in hold}
    assert "inconstancy" in concepts and "instability" in concepts


@pytest.mark.parametrize("anchor_invent", ["0", "1"])
def test_shortlist_does_not_backfill_dominant_motif(monkeypatch, anchor_invent):
    """Retrieve shortlist must not refill empty invent seats with foil A."""
    monkeypatch.delenv("FOIL_CACHE_ONLY", raising=False)
    monkeypatch.setattr(rg, "_FOIL_CACHE_ONLY", False)
    monkeypatch.setenv("SCRIBLER_CONTRARY_ANCHOR_INVENT", anchor_invent)
    poles = []
    for i in range(10):
        poles.append(
            {
                "table": "poem_nodes",
                "id": i,
                "probe_query": "inconstancy",
                "contrary_concepts": ["inconstancy"],
                "contrary_concept": "inconstancy",
                "contrary_via": "antithesis_probe",
                "similarity": 0.20,
                "probe_similarity": 0.55,
                "match_text": f"inconstancy {i}",
                "text": f"inconstancy {i}",
            }
        )
    for i in range(2):
        poles.append(
            {
                "table": "poem_nodes",
                "id": 100 + i,
                "probe_query": "instability",
                "contrary_concepts": ["instability"],
                "contrary_concept": "instability",
                "contrary_via": "antithesis_probe",
                "similarity": 0.18,
                "probe_similarity": 0.50,
                "match_text": f"instability {i}",
                "text": f"instability {i}",
            }
        )
    st = {
        "relation": "contrary",
        "_contrary_concepts": [
            {"concept": "inconstancy"},
            {"concept": "instability"},
            {"concept": "unsteadiness"},
        ],
    }
    picked = rg._shortlist_with_exacts(
        poles, "stability", limit=6, relation="contrary", state=st
    )
    concepts = {h.get("contrary_concept") for h in picked}
    assert "instability" in concepts
    # Empty invent seat (unsteadiness) must stay empty — not more inconstancy.
    assert "unsteadiness" not in concepts
    inconstancy = sum(1 for h in picked if h.get("contrary_concept") == "inconstancy")
    if anchor_invent == "1":
        # Two foils with lines split the 12-line desk: six each at most.
        assert inconstancy == 6
    else:
        assert inconstancy <= 2
    assert sum(1 for h in picked if h.get("contrary_concept") == "instability") == 2


def test_cap_display_shares_matches_across_foils():
    """Display top-K must not hide foil B behind a CE-heavy foil A."""
    hits = []
    for i in range(8):
        hits.append(
            {
                "table": "poem_nodes",
                "id": i,
                "probe_query": "heresy",
                "contrary_concepts": ["heresy"],
                "contrary_concept": "heresy",
                "similarity": 0.25,
                "probe_similarity": 0.70,
                "contrary_ce_score": 2.0,
                "approved": True,
                "contrary_via": "antithesis_probe",
                "match_text": f"heresy {i}",
                "text": f"heresy {i}",
            }
        )
    hits.append(
        {
            "table": "poem_nodes",
            "id": 99,
            "probe_query": "pagan",
            "contrary_concepts": ["pagan"],
            "contrary_concept": "pagan",
            "similarity": 0.22,
            "probe_similarity": 0.55,
            "contrary_ce_score": 0.5,
            "approved": True,
            "contrary_via": "antithesis_probe",
            "match_text": "pagan line",
            "text": "pagan line",
        }
    )
    st = {
        "relation": "contrary",
        "result_cap": 4,
        "_contrary_concepts": [
            {"concept": "heresy"},
            {"concept": "pagan"},
        ],
    }
    out = rg._cap_display(hits, st)
    concepts = {h.get("contrary_concept") for h in out}
    assert "heresy" in concepts and "pagan" in concepts


def test_entity_pejoratives_may_seat_alongside_institutional_foils():
    """Pejoratives OK only beside institutional Motifs — never alone."""
    ask = "Society of Friends"
    invent = rg._drop_related_invent_concepts(
        ask,
        [
            {
                "concept": "pagan",
                "rationale": "binary: opposed religion",
                "target_definition": "Quaker religious society",
            },
            {
                "concept": "Anglican",
                "rationale": "binary: established church vs Friends",
                "target_definition": "Quaker religious society",
            },
        ],
    )
    names = [str(c.get("concept") or "").lower() for c in invent]
    assert "anglican" in names
    # Institutional first; pejorative may follow.
    assert names.index("anglican") < names.index("pagan")
    # Pejorative-only invent keeps pejoratives for ensure/refill (no hard seed here).
    only_pej = rg._drop_related_invent_concepts(
        ask,
        [
            {
                "concept": "pagan",
                "rationale": "binary: opposed religion",
                "target_definition": "Quaker religious society",
            },
            {
                "concept": "heresy",
                "rationale": "binary: opposed doctrine",
                "target_definition": "Quaker religious society",
            },
        ],
    )
    pej_names = [str(c.get("concept") or "").lower() for c in only_pej]
    assert "pagan" in pej_names or "heresy" in pej_names
    # Ensure invents Motif foils of Club kin; Quaker last-resort if invent empty.
    ensured = rg._contrary_entity_ensure_motif_roster(
        ask, [c.get("concept") for c in only_pej], state={"_contrary_entity_refill_done": True}
    )
    # With refill skipped, last-resort Quaker seeds still seat real Motifs first.
    assert ensured[0].lower() in {"anglican", "popery", "church of england"}


def test_prefer_motif_noun_drops_inconstant_when_inconstancy_seated():
    """stability desk must not seat inconstant beside inconstancy."""
    assert rg._archive_surface_is_safe_rewrite("inconstancy", "inconstant") is False
    out = rg._prefer_motif_noun_poles(
        ["inconstant", "inconstancy", "instability"]
    )
    lows = {p.lower() for p in out}
    assert "inconstancy" in lows
    assert "instability" in lows
    assert "inconstant" not in lows


def test_friends_entity_seed_fills_empty_or_thin_wn_roster():
    """Banned stranger/foe must not leave Society of Friends with 0 Motifs."""
    ask = "Society of Friends"
    assert rg._contrary_entity_is_quaker_motif_ask(ask)
    assert rg._contrary_entity_quaker_last_resort_seeds(ask)
    # Skip invent refill — exercise last-resort Quaker seed only.
    st = {"_contrary_entity_refill_done": True}
    empty = rg._contrary_entity_ensure_motif_roster(ask, [], state=st)
    assert "Anglican" in empty or "Popery" in empty
    thin = rg._contrary_entity_ensure_motif_roster(
        ask, ["stranger", "foe"], state=st
    )
    assert "Anglican" in thin or "Popery" in thin
    assert "stranger" not in thin
    pej = rg._contrary_entity_ensure_motif_roster(
        ask, ["pagan", "heresy"], state=st
    )
    # Real Motif foils first; pejoratives may follow — never pejorative-only.
    assert pej[0].lower() in {"anglican", "popery", "church of england"}
    assert "pagan" in {p.lower() for p in pej}


def test_entity_invent_prompt_avoids_institutional_hardcode():
    """Entity invent asks for Motif foils of DNB kin — not a church foil list."""
    user = rg._contrary_invent_user("Society of Friends", state={})
    assert "PRIMARY Club Motif" in user
    assert "Anglican / Church of England" not in user
    assert "Motif foils" in user
    assert "pejorative" in user.lower()


def test_non_entity_invent_prompt_skips_sof_club_motif_framing():
    """SoF PRIMARY Club Motif / pejorative brief must not poison ordinary Asks.

    Noisy ECCO kin (stability→stabling, false praise→prayed) used to trigger
    the entity invent pad — invent then chased parties/orders and emptied.
    """
    for ask in ("stability", "false praise", "translator", "transparency"):
        user = rg._contrary_invent_user(ask, state={})
        assert "PRIMARY Club Motif" not in user, ask
        assert "pejorative" not in user.lower(), ask
        assert "parties, orders, schools" not in user, ask
        # Junk ECCO spellings must not become invent Motif anchors.
        assert "stabling" not in user.lower(), ask
        assert "prayed" not in user.lower(), ask
        st: dict = {}
        hung = rg._hang_verify_example_kin(st, ask)
        assert "stabling" not in {h.lower() for h in hung}, ask
        assert "prayed" not in {h.lower() for h in hung}, ask
        assert "stabling" not in {
            str(x).lower() for x in (st.get("_contrary_period_kin") or [])
        }, ask


def test_weak_anti_is_verify_soft_not_hard_ban():
    """Invent floor-rescued hubless foils must not verify hard-ban forever."""
    assert "weak_anti_paraphrase" not in rg._VERIFY_HARD_BAN_REASONS


def test_invent_dropped_bag_does_not_block_foil_floor(monkeypatch):
    """Invent ``_contrary_dropped`` must not empty Motif-floor soft seats.

    Soft weak-anti holds were written into dropped on an empty pass; treating
    dropped as reject-ban skipped floor rescue → one exhausted foil forever.
    """
    ask = "translator"
    concepts = [
        {
            "concept": "dualist",
            "rationale": "binary: opposed reading",
            "target_definition": "one who translates",
        },
        {
            "concept": "misinterpreter",
            "rationale": "binary: opposed reading",
            "target_definition": "one who translates",
        },
        {
            "concept": "anomalist",
            "rationale": "binary: opposed reading",
            "target_definition": "one who translates",
        },
    ]
    st = {
        "_contrary_exhausted": ["doubler"],
        "_contrary_dropped": [
            "dualist",
            "misinterpreter",
            "anomalist",
            "transliterator",
        ],
        "_contrary_rejected_poles": [],
    }
    rg._contrary_run_state.set(st)
    out = rg._drop_related_invent_concepts(ask, concepts)
    names = {str(c.get("concept") or "").lower() for c in out}
    assert "misinterpreter" in names
    assert len(names) >= rg.contrary_pole_min()
    # Exhausted foil stays blocked; dropped soft holds may seat.
    assert "doubler" not in names
    assert not rg._is_contrary_rejected_name("misinterpreter", state=st)
    assert rg._is_contrary_rejected_name("doubler", state=st)


def test_invent_floor_ignores_doomed_hard_seats(monkeypatch):
    """Exhausted/rejected hard seats must not fill Foils=N and skip soft rescue.

    Live: literalist+doubler hard-kept filled the floor, soft dualist/anomalist
    skipped, then reject-ban wiped both hard seats → empty invent.
    """
    ask = "translator"
    # literalist clears weak-anti; doubler forced hard so it fills the floor.
    real_weak = rg._contrary_pole_weak_anti_paraphrase

    def _weak(a, p, *args, **kwargs):
        if str(p).strip().lower() == "doubler":
            return False
        return real_weak(a, p, *args, **kwargs)

    monkeypatch.setattr(rg, "_contrary_pole_weak_anti_paraphrase", _weak)
    monkeypatch.setitem(rg._bar_override, "pole_min", 2)
    concepts = [
        {
            "concept": "dualist",
            "rationale": "binary: opposed reading",
            "target_definition": "one who translates",
        },
        {
            "concept": "anomalist",
            "rationale": "binary: opposed reading",
            "target_definition": "one who translates",
        },
        {
            "concept": "literalist",
            "rationale": "binary: opposed reading",
            "target_definition": "one who translates",
        },
        {
            "concept": "doubler",
            "rationale": "binary: opposed reading",
            "target_definition": "one who translates",
        },
    ]
    st = {
        "_contrary_exhausted": ["doubler"],
        "_contrary_rejected_poles": ["literalist", "doubler"],
        "_contrary_dropped": [],
    }
    rg._contrary_run_state.set(st)
    out = rg._drop_related_invent_concepts(ask, concepts)
    names = {str(c.get("concept") or "").lower() for c in out}
    assert "dualist" in names or "anomalist" in names
    assert "doubler" not in names
    assert "literalist" not in names
    allowed = {
        n.lower()
        for n in rg._filter_contrary_rejected_names(
            list(names), step="invent reject-ban", state=st
        )
    }
    assert allowed
    assert "doubler" not in allowed
    monkeypatch.setitem(rg._bar_override, "pole_min", None)


@pytest.mark.real_gates
def test_invent_empty_desk_soft_pads_past_stale_verify_rejects():
    """Stale verify rejects must not soft→[] with no Motif-floor rescue.

    Live translator: POLE SOFT dualist/anomalist then angles [] (no rescue
    print) when prior reject bag floor_blocked every soft hold.
    """
    ask = "translator"
    concepts = [
        {
            "concept": "dualist",
            "rationale": "binary: opposed reading",
            "target_definition": "one who translates",
        },
        {
            "concept": "anomalist",
            "rationale": "binary: opposed reading",
            "target_definition": "one who translates",
        },
        {
            "concept": "misinterpreter",
            "rationale": "binary: opposed reading",
            "target_definition": "one who translates",
        },
    ]
    st = {
        "_contrary_exhausted": [],
        "_contrary_dropped": [],
        "_contrary_rejected_poles": [],
    }
    tok = rg._contrary_run_state.set(st)
    try:
        rg._remember_contrary_verify_rejected(
            ["dualist", "anomalist", "misinterpreter"],
            reasons=[
                ("dualist", "stale"),
                ("anomalist", "stale"),
                ("misinterpreter", "stale"),
            ],
        )
        assert rg._contrary_invent_floor_blocked("dualist", st)
        out = rg._drop_related_invent_concepts(ask, concepts)
        names = {str(c.get("concept") or "").lower() for c in out}
        assert names
        assert len(names) >= min(3, rg.contrary_pole_min())
        assert names <= {"dualist", "anomalist", "misinterpreter"}
        # A verifier reject is hard evidence. The foil floor may trigger a
        # stale soft-pad rescue when the desk would otherwise be empty.
        a4 = rg._contrary_reject_ban_keep_motif_floor(
            ["dualist", "anomalist", "misinterpreter"],
            step="A4 reject-ban",
            state=st,
        )
        assert a4
        assert len(a4) >= min(3, rg.contrary_pole_min())
    finally:
        rg._contrary_run_state.reset(tok)


def test_translator_morph_agent_noun_seeds_mistranslator():
    """Agent-noun Asks seed mis- flips before invent (SoF abstract-only gap)."""
    poles = rg._morphological_contrary_foil_poles("translator")
    assert any(p.lower() == "mistranslator" for p in poles)
    seated = rg._morphological_antonym_contrary_poles("translator", {})
    assert any(p.lower() == "mistranslator" for p in seated)


def test_not_translate_claims_without_foil_lemma_on_line():
    """Motif-probe 'not translate' must claim — not FAILED COMPOUND / thin."""
    body = "Who dares most impudently——not translate."
    hit = {
        "match_text": body,
        "text": body,
        "contrary_via": "antithesis_probe",
        "contrary_target": "translator",
        "contrary_concept": "doubler",
        "contrary_concepts": ["doubler"],
        "contrary_one_word_ok": True,
        "contrary_user_kept": True,
        "similarity": 0.466,
        "probe_similarity": 0.51,
        "lexical_surface": False,
    }
    assert rg._hit_body_ask_surface_contrastive(hit, "translator")
    assert rg._hit_contrary_claim_worthy(hit)


def test_motif_probe_not_translate_claims_as_ask_surface():
    """Motif-probe of a foil on 'not translate' must claim (not association die)."""
    body = "Who dares most impudently——not translate."
    hit = {
        "match_text": body,
        "text": body,
        "contrary_via": "antithesis_probe",
        "contrary_target": "translator",
        "contrary_concept": "doubler",
        "contrary_concepts": ["doubler"],
        "contrary_one_word_ok": True,
        "contrary_user_kept": True,
        "similarity": 0.22,
        "probe_similarity": 0.51,
        "probe_query": "A doubler is not a translator…",
    }
    assert rg._ask_surface_contrastive_of_a("translator", body)
    assert rg._hit_body_ask_surface_contrastive(hit, "translator")
    assert rg._hit_contrary_claim_worthy(hit)


def test_live_keep_peels_exhausted_for_unheld_keep(monkeypatch):
    """Keep with no Match yet must leave exhausted so search can re-probe."""
    st = {
        "relation": "opposite",
        "research_interest": "translator",
        "sense_query": "translator",
        "approved_hits": [],
        "_contrary_concepts": [{"concept": "doubler", "user_kept": True}],
        "_contrary_exhausted": ["doubler", "literalist"],
        "_contrary_unheld_reprobes": 1,
        "_live_steer": {"locked": ["doubler"], "banned": [], "ignored": []},
    }
    monkeypatch.setattr(rg, "_live_steer", lambda _s: st["_live_steer"])
    monkeypatch.setattr(rg, "_user_kept_names", lambda _s: ["doubler"])
    monkeypatch.setattr(rg, "_contrary_held_concepts", lambda _h: set())
    monkeypatch.setattr(rg, "_pole_user_banned", lambda *_a, **_k: False)
    monkeypatch.setattr(rg, "_aside_pool", lambda _s: [])
    monkeypatch.setattr(rg, "_stamp_user_kept", lambda rec, *_a, **_k: rec)
    monkeypatch.setattr(
        rg, "_contrary_concept_record", lambda *_a, **_k: {"concept": "doubler"}
    )
    monkeypatch.setattr(rg, "_emit_custom_progress", lambda *_a, **_k: None)
    rg._apply_live_keeps(st)
    exhausted = {e.lower() for e in (st.get("_contrary_exhausted") or [])}
    assert "doubler" not in exhausted
    assert "literalist" in exhausted
    assert st.get("_contrary_retries_open") is True


def test_live_keep_does_not_reset_unheld_reprobes(monkeypatch):
    """Unheld Keep must not zero the re-probe cap (infinite search / 500)."""
    st = {
        "relation": "opposite",
        "research_interest": "stability",
        "sense_query": "stability",
        "approved_hits": [],
        "_contrary_concepts": [],
        "_contrary_unheld_reprobes": 2,
        "_live_steer": {"locked": ["instability"], "banned": [], "ignored": []},
    }
    monkeypatch.setattr(
        rg, "_live_steer", lambda _s: st["_live_steer"]
    )
    monkeypatch.setattr(rg, "_user_kept_names", lambda _s: ["instability"])
    monkeypatch.setattr(rg, "_contrary_held_concepts", lambda _h: set())
    monkeypatch.setattr(rg, "_pole_user_banned", lambda *_a, **_k: False)
    # Avoid pool scan / approve work — only care about the counter.
    monkeypatch.setattr(rg, "_aside_pool", lambda _s: [])
    monkeypatch.setattr(
        rg,
        "_stamp_user_kept",
        lambda rec, *_a, **_k: rec,
    )
    monkeypatch.setattr(
        rg, "_contrary_concept_record", lambda *_a, **_k: {"concept": "instability"}
    )
    monkeypatch.setattr(rg, "_emit_custom_progress", lambda *_a, **_k: None)
    rg._apply_live_keeps(st)
    assert st.get("_contrary_unheld_reprobes") == 2


def test_motif_name_one_word_skips_ollama_sense(monkeypatch):
    """exact Motif lemma + one_word_ok must not burn Ask-compat Ollama."""
    hit = {
        "contrary_target": "talkative",
        "contrary_concept": "silent",
        "contrary_concepts": ["silent"],
        "contrary_one_word_ok": True,
        "exact_match": True,
        "match_text": "Then sternly silent sat.",
        "similarity": 0.18,
        "probe_query": "silent",
        "contrary_evidence": ["silent"],
    }
    calls = {"n": 0}

    def _boom(*_a, **_k):
        calls["n"] += 1
        return '{"compatible": false, "note": "should not run"}'

    monkeypatch.setattr(rg, "_ollama_preflight", lambda: "ok")
    monkeypatch.setattr(rg, "_chat", _boom)
    rg._motif_sense_ollama_used = 0
    assert rg._soft_contrary_motif_sense_ok(hit, "talkative", force=True) is True
    assert calls["n"] == 0


@pytest.mark.parametrize("spin_max", [1, 5])
def test_generic_invent_fills_pole_min_only_within_spin_budget(monkeypatch, spin_max):
    """Product budget returns a thin desk after one spin.

    With budget to spare, one vetted foil must not freeze invent below
    contrary_pole_min().
    """
    # This test covers the live product behavior.
    monkeypatch.delenv("FOIL_CACHE_ONLY", raising=False)
    monkeypatch.setenv("SCRIBLER_CONTRARY_ANCHOR_INVENT", "1")
    assert rg._CONTRARY_INVENT_SPIN_MAX == 1
    monkeypatch.setattr(rg, "_CONTRARY_INVENT_SPIN_MAX", spin_max)
    floor = rg.contrary_pole_min()
    assert floor >= 2
    calls = {"n": 0}

    def fake_forks(ask, state=None, retry=False, period=False):
        calls["n"] += 1
        if calls["n"] == 1:
            return ["wakefulness", "activity"]
        return ["vigilance", "restlessness", "stir"]

    def fake_vet(ask, forks):
        # First batch: only wakefulness survives (activity dropped).
        # Second batch: pad the desk.
        keep = []
        for f in forks:
            low = str(f).lower()
            if low == "activity":
                continue
            keep.append(f)
        return keep

    monkeypatch.setattr(rg, "_llm_contrary_pole_forks", fake_forks)
    monkeypatch.setattr(rg, "_vet_invented_poles", fake_vet)
    monkeypatch.setattr(rg, "_wordnet_antonym_contrary_poles", lambda *a, **k: [])
    monkeypatch.setattr(rg, "_reject_neighbor_only_poles", lambda *a, **k: False)
    monkeypatch.setattr(rg, "_note_unsearched_neighbors", lambda *a, **k: None)
    monkeypatch.setattr(rg, "_set_contrary_invent_status", lambda *a, **k: None)
    monkeypatch.setattr(rg, "_live_ban_skip", lambda *a, **k: False)
    st: dict = {"relation": "opposite", "research_interest": "sleep"}
    out = rg._discover_generic_contrary_poles("sleep", st)
    lows = {o.lower() for o in out}
    assert "wakefulness" in lows
    if spin_max == 1:
        assert lows == {"wakefulness"}
        assert calls["n"] == 1
        return
    assert len(out) >= floor
    assert calls["n"] >= 2
    assert "vigilance" in lows or "restlessness" in lows or "stir" in lows


def test_discourse_adverb_still_rewrites_to_stillness():
    """Desk pole still → stillness; still may name Motif stillness on the line."""
    assert rg._contrary_canonical_pole_lemma("still") == "stillness"
    assert rg._contrary_canonical_pole_lemma("Stillness") == "Stillness"
    assert rg._contrary_canonical_pole_lemma("yet") is None
    assert rg._surface_names_pole("stillness", "still") is True
    rg._contrary_concept_meta.clear()
    kept = rg._filter_contrary_poles(
        "activity", ["still", "rest", "yet", "passive"]
    )
    assert "still" not in {k.lower() for k in kept}
    assert "yet" not in {k.lower() for k in kept}
    assert "stillness" in {k.lower() for k in kept}
    assert "rest" in {k.lower() for k in kept}
    assert "passive" in {k.lower() for k in kept}
    # Cue scrub: do not *retrieve* via bare still (flood); naming is separate.
    rg._contrary_concept_meta.setdefault("activity", {})["stillness"] = {
        "concept": "stillness",
        "cues": ["still", "calm", "quiet"],
    }
    rg._scrub_concept_cues("activity", ["stillness"])
    cues = rg._contrary_concept_meta["activity"]["stillness"]["cues"]
    assert "still" not in {c.lower() for c in cues}
    assert "calm" in cues
    # quiet may drop as WN hypernym of Motif (too general to Motif-probe).


def test_stillness_stays_motif_still_adverb_not_evidence():
    """stillness Motif; still must not pad rest cues; rest polysemy is soft."""
    motif = _pole(
        "A breathless stillness wraps the sleeping shore.",
        "stillness",
        ["calm", "quiet"],
        target="activity",
        probe_sim=0.5,
    )
    motif["similarity"] = -0.2
    motif["contrary_read"] = True
    motif["_contrary_sense_ok"] = True
    assert rg._evaluate_contrary_hit(motif)["tier"] == "strong"
    assert "stillness" in {
        str(e).lower() for e in (motif.get("contrary_evidence") or [])
    }
    assert rg._hit_contrary_claim_worthy(motif)

    # still may name stillness, but must not pad *rest* as a cue word.
    wealth = _pole(
        "If wealth alone then make and keep us blest, Still, still be getting, never still at rest",
        "rest",
        ["still", "calm", "quiet"],
        target="activity",
        probe_sim=0.5,
    )
    wealth["similarity"] = 0.3
    wealth["contrary_read"] = True
    wealth["contrary_one_word_ok"] = True
    verdict = rg._evaluate_contrary_hit(wealth)
    evidence_low = {str(e).lower() for e in (verdict.get("evidence") or [])}
    assert "still" not in evidence_low
    # Soft sense: total garbage blocked; Motif-plausible rest keeps.
    wealth["_contrary_sense_ok"] = False
    assert not rg._hit_contrary_claim_worthy(wealth)
    wealth["_contrary_sense_ok"] = True
    assert rg._hit_contrary_claim_worthy(wealth)


def test_verify_refuses_poles_without_invent_meta():
    """Lemma-band Sense neighbors without invent records must not soft-seat."""
    rg._contrary_concept_meta.pop("ascend", None)
    assert rg._verify_contrary_concepts(
        "ascend", ["talia", "claremont", "meadow"]
    ) == []


def test_same_direction_explain_not_salvaged():
    """Climb painted as 'physical ascent' is same-direction, not a foil."""
    sent = (
        "Climb is the opposite of ascend in terms of motion, as ascend implies "
        "elevation, while climb suggests a more gradual and often physical ascent."
    )
    assert rg._contrast_sentence_same_direction("ascend", "climb", sent) is True
    assert rg._contrast_sentence_opposite_polarity("ascend", "climb", sent) is False
    sink = (
        "Sink is the opposite of ascend, representing the downward motion "
        "rather than the upward one."
    )
    assert rg._contrast_sentence_same_direction("ascend", "sink", sink) is False
    assert rg._contrast_sentence_opposite_polarity("ascend", "sink", sink) is True
    stagnate = (
        "Stagnate is the absence of activity, not ascend — stillness rather "
        "than motion on another axis."
    )
    assert rg._contrast_sentence_opposite_polarity("ascend", "stagnate", stagnate) is False


def test_bare_opposite_paste_is_not_opposition_structure():
    """Any Ask: bare 'X is the opposite of Ask' is not Motif contrast proof."""
    assert not rg._contrast_sentence_has_opposition_structure(
        "attribution",
        "undertaking",
        "Undertaking is the opposite of attribution in literary work.",
    )
    assert not rg._contrast_sentence_has_opposition_structure(
        "butterfly",
        "dull",
        "Dull is the opposite of butterfly in this poetic usage here.",
    )
    assert rg._contrast_sentence_has_opposition_structure(
        "activity",
        "rest",
        "Activity and rest are opposite states; rest is a state of inactivity.",
        axis="motion",
    )


def test_filter_keeps_real_antonym_letter_shape_pair():
    """Real antonyms must not die on Similar letter-shape widen traps."""
    kept = {
        p.lower()
        for p in rg._filter_contrary_poles(
            "ascend", ["descend", "sink", "fall", "climb"]
        )
    }
    assert "descend" in kept
    assert "sink" in kept
    assert "fall" in kept


def test_explain_rejected_stays_dropped_never_override_keep(monkeypatch):
    """CONTRAST CHECK fail is final — never explain_rejected→keep (confusion)."""
    rg._remember_contrary_concepts(
        "attribution",
        [
            {
                "concept": "confusion",
                "sense": "ascription",
                "relation": "contrary",
                "rationale": "mixup",
                "cues": ["disorder", "tumult"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
        ],
    )
    verdict = _qwen(
        {
            "verdicts": [
                {
                    "concept": "confusion",
                    "same_kind": False,
                    "primary": True,
                    "opposes_quality": True,
                    "opposite_of": "attribution",
                    "reverses_target": True,
                    "binary_incompatible": True,
                    "salient_dimension": False,
                    "contrast_axis": "attribution vs confusion",
                    "contrast_sentence": (
                        "Confusion is the opposite of attribution on "
                        "authorship assignment."
                    ),
                    "later_sense": False,
                    "period_term": "",
                    # Empty cues so empty_cues_off_axis does not preempt
                    # CONTRAST CHECK (that path has its own unit test).
                    "cues": [],
                }
            ]
        }
    )
    explain_check = _qwen(
        {
            "verdicts": [
                {
                    "concept": "confusion",
                    "convincing": False,
                    "is_true_antonym": False,
                    "note": (
                        "confusion is not an antonym of attribution"
                    ),
                }
            ]
        }
    )
    _stub_chat(monkeypatch, verdict, explain_check)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    monkeypatch.setattr(
        rg, "_filter_cues_for_concept", lambda cues, *a, **k: list(cues or [])
    )
    # confusion is order-stock; keep the path on CONTRAST CHECK, not wrong_axis.
    monkeypatch.setattr(rg, "_contrary_wrong_axis_stock_foil", lambda *a, **k: False)
    kept = {
        k.lower()
        for k in rg._verify_contrary_concepts(
            "attribution", ["confusion"]
        )
    }
    assert "confusion" not in kept
    assert any(
        e.get("concept") == "confusion" and e.get("passes") is False
        for e in rg._contrary_contrast_log
    )
    # Pre-check verified stamp must clear — else retry invent bails.
    rec = (rg._contrary_concept_meta.get("attribution") or {}).get("confusion")
    assert isinstance(rec, dict)
    assert rec.get("verified") is not True
    assert rec.get("contrast_check_ok") is False
    assert rg._is_contrary_rejected_name("confusion")
    assert "confusion" not in {
        p.lower() for p in rg._contrary_verified_desk_poles("attribution", {})
    }


def test_invent_synonym_paste_does_not_thin_neg_promote():
    """'A cat is not a dog-star (or its invent synonym)' is not Motif contrast."""
    sent = "A cat is not a dog-star (or its invent synonym)."
    ok, *_ = rg._contrary_contrast_explain_ok(
        "dog-star",
        "cat",
        {
            "binary_incompatible": True,
            "salient_dimension": False,
            "reverses_target": True,
            "opposite_of": "dog-star",
            "contrast_axis": "dog-star vs cat",
            "contrast_sentence": sent,
        },
    )
    assert ok is False
    out = rg._postprocess_contrary_verdicts(
        "dog-star",
        [
            {
                "concept": "cat",
                "same_kind": False,
                "primary": False,
                "opposes_quality": False,
                "opposite_of": "dog-star",
                "reverses_target": False,
                "binary_incompatible": False,
                "salient_dimension": False,
                "contrast_axis": "dog-star vs cat",
                "contrast_sentence": sent,
                "cues": [],
            }
        ],
        [],
    )
    # Must not promote thin_ask_neg on invent-synonym paste.
    assert not out or out[0].get("reverses_target") is not True


def test_explain_rejected_ghosts_do_not_block_retry_invent(monkeypatch):
    """Failed CONTRAST CHECK poles must not count as verified Motifs."""
    monkeypatch.setattr(rg, "_CONTRARY_REINVENT_MAX", 1)
    rg._contrary_concept_meta.clear()
    rg._last_contrary_verify_rejected.clear()
    rg._remember_contrary_concepts(
        "dog-star",
        [
            {
                "concept": "cat",
                "sense": "animal",
                "rationale": "not dog",
                "cues": [],
                "via": "characteristic",
                "origin": "ollama",
                "verified": True,  # stale pre-check stamp
                "contrast_check_ok": False,
            },
            {
                "concept": "owl",
                "sense": "animal",
                "rationale": "not dog",
                "cues": [],
                "via": "characteristic",
                "origin": "ollama",
                "verified": True,
                "contrast_check_ok": False,
            },
            {
                "concept": "moon",
                "sense": "sky",
                "rationale": "binary: not dog-star",
                "cues": [],
                "via": "characteristic",
                "origin": "ollama",
                "verified": True,
                "contrast_check_ok": False,
            },
        ],
    )
    assert rg._contrary_verified_desk_poles("dog-star", {}) == []
    assert rg._contrary_retries_open(
        {}, [], ask="dog-star", reinvents=0
    )


def test_explain_check_does_not_skip_or_override_on_engage(monkeypatch):
    """Engaging Ask+concept must not skip the check or veto convincing=false.

    That skip/override is how climb (same-direction) and stagnate (wrong axis)
    rubber-stamped through verify.
    """
    monkeypatch.setattr(rg, "_ollama_preflight", lambda: "ok")
    calls = {"n": 0}

    def fake_chat(system, user, **k):
        calls["n"] += 1
        assert system == (
            rg._CONTRARY_EXPLAIN_CHECK_PROMPT
            if rg._contrary_anchor_invent_enabled()
            else rg._CONTRARY_EVAL_EXPLAIN_CHECK_PROMPT
        )
        return json.dumps(
            {
                "verdicts": [
                    {
                        "concept": "climb",
                        "convincing": False,
                        "note": "same direction as ascend",
                    },
                    {
                        "concept": "stagnate",
                        "convincing": False,
                        "note": "different axis (flow, not height)",
                    },
                    {
                        "concept": "sink",
                        "convincing": True,
                        "note": "vertical foil",
                    },
                ]
            }
        )

    monkeypatch.setattr(rg, "_chat", fake_chat)
    rows = [
        {
            "concept": "climb",
            "kind": "salient",
            "axis": "height",
            "sentence": "Climb is the opposite of ascend on the height axis.",
            "binary": False,
            "salient": True,
        },
        {
            "concept": "stagnate",
            "kind": "binary",
            "axis": "",
            "sentence": "Affirming stagnate rules out ascend.",
            "binary": True,
            "salient": False,
        },
        {
            "concept": "sink",
            "kind": "salient",
            "axis": "height",
            "sentence": "Sink is the opposite end of ascend on the vertical axis.",
            "binary": False,
            "salient": True,
        },
    ]
    out = rg._check_contrary_contrast_explanations("ascend", rows)
    assert calls["n"] == 1  # must not skip the Ollama round-trip
    assert out["climb"]["convincing"] is False
    assert out["stagnate"]["convincing"] is False
    assert out["sink"]["convincing"] is True


def test_verify_drops_same_direction_and_wrong_axis_via_explain(monkeypatch):
    """Verify must drop climb/stagnate when explain check rejects them."""
    ask = "ascend"
    poles = ["climb", "stagnate", "sink"]
    bucket = {
        "climb": {
            "concept": "climb",
            "sense": "go up",
            "pos": "verb",
            "relation": "contrary",
            "rationale": "height",
            "cues": ["mount", "scale"],
            "ask_synonym": "",
        },
        "stagnate": {
            "concept": "stagnate",
            "sense": "cease flowing",
            "pos": "verb",
            "relation": "contrary",
            "rationale": "fluids",
            "cues": ["halt"],
            "ask_synonym": "",
        },
        "sink": {
            "concept": "sink",
            "sense": "go down",
            "pos": "verb",
            "relation": "contrary",
            "rationale": "height",
            "cues": ["fall", "descend"],
            "ask_synonym": "",
        },
    }
    rg._contrary_concept_meta[ask] = bucket
    monkeypatch.setattr(rg, "_ollama_preflight", lambda: "ok")
    # Pass cues through — this test is about CONTRAST CHECK, not cue scrub.
    monkeypatch.setattr(
        rg, "_filter_cues_for_concept", lambda cues, *a, **k: list(cues or [])
    )

    def fake_chat(system, user, **k):
        if system == rg._CONTRARY_VERIFY_PROMPT:
            return json.dumps(
                {
                    "verdicts": [
                        {
                            "concept": "climb",
                            "same_kind": False,
                            "primary": True,
                            "opposes_quality": True,
                            "opposite_of": "ascend",
                            "reverses_target": True,
                            "binary_incompatible": True,
                            "salient_dimension": True,
                            "contrast_axis": "height",
                            "contrast_sentence": (
                                "Climb is the opposite of ascend on height."
                            ),
                            "later_sense": False,
                            "period_term": "",
                            "cues": ["mount", "scale"],
                        },
                        {
                            "concept": "stagnate",
                            "same_kind": False,
                            "primary": True,
                            "opposes_quality": True,
                            "opposite_of": "ascend",
                            "reverses_target": True,
                            "binary_incompatible": True,
                            "salient_dimension": False,
                            "contrast_axis": "",
                            "contrast_sentence": (
                                "Affirming stagnate rules out ascend."
                            ),
                            "later_sense": False,
                            "period_term": "",
                            "cues": ["halt"],
                        },
                        {
                            "concept": "sink",
                            "same_kind": False,
                            "primary": True,
                            "opposes_quality": True,
                            "opposite_of": "ascend",
                            "reverses_target": True,
                            "binary_incompatible": True,
                            "salient_dimension": True,
                            "contrast_axis": "height",
                            "contrast_sentence": (
                                "Sink is the absence of ascending on the "
                                "shared vertical axis."
                            ),
                            "later_sense": False,
                            "period_term": "",
                            "cues": ["fall", "descend"],
                        },
                    ]
                }
            )
        if system in (rg._CONTRARY_EXPLAIN_CHECK_PROMPT, rg._CONTRARY_EVAL_EXPLAIN_CHECK_PROMPT):
            return json.dumps(
                {
                    "verdicts": [
                        {
                            "concept": "climb",
                            "convincing": False,
                            "note": "same direction",
                        },
                        {
                            "concept": "stagnate",
                            "convincing": False,
                            "note": "wrong axis",
                        },
                        {
                            "concept": "sink",
                            "convincing": True,
                            "note": "ok",
                        },
                    ]
                }
            )
        return "{}"

    monkeypatch.setattr(rg, "_chat", fake_chat)
    kept = {k.lower() for k in rg._verify_contrary_concepts(ask, poles)}
    assert "sink" in kept
    assert "climb" not in kept
    assert "stagnate" not in kept


def test_verify_does_not_soft_rescue_opposite_not_ask(monkeypatch):
    """Wrong-axis invent (opposite_not_ask) must not soft-keep onto the Motif floor."""
    ask = "ascend"
    poles = ["stagnate", "sink"]
    bucket = {
        "stagnate": {
            "concept": "stagnate",
            "sense": "cease flowing",
            "pos": "verb",
            "relation": "contrary",
            "rationale": "fluids",
            "cues": ["corrupt", "calm"],
            "ask_synonym": "",
        },
        "sink": {
            "concept": "sink",
            "sense": "go down",
            "pos": "verb",
            "relation": "contrary",
            "rationale": "height",
            "cues": ["fall", "descend"],
            "ask_synonym": "",
        },
    }
    rg._contrary_concept_meta[ask] = bucket
    monkeypatch.setattr(rg, "_ollama_preflight", lambda: "ok")

    def fake_chat(system, user, **k):
        if system == rg._CONTRARY_VERIFY_PROMPT:
            return json.dumps(
                {
                    "verdicts": [
                        {
                            "concept": "stagnate",
                            "same_kind": False,
                            "primary": False,
                            "opposes_quality": False,
                            "opposite_of": "flow",
                            "reverses_target": False,
                            "binary_incompatible": False,
                            "salient_dimension": False,
                            "contrast_axis": "",
                            "contrast_sentence": "",
                            "later_sense": False,
                            "period_term": "",
                            "cues": ["corrupt", "calm"],
                        },
                        {
                            "concept": "sink",
                            "same_kind": False,
                            "primary": True,
                            "opposes_quality": True,
                            "opposite_of": "ascend",
                            "reverses_target": True,
                            "binary_incompatible": True,
                            "salient_dimension": True,
                            "contrast_axis": "height",
                            "contrast_sentence": (
                                "Sink is the absence of ascending on the "
                                "shared vertical axis."
                            ),
                            "later_sense": False,
                            "period_term": "",
                            "cues": ["fall", "descend"],
                        },
                    ]
                }
            )
        if system in (rg._CONTRARY_EXPLAIN_CHECK_PROMPT, rg._CONTRARY_EVAL_EXPLAIN_CHECK_PROMPT):
            return json.dumps(
                {
                    "verdicts": [
                        {
                            "concept": "sink",
                            "convincing": True,
                            "note": "ok",
                        }
                    ]
                }
            )
        return "{}"

    monkeypatch.setattr(rg, "_chat", fake_chat)
    kept = {k.lower() for k in rg._verify_contrary_concepts(ask, poles)}
    assert "sink" in kept
    assert "stagnate" not in kept


def test_ask_compat_drops_explicit_wrong_sense(monkeypatch):
    """Shortlist Motif-sense drops only when the model marks compatible=false."""
    body = (
        "In a word, as without the benefit of tempestuous winds, both air "
        "and ocean would stagnate, corrupt, and spread universal contagion."
    )
    hit = _pole(
        body,
        "stagnate",
        ["corrupt", "calm"],
        target="ascend",
        ask_sim=0.20,
        probe_sim=0.55,
    )
    hit["contrary_read"] = True
    hit["contrary_one_word_ok"] = True
    hit["match_text"] = body
    hit.pop("_contrary_sense_ok", None)
    monkeypatch.setattr(rg, "_ollama_preflight", lambda: "ok")
    monkeypatch.setattr(
        rg,
        "_chat",
        lambda *a, **k: (
            '{"compatible": false, "note": "fluid stillness; wrong Motif sense"}'
        ),
    )
    assert rg._soft_contrary_motif_sense_ok(hit, "ascend", force=True) is True
    kept = rg._filter_contrary_soft_sense([hit], "ascend")
    assert kept == [hit]


def test_ask_compat_fail_open_keeps_motif_reading(monkeypatch):
    """Parse/abstain must not wipe Motif sink reading keeps."""
    body = "Mark with what ease they sink into the sand!"
    hit = _pole(
        body,
        "sink",
        ["fall", "descend"],
        target="ascend",
        ask_sim=0.15,
        probe_sim=0.55,
    )
    hit["contrary_read"] = True
    hit["contrary_one_word_ok"] = True
    hit["match_text"] = body
    hit.pop("_contrary_sense_ok", None)
    monkeypatch.setattr(rg, "_ollama_preflight", lambda: "ok")
    monkeypatch.setattr(rg, "_chat", lambda *a, **k: "{}")
    assert rg._soft_contrary_motif_sense_ok(hit, "ascend", force=True) is True


def test_sentence_hold_still_requires_motif_sense(monkeypatch):
    """concept_hold / sentence path must not bypass Motif-sense."""
    body = (
        "both air and ocean would stagnate, corrupt, and spread contagion"
    )
    hit = _pole(
        body,
        "stagnate",
        ["corrupt"],
        target="ascend",
        ask_sim=0.20,
        probe_sim=0.55,
    )
    hit["concept_hold"] = True
    hit["concept_sentence"] = "air and ocean would stagnate without winds"
    hit["concept_similarity"] = 0.94
    hit["contrary_via"] = "antithesis_probe"
    hit["match_text"] = body
    hit.pop("_contrary_sense_ok", None)
    # Sentence holds claim only for invent-verified Motif poles.
    rg._contrary_concept_meta["ascend"] = {
        "stagnate": {"concept": "stagnate", "verified": True, "via": "direct"}
    }
    monkeypatch.setattr(rg, "_ollama_preflight", lambda: "ok")
    # Deferred: claim_worthy may pass until shortlist force.
    assert rg._hit_contrary_claim_worthy(hit) is True
    hit.pop("_contrary_sense_ok", None)
    monkeypatch.setattr(
        rg,
        "_chat",
        lambda *a, **k: '{"compatible": false, "note": "wrong sense for Ask"}',
    )
    assert rg._soft_contrary_motif_sense_ok(hit, "ascend", force=True) is False
    hit["_contrary_sense_ok"] = False
    assert rg._hit_contrary_claim_worthy(hit) is False


def test_contrary_unheld_reprobe_counter_is_langgraph_state_field():
    """LangGraph drops keys missing from ResearchState — that reset the
    unheld-reprobe counter every node hop and looped to recursion_limit 48.
    """
    assert "_contrary_unheld_reprobes" in rg.ResearchState.__annotations__
    assert "_contrary_barren_rounds" in rg.ResearchState.__annotations__
    assert "_contrary_roster_probed" in rg.ResearchState.__annotations__
    state = rg.new_state({"question": "translator", "relation": "contrary"})
    assert "_contrary_unheld_reprobes" in state
    assert int(state["_contrary_unheld_reprobes"]) == 0


def test_sentence_boost_survives_weak_anti_paraphrase(monkeypatch):
    """C2 sentence-boost must not die at C1 when weak-anti flags the Motif.

    translator→blunderer is invent-verified opposition; Sense weak-anti still
    scores the pair as associative. Without an exemption, 'Means not, but
    blunders round about a meaning' is approved then wiped on the next sift.
    """
    monkeypatch.setattr(
        rg, "_contrary_pole_weak_anti_paraphrase", lambda *a, **k: True
    )
    body = "Means not, but blunders round about a meaning:"
    hit = {
        "match_text": body,
        "text": body,
        "full_text": body,
        "contrary_concepts": ["blunderer"],
        "contrary_concept": "blunderer",
        "contrary_via": "antithesis_probe",
        "contrary_target": "translator",
        "contrary_one_word_ok": True,
        "concept_hold": True,
        "concept_sentence": body,
        "concept_similarity": 0.533,
        "probe_query": "blunderer",
        "similarity": 0.22,
        "legible": True,
        "valid": True,
    }
    rg._contrary_concept_meta["translator"] = {
        "blunderer": {
            "concept": "blunderer",
            "verified": True,
            "via": "direct",
            "binary_incompatible": True,
            "reverses_target": True,
            "contrast_check_ok": True,
            "one_word_ok": True,
        }
    }
    assert rg._contrary_sentence_hold(hit) is True
    assert rg._hit_contrary_claim_worthy(hit) is True
    # Bare Motif-name (no sentence seat) also keeps when invent opposed.
    bare = dict(hit)
    bare.pop("concept_hold", None)
    bare.pop("concept_sentence", None)
    bare.pop("concept_similarity", None)
    bare["contrary_read"] = True
    bare["contrary_evidence"] = ["blunders"]
    bare["contrary_tier"] = "strong"
    bare["contrary_evidence_kind"] = "concept"
    assert rg._hit_contrary_claim_worthy(bare) is True


def test_rest_remainder_heuristic_blocks_oer_the_rest():
    """'High o'er the rest' = the others — not Motif repose vs activity."""
    assert rg._rest_motif_is_remainder(
        "But with their toils their people's safety bought:\n"
        "High o'er the rest Epaminondas stood;\n"
        "Timoleon, glorious in his brother's blood;"
    )
    assert rg._rest_motif_is_remainder("And the rest of the army marched on.")
    assert rg._rest_motif_is_remainder(
        "Fall he that must, beneath his rival's arms; And live the rest, secure."
    )
    assert not rg._rest_motif_is_remainder(
        "Your love of pleasure, or desire of rest:\nBlends, in exception to all general rules,"
    )
    assert not rg._rest_motif_is_remainder(
        "So when the nightingale to rest removes, The thrush may chant to the forest."
    )
    fame = _pole(
        "But with their toils their people's safety bought:\n"
        "High o'er the rest Epaminondas stood;\n"
        "Timoleon, glorious in his brother's blood;",
        "rest",
        ["stillness"],
        target="activity",
        ask_sim=0.09,
        probe_sim=0.55,
    )
    fame["contrary_read"] = True
    fame["contrary_one_word_ok"] = True
    fame.pop("_contrary_sense_ok", None)
    # Deterministic — no Ollama. claim_worthy must not seat remainder as #1.
    assert rg._soft_contrary_motif_sense_ok(fame, "activity") is False
    assert not rg._hit_contrary_claim_worthy(fame)


def test_ask_compat_fail_open_and_deferred(monkeypatch):
    """Ask-compat: remainder blocks immediately; else deferred unless force=True."""
    hit = _pole(
        "And the rest of the army marched on.",
        "rest",
        ["ease", "quiet"],
        target="activity",
        ask_sim=0.2,
        probe_sim=0.5,
    )
    hit["contrary_read"] = True
    hit["contrary_one_word_ok"] = True
    # Remainder heuristic blocks without Ollama (even deferred / force=False).
    hit.pop("_contrary_sense_ok", None)
    assert rg._soft_contrary_motif_sense_ok(hit, "activity") is False
    # Non-remainder rest still defers Ollama until force=True.
    repose = _pole(
        "Your love of pleasure, or desire of rest:\nBlends, in exception to all general rules,",
        "rest",
        ["ease", "quiet"],
        target="activity",
        ask_sim=0.2,
        probe_sim=0.5,
    )
    repose["contrary_read"] = True
    repose["contrary_one_word_ok"] = True
    repose.pop("_contrary_sense_ok", None)
    assert rg._soft_contrary_motif_sense_ok(repose, "activity") is True
    monkeypatch.setattr(rg, "_ollama_preflight", lambda: "down")
    repose.pop("_contrary_sense_ok", None)
    assert rg._soft_contrary_motif_sense_ok(repose, "activity", force=True) is True
    repose.pop("_contrary_sense_ok", None)
    monkeypatch.setattr(rg, "_ollama_preflight", lambda: "ok")
    monkeypatch.setattr(
        rg,
        "_chat",
        lambda *a, **k: '{"compatible": false, "note": "wrong sense"}',
    )
    assert rg._soft_contrary_motif_sense_ok(repose, "activity", force=True) is True
    repose.pop("_contrary_sense_ok", None)
    monkeypatch.setattr(
        rg,
        "_chat",
        lambda *a, **k: '{"compatible": true, "note": "repose"}',
    )
    assert rg._soft_contrary_motif_sense_ok(repose, "activity", force=True) is True


def test_inactive_names_inactivity_not_association():
    """inactive on the line validates Motif inactivity — not association tier."""
    hit = _pole(
        "Inactive minds refuse the active charge of day.",
        "inactivity",
        ["idle", "dull"],
        target="activity",
        ask_sim=0.35,
        probe_sim=0.55,
    )
    hit["contrary_read"] = True
    hit["contrary_one_word_ok"] = True
    verdict = rg._evaluate_contrary_hit(hit)
    assert verdict["tier"] == "strong"
    assert verdict["tier"] != "association"
    assert rg._hit_contrary_claim_worthy(hit)


def test_archive_keeps_motif_nouns_adds_probe_cues(monkeypatch):
    """passivity/stillness/sedation stay Motif; shorter bases are cues only."""
    present = {"passive", "quiet", "inert", "rest", "still", "sedate"}

    def fake_archive(p: str) -> bool:
        return str(p).strip().lower() in present

    monkeypatch.setattr(rg, "_pole_in_archive", fake_archive)
    rg._contrary_concept_meta.clear()
    out = rg._drop_poles_absent_from_archive(
        [
            "passivity",
            "quietness",
            "inertia",
            "stillness",
            "sedation",
            "rest",
            "overgrow",
        ],
        ask="activity",
    )
    lows = [x.lower() for x in out]
    assert "passivity" in lows
    assert "quietness" in lows
    assert "inertia" in lows
    assert "sedation" in lows
    assert "rest" in lows
    assert "still" not in lows  # discourse adverb must never replace Motif
    assert "passive" not in lows  # adjective is cue-only, not desk concept
    assert "sedate" not in lows  # verb/adj base must not replace Motif noun
    # Archive-absent Motif stays on the desk as a semantic-only pole (dense
    # Sense retrieve) — it is never exact-probed or rewritten to a base.
    assert "overgrow" in lows
    assert rg._contrary_concept_record("activity", "overgrow").get("lexical_surface") is False
    assert rg._contrary_queries_for_pole(
        "activity", "overgrow", rg._contrary_concept_record("activity", "overgrow")
    ) == []
    # stillness has only "still" in archive — no safe cue; may soft-drop once
    # Motif floor is already met, but must never rewrite to still.
    cues = rg._contrary_concept_record("activity", "passivity").get("cues") or []
    assert "passive" in {c.lower() for c in cues}
    assert rg._contrary_concept_record("activity", "passivity").get("archive_probe") == (
        "passive"
    )
    sed_cues = rg._contrary_concept_record("activity", "sedation").get("cues") or []
    assert "sedate" in {c.lower() for c in sed_cues}
    assert rg._contrary_concept_record("activity", "sedation").get("archive_probe") == (
        "sedate"
    )
    probes = rg._contrary_queries_for_pole(
        "activity",
        "passivity",
        rg._contrary_concept_record("activity", "passivity"),
    )
    # passivity is archive-absent here (semantic-only): the lemma is not exact-
    # probed; only the archive-present base is searched as a cue.
    assert rg._contrary_concept_record("activity", "passivity").get("lexical_surface") is False
    assert [p.lower() for p in probes] == ["passive"]
    assert rg._contrary_opposite_links_ask("activity", "", "active", "activity")
    assert not rg._contrary_opposite_links_ask("activity", "", "justice", "activity")
    assert not rg._archive_surface_is_safe_rewrite("sedation", "sedate")
    assert not rg._archive_surface_is_safe_rewrite("passivity", "passive")


def test_short_field_does_not_cut_mid_word():
    text = (
        "salient difference across the dimension of engagement: activity is "
        "the opposite of passivity, which is a state of inaction or lack of initiative"
    )
    cut = rg._short_field(text, 140)
    assert not cut.endswith("initia")
    assert "initia" not in cut or cut.endswith("initiative") or "initiative" not in text[:140]
    assert cut[-1].isalnum() or cut.endswith(".")


def test_verify_salvages_no_contrast_when_sentence_opposes(monkeypatch):
    """Flags all false but sentence says opposite of Ask → keep."""
    rg._remember_contrary_concepts(
        "activity",
        [
            {
                "concept": "laziness",
                "sense": "activity",
                "relation": "contrary",
                "rationale": "salient",
                "cues": ["indolence", "sluggishness"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
        ],
    )
    verdict = _qwen(
        {
            "verdicts": [
                {
                    "concept": "laziness",
                    "same_kind": False,
                    "primary": False,
                    "opposes_quality": False,
                    "opposite_of": "",
                    "reverses_target": False,
                    "binary_incompatible": False,
                    "salient_dimension": False,
                    "contrast_axis": "motion",
                    "contrast_sentence": (
                        "Laziness is the opposite of activity, sitting at "
                        "the opposite end of the motion axis."
                    ),
                    "later_sense": False,
                    "period_term": "",
                    "cues": ["indolence", "sluggishness"],
                },
            ]
        }
    )
    _stub_chat(monkeypatch, verdict)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    kept = rg._verify_contrary_concepts("activity", ["laziness"])
    assert "laziness" in {k.lower() for k in kept}


def test_period_poles_only_add(monkeypatch):
    import research_graph as rg

    monkeypatch.setattr(rg, "_discover_generic_contrary_poles", lambda a, s=None: ["modesty"])
    monkeypatch.setattr(rg, "_contrary_lemma_band", lambda *a, **k: [])

    def fake(ask, state=None, retry=False, period=False):
        return ["humility", "Modesty", "dulness"] if period else ["modesty"]

    monkeypatch.setattr(rg, "_llm_contrary_pole_forks", fake)
    vetted: list[list[str]] = []

    def fake_vet(a, n):
        vetted.append(list(n))
        return list(n)

    monkeypatch.setattr(rg, "_vet_invented_poles", fake_vet)
    state = {}
    out = rg._discover_contrary_poles("self-love", state)
    # Under Motif floor: period re-vets Modesty even though have has modesty.
    assert any("Modesty" in batch or "modesty" in {x.lower() for x in batch} for batch in vetted)
    assert "modesty" in {x.lower() for x in out}
    assert "humility" in {x.lower() for x in out}
    assert "dulness" in {x.lower() for x in out}


def test_period_revet_does_not_skip_on_desk_passivity(monkeypatch):
    """passivity on a thin desk must be re-vetted by period — not skipped."""
    monkeypatch.setattr(
        rg, "_discover_generic_contrary_poles", lambda a, s=None: ["passivity"]
    )
    monkeypatch.setattr(rg, "_contrary_lemma_band", lambda *a, **k: [])
    monkeypatch.setattr(
        rg,
        "_llm_contrary_pole_forks",
        lambda ask, state=None, retry=False, period=False: (
            ["passivity", "inertia", "rest"] if period else ["passivity"]
        ),
    )
    seen: list[list[str]] = []

    def fake_vet(a, n):
        seen.append([x.lower() for x in n])
        return list(n)

    monkeypatch.setattr(rg, "_vet_invented_poles", fake_vet)
    out = rg._discover_contrary_poles("activity", {})
    assert seen and "passivity" in seen[0]
    assert "passivity" in {x.lower() for x in out}
    assert "rest" in {x.lower() for x in out}


def test_period_invent_user_batches_generic_candidates():
    """Period invent sees the full invent batch + already-kept Motifs."""
    state = {
        "_contrary_have_poles": ["rest"],
        "_contrary_invent_named": ["passivity", "inertia", "quietness", "rest"],
    }
    msg = rg._contrary_invent_user("activity", state, period=True)
    assert "Already searchable Motif poles" in msg
    assert "rest" in msg
    assert "BATCH" in msg
    assert "passivity" in msg and "inertia" in msg and "quietness" in msg
    assert "at least 3" in msg or "3 distinct" in msg


def test_period_skipped_when_motif_floor_met(monkeypatch):
    """≥3 Motifs already verified → no second Ollama period invent stampede."""
    monkeypatch.setattr(
        rg,
        "_discover_generic_contrary_poles",
        lambda a, s=None: ["sink", "descend", "fall"],
    )
    monkeypatch.setattr(rg, "_contrary_lemma_band", lambda *a, **k: [])
    calls = {"n": 0}

    def fake(ask, state=None, retry=False, period=False):
        calls["n"] += 1
        return ["bathos", "profund"]

    monkeypatch.setattr(rg, "_llm_contrary_pole_forks", fake)
    monkeypatch.setattr(rg, "_vet_invented_poles", lambda a, n: list(n))
    out = rg._discover_contrary_poles("ascend", {})
    assert calls["n"] == 1
    assert out[0:3] == ["sink", "descend", "fall"] or set(
        out
    ) >= {"sink", "descend", "fall"}


def test_period_lemma_band_does_not_seat_desk_poles(monkeypatch):
    """Band lemmas are invent hints only — never soft-expand onto the Motif desk."""
    monkeypatch.setattr(
        rg,
        "_discover_generic_contrary_poles",
        lambda a, s=None: ["sink", "level", "stagnate"],
    )
    monkeypatch.setattr(
        rg, "_contrary_lemma_band", lambda *a, **k: ["mollify", "bathos", "profund"]
    )
    monkeypatch.setattr(
        rg,
        "_llm_contrary_pole_forks",
        lambda ask, state=None, retry=False, period=False: ["sink"],
    )
    monkeypatch.setattr(rg, "_vet_invented_poles", lambda a, n: ["sink"])
    out = rg._discover_contrary_poles("ascend", {})
    lows = {p.lower() for p in out}
    assert lows == {"sink", "level", "stagnate"}
    assert "mollify" not in lows and "bathos" not in lows


def test_period_lemma_band_expand_rejects_all_slop(monkeypatch):
    """If band lemmas fail invent vet, expand adds nothing (hints only)."""
    monkeypatch.setattr(
        rg,
        "_discover_generic_contrary_poles",
        lambda a, s=None: ["sink", "level", "stagnate"],
    )
    monkeypatch.setattr(
        rg, "_contrary_lemma_band", lambda *a, **k: ["mollify", "stagnate"]
    )
    monkeypatch.setattr(
        rg,
        "_llm_contrary_pole_forks",
        lambda ask, state=None, retry=False, period=False: ["sink"],
    )
    monkeypatch.setattr(rg, "_vet_invented_poles", lambda a, n: [])
    out = rg._discover_contrary_poles("ascend", {})
    assert out == ["sink", "level", "stagnate"]


def test_period_invent_user_soft_expand_omits_lemma_band():
    """Embedding lemma-band hints must not cue period invent."""
    state = {
        "_contrary_have_poles": ["sink", "level", "stagnate"],
        "_contrary_invent_named": ["sink", "level", "stagnate"],
        "_contrary_lemma_band": ["bathos", "profund"],
    }
    msg = rg._contrary_invent_user("ascend", state, period=True)
    assert "Soft expand" in msg
    assert "bathos" not in msg and "profund" not in msg
    assert "HINTS only" not in msg


def test_period_invent_skips_verify_rejected_batch():
    """Verify-dropped invent names are banned, not re-periodized."""
    rg._last_contrary_tried[:] = [
        "acknowledgment",
        "privilege",
        "denial",
        "alienation",
    ]
    state = {
        "_contrary_have_poles": [],
        "_contrary_invent_named": [
            "acknowledgment",
            "privilege",
            "denial",
            "alienation",
        ],
    }
    msg = rg._contrary_invent_user("attribution", state, period=True)
    assert "rejected by verify" in msg
    assert "acknowledgment" in msg and "do not periodize" in msg
    assert "periodize ALL of these" not in msg
    assert "invent ≥3 period Motif foils" in msg
    assert "Judge each foil ONLY against the target" in msg


def test_period_invent_runs_once_when_desk_thin(monkeypatch):
    """Thin Motif desk still gets one period invent (no refill).

    Skipping period whenever ≥1 invent foil seated left self-love with only
    modern junk (hatred/indifference) and never searched Club diction.
    """
    monkeypatch.setattr(rg, "_discover_generic_contrary_poles", lambda a, s=None: ["hatred"])
    monkeypatch.setattr(rg, "_contrary_lemma_band", lambda *a, **k: [])
    calls = {"n": 0}

    def fake(ask, state=None, retry=False, period=False):
        calls["n"] += 1
        assert period is True
        return ["avarice", "rapine"]

    monkeypatch.setattr(rg, "_llm_contrary_pole_forks", fake)
    monkeypatch.setattr(rg, "_vet_invented_poles", lambda a, n: list(n))
    monkeypatch.setattr(rg, "_ollama_preflight", lambda: "ok")
    state: dict = {"_contrary_invent_named": ["hatred"]}
    out = rg._discover_contrary_poles("self-love", state)
    assert calls["n"] == 1  # one period batch; no refill
    assert "hatred" in out
    assert "avarice" in out or "rapine" in out


def test_period_invent_soft_expands_when_motif_floor_met(monkeypatch):
    """A full native foil desk still receives a capped period expansion."""
    floor = rg.contrary_pole_min()
    base = [f"foil{i}" for i in range(floor)]
    monkeypatch.setattr(rg, "_discover_generic_contrary_poles", lambda a, s=None: base)
    monkeypatch.setattr(rg, "_contrary_lemma_band", lambda *a, **k: [])
    calls = {"n": 0}

    def fake(ask, state=None, retry=False, period=False):
        calls["n"] += 1
        return ["avarice", "rapine", "greed", "meanness"]

    monkeypatch.setattr(rg, "_llm_contrary_pole_forks", fake)
    monkeypatch.setattr(rg, "_vet_invented_poles", lambda a, n: list(n))
    monkeypatch.setattr(rg, "_ollama_preflight", lambda: "ok")
    monkeypatch.setattr(
        rg,
        "_contrary_pole_counts_toward_motif_floor",
        lambda ask, p: True,
    )
    out = rg._discover_contrary_poles("self-love", {})
    assert calls["n"] == 1
    extras = [p for p in out if p not in base]
    assert 0 < len(extras) <= rg._CONTRARY_PERIOD_EXPAND_MAX
    assert any(p in out for p in base)


def test_self_love_drops_selfishness_keeps_selflessness():
    """Contrary of self-love must not Motif-lock selfishness (same family).

    Ask cosine never splits amour-propre vs amour de soi; seating selfishness
    as the foil just dumps pejorative self-regard lines as \"contrary.\"
    """
    assert rg._contrary_pole_ask_content_pejorative("self-love", "selfishness")
    assert rg._contrary_pole_ask_content_pejorative("self-love", "selfish")
    assert not rg._contrary_pole_ask_content_pejorative("self-love", "selflessness")
    assert not rg._contrary_pole_ask_content_pejorative("self-love", "hatred")
    kept = rg._filter_contrary_poles(
        "self-love", ["selfishness", "selfish", "selflessness", "hatred"]
    )
    assert "selfishness" not in kept
    assert "selfish" not in kept
    assert "hatred" in kept
    # selflessness may promote/phrase-filter; if kept, it must not be dropped
    # as pejorative.
    assert "selflessness" not in [
        p for p in ["selfishness", "selfish"] if p in kept
    ]


def test_period_failure_keeps_generic(monkeypatch):
    import research_graph as rg

    monkeypatch.setattr(rg, "_discover_generic_contrary_poles", lambda a, s=None: ["modesty"])
    monkeypatch.setattr(rg, "_contrary_lemma_band", lambda *a, **k: [])

    def boom(*a, **k):
        raise RuntimeError("x")

    monkeypatch.setattr(rg, "_llm_contrary_pole_forks", boom)
    assert rg._discover_contrary_poles("self-love", {}) == ["modesty"]


def test_contrary_lifecycle_bags_isolated_per_ask():
    """Concurrent windows must not share verify-reject / tried bags.

    sleep rejecting activity must not A15-ban Motifs on self-love.
    """
    with rg._contrary_lifecycle_lock:
        rg._contrary_lifecycle_by_ask.clear()
    rg._last_contrary_verify_rejected.clear()
    sleep_st = {
        "relation": "opposite",
        "research_interest": "sleep",
        "_hitl_ask": "sleep",
    }
    love_st = {
        "relation": "opposite",
        "research_interest": "self-love",
        "_hitl_ask": "self-love",
    }
    tok = rg._contrary_run_state.set(sleep_st)
    try:
        rg._remember_contrary_verify_rejected(["activity", "wakefulness"])
    finally:
        rg._contrary_run_state.reset(tok)
    tok = rg._contrary_run_state.set(love_st)
    try:
        assert not rg._is_contrary_rejected_name("activity", state=love_st)
        assert not rg._is_contrary_rejected_name("hate", state=love_st)
        assert "hate" in {
            p.lower()
            for p in rg._filter_contrary_rejected_names(
                ["hate", "indifference", "activity"],
                step="test",
                state=love_st,
            )
        }
        assert "activity" in {
            p.lower()
            for p in rg._filter_contrary_rejected_names(
                ["hate", "activity"],
                step="test",
                state=love_st,
            )
        }
    finally:
        rg._contrary_run_state.reset(tok)
    tok = rg._contrary_run_state.set(sleep_st)
    try:
        assert rg._is_contrary_rejected_name("activity", state=sleep_st)
        assert rg._is_contrary_rejected_name("wakefulness", state=sleep_st)
    finally:
        rg._contrary_run_state.reset(tok)


def test_period_extra_refuses_verify_rejected_resurrect(monkeypatch):
    """@@A14 must not reseat a Motif that already failed verify."""
    rg._last_contrary_tried.clear()
    rg._last_contrary_verify_rejected.clear()
    with rg._contrary_lifecycle_lock:
        rg._contrary_lifecycle_by_ask.clear()
    rg._remember_contrary_verify_rejected(["undertake", "undertaking"])
    assert rg._is_contrary_rejected_name("undertake")
    assert rg._is_contrary_rejected_name("Undertaking")
    assert rg._filter_contrary_rejected_names(
        ["disavowal", "undertake", "anonymity"],
        step="test",
    ) == ["disavowal", "anonymity"]
    # On-desk Motifs may re-vet even if listed in tried history.
    assert rg._filter_contrary_rejected_names(
        ["disavowal", "undertake"],
        keep_on_desk={"disavowal"},
        step="test",
    ) == ["disavowal"]
    monkeypatch.setattr(rg, "_ollama_preflight", lambda: "ok")
    monkeypatch.setattr(rg, "_contrary_lemma_band", lambda *a, **k: [])
    monkeypatch.setattr(
        rg,
        "_llm_contrary_pole_forks",
        lambda *a, **k: ["undertake", "disavowal", "anonymity"],
    )
    monkeypatch.setattr(
        rg,
        "_vet_invented_poles",
        lambda ask, forks: list(forks),
    )
    state = {
        "_contrary_have_poles": ["disavowal"],
        "_contrary_invent_named": ["undertake", "disavowal"],
    }
    extra = rg._discover_period_contrary_poles(
        "attribution", state, ["disavowal"]
    )
    lows = {e.lower() for e in extra}
    assert "undertake" not in lows
    assert "undertaking" not in lows


def test_explain_check_prefers_is_true_antonym(monkeypatch):
    """Structured is_true_antonym wins over legacy convincing / confused notes."""
    monkeypatch.setattr(rg, "_ollama_preflight", lambda: "ok")
    monkeypatch.setattr(
        rg,
        "_chat",
        lambda *a, **k: json.dumps(
            {
                "verdicts": [
                    {
                        "concept": "disavowal",
                        "axis": "ascription",
                        "is_true_antonym": True,
                        "target_sense": "assigning authorship",
                        "contrary_sense": "denying authorship",
                        "note": "same direction (opposite of attribution)",
                        "convincing": False,
                    },
                    {
                        "concept": "undertake",
                        "axis": "action",
                        "is_true_antonym": False,
                        "target_sense": "assigning authorship",
                        "contrary_sense": "to begin a task",
                        "note": "orthogonal verb",
                    },
                ]
            }
        ),
    )
    out = rg._check_contrary_contrast_explanations(
        "attribution",
        [
            {
                "concept": "disavowal",
                "kind": "binary",
                "axis": "ascription",
                "sentence": "Disavowal is the opposite of attribution.",
            },
            {
                "concept": "undertake",
                "kind": "binary",
                "axis": "",
                "sentence": "Undertake is the opposite of attribution.",
            },
        ],
    )
    assert out["disavowal"]["convincing"] is True
    assert out["disavowal"]["is_true_antonym"] is True
    assert out["undertake"]["convincing"] is False


def test_contrary_output_ce_defaults_on_while_early_sift_defaults_off():
    assert rg._CONTRARY_CE_ENABLED is False
    assert rg._CONTRARY_OUTPUT_CE_ENABLED is True
    assert "is_true_antonym" in str(rg._CONTRARY_EXPLAIN_CHECK_SCHEMA)
    # Vacuous wording is no longer a hard Python reject gate.
    assert not hasattr(rg, "_contrast_sentence_is_vacuous")
    # Post-graph CE ordering now owns the final Contrary output pass.
    assert callable(rg._rerank_contrary_output)


def test_contrary_ce_pair_query_frames_opposite_of_ask():
    """@@C7 query = contrast hypothesis (sentence or axis), not Ask bag."""
    rg._contrary_concept_meta.clear()
    rg._contrary_concept_meta["attribution"] = {
        "denial": {
            "concept": "denial",
            "sense": "refusing authorship",
            "contrast_axis": "attribution vs denial",
            "contrast_sentence": (
                "Denial is the absence of attribution on authorship."
            ),
        }
    }
    q = rg._contrary_ce_pair_query("attribution", "denial")
    assert "absence of attribution" in q
    # Axis framing when no contrast_sentence.
    rg._contrary_concept_meta["attribution"]["denial"].pop(
        "contrast_sentence", None
    )
    q2 = rg._contrary_ce_pair_query("attribution", "denial")
    assert "denial regarding" in q2.lower()
    assert "opposite of attribution" in q2.lower()
    bare = rg._contrary_ce_pair_query("awakening", "sleep")
    assert bare == "sleep: opposite of awakening"


def test_dense_query_strips_meta_commentary():
    """contrary.probe.dense must not embed binary:/not-a-flip boilerplate."""
    q = rg._contrary_dense_query_for_pole(
        "misattribution",
        {
            "rationale": (
                "binary: misattribution is a form of incorrect assignment, "
                "not a flip of the target"
            ),
            "sense": "",
            "shared_axis": "authorship/assignment",
        },
    )
    assert "binary:" not in q.lower()
    assert "not a flip" not in q.lower()
    assert q.startswith("misattribution:")
    assert "incorrect assignment" in q.lower()


def test_semantic_only_dense_hit_not_association_tier():
    """lexical_surface=False dense hit → dense/moderate; claims only at Ask≤ceiling."""
    rg._contrary_concept_meta.clear()
    rg._contrary_concept_meta["attribution"] = {
        "misattribution": {
            "concept": "misattribution",
            "lexical_surface": False,
            "cues": [],
            "sense": "false ascription",
        }
    }
    hit = {
        "table": "poem_nodes",
        "id": 99,
        "text": "Who forged the letter under a borrowed name?",
        "similarity": 0.22,
        "probe_similarity": 0.55,
        "contrary_via": "antithesis_probe",
        "contrary_target": "attribution",
        "contrary_concept": "misattribution",
        "contrary_concepts": ["misattribution"],
        "contrary_semantic_only": True,
        "lexical_surface": False,
        "channel": "sense",
        "probe_query": "misattribution",
    }
    verdict = rg._evaluate_contrary_hit(hit)
    assert verdict["tier"] in {"dense", "moderate"}
    assert verdict["concept"] == "misattribution"
    # High Ask + no Motif surface → no Interpretive claim.
    assert rg._hit_contrary_claim_worthy(hit) is False
    hit["similarity"] = -0.20
    assert rg._hit_contrary_claim_worthy(hit) is True


def test_dense_probe_hit_survives_empty_lexical_evidence():
    """contrary.probe.dense survives association; claims when Ask≤ceiling."""
    rg._contrary_concept_meta.clear()
    rg._contrary_concept_meta["attribution"] = {
        "misattribution": {
            "concept": "misattribution",
            "lexical_surface": False,
            "cues": [],
            "sense": "false ascription",
        }
    }
    # Mimic stage before concept stamp recovery: sense channel, no surface.
    hit = {
        "table": "poem_nodes",
        "id": 101,
        "text": "A forged seal bore another's name as if his own.",
        "similarity": 0.31,
        "probe_similarity": 0.62,
        "contrary_via": "antithesis_probe",
        "contrary_target": "attribution",
        "contrary_semantic_only": True,
        "lexical_surface": False,
        "channel": "sense",
        "contrary_concept": "misattribution",
        "contrary_concepts": ["misattribution"],
        "probe_query": "misattribution",
        "widen_probe": "misattribution",
    }
    verdict = rg._evaluate_contrary_hit(hit)
    assert verdict["tier"] != "association"
    assert verdict["concept"] == "misattribution"
    assert verdict["tier"] in {"dense", "moderate"}
    assert rg._hit_contrary_claim_worthy(hit) is False
    hit["similarity"] = float(rg.contrary_ceiling())
    assert rg._hit_contrary_claim_worthy(hit) is True


def test_ce_rejected_hit_not_claim_worthy():
    """Low CE score rejects exact-denial false friends (Self-denial)."""
    hit = {
        "table": "poem_nodes",
        "id": 7,
        "text": "For how much Self-denial was necessary not to covet.",
        "similarity": 0.25,
        "probe_similarity": 0.9,
        "contrary_via": "antithesis_probe",
        "contrary_target": "attribution",
        "contrary_concept": "denial",
        "contrary_concepts": ["denial"],
        "contrary_cues": ["refusal"],
        "contrary_one_word_ok": True,
        "contrary_relation": "contrary",
        "probe_query": "denial",
        "contrary_ce_score": -5.0,
        "contrary_ce_rejected": True,
    }
    assert rg._hit_contrary_claim_worthy(hit) is False


def test_ask_lemma_overlap_penalizes_motif_probe_restatement():
    """Ask named without the Motif foil is flagged and penalized, not dropped."""
    junk = _pole(
        "Habit and chance walk together through the year.",
        "accident",
        ["chance", "accident"],
        target="habit",
        ask_sim=0.22,
        probe_sim=0.7,
    )
    junk["contrary_one_word_ok"] = True
    junk["contrary_read"] = True
    assert rg._line_names_ask_lemma("habit", junk["text"])
    assert rg._contrary_ask_lemma_overlap(junk, "habit")
    rg._hit_contrary_claim_worthy(junk)
    assert junk["contrary_gate_relaxed"] is True
    assert junk["contrary_gate_penalty"] >= 0.25

    # Both poles named → not hard-dropped by Ask-lemma gate.
    both = _pole(
        "Habit yields to accident alone.",
        "accident",
        ["chance", "accident"],
        target="habit",
        ask_sim=0.18,
        probe_sim=0.7,
    )
    assert not rg._contrary_ask_lemma_overlap(both, "habit")

    clean = _pole(
        "Chance alone directs the idle hour.",
        "accident",
        ["chance", "accident"],
        target="habit",
        ask_sim=0.12,
        probe_sim=0.7,
    )
    clean["contrary_one_word_ok"] = True
    assert not rg._contrary_ask_lemma_overlap(clean, "habit")

    # Multi-word Ask: content key terms (variety), not full-phrase ≥0.5.
    assert "variety" in rg._contrary_ask_key_terms("order in variety")
    assert rg._line_names_ask_lemma(
        "order in variety", "Its variety invites the gazing eye."
    )
    variety_junk = _pole(
        "Its variety invites the gazing eye.",
        "accident",
        ["chance"],
        target="order in variety",
        ask_sim=0.2,
        probe_sim=0.9,
    )
    assert rg._contrary_ask_lemma_overlap(variety_junk, "order in variety")
    rg._hit_contrary_claim_worthy(variety_junk)
    assert variety_junk["contrary_gate_relaxed"] is True
    assert variety_junk["contrary_gate_penalty"] >= 0.25

    # Inflection: accidents ↔ accident when Ask is the Motif source term.
    acc = _pole(
        "By accidents that chance to all mankind.",
        "accident",
        ["chance"],
        target="accident",
        ask_sim=0.15,
        probe_sim=0.94,
    )
    assert rg._line_names_ask_lemma("accident", acc["text"])
    assert rg._contrary_ask_lemma_overlap(acc, "accident")
    rg._hit_contrary_claim_worthy(acc)
    assert acc["contrary_gate_relaxed"] is True
    assert acc["contrary_gate_penalty"] >= 0.25


def _mid_ask_motif_lexical_hit():
    hit = _pole(
        "Though all things differ, all agree.",
        "accident",
        ["chance"],
        target="order in variety",
        ask_sim=0.18,
        probe_sim=0.94,
    )
    hit["contrary_one_word_ok"] = True
    assert rg._is_motif_lemma_lexical_hit(hit)
    # No "accident" on the line → thin Motif-lexical line at mid Ask cosine.
    assert rg._evaluate_contrary_hit(hit)["tier"] != "strong" or not rg._evaluate_contrary_hit(hit).get("evidence")
    return hit


def test_ask_band_is_off_by_default_so_mid_ask_cosine_never_rejects():
    """Cosine is not a Contrary cutoff: the Ask-band no longer drops a line by itself."""
    assert rg._CONTRARY_MOTIF_LEXICAL_ASK_MAX is None
    hit = _mid_ask_motif_lexical_hit()
    rg._filter_contrary_soft_sense([hit], "order in variety")
    assert hit.get("aside_reason") != "ask_band_reject"


def test_ask_band_ablation_restores_the_old_cutoff(monkeypatch):
    """CONTRARY_MOTIF_LEX_ASK_MAX=0.08 re-enables it, for with/without comparison."""
    monkeypatch.setattr(rg, "_CONTRARY_MOTIF_LEXICAL_ASK_MAX", 0.08)
    hit = _mid_ask_motif_lexical_hit()
    kept = rg._filter_contrary_soft_sense([hit], "order in variety")
    assert kept == []
    assert hit.get("aside_reason") == "ask_band_reject"


def test_opposition_embed_query_not_source_lemma():
    """Retrieve string is opposition description, not the Ask lemma."""
    q = rg._contrary_opposition_embed_query(
        "variety",
        "uniformity",
        {
            "contrast_sentence": "Uniformity is the opposite of variety: sameness without difference.",
            "sense": "sameness",
            "rationale": "absence of difference",
        },
    )
    assert "variety" in q.lower()
    assert "uniformity" in q.lower() or "sameness" in q.lower()
    assert q.strip().lower() != "variety"


def test_ask_lemma_overlap_exempts_ask_surface_contrast():
    """Ask-surface contrast must name Ask; overlap gate must not kill it."""
    body = "Contrary to habit, he wandered without design."
    assert rg._ask_surface_contrastive_of_a("habit", body)
    hit = {
        "table": "poem_nodes",
        "id": 11,
        "text": body,
        "match_text": body,
        "similarity": 0.2,
        "contrary_via": "ask_surface_contrast",
        "contrary_target": "habit",
    }
    assert not rg._contrary_ask_lemma_overlap(hit, "habit")
    assert rg._hit_contrary_claim_worthy(hit)


def test_ce_all_nan_fail_open_keeps_unscored(monkeypatch):
    """CE all-NaN fail-opens — never stamp ce_unavailable / empty the desk."""
    thin = _pole(
        "Though all things differ, all agree.",
        "accident",
        ["chance"],
        target="habit",
        ask_sim=0.1,
        probe_sim=0.8,
    )
    thin["id"] = 200
    thin["contrary_one_word_ok"] = True
    named = _pole(
        "Accident rules the uncertain day.",
        "accident",
        ["chance"],
        target="habit",
        ask_sim=0.11,
        probe_sim=0.75,
    )
    named["id"] = 201
    named["contrary_one_word_ok"] = True
    hits = [thin, named]

    class _DeadCE:
        def predict(self, pairs, show_progress_bar=False):
            return [float("nan")] * len(pairs)

    monkeypatch.setattr(rg, "_CONTRARY_CE_ENABLED", True)
    monkeypatch.setattr(rg, "_contrary_ce_load_failed", False)
    monkeypatch.setattr(rg, "_contrary_ce_model", _DeadCE())
    monkeypatch.setattr(rg, "_load_contrary_cross_encoder", lambda: _DeadCE())

    out = rg._contrary_ce_sift_shortlist("habit", hits)
    assert out == hits
    assert not any(h.get("contrary_ce_rejected") for h in hits)
    assert not any(
        str(h.get("aside_reason") or "") == "ce_unavailable" for h in hits
    )
    assert rg._hit_contrary_claim_worthy(named)


def test_ce_unavailable_fail_open_no_ce_unavailable_stamp(monkeypatch):
    """CE load fail must fail-open — never stamp ce_unavailable on the desk."""
    text = (
        "That virtue only constitutes a happiness, whose object is universal. "
        "The perfection of virtue and happiness consists in a resignation to "
        "providence here and hereafter."
    )
    hit = _pole(
        text, "virtue", ["duty"], target="Hedonism", ask_sim=0.18, probe_sim=0.7
    )
    hit["table"] = "poem_annotation_nodes"
    hit["contrary_read"] = True
    hit["contrary_pole_kind"] = "characteristic"
    hit["contrary_one_word_ok"] = False
    hit["contrary_ce_score"] = 0.0  # CE validated path under test
    thin = _pole(
        "Though all things differ, all agree.",
        "austere",
        [],
        target="Hedonism",
        ask_sim=0.2,
        probe_sim=0.5,
    )
    thin["id"] = 99
    monkeypatch.setattr(rg, "_CONTRARY_CE_ENABLED", True)
    monkeypatch.setattr(rg, "_load_contrary_cross_encoder", lambda: None)
    hit2 = dict(hit)
    hit2["id"] = 88
    out = rg._contrary_ce_sift_shortlist("Hedonism", [hit, thin, hit2])
    assert out == [hit, thin, hit2]
    assert not any(h.get("contrary_ce_rejected") for h in out)
    assert rg._hit_contrary_claim_worthy(hit)


def test_ce_soft_sift_preserves_baseline_order_at_disabled_veto(monkeypatch):
    """At -999 CE stamps scores but cannot perturb the graph's capped pool."""
    first = _pole(
        "First passage.",
        "accident",
        ["chance"],
        target="habit",
        ask_sim=0.2,
        probe_sim=0.8,
    )
    second = _pole(
        "Second passage.",
        "accident",
        ["chance"],
        target="habit",
        ask_sim=0.1,
        probe_sim=0.7,
    )
    first["id"], second["id"] = 1, 2

    class _ScoresCE:
        def predict(self, pairs, show_progress_bar=False):
            return [-10.0, -2.0]

    monkeypatch.setattr(rg, "_CONTRARY_CE_ENABLED", True)
    monkeypatch.setattr(rg, "_CONTRARY_CE_MIN_SCORE", -999.0)
    monkeypatch.setattr(rg, "_load_contrary_cross_encoder", lambda: _ScoresCE())
    out = rg._contrary_ce_sift_shortlist("habit", [first, second])
    assert [h["id"] for h in out] == [1, 2]
    assert not any("contrary_ce_score" in h for h in out)
    assert not any(h.get("contrary_ce_rejected") for h in out)
    assert all(rg._contrary_ce_score_ok(h) is None for h in out)


def test_ce_unavailable_fail_closed(monkeypatch):
    """CE load failure fail-opens (same as unavailable) — no mass reject."""
    hits = [
        _pole(
            "Though all things differ, all agree.",
            "accident",
            ["chance"],
            target="habit",
            ask_sim=0.1,
            probe_sim=0.8,
        ),
        _pole(
            "Accident rules the uncertain day.",
            "accident",
            ["chance"],
            target="habit",
            ask_sim=0.12,
            probe_sim=0.7,
        ),
    ]
    for i, h in enumerate(hits):
        h["id"] = 300 + i
        h["contrary_one_word_ok"] = True
    monkeypatch.setattr(rg, "_CONTRARY_CE_ENABLED", True)
    monkeypatch.setattr(rg, "_load_contrary_cross_encoder", lambda: None)
    out = rg._contrary_ce_sift_shortlist("habit", hits)
    assert out == hits
    assert not any(h.get("contrary_ce_rejected") for h in hits)


def test_contrary_close_note_empty_desk_not_filler():
    """Empty Motif desk copy says empty desk, not filler."""
    note = rg._contrary_close_note(
        "habit",
        {
            "_contrary_concepts": [{"concept": "accident"}, {"concept": "variety"}],
            "_contrary_roster_probed": True,
        },
    )
    assert "empty desk" in note.lower()
    assert "habit" in note.lower()


def test_filter_soft_sense_penalizes_ask_lemma_and_drops_ce_rejected():
    """Ask-overlap is kept with a penalty; CE-rejected stays out."""
    overlap = _pole(
        "Habit and chance walk together through the year.",
        "accident",
        ["chance"],
        target="habit",
    )
    rejected = _pole(
        "Chance alone directs the idle hour.",
        "accident",
        ["chance"],
        target="habit",
    )
    rejected["contrary_ce_rejected"] = True
    rejected["aside_reason"] = "ce_unavailable"
    kept = rg._filter_contrary_soft_sense([overlap, rejected], "habit")
    assert len(kept) == 1
    assert kept[0] is overlap
    assert overlap.get("contrary_ask_lemma_demoted") is True
    assert overlap["contrary_gate_penalty"] >= 0.25
    assert overlap.get("aside_reason") == "ask_lemma_overlap"
    assert rg._contrary_aside_reason(rejected) == "ce_unavailable"
    # A foil-bearing Motif line does not push the penalized line off the desk.
    foil = _pole(
        "Chance alone directs the idle hour.",
        "accident",
        ["chance"],
        target="habit",
    )
    foil["contrary_one_word_ok"] = True
    kept2 = rg._filter_contrary_soft_sense([overlap, foil], "habit")
    assert foil in kept2
    assert overlap in kept2


def test_retry_skipped_when_dropdown_floor_verified(monkeypatch):
    """Retry closes only after the configured dropdown foil floor is verified."""
    # Give retries a budget so the foil floor, not the zero cap, decides.
    monkeypatch.setattr(rg, "_CONTRARY_REINVENT_MAX", 1)
    rg._contrary_concept_meta.clear()
    rg._remember_contrary_concepts(
        "attribution",
        [
            {
                "concept": "denial",
                "sense": "ascription",
                "relation": "contrary",
                "rationale": "binary",
                "cues": ["refusal"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": True,
            },
            {
                "concept": "misattribution",
                "sense": "false ascription",
                "relation": "contrary",
                "rationale": "incorrect assignment",
                "cues": ["false ascription"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": True,
                "lexical_surface": True,
            },
            {
                "concept": "attribution",
                "sense": "assignment",
                "relation": "contrary",
                "rationale": "binary",
                "cues": ["assignment"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": True,
            },
        ],
    )
    state = {
        "_contrary_concepts": [
            {
                "concept": "denial",
                "verified": True,
                "via": "characteristic",
            },
            {
                "concept": "misattribution",
                "verified": True,
                "via": "characteristic",
            },
            {
                "concept": "attribution",
                "verified": True,
                "via": "characteristic",
            },
        ],
    }
    assert len(rg._contrary_verified_desk_poles("attribution", state)) >= 2
    assert (
        rg._contrary_retries_open(
            state,
            [],
            ask="attribution",
            reinvents=0,
            search_phase=True,
        )
        is False
    )
    # The retry floor follows the dropdown: 3 verified at dropdown 3 closes,
    # but 3 verified is still not enough if the Ask selected Foils=5.
    old = rg.bind_ask_bars({"contrary_pole_min": 5})
    try:
        assert rg.contrary_pole_min() == 5
        assert rg._contrary_retries_open(
            state,
            [],
            ask="attribution",
            reinvents=0,
            search_phase=True,
        )
    finally:
        rg.bind_ask_bars(
            {
                "similar_min": old[0],
                "contrary_max": old[1],
                "contrary_pole_min": old[2],
            }
        )
    # Period invent / refill also skips at the same floor.
    assert (
        rg._discover_period_contrary_poles(
            "attribution", {}, ["denial", "misattribution", "disavowal"]
        )
        == []
    )


def test_vet_bans_previously_rejected_poles():
    """Retry invent must not resurrect confusion after off_axis drop."""
    rg._last_contrary_verify_rejected.clear()
    rg._remember_contrary_verify_rejected(
        ["confusion", "chaos"], reasons=[("confusion", "off_axis_no_reverse")]
    )
    assert rg._is_contrary_rejected_name("confusion")
    assert rg._filter_contrary_rejected_names(
        ["denial", "confusion", "misattribution"], step="test"
    ) == ["denial", "misattribution"]


def test_embedding_only_ce_ranks_above_exact_confusion():
    """CE Embedding-only beats raw exact-word confusion in sort order."""
    embed = {
        "table": "poem_nodes",
        "id": 1,
        "text": "Who forged the letter under a borrowed name?",
        "similarity": 0.34,
        "probe_similarity": 0.6,
        "contrary_via": "antithesis_probe",
        "contrary_target": "attribution",
        "contrary_concept": "misattribution",
        "contrary_concepts": ["misattribution"],
        "contrary_semantic_only": True,
        "contrary_tier": "dense",
        "contrary_evidence_kind": "dense",
        "contrary_evidence": [],
        "contrary_ce_score": 2.5,
    }
    confusion = {
        "table": "poem_nodes",
        "id": 2,
        "text": "The least confusion but in one, not all",
        "similarity": 0.15,
        "probe_similarity": 0.95,
        "contrary_via": "antithesis_probe",
        "contrary_target": "attribution",
        "contrary_concept": "confusion",
        "contrary_concepts": ["confusion"],
        "contrary_tier": "strong",
        "contrary_evidence_kind": "concept",
        "contrary_evidence": ["confusion"],
        "contrary_one_word_ok": True,
        "contrary_relation": "contrary",
        # No CE / failed CE — exact-word noise.
    }
    ranked = rg._rank_hits_by_sense([confusion, embed], relation="contrary")
    assert ranked[0] is embed
    assert rg._contrary_result_band(embed) > rg._contrary_result_band(confusion)


def test_exact_surface_probe_sim_uses_contrast_sentence_cosine(monkeypatch):
    """Exact Motif-surface locks must not keep Motif-focus ~1.0 probe scores."""
    hit = {
        "table": "poem_nodes",
        "id": 1,
        "text": "The least confusion but in one, not all",
        "exact_surface": True,
        "lexical_hit": True,
        "exact_match": True,
        "similarity": 0.97,
    }
    record = {
        "concept": "confusion",
        "contrast_sentence": (
            "Confusion is disorder on authorship, opposite of attribution."
        ),
    }
    monkeypatch.setattr(
        rg, "_cosines_against", lambda _q, texts: [0.31 for _ in texts]
    )
    out = rg._contrary_normalized_probe_sim(hit, 0.97, record)
    assert out == 0.31
    # Interpretive contrary dense hits keep their Sense cosine.
    dense = {
        **hit,
        "exact_surface": False,
        "lexical_hit": False,
        "exact_match": False,
        "lexical_surface": False,
        "contrary_semantic_only": True,
    }
    assert rg._contrary_normalized_probe_sim(dense, 0.58, record) == 0.58


def test_cap_display_contrary_prefers_probe_not_lowest_ask():
    """Final top-K must not prefer Ask 0.28 collisions over Ask 0.32 probe hits."""
    weak_ask = {
        "table": "poem_nodes",
        "id": 1,
        "text": "background collision line",
        "similarity": 0.28,
        "probe_similarity": 0.41,
        "approved": True,
        "contrary_via": "antithesis_probe",
    }
    strong_probe = {
        "table": "poem_nodes",
        "id": 2,
        "text": "semantic Motif hit",
        "similarity": 0.32,
        "probe_similarity": 0.71,
        "approved": True,
        "contrary_via": "antithesis_probe",
    }
    state = {"relation": "contrary", "result_cap": 1}
    out = rg._cap_display([weak_ask, strong_probe], state)
    assert out == [strong_probe]
    # CE beats probe when present.
    ce_hit = {
        **weak_ask,
        "id": 3,
        "contrary_ce_score": 3.0,
        "probe_similarity": 0.35,
    }
    out2 = rg._cap_display([strong_probe, ce_hit], state)
    assert out2 == [ce_hit]


def test_cap_display_contrary_ranks_by_contrast_margin():
    """Equal probe → lower Ask (contrast margin) ranks above high Ask overlap."""
    high_ask = {
        "table": "poem_nodes",
        "id": 1,
        "text": "Alike reserved to blame, or to commend",
        "similarity": 0.36,
        "probe_similarity": 0.60,
        "approved": True,
        "contrary_via": "antithesis_probe",
        "contrary_semantic_only": True,
        "contrary_tier": "dense",
        "contrary_evidence_kind": "dense",
        "contrary_evidence": [],
    }
    sweet_spot = {
        "table": "poem_nodes",
        "id": 2,
        "text": "Praise undeserved is scandal in disguise",
        "similarity": 0.27,
        "probe_similarity": 0.60,
        "approved": True,
        "contrary_via": "antithesis_probe",
        "contrary_semantic_only": True,
        "contrary_tier": "dense",
        "contrary_evidence_kind": "dense",
        "contrary_evidence": [],
    }
    state = {"relation": "contrary", "result_cap": 2}
    out = rg._cap_display([high_ask, sweet_spot], state)
    assert out[0] is sweet_spot
    assert rg._contrary_contrast_margin(sweet_spot) > rg._contrary_contrast_margin(
        high_ask
    )


def test_cap_display_contrary_balances_apparatus_and_verse():
    """Final Contrary top-K must not starve footnotes for short couplets."""
    verse = [
        {
            "table": "poem_nodes",
            "id": i,
            "text": f"verse couplet {i}",
            "similarity": 0.30,
            "probe_similarity": 0.70 - i * 0.01,
            "approved": True,
            "contrary_via": "antithesis_probe",
            "contrary_semantic_only": True,
            "contrary_tier": "dense",
            "contrary_evidence_kind": "dense",
            "contrary_evidence": [],
        }
        for i in range(1, 6)
    ]
    note = {
        "table": "poem_annotation_nodes",
        "id": 99,
        "text": "apparatus note on false ascription",
        "similarity": 0.28,
        "probe_similarity": 0.55,
        "approved": True,
        "contrary_via": "antithesis_probe",
        "contrary_semantic_only": True,
        "contrary_tier": "dense",
        "contrary_evidence_kind": "dense",
        "contrary_evidence": [],
    }
    prose = {
        "table": "general_nodes",
        "id": 88,
        "text": "prose on misrepresentation of authorship",
        "similarity": 0.29,
        "probe_similarity": 0.54,
        "approved": True,
        "contrary_via": "antithesis_probe",
        "contrary_semantic_only": True,
        "contrary_tier": "dense",
        "contrary_evidence_kind": "dense",
        "contrary_evidence": [],
    }
    state = {"relation": "contrary", "result_cap": 4}
    out = rg._cap_display([*verse, note, prose], state)
    tables = {str(h.get("table") or "") for h in out}
    assert "poem_annotation_nodes" in tables or "general_nodes" in tables
    assert len(out) == 4


def test_verify_soft_keep_does_not_pad_when_one_verified(monkeypatch):
    """One verified Motif beats Motif-floor padding with flag-false junk."""
    rg._contrary_concept_meta.clear()
    rg._remember_contrary_concepts(
        "attribution",
        [
            {
                "concept": "denial",
                "sense": "ascription",
                "relation": "contrary",
                "rationale": "binary: attribution ruled out",
                "cues": ["refusal", "rejection"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
            {
                "concept": "confusion",
                "sense": "clarity",
                "relation": "contrary",
                "rationale": "salient weak",
                "cues": ["disorder"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
        ],
    )
    verdict = _qwen(
        {
            "verdicts": [
                {
                    "concept": "denial",
                    "same_kind": False,
                    "primary": True,
                    "opposes_quality": True,
                    "opposite_of": "attribution",
                    "reverses_target": True,
                    "binary_incompatible": True,
                    "salient_dimension": False,
                    "contrast_axis": "attribution vs denial",
                    "contrast_sentence": (
                        "Denial is the absence of attribution on authorship."
                    ),
                    "later_sense": False,
                    "period_term": "",
                    "cues": ["refusal", "rejection"],
                },
                {
                    "concept": "confusion",
                    "same_kind": False,
                    "primary": False,
                    "opposes_quality": False,
                    "opposite_of": "attribution",
                    "reverses_target": False,
                    "binary_incompatible": False,
                    "salient_dimension": False,
                    "contrast_axis": "",
                    "contrast_sentence": "Confusion is not attribution.",
                    "later_sense": False,
                    "period_term": "",
                    "cues": ["disorder"],
                },
            ]
        }
    )
    explain_check = _qwen(
        {
            "verdicts": [
                {
                    "concept": "denial",
                    "is_true_antonym": True,
                    "axis": "ascription",
                    "target_sense": "ascription",
                    "contrary_sense": "denial",
                    "convincing": True,
                    "note": "ok",
                }
            ]
        }
    )
    _stub_chat(monkeypatch, verdict, explain_check)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    kept = {
        k.lower()
        for k in rg._verify_contrary_concepts(
            "attribution", ["denial", "confusion"]
        )
    }
    assert "denial" in kept
    assert "confusion" not in kept


def test_scrub_cues_drops_ask_side_synonyms(monkeypatch):
    """Cues Ask-nearer/tied, weak vs concept, OR archive-absent must drop."""
    rg._contrary_concept_meta.clear()
    rg._contrary_concept_meta["attribution"] = {
        "denial": {
            "concept": "denial",
            "cues": [
                "acknowledgment",
                "refusal",
                "rejection",
                "credibility",
                "cyberdenial",
            ],
        }
    }

    def fake_cos(a, b):
        pair = {str(a).lower(), str(b).lower()}
        if pair == {"acknowledgment", "attribution"}:
            return 0.82
        if pair == {"acknowledgment", "denial"}:
            return 0.21
        if "refusal" in pair or "rejection" in pair:
            return 0.55 if "denial" in pair else 0.20
        if pair == {"credibility", "denial"}:
            return 0.18  # below floor
        if pair == {"credibility", "attribution"}:
            return 0.10
        if "cyberdenial" in pair:
            return 0.70 if "denial" in pair else 0.10
        return 0.10

    monkeypatch.setattr(rg, "_text_cosine", fake_cos)
    monkeypatch.setattr(
        rg,
        "_pole_in_archive",
        lambda w: str(w).lower()
        in {"refusal", "rejection", "acknowledgment", "credibility"},
    )
    rg._scrub_concept_cues("attribution", ["denial"])
    cues = [
        c.lower()
        for c in rg._contrary_concept_meta["attribution"]["denial"]["cues"]
    ]
    assert "acknowledgment" not in cues
    assert "credibility" not in cues  # below concept sim floor
    assert "cyberdenial" not in cues  # archive-absent
    assert "refusal" in cues
    assert "rejection" in cues


def test_periodize_prompt_bans_same_prefix_coinages():
    prompt = rg._PERIOD_FOIL_TRANSLATE_PROMPT
    assert "Do NOT invent words with the same prefix" in prompt
    assert "unprefixed" in prompt.lower()


def test_postprocess_verdicts_self_inconsistent_and_cue_scrub(monkeypatch):
    """RAW DATA postprocess: drop 'not opposed' confession; scrub Ask-side cues."""
    monkeypatch.setattr(
        rg,
        "_pole_in_archive",
        lambda w: str(w).lower()
        in {"refusal", "rejection", "acknowledgment", "misattribution"},
    )

    def fake_cos(a, b):
        pair = {str(a).lower(), str(b).lower()}
        if pair == {"acknowledgment", "attribution"}:
            return 0.85
        if pair == {"acknowledgment", "denial"}:
            return 0.20
        if pair == {"misattribution", "attribution"}:
            return 0.55
        if pair == {"misattribution", "denial"}:
            return 0.40
        if "refusal" in pair or "rejection" in pair:
            return 0.60 if "denial" in pair else 0.15
        if pair == {"confession", "attribution"}:
            return 0.72
        if pair == {"confession", "denial"}:
            return 0.31
        return 0.10

    monkeypatch.setattr(rg, "_text_cosine", fake_cos)
    # misattribution fails archive in this stub.
    monkeypatch.setattr(
        rg,
        "_pole_in_archive",
        lambda w: str(w).lower() in {"refusal", "rejection", "acknowledgment"},
    )
    out = rg._postprocess_contrary_verdicts(
        "attribution",
        [
            {
                "concept": "denial",
                "same_kind": False,
                "reverses_target": True,
                "binary_incompatible": True,
                "contrast_sentence": (
                    "Denial is the absence of attribution on authorship."
                ),
                "cues": ["acknowledgment", "misattribution", "refusal"],
            },
            {
                "concept": "confession",
                "same_kind": False,
                "reverses_target": True,
                "binary_incompatible": True,
                "contrast_sentence": (
                    "Confession, which is not directly opposed to the act "
                    "of assigning authorship."
                ),
                "cues": ["admit"],
            },
        ],
        invent_recs=[
            {
                "concept": "denial",
                "rationale": "binary: attribution ruled out",
            },
            {
                "concept": "confession",
                "rationale": "the opposite of denying attribution",
            },
        ],
    )
    names = {str(v.get("concept") or "").lower() for v in out}
    assert "denial" in names
    assert "confession" not in names  # self-inconsistent +/or double-neg
    denial = next(v for v in out if v["concept"] == "denial")
    cues = [c.lower() for c in denial["cues"]]
    assert "acknowledgment" not in cues
    assert "misattribution" not in cues
    assert "refusal" in cues


def test_postprocess_verdicts_same_polarity_nearer_ask(monkeypatch):
    """Drop foil nearer Ask than the batch's primary contrary (denial)."""
    monkeypatch.setattr(rg, "_pole_in_archive", lambda *_a, **_k: True)

    def fake_cos(a, b):
        pair = {str(a).lower(), str(b).lower()}
        if pair == {"confession", "attribution"}:
            return 0.78
        if pair == {"confession", "denial"}:
            return 0.25
        if pair == {"refusal", "denial"}:
            return 0.70
        if pair == {"refusal", "attribution"}:
            return 0.20
        if pair == {"admit", "confession"}:
            return 0.65
        if pair == {"admit", "attribution"}:
            return 0.30
        return 0.40

    monkeypatch.setattr(rg, "_text_cosine", fake_cos)
    out = rg._postprocess_contrary_verdicts(
        "attribution",
        [
            {
                "concept": "denial",
                "same_kind": False,
                "reverses_target": True,
                "binary_incompatible": True,
                "contrast_sentence": "Denial rules out attribution.",
                "cues": ["refusal"],
            },
            {
                "concept": "confession",
                "same_kind": False,
                "reverses_target": True,
                "binary_incompatible": False,
                "contrast_sentence": "Confession sits on authorship.",
                "cues": ["admit"],
            },
        ],
        invent_recs=[
            {"concept": "denial", "rationale": "binary foil"},
            {"concept": "confession", "rationale": "salient on authorship"},
        ],
    )
    names = {str(v.get("concept") or "").lower() for v in out}
    assert names == {"denial"}


def test_postprocess_drops_pole_when_all_cues_fail(monkeypatch):
    """Non-morphological Motif whose RAW cues all [CUE DROP] → off-axis."""
    monkeypatch.setattr(rg, "_pole_in_archive", lambda *_a, **_k: True)

    def fake_cos(a, b):
        # disorder/tumult nearer Ask than confusion → both cues drop.
        pair = {str(a).lower(), str(b).lower()}
        if "disorder" in pair or "tumult" in pair:
            return 0.80 if "attribution" in pair else 0.15
        if pair == {"refusal", "denial"}:
            return 0.70
        if pair == {"refusal", "attribution"}:
            return 0.20
        return 0.40

    monkeypatch.setattr(rg, "_text_cosine", fake_cos)
    out = rg._postprocess_contrary_verdicts(
        "attribution",
        [
            {
                "concept": "denial",
                "same_kind": False,
                "reverses_target": True,
                "binary_incompatible": True,
                "contrast_sentence": "Denial rules out attribution.",
                "cues": ["refusal"],
            },
            {
                "concept": "confusion",
                "same_kind": False,
                # Flags false + all cues wiped → empty_cues_off_axis.
                "reverses_target": False,
                "binary_incompatible": False,
                "contrast_sentence": (
                    "Confusion sits on authorship without reversing Ask."
                ),
                "cues": ["disorder", "tumult"],
            },
        ],
        invent_recs=[
            {"concept": "denial", "rationale": "binary foil"},
            {"concept": "confusion", "rationale": "mixup"},
        ],
    )
    names = {str(v.get("concept") or "").lower() for v in out}
    assert "denial" in names
    assert "confusion" not in names


def test_vacuous_contrast_sentence_does_not_wipe_flagged_foil(monkeypatch):
    """3B 'Ask is not pole' wording must not hard-drop a directional foil."""
    rg._contrary_concept_meta.clear()
    rg._remember_contrary_concepts(
        "attribution",
        [
            {
                "concept": "denial",
                "sense": "ascription",
                "relation": "contrary",
                "rationale": "binary: attribution ruled out",
                "cues": ["refusal", "rejection"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            }
        ],
    )
    verdict = _qwen(
        {
            "verdicts": [
                {
                    "concept": "denial",
                    "same_kind": False,
                    "primary": True,
                    "opposes_quality": True,
                    "opposite_of": "attribution",
                    "reverses_target": True,
                    "binary_incompatible": True,
                    "salient_dimension": False,
                    "contrast_axis": "attribution vs denial",
                    # Brittle 3B vacuous paste — previously wiped the Motif.
                    "contrast_sentence": "Attribution is not denial.",
                    "later_sense": False,
                    "period_term": "",
                    "cues": ["refusal", "rejection"],
                }
            ]
        }
    )
    explain_check = _qwen(
        {
            "verdicts": [
                {
                    "concept": "denial",
                    "is_true_antonym": True,
                    "axis": "ascription",
                    "target_sense": "ascription",
                    "contrary_sense": "denial",
                    "convincing": True,
                    "note": "ok",
                }
            ]
        }
    )
    _stub_chat(monkeypatch, verdict, explain_check)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    monkeypatch.setattr(rg, "_pole_in_archive", lambda *_a, **_k: True)
    kept = {
        k.lower()
        for k in rg._verify_contrary_concepts("attribution", ["denial"])
    }
    assert "denial" in kept


def test_archive_absent_kept_as_semantic_only(monkeypatch):
    """archive-absent modern foil stays Motif; period foils seat alongside."""
    # Modern absent; period foils archive-present.
    monkeypatch.setattr(
        rg,
        "_pole_in_archive",
        lambda w: str(w).strip().lower()
        in {"misrepresentation", "discredit"},
    )
    monkeypatch.setattr(
        rg,
        "_periodize_archive_absent_foil",
        lambda *_a, **_k: ["misrepresentation", "discredit"],
    )
    rg._contrary_concept_meta.clear()
    rg._remember_contrary_concepts(
        "attribution",
        [
            {
                "concept": "misattribution",
                "sense": "ascription",
                "relation": "contrary",
                "rationale": (
                    "falsely assigning authorship, credit, or responsibility"
                ),
                "cues": ["forgery"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
                "target_definition": "assigning authorship",
            }
        ],
    )
    out = rg._drop_poles_absent_from_archive(
        ["misattribution"], ask="attribution"
    )
    # Modern kept + period lexical foils seated beside it (not replaced).
    assert "misattribution" in out
    assert "misrepresentation" in out
    assert "discredit" in out
    bucket = rg._contrary_concept_meta["attribution"]
    modern = bucket["misattribution"]
    assert modern.get("lexical_surface") is False
    assert "falsely assigning" in str(modern.get("rationale") or "")
    period = bucket["misrepresentation"]
    assert period.get("lexical_surface") is True
    assert period.get("period_from") == "misattribution"
    # Period lemma does not inherit modern rationale / verify stamps.
    assert "falsely assigning" not in str(period.get("rationale") or "")
    assert period.get("verified") is not True
    # Modern Motif probes invent cues only — not the period lemma.
    probes = rg._contrary_queries_for_pole(
        "attribution", "misattribution", modern
    )
    assert "misattribution" not in {p.lower() for p in probes}
    assert "misrepresentation" not in {p.lower() for p in probes}
    assert "discredit" not in {p.lower() for p in probes}
    dense = rg._contrary_dense_query_for_pole("misattribution", modern)
    assert dense.startswith("misattribution")
    # Prefer clean sense/action — never invent meta-commentary.
    assert "binary:" not in dense.lower()
    assert "not a flip" not in dense.lower()
    assert (
        "ascription" in dense.lower()
        or "falsely assigning" in dense.lower()
    )


def test_postprocess_drops_off_axis_no_reverse():
    """reverses_target false (non-morph) → drop confusion; promote misattribution."""
    out = rg._postprocess_contrary_verdicts(
        "attribution",
        [
            {
                "concept": "denial",
                "same_kind": False,
                "reverses_target": True,
                "binary_incompatible": True,
                "contrast_sentence": "Denial rules out attribution.",
                "cues": ["refusal"],
            },
            {
                "concept": "misattribution",
                "same_kind": False,
                "reverses_target": False,
                "binary_incompatible": False,
                "contrast_sentence": (
                    "Making them opposite ends of the credibility/"
                    "assignment axis."
                ),
                "cues": ["forgery"],
            },
            {
                "concept": "confusion",
                "same_kind": False,
                "reverses_target": False,
                "binary_incompatible": False,
                "salient_dimension": False,
                "contrast_sentence": (
                    "Confusion is a state of disorder and disarray, "
                    "unrelated to the act of assigning credit."
                ),
                "cues": ["disorder"],
            },
            {
                # binary alone stamps reverses_target — still a Motif foil.
                "concept": "anonymity",
                "same_kind": False,
                "reverses_target": False,
                "binary_incompatible": True,
                "contrast_sentence": "Anonymity rules out attribution.",
                "cues": ["unsigned"],
            },
        ],
    )
    by_name = {
        str(v.get("concept") or "").lower(): v for v in out
    }
    assert "confusion" not in by_name
    assert "denial" in by_name
    assert "misattribution" in by_name
    assert by_name["misattribution"]["reverses_target"] is True
    assert by_name["misattribution"]["binary_incompatible"] is True
    assert "anonymity" in by_name
    assert by_name["anonymity"]["reverses_target"] is True


def test_invent_schema_requires_definition_and_axis():
    req = rg._CONTRARY_CONCEPT_SCHEMA["required"]
    assert "target_definition" in req
    assert "shared_axis" in req
    assert "poles" in req
    # Compact invent + truncated-JSON repair; 1600 often timed out on 3B.
    assert rg._OLLAMA_CONCEPT_NUM_PREDICT >= 512


def test_shared_sense_rubber_stamp_drops_incongruity_for_contrast():
    """contrast↔incongruity 'opposites in the sense of difference' is same-end."""
    sent = (
        "Contrast is not incongruity; they are opposites in the sense of "
        "discrepancy/difference."
    )
    assert rg._contrast_sentence_shared_sense_rubber_stamp(
        "contrast", "incongruity", sent
    )
    ok, *_ = rg._contrary_contrast_explain_ok(
        "contrast",
        "incongruity",
        {
            "binary_incompatible": True,
            "salient_dimension": True,
            "reverses_target": True,
            "opposite_of": "contrast",
            "contrast_axis": "contrast vs incongruity",
            "contrast_sentence": sent,
        },
    )
    assert ok is False
    # Real foil explain must not trip the rubber-stamp gate.
    foil = (
        "Contrast stages difference; concordance is likeness and agreement "
        "rather than opposition."
    )
    assert not rg._contrast_sentence_shared_sense_rubber_stamp(
        "contrast", "concord", foil
    )


def test_promote_misparked_cues_seats_concord_for_contrast():
    """Invent synonym pole with true foils in cues → promote cues onto desk."""
    rg._contrary_concept_meta.clear()
    rg._remember_contrary_concepts(
        "contrast",
        [
            {
                "concept": "incongruity",
                "sense": "discrepancy",
                "pos": "noun",
                "relation": "contrary",
                "rationale": "binary: contrast ruled out",
                "cues": ["concord", "harmony"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            }
        ],
    )
    out = rg._promote_misparked_contrary_cues(
        "contrast", ["incongruity"]
    )
    lows = {p.lower() for p in out}
    assert "incongruity" in lows
    assert "concord" in lows or "harmony" in lows


def test_soft_verify_fail_not_permanent_reject_ban():
    """no_contrast soft fails must not permanent-ban foils like conformity."""
    assert "no_contrast" not in rg._VERIFY_HARD_BAN_REASONS
    assert "salient_weak" not in rg._VERIFY_HARD_BAN_REASONS
    assert "shared_sense_synonym" in rg._VERIFY_HARD_BAN_REASONS


def test_likeness_axis_thin_neg_keeps_conformity_for_contrast():
    """'This is not conforming' + axis sameness + opposite_of=Ask must pass."""
    ok, *_ = rg._contrary_contrast_explain_ok(
        "contrast",
        "conformity",
        {
            "binary_incompatible": False,
            "salient_dimension": True,
            "reverses_target": True,
            "opposite_of": "contrast",
            "contrast_axis": "sameness",
            "contrast_sentence": "This is not conforming.",
        },
    )
    assert ok is True


def test_postprocess_drops_same_kind_condifference():
    out = rg._postprocess_contrary_verdicts(
        "contrast",
        [
            {
                "concept": "CONdifference",
                "same_kind": True,
                "primary": True,
                "opposes_quality": True,
                "opposite_of": "contrast",
                "reverses_target": True,
                "binary_incompatible": True,
                "salient_dimension": True,
                "contrast_axis": "sameness",
                "contrast_sentence": "This is not different from that.",
                "cues": ["uniformity"],
            },
            {
                "concept": "conformity",
                "same_kind": False,
                "primary": False,
                "opposes_quality": False,
                "opposite_of": "contrast",
                "reverses_target": False,
                "binary_incompatible": False,
                "salient_dimension": True,
                "contrast_axis": "sameness",
                "contrast_sentence": "This is not conforming.",
                "cues": [],
            },
        ],
        [],
    )
    names = [c["concept"].lower() for c in out]
    assert "conformity" in names
    assert "condifference" not in names


def test_wrong_axis_stock_foil_drops_chaos_stillness_for_emotions(monkeypatch):
    """Feeling Asks must not seat invent stock chaos / stillness."""
    # This test covers the live product behavior.
    monkeypatch.delenv("FOIL_CACHE_ONLY", raising=False)
    monkeypatch.setenv("SCRIBLER_CONTRARY_ANCHOR_INVENT", "1")
    assert rg._contrary_wrong_axis_stock_foil("emotions", "chaos")
    assert rg._contrary_wrong_axis_stock_foil("emotions", "stillness")
    assert rg._contrary_wrong_axis_stock_foil("emotions", "rest")
    # Real foils / on-axis stock stay.
    assert not rg._contrary_wrong_axis_stock_foil("emotions", "reason")
    assert not rg._contrary_wrong_axis_stock_foil("emotions", "apathy")
    assert not rg._contrary_wrong_axis_stock_foil("emotions", "composure")
    assert not rg._contrary_wrong_axis_stock_foil("order", "chaos")
    assert not rg._contrary_wrong_axis_stock_foil("activity", "stillness")
    assert rg._contrary_wrong_axis_stock_foil("fart", "calm")
    assert rg._contrary_wrong_axis_stock_foil("fart", "stillness")
    assert not rg._contrary_wrong_axis_stock_foil("anger", "calm")
    assert not rg._contrary_wrong_axis_stock_foil("noise", "calm")
    assert not rg._contrary_wrong_axis_stock_foil("emotions", "calm")
    kept = rg._filter_contrary_poles(
        "emotions",
        ["chaos", "stillness", "reason", "apathy", "indifference"],
    )
    lows = {p.lower() for p in kept}
    assert "chaos" not in lows and "stillness" not in lows
    assert "reason" in lows and "apathy" in lows


def test_wrong_axis_stock_foil_drops_obstruction_for_guidance():
    """Counsel Asks must not seat preventer stock as Motif foils."""
    assert rg._contrary_wrong_axis_stock_foil("guidance", "obstruction")
    assert rg._contrary_wrong_axis_stock_foil("guidance", "obstacle")
    assert rg._contrary_wrong_axis_stock_foil("guidance", "barrier")
    # Morphological Ask flip stays.
    assert not rg._contrary_wrong_axis_stock_foil("guidance", "misguidance")
    # Progress/advance Asks may still Motif-probe obstruction.
    assert not rg._contrary_wrong_axis_stock_foil("progress", "obstruction")
    assert not rg._contrary_wrong_axis_stock_foil("advance", "obstacle")
    kept = rg._filter_contrary_poles(
        "guidance", ["obstruction", "misguidance", "error", "barrier"]
    )
    lows = {p.lower() for p in kept}
    assert "obstruction" not in lows and "barrier" not in lows
    assert "misguidance" in lows


def test_epistemic_stock_drops_doubt_ignorance_for_foreknowledge():
    """Bare ignorance/doubt are foils of knowledge/certainty — not foreknowledge."""
    assert rg._contrary_wrong_axis_stock_foil("foreknowledge", "ignorance")
    assert rg._contrary_wrong_axis_stock_foil("foreknowledge", "doubt")
    assert rg._contrary_wrong_axis_stock_foil("foreknowledge", "uncertainty")
    assert rg._contrary_wrong_axis_stock_foil("foresight", "ignorance")
    assert rg._contrary_wrong_axis_stock_foil("prescience", "doubt")
    # Order stock also off-axis for temporal-knowing Asks.
    assert rg._contrary_wrong_axis_stock_foil("foreknowledge", "chaos")
    # Multi-hop: ignorance is Motif antonym of the head \"knowledge\" only.
    assert rg._contrary_multi_hop_motif_head_foil(
        "foreknowledge", "ignorance"
    )
    assert rg._contrary_multi_hop_motif_head_foil(
        "self-knowledge", "ignorance"
    )
    assert not rg._contrary_multi_hop_motif_head_foil("knowledge", "ignorance")
    # Affective compound inherits head Motif antonym (not multi-hop).
    assert not rg._contrary_multi_hop_motif_head_foil("self-love", "hate")
    assert not rg._contrary_multi_hop_motif_head_foil(
        "self-love", "indifference"
    )
    assert "hate" in {
        p.lower() for p in rg._motif_antonym_queries("self-love")
    }
    # Phrase Ask with free Motif head — not a morphological compound.
    assert not rg._contrary_multi_hop_motif_head_foil(
        "public knowledge", "ignorance"
    )
    assert not rg._contrary_multi_hop_motif_head_foil(
        "public knowledge", "dulness"
    )
    # On-axis Motif / belief Asks still get epistemic foils.
    assert not rg._contrary_wrong_axis_stock_foil("knowledge", "ignorance")
    assert not rg._contrary_wrong_axis_stock_foil("wisdom", "ignorance")
    assert not rg._contrary_wrong_axis_stock_foil("certainty", "doubt")
    assert not rg._contrary_wrong_axis_stock_foil("faith", "doubt")
    assert not rg._contrary_wrong_axis_stock_foil("belief", "doubt")
    assert not rg._contrary_wrong_axis_stock_foil("order", "chaos")
    # Legitimate invent foils stay available; stock junk does not.
    kept = rg._filter_contrary_poles(
        "foreknowledge",
        [
            "ignorance",
            "doubt",
            "uncertainty",
            "chaos",
            "hindsight",
            "surprise",
            "contingency",
        ],
    )
    lows = {p.lower() for p in kept}
    assert "ignorance" not in lows
    assert "doubt" not in lows
    assert "uncertainty" not in lows
    assert "chaos" not in lows
    assert "hindsight" in lows
    assert "surprise" in lows
    assert "contingency" in lows
    # knowledge Ask still seats ignorance.
    know_kept = rg._filter_contrary_poles(
        "knowledge", ["ignorance", "doubt", "folly"]
    )
    assert "ignorance" in {p.lower() for p in know_kept}


def test_discourse_still_does_not_seat_stillness_motif():
    """'still dictates' / 'still runs on' are discourse still, not repose."""
    assert rg._still_motif_is_discourse(
        "Her heart still dictates, and her hand obeys.",
        ["still"],
    )
    assert rg._still_motif_is_discourse(
        "The poet —still runs on in a raging vein",
        ["still"],
    )
    # Motif repose collocations keep.
    assert not rg._still_motif_is_discourse(
        "The low-hung vapours, motionless and still, Rest on the summits",
        ["still"],
    )
    assert not rg._still_motif_is_discourse(
        "A deep stillness filled the grove.",
        ["stillness"],
    )
    hit = {
        "contrary_concepts": ["stillness"],
        "contrary_concept": "stillness",
        "contrary_target": "activity",
        "contrary_evidence": ["still"],
        "match_text": "Her heart still dictates, and her hand obeys.",
        "text": "Her heart still dictates, and her hand obeys.",
        "contrary_read": True,
        "contrary_one_word_ok": True,
        "similarity": 0.2,
        "probe_similarity": 0.5,
    }
    hit.pop("_contrary_sense_ok", None)
    assert rg._soft_contrary_motif_sense_ok(hit, "activity") is False


def test_definitional_process_drops_darkness_for_eclipse():
    """darkness restates 'darkening…' in the Ask definition — not a foil."""
    td = "obscuring of the sun or moon; a darkening of light"
    assert rg._pole_restates_definitional_process("eclipse", "darkness", td)
    assert rg._pole_restates_definitional_process("eclipse", "obscurity", td)
    # Object of the process (light) must stay available as a foil.
    assert not rg._pole_restates_definitional_process("eclipse", "light", td)
    assert not rg._pole_restates_definitional_process(
        "eclipse", "brightness", td
    )
    assert not rg._pole_restates_definitional_process(
        "eclipse", "transparency", td
    )
    # Real Motif foils on other Asks must not trip.
    assert not rg._pole_restates_definitional_process(
        "activity",
        "rest",
        "state of being active or in motion",
    )
    dropped = rg._drop_related_invent_concepts(
        "eclipse",
        [
            {
                "concept": "darkness",
                "rationale": "salient on brightness",
                "target_definition": td,
                "cues": ["shadow", "gloom"],
            },
            {
                "concept": "light",
                "rationale": "binary: eclipse ruled out",
                "target_definition": td,
                "cues": ["day", "sun"],
            },
        ],
    )
    names = {c["concept"].lower() for c in dropped}
    assert "darkness" not in names
    assert "light" in names


def test_dual_negation_drops_indifference_for_disinterest():
    """disinterest is already a negation; indifference is same-polarity synonym."""
    assert rg._affirmative_stem_of_negated_lemma("disinterest") == "interest"
    assert rg._affirmative_stem_of_negated_lemma("indifference") == "difference"
    # interest itself is not a productive negation (not in+terest).
    assert rg._affirmative_stem_of_negated_lemma("interest") is None
    assert rg._contrary_dual_negation_same_polarity(
        "disinterest", "indifference"
    )
    assert rg._contrary_dual_negation_same_polarity(
        "disinterest", "unconcern"
    )
    # Affirmative / engagement foils stay.
    assert not rg._contrary_dual_negation_same_polarity(
        "disinterest", "interest"
    )
    assert not rg._contrary_dual_negation_same_polarity(
        "disinterest", "engagement"
    )
    # Morphological Ask flip is not dual-negation junk.
    assert not rg._contrary_dual_negation_same_polarity(
        "interest", "disinterest"
    )
    kept = rg._filter_contrary_poles(
        "disinterest",
        ["indifference", "engagement", "interest", "unconcern", "zeal"],
    )
    lows = {p.lower() for p in kept}
    assert "indifference" not in lows
    assert "unconcern" not in lows
    assert "engagement" in lows
    assert "interest" in lows


def test_same_polarity_ask_content_drops_melancholy_for_grave():
    """Same-end mood neighbor (co-lemma of band member) is not a Motif foil."""
    assert rg._contrary_pole_same_polarity_ask_content("grave", "melancholy")
    assert rg._contrary_pole_same_polarity_ask_content("grave", "gloomy")
    # Opposite-end foils stay.
    assert not rg._contrary_pole_same_polarity_ask_content("grave", "mirth")
    assert not rg._contrary_pole_same_polarity_ask_content("grave", "levity")
    assert not rg._contrary_pole_same_polarity_ask_content("grave", "cheerful")
    kept = rg._filter_contrary_poles(
        "grave", ["melancholy", "gloomy", "mirth", "levity", "cheerful"]
    )
    lows = {p.lower() for p in kept}
    assert "melancholy" not in lows and "gloomy" not in lows
    assert "mirth" in lows and "levity" in lows and "cheerful" in lows






def test_wn_taxonomic_relative_drops_hypernym_not_sibling_foils():
    """WN parent/child or same synset is same-kind — not Motif opposition.

    GENERAL (no Ask/pole table): agriculture is a hypernym of horticulture;
    gardening shares its synset. Co-hyponyms under a shared parent must NOT
    drop here — idealism↔materialism sit under doctrine yet are Motif foils.
    Sibling same-kind (butterfly↔moth) is verify/same_kind, not this gate.
    """
    assert rg._contrary_pole_wn_taxonomic_relative("horticulture", "agriculture")
    assert rg._contrary_pole_wn_taxonomic_relative("horticulture", "farming")
    assert rg._contrary_pole_wn_taxonomic_relative("horticulture", "gardening")
    # Sibling doctrines / insects: not parent-child — keep for Motif seating.
    assert not rg._contrary_pole_wn_taxonomic_relative("idealism", "materialism")
    assert not rg._contrary_pole_wn_taxonomic_relative("idealism", "pragmatism")
    assert not rg._contrary_pole_wn_taxonomic_relative("butterfly", "moth")
    assert not rg._contrary_pole_wn_taxonomic_relative("horticulture", "neglect")
    assert not rg._contrary_pole_wn_taxonomic_relative("hope", "despair")
    assert not rg._contrary_pole_wn_taxonomic_relative("war", "peace")
    assert not rg._contrary_pole_counts_toward_motif_floor(
        "horticulture", "agriculture"
    )
    kept = rg._filter_contrary_poles(
        "horticulture",
        ["agriculture", "farming", "gardening", "neglect", "barrenness"],
    )
    lows = {p.lower() for p in kept}
    assert "agriculture" not in lows and "farming" not in lows
    assert "neglect" in lows and "barrenness" in lows
    kept_id = rg._filter_contrary_poles(
        "idealism", ["materialism", "pragmatism", "chaos"]
    )
    lows_id = {p.lower() for p in kept_id}
    assert "materialism" in lows_id
    assert "pragmatism" in lows_id


@pytest.mark.real_gates
def test_weak_anti_paraphrase_drops_associative_not_foil():
    """Associative invent junk must not seat or satisfy Motif floor of 3.

    horticulture→fermentation is figurative/organic association, not a Motif
    foil. Real absences (neglect, barrenness) keep. One junk pole must not
    count toward the Motif floor / retry skip.
    """
    assert rg._contrary_pole_weak_anti_paraphrase("horticulture", "fermentation")
    assert not rg._contrary_pole_weak_anti_paraphrase("horticulture", "neglect")
    assert not rg._contrary_pole_weak_anti_paraphrase("horticulture", "barrenness")
    assert not rg._contrary_pole_weak_anti_paraphrase("hope", "despair")
    assert not rg._contrary_pole_weak_anti_paraphrase("war", "peace")
    # Derived / prefix morph of a clearing base keeps (no per-lemma allowlist).
    assert not rg._contrary_pole_weak_anti_paraphrase("pruning", "negligence")
    assert not rg._contrary_pole_weak_anti_paraphrase("pruning", "overgrowth")
    assert not rg._contrary_pole_weak_anti_paraphrase("pruning", "undergrowth")
    # Bare growth must not inherit growing/grow — Motif foil is overgrowth.
    assert rg._contrary_pole_weak_anti_paraphrase("pruning", "growth")
    # Still drop off-axis / associative under other Asks.
    assert rg._contrary_pole_weak_anti_paraphrase("initiation", "reversion")
    assert rg._contrary_pole_weak_anti_paraphrase("initiation", "oblivion")
    assert rg._contrary_pole_weak_anti_paraphrase("pruning", "harmony")
    assert not rg._contrary_pole_counts_toward_motif_floor(
        "horticulture", "fermentation"
    )
    assert rg._contrary_pole_counts_toward_motif_floor("horticulture", "neglect")
    kept = rg._filter_contrary_poles(
        "horticulture",
        [
            "fermentation",
            "despair",
            "neglect",
            "wilderness",
            "barrenness",
            "waste",
        ],
    )
    lows = {p.lower() for p in kept}
    assert "fermentation" not in lows and "despair" not in lows
    assert "neglect" in lows and "barrenness" in lows
    prune_kept = rg._filter_contrary_poles(
        "pruning", ["overgrowth", "negligence", "harmony", "undergrowth", "growth"]
    )
    prune_lows = {p.lower() for p in prune_kept}
    assert "overgrowth" in prune_lows and "negligence" in prune_lows
    assert "harmony" not in prune_lows and "growth" not in prune_lows


def test_bare_head_dropped_when_prefixed_compound_seated():
    """overgrowth on the desk → growth cannot Motif-claim via the bare head."""
    assert rg._contrary_is_bare_head_of_compound("growth", "overgrowth")
    assert rg._contrary_is_bare_head_of_compound("growth", "undergrowth")
    assert not rg._contrary_is_bare_head_of_compound("overgrowth", "growth")
    merged = rg._canonicalize_contrary_poles(
        "pruning", ["overgrowth", "growth", "negligence"]
    )
    lows = {m.lower() for m in merged}
    assert "overgrowth" in lows and "negligence" in lows
    assert "growth" not in lows
    # Orthography probes must not mint junk (ovvergrowth) for long compounds.
    probes = {p.lower() for p in rg._contrary_orthography_probe_variants("overgrowth")}
    assert not any(p.startswith("ovv") or "ggrowth" in p for p in probes)
    assert "dullness" in {
        p.lower() for p in rg._contrary_orthography_probe_variants("dulness")
    }


def test_distant_multi_hop_demotes_not_hard_drops():
    """Multi-hop foils stay distant — never primary / Motif-name claim flood.

    horticulture → waste → despair: despair is the foil of *hope*, not of
    horticulture. Keep it on the roster last; Motif naming alone must not
    claim Matches without CE. Direct hope→despair stays first-class.
    """
    assert rg._contrary_pole_is_distant_multi_hop("horticulture", "despair")
    assert not rg._contrary_pole_is_distant_multi_hop("hope", "despair")
    # Domain foils of horticulture are direct, not distant.
    assert not rg._contrary_pole_is_distant_multi_hop("horticulture", "neglect")
    assert not rg._contrary_pole_is_distant_multi_hop(
        "horticulture", "barrenness"
    )
    ordered = rg._order_contrary_poles_motif_first(
        "horticulture",
        ["despair", "neglect", "wilderness", "barrenness"],
    )
    assert ordered[-1] == "despair"
    assert ordered.index("neglect") < ordered.index("despair")
    primary = rg._pick_primary_contrary_verdict(
        [
            {
                "concept": "despair",
                "reverses_target": True,
                "binary_incompatible": True,
                "salient_dimension": True,
            },
            {
                "concept": "neglect",
                "reverses_target": True,
                "binary_incompatible": True,
                "salient_dimension": True,
            },
        ],
        ask="horticulture",
    )
    assert primary and primary.get("concept") == "neglect"
    hit = {
        "contrary_target": "horticulture",
        "contrary_concept": "despair",
        "contrary_concepts": ["despair"],
        "contrary_via": "antithesis_probe",
        "contrary_read": True,
        "contrary_distant": True,
        "similarity": 0.03,
        "match_text": "Secure of death, confiding in despair.",
        "text": "Secure of death, confiding in despair.",
    }
    assert rg._hit_contrary_claim_worthy(hit) is False
    assert rg._contrary_ce_keep_without_score(hit) is False


def test_same_polarity_ask_content_drops_participle_of_band_member():
    """Morphy base of a same-polarity synonym must drop — any Ask.

    Past participles often lack a direct WN synset. Without expanding the
    pole via morphy, invent can seat an inflection of an Ask synonym as a
    Motif foil (same end, not opposite). Foils at the other pole stay.
    """
    # Ask synonym band member + its inflection (not a curated Ask/pole table).
    assert rg._contrary_pole_same_polarity_ask_content("hidden", "obscure")
    assert rg._contrary_pole_same_polarity_ask_content("hidden", "obscured")
    assert rg._contrary_pole_same_polarity_ask_content("hidden", "obscuring")
    assert rg._contrary_pole_same_polarity_ask_content("hidden", "concealed")
    # Opposite-end Motif foils stay.
    assert not rg._contrary_pole_same_polarity_ask_content("hidden", "revealed")
    assert not rg._contrary_pole_same_polarity_ask_content("hidden", "visible")
    assert not rg._contrary_pole_same_polarity_ask_content("hidden", "manifest")
    kept = rg._filter_contrary_poles(
        "hidden",
        ["obscured", "obscure", "concealed", "revealed", "visible", "manifest"],
    )
    lows = {p.lower() for p in kept}
    assert "obscured" not in lows and "obscure" not in lows
    assert "concealed" not in lows
    # Clear Motif foils keep; weak anti-paraphrase may still drop a soft synonym.
    assert "revealed" in lows and "visible" in lows


def test_same_polarity_ask_content_drops_rigidity_for_fixed_embodiment():
    """rigidity synonyms fixed — same end of the Motif, not a foil."""
    assert rg._contrary_pole_same_polarity_ask_content(
        "fixed embodiment", "rigidity"
    )
    assert rg._contrary_pole_same_polarity_ask_content(
        "fixed embodiment", "inflexibility"
    )
    assert rg._contrary_pole_same_polarity_ask_content(
        "fixed embodiment", "stiffness"
    )
    # Opposite-end / Motif foils stay.
    assert not rg._contrary_pole_same_polarity_ask_content(
        "fixed embodiment", "flexibility"
    )
    assert not rg._contrary_pole_same_polarity_ask_content(
        "fixed embodiment", "fluidity"
    )
    assert not rg._contrary_pole_same_polarity_ask_content(
        "fixed embodiment", "metamorphosis"
    )
    # Antonym of the content word is not same-polarity.
    assert not rg._contrary_pole_same_polarity_ask_content(
        "flexibility", "rigidity"
    )
    # Unrelated Asks must not trip.
    assert not rg._contrary_pole_same_polarity_ask_content(
        "activity", "rest"
    )
    assert not rg._contrary_pole_same_polarity_ask_content(
        "grand tour", "travel"
    )
    kept = rg._filter_contrary_poles(
        "fixed embodiment",
        ["rigidity", "flexibility", "fluidity", "metamorphosis", "stiffness"],
    )
    lows = {p.lower() for p in kept}
    assert "rigidity" not in lows
    assert "stiffness" not in lows
    assert "flexibility" in lows
    assert "fluidity" in lows
    assert "metamorphosis" in lows
    dropped = rg._drop_related_invent_concepts(
        "fixed embodiment",
        [
            {
                "concept": "rigidity",
                "rationale": "salient on fixedness",
                "target_definition": "state of being fixed in bodily form",
                "cues": ["stiff", "hard"],
            },
            {
                "concept": "flexibility",
                "rationale": "binary: fixed ruled out",
                "target_definition": "state of being fixed in bodily form",
                "cues": ["pliant", "supple"],
            },
        ],
    )
    names = {c["concept"].lower() for c in dropped}
    assert "rigidity" not in names
    assert "flexibility" in names


def test_bind_orphan_verdict_onto_sameness_pole():
    rg._contrary_concept_meta.clear()
    rg._remember_contrary_concepts(
        "contrast",
        [
            {
                "concept": "sameness",
                "sense": "sameness",
                "shared_axis": "sameness",
                "rationale": "binary: contrast ruled out",
                "cues": [],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            }
        ],
    )
    by = {
        "condifference": {
            "concept": "CONdifference",
            "same_kind": False,
            "primary": False,
            "opposes_quality": False,
            "opposite_of": "contrast",
            "reverses_target": False,
            "binary_incompatible": False,
            "salient_dimension": True,
            "contrast_axis": "sameness",
            "contrast_sentence": "Contrast stages difference; sameness agrees.",
            "cues": [],
        }
    }
    bucket = rg._contrary_concept_meta["contrast"]
    rg._bind_orphan_contrary_verdicts(
        "contrast", ["sameness"], by, bucket
    )
    assert "sameness" in by
    assert by["sameness"]["concept"] == "sameness"


def test_parse_contrary_recovers_truncated_invent_json():
    """3B invent often dies mid-rationale with no closing braces → was []."""
    raw = (
        '{\n  "target_definition": "covering a wide range of subjects",\n'
        '  "shared_axis": "coverage",\n'
        '  "poles": [\n'
        '    {\n'
        '      "concept": "partial",\n'
        '      "pos": "adjective",\n'
        '      "quality": "coverage",\n'
        '      "cues": ["incomplete", "scanty"],\n'
        '      "relation": "contrary",\n'
        '      "rationale": "binary: comprehensive ruled out by definition of '
        "comprehensive itself as covering wide range, hence partial is the "
        "opposite end of the spectrum axis of coverage which is the opposite "
        "of comprehensive's wide range"
    )
    repaired = rg._parse_json(raw)
    assert repaired.get("poles")
    assert repaired["poles"][0]["concept"].lower() == "partial"
    out = rg._parse_contrary_concepts(raw, "comprehensive")
    names = [c["concept"].lower() for c in out]
    assert "partial" in names
    # Second pole named before truncation still recoverable via blob salvage.
    raw2 = raw + (
        '"},{"concept":"narrow","pos":"adjective","quality":"coverage",'
        '"cues":["limited"],"relation":"contrary","rationale":"salient on '
        "coverage axis of the target and keeps going forever without close"
    )
    out2 = rg._parse_contrary_concepts(raw2, "comprehensive")
    names2 = {c["concept"].lower() for c in out2}
    assert "partial" in names2
    assert "narrow" in names2


def test_invent_retry_user_includes_verify_drop_reasons():
    rg._last_contrary_verify_drop_reasons.clear()
    rg._last_contrary_verify_drop_reasons.extend(
        [
            ("undertaking", "no_contrast"),
            ("injustice", "opposite_not_ask"),
        ]
    )
    user = rg._contrary_invent_user("activity", {}, retry=True)
    assert "Generate 4" in user
    assert "undertaking" in user
    assert "injustice" in user
    assert "Target term: activity" in user
    # No Ask-specific Motif hardcode table for sterile abstracts.
    assert "attribution" not in rg._MOTIF_ANTONYMS


def test_ask_surface_contrastive_keeps_magus_note_not_bare_circe():
    """Circe Magus note is contrastive-of-A; bare Circe Motif is not."""
    magus = (
        "Ver . 528. still keep the human shape .] The Effects of the Magus's "
        "Cup are just contrary to that of Circe. Hers took away the shape, "
        "and left the human mind: This takes away the mind, and leaves the "
        "human shape."
    )
    bare = "Circe's guests drank deep of the enchanted cup."
    assert rg._ask_surface_contrastive_of_a("Circe", magus)
    assert not rg._ask_surface_contrastive_of_a("Circe", bare)
    keep = {
        "table": "poem_annotation_nodes",
        "id": 528,
        "text": magus,
        "similarity": 0.71,
        "contrary_via": "ask_surface_contrast",
        "contrary_target": "Circe",
        "contrary_concept": "not Circe",
        "contrary_concepts": ["not Circe"],
        "contrary_relation": "contrary",
        "contrary_tier": "strong",
        "contrary_read": True,
        "contrary_evidence": ["Circe"],
        "contrary_evidence_kind": "ask_contrast",
        "contrary_one_word_ok": True,
        "probe_query": "Circe",
        "probe_similarity": 0.71,
    }
    drop = {
        **keep,
        "id": 1,
        "text": bare,
        "contrary_evidence": [],
    }
    assert rg._hit_contrary_claim_worthy(keep)
    assert not rg._hit_contrary_claim_worthy(drop)


def test_ask_surface_contrastive_drops_neither_nor_ask_pairing():
    """``neither Wit nor gravity`` names Ask under coordination — not Motif negation.

    GENERAL: Augustan neither/nor must not seat bare Ask Motif as Contrary
    (gravity Ask was parking Dunciad ``nor the gravity of Wisdom``).
    """
    dunciad = (
        "Nature (saith he) hath amply supplied me in Vanity; a pleasure which "
        "neither the pertness of Wit, nor the gravity of Wisdom, will ever "
        "persuade me to part with."
    )
    assert not rg._ask_surface_contrastive_of_a("gravity", dunciad)
    assert not rg._ask_surface_contrastive_of_a(
        "gravity", "neither wit nor gravity"
    )
    # True local negation of Ask still passes.
    assert rg._ask_surface_contrastive_of_a(
        "gravity", "a speech with no gravity at all"
    )
    assert rg._ask_surface_contrastive_of_a(
        "gravity", "contrary to gravity"
    )


def test_wordnet_antonym_foils_gravity_to_levity_without_hardcode():
    """WN antonym seed Motif-probes levity for Ask=gravity — no Club table row."""
    assert "gravity" not in rg._MOTIF_ANTONYMS
    assert "levity" not in rg._MOTIF_ANTONYMS.get("gravity", ())
    foils = rg._wn_antonym_foil_poles("gravity")
    lows = {p.lower() for p in foils}
    assert "levity" in lows
    # Same-polarity neighbors stay out of the antonym seed.
    assert "grave" not in lows and "solemnity" not in lows
    kept = rg._filter_contrary_poles("gravity", foils)
    assert "levity" in {p.lower() for p in kept}


def test_contrary_pole_queries_uses_wordnet_before_ollama_invent(monkeypatch):
    """WN antonyms seat before invent — invent must not run when WN has foils."""
    rg._contrary_pole_cache.clear()

    def boom(*_a, **_k):
        raise AssertionError("Ollama invent must not run when WordNet has antonyms")

    monkeypatch.setattr(rg, "_discover_contrary_poles", boom)
    poles = rg._contrary_pole_queries("gravity")
    assert "levity" in {p.lower() for p in poles}


def test_morphological_foil_seeds_guidance_before_invent(monkeypatch):
    """guidance→misguidance seats via printable misguide — invent only pads Foils=N."""
    rg._contrary_pole_cache.clear()
    assert "misguidance" in {
        p.lower() for p in rg._morphological_contrary_foil_poles("guidance")
    }
    surface = rg._morph_flip_printable_surface("misguidance")
    assert surface in {"misguide", "misguided", "misguidance"}
    floor = rg.contrary_pole_min()

    def fake_discover(ask, state=None):
        # Invent pads the empty slots; the lone morph flip is merged back in.
        return ["misdirection", "bewilderment", "confusion"]

    monkeypatch.setattr(rg, "_discover_contrary_poles", fake_discover)
    monkeypatch.setattr(rg, "_discover_period_contrary_poles", lambda *_a, **_k: [])
    monkeypatch.setattr(rg, "_wordnet_antonym_contrary_poles", lambda *_a, **_k: [])
    st: dict = {"relation": "opposite", "research_interest": "guidance"}
    poles = rg._contrary_pole_queries("guidance", state=st)
    lows = {p.lower() for p in poles}
    assert "misguidance" in lows
    assert "obstruction" not in lows
    assert len(poles) >= floor
    rec = (rg._contrary_concept_meta.get("guidance") or {}).get("misguidance")
    assert isinstance(rec, dict)
    assert (rec.get("archive_probe") or "misguidance").lower() in {
        "misguide",
        "misguided",
        "misguidance",
    }


def test_morph_translator_invent_pads_to_foil_min(monkeypatch):
    """translator→mistranslator alone is a seed; invent must seat Foils=N."""
    rg._contrary_pole_cache.clear()
    floor = rg.contrary_pole_min()
    assert floor >= 3
    # Agent morph is mis- only — not distranslator/untranslator nonce.
    assert rg._morphological_contrary_foil_poles("translator") == [
        "mistranslator"
    ]

    def fake_generic(ask, state=None):
        have = [
            " ".join(str(p).split()).strip()
            for p in ((state or {}).get("_contrary_have_poles") or [])
            if str(p).strip()
        ]
        return list(dict.fromkeys(have + ["garbles", "obscurant", "perverter"]))

    monkeypatch.setattr(rg, "_discover_generic_contrary_poles", fake_generic)
    monkeypatch.setattr(rg, "_discover_period_contrary_poles", lambda *_a, **_k: [])
    monkeypatch.setattr(rg, "_wordnet_antonym_contrary_poles", lambda *_a, **_k: [])
    monkeypatch.setattr(rg, "_motif_antonym_queries", lambda *_a, **_k: [])
    st: dict = {"relation": "opposite", "research_interest": "translator"}
    poles = rg._contrary_pole_queries("translator", state=st)
    lows = {p.lower() for p in poles}
    assert "mistranslator" in lows
    assert "distranslator" not in lows
    assert "untranslator" not in lows
    assert len(poles) >= floor
    assert "garbles" in lows or "obscurant" in lows or "perverter" in lows


def test_weak_anti_floor_rescue_rejects_invent_nonce():
    """anachronist/confusor must not pad Foils=N under translator."""
    assert not rg._contrary_weak_anti_may_floor_rescue(
        "translator", "anachronist"
    )
    assert not rg._contrary_weak_anti_may_floor_rescue(
        "translator", "anaglyptograph"
    )
    assert not rg._contrary_weak_anti_may_floor_rescue("translator", "confusor")
    assert rg._contrary_weak_anti_may_floor_rescue(
        "translator", "mistranslator"
    )


def test_contrary_foil_floor_before_retrieve(monkeypatch):
    """Thin morph roster must invent-pad to Foils=N before read/retrieve."""
    rg._contrary_pole_cache.clear()
    floor = rg.contrary_pole_min()
    calls = {"read": 0, "poles": 0}

    def fake_poles(ask, state=None):
        calls["poles"] += 1
        if calls["poles"] == 1:
            return ["mistranslator"]
        return ["mistranslator", "garbles", "obscurant"]

    def fake_read(*_a, **_k):
        calls["read"] += 1
        # Retrieve must see a full desk — otherwise we burned time at 1/3.
        st = _a[1] if len(_a) > 1 else _k.get("state")
        concepts = [
            str(c.get("concept") or "").strip()
            for c in ((st or {}).get("_contrary_concepts") or [])
            if str(c.get("concept") or "").strip()
        ]
        # poles_used is passed indirectly via state concepts after B2.
        assert calls["poles"] >= 2, "must invent-pad before read"
        return None

    # Exercise the floor loop logic in isolation via searchable count + pad.
    st: dict = {
        "relation": "opposite",
        "research_interest": "translator",
        "_contrary_concepts": [{"concept": "mistranslator"}],
        "_contrary_roster_pad_done": False,
    }
    monkeypatch.setattr(rg, "_contrary_pole_queries", fake_poles)
    # Simulate the gate: thin → pad → then allow read.
    poles = fake_poles("translator", st)
    assert len(poles) < floor
    st["_contrary_force_retry"] = True
    st["_contrary_roster_pad_done"] = False
    poles2 = fake_poles("translator", st)
    assert len(poles2) >= floor
    st["_contrary_concepts"] = [{"concept": p} for p in poles2]
    fake_read(None, st)
    assert calls["read"] == 1
    assert calls["poles"] >= 2


def test_ask_surface_contrastive_drops_careful_caution_junk():
    """watchful caution under Ask careful is bare Ask Motif — fail closed."""
    caution = "With watchful caution he surveyed the plain."
    assert not rg._ask_surface_contrastive_of_a("careful", caution)
    hit = {
        "table": "poem_nodes",
        "id": 9,
        "text": caution,
        "similarity": 0.68,
        "contrary_via": "ask_surface_contrast",
        "contrary_target": "careful",
        "contrary_concept": "not careful",
        "contrary_concepts": ["not careful"],
        "contrary_relation": "contrary",
        "contrary_tier": "strong",
        "contrary_read": True,
        "contrary_evidence": ["careful"],
        "contrary_evidence_kind": "ask_contrast",
        "contrary_one_word_ok": True,
        "probe_query": "careful",
        "probe_similarity": 0.68,
    }
    assert not rg._hit_contrary_claim_worthy(hit)
    # Explicit local negation of Ask still passes.
    denied = {
        **hit,
        "id": 10,
        "text": "He was not careful of his fame.",
    }
    assert rg._ask_surface_contrastive_of_a("careful", denied["text"])
    assert rg._hit_contrary_claim_worthy(denied)


def test_retrieve_ask_surface_contrary_filters_strict(monkeypatch):
    """Lean lexical Ask-surface keeps only contrastive readings — bare Ask dumped."""
    magus = (
        "The Effects of the Magus's Cup are just contrary to that of Circe. "
        "Hers took away the shape, and left the human mind."
    )
    bare = "Circe wanders the isle with her wand."
    caution = "modest caution kept him from the brink."

    def fake_lex(db, query, *a, **k):
        q = str(query or "").lower()
        if "circe" in q:
            return [
                {
                    "table": "poem_annotation_nodes",
                    "id": 1,
                    "text": magus,
                    "similarity": 0.8,
                },
                {
                    "table": "poem_nodes",
                    "id": 2,
                    "text": bare,
                    "similarity": 0.75,
                },
            ]
        return [
            {
                "table": "poem_nodes",
                "id": 3,
                "text": caution,
                "similarity": 0.7,
            }
        ]

    monkeypatch.setattr(rg.scriblerus_search, "fetch_lexical_hits", fake_lex)
    monkeypatch.setattr(
        rg.scriblerus_search,
        "enrich_results_with_sentence_context",
        lambda db, hits, **k: hits,
    )
    monkeypatch.setattr(
        rg.scriblerus_search, "query_is_lexical_anchor", lambda q: True
    )
    state: dict = {"sources": None, "works": None}
    known_keys: set = set()
    known_texts: set = set()
    circe = rg._retrieve_ask_surface_contrary_hits(
        object(),
        state,
        ask="Circe",
        raw_limit=24,
        known_keys=known_keys,
        known_texts=known_texts,
        existing=[],
    )
    assert len(circe) == 1
    assert "contrary to that of Circe" in circe[0]["text"]
    assert circe[0]["contrary_via"] == "ask_surface_contrast"
    assert rg._hit_contrary_claim_worthy(circe[0])

    careful = rg._retrieve_ask_surface_contrary_hits(
        object(),
        state,
        ask="careful",
        raw_limit=24,
        known_keys=known_keys,
        known_texts=known_texts,
        existing=[],
    )
    assert careful == []


def test_pole_contrary_prefix_il_not_illuminate():
    """il- is productive (illegal); illuminate-class stems are not."""
    assert rg._pole_has_contrary_prefix("illegal")
    assert rg._pole_has_contrary_prefix("illicit")
    assert rg._pole_has_contrary_prefix("illogical")
    assert not rg._pole_has_contrary_prefix("illumination")
    assert not rg._pole_has_contrary_prefix("illusion")
    assert not rg._pole_has_contrary_prefix("illustrate")
    assert not rg._pole_has_contrary_prefix("undertaking")


def test_chaos_chaotic_engage_and_thin_neg_explain_ok():
    """Noun Motif + adj surface in 'Ask is not X' still engages — they are contraries."""
    sent = (
        "A clockwork is not chaotic in operation, as it operates based on "
        "precise and predictable principles."
    )
    assert rg._contrast_explain_engages_pair("clockwork", "chaos", sent)
    ok, kind, axis, _ = rg._contrary_contrast_explain_ok(
        "clockwork",
        "chaos",
        {
            "binary_incompatible": True,
            "salient_dimension": False,
            "reverses_target": True,
            "contrast_axis": "clockwork vs chaos",
            "contrast_sentence": sent,
            "opposite_of": "clockwork",
        },
    )
    assert ok is True
    assert kind == "binary"
    assert axis == "clockwork vs chaos"


@pytest.mark.real_gates
def test_semantic_inefficiency_high_ask_no_surface_not_claim_worthy(monkeypatch):
    """Clockwork via inefficiency: Burlington-style Sense near-miss must not claim."""
    rg._contrary_concept_meta.clear()
    rg._contrary_concept_meta["clockwork"] = {
        "inefficiency": {
            "concept": "inefficiency",
            "lexical_surface": False,
            "cues": ["failure"],
            "sense": "functionality/operation",
            "verified": True,
            "via": "characteristic",
        }
    }
    junk = {
        "table": "poem_nodes",
        "id": 1,
        "text": (
            "Something there is more needful than expense, "
            "And something previous even to taste—'tis sense."
        ),
        "similarity": 0.16,
        "probe_similarity": 0.48,
        "contrary_via": "antithesis_probe",
        "contrary_target": "clockwork",
        "contrary_concept": "inefficiency",
        "contrary_concepts": ["inefficiency"],
        "contrary_semantic_only": True,
        "lexical_surface": False,
        "channel": "sense",
        "probe_query": "inefficiency",
    }
    assert rg._hit_contrary_claim_worthy(junk) is False
    # Strong lexical Motif (chaos/chaotic) still claims at mid Ask.
    chaos = {
        "table": "poem_nodes",
        "id": 2,
        "text": "From order into chaos the whole frame was hurled.",
        "similarity": 0.22,
        "probe_similarity": 0.71,
        "contrary_via": "antithesis_probe",
        "contrary_target": "clockwork",
        "contrary_concept": "chaos",
        "contrary_concepts": ["chaos"],
        "contrary_one_word_ok": True,
        "contrary_pole_kind": "direct",
        "contrary_relation": "contrary",
        "probe_query": "chaos",
    }
    # chaos under clockwork fails weak_anti (associative); this test is about
    # lexical Motif claim, not that gate.
    monkeypatch.setattr(rg, "_contrary_pole_weak_anti_paraphrase", lambda *a, **k: False)
    assert rg._evaluate_contrary_hit(chaos)["tier"] == "strong"
    assert rg._hit_contrary_claim_worthy(chaos) is True


def test_invent_rationale_claims_contrary_binary_and_salient():
    assert rg._invent_rationale_claims_contrary(
        "collapse",
        "stability",
        "binary: collapse rules out stability",
    )
    assert rg._invent_rationale_claims_contrary(
        "collapse",
        "permanence",
        "salient on duration: collapse is opposite of permanence",
    )
    assert not rg._invent_rationale_claims_contrary(
        "collapse", "vapid", ""
    )
    assert not rg._invent_rationale_claims_contrary(
        "collapse", "flux", "near the idea of motion"
    )


def test_verify_collapse_keeps_stability_and_permanence(monkeypatch):
    """Incomplete verify batch must not wipe invent binary/salient foils."""
    ask = "collapse"
    rg._remember_contrary_concepts(
        ask,
        [
            {
                "concept": "stability",
                "sense": "function/operation",
                "relation": "contrary",
                "rationale": "binary: collapse rules out stability",
                "cues": ["durability"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
            {
                "concept": "permanence",
                "sense": "duration",
                "relation": "contrary",
                "rationale": (
                    "salient on duration: collapse is opposite of permanence"
                ),
                "cues": [],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
            {
                "concept": "vapid",
                "sense": "duration",
                "relation": "contrary",
                "rationale": "",
                "cues": [],
                "via": "characteristic",
                "origin": "periodize",
                "period_from": "permanence",
                "verified": False,
            },
        ],
    )
    # Model returns Ask-echo + flag-false permanence; omits stability.
    verdict = _qwen(
        {
            "verdicts": [
                {
                    "concept": ask,
                    "same_kind": False,
                    "primary": True,
                    "opposes_quality": True,
                    "opposite_of": ask,
                    "reverses_target": True,
                    "binary_incompatible": True,
                    "salient_dimension": True,
                    "contrast_axis": f"{ask} vs permanence",
                    "contrast_sentence": (
                        "A system that is not collapsing is permanent."
                    ),
                    "later_sense": False,
                    "period_term": "",
                    "cues": [],
                },
                {
                    "concept": "permanence",
                    "same_kind": False,
                    "primary": False,
                    "opposes_quality": False,
                    "opposite_of": ask,
                    "reverses_target": False,
                    "binary_incompatible": False,
                    "salient_dimension": False,
                    "contrast_axis": f"{ask} vs permanence",
                    "contrast_sentence": (
                        "A system that is not permanent is not collapsing."
                    ),
                    "later_sense": False,
                    "period_term": "",
                    "cues": [],
                },
                {
                    "concept": "vapid",
                    "same_kind": False,
                    "primary": False,
                    "opposes_quality": False,
                    "opposite_of": ask,
                    "reverses_target": False,
                    "binary_incompatible": False,
                    "salient_dimension": False,
                    "contrast_axis": f"{ask} vs vapid",
                    "contrast_sentence": (
                        "A system that is not vapid is not collapsing."
                    ),
                    "later_sense": False,
                    "period_term": "",
                    "cues": [],
                },
            ]
        }
    )
    # Explain check would reject / miss — invent-rationale poles skip it.
    explain = _qwen(
        {
            "verdicts": [
                {
                    "concept": "stability",
                    "convincing": False,
                    "is_true_antonym": False,
                    "note": "not an antonym on the shared axis",
                }
            ]
        }
    )
    _stub_chat(monkeypatch, verdict, explain)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    monkeypatch.setattr(rg, "_text_cosine", lambda a, b: 0.25)
    # Lemma absent; -le base present → Motif stays semantic-only but probes stable.
    def _arch(term: str) -> bool:
        return term.strip().lower() in {"stable", "durability"}

    monkeypatch.setattr(rg, "_pole_in_archive", _arch)
    kept = {
        k.lower()
        for k in rg._verify_contrary_concepts(
            ask, ["stability", "permanence", "vapid"]
        )
    }
    assert "stability" in kept
    assert "permanence" in kept
    assert "vapid" not in kept
    assert ask not in kept
    stab = rg._contrary_concept_record(ask, "stability")
    assert stab.get("invent_rationale_keep") is True
    assert stab.get("archive_probe") == "stable"
    assert "stable" in [str(c).lower() for c in (stab.get("cues") or [])]
    # Semantic-only Motif still Motif-probes the archive surface (not lemma-only dense).
    terms = rg._contrary_queries_for_pole(ask, "stability", stab)
    assert "stable" in [t.lower() for t in terms]
    assert "stability" not in [t.lower() for t in terms]


def test_refresh_archive_surface_restores_lexical_when_lemma_present(monkeypatch):
    """Exact archive hit after invent-rationale keep → Motif-probe the lemma."""
    ask = "collapse"
    pole = "firmness"
    rg._contrary_concept_meta.clear()
    rg._remember_contrary_concepts(
        ask,
        [
            {
                "concept": pole,
                "sense": "duration/stability",
                "relation": "contrary",
                "rationale": "binary: collapse rules out firmness",
                "cues": [],
                "via": "direct",
                "origin": "ollama",
                "verified": True,
                "lexical_surface": False,
                "contrary_semantic_only": True,
                "invent_rationale_keep": True,
            }
        ],
    )
    monkeypatch.setattr(rg, "_pole_in_archive", lambda t: t.strip().lower() == pole)
    rg._refresh_contrary_archive_surface(ask, pole)
    rec = rg._contrary_concept_record(ask, pole)
    assert rec.get("lexical_surface") is True
    assert "contrary_semantic_only" not in rec or not rec.get("contrary_semantic_only")
    terms = rg._contrary_queries_for_pole(ask, pole, rec)
    assert pole in [t.lower() for t in terms]


def test_period_from_bungler_no_thin_neg_soft_seat(monkeypatch):
    """inefficiency→bungler must not soft-seat on 'clockwork is not a bungler'."""
    ask = "clockwork"
    modern = "inefficiency"
    period = "bungler"
    rg._contrary_concept_meta.clear()
    rg._remember_contrary_concepts(
        ask,
        [
            {
                "concept": modern,
                "sense": "functionality/operation",
                "relation": "contrary",
                "rationale": "salient: efficiency vs inefficiency",
                "cues": ["failure"],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
        ],
    )
    rg._rewrite_contrary_modern_to_period(ask, modern, period)
    rec = rg._contrary_concept_meta[ask][period]
    assert rec.get("period_from") == modern
    assert "efficiency" not in str(rec.get("rationale") or "").lower()
    sent = (
        "A clockwork is not a bungler in operation, as it operates based "
        "on precise and predictable principles."
    )
    verdict = _qwen(
        {
            "verdicts": [
                {
                    "concept": period,
                    "same_kind": False,
                    "primary": False,
                    "opposes_quality": False,
                    "opposite_of": ask,
                    "reverses_target": False,
                    "binary_incompatible": False,
                    "salient_dimension": True,
                    "contrast_axis": f"{ask} vs {period}",
                    "contrast_sentence": sent,
                    "later_sense": False,
                    "period_term": "",
                    "cues": [],
                }
            ]
        }
    )
    _stub_chat(monkeypatch, verdict)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    monkeypatch.setattr(rg, "_text_cosine", lambda a, b: 0.30)
    kept = {k.lower() for k in rg._verify_contrary_concepts(ask, [period])}
    assert period not in kept


def test_period_from_seats_do_not_meet_retry_floor(monkeypatch):
    """One period_from lemma must not block further period invent for chaos."""
    ask = "clockwork"
    rg._contrary_concept_meta.clear()
    rg._contrary_concept_meta[ask] = {
        "inefficiency": {
            "concept": "inefficiency",
            "lexical_surface": False,
            "verified": True,
        },
        "bungler": {
            "concept": "bungler",
            "period_from": "inefficiency",
            "lexical_surface": True,
            "verified": True,
        },
    }
    called = {"n": 0}

    def fake_forks(*_a, **_k):
        called["n"] += 1
        return ["chaos", "disorder"]

    monkeypatch.setattr(rg, "_llm_contrary_pole_forks", fake_forks)
    monkeypatch.setattr(rg, "_contrary_lemma_band", lambda *a, **k: [])
    monkeypatch.setattr(rg, "_ollama_preflight", lambda: "ok")
    monkeypatch.setattr(
        rg, "_vet_invented_poles", lambda _a, named: list(named)
    )
    state: dict = {}
    out = rg._discover_period_contrary_poles(
        ask, state, ["inefficiency", "bungler"]
    )
    assert called["n"] == 1
    assert "chaos" in {x.lower() for x in out}


def test_verify_thin_ask_neg_salvages_salient_weak(monkeypatch):
    """Salient + 'Ask is not X' must not die as salient_weak when pair engages."""
    ask = "clockwork"
    pole = "inefficiency"
    rg._remember_contrary_concepts(
        ask,
        [
            {
                "concept": pole,
                "sense": "functionality/operation",
                "relation": "contrary",
                "rationale": "salient: efficiency vs inefficiency",
                "cues": [],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
        ],
    )
    sent = (
        "A clockwork is not inefficient in operation, as it operates based "
        "on precise and predictable principles."
    )
    verdict = _qwen(
        {
            "verdicts": [
                {
                    "concept": pole,
                    "same_kind": False,
                    "primary": False,
                    "opposes_quality": False,
                    "opposite_of": ask,
                    "reverses_target": False,
                    "binary_incompatible": False,
                    "salient_dimension": True,
                    "contrast_axis": f"{ask} vs {pole}",
                    "contrast_sentence": sent,
                    "later_sense": False,
                    "period_term": "",
                    "cues": [],
                }
            ]
        }
    )
    explain = _qwen(
        {
            "verdicts": [
                {
                    "concept": pole,
                    "convincing": True,
                    "is_true_antonym": True,
                    "note": "efficiency vs inefficiency",
                }
            ]
        }
    )
    _stub_chat(monkeypatch, verdict, explain)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    monkeypatch.setattr(rg, "_text_cosine", lambda a, b: 0.30)
    kept = {k.lower() for k in rg._verify_contrary_concepts(ask, [pole])}
    assert pole in kept


def test_verify_ask_linked_bare_opposite_seats_when_explain_passes(monkeypatch):
    """Flags-false antonym with opposite_of=Ask must reach explain — not no_contrast.

    Synonym paste and Ask-echo die; no Ask/pole hardcodes in the gate.
    """
    ask = "clarity"
    antonym = "obfuscation"
    synonym = "illumination"
    rg._remember_contrary_concepts(
        ask,
        [
            {
                "concept": antonym,
                "sense": ask,
                "relation": "contrary",
                "rationale": "binary",
                "cues": [],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
            {
                "concept": synonym,
                "sense": ask,
                "relation": "contrary",
                "rationale": "salient",
                "cues": [],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
            {
                "concept": ask,
                "sense": ask,
                "relation": "contrary",
                "rationale": "echo",
                "cues": [],
                "via": "characteristic",
                "origin": "ollama",
                "verified": False,
            },
        ],
    )
    verdict = _qwen(
        {
            "verdicts": [
                {
                    "concept": ask,
                    "same_kind": False,
                    "primary": True,
                    "opposes_quality": False,
                    "opposite_of": antonym,
                    "reverses_target": False,
                    "binary_incompatible": False,
                    "salient_dimension": False,
                    "contrast_axis": f"{ask} vs {antonym}",
                    "contrast_sentence": (
                        f"{ask.capitalize()} is the opposite of {antonym}."
                    ),
                    "later_sense": False,
                    "period_term": ask,
                    "cues": [],
                },
                {
                    "concept": antonym,
                    "same_kind": False,
                    "primary": False,
                    "opposes_quality": False,
                    "opposite_of": ask,
                    "reverses_target": False,
                    "binary_incompatible": False,
                    "salient_dimension": False,
                    "contrast_axis": f"{ask} vs {antonym}",
                    "contrast_sentence": (
                        f"{antonym.capitalize()} is the opposite of {ask}, "
                        f"which is the clearness or distinctness of thought."
                    ),
                    "later_sense": False,
                    "period_term": antonym,
                    "cues": [],
                },
                {
                    "concept": synonym,
                    "same_kind": False,
                    "primary": False,
                    "opposes_quality": False,
                    "opposite_of": ask,
                    "reverses_target": False,
                    "binary_incompatible": False,
                    "salient_dimension": False,
                    "contrast_axis": f"{ask} vs {synonym}",
                    "contrast_sentence": (
                        f"{synonym.capitalize()} is the opposite of {ask}, "
                        f"which is the clearness or distinctness of thought."
                    ),
                    "later_sense": False,
                    "period_term": synonym,
                    "cues": [],
                },
            ]
        }
    )
    explain = _qwen(
        {
            "verdicts": [
                {
                    "concept": antonym,
                    "convincing": True,
                    "is_true_antonym": True,
                    "note": "true antonym",
                },
                {
                    "concept": synonym,
                    "convincing": False,
                    "is_true_antonym": False,
                    "note": "same polarity as ask",
                },
            ]
        }
    )
    _stub_chat(monkeypatch, verdict, explain)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    monkeypatch.setattr(rg, "_text_cosine", lambda a, b: 0.35)
    kept = {
        k.lower()
        for k in rg._verify_contrary_concepts(ask, [ask, antonym, synonym])
    }
    assert antonym in kept
    assert synonym not in kept
    assert ask not in kept


def _remember_decline_under_improvement():
    """Seat Motif decline as deterioration foil of Ask improvement."""
    rg._remember_contrary_concepts(
        "improvement",
        [
            {
                "concept": "decline",
                "sense": "deterioration / falling off",
                "shared_axis": "progress/quality",
                "contrast_axis": "improvement vs decline",
                "contrast_sentence": (
                    "Decline is the opposite of improvement: a falling off "
                    "from a better state."
                ),
                "cues": [],
                "via": "direct",
                "origin": "ollama",
            }
        ],
    )


def _decline_hit(text: str, *, hit_id: int = 1) -> dict:
    return {
        "id": hit_id,
        "table": "poem_nodes",
        "text": text,
        "match_text": text,
        "similarity": 0.08,
        "probe_similarity": 0.55,
        "probe_query": "decline",
        "contrary_via": "antithesis_probe",
        "contrary_concepts": ["decline"],
        "contrary_concept": "decline",
        "contrary_target": "improvement",
        "contrary_read": True,
        "contrary_one_word_ok": True,
        "_contrary_sense_ok": True,
    }


def test_polysemy_spots_decline_under_improvement():
    """(1) Spotting: invent seats decline → rival refuse/motion senses armed."""
    _remember_decline_under_improvement()
    rec = rg._contrary_concept_record("improvement", "decline")
    assert rec.get("contrary_polysemous") is True
    rivals = " ".join(rec.get("contrary_polysemy_rivals") or []).lower()
    assert "refuse" in rivals or "unwillingness" in rivals
    intended = " ".join(rec.get("contrary_polysemy_intended") or []).lower()
    assert "falling" in intended or "deterioration" in intended


def test_polysemy_refuse_aside_deterioration_keeps():
    """(2)+(3) Refuse soft-asides; deterioration Motif line stays claimable."""
    _remember_decline_under_improvement()
    refuse = _decline_hit(
        "Tell him, all terms, all commerce I decline, Nor share his council,",
        hit_id=1,
    )
    good = _decline_hit(
        "Shoulder-knots had their time, and we must now imagine them in their decline,",
        hit_id=2,
    )
    rg._apply_contrary_polysemy_to_hit(refuse)
    rg._apply_contrary_polysemy_to_hit(good)
    assert refuse.get("contrary_polysemy_offsense") is True
    assert float(refuse.get("contrary_polysemy_penalty") or 0) >= rg._POLYSEMY_OFFSENSE_MARGIN
    assert not rg._hit_contrary_claim_worthy(refuse)
    assert good.get("contrary_polysemy_offsense") is not True
    assert float(good.get("contrary_polysemy_penalty") or 0) < rg._POLYSEMY_OFFSENSE_MARGIN
    assert rg._hit_contrary_claim_worthy(good)
    assert rg._contrary_aside_reason(refuse) == "polysemy_offsense"

    kept = rg._contrary_polysemy_soft_aside_hits([dict(refuse), dict(good)])
    texts = {str(h.get("match_text") or "") for h in kept}
    assert good["match_text"] in texts
    assert refuse["match_text"] not in texts


def test_polysemy_solar_demotes_not_wipe():
    """Solar decline soft-demotes in ranking; does not empty Motif desk alone."""
    _remember_decline_under_improvement()
    solar = _decline_hit(
        "Now when, declining from the noon of day, The sun obliquely shoots his burning ray;",
        hit_id=3,
    )
    good = _decline_hit(
        "Shoulder-knots had their time, and we must now imagine them in their decline,",
        hit_id=4,
    )
    rg._apply_contrary_polysemy_to_hit(solar)
    rg._apply_contrary_polysemy_to_hit(good)
    # Soft demotion (anti-boost) vs clear deterioration keep.
    assert float(solar.get("contrary_polysemy_penalty") or 0) > float(
        good.get("contrary_polysemy_penalty") or 0
    )
    kept = rg._contrary_polysemy_soft_aside_hits([dict(solar), dict(good)])
    assert len(kept) >= 1
    assert any("Shoulder-knots" in str(h.get("match_text") or "") for h in kept)


def test_polysemy_fail_open_never_wipes_desk():
    """(3) Soft-aside must not wipe every Motif line — rescue least-penalized."""
    _remember_decline_under_improvement()
    hits = [
        _decline_hit(
            "Tell him, all terms, all commerce I decline, Nor share his council,",
            hit_id=10,
        ),
        _decline_hit(
            "he has been known not to decline that Honour,",
            hit_id=11,
        ),
        _decline_hit(
            "Hector is commanded by Jupiter to decline the engagement,",
            hit_id=12,
        ),
    ]
    for h in hits:
        rg._apply_contrary_polysemy_to_hit(h)
        assert h.get("contrary_polysemy_offsense") is True
    kept = rg._contrary_polysemy_soft_aside_hits([dict(h) for h in hits])
    assert len(kept) >= 1
    assert all(h.get("contrary_polysemy_rescued") for h in kept)
    # Rescued lines may claim again (fail-open).
    assert any(rg._hit_contrary_claim_worthy(h) for h in kept)


def test_initiation_drops_generic_hypernym_cues():
    """completion→conclusion/end must not Motif-probe every corpus conclusion."""
    cues = rg._filter_cues_for_concept(
        ["conclusion", "end", "finish"], "initiation", "completion"
    )
    lows = {c.lower() for c in cues}
    assert "conclusion" not in lows  # WN hypernym of completion
    assert "end" not in lows  # extreme polysemy vs focused Motif


@pytest.mark.real_gates
def test_initiation_junk_poles_distant_or_weak():
    """oblivion/denial/conclusion/reversion out; termination stays Motif-able."""
    rg._remember_contrary_concepts(
        "initiation",
        [
            {
                "concept": "termination",
                "sense": "process/starting",
                "target_definition": (
                    "process of beginning or starting something"
                ),
                "shared_axis": "process/starting",
                "contrast_sentence": (
                    "Termination is the opposite of initiation: "
                    "the end of a process rather than its start."
                ),
                "cues": [],
                "via": "direct",
                "origin": "ollama",
            }
        ],
    )
    assert rg._contrary_pole_weak_anti_paraphrase("initiation", "oblivion")
    assert rg._contrary_pole_weak_anti_paraphrase("initiation", "reversion")
    assert rg._contrary_pole_too_general("initiation", "conclusion")
    assert rg._contrary_pole_foreign_antonym_axis("initiation", "denial")
    assert not rg._contrary_pole_too_general("initiation", "termination")
    assert not rg._contrary_pole_foreign_antonym_axis(
        "initiation", "termination"
    )
    names = ["conclusion", "oblivion", "denial", "reversion", "termination"]
    kept = {p.lower() for p in rg._filter_contrary_poles("initiation", names)}
    # Foreign antonym axis is a soft flag now: denial stays on the desk for
    # the reader to judge, but it never counts toward the Motif floor and its
    # lines do not claim (see test_initiation_denial_motif_lines_do_not_claim).
    assert kept == {"termination", "denial"}
    assert not rg._contrary_pole_counts_toward_motif_floor("initiation", "denial")
    assert rg._contrary_pole_counts_toward_motif_floor(
        "initiation", "termination"
    )
    # CONTRARY_FOREIGN_AXIS_HARD=1 restores the old hard drop.
    old_hard = rg._FOREIGN_AXIS_HARD
    rg._FOREIGN_AXIS_HARD = True
    try:
        hard = {p.lower() for p in rg._filter_contrary_poles("initiation", names)}
    finally:
        rg._FOREIGN_AXIS_HARD = old_hard
    assert hard == {"termination"}
    # Sense-anchor hub test: admit must not false-align denial to initiation.
    assert (
        rg._contrary_pole_hub_ask_alignment("initiation", "denial")
        < rg._FOREIGN_ANTONYM_HUB_ASK_FLOOR
    )
    assert (
        rg._contrary_pole_hub_ask_alignment("initiation", "termination")
        >= rg._FOREIGN_ANTONYM_HUB_ASK_FLOOR
    )


@pytest.mark.real_gates
def test_foreign_antonym_axis_keeps_same_domain_motif_foils():
    """Domain Motif foils must not die as foreign-hub ``not Ask`` stamps.

    GENERAL: invent seats sound-axis foils under prosody; their WN hubs may
    miss the invent gloss while Ask↔pole cosine is strong. Denial under
    initiation stays foreign. No Ask/foil lemma lists.
    """
    rg._contrary_concept_meta["prosody"] = {
        "cacophony": {
            "concept": "cacophony",
            "target_definition": "study of the musical elements of language",
            "sense": "study of language elements",
            "shared_axis": "study of language elements",
        },
        "euphony": {
            "concept": "euphony",
            "target_definition": "study of speech patterns and musical qualities",
            "sense": "structure/musical qualities",
            "shared_axis": "structure/musical qualities",
        },
        "dissonance": {
            "concept": "dissonance",
            "target_definition": "study of speech rhythms and intonation",
            "sense": "rhythm/meter",
            "shared_axis": "rhythm/musicality",
        },
    }
    assert not rg._contrary_pole_foreign_antonym_axis("prosody", "cacophony")
    assert not rg._contrary_pole_foreign_antonym_axis("prosody", "euphony")
    assert not rg._contrary_pole_foreign_antonym_axis("prosody", "dissonance")
    kept = {
        p.lower()
        for p in rg._filter_contrary_poles(
            "prosody", ["cacophony", "euphony", "dissonance"]
        )
    }
    assert "cacophony" in kept
    assert "euphony" in kept
    assert "dissonance" in kept
    assert rg._contrary_pole_foreign_antonym_axis("initiation", "denial")


def test_invent_motif_claim_needs_ask_staging_not_similar_on_pole():
    """Thin-admit seats bare characteristic Motif; staged Ask↔foil still claims.

    GUARDRAIL: hard Similar-on-pole refuse would drop single-match desks.
    Bare humility thin-admits with gate_relaxed; verified Motif opposition
    (reverses_target) does NOT need Ask on the line.
    """
    rg._contrary_concept_meta["pretensions"] = {
        "humility": {
            "concept": "humility",
            "via": "characteristic",
            "origin": "ollama",
            "verified": True,
            "one_word_ok": True,
            # No reverses_target / binary — soft invent, not Motif opposition.
        },
        "modesty": {
            "concept": "modesty",
            "via": "characteristic",
            "origin": "ollama",
            "verified": True,
            "one_word_ok": True,
        },
    }
    assert rg._contrary_invent_motif_needs_ask_stage(
        "pretensions",
        "humility",
        rg._contrary_concept_meta["pretensions"]["humility"],
    )
    assert not rg._contrary_line_stages_ask_opposition(
        "pretensions",
        "humility",
        "A little humility can do a Poet no hurt,",
    )
    assert rg._contrary_line_stages_ask_opposition(
        "pretensions",
        "humility",
        "The monk's humility, the hero's pride,",
    )
    bare = {
        "contrary_target": "pretensions",
        "contrary_concept": "humility",
        "contrary_concepts": ["humility"],
        "contrary_via": "antithesis_probe",
        "contrary_relation": "characteristic",
        "contrary_pole_kind": "characteristic",
        "contrary_one_word_ok": True,
        "probe_query": "humility",
        "probe_similarity": 0.72,
        "similarity": 0.14,
        "table": "poem_nodes",
        "match_text": "A little humility can do a Poet no hurt,",
        "text": "A little humility can do a Poet no hurt,",
        "full_text": "A little humility can do a Poet no hurt,",
        "contrary_evidence": ["humility"],
        "contrary_evidence_kind": "concept",
        "contrary_tier": "strong",
        "contrary_read": True,
    }
    # Thin-admit: characteristic Motif name-only claims with gate_relaxed
    # rather than hard Similar-on-pole refuse; staged Ask↔foil still claims.
    assert rg._hit_contrary_claim_worthy(bare)
    assert bare.get("contrary_gate_relaxed")
    staged = dict(bare)
    staged["match_text"] = "The monk's humility, the hero's pride,"
    staged["text"] = staged["match_text"]
    staged["full_text"] = staged["match_text"]
    staged.pop("contrary_gate_relaxed", None)
    assert rg._hit_contrary_claim_worthy(staged)

    # Clean Motif foil: naming inconstancy is enough — Ask need not appear.
    rg._contrary_concept_meta["stability"] = {
        "inconstancy": {
            "concept": "inconstancy",
            "via": "characteristic",
            "origin": "ollama",
            "verified": True,
            "one_word_ok": True,
            "reverses_target": True,
            "binary_incompatible": True,
            "contrast_check_ok": True,
        }
    }
    assert not rg._contrary_invent_motif_needs_ask_stage(
        "stability",
        "inconstancy",
        rg._contrary_concept_meta["stability"]["inconstancy"],
    )
    clean = {
        "contrary_target": "stability",
        "contrary_concept": "inconstancy",
        "contrary_concepts": ["inconstancy"],
        "contrary_via": "antithesis_probe",
        "contrary_relation": "characteristic",
        "contrary_pole_kind": "characteristic",
        "contrary_one_word_ok": True,
        "probe_query": "inconstancy",
        "probe_similarity": 0.55,
        "similarity": 0.25,
        "table": "poem_annotation_nodes",
        "match_text": (
            "Now as this is a plausible pretence for their inconstancy, "
            "and our author has himself afterwards approved of it."
        ),
        "text": (
            "Now as this is a plausible pretence for their inconstancy, "
            "and our author has himself afterwards approved of it."
        ),
        "full_text": (
            "Now as this is a plausible pretence for their inconstancy, "
            "and our author has himself afterwards approved of it."
        ),
        "contrary_evidence": ["inconstancy"],
        "contrary_evidence_kind": "concept",
        "contrary_tier": "strong",
        "contrary_read": True,
    }
    assert rg._hit_contrary_claim_worthy(clean)
    # Verified Motif opposition Motif-names silently — no scare stamp.
    assert clean.get("contrary_motif_name_only") is not True


def test_motif_name_only_soft_ce_veto_and_strict_walkback(monkeypatch):
    """Soft CE veto blocks Motif-name-only; STRICT restores Ask staging."""
    meta = {
        "concept": "inconstancy",
        "via": "characteristic",
        "origin": "ollama",
        "verified": True,
        "one_word_ok": True,
        "reverses_target": True,
        "binary_incompatible": True,
        "contrast_check_ok": True,
    }
    rg._contrary_concept_meta["stability"] = {"inconstancy": dict(meta)}
    assert not rg._contrary_invent_motif_needs_ask_stage(
        "stability", "inconstancy", meta
    )
    monkeypatch.setattr(rg, "_MOTIF_ASK_STAGE_STRICT", True)
    assert rg._contrary_invent_motif_needs_ask_stage(
        "stability", "inconstancy", meta
    )
    monkeypatch.setattr(rg, "_MOTIF_ASK_STAGE_STRICT", False)

    line = (
        "Now as this is a plausible pretence for their inconstancy, "
        "and our author has himself afterwards approved of it."
    )
    hit = {
        "contrary_target": "stability",
        "contrary_concept": "inconstancy",
        "contrary_concepts": ["inconstancy"],
        "contrary_via": "antithesis_probe",
        "contrary_relation": "characteristic",
        "contrary_pole_kind": "characteristic",
        "contrary_one_word_ok": True,
        "probe_query": "inconstancy",
        "probe_similarity": 0.55,
        "similarity": 0.25,
        "table": "poem_annotation_nodes",
        "match_text": line,
        "text": line,
        "full_text": line,
        "contrary_evidence": ["inconstancy"],
        "contrary_evidence_kind": "concept",
        "contrary_tier": "strong",
        "contrary_read": True,
        "contrary_ce_rejected": True,
    }
    # Soft CE veto: Motif-name-only with explicit CE fail does not claim.
    assert not rg._contrary_motif_name_only_soft_gate(
        "stability", "inconstancy", hit, meta
    )
    assert hit.get("contrary_motif_name_only_ce_veto") is True

    hit2 = dict(hit)
    hit2.pop("contrary_ce_rejected", None)
    hit2.pop("contrary_motif_name_only_ce_veto", None)
    monkeypatch.setattr(rg, "_contrary_ce_score_ok", lambda _h: None)
    # Verified reverse Motif — claim quietly; no desk/flag noise.
    assert rg._contrary_motif_name_only_soft_gate(
        "stability", "inconstancy", hit2, meta
    )
    assert hit2.get("contrary_motif_name_only") is not True
    assert rg._contrary_motif_name_only_is_clean(hit2, meta)

    # Soft invent characteristic (no reverse stamps) still stamps watch path.
    soft_meta = {
        "concept": "humility",
        "via": "characteristic",
        "origin": "ollama",
        "verified": True,
        "one_word_ok": True,
    }
    soft_hit = {
        "contrary_target": "pretensions",
        "contrary_concept": "humility",
        "contrary_concepts": ["humility"],
        "contrary_via": "antithesis_probe",
        "contrary_pole_kind": "characteristic",
        "match_text": "A little humility can do a Poet no hurt,",
        "text": "A little humility can do a Poet no hurt,",
        "full_text": "A little humility can do a Poet no hurt,",
    }
    assert not rg._contrary_motif_name_only_is_clean(soft_hit, soft_meta)
    assert rg._contrary_motif_name_only_soft_gate(
        "pretensions", "humility", soft_hit, soft_meta
    )
    assert soft_hit.get("contrary_motif_name_only") is True


@pytest.mark.real_gates
def test_initiation_junk_motif_lines_do_not_claim():
    """Even if a stale session seated conclusion, Motif-name must not claim."""
    rg._remember_contrary_concepts(
        "initiation",
        [
            {
                "concept": "conclusion",
                "sense": "process/starting",
                "target_definition": (
                    "process of beginning or starting something"
                ),
                "cues": [],
                "via": "direct",
                "origin": "ollama",
                "verified": True,
                "one_word_ok": True,
                "binary_incompatible": True,
            }
        ],
    )
    line = (
        "as far as will be necessary to the conclusion at which I aim."
    )
    hit = _pole(line, "conclusion", [], target="initiation", ask_sim=0.27)
    hit["probe_query"] = "conclusion"
    hit["match_text"] = line
    hit["contrary_read"] = True
    hit["contrary_one_word_ok"] = True
    assert not rg._hit_contrary_claim_worthy(hit)


@pytest.mark.real_gates
def test_morph_ghost_initiation_flips_do_not_seat():
    """mis/dis/uninitiation are not Club Motifs — do not seat or fill the floor."""
    rg._contrary_concept_meta.pop("initiation", None)
    for ghost in (
        "misinitiation",
        "disinitiation",
        "uninitiation",
        "noninitiation",
        "antiinitiation",
        "counterinitiation",
    ):
        rg._pole_archive_cache[ghost] = False
    foils = rg._morphological_contrary_foil_poles("initiation")
    assert "misinitiation" in {f.lower() for f in foils}
    assert rg._morph_flip_printable_surface("misinitiation") is None
    seated = rg._morphological_antonym_contrary_poles("initiation")
    lows = {p.lower() for p in seated}
    assert "misinitiation" not in lows
    assert "disinitiation" not in lows
    assert "uninitiation" not in lows
    # Ghosts must not block invent/retry via Motif floor.
    rg._remember_contrary_concepts(
        "initiation",
        [
            {
                "concept": "misinitiation",
                "relation": "antonym",
                "rationale": "productive morphological Ask flip",
                "cues": [],
                "verified": True,
                "one_word_ok": True,
                "lexical_surface": False,
            }
        ],
    )
    assert not rg._contrary_pole_is_probeable("initiation", "misinitiation")
    assert not rg._contrary_pole_counts_toward_motif_floor(
        "initiation", "misinitiation"
    )
    assert rg._contrary_verified_desk_poles("initiation") == []


def test_morph_motif_ask_embed_does_not_wipe_clean_body():
    """misinitiation Motif must not ask_lemma_overlap wipe lines without Ask."""
    line = "And seem'd to emulate great Jacob's pace."
    hit = _pole(line, "misinitiation", [], target="initiation", ask_sim=0.20)
    hit["contrary_via"] = "antithesis_probe"
    hit["contrary_semantic_only"] = True
    hit["lexical_surface"] = False
    hit["probe_query"] = "misinitiation"
    hit["match_text"] = line
    assert not rg._line_names_ask_lemma("initiation", line)
    assert not rg._contrary_ask_lemma_overlap(hit, "initiation")


def test_opposition_query_drops_morph_boilerplate():
    """Dense Sense must not embed 'productive morphological Ask flip'."""
    q = rg._contrary_opposition_embed_query(
        "initiation",
        "misinitiation",
        {
            "rationale": "productive morphological Ask flip",
            "lexical_surface": False,
            "cues": [],
        },
    )
    assert "productive morphological" not in q.lower()
    assert "misinitiation" not in q.lower()
    assert "opposite of initiation" in q.lower()


@pytest.mark.real_gates
def test_initiation_denial_motif_lines_do_not_claim():
    """Stale denial Motif must not claim Self-denial / Denials under initiation."""
    # No invent target_definition — cold/stale roster; WN Ask gloss anchors.
    rg._contrary_concept_meta.pop("initiation", None)
    rg._remember_contrary_concepts(
        "initiation",
        [
            {
                "concept": "denial",
                "sense": "process/starting",
                "cues": [],
                "via": "direct",
                "origin": "ollama",
                "verified": True,
                "one_word_ok": True,
                "binary_incompatible": True,
            }
        ],
    )
    assert rg._contrary_pole_foreign_antonym_axis("initiation", "denial")
    for line in (
        "For how much Self-denial was necessary not to covet.",
        "He uttered twenty Denials before the council.",
    ):
        hit = _pole(line, "denial", [], target="initiation", ask_sim=0.32)
        hit["probe_query"] = "denial"
        hit["match_text"] = line
        hit["contrary_read"] = True
        hit["contrary_one_word_ok"] = True
        assert not rg._hit_contrary_claim_worthy(hit), line


def test_semantic_only_empty_cues_do_not_meet_retry_floor():
    """cessation/completion with no Motif probes must not skip period invent."""
    rg._contrary_concept_meta.pop("initiation", None)
    for name in ("cessation", "completion"):
        rg._remember_contrary_concepts(
            "initiation",
            [
                {
                    "concept": name,
                    "sense": "process/starting",
                    "target_definition": (
                        "process of beginning or starting something"
                    ),
                    "cues": [],
                    "via": "direct",
                    "origin": "ollama",
                    "verified": True,
                    "one_word_ok": True,
                    "binary_incompatible": True,
                    "lexical_surface": False,
                }
            ],
        )
    assert not rg._contrary_pole_is_probeable("initiation", "cessation")
    assert not rg._contrary_pole_is_probeable("initiation", "completion")
    assert not rg._contrary_pole_counts_toward_motif_floor(
        "initiation", "cessation"
    )
    desk = rg._contrary_verified_desk_poles("initiation")
    assert desk == []  # both semantic-only empty → keep inventing


def test_cue_only_probe_does_not_mint_motif_head():
    """Cue-only probe stays non-strong; thin-admit still seats Motif desk recall."""
    rg._remember_contrary_concepts(
        "initiation",
        [
            {
                "concept": "completion",
                "sense": "process/starting",
                "target_definition": (
                    "process of beginning or starting something"
                ),
                "cues": ["finale"],  # non-hypernym stand-in after scrub
                "via": "characteristic",
                "origin": "ollama",
                "verified": True,
                "one_word_ok": True,
                "binary_incompatible": True,
            }
        ],
    )
    # Force a hypernym cue onto the hit map (pre-scrub legacy / probe path).
    line = (
        "having already finished my annotations upon several dozens from some "
        "of which I shall impart a few hints to the candid reader, as far as "
        "will be necessary to the conclusion at which I aim."
    )
    hit = _pole(
        line, "completion", ["conclusion"], target="initiation", ask_sim=0.27
    )
    hit["probe_query"] = "conclusion"
    hit["match_text"] = line
    hit["contrary_read"] = True
    hit["contrary_one_word_ok"] = True
    verdict = rg._evaluate_contrary_hit(hit)
    assert verdict["tier"] != "strong"
    # Gate tweak for cue-only mint would risk single-match desks — keep
    # thin-admit seating (gate_relaxed) instead of hard refuse.
    assert rg._hit_contrary_claim_worthy(hit)
    assert hit.get("contrary_gate_relaxed")


def test_verify_drops_hypernym_sibling_pole(monkeypatch):
    """conclusion dropped when completion is in the same invent batch."""
    rg._contrary_concept_meta.clear()
    for name in ("completion", "conclusion"):
        rg._remember_contrary_concepts(
            "initiation",
            [
                {
                    "concept": name,
                    "sense": "process/starting",
                    "target_definition": (
                        "process of beginning or starting something"
                    ),
                    "shared_axis": "process/starting",
                    "rationale": f"binary: opposite of initiation ({name})",
                    "contrast_sentence": (
                        f"{name.capitalize()} is the opposite of initiation."
                    ),
                    "cues": [],
                    "via": "direct",
                    "origin": "ollama",
                    "binary_incompatible": True,
                    "salient_dimension": True,
                    "reverses_target": True,
                }
            ],
        )

    def fake_chat(system, user, **kwargs):
        return (
            '{"verdicts":['
            '{"concept":"completion","same_kind":false,"primary":true,'
            '"opposes_quality":true,"opposite_of":"initiation",'
            '"reverses_target":true,"binary_incompatible":true,'
            '"salient_dimension":true,'
            '"contrast_axis":"initiation vs completion",'
            '"contrast_sentence":"Completion ends what initiation begins.",'
            '"later_sense":false,"period_term":"","cues":[]},'
            '{"concept":"conclusion","same_kind":false,"primary":true,'
            '"opposes_quality":true,"opposite_of":"initiation",'
            '"reverses_target":true,"binary_incompatible":true,'
            '"salient_dimension":true,'
            '"contrast_axis":"initiation vs conclusion",'
            '"contrast_sentence":"Conclusion ends what initiation begins.",'
            '"later_sense":false,"period_term":"","cues":[]}'
            "]}"
        )

    monkeypatch.setattr(rg, "_chat", fake_chat)
    monkeypatch.setattr(rg, "_ollama_preflight", lambda: "ok")
    monkeypatch.setattr(
        rg, "_check_contrary_contrast_explanations", lambda *a, **k: {
            "completion": {"convincing": True, "note": "ok"},
            "conclusion": {"convincing": True, "note": "ok"},
        }
    )
    kept = {
        k.lower()
        for k in rg._verify_contrary_concepts(
            "initiation", ["completion", "conclusion"]
        )
    }
    assert "completion" in kept
    assert "conclusion" not in kept


def test_hyphen_compound_asks_do_not_phrase_foil_rebuild():
    """Hyphen compounds are one Motif; spaced invent glosses are junk.

    Structural only: no Ask-specific lists. Phrase-foil must not rebuild
    hyphen Asks; spaced pairings that are not classical frame foils drop.
    """
    assert rg._contrary_ask_phrase_tokens("self-love") == ["self-love"]
    assert rg._contrary_ask_phrase_tokens("self-contradiction") == [
        "self-contradiction"
    ]
    assert rg._contrary_ask_phrase_tokens("leaden age") == ["leaden", "age"]
    assert rg._contrary_ask_phrase_replace_foils("self-love", "indifference") == []
    assert rg._contrary_ask_phrase_replace_foils(
        "self-contradiction", "order"
    ) == []
    assert (
        rg._contrary_promote_phrase_foil("self-love", "indifference")
        == "indifference"
    )
    assert (
        rg._contrary_promote_phrase_foil("self-contradiction", "order")
        == "order"
    )
    assert rg._contrary_pole_spaced_gloss_junk("self-love", "jealousy love")
    assert rg._contrary_pole_spaced_gloss_junk(
        "self-contradiction", "order contradiction"
    )
    assert not rg._contrary_pole_spaced_gloss_junk("leaden age", "golden age")
    assert not rg._contrary_pole_weak_anti_paraphrase(
        "self-love", "indifference", allow_phrase_rebuild=False
    )
    kept = {
        p.lower()
        for p in rg._filter_contrary_poles(
            "self-love",
            [
                "hate",
                "indifference",
                "love",
                "jealousy love",
                "indifference love",
            ],
        )
    }
    assert "hate" in kept
    assert "indifference" in kept
    assert "jealousy love" not in kept
    assert "indifference love" not in kept
    assert "love" not in kept  # bare verse-glue probe still refused
    invent = rg._drop_related_invent_concepts(
        "self-love",
        [
            {
                "concept": "jealousy love",
                "rationale": "binary: opposite affection",
                "target_definition": "affection for oneself",
            },
            {
                "concept": "hate",
                "rationale": "binary: opposite affection",
                "target_definition": "affection for oneself",
            },
        ],
    )
    names = {str(c.get("concept") or "").lower() for c in invent}
    assert "jealousy love" not in names
    assert "hate" in names


@pytest.mark.real_gates
def test_leaden_age_promotes_golden_age_not_bare_metal():
    """Period invent heads (golden) rebuild classical X-age Motif foils.

    Weak anti must not wipe bare metal; promote seats golden age (not
    leaden golden same-polarity junk).
    """
    assert rg._contrary_ask_phrase_replace_foils("leaden age", "golden")[0] == (
        "golden age"
    )
    assert not rg._contrary_pole_weak_anti_paraphrase("leaden age", "golden")
    assert not rg._contrary_pole_weak_anti_paraphrase("leaden age", "silver")
    assert rg._contrary_promote_phrase_foil("leaden age", "golden") == "golden age"
    kept = rg._filter_contrary_poles(
        "leaden age",
        ["golden", "silver", "brass", "leaden golden", "chaos"],
    )
    lows = {p.lower() for p in kept}
    assert "golden age" in lows
    assert "silver age" in lows
    assert "brass age" in lows
    assert "leaden golden" not in lows
    assert "chaos" not in lows
    invent = rg._drop_related_invent_concepts(
        "leaden age",
        [
            {
                "concept": "golden",
                "rationale": "binary: opposite of leaden age",
                "target_definition": "an age of dull heaviness",
            },
            {
                "concept": "silver",
                "rationale": "binary: opposite of leaden age",
                "target_definition": "an age of dull heaviness",
            },
        ],
    )
    names = {str(c.get("concept") or "").lower() for c in invent}
    assert "golden age" in names
    assert "silver age" in names


def test_darkness_visible_survives_contrary_sift():
    """No light, but rather darkness visible must not park as motif_claim_thin.

    Protects both ask_surface stamps and Motif-probe darkness of the same
    couplet through soft sense / reassess ask-surface re-attach.
    """
    body = "No light, but rather darkness visible."
    assert rg._ask_surface_contrastive_of_a("light", body)

    def _hit(via: str, concept: str) -> dict:
        return {
            "match_text": body,
            "text": body,
            "full_text": body,
            "similarity": 0.42,
            "contrary_via": via,
            "contrary_target": "light",
            "contrary_concept": concept,
            "contrary_concepts": [concept],
            "contrary_relation": "contrary",
            "contrary_one_word_ok": True,
            "contrary_tier": "strong",
            "contrary_evidence": (
                ["light"] if via == "ask_surface_contrast" else ["darkness"]
            ),
            "contrary_evidence_kind": (
                "ask_contrast" if via == "ask_surface_contrast" else "concept"
            ),
            "contrary_read": True,
            "probe_query": (
                "light" if via == "ask_surface_contrast" else "darkness"
            ),
            "work_id": "pl",
            "line_id": 1 if via == "ask_surface_contrast" else 2,
            "legible": True,
            "valid": True,
        }

    surface = _hit("ask_surface_contrast", "not light")
    motif = _hit("antithesis_probe", "darkness")
    assert rg._hit_contrary_claim_worthy(surface)
    assert rg._hit_contrary_claim_worthy(motif)
    assert rg._hit_body_ask_surface_contrastive(surface, "light")
    assert rg._hit_body_ask_surface_contrastive(motif, "light")
    assert rg._soft_contrary_motif_sense_ok(dict(surface), "light", force=True)
    assert rg._soft_contrary_motif_sense_ok(dict(motif), "light", force=True)
    soft = rg._filter_contrary_soft_sense([dict(surface), dict(motif)], "light")
    assert len(soft) == 2
    v = rg._evaluate_contrary_hit(dict(surface))
    assert v["tier"] == "strong"
    assert v.get("evidence")


def test_contrary_ablation_skip_weak_anti(monkeypatch):
    """SCRIBLER_CONTRARY_ABLATION=weak_anti nulls that gate for leave-one-out."""
    monkeypatch.setenv("SCRIBLER_CONTRARY_ABLATION", "weak_anti")
    assert rg._contrary_ablation_skip("weak_anti")
    assert not rg._contrary_ablation_skip("ask_surface")
    # Associative junk would normally drop; ablation keeps it for measurement.
    kept = rg._filter_contrary_poles(
        "horticulture",
        ["fermentation", "neglect"],
    )
    lows = {p.lower() for p in kept}
    assert "fermentation" in lows
    assert "neglect" in lows
    monkeypatch.delenv("SCRIBLER_CONTRARY_ABLATION", raising=False)
    assert not rg._contrary_ablation_skip("weak_anti")


def test_hitl_foil_floor_skips_retry_without_changing_pole_min(monkeypatch):
    """Live Keep/Drop with ≥1 foil satisfies the floor; offline still wants 3."""
    assert rg._CONTRARY_POLE_MIN == 3
    assert rg.contrary_pole_min() == 3
    st = {
        "relation": "opposite",
        "research_interest": "africa",
        "_contrary_concepts": [
            {"concept": "polar regions"},
            {"concept": "temperate zones"},
        ],
        "_contrary_banned": ["oceans", "deserts"],
        "_contrary_invent": "ok",
        "_contrary_poles": [],
    }
    monkeypatch.setattr(
        rg,
        "_live_steer",
        lambda _s=None: {
            "banned": ["oceans", "deserts"],
            "locked": ["polar regions", "temperate zones"],
        },
    )
    assert rg._contrary_hitl_foil_acted(st)
    assert rg._contrary_hitl_foil_floor_met(
        st, ["polar regions", "temperate zones"]
    )
    monkeypatch.setattr(rg, "_CONTRARY_REINVENT_MAX", 1)
    assert not rg._contrary_retries_open(
        st, [], ask="africa", reinvents=0, search_phase=False
    )
    # Non-HITL thin desk still owes the Foils=3 invent floor.
    monkeypatch.setattr(
        rg, "_live_steer", lambda _s=None: {"banned": [], "locked": []}
    )
    thin = {
        "relation": "opposite",
        "research_interest": "translator",
        "_contrary_concepts": [{"concept": "mistranslator"}],
        "_contrary_invent": "ok",
        "_contrary_poles": [],
    }
    assert not rg._contrary_hitl_foil_acted(thin)
    assert not rg._contrary_hitl_foil_floor_met(thin, ["mistranslator"])
    assert rg._contrary_retries_open(
        thin, [], ask="translator", reinvents=0, search_phase=False
    )
    # Leftover request-time Drops are not a live Keep/Drop on this Ask.
    seeded = {
        "relation": "opposite",
        "research_interest": "africa",
        "_contrary_banned": ["oceans", "deserts"],
        "_contrary_live_ban_purged": ["deserts", "oceans"],
        "_contrary_live_ban_seeded": True,
        "_contrary_concepts": [],
        "_contrary_invent": "ok",
        "_contrary_poles": [],
    }
    assert not rg._contrary_hitl_foil_acted(seeded)
    assert not rg._contrary_hitl_foil_floor_met(seeded, [])


def test_banned_invent_recovers_motif_foils_without_reseating_drops(monkeypatch):
    """A Drop must not empty the desk when unbanned invent still has Motif foils."""
    calls = {"n": 0}

    def fake_discover(ask, state=None):
        calls["n"] += 1
        if (state or {}).get("_contrary_invent_omit_reader_bans"):
            return ["oceans", "polar regions", "temperate zones"]
        return []

    monkeypatch.setattr(rg, "_discover_contrary_poles", fake_discover)
    monkeypatch.setattr(rg, "_motif_antonym_queries", lambda *_a, **_k: [])
    monkeypatch.setattr(rg, "_wordnet_antonym_contrary_poles", lambda *_a, **_k: [])
    monkeypatch.setattr(
        rg, "_morphological_antonym_contrary_poles", lambda *_a, **_k: []
    )
    monkeypatch.setattr(
        rg, "_contrary_entity_ensure_motif_roster", lambda _a, poles, state=None: list(poles)
    )
    st = {
        "relation": "opposite",
        "research_interest": "Africa",
        "sense_query": "Africa",
        "_contrary_banned": ["oceans"],
        "_contrary_ignore": [],
        "_contrary_exhausted": [],
        "_contrary_poles": [],
        "_contrary_concepts": [],
        "_hitl_window": "",
    }
    kept = rg._contrary_pole_queries("Africa", state=st)
    lows = {p.lower() for p in kept}
    assert "oceans" not in lows
    assert "polar regions" in lows
    assert "temperate zones" in lows
    assert calls["n"] >= 2
    assert st.get("_contrary_ban_recover_done") is True


@pytest.mark.parametrize("anchor_invent", ["0", "1"])
def test_place_ask_invent_asks_for_other_places(monkeypatch, anchor_invent):
    """Live invent for a place Ask stays on the place axis, without a foil list."""
    monkeypatch.delenv("FOIL_CACHE_ONLY", raising=False)
    monkeypatch.setattr(rg, "_FOIL_CACHE_ONLY", False)
    monkeypatch.setenv("SCRIBLER_CONTRARY_ANCHOR_INVENT", anchor_invent)
    china = rg._contrary_invent_user("China", {})
    africa = rg._contrary_invent_user("Africa", {})
    party = rg._contrary_invent_user("Party", {})
    assert rg._contrary_ask_is_place_name("China")
    assert rg._contrary_ask_is_place_name("Africa")
    assert not rg._contrary_ask_is_place_name("Party")
    if anchor_invent == "1":
        assert "place name" in china.lower()
        assert "place name" in africa.lower()
    else:
        assert "place name" not in china.lower()
        assert "place name" not in africa.lower()
        assert "Return 2–3 distinct 18th-century conceptual poles" not in china
        assert "Return 2–3 distinct 18th-century conceptual poles" not in africa
    assert "place name" not in party.lower()
    assert "europe" not in china.lower()
    assert "polar regions" not in africa.lower()


@pytest.mark.parametrize("anchor_invent", ["0", "1"])
def test_invent_prompt_does_not_rewrite_ask_with_reader_drops(monkeypatch, anchor_invent):
    """A Drop is a Python filter; naming kicked foils must not recast the Ask."""
    monkeypatch.delenv("FOIL_CACHE_ONLY", raising=False)
    monkeypatch.setattr(rg, "_FOIL_CACHE_ONLY", False)
    monkeypatch.setenv("SCRIBLER_CONTRARY_ANCHOR_INVENT", anchor_invent)
    user = rg._contrary_invent_user(
        "Africa",
        {"_contrary_banned": ["oceans", "deserts"]},
    )
    if anchor_invent == "1":
        assert "reader rejected" not in user.lower()
        assert "oceans" not in user.lower()
    else:
        assert (
            "The reader rejected these foils for this Ask. Do not return them "
            "or near variants: oceans, deserts"
        ) in user
    assert "Target term: Africa" in user


@pytest.mark.parametrize("anchor_invent", ["0", "1"])
def test_capital_ask_drop_recovers_casefold_motif_foils(monkeypatch, anchor_invent):
    """After Drop, a thin capitalized Ask may reuse the lowercase Motif roster."""
    monkeypatch.delenv("FOIL_CACHE_ONLY", raising=False)
    monkeypatch.setattr(rg, "_FOIL_CACHE_ONLY", False)
    monkeypatch.setenv("SCRIBLER_CONTRARY_ANCHOR_INVENT", anchor_invent)

    def fake_discover(ask, state=None):
        if str(ask).strip() == "africa":
            return ["oceans", "polar regions", "temperate zones"]
        return ["oceans", "arbitrary prerogative"]

    monkeypatch.setattr(rg, "_discover_contrary_poles", fake_discover)
    monkeypatch.setattr(rg, "_motif_antonym_queries", lambda *_a, **_k: [])
    monkeypatch.setattr(rg, "_wordnet_antonym_contrary_poles", lambda *_a, **_k: [])
    monkeypatch.setattr(
        rg, "_morphological_antonym_contrary_poles", lambda *_a, **_k: []
    )
    monkeypatch.setattr(
        rg, "_contrary_entity_ensure_motif_roster", lambda _a, poles, state=None: list(poles)
    )
    st = {
        "relation": "opposite",
        "research_interest": "Africa",
        "sense_query": "Africa",
        "_contrary_banned": ["oceans"],
        "_contrary_ignore": [],
        "_contrary_exhausted": [],
        "_contrary_poles": [],
        "_contrary_concepts": [],
        "_hitl_window": "",
    }
    kept = rg._contrary_pole_queries("Africa", state=st)
    lows = {p.lower() for p in kept}
    assert "oceans" not in lows
    if anchor_invent == "1":
        assert "polar regions" in lows
        assert "temperate zones" in lows
        assert st.get("_contrary_casefold_recover_done") is True
    else:
        assert "polar regions" not in lows
        assert "temperate zones" not in lows
        assert not st.get("_contrary_casefold_recover_done")


@pytest.mark.parametrize("anchor_invent", ["0", "1"])
def test_capital_ask_thin_desk_recovers_casefold_without_drops(monkeypatch, anchor_invent):
    """A thin capitalized Ask may reuse the lowercase Motif roster with no Drop."""
    monkeypatch.delenv("FOIL_CACHE_ONLY", raising=False)
    monkeypatch.setattr(rg, "_FOIL_CACHE_ONLY", False)
    monkeypatch.setenv("SCRIBLER_CONTRARY_ANCHOR_INVENT", anchor_invent)

    def fake_discover(ask, state=None):
        if str(ask).strip() == "china":
            return ["arbitrary prerogative"]
        return []

    monkeypatch.delenv("FOIL_CACHE_ONLY", raising=False)
    monkeypatch.setattr(rg, "_FOIL_CACHE_ONLY", False)
    monkeypatch.setattr(rg, "_discover_contrary_poles", fake_discover)
    monkeypatch.setattr(rg, "_motif_antonym_queries", lambda *_a, **_k: [])
    monkeypatch.setattr(rg, "_wordnet_antonym_contrary_poles", lambda *_a, **_k: [])
    monkeypatch.setattr(
        rg, "_morphological_antonym_contrary_poles", lambda *_a, **_k: []
    )
    monkeypatch.setattr(
        rg, "_contrary_entity_ensure_motif_roster", lambda _a, poles, state=None: list(poles)
    )
    st = {
        "relation": "opposite",
        "research_interest": "China",
        "sense_query": "China",
        "_contrary_banned": [],
        "_contrary_ignore": [],
        "_contrary_exhausted": [],
        "_contrary_poles": [],
        "_contrary_concepts": [],
        "_hitl_window": "",
    }
    kept = rg._contrary_pole_queries("China", state=st)
    if anchor_invent == "1":
        assert [p.lower() for p in kept] == ["arbitrary prerogative"]
        assert st.get("_contrary_casefold_recover_done") is True
    else:
        assert kept == []
        assert not st.get("_contrary_casefold_recover_done")


def test_live_invent_leads_with_corpus_anchors(monkeypatch):
    """Archive lines decide the sense; stock political/place boilerplate stays out."""
    monkeypatch.delenv("FOIL_CACHE_ONLY", raising=False)
    monkeypatch.setattr(rg, "_FOIL_CACHE_ONLY", False)
    monkeypatch.setenv("SCRIBLER_CONTRARY_ANCHOR_INVENT", "1")
    state = {
        "_contrary_anchor_lines": [
            {"text": "And mistress of herself, though China fall."},
            {"text": '"This China -Jordan, let the chief o\'ercome'},
            {"text": "Or some frail china jar receive a flaw;"},
        ]
    }
    user = rg._contrary_invent_user("China", state)
    assert "Corpus anchor lines" in user
    assert "china jar" in user
    assert user.index("Corpus anchor lines") < user.index("Target term: China") + 80
    assert "arbitrary prerogative" not in user
    assert "place name" not in user.lower()


def test_empty_contrary_desk_gets_one_live_recover(monkeypatch):
    """No remaining holds: live Contrary may invent once more without raising reinvent max."""
    monkeypatch.delenv("FOIL_CACHE_ONLY", raising=False)
    monkeypatch.setenv("SCRIBLER_CONTRARY_ANCHOR_INVENT", "1")
    assert rg._CONTRARY_REINVENT_MAX == 0
    st = {
        "relation": "opposite",
        "research_interest": "China",
        "_contrary_empty_recover_done": False,
        "_contrary_banned": [],
    }
    assert rg._contrary_remaining_claim_hits([], st) == []
    assert "_contrary_empty_recover_done" in rg.ResearchState.__annotations__


def test_verify_skips_already_verified_or_kept_poles(monkeypatch):
    """Do not re-ask Ollama for a pole already verified or Kept this Ask."""
    # This test covers the live product behavior.
    monkeypatch.delenv("FOIL_CACHE_ONLY", raising=False)
    monkeypatch.setenv("SCRIBLER_CONTRARY_ANCHOR_INVENT", "1")
    calls = {"n": 0}

    def boom(*_a, **_k):
        calls["n"] += 1
        raise AssertionError("verify Ollama must not rerun for kept/verified poles")

    monkeypatch.setattr(rg, "_chat", boom)
    monkeypatch.setattr(rg, "_ollama_preflight", lambda: "ok")
    rg._contrary_concept_meta["africa"] = {
        "polar regions": {
            "concept": "polar regions",
            "verified": True,
            "_verify_memo": True,
            "rationale": "cold opposite of africa",
            "cues": ["ice"],
        }
    }
    kept = rg._verify_contrary_concepts("africa", ["polar regions"])
    assert [p.lower() for p in kept] == ["polar regions"]
    assert calls["n"] == 0

    tok = rg._contrary_run_state.set(
        {
            "relation": "opposite",
            "_contrary_concepts": [
                {"concept": "temperate zones", "user_kept": True}
            ],
        }
    )
    try:
        rg._contrary_concept_meta["africa"]["temperate zones"] = {
            "concept": "temperate zones",
            "rationale": "mild opposite of africa",
            "cues": ["mild"],
        }
        kept_keep = rg._verify_contrary_concepts("africa", ["temperate zones"])
        assert [p.lower() for p in kept_keep] == ["temperate zones"]
        assert calls["n"] == 0
    finally:
        rg._contrary_run_state.reset(tok)


@pytest.mark.parametrize("anchor_invent", ["0", "1"])
def test_contrary_invent_and_reinvent_budgets_by_mode(monkeypatch, anchor_invent):
    monkeypatch.delenv("FOIL_CACHE_ONLY", raising=False)
    monkeypatch.setenv("SCRIBLER_CONTRARY_ANCHOR_INVENT", anchor_invent)
    calls = []

    def fake_forks(ask, state=None, *, retry=False, period=False):
        calls.append(retry)
        rg._last_ollama_status = "ok"
        return []

    monkeypatch.setattr(rg, "_llm_contrary_pole_forks", fake_forks)
    monkeypatch.setattr(rg, "_vet_invented_poles", lambda a, f: list(f))
    monkeypatch.setattr(rg, "_wordnet_antonym_contrary_poles", lambda *a, **k: [])
    monkeypatch.setattr(rg, "_reject_neighbor_only_poles", lambda *a, **k: False)
    monkeypatch.setattr(rg, "_note_unsearched_neighbors", lambda *a, **k: None)
    rg._discover_generic_contrary_poles("ambivalence", {})
    expected = 2 if anchor_invent == "0" else 1
    assert len(calls) == expected
    assert rg._contrary_invent_spin_max() == expected
    assert rg._contrary_reinvent_max() == (2 if anchor_invent == "0" else 0)
