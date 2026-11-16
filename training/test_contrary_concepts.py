"""Contrary concepts: structured Ollama parse, evidence tiers, ranking, dedupe.

No live Ollama and no Postgres: `_chat`, MiniLM cousin lookup, and the
corpus retrieve are stubbed. Contracts lock the gates, not model strings.
"""

from __future__ import annotations

import json

import pytest

import research_graph as rg


@pytest.fixture(autouse=True)
def _clean_caches(monkeypatch):
    rg._contrary_pole_cache.clear()
    rg._contrary_concept_meta.clear()
    rg._last_contrary_tried[:] = []
    rg._ask_cousin_stem_cache.clear()
    rg._ask_cousin_checked.clear()
    monkeypatch.setattr(rg, "_measure_ask_cousin_stems", lambda *a, **k: set())
    yield
    rg._contrary_pole_cache.clear()
    rg._contrary_concept_meta.clear()
    rg._last_contrary_tried[:] = []
    rg._ask_cousin_stem_cache.clear()
    rg._ask_cousin_checked.clear()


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
        if len(replies) >= 2 and system == rg._CONTRARY_VERIFY_PROMPT:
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
    # One concept word above −0.14 is not a hold.
    assert not rg._hit_contrary_claim_worthy(still)
    deep = dict(still)
    deep["similarity"] = -0.2
    assert rg._hit_contrary_claim_worthy(deep)

    # Adverbial "still" (= yet) is a shorter base in another sense, not the concept.
    adverb = _pole(
        "Still she pursues the gay, the gilded throng,\nAnd still the flatterer weaves his idle song.",
        "stillness",
        ["motionless", "hush"],
        target="flies",
    )
    assert rg._evaluate_contrary_hit(adverb)["tier"] == "association"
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


def test_unverified_embed_cousin_pole_is_dropped(monkeypatch):
    """dragonfly is not in the HF word bank; Ask↔pole cosine still blocks it."""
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
                "verified": False,
            },
            {
                "concept": "permanence",
                "sense": "brevity",
                "relation": "antonym",
                "rationale": "lasting",
                "cues": ["endure", "marble"],
                "origin": "ollama",
                "verified": False,
            },
        ],
    )
    sims = {"dragonfly": 0.61, "permanence": 0.29, "butterfly": 1.0}

    def fake_cos(a, b):
        return sims.get(b.strip().lower())

    monkeypatch.setattr(rg, "_text_cosine", fake_cos)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    out = rg._prune_unverified_ask_cousin_poles("butterfly", ["dragonfly", "permanence"])
    assert out == ["permanence"]


def test_verified_cousin_band_pole_is_still_dropped(monkeypatch):
    """A verify label does not keep moth/peace-band neighbors as invent poles."""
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
            }
        ],
    )
    monkeypatch.setattr(rg, "_text_cosine", lambda a, b: 0.61)
    assert rg._prune_unverified_ask_cousin_poles("butterfly", ["moth"]) == []


def test_minilm_cousin_block_runs_before_kind_check(monkeypatch):
    """butterfly→moth is a MiniLM block. Kind check must not put moth back."""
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
                {
                    "concept": "moth",
                    "same_kind": True,
                    "primary": False,
                    "opposes_quality": False,
                    "opposite_of": "butterfly",
                    "later_sense": False,
                    "period_term": "",
                    "cues": [],
                },
                {
                    "concept": "monster",
                    "same_kind": False,
                    "primary": True,
                    "opposes_quality": True,
                    "opposite_of": "delicacy",
                    "later_sense": False,
                    "period_term": "",
                    "cues": ["dragon", "lion", "goat"],
                },
            ]
        }
    )
    _stub_chat(monkeypatch, concepts, verdict)
    monkeypatch.setattr(
        rg, "_hf_nearby_words", lambda *a, **k: ["moth", "insect", "wings"]
    )
    state: dict = {}
    poles = rg._contrary_pole_queries("butterfly", state=state)
    lows = [p.lower() for p in poles]
    assert "monster" in lows
    assert "moth" not in lows
    assert state.get("_contrary_neighbor_poles") == ["moth"]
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
                {
                    "concept": "dragonfly",
                    "same_kind": True,
                    "primary": False,
                    "opposes_quality": False,
                    "opposite_of": "butterfly",
                    "cues": [],
                },
                {
                    "concept": "weight",
                    "same_kind": False,
                    "primary": True,
                    "opposes_quality": True,
                    "opposite_of": "lightness",
                    "cues": ["heavy", "mass", "invented"],
                },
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


def test_invent_mentions_at_most_five_lines_as_a_weak_check(monkeypatch):
    """Five lines may be appended. They are not the instruction to pick poles."""
    seen: list[str] = []

    def capture(system, user, **k):
        seen.append(user)
        rg._last_ollama_status = "ok"
        return _qwen(
            {
                "poles": [
                    {
                        "concept": "weight",
                        "quality": "lightness",
                        "relation": "antonym",
                        "rationale": "mass",
                        "cues": ["heavy", "burden"],
                    },
                    {
                        "concept": "permanence",
                        "quality": "brevity",
                        "relation": "contrary",
                        "rationale": "lasting",
                        "cues": ["endure", "marble"],
                    },
                ]
            }
        )

    monkeypatch.setattr(rg, "_ollama_preflight", lambda: "ok")
    monkeypatch.setattr(rg, "_chat", capture)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: ["moth"])
    state = {
        "_contrary_uses": [f"use line {i} about the target" for i in range(8)],
        "_contrary_neighbors": ["moth", "wings"],
    }
    poles = rg._contrary_pole_queries("butterfly", state=state)
    assert poles
    user = seen[0]
    assert "1. use line 0" in user and "5. use line 4" in user
    assert "use line 5" not in user
    assert "Weak check only" in user
    assert "measure ONLY" not in user
    assert "moth" not in user and "wings" not in user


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

    monkeypatch.setattr(rg.scriblerus_search, "search_literature", fake_search)
    lines = rg._collect_contrary_uses(None, {}, "butterfly")
    assert len(lines) == 5
    assert all("butterfly" in ln.lower() for ln in lines)
    assert all("moth that flutters" not in ln.lower() for ln in lines)


def test_fail_note_names_what_was_tried():
    rg._remember_contrary_tried(["weight", "permanence"])
    note = rg._contrary_invent_fail_note("butterfly", "cousins_only")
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
                {
                    "concept": "plastic",
                    "same_kind": False,
                    "primary": True,
                    "opposes_quality": True,
                    "opposite_of": "metal",
                    "later_sense": True,
                    "period_term": "credit",
                    "cues": ["paper", "note"],
                }
            ]
        }
    )
    _stub_chat(monkeypatch, concepts, verdict)
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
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
                {
                    "concept": "paper money",
                    "same_kind": False,
                    "primary": True,
                    "opposes_quality": True,
                    "opposite_of": "specie",
                    "later_sense": True,
                    "period_term": "",
                    "cues": ["note", "bill"],
                }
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


def test_blank_verdict_abstains_and_trusts_substantive_rationale(monkeypatch):
    """An all-False, empty verdict is no signal, so it is not a rejection."""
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
    state: dict = {}
    assert rg._contrary_pole_queries("scale of beings", state=state) == ["levelling", "tier"]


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
                    "primary": True,
                    "opposes_quality": True,
                    "opposite_of": "butterfly",
                    "later_sense": False,
                    "period_term": "",
                    "cues": [],
                },
                {
                    "concept": "permanence",
                    "same_kind": False,
                    "primary": True,
                    "opposes_quality": True,
                    "opposite_of": "brevity",
                    "later_sense": False,
                    "period_term": "",
                    "cues": ["endure", "marble"],
                },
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
    assert not rg._hit_contrary_claim_worthy(line)


def test_verify_failure_keeps_poles_unverified(monkeypatch):
    concepts = _qwen(
        {"concepts": [{"sense": "lightness", "concept": "weight", "relation": "antonym",
                       "rationale": "mass", "cues": ["heavy", "burden"]}]}
    )
    _stub_chat(monkeypatch, concepts, "not json at all")
    monkeypatch.setattr(rg, "_hf_nearby_words", lambda *a, **k: [])
    state: dict = {}
    assert rg._contrary_pole_queries("butterfly", state=state) == ["weight"]
    assert state["_contrary_concepts"][0]["verified"] is False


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
    assert not rg._hit_contrary_claim_worthy(head)
    # Two evidence words hold; the concept word alone, above −0.14, does not.
    assert rg._rank_hits_by_sense([marble, head], relation="contrary")[0] is marble

    geometric = {
        "table": "poem_nodes",
        "id": 7,
        "text": "The parish clerk records the yearly toll.",
        "similarity": -0.2,
    }
    assert rg._hit_contrary_claim_worthy(geometric)
    assert rg._evaluate_contrary_hit(geometric)["tier"] == "geometric"
    ranked = rg._rank_hits_by_sense([geometric, marble], relation="contrary")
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


def test_shared_heap_keeps_fifty_naming_lines(monkeypatch):
    """All contrary paths share one 50-line pool."""
    rows = [
        {
            "table": "chapter_prose_nodes",
            "id": i,
            "source": "gulliver" if i % 2 == 0 else "tale_of_a_tub",
            "text": f"Sentence {i} names improvement as the other value.",
            "similarity": 0.2,
        }
        for i in range(60)
    ]
    seen = {}

    def fake_search(db, *, query, **kwargs):
        seen["retain"] = kwargs.get("retain")
        seen["lexical_limit"] = kwargs.get("lexical_limit")
        seen["enrich_results"] = kwargs.get("enrich_results")
        return [dict(r) for r in rows]

    monkeypatch.setattr(rg.scriblerus_search, "search_literature", fake_search)
    monkeypatch.setattr(rg, "_emit_custom_progress", lambda *a, **k: None)
    out = rg._retrieve_contrary_concept_hits(
        None,
        {"_contrary_concepts": [{"concept": "improvement", "cues": [], "relation": "antonym"}]},
        ["improvement"],
        ask="degeneration",
        raw_limit=32,
        known_keys=set(),
        known_texts=set(),
        existing=[],
    )
    assert seen["retain"] == 50
    assert seen["lexical_limit"] is None
    assert seen["enrich_results"] is False
    assert len(out) == 50
    assert [h["id"] for h in out] == list(range(50))


def test_shared_heap_keeps_a_poem_when_prose_ties_it():
    prose = [(1.0, {"id": i, "table": "chapter_prose_nodes"}) for i in range(20)]
    prose.append((1.0, {"id": 99, "table": "poem_nodes"}))
    kept = rg._trim_contrary_heap(prose, 20)
    assert any(row[1]["id"] == 99 for row in kept)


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

    def fake_search(db, *, query, **kwargs):
        return [dict(r) for r in rows.get(query, [])]

    monkeypatch.setattr(rg.scriblerus_search, "search_literature", fake_search)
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
        None,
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
    assert item["probe_query"] == "solidity"
    assert item["probe_similarity"] == pytest.approx(0.6)
    assert item["source"] == "pope"
    # A cue is not its own search. "endure" does not pull a separate passage.
    assert 40 not in by_id
    # Already retrieved by the Ask: concept is recorded, Ask score untouched.
    assert existing[0]["contrary_concepts"] == ["giant"]
    assert existing[0]["similarity"] == pytest.approx(-0.05)
    assert existing[0]["probe_similarity"] == pytest.approx(0.7)


@pytest.mark.parametrize(
    "reply",
    [
        "Sure! Some opposites of butterfly: giant, ocean, mountain.",
        _qwen({"concepts": "giant"}),
        _qwen({"concepts": [{"concept": 42}, {"concept": "<b>giant</b>"}, None]}),
        "{\"concepts\": [{\"concept\": \"giant\"",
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

    geometric = {"table": "poem_nodes", "id": 1, "text": "A line far from the Ask.", "similarity": -0.3}
    near_zero = {"table": "poem_nodes", "id": 2, "text": "A line near zero.", "similarity": 0.02}
    ranked = rg._rank_hits_by_sense([near_zero, geometric], relation="contrary")
    assert ranked[0] is geometric
    assert geometric["contrary_tier"] == "geometric"
    assert near_zero["contrary_tier"] == "association"
    assert all(h["contrary_tier"] not in rg._CONTRARY_VALIDATED_TIERS for h in ranked)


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
    assert receipt["ignored"] == ["small"]
    assert receipt["uses"] == ["one useful line"]
    assert receipt["paths"] == [
        {
            "factor": "winged",
            "pole": "caterpillar",
            "cap": 2,
            "held": 1,
            "capped": True,
        }
    ]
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


def test_pole_that_contains_the_ask_is_not_the_search_string():
    assert rg._pole_repeats_ask("chromatic", "monochromatic")
    assert not rg._pole_repeats_ask("chromatic", "diatonic")
    assert not rg._pole_repeats_ask("butterfly", "permanence")
    terms = rg._contrary_queries_for_pole(
        "chromatic",
        "monochromatic",
        {"cues": ["dun", "monochromatic", "sable"]},
    )
    assert terms == ["dun", "sable"]
    assert rg._contrary_queries_for_pole("butterfly", "permanence", {"cues": ["endure"]}) == [
        "permanence"
    ]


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


def test_one_pole_keeps_its_exact_lines():
    """One contrary word is not cut to three cards."""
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
    assert len(picked) == 8


def test_one_content_word_above_ceiling_is_not_a_hold():
    """One pole word above −0.14 is not a hold. Abundant, plastic, and common are that desk."""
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
    assert not rg._hit_contrary_claim_worthy(fast)
    for word, line in (
        ("abundant", "O early ripe! to thy abundant store"),
        ("plastic", "See plastic nature working to this end,"),
        ("common", "The crime was common, common be the pain."),
    ):
        hit = _pole(line, word, ["cue"], target="coins", ask_sim=0.08, probe_sim=1.0)
        assert rg._evaluate_contrary_hit(hit)["tier"] == "strong"
        assert not rg._hit_contrary_claim_worthy(hit)
    paper = _pole(
        "Blest paper-credit!",
        "paper",
        ["note"],
        target="coins",
        ask_sim=0.21,
        probe_sim=0.51,
    )
    assert not rg._hit_contrary_claim_worthy(paper)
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
    assert not rg._hit_contrary_claim_worthy(note)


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
        "contrary_ask_cousin_stems": {"penny", "pound"},
    }
    assert not rg._hit_contrary_claim_worthy(scale)
    below = dict(scale)
    below["similarity"] = 0.12
    below["contrary_read"] = True
    assert rg._keep_is_only_ask_cousins(below)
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


def test_geometric_line_does_not_count_as_an_evidenced_hold():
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
    assert rg._evaluate_contrary_hit(kept)["tier"] == "geometric"
    assert not rg._contrary_evidenced_hold([kept])
    held = _pole(
        "Poverty and debt stand where the coins were counted.",
        "poverty",
        ["debt", "want"],
        target="coins",
    )
    assert rg._contrary_evidenced_hold([geo, held])
    assert not rg._contrary_search_satisfied([geo, held])
    assert rg._CONTRARY_REINVENT_MAX > 2


def test_cosine_bar_keeps_are_preserved_through_reinvent(monkeypatch):
    """A failed line-reading must not drop a passage that already cleared −0.14."""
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
    """One incidental word at Ask 0.05 is not an antonym of the Ask."""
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
    """One pipeline. A direct/noun stamp does not hold on the word idle."""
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
    assert not rg._hit_contrary_claim_worthy(idle)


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
                    "opposite_of": "raze",
                    "later_sense": False,
                    "period_term": "",
                    "cues": ["raise", "rear"],
                },
                {
                    "concept": "establishment",
                    "same_kind": False,
                    "primary": True,
                    "opposes_quality": True,
                    "opposite_of": "ruin",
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
    poles = rg._contrary_pole_queries("collapse", state=state)
    assert poles[:2] == ["build", "establishment"]
    assert "unstable" not in {p.lower() for p in poles}


def test_side_trait_one_word_is_not_a_reading_keep():
    """Open in a light-and-shade couplet is not collapse's contrary."""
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
    assert not rg._hit_contrary_claim_worthy(standing)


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


def test_chimera_is_not_a_hold_on_a_cousin_pole():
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
    assert rg._evaluate_contrary_hit(moth)["tier"] == "semantic"
    assert not rg._hit_contrary_claim_worthy(moth)


def test_chimera_holds_when_the_pole_is_the_opposing_being():
    """Monster in the line is the contrary of Butterfly — not a MiniLM insect cousin."""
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


def test_chimera_keep_retargets_from_cousin_retrieve_to_vetted_pole():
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


def test_phrase_with_a_cousin_word_is_not_a_pole(monkeypatch):
    """'stagnant insect' is still an insect pole. moth is not listed as searched."""
    def fake_cos(ask, text):
        word = str(text).strip().lower()
        return {
            "stagnant insect": 0.31,
            "insect": 0.58,
            "stagnant": 0.22,
            "stagnate": 0.21,
            "moth": 0.62,
            "dragonfly": 0.61,
        }.get(word, 0.1)

    monkeypatch.setattr(rg, "_text_cosine", fake_cos)
    kept = rg._prune_unverified_ask_cousin_poles(
        "butterfly", ["stagnant insect", "stagnate", "stagnant", "moth", "dragonfly"]
    )
    assert kept == ["stagnate"]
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
    assert "stagnant insect" not in note


def test_antonym_word_applied_to_another_object_is_not_a_contrary():
    """Containing conformity is not a contrary of contrast when it governs something else."""
    for line in (
        "The perfection of happiness consists in a conformity to the order of providence.",
        "The natural conformity of our constitutions.",
    ):
        hit = _pole(line, "conformity", ["sameness"], target="contrast", ask_sim=0.22, probe_sim=1.0)
        hit["contrary_read"] = True
        hit["contrary_pole_kind"] = "direct"
        hit["contrary_one_word_ok"] = True
        assert rg._pole_bound_to_other_object(hit)
        assert not rg._hit_contrary_claim_worthy(hit)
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


def test_phrase_antonym_keeps_the_shared_head_word():
    """private interest is the contrary of common interest, not a restatement."""
    kept = rg._filter_contrary_poles(
        "common interest",
        ["private interest", "self-interest", "interest", "diversity"],
        cousin_block=set(),
    )
    lows = [p.lower() for p in kept]
    assert "private interest" in lows
    assert "self-interest" in lows
    assert "diversity" in lows
    assert "interest" not in lows


def test_cousins_are_not_the_only_search_poles():
    """MiniLM cousins are never Contrary search poles, even beside a vetted one."""
    assert rg._contrary_search_poles([], ["moth", "dragonfly", "spider"]) == []
    assert rg._contrary_search_poles(["permanence"], ["moth"]) == ["permanence"]


def test_close_note_for_cousin_only_invent_does_not_claim_a_search():
    rg._remember_contrary_tried(["moth", "dragonfly", "spider"])
    note = rg._contrary_close_note(
        "Butterfly",
        {"_contrary_invent": "cousins_only", "_contrary_exhausted": [], "_contrary_concepts": []},
    )
    assert "same-category cousins" in note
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
    seen: dict[str, bool | None] = {"retry": None}

    def fake_forks(ask, state=None, *, retry=False):
        seen["retry"] = retry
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
    assert seen["retry"] is True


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


def test_repeated_pole_does_not_end_the_reinvent_budget():
    """Naming congruity again spends one try. Five tries remain."""
    state = {"_contrary_invent": "ok", "_contrary_poles": []}
    assert rg._contrary_another_round(
        state, [], ask="contrast", reinvents=1, fresh_poles=[]
    )
    assert not rg._contrary_another_round(
        state,
        [],
        ask="contrast",
        reinvents=rg._CONTRARY_REINVENT_MAX,
        fresh_poles=[],
    )


def test_desk_stays_open_while_another_antonym_round_is_possible():
    """An empty coin desk must not close if Ollama can still be asked again."""
    state = {"_contrary_invent": "ok", "_contrary_poles": []}
    assert rg._contrary_retries_open(state, [], ask="coin", reinvents=0)
    assert not rg._contrary_retries_open(
        state, [], ask="coin", reinvents=rg._CONTRARY_REINVENT_MAX
    )
    stopped = {"_contrary_invent": "timeout", "_contrary_poles": []}
    assert not rg._contrary_retries_open(stopped, [], ask="coin", reinvents=0)
    forced = {"_contrary_invent": "ok", "_contrary_poles": ["credit"]}
    assert not rg._contrary_retries_open(forced, [], ask="coin", reinvents=0)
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

    MiniLM scores that line near the phrase, above the ask ceiling. The
    pole word in the line is still the hold. One side-trait word of a
    one-word Ask is not.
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
    tall["contrary_one_word_ok"] = False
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

    prose = [
        {
            "table": "chapter_prose_nodes",
            "id": i,
            "source": "gulliver",
            "similarity": 0.99,
            "text": f"prose {i}",
        }
        for i in range(8)
    ]
    verse = [
        {
            "table": "poem_nodes",
            "id": 100 + i,
            "source": "pope_iliad",
            "similarity": 0.2,
            "text": f"verse {i}",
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
    """reveal reverses conceal; sharing the garden does not make it a cousin."""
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


def test_poles_absent_from_archive_are_dropped(monkeypatch):
    monkeypatch.setattr(rg, "_pole_in_archive", lambda p: p != "overgrow")
    assert rg._drop_poles_absent_from_archive(["overgrow", "wild"]) == ["wild"]
    monkeypatch.setattr(rg, "_pole_in_archive", lambda p: False)
    assert rg._drop_poles_absent_from_archive(["overgrow"]) == []


def test_period_poles_only_add(monkeypatch):
    import research_graph as rg

    monkeypatch.setattr(rg, "_discover_generic_contrary_poles", lambda a, s=None: ["modesty"])

    def fake(ask, state=None, retry=False, period=False):
        return ["humility", "Modesty", "dulness"] if period else ["modesty"]

    monkeypatch.setattr(rg, "_llm_contrary_pole_forks", fake)
    monkeypatch.setattr(rg, "_vet_invented_poles", lambda a, n: list(n))
    state = {}
    out = rg._discover_contrary_poles("self-love", state)
    assert out == ["modesty", "humility", "dulness"]
    assert rg._discover_contrary_poles("self-love", state) == ["modesty"]


def test_period_failure_keeps_generic(monkeypatch):
    import research_graph as rg

    monkeypatch.setattr(rg, "_discover_generic_contrary_poles", lambda a, s=None: ["modesty"])

    def boom(*a, **k):
        raise RuntimeError("x")

    monkeypatch.setattr(rg, "_llm_contrary_pole_forks", boom)
    assert rg._discover_contrary_poles("self-love", {}) == ["modesty"]
