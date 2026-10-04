"""Line scansion exams: desk gold vs CMU, form kinship, place prior."""

from __future__ import annotations

from training.scansion import (
    classify_poem_forms,
    evaluate_scansion,
    gold_feet,
    kinship_exam,
    line_scansion_exam,
    overlay_meter_template,
    predict_feet_from_stress,
    predicted_substitution_map,
    stressed_chime_exam,
    variation_prior,
)


def _line(lid: str, poem: str, text: str, feet: list, meter: str = "iambic") -> dict:
    return {
        "record_type": "line",
        "id": lid,
        "poem_id": poem,
        "text": text,
        "meter": meter,
        "feet": feet,
        "next_line_id": None,
    }


def _feet(*types: str, dominant: str = "iamb") -> list[dict]:
    out = []
    for i, t in enumerate(types, start=1):
        out.append(
            {
                "position": i,
                "foot_type": t,
                "substitution": t != dominant,
            }
        )
    return out


def _link(lid: str, typ: str, a: str, b: str) -> dict:
    return {
        "record_type": "link",
        "id": lid,
        "type": typ,
        "spans": [{"line_id": a}, {"line_id": b}],
    }


def test_cmu_chunk_names_iamb_and_trochee():
    iambs = predict_feet_from_stress([0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dominant="iamb")
    assert [f["foot_type"] for f in iambs] == ["iamb"] * 5
    assert not any(f["substitution"] for f in iambs)
    inv = predict_feet_from_stress([1, 0, 0, 1, 0, 1, 0, 1, 0, 1], dominant="iamb")
    assert inv[0]["foot_type"] == "trochee"
    assert inv[0]["substitution"]
    assert inv[1]["foot_type"] == "iamb"


def test_forms_couplet_vs_blank():
    pope = [
        _line("p1", "pope", "True ease in writing comes from art, not chance,", _feet("iamb", "iamb")),
        _line("p2", "pope", "As those move easiest who have learned to dance.", _feet("iamb", "iamb")),
        _link("r1", "end_rhyme", "p1", "p2"),
    ]
    milton = [
        _line("m1", "milton", "Of Mans First Disobedience, and the Fruit", _feet("iamb", "iamb", "iamb")),
        _line("m2", "milton", "Of that Forbidden Tree, whose mortal tast", _feet("trochee", "iamb", "iamb")),
        _link("e1", "enjambment", "m1", "m2"),
    ]
    forms = classify_poem_forms(pope + milton)
    assert forms["pope"] == "couplet"
    assert forms["milton"] == "blank"


def test_unpaired_scanned_line_counts_in_exam():
    recs = [
        _line(
            "a1",
            "addison",
            "For lo! the wretch, whose vile, whose idle toil",
            _feet("iamb", "iamb", "iamb", "iamb", "iamb"),
        ),
        _line(
            "a2",
            "addison",
            "A thousand nameless nameless things employ",
            _feet("iamb", "iamb", "iamb", "iamb", "iamb"),
        ),
    ]
    exam = line_scansion_exam(recs)
    assert exam["available"]
    assert exam["n_scanned_lines"] == 2
    assert exam["n_gold_feet"] >= 10


def test_place_prior_holdout_does_not_use_held_poem():
    recs = [
        _line("p1", "pope", "x", _feet("trochee", "iamb", "iamb")),
        _line("p2", "pope", "y", _feet("iamb", "iamb", "iamb")),
        _link("r", "end_rhyme", "p1", "p2"),
        _line("a1", "addison", "z", _feet("iamb", "iamb", "iamb")),
        _line("a2", "addison", "w", _feet("iamb", "iamb", "iamb")),
        _link("r2", "end_rhyme", "a1", "a2"),
    ]
    forms = classify_poem_forms(recs)
    prior = variation_prior(recs, forms, holdout_poem="pope")
    pos1 = (prior.get("couplet") or {}).get(1) or {}
    # Held-out Pope inversion must not dominate Addison-only prior.
    assert pos1.get("trochee", 0) < 0.5


def test_gold_feet_skip_synthetic():
    ln = _line(
        "x",
        "p",
        "hello",
        [
            {"position": 1, "foot_type": "iamb", "substitution": False},
            {"position": 2, "foot_type": "trochee", "substitution": True, "synthetic": True},
        ],
    )
    g = gold_feet(ln)
    assert len(g) == 1
    assert g[0]["foot_type"] == "iamb"


def test_evaluate_scansion_reports_jobs():
    recs = [
        _line(
            "p1",
            "pope",
            "True ease in writing comes from art, not chance",
            _feet("iamb", "iamb", "iamb", "iamb", "iamb"),
        ),
        _line(
            "p2",
            "pope",
            "As those move easiest who have learned to dance",
            _feet("iamb", "iamb", "iamb", "iamb", "iamb"),
        ),
        _link("r1", "end_rhyme", "p1", "p2"),
        _link("a1", "assonance", "p1", "p2"),
    ]
    report = evaluate_scansion(recs)
    assert report["available"]
    assert report["line"]["available"]
    assert report["word"]["available"]
    assert report["word"]["n_pairs"] == 1
    assert report["word"]["n_cmu_last_word_rhyme"] == 1
    chime = stressed_chime_exam(recs)
    assert chime["available"]
    assert chime["n_links"] >= 1


def test_word_rhyme_exam_skips_blank_verse():
    recs = [
        _line("m1", "milton", "Of Mans First Disobedience, and the Fruit", _feet("iamb", "iamb")),
        _line("m2", "milton", "Of that Forbidden Tree, whose mortal tast", _feet("iamb", "iamb")),
        _link("e1", "enjambment", "m1", "m2"),
        _line("p1", "pope", "True ease in writing comes from art, not chance", _feet("iamb")),
        _line("p2", "pope", "As those move easiest who have learned to dance", _feet("iamb")),
        _link("r1", "end_rhyme", "p1", "p2"),
    ]
    from training.scansion import word_rhyme_exam

    w = word_rhyme_exam(recs)
    assert w["available"]
    assert w["n_pairs"] == 1
    assert "milton" not in {r["poem_id"] for r in w["by_poem"]}


def test_template_restores_iamb_when_cmu_invents_spondee():
    cmu = predict_feet_from_stress([0, 1, 1, 1, 0, 1, 0, 1, 0, 1], dominant="iamb")
    assert cmu[1]["foot_type"] == "spondee"
    live = overlay_meter_template(
        cmu,
        dominant="iamb",
        place_by_pos={1: {"iamb": 0.88, "trochee": 0.12}, 2: {"iamb": 0.95}},
        follow_by_pos={},
    )
    assert live[0]["foot_type"] == "iamb"
    assert live[1]["foot_type"] == "iamb"
    assert not live[1]["substitution"]


def test_desk_allows_foot1_trochee_when_cmu_proposes_it():
    cmu = predict_feet_from_stress([1, 0, 0, 1, 0, 1, 0, 1, 0, 1], dominant="iamb")
    assert cmu[0]["foot_type"] == "trochee"
    live = overlay_meter_template(
        cmu,
        dominant="iamb",
        place_by_pos={1: {"iamb": 0.88, "trochee": 0.12}},
        follow_by_pos={},
    )
    assert live[0]["foot_type"] == "trochee"
    assert live[0]["substitution"]
    assert live[1]["foot_type"] == "iamb"


def test_follow_prior_beats_place_when_n_is_enough():
    cmu = [{"position": 1, "foot_type": "trochee", "substitution": True}]
    live = overlay_meter_template(
        cmu,
        dominant="iamb",
        place_by_pos={1: {"iamb": 0.99, "trochee": 0.01}},
        follow_by_pos={1: {"trochee": {"n": 20, "follow": 16, "rate": 0.8}}},
    )
    assert live[0]["foot_type"] == "trochee"


def test_predicted_map_empty_without_prior():
    assert predicted_substitution_map("True ease in writing comes from art, not chance") == {}


def test_predicted_map_uses_place_prior(monkeypatch):
    prior = {
        "by_form": {"couplet": {"1": {"iamb": 0.88, "trochee": 0.12}}},
        "follow": {},
    }

    def fake_stress(_text):
        return [1, 0, 1, 1]

    monkeypatch.setattr("prosody_analyzer.get_stress_pattern", fake_stress)
    monkeypatch.setattr(
        "training.scansion.predict_feet_from_stress",
        lambda stress, dominant="iamb", **k: [
            {"position": 1, "foot_type": "trochee", "substitution": True},
            {"position": 2, "foot_type": "spondee", "substitution": True},
        ],
    )
    got = predicted_substitution_map("anything", scansion_prior=prior)
    assert got.get(1) == "trochee"
    assert 2 not in got


def test_desk_spondee_is_kept_when_you_marked_it():
    cmu = predict_feet_from_stress([0, 1, 1, 1, 0, 1, 0, 1, 0, 1], dominant="iamb")
    assert cmu[1]["foot_type"] == "spondee"
    live = overlay_meter_template(
        cmu,
        dominant="iamb",
        place_by_pos={2: {"iamb": 0.85, "spondee": 0.15}},
        follow_by_pos={},
    )
    assert live[1]["foot_type"] == "spondee"
    assert live[1]["substitution"]


def test_predicted_map_keeps_desk_spondee(monkeypatch):
    prior = {
        "by_form": {"couplet": {"2": {"iamb": 0.85, "spondee": 0.15}}},
        "follow": {},
    }
    monkeypatch.setattr("prosody_analyzer.get_stress_pattern", lambda _t: [0, 1, 1, 1])
    monkeypatch.setattr(
        "training.scansion.predict_feet_from_stress",
        lambda stress, dominant="iamb", **k: [
            {"position": 1, "foot_type": "iamb", "substitution": False},
            {"position": 2, "foot_type": "spondee", "substitution": True},
        ],
    )
    got = predicted_substitution_map("anything", scansion_prior=prior)
    assert got.get(2) == "spondee"


def test_desk_spondee_counts_as_unique_rhythm_even_with_prior():
    from prosody_analyzer import unique_rhythm_score

    feet = [
        {"position": 1, "foot_type": "iamb", "substitution": False},
        {"position": 2, "foot_type": "spondee", "substitution": True},
    ]
    prior = {"by_form": {"couplet": {"1": {"iamb": 1.0}}}, "follow": {}}
    score = unique_rhythm_score(
        [],
        [],
        query_feet=feet,
        candidate_feet=feet,
        scansion_prior=prior,
    )
    assert score > 0.5


def test_unique_rhythm_uses_predicted_inversions(monkeypatch):
    from prosody_analyzer import unique_rhythm_score

    monkeypatch.setattr(
        "training.scansion.predicted_substitution_map",
        lambda text, scansion_prior=None, **k: {1: "trochee"},
    )
    prior = {"by_form": {"couplet": {"1": {"trochee": 0.12}}}, "follow": {}}
    score = unique_rhythm_score(
        [],
        [],
        query_text="line a",
        candidate_text="line b",
        scansion_prior=prior,
    )
    assert score > 0.5


def test_inline_sound_is_equal_mean_of_three(monkeypatch):
    from training.scansion import inline_sound_score

    monkeypatch.setattr(
        "prosody_analyzer.internal_rhyme_score", lambda a, b: 0.6
    )
    monkeypatch.setattr(
        "training.scansion.stressed_vowel_overlap", lambda a, b: 0.3
    )
    monkeypatch.setattr(
        "training.scansion.consonant_overlap", lambda a, b: 0.0
    )
    assert inline_sound_score("a", "b") == round((0.6 + 0.3 + 0.0) / 3.0, 4)


def test_evaluate_scansion_reports_live_predictor():
    recs = [
        _line(
            "p1",
            "pope",
            "True ease in writing comes from art, not chance",
            _feet("trochee", "iamb", "iamb", "iamb", "iamb"),
        ),
        _line(
            "p2",
            "pope",
            "As those move easiest who have learned to dance",
            _feet("iamb", "iamb", "iamb", "iamb", "iamb"),
        ),
        _link("r1", "end_rhyme", "p1", "p2"),
        _line(
            "a1",
            "addison",
            "For lo! the wretch, whose vile, whose idle toil",
            _feet("iamb", "iamb", "iamb", "iamb", "iamb"),
        ),
        _line(
            "a2",
            "addison",
            "A thousand nameless nameless things employ",
            _feet("iamb", "iamb", "iamb", "iamb", "iamb"),
        ),
        _link("r2", "end_rhyme", "a1", "a2"),
        _link("a1link", "assonance", "p1", "p2"),
    ]
    report = evaluate_scansion(recs)
    assert report["line"]["available"]
    assert "live_accuracy" in report["line"]
    assert "cmu_accuracy_spondee_as_iamb" in report["line"]
    assert report["prior"]["kind"] == "meter_template_plus_words"
    assert "follow" in report["prior"]
    assert "features" in report
    assert report["features"]["available"]


def test_kinship_exam_hides_when_only_one_work():
    recs = [
        _line(
            "p1",
            "pope",
            "True ease in writing comes from art, not chance",
            _feet("iamb", "iamb", "iamb", "iamb", "iamb"),
        ),
        _line(
            "p2",
            "pope",
            "As those move easiest who have learned to dance",
            _feet("iamb", "iamb", "iamb", "iamb", "iamb"),
        ),
        _link("r1", "end_rhyme", "p1", "p2"),
    ]
    k = kinship_exam(recs)
    assert not k["available"]


def test_kinship_exam_compares_couplet_and_blank():
    recs = [
        _line(
            "p1",
            "pope",
            "True ease in writing comes from art, not chance",
            _feet("iamb", "iamb", "iamb", "iamb", "iamb"),
        ),
        _line(
            "p2",
            "pope",
            "As those move easiest who have learned to dance",
            _feet("iamb", "iamb", "iamb", "iamb", "iamb"),
        ),
        _link("r1", "end_rhyme", "p1", "p2"),
        _line(
            "a1",
            "addison",
            "While wild ambition stirs within his breast",
            _feet("iamb", "iamb", "iamb", "iamb", "iamb"),
        ),
        _line(
            "a2",
            "addison",
            "And sacred hunger for imaginary praise",
            _feet("iamb", "iamb", "iamb", "iamb", "iamb"),
        ),
        _link("r2", "end_rhyme", "a1", "a2"),
        _line(
            "m1",
            "milton",
            "Of Mans First Disobedience, and the Fruit",
            _feet("iamb", "iamb", "iamb", "iamb", "iamb"),
        ),
        _line(
            "m2",
            "milton",
            "Of that Forbidden Tree, whose mortal tast",
            _feet("trochee", "iamb", "iamb", "iamb", "iamb"),
        ),
        _link("e1", "enjambment", "m1", "m2"),
    ]
    k = kinship_exam(recs)
    assert k["available"]
    assert k["buckets"]["same_work"]["n"] >= 1
    assert k["buckets"]["other_couplet_work"]["n"] >= 1
    assert k["buckets"]["couplet_vs_blank"]["n"] >= 1
    assert "tangential_internal" not in k["buckets"]


if __name__ == "__main__":
    tests = [
        test_cmu_chunk_names_iamb_and_trochee,
        test_forms_couplet_vs_blank,
        test_unpaired_scanned_line_counts_in_exam,
        test_place_prior_holdout_does_not_use_held_poem,
        test_gold_feet_skip_synthetic,
        test_evaluate_scansion_reports_jobs,
        test_word_rhyme_exam_skips_blank_verse,
        test_template_restores_iamb_when_cmu_invents_spondee,
        test_desk_allows_foot1_trochee_when_cmu_proposes_it,
        test_follow_prior_beats_place_when_n_is_enough,
        test_predicted_map_empty_without_prior,
        test_desk_spondee_is_kept_when_you_marked_it,
        test_desk_spondee_counts_as_unique_rhythm_even_with_prior,
        test_evaluate_scansion_reports_live_predictor,
        test_kinship_exam_hides_when_only_one_work,
        test_kinship_exam_compares_couplet_and_blank,
    ]
    for fn in tests:
        fn()
        print("ok", fn.__name__)
    print("all passed")
