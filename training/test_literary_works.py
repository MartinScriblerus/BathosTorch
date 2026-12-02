from literary_works import LITERARY_WORKS, build_works_filter, title_for_hit


def test_pope_work_filters_do_not_include_warburton_notes():
    _, pope_params = build_works_filter(["essay_on_man"])
    # Universal Prayer is its own LITERARY_WORKS entry — not an Essay on Man category.
    assert pope_params["work_categories_0"] == [
        "epistle_1",
        "epistle_2",
        "epistle_3",
        "epistle_4",
    ]
    assert "universal_prayer" not in pope_params["work_categories_0"]
    up = LITERARY_WORKS["universal_prayer"]
    assert up["categories"] == ["universal_prayer"]

    _, criticism_params = build_works_filter(["essay_on_criticism"])
    assert criticism_params["work_prefixes_0"] == ["essay_on_criticism_%"]
    assert "work_categories_0" not in criticism_params


def test_warburton_notes_have_independent_work_filters_and_titles():
    note_work_ids = [
        "warburton_essay_on_man_notes",
        "warburton_universal_prayer_notes",
        "warburton_essay_on_criticism",
    ]
    for work_id in note_work_ids:
        work = LITERARY_WORKS[work_id]
        assert work["categories"]
        clause, params = build_works_filter([work_id])
        assert clause
        assert next(iter(params.values())) == work["source"]

    assert title_for_hit(
        "essay_on_man_1751", "warburton_essay_on_man_notes"
    ) == "Warburton's Notes on Essay on Man"
    assert title_for_hit(
        "elwin_popeworks", "warburton_essay_on_eoc"
    ) == "Warburton's Notes on An Essay on Criticism"


def test_warburton_eom_appendix_shares_the_notes_dropdown_entry():
    assert "warburton_essay_on_man_appendix" not in LITERARY_WORKS
    assert "warburton_essay_on_man_appendix" in LITERARY_WORKS[
        "warburton_essay_on_man_notes"
    ]["categories"]
    assert title_for_hit(
        "essay_on_man_1751", "warburton_essay_on_man_appendix"
    ) == "Warburton's Notes on Essay on Man"
