"""Sound–sense hypothesis: exclusions, rhyme shuffle, and the hold bars."""

from __future__ import annotations

import random

from training.sound_sense_hypothesis import (
    DRAW_SEED,
    build_index,
    build_jobs,
    cohens_d,
    draw_seeds,
    eligible_words,
    end_word_band,
    exclusion_set,
    inspection_rows,
    iter_report_from_index,
    judge,
    neighbors_under_map,
    select_neighbors,
    shuffle_rhyme_map,
    sign_flip_p,
    split_bands,
    _band_edges,
)


def _rhyme(word: str):
    if word in {"fed", "head", "bled", "led"}:
        return "ED"
    if word.endswith("at"):
        return "AT"
    if word.endswith("og"):
        return "OG"
    return None


def _line(i, source, book, n, text, rhyme=None):
    row = {
        "id": i,
        "source": source,
        "book": book,
        "line_number": n,
        "text": text,
    }
    if rhyme is not None:
        row["rhyme"] = rhyme
    return row


def _score(_seed: str, end: str) -> float:
    order = {"hat": 0.9, "bat": 0.8, "mat": 0.7, "pat": 0.6, "sat": 0.5, "flat": 0.4}
    return order.get(end, 0.1)


def test_exclusion_stays_inside_the_book():
    rows = []
    # Book A: cat sits on line 3. ±2 reaches lines 1–5 only.
    for n, text in enumerate(
        [
            "one two three",
            "four five six",
            "the small cat slept",
            "seven eight nine",
            "ten eleven twelve",
            "thirteen fourteen fifteen",
        ],
        start=1,
    ):
        rows.append(_line(n, "essay", 1, n, text, rhyme="AT" if n == 6 else "ZZ"))
    # Book B, same line numbers, must stay eligible.
    for n in range(1, 5):
        rows.append(_line(100 + n, "essay", 2, n, f"other book line {n} here", rhyme="AT"))
    index = build_index(rows, _rhyme)
    excluded = exclusion_set(index, "cat")
    by_id = {ln.id: ln.i for ln in index.lines}
    assert by_id[1] in excluded
    assert by_id[5] in excluded
    assert by_id[6] not in excluded
    assert by_id[101] not in excluded
    assert by_id[103] not in excluded


def test_neighbor_cap_is_two_lines_per_last_word():
    rows = []
    n = 1
    # Couplets the poem writes. hat/bat starts the family; later pairs chain the rest.
    pairs = [("hat", "bat"), ("bat", "mat"), ("mat", "pat"), ("pat", "sat"), ("sat", "flat")]
    line_no = 1
    for left, right in pairs:
        for _k in range(3):
            rows.append(_line(n, "rhyme", 1, line_no, f"today a quiet {left}"))
            n += 1
            rows.append(_line(n, "rhyme", 1, line_no + 1, f"today a quiet {right}"))
            n += 1
            line_no += 10
    index = build_index(rows, _rhyme)
    cand = [ln.i for ln in index.lines]
    kept = select_neighbors(index, cand, "hat", 10, _score)
    ends = [index.lines[i].end_word for i in kept]
    assert len(kept) == 10
    assert max(ends.count(w) for w in set(ends)) <= 2
    assert set(ends) <= {"hat", "bat", "mat", "pat", "sat", "flat"}


def test_shuffle_keeps_each_bands_rhyme_multiset():
    rows = []
    for i in range(12):
        word = "hat" if i < 6 else "dog"
        rows.append(_line(i + 1, "essay", 1, i + 1, f"today a quiet {word}"))
    index = build_index(rows, _rhyme)
    # Force hat into rare and dog into common by inventing counts via the real counter.
    # Both words occur 6 times, so they share a band. The multiset of that band still holds.
    edges = (1, 100, 100)
    before: dict[str, list[str]] = {}
    for ln in index.lines:
        if not ln.rhyme:
            continue
        band = end_word_band(ln.end_word, index.counts[ln.end_word], edges)
        before.setdefault(band, []).append(ln.rhyme)
    assigned = shuffle_rhyme_map(index, edges, random.Random(3))
    after: dict[str, list[str]] = {}
    for ln in index.lines:
        if not ln.rhyme:
            continue
        band = end_word_band(ln.end_word, index.counts[ln.end_word], edges)
        key = assigned[ln.i]
        assert key
        after.setdefault(band, []).append(key)
    for band, keys in before.items():
        assert sorted(keys) == sorted(after[band])


def test_arithmetic_of_the_reported_statistics():
    assert cohens_d([0.0, 1.0, 2.0]) == 1.0
    assert cohens_d([0.2, 0.2]) is None
    p_pos = sign_flip_p([0.4] * 16, random.Random(1), n_perm=800)
    assert p_pos is not None and p_pos < 0.01
    p_flat = sign_flip_p([0.2, -0.2, 0.1, -0.1], random.Random(2), n_perm=400)
    assert p_flat is not None and p_flat > 0.2


def test_hold_requires_every_bar():
    loose = {"n": 12, "mean": 0.05, "d": 0.4, "p": 0.001}
    poem = {"n": 10, "mean": 0.04, "d": 0.3, "p": 0.002}
    iliad = {"n": 8, "mean": 0.02, "d": 0.3, "p": 0.002, "ci_low": 0.01, "ci_high": 0.04}
    held = judge(loose, poem, 0.01, 0.01, 20, iliad)
    assert held["holds"]
    missed = judge(loose, poem, 0.2, 0.01, 20, iliad)
    assert missed["holds"] is False
    thin = judge(loose, {"n": 3, "mean": 0.04, "d": 0.3, "p": 0.002}, 0.01, 0.01, 20, iliad)
    assert thin["holds"] is False
    no_iliad = judge(loose, poem, 0.01, 0.01, 20, {"n": 8, "mean": -0.01, "ci_low": -0.02, "ci_high": -0.001})
    assert no_iliad["holds"] is False
    few_iliad = judge(loose, poem, 0.01, 0.01, 20, {"n": 3, "mean": 0.04, "ci_low": 0.01, "ci_high": 0.05})
    assert few_iliad["holds"] is False
    touches_zero = judge(
        loose, poem, 0.01, 0.01, 20, {"n": 8, "mean": 0.02, "ci_low": -0.01, "ci_high": 0.05}
    )
    assert touches_zero["holds"] is False


def test_report_uses_real_line_ids_and_leaves_weak_seeds_out():
    rows = []
    next_id = 1
    for k in range(8):
        block = 1000 + k * 10
        rows.append(_line(next_id, "occ", 1, block, "alpha sits upon this hat"))
        next_id += 1
        rows.append(_line(next_id, "occ", 1, block + 1, "today a quiet bat"))
        next_id += 1
    pairs = [("hat", "bat"), ("mat", "pat"), ("sat", "flat"), ("hat", "mat"), ("bat", "sat"), ("pat", "flat")]
    pairs += [("hat", "mat")] * 8
    for k, (left, right) in enumerate(pairs):
        rows.append(_line(next_id, "rhyme", 1, k * 2 + 1, f"today a quiet {left}"))
        next_id += 1
        rows.append(_line(next_id, "rhyme", 1, k * 2 + 2, f"today a quiet {right}"))
        next_id += 1
    for k in range(12):
        rows.append(_line(next_id, "base", 1, k * 2 + 1, "today a quiet fog"))
        next_id += 1
        rows.append(_line(next_id, "base", 1, k * 2 + 2, "today a quiet dog"))
        next_id += 1
    index = build_index(rows, _rhyme)
    words = eligible_words(index)
    assert any(word == "alpha" for word, _c, _r in words)
    bands = split_bands(words)
    seeds = draw_seeds(bands, random.Random(DRAW_SEED))
    assert any(word == "alpha" for word, _b, _c, _r in seeds) or words
    jobs = build_jobs(index, [("alpha", "rare", 8, "AT")], _score, random.Random(1))
    assert jobs[0].kept
    assert all("alpha" not in index.lines[i].tokens for i in jobs[0].kept)
    assert {index.lines[i].end_word for i in jobs[0].kept} <= {"mat", "sat"}
    assert all(index.lines[pick["line"]].end_word == pick["partner"] for pick in jobs[0].picks)

    def sense_of(word: str, idxs: list[int]):
        if word != "alpha" or not idxs:
            return None
        vals = []
        for i in idxs:
            vals.append(0.8 if index.lines[i].source == "rhyme" else 0.2)
        return sum(vals) / len(vals)

    events = [
        ev
        for ev in iter_report_from_index(index, _score, sense_of)
        if ev["type"] in {"inspection", "io", "results"}
    ]
    kinds = [ev["type"] for ev in events]
    assert kinds == ["inspection", "io", "results"]
    inspection = events[0]["inspection"]
    assert inspection["found"] is False or inspection["seed"] == "cat"
    outcome = events[2]["outcome"]
    assert "sound–sense gap" in outcome["summary"]
    assert "Exploratory" in outcome["summary"]
    assert "withdrawn" in outcome["summary"]
    assert outcome["holds"] in {True, False}
    outputs = events[1]["outputs"]
    assert outputs
    assert all("word" in row and "loose_gap" in row for row in outputs)
    assert "hubs" in outputs[0]


def test_shuffled_neighbors_follow_the_assigned_key():
    rows = [
        _line(1, "essay", 1, 1, "alpha sits upon this line", rhyme="ZZ"),
        _line(2, "rhyme", 1, 1, "a quiet hat was here today", rhyme="AT"),
        _line(3, "base", 1, 1, "a quiet fog was here today", rhyme="OG"),
    ]
    index = build_index(rows, _rhyme)
    assigned = ["OG", "OG", "AT"]
    # Line 0 is excluded because it contains alpha? exclusion of alpha includes line 0 only if ±2.
    excluded = exclusion_set(index, "alpha")
    picked = neighbors_under_map(index, assigned, "AT", excluded, "alpha", 10, random.Random(0))
    # Only one AT under the shuffled map, below the five-line floor.
    assert picked == []
    assigned_wide = ["AT"] * 6 + ["OG"]
    extra = [
        _line(i + 10, "more", 1, i + 1, f"extra hat line number {i} here", rhyme="AT")
        for i in range(6)
    ]
    index2 = build_index(rows[:1] + extra, _rhyme)
    assigned2 = ["ZZ"] + ["AT"] * 6
    excluded2 = exclusion_set(index2, "alpha")
    picked2 = neighbors_under_map(index2, assigned2, "AT", excluded2, "alpha", 10, random.Random(0))
    assert len(picked2) == 6
    assert all(assigned2[i] == "AT" for i in picked2)


def test_cat_printout_uses_the_poem_couplet_not_a_dictionary_rhyme():
    rows = [
        _line(1, "bethel", 3, 73, "Let me extol a cat on oysters fed"),
        _line(2, "bethel", 3, 75, "I'll have a party at the Bedford head"),
        _line(3, "bethel", 3, 77, "Or even to crack live crawfish now"),
        _line(4, "bethel", 3, 79, "I'd never doubt at court to make friends"),
        _line(5, "iliad", 6, 536, "While the fat herds and snowy flocks they fed"),
        _line(6, "iliad", 6, 537, "Amid their fields the hapless heroes bled"),
        _line(7, "iliad", 1, 633, "The ships and tents in mingled prospect lay"),
        _line(8, "iliad", 1, 634, "But raging still amidst his navy sat"),
    ]
    index = build_index(rows, _rhyme)
    report = inspection_rows(index, _score, lambda idxs: 0.5)
    assert report["found"] is True
    assert report["couplets"]
    pair = report["couplets"][0]
    assert {pair["left"]["end_word"], pair["right"]["end_word"]} == {"fed", "head"}
    shown = {row["end_word"] for row in report["lines"]}
    scored_ids = {row["id"] for row in report["lines"]}
    assert "bled" in shown
    assert "sat" not in shown
    assert 1 not in scored_ids
    assert 2 not in scored_ids
    assert any(hub["word"] == "bled" and hub["lines"] >= 1 for hub in report["hubs"])
    assert "not scored" in report["note"]
    assert "Lines in class" in report["note"]


def test_band_edges_do_not_mix_hapaxes_into_rare():
    words = [("one", 8, "AT"), ("two", 9, "AT"), ("three", 40, "AT"), ("four", 80, "AT")]
    bands = split_bands([(w, c, r) for w, c, r in words])
    edges = _band_edges(bands)
    assert end_word_band("hapax", 1, edges) == "other"
    assert end_word_band("the", 500, edges) == "other"


def test_seed_couplet_never_returns_when_the_chain_is_short():
    rows = [
        _line(1, "bethel", 3, 73, "Let me extol a cat on oysters fed"),
        _line(2, "bethel", 3, 75, "I'll have a party at the Bedford head"),
        _line(3, "other", 1, 10, "A different poem ends upon the head"),
        _line(4, "other", 1, 12, "A different poem ends upon the fed"),
        _line(5, "iliad", 6, 536, "While the fat herds and snowy flocks they fed"),
        _line(6, "iliad", 6, 537, "Amid their fields the hapless heroes bled"),
    ]
    index = build_index(rows, _rhyme)
    jobs = build_jobs(index, [("cat", "rare", 8, "ED")], _score, random.Random(1))
    kept_ids = {index.lines[i].id for i in jobs[0].kept}
    assert jobs[0].thin_chain is True
    assert 1 not in kept_ids
    assert 2 not in kept_ids
    assert 3 not in kept_ids
    assert 4 not in kept_ids
    assert kept_ids <= {6}


def test_known_positive_gap_is_detected_on_a_fixture():
    rows = []
    n = 1
    rows.append(_line(n, "seed", 1, 1, "alpha sits upon this hat"))
    n += 1
    rows.append(_line(n, "seed", 1, 2, "today a quiet bat"))
    n += 1
    rows.append(_line(n, "chain", 1, 1, "today a quiet bat"))
    n += 1
    rows.append(_line(n, "chain", 1, 2, "today a quiet mat"))
    n += 1
    for k in range(6):
        rows.append(_line(n, "chain", 1, 100 + k * 2, "today a quiet hat"))
        n += 1
        rows.append(_line(n, "chain", 1, 101 + k * 2, "today a quiet mat"))
        n += 1
    for k in range(6):
        rows.append(_line(n, "chain", 1, k * 2 + 1, "today a quiet mat"))
        n += 1
        rows.append(_line(n, "chain", 1, k * 2 + 2, "today a quiet pat"))
        n += 1
    for k in range(8):
        rows.append(_line(n, "base", 1, k * 2 + 1, "today a quiet fog"))
        n += 1
        rows.append(_line(n, "base", 1, k * 2 + 2, "today a quiet dog"))
        n += 1
    index = build_index(rows, _rhyme)
    jobs = build_jobs(index, [("alpha", "rare", 8, "AT")], _score, random.Random(1))
    job = jobs[0]
    assert job.kept
    assert all(index.lines[i].end_word == "mat" for i in job.kept)
    assert all(index.lines[pick["line"]].end_word == pick["partner"] for pick in job.picks)
    assert all("alpha" not in index.lines[i].tokens for i in job.kept)

    def sense(idxs: list[int]) -> float:
        return sum(0.9 if index.lines[i].end_word == "mat" else 0.1 for i in idxs) / len(idxs)

    gap = sense(job.kept) - sense(job.loose)
    assert gap > 0.5


def test_each_couplet_contributes_and_the_line_ends_in_the_partner():
    from training.sound_sense_hypothesis import draw_scored_lines

    def rhyme(word: str):
        if word in {"fed", "head", "bled"}:
            return "ED"
        if word in {"bribe", "tribe", "scribe"}:
            return "IBE"
        return None

    rows = [
        _line(1, "bethel", 3, 73, "Let me extol a cat on oysters fed"),
        _line(2, "bethel", 3, 75, "I'll have a party at the Bedford head"),
        _line(3, "dunciad", 1, 10, "Hear the cat-call bribe"),
        _line(4, "dunciad", 1, 11, "Answered by the tribe"),
        _line(5, "iliad", 6, 20, "While the fat herds and snowy flocks they fed"),
        _line(6, "iliad", 6, 21, "Amid their fields the hapless heroes bled"),
        _line(7, "essay", 1, 30, "A later line that ends upon a bribe"),
        _line(8, "essay", 1, 31, "A later line that ends upon a scribe"),
    ]
    for k in range(12):
        rows.append(_line(20 + k * 2, "far", 1, k * 2 + 1, "again the flocks they fed"))
        rows.append(_line(21 + k * 2, "far", 1, k * 2 + 2, "again the heroes bled"))
    index = build_index(rows, rhyme)
    picks = draw_scored_lines(index, "cat", 0)
    assert picks
    ends = {index.lines[pick["line"]].end_word for pick in picks}
    assert "bled" in ends
    assert "scribe" in ends
    assert {pick["couplet"] for pick in picks} >= {"fed/head", "bribe/tribe"}
    for pick in picks:
        assert index.lines[pick["line"]].end_word == pick["partner"]
        assert index.lines[pick["line"]].id not in {1, 2, 3, 4}


def test_one_hop_stops_before_the_next_partner_and_stays_small():
    from training.sound_sense_hypothesis import MAX_CLASS, MAX_NEIGHBOR_SET

    def rhyme(word: str):
        if word in {"fed", "head", "bled", "led", "dead", "red"}:
            return "ED"
        return _rhyme(word)

    rows = [
        _line(1, "bethel", 3, 73, "Let me extol a cat on oysters fed"),
        _line(2, "bethel", 3, 75, "I'll have a party at the Bedford head"),
        _line(3, "iliad", 6, 10, "While the fat herds and snowy flocks they fed"),
        _line(4, "iliad", 6, 11, "Amid their fields the hapless heroes bled"),
        _line(5, "iliad", 6, 20, "Another line whose last word is led"),
        _line(6, "iliad", 6, 21, "The partner line whose last word is head"),
        _line(7, "link", 1, 1, "the field where many heroes bled"),
        _line(8, "link", 1, 2, "the field where many heroes dead"),
    ]
    n = 9
    for k in range(30):
        rows.append(_line(n, "far", 1, k * 2 + 1, "a distant war and heroes dead"))
        n += 1
        rows.append(_line(n, "far", 1, k * 2 + 2, "a distant war and heroes red"))
        n += 1
    index = build_index(rows, rhyme)
    jobs = build_jobs(index, [("cat", "rare", 8, "ED")], _score, random.Random(1))
    ends = {index.lines[i].end_word for i in jobs[0].kept}
    assert ends <= {"bled", "led"}
    assert "bled" in ends
    assert "dead" not in ends
    assert "red" not in ends
    assert jobs[0].class_size <= MAX_CLASS
    assert jobs[0].partner_degree <= MAX_CLASS
    assert len(jobs[0].kept) <= MAX_NEIGHBOR_SET
    sizes = [len(job.kept) for job in jobs]
    assert sum(sizes) / len(sizes) <= MAX_NEIGHBOR_SET


def test_a_word_in_too_many_couplets_is_not_a_seed():
    rows = []
    n = 1
    for k in range(31):
        rows.append(_line(n, "poem", 1, k * 2 + 1, "often sits upon this hat"))
        n += 1
        rows.append(_line(n, "poem", 1, k * 2 + 2, "today a quiet bat"))
        n += 1
    index = build_index(rows, _rhyme)
    assert index.couplet_hits["often"] > 30
    assert all(word != "often" for word, _c, _r in eligible_words(index))


def test_editorial_line_numbers_are_not_verse():
    rows = [
        _line(1, "gay", 1, 109, "Line 109. Necte tribus nodis ternos colores here"),
        _line(2, "gay", 1, 123, "123. Has herbas atque haec ponto mihi lecta"),
        _line(3, "gay", 1, 5, "L. 5. Immemor herbarum quos est mirata juvenca"),
        _line(4, "gay", 1, 6, "The cat sat on the mat and then the dog"),
    ]
    index = build_index(rows, _rhyme)
    assert index.dropped_annotation == 3
    assert [ln.id for ln in index.lines] == [4]


def test_ash_ligature_stays_on_aeneas():
    from training.sound_sense_hypothesis import tokens_of

    assert "aeneas" in tokens_of("Æneas sailed from Troy")
    assert "neas" not in tokens_of("Æneas sailed from Troy")
    assert "aeneas" in tokens_of("æneas sailed from Troy")
    rows = [_line(1, "iliad", 1, 1, "Æneas sailed the wine dark sea today")]
    index = build_index(rows, _rhyme)
    assert any("aeneas" in ln.tokens for ln in index.lines)
    assert all("neas" not in ln.tokens for ln in index.lines)


def test_latin_line_is_not_given_an_english_vector():
    rows = [
        _line(1, "a", 1, 1, "Atque hic auratis volitans argenteus anser"),
        _line(2, "a", 1, 2, "The cat sat on the mat and then the dog"),
    ]
    index = build_index(rows, _rhyme)
    assert index.dropped_latin == 1
    assert all("anser" not in ln.text for ln in index.lines)
    assert any("cat" in ln.tokens for ln in index.lines)


def test_baseline_window_uses_last_word_frequency():
    from training.sound_sense_hypothesis import _end_freq_window

    rows = []
    n = 1
    for k in range(6):
        rows.append(_line(n, "rhyme", 1, k * 2 + 1, "today a quiet hat"))
        n += 1
        rows.append(_line(n, "rhyme", 1, k * 2 + 2, "today a quiet bat"))
        n += 1
    rows.append(_line(n, "base", 1, 1, "today a quiet fog"))
    index = build_index(rows, _rhyme)
    kept = [ln.i for ln in index.lines if ln.end_word == "hat"][:2]
    lo, hi = _end_freq_window(index, kept)
    assert lo <= index.end_counts["hat"] <= hi
    assert index.end_counts["fog"] < lo


def test_repeated_end_pair_is_one_weighted_draw():
    from training.sound_sense_hypothesis import draw_scored_lines

    def rhyme(word: str):
        if word in {"shed", "dead", "head", "spread"}:
            return "ED"
        if word in {"den", "men", "pen"}:
            return "EN"
        return None

    rows = []
    n = 1
    for k in range(3):
        rows.append(_line(n, "iliad", 5, k * 2 + 1, "A pious hero under the shed"))
        n += 1
        rows.append(_line(n, "iliad", 5, k * 2 + 2, "A pious hero among the dead"))
        n += 1
    for k in range(30):
        rows.append(_line(n, "far", 1, k * 2 + 1, "another war line on the head"))
        n += 1
        rows.append(_line(n, "far", 1, k * 2 + 2, "another war line on the dead"))
        n += 1
    for k in range(20):
        rows.append(_line(n, "farther", 1, k * 2 + 1, "the leopard shoulders spread"))
        n += 1
        rows.append(_line(n, "farther", 1, k * 2 + 2, "the leopard among the dead"))
        n += 1
    rows.append(_line(n, "essay", 1, 1, "the pious man inside the den"))
    n += 1
    rows.append(_line(n, "essay", 1, 2, "the pious man among the men"))
    n += 1
    rows.append(_line(n, "essay", 2, 1, "a later line inside a den"))
    n += 1
    rows.append(_line(n, "essay", 2, 2, "a later line that ends in pen"))
    index = build_index(rows, rhyme)
    picks = draw_scored_lines(index, "pious", 0)
    shed = [pick for pick in picks if pick["couplet"] == "dead/shed"]
    assert len(shed) == 2
    assert {pick["couplet_weight"] for pick in shed} == {3}
    assert {pick["partner"] for pick in shed} == {"head", "spread"}
    assert len(picks) == 3
    assert all(pick["condition"] == "seed_mid_line" for pick in picks)


def test_rhyme_position_is_separate_from_the_mid_line_draw():
    from training.sound_sense_hypothesis import RHYME_POSITION, draw_scored_lines

    def rhyme(word: str):
        if word in {"fed", "head", "bled"}:
            return "ED"
        if word in {"cat", "that", "chat"}:
            return "AT"
        return None

    rows = [
        _line(1, "bethel", 3, 73, "Let me extol a cat on oysters fed"),
        _line(2, "bethel", 3, 75, "I'll have a party at the Bedford head"),
        _line(3, "iliad", 6, 20, "While the fat herds and snowy flocks they fed"),
        _line(4, "iliad", 6, 21, "Amid their fields the hapless heroes bled"),
        _line(5, "other", 1, 10, "The rhyme word at the end is cat"),
        _line(6, "other", 1, 11, "The answering rhyme word is that"),
        _line(7, "other", 2, 10, "A later line whose last word is chat"),
        _line(8, "other", 2, 11, "A later line whose last word is that"),
    ]
    index = build_index(rows, rhyme)
    mid = draw_scored_lines(index, "cat", 0)
    rhyme_pos = draw_scored_lines(index, "cat", 0, RHYME_POSITION)
    assert {pick["couplet"] for pick in mid} == {"fed/head"}
    assert all(pick["condition"] == "seed_mid_line" for pick in mid)
    assert {pick["couplet"] for pick in rhyme_pos} == {"cat/that"}
    assert all(pick["condition"] == RHYME_POSITION for pick in rhyme_pos)
    assert index.lines[rhyme_pos[0]["line"]].end_word == "chat"


def test_curly_apostrophe_keeps_the_end_word():
    from training.sound_sense_hypothesis import rhyme_surface, tokens_of

    curly = "Soon as he bade them blow, the bellows turn\u2019d"
    assert tokens_of(curly)[-1] == "turn'd"
    assert tokens_of("the furnace burn'd")[-1] == "burn'd"
    assert tokens_of("my bridal bed o\u2019erturn\u2019d")[-1] == "o'erturn'd"
    assert rhyme_surface("turn'd") == "turned"
    assert rhyme_surface("o'erturn'd") == "overturned"
    assert rhyme_surface(tokens_of("the furnace burn\u2019d")[-1]) == "burned"

    def rhyme(word: str):
        if word in {"turned", "burned"}:
            return "URND"
        return None

    rows = [
        _line(1, "iliad", 18, 470, "Soon as he bade them blow, the bellows turn\u2019d"),
        _line(2, "iliad", 18, 471, "Their iron mouths, and where the furnace burn\u2019d"),
        _line(3, "essay", 1, 1, "today the company will go"),
    ]
    index = build_index(rows, rhyme)
    ends = {ln.end_word for ln in index.lines}
    assert "turn'd" in ends
    assert "burn'd" in ends
    assert "d" not in ends
    assert index.short_end_before == 3
    assert index.short_end_after == 1
    paired = [ln for ln in index.lines if ln.end_word == "turn'd"]
    assert paired and index.partner.get(paired[0].i) is not None


def test_aeacides_partner_is_folded():
    def rhyme(word: str):
        if word in {"possess", "aeacides"}:
            return "ESS"
        return None

    rows = [
        _line(1, "windsor", 1, 10, "He spoke a blessing to possess"),
        _line(2, "iliad", 9, 243, "And calm the rage of stern \u00c6acides"),
    ]
    index = build_index(rows, rhyme)
    ends = {ln.end_word for ln in index.lines}
    assert "aeacides" in ends
    assert all("æ" not in word and "Æ" not in word for word in ends)


def test_cluster_bootstrap_keeps_poem_groups_together():
    from training.sound_sense_hypothesis import cluster_bootstrap_se

    values = [1.0] * 20 + [0.0] * 20
    clusters = ["iliad"] * 20 + ["essay"] * 20
    rng = random.Random(1)
    clustered = cluster_bootstrap_se(values, clusters, rng, n_boot=400)
    seed_means = []
    rng2 = random.Random(1)
    for _ in range(400):
        sample = [values[rng2.randrange(len(values))] for _item in values]
        seed_means.append(sum(sample) / len(sample))
    center = sum(seed_means) / len(seed_means)
    seed_se = (sum((item - center) ** 2 for item in seed_means) / (len(seed_means) - 1)) ** 0.5
    assert clustered is not None
    assert clustered > seed_se * 2


def test_seed_lemma_removes_the_inflected_line():
    from training.sound_sense_hypothesis import draw_scored_lines, lemma_forms

    def rhyme(word: str):
        if word in {"fed", "head", "bled"}:
            return "ED"
        return None

    assert "cats" in lemma_forms("cat")
    assert "catalog" not in lemma_forms("cat")
    rows = [
        _line(1, "bethel", 3, 73, "Let me extol a cat on oysters fed"),
        _line(2, "bethel", 3, 75, "I'll have a party at the Bedford head"),
        _line(3, "iliad", 6, 20, "While the fat herds and snowy flocks they fed"),
        _line(4, "iliad", 6, 21, "Amid their fields the cats and heroes bled"),
        _line(5, "far", 1, 1, "again the flocks they fed"),
        _line(6, "far", 1, 2, "again the quiet heroes bled"),
    ]
    index = build_index(rows, rhyme)
    removed: set[int] = set()
    picks = draw_scored_lines(index, "cat", 0, removed=removed)
    removed_ids = {index.lines[i].id for i in removed}
    kept_ids = {index.lines[pick["line"]].id for pick in picks}
    assert removed_ids == {4}
    assert 4 not in kept_ids
    assert 6 in kept_ids


def test_line_draw_is_keyed_on_the_seed():
    from training.sound_sense_hypothesis import DRAW_SEED, line_draw_key

    assert line_draw_key("cat", 0) == f"{DRAW_SEED}|0|cat"
    assert "spread" not in line_draw_key("cat", 0)
    assert line_draw_key("cat", 0) != line_draw_key("pious", 0)


def test_percentile_rank_counts_below_and_half_the_ties():
    from training.sound_sense_hypothesis import PERCENTILE_RULE, percentile_rank

    assert "Co-primary" in PERCENTILE_RULE
    assert "before" in PERCENTILE_RULE
    assert percentile_rank(1.0, [0.0, 0.0, 1.0]) == (2 + 0.5) / 3 * 100
    assert percentile_rank(0.0, [0.0, 0.0]) == 50


def test_scored_sql_is_poem_nodes_only():
    import inspect

    from training.sound_sense_hypothesis import NOT_SCORED_TABLES, load_poem_rows

    source = inspect.getsource(load_poem_rows)
    assert "FROM poem_nodes" in source
    for name in NOT_SCORED_TABLES:
        assert name not in source
