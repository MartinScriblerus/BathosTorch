"""split_cola, verse-verse isolation, and cross-genre Sound gates."""

from __future__ import annotations

from types import SimpleNamespace

import scriblerus_sound


PROSE = (
    "The critic sneered; the poet answered: "
    "True wit is nature to advantage dressed, and what oft was thought "
    "but ne'er so well expressed. Yet the town still preferred noise."
)


def test_split_cola_keeps_strong_punctuation_on_the_clause():
    clauses = scriblerus_sound.split_cola(
        "Stay, sir; hear me: the case is plain. Do you yield?"
    )
    joined = " ".join(clauses)
    assert ";" in joined and ":" in joined and "." in joined and "?" in joined
    assert any(";" in c for c in clauses)
    assert any(":" in c for c in clauses)
    # Short tags merge rather than sitting alone.
    assert not any(c.strip() in {"Stay, sir;", "Do you yield?"} for c in clauses)


def test_split_cola_breaks_long_segments_at_pivot_commas():
    text = (
        "The orator rose with studied calm, and the crowded room fell silent "
        "while every listener waited for the promised charge."
    )
    clauses = scriblerus_sound.split_cola(text)
    assert len(clauses) >= 2
    assert any(c.rstrip().endswith(",") for c in clauses)
    assert any(c.lstrip().startswith("and ") for c in clauses)


def test_split_cola_strips_leading_list_markers():
    clauses = scriblerus_sound.split_cola(
        "1st. The critic sneered at the poet; 2dly. The poet answered with wit."
    )
    assert clauses
    assert not any(c.lower().startswith("1st") or c.lower().startswith("2dly") for c in clauses)
    first = scriblerus_sound.split_cola(
        "First, the night is late and cold; Secondly, we should go home now."
    )
    assert first
    assert not any(
        c.lower().startswith("first,") or c.lower().startswith("secondly,") for c in first
    )
    chap = scriblerus_sound.strip_cola_list_prefix("Chap. The argument is plain enough.")
    assert chap.startswith("The argument")


def test_texture_downweights_stopword_phones_before_l1():
    content = scriblerus_sound.texture_channel_scores(
        "Windsor's blissful plains",
        "flow'ry plains",
    )
    noisy = scriblerus_sound.texture_channel_scores(
        "to the and of Windsor's blissful plains",
        "to the and of flow'ry plains",
    )
    assert content["phone_bag"] > 0
    # Shared stopword phones must not dominate the L1 bags.
    assert noisy["phone_bag"] < 0.98


def test_cola_cadence_rewards_balanced_semicolon_windows():
    seed = [
        "Nor blush to sport on Windsor's blissful plains:",
        "Fair Thames, flow gently from thy sacred spring,",
    ]
    balanced = [
        "the critic sneered at the assembled crowd;",
        "the poet answered with a quieter wit.",
    ]
    unbalanced = [
        "Stay;",
        "the assembled company then debated the whole long argument at length.",
    ]
    assert scriblerus_sound.seed_has_caesura_or_antithesis(seed)
    assert scriblerus_sound.cola_cadence_reward(balanced) >= 0.5
    assert scriblerus_sound.cola_cadence_reward(unbalanced) == 0.0
    plain, _ = scriblerus_sound.cross_genre_window_score(
        seed, balanced, prose_candidate=False
    )
    rewarded, _ = scriblerus_sound.cross_genre_window_score(
        seed, balanced, prose_candidate=True
    )
    # Cadence reward still scores the window; the live mix weight is 0.
    # Prose windows also take the mild colon length penalty.
    assert scriblerus_sound._CADENCE_WEIGHT == 0.0
    penalty = scriblerus_sound.colon_length_penalty(
        scriblerus_sound._cola_syllable_count(" ".join(seed)),
        scriblerus_sound._cola_syllable_count(" ".join(balanced)),
    )
    assert abs(rewarded - plain * penalty) < 1e-9


def test_split_cola_merges_short_vocatives():
    clauses = scriblerus_sound.split_cola("Sir, the night is late; we should go.")
    assert all(
        len([w for w in c.replace(";", " ").replace(".", " ").split() if w]) >= 4
        or c == clauses[-1]
        for c in clauses
    )
    assert not any(c.strip() in {"Sir,", "Sir"} for c in clauses)


def test_prose_cola_windows_are_sliding_pairs():
    scriblerus_sound._PROSE_COLA_CACHE.clear()
    windows = scriblerus_sound.prose_cola_windows("chapter_prose_nodes", 7, PROSE)
    assert windows
    assert all(1 <= len(w) <= 3 for w in windows)
    cached = scriblerus_sound.prose_cola_windows("chapter_prose_nodes", 7, "ignored")
    assert cached == windows


def test_short_prose_cola_window_extends_instead_of_dropping():
    clauses = [
        "For they say,",
        "any mortals may enjoy,",
        "with these gentle spirits, upon a condition very easy to all",
        "true adepts, an inviolate preservation of chastity.",
    ]
    windows = scriblerus_sound.bound_prose_cola_windows(clauses)
    joined = [" ".join(window) for window in windows]
    assert any(
        scriblerus_sound._cola_window_word_count(window) >= 12
        or scriblerus_sound._cola_window_syllable_count(window) >= 15
        for window in windows
    )
    assert all(clause in " ".join(joined) for clause in clauses)
    # Growing to three clauses would exceed the ~25-syllable colon cap.
    assert windows[0] == clauses[:2]
    assert all(
        scriblerus_sound._cola_window_syllable_count(window) <= 25
        or len(window) == 1
        for window in windows
    )


def test_overlong_prose_cola_window_falls_back_to_single_clauses():
    left = (
        "but since you have attacked me in so monstrous a manner, this you may "
        "depend upon, that as long as the play continues to be acted, I will "
        "never fail to repeat the same words over and over again."
    )
    right = (
        "Now, as he accordingly found I kept my word for several nights "
        "following, I am afraid he has since thought, that his pen was a "
        "sharper weapon than his tongue, to trust his revenge with;"
    )
    windows = scriblerus_sound.bound_prose_cola_windows([left, right])
    assert windows == [[left], [right]]
    assert all(
        scriblerus_sound._cola_window_word_count(window) <= 42
        or len(window) == 1
        for window in windows
    )


def test_overlong_clause_splits_at_secondary_commas():
    clause = (
        "he came behind the scenes with his lips pale, and voice trembling, "
        "to call me to account for the insult, and accordingly fell upon me "
        "with all the foul language that a wit out of his senses could invent, "
        "and then demanded an apology before the whole company assembled there"
    )
    assert scriblerus_sound._cola_word_count(clause) > 42
    parts = scriblerus_sound.split_cola_secondary_commas(clause)
    assert len(parts) > 1
    assert all(part in clause or part.replace(" ,", ",") for part in parts)


def test_wrapped_dedication_fragments_join_into_one_period():
    lines = [
        "For they",
        "say, any mortals may enjoy the most intimate familiarities",
        "with these gentle spirits, upon a condition very easy to all",
        "true adepts, an inviolate preservation of chastity.",
    ]
    joined = scriblerus_sound.join_wrapped_prose_neighborhood(lines, 2)
    assert "with these gentle spirits" in joined
    assert "true adepts" in joined
    assert joined.startswith("For they")
    assert scriblerus_sound._cola_word_count(joined) >= 12


def test_verse_verse_fast_path_defaults_and_isolation():
    assert scriblerus_sound.verse_verse_fast_path(SimpleNamespace())
    assert scriblerus_sound.verse_verse_fast_path(
        SimpleNamespace(seed_is_verse=True, target_genre="verse")
    )
    assert not scriblerus_sound.verse_verse_fast_path(
        SimpleNamespace(seed_is_verse=True, target_genre="prose")
    )
    assert not scriblerus_sound.verse_verse_fast_path(
        SimpleNamespace(seed_is_verse=False, target_genre="verse")
    )


def test_run_sound_search_routes_cross_genre_away_from_ridge(monkeypatch):
    called = {"cross": 0, "verse_body": 0}

    def fake_cross(db, req):
        called["cross"] += 1
        return {"target_genre": req.target_genre, "used_seed_lines": ["x"]}

    monkeypatch.setattr(scriblerus_sound, "run_cross_genre_sound_search", fake_cross)

    class Boom:
        def execute(self, *a, **k):
            called["verse_body"] += 1
            raise AssertionError("verse-verse body should not run")

    out = scriblerus_sound.run_sound_search(
        Boom(),
        SimpleNamespace(
            query="A prose seed about critics and wit.",
            seed_is_verse=False,
            target_genre="verse",
            limit=8,
        ),
    )
    assert called["cross"] == 1
    assert called["verse_body"] == 0
    assert out["target_genre"] == "verse"


def test_mask_boundary_ranker_zeros_end_rhyme_and_keeps_l1():
    ranker = {
        "weights": {
            "end_rhyme": 0.4,
            "consonance": 0.2,
            "onset": 0.2,
            "vowel": 0.2,
        }
    }
    masked = scriblerus_sound.mask_boundary_ranker(ranker)
    assert masked is not None
    assert masked["weights"]["end_rhyme"] == 0.0
    orig_l1 = sum(abs(v) for v in ranker["weights"].values())
    new_l1 = sum(abs(v) for v in masked["weights"].values())
    assert abs(orig_l1 - new_l1) < 1e-9
    assert ranker["weights"]["end_rhyme"] == 0.4


def test_stress_parity_and_tape_floor_helpers():
    query = [
        "Nor blush to sport on Windsor's blissful plains:",
        "Fair Thames, flow gently from thy sacred spring,",
    ]
    near = [
        "The silver swans her hapless fate bemoan,",
        "In notes more sad than when they sing their own;",
    ]
    far = ["Go."]
    qn = scriblerus_sound.window_stress_count(query)
    assert qn > 0
    assert scriblerus_sound.stress_parity_ok(
        qn, scriblerus_sound.window_stress_count(near), 0.25
    )
    assert not scriblerus_sound.stress_parity_ok(
        qn, scriblerus_sound.window_stress_count(far), 0.25
    )
    assert scriblerus_sound.window_tape_cosine(query, query) > 0.99
    assert scriblerus_sound.window_tape_cosine(query, near) >= 0.25


def test_cross_genre_texture_ranks_near_sound_above_unrelated():
    query = [
        "Nor blush to sport on Windsor's blissful plains:",
        "Fair Thames, flow gently from thy sacred spring,",
    ]
    near = [
        "My humble muse, in unambitious strains,",
        "Paints the green forests and the flow'ry plains,",
    ]
    far = [
        "A random sentence about cheese and invoices today.",
        "Nothing here should sound like Windsor at all.",
    ]
    from types import SimpleNamespace

    ranker = scriblerus_sound.mask_boundary_ranker(
        scriblerus_sound._resolve_sound_ranker(SimpleNamespace())
    )
    near_score, _ = scriblerus_sound.cross_genre_window_score(
        query, near, sound_ranker=ranker
    )
    far_score, _ = scriblerus_sound.cross_genre_window_score(
        query, far, sound_ranker=ranker
    )
    assert near_score > far_score
    assert near_score >= 0.38


def test_cross_genre_seed_window_uses_dragged_clauses():
    req = SimpleNamespace(
        query="Sir, the night is late; we should go home now.",
        seed_line="we should go home now.",
        seed_lines=["the night is late;", "we should go home now."],
        seed_is_verse=False,
    )
    assert scriblerus_sound.resolve_cross_genre_seed_window(req) == [
        "the night is late;",
        "we should go home now.",
    ]


def test_cross_genre_prose_drops_sliding_cola_overlap():
    high = {
        "similarity": 0.48,
        "window_units": [
            "and extend a membrane between, which serves as a sail;",
            "the other two feet they employ as oars at the side.",
        ],
        "text": (
            "and extend a membrane between, which serves as a sail; "
            "the other two feet they employ as oars at the side."
        ),
    }
    high["window_text"] = high["text"]
    high["full_text"] = high["text"]
    low = {
        "similarity": 0.47,
        "window_units": [
            "they raise two feet like masts,",
            "and extend a membrane between, which serves as a sail;",
        ],
        "text": (
            "they raise two feet like masts, and extend a membrane "
            "between, which serves as a sail;"
        ),
    }
    low["window_text"] = low["text"]
    low["full_text"] = low["text"]
    other = {
        "similarity": 0.46,
        "window_units": [
            "Little Syren of the stage, Empty warbler, breathing lyre,",
            "Wanton gale of fond desire, Tuneful mischief, vocal spell.",
        ],
        "text": (
            "Little Syren of the stage, Empty warbler, breathing lyre, "
            "Wanton gale of fond desire, Tuneful mischief, vocal spell."
        ),
    }
    other["window_text"] = other["text"]
    other["full_text"] = other["text"]
    kept = scriblerus_sound.dedupe_cross_genre_window_overlap(
        [low, other, high], prose=True
    )
    texts = [row["text"] for row in kept]
    assert high["text"] in texts
    assert other["text"] in texts
    assert low["text"] not in texts
    assert kept[0]["text"] == high["text"]


def test_cross_genre_prose_keeps_nonoverlapping_windows_from_same_note():
    first = {
        "similarity": 0.48,
        "table": "short_general_nodes",
        "id": 6786,
        "window_units": [
            "I. describes this fish in the following manner:",
            (
                "'They swim on the surface of the sea, on the back of "
                "their shells, which exactly resemble the bulk of a ship;"
            ),
        ],
    }
    first["text"] = " ".join(first["window_units"])
    first["window_text"] = first["text"]
    later = {
        "similarity": 0.47,
        "table": "short_general_nodes",
        "id": 6786,
        "window_units": [
            "and extend a membrane between, which serves as a sail;",
            "the other two feet they employ as oars at the side.",
        ],
    }
    later["text"] = " ".join(later["window_units"])
    later["window_text"] = later["text"]
    kept = scriblerus_sound.dedupe_cross_genre_window_overlap(
        [later, first], prose=True
    )
    assert [row["text"] for row in kept] == [first["text"], later["text"]]


FISH_NOTE = (
    "ver. 178] Oppian. Halieut. lib. I. describes this fish in the following "
    "manner: 'They swim on the surface of the sea, on the back of their shells, "
    "which exactly resemble the bulk of a ship; they raise two feet like masts, "
    "and extend a membrane between, which serves as a sail; the other two feet "
    "they employ as oars at the side. They are usually seen in the Mediterranean.'"
)


def test_prose_sentence_covering_window_restores_the_full_sentence():
    window = (
        "and extend a membrane between, which serves as a sail; "
        "the other two feet they employ as oars at the side."
    )
    sentence = scriblerus_sound.prose_sentence_covering_window(FISH_NOTE, window)
    assert window in sentence
    assert "they raise two feet like masts" in sentence
    assert "They swim on the surface of the sea" in sentence
    assert sentence != window
    assert "Mediterranean" not in sentence
