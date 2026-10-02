"""Sound quiz: full-poem pool, hidden gold is not a miss, chime vs mute."""

from __future__ import annotations

from training import eval_sound as es


def _line(lid: str, poem: str, text: str) -> dict:
    return {
        "id": lid,
        "poem_id": poem,
        "text": text,
        "kind": "verse",
        "record_type": "line",
    }


def _pair(a: dict, b: dict, feature: str = "rhyme") -> dict:
    return {
        "pair_type": "positive",
        "feature": feature,
        "poem_id": a["poem_id"],
        "a": a,
        "b": b,
    }


def _patch_rank(monkeypatch, scores: dict[tuple[str, str], float]) -> None:
    def fake_rank(seed, candidates, **kwargs):
        sid = str(seed.get("id") or "")
        out = []
        for c in candidates:
            cid = str(c.get("id") or "")
            if not cid or cid == sid:
                continue
            out.append((cid, float(scores.get((sid, cid), 0.0))))
        out.sort(key=lambda t: t[1], reverse=True)
        return out

    monkeypatch.setattr(es, "rank_candidates", fake_rank)


def test_merge_keeps_unmarked_lines():
    chance = _line("chance", "essay", "To teach vain Wits a science little known chance")
    dance = _line("dance", "essay", "T' admire superior sense, and doubt their own dance")
    ants = _line("ants", "essay", "Something that ends in ants")
    mute = _line("mute", "essay", "Though oft the ear the open vowels tire")
    pairs = [_pair(chance, dance)]
    pair_only = es._merge_line_index(pairs, None)
    assert set(pair_only) == {"chance", "dance"}
    full = es._merge_line_index(pairs, [chance, dance, ants, mute])
    assert set(full) == {"chance", "dance", "ants", "mute"}
    pool = es._pool_for_seed(chance, full, pool_mode="same_poem")
    assert {c["id"] for c in pool} >= {"chance", "dance", "ants", "mute"}


def test_hidden_gold_is_not_a_miss():
    chance = _line("chance", "essay", "Let such teach others who themselves excel chance")
    ants = _line("ants", "essay", "And censure freely who have written well ants")
    qrels = {"chance": {"dance"}}
    lines = {"chance": chance, "ants": ants}
    out = es.evaluate_policy(
        qrels, lines, pool_mode="same_poem", with_sense_strata=False
    )
    assert out["n_queries"] == 0
    assert out["n_skipped_all_gold_hidden"] == 1
    assert out["n_hidden_gold"] == 1
    assert out.get("metrics") == {}


def test_trivial_pair_pool_is_not_sound(monkeypatch):
    chance = _line("chance", "essay", "A little learning is a dangerous thing chance")
    dance = _line("dance", "essay", "Drink deep, or taste not the Pierian spring dance")
    qrels = {"chance": {"dance"}}
    lines = {"chance": chance, "dance": dance}
    _patch_rank(monkeypatch, {("chance", "dance"): 1.0})
    out = es.evaluate_policy(
        qrels, lines, pool_mode="same_poem", with_sense_strata=False
    )
    assert out["n_queries"] == 1
    assert out["n_trivial_pool"] == 1
    assert out["n_candidates_mean"] == 1.0
    assert out["metrics"]["Recall@1"] == 1.0


def test_chime_beats_mute_when_ants_is_present(monkeypatch):
    chance = _line("chance", "essay", "And ten low words oft creep in one dull line chance")
    dance = _line("dance", "essay", "While they ring round the same unvaried chime dance")
    ants = _line("ants", "essay", "These equal syllables alone require ants")
    mute = _line("mute", "essay", "Though oft the ear the open vowels tire")
    qrels = {"chance": {"dance"}}
    lines = {
        "chance": chance,
        "dance": dance,
        "ants": ants,
        "mute": mute,
    }
    _patch_rank(
        monkeypatch,
        {
            ("chance", "dance"): 0.9,
            ("chance", "ants"): 0.8,
            ("chance", "mute"): 0.1,
        },
    )
    monkeypatch.setattr(
        es,
        "_lines_rhyme",
        lambda a, b: {a.split()[-1], b.split()[-1]} <= {"chance", "dance", "ants"},
    )
    exam = es.rhyme_chime_exam(qrels, lines, poem_id="essay")
    assert exam["n_hidden_partner_ids"] == 0
    assert exam["n_with_partner_in_pool"] == 1
    assert exam["chime_beats_nonrhyme"] == 1.0
    assert exam["n_other_chimes_in_poem"] == 1
    assert exam["this_couplet_first_among_chimes"] == 1.0
    assert exam["n_only_one_chime_in_poem"] == 0


def test_ants_ahead_of_dance_is_not_a_sound_miss(monkeypatch):
    chance = _line("chance", "essay", "Something chance")
    dance = _line("dance", "essay", "Something dance")
    ants = _line("ants", "essay", "Something ants")
    mute = _line("mute", "essay", "Something tire")
    qrels = {"chance": {"dance"}}
    lines = {
        "chance": chance,
        "dance": dance,
        "ants": ants,
        "mute": mute,
    }
    _patch_rank(
        monkeypatch,
        {
            ("chance", "ants"): 0.9,
            ("chance", "dance"): 0.5,
            ("chance", "mute"): 0.1,
        },
    )
    monkeypatch.setattr(
        es,
        "_lines_rhyme",
        lambda a, b: {a.split()[-1], b.split()[-1]} <= {"chance", "dance", "ants"},
    )
    exam = es.rhyme_chime_exam(qrels, lines, poem_id="essay")
    assert exam["chime_beats_nonrhyme"] == 1.0
    assert exam["this_couplet_first_among_chimes"] == 0.0


def test_hidden_dance_does_not_score_ants_as_the_answer():
    chance = _line("chance", "essay", "Something chance")
    ants = _line("ants", "essay", "Something ants")
    mute = _line("mute", "essay", "Something tire")
    qrels = {"chance": {"dance"}}
    lines = {"chance": chance, "ants": ants, "mute": mute}
    exam = es.rhyme_chime_exam(qrels, lines, poem_id="essay")
    assert exam["n_hidden_partner_ids"] == 1
    assert exam["n_with_partner_in_pool"] == 0
    assert exam["chime_beats_nonrhyme"] is None
    assert exam["this_couplet_first_among_chimes"] is None
