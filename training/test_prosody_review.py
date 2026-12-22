"""Prosody gold split, blind queue tiers, and graded metrics. No scorer changes."""

import pytest

from training.prosody_review_store import (
    BATCH_LABEL,
    EXPECTED_RECORDS,
    SPLIT_OF_WORK,
    SPLIT_WORKS,
    assign_tiers,
    build_manifest,
    calibration_batch_ids,
    grade_of,
    is_non_verse_structural_line,
    judgment_rows,
    load_corpus,
    mrr,
    ndcg_at_k,
    next_review,
    public_seed,
)


def test_split_is_by_whole_work_and_matches_the_freeze():
    assert SPLIT_WORKS["train"] == (
        "pope_rol",
        "pope_eoc",
        "gay_shep_prol",
        "swift_shower",
    )
    assert SPLIT_OF_WORK["gay_shep_monday"] == "test_in_domain"
    assert SPLIT_OF_WORK["addison_campaign"] == "test_ood_addison"
    assert SPLIT_OF_WORK["epistle_arbuthnot"] == "test_ood_arbuthnot"
    assert sum(EXPECTED_RECORDS[work] for work in SPLIT_WORKS["train"]) == 761
    assert EXPECTED_RECORDS["gay_shep_monday"] == 265
    assert EXPECTED_RECORDS["addison_campaign"] == 917
    assert EXPECTED_RECORDS["epistle_arbuthnot"] == 935
    try:
        records = load_corpus()
    except FileNotFoundError:
        pytest.skip("annotated corpus is not in this checkout")
    manifest = build_manifest(records, source="sound_corpus.jsonl")
    assert manifest["unit"] == "whole_work"
    assert manifest["splits"]["train"]["records"] == 761
    assert manifest["splits"]["test_in_domain"]["records"] == 265
    assert manifest["splits"]["test_ood_addison"]["records"] == 917
    assert manifest["splits"]["test_ood_arbuthnot"]["records"] == 935
    train_ids = set(manifest["splits"]["train"]["line_ids"])
    held = set(manifest["splits"]["test_in_domain"]["line_ids"])
    ood = set(manifest["splits"]["test_ood_addison"]["line_ids"])
    assert train_ids.isdisjoint(held)
    assert train_ids.isdisjoint(ood)
    assert held.isdisjoint(ood)
    arbuthnot = set(manifest["splits"]["test_ood_arbuthnot"]["line_ids"])
    assert arbuthnot.isdisjoint(train_ids | held | ood)


def test_tiers_keep_top_mid_and_hard_negatives_apart():
    ranked = []
    for i in range(60):
        ranked.append(
            {
                "candidate_id": f"c{i}",
                "score": 1 - i / 100,
                "lexical": 0.01,
                "content_share": 0.8 if i in (22, 35, 45) else 0.0,
                "length_ratio": 0.95 if i in (22, 35, 45) else 0.2,
            }
        )
    picked = assign_tiers(ranked)
    buckets = {}
    for row in picked:
        buckets.setdefault(row["system_bucket"], []).append(row["candidate_id"])
    assert buckets["tier_1_near_exact"] == ["c0", "c1", "c2"]
    assert len(buckets["tier_2_close"]) == 3
    assert set(buckets["tier_3_no_match"]) == {"c22", "c35", "c45"}
    assert "c59" not in buckets["tier_3_no_match"]
    assert set(buckets["tier_1_near_exact"]).isdisjoint(buckets["tier_2_close"])
    assert set(buckets["tier_3_no_match"]).isdisjoint(buckets["tier_1_near_exact"])


def test_review_payload_hides_bucket_and_score():
    seed = {
        "seed_id": "pope_rol_l001",
        "work_id": "pope_rol",
        "split": "train",
        "text": "What dire Offence",
        "human_markup": {"meter": "iambic"},
        "candidates": [
            {
                "candidate_id": "pope_rol_l002",
                "work_id": "pope_rol",
                "text": "What mighty contests",
                "system_score": 0.91,
                "system_bucket": "tier_1_near_exact",
                "system_markup": {
                    "meter": "irregular",
                    "stress_notation": "1/1/1/1",
                    "syllable_count": 8,
                    "rhyme_part": "EH1 S T",
                },
            }
        ],
    }
    payload = public_seed(seed, 0, 4)
    cand = payload["seed"]["candidates"][0]
    assert "system_bucket" not in cand
    assert "system_score" not in cand
    assert "stress_notation" not in cand["system_markup"]
    assert "meter" not in cand["system_markup"]
    assert cand["system_markup"]["rhyme_part"] == "EH1 S T"
    view = next_review({"seeds": [seed]}, set())
    assert view["seed"]["split"] == "train"
    assert next_review({"seeds": [seed]}, {"pope_rol_l001"})["done"] is True


def _seed(work: str, n: int, split: str) -> dict:
    return {
        "seed_id": f"{work}_l{n:03d}",
        "work_id": work,
        "split": split,
        "text": work,
        "candidates": [],
    }


def test_calibration_batch_serves_monday_then_balanced_train():
    seeds = [_seed("gay_shep_monday", n, "test_in_domain") for n in range(1, 41)]
    for work in ("pope_rol", "pope_eoc", "gay_shep_prol", "swift_shower"):
        seeds.extend(_seed(work, n, "train") for n in range(1, 9))
    seeds.extend(_seed("addison_campaign", n, "test_ood_addison") for n in range(1, 11))
    batch = calibration_batch_ids(seeds)
    assert len(batch) == 50
    assert all(sid.startswith("gay_shep_monday_") for sid in batch[:30])
    train = batch[30:]
    assert len(train) == 20
    assert all(not sid.startswith("addison_") for sid in batch)
    for work in ("pope_rol", "pope_eoc", "gay_shep_prol", "swift_shower"):
        assert sum(1 for sid in train if sid.startswith(work + "_")) == 5
    view = next_review({"seeds": seeds}, set())
    assert view["seed"]["work_id"] == "gay_shep_monday"
    assert view["seed"]["split"] == "test_in_domain"
    assert view["completed"] == 0
    assert view["total"] == 50
    assert view["batch_label"] == BATCH_LABEL
    done = set(batch)
    after = next_review({"seeds": seeds}, done)
    assert after["batch"] == 2
    assert after["seed"]["split"] == "test_in_domain"
    assert after["seed"]["seed_id"] not in done


def _verse_seed(work: str, n: int, split: str) -> dict:
    row = _seed(work, n, split)
    row["text"] = f"A pastoral verse line number {n} from {work}."
    row["human_markup"] = {"feet": [{"foot_type": "iamb"}], "meter": "iambic"}
    row["candidates"] = [
        {
            "candidate_id": f"{work}_c{n:03d}",
            "work_id": work,
            "text": f"A pastoral candidate verse line {n} from {work}.",
            "system_markup": {"meter": "iambic"},
        }
    ]
    return row


def test_non_verse_structural_filter_skips_speaker_headings():
    assert is_non_verse_structural_line(
        "LOBBIN CLOUT.",
        feet=[{"foot_type": "removed", "removed": True}],
        meter="iambic",
    )
    assert is_non_verse_structural_line(
        "CUDDY.",
        feet="removed",
        meter="irregular",
    )
    assert is_non_verse_structural_line(
        "LOBBIN CLOUT.",
        meter="irregular",
    )
    assert is_non_verse_structural_line(
        "Lobbin Clout, Cuddy, Cloddipole.",
        feet=[{"foot_type": "removed", "removed": True}],
    )
    # Ordinary short verse stays.
    assert not is_non_verse_structural_line(
        "Sung Bumpkinet and Bowzybee,",
        feet=[{"foot_type": "iamb"}],
        meter="iambic",
    )
    heading = {
        "seed_id": "gay_shep_monday_l002",
        "work_id": "gay_shep_monday",
        "split": "test_in_domain",
        "text": "LOBBIN CLOUT.",
        "human_markup": {"feet": [{"foot_type": "removed", "removed": True}]},
        "candidates": [
            {
                "candidate_id": "gay_shep_monday_l003",
                "work_id": "gay_shep_monday",
                "text": "A longer pastoral verse line for the pool.",
                "system_markup": {"meter": "iambic"},
            }
        ],
    }
    verse = _verse_seed("gay_shep_monday", 17, "test_in_domain")
    verse["candidates"] = [
        {
            "candidate_id": "gay_shep_monday_l002",
            "work_id": "gay_shep_monday",
            "text": "LOBBIN CLOUT.",
            "system_markup": {"meter": "irregular"},
        },
        {
            "candidate_id": "gay_shep_monday_l018",
            "work_id": "gay_shep_monday",
            "text": "Another pastoral verse that should remain.",
            "system_markup": {"meter": "iambic"},
        },
    ]
    seeds = [heading, verse]
    seeds.extend(_verse_seed("gay_shep_monday", n, "test_in_domain") for n in range(3, 45))
    for work in ("pope_rol", "pope_eoc", "gay_shep_prol", "swift_shower"):
        seeds.extend(_verse_seed(work, n, "train") for n in range(1, 9))
    batch = calibration_batch_ids(seeds)
    assert len(batch) == 50
    assert "gay_shep_monday_l002" not in batch
    view = next_review({"seeds": seeds}, set())
    assert view["seed"]["seed_id"] != "gay_shep_monday_l002"
    assert view["total"] == 50
    assert all(
        cand["candidate_id"] != "gay_shep_monday_l002"
        for cand in view["seed"]["candidates"]
    )


def test_submit_copies_the_stored_score_and_graded_metrics():
    seed = {
        "seed_id": "s",
        "work_id": "pope_rol",
        "split": "train",
        "candidates": [
            {"candidate_id": "a", "system_score": 0.2, "system_bucket": "tier_3_no_match"},
            {"candidate_id": "b", "system_score": 0.8, "system_bucket": "tier_1_near_exact"},
        ],
    }
    rows = judgment_rows(
        seed,
        [
            {"candidate_id": "b", "human_tier": "tier_1", "bad_markup": False},
            {"candidate_id": "a", "human_tier": "tier_3", "bad_markup": True},
        ],
        timestamp="2026-12-13T00:00:00+00:00",
    )
    by_id = {row["candidate_id"]: row for row in rows}
    assert by_id["b"]["system_score"] == 0.8
    assert by_id["b"]["system_bucket"] == "tier_1_near_exact"
    assert by_id["a"]["bad_markup"] is True
    assert grade_of("tier_1") == 2
    assert grade_of("tier_2") == 1
    assert grade_of("tier_3") == 0
    # System order b then a matches the human preference.
    assert ndcg_at_k([2, 0], 2) == 1
    assert mrr([0, 2]) == 0.5
    with pytest.raises(ValueError):
        judgment_rows(seed, [{"candidate_id": "b", "human_tier": "tier_1"}])
