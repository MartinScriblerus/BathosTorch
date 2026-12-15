#!/usr/bin/env python3
"""Sample a blind 3-tier review queue from the live prosody scorer.

Uses phonetic_similarity at its locked defaults and drops only the lines
_sound_near_self already treats as duplicates. Does not change weights
or thresholds. Each split draws candidates only from its own works.
"""

from __future__ import annotations

import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
for entry in (str(ROOT), str(BACKEND)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import prosody_analyzer  # noqa: E402
import scriblerus_search  # noqa: E402
import scriblerus_sound  # noqa: E402

_CONTENT_WORD = re.compile(r"[a-z']+")


def _content_words(text: str) -> set[str]:
    return {
        word
        for word in _CONTENT_WORD.findall((text or "").lower())
        if word not in prosody_analyzer._FUNCTION_WORDS and len(word) > 2
    }


def _content_share(a: str, b: str) -> float:
    left, right = _content_words(a), _content_words(b)
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _length_ratio(a: str, b: str) -> float:
    left, right = len(a.split()), len(b.split())
    if not left or not right:
        return 0.0
    return min(left, right) / max(left, right)
from training.prosody_review_store import (  # noqa: E402
    QUEUE_PATH,
    SPLIT_WORKS,
    assign_tiers,
    human_markup,
    is_non_verse_structural_line,
    line_number,
    load_corpus,
    load_manifest,
    record_is_non_verse_structural,
    system_markup,
    work_of_record,
    write_json,
)


def _score_pool(seed_text: str, seed_analysis: dict, pool: list[dict]) -> list[dict]:
    ranked = []
    for cand in pool:
        if record_is_non_verse_structural(cand):
            continue
        if scriblerus_sound._sound_near_self(seed_text, cand["text"], query_analysis=seed_analysis):
            continue
        score = float(
            prosody_analyzer.phonetic_similarity(
                seed_analysis,
                cand["text"],
                poetic=True,
            )
        )
        ranked.append(
            {
                "candidate_id": cand["id"],
                "work_id": cand["poem_id"],
                "text": cand["text"],
                "score": score,
                "lexical": float(scriblerus_search.text_overlap_ratio(seed_text, cand["text"])),
                "content_share": _content_share(seed_text, cand["text"]),
                "length_ratio": _length_ratio(seed_text, cand["text"]),
                "system_markup": cand["system_markup"],
            }
        )
    ranked.sort(key=lambda row: (-row["score"], row["candidate_id"]))
    return ranked


def main() -> None:
    manifest = load_manifest()
    lines_by_work: dict[str, list[dict]] = {work: [] for works in SPLIT_WORKS.values() for work in works}
    skipped_structural = 0
    for rec in load_corpus():
        if rec.get("record_type") != "line":
            continue
        work = work_of_record(rec)
        if work not in lines_by_work:
            continue
        text = rec.get("text") or ""
        analysis = prosody_analyzer.analyze_prosody(text)
        markup = human_markup(rec)
        sys_markup = system_markup(analysis)
        if is_non_verse_structural_line(
            text,
            feet=rec.get("feet"),
            meter=rec.get("meter"),
            human_markup=markup,
            system_markup=sys_markup,
        ):
            skipped_structural += 1
            continue
        lines_by_work[work].append(
            {
                "id": rec["id"],
                "poem_id": work,
                "text": text,
                "human_markup": markup,
                "system_markup": sys_markup,
                "analysis": analysis,
                "line_number": line_number(str(rec["id"])),
            }
        )
    for rows in lines_by_work.values():
        rows.sort(key=lambda row: row["line_number"])
    print(f"skipped {skipped_structural} non-verse structural lines", flush=True)

    seeds = []
    for split, works in SPLIT_WORKS.items():
        pool = [row for work in works for row in lines_by_work[work]]
        split_seeds = [row for work in works for row in lines_by_work[work]]
        print(f"{split}: {len(split_seeds)} seeds, pool {len(pool)}", flush=True)
        for index, seed in enumerate(split_seeds, start=1):
            others = [row for row in pool if row["id"] != seed["id"]]
            ranked = _score_pool(seed["text"], seed["analysis"], others)
            picked = assign_tiers(
                [
                    {
                        "candidate_id": row["candidate_id"],
                        "work_id": row["work_id"],
                        "text": row["text"],
                        "score": row["score"],
                        "lexical": row["lexical"],
                        "content_share": row["content_share"],
                        "length_ratio": row["length_ratio"],
                        "system_markup": row["system_markup"],
                    }
                    for row in ranked
                ]
            )
            order = list(picked)
            random.Random(seed["id"]).shuffle(order)
            candidates = []
            for cand in order:
                candidates.append(
                    {
                        "candidate_id": cand["candidate_id"],
                        "work_id": cand["work_id"],
                        "text": cand["text"],
                        "system_score": round(float(cand["score"]), 6),
                        "system_bucket": cand["system_bucket"],
                        "system_markup": cand["system_markup"],
                    }
                )
            seeds.append(
                {
                    "seed_id": seed["id"],
                    "work_id": seed["poem_id"],
                    "split": split,
                    "text": seed["text"],
                    "human_markup": seed["human_markup"],
                    "candidates": candidates,
                }
            )
            if index % 50 == 0 or index == len(split_seeds):
                print(f"  {split} {index}/{len(split_seeds)}", flush=True)

    _assert_isolation(seeds)
    payload = {
        "blind": True,
        "scorer": {
            "function": "prosody_analyzer.phonetic_similarity",
            "poetic": True,
            "defer_inline": False,
            "sound_weights": "locked defaults",
            "duplicate_gate": "scriblerus_sound._sound_near_self",
        },
        "seeds": seeds,
    }
    write_json(QUEUE_PATH, payload)
    print(f"wrote {QUEUE_PATH} ({len(seeds)} seeds)")


def _assert_isolation(seeds: list[dict]) -> None:
    allowed = {split: set(works) for split, works in SPLIT_WORKS.items()}
    for seed in seeds:
        ok = allowed[seed["split"]]
        if seed["work_id"] not in ok:
            raise SystemExit(f"{seed['seed_id']} is in the wrong split")
        for cand in seed["candidates"]:
            if cand["work_id"] not in ok:
                raise SystemExit(
                    f"{seed['seed_id']} ({seed['split']}) drew {cand['candidate_id']} "
                    f"from {cand['work_id']}"
                )
            if cand["candidate_id"] == seed["seed_id"]:
                raise SystemExit(f"{seed['seed_id']} was sampled as its own candidate")


if __name__ == "__main__":
    main()
