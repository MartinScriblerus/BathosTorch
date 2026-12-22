"""Frozen prosody-gold split, review queue, and confirmed judgments.

Reads and writes the data files. Does not score lines and does not
change prosody weights or duplicate thresholds.
"""

from __future__ import annotations

import json
import math
import random
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CORPUS_CANDIDATES = (
    ROOT / "sound_corpus.jsonl",
    ROOT / "scribler-bot" / "public" / "sound_corpus.jsonl",
    ROOT / "training" / "out" / "prosody" / "sound-gold-freeze-v1" / "sound_corpus.frozen.jsonl",
)
MANIFEST_PATH = DATA / "prosody_split_manifest.json"
QUEUE_PATH = DATA / "prosody_review_queue.json"
GOLD_PATH = DATA / "prosody_confirmed_gold.jsonl"

# Whole works, never random lines. Counts are lines + links.
SPLIT_WORKS: dict[str, tuple[str, ...]] = {
    "train": ("pope_rol", "pope_eoc", "gay_shep_prol", "swift_shower"),
    "test_in_domain": ("gay_shep_monday",),
    "test_ood_addison": ("addison_campaign",),
    "test_ood_arbuthnot": ("epistle_arbuthnot",),
}
EXPECTED_RECORDS = {
    "pope_rol": 314,
    "pope_eoc": 102,
    "gay_shep_prol": 209,
    "swift_shower": 136,
    "gay_shep_monday": 265,
    "addison_campaign": 917,
    "epistle_arbuthnot": 935,
}
SPLIT_OF_WORK = {
    work: split for split, works in SPLIT_WORKS.items() for work in works
}
TIER_GRADE = {"tier_1": 2, "tier_2": 1, "tier_3": 0}
TIER_BUCKETS = ("tier_1_near_exact", "tier_2_close", "tier_3_no_match")
HUMAN_TIERS = ("tier_1", "tier_2", "tier_3")
BATCH_LABEL = "Batch 1: Scriblerian Calibration"
IN_DOMAIN_BATCH = 30
TRAIN_PER_WORK = 5
_ALPHA_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_VERSE_GLUE = frozenset(
    {
        "a",
        "an",
        "and",
        "as",
        "at",
        "by",
        "for",
        "from",
        "in",
        "into",
        "of",
        "on",
        "or",
        "the",
        "to",
        "with",
        "that",
        "this",
        "his",
        "her",
        "their",
        "our",
        "my",
        "thy",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "not",
        "no",
        "nor",
        "but",
        "so",
        "yet",
        "if",
        "when",
        "who",
        "whom",
        "which",
        "what",
        "all",
        "both",
        "each",
        "every",
        "some",
        "any",
        "than",
        "then",
        "there",
        "here",
        "how",
        "why",
        "where",
        "while",
        "upon",
        "over",
        "under",
        "into",
        "unto",
        "through",
        "between",
        "among",
        "amid",
        "amidst",
        "above",
        "below",
        "before",
        "after",
        "against",
        "without",
        "within",
        "beyond",
        "beside",
        "besides",
        "toward",
        "towards",
        "across",
        "around",
        "about",
        "down",
        "up",
        "out",
        "off",
        "once",
        "still",
        "ever",
        "never",
        "only",
        "also",
        "too",
        "very",
        "more",
        "most",
        "such",
        "own",
        "like",
        "near",
        "far",
        "now",
        "soon",
        "again",
        "away",
        "back",
        "well",
        "ill",
        "yes",
        "o",
        "oh",
        "ah",
        "ha",
        "lo",
        "nay",
        "ye",
        "you",
        "he",
        "she",
        "it",
        "we",
        "they",
        "them",
        "him",
        "me",
        "us",
        "i",
        "thou",
        "thee",
        "thine",
        "mine",
        "hers",
        "ours",
        "yours",
        "theirs",
    }
)


def corpus_path() -> Path:
    for path in CORPUS_CANDIDATES:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "sound_corpus.jsonl was not found at the repo root, "
        "scribler-bot/public, or the frozen gold copy."
    )


def load_corpus(path: Optional[Path] = None) -> list[dict[str, Any]]:
    src = path or corpus_path()
    rows = []
    with src.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def poem_of_line_id(line_id: str) -> str:
    text = str(line_id or "")
    if "_l" in text:
        return text.rsplit("_l", 1)[0]
    return ""


def work_of_record(rec: Mapping[str, Any]) -> str:
    if rec.get("record_type") == "line":
        return str(rec.get("poem_id") or "")
    poems = {
        poem_of_line_id(str(span.get("line_id") or ""))
        for span in rec.get("spans") or []
    }
    poems.discard("")
    if len(poems) == 1:
        return next(iter(poems))
    return ""


def line_number(line_id: str) -> int:
    match = re.search(r"(\d+)$", str(line_id or ""))
    return int(match.group(1)) if match else 0


def build_manifest(records: Sequence[Mapping[str, Any]], source: str) -> dict[str, Any]:
    by_work: dict[str, list[Mapping[str, Any]]] = {work: [] for work in EXPECTED_RECORDS}
    unknown = []
    for rec in records:
        work = work_of_record(rec)
        if work not in by_work:
            unknown.append(rec.get("id"))
            continue
        by_work[work].append(rec)
    if unknown:
        raise ValueError(f"records outside the frozen poems: {unknown[:8]}")

    splits: dict[str, Any] = {}
    for split, works in SPLIT_WORKS.items():
        work_counts = {}
        line_ids: list[str] = []
        link_ids: list[str] = []
        for work in works:
            rows = by_work[work]
            n_lines = sum(1 for row in rows if row.get("record_type") == "line")
            n_links = sum(1 for row in rows if row.get("record_type") == "link")
            records_n = n_lines + n_links
            if records_n != EXPECTED_RECORDS[work]:
                raise ValueError(
                    f"{work} has {records_n} records, expected {EXPECTED_RECORDS[work]}"
                )
            work_counts[work] = {
                "lines": n_lines,
                "links": n_links,
                "records": records_n,
            }
            line_ids.extend(
                str(row["id"]) for row in rows if row.get("record_type") == "line"
            )
            link_ids.extend(
                str(row["id"]) for row in rows if row.get("record_type") == "link"
            )
        splits[split] = {
            "works": work_counts,
            "records": sum(item["records"] for item in work_counts.values()),
            "lines": sum(item["lines"] for item in work_counts.values()),
            "line_ids": line_ids,
            "link_ids": link_ids,
        }
    return {
        "frozen": True,
        "unit": "whole_work",
        "source": source,
        "splits": splits,
    }


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_manifest() -> dict[str, Any]:
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"missing {MANIFEST_PATH}")
    return read_json(MANIFEST_PATH)


def load_queue() -> dict[str, Any]:
    if not QUEUE_PATH.is_file():
        raise FileNotFoundError(f"missing {QUEUE_PATH}")
    return read_json(QUEUE_PATH)


def confirmed_seed_ids(path: Path = GOLD_PATH) -> set[str]:
    if not path.is_file():
        return set()
    found = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        found.add(str(json.loads(line).get("seed_id") or ""))
    found.discard("")
    return found


def load_gold(path: Path = GOLD_PATH) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def append_judgments(rows: Sequence[Mapping[str, Any]], path: Path = GOLD_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def human_markup(rec: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "meter": rec.get("meter"),
        "meter_length": rec.get("meter_length"),
        "feet": rec.get("feet") or [],
        "contour": rec.get("contour") or {},
        "words": rec.get("words") or [],
        "phenomena": rec.get("phenomena") or [],
    }


def system_markup(analysis: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "meter": analysis.get("meter"),
        "syllable_count": analysis.get("syllable_count"),
        "stress_notation": analysis.get("stress_notation"),
        "rhyme_part": analysis.get("rhyme_part"),
    }


def _alpha_words(text: str) -> list[str]:
    return _ALPHA_WORD.findall(text or "")


def _feet_are_removed(feet: Any) -> bool:
    """True when the annotated tape marks the line as removed (non-verse)."""
    if feet == "removed":
        return True
    if isinstance(feet, str) and feet.strip().lower() == "removed":
        return True
    if isinstance(feet, list) and feet:
        return all(
            foot == "removed"
            or (
                isinstance(foot, dict)
                and (
                    foot.get("removed") is True
                    or str(foot.get("foot_type") or "").strip().lower() == "removed"
                )
            )
            for foot in feet
        )
    return False


def _all_caps_words(text: str, *, max_words: int) -> bool:
    words = _alpha_words(text)
    if not words or len(words) > max_words:
        return False
    return all(word.isupper() for word in words)


def _looks_like_stage_or_argument(text: str) -> bool:
    """Short cast / speaker / argument headers (not ordinary short verse)."""
    alpha = _alpha_words(text)
    if not alpha or len(alpha) > 4:
        return False
    if any(word.lower() in _VERSE_GLUE for word in alpha):
        return False
    # Name-like tokens only: ALL CAPS or Leading capital (Lobbin Clout / CUDDY).
    for word in alpha:
        if word.isupper():
            continue
        if word[0].isupper() and word[1:].islower():
            continue
        return False
    return True


def is_non_verse_structural_line(
    text: str = "",
    *,
    feet: Any = None,
    meter: Any = None,
    human_markup: Optional[Mapping[str, Any]] = None,
    system_markup: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Speaker headings, cast lists, and short argument/stage lines.

    Filters records where ``feet == "removed"`` (or every foot is removed),
    irregular meter with ≤3 ALL-CAPS words, or short (≤4 word) stage /
    argument headers. Ordinary short verse is kept.
    """
    human = human_markup or {}
    system = system_markup or {}
    feet_val = feet if feet is not None else human.get("feet")
    meter_val = (
        meter
        if meter is not None
        else (human.get("meter") if human.get("meter") is not None else system.get("meter"))
    )
    meter_l = str(meter_val or "").lower()
    body = str(text or "")
    n_words = len(body.split())

    if _feet_are_removed(feet_val):
        return True
    if "irregular" in meter_l and _all_caps_words(body, max_words=3):
        return True
    if n_words <= 4 and (
        _all_caps_words(body, max_words=4) or _looks_like_stage_or_argument(body)
    ):
        return True
    return False


def record_is_non_verse_structural(rec: Mapping[str, Any]) -> bool:
    """Corpus / seed / candidate row → structural non-verse?"""
    human = rec.get("human_markup") if isinstance(rec.get("human_markup"), Mapping) else None
    system = rec.get("system_markup") if isinstance(rec.get("system_markup"), Mapping) else None
    return is_non_verse_structural_line(
        str(rec.get("text") or ""),
        feet=rec.get("feet") if "feet" in rec else None,
        meter=rec.get("meter") if "meter" in rec else None,
        human_markup=human,
        system_markup=system,
    )


def verse_only_seed(seed: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    """Drop a non-verse seed, or strip non-verse candidates from a verse seed."""
    if record_is_non_verse_structural(seed):
        return None
    raw = list(seed.get("candidates") or [])
    if not raw:
        # Incomplete / test seeds may omit candidates; keep the verse seed.
        return dict(seed)
    candidates = [
        dict(cand)
        for cand in raw
        if not record_is_non_verse_structural(cand)
    ]
    if not candidates:
        return None
    out = dict(seed)
    out["candidates"] = candidates
    return out


def verse_only_queue(queue: Mapping[str, Any]) -> dict[str, Any]:
    """Queue view with structural non-verse seeds/candidates removed."""
    seeds = []
    for seed in queue.get("seeds") or []:
        cleaned = verse_only_seed(seed)
        if cleaned is not None:
            seeds.append(cleaned)
    out = dict(queue)
    out["seeds"] = seeds
    return out


def assign_tiers(ranked: Sequence[Mapping[str, Any]], per_tier: int = 3) -> list[dict[str, Any]]:
    """Take top, mid-band, and hard-negative slices from a score-desc list.

    ``ranked`` items need candidate_id, score, and lexical. Exact duplicates
    are the caller's job to drop before this.
    """
    rows = [dict(item) for item in ranked]
    used: set[str] = set()
    chosen: list[dict[str, Any]] = []

    def take(items: Iterable[Mapping[str, Any]], bucket: str, n: int) -> None:
        got = 0
        for item in items:
            cid = str(item.get("candidate_id") or "")
            if not cid or cid in used:
                continue
            used.add(cid)
            chosen.append({**dict(item), "system_bucket": bucket})
            got += 1
            if got >= n:
                break

    take(rows[:per_tier], "tier_1_near_exact", per_tier)
    if len(rows) > per_tier * 2:
        mid = len(rows) // 2
        take(rows[max(0, mid - 1) : mid + per_tier + 1], "tier_2_close", per_tier)
    else:
        take(rows[per_tier : per_tier * 2], "tier_2_close", per_tier)

    # Rank 20–50 (1-based), not the floor of the pool. Prefer lines that
    # share content words or length so the miss is a real confound.
    window = [
        row
        for row in rows[19:50]
        if str(row.get("candidate_id") or "") not in used
    ]
    if len(window) < per_tier:
        window = [
            row
            for row in rows[per_tier * 2 : per_tier * 2 + 40]
            if str(row.get("candidate_id") or "") not in used
        ]

    def _hardness(row: Mapping[str, Any]) -> tuple[float, float, float]:
        return (
            float(row.get("content_share") or 0),
            float(row.get("length_ratio") or 0),
            float(row.get("lexical") or 0),
        )

    take(sorted(window, key=_hardness, reverse=True), "tier_3_no_match", per_tier)
    return chosen


def _sample_ids(rows: Sequence[Mapping[str, Any]], n: int, salt: str) -> list[str]:
    ordered = sorted(
        rows,
        key=lambda seed: (line_number(str(seed.get("seed_id") or "")), str(seed.get("seed_id") or "")),
    )
    ids = [str(seed.get("seed_id") or "") for seed in ordered if seed.get("seed_id")]
    rng = random.Random(f"prosody-batch1:{salt}")
    rng.shuffle(ids)
    return ids[:n]


def calibration_batch_ids(seeds: Sequence[Mapping[str, Any]]) -> list[str]:
    """30 held-out Monday verse lines, then 20 train lines, five from each work.

    Speaker headings / cast / argument lines are skipped so Batch 1 stays 50
    valid verse seeds (Monday replacements come from other gay_shep_monday verse).
    """
    by_work: dict[str, list[Mapping[str, Any]]] = {}
    for seed in seeds:
        if record_is_non_verse_structural(seed):
            continue
        by_work.setdefault(str(seed.get("work_id") or ""), []).append(seed)
    monday = _sample_ids(by_work.get("gay_shep_monday") or [], IN_DOMAIN_BATCH, "gay_shep_monday")
    columns = [
        _sample_ids(by_work.get(work) or [], TRAIN_PER_WORK, work)
        for work in SPLIT_WORKS["train"]
    ]
    train_ids: list[str] = []
    for index in range(TRAIN_PER_WORK):
        for column in columns:
            if index < len(column):
                train_ids.append(column[index])
    return monday + train_ids


def public_seed(seed: Mapping[str, Any], completed: int, total: int) -> dict[str, Any]:
    """Review payload. Bucket and score stay on disk so the screen is blind."""
    candidates = []
    for cand in seed.get("candidates") or []:
        raw_markup = cand.get("system_markup") or {}
        candidates.append(
            {
                "candidate_id": cand.get("candidate_id"),
                "work_id": cand.get("work_id"),
                "text": cand.get("text"),
                "system_markup": {
                    "syllable_count": raw_markup.get("syllable_count"),
                    "rhyme_part": raw_markup.get("rhyme_part"),
                },
            }
        )
    return {
        "done": False,
        "completed": completed,
        "total": total,
        "seed": {
            "seed_id": seed.get("seed_id"),
            "work_id": seed.get("work_id"),
            "split": seed.get("split"),
            "text": seed.get("text"),
            "human_markup": seed.get("human_markup") or {},
            "candidates": candidates,
        },
    }


def _deferred_seeds(
    seeds: Sequence[Mapping[str, Any]], batch_ids: set[str]
) -> list[Mapping[str, Any]]:
    split_order = {"test_in_domain": 0, "train": 1, "test_ood_addison": 2}

    def sort_key(seed: Mapping[str, Any]) -> tuple:
        return (
            split_order.get(str(seed.get("split") or ""), 9),
            line_number(str(seed.get("seed_id") or "")),
            str(seed.get("seed_id") or ""),
        )

    return sorted(
        (seed for seed in seeds if str(seed.get("seed_id") or "") not in batch_ids),
        key=sort_key,
    )


def next_review(queue: Mapping[str, Any], done_ids: set[str]) -> dict[str, Any]:
    """Serve the 50-seed Scriblerian batch before Addison and the rest.

    Structural non-verse lines (speaker headings, cast/argument headers) are
    skipped automatically. Batch 1 stays 50 valid verse seeds.
    """
    cleaned = verse_only_queue(queue)
    seeds = list(cleaned.get("seeds") or [])
    by_id = {str(seed.get("seed_id") or ""): seed for seed in seeds}
    batch_ids = [sid for sid in calibration_batch_ids(seeds) if sid in by_id]
    batch_done = sum(1 for sid in batch_ids if sid in done_ids)
    batch_remaining = [by_id[sid] for sid in batch_ids if sid not in done_ids]
    if batch_remaining:
        payload = public_seed(batch_remaining[0], batch_done, len(batch_ids))
        payload["batch"] = 1
        payload["batch_label"] = BATCH_LABEL
        return payload
    deferred = [
        seed
        for seed in _deferred_seeds(seeds, set(batch_ids))
        if str(seed.get("seed_id") or "") not in done_ids
    ]
    if not deferred:
        return {
            "done": True,
            "completed": len(batch_ids),
            "total": len(batch_ids) or len(seeds),
            "batch": 1,
            "batch_label": BATCH_LABEL,
            "seed": None,
        }
    deferred_done = len(seeds) - len(batch_ids) - len(deferred)
    payload = public_seed(deferred[0], deferred_done, len(seeds) - len(batch_ids))
    payload["batch"] = 2
    payload["batch_label"] = "After Batch 1"
    return payload


def judgment_rows(
    seed: Mapping[str, Any],
    marks: Sequence[Mapping[str, Any]],
    *,
    timestamp: Optional[str] = None,
) -> list[dict[str, Any]]:
    by_id = {
        str(cand.get("candidate_id") or ""): cand
        for cand in seed.get("candidates") or []
    }
    expected = set(by_id)
    got = {str(mark.get("candidate_id") or "") for mark in marks}
    if got != expected or len(marks) != len(expected):
        missing = sorted(expected - got)
        raise ValueError(
            "every candidate on this seed needs a tier"
            + (f" (missing {', '.join(missing[:4])})" if missing else "")
        )
    stamped = timestamp or utc_now()
    rows = []
    for mark in marks:
        cid = str(mark.get("candidate_id") or "")
        tier = str(mark.get("human_tier") or "")
        if tier not in HUMAN_TIERS:
            raise ValueError(f"human_tier must be one of {HUMAN_TIERS}")
        cand = by_id[cid]
        rows.append(
            {
                "seed_id": seed.get("seed_id"),
                "work_id": seed.get("work_id"),
                "split": seed.get("split"),
                "candidate_id": cid,
                "system_score": cand.get("system_score"),
                "system_bucket": cand.get("system_bucket"),
                "human_tier": tier,
                "bad_markup": bool(mark.get("bad_markup")),
                "timestamp": stamped,
            }
        )
    return rows


def grade_of(human_tier: str) -> int:
    if human_tier not in TIER_GRADE:
        raise ValueError(f"unknown human tier {human_tier}")
    return TIER_GRADE[human_tier]


def _dcg(grades: Sequence[int], k: int) -> float:
    total = 0.0
    for index, grade in enumerate(grades[:k], start=1):
        total += (2 ** int(grade) - 1) / math.log2(index + 1)
    return total


def ndcg_at_k(grades_in_rank_order: Sequence[int], k: int) -> float:
    ideal = _dcg(sorted(grades_in_rank_order, reverse=True), k)
    if ideal <= 0:
        return 0.0
    return _dcg(grades_in_rank_order, k) / ideal


def mrr(grades_in_rank_order: Sequence[int]) -> float:
    for index, grade in enumerate(grades_in_rank_order, start=1):
        if grade > 0:
            return 1.0 / index
    return 0.0


def mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)
