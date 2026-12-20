#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping


TOP_K = 100
HARD_NEGATIVE_LIMIT = 5
TOKEN_RE = re.compile(r"[a-z']+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Enrich contrary gold JSONL with live top-100 reachability."
    )
    parser.add_argument("--run-tag")
    parser.add_argument("--cause")
    parser.add_argument(
        "--input",
        type=Path,
        help=(
            "Source contrary-gold JSONL. Defaults to an existing enriched file, "
            "then a discovered contrary-gold file."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("contrary_gold_enriched.jsonl"),
    )
    parser.add_argument(
        "--foil-cache",
        type=Path,
        default=Path("foil_cache.json"),
        help="Disk cache for deterministic Ollama foil-generation calls.",
    )
    parser.add_argument(
        "--reprocess-completed",
        action="store_true",
        help=(
            "Re-run queries already completed for this run tag. Useful once "
            "when populating a newly introduced Ollama cache."
        ),
    )
    parser.add_argument(
        "--split-only",
        action="store_true",
        help="Assign deterministic query-grouped 70/15/15 splits without retrieval.",
    )
    parser.add_argument("--split-seed", type=int, default=42)
    return parser.parse_args()


def find_repository() -> Path:
    starts = (Path.cwd().resolve(), Path(__file__).resolve().parent)
    for start in starts:
        for candidate in (start, *start.parents):
            if (candidate / "backend" / "research_graph.py").is_file():
                return candidate
    raise SystemExit(
        "Could not locate backend/research_graph.py. Run this script from the "
        "repository or pass --input from the repository."
    )


def discover_input(repo: Path, output: Path) -> Path:
    if output.is_file():
        return output

    candidates = (
        Path.cwd() / "contrary_gold.jsonl",
        Path.cwd() / "contrary_gold_canonical.jsonl",
        repo / "contrary_gold.jsonl",
        repo / "contrary_gold_canonical.jsonl",
        repo / "sense_pad.jsonl",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    matches = sorted(
        path
        for path in repo.rglob("*contrary*gold*.jsonl")
        if "enriched" not in path.name
    )
    if matches:
        return matches[0]
    raise SystemExit(
        "Could not find contrary gold JSONL. Pass its path with --input."
    )


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path}:{line_number}: invalid JSON: {exc}"
                ) from exc
            if not isinstance(value, dict):
                raise ValueError(
                    f"{path}:{line_number}: expected a JSON object"
                )
            rows.append(value)
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            for row in rows:
                handle.write(
                    json.dumps(
                        row,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                )
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        if temporary_name and os.path.exists(temporary_name):
            os.unlink(temporary_name)


def normalize_text(value: Any) -> str:
    return " ".join(
        str(value or "").lower().replace("’", "'").split()
    )


def tokens(value: Any) -> set[str]:
    return set(TOKEN_RE.findall(normalize_text(value)))


def passage_matches(gold: Any, hit: Any, overlap: float = 0.85) -> bool:
    gold_norm = normalize_text(gold)
    hit_norm = normalize_text(hit)
    if not gold_norm or not hit_norm:
        return False
    if gold_norm in hit_norm or hit_norm in gold_norm:
        return True

    gold_words = TOKEN_RE.findall(gold_norm)
    hit_words = TOKEN_RE.findall(hit_norm)
    if min(len(gold_words), len(hit_words)) >= 4:
        gold_sequence = " " + " ".join(gold_words) + " "
        hit_sequence = " " + " ".join(hit_words) + " "
        if (
            gold_sequence in hit_sequence
            or hit_sequence in gold_sequence
        ):
            return True

    gold_tokens = tokens(gold_norm)
    hit_tokens = tokens(hit_norm)
    if (
        len(gold_tokens) >= 4
        and len(gold_tokens & hit_tokens) / len(gold_tokens) >= overlap
    ):
        return True

    structural_noise = {
        "a",
        "an",
        "and",
        "as",
        "at",
        "be",
        "by",
        "for",
        "in",
        "is",
        "it",
        "not",
        "of",
        "on",
        "that",
        "the",
        "this",
        "thy",
        "to",
        "was",
        "with",
    }
    shared_content = (
        gold_tokens - structural_noise
    ) & (hit_tokens - structural_noise)
    return len(shared_content) >= 2 and len(hit_tokens) <= 12


def hit_texts(hit: Mapping[str, Any]) -> list[str]:
    values: list[str] = []
    for key in (
        "full_text",
        "text",
        "line_text",
        "passage",
        "passage_text",
    ):
        value = hit.get(key)
        if value is not None and str(value).strip():
            values.append(str(value).strip())

    display_unit = hit.get("display_unit")
    if isinstance(display_unit, Mapping):
        value = display_unit.get("text")
        if value is not None and str(value).strip():
            values.append(str(value).strip())
    return values


def item_text(item: Any) -> str:
    if isinstance(item, str):
        return item.strip()
    if not isinstance(item, Mapping):
        return ""
    for key in (
        "line_text",
        "text",
        "passage",
        "passage_text",
        "expected_text",
        "gold_text",
    ):
        value = item.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def item_id(item: Any) -> Any:
    if isinstance(item, Mapping):
        for key in ("id", "passage_id", "gold_id"):
            if item.get(key) is not None:
                return item[key]
    return None


def ask_text(row: Mapping[str, Any]) -> str:
    for key in ("ask", "query", "question", "sense_query"):
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def ask_key(row: Mapping[str, Any]) -> str:
    return normalize_text(ask_text(row))


def is_contrary_row(row: Mapping[str, Any]) -> bool:
    relation = normalize_text(row.get("relation") or row.get("axis") or "")
    if not relation:
        return True
    return relation in {"contrary", "opposite"}


def gold_entries(row: dict[str, Any]) -> list[dict[str, Any]]:
    direct_text = item_text(row)
    if direct_text:
        return [
            {
                "text": direct_text,
                "id": item_id(row),
                "target": row,
                "is_query_record": True,
            }
        ]

    for field in ("gold_items", "gold_passages", "gold", "passages"):
        raw = row.get(field)
        if not isinstance(raw, list):
            continue
        entries: list[dict[str, Any]] = []
        for index, value in enumerate(raw):
            text = item_text(value)
            if not text:
                continue
            entries.append(
                {
                    "text": text,
                    "id": item_id(value),
                    "target": value if isinstance(value, dict) else row,
                    "is_query_record": False,
                    "index": index,
                }
            )
        if entries:
            return entries
    raise ValueError(
        f"Could not find gold passage text for query {ask_text(row)!r}; "
        "expected line_text/text/passage or a gold list."
    )


def annotate_reachability(
    target: dict[str, Any],
    *,
    reachable: bool,
    best_rank: int | None,
    run_tag: str,
    cause: str,
    timestamp: str,
) -> None:
    if target.get("unlocked_by") is None:
        target.pop("unlocked_by", None)
    previous_reachable = target.get("reachable")
    previous_best_rank = target.get("best_rank")
    changed = (
        previous_reachable != reachable
        or previous_best_rank != best_rank
    )
    if changed:
        history = target.get("reachability_history")
        if history is None:
            history = []
            target["reachability_history"] = history
        if not isinstance(history, list):
            raise TypeError("reachability_history must be a list")
        history.append(
            {
                "run_tag": run_tag,
                "cause": cause,
                "timestamp": timestamp,
                "reachable": reachable,
                "best_rank": best_rank,
            }
        )

    target["reachable"] = reachable
    target["best_rank"] = best_rank
    if (
        previous_reachable is False
        and reachable
        and "unlocked_by" not in target
    ):
        target["unlocked_by"] = {
            "run_tag": run_tag,
            "cause": cause,
            "timestamp": timestamp,
        }


def hit_id(hit: Mapping[str, Any]) -> Any:
    for key in ("id", "passage_id"):
        if hit.get(key) is not None:
            return hit[key]
    table = hit.get("table")
    record_id = hit.get("record_id")
    if table is not None and record_id is not None:
        return f"{table}:{record_id}"
    return None


def qualified_hit_id(hit: Mapping[str, Any]) -> Any:
    table = hit.get("table")
    record_id = hit.get("record_id")
    if record_id is None:
        record_id = hit.get("id", hit.get("passage_id"))
    if table is not None and record_id is not None:
        return f"{table}:{record_id}"
    return hit_id(hit)


def rank_gold(text: str, hits: list[dict[str, Any]]) -> int | None:
    for rank, hit in enumerate(hits, 1):
        if any(passage_matches(text, candidate) for candidate in hit_texts(hit)):
            return rank
    return None


def hard_negative_ids(
    hits: list[dict[str, Any]],
    gold_texts: list[str],
    gold_ids: list[Any],
) -> list[Any]:
    excluded_ids = {str(value) for value in gold_ids if value is not None}
    negatives: list[Any] = []
    seen: set[str] = set()
    for hit in hits:
        if any(
            passage_matches(gold_text, candidate)
            for gold_text in gold_texts
            for candidate in hit_texts(hit)
        ):
            continue
        identifier = qualified_hit_id(hit)
        if identifier is None:
            continue
        identity = str(identifier)
        if identity in excluded_ids or identity in seen:
            continue
        seen.add(identity)
        negatives.append(identifier)
        if len(negatives) == HARD_NEGATIVE_LIMIT:
            break
    return negatives


def retrieve_top_100(research_graph: Any, query: str) -> list[dict[str, Any]]:
    research_graph.reset_search_caches()
    snapshot = research_graph.step_research(
        None,
        {
            "question": query,
            "sense_query": query,
            "relation": "opposite",
            "result_limit": TOP_K,
            "limit": TOP_K,
        },
    )
    if not isinstance(snapshot, Mapping):
        raise RuntimeError(
            f"Contrary retriever returned {type(snapshot).__name__} "
            f"for {query!r}"
        )
    citations = snapshot.get("citations")
    if not isinstance(citations, list):
        raise RuntimeError(
            f"Contrary retriever returned no citations list for {query!r}"
        )
    return [
        hit
        for hit in citations
        if isinstance(hit, dict)
    ][:TOP_K]


def utc_timestamp() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def assign_stratified_splits(
    rows: list[dict[str, Any]],
    *,
    seed: int = 42,
) -> dict[str, int]:
    by_stratum: dict[bool, list[str]] = defaultdict(list)
    asks: dict[str, bool] = {}
    for row in rows:
        normalized = ask_key(row)
        if not normalized:
            raise ValueError(
                "Every row must contain ask, query, question, or sense_query"
            )
        reachable = bool(row.get("query_reachable", row.get("reachable")))
        previous = asks.get(normalized)
        if previous is not None and previous != reachable:
            raise ValueError(
                f"Contradictory query reachability for normalized ask {normalized!r}"
            )
        asks[normalized] = reachable
    for normalized, reachable in asks.items():
        by_stratum[reachable].append(normalized)

    assignments: dict[str, str] = {}
    counts = {"train": 0, "val": 0, "test": 0}
    for normalized_asks in by_stratum.values():
        normalized_asks.sort()
        random.Random(seed).shuffle(normalized_asks)
        count = len(normalized_asks)
        train_count = int(count * 0.70)
        val_count = int(count * 0.15)
        test_count = count - train_count - val_count
        partitions = (
            ("train", normalized_asks[:train_count]),
            (
                "val",
                normalized_asks[train_count:train_count + val_count],
            ),
            ("test", normalized_asks[train_count + val_count:]),
        )
        for split, partition in partitions:
            for normalized in partition:
                assignments[normalized] = split
            counts[split] += len(partition)

    for row in rows:
        row["split"] = assignments[ask_key(row)]
    return counts


def strip_null_unlock_fields(value: Any) -> None:
    if isinstance(value, dict):
        for key in ("unlocked_by", "query_unlocked_by"):
            if value.get(key) is None:
                value.pop(key, None)
        for child in value.values():
            strip_null_unlock_fields(child)
    elif isinstance(value, list):
        for child in value:
            strip_null_unlock_fields(child)


def main() -> int:
    args = parse_args()
    run_tag = (args.run_tag or "").strip()
    cause = (args.cause or "").strip()
    if not args.split_only and not run_tag:
        raise SystemExit("--run-tag is required unless --split-only is used")
    if not args.split_only and not cause:
        raise SystemExit("--cause is required unless --split-only is used")

    repo = find_repository()
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "backend"))

    foil_cache = (
        args.foil_cache
        if args.foil_cache.is_absolute()
        else Path.cwd() / args.foil_cache
    )
    os.environ.setdefault(
        "SCRIBLER_OLLAMA_CACHE",
        str(foil_cache),
    )
    os.environ.setdefault("OLLAMA_SEED", "42")
    # Gold harvest hashes the bare-term invent prompt. Live desk invent may
    # append corpus anchor lines; this path must keep hitting foil_cache.
    os.environ["SCRIBLER_CONTRARY_ANCHOR_INVENT"] = "0"

    output = (
        args.output
        if args.output.is_absolute()
        else Path.cwd() / args.output
    )
    source = args.input
    if source is not None and not source.is_absolute():
        source = Path.cwd() / source
    if source is None:
        source = discover_input(repo, output)

    all_rows = load_jsonl(source)
    if args.split_only:
        contrary_rows = [row for row in all_rows if is_contrary_row(row)]
        counts = assign_stratified_splits(
            contrary_rows,
            seed=args.split_seed,
        )
        strip_null_unlock_fields(all_rows)
        write_jsonl(output, all_rows)
        print(json.dumps(counts, sort_keys=True), file=sys.stderr)
        return 0

    rows = [row for row in all_rows if is_contrary_row(row)]
    if not rows:
        raise SystemExit(f"No contrary gold records found in {source}")

    import research_graph

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = ask_key(row)
        if not key:
            raise ValueError(
                "Every contrary gold record must contain ask, query, "
                "question, or sense_query"
            )
        groups[key].append(row)

    total = len(groups)
    for query_number, group_rows in enumerate(groups.values(), 1):
        query = ask_text(group_rows[0])
        completed = all(
            any(
                isinstance(event, dict)
                and event.get("run_tag") == run_tag
                for event in row.get("reachability_history", [])
            )
            for row in group_rows
        )
        if completed and not args.reprocess_completed:
            query_ranks = [
                row.get("best_rank")
                for row in group_rows
                if isinstance(row.get("best_rank"), int)
            ]
            aggregate_reachable = any(
                row.get("reachable") is True for row in group_rows
            )
            aggregate_rank = min(query_ranks, default=None)
            matching_events = [
                event
                for row in group_rows
                for event in row.get("reachability_history", [])
                if isinstance(event, dict)
                and event.get("run_tag") == run_tag
            ]
            timestamp = (
                str(matching_events[-1].get("timestamp") or "")
                if matching_events
                else utc_timestamp()
            )
            for row in group_rows:
                history = row.get("query_reachability_history")
                if not isinstance(history, list):
                    history = []
                    row["query_reachability_history"] = history
                if not any(
                    isinstance(event, dict)
                    and event.get("run_tag") == run_tag
                    for event in history
                ):
                    history.append(
                        {
                            "run_tag": run_tag,
                            "cause": cause,
                            "timestamp": timestamp,
                            "reachable": aggregate_reachable,
                            "best_rank": aggregate_rank,
                        }
                    )
                row["query_reachable"] = aggregate_reachable
                row["query_best_rank"] = aggregate_rank
            write_jsonl(output, all_rows)
            print(
                f"[{query_number}/{total}] Skipping completed run: {query}",
                file=sys.stderr,
                flush=True,
            )
            continue
        print(
            f"[{query_number}/{total}] Retrieving: {query}",
            file=sys.stderr,
            flush=True,
        )
        hits = retrieve_top_100(research_graph, query)
        timestamp = utc_timestamp()

        entries: list[dict[str, Any]] = []
        for row in group_rows:
            for entry in gold_entries(row):
                entries.append({**entry, "row": row})

        ranks = [rank_gold(entry["text"], hits) for entry in entries]
        valid_ranks = [rank for rank in ranks if rank is not None]
        query_best_rank = min(valid_ranks, default=None)
        query_reachable = query_best_rank is not None
        gold_texts = [entry["text"] for entry in entries]
        gold_ids = [
            entry["id"]
            for entry in entries
            if entry["id"] is not None
        ]
        negatives = (
            hard_negative_ids(hits, gold_texts, gold_ids)
            if query_reachable
            else []
        )

        primitive_rows: dict[int, dict[int, dict[str, Any]]] = defaultdict(
            dict
        )
        for entry, rank in zip(entries, ranks):
            reachable = rank is not None
            target = entry["target"]
            if isinstance(target, dict) and target is not entry["row"]:
                annotate_reachability(
                    target,
                    reachable=reachable,
                    best_rank=rank,
                    run_tag=run_tag,
                    cause=cause,
                    timestamp=timestamp,
                )
            elif entry["is_query_record"]:
                annotate_reachability(
                    target,
                    reachable=reachable,
                    best_rank=rank,
                    run_tag=run_tag,
                    cause=cause,
                    timestamp=timestamp,
                )
            else:
                primitive_rows[id(entry["row"])][entry["index"]] = {
                    "id": entry["id"],
                    "text": entry["text"],
                    "reachable": reachable,
                    "best_rank": rank,
                }

        for row in group_rows:
            primitive_status = primitive_rows.get(id(row))
            if primitive_status:
                row["gold_reachability"] = [
                    primitive_status[index]
                    for index in sorted(primitive_status)
                ]

            row_reachability: dict[str, Any] = {
                "reachable": row.get("query_reachable"),
                "best_rank": row.get("query_best_rank"),
                "reachability_history": row.get(
                    "query_reachability_history"
                ),
            }
            if row.get("query_unlocked_by") is not None:
                row_reachability["unlocked_by"] = row["query_unlocked_by"]
            annotate_reachability(
                row_reachability,
                reachable=query_reachable,
                best_rank=query_best_rank,
                run_tag=run_tag,
                cause=cause,
                timestamp=timestamp,
            )
            row["query_reachable"] = row_reachability["reachable"]
            row["query_best_rank"] = row_reachability["best_rank"]
            row["query_reachability_history"] = row_reachability[
                "reachability_history"
            ]
            if "unlocked_by" in row_reachability:
                row["query_unlocked_by"] = row_reachability["unlocked_by"]
            else:
                row.pop("query_unlocked_by", None)

            if query_reachable:
                row["hard_negatives"] = negatives
            else:
                row.pop("hard_negatives", None)

        write_jsonl(output, all_rows)

    print(f"Wrote {output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
