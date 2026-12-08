#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence


REPO = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path[:] = [
    path
    for path in sys.path
    if Path(path or ".").resolve() != SCRIPT_DIR
]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "backend"))

import numpy as np
import torch
from sentence_transformers import InputExample, SentenceTransformer
from sentence_transformers.sentence_transformer.evaluation import SentenceEvaluator
from sentence_transformers.sentence_transformer.losses import (
    MultipleNegativesRankingLoss,
)
from sqlalchemy import text
from torch.utils.data import DataLoader

from backfill_embeddings import TABLES, extract_text
from database import engine


def physical_cpu_count() -> int:
    if platform.system() == "Darwin":
        try:
            return int(
                subprocess.check_output(
                    ["sysctl", "-n", "hw.physicalcpu"],
                    text=True,
                ).strip()
            )
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return max(1, (os.cpu_count() or 2) // 2)


def normalize(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().split())


def is_contrary(row: Mapping[str, Any]) -> bool:
    return normalize(row.get("relation") or "opposite") in {
        "opposite",
        "contrary",
    }


def is_mild_orthogonal(row: Mapping[str, Any]) -> bool:
    return row.get("mild_orthogonal") is True


def parse_negative_ref(value: Any) -> tuple[str | None, int] | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return (None, value)
    raw = str(value or "").strip()
    if raw.isdigit():
        return (None, int(raw))
    table_name, separator, record_id = raw.partition(":")
    if separator and table_name and record_id.isdigit():
        return (table_name, int(record_id))
    return None


def resolve_hard_negatives(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[int, str], dict[str, str], dict[str, int]]:
    refs = [
        parsed
        for row in rows
        for raw in (row.get("hard_negatives") or [])
        if (parsed := parse_negative_ref(raw)) is not None
    ]
    qualified = [(table, record_id) for table, record_id in refs if table]
    plain_ids = sorted({record_id for table, record_id in refs if table is None})
    known_tables = {table_name for table_name, _, _ in TABLES}
    invalid_qualified = {
        table for table, _ in qualified if table not in known_tables
    }
    if invalid_qualified:
        raise ValueError(
            "Unknown hard-negative table(s): "
            + ", ".join(sorted(invalid_qualified))
        )

    by_qualified: dict[str, str] = {}
    locations: dict[int, list[tuple[str, str]]] = defaultdict(list)
    with engine.connect() as connection:
        for table_name, text_column, is_jsonb in TABLES:
            table_ids = sorted(
                {
                    record_id
                    for table, record_id in qualified
                    if table == table_name
                }
            )
            if plain_ids:
                result = connection.execute(
                    text(
                        f"SELECT id, {text_column} "
                        f"FROM {table_name} WHERE id = ANY(:ids)"
                    ),
                    {"ids": plain_ids},
                )
                for record_id, raw_value in result:
                    passage = extract_text(raw_value, is_jsonb).strip()
                    if passage:
                        locations[int(record_id)].append((table_name, passage))
            if table_ids:
                result = connection.execute(
                    text(
                        f"SELECT id, {text_column} "
                        f"FROM {table_name} WHERE id = ANY(:ids)"
                    ),
                    {"ids": table_ids},
                )
                for record_id, raw_value in result:
                    passage = extract_text(raw_value, is_jsonb).strip()
                    if passage:
                        by_qualified[f"{table_name}:{int(record_id)}"] = passage

    unambiguous: dict[int, str] = {
        record_id: matches[0][1]
        for record_id, matches in locations.items()
        if len(matches) == 1
    }
    stats = {
        "qualified_requested": len(set(qualified)),
        "qualified_resolved": len(by_qualified),
        "plain_requested": len(plain_ids),
        "plain_unambiguous": len(unambiguous),
        "plain_collisions_skipped": sum(
            len(matches) > 1 for matches in locations.values()
        ),
        "plain_missing": sum(record_id not in locations for record_id in plain_ids),
    }
    return unambiguous, by_qualified, stats


def negative_texts_for_row(
    row: Mapping[str, Any],
    *,
    plain: Mapping[int, str],
    qualified: Mapping[str, str],
) -> list[str]:
    values: list[str] = []
    for raw in row.get("hard_negatives") or []:
        parsed = parse_negative_ref(raw)
        if parsed is None:
            continue
        table_name, record_id = parsed
        if table_name is None:
            passage = plain.get(record_id)
        else:
            passage = qualified.get(f"{table_name}:{record_id}")
        if passage and passage not in values:
            values.append(passage)
    return values


def grouped_rows(
    rows: Sequence[dict[str, Any]],
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for row in rows:
        if not is_contrary(row):
            continue
        ask = normalize(row.get("ask"))
        split = str(row.get("split") or "").strip().lower()
        if not ask or split not in {"train", "val", "test"}:
            raise ValueError(f"Invalid ask/split in row {row.get('id')}")
        grouped.setdefault(split, defaultdict(list))[ask].append(row)
    return grouped


def build_training_examples(
    train_groups: Mapping[str, Sequence[dict[str, Any]]],
    *,
    plain: Mapping[int, str],
    qualified: Mapping[str, str],
) -> list[InputExample]:
    examples: list[InputExample] = []
    for ask, rows in train_groups.items():
        mild_negatives = [
            str(row.get("line_text") or "").strip()
            for row in rows
            if is_mild_orthogonal(row)
            and str(row.get("line_text") or "").strip()
        ]
        hard_negatives: list[str] = []
        for row in rows:
            for passage in negative_texts_for_row(
                row,
                plain=plain,
                qualified=qualified,
            ):
                if passage not in hard_negatives:
                    hard_negatives.append(passage)
        negatives = list(dict.fromkeys(mild_negatives + hard_negatives))
        if not negatives:
            continue
        for row in rows:
            passage = str(row.get("line_text") or "").strip()
            if (
                not passage
                or row.get("reachable") is not True
                or is_mild_orthogonal(row)
            ):
                continue
            for negative in negatives:
                if negative != passage:
                    examples.append(InputExample(texts=[ask, passage, negative]))
    return examples


def build_eval_set(
    groups: Mapping[str, Sequence[dict[str, Any]]],
    *,
    plain: Mapping[int, str],
    qualified: Mapping[str, str],
) -> dict[str, Any]:
    queries: dict[str, str] = {}
    relevant: dict[str, set[int]] = {}
    corpus: list[str] = []
    document_ids: dict[str, int] = {}

    def add_document(passage: str) -> int:
        cleaned = passage.strip()
        key = normalize(cleaned)
        if key in document_ids:
            return document_ids[key]
        document_id = len(corpus)
        corpus.append(cleaned)
        document_ids[key] = document_id
        return document_id

    for index, (ask, rows) in enumerate(groups.items()):
        query_id = str(index)
        queries[query_id] = ask
        positives = {
            add_document(str(row.get("line_text") or "").strip())
            for row in rows
            if str(row.get("line_text") or "").strip()
            and not is_mild_orthogonal(row)
        }
        relevant[query_id] = positives
        for row in rows:
            if is_mild_orthogonal(row):
                passage = str(row.get("line_text") or "").strip()
                if passage:
                    add_document(passage)
            for passage in negative_texts_for_row(
                row,
                plain=plain,
                qualified=qualified,
            ):
                add_document(passage)
    return {"queries": queries, "corpus": corpus, "relevant": relevant}


def evaluate(
    model: SentenceTransformer,
    eval_set: Mapping[str, Any],
) -> dict[str, float]:
    queries = eval_set["queries"]
    corpus = eval_set["corpus"]
    relevant = eval_set["relevant"]
    query_embeddings = model.encode(
        list(queries.values()),
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    corpus_embeddings = model.encode(
        corpus,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    hit1: list[float] = []
    hit3: list[float] = []
    hit5: list[float] = []
    reciprocal_ranks: list[float] = []
    ndcg5: list[float] = []
    for offset, query_id in enumerate(queries):
        scores = corpus_embeddings @ query_embeddings[offset]
        ranked = np.argsort(-scores)
        gold = relevant[query_id]
        if not gold:
            continue
        first_rank = next(
            (
                rank
                for rank, document_id in enumerate(ranked, start=1)
                if int(document_id) in gold
            ),
            None,
        )
        hit1.append(float(first_rank == 1))
        hit3.append(float(first_rank is not None and first_rank <= 3))
        hit5.append(float(first_rank is not None and first_rank <= 5))
        reciprocal_ranks.append(
            1.0 / first_rank if first_rank is not None else 0.0
        )
        dcg = sum(
            1.0 / math.log2(rank + 1)
            for rank, document_id in enumerate(ranked[:5], start=1)
            if int(document_id) in gold
        )
        idcg = sum(
            1.0 / math.log2(rank + 1)
            for rank in range(1, min(5, len(gold)) + 1)
        )
        ndcg5.append(dcg / idcg if idcg else 0.0)
    if not reciprocal_ranks:
        raise ValueError("Evaluation set contains no relevant documents")
    return {
        "n_queries": len(reciprocal_ranks),
        "Hit@1": round(float(np.mean(hit1)), 6),
        "Hit@3": round(float(np.mean(hit3)), 6),
        "Hit@5": round(float(np.mean(hit5)), 6),
        "MRR": round(float(np.mean(reciprocal_ranks)), 6),
        "nDCG@5": round(float(np.mean(ndcg5)), 6),
    }


class ValidationEvaluator(SentenceEvaluator):
    def __init__(self, eval_set: Mapping[str, Any]) -> None:
        super().__init__()
        self.eval_set = eval_set
        self.history: list[dict[str, Any]] = []
        self.primary_metric = "val_mrr"
        self.greater_is_better = True

    def __call__(
        self,
        model: SentenceTransformer,
        output_path: str | None = None,
        epoch: int = -1,
        steps: int = -1,
    ) -> dict[str, float]:
        _ = output_path
        metrics = evaluate(model, self.eval_set)
        record = {"epoch": int(epoch), "steps": steps, **metrics}
        self.history.append(record)
        print(json.dumps(record, sort_keys=True), flush=True)
        return {"val_mrr": float(metrics["MRR"])}


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gold",
        type=Path,
        default=REPO / "contrary_gold_enriched.jsonl",
    )
    parser.add_argument("--model", default="thenlper/gte-small")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO / "training/out/contrary_embedder",
    )
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    threads = physical_cpu_count()
    torch.set_num_threads(threads)
    if hasattr(torch, "set_flush_denormal"):
        torch.set_flush_denormal(True)

    rows = load_rows(args.gold)
    grouped = grouped_rows(rows)
    if set(grouped) != {"train", "val", "test"}:
        raise ValueError("Gold data must contain train, val, and test splits")
    plain_negatives, qualified_negatives, resolution_stats = (
        resolve_hard_negatives(rows)
    )
    train_examples = build_training_examples(
        grouped["train"],
        plain=plain_negatives,
        qualified=qualified_negatives,
    )
    if not train_examples:
        raise SystemExit("No train examples with explicit hard negatives")
    val_set = build_eval_set(
        grouped["val"],
        plain=plain_negatives,
        qualified=qualified_negatives,
    )
    test_set = build_eval_set(
        grouped["test"],
        plain=plain_negatives,
        qualified=qualified_negatives,
    )

    model = SentenceTransformer(args.model, device="cpu").float()
    model.max_seq_length = args.max_length
    evaluator = ValidationEvaluator(val_set)
    data_loader = DataLoader(
        train_examples,
        shuffle=True,
        batch_size=args.batch_size,
    )
    total_steps = len(data_loader) * args.epochs
    warmup_steps = max(1, int(total_steps * 0.10))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.fit(
        train_objectives=[(
            data_loader,
            MultipleNegativesRankingLoss(model=model),
        )],
        evaluator=evaluator,
        epochs=args.epochs,
        scheduler="WarmupLinear",
        warmup_steps=warmup_steps,
        optimizer_params={"lr": args.lr},
        weight_decay=0.01,
        output_path=str(args.out_dir),
        save_best_model=True,
        use_amp=False,
        show_progress_bar=True,
    )

    best_model = SentenceTransformer(str(args.out_dir), device="cpu").float()
    best_model.max_seq_length = args.max_length
    test_metrics = evaluate(best_model, test_set)
    summary = {
        "model": args.model,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": 0.01,
        "warmup_steps": warmup_steps,
        "cpu_threads": threads,
        "train_examples": len(train_examples),
        "train_asks": len(grouped["train"]),
        "val_asks": len(grouped["val"]),
        "test_asks": len(grouped["test"]),
        "hard_negative_resolution": resolution_stats,
        "val_mrr_by_epoch": evaluator.history,
        "test": test_metrics,
    }
    (args.out_dir / "eval_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(test_metrics, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
