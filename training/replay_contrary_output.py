"""Offline replay of the live Contrary output reranker on a saved eval pool."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("SCRIBLER_CONTRARY_RERANK", "1")
os.environ.setdefault("CONTRARY_CE", "0")
os.environ.setdefault("CONTRARY_OUTPUT_CE", "1")
os.environ.setdefault("CONTRARY_CE_REPAIR", "1")

import research_graph

from training.eval_pipeline import build_groups, score_group, summarize
from training.eval_sense_pad import load_sense_pad


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("per_query", type=Path)
    parser.add_argument(
        "--gold",
        type=Path,
        default=Path("contrary_gold_enriched.jsonl"),
    )
    parser.add_argument("--expected-summary", type=Path)
    args = parser.parse_args(argv)

    rows = _read_jsonl(args.per_query)
    groups = {
        (g["ask"].lower(), g["relation"]): g
        for g in build_groups(load_sense_pad(args.gold))
    }
    reranked: list[dict[str, Any]] = []
    for row in rows:
        ask = str(row["ask"])
        relation = str(row["relation"])
        hits = [dict(hit) for hit in row.get("top_hits") or []]
        ranked = research_graph._rerank_contrary_output(ask, hits)
        reranked.append(
            score_group(
                groups[(ask.lower(), relation)],
                ranked,
                overlap=0.85,
                ndcg_ready=True,
            )
        )

    summary = summarize(
        reranked,
        {
            "mode": "offline_output_rerank",
            "source": str(args.per_query),
            "embedder": "training/out/contrary_embedder",
            "cross_encoder": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        },
    )
    output = {
        "overall": summary["opposite"]["metrics"],
        "mean_returned": summary["opposite"]["mean_returned"],
        "queries_returning_nothing": summary["opposite"]["queries_returning_nothing"],
        "marked_found_anywhere": summary["opposite"]["marked_found_anywhere"],
        "satiric": summary["annotation_slices"]["satiric"]["metrics"],
        "anachronism": summary["annotation_slices"]["anachronism"]["metrics"],
    }
    if args.expected_summary:
        expected = json.loads(args.expected_summary.read_text(encoding="utf-8"))
        output["matches_expected"] = {
            "overall": output["overall"] == expected["opposite"]["metrics"],
            "satiric": output["satiric"]
            == expected["annotation_slices"]["satiric"]["metrics"],
            "anachronism": output["anachronism"]
            == expected["annotation_slices"]["anachronism"]["metrics"],
        }
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
