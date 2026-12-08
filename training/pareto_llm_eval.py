#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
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

import httpx

from training.eval_pipeline import (  # noqa: E402
    build_groups,
    score_group,
    summarize,
)
from training.eval_sense_pad import (  # noqa: E402
    load_sense_pad,
    motif_fit_grades_ready,
)


DEFAULT_POOL = (
    REPO
    / "training"
    / "out"
    / "pipeline_eval"
    / "contrary_ablation_r2_fullpool"
    / "per_query.jsonl"
)
DEFAULT_PAD = REPO / "contrary_gold_enriched.jsonl"
DEFAULT_OUT_DIR = REPO / "training" / "out" / "eval"

# USD per one million tokens. Override with CLI flags when provider pricing differs.
PRICING: dict[str, tuple[float, float]] = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "o3-mini": (1.10, 4.40),
    "claude-sonnet-4-5": (3.00, 15.00),
    "claude-opus-4-5": (15.00, 75.00),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark LLM rerankers on the frozen Contrary test pool."
    )
    parser.add_argument(
        "--provider",
        choices=("openai", "anthropic", "ollama"),
        required=True,
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    parser.add_argument("--pad", type=Path, default=DEFAULT_PAD)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--params-m", type=float)
    parser.add_argument("--openai-base-url", default="https://api.openai.com/v1")
    parser.add_argument(
        "--anthropic-base-url",
        default="https://api.anthropic.com",
    )
    parser.add_argument("--ollama-base-url", default="http://localhost:11434")
    parser.add_argument("--input-cost-per-1m", type=float)
    parser.add_argument("--output-cost-per-1m", type=float)
    return parser.parse_args()


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9._-]+", "-", value.lower()).strip("-")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected object")
            rows.append(value)
    return rows


def rerank_prompt(ask: str, candidates: Sequence[Mapping[str, Any]]) -> str:
    passage_block = "\n\n".join(
        f"[{index}]\n{candidate.get('text') or ''}"
        for index, candidate in enumerate(candidates)
    )
    return (
        "Rank every candidate passage by how strongly it expresses a structural, "
        "semantic, or satiric CONTRARY of the Ask. Put the strongest contrary first.\n"
        "Do not answer with prose. Return strictly valid JSON in this exact shape: "
        '{"ranked_indices":[0,1]}\n'
        f"Ask: {ask}\n"
        f"Candidate count: {len(candidates)}\n\n"
        f"{passage_block}"
    )


def extract_json_object(text: str) -> dict[str, Any]:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("provider did not return a JSON object")
        value = json.loads(text[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("provider JSON response is not an object")
    return value


def repaired_permutation(
    ranked_values: Any,
    candidate_count: int,
    shuffled_order: Sequence[int],
) -> list[int]:
    if not isinstance(ranked_values, list):
        ranked_values = []
    valid: list[int] = []
    seen: set[int] = set()
    for value in ranked_values:
        if isinstance(value, bool) or not isinstance(value, int):
            continue
        if 0 <= value < candidate_count and value not in seen:
            valid.append(value)
            seen.add(value)
    valid.extend(index for index in shuffled_order if index not in seen)
    if sorted(valid) != list(range(candidate_count)):
        raise AssertionError("permutation repair failed")
    return valid


def call_openai(
    client: httpx.Client,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
) -> tuple[str, int, int]:
    body: dict[str, Any] = {
        "model": model,
        "max_tokens": 1024,
        "max_tokens": 1024,
        "messages": [
            {
                "role": "system",
                "content": "You rank passages and return valid JSON only.",
            },
            {"role": "user", "content": prompt},
        ],
    }
    if not re.match(r"^o\\d", model, flags=re.IGNORECASE):
        body["temperature"] = 0.0
    import time; time.sleep(1.5)
    response = client.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=body,
    )
    response.raise_for_status()
    payload = response.json()
    content = str(payload["choices"][0]["message"]["content"] or "")
    usage = payload.get("usage") or {}
    return (
        content,
        int(usage.get("prompt_tokens") or 0),
        int(usage.get("completion_tokens") or 0),
    )


def call_anthropic(
    client: httpx.Client,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
) -> tuple[str, int, int]:
    import time; time.sleep(1.5)
    response = client.post(
        f"{base_url.rstrip('/')}/v1/messages",
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
        "max_tokens": 1024,
        "max_tokens": 1024,
            "max_tokens": 1024,
            "temperature": 0.0,
            "system": "You rank passages and return valid JSON only.",
            "messages": [{"role": "user", "content": prompt}],
        },
    )
    response.raise_for_status()
    payload = response.json()
    blocks = payload.get("content") or []
    content = "".join(
        str(block.get("text") or "")
        for block in blocks
        if isinstance(block, dict) and block.get("type") == "text"
    )
    usage = payload.get("usage") or {}
    return (
        content,
        int(usage.get("input_tokens") or 0),
        int(usage.get("output_tokens") or 0),
    )


def call_ollama(
    client: httpx.Client,
    base_url: str,
    model: str,
    prompt: str,
) -> tuple[str, int, int]:
    import time; time.sleep(1.5)
    response = client.post(
        f"{base_url.rstrip('/')}/api/chat",
        json={
            "model": model,
        "max_tokens": 1024,
        "max_tokens": 1024,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0.0,
                "seed": 42,
            },
            "messages": [
                {
                    "role": "system",
                    "content": "You rank passages and return valid JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
        },
    )
    response.raise_for_status()
    payload = response.json()
    return (
        str((payload.get("message") or {}).get("content") or ""),
        int(payload.get("prompt_eval_count") or 0),
        int(payload.get("eval_count") or 0),
    )


def estimate_cost(
    prompt_tokens: int,
    completion_tokens: int,
    input_cost_per_1m: float,
    output_cost_per_1m: float,
) -> float:
    return round(
        prompt_tokens * input_cost_per_1m / 1_000_000
        + completion_tokens * output_cost_per_1m / 1_000_000,
        8,
    )


def main() -> int:
    args = parse_args()
    pool_rows = load_jsonl(args.pool)
    if len(pool_rows) != 26:
        raise ValueError(f"expected 26 query rows, found {len(pool_rows)}")
    if sum(int(row.get("n_returned") or 0) for row in pool_rows) != 98:
        raise ValueError("frozen pool must contain exactly 98 candidates")
    if any(
        len(row.get("top_hits") or []) != int(row.get("n_returned") or 0)
        for row in pool_rows
    ):
        raise ValueError("every saved top_hits list must contain the full candidate set")

    pad_rows = load_sense_pad(args.pad)
    groups = {
        (group["ask_norm"], group["relation"]): group
        for group in build_groups(pad_rows)
    }
    ndcg_ready = motif_fit_grades_ready(pad_rows)
    rng = random.Random(42)
    results: list[dict[str, Any]] = []
    telemetry: list[dict[str, Any]] = []
    provider_key = os.environ.get(
        "OPENAI_API_KEY"
        if args.provider == "openai"
        else "ANTHROPIC_API_KEY"
    ) if args.provider != "ollama" else ""
    if args.provider != "ollama" and not provider_key:
        name = "OPENAI_API_KEY" if args.provider == "openai" else "ANTHROPIC_API_KEY"
        raise SystemExit(f"{name} is required for provider {args.provider}")

    default_pricing = PRICING.get(args.model, (0.0, 0.0))
    input_rate = (
        args.input_cost_per_1m
        if args.input_cost_per_1m is not None
        else default_pricing[0]
    )
    output_rate = (
        args.output_cost_per_1m
        if args.output_cost_per_1m is not None
        else default_pricing[1]
    )

    with httpx.Client(timeout=args.timeout) as client:
        for row_number, pool_row in enumerate(pool_rows, start=1):
            shuffled_order = list(range(int(pool_row["n_returned"])))
            rng.shuffle(shuffled_order)
            shuffled = [
                {
                    "source": (pool_row.get("top_hits") or [])[index].get("source"),
                    "text": str((pool_row.get("top_hits") or [])[index].get("text") or ""),
                }
                for index in shuffled_order
            ]
            prompt = rerank_prompt(str(pool_row["ask"]), shuffled)
            started = time.perf_counter()
            error: str | None = None
            ranked_indices: list[int]
            prompt_tokens = completion_tokens = 0
            try:
                if args.provider == "openai":
                    raw, prompt_tokens, completion_tokens = call_openai(
                        client,
                        args.openai_base_url,
                        provider_key,
                        args.model,
                        prompt,
                    )
                elif args.provider == "anthropic":
                    raw, prompt_tokens, completion_tokens = call_anthropic(
                        client,
                        args.anthropic_base_url,
                        provider_key,
                        args.model,
                        prompt,
                    )
                else:
                    raw, prompt_tokens, completion_tokens = call_ollama(
                        client,
                        args.ollama_base_url,
                        args.model,
                        prompt,
                    )
                payload = extract_json_object(raw)
                ranked_indices = repaired_permutation(
                    payload.get("ranked_indices"),
                    len(shuffled),
                    list(range(len(shuffled))),
                )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                ranked_indices = list(range(len(shuffled)))
            latency_ms = round((time.perf_counter() - started) * 1000, 3)
            ranked_hits = [shuffled[index] for index in ranked_indices]
            group = groups[(str(pool_row["ask_norm"]), str(pool_row["relation"]))]
            result = score_group(
                group,
                ranked_hits,
                overlap=0.85,
                ndcg_ready=ndcg_ready,
            )
            result["latency_ms"] = latency_ms
            result["prompt_tokens"] = prompt_tokens
            result["completion_tokens"] = completion_tokens
            result["estimated_cost_usd"] = estimate_cost(
                prompt_tokens,
                completion_tokens,
                input_rate,
                output_rate,
            )
            if error:
                result["error"] = error
            results.append(result)
            telemetry.append(
                {
                    "ask": result["ask"],
                    "latency_ms": latency_ms,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "estimated_cost_usd": result["estimated_cost_usd"],
                    "fallback": error is not None,
                }
            )
            print(
                f"{row_number}/{len(pool_rows)} "
                f"{result['ask']} n={result['n_returned']} "
                f"MRR={result['metrics']['MRR']:.4f} "
                f"latency_ms={latency_ms:.0f}",
                file=sys.stderr,
                flush=True,
            )

    total_prompt = sum(item["prompt_tokens"] for item in telemetry)
    total_completion = sum(item["completion_tokens"] for item in telemetry)
    meta = {
        "mode": "llm_postgraph_rerank",
        "run": f"pareto_{slugify(args.model)}",
        "pad": args.pad.name,
        "pad_path": str(args.pad),
        "overlap": 0.85,
        "limit": 98,
        "embedder": "frozen r2_fullpool candidates",
        "ndcg_ready": ndcg_ready,
        "relations": ["opposite"],
        "split": "test",
        "contrary_candidate_set": "contrary_ablation_r2_fullpool: shuffled saved candidates",
        "queries_run": len(results),
        "ablation_note": (
            "Offline LLM post-graph permutation only; candidate set unchanged."
        ),
    }
    summary = summarize(results, meta)
    summary["pareto_meta"] = {
        "model": args.model,
        "provider": args.provider,
        "params_m": args.params_m,
        "mean_latency_ms": round(
            sum(item["latency_ms"] for item in telemetry) / len(telemetry),
            3,
        ),
        "total_tokens": total_prompt + total_completion,
        "prompt_tokens": total_prompt,
        "completion_tokens": total_completion,
        "estimated_cost_usd": round(
            sum(float(item["estimated_cost_usd"]) for item in telemetry),
            8,
        ),
        "cost_rates_per_1m": {
            "input": input_rate,
            "output": output_rate,
        },
        "per_query": telemetry,
    }
    output = (
        args.out
        if args.out is not None
        else DEFAULT_OUT_DIR / f"pareto_{slugify(args.model)}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(output), "errors": summary["errors"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
