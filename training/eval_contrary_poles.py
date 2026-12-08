"""Sample live Contrary Motif poles — neighbor-rate report (needs Ollama).

Non-deterministic LLM strings are expected. The contract is: discovered poles
must not be Sense SLM (gte-small) same-category neighbors of the Ask. Exit 1 if neighbor rate
is high or Ollama is down.

  python -m training.eval_contrary_poles
  python -m training.eval_contrary_poles --asks butterfly,bubble,scary
"""

from __future__ import annotations

import argparse
import json
import sys

from research_graph import (
    _CONTRARY_NEIGHBOR_MIN_SIM,
    _contrary_pole_cache,
    _contrary_pole_queries,
    _hf_nearby_words,
    new_state,
    _ollama_ok,
    OLLAMA_MODEL,
)


DEFAULT_ASKS = ("butterfly", "bubble", "scary", "wit", "pride")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--asks",
        default=",".join(DEFAULT_ASKS),
        help="Comma-separated Asks to sample",
    )
    p.add_argument("--json", action="store_true")
    p.add_argument(
        "--hitl-replay",
        action="store_true",
        help="ORACLE ablation: seed each Ask with past agreed Keeps/Drops (held-out Asks excluded)",
    )
    args = p.parse_args(argv)
    if args.hitl_replay:
        import os

        os.environ["SCRIBLER_HITL_REPLAY"] = "1"

    if not _ollama_ok():
        msg = {
            "ok": False,
            "error": f"Ollama not ready (need serve + pull {OLLAMA_MODEL})",
        }
        print(json.dumps(msg, indent=2) if args.json else msg["error"], file=sys.stderr)
        return 2

    _contrary_pole_cache.clear()
    rows = []
    neighbor_hits = 0
    pole_n = 0
    for ask in [a.strip() for a in args.asks.split(",") if a.strip()]:
        neighbors = {
            w.lower()
            for w in _hf_nearby_words(ask, k=16, min_sim=_CONTRARY_NEIGHBOR_MIN_SIM)
        }
        poles = _contrary_pole_queries(
            ask,
            state=new_state({"question": ask, "relation": "opposite"})
            if args.hitl_replay
            else None,
        )
        leaked = [p for p in poles if p.lower() in neighbors]
        neighbor_hits += len(leaked)
        pole_n += len(poles)
        rows.append(
            {
                "ask": ask,
                "poles": poles,
                "neighbors_blocked_sample": sorted(neighbors)[:8],
                "leaked_neighbors": leaked,
            }
        )
        if not args.json:
            print(f"{ask!r}: poles={poles or '—'}")
            if leaked:
                print(f"  LEAKED neighbors: {leaked}")

    rate = (neighbor_hits / pole_n) if pole_n else 1.0
    report = {
        "ok": pole_n > 0 and rate == 0.0,
        "model": OLLAMA_MODEL,
        "n_asks": len(rows),
        "n_poles": pole_n,
        "neighbor_leak_rate": round(rate, 3),
        "rows": rows,
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"\npoles={pole_n}  neighbor_leak_rate={rate:.2%}  "
            f"{'PASS' if report['ok'] else 'FAIL'}"
        )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
