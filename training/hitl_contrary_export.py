"""Export Contrary Keep / Drop decisions as a training set. Opt-in; nothing reads it by default.

    python -m training.hitl_contrary_export                # -> training/out/hitl_contrary/
    python -m training.hitl_contrary_export --dev-pct 25 --out /tmp/hitl

Hygiene, enforced here rather than left to memory:
  * Split by ASK, never by row: every foil of an Ask lands on the same side.
    The side comes from a hash of the Ask, so it never moves as events grow.
  * Asks listed in training/hitl_heldout_asks.txt are excluded from both sides.
  * One label per (Ask, foil): the last decision per window; windows that
    disagree are ``disputed`` and are written to neither file.
  * The manifest records the events file's SHA-256, so a model can name the
    exact data it was trained on. Commit a frozen copy of the events file if
    you need that to be reproducible; this script never commits anything.

A label here is a judgement about the FOIL for an Ask, not about any line.
Selection bias applies: the reader only judged what the pipeline proposed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from training import hitl_contrary as hitl

DEFAULT_OUT = hitl.ROOT / "training" / "out" / "hitl_contrary"


def side_of(ask_key: str, dev_pct: int) -> str:
    """Stable train/dev side for an Ask."""
    h = int(hashlib.sha1(ask_key.encode("utf-8")).hexdigest()[:8], 16) % 100
    return "dev" if h < dev_pct else "train"


def build(events_path: Path | None = None, dev_pct: int = 20) -> dict:
    path = events_path or hitl.EVENTS_PATH
    held = hitl.load_heldout()
    rows = hitl.merged_events(path)
    labels = hitl.final_labels(rows, exclude_asks=held)
    heldout_seen = {
        r.get("ask_key") for r in rows if r.get("action") in {"lock_in", "kick_out"}
    } & held
    out = {"train": [], "dev": []}
    disputed = 0
    for ak, per in sorted(labels.items()):
        side = side_of(ak, dev_pct)
        for ck, slot in sorted(per.items()):
            if slot["label"] == "disputed":
                disputed += 1
                continue
            r = slot["row"]
            out[side].append(
                {
                    "ask": r.get("ask"),
                    "ask_key": ak,
                    "concept": slot["concept"],
                    "label": 1 if slot["label"] == "keep" else 0,
                    "source": r.get("source"),
                    "via": r.get("via"),
                    "period_from": r.get("period_from"),
                    "contrast_axis": r.get("contrast_axis"),
                    "rationale": r.get("rationale"),
                    "cues": r.get("cues") or [],
                    "reason": r.get("reason"),
                    "reason_tags": r.get("reason_tags") or [],
                    "pipeline": r.get("pipeline"),
                }
            )
    sha = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
    manifest = {
        "schema_version": hitl.SCHEMA_VERSION,
        "created": datetime.now(timezone.utc).isoformat(),
        "events_sha256": sha,
        "dev_pct": dev_pct,
        "n_train": len(out["train"]),
        "n_dev": len(out["dev"]),
        "n_train_asks": len({r["ask_key"] for r in out["train"]}),
        "n_dev_asks": len({r["ask_key"] for r in out["dev"]}),
        "n_disputed_excluded": disputed,
        "heldout_asks_excluded": sorted(heldout_seen),
        "label_counts": {
            side: {
                "keep": sum(r["label"] for r in out[side]),
                "drop": sum(1 - r["label"] for r in out[side]),
            }
            for side in out
        },
    }
    return {"rows": out, "manifest": manifest}


def write(result: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for side, rows in result["rows"].items():
        with (out_dir / f"{side}.jsonl").open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / "manifest.json").write_text(
        json.dumps(result["manifest"], indent=2) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--events", type=Path, default=None)
    ap.add_argument("--dev-pct", type=int, default=20)
    args = ap.parse_args(argv)
    result = build(args.events, args.dev_pct)
    write(result, args.out)
    m = result["manifest"]
    print(
        f"train {m['n_train']} ({m['n_train_asks']} Asks) · dev {m['n_dev']} "
        f"({m['n_dev_asks']} Asks) · disputed skipped {m['n_disputed_excluded']} "
        f"· held-out excluded {len(m['heldout_asks_excluded'])} · -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
