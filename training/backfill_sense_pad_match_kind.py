"""
High-confidence ``match_kind`` backfill for Sense pad JSONL.

Only writes when unset:
  exact      — Ask token / inflection on the line (lexical_match_score ≥ 1.0)
  near_word  — curated Motif synonym on the line (not the Ask surface)
  period     — reserved: not auto-filled here (needs verified period cue)

Never writes figurative (judgment). Never invents mismatch. Never changes
rank, relation, or line_text. Additive only.

  python -m training.backfill_sense_pad_match_kind
  python -m training.backfill_sense_pad_match_kind --dry-run
  python -m training.backfill_sense_pad_match_kind --pad sense_pad.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

REPO = Path(__file__).resolve().parents[1]
DEFAULT_PADS = (
    REPO / "sense_pad.jsonl",
    REPO / "scribler-bot" / "public" / "sense_pad.jsonl",
)


def _curated_synonyms(ask: str) -> list[str]:
    try:
        from research_graph import _MOTIF_SYNONYMS
    except Exception:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for span in ask.lower().split():
        span = "".join(c for c in span if c.isalpha() or c == "-")
        if not span:
            continue
        for syn in _MOTIF_SYNONYMS.get(span, ()):
            key = syn.lower()
            if key in seen or key == span:
                continue
            seen.add(key)
            out.append(syn)
    return out


def suggest_match_kind(ask: str, text: str) -> Optional[str]:
    """Return exact | near_word | None. Never figurative/period."""
    from scriblerus_search import lexical_match_score

    q = (ask or "").strip()
    t = (text or "").strip()
    if not q or not t:
        return None
    if lexical_match_score(q, t) >= 1.0:
        return "exact"
    for syn in _curated_synonyms(q):
        if lexical_match_score(syn, t) >= 1.0:
            return "near_word"
    return None


def backfill_row(obj: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    if obj.get("record_type") != "sense_gold":
        return obj, False
    if obj.get("match_kind"):
        return obj, False
    kind = suggest_match_kind(str(obj.get("ask") or ""), str(obj.get("line_text") or ""))
    if not kind:
        return obj, False
    out = dict(obj)
    out["match_kind"] = kind
    out["figurative"] = False
    return out, True


def backfill_file(path: Path, *, dry_run: bool) -> dict[str, int]:
    if not path.is_file():
        return {"missing": 1}
    lines = path.read_text(encoding="utf-8").splitlines()
    out_lines: list[str] = []
    stats = {"rows": 0, "wrote_exact": 0, "wrote_near_word": 0, "skipped": 0}
    for line in lines:
        if not line.strip():
            out_lines.append(line)
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            out_lines.append(line)
            continue
        stats["rows"] += 1
        new_obj, changed = backfill_row(obj)
        if changed:
            kind = new_obj.get("match_kind")
            if kind == "exact":
                stats["wrote_exact"] += 1
            elif kind == "near_word":
                stats["wrote_near_word"] += 1
            out_lines.append(json.dumps(new_obj, ensure_ascii=False))
        else:
            stats["skipped"] += 1
            out_lines.append(line)
    if not dry_run:
        path.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pad", action="append", type=Path, help="Pad JSONL (repeatable)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    pads = list(args.pad) if args.pad else list(DEFAULT_PADS)
    for path in pads:
        stats = backfill_file(path, dry_run=args.dry_run)
        print(f"{path}: {stats}" + (" [dry-run]" if args.dry_run else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
