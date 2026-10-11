"""Normalize ScansionDesk / corpus-bag JSONL before Calibrate ingest.

Desk UI stores syllable ``position`` 0-based; enjambment export and feet use
1-based. Older bag downloads therefore mix both. Link ids also restart at
``link_001`` per poem, so a merged corpus collides.

This pass:
  - lifts 0-based link/figure spans to 1-based when any span on the record is 0
  - clamps span positions to ``[1, n_syllables]`` when the line is known
  - rewrites bare ``link_NNN`` ids to ``link_<poem_id>_NNN`` and dedupes
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_BARE_LINK_ID = re.compile(r"^link_(\d+)$")


def _syllable_count(line: dict[str, Any]) -> int:
    n = 0
    for w in line.get("words") or []:
        syls = w.get("syllables") if isinstance(w, dict) else None
        if isinstance(syls, list) and syls:
            n += len(syls)
        else:
            n += 1
    return n


def heal_desk_records(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Return healed copies plus small stats."""
    line_syl: dict[str, int] = {}
    line_poem: dict[str, str] = {}
    for r in records:
        if r.get("record_type") != "line":
            continue
        lid = str(r.get("id") or "")
        if not lid:
            continue
        line_syl[lid] = _syllable_count(r)
        line_poem[lid] = str(r.get("poem_id") or "poem")

    def _is_enjamb(row: dict[str, Any]) -> bool:
        return "enjamb" in str(row.get("type") or "").lower()

    # Desk sound/figure spans were 0-based; enjambment export was already 1-based.
    # If any non-enjamb span is 0, lift all non-enjamb spans in the file.
    file_zero_based = False
    for r in records:
        rt = r.get("record_type")
        if rt == "figurative_language" or (rt == "link" and not _is_enjamb(r)):
            for s in r.get("spans") or []:
                if isinstance(s, dict) and s.get("position") == 0:
                    file_zero_based = True
                    break
        if file_zero_based:
            break

    used_ids: set[str] = set()
    stats = {
        "links_lifted_0based": 0,
        "file_was_0based": int(file_zero_based),
        "spans_clamped": 0,
        "ids_rewritten": 0,
        "ids_deduped": 0,
    }
    out: list[dict[str, Any]] = []

    for r in records:
        rt = r.get("record_type")
        if rt not in ("link", "figurative_language"):
            out.append(r)
            continue

        row = dict(r)
        spans_in = list(row.get("spans") or [])
        lift = file_zero_based and (rt == "figurative_language" or not _is_enjamb(row))
        if lift and rt == "link":
            stats["links_lifted_0based"] += 1

        new_spans: list[dict[str, Any]] = []
        poem_hint = "poem"
        for s in spans_in:
            if not isinstance(s, dict):
                continue
            sp = dict(s)
            lid = str(sp.get("line_id") or "")
            if lid in line_poem:
                poem_hint = line_poem[lid]
            try:
                pos = int(sp.get("position"))
            except (TypeError, ValueError):
                new_spans.append(sp)
                continue
            if lift:
                pos += 1
            n = line_syl.get(lid)
            if n is not None and n > 0:
                if pos < 1:
                    pos = 1
                    stats["spans_clamped"] += 1
                elif pos > n:
                    pos = n
                    stats["spans_clamped"] += 1
            sp["position"] = pos
            new_spans.append(sp)
        row["spans"] = new_spans

        rid = str(row.get("id") or "")
        m = _BARE_LINK_ID.match(rid) if rt == "link" else None
        if m:
            rid = f"link_{poem_hint}_{m.group(1)}"
            stats["ids_rewritten"] += 1
        final = rid or f"{rt}_{len(out)}"
        if final in used_ids:
            n = 2
            base = final
            while f"{base}__{n}" in used_ids:
                n += 1
            final = f"{base}__{n}"
            stats["ids_deduped"] += 1
        used_ids.add(final)
        row["id"] = final
        out.append(row)

    return out, stats


def heal_desk_jsonl_bytes(raw: bytes) -> tuple[bytes, dict[str, int]]:
    records: list[dict[str, Any]] = []
    bad = 0
    for line in raw.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1
    healed, stats = heal_desk_records(records)
    stats["bad_json_lines"] = bad
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in healed)
    if text:
        text += "\n"
    return text.encode("utf-8"), stats


def heal_desk_jsonl_file(src: Path, dest: Path | None = None) -> dict[str, int]:
    raw = src.read_bytes()
    out, stats = heal_desk_jsonl_bytes(raw)
    (dest or src).write_bytes(out)
    return stats
