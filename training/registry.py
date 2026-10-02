"""
Round registry — list, re-activate, and A/B compare prosody calibration rounds.

Why this exists
---------------
`ingest_round` overwrites `training/out/active_round.json`, so uploading a
second expert's JSONL used to erase the first read. Every round still writes
`training/out/<round_id>/round_meta.json`, so the history is on disk; this
module makes it usable:

  list_rounds()       what has been ingested, with headline metrics + health
  activate_round(id)  put an earlier round back in charge of Sound weights
  compare_rounds(a,b) paired bootstrap on seeds both rounds scored
  annotator_agreement two expert files → ceiling for any model score

Honesty rules baked in:
  · A metric delta between rounds is only a controlled A/B when the two rounds
    scored the same seed lines. Unshared seeds are reported, never averaged over.
  · Split policies that leak (`all_as_train_and_test_leak`, single poem) are
    flagged so a high MRR is not read as generalization.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from training.eval_sound import paired_bootstrap

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "training" / "out"
ACTIVE_PATH = OUT_DIR / "active_round.json"

# Below this many test queries, IR metrics are anecdote, not measurement.
MIN_TRUSTWORTHY_QUERIES = 10


def _read_json(path: Path) -> Optional[dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def _calibrated_block(meta: Mapping[str, Any], pool: str = "same_poem") -> dict[str, Any]:
    ev = meta.get("eval_sound") or {}
    pools = ev.get("pools") or {}
    block = (pools.get(pool) or {}).get("policies") or ev.get("policies") or {}
    return (block or {}).get("calibrated") or {}


def _headline(meta: Mapping[str, Any], pool: str = "same_poem") -> dict[str, Any]:
    ev = meta.get("eval_sound") or {}
    pools = ev.get("pools") or {}
    if pool in pools:
        return (pools[pool] or {}).get("headline") or {}
    return ev.get("headline") or {}


def round_health(meta: Mapping[str, Any]) -> dict[str, Any]:
    """Can this round's numbers be believed? Flags leak and thin-gold cases."""
    split = meta.get("split") or {}
    ev = meta.get("eval_sound") or {}
    ev_split = ev.get("split") or {}
    cal = _calibrated_block(meta)
    n_queries = int(cal.get("n_queries") or 0)
    policy = str(split.get("policy") or ev_split.get("policy") or "")
    mix_from = list(split.get("mix_from") or ev_split.get("mix_from") or [])
    by_poem = ev.get("by_poem") or []
    warnings: list[str] = []
    if policy.startswith("all_as_train_and_test"):
        warnings.append("Train and test are the same pairs — scores are memorization, not retrieval.")
    if policy.startswith("pair_holdout"):
        warnings.append("Only one poem: couplet partners can leak across the split. Add a second poem.")
    if policy == "per_poem" and len(mix_from) < 2 and len(by_poem) >= 2:
        warnings.append("Only one poem set the mix (end-rhyme). Add another rhymed poem.")
    if n_queries < MIN_TRUSTWORTHY_QUERIES:
        warnings.append(
            f"Only {n_queries} test queries (want ≥{MIN_TRUSTWORTHY_QUERIES}) — "
            "differences of a few points are noise."
        )
    if not int(meta.get("positive_sound_pairs") or 0):
        warnings.append("No positive Sound links in the upload — nothing to learn or test.")
    return {
        "split_policy": policy,
        "n_test_queries": n_queries,
        "n_positive_pairs": int(meta.get("positive_sound_pairs") or 0),
        "trustworthy": not warnings,
        "warnings": warnings,
    }


def round_row(meta: Mapping[str, Any]) -> dict[str, Any]:
    head = _headline(meta)
    cal = _calibrated_block(meta)
    metrics = cal.get("metrics") or {}
    counts = meta.get("input_counts") or {}
    split = meta.get("split") or {}
    ev_split = (meta.get("eval_sound") or {}).get("split") or {}
    primary_id = split.get("primary_poem") or ev_split.get("primary_poem")
    by_poem = (meta.get("eval_sound") or {}).get("by_poem") or []
    primary = next((r for r in by_poem if r.get("poem_id") == primary_id), None) or (
        by_poem[0] if by_poem else {}
    )
    return {
        "round_id": meta.get("round_id"),
        "created_at": meta.get("created_at"),
        "source_filename": meta.get("source_filename"),
        "annotator": meta.get("annotator") or "",
        "lines": counts.get("lines"),
        "links": counts.get("links"),
        "positive_pairs": meta.get("positive_sound_pairs"),
        "sound_weights": meta.get("sound_weights"),
        "MRR": metrics.get("MRR"),
        "MRR_ci95": head.get("MRR_ci95"),
        "Recall@1": metrics.get("Recall@1"),
        "Recall@3": metrics.get("Recall@3"),
        "primary_poem": (split.get("primary_poem") or ev_split.get("primary_poem")),
        "chime_beats_nonrhyme": primary.get("chime_beats_nonrhyme"),
        "n_hidden_partner_ids": primary.get("n_hidden_partner_ids"),
        "winner": head.get("winner"),
        "winner_significant": head.get("winner_significant"),
        "verdict": head.get("verdict"),
        "health": round_health(meta),
    }


def list_rounds() -> list[dict[str, Any]]:
    """Every ingested round on disk, newest first, with headline + health."""
    rows: list[dict[str, Any]] = []
    if not OUT_DIR.exists():
        return rows
    active = _read_json(ACTIVE_PATH) or {}
    active_id = active.get("round_id")
    for child in sorted(OUT_DIR.iterdir()):
        if not child.is_dir():
            continue
        meta = _read_json(child / "round_meta.json")
        if not meta:
            continue
        row = round_row(meta)
        row["active"] = row.get("round_id") == active_id
        row["out_dir"] = str(child)
        rows.append(row)
    rows.sort(key=lambda r: str(r.get("created_at") or ""), reverse=True)
    return rows


def get_round(round_id: str) -> Optional[dict[str, Any]]:
    return _read_json(OUT_DIR / round_id / "round_meta.json")


def activate_round(round_id: str) -> dict[str, Any]:
    """Point Sound weights back at an earlier round (A/B without re-ingesting)."""
    meta = get_round(round_id)
    if not meta:
        raise ValueError(f"No round_meta.json for round {round_id!r}")
    meta = dict(meta)
    meta["reactivated_at"] = datetime.now(timezone.utc).isoformat()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ACTIVE_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _per_query(meta: Mapping[str, Any], pool: str = "same_poem") -> dict[str, dict[str, Any]]:
    rows = (_calibrated_block(meta, pool) or {}).get("per_query") or []
    return {str(r.get("seed_id")): r for r in rows if r.get("seed_id")}


def compare_rounds(
    round_a: str,
    round_b: str,
    *,
    metric: str = "MRR",
    pool: str = "same_poem",
) -> dict[str, Any]:
    """
    A/B two expert sets. Paired on the seed lines both rounds actually scored;
    unshared seeds are listed, not averaged into the delta.
    """
    a_meta, b_meta = get_round(round_a), get_round(round_b)
    if not a_meta or not b_meta:
        missing = round_a if not a_meta else round_b
        raise ValueError(f"No round_meta.json for round {missing!r}")

    a_q, b_q = _per_query(a_meta, pool), _per_query(b_meta, pool)
    shared = sorted(set(a_q) & set(b_q))
    a_vals = [float(a_q[s].get(metric) or 0) for s in shared]
    b_vals = [float(b_q[s].get(metric) or 0) for s in shared]

    test = (
        paired_bootstrap(a_vals, b_vals)
        if len(shared) >= 2
        else {
            "n": len(shared),
            "delta": None,
            "significant": False,
            "note": (
                "No seed lines scored by both rounds — these expert sets cover "
                "different material, so the headline numbers are not comparable. "
                "To A/B properly, have both annotators label an overlapping set of lines."
            ),
        }
    )
    return {
        "metric": metric,
        "pool": pool,
        "a": round_row(a_meta),
        "b": round_row(b_meta),
        "shared_seeds": len(shared),
        "a_only_seeds": len(set(a_q) - set(b_q)),
        "b_only_seeds": len(set(b_q) - set(a_q)),
        "paired_test": test,
        "verdict": (
            f"{round_a} beats {round_b} on {metric} ({test.get('delta'):+}) and the CI excludes 0."
            if test.get("significant") and (test.get("delta") or 0) > 0
            else (
                f"{round_b} beats {round_a} on {metric} ({test.get('delta'):+}) and the CI excludes 0."
                if test.get("significant")
                else "No separation between these expert sets on shared seeds."
            )
        ),
    }


# ---------------------------------------------------------------------------
# Inter-annotator agreement — the ceiling any model score should be read against
# ---------------------------------------------------------------------------

_LINK_TYPE_GROUP = {
    "rhyme": "rhyme",
    "end_rhyme": "rhyme",
    "internal_rhyme": "internal",
    "slant_rhyme": "rhyme",
    "eye_rhyme": "rhyme",
    "identical_rhyme": "rhyme",
    "feminine_rhyme": "rhyme",
    "semi_rhyme": "rhyme",
    "echo": "rhyme",
    "assonance": "partial",
    "consonance": "partial",
    "alliteration": "partial",
}


def _iter_jsonl_bytes(raw: bytes) -> Iterable[dict[str, Any]]:
    for line in raw.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue


def _link_map(records: Iterable[Mapping[str, Any]]) -> dict[tuple[str, str], str]:
    """(line_a, line_b) sorted → coarse link group (rhyme / partial / other)."""
    out: dict[tuple[str, str], str] = {}
    for r in records:
        if r.get("record_type") != "link":
            continue
        spans = r.get("spans") or []
        if len(spans) < 2:
            continue
        a = str((spans[0] or {}).get("line_id") or "")
        b = str((spans[1] or {}).get("line_id") or "")
        if not a or not b or a == b:
            continue
        ltype = str(r.get("type") or "").lower()
        if "enjamb" in ltype:
            continue
        out[tuple(sorted((a, b)))] = _LINK_TYPE_GROUP.get(ltype, "other")
    return out


def _enjamb_set(records: Iterable[Mapping[str, Any]]) -> set[tuple[str, str]]:
    out: set[tuple[str, str]] = set()
    for r in records:
        if r.get("record_type") != "link":
            continue
        if "enjamb" not in str(r.get("type") or "").lower():
            continue
        spans = r.get("spans") or []
        if len(spans) < 2:
            continue
        a = str((spans[0] or {}).get("line_id") or "")
        b = str((spans[1] or {}).get("line_id") or "")
        if a and b and a != b:
            out.add(tuple(sorted((a, b))))
    return out


def _line_ids(records: Iterable[Mapping[str, Any]]) -> set[str]:
    return {
        str(r.get("id"))
        for r in records
        if r.get("record_type") == "line" and r.get("id")
    }


def annotator_agreement(raw_a: bytes, raw_b: bytes) -> dict[str, Any]:
    """
    How much two experts agree on the same lines.

    Scored only over line pairs both annotators could have labeled (both saw
    both lines) — otherwise disagreement is just different coverage.
    """
    recs_a = list(_iter_jsonl_bytes(raw_a))
    recs_b = list(_iter_jsonl_bytes(raw_b))
    lines_a, lines_b = _line_ids(recs_a), _line_ids(recs_b)
    shared_lines = lines_a & lines_b
    links_a, links_b = _link_map(recs_a), _link_map(recs_b)

    def in_scope(pair: tuple[str, str]) -> bool:
        return pair[0] in shared_lines and pair[1] in shared_lines

    scope_a = {p: t for p, t in links_a.items() if in_scope(p)}
    scope_b = {p: t for p, t in links_b.items() if in_scope(p)}
    both = set(scope_a) & set(scope_b)
    either = set(scope_a) | set(scope_b)
    same_type = sum(1 for p in both if scope_a[p] == scope_b[p])

    jaccard = len(both) / len(either) if either else None
    type_agreement = same_type / len(both) if both else None

    enj_a, enj_b = _enjamb_set(recs_a), _enjamb_set(recs_b)
    enj_scope_a = {p for p in enj_a if in_scope(p)}
    enj_scope_b = {p for p in enj_b if in_scope(p)}
    enj_both = enj_scope_a & enj_scope_b
    enj_either = enj_scope_a | enj_scope_b
    enj_jaccard = len(enj_both) / len(enj_either) if enj_either else None

    return {
        "shared_lines": len(shared_lines),
        "lines_a_only": len(lines_a - lines_b),
        "lines_b_only": len(lines_b - lines_a),
        "sound": {
            "in_scope_a": len(scope_a),
            "in_scope_b": len(scope_b),
            "both_marked": len(both),
            "jaccard": round(jaccard, 4) if jaccard is not None else None,
            "type_agreement": round(type_agreement, 4) if type_agreement is not None else None,
        },
        "syntax": {
            "in_scope_a": len(enj_scope_a),
            "in_scope_b": len(enj_scope_b),
            "both_marked": len(enj_both),
            "jaccard": round(enj_jaccard, 4) if enj_jaccard is not None else None,
        },
        # Back-compat aliases (Sound only)
        "links_in_scope_a": len(scope_a),
        "links_in_scope_b": len(scope_b),
        "links_both_marked": len(both),
        "link_set_jaccard": round(jaccard, 4) if jaccard is not None else None,
        "type_agreement_on_shared_links": (
            round(type_agreement, 4) if type_agreement is not None else None
        ),
        "usable": bool(shared_lines) and (bool(either) or bool(enj_either)),
        "note": (
            "Scored only on shared line_ids. Sound Jaccard = same rhyme/echo pairs; "
            "Syntax Jaccard = same enjambment pairs. If shared_lines is 0, the two "
            "exports used different ids — re-export from the same loaded poem."
            if shared_lines
            else "These files share no line ids — both annotators must mark the same lines."
        ),
    }


def compare_exports(
    raw_a: bytes,
    raw_b: bytes,
    *,
    name_a: str = "a.jsonl",
    name_b: str = "b.jsonl",
) -> dict[str, Any]:
    """Two Create Dataset exports, in memory — inventories + agreement. Writes nothing."""
    from training.inspect import inspect_records, parse_jsonl_bytes

    recs_a, bad_a = parse_jsonl_bytes(raw_a)
    recs_b, bad_b = parse_jsonl_bytes(raw_b)
    inv_a = inspect_records(recs_a, bad_lines=bad_a)
    inv_b = inspect_records(recs_b, bad_lines=bad_b)
    inv_a["source_filename"] = name_a
    inv_b["source_filename"] = name_b
    return {
        "ok": True,
        "persisted": False,
        "a": inv_a,
        "b": inv_b,
        "agreement": annotator_agreement(raw_a, raw_b),
        "feel": "This compare did not write active_round or change Research search.",
    }
