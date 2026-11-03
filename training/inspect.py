"""
Inspect a ScansionDesk JSONL in memory — no files written, no active_round.

Answers: is this upload useful, and for which job?
  · Sound@k needs rhyme / echo / assonance / consonance *links*
  · Syntax-vs-phonetics uses enjambment links + caesura marks
    (those are gold; they are just a different exam)

Dry-run can score whether enjambed neighbours sound more or less alike
than end-stopped neighbours — the syntax-against-the-line question —
without calibrating weights or touching Research search.
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from typing import Any, Iterable, Optional

from training.rhyme_kinds import SOUND_LINK_TYPES, propose_for_records, summarize_proposals

# Cap phonetic scoring so an inspect click stays a page action, not a job.
_MAX_SCORED_PAIRS = 80


def parse_jsonl_bytes(raw: bytes) -> tuple[list[dict[str, Any]], int]:
    recs: list[dict[str, Any]] = []
    bad = 0
    for line in raw.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1
    return recs, bad


def _link_type(row: dict[str, Any]) -> str:
    return str(row.get("type") or "").lower()


def inspect_records(records: Iterable[dict[str, Any]], *, bad_lines: int = 0) -> dict[str, Any]:
    recs = list(records)
    lines = [r for r in recs if r.get("record_type") == "line"]
    links = [r for r in recs if r.get("record_type") == "link"]
    figures = [r for r in recs if r.get("record_type") == "figurative_language"]
    sense = [r for r in recs if r.get("record_type") == "sense_pair"]

    poems = Counter(str(r.get("poem_id") or "untitled") for r in lines)
    ltypes = Counter(_link_type(r) for r in links)
    sound_links = sum(n for t, n in ltypes.items() if t in SOUND_LINK_TYPES)
    enjamb = sum(n for t, n in ltypes.items() if "enjamb" in t)

    phen: Counter[str] = Counter()
    caesura = 0
    scanned = 0
    substitutions = 0
    for ln in lines:
        feet = ln.get("feet") or []
        real_feet = [
            f
            for f in feet
            if isinstance(f, dict) and not f.get("removed") and not f.get("synthetic")
        ]
        if real_feet:
            scanned += 1
            substitutions += sum(1 for f in real_feet if f.get("substitution"))
        for ph in ln.get("phenomena") or []:
            t = str(ph.get("type") or "").lower()
            phen[t] += 1
            if "caesura" in t:
                caesura += 1

    jobs = {
        "sound_retrieval": {
            "ready": sound_links >= 1,
            "n": sound_links,
            "need": "end-rhyme / feminine / semi / slant / eye / identical / echo / internal / assonance / consonance links",
        },
        "syntax_vs_line": {
            "ready": enjamb >= 1 or caesura >= 1,
            "n_enjambment": enjamb,
            "n_caesura": caesura,
            "need": "enjambment links and/or caesura marks",
        },
        "line_scansion": {
            "ready": scanned >= 1,
            "n": scanned,
            "n_substitutions": substitutions,
            "need": "feet on line records (unpaired lines count)",
        },
        "sense_retrieval": {
            "ready": len(sense) >= 1,
            "n": len(sense),
            "need": "sense_pair rows or Research Keep-as-Sense-gold",
        },
    }
    notes: list[str] = []
    if sound_links == 0 and enjamb:
        notes.append(
            f"{enjamb} links are enjambment — useful for syntax-vs-the-line, "
            "not for Sound@k weight calibration. Mark rhyme/echo links separately."
        )
    if sound_links == 0 and not enjamb and not scanned:
        notes.append("No Sound links, no enjambment, no scanned feet — nothing to quiz yet.")
    if len(poems) < 2 and sound_links:
        notes.append("Only one poem_id: Sound holdout can leak couplet partners.")
    if scanned:
        notes.append(
            f"{scanned} scanned lines ({substitutions} substitutions) can grade "
            "computational scansion even without rhyme links."
        )

    sound_ids: set[str] = set()
    enj_ids: set[str] = set()
    for r in links:
        spans = r.get("spans") or []
        ids = [str((s or {}).get("line_id") or "") for s in spans]
        ids = [i for i in ids if i]
        lt = _link_type(r)
        if lt in SOUND_LINK_TYPES:
            sound_ids.update(ids)
        if "enjamb" in lt:
            enj_ids.update(ids)
    caes_ids = {
        str(ln.get("id"))
        for ln in lines
        if any("caesura" in str((ph or {}).get("type") or "").lower() for ph in (ln.get("phenomena") or []))
    }
    sense_ids = {str(r.get("line_id") or "") for r in sense if r.get("line_id")}
    syntax_ids = enj_ids | caes_ids
    meet = {
        "sound_and_syntax": len(sound_ids & syntax_ids),
        "sound_and_sense": len(sound_ids & sense_ids),
        "syntax_and_sense": len(syntax_ids & sense_ids),
        "all_three": len(sound_ids & syntax_ids & sense_ids),
        "note": (
            "Golds meet on a line_id, not by merging scores. "
            "A line can be a rhyme partner, an enjambed run-on, and a Sense hit at once."
        ),
    }

    kind_proposals = propose_for_records(recs)
    kind_summary = summarize_proposals(kind_proposals)
    if kind_summary["n"]:
        notes.append(
            f"CMU would rename {kind_summary['n']} end-rhyme mark(s) "
            f"({kind_summary['by_kind']}). Apply writes a new JSONL; "
            "this file is unchanged."
        )

    return {
        "ok": True,
        "persisted": False,
        "records": len(recs),
        "bad_lines": bad_lines,
        "lines": len(lines),
        "links": len(links),
        "figures": len(figures),
        "sense_pairs": len(sense),
        "poems": dict(poems),
        "n_poems": len(poems),
        "link_types": dict(ltypes),
        "phenomena": dict(phen),
        "sound_links_used_for_calibration": sound_links,
        "enjambment_links": enjamb,
        "caesura_marks": caesura,
        "scanned_lines": scanned,
        "substitutions": substitutions,
        "jobs": jobs,
        "meet_on_line": meet,
        "rhyme_kind_proposals": kind_summary,
        "notes": notes,
    }


def _line_index(records: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        str(r.get("id")): r
        for r in records
        if r.get("record_type") == "line" and r.get("id")
    }


def _pair_ids(link: dict[str, Any]) -> Optional[tuple[str, str]]:
    spans = link.get("spans") or []
    if len(spans) < 2:
        return None
    a = str((spans[0] or {}).get("line_id") or "")
    b = str((spans[1] or {}).get("line_id") or "")
    if not a or not b or a == b:
        return None
    return a, b


def _sound_score(text_a: str, text_b: str) -> Optional[float]:
    a, b = (text_a or "").strip(), (text_b or "").strip()
    if not a or not b:
        return None
    try:
        import prosody_analyzer

        analysis = prosody_analyzer.analyze_prosody(a, include_phoneme_sequence=True)
        return float(
            prosody_analyzer.phonetic_similarity(analysis, b, poetic=True)
        )
    except Exception:
        return None


def _mean(xs: list[float]) -> Optional[float]:
    return round(sum(xs) / len(xs), 4) if xs else None


def syntax_vs_sound(
    records: Iterable[dict[str, Any]],
    *,
    max_pairs: int = _MAX_SCORED_PAIRS,
    seed: int = 7,
) -> dict[str, Any]:
    """
    Do enjambed neighbours sound *less* alike than end-stopped neighbours?

    Same-poem adjacent pairs only. Enjambment gold vs unmarked adjacent control.
    A lower enjamb mean than control is syntax running through the line-end
    (Miltonic); a higher or equal mean is couplet-close still winning (Addison).
    """
    recs = list(records)
    lines = _line_index(recs)
    if len(lines) < 2:
        return {"available": False, "note": "Need at least two line records."}

    enj_keys: set[tuple[str, str]] = set()
    for r in recs:
        if r.get("record_type") != "link" or "enjamb" not in _link_type(r):
            continue
        pair = _pair_ids(r)
        if pair:
            enj_keys.add(tuple(sorted(pair)))

    by_poem: dict[str, list[str]] = defaultdict(list)
    for lid, row in lines.items():
        by_poem[str(row.get("poem_id") or "untitled")].append(lid)
    for poem, ids in by_poem.items():
        ids.sort(key=lambda i: (lines[i].get("position_in_stanza") or 0, i))

    enj_cands: list[tuple[str, str, str]] = []
    ctl_cands: list[tuple[str, str, str]] = []
    for poem, ids in by_poem.items():
        for a, b in zip(ids, ids[1:]):
            key = tuple(sorted((a, b)))
            row = (poem, a, b)
            if key in enj_keys:
                enj_cands.append(row)
            else:
                ctl_cands.append(row)

    rng = random.Random(seed)

    def sample(rows: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
        if len(rows) <= max_pairs:
            return rows
        return rng.sample(rows, max_pairs)

    enj_s, ctl_s = sample(enj_cands), sample(ctl_cands)

    def score_rows(rows: list[tuple[str, str, str]]) -> dict[str, list[float]]:
        by: dict[str, list[float]] = defaultdict(list)
        for poem, a, b in rows:
            s = _sound_score(str(lines[a].get("text") or ""), str(lines[b].get("text") or ""))
            if s is None:
                continue
            by[poem].append(s)
            by["_all"].append(s)
        return by

    enj_scores = score_rows(enj_s)
    ctl_scores = score_rows(ctl_s)
    enj_mean = _mean(enj_scores.get("_all") or [])
    ctl_mean = _mean(ctl_scores.get("_all") or [])
    delta = (
        round(enj_mean - ctl_mean, 4)
        if enj_mean is not None and ctl_mean is not None
        else None
    )

    by_poem_out = {}
    for poem in sorted(set(by_poem) | set(enj_scores) | set(ctl_scores)):
        if poem == "_all":
            continue
        em, cm = _mean(enj_scores.get(poem) or []), _mean(ctl_scores.get(poem) or [])
        if em is None and cm is None:
            continue
        by_poem_out[poem] = {
            "enjamb_mean": em,
            "end_stopped_mean": cm,
            "n_enjamb_scored": len(enj_scores.get(poem) or []),
            "n_end_stopped_scored": len(ctl_scores.get(poem) or []),
        }

    if delta is None:
        verdict = "Not enough scored pairs — check that lines have text."
    elif delta < -0.03:
        verdict = (
            "Enjambed neighbours score lower on Sound than end-stopped neighbours — "
            "syntax is cutting against the phonetic close."
        )
    elif delta > 0.03:
        verdict = (
            "Enjambed neighbours still score higher on Sound — line-end phonetics "
            "are winning even where syntax runs on."
        )
    else:
        verdict = "No clear Sound gap between enjambed and end-stopped neighbours."

    return {
        "available": bool(enj_cands),
        "n_enjamb_adjacent": len(enj_cands),
        "n_end_stopped_adjacent": len(ctl_cands),
        "scored_enjamb": len(enj_scores.get("_all") or []),
        "scored_end_stopped": len(ctl_scores.get("_all") or []),
        "enjamb_mean_sound": enj_mean,
        "end_stopped_mean_sound": ctl_mean,
        "delta_enjamb_minus_end_stopped": delta,
        "by_poem": by_poem_out,
        "verdict": verdict,
        "note": (
            "In-memory only. Sampled up to "
            f"{max_pairs} pairs per class. Does not change Sound weights or Ask."
        ),
    }


def dry_run(raw: bytes, *, filename: str = "upload.jsonl") -> dict[str, Any]:
    """Inspect + syntax/Sound contrast + held-out-poem quiz, nothing persisted."""
    recs, bad = parse_jsonl_bytes(raw)
    inventory = inspect_records(recs, bad_lines=bad)
    inventory["source_filename"] = filename
    syntax = syntax_vs_sound(recs) if inventory["enjambment_links"] else {
        "available": False,
        "note": "No enjambment links in this file.",
    }

    scansion = None
    try:
        from training.scansion import evaluate_scansion

        scansion = evaluate_scansion(recs)
    except Exception as e:
        scansion = {"available": False, "error": str(e)}
    prior = (scansion or {}).get("prior") if isinstance(scansion, dict) else None

    sound_eval = None
    if inventory["sound_links_used_for_calibration"] >= 2:
        try:
            from training.eval_sound import positives_for_sound_mix, run_eval_from_sound_pairs
            from training.pipeline import build_sound_pairs
            from training.round import calibrate_sound_weights
            from training.sound_ranker import display_weights, fit_sound_ranker

            pairs = build_sound_pairs(recs)
            positives = [p for p in pairs if p.get("pair_type") == "positive"]
            mix_pairs, _mix_poems, _quiz_only = positives_for_sound_mix(positives)
            weights = calibrate_sound_weights(mix_pairs or positives)
            ranker = fit_sound_ranker(mix_pairs or positives, scansion_prior=prior)
            if ranker:
                weights = display_weights(ranker)
            sound_eval = run_eval_from_sound_pairs(
                pairs,
                calibrated_weights=weights,
                sound_ranker=ranker,
                corpus_lines=recs,
                scansion_prior=prior,
            )
            sound_eval = {
                "persisted": False,
                "would_be_weights": weights,
                "split": sound_eval.get("split"),
                "headline": sound_eval.get("headline"),
                "by_poem": sound_eval.get("by_poem") or [],
            }
        except Exception as e:
            sound_eval = {"error": str(e), "persisted": False}

    return {
        "ok": True,
        "persisted": False,
        "inventory": inventory,
        "syntax_vs_sound": syntax,
        "sound_eval": sound_eval,
        "scansion_eval": scansion,
        "feel": (
            "This run did not write active_round.json and did not change "
            "Research Ask or Explore sound."
        ),
    }
