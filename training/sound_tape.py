"""
Sound as a tape along a line (or couplet), not one atmosphere number.

Channels: expected meter (spine), desk/predicted breaks, places the verse
kept the default foot against a dictionary stomp (demotions), intensity
contour, in-line chime, and syntactic joins (caesura / run-on). Overlap
of those channels is poetic similarity — structural kinship, not MiniLM.

Guessed maps on unmarked verse are for looking. They are not gold.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Mapping, Optional

from training.scansion import (
    _pos_int_map as _scan_pos,
    dominant_foot,
    gold_feet,
    overlay_meter_template,
    predict_feet_from_stress,
    predicted_substitution_map,
)

BOX_LABELS = {
    "shared_break": "Shared variation",
    # Short: long copy read as filler when it fires on most Explore neighbors.
    "shared_spine": "Beat vs dictionary",
    "shared_crest": "Shared emphasis shape",
    "shared_join": "Shared run-on or mid-line cut",
    "carried_chime": "In-line sound carried",
    "cadence_against_sense": "Cadence locks while the idea pulls aside",
    "chime_stomps_line": "Couplet chime louder than the line",
}

NUANCE_FLAGS = frozenset({"rising", "falling", "arch", "punctuated", "carries"})


def _breaks_from_feet(feet: Iterable[Mapping[str, Any]]) -> dict[int, str]:
    out: dict[int, str] = {}
    for f in feet or []:
        if not f.get("substitution"):
            continue
        try:
            pos = int(f.get("position") or 0)
        except (TypeError, ValueError):
            continue
        if pos > 0:
            out[pos] = str(f.get("foot_type") or "")
    return out


def _normalize_contour(raw: Any) -> dict[str, Any]:
    if not raw:
        return {
            "type": "whole",
            "value": "level",
            "peak_word": None,
            "carries": False,
            "punctuated": False,
            "chime_aligned": False,
        }
    if not isinstance(raw, Mapping):
        return {
            "type": "whole",
            "value": str(raw or "level"),
            "peak_word": None,
            "carries": False,
            "punctuated": False,
            "chime_aligned": False,
        }
    typ = str(raw.get("type") or "whole")
    if typ not in {"whole", "split", "arch"}:
        typ = "whole"
    peak = raw.get("peak_word")
    try:
        peak_i = int(peak) if peak is not None else None
    except (TypeError, ValueError):
        peak_i = None
    return {
        "type": typ,
        "value": "arch" if typ == "arch" else str(raw.get("value") or "level"),
        "peak_word": peak_i if typ == "arch" else None,
        "peak_text": str(raw.get("peak_text") or "") if typ == "arch" else None,
        "before": str(raw.get("before") or "level") if typ == "split" else None,
        "after": str(raw.get("after") or "level") if typ == "split" else None,
        "carries": bool(raw.get("carries")),
        "punctuated": bool(raw.get("punctuated")),
        "chime_aligned": bool(raw.get("chime_aligned")),
        "cutoff": raw.get("cutoff"),
    }


def _n_words(line: Mapping[str, Any], text: str) -> int:
    words = line.get("words")
    if isinstance(words, list) and words:
        return len(words)
    return len(str(text or "").split())


def contour_flags(contour: Mapping[str, Any], *, n_words: int = 0) -> set[str]:
    """
    Multi-hot intensity bits. Rising-to-the-rhyme and last-word arch are
    chime_crest (couplet loudness), not line nuance.
    """
    flags: set[str] = set()
    typ = str(contour.get("type") or "whole")
    val = str(contour.get("value") or "level")
    peak = contour.get("peak_word")
    last_i = n_words - 1 if n_words else None
    chime_aligned = bool(contour.get("chime_aligned"))
    if typ == "arch" and peak is not None:
        try:
            peak_i = int(peak)
        except (TypeError, ValueError):
            peak_i = None
        if peak_i is not None and last_i is not None and peak_i == last_i:
            flags.add("chime_crest")
        elif peak_i is not None:
            flags.add("arch")
    elif typ == "split":
        for side in ("before", "after"):
            sv = str(contour.get(side) or "level")
            if sv in {"rising", "falling"}:
                if side == "after" and sv == "rising" and chime_aligned:
                    flags.add("chime_crest")
                else:
                    flags.add(sv)
    elif val == "rising":
        if chime_aligned:
            flags.add("chime_crest")
        else:
            flags.add("rising")
    elif val == "falling":
        flags.add("falling")
    if contour.get("punctuated"):
        flags.add("punctuated")
    if contour.get("carries"):
        flags.add("carries")
    return flags


def _caesura_after(line: Mapping[str, Any]) -> list[int]:
    out: list[int] = []
    for c in line.get("caesura") or []:
        if isinstance(c, Mapping) and c.get("after") is not None:
            try:
                out.append(int(c["after"]))
            except (TypeError, ValueError):
                continue
    for p in line.get("phenomena") or []:
        if not isinstance(p, Mapping) or str(p.get("type") or "") != "caesura":
            continue
        pos = (p.get("positions") or [None])[0]
        if pos is None:
            continue
        try:
            out.append(int(pos) - 1 if int(pos) > 0 else int(pos))
        except (TypeError, ValueError):
            continue
    return sorted(set(out))


def demotion_positions(
    text: str,
    *,
    meter: str = "iambic",
    desk_feet: Optional[list] = None,
    scansion_prior: Optional[dict[str, Any]] = None,
    form: Optional[str] = None,
) -> list[int]:
    """
    Foot numbers where CMU proposed a substitution (usually a spondee) and
    the live/desk tape kept the default meter. Verse spine, not a miss.
    """
    import prosody_analyzer

    dom = dominant_foot(meter, desk_feet)
    stress = prosody_analyzer.get_stress_pattern(text or "")
    cmu = predict_feet_from_stress(stress, dominant=dom)
    gold = gold_feet({"feet": desk_feet or []}) if desk_feet else []
    gold_by_pos = {int(f["position"]): f for f in gold}
    live = None
    if scansion_prior:
        by_form = scansion_prior.get("by_form") or {}
        follow_all = scansion_prior.get("follow") or {}
        form_key = form or ("couplet" if "couplet" in by_form else next(iter(by_form), None))
        place = _scan_pos(by_form.get(form_key) or by_form.get("couplet") or {})
        follow = _scan_pos(follow_all.get(form_key) or follow_all.get("couplet") or {})
        live = overlay_meter_template(
            cmu, dominant=dom, place_by_pos=place, follow_by_pos=follow
        )
    out: list[int] = []
    for f in cmu:
        if not f.get("substitution"):
            continue
        pos = int(f.get("position") or 0)
        if pos <= 0:
            continue
        if gold_by_pos:
            g = gold_by_pos.get(pos) or {}
            if not g.get("substitution"):
                out.append(pos)
            continue
        if live:
            lf = next((x for x in live if int(x.get("position") or 0) == pos), None)
            if lf and not lf.get("substitution"):
                out.append(pos)
            continue
        if str(f.get("foot_type") or "") == "spondee" and dom == "iamb":
            out.append(pos)
    return out


def line_tape(
    line: Optional[Mapping[str, Any]] = None,
    *,
    text: str = "",
    meter: str = "iambic",
    scansion_prior: Optional[dict[str, Any]] = None,
    form: Optional[str] = None,
) -> dict[str, Any]:
    """One line's Sound grid. Desk feet win; else a guessed map (not gold)."""
    ln = dict(line or {})
    body = str(text or ln.get("text") or "")
    met = str(ln.get("meter") or meter or "iambic")
    gold = gold_feet(ln)
    guessed = False
    breaks = _breaks_from_feet(gold)
    if not breaks and body:
        pred = predicted_substitution_map(
            body, meter=met, scansion_prior=scansion_prior, form=form
        )
        if pred:
            breaks = {int(k): str(v) for k, v in pred.items()}
            guessed = True
    units = ["foot", "line"]
    caesura = _caesura_after(ln)
    if caesura:
        units.append("clause")
    run_on = bool(ln.get("enjambment") or ln.get("enjambed"))
    if run_on:
        units.append("run")
    contour = _normalize_contour(ln.get("contour") or ln.get("line_contour"))
    flags = contour_flags(contour, n_words=_n_words(ln, body))
    if "carries" in flags:
        units.append("sentence")
    demotions = demotion_positions(
        body,
        meter=met,
        desk_feet=ln.get("feet"),
        scansion_prior=scansion_prior,
        form=form,
    )
    return {
        "text": body,
        "meter": met,
        "breaks": breaks,
        "demotions": demotions,
        "contour": contour,
        "contour_flags": sorted(flags),
        "caesura": caesura,
        "run_on": run_on,
        "units": units,
        "guessed": guessed,
        "source": "desk" if gold and not guessed else ("predicted" if guessed else "cmu"),
    }


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def tape_overlap(
    a: Mapping[str, Any],
    b: Mapping[str, Any],
    *,
    defer_inline: bool = False,
) -> dict[str, float]:
    """Channel-wise kinship. Zero when both tapes are unmarked regular iambs.

    ``defer_inline=True`` (Pass A): keep computing ``inline`` for boxes / Pass B,
    but do not let it enter the poetic blend that admits neighbors.
    """
    ba = {int(k): str(v) for k, v in (a.get("breaks") or {}).items()}
    bb = {int(k): str(v) for k, v in (b.get("breaks") or {}).items()}
    exact = sum(1 for p, t in ba.items() if bb.get(p) == t)
    union_b = set(ba) | set(bb)
    inversion = 0.0
    if union_b and ba and bb:
        inversion = min(1.0, 0.65 * (exact / len(union_b)) + 0.35 * (len(set(ba) & set(bb)) / len(union_b)))
    dem = _jaccard(set(a.get("demotions") or []), set(b.get("demotions") or []))
    ca, cb = a.get("contour") or {}, b.get("contour") or {}
    na = int(len(str(a.get("text") or "").split()) or 0)
    nb = int(len(str(b.get("text") or "").split()) or 0)
    if "contour_flags" in a:
        fa = set(a.get("contour_flags") or [])
    else:
        fa = contour_flags(ca, n_words=na)
    if "contour_flags" in b:
        fb = set(b.get("contour_flags") or [])
    else:
        fb = contour_flags(cb, n_words=nb)
    nuance_a = fa & NUANCE_FLAGS
    nuance_b = fb & NUANCE_FLAGS
    contour = _jaccard(nuance_a, nuance_b)
    chime_crest = 1.0 if ("chime_crest" in fa and "chime_crest" in fb) else 0.0
    enjamb = 1.0 if (a.get("run_on") and b.get("run_on")) else 0.0
    caes = _jaccard(set(a.get("caesura") or []), set(b.get("caesura") or []))
    # syntax = combined join track (kept for Explore boxes / poetic blend).
    syntax = min(1.0, 0.55 * enjamb + 0.55 * caes)
    inline = 0.0
    ta, tb = str(a.get("text") or ""), str(b.get("text") or "")
    if ta and tb:
        try:
            from training.scansion import inline_sound_score

            inline = float(inline_sound_score(ta, tb))
        except Exception:
            inline = 0.0
    parts = {
        "inversion": round(inversion, 4),
        "demotion": round(dem, 4),
        "demotions": round(dem, 4),
        "contour": round(contour, 4),
        "caesura": round(caes, 4),
        "enjambment": round(enjamb, 4),
        "chime_crest": round(chime_crest, 4),
        "syntax": round(syntax, 4),
        "inline": round(inline, 4),
    }
    if defer_inline:
        # Redistribute the usual 0.16 inline share across frame tracks.
        weighed = (
            0.32 * inversion
            + 0.28 * dem
            + 0.20 * contour
            + 0.20 * syntax
        )
    else:
        weighed = (
            0.28 * inversion
            + 0.24 * dem
            + 0.16 * contour
            + 0.16 * syntax
            + 0.16 * inline
        )
    parts["poetic"] = round(float(weighed), 4)
    parts["defer_inline"] = 1.0 if defer_inline else 0.0
    return parts


def poetic_similarity(
    text_a: str,
    text_b: str,
    *,
    line_a: Optional[Mapping[str, Any]] = None,
    line_b: Optional[Mapping[str, Any]] = None,
    scansion_prior: Optional[dict[str, Any]] = None,
    meter: str = "iambic",
    defer_inline: bool = False,
) -> float:
    ta = line_tape(line_a, text=text_a, meter=meter, scansion_prior=scansion_prior)
    tb = line_tape(line_b, text=text_b, meter=meter, scansion_prior=scansion_prior)
    return float(
        tape_overlap(ta, tb, defer_inline=defer_inline).get("poetic") or 0.0
    )


def tension_boxes(
    overlap: Mapping[str, float],
    *,
    sound_role: Optional[str] = None,
    sound_score: Optional[float] = None,
) -> list[str]:
    """Discrete registers. Not an ambiguity magnitude."""
    boxes: list[str] = []
    if float(overlap.get("inversion") or 0) >= 0.45:
        boxes.append("shared_break")
    if float(overlap.get("demotion") or 0) >= 0.45:
        boxes.append("shared_spine")
    if float(overlap.get("contour") or 0) >= 0.45:
        boxes.append("shared_crest")
    if (
        float(overlap.get("chime_crest") or 0) >= 0.5
        and float(overlap.get("contour") or 0) < 0.2
    ):
        boxes.append("chime_stomps_line")
    if float(overlap.get("syntax") or 0) >= 0.45:
        boxes.append("shared_join")
    if float(overlap.get("inline") or 0) >= 0.35:
        boxes.append("carried_chime")
    # No cadence_against_sense — that gloss templatizes Irony; reader judges.
    _ = sound_role, sound_score
    return boxes


def box_labels(keys: Iterable[str]) -> list[str]:
    return [BOX_LABELS[k] for k in keys if k in BOX_LABELS]


def inversion_exam(
    records: Iterable[dict[str, Any]],
    *,
    scansion_prior: Optional[dict[str, Any]] = None,
    max_queries: int = 40,
) -> dict[str, Any]:
    """
    Which other line shares this unusual foot? Gold is desk substitutions.
    Predicted maps may sit in the pool; they are not gold.
    """
    recs = list(records)
    lines = [r for r in recs if r.get("record_type") == "line"]
    by_poem: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ln in lines:
        by_poem[str(ln.get("poem_id") or "untitled")].append(ln)

    queries = 0
    hits = 0
    n_no_peer = 0
    n_guessed_pool = 0
    by_type: dict[str, list[int]] = defaultdict(lambda: [0, 0])

    for poem, pool in by_poem.items():
        scanned = [ln for ln in pool if gold_feet(ln)]
        for seed in scanned:
            if queries >= max_queries:
                break
            gold_breaks = _breaks_from_feet(gold_feet(seed))
            if not gold_breaks:
                continue
            peers = []
            for cand in pool:
                if cand is seed:
                    continue
                cb = _breaks_from_feet(gold_feet(cand))
                if any(cb.get(p) == t for p, t in gold_breaks.items()):
                    peers.append(str(cand.get("id") or ""))
            if not peers:
                n_no_peer += 1
                continue
            seed_tape = line_tape(seed, scansion_prior=scansion_prior)
            scored: list[tuple[float, str, bool]] = []
            for cand in pool:
                cid = str(cand.get("id") or "")
                if cid == str(seed.get("id") or ""):
                    continue
                ct = line_tape(cand, scansion_prior=scansion_prior)
                if ct.get("guessed"):
                    n_guessed_pool += 1
                ov = tape_overlap(seed_tape, ct)
                scored.append((float(ov.get("inversion") or 0.0), cid, cid in peers))
            if not scored:
                continue
            scored.sort(key=lambda t: t[0], reverse=True)
            queries += 1
            top_id = scored[0][1]
            ok = top_id in peers
            if ok:
                hits += 1
            for t in gold_breaks.values():
                row = by_type[t or "other"]
                row[1] += 1
                if ok:
                    row[0] += 1

    if not queries:
        return {
            "available": False,
            "note": "No desk substitutions with a same-poem peer that shares the unusual foot.",
            "n_no_peer": n_no_peer,
        }
    rate = hits / queries
    if rate >= 0.45:
        verdict = (
            "Shared unusual feet find each other more often than chance in this file. "
            "That is the rhythm exam, not the couplet exam."
        )
    else:
        verdict = (
            "Shared-variation retrieval is still weak — the unusual feet are rare "
            "or the guessed maps on unmarked lines are not yet lining up with the desk."
        )
    return {
        "available": True,
        "n_queries": queries,
        "partner_first": round(rate, 4),
        "n_no_peer": n_no_peer,
        "n_guessed_seen": n_guessed_pool,
        "by_type": {
            k: {"partner_first": round(h / n, 4) if n else None, "n": n}
            for k, (h, n) in sorted(by_type.items())
            if n
        },
        "verdict": verdict,
        "note": (
            "Gold is a desk-marked substitution shared with another scanned line "
            "in the same poem. Unmarked lines may show a guessed map; that guess "
            "is not gold."
        ),
    }


def intensity_exam(
    records: Iterable[dict[str, Any]],
    *,
    max_queries: int = 40,
) -> dict[str, Any]:
    """Inventory of desk intensity marks, plus shared-crest among nuance flags."""
    recs = list(records)
    lines = [r for r in recs if r.get("record_type") == "line"]
    by_poem: dict[str, list[dict[str, Any]]] = defaultdict(list)
    tapes: dict[str, dict[str, Any]] = {}
    counts = {
        "rising": 0,
        "falling": 0,
        "arch": 0,
        "punctuated": 0,
        "carries": 0,
        "chime_crest": 0,
    }
    nuance_seeds: list[tuple[str, str, set[str]]] = []
    n_marked = 0
    for ln in lines:
        pid = str(ln.get("poem_id") or "untitled")
        lid = str(ln.get("id") or "")
        if not lid:
            continue
        by_poem[pid].append(ln)
        tape = line_tape(ln)
        tapes[lid] = tape
        flags = set(tape.get("contour_flags") or [])
        if not flags:
            continue
        n_marked += 1
        for key in counts:
            if key in flags:
                counts[key] += 1
        nuance = flags & NUANCE_FLAGS
        if nuance:
            nuance_seeds.append((pid, lid, nuance))

    n_lines = len(lines)
    if n_marked <= 0:
        return {
            "available": False,
            "n_lines": n_lines,
            "n_marked": 0,
            "note": "No rising / falling / arch / shout / carries marks.",
        }

    queries = 0
    hits = 0
    n_no_peer = 0
    for poem, lid, nuance in nuance_seeds:
        if queries >= max_queries:
            break
        pool = by_poem.get(poem) or []
        peers = []
        for cand in pool:
            cid = str(cand.get("id") or "")
            if cid == lid:
                continue
            cf = set((tapes.get(cid) or line_tape(cand)).get("contour_flags") or [])
            if cf & nuance:
                peers.append(cid)
        if not peers:
            n_no_peer += 1
            continue
        seed_tape = tapes.get(lid)
        if not seed_tape:
            continue
        scored: list[tuple[float, str]] = []
        for cand in pool:
            cid = str(cand.get("id") or "")
            if cid == lid:
                continue
            ct = tapes.get(cid) or line_tape(cand)
            ov = tape_overlap(seed_tape, ct)
            scored.append((float(ov.get("contour") or 0.0), cid))
        if not scored:
            continue
        scored.sort(key=lambda t: t[0], reverse=True)
        queries += 1
        if scored[0][1] in peers:
            hits += 1

    partner_first = round(hits / queries, 4) if queries else None
    return {
        "available": True,
        "n_lines": n_lines,
        "n_marked": n_marked,
        "rising": counts["rising"],
        "falling": counts["falling"],
        "arch": counts["arch"],
        "punctuated": counts["punctuated"],
        "carries": counts["carries"],
        "chime_crest": counts["chime_crest"],
        "n_nuance": len(nuance_seeds),
        "n_queries": queries,
        "partner_first": partner_first,
        "n_no_peer": n_no_peer,
        "note": (
            "Inventory is desk intensity. Shared crest ranks other lines in "
            "the same poem by nuance flags (not last-word chime)."
        ),
    }
