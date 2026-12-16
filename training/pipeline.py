"""
JSONL → training pipeline (local, free).

==========================================================================
STEP MAP — keep this order; each step is a separate script or UI action.
==========================================================================

0. CREATE DATASET  (UI: Train → Create Dataset → ScansionDesk)
   Export human-reviewed prosody as JSONL (lines + links + figures).
   Fields that matter for Sound:
     - line.text, words[].syllables, contour, feet, meter
     - phenomena (caesura, assonance, consonance, …)
     - link records: end_rhyme / feminine_rhyme / semi_rhyme / slant_rhyme /
       eye_rhyme / identical_rhyme / echo / assonance / consonance / enjambment
     Optional backfill (new file, originals untouched):
       python -m training.rhyme_kinds propose corpus.jsonl
       python -m training.rhyme_kinds apply corpus.jsonl -o corpus.kinds.jsonl
   Sense pairs are NOT invented here. Sense training comes from Ask↔held
   line logs later (or hand-curated motif↔line JSONL). Do not ask an LLM
   to label this file — that contaminates gold prosody.

  1. ANNOTATE PHONES  (CLI)
   python annotate_prosody.py corpus.jsonl corpus.annotated.jsonl
   Adds computed_phonemes / oov_words. Never overwrites hand feet/phonemes.

2. BUILD TRAINING PAIRS  (this module)
   python -m training.pipeline build corpus.annotated.jsonl --out training/out/
   Writes:
     sound_pairs.jsonl   — positive/negative phonetic pairs from links
     sense_pairs.jsonl   — empty stub unless you pass --sense-asks
     axes.json           — semiotic-square axis definitions for the UI

2b. LINE SCANSION EXAM  (training/scansion.py — Calibrate Try quiz / Save mix)
   Desk feet (including unpaired lines) vs CMU-predicted feet.
   Place-conditioned variation P(foot | position, form): couplet works vs blank.
   Stressed-syllable assonance/consonance vs substitutions.
   Kinship: same work first, other couplet works second, blank only tangentially.
   Does not train MiniLM. Does not replace Sound@k.

3. CALIBRATE SOUND  (UI: Train → Calibrate Sound; local)
   Reweight rhyme / partial_phone / meter from labeled pairs → active_round.json.
   Optional later: fit a tiny ranker on sound_pairs — still calibration, not MiniLM FT.
   Sense Ask stays stock MiniLM unless you add human Ask↔line pairs offline.

4. EXPOSE IN RESEARCH UI
    Active round weights are read on Train smoke-tests. Research Explore sound
    keeps the legacy poetic scorer unless the request passes sound_weights.
   Manual sliders on Calibrate Sound can push a blend into active_round.

5. OLLAMA (optional, zero pollution)
   Used ONLY as a live HUD on Not-followed glances: suggest motifs to try.
   Suggestions never write into JSONL, pairs, or Postgres labels.

Optional later — audio ML as a *soft* Sound layer:
   Speech/ASR phone embeddings (e.g. from public spoken corpora) can sit
   beside CMU + ScansionDesk gold. Treat as an opt-in axis
   (`sound_audio_soft`), never as the primary label source — Augustan
   scansion is symbolic; raw audio distributions are a different domain.

==========================================================================
Semiotic square (Greimas) as training axes — quantified, not mystical
==========================================================================

For a motif M (e.g. "Art"):
  S1   similar      — lines near M          (relation=similar)
  S2   contrary     — lines near opposite   (relation=opposite)
  ~S1  contradictory — orthogonal / neither (relation=orthogonal)
  ~S2  complementary — optional later

Sound links supply a *second* square on the phonetic plane:
  rhyme ≈ identity of ending phones
  assonance / consonance ≈ partial phone identity
  meter match ≈ rhythmic homology without phone identity

Higher-dimensional correlation = combine Sense axis × Sound axis
(e.g. contrary sense + identical rhyme) as a tunable research mode.

Conceptual map of operators / pathfinding:
  training/dual_space.py  — MiniLM × CMU composition policy (do not fuse early).

==========================================================================
TWO FINE-TUNE SPECIALTIES (separate heads / runs — do not joint-opt by default)
==========================================================================

  A. Prosody generalist — ScansionDesk sound_pairs; windows inside couplets.
  B. Comparative matcher — author / oeuvre / *work* affinity & distance.

     Comparative pairs may be cross-author (Pope↔Donne, Pope↔Milton,
     Pope↔Addison) *or* intra-author work slices (Pope work A ≷ Pope work B,
     e.g. Rape of the Lock vs Essay on Criticism). Same contrastive recipe:
     graded likeness + hard negatives. Do not bake this into the prosody
     generalist loss.

Inference stays gated (researcher axes / named comparative mode). Product
also keeps a *plain search* path: open site → type an Ask → browse hits
without opening Train or Echo lens toggles.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from training.rhyme_kinds import (
    SOUND_LINK_TYPES_INTERNAL,
    SOUND_LINK_TYPES_PARTIAL,
    SOUND_LINK_TYPES_RHYME,
)


# Axis ids shared by dual_space / research helper (Sense relations live on Ask).
SEMIOTIC_AXES = [
    {
        "id": "s1_similar",
        "label": "S1 · Similar",
        "channel": "sense",
        "relation": "similar",
        "note": "Lines near the motif in MiniLM space.",
    },
    {
        "id": "s2_contrary",
        "label": "S2 · Contrary",
        "channel": "sense",
        "relation": "opposite",
        "note": "Lines near the semiotic opposite of the motif.",
    },
    {
        "id": "not_s1_orthogonal",
        "label": "~S1 · Contradictory / orthogonal",
        "channel": "sense",
        "relation": "orthogonal",
        "note": "Neither M nor ¬M — the square's fourth corner.",
    },
    {
        "id": "sound_rhyme",
        "label": "Sound · Rhyme / echo",
        "channel": "sound",
        "feature": "rhyme",
        "note": "From ScansionDesk end-rhyme / feminine / semi / slant / eye / identical / echo links.",
    },
    {
        "id": "sound_internal",
        "label": "Sound · Internal rhyme",
        "channel": "sound",
        "feature": "internal_rhyme",
        "note": "Mid-line chime. Not last-word vs last-word.",
    },
    {
        "id": "sound_partial",
        "label": "Sound · Assonance / consonance",
        "channel": "sound",
        "feature": "partial_phone",
        "note": "Partial phone identity — not full rhyme.",
    },
    {
        "id": "sound_meter",
        "label": "Sound · Meter / stress homology",
        "channel": "sound",
        "feature": "meter",
        "note": "Shared unusual beat (substitution / broken iambs). Same default meter is 0.",
    },
    {
        "id": "sound_audio_soft",
        "label": "Sound · Audio soft layer (optional)",
        "channel": "sound",
        "feature": "audio_embedding",
        "note": (
            "Supplementary only: phone/speech embeddings from audio ML corpora. "
            "Never replace ScansionDesk gold; default off to avoid diluting verse labels."
        ),
    },
]


def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            try:
                yield json.loads(raw)
            except json.JSONDecodeError:
                continue


def _index_lines(records: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for r in records:
        if r.get("record_type") != "line":
            continue
        lid = str(r.get("id") or "")
        if lid:
            out[lid] = r
    return out


def _caesura_positions(row: Mapping[str, Any]) -> set[int]:
    out: set[int] = set()
    for c in row.get("caesura") or []:
        if isinstance(c, Mapping) and c.get("after") is not None:
            try:
                out.add(int(c["after"]))
            except (TypeError, ValueError):
                continue
    for p in row.get("phenomena") or []:
        if not isinstance(p, Mapping) or str(p.get("type") or "") != "caesura":
            continue
        for pos in p.get("positions") or []:
            try:
                out.add(int(pos))
            except (TypeError, ValueError):
                continue
    return out


def _substitution_positions(row: Mapping[str, Any]) -> set[int]:
    out: set[int] = set()
    for f in row.get("feet") or []:
        if not isinstance(f, Mapping) or not f.get("substitution"):
            continue
        try:
            pos = int(f.get("position") or 0)
        except (TypeError, ValueError):
            continue
        if pos > 0:
            out.add(pos)
    return out


def build_sound_pairs(
    records: list[dict[str, Any]],
    *,
    with_rhythm_pairs: bool = False,
) -> list[dict[str, Any]]:
    """
    Sound pairs from desk links, plus adjacent CMU end-rhymes on poems
    that already have a human rhyme/echo mark (so unmarked couplets count).

    Enjambment is not a chime label by default. Pass ``with_rhythm_pairs=True``
    to emit meter-slice positives from enjambment links and shared desk
    substitutions / non-level contours / caesuras (Line Tape rhythm gold).
    """
    import prosody_analyzer

    lines = _index_lines(records)
    by_poem: dict[str, list[str]] = defaultdict(list)
    for lid, row in lines.items():
        by_poem[str(row.get("poem_id") or "untitled")].append(lid)

    # Desk stores run-on as link rows; stamp the opening line for Line Tape.
    enjamb_from: set[str] = set()
    for r in records:
        if r.get("record_type") != "link":
            continue
        if "enjamb" not in str(r.get("type") or "").lower():
            continue
        spans = r.get("spans") or []
        if not spans:
            continue
        lid = str((spans[0] or {}).get("line_id") or "")
        if lid and lid in lines:
            enjamb_from.add(lid)
            lines[lid] = {**lines[lid], "enjambment": True}

    def _side(lid: str) -> dict:
        row = lines[lid]
        out = {
            "id": lid,
            "text": row.get("text"),
            "poem_id": row.get("poem_id"),
            "meter": row.get("meter"),
            "feet": row.get("feet"),
            "stress_notation": row.get("stress_notation"),
            "contour": row.get("contour") or row.get("line_contour"),
            "phenomena": row.get("phenomena") or [],
            "kind": row.get("kind") or "verse",
        }
        if row.get("caesura"):
            out["caesura"] = row.get("caesura")
        if row.get("enjambment") or row.get("enjambed") or lid in enjamb_from:
            out["enjambment"] = True
        return out

    sound_linked: set[tuple[str, str]] = set()
    rhyme_poems: set[str] = set()
    pairs: list[dict[str, Any]] = []

    for r in records:
        if r.get("record_type") != "link":
            continue
        spans = r.get("spans") or []
        if len(spans) < 2:
            continue
        a = str((spans[0] or {}).get("line_id") or "")
        b = str((spans[1] or {}).get("line_id") or "")
        if not a or not b or a not in lines or b not in lines:
            continue
        ltype = str(r.get("type") or "").lower()
        if "enjamb" in ltype:
            if not with_rhythm_pairs:
                continue
            feature = "meter"
            axis = "sound_meter"
        elif ltype in SOUND_LINK_TYPES_INTERNAL:
            feature = "internal_rhyme"
            axis = "sound_internal"
        elif ltype in SOUND_LINK_TYPES_RHYME:
            feature = "rhyme"
            axis = "sound_rhyme"
        elif ltype in SOUND_LINK_TYPES_PARTIAL:
            feature = "partial_phone"
            axis = "sound_partial"
        else:
            feature = "rhyme"
            axis = "sound_rhyme"
        key = tuple(sorted((a, b)))
        sound_linked.add(key)
        if feature == "rhyme":
            rhyme_poems.add(str(lines[a].get("poem_id") or lines[b].get("poem_id") or ""))
        pairs.append(
            {
                "pair_type": "positive",
                "channel": "sound",
                "feature": feature,
                "link_type": ltype,
                "poem_id": lines[a].get("poem_id") or lines[b].get("poem_id"),
                "a": _side(a),
                "b": _side(b),
                "axis": axis,
            }
        )

    # Unmarked couplets: next-line CMU end-rhyme, only on poems you already
    # marked as rhymed (Pope / Addison), not blank verse.
    for lid, row in lines.items():
        poem = str(row.get("poem_id") or "")
        if poem not in rhyme_poems:
            continue
        nxt = str(row.get("next_line_id") or "")
        if not nxt or nxt not in lines:
            continue
        key = tuple(sorted((lid, nxt)))
        if key in sound_linked:
            continue
        t1 = str(row.get("text") or "")
        t2 = str(lines[nxt].get("text") or "")
        if not t1.strip() or not t2.strip():
            continue
        if not prosody_analyzer.lines_rhyme(t1, t2):
            continue
        sound_linked.add(key)
        pairs.append(
            {
                "pair_type": "positive",
                "channel": "sound",
                "feature": "rhyme",
                "link_type": "adjacent_end_rhyme",
                "poem_id": poem,
                "a": _side(lid),
                "b": _side(nxt),
                "axis": "sound_rhyme",
            }
        )

    if with_rhythm_pairs:
        # Desk Line Tape matches that were never link rows: shared unusual
        # feet, shared non-level contour, shared caesura (near neighbors).
        for poem_id, ids in by_poem.items():
            ordered = sorted(ids)
            for i, a in enumerate(ordered):
                asubs = _substitution_positions(lines[a])
                acaes = _caesura_positions(lines[a])
                aval = str((lines[a].get("contour") or {}).get("value") or "level")
                for b in ordered[i + 1 : i + 4]:
                    key = tuple(sorted((a, b)))
                    if key in sound_linked:
                        continue
                    link_type = None
                    bsubs = _substitution_positions(lines[b])
                    if asubs and bsubs and (asubs & bsubs):
                        link_type = "shared_break"
                    else:
                        bcaes = _caesura_positions(lines[b])
                        if acaes and bcaes and (acaes & bcaes):
                            link_type = "shared_caesura"
                        else:
                            bval = str(
                                (lines[b].get("contour") or {}).get("value") or "level"
                            )
                            if (
                                aval
                                and bval
                                and aval != "level"
                                and aval == bval
                            ):
                                link_type = "shared_contour"
                    if not link_type:
                        continue
                    sound_linked.add(key)
                    pairs.append(
                        {
                            "pair_type": "positive",
                            "channel": "sound",
                            "feature": "meter",
                            "link_type": link_type,
                            "poem_id": poem_id,
                            "a": _side(a),
                            "b": _side(b),
                            "axis": "sound_meter",
                        }
                    )

    for poem_id, ids in by_poem.items():
        for i, a in enumerate(ids):
            for b in ids[i + 1 : i + 4]:
                key = tuple(sorted((a, b)))
                if key in sound_linked:
                    continue
                ma = str(lines[a].get("meter") or "")
                mb = str(lines[b].get("meter") or "")
                pairs.append(
                    {
                        "pair_type": "hard_negative",
                        "channel": "sound",
                        "feature": "meter" if ma and ma == mb else "unrelated",
                        "poem_id": poem_id,
                        "a": _side(a),
                        "b": _side(b),
                        "axis": "sound_meter",
                    }
                )
    return pairs


def build_sense_pairs_from_asks(path: Path | None) -> list[dict[str, Any]]:
    """
    Step 2b — Sense pairs from Ask logs (optional).

    Expected JSONL rows:
      {"motif": "...", "line_text": "...", "relation": "similar"|"opposite"|"orthogonal",
       "corpus": "primary"|"external", "work": "...", "author": "..."}
    Do NOT generate these with Ollama. Human Ask sessions or hand curation only.
    """
    if not path or not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for r in _iter_jsonl(path):
        motif = str(r.get("motif") or r.get("ask") or "").strip()
        line = str(r.get("line_text") or r.get("text") or "").strip()
        relation = str(r.get("relation") or "similar").lower()
        if not motif or not line:
            continue
        axis = {
            "similar": "s1_similar",
            "opposite": "s2_contrary",
            "orthogonal": "not_s1_orthogonal",
        }.get(relation, "s1_similar")
        pair_type = str(r.get("pair_type") or "positive").lower()
        if pair_type not in {"positive", "negative"}:
            pair_type = "positive"
        out.append(
            {
                "pair_type": pair_type,
                "channel": "sense",
                "relation": relation,
                "axis": axis,
                "motif": motif,
                "line_text": line,
                "work": r.get("work") or r.get("work_title"),
                "author": r.get("author"),
                "corpus": str(r.get("corpus") or "primary").strip() or "primary",
                "table": r.get("table"),
                "id": r.get("id"),
            }
        )
    return out


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_build(
    corpus: Path,
    out_dir: Path,
    sense_asks: Path | None = None,
    *,
    with_rhythm_pairs: bool = False,
) -> dict[str, Any]:
    """CLI Step 2 — materialize pair files + axis catalog."""
    records = list(_iter_jsonl(corpus))
    sound = build_sound_pairs(records, with_rhythm_pairs=with_rhythm_pairs)
    sense = build_sense_pairs_from_asks(sense_asks)
    # Also pull Sense stubs embedded in ScansionDesk exports (record_type=sense_pair).
    for r in records:
        if str(r.get("record_type") or "") != "sense_pair":
            continue
        motif = str(r.get("motif") or r.get("ask") or "").strip()
        line = str(r.get("line_text") or r.get("text") or "").strip()
        if not motif or not line:
            continue
        relation = str(r.get("relation") or "similar").lower()
        sense.append(
            {
                "pair_type": str(r.get("pair_type") or "positive"),
                "channel": "sense",
                "relation": relation,
                "axis": {
                    "similar": "s1_similar",
                    "opposite": "s2_contrary",
                    "orthogonal": "not_s1_orthogonal",
                }.get(relation, "s1_similar"),
                "motif": motif,
                "line_text": line,
                "work": r.get("work") or r.get("poem_id"),
                "author": r.get("author"),
                "corpus": str(r.get("corpus") or "external").strip() or "external",
                "table": r.get("table"),
                "id": r.get("id") or r.get("line_id"),
            }
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "sound_pairs.jsonl", sound)
    write_jsonl(out_dir / "sense_pairs.jsonl", sense)
    axes_path = out_dir / "axes.json"
    axes_path.write_text(json.dumps(SEMIOTIC_AXES, indent=2), encoding="utf-8")
    summary = {
        "corpus": str(corpus),
        "lines": sum(1 for r in records if r.get("record_type") == "line"),
        "links": sum(1 for r in records if r.get("record_type") == "link"),
        "sound_pairs": len(sound),
        "sense_pairs": len(sense),
        "out": str(out_dir),
        "next": (
            "Calibrate Sound weights on sound_pairs.jsonl, or fine-tune MiniLM "
            "only if sense_pairs.jsonl is non-empty and human-curated."
        ),
    }
    (out_dir / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="ScriblerBot JSONL → training pairs")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="Step 2: build sound/sense pair JSONL + axes.json")
    b.add_argument("corpus", type=Path, help="ScansionDesk export (.jsonl), ideally after annotate_prosody.py")
    b.add_argument("--out", type=Path, default=Path("training/out"))
    b.add_argument(
        "--sense-asks",
        type=Path,
        default=None,
        help="Optional human Ask↔line JSONL (never LLM-labeled)",
    )
    b.add_argument(
        "--with-rhythm-pairs",
        action="store_true",
        help=(
            "Also emit meter-slice positives from enjambment links and shared "
            "desk substitutions / caesuras / non-level contours"
        ),
    )

    s = sub.add_parser("axes", help="Print semiotic / sound axis catalog as JSON")

    args = p.parse_args(argv)
    if args.cmd == "axes":
        print(json.dumps(SEMIOTIC_AXES, indent=2))
        return 0
    if args.cmd == "build":
        summary = run_build(
            args.corpus,
            args.out,
            args.sense_asks,
            with_rhythm_pairs=bool(args.with_rhythm_pairs),
        )
        print(json.dumps(summary, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
