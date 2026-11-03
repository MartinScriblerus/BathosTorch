"""
Named rhyme kinds for Scansion Desk, plus a propose-then-write backfill.

Do not overwrite corpus.jsonl in place. Propose first; apply writes a new file.
CMU is modern American — period eye rhymes (wind/mind, love/prove) are guesses,
stored with confidence, not treated as gold.

Desk link `type` values
-----------------------
  end_rhyme         perfect (usually masculine) end chime
  feminine_rhyme    double ending: stressed + unstressed (motion / ocean)
  semi_rhyme        one extra unstressed syllable on one partner (end / ending)
  slant_rhyme       near rhyme: shared vowel or shared coda, not a full rhyme
  eye_rhyme         spelling looks like a rhyme; CMU does not
  identical_rhyme   same word, or same full last-word phones (light / light, sea / see)

Line phenomenon
---------------
  feminine_ending   extra unstressed syllable after the last ictus
                    (hypercatalexis; the same fact as a hypermetric last foot)

Backfill never invents pairs. It only refines existing end_rhyme / rhyme links
and tags feminine_ending on lines whose last gold foot is already hypermetric.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Optional

_WORD = re.compile(r"[A-Za-z']+")
_VOWEL = re.compile(r"^[AEIOU]")

REFINEABLE_TYPES = {"end_rhyme", "rhyme"}
KIND_TYPES = {
    "eye_rhyme",
    "identical_rhyme",
    "slant_rhyme",
    "feminine_rhyme",
    "semi_rhyme",
}
END_RHYME_FAMILY = REFINEABLE_TYPES | KIND_TYPES

SOUND_LINK_TYPES_RHYME = END_RHYME_FAMILY | {"echo"}
SOUND_LINK_TYPES_INTERNAL = {"internal_rhyme"}
SOUND_LINK_TYPES_PARTIAL = {"assonance", "consonance", "alliteration"}
SOUND_LINK_TYPES = (
    SOUND_LINK_TYPES_RHYME | SOUND_LINK_TYPES_INTERNAL | SOUND_LINK_TYPES_PARTIAL
)

LINK_GROUP = {
    **{t: "rhyme" for t in SOUND_LINK_TYPES_RHYME},
    **{t: "internal" for t in SOUND_LINK_TYPES_INTERNAL},
    **{t: "partial" for t in SOUND_LINK_TYPES_PARTIAL},
}

FEMININE_ENDING = "feminine_ending"


def _norm_word(text: str) -> str:
    toks = _WORD.findall(text or "")
    if not toks:
        return ""
    return toks[-1].lower().replace("'", "")


def last_word(line: Mappingish) -> str:
    words = line.get("words") or []
    if words and isinstance(words[-1], dict):
        raw = _norm_word(str(words[-1].get("raw") or ""))
        if raw:
            return raw
    return _norm_word(str(line.get("text") or ""))


# Mappingish without importing Mapping in the signature repeatedly
Mappingish = Any


def _cmu_phones(word: str) -> Optional[str]:
    if not word:
        return None
    try:
        import pronouncing

        listed = pronouncing.phones_for_word(word.lower())
        if listed:
            return listed[0]
    except Exception:
        pass
    try:
        import prosody_analyzer

        return prosody_analyzer.phones_for_word_safe(word) or None
    except Exception:
        return None


def _rhyme_part(word: str) -> Optional[str]:
    try:
        import prosody_analyzer

        return prosody_analyzer.get_rhyme_phones(word)
    except Exception:
        phones = _cmu_phones(word)
        if not phones:
            return None
        parts = phones.split()
        for i in range(len(parts) - 1, -1, -1):
            if _VOWEL.match(parts[i]):
                return " ".join(parts[i:])
        return parts[-1] if parts else None


def _stresses(word: str) -> Optional[str]:
    try:
        import pronouncing

        listed = pronouncing.phones_for_word(word.lower())
        if listed:
            return pronouncing.stresses(listed[0])
    except Exception:
        pass
    return None


def _vowel_coda(rhyme: str) -> tuple[str, str]:
    toks = (rhyme or "").split()
    last_v = -1
    for i, tok in enumerate(toks):
        if _VOWEL.match(tok):
            last_v = i
    if last_v < 0:
        return "", " ".join(toks)
    vowel = re.sub(r"[0-9]", "", toks[last_v])
    coda = " ".join(toks[last_v + 1 :])
    return vowel, coda


def _visual_rhyme(a: str, b: str) -> bool:
    if not a or not b or a == b:
        return False
    for n in (4, 3):
        if len(a) >= n and len(b) >= n and a[-n:] == b[-n:]:
            if a[-n:] in {"ing"}:
                return False
            return True
    return False


def _phone_prefix(shorter: str, longer: str) -> bool:
    a, b = shorter.split(), longer.split()
    if not a or len(a) >= len(b):
        return False
    return b[: len(a)] == a


def classify_end_words(word_a: str, word_b: str) -> Optional[dict[str, str]]:
    """
    Name the rhyme kind of two end-words, or None to leave as end_rhyme.
    """
    a, b = _norm_word(word_a), _norm_word(word_b)
    if not a or not b:
        return None

    phones_a, phones_b = _cmu_phones(a), _cmu_phones(b)
    rhyme_a, rhyme_b = _rhyme_part(a), _rhyme_part(b)
    stress_a, stress_b = _stresses(a), _stresses(b)

    if a == b:
        return {
            "kind": "identical_rhyme",
            "confidence": "high",
            "reason": "same last word",
        }
    if phones_a and phones_b and phones_a == phones_b:
        return {
            "kind": "identical_rhyme",
            "confidence": "high",
            "reason": "homophone (full last-word phones match)",
        }

    if rhyme_a and rhyme_b and rhyme_a == rhyme_b:
        if (
            stress_a
            and stress_b
            and len(stress_a) >= 2
            and len(stress_b) >= 2
            and stress_a[-1] == "0"
            and stress_b[-1] == "0"
            and stress_a[-2] in "12"
            and stress_b[-2] in "12"
        ):
            return {
                "kind": "feminine_rhyme",
                "confidence": "high",
                "reason": "double ending: last two syllables chime, last unstressed",
            }
        return None

    if rhyme_a and rhyme_b:
        if _phone_prefix(rhyme_a, rhyme_b) or _phone_prefix(rhyme_b, rhyme_a):
            sa, sb = stress_a or "", stress_b or ""
            if abs(len(sa) - len(sb)) == 1 or abs(len(a) - len(b)) >= 2:
                return {
                    "kind": "semi_rhyme",
                    "confidence": "high",
                    "reason": "one partner has an extra unstressed syllable (end / ending)",
                }

    visual = _visual_rhyme(a, b)
    if visual and (not rhyme_a or not rhyme_b or rhyme_a != rhyme_b):
        return {
            "kind": "eye_rhyme",
            "confidence": "medium",
            "reason": "shared spelling; CMU rhyme phones differ (period pronunciation may still chime)",
        }

    if rhyme_a and rhyme_b:
        va, ca = _vowel_coda(rhyme_a)
        vb, cb = _vowel_coda(rhyme_b)
        vowel_hit = bool(va and va == vb)
        coda_hit = bool(ca and ca == cb)
        if vowel_hit ^ coda_hit:
            return {
                "kind": "slant_rhyme",
                "confidence": "medium",
                "reason": "shared vowel or shared coda, not a full rhyme",
            }

    return None


def line_has_hypermetric_end(line: Mappingish) -> bool:
    feet = [
        f
        for f in (line.get("feet") or [])
        if isinstance(f, dict) and not f.get("removed") and not f.get("synthetic")
    ]
    if not feet:
        return False
    last = feet[-1]
    if last.get("hypermetric"):
        return True
    return str(last.get("foot_type") or "").lower() == "hypermetric"


def _has_phenomenon(line: Mappingish, typ: str) -> bool:
    for ph in line.get("phenomena") or []:
        if str((ph or {}).get("type") or "").lower() == typ:
            return True
    return False


def propose_for_records(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    recs = list(records)
    by_id = {
        str(r.get("id")): r
        for r in recs
        if r.get("record_type") == "line" and r.get("id")
    }
    out: list[dict[str, Any]] = []
    for r in recs:
        if r.get("record_type") != "link":
            continue
        typ = str(r.get("type") or "").lower()
        if typ not in REFINEABLE_TYPES:
            continue
        spans = r.get("spans") or []
        if len(spans) < 2:
            continue
        a = by_id.get(str((spans[0] or {}).get("line_id") or ""))
        b = by_id.get(str((spans[1] or {}).get("line_id") or ""))
        if not a or not b:
            continue
        wa, wb = last_word(a), last_word(b)
        hit = classify_end_words(wa, wb)
        if not hit:
            continue
        out.append(
            {
                "link_id": r.get("id"),
                "from_type": typ,
                "to_type": hit["kind"],
                "confidence": hit["confidence"],
                "reason": hit["reason"],
                "words": [wa, wb],
                "poem_id": a.get("poem_id") or b.get("poem_id"),
            }
        )
    for r in recs:
        if r.get("record_type") != "line":
            continue
        if not line_has_hypermetric_end(r) or _has_phenomenon(r, FEMININE_ENDING):
            continue
        out.append(
            {
                "link_id": None,
                "line_id": r.get("id"),
                "from_type": None,
                "to_type": FEMININE_ENDING,
                "confidence": "high",
                "reason": "last gold foot is hypermetric",
                "words": [last_word(r)],
                "poem_id": r.get("poem_id"),
            }
        )
    return out


def summarize_proposals(proposals: list[dict[str, Any]]) -> dict[str, Any]:
    by_kind: Counter[str] = Counter()
    by_conf: Counter[str] = Counter()
    for p in proposals:
        by_kind[str(p.get("to_type") or "")] += 1
        by_conf[str(p.get("confidence") or "")] += 1
    return {
        "n": len(proposals),
        "by_kind": dict(by_kind),
        "by_confidence": dict(by_conf),
        "note": (
            "Proposal only. Original JSONL is unchanged until you apply to a new file. "
            "Eye/slant use modern CMU — check period pronunciation before treating as gold."
        ),
    }



def apply_to_records(
    records: Iterable[dict[str, Any]],
    *,
    high_only: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    recs = [dict(r) for r in records]
    by_id = {
        str(r.get("id")): r
        for r in recs
        if r.get("record_type") == "line" and r.get("id")
    }
    applied: Counter[str] = Counter()
    skipped = 0
    for r in recs:
        if r.get("record_type") != "link":
            continue
        typ = str(r.get("type") or "").lower()
        if typ not in REFINEABLE_TYPES:
            continue
        spans = r.get("spans") or []
        if len(spans) < 2:
            continue
        a = by_id.get(str((spans[0] or {}).get("line_id") or ""))
        b = by_id.get(str((spans[1] or {}).get("line_id") or ""))
        if not a or not b:
            continue
        hit = classify_end_words(last_word(a), last_word(b))
        if not hit:
            skipped += 1
            continue
        if high_only and hit["confidence"] != "high":
            skipped += 1
            continue
        r["type_was"] = r.get("type")
        r["type"] = hit["kind"]
        r["rhyme_kind_source"] = "cmu_backfill"
        r["rhyme_kind_confidence"] = hit["confidence"]
        detail = dict(r.get("detail") or {}) if isinstance(r.get("detail"), dict) else {}
        detail["rhyme_kind_reason"] = hit["reason"]
        r["detail"] = detail
        applied[hit["kind"]] += 1

    ending_n = 0
    for r in recs:
        if r.get("record_type") != "line":
            continue
        if not line_has_hypermetric_end(r) or _has_phenomenon(r, FEMININE_ENDING):
            continue
        phen = list(r.get("phenomena") or [])
        n_syl = 0
        for w in r.get("words") or []:
            if isinstance(w, dict):
                n_syl += len(w.get("syllables") or [])
        phen.append(
            {
                "type": FEMININE_ENDING,
                "positions": [n_syl] if n_syl else [],
                "detail": {"note": "extra unstressed syllable after last ictus"},
            }
        )
        r["phenomena"] = phen
        ending_n += 1
        applied[FEMININE_ENDING] += 1

    summary = {
        "applied": dict(applied),
        "n_applied": sum(applied.values()),
        "n_left_as_end_rhyme": skipped,
        "n_feminine_ending": ending_n,
        "high_only": high_only,
        "note": (
            "New file. Original type is in type_was. "
            "Load this JSONL on the scansion desk to correct guesses."
        ),
    }
    return recs, summary


def records_to_jsonl(records: Iterable[dict[str, Any]]) -> str:
    lines = [json.dumps(r, ensure_ascii=False) for r in records]
    return "\n".join(lines) + ("\n" if lines else "")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            out.append(json.loads(raw))
        except json.JSONDecodeError:
            continue
    return out


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(
        description=(
            "Propose or apply named rhyme kinds on a Scansion Desk JSONL. "
            "Never overwrites the input unless you pass --in-place."
        )
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_prop = sub.add_parser("propose", help="Print a count of what CMU would rename")
    p_prop.add_argument("src", type=Path)

    p_app = sub.add_parser("apply", help="Write a new JSONL with renamed kinds")
    p_app.add_argument("src", type=Path)
    p_app.add_argument("-o", "--out", type=Path, default=None)
    p_app.add_argument(
        "--high-only",
        action="store_true",
        help="Skip eye/slant (medium confidence, modern CMU)",
    )
    p_app.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite src (writes src.bak first)",
    )

    args = p.parse_args(argv)
    recs = _read_jsonl(args.src)
    if args.cmd == "propose":
        proposals = propose_for_records(recs)
        print(json.dumps(summarize_proposals(proposals), indent=2))
        for row in proposals[:40]:
            words = " / ".join(row.get("words") or [])
            print(
                f"  {row.get('to_type'):16} {row.get('confidence'):6}  "
                f"{words:24}  {row.get('reason')}"
            )
        if len(proposals) > 40:
            print(f"  … {len(proposals) - 40} more")
        return 0

    dest = args.out
    if args.in_place:
        bak = args.src.with_suffix(args.src.suffix + ".bak")
        bak.write_text(args.src.read_text(encoding="utf-8"), encoding="utf-8")
        dest = args.src
    elif dest is None:
        dest = args.src.with_name(args.src.stem + ".kinds.jsonl")
    new_recs, summary = apply_to_records(recs, high_only=bool(args.high_only))
    dest.write_text(records_to_jsonl(new_recs), encoding="utf-8")
    summary["out"] = str(dest)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
