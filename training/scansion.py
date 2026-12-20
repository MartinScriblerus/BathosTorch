"""
Line scansion from ScansionDesk encodings.

Expected feet come from the marked meter (iambic pentameter → iambs).
Word-level variation is a CMU stress disagreement with that template,
accepted only where the desk actually marked that foot type at that
place — or followed CMU more often than not. That predictor is what
unique_rhythm uses. MiniLM is not in this job.
"""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from functools import lru_cache
from typing import Any, Iterable, Mapping, Optional

from training.rhyme_kinds import (
    SOUND_LINK_TYPES_INTERNAL as SOUND_INTERNAL,
    SOUND_LINK_TYPES_PARTIAL as SOUND_PARTIAL,
    SOUND_LINK_TYPES_RHYME as SOUND_RHYME,
)

FOOT_BITS = {
    2: {"01": "iamb", "10": "trochee", "11": "spondee", "00": "pyrrhic"},
    3: {
        "001": "anapest",
        "100": "dactyl",
        "010": "amphibrach",
        "111": "molossus",
        "000": "tribrach",
    },
}
METER_TO_FOOT = {
    "iambic": "iamb",
    "iamb": "iamb",
    "trochaic": "trochee",
    "trochee": "trochee",
    "anapestic": "anapest",
    "anapest": "anapest",
    "dactylic": "dactyl",
    "dactyl": "dactyl",
}
FOOT_SIZE = {"iamb": 2, "trochee": 2, "anapest": 3, "dactyl": 3}
_NOT_SUB = {"irregular", "catalectic", "hypermetric", ""}
# Desk substitution floors in this archive sit around 5–12% by foot.
PLACE_MIN = 0.05
FOLLOW_MIN = 0.4
FOLLOW_N = 3

_VOWEL_TOK = re.compile(r"^([A-Z]+)([012])$")


def _link_type(row: dict[str, Any]) -> str:
    return str(row.get("type") or "").lower()


def _lines(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in records if r.get("record_type") == "line"]


def _links(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in records if r.get("record_type") == "link"]


def _poem_id(row: dict[str, Any]) -> str:
    return str(row.get("poem_id") or "untitled")


def dominant_foot(meter: Any, feet: Optional[list] = None) -> str:
    named = METER_TO_FOOT.get(str(meter or "").strip().lower())
    if named:
        return named
    types = [
        str(f.get("foot_type") or "")
        for f in (feet or [])
        if isinstance(f, dict) and not f.get("substitution") and f.get("foot_type")
    ]
    if types:
        return Counter(types).most_common(1)[0][0]
    return "iamb"


def gold_feet(line: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for f in line.get("feet") or []:
        if not isinstance(f, dict) or f.get("removed") or f.get("synthetic"):
            continue
        pos = int(f.get("position") or 0) or (len(out) + 1)
        ftype = str(f.get("foot_type") or "irregular")
        out.append(
            {
                "position": pos,
                "foot_type": ftype,
                "substitution": bool(f.get("substitution")),
            }
        )
    return out


def _stress_bits(stress: list[int]) -> str:
    return "".join("1" if int(s) > 0 else "0" for s in stress)


def predict_feet_from_stress(
    stress: list[int],
    *,
    dominant: str = "iamb",
    prior_by_pos: Optional[dict[int, dict[str, float]]] = None,
) -> list[dict[str, Any]]:
    """Chunk CMU/lexical stress into named feet (dictionary as scanner)."""
    del prior_by_pos  # live overlay is template-first in overlay_meter_template
    size = FOOT_SIZE.get(dominant, 2)
    table = FOOT_BITS.get(size) or FOOT_BITS[2]
    bits = _stress_bits(stress)
    feet: list[dict[str, Any]] = []
    i = 0
    pos = 1
    while i < len(bits):
        chunk = bits[i : i + size]
        if len(chunk) < size:
            ftype = "irregular"
        else:
            ftype = table.get(chunk, "irregular")
        feet.append(
            {
                "position": pos,
                "foot_type": ftype,
                "substitution": (
                    ftype != dominant and ftype not in _NOT_SUB
                ),
            }
        )
        i += size
        pos += 1
    return feet


def predict_feet_for_line(
    line: dict[str, Any],
    *,
    dominant: Optional[str] = None,
    prior_by_pos: Optional[dict[int, dict[str, float]]] = None,
    follow_by_pos: Optional[dict[int, dict[str, Any]]] = None,
    raw_cmu: bool = False,
) -> list[dict[str, Any]]:
    import prosody_analyzer

    dom = dominant or dominant_foot(line.get("meter"), line.get("feet"))
    text = str(line.get("text") or "")
    stress = prosody_analyzer.get_stress_pattern(text)
    cmu = predict_feet_from_stress(stress, dominant=dom)
    if raw_cmu:
        return cmu
    return overlay_meter_template(
        cmu,
        dominant=dom,
        place_by_pos=prior_by_pos,
        follow_by_pos=follow_by_pos,
    )


def classify_poem_forms(records: Iterable[dict[str, Any]]) -> dict[str, str]:
    """couplet | blank | mixed — from desk marks, not author names."""
    recs = list(records)
    lines = _lines(recs)
    links = _links(recs)
    by_id = {str(ln.get("id")): ln for ln in lines if ln.get("id")}
    by_poem: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ln in lines:
        by_poem[_poem_id(ln)].append(ln)
    rhyme_poems: set[str] = set()
    enjamb_n: dict[str, int] = defaultdict(int)
    rhyme_n: dict[str, int] = defaultdict(int)
    for lk in links:
        lt = _link_type(lk)
        spans = lk.get("spans") or []
        poems = {
            _poem_id(by_id[lid])
            for s in spans
            if (lid := str((s or {}).get("line_id") or "")) in by_id
        }
        if not poems:
            continue
        for poem in poems:
            if lt in SOUND_RHYME:
                rhyme_n[poem] += 1
                rhyme_poems.add(poem)
            if "enjamb" in lt:
                enjamb_n[poem] += 1
    forms: dict[str, str] = {}
    for poem, rows in by_poem.items():
        n = max(1, len(rows))
        rr = rhyme_n[poem] / n
        er = enjamb_n[poem] / n
        if poem in rhyme_poems or rr >= 0.06:
            forms[poem] = "couplet"
        elif er >= 0.12 and rr < 0.04:
            forms[poem] = "blank"
        else:
            forms[poem] = "mixed"
    return forms


def _by_poem_lines(records: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ln in _lines(records):
        out[_poem_id(ln)].append(ln)
    return out


def variation_prior(
    records: Iterable[dict[str, Any]],
    forms: dict[str, str],
    *,
    holdout_poem: Optional[str] = None,
) -> dict[str, dict[int, dict[str, float]]]:
    """P(foot_type | position, form) from desk gold. Hold out one poem when set."""
    counts: dict[str, dict[int, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for ln in _lines(records):
        poem = _poem_id(ln)
        if holdout_poem and poem == holdout_poem:
            continue
        form = forms.get(poem) or "mixed"
        for f in gold_feet(ln):
            counts[form][int(f["position"])][str(f["foot_type"])] += 1
    prior: dict[str, dict[int, dict[str, float]]] = {}
    for form, by_pos in counts.items():
        prior[form] = {}
        for pos, ctr in by_pos.items():
            tot = sum(ctr.values()) or 1
            prior[form][pos] = {k: round(v / tot, 4) for k, v in ctr.items()}
    return prior


def _pos_int_map(raw: Optional[Mapping[Any, Any]]) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for k, v in (raw or {}).items():
        try:
            out[int(k)] = dict(v) if isinstance(v, dict) else {}
        except (TypeError, ValueError):
            continue
    return out


def accept_word_variation(
    *,
    cmu_type: str,
    dominant: str,
    place_dist: Optional[Mapping[str, Any]] = None,
    follow_dist: Optional[Mapping[str, Any]] = None,
) -> bool:
    """
    CMU proposes a substitution. Keep the meter template unless the desk
    used this type at that place, or followed this CMU proposal more often
    than not.

    A desk spondee is a spondee. A CMU spondee the desk balanced back to
    iamb stays an iamb — the follow/place tables decide, not the dictionary.
    """
    if cmu_type == dominant or cmu_type in _NOT_SUB:
        return False
    rec = (follow_dist or {}).get(cmu_type) or {}
    n = int(rec.get("n") or 0)
    if n >= FOLLOW_N and rec.get("rate") is not None:
        return float(rec["rate"]) >= FOLLOW_MIN
    p_place = float((place_dist or {}).get(cmu_type) or 0.0)
    return p_place >= PLACE_MIN


def overlay_meter_template(
    cmu_feet: list[dict[str, Any]],
    *,
    dominant: str,
    place_by_pos: Optional[Mapping[int, Mapping[str, Any]]] = None,
    follow_by_pos: Optional[Mapping[int, Mapping[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Expected feet = meter template. Word variation only if the desk allows it."""
    place_by_pos = place_by_pos or {}
    follow_by_pos = follow_by_pos or {}
    out: list[dict[str, Any]] = []
    for f in cmu_feet:
        pos = int(f.get("position") or (len(out) + 1))
        cmu_type = str(f.get("foot_type") or dominant)
        if cmu_type in _NOT_SUB:
            out.append(
                {
                    "position": pos,
                    "foot_type": cmu_type,
                    "substitution": False,
                }
            )
            continue
        take = accept_word_variation(
            cmu_type=cmu_type,
            dominant=dominant,
            place_dist=place_by_pos.get(pos),
            follow_dist=follow_by_pos.get(pos),
        )
        if take:
            out.append(
                {
                    "position": pos,
                    "foot_type": cmu_type,
                    "substitution": cmu_type != dominant,
                }
            )
        else:
            out.append(
                {
                    "position": pos,
                    "foot_type": dominant,
                    "substitution": False,
                }
            )
    return out


def word_follow_prior(
    records: Iterable[dict[str, Any]],
    forms: dict[str, str],
    *,
    holdout_poem: Optional[str] = None,
) -> dict[str, dict[int, dict[str, dict[str, float]]]]:
    """
    When CMU disagrees with the meter template, how often did the desk
    mark that same type? Held-out poem is not in the counts.
    """
    counts: dict[str, dict[int, dict[str, list[int]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(lambda: [0, 0]))
    )
    for ln in _lines(records):
        poem = _poem_id(ln)
        if holdout_poem and poem == holdout_poem:
            continue
        gold = gold_feet(ln)
        if not gold:
            continue
        form = forms.get(poem) or "mixed"
        dom = dominant_foot(ln.get("meter"), gold)
        try:
            cmu = predict_feet_for_line(ln, dominant=dom, raw_cmu=True)
        except Exception:
            continue
        n = min(len(gold), len(cmu))
        for i in range(n):
            ctype = str(cmu[i].get("foot_type") or "")
            if ctype == dom or ctype in _NOT_SUB:
                continue
            pos = int(gold[i].get("position") or (i + 1))
            counts[form][pos][ctype][0] += 1
            if str(gold[i].get("foot_type") or "") == ctype:
                counts[form][pos][ctype][1] += 1
    out: dict[str, dict[int, dict[str, dict[str, float]]]] = {}
    for form, by_pos in counts.items():
        out[form] = {}
        for pos, by_type in by_pos.items():
            out[form][pos] = {}
            for typ, (n, follow) in by_type.items():
                out[form][pos][typ] = {
                    "n": n,
                    "follow": follow,
                    "rate": round(follow / n, 4) if n else 0.0,
                }
    return out


def _rhythm_type(ftype: str, dominant: str = "iamb") -> str:
    """Collapse CMU spondee to iamb for the balancing diagnostic only."""
    if dominant == "iamb" and ftype == "spondee":
        return "iamb"
    return ftype


def _acc_rhythm(
    gold: list[dict[str, Any]],
    pred: list[dict[str, Any]],
    *,
    dominant: str = "iamb",
) -> tuple[int, int]:
    n = min(len(gold), len(pred))
    hit = 0
    for i in range(n):
        if _rhythm_type(str(gold[i]["foot_type"]), dominant) == _rhythm_type(
            str(pred[i]["foot_type"]), dominant
        ):
            hit += 1
    return hit, n


def _acc(gold: list[dict[str, Any]], pred: list[dict[str, Any]]) -> tuple[int, int, int, int]:
    n = min(len(gold), len(pred))
    hit = sub_g = sub_hit = 0
    for i in range(n):
        if gold[i]["foot_type"] == pred[i]["foot_type"]:
            hit += 1
        if gold[i]["substitution"]:
            sub_g += 1
            if pred[i]["substitution"] and gold[i]["foot_type"] == pred[i]["foot_type"]:
                sub_hit += 1
    return hit, n, sub_hit, sub_g


def _rate(num: int, den: int) -> Optional[float]:
    if den <= 0:
        return None
    return round(num / den, 4)


def line_scansion_exam(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Desk feet vs meter template, vs CMU, vs template + desk-gated words."""
    recs = list(records)
    forms = classify_poem_forms(recs)
    by_poem = _by_poem_lines(recs)
    scanned = [ln for ln in _lines(recs) if gold_feet(ln)]
    if not scanned:
        return {
            "available": False,
            "note": "No desk feet on line records — mark feet in Create Dataset.",
        }

    always_hit = always_n = cmu_hit = cmu_n = live_hit = live_n = 0
    cmu_rhythm_hit = 0
    sub_g = sub_cmu = sub_live = 0
    propose: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    by_pos: dict[int, Counter] = defaultdict(Counter)
    by_poem_out: list[dict[str, Any]] = []

    for poem, rows in by_poem.items():
        form = forms.get(poem) or "mixed"
        place = variation_prior(recs, forms, holdout_poem=poem)
        follow = word_follow_prior(recs, forms, holdout_poem=poem)
        place_pos = place.get(form) or {}
        follow_pos = follow.get(form) or {}
        p_hit = p_n = c_hit = c_n = 0
        for ln in rows:
            gold = gold_feet(ln)
            if not gold:
                continue
            dom = dominant_foot(ln.get("meter"), gold)
            always = [
                {"position": f["position"], "foot_type": dom, "substitution": False}
                for f in gold
            ]
            h, n, _, _ = _acc(gold, always)
            always_hit += h
            always_n += n
            try:
                cmu = predict_feet_for_line(ln, dominant=dom, raw_cmu=True)
                ch, cn, sh, sg = _acc(gold, cmu)
            except Exception:
                ch = cn = sh = sg = 0
                cmu = []
            cmu_hit += ch
            cmu_n += cn
            c_hit += ch
            c_n += cn
            sub_g += sg
            sub_cmu += sh
            if cmu:
                rh, _ = _acc_rhythm(gold, cmu, dominant=dom)
                cmu_rhythm_hit += rh
                n_al = min(len(gold), len(cmu))
                for i in range(n_al):
                    ct = str(cmu[i].get("foot_type") or "")
                    gt = str(gold[i].get("foot_type") or "")
                    if ct == dom or ct in _NOT_SUB:
                        continue
                    propose[ct][0] += 1
                    if gt == ct:
                        propose[ct][1] += 1
                    if _rhythm_type(gt, dom) == dom:
                        propose[ct][2] += 1
            try:
                live = overlay_meter_template(
                    cmu or predict_feet_for_line(ln, dominant=dom, raw_cmu=True),
                    dominant=dom,
                    place_by_pos=place_pos,
                    follow_by_pos=follow_pos,
                )
                ph, pn, psh, _ = _acc(gold, live)
            except Exception:
                ph = pn = psh = 0
            live_hit += ph
            live_n += pn
            p_hit += ph
            p_n += pn
            sub_live += psh
            for f in gold:
                by_pos[int(f["position"])]["gold"] += 1
                if f["substitution"]:
                    by_pos[int(f["position"])]["gold_sub"] += 1
        if c_n or p_n:
            by_poem_out.append(
                {
                    "poem_id": poem,
                    "form": form,
                    "cmu_accuracy": _rate(c_hit, c_n),
                    "live_accuracy": _rate(p_hit, p_n),
                    "same_form_prior_accuracy": _rate(p_hit, p_n),
                    "n_feet": c_n,
                }
            )

    pos_table = []
    for pos in sorted(by_pos):
        row = by_pos[pos]
        pos_table.append(
            {
                "position": pos,
                "n": int(row["gold"]),
                "substitution_rate": _rate(int(row["gold_sub"]), int(row["gold"])),
            }
        )

    cmu_acc = _rate(cmu_hit, cmu_n)
    base_acc = _rate(always_hit, always_n)
    live_acc = _rate(live_hit, live_n)
    cmu_as_iamb = _rate(cmu_rhythm_hit, cmu_n)
    proposals = [
        {
            "cmu_type": typ,
            "n": n,
            "desk_followed": _rate(fol, n),
            "desk_kept_template": _rate(as_iamb, n),
        }
        for typ, (n, fol, as_iamb) in sorted(propose.items())
        if n
    ]
    if live_acc is None:
        verdict = "Could not score the meter-and-words predictor against the desk."
    elif cmu_acc is not None and live_acc > cmu_acc + 0.03:
        verdict = (
            "Meter template plus desk-gated word variation beats CMU-as-scanner. "
            "Expected feet come from the marked meter; a dictionary disagreement "
            "is kept only where this form actually marks that foot."
        )
    elif base_acc is not None and cmu_acc is not None and cmu_acc + 0.03 < base_acc:
        verdict = (
            "Always-default-meter still beats both CMU and the gated predictor "
            "on this file — lexical stress is inventing variation the desk did "
            "not mark, and the gate is not yet recovering the real inversions."
        )
    else:
        verdict = "Meter template and word variation against the desk."

    return {
        "available": True,
        "n_scanned_lines": len(scanned),
        "n_gold_feet": cmu_n,
        "always_default_accuracy": base_acc,
        "cmu_accuracy": cmu_acc,
        "cmu_accuracy_spondee_as_iamb": cmu_as_iamb,
        "cmu_proposals": proposals,
        "live_accuracy": live_acc,
        "same_form_prior_accuracy": live_acc,
        "substitution_recall_cmu": _rate(sub_cmu, sub_g),
        "substitution_recall_live": _rate(sub_live, sub_g),
        "substitution_recall_prior": _rate(sub_live, sub_g),
        "n_substitutions": sub_g,
        "by_position": pos_table,
        "by_poem": by_poem_out,
        "forms": forms,
        "verdict": verdict,
        "note": (
            "Live predictor = expected meter, then a word variation only where "
            "the desk marked that foot. A desk spondee is a spondee. A CMU "
            "spondee the desk balanced to the meter stays the meter. Not MiniLM."
        ),
    }


def _phone_bags(text: str) -> dict[str, Counter]:
    return {k: Counter(v) for k, v in _phone_bags_cached(text).items()}


@lru_cache(maxsize=65536)
def _phone_bags_cached(text: str) -> dict[str, Counter]:
    import prosody_analyzer

    stressed_v: Counter = Counter()
    unstressed_v: Counter = Counter()
    stressed_c: Counter = Counter()
    unstressed_c: Counter = Counter()
    for word in re.findall(r"\b\w+\b", (text or "").lower()):
        raw = prosody_analyzer.phones_for_word_safe(word)
        if not raw:
            continue
        cons: list[str] = []
        for tok in str(raw).split():
            m = _VOWEL_TOK.match(tok)
            if m:
                vowel, st = m.group(1), int(m.group(2))
                if st > 0:
                    stressed_v[vowel] += 1
                    stressed_c.update(cons)
                else:
                    unstressed_v[vowel] += 1
                    unstressed_c.update(cons)
                cons = []
            else:
                cons.append(tok)
        if cons:
            # coda of last syllable — attach to last vowel's stress if any
            (stressed_c if stressed_v else unstressed_c).update(cons)
    return {
        "stressed_vowel": stressed_v,
        "unstressed_vowel": unstressed_v,
        "stressed_cons": stressed_c,
        "unstressed_cons": unstressed_c,
    }


def _overlap(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    inter = sum((a & b).values())
    union = sum((a | b).values()) or 1
    return float(inter / union)


def stressed_vowel_overlap(text_a: str, text_b: str) -> float:
    """Jaccard of stressed vowels. Used to lift partial-phone scoring."""
    try:
        pa, pb = _phone_bags(text_a), _phone_bags(text_b)
    except Exception:
        return 0.0
    return _overlap(pa["stressed_vowel"], pb["stressed_vowel"])


def consonant_overlap(text_a: str, text_b: str) -> float:
    try:
        pa, pb = _phone_bags(text_a), _phone_bags(text_b)
    except Exception:
        return 0.0
    return _overlap(pa["stressed_cons"], pb["stressed_cons"])


def inline_sound_score(text_a: str, text_b: str) -> float:
    """
    Assonance, consonance, and internal rhyme as equal in-line
    points of sonic interest — not a leftover after end-rhyme.
    """
    try:
        import prosody_analyzer

        internal = float(prosody_analyzer.internal_rhyme_score(text_a, text_b))
    except Exception:
        internal = 0.0
    asson = stressed_vowel_overlap(text_a, text_b)
    cons = consonant_overlap(text_a, text_b)
    return round((internal + asson + cons) / 3.0, 4)


def _split_phones_into_syllables(phone_str: str) -> list[list[str]]:
    """Split ARPABET tokens into syllable groups (new syl at each vowel after the first)."""
    syls: list[list[str]] = []
    cur: list[str] = []
    seen_vowel = False
    for tok in str(phone_str or "").split():
        is_vowel = bool(_VOWEL_TOK.match(tok))
        if is_vowel and seen_vowel:
            if cur:
                syls.append(cur)
            cur = [tok]
        else:
            cur.append(tok)
            if is_vowel:
                seen_vowel = True
    if cur:
        syls.append(cur)
    return syls


def _syl_features(phone_toks: list[str], *, text: str = "") -> dict[str, Any]:
    vowels: list[str] = []
    cons: list[str] = []
    stress = 0
    for tok in phone_toks:
        m = _VOWEL_TOK.match(tok)
        if m:
            vowels.append(m.group(1))
            stress = max(stress, int(m.group(2)))
        else:
            cons.append(re.sub(r"[0-2]$", "", tok))
    return {
        "phones": list(phone_toks),
        "vowels": vowels,
        "cons": cons,
        "stress": stress,
        "text": (text or "").lower(),
    }


def line_syllable_features(line: Mapping[str, Any]) -> list[dict[str, Any]]:
    """
    Flat syllable features for a desk line (1-based position = index + 1).

    Uses words[].syllables when present; phones from CMU / g2p per word,
    split on vowel nuclei and aligned to the desk syllable count.
    """
    try:
        import prosody_analyzer
    except Exception:
        return []

    word_rows: list[tuple[str, list[str]]] = []
    words = line.get("words") or []
    if isinstance(words, list) and words:
        for w in words:
            if not isinstance(w, dict):
                continue
            raw = str(w.get("raw") or "").strip()
            if not raw:
                continue
            syls = w.get("syllables")
            if isinstance(syls, list) and syls:
                word_rows.append((raw, [str(s) for s in syls]))
            else:
                word_rows.append((raw, [raw]))
    else:
        for w in re.findall(r"\b\w+\b", str(line.get("text") or "")):
            word_rows.append((w, [w]))

    out: list[dict[str, Any]] = []
    for raw, desk_syls in word_rows:
        key = re.sub(r"[^\w']", "", raw).lower()
        phone_str = prosody_analyzer.phones_for_word_safe(key) if key else None
        phone_syls = _split_phones_into_syllables(phone_str or "")
        n = len(desk_syls)
        if not phone_syls:
            for text in desk_syls:
                out.append(_syl_features([], text=text))
            continue
        if len(phone_syls) == n:
            aligned = phone_syls
        elif len(phone_syls) > n:
            # merge extras into the last desk slot
            aligned = phone_syls[: n - 1] + [
                [t for group in phone_syls[n - 1 :] for t in group]
            ]
        else:
            # fewer CMU syls than desk — pad empty tails
            aligned = phone_syls + [[] for _ in range(n - len(phone_syls))]
        for text, toks in zip(desk_syls, aligned):
            out.append(_syl_features(toks, text=text))
    return out


def syllable_at_position(
    line: Mapping[str, Any], position: Any
) -> Optional[dict[str, Any]]:
    """1-based flat syllable index → phone features, or None."""
    try:
        pos = int(position)
    except (TypeError, ValueError):
        return None
    if pos < 1:
        return None
    feats = line_syllable_features(line)
    if pos > len(feats):
        return None
    return feats[pos - 1]


def _sound_hint_hit(feat: Mapping[str, Any], hint: str) -> bool:
    """True only when the desk hint letters appear in the syllable spelling."""
    raw = (hint or "").lower()
    # desk sometimes stores "a / as" or "t/th"
    parts = re.split(r"[\s/,|;]+", raw)
    text = re.sub(r"[^a-z]", "", str(feat.get("text") or "").lower())
    if not text:
        return False
    for part in parts:
        h = re.sub(r"[^a-z]", "", part)
        if len(h) >= 1 and h in text:
            return True
    return False


def _onset(feat: Mapping[str, Any]) -> list[str]:
    cons = list(feat.get("cons") or [])
    phones = list(feat.get("phones") or [])
    onset: list[str] = []
    for tok in phones:
        if _VOWEL_TOK.match(tok):
            break
        onset.append(re.sub(r"[0-2]$", "", tok))
    return onset or cons[:1]


def _syl_pair_score(
    a: Mapping[str, Any], b: Mapping[str, Any], *, mode: str
) -> float:
    if mode in ("assonance", "internal_rhyme", "internal"):
        va, vb = set(a.get("vowels") or []), set(b.get("vowels") or [])
        if not va or not vb:
            return 0.0
        inter = len(va & vb)
        union = len(va | vb) or 1
        base = inter / union
        if mode.startswith("internal"):
            ca, cb = set(a.get("cons") or []), set(b.get("cons") or [])
            if ca and cb:
                base = 0.65 * base + 0.35 * (len(ca & cb) / (len(ca | cb) or 1))
        if int(a.get("stress") or 0) > 0 and int(b.get("stress") or 0) > 0:
            base = min(1.0, base + 0.08)
        return float(base)
    # consonance: onset overlap dominates (desk marks are usually head-chimes)
    oa, ob = set(_onset(a)), set(_onset(b))
    ca, cb = set(a.get("cons") or []), set(b.get("cons") or [])
    if not oa and not ca:
        return 0.0
    if not ob and not cb:
        return 0.0
    onset_j = (
        len(oa & ob) / (len(oa | ob) or 1) if oa and ob else 0.0
    )
    bag_j = (
        len(ca & cb) / (len(ca | cb) or 1) if ca and cb else 0.0
    )
    base = 0.75 * onset_j + 0.25 * bag_j
    if int(a.get("stress") or 0) > 0 and int(b.get("stress") or 0) > 0:
        base = min(1.0, base + 0.05)
    return float(base)


def span_inline_score(
    seed_line: Mapping[str, Any],
    cand_line: Mapping[str, Any],
    spans: Optional[Iterable[Any]],
    link_type: str,
    *,
    sound_hint: Optional[str] = None,
) -> float:
    """
    Score how well ``cand_line`` carries the in-line chime marked on ``seed_line``.

    Uses 1-based desk span positions. Falls back to whole-line
    ``inline_sound_score`` when spans are missing or unresolvable.
    """
    lt = str(link_type or "").lower()
    if lt in SOUND_INTERNAL or lt == "internal_rhyme":
        mode = "internal"
    elif lt == "assonance":
        mode = "assonance"
    else:
        mode = "consonance"

    seed_id = str(seed_line.get("id") or "")
    span_list = [s for s in (spans or []) if isinstance(s, dict)]
    targets: list[dict[str, Any]] = []
    for sp in span_list:
        if str(sp.get("line_id") or "") != seed_id:
            continue
        feat = syllable_at_position(seed_line, sp.get("position"))
        if feat:
            targets.append(feat)
        hint = sp.get("sound")
        if hint and not sound_hint:
            sound_hint = str(hint)

    if not targets:
        return inline_sound_score(
            str(seed_line.get("text") or ""), str(cand_line.get("text") or "")
        )

    cand_feats = line_syllable_features(cand_line)
    if not cand_feats:
        return inline_sound_score(
            str(seed_line.get("text") or ""), str(cand_line.get("text") or "")
        )

    bests: list[float] = []
    for t in targets:
        best = 0.0
        for c in cand_feats:
            sc = _syl_pair_score(t, c, mode=mode)
            if sound_hint and _sound_hint_hit(c, sound_hint):
                sc = min(1.0, sc + 0.05)
            best = max(best, sc)
        bests.append(best)
    # Strict: every seed mark should find a home (geometric mean).
    if not bests or any(x <= 0 for x in bests):
        return 0.0
    prod = 1.0
    for x in bests:
        prod *= max(1e-6, x)
    geo = prod ** (1.0 / len(bests))
    return round(float(geo), 4)


def _line_index_in_poem(
    line: Mapping[str, Any], poem_lines: list[Mapping[str, Any]]
) -> int:
    lid = str(line.get("id") or "")
    for i, ln in enumerate(poem_lines):
        if str(ln.get("id") or "") == lid:
            return i
    return -1


def span_inline_score_local(
    seed_line: Mapping[str, Any],
    cand_line: Mapping[str, Any],
    spans: Optional[Iterable[Any]],
    link_type: str,
    *,
    sound_hint: Optional[str] = None,
    poem_lines: Optional[list[Mapping[str, Any]]] = None,
    locality_tau: float = 3.0,
) -> float:
    """
    ``span_inline_score`` with a soft locality prior (in-line chimes are nearby).

    Does not read gold partner identity — only seed/cand line order in the poem.
    """
    import math

    base = span_inline_score(
        seed_line, cand_line, spans, link_type, sound_hint=sound_hint
    )
    if not poem_lines or locality_tau <= 0:
        return base
    ia = _line_index_in_poem(seed_line, poem_lines)
    ib = _line_index_in_poem(cand_line, poem_lines)
    if ia < 0 or ib < 0:
        return base
    dist = abs(ia - ib)
    # Keep some score at distance; peak at adjacent lines.
    loc = math.exp(-dist / locality_tau)
    return round(float(base * (0.25 + 0.75 * loc)), 4)


def span_chime_stress_parts(
    lines_by_id: Mapping[str, Mapping[str, Any]],
    spans: Iterable[Any],
    link_type: str,
) -> Optional[tuple[float, float, bool]]:
    """
    Overlap of marked-span phones on stress vs off-stress.

    Returns (stressed_overlap, unstressed_overlap, any_marked_syl_stressed)
    or None if spans cannot be resolved.
    """
    lt = str(link_type or "").lower()
    mode = (
        "assonance"
        if lt in SOUND_INTERNAL or lt in ("assonance", "internal_rhyme")
        else "consonance"
    )
    feats: list[dict[str, Any]] = []
    for sp in spans or []:
        if not isinstance(sp, dict):
            continue
        ln = lines_by_id.get(str(sp.get("line_id") or ""))
        if not ln:
            continue
        feat = syllable_at_position(ln, sp.get("position"))
        if feat:
            feats.append(feat)
    if len(feats) < 2:
        return None

    # Pair first span with each later span (desk multi-point chimes).
    seed = feats[0]
    stressed_scores: list[float] = []
    unstressed_scores: list[float] = []
    any_stressed = int(seed.get("stress") or 0) > 0
    for other in feats[1:]:
        any_stressed = any_stressed or int(other.get("stress") or 0) > 0
        sc = _syl_pair_score(seed, other, mode=mode)
        if int(seed.get("stress") or 0) > 0 and int(other.get("stress") or 0) > 0:
            stressed_scores.append(sc)
        elif int(seed.get("stress") or 0) == 0 and int(other.get("stress") or 0) == 0:
            unstressed_scores.append(sc)
        else:
            # mixed — credit half to each bucket
            stressed_scores.append(0.5 * sc)
            unstressed_scores.append(0.5 * sc)

    s_mean = sum(stressed_scores) / len(stressed_scores) if stressed_scores else 0.0
    u_mean = (
        sum(unstressed_scores) / len(unstressed_scores) if unstressed_scores else 0.0
    )
    return float(s_mean), float(u_mean), any_stressed


def _sub_overlap(a: Mapping[int, str], b: Mapping[int, str]) -> float:
    if not a or not b:
        return 0.0
    union = set(a) | set(b)
    exact = sum(1 for p, t in a.items() if b.get(p) == t)
    same_pos = len(set(a) & set(b))
    return float(min(1.0, 0.65 * (exact / len(union)) + 0.35 * (same_pos / len(union))))


def _cmu_subs(text: str, *, dominant: str = "iamb", keep_spondee: bool = False) -> dict[int, str]:
    import prosody_analyzer

    stress = prosody_analyzer.get_stress_pattern(text)
    feet = predict_feet_from_stress(stress, dominant=dominant)
    out: dict[int, str] = {}
    for f in feet:
        if not f.get("substitution"):
            continue
        t = str(f.get("foot_type") or "")
        if t == "spondee" and not keep_spondee:
            continue
        out[int(f["position"])] = t
    return out


def prosody_feature_exam(
    records: Iterable[dict[str, Any]],
    *,
    scansion_prior: Optional[dict[str, Any]] = None,
    max_queries: int = 40,
) -> dict[str, Any]:
    """
    Can end-rhyme, in-line chime, and desk meter together rank a marked
    Sound partner — and does CMU-spondee meter help or noise?
    """
    recs = list(records)
    forms = classify_poem_forms(recs)
    prior = scansion_prior or scansion_prior_payload(recs)
    by_id = {str(ln.get("id")): ln for ln in _lines(recs) if ln.get("id")}
    by_poem = _by_poem_lines(recs)
    try:
        import prosody_analyzer
    except Exception as e:
        return {"available": False, "note": f"CMU unavailable ({e})."}

    # (seed_id, partner_id, kind, link_row)
    golds: list[tuple[str, str, str, dict[str, Any]]] = []
    for lk in _links(recs):
        lt = _link_type(lk)
        if lt in SOUND_RHYME:
            kind = "end"
        elif lt in SOUND_INTERNAL or lt in SOUND_PARTIAL:
            kind = "inline"
        else:
            continue
        spans = lk.get("spans") or []
        if len(spans) < 2:
            continue
        # Prefer first two *distinct* line ids in the span list (multi-point marks).
        ids: list[str] = []
        for s in spans:
            if not isinstance(s, dict):
                continue
            lid = str(s.get("line_id") or "")
            if lid and lid not in ids:
                ids.append(lid)
        if len(ids) < 2:
            continue
        a, b = ids[0], ids[1]
        if a in by_id and b in by_id and a != b:
            golds.append((a, b, kind, lk))
    if not golds:
        return {
            "available": False,
            "note": "No end-rhyme or in-line Sound marks to rank.",
        }

    def end_sc(ta: str, tb: str) -> float:
        try:
            return 1.0 if prosody_analyzer.lines_rhyme(ta, tb) else 0.0
        except Exception:
            return 0.0

    desk_cache: dict[str, dict[int, str]] = {}
    cmu_cache: dict[str, dict[int, str]] = {}

    def desk_subs(ln: dict[str, Any]) -> dict[int, str]:
        lid = str(ln.get("id") or "")
        if lid not in desk_cache:
            gold: dict[int, str] = {}
            for f in gold_feet(ln):
                if not f.get("substitution"):
                    continue
                try:
                    pos = int(f.get("position") or 0)
                except (TypeError, ValueError):
                    continue
                if pos > 0:
                    gold[pos] = str(f.get("foot_type") or "")
            if gold:
                desk_cache[lid] = gold
            else:
                form = forms.get(_poem_id(ln)) or "couplet"
                desk_cache[lid] = predicted_substitution_map(
                    str(ln.get("text") or ""),
                    meter=str(ln.get("meter") or "iambic"),
                    scansion_prior=prior,
                    form=form,
                )
        return desk_cache[lid]

    def cmu_keep_spondee(ln: dict[str, Any]) -> dict[int, str]:
        lid = str(ln.get("id") or "")
        if lid not in cmu_cache:
            cmu_cache[lid] = _cmu_subs(
                str(ln.get("text") or ""),
                dominant=dominant_foot(ln.get("meter"), ln.get("feet")),
                keep_spondee=True,
            )
        return cmu_cache[lid]

    policies = ("end", "inline", "meter_cmu", "meter_desk", "joint")
    hits = {k: {"end": [0, 0], "inline": [0, 0]} for k in policies}
    n_used = 0
    for aid, bid, kind, lk in golds:
        if n_used >= max_queries:
            break
        seed = by_id[aid]
        gold = by_id[bid]
        poem = _poem_id(seed)
        pool = [ln for ln in by_poem.get(poem, []) if str(ln.get("id") or "") not in {aid, ""}]
        if not any(str(ln.get("id")) == bid for ln in pool):
            continue
        ta = str(seed.get("text") or "")
        scored: dict[str, list[tuple[float, str]]] = {k: [] for k in policies}
        seed_desk = desk_subs(seed)
        seed_cmu = cmu_keep_spondee(seed)
        spans = lk.get("spans") or []
        lt = _link_type(lk)
        hint = None
        for sp in spans:
            if isinstance(sp, dict) and sp.get("sound"):
                hint = str(sp.get("sound"))
                break
        for cand in pool:
            cid = str(cand.get("id") or "")
            tb = str(cand.get("text") or "")
            e = end_sc(ta, tb)
            if kind == "inline":
                inn = span_inline_score_local(
                    seed,
                    cand,
                    spans,
                    lt,
                    sound_hint=hint,
                    poem_lines=by_poem.get(poem) or pool,
                )
            else:
                inn = inline_sound_score(ta, tb)
            m_cmu = _sub_overlap(seed_cmu, cmu_keep_spondee(cand))
            m_desk = _sub_overlap(seed_desk, desk_subs(cand))
            scored["end"].append((e, cid))
            scored["inline"].append((inn, cid))
            scored["meter_cmu"].append((m_cmu, cid))
            scored["meter_desk"].append((m_desk, cid))
            scored["joint"].append(((e + inn + m_desk) / 3.0, cid))
        n_used += 1
        for name, rows in scored.items():
            rows.sort(key=lambda t: t[0], reverse=True)
            top = rows[0][1] if rows else ""
            bucket = hits[name][kind]
            bucket[1] += 1
            if top == bid:
                bucket[0] += 1

    def pack(name: str) -> dict[str, Any]:
        end_h, end_n = hits[name]["end"]
        in_h, in_n = hits[name]["inline"]
        tot_h, tot_n = end_h + in_h, end_n + in_n
        return {
            "partner_first": _rate(tot_h, tot_n),
            "on_end_marks": _rate(end_h, end_n),
            "on_inline_marks": _rate(in_h, in_n),
            "n_end": end_n,
            "n_inline": in_n,
        }

    by_policy = {k: pack(k) for k in policies}
    joint = by_policy["joint"]["partner_first"] or 0
    end_only = by_policy["end"]["partner_first"] or 0
    desk_m = by_policy["meter_desk"]["partner_first"] or 0
    cmu_m = by_policy["meter_cmu"]["partner_first"] or 0
    inline_on_inline = by_policy["inline"]["on_inline_marks"]
    if desk_m > cmu_m + 0.03:
        meter_note = (
            "Desk-supervised meter ranks marked partners ahead of treating "
            "every CMU spondee as a variation. A spondee you marked still counts; "
            "a dictionary spondee you balanced to the meter does not."
        )
    elif cmu_m > desk_m + 0.03:
        meter_note = (
            "Treating every CMU spondee as a substitution ranks partners higher "
            "than the desk — check whether those spondees are ones you marked."
        )
    else:
        meter_note = (
            "Desk meter and CMU-spondee meter are close on partner ranking; "
            "end-rhyme and in-line chime carry more of the Sound."
        )
    if (by_policy["inline"]["on_inline_marks"] or 0) + 0.03 >= (by_policy["end"]["on_inline_marks"] or 0):
        inline_note = (
            "On assonance / consonance / internal marks, in-line sound is "
            "at least as useful as last-word rhyme."
        )
    else:
        inline_note = (
            "On in-line marks, last-word rhyme still outranks span-aware "
            "assonance / consonance / internal — check whether marked "
            "syllables share a clear phone class."
        )
    return {
        "available": True,
        "n_queries": n_used,
        "by_policy": by_policy,
        "verdict": f"{meter_note} {inline_note}",
        "note": (
            "Joint = equal parts end-rhyme, span-aware in-line chime "
            "(desk syllable positions + optional sound hint; whole-line "
            "fallback if spans missing), and desk meter. meter_cmu treats "
            "every dictionary spondee as a substitution; meter_desk keeps a "
            "spondee only where you marked one. Explore Sound: Pass A admits "
            "by frame (defer_inline); Pass B re-ranks survivors with whole-line "
            "in-line chime. Calibrate in-line column uses desk spans."
        ),
    }


def word_rhyme_exam(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """
    Isolated last-word CMU vs desk end-rhyme pairs.

    A couplet mark is two *lines*. This exam asks only whether the dictionary
    rhyming-part of the last word of each line is the same. That is word-level
    Sound, not line scansion and not retrieval.
    Blank-verse poems (no end-rhyme form) are omitted — they are a check, not
    this archive's exam.
    """
    recs = list(records)
    forms = classify_poem_forms(recs)
    by_id = {str(ln.get("id")): ln for ln in _lines(recs) if ln.get("id")}
    n = agree = skip_blank = 0
    by_poem: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    try:
        import prosody_analyzer
    except Exception as e:
        return {"available": False, "note": f"CMU unavailable ({e})."}

    for lk in _links(recs):
        if _link_type(lk) not in SOUND_RHYME:
            continue
        spans = lk.get("spans") or []
        if len(spans) < 2:
            continue
        a = by_id.get(str((spans[0] or {}).get("line_id") or ""))
        b = by_id.get(str((spans[1] or {}).get("line_id") or ""))
        if not a or not b:
            continue
        poem = _poem_id(a) or _poem_id(b)
        if (forms.get(poem) or "mixed") == "blank":
            skip_blank += 1
            continue
        t1, t2 = str(a.get("text") or ""), str(b.get("text") or "")
        if not t1.strip() or not t2.strip():
            continue
        n += 1
        hit = bool(prosody_analyzer.lines_rhyme(t1, t2))
        if hit:
            agree += 1
        by_poem[poem][0] += 1
        by_poem[poem][1] += int(hit)

    if n <= 0:
        return {
            "available": False,
            "n_blank_pairs_omitted": skip_blank,
            "note": "No couplet end-rhyme pairs to check last-word CMU against.",
        }
    return {
        "available": True,
        "n_pairs": n,
        "n_cmu_last_word_rhyme": agree,
        "agreement": _rate(agree, n),
        "n_blank_pairs_omitted": skip_blank,
        "by_poem": [
            {
                "poem_id": pid,
                "n_pairs": tot,
                "agreement": _rate(ok, tot),
            }
            for pid, (tot, ok) in sorted(by_poem.items())
        ],
        "note": (
            "Last word of line A vs last word of line B. "
            "The desk marked a couplet; this only asks if CMU's rhyming-part matches."
        ),
    }


def stressed_chime_exam(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Assonance / consonance / internal rhyme vs stressed syllables and substitutions."""
    recs = list(records)
    lines = {str(r.get("id")): r for r in _lines(recs) if r.get("id")}
    rows: list[dict[str, Any]] = []
    for lk in _links(recs):
        lt = _link_type(lk)
        kind = (
            "internal_rhyme"
            if lt in SOUND_INTERNAL
            else ("partial" if lt in SOUND_PARTIAL else None)
        )
        if kind is None:
            continue
        spans = lk.get("spans") or []
        if len(spans) < 2:
            continue
        a = lines.get(str((spans[0] or {}).get("line_id") or ""))
        b = lines.get(str((spans[1] or {}).get("line_id") or ""))
        if not a or not b:
            # try second distinct line if first two spans share a line
            ids: list[str] = []
            for s in spans:
                if not isinstance(s, dict):
                    continue
                lid = str(s.get("line_id") or "")
                if lid and lid not in ids:
                    ids.append(lid)
            if len(ids) >= 2:
                a = lines.get(ids[0])
                b = lines.get(ids[1])
        if not a or not b:
            continue

        parts = span_chime_stress_parts(lines, spans, lt)
        if parts is not None:
            stressed, unstressed, _any_st = parts
        else:
            try:
                pa = _phone_bags(str(a.get("text") or ""))
                pb = _phone_bags(str(b.get("text") or ""))
            except Exception:
                continue
            if kind == "internal_rhyme" or lt == "assonance":
                stressed = _overlap(pa["stressed_vowel"], pb["stressed_vowel"])
                unstressed = _overlap(pa["unstressed_vowel"], pb["unstressed_vowel"])
            else:
                stressed = _overlap(pa["stressed_cons"], pb["stressed_cons"])
                unstressed = _overlap(pa["unstressed_cons"], pb["unstressed_cons"])
        sub = any(f.get("substitution") for f in gold_feet(a) + gold_feet(b))
        rows.append(
            {
                "kind": kind if kind != "partial" else lt,
                "stressed_overlap": round(stressed, 4),
                "unstressed_overlap": round(unstressed, 4),
                "on_stress": stressed > unstressed + 0.02,
                "with_substitution": sub,
                "poem_id": _poem_id(a),
            }
        )
    if not rows:
        return {
            "available": False,
            "note": "No assonance, consonance, or internal-rhyme links to score.",
        }
    n = len(rows)
    on = sum(1 for r in rows if r["on_stress"])
    with_sub = sum(1 for r in rows if r["with_substitution"])
    mean_s = round(sum(r["stressed_overlap"] for r in rows) / n, 4)
    mean_u = round(sum(r["unstressed_overlap"] for r in rows) / n, 4)
    if on / n >= 0.55 and mean_s > mean_u:
        verdict = (
            "Partial / internal marks sit more on stressed syllables than off them."
        )
    elif mean_s + 0.02 < mean_u:
        verdict = (
            "Those marks overlap more on unstressed syllables — check the desk, "
            "or the chime is ornamental rather than ictus-locked."
        )
    else:
        verdict = "Stressed and unstressed overlap are close on this file."
    return {
        "available": True,
        "n_links": n,
        "share_on_stress": _rate(on, n),
        "share_with_substitution": _rate(with_sub, n),
        "mean_stressed_overlap": mean_s,
        "mean_unstressed_overlap": mean_u,
        "verdict": verdict,
        "note": (
            "Desk link spans (syllable positions) when present; whole-line "
            "bags as fallback. Does not change Sense Ask or Explore Sound."
        ),
    }


def kinship_exam(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Random verse-line Sound: same poem vs other couplet works vs blank."""
    recs = list(records)
    forms = classify_poem_forms(recs)
    try:
        import prosody_analyzer
    except Exception as e:
        return {"available": False, "note": f"Could not score kinship ({e})."}

    by_poem = _by_poem_lines(recs)
    verse: dict[str, list[dict[str, Any]]] = {}
    for pid, lines in by_poem.items():
        kept = []
        for ln in lines:
            text = str(ln.get("text") or "").strip()
            words = text.split()
            if not text or len(words) > 28 or len(words) < 3:
                continue
            kept.append(ln)
        if len(kept) >= 2:
            verse[pid] = kept
    couplet_poems = [p for p, f in forms.items() if f == "couplet" and p in verse]
    blank_poems = [p for p, f in forms.items() if f == "blank" and p in verse]
    if not couplet_poems:
        return {"available": False, "note": "Need a couplet work with two verse lines."}

    rng = random.Random(7)
    n_draw = 12
    cache: dict[str, Any] = {}

    def query(ln: dict[str, Any]) -> Any:
        key = str(ln.get("id") or id(ln))
        if key not in cache:
            cache[key] = prosody_analyzer.analyze_prosody(
                str(ln.get("text") or ""),
                include_phoneme_sequence=True,
            )
        return cache[key]

    def sim(a: dict[str, Any], b: dict[str, Any]) -> Optional[float]:
        ta, tb = str(a.get("text") or ""), str(b.get("text") or "")
        if not ta.strip() or not tb.strip() or ta == tb:
            return None
        try:
            return float(prosody_analyzer.phonetic_similarity(query(a), tb))
        except Exception:
            return None

    def sample_within(poems: list[str]) -> list[float]:
        scores: list[float] = []
        tries = 0
        while len(scores) < n_draw and tries < n_draw * 16:
            tries += 1
            pid = rng.choice(poems)
            lines = verse.get(pid) or []
            if len(lines) < 2:
                continue
            a, b = rng.sample(lines, 2)
            s = sim(a, b)
            if s is not None:
                scores.append(s)
        return scores

    def sample_across(left: list[str], right: list[str], *, distinct: bool) -> list[float]:
        scores: list[float] = []
        tries = 0
        while len(scores) < n_draw and tries < n_draw * 16:
            tries += 1
            pa, pb = rng.choice(left), rng.choice(right)
            if distinct and pa == pb:
                continue
            la, lb = verse.get(pa) or [], verse.get(pb) or []
            if not la or not lb:
                continue
            a, b = rng.choice(la), rng.choice(lb)
            if str(a.get("id") or "") == str(b.get("id") or ""):
                continue
            s = sim(a, b)
            if s is not None:
                scores.append(s)
        return scores

    def pack(xs: list[float]) -> dict[str, Any]:
        return {"n": len(xs), "mean": round(sum(xs) / len(xs), 4) if xs else None}

    same = sample_within(couplet_poems)
    other = sample_across(couplet_poems, couplet_poems, distinct=True) if len(couplet_poems) >= 2 else []
    vs_blank = sample_across(couplet_poems, blank_poems, distinct=True) if blank_poems else []
    summary = {}
    if same:
        summary["same_work"] = pack(same)
    if other:
        summary["other_couplet_work"] = pack(other)
    if vs_blank:
        summary["couplet_vs_blank"] = pack(vs_blank)
    if len(summary) < 2:
        return {
            "available": False,
            "forms": forms,
            "buckets": summary,
            "note": "Need two couplet works, or a couplet work and blank verse, to compare.",
        }

    sm = (summary.get("same_work") or {}).get("mean")
    oc = (summary.get("other_couplet_work") or {}).get("mean")
    bl = (summary.get("couplet_vs_blank") or {}).get("mean")
    verdict = ""
    if sm is not None and oc is not None and bl is not None:
        if sm > oc + 0.04 and oc > bl + 0.04:
            verdict = "Same poem closer than other couplet works; blank farther still."
        elif abs(sm - oc) <= 0.04 and (bl is None or oc > bl + 0.04):
            verdict = "Couplet works share a texture; one poem is not a fingerprint."
        elif bl is not None and abs((oc if oc is not None else sm) - bl) <= 0.04:
            verdict = "Couplet vs blank is not separating on this file."
        elif sm > oc + 0.04:
            verdict = "Same poem closer than other couplet works."
    elif sm is not None and bl is not None:
        if sm > bl + 0.04:
            verdict = "Same poem closer than couplet vs blank."
        else:
            verdict = "Couplet vs blank is not separating on this file."
    elif sm is not None and oc is not None:
        if abs(sm - oc) <= 0.04:
            verdict = "Couplet works share a texture; one poem is not a fingerprint."
        elif sm > oc + 0.04:
            verdict = "Same poem closer than other couplet works."
    return {
        "available": True,
        "forms": forms,
        "buckets": summary,
        "verdict": verdict,
        "note": "Random verse lines, not marked partners. Sound score only.",
    }


def scansion_prior_payload(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    recs = list(records)
    forms = classify_poem_forms(recs)
    prior = variation_prior(recs, forms)
    follow = word_follow_prior(recs, forms)
    return {
        "kind": "meter_template_plus_words",
        "channel": "sound",
        "forms": forms,
        "by_form": {
            form: {str(pos): dist for pos, dist in by_pos.items()}
            for form, by_pos in prior.items()
        },
        "follow": {
            form: {
                str(pos): types
                for pos, types in by_pos.items()
            }
            for form, by_pos in follow.items()
        },
        "note": (
            "Expected feet from meter. A spondee you marked is a spondee. "
            "A CMU spondee the desk balanced to the meter stays the meter. "
            "A disagreement is kept only where the desk marked that type at "
            "that place, or followed CMU more often than not. Not MiniLM."
        ),
    }


def evaluate_scansion(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    recs = list(records)
    words = word_rhyme_exam(recs)
    line = line_scansion_exam(recs)
    chime = stressed_chime_exam(recs)
    kin = kinship_exam(recs)
    prior = scansion_prior_payload(recs) if line.get("available") else None
    features = prosody_feature_exam(recs, scansion_prior=prior)
    try:
        from training.sound_tape import inversion_exam

        inversions = inversion_exam(recs, scansion_prior=prior)
    except Exception as e:
        inversions = {"available": False, "error": str(e)}
    try:
        from training.sound_tape import intensity_exam

        intensity = intensity_exam(recs)
    except Exception as e:
        intensity = {"available": False, "error": str(e)}
    n_feet = sum(1 for ln in _lines(recs) if gold_feet(ln))
    return {
        "available": bool(
            words.get("available")
            or line.get("available")
            or chime.get("available")
            or kin.get("available")
            or features.get("available")
            or inversions.get("available")
            or intensity.get("available")
        ),
        "n_scanned_lines": n_feet,
        "word": words,
        "line": line,
        "stressed_chime": chime,
        "kinship": kin,
        "features": features,
        "inversions": inversions,
        "intensity": intensity,
        "prior": prior,
    }


@lru_cache(maxsize=1)
def _active_scansion_prior() -> Optional[dict[str, Any]]:
    try:
        from training.round import load_active_round

        prior = (load_active_round() or {}).get("scansion_prior")
        if isinstance(prior, dict) and prior.get("by_form"):
            return prior
    except Exception:
        return None
    return None


def predicted_substitution_map(
    text: str,
    *,
    meter: str = "iambic",
    scansion_prior: Optional[dict[str, Any]] = None,
    form: Optional[str] = None,
) -> dict[int, str]:
    """Live unique_rhythm: meter template, then desk-gated word variation."""
    import prosody_analyzer

    prior = scansion_prior if isinstance(scansion_prior, dict) else _active_scansion_prior()
    if not prior:
        return {}
    by_form = prior.get("by_form") or {}
    follow_all = prior.get("follow") or {}
    if not by_form and not follow_all:
        return {}
    form_key = form or ("couplet" if "couplet" in by_form else next(iter(by_form), None))
    if form_key == "blank" and "blank" in by_form:
        form_key = "blank"
    place_pos = _pos_int_map(by_form.get(form_key) or by_form.get("couplet") or by_form.get("blank"))
    follow_pos = _pos_int_map(follow_all.get(form_key) or follow_all.get("couplet") or follow_all.get("blank"))
    if not place_pos and not follow_pos:
        return {}
    dom = dominant_foot(meter)
    stress = prosody_analyzer.get_stress_pattern(text)
    cmu = predict_feet_from_stress(stress, dominant=dom)
    live = overlay_meter_template(
        cmu,
        dominant=dom,
        place_by_pos=place_pos,
        follow_by_pos=follow_pos,
    )
    return {
        int(f["position"]): str(f["foot_type"])
        for f in live
        if f.get("substitution")
    }
