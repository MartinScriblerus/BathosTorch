"""
Chicago Rhyming Poetry Corpus → Sound prior for the PROSODIC pipeline.

Roles in Scriblerus
-------------------
1. **Couplet comparison row** — AA end-word pairs are a 70/20/10 guess in the
   eval table only. They do not count toward the mix written from your upload.
2. **Expected-rhyme table** — rhyme-phone class frequencies from Pope (and peers).
   Common classes (day/way/say…) = “expected” couplet chime (EoC-aware).
   Rare classes = sound anomaly / marked rhyme — boosted in scoring.
3. **Not archive qrels** — end-words alone are not Sound@k against Postgres lines.

Integrates with ScansionDesk gold + CMU `prosody_analyzer` (not a separate HF model).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Optional

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "training" / "fixtures" / "pope_chicago_sample.pgold"
DATA_DIR = ROOT / "data" / "chicago_rhyme"
PRIOR_OUT = ROOT / "training" / "out" / "chicago_rhyme_prior.json"


def _scheme_signature(nums: list[int]) -> str:
    mapping: dict[int, str] = {}
    letters: list[str] = []
    next_c = ord("A")
    for n in nums:
        if n not in mapping:
            mapping[n] = chr(next_c)
            next_c += 1
        letters.append(mapping[n])
    return "".join(letters)


def iter_stanzas(path: Path) -> Iterable[dict[str, Any]]:
    lines = [
        ln.strip()
        for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()
        if ln.strip()
    ]
    i = 0
    while i < len(lines):
        ln = lines[i]
        if re.match(r"^[\d\s]+$", ln):
            i += 1
            continue
        words = ln.split()
        if words and words[0].startswith("POEM"):
            words = words[1:]
        i += 1
        schemes: list[list[int]] = []
        while i < len(lines) and re.match(r"^[\d\s]+$", lines[i]):
            schemes.append([int(x) for x in lines[i].split()])
            i += 1
        if words and schemes:
            local = schemes[0]
            yield {"words": words, "scheme": local, "sig": _scheme_signature(local)}


def aa_endword_pairs(path: Path, *, limit: Optional[int] = None) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for st in iter_stanzas(path):
        words, scheme = st["words"], st["scheme"]
        n = min(len(words), len(scheme))
        for i in range(n - 1):
            if scheme[i] == scheme[i + 1]:
                a, b = words[i].lower(), words[i + 1].lower()
                if a and b and a != b:
                    out.append((a, b))
                    if limit is not None and len(out) >= limit:
                        return out
    return out


def _rhyme_class(word: str) -> str:
    try:
        import prosody_analyzer

        rp = prosody_analyzer.get_rhyme_phones(word)
        if rp:
            return str(rp)
    except Exception:
        pass
    # Fallback: last 3 letters
    w = re.sub(r"[^a-z]", "", word.lower())
    return w[-3:] if len(w) >= 3 else w


def build_rhyme_class_prior(
    paths: list[Path],
    *,
    expected_quantile: float = 0.65,
) -> dict[str, Any]:
    """
    Count rhyme-phone classes over AA end-words. Classes at/above the frequency
    quantile are “expected”; below are “rare / anomalous.”
    """
    counts: Counter[str] = Counter()
    n_pairs = 0
    for path in paths:
        if not path.exists():
            continue
        for a, b in aa_endword_pairs(path):
            ca, cb = _rhyme_class(a), _rhyme_class(b)
            if ca:
                counts[ca] += 1
            if cb and cb != ca:
                counts[cb] += 1
            # pair also strengthens shared class
            if ca and ca == cb:
                counts[ca] += 1
            n_pairs += 1
    if not counts:
        return {
            "ok": False,
            "class_freq": {},
            "expected_classes": [],
            "rare_classes": [],
            "n_pairs": 0,
        }

    total = sum(counts.values()) or 1
    freq = {k: v / total for k, v in counts.items()}
    # rarity ∈ (0,1]: inverse normalized frequency
    max_f = max(freq.values()) or 1.0
    rarity = {k: float(1.0 - (f / max_f) * 0.85) for k, f in freq.items()}
    # expected = top quantile by raw count
    ordered = counts.most_common()
    cutoff_idx = max(0, int(len(ordered) * (1.0 - expected_quantile)))
    # classes with count >= count at quantile boundary
    if ordered:
        thresh = ordered[min(cutoff_idx, len(ordered) - 1)][1]
        # Prefer: expected = above median count
        median = ordered[len(ordered) // 2][1]
        thresh = max(thresh, median)
    else:
        thresh = 1
    expected = [k for k, c in ordered if c >= thresh]
    rare = [k for k, c in ordered if c < thresh]

    return {
        "ok": True,
        "n_pairs": n_pairs,
        "n_classes": len(counts),
        "class_counts": dict(counts),
        "class_freq": freq,
        "class_rarity": rarity,
        "expected_classes": expected,
        "rare_classes": rare,
        "expected_count_threshold": thresh,
        "note": (
            "Expected rhyme classes from Chicago AA end-words (Pope et al.). "
            "Rare classes get a scoring boost — EoC ‘expected rhyme’ vs marked anomaly."
        ),
    }


def pairs_as_sound_records(
    endword_pairs: list[tuple[str, str]],
    *,
    source: str = "chicago_pgold",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i, (a, b) in enumerate(endword_pairs):
        aid, bid = f"chicago:{source}:a:{i}", f"chicago:{source}:b:{i}"
        rows.append(
            {
                "pair_type": "positive",
                "channel": "sound",
                "feature": "rhyme",
                "link_type": "chicago_aa",
                "poem_id": f"chicago:{source}",
                "prior_only": True,
                "a": {"id": aid, "text": a, "kind": "verse", "meter": "iambic"},
                "b": {"id": bid, "text": b, "kind": "verse", "meter": "iambic"},
                "axis": "sound_rhyme",
            }
        )
    return rows


def resolve_pgold_path(author: str = "pope") -> Path | None:
    name = f"{author}.pgold"
    for candidate in (DATA_DIR / name, FIXTURE if author == "pope" else None):
        if candidate and candidate.exists():
            return candidate
    if FIXTURE.exists() and author == "pope":
        return FIXTURE
    return None


def load_chicago_prior(
    *,
    author: str = "pope",
    limit: int = 400,
    also_authors: Optional[list[str]] = None,
) -> dict[str, Any]:
    path = resolve_pgold_path(author)
    paths = [p for p in [path] if p]
    for a in also_authors or ["dryden", "swift"]:
        p = resolve_pgold_path(a)
        if p and p not in paths:
            paths.append(p)

    if not paths:
        return {
            "ok": False,
            "pairs": [],
            "rhyme_prior": {},
            "note": "No Chicago .pgold found (fixture or data/chicago_rhyme).",
        }

    ends = aa_endword_pairs(paths[0], limit=limit)
    pairs = pairs_as_sound_records(ends, source=paths[0].stem)
    rhyme_prior = build_rhyme_class_prior(paths)
    try:
        PRIOR_OUT.parent.mkdir(parents=True, exist_ok=True)
        PRIOR_OUT.write_text(json.dumps(rhyme_prior, indent=2), encoding="utf-8")
        rhyme_prior["path"] = str(PRIOR_OUT)
    except Exception:
        pass

    return {
        "ok": True,
        "path": str(paths[0]),
        "paths": [str(p) for p in paths],
        "n_aa_pairs": len(ends),
        "pairs": pairs,
        "rhyme_prior": rhyme_prior,
        "note": (
            "Chicago AA → couplet calibration prior + expected/rare rhyme-class table "
            "for PROSODIC Sound scoring (integrated with CMU + ScansionDesk)."
        ),
    }


def load_saved_rhyme_prior() -> dict[str, Any]:
    if PRIOR_OUT.exists():
        try:
            return json.loads(PRIOR_OUT.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}
