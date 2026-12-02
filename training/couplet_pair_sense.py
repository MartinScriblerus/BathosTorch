"""Does a repeated end-word couplet carry a parallel sense?

The unit is the couplet, the two end words together (fed/led). One end word
is the comparison, not the claim. The end word is deleted before the cosine
because sharing it grouped the lines. A word inside the line stays. Slant
rhyme, eye rhyme, interior rhyme, alliteration, assonance, stress, and meter
are not computed.

Status: exploratory. The scoring changed several times after earlier numbers
were read (mirror match, either-line match, end words deleted, controls
matched by place, near reprints set aside). The intervals do not correct for
those choices. The reserved families are not scored.

One engine. The pairs, the one-end-word controls, and the poem-group interval
live in ``training.couplet_overlap``. This module holds the couplet unit, the
either-line score, the reprint rules, the masked embedding, and the stream the
Figures page reads.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Optional

import numpy as np

from training.end_rhyme_structure import _rhyme_units

CONTROLS = 4
NEAR_COPY = 0.7
RUN_SEED = 18102026 + 43

SOUND_LIMIT = (
    "Sound here is the couplet: the two end words paired together. "
    "Slant rhyme, eye rhyme, interior rhyme, alliteration, assonance, stress, "
    "and meter are not computed."
)


def _norm(text: str) -> str:
    return " ".join((text or "").lower().split())


def _tokens(text: str) -> tuple[str, ...]:
    from training.sound_sense_hypothesis import tokens_of

    return tuple(tokens_of(text or ""))


def _content(text: str, end_word: str) -> frozenset[str]:
    from training.sound_sense_hypothesis import FUNCTION_WORDS, tokens_of

    return frozenset(tok for tok in tokens_of(text) if tok not in FUNCTION_WORDS and tok != end_word and len(tok) > 2)


def couplet_instances(index, rhyme_of, good: Optional[np.ndarray] = None) -> list[dict[str, Any]]:
    """Two-line couplets only. A triplet is not a couplet. Identical end words are not a pair."""
    _partners, unit_of = _rhyme_units(index, rhyme_of)
    by_unit: dict[int, list[int]] = defaultdict(list)
    for line, unit in unit_of.items():
        by_unit[unit].append(line)
    found = []
    for lines in by_unit.values():
        if len(lines) != 2:
            continue
        left, right = lines
        if good is not None and not (bool(good[left]) and bool(good[right])):
            continue
        a = index.lines[left]
        b = index.lines[right]
        if not a.end_word or not b.end_word or a.end_word == b.end_word:
            continue
        found.append(
            {
                "lines": {a.end_word: left, b.end_word: right},
                "words": frozenset((a.end_word, b.end_word)),
                "group": a.group,
                "source": a.source,
                "category": getattr(a, "category", ""),
                "book": getattr(a, "book", None),
                "text": {a.end_word: a.text, b.end_word: b.text},
                "line_numbers": {
                    a.end_word: getattr(a, "line_number", None),
                    b.end_word: getattr(b, "line_number", None),
                },
                "content": {
                    a.end_word: _content(a.text, a.end_word),
                    b.end_word: _content(b.text, b.end_word),
                },
            }
        )
    return found


def _either(mat: np.ndarray, left: dict, right: dict) -> float:
    """Each line may match either line of the other couplet. The mirror is not required."""
    a = list(left["lines"].values())
    b = list(right["lines"].values())

    def one_way(src: list[int], dst: list[int]) -> float:
        return sum(max(float(mat[i] @ mat[j]) for j in dst) for i in src) / len(src)

    return 0.5 * (one_way(a, b) + one_way(b, a))


def _couplet_content(item: dict) -> set[str]:
    found: set[str] = set()
    for words in item["content"].values():
        found.update(words)
    return found


def leave_off(left: dict, right: dict) -> bool:
    """Second editions, the Dunciad rewrite, and the saber-shield pair stay out."""
    blob = " ".join(str(value) for value in left.get("text", {}).values())
    blob += " " + " ".join(str(value) for value in right.get("text", {}).values())
    if "saber shield" in blob.lower():
        return True
    left_cat = str(left.get("category") or "")
    right_cat = str(right.get("category") or "")
    three = left_cat.startswith("threebk_dunciad") or right_cat.startswith("threebk_dunciad")
    four = left_cat.startswith("fourbk_dunciad") or right_cat.startswith("fourbk_dunciad")
    if three and four and left_cat != right_cat:
        return True
    # Same-edition ROL pairs (canonical rape_of_the_lock source, or the
    # Elwin rol_poem category) are reprints — leave them off the couplet desk.
    rol_sources = {"rape_of_the_lock", "elwin_popeworks"}
    if (
        left.get("source") in rol_sources
        and right.get("source") in rol_sources
        and "rol_poem" in left_cat
        and "rol_poem" in right_cat
    ):
        return True
    return False


def token_overlap(a: str, b: str) -> float:
    """Share of distinct words two printings have in common. Case and punctuation do not count."""
    left = set(_tokens(a))
    right = set(_tokens(b))
    union = left | right
    if not union:
        return 1.0
    return len(left & right) / len(union)


def reprint_kind(left: dict, right: dict, near_at: Optional[float] = NEAR_COPY) -> Optional[str]:
    """A line printed twice is one utterance, not two couplets agreeing.

    ``exact``: every line has the same words, ignoring case and punctuation.
    ``near``: the two lines, matched by end word, share at least ``near_at`` of
    their words on average, so one or two words changed.
    """
    words = list(left["words"])
    if all(_tokens(left["text"][word]) == _tokens(right["text"][word]) for word in words):
        return "exact"
    if near_at is None:
        return None
    mean = sum(token_overlap(left["text"][word], right["text"][word]) for word in words) / len(words)
    if mean >= near_at:
        return "near"
    return None


def _copied(left: dict, right: dict) -> bool:
    return reprint_kind(left, right, near_at=None) == "exact"


def _fmt(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def masked_matrix(index, instances: list[dict]) -> np.ndarray:
    """Embed each couplet line with its own end word deleted. Stored vectors stay as they are."""
    import ml
    from training.sound_sense_hypothesis import tokens_of

    needed = sorted({line for item in instances for line in item["lines"].values()})
    texts = []
    for line in needed:
        rec = index.lines[line]
        kept = [tok for tok in tokens_of(rec.text) if tok != rec.end_word]
        texts.append(" ".join(kept) if kept else rec.text)
    dim = None
    out = None
    batch = 256
    for start in range(0, len(needed), batch):
        chunk = needed[start : start + batch]
        encoded = ml.embed(texts[start : start + batch]).detach().cpu().numpy().astype(np.float64)
        norms = np.linalg.norm(encoded, axis=1, keepdims=True)
        norms[norms == 0] = 1
        encoded = encoded / norms
        if out is None:
            dim = encoded.shape[1]
            out = np.zeros((len(index.lines), dim), dtype=np.float64)
        out[chunk] = encoded
    return out if out is not None else np.zeros((len(index.lines), 1))


def _sections(instances: list[dict], mat: np.ndarray, masked: np.ndarray):
    """The sections, in the order the page shows them. The headline is ``either-masked``."""
    from training.couplet_overlap import ILIAD, collect, score_links, section, without_source

    bundle = collect(instances, np.random.default_rng(RUN_SEED + 1))
    score_links(bundle, mat)
    yield section(
        "either",
        "Reference: end words still in the line",
        "The end words sit inside the cosine, so this repeats the rule that grouped the lines. It is the reference for the next section.",
        bundle,
        np.random.default_rng(RUN_SEED + 2),
    )
    score_links(bundle, masked)
    yield section(
        "either-masked",
        "Either line, end words deleted, other words kept",
        "The end word is removed because it was the rule that grouped the lines. A shared word inside the line stays. "
        "Reprints of one line are set aside. The one-end-word control is drawn from the same place as the repeated couplet, and for the same book at the same line distance.",
        bundle,
        np.random.default_rng(RUN_SEED + 3),
    )
    yield section(
        "either-masked-no-iliad",
        "Same test, the Iliad left out",
        "The Iliad repeats stock lines and is the largest work. Every pair and every control that touches it is dropped.",
        without_source(bundle, ILIAD),
        np.random.default_rng(RUN_SEED + 4),
    )
    near = collect(instances, np.random.default_rng(RUN_SEED + 1), near_copies=False)
    score_links(near, masked)
    yield section(
        "either-masked-near-kept",
        "Diagnostic: near reprints kept",
        "Only exact reprints are set aside here. The gap that remains shows how much of the main number is one line printed twice with a word changed.",
        near,
        np.random.default_rng(RUN_SEED + 5),
    )


def iter_couplet_tests(db: Any):
    """Stream the couplet test. The reserved families stay out."""
    from training.rhyme_pair_sense import load_explore
    from training.sound_sense_hypothesis import rhyme_key

    yield {"type": "status", "preview": "Reading verse lines. The couplet test does not score the reserved families."}
    index, mat, good, n_rows, n_explore = load_explore(db)
    instances = couplet_instances(index, rhyme_key, good)
    yield {
        "type": "status",
        "preview": f"Scoring {len(instances)} couplets from {n_explore} of {n_rows} verse rows.",
    }
    yield {"type": "status", "preview": "Deleting the end words and embedding what remains."}
    masked = masked_matrix(index, instances)
    repeated = 0
    seen: dict[frozenset, int] = defaultdict(int)
    for item in instances:
        seen[item["words"]] += 1
    repeated = sum(1 for count in seen.values() if count >= 2)
    for found in _sections(instances, mat, masked):
        yield {"type": "couplet_section", "section": found}
    yield {
        "type": "couplet",
        "couplet": {
            "question": "Does the couplet carry a meaning that can sit on either line of the pair?",
            "sound": SOUND_LIMIT,
            "couplets": len(instances),
            "repeated": repeated,
            "confirmation_scored": False,
        },
    }
    yield {"type": "done"}


def _print_section(found: dict[str, Any]) -> None:
    print(found["title"], flush=True)
    aside = found.get("set_aside") or {}
    if aside:
        print(
            "  set aside: "
            + ", ".join(f"{name} {count}" for name, count in sorted(aside.items())),
            flush=True,
        )
    for row in found["rows"]:
        print(
            f"  {row['place']}: both {_fmt(row['both'])} one {_fmt(row['one'])} "
            f"gap {_fmt(row['gap'])} (pair-weighted {_fmt(row.get('gap_by_pairs'))}) "
            f"CI {_fmt(row['ci_low'])} to {_fmt(row['ci_high'])} "
            f"types {row['types']} pairs {row['pairs']} controls {row.get('controls', 0)} "
            f"groups {row.get('groups', 0)}",
            flush=True,
        )


def main() -> None:
    import sys

    from db import SessionLocal
    from training.rhyme_pair_sense import load_explore
    from training.sound_sense_hypothesis import rhyme_key

    db = SessionLocal()
    try:
        index, mat, good, n_rows, n_explore = load_explore(db)
    finally:
        db.close()
    print(f"Exploratory rows {n_explore} of {n_rows}. Indexed lines {len(index.lines)}.", flush=True)
    instances = couplet_instances(index, rhyme_key, good)
    print(f"Two-line couplets {len(instances)}.", flush=True)
    if len(sys.argv) > 1 and sys.argv[1] == "topic":
        from training.couplet_overlap import collect, score_links

        print("Deleting end words and embedding the remainders.", flush=True)
        masked = masked_matrix(index, instances)
        bundle = collect(instances, np.random.default_rng(RUN_SEED + 1))
        score_links(bundle, masked)
        wanted = frozenset(("fed", "led"))
        fed = [item for item in instances if item["words"] == wanted]
        print(f"fed/led couplets in the exploratory poems: {len(fed)}.", flush=True)
        for item in fed:
            print(f"  {item['source']}: {item['text'].get('fed', '')[:110]}", flush=True)
            print(f"  {item['source']}: {item['text'].get('led', '')[:110]}", flush=True)
        for row in bundle["full"]:
            if row["words"] == wanted:
                print(f"  pair {row['place']}: {_fmt(row['score'])}", flush=True)
        return
    print("Deleting end words. Other words stay.", flush=True)
    masked = masked_matrix(index, instances)
    for found in _sections(instances, mat, masked):
        _print_section(found)


if __name__ == "__main__":
    main()
