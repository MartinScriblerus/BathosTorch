"""Near-duplicate check between the reserved fifth and the exploratory rows.

No sense gap is computed. A reserved line leaks when an exploratory line has
the same tokens, cosine at least 0.95, or token Jaccard at least 0.9.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from training.sound_sense_hypothesis import (
    annotation_line,
    is_confirmation_row,
    looks_latin,
    tokens_of,
    verse_category,
)

COSINE = 0.95
JACCARD = 0.9


def token_jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    if not left and not right:
        return 1.0
    union = len(left | right)
    if union == 0:
        return 0.0
    return len(left & right) / union


def _usable(row: dict) -> bool:
    text = str(row.get("text") or "")
    category = str(row.get("category") or row.get("source") or "")
    if not verse_category(category):
        return False
    if annotation_line(text):
        return False
    toks = tokens_of(text)
    if len(toks) < 3:
        return False
    if looks_latin(text, toks):
        return False
    return True


def _leak_kind(reserved: dict, other: dict) -> str:
    if reserved.get("source") != other.get("source"):
        return "different edition"
    if str(reserved.get("category") or "") != str(other.get("category") or ""):
        return "same edition, different text"
    if reserved.get("book") != other.get("book"):
        return "same text, different book"
    return "same poem group"


def audit(rows: list[dict], confirm=is_confirmation_row) -> dict:
    kept = [row for row in rows if _usable(row) and row.get("embedding")]
    reserved = [row for row in kept if confirm(row)]
    explore = [row for row in kept if not confirm(row)]
    explore_seq = [tuple(tokens_of(str(row.get("text") or ""))) for row in explore]
    explore_sets = [frozenset(seq) for seq in explore_seq]
    reserved_seq = [tuple(tokens_of(str(row.get("text") or ""))) for row in reserved]
    reserved_sets = [frozenset(seq) for seq in reserved_seq]
    exact = {}
    for i, seq in enumerate(explore_seq):
        exact.setdefault(seq, i)
    df: Counter = Counter()
    for toks in explore_sets:
        df.update(toks)
    postings: dict[str, list[int]] = defaultdict(list)
    for i, toks in enumerate(explore_sets):
        if not toks:
            continue
        rare = min(toks, key=lambda tok: (df[tok], tok))
        postings[rare].append(i)
    dim = None
    for row in explore:
        emb = row.get("embedding")
        if emb:
            dim = len(emb)
            break
    mat = np.zeros((len(explore), dim or 1), dtype=np.float32)
    for i, row in enumerate(explore):
        emb = row.get("embedding")
        if emb and len(emb) == mat.shape[1]:
            mat[i] = np.asarray(emb, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat = mat / np.clip(norms, 1e-8, None)
    hit_exact = 0
    hit_cosine = 0
    hit_jaccard = 0
    hit_any = 0
    kinds: Counter = Counter()
    sources: Counter = Counter()
    examples = []
    batch = 256
    res_mat = np.zeros((len(reserved), mat.shape[1]), dtype=np.float32)
    for i, row in enumerate(reserved):
        emb = row.get("embedding")
        if emb and len(emb) == res_mat.shape[1]:
            res_mat[i] = np.asarray(emb, dtype=np.float32)
    res_norms = np.linalg.norm(res_mat, axis=1, keepdims=True)
    res_mat = res_mat / np.clip(res_norms, 1e-8, None)
    cosine_match = np.zeros(len(reserved), dtype=bool)
    cosine_at = np.full(len(reserved), -1, dtype=np.int32)
    for start in range(0, len(reserved), batch):
        sims = res_mat[start : start + batch] @ mat.T
        if sims.size == 0:
            continue
        best = np.argmax(sims, axis=1)
        top = sims[np.arange(best.size), best]
        for offset, score, col in zip(range(best.size), top, best):
            if float(score) >= COSINE:
                cosine_match[start + offset] = True
                cosine_at[start + offset] = int(col)
    for i, row in enumerate(reserved):
        sig = reserved_seq[i]
        exact_i = exact.get(sig)
        jac_i = None
        rare_tokens = sorted(reserved_sets[i], key=lambda tok: (df.get(tok, 10**9), tok))[:3]
        seen = set()
        for tok in rare_tokens:
            for j in postings.get(tok, ()):
                if j in seen:
                    continue
                seen.add(j)
                if abs(len(reserved_sets[i]) - len(explore_sets[j])) > max(2, 0.2 * max(len(reserved_sets[i]), len(explore_sets[j]))):
                    continue
                if token_jaccard(reserved_sets[i], explore_sets[j]) >= JACCARD:
                    jac_i = j
                    break
            if jac_i is not None:
                break
        cos_i = int(cosine_at[i]) if cosine_match[i] else None
        if exact_i is None and jac_i is None and cos_i is None:
            continue
        hit_any += 1
        if exact_i is not None:
            hit_exact += 1
        if jac_i is not None:
            hit_jaccard += 1
        if cos_i is not None:
            hit_cosine += 1
        other_i = exact_i if exact_i is not None else jac_i if jac_i is not None else cos_i
        kind = _leak_kind(row, explore[other_i])
        kinds[kind] += 1
        sources[f"{kind} | {row.get('source')} → {explore[other_i].get('source')}"] += 1
        if len(examples) < 12:
            examples.append(
                {
                    "kind": kind,
                    "reserved": f"{row.get('source')} | {row.get('category')} | book {row.get('book')} | L{row.get('line_number')}",
                    "exploratory": (
                        f"{explore[other_i].get('source')} | {explore[other_i].get('category')} | "
                        f"book {explore[other_i].get('book')} | L{explore[other_i].get('line_number')}"
                    ),
                    "exact": exact_i is not None,
                    "jaccard": jac_i is not None,
                    "cosine": cos_i is not None,
                    "text": " ".join(str(row.get("text") or "").split())[:180],
                }
            )
    return {
        "reserved": len(reserved),
        "exploratory": len(explore),
        "near_duplicate": hit_any,
        "exact": hit_exact,
        "jaccard": hit_jaccard,
        "cosine": hit_cosine,
        "kinds": dict(kinds),
        "sources": dict(sources),
        "examples": examples,
    }


def _print_report(name: str, report: dict) -> None:
    print(f"Split: {name}.", flush=True)
    print(
        f"Verse lines: reserved {report['reserved']}, exploratory {report['exploratory']}.",
        flush=True,
    )
    print(
        f"Reserved lines with a near-duplicate in the exploratory set: {report['near_duplicate']}. "
        f"Exact token match {report['exact']}. Jaccard ≥ {JACCARD:.1f} {report['jaccard']}. "
        f"Cosine ≥ {COSINE:.2f} {report['cosine']}.",
        flush=True,
    )
    for kind, count in sorted(report["kinds"].items()):
        print(f"  {kind}: {count}", flush=True)
    for label, count in sorted(report["sources"].items(), key=lambda item: (-item[1], item[0])):
        print(f"    {count} {label}", flush=True)
    for item in report["examples"]:
        flags = []
        if item["exact"]:
            flags.append("exact")
        if item["jaccard"]:
            flags.append("jaccard")
        if item["cosine"]:
            flags.append("cosine")
        print(f"  {item['kind']} ({', '.join(flags)})", flush=True)
        print(f"    reserved {item['reserved']}", flush=True)
        print(f"    exploratory {item['exploratory']}", flush=True)
        print(f"    {item['text']}", flush=True)


def main() -> None:
    from db import SessionLocal
    from training.sound_sense_hypothesis import is_poem_group_confirmation, load_poem_rows

    print("Leakage audit. No sense gap. The reserved rows are compared, not scored.", flush=True)
    db = SessionLocal()
    try:
        rows = load_poem_rows(db)
    finally:
        db.close()
    print("Poem-group split (edition, text, and book). This is the split the earlier numbers used.", flush=True)
    _print_report("poem group", audit(rows, is_poem_group_confirmation))
    print("Text-family split (one work in one edition, all books together). Not scored.", flush=True)
    _print_report("text family", audit(rows, is_confirmation_row))


if __name__ == "__main__":
    main()
