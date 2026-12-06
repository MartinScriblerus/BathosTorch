"""
Hermetic Sense@k on the Sense pad (Ask ↔ passage Motif gold).

Closed-book baseline: stock Sense SLM (gte-small) cosine ranks **pad passages
only** — no Postgres retrieve, Motif inject, widen, or claim bar. Report-only;
does not tune live floors.

Gold = Similar / Contrary marks. Pool = all pad passages (other Asks are
distractors). Hold out by Ask so Motif siblings do not leak.

Contrary headline = axis / pair separation (not farthest-cosine). Legacy
farthest ranking stays a weak diagnostic only.

nDCG@5/@10 run only when Motif-fit ranks 1–5 exist on the pad; otherwise blocked.
Sound IR (`training/eval_sound.py`) is untouched.

CLI
---
  python -m training.eval_sense_pad
  python -m training.eval_sense_pad --pad sense_pad.jsonl --json
  python -m training.eval_sense_pad --skip-embed   # split + inventory only
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from training.eval_sound import (
    DEFAULT_KS,
    average_precision,
    recall_at_k,
    reciprocal_rank,
)
from training.sense_ir_figures import write_sense_ir_run
from training.sense_ir_metrics import (
    NDCG_KS,
    graded_ndcg_at_k,
    grades_from_ranks,
    motif_fit_grades_ready,
    ndcg_block_note,
    parse_motif_fit_rank,
)

# Hit@k / Precision@k use the same k grid as Sound's DEFAULT_KS plus 20.
SENSE_KS = tuple(sorted(set(DEFAULT_KS) | {20}))
EMBEDDER_NOTE = (
    "Hermetic Sense@k: gte-small (Sense SLM) cosine on the Sense-pad pool only. "
    "Not corpus retrieve; not Sound IR; MiniLM is legacy rollback only."
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PAD = REPO_ROOT / "sense_pad.jsonl"
PAD_RELATIONS = frozenset({"similar", "opposite"})


def normalize_ask(ask: str) -> str:
    return " ".join(ask.strip().lower().split())


def _row_from_obj(obj: Mapping[str, Any], *, fallback_id: str) -> dict[str, Any] | None:
    if obj.get("record_type") != "sense_gold":
        return None
    ask = str(obj.get("ask") or "").strip()
    text = str(obj.get("line_text") or "").strip()
    rel = str(obj.get("relation") or "").strip().lower()
    if rel in {"contrary", "opposite"}:
        rel = "opposite"
    elif rel != "similar":
        return None
    if not ask or not text:
        return None
    rank = parse_motif_fit_rank(obj.get("rank"))
    # Ask-level meta for ablation slices / FT export (not live retrieve).
    # ``polysemous`` is canonical; legacy pad rows may still say ``polysemy``.
    poly_raw = obj.get("polysemous", obj.get("polysemy"))
    polysemous = bool(poly_raw) if poly_raw is not None else False
    ana_raw = obj.get("anachronism")
    anachronism = bool(ana_raw) if ana_raw is not None else False
    gloss = "" if obj.get("gloss") is None else str(obj.get("gloss") or "")
    return {
        "id": str(obj.get("id") or fallback_id),
        "ask": ask,
        "ask_norm": normalize_ask(ask),
        "relation": rel,
        "line_text": text,
        "unit": str(obj.get("unit") or "line"),
        "source": obj.get("source"),
        "work_title": obj.get("work_title"),
        "split": str(obj.get("split") or "train"),
        # Motif-fit 1…N (1 = best); optional match_kind / voice for ablation strata.
        "rank": rank,
        "match_kind": (
            str(obj.get("match_kind")).strip().lower().replace("-", "_")
            if obj.get("match_kind")
            else None
        ),
        # Annotation strata only (not used by live retrieve / SLM prompts).
        "satiric": bool(obj.get("satiric")) if obj.get("satiric") is not None else False,
        "mild_orthogonal": bool(obj.get("mild_orthogonal")) if obj.get("mild_orthogonal") is not None else False,
        "persona": bool(obj.get("persona")) if obj.get("persona") is not None else False,
        "polysemous": polysemous,
        "anachronism": anachronism,
        "gloss": gloss,
    }


def load_sense_pad_text(text: str) -> list[dict[str, Any]]:
    """Parse sense_gold JSONL text; keep Similar / Contrary only."""
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        t = line.strip()
        if not t:
            continue
        try:
            obj = json.loads(t)
        except json.JSONDecodeError:
            continue
        row = _row_from_obj(obj, fallback_id=f"pad_{len(rows)}")
        if row:
            rows.append(row)
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for row in rows:
        if row["relation"] in {"similar", "opposite"}:
            counts[(str(row["ask_norm"]), str(row["relation"]))] += 1
    for row in rows:
        key = (str(row["ask_norm"]), str(row["relation"]))
        if counts.get(key) == 1:
            row["rank"] = 1
    return rows


def load_sense_pad(path: Path | str) -> list[dict[str, Any]]:
    """Load sense_gold rows; keep Similar / Contrary only."""
    p = Path(path)
    if not p.is_file():
        return []
    return load_sense_pad_text(p.read_text(encoding="utf-8"))


def distinct_asks(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for r in rows:
        a = str(r.get("ask_norm") or normalize_ask(str(r.get("ask") or "")))
        if a and a not in seen:
            seen.add(a)
            out.append(a)
    return out


def holdout_asks(
    asks: Sequence[str],
    *,
    test_ratio: float = 0.2,
    seed: int = 42,
    min_test: int = 1,
) -> tuple[list[str], list[str], str]:
    """
    Hold out ~test_ratio of Asks. Returns (train_asks, test_asks, policy note).
    """
    uniq = sorted(set(asks))
    if len(uniq) < 2:
        return [], list(uniq), "single_ask:all_test"
    rng = random.Random(seed)
    shuffled = list(uniq)
    rng.shuffle(shuffled)
    n_test = max(min_test, int(round(len(shuffled) * test_ratio)))
    n_test = min(n_test, len(shuffled) - 1)  # keep ≥1 train Ask for hermetic story
    test = sorted(shuffled[:n_test])
    train = sorted(shuffled[n_test:])
    return train, test, f"ask_holdout:ratio={test_ratio}:seed={seed}:n_test={len(test)}"


def pad_inventory(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_rel: dict[str, int] = defaultdict(int)
    by_unit: dict[str, int] = defaultdict(int)
    asks = distinct_asks(rows)
    n_poly = n_ana = n_sat = n_mild = n_gloss = 0
    seen_ask: set[str] = set()
    for r in rows:
        by_rel[str(r.get("relation"))] += 1
        by_unit[str(r.get("unit") or "line")] += 1
        if r.get("satiric"):
            n_sat += 1
        if r.get("mild_orthogonal"):
            n_mild += 1
        a = str(r.get("ask_norm") or "")
        if a and a not in seen_ask:
            seen_ask.add(a)
            if r.get("polysemous"):
                n_poly += 1
            if r.get("anachronism"):
                n_ana += 1
            if str(r.get("gloss") or "").strip():
                n_gloss += 1
    return {
        "n_rows": len(rows),
        "n_asks": len(asks),
        "by_relation": dict(by_rel),
        "by_unit": dict(by_unit),
        "n_asks_polysemous": n_poly,
        "n_asks_anachronism": n_ana,
        "n_asks_with_gloss": n_gloss,
        "n_passages_satiric": n_sat,
        "n_passages_mild_orthogonal": n_mild,
    }


def ask_annotation_meta(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """ask_norm → {polysemous, anachronism, gloss} (OR across rows; gloss = first non-empty)."""
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        a = str(r.get("ask_norm") or normalize_ask(str(r.get("ask") or "")))
        if not a:
            continue
        meta = out.setdefault(
            a,
            {"polysemous": False, "anachronism": False, "gloss": ""},
        )
        if r.get("polysemous"):
            meta["polysemous"] = True
        if r.get("anachronism"):
            meta["anachronism"] = True
        g = str(r.get("gloss") or "").strip()
        if g and not meta["gloss"]:
            meta["gloss"] = g
    return out


def score_annotation_slices(
    rows: Sequence[Mapping[str, Any]],
    ask_norms: Sequence[str],
    ask_display: Mapping[str, str],
    pool: Sequence[Mapping[str, Any]],
    rank_fn: RankFn,
    *,
    relation: str = "similar",
    ks: Sequence[int] = SENSE_KS,
    ndcg_ready: bool = False,
) -> dict[str, Any]:
    """MRR / MAP / Recall / nDCG on annotation slices (gloss never enters rank_fn)."""
    meta = ask_annotation_meta(rows)
    want = set(ask_norms)
    monosemous = sorted(
        a
        for a in want
        if not meta.get(a, {}).get("polysemous")
        and not meta.get(a, {}).get("anachronism")
    )
    polysemous = sorted(a for a in want if meta.get(a, {}).get("polysemous"))
    anachronism = sorted(a for a in want if meta.get(a, {}).get("anachronism"))

    def _block(
        asks: Sequence[str],
        *,
        passage_field: str | None = None,
    ) -> dict[str, Any]:
        if passage_field:
            qrels: dict[str, set[str]] = defaultdict(set)
            grades_src: dict[str, dict[str, int]] = defaultdict(dict)
            for r in rows:
                if r.get("relation") != relation or not r.get(passage_field):
                    continue
                a = str(r.get("ask_norm") or "")
                if a not in want:
                    continue
                rid = str(r["id"])
                qrels[a].add(rid)
                rank = parse_motif_fit_rank(r.get("rank"))
                if rank is not None:
                    grades_src[a][rid] = rank
            graded = {a: grades_from_ranks(ranks) for a, ranks in grades_src.items()}
        else:
            qrels = qrels_for_asks(rows, asks, relation=relation)
            graded = graded_qrels_for_asks(rows, asks, relation=relation)
        block = score_qrels(
            qrels,
            ask_display,
            pool,
            rank_fn,
            ks=ks,
            graded_qrels=graded,
            ndcg_ready=ndcg_ready,
        )
        block["n_asks_in_slice"] = len(asks) if not passage_field else len(qrels)
        return block

    return {
        "note": (
            "Diagnostic Ask/passage slices. Gloss is pad metadata only — "
            "never passed to the embedder or rank_fn. "
            "monosemous = ¬polysemous ∧ ¬anachronism; "
            "polysemous / anachronism may overlap; "
            "satiric / mild_orthogonal = passage-level gold only."
        ),
        "monosemous": _block(monosemous),
        "polysemous": _block(polysemous),
        "anachronism": _block(anachronism),
        "satiric": _block([], passage_field="satiric"),
        "mild_orthogonal": _block([], passage_field="mild_orthogonal"),
    }


def qrels_for_asks(
    rows: Sequence[Mapping[str, Any]],
    ask_norms: Sequence[str],
    *,
    relation: str,
) -> dict[str, set[str]]:
    """Query key = ask_norm; relevant = passage ids for that Ask + axis."""
    want = set(ask_norms)
    qrels: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        if r.get("relation") != relation:
            continue
        a = str(r.get("ask_norm") or "")
        if a not in want:
            continue
        qrels[a].add(str(r["id"]))
    return dict(qrels)


def graded_qrels_for_asks(
    rows: Sequence[Mapping[str, Any]],
    ask_norms: Sequence[str],
    *,
    relation: str,
) -> dict[str, dict[str, float]]:
    """ask_norm → {passage_id: DCG gain}. Rank 1 = best; unranked omitted."""
    want = set(ask_norms)
    ranks_by_ask: dict[str, dict[str, int]] = defaultdict(dict)
    for r in rows:
        if r.get("relation") != relation:
            continue
        a = str(r.get("ask_norm") or "")
        if a not in want:
            continue
        rank = parse_motif_fit_rank(r.get("rank"))
        if rank is None:
            continue
        ranks_by_ask[a][str(r["id"])] = rank
    return {a: grades_from_ranks(ranks) for a, ranks in ranks_by_ask.items()}


def candidate_pool(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Deduped passages for ranking (id → first row)."""
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        rid = str(r["id"])
        if rid not in out:
            out[rid] = dict(r)
    return list(out.values())


RankFn = Callable[[str, Sequence[Mapping[str, Any]]], list[tuple[str, float]]]


def rank_by_cosine(
    ask_text: str,
    candidates: Sequence[Mapping[str, Any]],
    *,
    ascending: bool = False,
    embed_fn: Optional[Callable[[list[str]], Any]] = None,
    cand_vecs: Any = None,
) -> list[tuple[str, float]]:
    """
    MiniLM cosine Ask→passage. Similar = high first; Contrary = low first.
    Pass cand_vecs (tensor aligned with candidates) to avoid re-embedding the pool.
    """
    import torch
    import torch.nn.functional as F

    if embed_fn is None:
        import ml

        embed_fn = lambda texts: ml.embed(texts).detach().cpu()  # noqa: E731

    ids = [str(c.get("id") or "") for c in candidates]
    if cand_vecs is None:
        texts = [ask_text] + [str(c.get("line_text") or "") for c in candidates]
        vecs = embed_fn(texts)
        if vecs is None or len(vecs) < 2:
            return []
        q = vecs[0]
        doc = vecs[1:]
    else:
        q = embed_fn([ask_text])[0]
        doc = cand_vecs
        if not torch.is_tensor(q):
            q = torch.as_tensor(q)
        if not torch.is_tensor(doc):
            doc = torch.as_tensor(doc)
    sims = F.cosine_similarity(q.unsqueeze(0), doc)
    ranked = [(ids[i], float(sims[i])) for i in range(len(ids)) if ids[i]]
    ranked.sort(key=lambda t: t[1], reverse=not ascending)
    return ranked


def score_qrels(
    qrels: Mapping[str, set[str]],
    ask_display: Mapping[str, str],
    pool: Sequence[Mapping[str, Any]],
    rank_fn: RankFn,
    *,
    ks: Sequence[int] = SENSE_KS,
    graded_qrels: Optional[Mapping[str, Mapping[str, float]]] = None,
    ndcg_ready: bool = False,
) -> dict[str, Any]:
    if not qrels:
        return {"n_queries": 0, "metrics": {}, "note": "No queries"}

    mrrs: list[float] = []
    maps: list[float] = []
    per_k_recall = {k: [] for k in ks}
    per_k_hit = {k: [] for k in ks}
    per_k_prec = {k: [] for k in ks}
    per_k_ndcg = {k: [] for k in NDCG_KS}
    per_ask_rr: dict[str, float] = {}
    gold_missing = 0
    graded = graded_qrels or {}

    for ask_norm, rel_ids in qrels.items():
        ask_text = ask_display.get(ask_norm) or ask_norm
        ranked = rank_fn(ask_text, pool)
        ranked_ids = [i for i, _ in ranked]
        present = rel_ids & set(ranked_ids)
        if not present:
            gold_missing += 1
            continue
        rr = reciprocal_rank(ranked_ids, rel_ids)
        mrrs.append(rr)
        per_ask_rr[ask_norm] = rr
        maps.append(average_precision(ranked_ids, rel_ids))
        n_gold = len(rel_ids)
        for k in ks:
            per_k_recall[k].append(recall_at_k(ranked_ids, rel_ids, k))
            hit = 1.0 if any(i in rel_ids for i in ranked_ids[:k]) else 0.0
            per_k_hit[k].append(hit)
            found = sum(1 for i in ranked_ids[:k] if i in rel_ids)
            per_k_prec[k].append(found / k if k else 0.0)
        if ndcg_ready:
            grades = graded.get(ask_norm) or {}
            # Only judged (ranked) passages contribute gains; unranked ≠ fake 2–5.
            if grades:
                for k in NDCG_KS:
                    per_k_ndcg[k].append(graded_ndcg_at_k(ranked_ids, grades, k))

    def mean(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    metrics: dict[str, float] = {
        "MRR": round(mean(mrrs), 4),
        "MAP": round(mean(maps), 4),
    }
    for k in ks:
        metrics[f"Recall@{k}"] = round(mean(per_k_recall[k]), 4)
        metrics[f"Hit@{k}"] = round(mean(per_k_hit[k]), 4)
        metrics[f"Precision@{k}"] = round(mean(per_k_prec[k]), 4)
    ndcg_included = False
    if ndcg_ready and any(per_k_ndcg[k] for k in NDCG_KS):
        for k in NDCG_KS:
            metrics[f"nDCG@{k}"] = round(mean(per_k_ndcg[k]), 4)
        ndcg_included = True

    return {
        "n_queries": len(qrels),
        "n_scored": len(mrrs),
        "n_gold_missing_from_pool": gold_missing,
        "n_candidates": len(pool),
        "metrics": metrics,
        "per_ask_RR": per_ask_rr,
        "ndcg_included": ndcg_included,
    }


N_BOOT = 2000


def ask_bootstrap_mean(per_ask: Mapping[str, float], *, seed: int = 42) -> Optional[list[float]]:
    """95% interval of a mean that has one value per Ask. Asks are resampled, not rows."""
    values = [float(v) for v in per_ask.values()]
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(N_BOOT))
    return [round(means[int(0.025 * N_BOOT)], 4), round(means[int(0.975 * N_BOOT) - 1], 4)]


def ask_bootstrap_gap(
    similar_by_ask: Mapping[str, Sequence[float]],
    contrary_by_ask: Mapping[str, Sequence[float]],
    *,
    seed: int = 42,
) -> Optional[list[float]]:
    """95% interval of mean(Similar cosine) minus mean(Contrary cosine), resampling Asks.

    Pairs from one Ask share a topic, so they are one draw, not several.
    """
    asks = sorted(set(similar_by_ask) | set(contrary_by_ask))
    if len(asks) < 2:
        return None
    rng = random.Random(seed)
    gaps: list[float] = []
    for _ in range(N_BOOT):
        pick = [asks[rng.randrange(len(asks))] for _ in asks]
        sim = [v for a in pick for v in similar_by_ask.get(a, ())]
        opp = [v for a in pick for v in contrary_by_ask.get(a, ())]
        if sim and opp:
            gaps.append(sum(sim) / len(sim) - sum(opp) / len(opp))
    if len(gaps) < 20:
        return None
    gaps.sort()
    return [round(gaps[int(0.025 * len(gaps))], 4), round(gaps[int(0.975 * len(gaps)) - 1], 4)]


def lexical_overlap(ask: str, passage: str) -> bool:
    """The passage uses a word of the Ask, or an inflection of it. A gold line that does not is a mismatch case."""
    from training.sound_sense_hypothesis import FUNCTION_WORDS, lemma_forms, line_has_lemma, tokens_of

    forms: set[str] = set()
    for word in tokens_of(ask):
        if word not in FUNCTION_WORDS:
            forms |= set(lemma_forms(word))
    if not forms:
        return False
    return line_has_lemma(set(tokens_of(passage)), frozenset(forms))


def _stratum(
    similar_by_ask: Mapping[str, Sequence[float]],
    contrary_by_ask: Mapping[str, Sequence[float]],
    *,
    seed: int,
) -> dict[str, Any]:
    sim = [v for vals in similar_by_ask.values() for v in vals]
    opp = [v for vals in contrary_by_ask.values() for v in vals]
    out: dict[str, Any] = {
        "n_similar_pairs": len(sim),
        "n_contrary_pairs": len(opp),
        "n_asks": len(set(similar_by_ask) | set(contrary_by_ask)),
        "mean_similar_cosine": round(sum(sim) / len(sim), 4) if sim else None,
        "mean_contrary_cosine": round(sum(opp) / len(opp), 4) if opp else None,
    }
    if sim and opp:
        out["mean_gap"] = round(sum(sim) / len(sim) - sum(opp) / len(opp), 4)
        out["mean_gap_ci95"] = ask_bootstrap_gap(similar_by_ask, contrary_by_ask, seed=seed)
    return out


def hard_negative_diagnostic(
    qrels: Mapping[str, set[str]],
    ask_display: Mapping[str, str],
    pool: Sequence[Mapping[str, Any]],
    ranked_lists: Mapping[str, Sequence[tuple[str, float]]],
    *,
    mid_lo: float = 0.30,
    mid_hi: float = 0.50,
) -> dict[str, Any]:
    """
    Among Similar queries: how often a mid-cosine non-gold distractor beats
    the first gold hit. Constructed ~S1 pressure — not pad Neither gold.
    """
    beats = 0
    scored = 0
    mid_hits = 0
    for ask_norm, rel_ids in qrels.items():
        ranked = list(ranked_lists.get(ask_norm) or [])
        if not ranked:
            continue
        gold_rank = None
        for i, (cid, _) in enumerate(ranked):
            if cid in rel_ids:
                gold_rank = i
                break
        if gold_rank is None:
            continue
        scored += 1
        # mid-cosine distractors above first gold
        for j, (cid, sim) in enumerate(ranked):
            if j >= gold_rank:
                break
            if cid in rel_ids:
                continue
            if mid_lo <= sim <= mid_hi:
                mid_hits += 1
                beats += 1
                break
    return {
        "n_queries_scored": scored,
        "n_first_gold_beaten_by_mid_cosine": beats,
        "rate_beaten_by_mid": round(beats / scored, 4) if scored else 0.0,
        "mid_band": [mid_lo, mid_hi],
        "note": (
            "Mid-cosine non-gold above first Similar gold — constructed hard-neg "
            "pressure (Greimas ~S1), not Motif pad marks."
        ),
    }


def ask_display_map(rows: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """Prefer Title-Case display Ask for embedding text."""
    out: dict[str, str] = {}
    for r in rows:
        a = str(r.get("ask_norm") or "")
        if a and a not in out:
            out[a] = str(r.get("ask") or a)
    return out


def _sims_for_ids(
    ranked: Sequence[tuple[str, float]],
    ids: set[str],
) -> list[float]:
    want = set(ids)
    return [s for i, s in ranked if i in want]


def axis_separation_diagnostic(
    similar_q: Mapping[str, set[str]],
    contrary_q: Mapping[str, set[str]],
    ranked_high: Mapping[str, Sequence[tuple[str, float]]],
) -> dict[str, Any]:
    """
    Same-Ask Motif opposition: when an Ask has both poles, is Similar gold
    closer than Contrary gold?
    """
    both = sorted(set(similar_q) & set(contrary_q))
    wins = 0
    gaps: list[float] = []
    for ask_norm in both:
        ranked = list(ranked_high.get(ask_norm) or [])
        if not ranked:
            continue
        sim_scores = _sims_for_ids(ranked, similar_q[ask_norm])
        opp_scores = _sims_for_ids(ranked, contrary_q[ask_norm])
        if not sim_scores or not opp_scores:
            continue
        best_sim = max(sim_scores)
        best_opp = max(opp_scores)
        gap = best_sim - best_opp
        gaps.append(gap)
        if best_sim > best_opp:
            wins += 1
    n = len(gaps)
    return {
        "n_asks_with_both_axes": n,
        "n_similar_closer_than_contrary": wins,
        "rate_similar_beats_contrary": round(wins / n, 4) if n else 0.0,
        "mean_gap_similar_minus_contrary": round(sum(gaps) / n, 4) if n else 0.0,
        "note": (
            "Same-Ask check: needs at least one Similar and one Contrary "
            "passage under the *same* Ask. Many pads mark one pole per Ask — "
            "see pair_class_separation when this count is 0."
        ),
    }


def pair_class_separation(
    similar_pairs: Sequence[float],
    contrary_pairs: Sequence[float],
    *,
    seed: int = 42,
    max_pairwise: int = 4000,
) -> dict[str, Any]:
    """
    Pad-style Contrary: one pole per Ask.

    Compare Ask↔passage cosines for Similar marks vs Contrary marks as two
    classes. MiniLM should tend to score Similar pairs higher.
    """
    sim = [float(x) for x in similar_pairs]
    opp = [float(x) for x in contrary_pairs]
    if not sim or not opp:
        return {
            "n_similar_pairs": len(sim),
            "n_contrary_pairs": len(opp),
            "rate_similar_pair_beats_contrary_pair": 0.0,
            "mean_similar_cosine": round(sum(sim) / len(sim), 4) if sim else 0.0,
            "mean_contrary_cosine": round(sum(opp) / len(opp), 4) if opp else 0.0,
            "note": "Need both Similar and Contrary marked pairs.",
        }
    mean_s = sum(sim) / len(sim)
    mean_o = sum(opp) / len(opp)
    # Sample pairwise comparisons if the cartesian product is large.
    rng = random.Random(seed)
    wins = 0
    trials = 0
    if len(sim) * len(opp) <= max_pairwise:
        for a in sim:
            for b in opp:
                trials += 1
                if a > b:
                    wins += 1
    else:
        trials = max_pairwise
        for _ in range(max_pairwise):
            a = rng.choice(sim)
            b = rng.choice(opp)
            if a > b:
                wins += 1
    return {
        "n_similar_pairs": len(sim),
        "n_contrary_pairs": len(opp),
        "mean_similar_cosine": round(mean_s, 4),
        "mean_contrary_cosine": round(mean_o, 4),
        "mean_gap": round(mean_s - mean_o, 4),
        "rate_similar_pair_beats_contrary_pair": round(wins / trials, 4) if trials else 0.0,
        "n_pairwise_trials": trials,
        "note": (
            "Class check for pads that mark one pole per Ask: average "
            "Ask↔passage closeness for Similar marks vs Contrary marks. "
            "Higher Similar mean and rate>0.5 means the Sense SLM (gte-small) "
            "separates the axes."
        ),
    }


def run_hermetic_sense_k(
    rows: Sequence[Mapping[str, Any]],
    *,
    test_ratio: float = 0.2,
    seed: int = 42,
    ks: Sequence[int] = DEFAULT_KS,
    skip_embed: bool = False,
    embed_fn: Optional[Callable[[list[str]], Any]] = None,
) -> dict[str, Any]:
    inv = pad_inventory(rows)
    asks = distinct_asks(rows)
    train_asks, test_asks, split_note = holdout_asks(
        asks, test_ratio=test_ratio, seed=seed
    )
    display = ask_display_map(rows)
    pool = candidate_pool(rows)

    report: dict[str, Any] = {
        "ok": True,
        "inventory": inv,
        "split": {
            "policy": split_note,
            "n_train_asks": len(train_asks),
            "n_test_asks": len(test_asks),
            "test_asks_sample": test_asks[:12],
        },
        "note": (
            "Hermetic Sense@k on pad passages as candidate pool. "
            "Stock gte-small (Sense SLM) cosine only — no live floor tuning."
        ),
        "embedder": "gte-small (Sense SLM)",
    }
    n_graded = sum(1 for r in rows if parse_motif_fit_rank(r.get("rank")) is not None)
    ndcg_ready = motif_fit_grades_ready(rows)
    report["ndcg_gate"] = ndcg_block_note(ready=ndcg_ready, n_graded=n_graded)

    if skip_embed:
        report["skipped"] = "embed"
        report["headline"] = {
            "verdict": "Inventory + Ask holdout only (no embed)",
            "n_test_asks": len(test_asks),
        }
        return report

    try:
        if embed_fn is None:
            import ml

            ml.load_model()
    except Exception as e:
        report["ok"] = False
        report["error"] = f"MiniLM unavailable ({e})"
        report["headline"] = {
            "verdict": "Sense@k skipped — embedder unavailable",
        }
        return report

    # Embed the passage pool once; each Ask is a single forward.
    if embed_fn is None:
        import ml

        _embed = lambda texts: ml.embed(texts).detach().cpu()  # noqa: E731
    else:
        _embed = embed_fn
    pool_texts = [str(c.get("line_text") or "") for c in pool]
    pool_vecs = _embed(pool_texts) if pool_texts else None

    def rank_similar(ask_text: str, cands: Sequence[Mapping[str, Any]]):
        return rank_by_cosine(
            ask_text,
            cands,
            ascending=False,
            embed_fn=_embed,
            cand_vecs=pool_vecs if cands is pool else None,
        )

    def rank_contrary(ask_text: str, cands: Sequence[Mapping[str, Any]]):
        return rank_by_cosine(
            ask_text,
            cands,
            ascending=True,
            embed_fn=_embed,
            cand_vecs=pool_vecs if cands is pool else None,
        )

    similar_q = qrels_for_asks(rows, test_asks, relation="similar")
    contrary_q = qrels_for_asks(rows, test_asks, relation="opposite")
    similar_grades = graded_qrels_for_asks(rows, test_asks, relation="similar")
    contrary_grades = graded_qrels_for_asks(rows, test_asks, relation="opposite")

    similar_block = score_qrels(
        similar_q,
        display,
        pool,
        rank_similar,
        ks=ks,
        graded_qrels=similar_grades,
        ndcg_ready=ndcg_ready,
    )
    # Legacy farthest-first MRR — kept as a weak diagnostic only.
    contrary_farthest = score_qrels(
        contrary_q,
        display,
        pool,
        rank_contrary,
        ks=ks,
        graded_qrels=contrary_grades,
        ndcg_ready=False,  # never headline Contrary via farthest + nDCG
    )
    contrary_farthest["role"] = "legacy_farthest_proxy"
    contrary_farthest["note"] = (
        "Weak proxy: ranks the least similar pad passages first. "
        "Contrary Motif gold is rarely the globally farthest text — "
        "prefer axis_separation."
    )

    ranked_high: dict[str, list[tuple[str, float]]] = {}
    for ask_norm in set(similar_q) | set(contrary_q):
        ranked_high[ask_norm] = rank_similar(
            display.get(ask_norm, ask_norm), pool
        )
    hard_neg = hard_negative_diagnostic(
        similar_q, display, pool, ranked_high
    )

    all_asks = distinct_asks(rows)
    similar_all = qrels_for_asks(rows, all_asks, relation="similar")
    contrary_all = qrels_for_asks(rows, all_asks, relation="opposite")
    both_asks = sorted(set(similar_all) & set(contrary_all))
    ranked_both: dict[str, list[tuple[str, float]]] = {}
    for ask_norm in both_asks:
        ranked_both[ask_norm] = rank_similar(
            display.get(ask_norm, ask_norm), pool
        )
    axis_sep = axis_separation_diagnostic(
        similar_all, contrary_all, ranked_both
    )
    axis_sep["scope"] = "all_asks_with_both_poles"
    axis_sep["n_holdout_asks_with_both"] = len(
        set(similar_q) & set(contrary_q)
    )

    # Pair cosines for class separation (works with one-pole-per-Ask pads).
    id_to_row = {str(r["id"]): r for r in pool}
    sim_pair_scores: list[float] = []
    opp_pair_scores: list[float] = []
    sim_by_ask: dict[str, list[float]] = defaultdict(list)
    opp_by_ask: dict[str, list[float]] = defaultdict(list)
    kinds = ("lexical_overlap", "no_lexical_overlap")
    sim_kind: dict[str, dict[str, list[float]]] = {k: defaultdict(list) for k in kinds}
    opp_kind: dict[str, dict[str, list[float]]] = {k: defaultdict(list) for k in kinds}
    for ask_norm, ids in similar_all.items():
        ranked = ranked_high.get(ask_norm) or rank_similar(
            display.get(ask_norm, ask_norm), pool
        )
        ranked_high[ask_norm] = list(ranked)
        sim_map = {i: s for i, s in ranked}
        for rid in ids:
            if rid in sim_map:
                sim_pair_scores.append(sim_map[rid])
                sim_by_ask[ask_norm].append(sim_map[rid])
                kind = kinds[0] if lexical_overlap(display.get(ask_norm, ask_norm), str(id_to_row[rid].get("line_text") or "")) else kinds[1]
                sim_kind[kind][ask_norm].append(sim_map[rid])
    for ask_norm, ids in contrary_all.items():
        ranked = ranked_high.get(ask_norm) or rank_similar(
            display.get(ask_norm, ask_norm), pool
        )
        ranked_high[ask_norm] = list(ranked)
        sim_map = {i: s for i, s in ranked}
        for rid in ids:
            if rid in sim_map:
                opp_pair_scores.append(sim_map[rid])
                opp_by_ask[ask_norm].append(sim_map[rid])
                kind = kinds[0] if lexical_overlap(display.get(ask_norm, ask_norm), str(id_to_row[rid].get("line_text") or "")) else kinds[1]
                opp_kind[kind][ask_norm].append(sim_map[rid])
    # silence unused if pool rows lack ids
    _ = id_to_row
    pair_sep = pair_class_separation(sim_pair_scores, opp_pair_scores, seed=seed)
    pair_sep["mean_gap_ci95"] = ask_bootstrap_gap(sim_by_ask, opp_by_ask, seed=seed)
    pair_sep["resampled"] = "Asks"
    pair_sep["strata"] = {
        kind: _stratum(sim_kind[kind], opp_kind[kind], seed=seed) for kind in kinds
    }
    pair_sep["strata_note"] = (
        "no_lexical_overlap is the mismatch cases: the gold passage uses none of the Ask's words. "
        "Cosine has the least to go on there."
    )
    # Nothing is tuned on the pad, so the 20% Ask holdout leaves a small test set.
    # The all-Asks block uses every Ask and carries the interval.
    similar_every = score_qrels(
        qrels_for_asks(rows, all_asks, relation="similar"),
        display,
        pool,
        rank_similar,
        ks=ks,
        graded_qrels=graded_qrels_for_asks(rows, all_asks, relation="similar"),
        ndcg_ready=ndcg_ready,
    )
    similar_every["MRR_ci95"] = ask_bootstrap_mean(similar_every.get("per_ask_RR") or {}, seed=seed)
    similar_block["MRR_ci95"] = ask_bootstrap_mean(similar_block.get("per_ask_RR") or {}, seed=seed)
    similar_block["ci95"] = {
        "MRR": similar_block.get("MRR_ci95"),
    }
    similar_every["ci95"] = {"MRR": similar_every.get("MRR_ci95")}

    # Annotation slices (polysemous / anachronism / satiric) — Similar holdout.
    # Gloss is never passed into rank_similar (Ask text only).
    annotation_slices = score_annotation_slices(
        rows,
        test_asks,
        display,
        pool,
        rank_similar,
        relation="similar",
        ks=ks,
        ndcg_ready=ndcg_ready,
    )
    # FT-ready gold rows: preserve ask/passage meta without feeding gloss to retrieve.
    ft_export = [
        {
            "id": r.get("id"),
            "ask": r.get("ask"),
            "ask_norm": r.get("ask_norm"),
            "relation": r.get("relation"),
            "line_text": r.get("line_text"),
            "rank": r.get("rank"),
            "polysemous": bool(r.get("polysemous")),
            "anachronism": bool(r.get("anachronism")),
            "gloss": str(r.get("gloss") or ""),
            "satiric": bool(r.get("satiric")),
            "mild_orthogonal": bool(r.get("mild_orthogonal")),
            "persona": bool(r.get("persona")),
            "source": r.get("source"),
            "work_title": r.get("work_title"),
            "unit": r.get("unit"),
            "split": r.get("split"),
        }
        for r in rows
    ]

    headline_contrary = (
        "axis_separation"
        if axis_sep.get("n_asks_with_both_axes", 0) > 0
        else "pair_class_separation"
    )

    report["similar"] = similar_block
    report["similar_all_asks"] = similar_every
    report["annotation_slices"] = annotation_slices
    report["ft_export_rows"] = ft_export
    report["contrary"] = {
        "headline_metric": headline_contrary,
        "axis_separation": axis_sep,
        "pair_class_separation": pair_sep,
        "legacy_farthest_proxy": contrary_farthest,
        "note": (
            "Contrary headline is axis/pair separation — not farthest Sense-SLM "
            "cosine. Full-pipeline Contrary Hit/MRR/nDCG live in eval_pipeline --mode full."
        ),
    }
    report["hard_negatives"] = hard_neg
    report["headline"] = {
        "verdict": "Hermetic Sense@k (pad passages, Ask holdout, gte-small)",
        "similar_MRR": (similar_block.get("metrics") or {}).get("MRR"),
        "similar_MRR_ci95": similar_block.get("MRR_ci95"),
        "similar_Hit@5": (similar_block.get("metrics") or {}).get("Hit@5"),
        "similar_Hit@10": (similar_block.get("metrics") or {}).get("Hit@10"),
        "similar_nDCG@5": (similar_block.get("metrics") or {}).get("nDCG@5"),
        "similar_nDCG@10": (similar_block.get("metrics") or {}).get("nDCG@10"),
        "ndcg_status": (report.get("ndcg_gate") or {}).get("ndcg_status"),
        "similar_MRR_all_asks": (similar_every.get("metrics") or {}).get("MRR"),
        "similar_MRR_all_asks_ci95": similar_every.get("MRR_ci95"),
        "similar_n_all_asks": similar_every.get("n_scored"),
        "contrary_pair_gap_ci95": pair_sep.get("mean_gap_ci95"),
        "contrary_pair_gap_mismatch_only": (pair_sep.get("strata", {}).get("no_lexical_overlap") or {}).get("mean_gap"),
        "contrary_pair_gap_mismatch_only_ci95": (pair_sep.get("strata", {}).get("no_lexical_overlap") or {}).get("mean_gap_ci95"),
        "contrary_metric": headline_contrary,
        "contrary_axis_rate": axis_sep.get("rate_similar_beats_contrary"),
        "contrary_axis_n": axis_sep.get("n_asks_with_both_axes"),
        "contrary_pair_rate": pair_sep.get(
            "rate_similar_pair_beats_contrary_pair"
        ),
        "contrary_pair_gap": pair_sep.get("mean_gap"),
        "mid_cosine_beat_rate": hard_neg.get("rate_beaten_by_mid"),
        "n_test_asks": len(test_asks),
    }
    return report


def _default_pad_path() -> Path:
    public = REPO_ROOT / "scribler-bot" / "public" / "sense_pad.jsonl"
    if DEFAULT_PAD.is_file():
        return DEFAULT_PAD
    if public.is_file():
        return public
    return DEFAULT_PAD


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Hermetic Sense@k on sense_pad.jsonl")
    ap.add_argument("--pad", type=Path, default=None, help="Path to sense_pad.jsonl")
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-embed", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)

    path = args.pad or _default_pad_path()
    rows = load_sense_pad(path)
    if not rows:
        print(f"No sense_gold Similar/Contrary rows in {path}", file=sys.stderr)
        return 1

    report = run_hermetic_sense_k(
        rows,
        test_ratio=args.test_ratio,
        seed=args.seed,
        skip_embed=args.skip_embed,
        ks=SENSE_KS,
    )
    report["pad"] = str(path)

    if report.get("ok") and not report.get("skipped"):
        sim = report.get("similar") or {}
        sim_all = report.get("similar_all_asks") or {}
        blocks = {}
        if sim.get("metrics"):
            blocks["hermetic"] = {
                "metrics": sim["metrics"],
                "ci95": sim.get("ci95") or {},
            }
        curves = {}
        if sim.get("metrics"):
            curves["hermetic"] = {
                str(k): float(sim["metrics"].get(f"Recall@{k}") or 0)
                for k in (1, 3, 5, 10, 20)
            }
        sense_dir = write_sense_ir_run(
            "hermetic_sense_pad",
            title="Sense IR — hermetic gte-small (Sense SLM)",
            embedder_note=EMBEDDER_NOTE,
            meta={
                "run": "hermetic_sense_pad",
                "pad": Path(path).name,
                "embedder": "gte-small (Sense SLM)",
            },
            blocks=blocks,
            ndcg_gate=report.get("ndcg_gate") or ndcg_block_note(ready=False),
            recall_curves=curves,
            miss_notes=[
                f"Contrary headline: {(report.get('contrary') or {}).get('headline_metric')}",
                (report.get("contrary") or {}).get("note") or "",
            ],
            summary_extra={"hermetic_report": report, "similar_all_asks": sim_all},
        )
        report["sense_ir_figures"] = str(sense_dir / "figures.html")

    if args.json:
        print(json.dumps(report, indent=2))
        return 0 if report.get("ok") else 2

    inv = report.get("inventory") or {}
    split = report.get("split") or {}
    print(f"Pad: {path}")
    print(
        f"Inventory: {inv.get('n_rows')} rows · {inv.get('n_asks')} Asks · "
        f"{inv.get('by_relation')}"
    )
    print(
        f"Holdout: {split.get('policy')} · "
        f"train {split.get('n_train_asks')} / test {split.get('n_test_asks')}"
    )
    gate = report.get("ndcg_gate") or {}
    print(f"nDCG: {gate.get('ndcg_status')} — {gate.get('note')}")
    if report.get("skipped"):
        print("Skipped embed — inventory only.")
        return 0
    if not report.get("ok"):
        print(report.get("error") or "failed", file=sys.stderr)
        return 2

    sim = report.get("similar") or {}
    sm = sim.get("metrics") or {}
    print(
        f"Similar: n={sim.get('n_scored')}/{sim.get('n_queries')} "
        f"MRR={sm.get('MRR')} MAP={sm.get('MAP')} "
        f"Hit@5={sm.get('Hit@5')} Hit@10={sm.get('Hit@10')} "
        f"R@5={sm.get('Recall@5')} R@10={sm.get('Recall@10')}"
        + (
            f" nDCG@5={sm.get('nDCG@5')} nDCG@10={sm.get('nDCG@10')}"
            if sm.get("nDCG@5") is not None
            else " nDCG=blocked"
        )
    )
    slices = report.get("annotation_slices") or {}
    for name in (
        "monosemous",
        "polysemous",
        "anachronism",
        "satiric",
        "mild_orthogonal",
    ):
        block = slices.get(name) or {}
        m = block.get("metrics") or {}
        if not m:
            print(f"  slice {name}: n=0 (no scored Asks)")
            continue
        print(
            f"  slice {name}: n={block.get('n_scored')}/{block.get('n_queries')} "
            f"MRR={m.get('MRR')} MAP={m.get('MAP')} "
            f"R@10={m.get('Recall@10')}"
            + (
                f" nDCG@10={m.get('nDCG@10')}"
                if m.get("nDCG@10") is not None
                else ""
            )
        )
    contra = report.get("contrary") or {}
    ax = contra.get("axis_separation") or {}
    pc = contra.get("pair_class_separation") or {}
    if (ax.get("n_asks_with_both_axes") or 0) > 0:
        print(
            f"Contrary (same-Ask axis): Similar closer than Contrary on "
            f"{ax.get('rate_similar_beats_contrary')} "
            f"({ax.get('n_similar_closer_than_contrary')}/{ax.get('n_asks_with_both_axes')} Asks) "
            f"· mean gap {ax.get('mean_gap_similar_minus_contrary')}"
        )
    print(
        f"Contrary (pair class): mean Similar cos {pc.get('mean_similar_cosine')} vs "
        f"Contrary {pc.get('mean_contrary_cosine')} · gap {pc.get('mean_gap')} · "
        f"P(sim>opp)={pc.get('rate_similar_pair_beats_contrary_pair')} "
        f"({pc.get('n_similar_pairs')}/{pc.get('n_contrary_pairs')} pairs)"
    )
    hn = report.get("hard_negatives") or {}
    print(
        f"Hard-neg (mid-cosine beat first gold): "
        f"{hn.get('rate_beaten_by_mid')} "
        f"({hn.get('n_first_gold_beaten_by_mid_cosine')}/{hn.get('n_queries_scored')})"
    )
    head = report.get("headline") or {}
    print(
        f"Headline: {head.get('verdict')} · similar MRR {head.get('similar_MRR')} "
        f"· contrary {head.get('contrary_metric')} "
        f"{head.get('contrary_pair_rate') or head.get('contrary_axis_rate')}"
    )
    if report.get("sense_ir_figures"):
        print(f"Sense IR figures: {report['sense_ir_figures']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
