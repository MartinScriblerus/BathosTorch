#!/usr/bin/env python3
"""Compare repaired ms-marco CE vs an NLI CE on Contrary (ask, line) pairs.

Standalone. Does not change the pipeline. Labels: none at line level in the
HITL log (foil Keep/Drop only). Uses held vs unfollowed lines from a saved
Contrary SSE dump as a weak proxy, and says so.

Usage:
  PYTHONPATH=backend:. venv/bin/python scripts/eval_nli_vs_msmarco.py \
      [--sse /tmp/sse_live9.txt] [--sse /tmp/sse_kept2.txt]
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))


def _load_pairs_from_sse(path: Path) -> list[dict]:
    evs: list[dict] = []
    for line in path.read_text(errors="ignore").splitlines():
        if not line.startswith("data:"):
            continue
        try:
            evs.append(json.loads(line[5:].strip()))
        except Exception:
            continue
    done = next((e for e in reversed(evs) if e.get("type") == "done"), None)
    if not done:
        return []
    ask = str(done.get("research_interest") or done.get("sense_query") or "").strip()
    out: list[dict] = []
    for h in done.get("citations") or []:
        text = " ".join(
            str(h.get("match_text") or h.get("text") or "").split()
        )[:480]
        pole = str(
            h.get("contrary_concept") or h.get("probe_query") or ""
        ).strip()
        if ask and text:
            out.append(
                {
                    "ask": ask,
                    "pole": pole,
                    "text": text,
                    "label": "held",
                    "src": path.name,
                }
            )
    for h in done.get("unfollowed") or []:
        text = " ".join(
            str(h.get("match_text") or h.get("text") or "").split()
        )[:480]
        pole = str(
            h.get("contrary_concept") or h.get("probe_query") or ""
        ).strip()
        if ask and text:
            out.append(
                {
                    "ask": ask,
                    "pole": pole,
                    "text": text,
                    "label": "aside",
                    "src": path.name,
                }
            )
    return out


def _auc(scores: list[float], labels: list[int]) -> float | None:
    """Mann-Whitney AUC; labels 1 = positive (held)."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    beats = sum(1 for p in pos for n in neg if p > n)
    ties = sum(1 for p in pos for n in neg if p == n)
    return (beats + 0.5 * ties) / (len(pos) * len(neg))


def _suggest_threshold(scores: list[float], labels: list[int], higher_is_keep: bool) -> float:
    """Max Youden on unique scores; return cutoff where score>=t ⇒ keep if higher_is_keep."""
    best_t, best_j = 0.0, -1.0
    for t in sorted(set(scores)):
        tp = fp = tn = fn = 0
        for s, y in zip(scores, labels):
            pred = (s >= t) if higher_is_keep else (s <= t)
            if pred and y:
                tp += 1
            elif pred and not y:
                fp += 1
            elif (not pred) and y:
                fn += 1
            else:
                tn += 1
        sens = tp / (tp + fn) if (tp + fn) else 0.0
        spec = tn / (tn + fp) if (tn + fp) else 0.0
        j = sens + spec - 1.0
        if j > best_j:
            best_j, best_t = j, t
    return best_t


def _stats(name: str, scores: list[float], labels: list[int], higher_is_keep: bool) -> dict:
    held = [s for s, y in zip(scores, labels) if y == 1]
    aside = [s for s, y in zip(scores, labels) if y == 0]
    mean_h = statistics.mean(held) if held else float("nan")
    mean_a = statistics.mean(aside) if aside else float("nan")
    gap = (mean_h - mean_a) if higher_is_keep else (mean_a - mean_h)
    # For AUC, orient so higher = keep
    orient = scores if higher_is_keep else [-s for s in scores]
    auc = _auc(orient, labels)
    thr = _suggest_threshold(scores, labels, higher_is_keep=higher_is_keep)
    return {
        "name": name,
        "n_held": len(held),
        "n_aside": len(aside),
        "mean_held": mean_h,
        "mean_aside": mean_a,
        "gap_keep_minus_drop": (mean_h - mean_a) if higher_is_keep else (mean_h - mean_a),
        "separation_gap": gap,
        "auc": auc,
        "suggested_threshold": thr,
        "higher_is_keep": higher_is_keep,
        "held_minmax": (min(held), max(held)) if held else None,
        "aside_minmax": (min(aside), max(aside)) if aside else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--sse",
        action="append",
        default=[],
        help="Contrary SSE dump with done.citations / unfollowed",
    )
    args = ap.parse_args()
    paths = [Path(p) for p in (args.sse or ["/tmp/sse_live9.txt", "/tmp/sse_kept2.txt"])]
    paths = [p for p in paths if p.is_file()]
    pairs: list[dict] = []
    for p in paths:
        pairs.extend(_load_pairs_from_sse(p))
    # Cap ~30 for a cheap run; keep mix
    held = [p for p in pairs if p["label"] == "held"]
    aside = [p for p in pairs if p["label"] == "aside"]
    pairs = held[:15] + aside[:15]
    if len(pairs) < 8:
        print("Need more Contrary SSE pairs (held+unfollowed). Got:", len(pairs))
        return 1

    print(f"pairs={len(pairs)} held={sum(1 for p in pairs if p['label']=='held')} "
          f"aside={sum(1 for p in pairs if p['label']=='aside')} "
          f"sources={[p.name for p in paths]}")
    print("NOTE: HITL log is foil-level only (no line Keep/Drop). "
          "held=citations, aside=unfollowed — unlabeled proxy, not gold.")

    import research_graph as rg
    from sentence_transformers import CrossEncoder

    t0 = time.perf_counter()
    ms = rg._load_ask_rank_cross_encoder()
    ms_load = time.perf_counter() - t0
    if ms is None:
        print("ms-marco ask-rank CE failed to load")
        return 1
    print(f"ms-marco load+repair: {ms_load:.1f}s model={rg._CONTRARY_CE_MODEL}")

    nli_name = "cross-encoder/nli-MiniLM2-L6-H768"
    t0 = time.perf_counter()
    try:
        nli = CrossEncoder(nli_name, device="cpu")
    except Exception as exc:
        print(f"primary NLI failed ({str(exc)[:120]}); trying deberta-xsmall")
        nli_name = "cross-encoder/nli-deberta-v3-xsmall"
        nli = CrossEncoder(nli_name, device="cpu")
    # repair if NaN like ms-marco
    rg._contrary_ce_probe_and_repair(nli)
    nli_load = time.perf_counter() - t0
    print(f"NLI load: {nli_load:.1f}s model={nli_name}")
    labels_cfg = getattr(nli.model.config, "id2label", {}) or {}
    # map contradiction index
    contr_i = None
    for i, lab in labels_cfg.items():
        if str(lab).lower() == "contradiction":
            contr_i = int(i)
    if contr_i is None:
        contr_i = 0  # many NLI CEs: 0=contradiction
    print(f"NLI id2label={dict(labels_cfg)} contradiction_index={contr_i}")

    # Hypotheses: plain assertion of the Ask (line as premise)
    def hyp_a(ask: str, pole: str) -> str:
        return f"This passage affirms {ask}."

    def hyp_b(ask: str, pole: str) -> str:
        return f"This passage praises {ask}."

    ms_pairs = [
        (rg._contrary_ask_ce_query(p["ask"], p["pole"] or p["ask"]), p["text"])
        for p in pairs
    ]
    t0 = time.perf_counter()
    ms_scores = [float(x) for x in ms.predict(ms_pairs, show_progress_bar=False)]
    ms_pred = time.perf_counter() - t0

    def nli_contr(hyp_fn) -> list[float]:
        batch = [(p["text"], hyp_fn(p["ask"], p["pole"])) for p in pairs]
        # predict returns label scores; for 3-way NLI use predict with apply_softmax
        raw = nli.predict(batch, show_progress_bar=False, apply_softmax=True)
        out: list[float] = []
        for row in raw:
            row = list(row)
            out.append(float(row[contr_i]) if len(row) > contr_i else float(row[0]))
        return out

    t0 = time.perf_counter()
    nli_a = nli_contr(hyp_a)
    nli_b = nli_contr(hyp_b)
    nli_pred = time.perf_counter() - t0
    print(f"predict ms-marco {ms_pred:.2f}s; NLI both templates {nli_pred:.2f}s")

    y = [1 if p["label"] == "held" else 0 for p in pairs]
    # ms-marco: higher logit = more relevant to "{foil}: opposite of {ask}"
    # so higher should track held (keep). Reality may be inverted — report both.
    reports = [
        _stats("ms-marco (higher=keep)", ms_scores, y, higher_is_keep=True),
        _stats("ms-marco (lower=keep)", ms_scores, y, higher_is_keep=False),
        _stats("NLI hypA contradiction P (higher=keep)", nli_a, y, True),
        _stats("NLI hypB contradiction P (higher=keep)", nli_b, y, True),
    ]
    for r in reports:
        print("---", r["name"])
        print(
            f"  held mean={r['mean_held']:.3f} range={r['held_minmax']} | "
            f"aside mean={r['mean_aside']:.3f} range={r['aside_minmax']}"
        )
        print(
            f"  gap(held-aside)={r['gap_keep_minus_drop']:.3f}  "
            f"AUC={r['auc'] if r['auc'] is not None else 'n/a':}  "
            f"suggested_t={r['suggested_threshold']:.3f}"
        )

    # Verdict helpers
    def best_auc(rs):
        return max((r["auc"] or 0.0) for r in rs)

    print("\nVERDICT")
    print(
        f"Models: ms-marco ~{ms_load:.0f}s load; NLI {nli_name} ~{nli_load:.0f}s load. "
        f"Eval is a held-vs-aside proxy on {len(pairs)} lines, not human line labels. "
        f"Best oriented ms-marco AUC={best_auc(reports[:2]):.3f}; "
        f"best NLI AUC={best_auc(reports[2:]):.3f}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
