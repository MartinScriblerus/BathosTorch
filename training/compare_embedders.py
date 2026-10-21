"""
Score several open embedding models on the Sense pad, same Asks, same pool.

Report-only. Nothing here changes the live model (ml.py stays MiniLM).
The pad's Asks are the exam: no model here is trained on them.

  python -m training.compare_embedders --pad sense_pad.jsonl
  python -m training.compare_embedders --models BAAI/bge-small-en-v1.5
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from typing import Any, Optional, Sequence

from training.eval_sense_pad import (
    ask_display_map,
    candidate_pool,
    lexical_overlap,
    load_sense_pad,
    qrels_for_asks,
)

# (name, query prefix, passage prefix). Open weights, all small enough for a laptop CPU.
MODELS: tuple[tuple[str, str, str], ...] = (
    ("sentence-transformers/all-MiniLM-L6-v2", "", ""),  # the current model
    ("BAAI/bge-small-en-v1.5", "", ""),
    ("thenlper/gte-small", "", ""),
    ("sentence-transformers/all-mpnet-base-v2", "", ""),
    ("BAAI/bge-base-en-v1.5", "", ""),
    ("intfloat/e5-base-v2", "query: ", "query: "),  # symmetric use
    ("BAAI/bge-large-en-v1.5", "", ""),
)


def _rr(ranked: Sequence[str], gold: set[str]) -> float:
    for i, rid in enumerate(ranked, 1):
        if rid in gold:
            return 1.0 / i
    return 0.0


def score_model(
    rows: Sequence[dict[str, Any]],
    encode,
    q_prefix: str = "",
    p_prefix: str = "",
) -> dict[str, Any]:
    """encode(list[str]) -> L2-normalised matrix. Returns MRR, R@5 and pole separation."""
    import numpy as np

    disp = ask_display_map(rows)
    norms = sorted({str(r["ask_norm"]) for r in rows})
    sim = qrels_for_asks(rows, norms, relation="similar")
    opp = qrels_for_asks(rows, norms, relation="opposite")
    pool = candidate_pool(rows)
    ids = [str(c["id"]) for c in pool]
    pos = {rid: i for i, rid in enumerate(ids)}
    doc = encode([p_prefix + str(c.get("line_text") or "") for c in pool])
    ask_vec = {
        a: encode([q_prefix + (disp.get(a) or a)])[0] for a in sorted(set(sim) | set(opp))
    }

    rrs, hit5 = [], []
    per_ask: dict[str, float] = {}
    for a, gold in sim.items():
        s = doc @ ask_vec[a]
        ranked = [ids[j] for j in np.argsort(-s)]
        rrs.append(_rr(ranked, gold))
        per_ask[a] = rrs[-1]
        hit5.append(1.0 if set(ranked[:5]) & gold else 0.0)

    by_text = {str(c["id"]): str(c.get("line_text") or "") for c in pool}
    sims: dict[str, list[float]] = {"similar": [], "opposite": []}
    sims_mismatch: dict[str, list[float]] = {"similar": [], "opposite": []}
    by_ask_cos: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for rel, qr in (("similar", sim), ("opposite", opp)):
        for a, gold in qr.items():
            for rid in gold:
                c = float(doc[pos[rid]] @ ask_vec[a])
                sims[rel].append(c)
                by_ask_cos[a][rel].append(c)
                if not lexical_overlap(disp.get(a) or a, by_text[rid]):
                    sims_mismatch[rel].append(c)
    both = [v for v in by_ask_cos.values() if v["similar"] and v["opposite"]]
    wins = sum(1 for v in both if statistics.mean(v["similar"]) > statistics.mean(v["opposite"]))

    def gap(d: dict[str, list[float]]) -> Optional[float]:
        if not d["similar"] or not d["opposite"]:
            return None
        return round(statistics.mean(d["similar"]) - statistics.mean(d["opposite"]), 4)

    # Raw gaps are not comparable across models (cosine scales differ).
    # Divide by the spread of all pad cosines so the gap reads in standard deviations.
    allc = sims["similar"] + sims["opposite"]
    spread = statistics.pstdev(allc) if len(allc) > 1 else None
    g_mis = gap(sims_mismatch)
    return {
        "per_ask_RR": per_ask,
        "n_asks": len(rrs),
        "pool": len(pool),
        "MRR": round(statistics.mean(rrs), 4),
        "Recall@5": round(statistics.mean(hit5), 4),
        "pole_gap": gap(sims),
        "pole_gap_mismatch": g_mis,
        "pole_gap_mismatch_in_sd": (
            round(g_mis / spread, 2) if g_mis is not None and spread else None
        ),
        "same_ask_pole_wins": f"{wins}/{len(both)}",
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pad", default="sense_pad.jsonl")
    ap.add_argument("--models", nargs="*", help="override the model list")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    from sentence_transformers import SentenceTransformer

    rows = load_sense_pad(args.pad)
    chosen = (
        [(m, "", "") for m in args.models]
        if args.models
        else list(MODELS)
    )
    results = []
    for name, qp, pp in chosen:
        try:
            model = SentenceTransformer(name, device="cpu").float()  # some checkpoints are float16
            n_params = sum(p.numel() for p in model.parameters())
            enc = lambda texts, m=model: m.encode(  # noqa: E731
                list(texts), normalize_embeddings=True, show_progress_bar=False
            )
            out = score_model(rows, enc, qp, pp)
            out["model"] = name
            out["params_m"] = round(n_params / 1e6)
        except Exception as e:  # keep going; one bad download should not end the run
            out = {"model": name, "error": f"{type(e).__name__}: {e}"[:200]}
        results.append(out)
        print(json.dumps({k: v for k, v in out.items() if k != "per_ask_RR"}), flush=True)
        try:
            del model
        except NameError:
            pass
    # Paired by Ask: is each model's MRR really above the first model's?
    from training.eval_sound import paired_bootstrap

    base = next((r for r in results if "per_ask_RR" in r), None)
    for r in results:
        if base is None or r is base or "per_ask_RR" not in r:
            continue
        keys = sorted(set(base["per_ask_RR"]) & set(r["per_ask_RR"]))
        t = paired_bootstrap(
            [r["per_ask_RR"][k] for k in keys], [base["per_ask_RR"][k] for k in keys]
        )
        print(
            f"{r['model']} minus {base['model']}: MRR {t['delta']:+.3f} "
            f"CI {t['ci95']} {'significant' if t['significant'] else 'within noise'}",
            flush=True,
        )
    if args.json:
        print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
