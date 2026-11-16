"""
Sense (Sense SLM / gte-small) smoke + self-retrieval checks.

Why this exists
---------------
Sound has training/eval_sound.py + UI smoke. Sense had coverage status but no
"did vector search actually work?" check. This script answers:

1) Coverage — do poem/play/prose rows have embeddings?
2) Self-consistency — live embed(text) ≈ stored FLOAT[] (cosine ~1).
   Fast; no full corpus scan. If this fails, model/DB vectors disagree.
3) Motif probes — short period motifs return hits above the Sense floor
   (one full search each — slower; progress printed).
4) Long-Ask compression — headline compresses; motif beats raw paste.

CLI
---
  python -m training.eval_sense
  python -m training.eval_sense --probes pride dulness famine
  python -m training.eval_sense --skip-probes   # coverage + self only (fast)
  python -m training.eval_sense --json

API
---
  POST /scriblerus/ask/smoke
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from typing import Any, Optional, Sequence

import torch
import torch.nn.functional as F

# Default short motifs that ought to find *something* in a Scriblerus dump.
DEFAULT_PROBES = (
    "pride",
    "dulness",
    "vanity",
    "famine",
    "wit",
    "court",
)

LONG_ASK_SAMPLE = (
    "Global leaders warn of rising famine amid conflict and vanity of court "
    "as pride and wit fail diplomacy, officials said Monday in a breaking update."
)

MIN_PROBE_SIM = 0.22
# Live embed vs Postgres FLOAT[] should be near-identical if same Sense SLM (gte-small).
MIN_SELF_COSINE = 0.92


def _log(msg: str) -> None:
    print(msg, flush=True)


def _sample_embedded_rows(db, *, n: int = 8) -> list[dict[str, Any]]:
    """Pick random rows that already have Sense SLM (gte-small) vectors (include the vector)."""
    from sqlalchemy import text

    tables = [
        ("poem_nodes", "line"),
        ("play_nodes", "line"),
        ("short_general_nodes", "text"),
        ("chapter_prose_nodes", "text"),
    ]
    out: list[dict[str, Any]] = []
    per = max(1, n // max(1, len(tables)))
    for table, col in tables:
        try:
            rows = db.execute(
                text(
                    f"""
                    SELECT id, source, category, {col} AS body, embedding
                    FROM {table}
                    WHERE embedding IS NOT NULL
                      AND {col} IS NOT NULL
                      AND length(trim({col}::text)) > 40
                    ORDER BY random()
                    LIMIT :lim
                    """
                ),
                {"lim": per},
            ).mappings().all()
        except Exception:
            continue
        for r in rows:
            body = str(r.get("body") or "").strip()
            emb = r.get("embedding")
            if not body or emb is None:
                continue
            out.append(
                {
                    "table": table,
                    "id": int(r["id"]),
                    "source": r.get("source"),
                    "category": r.get("category"),
                    "text": body,
                    "embedding": emb,
                }
            )
    random.shuffle(out)
    return out[:n]


def _vec_from_db(raw: Any) -> torch.Tensor:
    if isinstance(raw, torch.Tensor):
        return raw.detach().float().cpu().flatten()
    if isinstance(raw, (list, tuple)):
        return torch.tensor(raw, dtype=torch.float32)
    # psycopg may return a string like "{0.1,0.2,...}"
    s = str(raw).strip().strip("{}[]")
    vals = [float(x) for x in s.split(",") if x.strip()]
    return torch.tensor(vals, dtype=torch.float32)


def _run_sense(db, query: str, *, limit: int = 8, min_similarity: float | None = None):
    import scriblerus_search

    return list(
        scriblerus_search.search_literature(
            db,
            query=query,
            limit=limit,
            relation="similar",
            min_similarity=min_similarity,
        )
    )


def check_self_retrieval(db, *, n: int = 8) -> dict[str, Any]:
    """
    Live-embed each sample's text and compare to the FLOAT[] already in Postgres.
    No full-corpus search — finishes in seconds once the model is loaded.
    """
    import scriblerus_search

    samples = _sample_embedded_rows(db, n=n)
    if not samples:
        return {
            "ok": False,
            "error": "No embedded rows to sample — run backfill_embeddings.py",
            "tested": 0,
            "hits_ok": 0,
            "mean_cosine": 0.0,
        }

    _log(f"Self-consistency: checking {len(samples)} stored vectors vs live gte-small (Sense SLM)…")
    ok_n = 0
    cosines: list[float] = []
    details = []
    for i, row in enumerate(samples, 1):
        stored = _vec_from_db(row["embedding"])
        live = scriblerus_search.embed_text(row["text"]).flatten().float()
        if stored.numel() != live.numel():
            details.append(
                {
                    "table": row["table"],
                    "id": row["id"],
                    "ok": False,
                    "error": f"dim mismatch stored={stored.numel()} live={live.numel()}",
                }
            )
            _log(f"  [{i}/{len(samples)}] dim mismatch {row['table']}#{row['id']}")
            continue
        cos = float(F.cosine_similarity(stored.unsqueeze(0), live.unsqueeze(0)).item())
        cosines.append(cos)
        good = cos >= MIN_SELF_COSINE
        if good:
            ok_n += 1
        details.append(
            {
                "table": row["table"],
                "id": row["id"],
                "ok": good,
                "cosine": round(cos, 4),
                "preview": (row["text"][:72] + "…") if len(row["text"]) > 72 else row["text"],
            }
        )
        _log(f"  [{i}/{len(samples)}] cos={cos:.4f} {'✓' if good else '✗'} {row['table']}#{row['id']}")

    tested = len(samples)
    mean = sum(cosines) / len(cosines) if cosines else 0.0
    ok = tested > 0 and (ok_n / tested) >= 0.75 and mean >= MIN_SELF_COSINE
    return {
        "ok": ok,
        "tested": tested,
        "hits_ok": ok_n,
        "rate_ok": round(ok_n / tested, 3) if tested else 0.0,
        "mean_cosine": round(mean, 4),
        "min_cosine": round(min(cosines), 4) if cosines else 0.0,
        "threshold": MIN_SELF_COSINE,
        "details": details,
    }


def check_motif_probes(
    db,
    probes: Sequence[str] = DEFAULT_PROBES,
    *,
    limit: int = 6,
) -> dict[str, Any]:
    rows = []
    passed = 0
    probes = [p for p in probes if (p or "").strip()]
    _log(f"Motif probes: {len(probes)} full Sense searches (this is the slow part)…")
    for i, q in enumerate(probes, 1):
        q = q.strip()
        _log(f"  [{i}/{len(probes)}] searching {q!r}…")
        hits = _run_sense(db, q, limit=limit, min_similarity=MIN_PROBE_SIM)
        best = float(hits[0].get("similarity") or 0) if hits else 0.0
        ok = len(hits) > 0 and best >= MIN_PROBE_SIM
        if ok:
            passed += 1
        rows.append(
            {
                "query": q,
                "ok": ok,
                "n": len(hits),
                "best_sim": round(best, 3),
                "top_work": (hits[0].get("work_title") if hits else None),
                "top_preview": (
                    ((hits[0].get("match_text") or hits[0].get("text") or "")[:80] or None)
                    if hits
                    else None
                ),
            }
        )
        _log(f"      → n={len(hits)} best={best:.3f} {'✓' if ok else '✗'}")
    total = len(rows)
    return {
        "ok": total > 0 and passed >= max(1, total // 2),
        "passed": passed,
        "total": total,
        "probes": rows,
    }


def check_long_ask_compression(db) -> dict[str, Any]:
    import research_graph

    _log("Long-Ask compression…")
    motif, how = research_graph._compress_to_sense_motif(LONG_ASK_SAMPLE)
    _log(f"  compressed ({how}) → {motif!r}")
    _log("  searching raw paste…")
    raw_hits = _run_sense(db, LONG_ASK_SAMPLE, limit=6, min_similarity=0.15)
    _log("  searching motif…")
    motif_hits = _run_sense(db, motif, limit=6, min_similarity=MIN_PROBE_SIM) if motif else []
    raw_best = float(raw_hits[0].get("similarity") or 0) if raw_hits else 0.0
    motif_best = float(motif_hits[0].get("similarity") or 0) if motif_hits else 0.0
    compressed = how != "as-is" and bool(motif) and len(motif.split()) <= 6
    improved = motif_best >= raw_best and len(motif_hits) >= len(raw_hits)
    _log(
        f"  raw_best={raw_best:.3f} n={len(raw_hits)} → "
        f"motif_best={motif_best:.3f} n={len(motif_hits)}"
    )
    return {
        "ok": compressed and (len(motif_hits) > 0 or motif_best >= raw_best),
        "how": how,
        "motif": motif,
        "raw_n": len(raw_hits),
        "raw_best_sim": round(raw_best, 3),
        "motif_n": len(motif_hits),
        "motif_best_sim": round(motif_best, 3),
        "improved": improved,
        "sample_ask": LONG_ASK_SAMPLE,
    }


def run_sense_smoke(
    db,
    *,
    probes: Optional[Sequence[str]] = None,
    self_n: int = 8,
    skip_probes: bool = False,
    skip_long_ask: bool = False,
) -> dict[str, Any]:
    import scriblerus_search

    _log("Sense smoke starting…")
    coverage = scriblerus_search.embedding_coverage(db)
    _log(
        f"Coverage: {coverage.get('embedded')}/{coverage.get('rows')} "
        f"embedded · ready={coverage.get('ready')}"
    )
    self_ret = check_self_retrieval(db, n=self_n)
    motifs = (
        {"ok": True, "skipped": True, "passed": 0, "total": 0, "probes": []}
        if skip_probes
        else check_motif_probes(db, probes or DEFAULT_PROBES)
    )
    long_ask = (
        {"ok": True, "skipped": True}
        if skip_long_ask or skip_probes
        else check_long_ask_compression(db)
    )
    ok = bool(coverage.get("ready")) and self_ret.get("ok") and motifs.get("ok")
    if not skip_probes and not skip_long_ask:
        ok = ok and bool(long_ask.get("ok"))
    return {
        "ok": ok,
        "coverage": coverage,
        "self_retrieval": self_ret,
        "motif_probes": motifs,
        "long_ask": long_ask,
        "notes": [
            "Self-consistency = live gte-small (Sense SLM) vs Postgres FLOAT[] (fast). Fail ⇒ wrong model or stale backfill.",
            "Motif probes = full corpus Sense searches (slow). Empty ⇒ thin corpus or high floor.",
            "Long Ask: compression should shorten the paste; motif retrieve should beat raw paste.",
            "Tip: python -m training.eval_sense --skip-probes  # fast vector check only",
        ],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Sense Sense SLM (gte-small) smoke / self-retrieval")
    parser.add_argument("--probes", nargs="*", default=list(DEFAULT_PROBES))
    parser.add_argument("--self-n", type=int, default=8)
    parser.add_argument(
        "--skip-probes",
        action="store_true",
        help="Skip full-corpus motif / long-Ask searches (fast self-consistency only)",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    from database import SessionLocal

    db = SessionLocal()
    try:
        report = run_sense_smoke(
            db,
            probes=args.probes,
            self_n=args.self_n,
            skip_probes=args.skip_probes,
        )
    finally:
        db.close()

    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        cov = report["coverage"]
        print(f"Coverage: {cov.get('embedded')}/{cov.get('rows')} embedded · ready={cov.get('ready')}")
        sr = report["self_retrieval"]
        print(
            f"Self-consistency: {sr.get('hits_ok')}/{sr.get('tested')} "
            f"≥{sr.get('threshold')} · mean={sr.get('mean_cosine')} · ok={sr.get('ok')}"
        )
        mp = report["motif_probes"]
        if mp.get("skipped"):
            print("Motif probes: skipped")
        else:
            print(f"Motif probes: {mp.get('passed')}/{mp.get('total')} · ok={mp.get('ok')}")
            for p in mp.get("probes") or []:
                flag = "✓" if p["ok"] else "✗"
                print(f"  {flag} {p['query']!r}  n={p['n']}  best={p['best_sim']}")
        la = report["long_ask"]
        if la.get("skipped"):
            print("Long Ask: skipped")
        else:
            print(
                f"Long Ask ({la.get('how')}): motif={la.get('motif')!r}  "
                f"raw_best={la.get('raw_best_sim')} → motif_best={la.get('motif_best_sim')} · ok={la.get('ok')}"
            )
        print(f"Overall ok={report['ok']}")

    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
