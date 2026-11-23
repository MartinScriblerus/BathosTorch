"""
Move the archive to the embedder named in ml.py (gte-small), safely and reversibly.

Vectors go into a NEW column, `embedding_new`, as raw model output. The live
`embedding` column is untouched until `swap`, and `rollback` undoes it. The MiniLM
vectors are kept for good as `embedding_minilm`.

  python reembed.py keep-minilm   # embedding_old -> embedding_minilm (frees the spare name)
  python reembed.py               # fill embedding_new with raw vectors, resumable
  python reembed.py status        # counts per table
  python reembed.py fit           # fit the score map; writes embed_calibration.next.json
  python reembed.py swap          # embedding -> embedding_old, embedding_new -> embedding,
                                  # and the new calibration file becomes live
  python reembed.py rollback      # the reverse, including the previous calibration file

gte-small cosines are high and bunched, but every cutoff in the app was written for
MiniLM. `fit` finds the straight line cos' = scale * cos + shift that gives gte-small
the same mean and spread as MiniLM on Ask-versus-line cosines. ml.cosine_similarity
applies it wherever a cutoff is used, so rankings are untouched.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from sqlalchemy import text

from backfill_embeddings import BATCH_SIZE, TABLES, extract_text
from database import engine


def _columns(conn, table: str) -> set[str]:
    rows = conn.execute(
        text("SELECT column_name FROM information_schema.columns WHERE table_name = :t"),
        {"t": table},
    ).fetchall()
    return {r[0] for r in rows}


def status() -> None:
    with engine.connect() as conn:
        for table, _, _ in TABLES:
            cols = _columns(conn, table)
            total = conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar()
            done = (
                conn.execute(
                    text(f"SELECT COUNT(*) FROM {table} WHERE embedding_new IS NOT NULL")
                ).scalar()
                if "embedding_new" in cols
                else 0
            )
            print(f"{table}: {done}/{total} in embedding_new  (old kept: {'embedding_old' in cols})")


def fill() -> None:
    import ml

    print(f"Embedding with {ml.MODEL_NAME}")
    model = ml.load_model()
    with engine.connect() as conn:
        for table, text_col, is_jsonb in TABLES:
            conn.execute(text(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS embedding_new FLOAT[]"))
        conn.commit()
        for table, text_col, is_jsonb in TABLES:
            todo = conn.execute(
                text(f"SELECT COUNT(*) FROM {table} WHERE embedding_new IS NULL")
            ).scalar()
            print(f"{table}: {todo} rows to embed", flush=True)
            done, t0 = 0, time.perf_counter()
            while True:
                rows = conn.execute(
                    text(
                        f"SELECT id, {text_col} FROM {table} "
                        f"WHERE embedding_new IS NULL ORDER BY id LIMIT :lim"
                    ),
                    {"lim": BATCH_SIZE},
                ).fetchall()
                if not rows:
                    break
                texts = [extract_text(r[1], is_jsonb) for r in rows]
                vecs = model.encode(texts, show_progress_bar=False).tolist()
                for r, v in zip(rows, vecs):
                    conn.execute(
                        text(f"UPDATE {table} SET embedding_new = :e WHERE id = :id"),
                        {"e": v, "id": r[0]},
                    )
                conn.commit()  # resumable: a stop here loses at most one batch
                done += len(rows)
                rate = done / max(1e-9, time.perf_counter() - t0)
                print(f"  {done}/{todo} ({rate:.0f} rows/s)", flush=True)


def _rename(first: str, second: str, spare: str) -> None:
    """Swap two columns in one transaction: first -> spare, second -> first."""
    with engine.begin() as conn:
        for table, _, _ in TABLES:
            cols = _columns(conn, table)
            if second not in cols:
                raise SystemExit(f"{table}: no {second} column; nothing to swap.")
            if spare in cols:
                raise SystemExit(f"{table}: {spare} already exists; refusing to overwrite it.")
            conn.execute(text(f"ALTER TABLE {table} RENAME COLUMN {first} TO {spare}"))
            conn.execute(text(f"ALTER TABLE {table} RENAME COLUMN {second} TO {first}"))
    print("Swapped.")


def keep_minilm() -> None:
    with engine.begin() as conn:
        for table, _, _ in TABLES:
            cols = _columns(conn, table)
            if "embedding_minilm" in cols:
                continue
            if "embedding_old" not in cols:
                raise SystemExit(f"{table}: no embedding_old to keep.")
            conn.execute(text(f"ALTER TABLE {table} RENAME COLUMN embedding_old TO embedding_minilm"))
    print("MiniLM vectors kept as embedding_minilm.")


def _stats(x):
    import torch

    return float(x.mean()), float(x.std())


def fit_score_map(mini, gte) -> tuple[float, float]:
    """Straight line that gives gte cosines MiniLM's mean and spread."""
    m_mean, m_sd = _stats(mini)
    g_mean, g_sd = _stats(gte)
    scale = m_sd / g_sd
    return scale, m_mean - scale * g_mean


def fit() -> None:
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    import ml
    from training.eval_sense_pad import ask_display_map, load_sense_pad

    pad = load_sense_pad(str(ml.CALIBRATION_FILE.with_name("sense_pad.jsonl")))
    asks = sorted(set(ask_display_map(pad).values()))
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT embedding_minilm, embedding_new FROM poem_nodes "
                "WHERE embedding_minilm IS NOT NULL AND embedding_new IS NOT NULL "
                "ORDER BY id"
            )
        ).fetchall()
    rng = np.random.default_rng(20261020)
    pick = rng.choice(len(rows), size=min(8000, len(rows)), replace=False)
    L_m = torch.tensor([rows[i][0] for i in pick], dtype=torch.float32)
    L_g = torch.tensor([rows[i][1] for i in pick], dtype=torch.float32)
    if L_g.shape[1] != 384 or L_m.shape[1] != 384:
        raise SystemExit("embedding_new must hold raw 384-wide gte vectors. Run `fill` first.")
    legacy = SentenceTransformer(ml.LEGACY_MODEL, device="cpu", cache_folder=ml._cache_folder(ml.LEGACY_MODEL)).float()
    new = ml.load_model()
    A_m = torch.tensor(legacy.encode(asks, show_progress_bar=False))
    A_g = torch.tensor(new.encode(asks, show_progress_bar=False))
    unit = torch.nn.functional.normalize
    mini = (unit(A_m, dim=1) @ unit(L_m, dim=1).T).flatten()
    gte = (unit(A_g, dim=1) @ unit(L_g, dim=1).T).flatten()
    scale, shift = fit_score_map(mini, gte)
    mapped = gte * scale + shift
    qs = [0.5, 0.99, 0.999]
    print(f"{len(asks)} pad Asks x {len(pick)} archive lines")
    print(f"scale {scale:.4f} shift {shift:.4f}")
    print("            mean     sd    q50    q99   q99.9")
    for name, v in (("MiniLM", mini), ("gte mapped", mapped), ("gte raw", gte)):
        q = torch.quantile(v, torch.tensor(qs))
        print(f"{name:11s} {v.mean():.3f}  {v.std():.3f}  {q[0]:.3f}  {q[1]:.3f}  {q[2]:.3f}")
    ml.NEXT_CALIBRATION_FILE.write_text(
        json.dumps({"model": ml.MODEL_NAME, "kind": "score", "scale": scale, "shift": shift}),
        encoding="utf-8",
    )
    print(f"Wrote {ml.NEXT_CALIBRATION_FILE.name}. It goes live at `swap`.")


def swap() -> None:
    import os

    import ml

    if not ml.NEXT_CALIBRATION_FILE.exists():
        raise SystemExit("No embed_calibration.next.json. Run `fit` first.")
    with engine.connect() as conn:
        for table, _, _ in TABLES:
            missing = conn.execute(
                text(f"SELECT COUNT(*) FROM {table} WHERE embedding_new IS NULL")
            ).scalar()
            if missing:
                raise SystemExit(f"{table} still has {missing} rows without embedding_new. Finish `fill` first.")
            wide = conn.execute(
                text(f"SELECT COUNT(*) FROM {table} WHERE array_length(embedding_new, 1) <> 384")
            ).scalar()
            if wide:
                raise SystemExit(f"{table}: {wide} rows in embedding_new are not raw 384-wide vectors.")
    # embedding -> embedding_old, embedding_new -> embedding
    _rename("embedding", "embedding_new", "embedding_old")
    prev = ml.CALIBRATION_FILE.with_name("embed_calibration.prev.json")
    if ml.CALIBRATION_FILE.exists():
        os.replace(ml.CALIBRATION_FILE, prev)
    os.replace(ml.NEXT_CALIBRATION_FILE, ml.CALIBRATION_FILE)
    print("Calibration file is live. Restart the API.")


def rollback() -> None:
    import os

    import ml

    # embedding -> embedding_new, embedding_old -> embedding
    _rename("embedding", "embedding_old", "embedding_new")
    prev = ml.CALIBRATION_FILE.with_name("embed_calibration.prev.json")
    if prev.exists():
        os.replace(ml.CALIBRATION_FILE, ml.NEXT_CALIBRATION_FILE)
        os.replace(prev, ml.CALIBRATION_FILE)
    print("Rolled back. Restart the API.")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "fill"
    {"fill": fill, "status": status, "swap": swap, "rollback": rollback, "fit": fit, "keep-minilm": keep_minilm}[cmd]()
