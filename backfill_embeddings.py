"""
One-time script to add the `embedding` column to all scriblerus tables
and backfill semantic embeddings using all-MiniLM-L6-v2.

Usage:
    python backfill_embeddings.py

Re-running is safe — it skips rows that already have embeddings.
"""

import json
import time
from sqlalchemy import text
from database import engine
from sentence_transformers import SentenceTransformer

BATCH_SIZE = 256

TABLES = [
    # (table_name, text_column, is_jsonb)
    ("poem_nodes",            "line",  False),
    ("poem_annotation_nodes", "text",  False),
    ("play_nodes",            "line",  False),
    ("general_nodes",         "text",  True),   # JSONB
    ("short_general_nodes",   "text",  False),
    ("chapter_prose_nodes",   "text",  False),
    ("misc_rows",             "data",  True),   # JSONB
]


def extract_text(value, is_jsonb: bool) -> str:
    if value is None:
        return ""
    if not is_jsonb:
        return str(value)
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return value.get("text", json.dumps(value)) if isinstance(value.get("text"), str) else json.dumps(value)
    return str(value)


def main():
    model = SentenceTransformer("all-MiniLM-L6-v2")

    with engine.connect() as conn:
        # Add column if missing
        for table, _, _ in TABLES:
            conn.execute(text(
                f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS embedding FLOAT[]"
            ))
        conn.commit()
        print("Columns ready.\n")

        for table, text_col, is_jsonb in TABLES:
            total = conn.execute(text(
                f"SELECT COUNT(*) FROM {table} WHERE embedding IS NULL"
            )).scalar()
            print(f"{table}: {total} rows to embed")

            if total == 0:
                continue

            offset = 0
            t0 = time.perf_counter()

            while True:
                rows = conn.execute(text(
                    f"SELECT id, {text_col} FROM {table} "
                    f"WHERE embedding IS NULL ORDER BY id LIMIT :lim"
                ), {"lim": BATCH_SIZE}).fetchall()

                if not rows:
                    break

                texts = [extract_text(r[1], is_jsonb) for r in rows]
                ids = [r[0] for r in rows]

                embeddings = model.encode(texts, show_progress_bar=False).tolist()

                for row_id, emb in zip(ids, embeddings):
                    conn.execute(
                        text(f"UPDATE {table} SET embedding = :emb WHERE id = :id"),
                        {"emb": emb, "id": row_id},
                    )

                conn.commit()
                offset += len(rows)
                elapsed = time.perf_counter() - t0
                rate = offset / elapsed if elapsed > 0 else 0
                print(f"  {offset}/{total}  ({rate:.0f} rows/s)")

            elapsed = time.perf_counter() - t0
            print(f"  done in {elapsed:.1f}s\n")


if __name__ == "__main__":
    main()
