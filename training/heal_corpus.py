"""Heal scrape junk already in Postgres (soft hyphens, Dunciad verse crumbs).

Does not rescrape. Clears ``embedding`` on changed rows so::

    python backfill_embeddings.py

fills Sense vectors for the healed text.

Usage (repo root, venv on)::

    python -m training.heal_corpus --soft-hyphen
    python -m training.heal_corpus --dunciad-crumbs
    python -m training.heal_corpus --all
    python -m training.heal_corpus --all --dry-run
"""

from __future__ import annotations

import argparse
from typing import Any

from sqlalchemy import bindparam, text

from database import engine
from text_clean import (
    clean_display_text,
    looks_like_index_blob,
    should_join_verse_crumb,
)

_SOFT_HYPHEN_TARGETS: list[tuple[str, str]] = [
    ("short_general_nodes", "text"),
    ("chapter_prose_nodes", "text"),
    ("poem_nodes", "line"),
    ("play_nodes", "line"),
    ("poem_annotation_nodes", "text"),
]


def _has_ascii_soft_hyphen(s: str) -> bool:
    return bool(s) and any(
        i > 0
        and i + 1 < len(s)
        and s[i] == "|"
        and s[i - 1].isalpha()
        and s[i + 1].isalpha()
        for i in range(len(s))
    )


def _delete_ids(conn: Any, ids: list[int]) -> None:
    if not ids:
        return
    stmt = text("DELETE FROM poem_nodes WHERE id IN :ids").bindparams(
        bindparam("ids", expanding=True)
    )
    conn.execute(stmt, {"ids": ids})


def heal_soft_hyphens(*, dry_run: bool = False) -> dict[str, int]:
    """Rewrite rows with ECCO ASCII soft hyphens; null embeddings."""
    stats: dict[str, int] = {}
    with engine.begin() as conn:
        for table, col in _SOFT_HYPHEN_TARGETS:
            rows = conn.execute(
                text(
                    f"SELECT id, {col} AS body FROM {table} "
                    f"WHERE {col} IS NOT NULL AND CAST({col} AS TEXT) LIKE '%|%'"
                )
            ).mappings().all()
            changed = 0
            for row in rows:
                raw = str(row["body"] or "")
                if not _has_ascii_soft_hyphen(raw):
                    continue
                cleaned = clean_display_text(raw)
                if cleaned == raw:
                    continue
                changed += 1
                if dry_run:
                    continue
                conn.execute(
                    text(
                        f"UPDATE {table} SET {col} = :body, embedding = NULL "
                        f"WHERE id = :id"
                    ),
                    {"body": cleaned, "id": int(row["id"])},
                )
            stats[table] = changed
    return stats


def heal_dunciad_crumbs(*, dry_run: bool = False) -> dict[str, int]:
    """Merge HTML-wrap verse shards; drop index blobs in ``poem_nodes`` dunciad."""
    deleted_blobs = 0
    merged_groups = 0
    deleted_crumbs = 0
    rewritten = 0
    with engine.begin() as conn:
        blob_rows = conn.execute(
            text(
                "SELECT id, line FROM poem_nodes WHERE source = 'dunciad' "
                "AND line IS NOT NULL"
            )
        ).mappings().all()
        blob_ids = [
            int(r["id"])
            for r in blob_rows
            if looks_like_index_blob(str(r["line"] or ""))
        ]
        deleted_blobs = len(blob_ids)
        if blob_ids and not dry_run:
            _delete_ids(conn, blob_ids)
        blob_set = set(blob_ids)

        rows = conn.execute(
            text(
                """
                SELECT id, book_number, line_number, line
                FROM poem_nodes
                WHERE source = 'dunciad' AND line IS NOT NULL
                ORDER BY book_number NULLS FIRST, line_number NULLS FIRST, id ASC
                """
            )
        ).mappings().all()

        by_book: dict[Any, list[dict[str, Any]]] = {}
        for r in rows:
            if int(r["id"]) in blob_set:
                continue
            by_book.setdefault(r["book_number"], []).append(dict(r))

        for _book, book_rows in by_book.items():
            cleaned_rows = [
                (int(r["id"]), clean_display_text(str(r["line"] or "")).strip())
                for r in book_rows
            ]
            cleaned_rows = [(i_, t) for i_, t in cleaned_rows if t]

            survivors: list[tuple[int, str, list[int]]] = []
            i = 0
            while i < len(cleaned_rows):
                sid, acc = cleaned_rows[i]
                absorbed = [sid]
                j = i + 1
                while j < len(cleaned_rows) and should_join_verse_crumb(
                    acc, cleaned_rows[j][1]
                ):
                    acc = " ".join(f"{acc} {cleaned_rows[j][1]}".split())
                    absorbed.append(cleaned_rows[j][0])
                    j += 1
                survivors.append((sid, acc, absorbed[1:]))
                if absorbed[1:]:
                    merged_groups += 1
                    deleted_crumbs += len(absorbed) - 1
                i = j

            if dry_run:
                continue
            for sid, line, drop_ids in survivors:
                raw = next(
                    (str(r["line"] or "") for r in book_rows if int(r["id"]) == sid),
                    "",
                )
                if line != raw or drop_ids:
                    rewritten += 1
                    conn.execute(
                        text(
                            "UPDATE poem_nodes SET line = :line, embedding = NULL "
                            "WHERE id = :id"
                        ),
                        {"line": line, "id": sid},
                    )
                if drop_ids:
                    _delete_ids(conn, drop_ids)

    return {
        "index_blobs_deleted": deleted_blobs,
        "crumb_groups_merged": merged_groups,
        "crumb_rows_deleted": deleted_crumbs,
        "survivors_rewritten": rewritten,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--soft-hyphen", action="store_true")
    ap.add_argument("--dunciad-crumbs", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if not (args.soft_hyphen or args.dunciad_crumbs or args.all):
        ap.error("pass --soft-hyphen and/or --dunciad-crumbs (or --all)")

    if args.all or args.soft_hyphen:
        stats = heal_soft_hyphens(dry_run=args.dry_run)
        print("soft-hyphen", stats, "(dry-run)" if args.dry_run else "")
    if args.all or args.dunciad_crumbs:
        stats = heal_dunciad_crumbs(dry_run=args.dry_run)
        print("dunciad-crumbs", stats, "(dry-run)" if args.dry_run else "")
    if not args.dry_run:
        print(
            "Next: python backfill_embeddings.py  "
            "# re-embed rows with embedding IS NULL"
        )


if __name__ == "__main__":
    main()
