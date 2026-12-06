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
    should_merge_abbrev_sentence_crumb,
    split_sentences,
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


def _delete_ids_from(conn: Any, table: str, ids: list[int]) -> None:
    if not ids:
        return
    stmt = text(f"DELETE FROM {table} WHERE id IN :ids").bindparams(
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


def heal_italic_footnote_splits(*, dry_run: bool = False) -> dict[str, int]:
    """Rejoin verse lines split by an inline italic word whose row picked up note residue.

    Scrape order (by id) yields ``…th'`` / ``Arabian thy doom.]`` / ``prophet draws,``:
    the italic word is the first token; the rest of the middle row is a footnote tail
    ending in ``]``. Rows are joined as ``left + first token + right``.
    """
    fixed = 0
    with engine.begin() as conn:
        rows = conn.execute(
            text(
                "SELECT id, line FROM poem_nodes WHERE source = 'dunciad' "
                "AND line IS NOT NULL ORDER BY id"
            )
        ).mappings().all()
        for k in range(1, len(rows) - 1):
            left = str(rows[k - 1]["line"]).strip()
            mid = str(rows[k]["line"]).strip()
            right = str(rows[k + 1]["line"]).strip()
            if not (
                mid.endswith("]")
                and "[" not in mid
                and mid[:1].isupper()
                and len(mid.split()) > 1
                and right[:1].islower()
                and len(right.split()) <= 4
                and len(left.split()) >= 3
                and left[-1:] not in ".!?;:]"
                and int(rows[k]["id"]) == int(rows[k - 1]["id"]) + 1
                and int(rows[k + 1]["id"]) == int(rows[k]["id"]) + 1
            ):
                continue
            fixed += 1
            if dry_run:
                continue
            joined = f"{left} {mid.split()[0]} {right}"
            conn.execute(
                text("UPDATE poem_nodes SET line = :l, embedding = NULL WHERE id = :i"),
                {"l": joined, "i": int(rows[k - 1]["id"])},
            )
            _delete_ids(conn, [int(rows[k]["id"]), int(rows[k + 1]["id"])])
    return {"italic_splits_rejoined": fixed}


def promote_dunciad_notes(*, dry_run: bool = False) -> dict[str, int]:
    """Move sentence-split Dunciad notes out of poem_nodes into whole annotation notes.

    Idempotent: once promoted, the poem_nodes rows are gone.
    """
    import dunciad_notes

    with engine.begin() as conn:
        rows = conn.execute(
            text(
                "SELECT id, category, book_number, line_number, line FROM poem_nodes "
                "WHERE source = 'dunciad' AND category LIKE '%dunciad_ftns%' ORDER BY id"
            )
        ).mappings().all()
        by_cat: dict[str, list] = {}
        for r in rows:
            by_cat.setdefault(r["category"], []).append(r)
        notes = 0
        if not dry_run:
            conn.execute(text("ALTER TABLE poem_annotation_nodes ADD COLUMN IF NOT EXISTS author VARCHAR"))
        for cat, rs in by_cat.items():
            grouped = dunciad_notes.group_note_fragments(
                (int(r["id"]), r["book_number"], r["line_number"], r["line"]) for r in rs
            )
            notes += len(grouped)
            if dry_run:
                continue
            for book, line, body, author in grouped:
                conn.execute(
                    text(
                        "INSERT INTO poem_annotation_nodes "
                        "(source, category, book_number, line_number, text, author) "
                        "VALUES ('dunciad', :c, :b, :l, :t, :a)"
                    ),
                    {"c": cat, "b": book, "l": line, "t": body, "a": author},
                )
            _delete_ids(conn, [int(r["id"]) for r in rs])
    return {"fragments_removed": len(rows), "notes_created": notes}


def heal_wrapped_short_prose(*, dry_run: bool = False) -> dict[str, int]:
    """Rejoin hard-wrapped moral_essays intro/advertisement lines into whole sentences.

    Idempotent: merged rows already end in sentence punctuation.
    """
    import wrapped_prose

    with engine.begin() as conn:
        rows = conn.execute(
            text(
                "SELECT id, category, title, text FROM short_general_nodes "
                "WHERE source = 'moral_essays' "
                "AND (category LIKE '%\\_intro' OR category LIKE '%\\_advertisement') ORDER BY id"
            )
        ).mappings().all()
        by_cat: dict[str, list] = {}
        for r in rows:
            by_cat.setdefault(r["category"], []).append(r)
        removed = created = 0
        for cat, rs in by_cat.items():
            merged = list(wrapped_prose.join_wrapped_lines(r["text"] for r in rs))
            if len(merged) == len(rs):
                continue
            removed += len(rs)
            created += len(merged)
            if dry_run:
                continue
            for body in merged:
                conn.execute(
                    text(
                        "INSERT INTO short_general_nodes (source, category, title, text) "
                        "VALUES ('moral_essays', :c, :t, :x)"
                    ),
                    {"c": cat, "t": rs[0]["title"], "x": body},
                )
            _delete_ids_from(conn, "short_general_nodes", [int(r["id"]) for r in rs])
    return {"wrapped_rows_removed": removed, "sentences_created": created}


def heal_note_markers(*, dry_run: bool = False) -> dict[str, int]:
    """Strip inline ``[ N ]`` footnote anchors from Peri Bathous rows; re-embed afterwards."""
    from text_clean import strip_note_markers

    changed = 0
    with engine.begin() as conn:
        rows = conn.execute(
            text(
                "SELECT id, text FROM short_general_nodes "
                "WHERE category = 'peri_bathous' AND text ~ '\\[ ?[0-9]+ ?\\]'"
            )
        ).mappings().all()
        for r in rows:
            new = strip_note_markers(r["text"])
            if new == r["text"]:
                continue
            changed += 1
            if not dry_run:
                conn.execute(
                    text("UPDATE short_general_nodes SET text = :t, embedding = NULL WHERE id = :i"),
                    {"t": new, "i": r["id"]},
                )
    return {"note_markers_stripped": changed}


def heal_editorial_verse_lemmas(
    *, dry_run: bool = False
) -> dict[str, int]:
    """Strip Warburton/Elwin verse lemma prefixes from stored prose text."""
    changed = 0
    with engine.begin() as conn:
        for table, col, category_filter in (
            ("general_nodes", "text", "source LIKE 'warburton_%'"),
            ("short_general_nodes", "text", "source LIKE 'warburton_%'"),
        ):
            rows = conn.execute(
                text(
                    f"SELECT id, {col} AS body FROM {table} "
                    f"WHERE {col} IS NOT NULL AND {category_filter}"
                )
            ).mappings().all()
            for row in rows:
                raw = str(row["body"] or "")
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
    return {"warburton_lemma_rows_cleaned": changed}


def heal_abbrev_sentence_crumbs(
    *, source: str = "pope_letters", dry_run: bool = False
) -> dict[str, int]:
    """Merge NLTK ``Mr.`` / ``Mrs.`` amputations in short prose; re-split cleanly.

    Pope letters were sentence-tokenized with NLTK, which cuts on title
    abbreviations (``…than Mr.`` / ``As for Mrs.``). Merge those crumbs with
    the next row, then ``split_sentences`` so Sense rows are whole periods.
    """
    merged_groups = 0
    rows_removed = 0
    rows_created = 0
    with engine.begin() as conn:
        rows = conn.execute(
            text(
                "SELECT id, category, title, text FROM short_general_nodes "
                "WHERE source = :src ORDER BY id"
            ),
            {"src": source},
        ).mappings().all()
        i = 0
        while i < len(rows):
            group = [rows[i]]
            buf = str(rows[i]["text"] or "")
            while i + 1 < len(rows) and should_merge_abbrev_sentence_crumb(
                buf, str(rows[i + 1]["text"] or "")
            ):
                i += 1
                nxt = str(rows[i]["text"] or "")
                buf = (buf.rstrip() + " " + nxt.lstrip()).strip()
                group.append(rows[i])
            i += 1
            if len(group) < 2:
                continue
            merged_groups += 1
            parts = [p for p in split_sentences(buf) if len(p.strip()) > 5]
            if not parts:
                parts = [buf]
            rows_removed += len(group)
            rows_created += len(parts)
            if dry_run:
                continue
            meta = group[0]
            for body in parts:
                conn.execute(
                    text(
                        "INSERT INTO short_general_nodes "
                        "(source, category, title, text, embedding) "
                        "VALUES (:s, :c, :t, :x, NULL)"
                    ),
                    {
                        "s": source,
                        "c": meta["category"],
                        "t": meta["title"],
                        "x": body,
                    },
                )
            _delete_ids_from(
                conn, "short_general_nodes", [int(r["id"]) for r in group]
            )
    return {
        "abbrev_groups_merged": merged_groups,
        "rows_removed": rows_removed,
        "rows_created": rows_created,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--soft-hyphen", action="store_true")
    ap.add_argument("--dunciad-crumbs", action="store_true")
    ap.add_argument("--dunciad-notes", action="store_true")
    ap.add_argument("--wrapped-prose", action="store_true")
    ap.add_argument("--note-markers", action="store_true")
    ap.add_argument("--abbrev-crumbs", action="store_true")
    ap.add_argument("--editorial-lemmas", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if not (
        args.soft_hyphen
        or args.dunciad_crumbs
        or args.dunciad_notes
        or args.wrapped_prose
        or args.note_markers
        or args.abbrev_crumbs
        or args.editorial_lemmas
        or args.all
    ):
        ap.error("pass --soft-hyphen and/or --dunciad-crumbs (or --all)")

    if args.all or args.soft_hyphen:
        stats = heal_soft_hyphens(dry_run=args.dry_run)
        print("soft-hyphen", stats, "(dry-run)" if args.dry_run else "")
    if args.all or args.dunciad_crumbs:
        stats = heal_dunciad_crumbs(dry_run=args.dry_run)
        print("dunciad-crumbs", stats, "(dry-run)" if args.dry_run else "")
        stats = heal_italic_footnote_splits(dry_run=args.dry_run)
        print("dunciad-italic", stats, "(dry-run)" if args.dry_run else "")
    if args.dunciad_notes:
        stats = promote_dunciad_notes(dry_run=args.dry_run)
        print("dunciad-notes", stats, "(dry-run)" if args.dry_run else "")
    if args.wrapped_prose:
        stats = heal_wrapped_short_prose(dry_run=args.dry_run)
        print("wrapped-prose", stats, "(dry-run)" if args.dry_run else "")
    if args.note_markers:
        stats = heal_note_markers(dry_run=args.dry_run)
        print("note-markers", stats, "(dry-run)" if args.dry_run else "")
    if args.all or args.editorial_lemmas:
        stats = heal_editorial_verse_lemmas(dry_run=args.dry_run)
        print("editorial-lemmas", stats, "(dry-run)" if args.dry_run else "")
    if args.all or args.abbrev_crumbs:
        stats = heal_abbrev_sentence_crumbs(dry_run=args.dry_run)
        print("abbrev-crumbs", stats, "(dry-run)" if args.dry_run else "")
    if not args.dry_run:
        print(
            "Next: python backfill_embeddings.py  "
            "# re-embed rows with embedding IS NULL"
        )


if __name__ == "__main__":
    main()
