"""Build a local Chroma index from the Scriblerus Postgres corpus.

Uses a LangChain Document loader + HuggingFace MiniLM (already the Sense
model). No API keys. Re-run after a scrape you trust:

    python ingest_chroma.py
    python ingest_chroma.py --rebuild
    python ingest_chroma.py --prose   # also chunk chapter_prose_nodes
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from langchain_core.document_loaders.base import BaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from database import SessionLocal
from scriblerus_search import (
    clean_display_text,
    is_excluded_sense_category,
    is_searchable_sense_text,
)
from text_clean import is_apparatus_line

CHROMA_DIR = Path(os.environ.get("CHROMA_DIR", "chroma_db")).resolve()
COLLECTION = os.environ.get("CHROMA_COLLECTION", "scriblerus")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "all-MiniLM-L6-v2")

VERSE_TABLES = [
    ("poem_nodes", "line"),
    ("play_nodes", "line"),
    ("short_general_nodes", "text"),
]
PROSE_TABLES = [
    ("chapter_prose_nodes", "text"),
]


class ScriblerusCorpusLoader(BaseLoader):
    """LangChain loader over the already-scraped Scriblerus tables."""

    def __init__(self, include_prose: bool = False, max_docs: int | None = None):
        self.include_prose = include_prose
        self.max_docs = max_docs

    def lazy_load(self):
        tables = list(VERSE_TABLES)
        if self.include_prose:
            tables.extend(PROSE_TABLES)
        emitted = 0
        db = SessionLocal()
        try:
            from sqlalchemy import text as sql_text

            for table, field in tables:
                rows = db.execute(
                    sql_text(
                        f"""
                        SELECT id, source, category, {field} AS txt
                        FROM {table}
                        WHERE {field} IS NOT NULL
                        ORDER BY id
                        """
                    )
                ).fetchall()
                for row in rows:
                    row_map = row._mapping
                    category = row_map["category"] or ""
                    if is_excluded_sense_category(category):
                        continue
                    raw = clean_display_text(row_map["txt"] or "")
                    if is_apparatus_line(raw):
                        continue
                    if table == "chapter_prose_nodes":
                        if len(raw) < 40:
                            continue
                    elif not is_searchable_sense_text(raw):
                        continue
                    yield Document(
                        page_content=raw,
                        metadata={
                            "table": table,
                            "id": int(row_map["id"]),
                            "source": row_map["source"] or "",
                            "category": category,
                        },
                    )
                    emitted += 1
                    if self.max_docs and emitted >= self.max_docs:
                        return
        finally:
            db.close()


def build_index(*, rebuild: bool = False, include_prose: bool = False, max_docs: int | None = None) -> int:
    from langchain_chroma import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    if rebuild and CHROMA_DIR.exists():
        import shutil

        shutil.rmtree(CHROMA_DIR, ignore_errors=True)
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    loader = ScriblerusCorpusLoader(include_prose=include_prose, max_docs=max_docs)
    docs = list(loader.lazy_load())
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=80,
        separators=["\n\n", "\n", ". ", "; ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
        collection_name=COLLECTION,
    )
    print(f"Indexed {len(chunks)} chunks from {len(docs)} rows → {CHROMA_DIR}")
    return len(chunks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index the Scriblerus corpus into local Chroma")
    parser.add_argument("--rebuild", action="store_true", help="wipe chroma_db/ and re-embed")
    parser.add_argument("--prose", action="store_true", help="include chapter_prose_nodes")
    parser.add_argument("--max-docs", type=int, default=None, help="cap rows (smoke test)")
    args = parser.parse_args()
    build_index(rebuild=args.rebuild, include_prose=args.prose, max_docs=args.max_docs)
