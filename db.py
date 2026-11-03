"""
Push scraper output into Postgres, using one typed table per node class
from nodes.py.

--------------------------------------------------------------------------
Setup
--------------------------------------------------------------------------
    pip install sqlalchemy psycopg2-binary --break-system-packages

    export DATABASE_URL="postgresql+psycopg2://user:password@localhost:5432/scriblerus"

    python db.py     # creates all tables

--------------------------------------------------------------------------
Usage
--------------------------------------------------------------------------
    from db import push_scraper_output
    result = await scrapers.scraper_gulliver(divs, sent_tokenize)
    push_scraper_output('gulliver', result)

`run_scrapers.py` calls this automatically after each scraper finishes.

--------------------------------------------------------------------------
Schema
--------------------------------------------------------------------------
Every table has `source` (which scraper produced the row, e.g.
"gulliver") and `category` (which key in that scraper's output dict it
came from, e.g. "part_1", "dunciad_poem") in addition to the node's own
fields, so you can always filter/group by either later.

One shape doesn't fit a typed table cleanly: a few scrapers
(`scraper_dunciad`'s `dunciad_summaries` and
`dunciad_essays_testimonies_of_authors`) emit plain dicts rather than
nodes.py instances. Those fall through to `misc_rows`, a JSONB catch-all,
rather than forcing a table onto a shape that doesn't have one yet.
"""

import os
from datetime import datetime, timezone

from sqlalchemy import create_engine, Column, Integer, String, Text, Boolean, DateTime, Float, text
from sqlalchemy.dialects.postgresql import JSONB, ARRAY
from sqlalchemy.orm import declarative_base, sessionmaker

import nodes
import prosody_analyzer
from text_clean import (
    clean_display_text,
    is_apparatus_line,
    is_editor_prose_in_verse,
    is_volume_one_poem_line_leak,
    strip_annotator_attribution,
)

from dotenv import load_dotenv
load_dotenv()

DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    "postgresql+psycopg2://postgres:postgres@localhost:5432/postgres",
)

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()


class PoemNodeRow(Base):
    __tablename__ = "poem_nodes"
    id = Column(Integer, primary_key=True)
    source = Column(String, nullable=False, index=True)
    category = Column(String, nullable=False, index=True)
    book_number = Column(Integer)
    line_number = Column(Integer)
    line = Column(Text)
    # Prosody fields
    stress_notation = Column(String)
    meter = Column(String)
    syllable_count = Column(Integer)
    prosody_vector = Column(ARRAY(Float))
    embedding = Column(ARRAY(Float))
    inserted_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class PoemAnnotationNodeRow(Base):
    __tablename__ = "poem_annotation_nodes"
    id = Column(Integer, primary_key=True)
    source = Column(String, nullable=False, index=True)
    category = Column(String, nullable=False, index=True)
    book_number = Column(Integer)
    line_number = Column(Integer)
    text = Column(Text)
    author = Column(String)  # signed author of a note, when known
    embedding = Column(ARRAY(Float))
    inserted_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class PlayNodeRow(Base):
    __tablename__ = "play_nodes"
    id = Column(Integer, primary_key=True)
    source = Column(String, nullable=False, index=True)
    category = Column(String, nullable=False, index=True)
    node_id = Column(String)               # the node's own `.id` -- renamed to avoid colliding with the row PK
    act_number = Column(Integer)
    scene_number = Column(String)          # seen as both int and "1" (str) across scrapers -- kept flexible
    speaker = Column(String)
    characters_present = Column(JSONB)     # list[str]
    line = Column(Text)
    is_stage_direction = Column(Boolean)
    # Prosody fields
    stress_notation = Column(String)
    meter = Column(String)
    syllable_count = Column(Integer)
    prosody_vector = Column(ARRAY(Float))
    embedding = Column(ARRAY(Float))
    inserted_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class GeneralNodeRow(Base):
    __tablename__ = "general_nodes"
    id = Column(Integer, primary_key=True)
    source = Column(String, nullable=False, index=True)
    category = Column(String, nullable=False, index=True)
    title = Column(Text)
    # identifier and text are sometimes plain strings, sometimes tuples
    # (e.g. scraper_elwin_popeworks builds GeneralNode(text=line_text)
    # where line_text is a regex-match tuple) -- stored as JSONB so
    # either shape round-trips without a cast error.
    identifier = Column(JSONB)
    text = Column(JSONB)
    embedding = Column(ARRAY(Float))
    inserted_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class ShortGeneralNodeRow(Base):
    __tablename__ = "short_general_nodes"
    id = Column(Integer, primary_key=True)
    source = Column(String, nullable=False, index=True)
    category = Column(String, nullable=False, index=True)
    title = Column(Text)
    text = Column(Text)
    # Prosody fields
    stress_notation = Column(String)
    meter = Column(String)
    syllable_count = Column(Integer)
    prosody_vector = Column(ARRAY(Float))
    embedding = Column(ARRAY(Float))
    inserted_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class ChapterProseNodeRow(Base):
    __tablename__ = "chapter_prose_nodes"
    id = Column(Integer, primary_key=True)
    source = Column(String, nullable=False, index=True)
    category = Column(String, nullable=False, index=True)
    node_id = Column(String)               # the node's own `.id` -- renamed to avoid colliding with the row PK
    chapter_number = Column(Integer)
    subtitle = Column(Text)
    text = Column(Text)
    annotation = Column(Text)
    # Prosody fields
    stress_notation = Column(String)
    meter = Column(String)
    syllable_count = Column(Integer)
    prosody_vector = Column(ARRAY(Float))
    embedding = Column(ARRAY(Float))
    inserted_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class MiscRow(Base):
    """Catch-all for scraper output that isn't a nodes.py instance --
    currently just scraper_dunciad's dunciad_summaries (dicts with
    'dunciad_book_summary'/'current_book') and
    dunciad_essays_testimonies_of_authors (dicts with 'line'/'author')."""
    __tablename__ = "misc_rows"
    id = Column(Integer, primary_key=True)
    source = Column(String, nullable=False, index=True)
    category = Column(String, nullable=False, index=True)
    data = Column(JSONB)
    embedding = Column(ARRAY(Float))
    inserted_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


def init_db():
    Base.metadata.create_all(engine)
    print(f"Tables ready at {DATABASE_URL}:")
    for table in Base.metadata.sorted_tables:
        print(f"  - {table.name}")


def _clean_text(value):
    if isinstance(value, str):
        return clean_display_text(value)
    return value


def _row_for_node(source: str, category: str, node):
    """Dispatch a single node object to the right ORM row, based on its
    actual nodes.py class. Returns None (and prints a warning) for a
    type not covered by any table."""
    if isinstance(node, nodes.PoemNode):
        line = strip_annotator_attribution(_clean_text(node.line or ""))
        if is_apparatus_line(line) or is_editor_prose_in_verse(line):
            return None
        # Volume One poem buckets: also drop overlong Elwin essay rows.
        if source == "volume_one" and is_volume_one_poem_line_leak(line):
            return None
        # Compute prosody for poem lines (full phonetic encoding)
        prosody = prosody_analyzer.analyze_prosody(line, include_phoneme_sequence=True)
        return PoemNodeRow(
            source=source, category=category,
            book_number=node.book_number, line_number=node.line_number, line=line,
            stress_notation=prosody['stress_notation'],
            meter=prosody['meter'],
            syllable_count=prosody['syllable_count'],
            prosody_vector=prosody['prosody_vector'],
        )
    if isinstance(node, nodes.PoemAnnotationNode):
        return PoemAnnotationNodeRow(
            source=source, category=category,
            book_number=node.book_number, line_number=node.line_number,
            text=_clean_text(node.text),
            author=getattr(node, "author", None),
        )
    if isinstance(node, nodes.PlayNode):
        line = _clean_text(node.line)
        if is_apparatus_line(line) and not node.is_stage_direction:
            return None
        # Compute prosody for play lines (skip stage directions, full phonetic encoding)
        prosody = None
        if line and not node.is_stage_direction:
            prosody = prosody_analyzer.analyze_prosody(line, include_phoneme_sequence=True)
        
        return PlayNodeRow(
            source=source, category=category,
            node_id=str(node.id), act_number=node.act_number, scene_number=str(node.scene_number),
            speaker=node.speaker, characters_present=node.characters_present,
            line=line, is_stage_direction=node.is_stage_direction,
            stress_notation=prosody['stress_notation'] if prosody else None,
            meter=prosody['meter'] if prosody else None,
            syllable_count=prosody['syllable_count'] if prosody else None,
            prosody_vector=prosody['prosody_vector'] if prosody else None,
        )
    if isinstance(node, nodes.GeneralNode):
        return GeneralNodeRow(
            source=source, category=category,
            title=node.title, identifier=node.identifier, text=_clean_text(node.text),
        )
    if isinstance(node, nodes.ShortGeneralNode):
        text = _clean_text(node.text or "")
        if is_apparatus_line(text):
            return None
        # Compute prosody for short text nodes (full phonetic encoding)
        prosody = prosody_analyzer.analyze_prosody(text, include_phoneme_sequence=True)
        return ShortGeneralNodeRow(
            source=source, category=category,
            title=node.title, text=text,
            stress_notation=prosody['stress_notation'],
            meter=prosody['meter'],
            syllable_count=prosody['syllable_count'],
            prosody_vector=prosody['prosody_vector'],
        )
    if isinstance(node, nodes.ChapterProseNode):
        text = _clean_text(node.text or "")
        annotation = _clean_text(node.annotation) if node.annotation else node.annotation
        # Compute prosody for chapter prose (first sentence only for performance, full phonetic)
        first_sentence = text.split('.')[0] if text else ""
        prosody = prosody_analyzer.analyze_prosody(first_sentence, include_phoneme_sequence=True) if first_sentence else None
        return ChapterProseNodeRow(
            source=source, category=category,
            node_id=str(node.id), chapter_number=node.chapter_number,
            subtitle=node.subtitle, text=text, annotation=annotation,
            stress_notation=prosody['stress_notation'] if prosody else None,
            meter=prosody['meter'] if prosody else None,
            syllable_count=prosody['syllable_count'] if prosody else None,
            prosody_vector=prosody['prosody_vector'] if prosody else None,
        )
    if isinstance(node, dict):
        data = dict(node)
        if isinstance(data.get("text"), str):
            data["text"] = _clean_text(data["text"])
        if isinstance(data.get("line"), str):
            data["line"] = _clean_text(data["line"])
        return MiscRow(source=source, category=category, data=data)
    
    # Auto-wrap plain strings as dicts so they can be stored in MiscRow
    if isinstance(node, str):
        return MiscRow(source=source, category=category, data={"text": _clean_text(node)})

    # Unrecognized type - will be logged in summary
    return None


def _flatten(result, category_prefix: str = ""):
    """Walk a scraper's return value and yield (category, item) pairs.
    Handles both shapes scrapers.py returns:
      - {category: [node, node, ...], ...}   (most scrapers)
      - {category: {sub_category: [...], ...}, ...}  (scraper_dunciad,
        nested one level deeper under 'threebk_dunciad')
      - a bare list (scraper_memoirs_scriblerus, scraper_peri_bathous,
        scraper_pope_letters return `scriblerus_data[key]` directly)
    """
    if isinstance(result, list):
        category = category_prefix or "items"
        for item in result:
            yield category, item
        return

    if isinstance(result, dict):
        for key, value in result.items():
            next_prefix = f"{category_prefix}.{key}" if category_prefix else key
            if isinstance(value, list):
                yield from _flatten(value, next_prefix)
            elif isinstance(value, dict):
                # A dict here is either a nested category (scraper_dunciad's
                # 'threebk_dunciad' wrapper) or a single leaf data-dict
                # (a dunciad_summaries/testimonies entry). Tell them apart
                # by whether its own values are themselves lists/dicts.
                is_leaf = bool(value) and all(not isinstance(v, (list, dict)) for v in value.values())
                if is_leaf:
                    yield category_prefix or key, value
                else:
                    yield from _flatten(value, next_prefix)
            else:
                yield next_prefix, value


def push_scraper_output(source: str, result, batch_size: int = 500):
    """Serialize and insert every node/entry from one scraper's output
    into its matching typed table. Safe to call repeatedly, but not
    idempotent -- see clear_source() if you need to re-run a scraper
    without duplicating rows."""
    session = SessionLocal()
    try:
        rows = []
        count = 0
        skipped = 0
        category_counts = {}
        skipped_details = []  # Track what was skipped
        
        for category, item in _flatten(result):
            row = _row_for_node(source, category, item)
            if row is None:
                skipped += 1
                skipped_details.append((category, type(item).__name__))
                continue
            rows.append(row)
            count += 1
            category_counts[category] = category_counts.get(category, 0) + 1
            if len(rows) >= batch_size:
                session.bulk_save_objects(rows)
                session.commit()
                rows = []
        if rows:
            session.bulk_save_objects(rows)
            session.commit()
        
        # Detailed logging
        if count == 0:
            print(f"[db] {source}: ⚠️  inserted 0 rows" + (f", skipped {skipped}" if skipped else ""))
            if skipped > 0:
                print(f"     All {skipped} items were skipped (not matching any node type)")
                if skipped_details:
                    print(f"     Skipped types: {skipped_details[:5]}")  # Show first 5
        else:
            print(f"[db] {source}: ✓ inserted {count} rows" + (f", skipped {skipped}" if skipped else ""))
            if category_counts:
                print(f"     Categories: {dict(category_counts)}")
            if skipped > 0:
                print(f"     ⚠️  Skipped {skipped} items:")
                for cat, typ in skipped_details[:10]:  # Show first 10
                    print(f"        - {cat}: {typ}")
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def clear_source(source: str):
    """Delete all existing rows for a source across every table, for
    idempotent re-scrapes."""
    session = SessionLocal()
    try:
        for table in Base.metadata.sorted_tables:
            session.execute(
                text(f"DELETE FROM {table.name} WHERE source = :source"),
                {"source": source},
            )
        session.commit()
        print(f"[db] cleared existing rows for {source}")
    finally:
        session.close()


def clear_source_categories(source: str, categories: list[str]):
    """Delete rows for specific categories of a source, leaving the rest intact."""
    session = SessionLocal()
    try:
        for table in Base.metadata.sorted_tables:
            session.execute(
                text(
                    f"DELETE FROM {table.name} WHERE source = :source "
                    f"AND category = ANY(:categories)"
                ),
                {"source": source, "categories": categories},
            )
        session.commit()
        print(f"[db] cleared {categories} for {source}")
    finally:
        session.close()


if __name__ == "__main__":
    init_db()
