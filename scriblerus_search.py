"""
Search API for Scriblerus literature corpus.

Provides semantic search across all scraped 18th century texts with:
- Full-text search across all tables
- Semantic similarity via embeddings
- Category and source filtering
- Raw vector access for advanced analysis
"""

from difflib import SequenceMatcher
from sqlalchemy import text
from sqlalchemy.orm import Session
from typing import List, Optional, Dict, Any, TYPE_CHECKING
import json
import re

from text_clean import clean_display_text, is_apparatus_line, is_title_or_contents_line
import literary_works

if TYPE_CHECKING:
    import torch
    from sentence_transformers import SentenceTransformer

# Prefer sharing ml.py's singleton so we don't load MiniLM twice.
_model = None
_embedding_cache: dict[str, Any] = {}
# Cap in-memory caches so repeated searches can't grow without bound.
_MAX_EMBEDDING_CACHE = 512
# Process DB vectors in chunks instead of materializing the whole corpus.
_VECTOR_BATCH = 2048

TABLES_WITH_SYLLABLES = {
    "poem_nodes",
    "play_nodes",
    "short_general_nodes",
    "chapter_prose_nodes",
}

# Later editors (Elwin, Buckley) are not the Scriblerus text. Warburton
# stays: Pope named him literary executor. 1743 Dunciad paratext (Cleland,
# Scriblerus, Aristarchus, appendices) may be relevant to Sense. Indices
# and the 1729 Variorum sentence-rubble are not.
EXCLUDED_SENSE_CATEGORIES = (
    "threebk_dunciad.dunciad_index",
    "threebk_dunciad.dunciad_essays_",
    "threebk_dunciad.dunciad_appendices",
    "fourbk_dunciad.index_",
    "_elwin_",
    "elwin_preface",
    "elwin_intro",
    "_contents",
)
EXCLUDED_SOUND_CATEGORIES = EXCLUDED_SENSE_CATEGORIES + (
    "_ftns",
    "footnote",
    "_notes",
    "_index",
)

MIN_SENSE_WORDS = 5
MIN_SENSE_CHARS = 40
MIN_SOUND_WORDS = 2
MIN_SOUND_CHARS = 4
# Sound is line-shaped. Paragraphs win by lucky windows, not cadence.
MAX_SOUND_WORDS = 36
MIN_SENSE_SIMILARITY = 0.35
# MIN_SENSE_SIMILARITY = 0.25
# Result-result overlap: catches near-duplicate lines across editions/sources.
TEXT_OVERLAP_THRESHOLD = 0.82
# Cluster only a ranked pool so we never do O(n²) on the full corpus.
CLUSTER_POOL = 80


def load_model():
    global _model
    if _model is None:
        try:
            import ml
            _model = ml.load_model()
        except Exception:
            from sentence_transformers import SentenceTransformer
            _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def embed_text(text: str):
    """Generate embedding for a text string (always on CPU for DB vector compare)."""
    import torch
    model = load_model()
    with torch.no_grad():
        vec = model.encode([text], convert_to_tensor=True)[0]
    return vec.detach().cpu()


def get_cached_embedding(cache_key: str, text: str):
    """Get or compute embedding with a bounded cache."""
    if cache_key not in _embedding_cache:
        if len(_embedding_cache) >= _MAX_EMBEDDING_CACHE:
            # Drop an arbitrary older entry (dict preserves insertion order).
            _embedding_cache.pop(next(iter(_embedding_cache)))
        _embedding_cache[cache_key] = embed_text(text)
    return _embedding_cache[cache_key]


def clear_cache():
    """Clear embedding cache (useful after data changes)."""
    _embedding_cache.clear()


def normalize_for_dedupe(text: str) -> str:
    cleaned = clean_display_text(text).lower()
    cleaned = re.sub(r"[^a-z0-9\s]", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def dedupe_results(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep the highest-scoring copy of exactly identical lines."""
    best: dict[str, Dict[str, Any]] = {}
    for result in results:
        key = normalize_for_dedupe(result.get("text") or "")
        if not key:
            continue
        existing = best.get(key)
        if existing is None or result.get("similarity", 0) > existing.get("similarity", 0):
            best[key] = result
    return list(best.values())


def text_overlap_ratio(a: str, b: str) -> float:
    na = normalize_for_dedupe(a)
    nb = normalize_for_dedupe(b)
    if not na or not nb:
        return 0.0
    shorter, longer = (na, nb) if len(na) <= len(nb) else (nb, na)
    if shorter in longer and len(shorter) >= 20:
        return len(shorter) / len(longer)
    return SequenceMatcher(None, na, nb).ratio()


def results_overlap(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    return text_overlap_ratio(a.get("text") or "", b.get("text") or "") >= TEXT_OVERLAP_THRESHOLD


def clip_to_sentence_end(text: str, soft_max: int = 480, hard_max: int = 900) -> str:
    """
    Truncate long prose so the snippet ends on sentence punctuation.
    Stretches past soft_max to the next . ! ? … ; rather than cutting mid-clause.
    """
    t = (text or "").strip()
    if not t or len(t) <= soft_max:
        return t

    window = t[:hard_max]
    # Prefer first terminator at/after the soft limit (stretch forward).
    match = re.search(r'[.!?…;]["\')\]]*', window[soft_max:])
    if match:
        return window[: soft_max + match.end()].rstrip()

    # Else last terminator in the window (still a complete sentence if possible).
    for i in range(len(window) - 1, max(soft_max // 2, 0), -1):
        if window[i] in ".!?…;":
            end = i + 1
            while end < len(window) and window[end] in "\"')]":
                end += 1
            return window[:end].rstrip()

    return window.rstrip()


# Colon counts: Pope verse often ends a complete line with :
_SENTENCE_END_RE = re.compile(r'[.!?…;:]["\')\]]*\s*$')


TABLE_TEXT_FIELDS = {
    "poem_nodes": "line",
    "play_nodes": "line",
    "short_general_nodes": "text",
    "chapter_prose_nodes": "text",
}


def ends_with_sentence_punct(text: str) -> bool:
    return bool(_SENTENCE_END_RE.search((text or "").strip()))


def _looks_like_display_line(text: str) -> bool:
    """Skip mid-word / note crumbs so expansion does not become Break / Priscian."""
    words = re.findall(r"[A-Za-z']+", text or "")
    return len(words) >= 4 or len((text or "").strip()) >= 28


def expand_to_period(
    db: Session,
    table: str,
    row_id: int,
    source: str,
    category: Optional[str],
    seed_text: str,
    max_extra_lines: int = 2,
    max_chars: int = 720,
) -> str:
    """
    Grow a short hit forward through following rows in the same source
    until the snippet ends on . ! ? … ; or :.
    Do not swallow one-word enjambment crumbs as fake context.
    """
    seed = clean_display_text(seed_text)
    if not seed or ends_with_sentence_punct(seed):
        return seed

    text_field = TABLE_TEXT_FIELDS.get(table)
    if not text_field:
        return seed

    params: Dict[str, Any] = {
        "source": source,
        "id": row_id,
        "lim": max_extra_lines,
    }
    filters = ["source = :source", "id > :id", f"{text_field} IS NOT NULL"]
    if category is not None:
        filters.append("category = :category")
        params["category"] = category

    sql = f"""
        SELECT id, {text_field} AS text
        FROM {table}
        WHERE {' AND '.join(filters)}
        ORDER BY id ASC
        LIMIT :lim
    """
    parts = [seed]
    try:
        rows = db.execute(text(sql), params).fetchall()
    except Exception:
        return seed

    for row in rows:
        nxt = clean_display_text(row._mapping["text"] or "")
        if not nxt:
            continue
        if not _looks_like_display_line(nxt):
            break
        parts.append(nxt)
        joined = "\n".join(parts)
        if ends_with_sentence_punct(nxt) or len(joined) >= max_chars:
            break

    return "\n".join(parts)


def _passage_extra_select(table: str) -> str:
    if table == "poem_nodes":
        return ", book_number, line_number"
    if table == "play_nodes":
        return ", speaker, act_number, scene_number"
    return ""


def _row_to_passage_line(row_map: Dict[str, Any], text_content: str) -> Dict[str, Any]:
    return {
        "id": row_map.get("id"),
        "text": text_content,
        "book_number": row_map.get("book_number"),
        "line_number": row_map.get("line_number"),
        "speaker": row_map.get("speaker"),
        "act_number": row_map.get("act_number"),
        "scene_number": row_map.get("scene_number"),
    }


def fetch_adjacent_lines(
    db: Session,
    table: str,
    row_id: int,
    source: str,
    category: Optional[str],
    *,
    before: int = 3,
    after: int = 3,
    max_chars_each: int = 420,
) -> tuple[list[str], list[str]]:
    """Preceding and following display lines in the same source (for situating, not the card)."""
    packed = passage_neighbors_for_hit(
        db,
        {
            "table": table,
            "id": row_id,
            "source": source,
            "category": category,
        },
        before=before,
        after=after,
        max_chars_each=max_chars_each,
    )
    return (
        [r["text"] for r in packed.get("before") or []],
        [r["text"] for r in packed.get("after") or []],
    )


def passage_neighbors_for_hit(
    db: Session,
    hit: Dict[str, Any],
    *,
    before: int = 10,
    after: int = 10,
    max_chars_each: int = 2400,
) -> Dict[str, Any]:
    """Seed plus nearby rows (closest-first pools), with book/speaker when present."""
    table = str(hit.get("table") or "")
    text_field = TABLE_TEXT_FIELDS.get(table)
    row_id = hit.get("id")
    source = str(hit.get("source") or "")
    seed_text = clean_display_text(hit.get("match_text") or hit.get("text") or "")
    empty = {
        "seed": {"id": row_id, "text": seed_text},
        "before": [],
        "after": [],
    }
    if not text_field or row_id is None or not source:
        return empty

    extra = _passage_extra_select(table)
    params: Dict[str, Any] = {"source": source, "id": int(row_id)}
    filters = ["source = :source", f"{text_field} IS NOT NULL"]
    category = hit.get("category")
    if category is not None:
        filters.append("category = :category")
        params["category"] = category
    where = " AND ".join(filters)

    seed = dict(empty["seed"])
    try:
        seed_row = db.execute(
            text(
                f"SELECT id, {text_field} AS text{extra} FROM {table} "
                f"WHERE id = :id AND source = :source"
            ),
            {"id": int(row_id), "source": source},
        ).fetchone()
        if seed_row:
            sm = seed_row._mapping
            seed = _row_to_passage_line(
                sm,
                seed_text or clean_display_text(sm.get("text") or ""),
            )
    except Exception:
        pass

    def _side(direction: str, limit: int) -> list[Dict[str, Any]]:
        side_params = {**params, "lim": limit}
        side_filters = list(filters)
        if direction == "before":
            side_filters.append("id < :id")
            order = "id DESC"
        else:
            side_filters.append("id > :id")
            order = "id ASC"
        sql = f"""
            SELECT id, {text_field} AS text{extra}
            FROM {table}
            WHERE {' AND '.join(side_filters)}
            ORDER BY {order}
            LIMIT :lim
        """
        try:
            rows = db.execute(text(sql), side_params).fetchall()
        except Exception:
            return []
        out: list[Dict[str, Any]] = []
        total = 0
        for row in rows:
            rm = row._mapping
            nxt = clean_display_text(rm.get("text") or "")
            if not nxt or not _looks_like_display_line(nxt):
                continue
            if is_apparatus_line(nxt) or is_title_or_contents_line(nxt):
                continue
            if total and total + len(nxt) > max_chars_each:
                break
            out.append(_row_to_passage_line(rm, nxt))
            total += len(nxt)
        return out

    return {
        "seed": seed,
        "before": _side("before", before),
        "after": _side("after", after),
    }


def neighbor_window_for_hit(
    db: Session,
    hit: Dict[str, Any],
    *,
    before: int = 3,
    after: int = 3,
) -> str:
    """Marked line plus neighbors, labeled for a situating prompt."""
    packed = passage_neighbors_for_hit(db, hit, before=before, after=after)
    seed = (packed.get("seed") or {}).get("text") or ""
    before_lines = [r["text"] for r in packed.get("before") or []]
    after_lines = [r["text"] for r in packed.get("after") or []]
    # before pool is closest-first; show in reading order.
    before_lines = list(reversed(before_lines))
    parts = []
    if before_lines:
        parts.append("BEFORE:\n" + "\n".join(before_lines))
    parts.append("LINE:\n" + seed)
    if after_lines:
        parts.append("AFTER:\n" + "\n".join(after_lines))
    return "\n\n".join(parts)


def enrich_results_with_sentence_context(
    db: Session,
    results: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Attach match_text and expand text through the next period for display."""
    enriched: List[Dict[str, Any]] = []
    for result in results:
        item = dict(result)
        seed = item.get("text") or ""
        if not (item.get("match_text") or "").strip():
            item["match_text"] = seed
        table = item.get("table") or ""
        row_id = item.get("id")
        source = item.get("source") or ""
        if table and row_id is not None and source:
            expanded = expand_to_period(
                db,
                table,
                int(row_id),
                source,
                item.get("category"),
                seed,
            )
            item["text"] = expanded
            item["full_text"] = expanded
        variants = []
        for variant in item.get("variants") or []:
            v = dict(variant)
            v_seed = v.get("text") or ""
            if not (v.get("match_text") or "").strip():
                v["match_text"] = v_seed
            v_table = v.get("table") or table
            v_id = v.get("id")
            v_source = v.get("source") or source
            if v_table and v_id is not None and v_source:
                v_expanded = expand_to_period(
                    db,
                    v_table,
                    int(v_id),
                    v_source,
                    v.get("category") or item.get("category"),
                    v_seed,
                )
                v["text"] = v_expanded
                v["full_text"] = v_expanded
            variants.append(v)
        item["variants"] = variants
        literary_works.stamp_work_title(item)
        for v in item["variants"]:
            literary_works.stamp_work_title(v)
        enriched.append(item)
    return enriched


def _variant_from_result(result: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": result["id"],
        "table": result.get("table"),
        "source": result.get("source"),
        "category": result.get("category"),
        "text": result.get("text"),
        "match_text": result.get("match_text"),
        "similarity": result.get("similarity"),
    }


def cluster_overlapping_results(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Group near-duplicate answer lines under one primary hit.
    Uses fuzzy text match and embedding similarity between results.
    """
    sorted_results = sorted(results, key=lambda x: x.get("similarity", 0), reverse=True)
    clusters: List[Dict[str, Any]] = []

    for result in sorted_results:
        merged = False
        for cluster in clusters:
            if results_overlap(result, cluster):
                cluster.setdefault("variants", []).append(_variant_from_result(result))
                merged = True
                break
        if not merged:
            primary = dict(result)
            primary["variants"] = []
            clusters.append(primary)

    return clusters


def finalize_results(results: List[Dict[str, Any]], include_vectors: bool = False) -> List[Dict[str, Any]]:
    finalized: List[Dict[str, Any]] = []
    for result in results:
        item = {k: v for k, v in result.items() if k != "_embedding"}
        if not include_vectors:
            item.pop("embedding", None)
        variants = item.get("variants") or []
        item["variants"] = [
            {k: v for k, v in variant.items() if k != "_embedding"}
            for variant in variants
        ]
        finalized.append(item)
    return finalized


def cheap_syllable_count(text: str) -> int:
    words = re.findall(r"[a-zA-Z']+", text.lower())
    if not words:
        return 0
    return sum(max(1, len(re.findall(r"[aeiouy]+", word))) for word in words)


def is_excluded_sense_category(category: str) -> bool:
    cat = (category or "").lower()
    return any(marker in cat for marker in EXCLUDED_SENSE_CATEGORIES)


def is_excluded_sound_category(category: str) -> bool:
    cat = (category or "").lower()
    return any(marker in cat for marker in EXCLUDED_SOUND_CATEGORIES)


def is_searchable_sense_text(text: str) -> bool:
    cleaned = clean_display_text(text)
    if is_apparatus_line(cleaned):
        return False
    if is_title_or_contents_line(cleaned):
        return False
    if len(cleaned) < MIN_SENSE_CHARS:
        return False
    words = re.findall(r"[a-zA-Z']+", cleaned)
    return len(words) >= MIN_SENSE_WORDS


def is_searchable_sound_text(text: str) -> bool:
    cleaned = clean_display_text(text)
    if is_apparatus_line(cleaned):
        return False
    if len(cleaned) < MIN_SOUND_CHARS:
        return False
    words = re.findall(r"[a-zA-Z']+", cleaned)
    if len(words) < MIN_SOUND_WORDS:
        return False
    # Drop ALL-CAPS titles / section headers (not spoken verse)
    letters = re.sub(r'[^A-Za-z]', '', cleaned)
    if len(letters) >= 8 and letters.isupper():
        return False
    # Drop page/line citation crumbs
    if re.fullmatch(r"p\.\s*\d+\.?", cleaned.strip(), flags=re.IGNORECASE):
        return False
    if re.fullmatch(r"\[\d{1,4}\]", cleaned.strip()):
        return False
    if len(words) > MAX_SOUND_WORDS:
        return False
    return True


_LEXICAL_STOP = {
    "a", "an", "the", "and", "or", "but", "of", "to", "in", "on", "at", "for",
    "by", "with", "from", "as", "is", "are", "was", "were", "be", "been", "that",
    "this", "his", "her", "its", "their", "our", "my", "your", "not", "no", "nor",
    "so", "if", "then", "than", "too", "very", "can", "may", "will", "shall",
    "do", "did", "does", "have", "has", "had", "who", "whom", "which", "what",
    "when", "where", "how", "all", "any", "each", "few", "more", "most", "other",
    "some", "such", "into", "over", "after", "before", "between", "through",
}


_CHUNK_RE = re.compile(
    r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+|[A-Za-z0-9]+(?:['’][A-Za-z]+)*"
)
_VERSE_SPLIT_RE = re.compile(r"(?<=[,;:.!?])\s+(?=[A-Z“\"‘\(])")


def _query_chunks_original(query: str) -> List[str]:
    return _CHUNK_RE.findall(query or "")


def _query_chunks(query: str) -> List[str]:
    return [c.lower() for c in _query_chunks_original(query)]


def _token_is_name_like(token: str, *, first: bool = False, sole: bool = False) -> bool:
    """
    A name is hyphenated (Ebn-Hai) or capitalized (Scriblerus).
    Ordinary lowercase English is not a name, even at 5+ letters.
    Leading title-case in a longer line is sentence case, not a name.
    """
    if not token:
        return False
    if token.lower() in _LEXICAL_STOP:
        return False
    if "-" in token:
        return True
    if not any(c.isupper() for c in token):
        return False
    if first and not sole and token[0].isupper() and token[1:].islower():
        return False
    return True


def name_spans_from_query(query: str) -> List[str]:
    """
    Name-boundary policy (we do not guess from phonetics alone):

    1. A short query where every chunk is name-like is one name
       ("Ebn-Hai Paw-Waw", "Scriblerus").
    2. In ordinary verse or mixed English, only hyphenated compounds
       are names. Mid-line capitals (Watch'd, Streams) are not.
    """
    chunks = _query_chunks_original(query)
    if not chunks:
        return []
    hyphenated = [
        c.lower() for c in chunks
        if "-" in c and c.lower() not in _LEXICAL_STOP
    ]
    sole = len(chunks) == 1
    if sole and _token_is_name_like(chunks[0], first=True, sole=True):
        return [chunks[0].lower()]
    if 2 <= len(chunks) <= 6 and all(
        _token_is_name_like(c, first=False, sole=False) for c in chunks
    ):
        parts: List[str] = []
        for chunk in chunks:
            parts.extend(p for p in chunk.lower().split("-") if p)
        return ["-".join(parts)]
    return hyphenated


def sound_query_units(query: str) -> List[str]:
    """
    Split a pasted couplet into verse lines so Sound compares pentameter
    to pentameter instead of one 20-syllable blob.
    """
    text = (query or "").strip()
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1].strip()
    if not text:
        return []
    lines = [ln.strip("()[] ").strip() for ln in text.splitlines() if ln.strip()]
    units: List[str] = []
    for ln in lines:
        parts = [p.strip("()[] ") for p in _VERSE_SPLIT_RE.split(ln) if p.strip()]
        if len(parts) >= 2 and all(len(re.findall(r"[A-Za-z']+", p)) >= 4 for p in parts):
            units.extend(parts)
        else:
            units.append(ln)
    return units or [text]


def distinctive_query_tokens(query: str) -> List[str]:
    """Name spans first, then their 2-part compounds — not bare 3-letter crumbs."""
    tokens: List[str] = []
    for span in name_spans_from_query(query):
        tokens.append(span)
        parts = [p for p in span.split("-") if p]
        if len(parts) >= 4:
            for i in range(len(parts) - 1):
                tokens.append(f"{parts[i]}-{parts[i + 1]}")
        elif len(parts) == 2:
            tokens.append(span)
    seen = set()
    out = []
    for t in tokens:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def lexical_search_patterns(query: str) -> List[str]:
    """ILIKE patterns for a whole name and its compounds, not 'hai'/'hair'."""
    patterns: List[str] = []
    for token in distinctive_query_tokens(query):
        patterns.append(token)
        patterns.append(token.replace("-", " "))
        compact = token.replace("-", "")
        if len(compact) >= 6:
            patterns.append(compact)
    seen = set()
    out = []
    for p in patterns:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def lexical_match_score(query: str, text: str) -> float:
    """
    1.0 if the whole name span is present (hyphen/space/compact).
    Partial compound overlap is weaker so 'Paw-Waw' alone is not the full name.
    """
    spans = name_spans_from_query(query)
    if not spans:
        return 0.0
    hay = clean_display_text(text).lower()
    hay_compact = re.sub(r"[^a-z0-9]", "", hay)
    hay_folded = re.sub(r"[\s\-]+", "-", hay)

    best = 0.0
    for span in spans:
        compact = span.replace("-", "")
        spaced = span.replace("-", " ")
        if span in hay_folded or span in hay or spaced in hay or (
            len(compact) >= 6 and compact in hay_compact
        ):
            best = max(best, 1.0)
            continue
        parts = [p for p in span.split("-") if p]
        if len(parts) >= 2:
            hit_compounds = 0
            compounds = [f"{parts[i]}-{parts[i + 1]}" for i in range(len(parts) - 1)]
            for comp in compounds:
                if comp in hay_folded or comp.replace("-", " ") in hay or comp.replace("-", "") in hay_compact:
                    hit_compounds += 1
            if compounds:
                best = max(best, 0.45 * (hit_compounds / len(compounds)))
    return float(min(1.0, best))


def blend_sound_score(phonetic: float, lexical: float, name_echo: float = 0.0) -> float:
    """Exact names and satiric name-echoes outrank generic phone overlap."""
    if lexical >= 0.5:
        return max(phonetic, name_echo, 0.72 + 0.28 * lexical)
    if name_echo >= 0.55:
        return max(phonetic, 0.58 + 0.36 * name_echo)
    return phonetic


def query_has_distinctive_names(query: str) -> bool:
    """True when the query is (or contains) a name span, not ordinary verse."""
    return bool(name_spans_from_query(query))


def sound_hit_is_relevant(
    phonetic: float,
    lexical: float,
    *,
    name_echo: float = 0.0,
    named_query: bool = False,
    has_name_hits: bool = False,
    min_phonetic: float = 0.55,
) -> bool:
    """
    Relevant if the line names the query, echoes its name-sound, or
    (for ordinary queries) has a real phonetic match.

    When the query is a distinctive name and those passages exist,
    generic phone-overlap without a name echo is not relevant.
    """
    if lexical >= 0.5 or name_echo >= 0.55:
        return True
    if named_query and has_name_hits:
        return False
    return phonetic >= min_phonetic


SOUND_TEXT_TABLES = [
    ("poem_nodes", "line"),
    ("play_nodes", "line"),
    ("short_general_nodes", "text"),
    ("chapter_prose_nodes", "text"),
]


def fetch_lexical_hits(
    db: Session,
    query: str,
    sources: Optional[List[str]] = None,
    works: Optional[List[str]] = None,
    categories: Optional[List[str]] = None,
    limit_per_table: int = 80,
) -> List[Dict[str, Any]]:
    """Pull rows that actually contain the query's distinctive names/tokens."""
    import literary_works

    patterns = lexical_search_patterns(query)
    if not patterns:
        return []

    hits: List[Dict[str, Any]] = []
    for table_name, text_field in SOUND_TEXT_TABLES:
        filters = [f"{text_field} IS NOT NULL"]
        params: Dict[str, Any] = {}
        like_clauses = []
        for i, pat in enumerate(patterns):
            key = f"p{i}"
            like_clauses.append(f"CAST({text_field} AS TEXT) ILIKE :{key}")
            params[key] = f"%{pat}%"
        filters.append("(" + " OR ".join(like_clauses) + ")")

        scope_clause, scope_params = literary_works.build_scope_filter(sources, works)
        if scope_clause:
            filters.append(scope_clause)
            params.update(scope_params)
        elif categories:
            filters.append("category = ANY(:categories)")
            params["categories"] = categories

        sql = f"""
            SELECT id, source, category, {text_field} AS text,
                   meter, syllable_count, stress_notation
            FROM {table_name}
            WHERE {" AND ".join(filters)}
            LIMIT :lim
        """
        params["lim"] = limit_per_table
        try:
            rows = db.execute(text(sql), params).fetchall()
        except Exception:
            continue
        for row in rows:
            row_map = row._mapping
            text_content = clean_display_text(row_map["text"] or "")
            if not text_content:
                continue
            hits.append({
                "table": table_name,
                "id": row_map["id"],
                "source": row_map["source"],
                "category": row_map["category"],
                "text": text_content,
                "meter": row_map["meter"] if "meter" in row_map else None,
                "syllable_count": row_map["syllable_count"] if "syllable_count" in row_map else None,
                "stress_notation": row_map["stress_notation"] if "stress_notation" in row_map else None,
            })
    return hits


def rank_by_relation(
    results: List[Dict[str, Any]],
    relation: str = "similar",
    limit: int = 20,
    score_key: str = "similarity",
) -> List[Dict[str, Any]]:
    """Rank cosine scores: similar (high), opposite (low), orthogonal (near 0)."""
    rel = (relation or "similar").lower()
    if rel == "opposite":
        print("handling in opposite: ", [i[score_key] for i in results])
        results.sort(key=lambda x: x[score_key])
    elif rel == "orthogonal":
        results.sort(key=lambda x: abs(x[score_key]))
    else:
        results.sort(key=lambda x: x[score_key], reverse=True)
    return results[:limit]


EMBED_TABLES = (
    "poem_nodes",
    "poem_annotation_nodes",
    "play_nodes",
    "general_nodes",
    "short_general_nodes",
    "chapter_prose_nodes",
    "misc_rows",
)


def embedding_coverage(db: Session) -> Dict[str, Any]:
    """How many rows already have MiniLM FLOAT[] vectors in Postgres."""
    tables = []
    total = 0
    embedded = 0
    for table in EMBED_TABLES:
        try:
            row = db.execute(
                text(f"SELECT COUNT(*) AS n, COUNT(embedding) AS e FROM {table}")
            ).mappings().one()
        except Exception:
            continue
        n, e = int(row["n"]), int(row["e"])
        total += n
        embedded += e
        tables.append({"table": table, "rows": n, "embedded": e})
    return {
        "tables": tables,
        "rows": total,
        "embedded": embedded,
        "ready": embedded > 0,
    }


def extract_text_from_row(row_dict: Dict) -> str:
    """Extract searchable text from a database row."""
    # Try common text fields
    for field in ['line', 'text', 'data']:
        if field in row_dict and row_dict[field]:
            val = row_dict[field]
            if isinstance(val, str):
                return val
            elif isinstance(val, dict):
                # For JSONB fields, extract text content
                if 'text' in val:
                    return val['text'] if isinstance(val['text'], str) else str(val['text'])
                return json.dumps(val)
    return ""


def search_literature(
    db: Session,
    query: str,
    sources: Optional[List[str]] = None,
    categories: Optional[List[str]] = None,
    works: Optional[List[str]] = None,
    limit: int = 20,
    include_vectors: bool = False,
    relation: str = "similar",
    max_syllables: Optional[int] = None,
    min_similarity: Optional[float] = None,
    name_lock: bool = True,
) -> List[Dict[str, Any]]:
    """
    Semantic search across all Scriblerus literature tables.
    
    Args:
        db: Database session
        query: Search query text
        sources: Optional list of source names to filter (e.g., ['gulliver', 'dunciad'])
        categories: Optional list of categories to filter (legacy)
        works: Optional literary work ids (refines within a collection)
        limit: Maximum number of results
        include_vectors: Whether to include raw embedding vectors in results
        relation: similar | opposite | orthogonal
        max_syllables: optional explicit cap (sound-style); not inferred from query
        min_similarity: floor for similar-relation cosine (default MIN_SENSE_SIMILARITY)
        name_lock: if True, named queries keep lexical hits and drop embedding-only neighbors
    
    Returns:
        List of search results with similarity scores, ranked by relation
    """
    import literary_works

    query_embedding = embed_text(query)
    candidate_cap = max(limit * 4, CLUSTER_POOL)
    
    # Each table with its text column and whether it's JSONB
    # Verse/prose the reader quotes. Skip annotation / general / misc — those
    # tables are slow to scan and rarely the Sense hit we want.
    tables = [
        ('poem_nodes',            'line', False),
        ('play_nodes',            'line', False),
        ('short_general_nodes',   'text', False),
        ('chapter_prose_nodes',   'text', False),
    ]
    
    results = []
    print(f"[search_literature] relation received = {relation!r}")
    for table, text_col, is_jsonb in tables:
        filters = ["embedding IS NOT NULL"]
        params: dict = {}
        scope_clause, scope_params = literary_works.build_scope_filter(sources, works)
        if scope_clause:
            filters.append(scope_clause)
            params.update(scope_params)
        elif categories:
            filters.append("category = ANY(:categories)")
            params["categories"] = categories
        has_syllables = table in TABLES_WITH_SYLLABLES
        if max_syllables and has_syllables:
            filters.append("syllable_count <= :max_syl")
            params["max_syl"] = max_syllables
        
        where_clause = " AND ".join(filters)
        syllable_select = ", syllable_count" if has_syllables else ""
        offset = 0

        # Stream rows in batches so we never hold ~34k Python float arrays at once.
        while True:
            batch_params = {**params, "lim": _VECTOR_BATCH, "off": offset}
            query_sql = f"""
                SELECT id, source, category, {text_col} AS txt, embedding{syllable_select}
                FROM {table}
                WHERE {where_clause}
                ORDER BY id
                LIMIT :lim OFFSET :off
            """
            rows = db.execute(text(query_sql), batch_params).fetchall()
            if not rows:
                break

            embeddings = []
            kept_rows = []
            for row in rows:
                row_map = row._mapping
                category = row_map['category'] or ""
                if is_excluded_sense_category(category):
                    continue

                raw_text = row_map['txt']
                text_content = clean_display_text(
                    extract_text_from_row({'text': raw_text} if is_jsonb else {'line': raw_text})
                )
                if not is_searchable_sense_text(text_content):
                    continue

                syllable_count = row_map['syllable_count'] if has_syllables else cheap_syllable_count(text_content)
                if max_syllables and syllable_count and syllable_count > max_syllables:
                    continue

                emb = row_map['embedding']
                if not emb:
                    continue

                embeddings.append(emb)
                kept_rows.append((row_map, text_content, syllable_count, category))

            if embeddings:
                import torch
                row_embeddings = torch.tensor(embeddings, dtype=torch.float32)
                similarities = torch.nn.functional.cosine_similarity(
                    query_embedding.unsqueeze(0), row_embeddings
                )
                sim_list = similarities.tolist()
                del row_embeddings, similarities, embeddings

                for i, (row_map, text_content, syllable_count, category) in enumerate(kept_rows):
                    similarity = float(sim_list[i])
                    if name_lock:
                        lexical = lexical_match_score(query, text_content)
                        # print("lexical score 1 ", lexical)
                        if lexical >= 0.5:
                            similarity = max(similarity, 0.5 + 0.5 * lexical)
                    floor = MIN_SENSE_SIMILARITY if min_similarity is None else float(min_similarity)
                    # print("FLOOR!? ", floor)
                    if (relation or "similar").lower() == "similar" and similarity < floor:
                        print("ARE WE RETURNING EARLY?")
                        continue

                    result = {
                        'table': table,
                        'id': row_map['id'],
                        'source': row_map['source'],
                        'category': category,
                        # Seed line/chunk; enrich expands through next period for display.
                        'text': text_content,
                        'full_text': text_content,
                        'similarity': similarity,
                        'syllable_count': syllable_count,
                    }
                    if include_vectors:
                        result['embedding'] = row_map['embedding']
                    results.append(result)

            offset += len(rows)
            if len(rows) < _VECTOR_BATCH:
                break

        # Trim early so results don't grow to the full corpus.
        if len(results) > candidate_cap * 3:
            results = rank_by_relation(results, relation, candidate_cap * 2)
        # print("oy vey 1 : ", [i for i in results])
    
    print(f"[search_literature] after per-table loop: {len(results)} results, relation={relation!r}")

    # Names and rare tokens (Ebn-Hai Paw-Waw) often miss MiniLM; inject those rows.
    # Ask/research passes set name_lock=False so ranking stays torch cosine.
    if name_lock and (relation or "similar").lower() == "similar":
        seen = {(r.get("table"), r.get("id")) for r in results}
        for hit in fetch_lexical_hits(db, query, sources, works, categories):
            lex = lexical_match_score(query, hit["text"])
            if lex < 0.5:
                continue
            key = (hit["table"], hit["id"])
            blended = 0.5 + 0.5 * lex
            if key in seen:
                for r in results:
                    if (r.get("table"), r.get("id")) == key:
                        r["similarity"] = max(r.get("similarity") or 0, blended)
                        break
            else:
                seen.add(key)
                results.append({
                    "table": hit["table"],
                    "id": hit["id"],
                    "source": hit["source"],
                    "category": hit["category"],
                    "text": hit["text"],
                    "full_text": hit["text"],
                    "similarity": blended,
                    "syllable_count": hit.get("syllable_count"),
                })

        # If this is a named query and those passages exist, drop embedding-only neighbors.
        if query_has_distinctive_names(query) and any(
            lexical_match_score(query, r.get("text") or "") >= 0.5 for r in results
        ):
            results = [
                r for r in results
                if lexical_match_score(query, r.get("text") or "") >= 0.5
            ]
    deduped = dedupe_results(results)
    print(f"[##search_literature] after dedupe_results: {len(deduped)}")

    ranked = rank_by_relation(dedupe_results(results), relation, max(limit * 4, CLUSTER_POOL))
    print(f"[##search_literature] after rank_by_relation: {len(ranked)}, sample scores: {[r['similarity'] for r in ranked[:5]]}")

    clustered = cluster_overlapping_results(ranked)
    print(f"[##search_literature] after cluster_overlapping_results: {len(clustered)}")

    enriched = enrich_results_with_sentence_context(db, clustered[:limit])
    print(f"[##search_literature] after enrich: {len(enriched)}")

    # print("enriched results in search: ", enriched)
    # return finalize_results(enriched, include_vectors=include_vectors)
    final = finalize_results(enriched, include_vectors=include_vectors)
    print(f"[##search_literature] final: {len(final)}")
    return final


def get_by_source_category(
    db: Session,
    source: str,
    category: Optional[str] = None,
    limit: int = 100
) -> List[Dict[str, Any]]:
    """
    Retrieve all entries from a specific source and optionally category.
    Useful for browsing or exporting specific works.
    """
    tables = [
        'poem_nodes',
        'poem_annotation_nodes',
        'play_nodes',
        'general_nodes',
        'short_general_nodes',
        'chapter_prose_nodes',
        'misc_rows'
    ]
    
    results = []
    
    for table in tables:
        cat_filter = f"AND category = '{category}'" if category else ""
        query_sql = f"""
            SELECT *
            FROM {table}
            WHERE source = '{source}' {cat_filter}
            ORDER BY id
            LIMIT {limit}
        """
        
        rows = db.execute(text(query_sql)).fetchall()
        
        for row in rows:
            row_dict = dict(row._mapping)
            results.append({
                'table': table,
                **row_dict
            })
    
    return results


def list_sources(db: Session) -> List[Dict[str, Any]]:
    """List all available sources with their row counts."""
    tables = [
        'poem_nodes',
        'poem_annotation_nodes',
        'play_nodes',
        'general_nodes',
        'short_general_nodes',
        'chapter_prose_nodes',
        'misc_rows'
    ]
    
    sources = {}
    
    for table in tables:
        query_sql = f"""
            SELECT source, category, COUNT(*) as count
            FROM {table}
            GROUP BY source, category
        """
        rows = db.execute(text(query_sql)).fetchall()
        
        for row in rows:
            source_name = row.source
            if source_name not in sources:
                sources[source_name] = {
                    'name': source_name,
                    'total_rows': 0,
                    'categories': {}
                }
            
            sources[source_name]['total_rows'] += row.count
            sources[source_name]['categories'][row.category] = row.count
    
    return list(sources.values())
