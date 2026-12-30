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
from typing import List, Optional, Dict, Any, Callable, TYPE_CHECKING
import json
import os
import re
import threading
import time

from text_clean import (
    clean_display_text,
    coalesce_verse_crumbs,
    ends_with_abbrev_period,
    split_sentences,
    is_apparatus_line,
    is_editor_prose_in_verse,
    is_title_or_contents_line,
    line_ends_dangling,
    should_join_verse_crumb,
    should_join_split_word,
    short_exclamation_head,
)
import literary_works

_CLEAN_DISPLAY_CACHE: dict[str, str] = {}
_CLEAN_DISPLAY_CACHE_MAX = 30000
_clean_display_text_uncached = clean_display_text


def clean_display_text(text: str) -> str:  # noqa: F811
    """Cached display clean — Motif scoring re-reads the same archive lines."""
    key = text if isinstance(text, str) else ("" if text is None else str(text))
    cached = _CLEAN_DISPLAY_CACHE.get(key)
    if cached is not None:
        return cached
    cleaned = _clean_display_text_uncached(text)
    if len(_CLEAN_DISPLAY_CACHE) >= _CLEAN_DISPLAY_CACHE_MAX:
        _CLEAN_DISPLAY_CACHE.clear()
    _CLEAN_DISPLAY_CACHE[key] = cleaned
    return cleaned


if TYPE_CHECKING:
    import torch
    from sentence_transformers import SentenceTransformer

# Prefer sharing ml.py's singleton so we don't load Sense SLM (gte-small) twice.
_model = None
_embedding_cache: dict[str, Any] = {}
# Cap in-memory caches so repeated searches can't grow without bound.
_MAX_EMBEDDING_CACHE = 2048
# Process DB vectors in chunks instead of materializing the whole corpus.


def _search_debug(msg: str) -> None:
    """Verbose search_literature traces — set SCRIBLER_SEARCH_DEBUG=1 to enable."""
    if os.environ.get("SCRIBLER_SEARCH_DEBUG", "").strip() not in {"1", "true", "yes"}:
        return
    print(msg, flush=True)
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
    "_index",
    # Volume One Gutenberg buckets mixed later editor life/notes (e.g. Johnson)
    # into “intro” under Temple of Fame / Pastorals / etc. Not Club Motif text.
    "temple_of_fame_intro",
    "pastorals_intro",
    "messiah_intro",
    "windsor_forest_intro",
)
EXCLUDED_SOUND_CATEGORIES = EXCLUDED_SENSE_CATEGORIES + (
    "_ftns",
    "footnote",
    "_notes",
    "_index",
)

MIN_SENSE_WORDS = 5
# Char floor is a crumb guard only — real verse can be short
# ("Horror of horrors! what! his only son!" is 38 chars).
MIN_SENSE_CHARS = 24
MIN_SOUND_WORDS = 2
MIN_SOUND_CHARS = 4
# Sound is line-shaped. Paragraphs win by lucky windows, not cadence.
MAX_SOUND_WORDS = 36
MIN_SENSE_SIMILARITY = 0.35
# MIN_SENSE_SIMILARITY = 0.25
# Opposite corpus search: drop near-Ask Sense neighbors. Without an upper
# bound every row is kept, mid-scan sorts explode, and Next surfaces 500.
MAX_SENSE_SIMILARITY_OPPOSITE = 0.22
# Keep at most this many opposite/orthogonal Sense candidates while scanning.
# Ceiling alone still admits most of the corpus (sim ≤ 0.22); a hard pool
# cap is what stops hop /api-backend search from hanging into a Next 500.
OPPOSITE_SCAN_POOL = 96
# Result-result overlap: catches near-duplicate lines across editions/sources.
TEXT_OVERLAP_THRESHOLD = 0.82
# Cluster only a ranked pool so we never do O(n²) on the full corpus.
CLUSTER_POOL = 80


def _opposite_rank_key(similarity: float, relation: str) -> float:
    """Lower is better for opposite (anti) and orthogonal (near-zero)."""
    rel = (relation or "similar").lower()
    if rel == "orthogonal":
        return abs(float(similarity))
    return float(similarity)


def _push_opposite_pool(
    pool: List[Dict[str, Any]],
    hit: Dict[str, Any],
    *,
    relation: str,
    limit: int,
) -> None:
    """Bounded opposite shortlist — O(limit) replace, never grows past ``limit``."""
    if limit <= 0:
        return
    key = _opposite_rank_key(float(hit.get("similarity") or 0), relation)
    if len(pool) < limit:
        pool.append(hit)
        return
    # Evict the worst (highest key) when the new hit is strictly better.
    worst_i = max(
        range(len(pool)),
        key=lambda i: _opposite_rank_key(
            float(pool[i].get("similarity") or 0), relation
        ),
    )
    worst_key = _opposite_rank_key(
        float(pool[worst_i].get("similarity") or 0), relation
    )
    if key < worst_key:
        pool[worst_i] = hit

# A scribe's gap, not a sentence: "Desunt cœtera" means "the rest is missing."
_LACUNA_TOKENS = frozenset({
    "and", "now", "hic", "pauca", "desunt", "coetera", "caetera", "cetera",
    "nonnulla",
})
_SENSE_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def load_model():
    global _model
    if _model is None:
        try:
            import ml
            _model = ml.load_model()
        except Exception:
            from sentence_transformers import SentenceTransformer
            _model = SentenceTransformer("thenlper/gte-small (Sense SLM)", device="cpu")
    return _model


def embed_text(text: str):
    """Embed a string on CPU for DB vector compare; repeats hit a bounded cache."""
    if text in _embedding_cache:
        return _embedding_cache[text]
    import ml
    vec = ml.embed([text])[0].detach().cpu()
    if len(_embedding_cache) >= _MAX_EMBEDDING_CACHE:
        _embedding_cache.pop(next(iter(_embedding_cache)))
    _embedding_cache[text] = vec
    return vec


def remember_embeddings(texts: List[str], vecs) -> None:
    """Store already-computed vectors in the query embed cache."""
    cleaned = [" ".join(str(t or "").split()) for t in texts]
    for text, vec in zip(cleaned, vecs):
        if not text or vec is None:
            continue
        if len(_embedding_cache) >= _MAX_EMBEDDING_CACHE:
            _embedding_cache.pop(next(iter(_embedding_cache)))
        _embedding_cache[text] = vec


def embed_texts(texts: List[str]):
    """Batch-embed unique strings into the bounded query cache."""
    cleaned = [" ".join(str(t or "").split()) for t in texts if str(t or "").strip()]
    missing = [t for t in dict.fromkeys(cleaned) if t not in _embedding_cache]
    if missing:
        import ml

        # Length buckets keep a long prose row from padding every short line
        # in the same encode call. Cosines match a single padded batch.
        order = sorted(range(len(missing)), key=lambda i: len(missing[i]))
        vecs_out: list[Any] = [None] * len(missing)
        start = 0
        while start < len(order):
            end = start + 1
            base = len(missing[order[start]])
            while (
                end < len(order)
                and (end - start) < 8
                and len(missing[order[end]]) <= max(48, int(base * 1.35))
            ):
                end += 1
            idxs = order[start:end]
            part = ml.embed([missing[k] for k in idxs]).detach().cpu()
            for k, vec in zip(idxs, part):
                vecs_out[k] = vec
            start = end
        remember_embeddings(missing, vecs_out)
    return [embed_text(t) for t in cleaned]


def clear_cache():
    """Clear embedding cache (useful after data changes)."""
    _embedding_cache.clear()
    _work_rhyme_unit_cache.clear()
    _LEXICAL_SCORE_CACHE.clear()
    _SCORE_WINDOW_CACHE.clear()
    _INFLECTION_VARIANT_CACHE.clear()
    _TOKEN_RX_CACHE.clear()
    _HYPHEN_HEAD_RX_CACHE.clear()
    _CLEAN_DISPLAY_CACHE.clear()
    with _sense_cache_lock:
        _sense_table_caches.clear()
    with _lexical_cache_lock:
        _lexical_table_caches.clear()


SENSE_TABLES = (
    ('poem_nodes',            'line', False),
    ('play_nodes',            'line', False),
    ('poem_annotation_nodes', 'text', False),
    ('short_general_nodes',   'text', False),
    ('chapter_prose_nodes',   'text', False),
    ('general_nodes',         'text', True),
)


class _SenseTableCache:
    """Every ``embedding IS NOT NULL`` row of one table, in ``ORDER BY id``.

    ``matrix`` holds the non-empty embeddings as float32, built with the same
    ``torch.tensor(..., dtype=float32)`` cast the SQL scan used, so cosines
    match it bit for bit. ``similar_info`` memoises the query-independent
    text filters per row. Re-embeds or text edits to existing ids are not
    detected — call ``clear_cache()`` after them.
    """

    __slots__ = (
        "ids", "pos", "source", "category", "txt", "syllables",
        "emb_row", "matrix", "similar_info",
    )


_sense_table_caches: Dict[str, _SenseTableCache] = {}
_sense_cache_lock = threading.Lock()
_MOTIF_COSINE_CHUNK = 8192


def _load_sense_table_cache(db: Session, table: str, text_col: str) -> Optional[_SenseTableCache]:
    import torch

    has_syllables = table in TABLES_WITH_SYLLABLES
    syllable_select = ", syllable_count" if has_syllables else ""
    cache = _SenseTableCache()
    cache.ids, cache.source, cache.category, cache.txt = [], [], [], []
    cache.syllables, cache.emb_row = [], []
    blocks = []
    n_vecs = 0
    last_id = None
    while True:
        after = "" if last_id is None else "AND id > :after"
        rows = db.execute(
            text(
                f"""
                SELECT id, source, category, {text_col} AS txt, embedding{syllable_select}
                FROM {table}
                WHERE embedding IS NOT NULL {after}
                ORDER BY id
                LIMIT :lim
                """
            ),
            {"lim": _VECTOR_BATCH, "after": last_id},
        ).fetchall()
        if not rows:
            break
        vecs = []
        for row in rows:
            row_map = row._mapping
            cache.ids.append(row_map["id"])
            cache.source.append(row_map["source"])
            cache.category.append(row_map["category"] or "")
            cache.txt.append(row_map["txt"])
            cache.syllables.append(row_map["syllable_count"] if has_syllables else None)
            emb = row_map["embedding"]
            if emb:
                cache.emb_row.append(n_vecs + len(vecs))
                vecs.append(emb)
            else:
                cache.emb_row.append(-1)
        if vecs:
            blocks.append(torch.tensor(vecs, dtype=torch.float32))
            n_vecs += len(vecs)
        last_id = rows[-1]._mapping["id"]
        if len(rows) < _VECTOR_BATCH:
            break
    try:
        cache.matrix = torch.cat(blocks) if blocks else None
        if cache.matrix is not None and cache.matrix.numel():
            # Unit rows once at load. cosine_similarity normalizes again, so
            # scores stay the same and the request path does not rebuild them.
            cache.matrix = torch.nn.functional.normalize(cache.matrix, dim=1)
    except RuntimeError:
        return None
    cache.pos = {row_id: i for i, row_id in enumerate(cache.ids)}
    cache.similar_info = [None] * len(cache.ids)
    return cache


def _sense_table_cache(
    db: Session, table: str, text_col: str, *, reload: bool = False
) -> Optional[_SenseTableCache]:
    with _sense_cache_lock:
        cache = None if reload else _sense_table_caches.get(table)
        if cache is None:
            cache = _load_sense_table_cache(db, table, text_col)
            if cache is None:
                _sense_table_caches.pop(table, None)
            else:
                _sense_table_caches[table] = cache
        return cache


def warm_sense_cache(db: Session) -> None:
    started = time.perf_counter()
    for table, text_col, is_jsonb in SENSE_TABLES:
        cache = _sense_table_cache(db, table, text_col)
        if cache is None:
            continue
        # Text filters do not depend on the Ask. Pay them once at startup.
        for i in range(len(cache.ids)):
            _sense_similar_info(cache, i, table, is_jsonb)
    warm_lexical_cache(db)
    # Verse expand asks each work's rhyme cell once. Pay that at startup.
    warm_rhyme_unit_cache(db)
    # First dense scan pays matmul setup and long-note overlap compares.
    # Do that here so a cold Contrary Ask reuses the warmed path.
    try:
        search_literature(
            db,
            query="sense warmup",
            limit=8,
            retain=32,
            candidate_cap=32,
            enrich_results=False,
            relation="similar",
            min_similarity=0.12,
            name_lock=False,
            inject_lexical=False,
            lexical_strict=False,
        )
    except Exception:
        try:
            db.rollback()
        except Exception:
            pass
    print(
        f"[timing] warm_sense_cache ms={int((time.perf_counter() - started) * 1000)}",
        flush=True,
    )


class _LexicalTableCache:
    """Every non-null text row of one SOUND table, in ``ORDER BY id``.

    ``cast_txt`` is ``CAST(col AS TEXT)`` so ILIKE / word-boundary checks match
    Postgres, including JSONB quotes on ``general_nodes``. ``txt`` is the
    selected column fetch_lexical_hits returns.
    """

    __slots__ = (
        "ids",
        "pos",
        "source",
        "category",
        "txt",
        "cast_txt",
        "cast_lower",
        "tokens",
        "trigrams",
        "by_work",
        "meter",
        "syllables",
        "stress",
        "book",
        "line_no",
        "speaker",
        "act",
        "scene",
    )


_lexical_table_caches: Dict[str, _LexicalTableCache] = {}
_lexical_cache_lock = threading.Lock()
_LEXICAL_BOUND_RX: dict[str, re.Pattern[str]] = {}
_LEXICAL_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_LEXICAL_ASCII_WORD = re.compile(r"^[A-Za-z0-9]+$")


def _load_lexical_table_cache(
    db: Session, table: str, text_col: str
) -> Optional[_LexicalTableCache]:
    cache = _LexicalTableCache()
    cache.ids, cache.source, cache.category = [], [], []
    cache.txt, cache.cast_txt, cache.cast_lower = [], [], []
    cache.tokens, cache.trigrams, cache.by_work, cache.pos = {}, {}, {}, {}
    cache.meter, cache.syllables, cache.stress = [], [], []
    cache.book, cache.line_no = [], []
    cache.speaker, cache.act, cache.scene = [], [], []
    has_syllables = table in TABLES_WITH_SYLLABLES
    syllable_select = (
        ", meter, syllable_count, stress_notation" if has_syllables else ""
    )
    extra_select = ""
    if table == "poem_nodes":
        extra_select = ", book_number, line_number"
    elif table == "play_nodes":
        extra_select = ", speaker, act_number, scene_number"
    last_id = None
    while True:
        after = "" if last_id is None else "AND id > :after"
        rows = db.execute(
            text(
                f"""
                SELECT id, source, category, {text_col} AS txt,
                       CAST({text_col} AS TEXT) AS cast_txt{syllable_select}{extra_select}
                FROM {table}
                WHERE {text_col} IS NOT NULL {after}
                ORDER BY id
                LIMIT :lim
                """
            ),
            {"lim": _VECTOR_BATCH, "after": last_id},
        ).fetchall()
        if not rows:
            break
        for row in rows:
            row_map = row._mapping
            raw_txt = row_map["txt"]
            cast_txt = str(row_map["cast_txt"] or "")
            low = cast_txt.lower()
            idx = len(cache.ids)
            row_id = row_map["id"]
            source = row_map["source"]
            category = row_map["category"]
            cache.ids.append(row_id)
            cache.pos[int(row_id)] = idx
            cache.source.append(source)
            cache.category.append(category)
            cache.txt.append(raw_txt)
            cache.cast_txt.append(cast_txt)
            cache.cast_lower.append(low)
            cache.meter.append(row_map["meter"] if has_syllables else None)
            cache.syllables.append(
                row_map["syllable_count"] if has_syllables else None
            )
            cache.stress.append(
                row_map["stress_notation"] if has_syllables else None
            )
            cache.book.append(row_map["book_number"] if table == "poem_nodes" else None)
            cache.line_no.append(
                row_map["line_number"] if table == "poem_nodes" else None
            )
            cache.speaker.append(row_map["speaker"] if table == "play_nodes" else None)
            cache.act.append(row_map["act_number"] if table == "play_nodes" else None)
            cache.scene.append(
                row_map["scene_number"] if table == "play_nodes" else None
            )
            cache.by_work.setdefault((source, category), []).append(idx)
            seen_tok: set[str] = set()
            for tok in _LEXICAL_TOKEN_RE.findall(cast_txt):
                key = tok.lower()
                if key in seen_tok:
                    continue
                seen_tok.add(key)
                cache.tokens.setdefault(key, []).append(idx)
            if len(low) >= 3:
                seen_tri: set[str] = set()
                for j in range(len(low) - 2):
                    gram = low[j : j + 3]
                    if gram in seen_tri:
                        continue
                    seen_tri.add(gram)
                    cache.trigrams.setdefault(gram, []).append(idx)
        last_id = rows[-1]._mapping["id"]
        if len(rows) < _VECTOR_BATCH:
            break
    return cache


def _lexical_table_cache(
    db: Session, table: str, text_col: str, *, reload: bool = False
) -> Optional[_LexicalTableCache]:
    with _lexical_cache_lock:
        cache = None if reload else _lexical_table_caches.get(table)
        if cache is None:
            try:
                cache = _load_lexical_table_cache(db, table, text_col)
            except Exception:
                try:
                    db.rollback()
                except Exception:
                    pass
                _lexical_table_caches.pop(table, None)
                return None
            _lexical_table_caches[table] = cache
        return cache


def warm_lexical_cache(db: Session) -> None:
    started = time.perf_counter()
    n_rows = 0
    for table, text_col in SOUND_TEXT_TABLES:
        cache = _lexical_table_cache(db, table, text_col)
        if cache is not None:
            n_rows += len(cache.ids)
    print(
        f"[timing] warm_lexical_cache rows={n_rows} "
        f"ms={int((time.perf_counter() - started) * 1000)}",
        flush=True,
    )


def _lexical_caches_ready() -> bool:
    return all(table in _lexical_table_caches for table, _col in SOUND_TEXT_TABLES)


def _ensure_lexical_caches(db: Session) -> bool:
    if _lexical_caches_ready():
        return True
    if db is None:
        return False
    for table, text_col in SOUND_TEXT_TABLES:
        if _lexical_table_cache(db, table, text_col) is None:
            return False
    return _lexical_caches_ready()


def _lexical_bound_rx(pat: str) -> re.Pattern[str]:
    cached = _LEXICAL_BOUND_RX.get(pat)
    if cached is not None:
        return cached
    # Postgres [[:<:]] / [[:>:]] — alnum word edges, case-insensitive.
    rx = re.compile(
        rf"(?<![A-Za-z0-9]){re.escape(pat)}(?![A-Za-z0-9])",
        re.I,
    )
    _LEXICAL_BOUND_RX[pat] = rx
    return rx


def _lexical_ilike_contains(cast_lower: str, needle: str) -> bool:
    n = (needle or "").lower()
    return bool(n) and n in (cast_lower or "")


def _intersect_sorted_idx(left: List[int], right: List[int]) -> List[int]:
    i = j = 0
    out: List[int] = []
    while i < len(left) and j < len(right):
        a, b = left[i], right[j]
        if a == b:
            out.append(a)
            i += 1
            j += 1
        elif a < b:
            i += 1
        else:
            j += 1
    return out


def _lexical_substring_indices(
    cache: _LexicalTableCache, needle: str
) -> List[int]:
    """Rows whose CAST text contains ``needle`` (ILIKE %needle%)."""
    n = (needle or "").lower()
    if not n:
        return []
    trigrams = getattr(cache, "trigrams", None) or {}
    if len(n) < 3 or not trigrams:
        return [i for i, low in enumerate(cache.cast_lower) if n in low]
    grams: List[str] = []
    seen: set[str] = set()
    for j in range(len(n) - 2):
        gram = n[j : j + 3]
        if gram in seen:
            continue
        seen.add(gram)
        grams.append(gram)
    postings: List[List[int]] = []
    for gram in grams:
        posting = trigrams.get(gram)
        if not posting:
            return []
        postings.append(posting)
    postings.sort(key=len)
    cand = postings[0]
    for other in postings[1:]:
        cand = _intersect_sorted_idx(cand, other)
        if not cand:
            return []
    return [i for i in cand if n in cache.cast_lower[i]]


def _lexical_sql_row_matches(
    query: str,
    cast_txt: str,
    cast_lower: str,
    patterns: List[str],
    spans: List[str],
) -> bool:
    """Python equivalent of fetch_lexical_hits SQL WHERE for one row."""
    if len(spans) >= 2:
        phrase = " ".join(spans)
        joined = "-".join(spans)
        if _lexical_ilike_contains(cast_lower, phrase) or _lexical_ilike_contains(
            cast_lower, joined
        ):
            return True
        head = spans[0]
        if "-" not in head and len(head) >= 4 and _lexical_ilike_contains(
            cast_lower, f"{head}-"
        ):
            return True
        for span in spans:
            forms = (
                _english_inflection_variants(span) if "-" not in span else [span]
            )
            if not any(_lexical_ilike_contains(cast_lower, form) for form in forms):
                return False
        return True
    for pat in patterns:
        raw_pat = (pat or "").strip()
        if not raw_pat:
            continue
        if raw_pat.endswith("-") and " " not in raw_pat:
            if _lexical_ilike_contains(cast_lower, raw_pat):
                return True
        elif _lexical_bound_rx(raw_pat).search(cast_txt or ""):
            return True
    return False


def _lexical_sql_order_key(
    query: str,
    cast_lower: str,
    row_id: Any,
    patterns: List[str],
    spans: List[str],
) -> tuple:
    if len(spans) >= 2:
        phrase = " ".join(spans)
        joined = "-".join(spans)
        head = spans[0]
        has_head = "-" not in head and len(head) >= 4
        if _lexical_ilike_contains(cast_lower, phrase) or _lexical_ilike_contains(
            cast_lower, joined
        ):
            rank = 0
        elif has_head and _lexical_ilike_contains(cast_lower, f"{head}-"):
            rank = 1
        else:
            rank = 2 if has_head else 1
        return (rank, row_id)
    hyphen_pats = [p for p in patterns if p.endswith("-") and " " not in p]
    if hyphen_pats:
        hit = any(_lexical_ilike_contains(cast_lower, pat) for pat in hyphen_pats)
        return (0 if hit else 1, row_id)
    return (row_id,)


def _lexical_candidate_indices(
    cache: _LexicalTableCache,
    query: str,
    patterns: List[str],
    spans: List[str],
) -> List[int]:
    """Cheap posting-list / substring candidates; exact SQL filter follows."""
    if len(spans) >= 2:
        # Multiword SQL is ILIKE substring. Trigram postings are a cheap
        # superset; the exact row filter still runs after this.
        idx: set[int] = set()
        phrase = " ".join(spans)
        joined = "-".join(spans)
        idx.update(_lexical_substring_indices(cache, phrase))
        idx.update(_lexical_substring_indices(cache, joined))
        head = spans[0]
        if "-" not in head and len(head) >= 4:
            idx.update(_lexical_substring_indices(cache, f"{head}-"))
        span_hits: Optional[set[int]] = None
        for span in spans:
            forms = (
                _english_inflection_variants(span) if "-" not in span else [span]
            )
            form_idx: set[int] = set()
            for form in forms:
                form_idx.update(_lexical_substring_indices(cache, form))
            span_hits = form_idx if span_hits is None else (span_hits & form_idx)
            if not span_hits:
                break
        if span_hits:
            idx.update(span_hits)
        return sorted(idx)
    idx: set[int] = set()
    for pat in patterns:
        raw_pat = (pat or "").strip()
        if not raw_pat:
            continue
        if raw_pat.endswith("-") and " " not in raw_pat:
            idx.update(_lexical_substring_indices(cache, raw_pat))
            continue
        if _LEXICAL_ASCII_WORD.fullmatch(raw_pat):
            idx.update(cache.tokens.get(raw_pat.lower(), ()))
            continue
        # Spaced / hyphen compounds are not ASCII tokens. Trigram candidates
        # plus the same word-boundary regex avoid a 41k-row scan.
        for i in _lexical_substring_indices(cache, raw_pat):
            if i in idx:
                continue
            if _lexical_bound_rx(raw_pat).search(cache.cast_txt[i] or ""):
                idx.add(i)
    return sorted(idx) if idx else []


def _lexical_cached_table_rows(
    db: Session,
    table: str,
    text_col: str,
    query: str,
    patterns: List[str],
    spans: List[str],
    lim: int,
) -> Optional[List[Dict[str, Any]]]:
    if not _ensure_lexical_caches(db):
        return None
    cache = _lexical_table_caches.get(table)
    if cache is None:
        return None
    candidate_idx = _lexical_candidate_indices(cache, query, patterns, spans)
    matched: List[tuple[tuple, int]] = []
    for i in candidate_idx:
        cast_txt = cache.cast_txt[i]
        if not _lexical_sql_row_matches(
            query, cast_txt, cache.cast_lower[i], patterns, spans
        ):
            continue
        matched.append(
            (
                _lexical_sql_order_key(
                    query, cache.cast_lower[i], cache.ids[i], patterns, spans
                ),
                i,
            )
        )
    matched.sort(key=lambda item: item[0])
    out: List[Dict[str, Any]] = []
    for _key, i in matched[: max(0, int(lim))]:
        out.append(
            {
                "id": cache.ids[i],
                "source": cache.source[i],
                "category": cache.category[i],
                "text": cache.txt[i],
                "meter": cache.meter[i],
                "syllable_count": cache.syllables[i],
                "stress_notation": cache.stress[i],
            }
        )
    return out


def lexical_archive_maybe_present(
    pole: str, db: Optional[Session] = None
) -> Optional[bool]:
    """In-memory stand-in for ``_archive_sql_maybe_present``. None → use SQL."""
    key = " ".join((pole or "").lower().split())
    if not key:
        return False
    if db is not None and not _ensure_lexical_caches(db):
        return None
    if not _lexical_caches_ready():
        return None
    spans = content_keyword_spans(key)
    multi = len(spans) >= 2
    patterns = [
        (pat or "").strip()
        for pat in (lexical_fetch_patterns(key) or [key])
        if (pat or "").strip()
    ]
    if not multi and not patterns:
        return True
    for table, _col in SOUND_TEXT_TABLES:
        cache = _lexical_table_caches.get(table)
        if cache is None:
            return None
        if multi:
            for i in _lexical_candidate_indices(cache, key, patterns, spans):
                if _lexical_sql_row_matches(
                    key, cache.cast_txt[i], cache.cast_lower[i], patterns, spans
                ):
                    return True
            continue
        for pat in patterns:
            raw_pat = (pat or "").strip()
            if not raw_pat:
                continue
            if raw_pat.endswith("-") and " " not in raw_pat:
                if _lexical_substring_indices(cache, raw_pat):
                    return True
                continue
            if _LEXICAL_ASCII_WORD.fullmatch(raw_pat):
                if cache.tokens.get(raw_pat.lower()):
                    return True
                continue
            rx = _lexical_bound_rx(raw_pat)
            if any(
                rx.search(cache.cast_txt[i] or "")
                for i in _lexical_substring_indices(cache, raw_pat)
            ):
                return True
    return False


def _sense_similar_info(
    cache: _SenseTableCache, i: int, table: str, is_jsonb: bool
):
    """``(text_content, syllable_count)`` if the row passes Sense text filters, else False."""
    info = cache.similar_info[i]
    if info is None:
        raw_text = cache.txt[i]
        extracted = extract_text_from_row(
            {'text': raw_text} if is_jsonb else {'line': raw_text}
        )
        text_content = clean_display_text(extracted)
        if not is_searchable_sense_text(
            text_content, table=table, category=cache.category[i]
        ) or is_prose_fragment_or_heading(extracted, table):
            info = False
        else:
            syllable_count = (
                cache.syllables[i]
                if table in TABLES_WITH_SYLLABLES
                else cheap_syllable_count(text_content)
            )
            info = (text_content, syllable_count)
        cache.similar_info[i] = info
    return info


# Overlap checks re-normalize the same archive line thousands of times.
# The 0.12 collect floor admits ~27k rows; cleaning each pair was the
# multi-minute Similar stall. Cache the query-independent key.
_NORMALIZE_CACHE: dict[str, str] = {}
_NORMALIZE_CACHE_MAX = 60000


def normalize_for_dedupe(text: str) -> str:
    raw = text or ""
    cached = _NORMALIZE_CACHE.get(raw)
    if cached is not None:
        return cached
    cleaned = clean_display_text(raw).lower()
    # Elision variants across editions: ador'd ≈ adored (Universal Prayer).
    cleaned = re.sub(r"(\w)'d\b", r"\1ed", cleaned)
    cleaned = re.sub(r"[^a-z0-9\s]", "", cleaned)
    out = re.sub(r"\s+", " ", cleaned).strip()
    if len(_NORMALIZE_CACHE) >= _NORMALIZE_CACHE_MAX:
        _NORMALIZE_CACHE.clear()
    _NORMALIZE_CACHE[raw] = out
    return out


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


_VERSE_LINE_CACHE: dict[str, List[str]] = {}
_VERSE_LINE_CACHE_MAX = 60000


def _significant_verse_lines(text: str, *, min_chars: int = 24) -> List[str]:
    """Normalized verse/prose lines long enough to mark nested-span kinship."""
    raw = text or ""
    if min_chars == 24:
        cached = _VERSE_LINE_CACHE.get(raw)
        if cached is not None:
            return cached
    out: List[str] = []
    seen: set[str] = set()
    for part in re.split(r"[\n/;]+", raw):
        n = normalize_for_dedupe(part)
        if len(n) < min_chars or n in seen:
            continue
        seen.add(n)
        out.append(n)
    if min_chars == 24:
        if len(_VERSE_LINE_CACHE) >= _VERSE_LINE_CACHE_MAX:
            _VERSE_LINE_CACHE.clear()
        _VERSE_LINE_CACHE[raw] = out
    return out


_OVERLAP_RATIO_CACHE: dict[tuple[str, str, bool], float] = {}
_OVERLAP_RATIO_CACHE_MAX = 20000


def text_overlap_ratio(a: str, b: str, *, exact: bool = True) -> float:
    na = normalize_for_dedupe(a)
    nb = normalize_for_dedupe(b)
    cache_key = (na, nb, bool(exact))
    cached = _OVERLAP_RATIO_CACHE.get(cache_key)
    if cached is not None:
        return cached
    ratio = _text_overlap_ratio_uncached(na, nb, a, b, exact=exact)
    if len(_OVERLAP_RATIO_CACHE) >= _OVERLAP_RATIO_CACHE_MAX:
        _OVERLAP_RATIO_CACHE.clear()
    _OVERLAP_RATIO_CACHE[cache_key] = ratio
    return ratio


def _text_overlap_ratio_uncached(
    na: str, nb: str, a: str, b: str, *, exact: bool
) -> float:
    if not na or not nb:
        return 0.0
    shorter, longer = (na, nb) if len(na) <= len(nb) else (nb, na)
    # Contained span (short couplet inside a longer EoM extract) must nest —
    # raw len(short)/len(long) often sits ~0.25 and would miss the cluster bar.
    if shorter in longer and len(shorter) >= 20:
        return max(len(shorter) / max(len(longer), 1), TEXT_OVERLAP_THRESHOLD)
    # Shared full verse line (EoM couplet vs continuation) — nest under one card.
    lines_a = _significant_verse_lines(a)
    lines_b = _significant_verse_lines(b)
    if lines_a or lines_b:
        for line in lines_a:
            if line in nb:
                return max(len(shorter) / max(len(longer), 1), TEXT_OVERLAP_THRESHOLD)
        for line in lines_b:
            if line in na:
                return max(len(shorter) / max(len(longer), 1), TEXT_OVERLAP_THRESHOLD)
    # Cap fuzzy compare — enrich can leave multi-KB prose; SequenceMatcher
    # on that in O(n²) clustering made Similar searches hang.
    if len(na) > 800 or len(nb) > 800:
        na, nb = na[:800], nb[:800]
        shorter, longer = (na, nb) if len(na) <= len(nb) else (nb, na)
        if shorter in longer and len(shorter) >= 20:
            return max(len(shorter) / max(len(longer), 1), TEXT_OVERLAP_THRESHOLD)
    span = len(na) + len(nb)
    # Length alone is an upper bound on SequenceMatcher.ratio().
    if (
        not exact
        and span
        and (2.0 * min(len(na), len(nb)) / span) < TEXT_OVERLAP_THRESHOLD
    ):
        return 0.0
    matcher = _overlap_matcher(nb) if not exact else SequenceMatcher(None, na, nb)
    if not exact:
        matcher.set_seq1(na)
    # quick_ratio is an upper bound. Below the cluster bar, the pair cannot
    # overlap, and the expensive ratio is unnecessary for a yes/no check.
    if not exact and matcher.quick_ratio() < TEXT_OVERLAP_THRESHOLD:
        return 0.0
    return matcher.ratio()


_OVERLAP_MATCHERS: dict[str, SequenceMatcher] = {}
_OVERLAP_MATCHER_MAX = 4096


def _overlap_matcher(nb: str) -> SequenceMatcher:
    """Reuse the indexed right-hand line across overlap checks."""
    matcher = _OVERLAP_MATCHERS.get(nb)
    if matcher is None:
        if len(_OVERLAP_MATCHERS) >= _OVERLAP_MATCHER_MAX:
            _OVERLAP_MATCHERS.clear()
        matcher = SequenceMatcher(None, "", nb)
        _OVERLAP_MATCHERS[nb] = matcher
    return matcher


def results_overlap(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    """One text each — never 3×3 SequenceMatcher (that made Similar crawl)."""
    ta = str(a.get("match_text") or a.get("text") or a.get("full_text") or "")
    tb = str(b.get("match_text") or b.get("text") or b.get("full_text") or "")
    return text_overlap_ratio(ta, tb, exact=False) >= TEXT_OVERLAP_THRESHOLD


def clip_to_sentence_end(text: str, soft_max: int = 480, hard_max: int = 900) -> str:
    """
    Truncate long prose so the snippet ends on sentence punctuation.
    Stretches past soft_max to the next . ! ? … ; rather than cutting mid-clause.
    Does not treat .!? inside an open quotation as a sentence end (Tub &c.).
    """
    t = (text or "").strip()
    if not t or len(t) <= soft_max:
        return t

    # Allow a second stretch so long quoted clauses can finish (Miscellanies).
    stretch_max = max(hard_max * 2, hard_max + 600, 1600)
    window = t[: min(len(t), stretch_max)]
    # Paired quotation marks only — ASCII/curly apostrophe in contractions
    # (he'd, it's) must not toggle quote state or Tub prose cuts mid-clause.
    openers = "\"\u201c\u2018"
    closers = "\"\u201d\u2019"
    def _quote_delta(ch: str, in_quote: bool) -> bool:
        """Toggle in-quote on paired quotes; never on apostrophe alone."""
        if ch == '"':
            return not in_quote
        if not in_quote and ch == "\u201c":
            return True
        if in_quote and ch == "\u201d":
            return False
        if not in_quote and ch == "\u2018":
            return True
        if in_quote and ch == "\u2019":
            return False
        return in_quote

    def _scan_state_until(end: int) -> bool:
        in_quote = False
        for i in range(min(end, len(window))):
            in_quote = _quote_delta(window[i], in_quote)
        return in_quote

    def _is_abbrev_stop(end: int) -> bool:
        return ends_with_abbrev_period(window[max(0, end - 16) : end])

    def _next_terminator(start: int) -> int | None:
        in_quote = _scan_state_until(start)
        i = start
        while i < len(window):
            ch = window[i]
            if ch in openers + closers:
                in_quote = _quote_delta(ch, in_quote)
                i += 1
                continue
            if not in_quote and ch in ".!?…;":
                end = i + 1
                while end < len(window) and window[end] in "\"\u201c\u201d')\u2019]":
                    end += 1
                if ch == "." and _is_abbrev_stop(end):
                    i += 1
                    continue
                return end
            i += 1
        return None

    # Prefer first terminator at/after the soft limit (stretch forward).
    forward = _next_terminator(soft_max)
    if forward is not None:
        return window[:forward].rstrip()

    # Else last terminator before soft_max (still a complete sentence if possible).
    floor = max(soft_max // 2, 0)
    in_quote = False
    last_end = None
    i = 0
    while i < soft_max and i < len(window):
        ch = window[i]
        if ch in openers + closers:
            in_quote = _quote_delta(ch, in_quote)
            i += 1
            continue
        if not in_quote and ch in ".!?…;" and i >= floor:
            end = i + 1
            while end < len(window) and window[end] in "\"\u201c\u201d')\u2019]":
                end += 1
            if not (ch == "." and _is_abbrev_stop(end)):
                last_end = end
        i += 1
    if last_end is not None:
        return window[:last_end].rstrip()

    # No safe stop — a complete result matters more than the display target.
    return t


# Colon counts: Pope verse often ends a complete line with :
# Curly quotes after .!? (perish all!”) count as sentence end.
_SENTENCE_END_RE = re.compile(r'[.!?…;:]["\u201c\u201d\'\u2018\u2019)\]]*\s*$')


def _verse_period_stop(line: str) -> bool:
    """A real sentence end (.!?), not a couplet pause (;:)."""
    L = (line or "").strip()
    if not L or ends_with_abbrev_period(L):
        return False
    return bool(re.search(r'[.!?…]["\'\u201c\u201d\u2018\u2019)\]]*\s*$', L))


def _verse_couplet_pause(line: str) -> bool:
    L = (line or "").strip()
    if not L or _verse_period_stop(L):
        return False
    return bool(re.search(r'[;:]["\'\u201c\u201d\u2018\u2019)\]]*\s*$', L))


def _verse_image_span(lines: list[str], seed_i: int) -> tuple[int, int] | None:
    """The picture a semicolon line belongs to, as [start, end).

    A couplet pause is not the end of the description. Include the sentence
    that names it, the paused line, and the following pauses through the
    next sentence end.
    """
    if seed_i < 0 or seed_i >= len(lines):
        return None
    if not _verse_couplet_pause(lines[seed_i]):
        return None
    lo = seed_i
    j = seed_i - 1
    while j >= 0 and seed_i - j <= 6:
        if _verse_period_stop(lines[j]):
            lo = j
            break
        if _verse_couplet_pause(lines[j]):
            lo = j
            j -= 1
            continue
        break
    hi = seed_i
    j = seed_i + 1
    while j < len(lines) and j - seed_i <= 6:
        if _verse_period_stop(lines[j]):
            hi = j
            break
        if not _verse_couplet_pause(lines[j]):
            break
        hi = j
        j += 1
    return lo, hi + 1


def _strong_verse_stop(line: str) -> bool:
    """Sentence end (.!?) or closed-couplet stop (;:) — Sense display may cut here.

    Abbreviation periods (``cent.``, ``Mr.``, ``&c.``) are not stops — otherwise
    Echo amputates ``shower of cent. per cent.,`` at the first dot.
    """
    L = (line or "").strip()
    if not L:
        return False
    if ends_with_abbrev_period(L):
        return False
    return bool(
        re.search(r"[.!?…]\s*$", L)
        or re.search(r"[;:]\s*$", L)
        or ends_with_sentence_punct(L)
    )


TABLE_TEXT_FIELDS = {
    "poem_nodes": "line",
    "play_nodes": "line",
    "poem_annotation_nodes": "text",
    "short_general_nodes": "text",
    "chapter_prose_nodes": "text",
    "general_nodes": "text",
}


def ends_with_sentence_punct(text: str) -> bool:
    return bool(_SENTENCE_END_RE.search((text or "").strip()))


def _looks_like_display_line(text: str, *, prose_crumb: bool = False) -> bool:
    """Skip mid-word / note crumbs so expansion does not become Break / Priscian.

    ``prose_crumb``: line-broken dedicatory / chapter prose often opens a
    sentence with two words (``For they``) — keep those when healing.
    """
    words = re.findall(r"[A-Za-z']+", text or "")
    if len(words) >= 4 or len((text or "").strip()) >= 28:
        return True
    if (
        prose_crumb
        and 2 <= len(words) <= 3
        and (text or "")[:1].isupper()
        and not ends_with_sentence_punct(text or "")
    ):
        return True
    return False


def _prose_closing_title_crumb(prev: str, nxt: str) -> bool:
    """True when ``nxt`` finishes a dangling prose seed (``…than`` + ``The DUNCIAD.``).

    Ingest often parked the announced title on its own row. The crumb guard
    rejects short stopped titles, so ``expand_to_period`` must allow this
    join explicitly — not absorb the next full paragraph.
    """
    left = (prev or "").strip()
    right = (nxt or "").strip()
    if not left or not right:
        return False
    if ends_with_sentence_punct(left) or not line_ends_dangling(left):
        return False
    if not ends_with_sentence_punct(right) or not right[:1].isupper():
        return False
    words = re.findall(r"[A-Za-z']+", right)
    return 1 <= len(words) <= 4 and len(right) <= 48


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
    until the snippet ends on . ! ? … (or ; : for verse-like stops). For a
    lowercase continuation, include preceding rows back to the sentence start.
    Do not swallow one-word enjambment crumbs as fake context.
    """
    seed = clean_display_text(seed_text)
    if not seed:
        return seed

    text_field = TABLE_TEXT_FIELDS.get(table)
    if not text_field:
        return seed

    prose_join = table in {
        "chapter_prose_nodes",
        "short_general_nodes",
        "general_nodes",
        "misc_rows",
    } or (source or "").lower() in {
        "gulliver",
        "miscellanies",
        "tale_of_a_tub",
        "mechanical_operation",
        "memoirs_scriblerus",
    }

    parts = [seed]
    # Empty string from Sense items must not filter as category='' — that
    # misses peri_bathous rows (category=source) and leaves mid-clause scrapes.
    cat = str(category or "").strip() or None
    cache = _lexical_cache_for_table(db, table)
    if cat is None and prose_join:
        looked_cat = None
        if cache is not None and cache.pos.get(int(row_id)) is not None:
            looked_cat = cache.category[cache.pos[int(row_id)]]
        else:
            try:
                looked = db.execute(
                    text(
                        f"SELECT category FROM {table} "
                        "WHERE id = :id AND source = :source LIMIT 1"
                    ),
                    {"id": row_id, "source": source},
                ).fetchone()
                if looked is not None:
                    looked_cat = looked[0]
            except Exception:
                looked_cat = None
        if looked_cat is not None:
            cat = str(looked_cat).strip() or None

    def _neighbor_filters(direction: str) -> tuple[list[str], Dict[str, Any]]:
        params: Dict[str, Any] = {
            "source": source,
            "id": row_id,
            "lim": max(1, max_extra_lines) if direction == "before" else max_extra_lines,
        }
        filters = [
            "source = :source",
            "id < :id" if direction == "before" else "id > :id",
            f"{text_field} IS NOT NULL",
        ]
        if cat is not None:
            filters.append("category IS NOT DISTINCT FROM :category")
            params["category"] = cat
        return filters, params

    def _cached_period_rows(direction: str, lim: int):
        if cache is None or cache.pos.get(int(row_id)) is None:
            return None
        idxs = _lexical_work_indices(
            cache, source, cat, filter_category=False
        )
        ordered = list(reversed(idxs)) if direction == "before" else idxs
        rows_out = []
        for j in ordered:
            rid = int(cache.ids[j])
            if direction == "before" and rid >= int(row_id):
                continue
            if direction == "after" and rid <= int(row_id):
                continue
            if cat is not None and cache.category[j] != cat:
                continue
            rows_out.append(_lexical_cache_row_map(cache, j))
            if len(rows_out) >= max(0, int(lim)):
                break
        return rows_out

    if prose_join and seed[:1].islower():
        before_filters, before_params = _neighbor_filters("before")
        previous_rows = _cached_period_rows(
            "before", max(1, max_extra_lines)
        )
        if previous_rows is None:
            try:
                previous_rows = db.execute(
                    text(
                        f"SELECT id, {text_field} AS text FROM {table} "
                        f"WHERE {' AND '.join(before_filters)} "
                        "ORDER BY id DESC LIMIT :lim"
                    ),
                    before_params,
                ).fetchall()
            except Exception:
                previous_rows = []

        for row in previous_rows:
            raw_prev = row.get("text") if isinstance(row, dict) else row._mapping["text"]
            prev = clean_display_text(raw_prev or "")
            if not prev or not _looks_like_display_line(prev, prose_crumb=True):
                break
            # Absorb the prior chunk first. Stopping *before* insert left Pope
            # letters mid-clause on the desk: ``…principle!`` / ``which gives…``
            # — the ``!`` row is the sentence start we need, not a wall.
            parts.insert(0, prev)
            if parts[0][:1].isupper():
                break

    if ends_with_sentence_punct(seed):
        return (" " if prose_join else "\n").join(
            re.sub(r"\s+", " ", part).strip() if prose_join else part for part in parts
        )

    filters, params = _neighbor_filters("after")

    rows = _cached_period_rows("after", max_extra_lines)
    if rows is None:
        sql = f"""
            SELECT id, {text_field} AS text
            FROM {table}
            WHERE {' AND '.join(filters)}
            ORDER BY id ASC
            LIMIT :lim
        """
        try:
            rows = db.execute(text(sql), params).fetchall()
        except Exception:
            if prose_join:
                return " ".join(re.sub(r"\s+", " ", part).strip() for part in parts)
            return "\n".join(parts)

    for row in rows:
        raw_nxt = row.get("text") if isinstance(row, dict) else row._mapping["text"]
        nxt = clean_display_text(raw_nxt or "")
        if not nxt:
            continue
        prev = parts[-1]
        if not _looks_like_display_line(nxt, prose_crumb=prose_join):
            # ``…no other than`` / ``The DUNCIAD.`` — title crumb finishes the
            # cut sentence; crumb guard alone would leave the desk amputated.
            if not (prose_join and _prose_closing_title_crumb(prev, nxt)):
                break
        if prose_join and should_join_split_word(prev, nxt):
            parts[-1] = prev.rstrip("-\u00ad") + nxt.lstrip()
        else:
            parts.append(nxt)
        join_parts = (
            [re.sub(r"\s+", " ", part).strip() for part in parts]
            if prose_join
            else parts
        )
        joined = (" " if prose_join else "\n").join(join_parts)
        # Prefer strong stops for prose page healing; ;/: alone often mid-clause.
        if prose_join:
            done = bool(re.search(r"[.!?…][\"'”’)\]]*\s*$", nxt))
        else:
            done = ends_with_sentence_punct(nxt) or len(joined) >= max_chars
        if done:
            break

    if prose_join:
        parts = [re.sub(r"\s+", " ", part).strip() for part in parts]
    return (" " if prose_join else "\n").join(parts)


# ---------------------------------------------------------------------------
# Display units — two chunks when the hit is verse:
#   1. Sense: ≥ one sentence (semantic unit)
#   2. Sound: ≥ one round of the work's dominant rhyme period
#
# Period is ascertained *per work* from that work's line-end rhymes (not a
# fixed form menu). We take the minimal string period of the rhyme-letter
# tape (KMP); if the motif has no internal rhyme (ax / xa), promote to 2p
# so axax → 4, and longer tiles (ottava, …) fall out as period 8 etc.
# ---------------------------------------------------------------------------

_VERSE_TABLES = {"poem_nodes", "play_nodes"}
# Ottava is 8; 14 was swallowing whole verse paragraphs when inference failed.
_MAX_RHYME_PERIOD = 8
# (period, scheme_label) keyed by table|source|category
_work_rhyme_unit_cache: dict[str, tuple[int, str]] = {}


# Prose tables must never take the verse expander — category names like
# "epistle" / "satire" on Miscellanies pieces would otherwise glue paragraphs
# into fake 8-line (abcdefgh) rhyme cells.
_PROSE_TABLES = {
    "chapter_prose_nodes",
    "short_general_nodes",
    "general_nodes",
    "misc_rows",
}


def looks_like_verse_hit(table: str, text: str, category: Optional[str] = None) -> bool:
    if looks_like_footnote_hit(category):
        return False
    if (table or "") in _PROSE_TABLES:
        return False
    if (table or "") in _VERSE_TABLES:
        return True
    cat = (category or "").lower()
    if any(k in cat for k in ("poem", "verse", "ode", "epistle", "satire", "canto")):
        return True
    t = (text or "").strip()
    if not t:
        return False
    if "\n" not in t and len(t) <= 90 and t.count(",") <= 2 and not re.search(r"[.!?]\s+\S", t):
        words = re.findall(r"[A-Za-z']+", t)
        return 4 <= len(words) <= 14
    return False


def looks_like_footnote_hit(category: Optional[str] = None) -> bool:
    """Dunciad notes / index — one stored unit, never a rhyme/neighbor pad."""
    cat = (category or "").lower()
    return any(
        k in cat
        for k in (
            "_ftns",
            "ftns_",
            "footnote",
            "_notes",
            "notes_",
            "ftns_remarks",
            "_index",
            "dunciad_index",
            ".index_",
        )
    )


def _heal_mid_sentence_start(full: str, snippet: str) -> str:
    """If ``snippet`` opens lowercase, back up to the prior sentence in ``full``.

    Safety net when an older split or Motif pick still starts mid-clause.
    """
    s = (snippet or "").strip()
    f = clean_display_text(full or "")
    if not s or not f or not s[:1].islower():
        return s
    idx = f.find(s)
    if idx <= 0:
        # Fuzzy: find by a stable prefix of the snippet.
        key = s[:48]
        idx = f.find(key)
        if idx <= 0:
            return s
        s = f[idx:].strip()
    prefix = f[:idx].rstrip()
    if not prefix:
        return s
    # Walk back to the last strong stop that begins a capitalized sentence.
    parts = split_sentences(prefix + " " + s)
    if not parts:
        return s
    # Prefer the first part that contains the snippet head and does not
    # itself open lowercase.
    head = s[:32]
    for i, part in enumerate(parts):
        p = part.strip()
        if head in p or p.endswith(s) or s.startswith(p[:20]):
            # Include prior part when this one still opens mid-clause.
            if p[:1].islower() and i > 0:
                return " ".join(parts[i - 1 : i + 1]).strip()
            return p if not p[:1].islower() else (parts[i - 1] + " " + p).strip() if i else p
    if parts[0][:1].islower() and len(parts) > 1:
        return " ".join(parts[:2]).strip()
    return parts[0].strip() if not parts[0][:1].islower() else s


def focus_prose_unit(
    text: str,
    *,
    soft_max: int = 280,
    hard_max: int = 480,
    contain_query: Optional[str] = None,
) -> str:
    """
    One defendable Sense span for chapter prose — not a paragraph dump and
    not a chain of neighboring <p> nodes (Gulliver especially).

    When ``contain_query`` is set (e.g. Ask ``cats``), prefer the sentence that
    actually holds the token — not the opening Yahoo debate sentence in a
    paragraph that mentions cats later. Never open mid-sentence on a lowercase
    continuation after ``!`` / ``?``.
    """
    t = clean_display_text(text)
    if not t:
        return t

    if contain_query and lexical_anchor_spans(contain_query):
        picked = _sentence_containing_lexical(t, contain_query)
        if picked:
            picked = _heal_mid_sentence_start(t, picked)
            if len(picked) > soft_max:
                return clip_to_sentence_end(picked, soft_max=soft_max, hard_max=hard_max)
            return picked

    if len(t) > soft_max:
        out = clip_to_sentence_end(t, soft_max=soft_max, hard_max=hard_max)
        return _heal_mid_sentence_start(t, out)
    if ends_with_sentence_punct(t):
        return t
    return ensure_sentence_unit(t)


def focus_footnote_unit(
    text: str,
    *,
    contain_query: Optional[str] = None,
    soft_max: int = 420,
    hard_max: int = 720,
    neighbor_sentences: int = 1,
) -> str:
    """Keep Variorum notes readable: hit sentence ± one neighbor, not a 50k dump.

    ``neighbor_sentences=1`` is “a sentence or two in either direction” from the
    Ask lock. Without an Ask, take the opening sentence window only.
    """
    t = clean_display_text(text)
    if not t:
        return t
    parts = [p.strip() for p in split_sentences(t) if p and p.strip()]
    if not parts:
        return focus_prose_unit(
            t, soft_max=soft_max, hard_max=hard_max, contain_query=contain_query
        )
    hit_idx = 0
    if contain_query and lexical_anchor_spans(contain_query):
        for i, part in enumerate(parts):
            if lexical_match_score(contain_query, part) >= 0.5:
                hit_idx = i
                break
    lo = max(0, hit_idx - max(0, int(neighbor_sentences)))
    hi = min(len(parts), hit_idx + max(0, int(neighbor_sentences)) + 1)
    window = " ".join(parts[lo:hi]).strip()
    window = _heal_mid_sentence_start(t, window)
    if len(window) > soft_max:
        return clip_to_sentence_end(window, soft_max=soft_max, hard_max=hard_max)
    return window


# Long note / chapter blobs dilute Ask cosine. Re-score only when the window
# actually shrinks; take max(blob, focused) so short verse cannot regress.
SWAMP_CHAR_FLOOR = 320
# Common Motifs (Island) ILIKE into dozens of chapter rows. Cap Motif inject
# after score so enrich/display does not expand every hit; diversify keeps
# cross-work seats. Exact Motif claim still admits from the pool.
MOTIF_INJECT_CAP = 32


_SCORE_WINDOW_CACHE: dict[tuple[str, str, str, str], str] = {}
_SCORE_WINDOW_CACHE_MAX = 20000


def score_window_for_ask(
    text: str,
    query: str,
    *,
    table: Optional[str] = None,
    category: Optional[str] = None,
) -> str:
    """Motif-bearing span for Ask cosine — not the whole remarks dump.

    Display may keep ±1 neighbor for readability; scoring uses the Motif
    sentence alone so neighbor filler cannot re-swamp the cosine.

    ABLATION A6_no_window_gen: prose/note Motif-sentence window (pair with
    ``expand_verse_rhyme_unit``). SENSE_IR_ABLATIONS.md.
    """
    cache_key = (text or "", query or "", table or "", category or "")
    cached = _SCORE_WINDOW_CACHE.get(cache_key)
    if cached is not None:
        return cached
    window = _score_window_for_ask_uncached(
        text, query, table=table, category=category
    )
    if len(_SCORE_WINDOW_CACHE) >= _SCORE_WINDOW_CACHE_MAX:
        _SCORE_WINDOW_CACHE.clear()
    _SCORE_WINDOW_CACHE[cache_key] = window
    return window


def _score_window_for_ask_uncached(
    text: str,
    query: str,
    *,
    table: Optional[str] = None,
    category: Optional[str] = None,
) -> str:
    t = clean_display_text(text)
    q = (query or "").strip()
    if not t or not q:
        return t
    footnoteish = table == "poem_annotation_nodes" or looks_like_footnote_hit(category)
    if footnoteish:
        # Score the Motif sentence only (neighbor_sentences=0). Display focus
        # elsewhere may still show ±1 neighbor.
        return focus_footnote_unit(t, contain_query=q, neighbor_sentences=0)
    # Chapter / short prose Motif exact: score the Motif sentence, not the
    # swamp head (Gulliver ``innocence`` lived in a later clause while Ask
    # cosine stayed on ``There are some laws…``). Non-exact neighbors keep
    # the blob so Motif-windowing cannot invent a false peak.
    if lexical_match_score(q, t) >= 0.5 and (
        table in {"chapter_prose_nodes", "short_general_nodes", "general_nodes"}
        or not table
    ):
        picked = _sentence_containing_lexical(t, q)
        if picked and picked.strip():
            return picked.strip()
        return focus_prose_unit(
            t, soft_max=420, hard_max=720, contain_query=q
        )
    return t


def motif_lock_span(
    text: str,
    query: str,
    *,
    table: Optional[str] = None,
    category: Optional[str] = None,
) -> str:
    """Hit span for Motif inject — Motif sentence, never the swamp head.

    Lexical exacts often live in chapter / note blobs. Inject used to embed
    and ship the whole row; Ask cosine and ``match_text`` then stayed on the
    opening clause. Always prefer the Motif-bearing window when the lock
    holds.
    """
    raw = clean_display_text(text)
    q = (query or "").strip()
    if not raw or not q:
        return raw
    if lexical_match_score(q, raw) < 0.5:
        return raw
    window = score_window_for_ask(raw, q, table=table, category=category)
    if window and lexical_match_score(q, window) >= 0.5:
        return window.strip()
    return raw


def collapse_duplicate_row_hits(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One row per (table, id). Motif-sentence hits win over chapter swamp copies.

    Corpus scan re-appends the same id with the full blob after Motif inject
    already shipped the Motif sentence. Text-dedupe keeps both; ranking then
    treats prose as dilute. Prefer the Motif window and its sentence cosine.
    """
    by_key: Dict[tuple[Any, Any], Dict[str, Any]] = {}
    order: List[tuple[Any, Any]] = []
    passthrough: List[Dict[str, Any]] = []
    for result in results:
        table = result.get("table")
        row_id = result.get("id")
        if table is None or row_id is None:
            passthrough.append(result)
            continue
        key = (table, int(row_id))
        prev = by_key.get(key)
        if prev is None:
            by_key[key] = result
            order.append(key)
            continue
        by_key[key] = _prefer_motif_sentence_row(prev, result)
    return [by_key[k] for k in order] + passthrough


def _prefer_motif_sentence_row(
    a: Dict[str, Any], b: Dict[str, Any]
) -> Dict[str, Any]:
    """Keep Motif rank score; do not rewrite display text when merging copies."""
    a_motif = bool(a.get("lexical_hit") or a.get("exact_match"))
    b_motif = bool(b.get("lexical_hit") or b.get("exact_match"))
    if a_motif and not b_motif:
        primary, other = a, b
    elif b_motif and not a_motif:
        primary, other = b, a
    else:
        primary, other = (
            (a, b)
            if float(a.get("similarity") or 0) >= float(b.get("similarity") or 0)
            else (b, a)
        )
    out = dict(primary)
    if a_motif or b_motif:
        out["lexical_hit"] = True
        out["exact_match"] = True
        # Motif-sentence (+ weak residue) score — never inherit bare swamp cosine.
        motif_sims = [
            float(x.get("similarity") or 0)
            for x in (a, b)
            if x.get("lexical_hit") or x.get("exact_match")
        ]
        out["similarity"] = max(motif_sims) if motif_sims else float(
            primary.get("similarity") or 0
        )
        if primary.get("exact_surface") is not None:
            out["exact_surface"] = primary.get("exact_surface")
        elif other.get("exact_surface") is not None:
            out["exact_surface"] = other.get("exact_surface")
    else:
        out["similarity"] = max(
            float(a.get("similarity") or 0), float(b.get("similarity") or 0)
        )
    return out


def pin_lexical_motif_hits(
    pool: List[Dict[str, Any]], trimmed: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Mid-scan score trims must never drop Motif exacts (Tub/Memoirs @ ~0.23)."""
    keys = {(r.get("table"), r.get("id")) for r in trimmed}
    out = list(trimmed)
    for result in pool:
        if not (result.get("lexical_hit") or result.get("exact_match")):
            continue
        key = (result.get("table"), result.get("id"))
        if key in keys:
            continue
        out.append(result)
        keys.add(key)
    return out


# Non-Motif prose in a Motif-exact blob may add a little context, but must not
# dilute Motif-sentence centrality the way raw chapter cosine does. Square
# curve + small weight. No Motif-exact cosine floor — prose must clear (or
# fail) by Motif-sentence semantics, not by crowning every lexical lock.
MOTIF_RESIDUE_RANK_WEIGHT = 0.20


def surface_motif_forms_on_line(ask: str, text: str) -> List[str]:
    """Inflection Motif forms that actually appear on the line (not Ask-only).

    Systemic morphology: score prose against the form the line writes
    (adjective/adverb/plural), not only the Ask noun. No Ask-name hardcoding.
    """
    q = (ask or "").strip()
    raw = clean_display_text(text)
    if not q or not raw:
        return []
    out: List[str] = []
    seen: set[str] = set()
    for form in [q] + list(_english_inflection_variants(q)):
        key = (form or "").lower().strip()
        if len(key) < 2 or key in seen:
            continue
        seen.add(key)
        if ask_surface_on_line(form, raw):
            out.append(form)
    return out


def _cosine_against_query(
    text: str,
    *,
    query: str,
    query_embedding=None,
    motif_vecs=None,
) -> Optional[float]:
    t = clean_display_text(text)
    q = (query or "").strip()
    if not t or not q:
        return None
    try:
        import ml

        tv = embed_text(t)
        if tv is None:
            return None
        if motif_vecs is not None and getattr(motif_vecs, "numel", lambda: 0)() > 0:
            if getattr(motif_vecs, "shape", (0,))[0] > 1:
                scored = max_motif_cosine(motif_vecs, tv.unsqueeze(0))
                if scored is None:
                    return None
                return float(scored[0])
            qv = motif_vecs[0]
            return float(ml.cosine_similarity(qv.unsqueeze(0), tv.unsqueeze(0))[0])
        qv = query_embedding if query_embedding is not None else embed_text(q)
        if qv is None:
            return None
        return float(ml.cosine_similarity(qv.unsqueeze(0), tv.unsqueeze(0))[0])
    except Exception:
        return None


def motif_cosine_focus(text: str, query: str, *, max_words: int = 36) -> str:
    """Tight Motif-bearing span for Sense SLM — not the whole Augustan period.

    Display may keep the full sentence; cosine must not average Motif polarity
    with a preceding catalogue (oceans / continents / … then intelligible).
    Prefer a ``;`` / ``:`` clause that locks Motif; else a word window around it.
    """
    raw = clean_display_text(text)
    q = (query or "").strip()
    if not raw or not q or lexical_match_score(q, raw) < 0.5:
        return raw
    clauses = re.split(r"(?<=[;:])\s+", raw)
    if len(clauses) > 1:
        for clause in clauses:
            c = clause.strip()
            if c and lexical_match_score(q, c) >= 0.5:
                if len(c.split()) <= max_words:
                    return c
                return _motif_word_window(c, q, max_words=max_words)
    if len(raw.split()) <= max_words:
        return raw
    return _motif_word_window(raw, q, max_words=max_words)


def _motif_word_window(text: str, query: str, *, max_words: int = 36) -> str:
    """Word window centered on a Motif surface token."""
    words = (text or "").split()
    if not words:
        return text
    forms = {
        f.lower()
        for f in (
            surface_motif_forms_on_line(query, text)
            + list(_english_inflection_variants(query))
            + [(query or "").strip()]
        )
        if f and len(f) >= 3
    }
    hit_i = None
    for i, word in enumerate(words):
        token = re.sub(r"^[^a-zA-Z0-9']+|[^a-zA-Z0-9']+$", "", word).lower()
        if token in forms:
            hit_i = i
            break
    if hit_i is None:
        for i, word in enumerate(words):
            if lexical_match_score(query, word) >= 0.5:
                hit_i = i
                break
    if hit_i is None:
        return text
    half = max(max_words // 2, 8)
    lo = max(0, hit_i - half)
    hi = min(len(words), lo + max_words)
    if hi - lo < max_words:
        lo = max(0, hi - max_words)
    return " ".join(words[lo:hi])


def _motif_sentence_cosine(
    window: str,
    query: str,
    *,
    query_embedding=None,
    motif_vecs=None,
    tight_focus: bool = True,
) -> Optional[float]:
    """Semantic score of Motif span: Ask + Motif forms written on the span.

    ``tight_focus`` (chapter prose): Motif-local clause so period catalogues
    cannot dilute. Footnotes stay on the Motif sentence only — micro-focus
    would let Variorum scraps outrank the verse they annotate.
    """
    q = (query or "").strip()
    if not window or not q:
        return None
    focus = motif_cosine_focus(window, q) if tight_focus else window
    scores: List[float] = []
    base = _cosine_against_query(
        focus,
        query=q,
        query_embedding=query_embedding,
        motif_vecs=motif_vecs,
    )
    if base is not None:
        scores.append(float(base))
    # Prose Motif often writes the adjective while Ask is the noun — score
    # the focus against those surface forms too (still pure cosine).
    for form in surface_motif_forms_on_line(q, focus):
        if form.lower() == q.lower():
            continue
        hit = _cosine_against_query(focus, query=form)
        if hit is not None:
            scores.append(float(hit))
    if not scores:
        return None
    return max(scores)


def prose_motif_rank_cosine(
    query: str,
    text: str,
    blob_sim: float,
    *,
    table: Optional[str] = None,
    category: Optional[str] = None,
    query_embedding=None,
    motif_vecs=None,
    window_query: Optional[str] = None,
) -> float:
    """Semantic rank for Motif-bearing prose — Motif focus, not chapter blob.

    Display unchanged. Chapter / general prose: Motif-local clause + weak
    residue. Footnotes: Motif sentence only (no clause micro-focus) so notes
    cannot flood seats ahead of the poetry they annotate. ``reserve_verse_hits``
    still keeps verse half the desk.
    """
    base = float(blob_sim or 0.0)
    q = (query or "").strip()
    lock = (window_query or query or "").strip()
    raw = clean_display_text(text)
    if not q or not lock or not raw:
        return base
    # Semantic prose path: Motif window when the lock is on the blob; otherwise
    # keep blob cosine (ordinary Sense neighbors — not Motif-exact-only).
    if lexical_match_score(lock, raw) < 0.5:
        return base
    footnoteish = table == "poem_annotation_nodes" or looks_like_footnote_hit(
        category
    )
    window = score_window_for_ask(raw, lock, table=table, category=category)
    if not window or lexical_match_score(lock, window) < 0.5:
        return base
    motif_sim = _motif_sentence_cosine(
        window,
        q,
        query_embedding=query_embedding,
        motif_vecs=motif_vecs,
        tight_focus=not footnoteish,
    )
    if motif_sim is None:
        return base
    ranked = float(motif_sim)
    # Footnotes: Motif sentence cosine only — do not add note-residue lift
    # that rewards long Variorum dumps over couplets.
    if footnoteish:
        return max(base, ranked)
    focus = motif_cosine_focus(window, q)
    residue = raw
    if focus and focus in raw:
        residue = " ".join(raw.replace(focus, " ", 1).split())
    elif window in raw:
        residue = " ".join(raw.replace(window, " ", 1).split())
    else:
        residue = ""
    if len(residue) >= 40:
        res_sim = _cosine_against_query(
            residue,
            query=q,
            query_embedding=query_embedding,
            motif_vecs=motif_vecs,
        )
        if res_sim is not None:
            ranked = ranked + MOTIF_RESIDUE_RANK_WEIGHT * (float(res_sim) ** 2)
    return max(base, ranked)


def motif_inject_focus_cosine(
    query: str,
    text: str,
    *,
    table: Optional[str] = None,
    category: Optional[str] = None,
    query_embedding=None,
    motif_vecs=None,
) -> Optional[float]:
    """One-embed Motif-focus cosine for Motif inject (fast path).

    Common Motifs (Island) hit dozens of chapter rows; full prose_motif_rank
    re-embed stacks made inject crawl. Score the Motif focus once against
    Ask + inflection Motif vectors; enrich can deepen the shortlist later.
    """
    q = (query or "").strip()
    raw = clean_display_text(text)
    if not q or not raw or lexical_match_score(q, raw) < 0.5:
        return None
    footnoteish = table == "poem_annotation_nodes" or looks_like_footnote_hit(
        category
    )
    window = score_window_for_ask(raw, q, table=table, category=category)
    if not window:
        window = raw
    focus = window if footnoteish else motif_cosine_focus(window, q)
    return _cosine_against_query(
        focus,
        query=q,
        query_embedding=query_embedding,
        motif_vecs=motif_vecs,
    )


def stamp_motif_sentence_rank(
    hit: Dict[str, Any],
    query: str,
    *,
    query_embedding=None,
    motif_vecs=None,
) -> Dict[str, Any]:
    """Rescore Motif-exact prose for ranking only — do not rewrite display text."""
    raw = str(hit.get("text") or hit.get("full_text") or hit.get("match_text") or "")
    q = (query or "").strip()
    if not raw or not q:
        return hit
    if lexical_match_score(q, raw) < 0.5:
        return hit
    out = dict(hit)
    out["lexical_hit"] = True
    out["exact_match"] = True
    out["exact_surface"] = ask_surface_on_line(q, raw)
    blob_sim = float(hit.get("similarity") or 0)
    # Prefer the cheap Motif-focus embed; deepen only when the seed is a swamp.
    if len(raw) >= SWAMP_CHAR_FLOOR:
        out["similarity"] = prose_motif_rank_cosine(
            q,
            raw,
            blob_sim,
            table=hit.get("table"),
            category=hit.get("category"),
            query_embedding=query_embedding,
            motif_vecs=motif_vecs,
        )
    else:
        focused = motif_inject_focus_cosine(
            q,
            raw,
            table=hit.get("table"),
            category=hit.get("category"),
            query_embedding=query_embedding,
            motif_vecs=motif_vecs,
        )
        if focused is not None:
            out["similarity"] = max(blob_sim, float(focused))
    return out


def unswamp_ask_cosine(
    query: str,
    text: str,
    blob_sim: float,
    *,
    table: Optional[str] = None,
    category: Optional[str] = None,
    query_embedding=None,
    motif_vecs=None,
    window_query: Optional[str] = None,
) -> float:
    """Ask cosine for Motif-exact prose: Motif sentence + weak residue curve.

    Display is unchanged here — ranking only. ``window_query`` locks the Motif
    span (period cue) while ``query`` is still the Ask.
    """
    base = float(blob_sim or 0.0)
    q = (query or "").strip()
    lock = (window_query or query or "").strip()
    raw = clean_display_text(text)
    if not q or not lock or not raw:
        return base
    footnoteish = table == "poem_annotation_nodes" or looks_like_footnote_hit(category)
    motif_exact = lexical_match_score(lock, raw) >= 0.5
    prose_table = table in {
        "chapter_prose_nodes",
        "short_general_nodes",
        "general_nodes",
    } or not table
    if not motif_exact:
        return base
    if not (footnoteish or prose_table):
        return base
    return prose_motif_rank_cosine(
        q,
        raw,
        base,
        table=table,
        category=category,
        query_embedding=query_embedding,
        motif_vecs=motif_vecs,
        window_query=lock,
    )


def _sentence_containing_lexical(text: str, query: str) -> Optional[str]:
    """Return the first sentence that lexically matches ``query``.

    Only strong stops (.!?…) end a sentence. Augustan ``:`` / ``;`` often
    continue the same period (Memoirs Nuremberg hydraulick Engine … muscles:
    And we are perswaded…) — splitting there amputates the citation.
    A pick that would open on a lowercase letter is healed back to the prior
    stop so the desk never starts mid-clause.
    """
    t = clean_display_text(text)
    if not t or lexical_match_score(query, t) < 0.5:
        return None
    parts = split_sentences(t)
    for part in parts:
        p = part.strip()
        if p and lexical_match_score(query, p) >= 0.5:
            return _heal_mid_sentence_start(t, p)
    return t


def _end_rhyme_key(line: str) -> Optional[str]:
    words = re.findall(r"[A-Za-z']+", line or "")
    if not words:
        return None
    try:
        from prosody_analyzer import get_rhyme_phones

        rh = get_rhyme_phones(words[-1])
        if rh:
            return rh
    except Exception:
        pass
    w = words[-1].lower()
    return w[-3:] if len(w) >= 3 else w


def _end_rhyme_keys(line: str) -> set[str]:
    words = re.findall(r"[A-Za-z']+", line or "")
    if not words:
        return set()
    import pronouncing

    keys = {
        pronouncing.rhyming_part(phones)
        for phones in pronouncing.phones_for_word(words[-1].lower())
    }
    key = _end_rhyme_key(line)
    if key:
        keys.add(key)
    return keys


def _scheme_letters(keys: list[Optional[str]]) -> list[str]:
    """Map rhyme keys → a, b, c… in order of first appearance."""
    out: list[str] = []
    seen: dict[str, str] = {}
    n = 0
    for k in keys:
        if not k:
            out.append(f"_{n}")
            n += 1
            continue
        if k not in seen:
            seen[k] = chr(ord("a") + min(len(seen), 25))
        out.append(seen[k])
    return out


def _scheme_label(letters: list[str]) -> str:
    """Pretty label from the inferred motif string (display only — not a whitelist)."""
    pat = "".join(ch if not str(ch).startswith("_") else "x" for ch in letters)
    if not pat:
        return f"{len(letters)}-line"
    if len(pat) == 1:
        return "monorhyme"
    if len(set(pat)) == 1:
        return {2: "couplet", 3: "triplet"}.get(len(pat), f"monorhyme-{len(pat)}")
    return f"{len(pat)}-line ({pat})"


def _has_internal_rhyme(letters: list[str]) -> bool:
    return any(
        letters[i] == letters[j]
        for i in range(len(letters))
        for j in range(i + 1, len(letters))
        if not str(letters[i]).startswith("_")
    )


def _kmp_prefix(s: str) -> list[int]:
    pi = [0] * len(s)
    j = 0
    for i in range(1, len(s)):
        while j and s[i] != s[j]:
            j = pi[j - 1]
        if s[i] == s[j]:
            j += 1
            pi[i] = j
    return pi


def _minimal_string_period(s: str) -> int:
    """Smallest p such that s is (approximately) motif[:p] tiled; else len(s)."""
    n = len(s)
    if n <= 1:
        return max(n, 1)
    # Drop unknown slots for period finding
    clean = "".join(ch for ch in s if not ch.startswith("_") and ch != "x")
    # Keep position alignment: use 'x' for unknowns in the full string
    tape = "".join("x" if str(ch).startswith("_") else ch for ch in s)
    if len(clean) < 2:
        return 2
    pi = _kmp_prefix(tape.replace("x", ""))  # prefer clean if dense
    # Prefer period on the densest long contiguous known stretch
    best_p = n
    # Sliding windows of known letters
    run = []
    runs: list[str] = []
    for ch in tape:
        if ch == "x":
            if len(run) >= 4:
                runs.append("".join(run))
            run = []
        else:
            run.append(ch)
    if len(run) >= 4:
        runs.append("".join(run))
    if not runs:
        runs = [clean] if len(clean) >= 2 else [tape.replace("x", "a")]
    for chunk in runs:
        m = len(chunk)
        pi = _kmp_prefix(chunk)
        p = m - pi[-1]
        if p > 0 and m % p == 0 and p < best_p:
            best_p = p
        # Also autocorrelation fallback for noisy verse
        for cand in range(2, min(_MAX_RHYME_PERIOD, m // 2) + 1):
            ok = 0
            tot = 0
            for i in range(m - cand):
                tot += 1
                if chunk[i] == chunk[i + cand]:
                    ok += 1
            if tot and ok / tot >= 0.75 and cand < best_p:
                # only shrink if this cand also tiles the start
                if chunk[:cand] == chunk[cand : 2 * cand]:
                    best_p = cand
    return best_p if best_p < n else (2 if n >= 2 else 1)


def _couplet_pair_score(keys: list[Optional[str]]) -> float:
    """
    How couplet-like is this tape?
    Uses both even/odd alignment and raw adjacent rhyme density (orphans
    at the head of a work shouldn't force a 14-line 'period').
    """
    if len(keys) < 4:
        return 0.0
    best = 0.0
    for offset in (0, 1):
        hits = tot = 0
        for i in range(offset, len(keys) - 1, 2):
            tot += 1
            a, b = keys[i], keys[i + 1]
            if a and b and a == b:
                hits += 1
        if tot >= 3:
            best = max(best, hits / tot)
    # Adjacent density: perfect couplets → ~0.5 of consecutive pairs match;
    # scale to [0,1] via 2 * matches / (n-1).
    adj = sum(
        1
        for i in range(len(keys) - 1)
        if keys[i] and keys[i + 1] and keys[i] == keys[i + 1]
    )
    dens = (2.0 * adj / (len(keys) - 1)) if len(keys) > 1 else 0.0
    return max(best, min(1.0, dens))


def infer_rhyme_unit(lines: list[str]) -> tuple[int, str]:
    """
    Infer one sound-structure cell from a rhyme tape (usually a whole work).

    Prefer heroic couplet (2) when consecutive end-rhymes pair up. Else minimal
    string period of rhyme letters; ax motifs promote to 2p (axax → 4). Cap 8.
    """
    keys = [_end_rhyme_key(L) for L in lines if (L or "").strip()]
    if len(keys) < 2:
        return 2, "couplet"
    # Heroic couplets (aa bb cc…) dominate Augustan verse — detect before KMP,
    # which otherwise balloons when an orphan line shifts the tape (→ "14-line").
    pair_score = _couplet_pair_score(keys)
    if pair_score >= 0.40:
        return 2, "couplet"
    letters = _scheme_letters(keys)
    tape = "".join(letters)
    p = _minimal_string_period(tape)
    if p <= 1:
        p = 2  # monorhyme still needs a two-line cell
    motif = letters[:p]
    # ax / xa cells → full scheme is two periods (axax, xaxa). Only for short motifs.
    if p <= 4 and p < _MAX_RHYME_PERIOD and not _has_internal_rhyme(motif):
        p2 = min(2 * p, _MAX_RHYME_PERIOD, len(letters))
        if p2 > p:
            p = p2
            motif = letters[:p]
    # Weak / novel-length period → couplet rather than dumping a stanza wall
    if p > 4 and pair_score >= 0.22:
        return 2, "couplet"
    p = max(2, min(p, _MAX_RHYME_PERIOD))
    return p, _scheme_label(letters[:p])


def _work_rhyme_cache_key(table: str, source: str, category: Optional[str]) -> str:
    return f"{table}|{source}|{category or ''}"


def warm_rhyme_unit_cache(db: Session) -> None:
    """Infer each poem/play rhyme cell once so enrich does not do it cold."""
    started = time.perf_counter()
    n = 0
    if not _ensure_lexical_caches(db):
        return
    for table in ("poem_nodes", "play_nodes"):
        cache = _lexical_table_caches.get(table)
        if cache is None:
            continue
        seen: set[tuple[Any, Any]] = set()
        for i, source in enumerate(cache.source):
            category = cache.category[i]
            key = (source, category)
            if key in seen:
                continue
            seen.add(key)
            try:
                rhyme_unit_for_work(db, table, source or "", category)
                n += 1
            except Exception:
                continue
    print(
        f"[timing] warm_rhyme_unit_cache works={n} "
        f"ms={int((time.perf_counter() - started) * 1000)}",
        flush=True,
    )


def _lexical_cache_for_table(
    db: Optional[Session], table: str
) -> Optional[_LexicalTableCache]:
    if not table:
        return None
    if db is not None:
        if not _ensure_lexical_caches(db):
            return None
    elif not _lexical_caches_ready():
        return None
    return _lexical_table_caches.get(table)


def _lexical_work_indices(
    cache: _LexicalTableCache,
    source: str,
    category: Optional[str],
    *,
    filter_category: bool,
) -> List[int]:
    if filter_category:
        return list(cache.by_work.get((source, category), ()))
    out: List[int] = []
    for (src, _cat), idxs in cache.by_work.items():
        if src == source:
            out.extend(idxs)
    out.sort()
    return out


def _lexical_cache_row_map(cache: _LexicalTableCache, i: int) -> Dict[str, Any]:
    return {
        "id": cache.ids[i],
        "source": cache.source[i],
        "category": cache.category[i],
        "text": cache.txt[i],
        "book_number": cache.book[i],
        "line_number": cache.line_no[i],
        "speaker": cache.speaker[i],
        "act_number": cache.act[i],
        "scene_number": cache.scene[i],
        "meter": cache.meter[i],
        "syllable_count": cache.syllables[i],
        "stress_notation": cache.stress[i],
    }


def fetch_work_verse_lines(
    db: Session,
    table: str,
    source: str,
    category: Optional[str],
    *,
    limit: int = 480,
) -> list[str]:
    """Reading-order lines for one work (source + category), for scheme inference."""
    text_field = TABLE_TEXT_FIELDS.get(table)
    if not text_field or not source:
        return []
    cache = _lexical_cache_for_table(db, table)
    if cache is not None:
        filter_cat = category is not None and category != ""
        idxs = _lexical_work_indices(
            cache, source, category, filter_category=filter_cat
        )
        if table == "poem_nodes":
            idxs = sorted(
                idxs,
                key=lambda i: (
                    cache.book[i] is not None,
                    cache.book[i] if cache.book[i] is not None else 0,
                    cache.line_no[i] is not None,
                    cache.line_no[i] if cache.line_no[i] is not None else 0,
                    cache.ids[i],
                ),
            )
        out: list[str] = []
        for i in idxs[: max(0, int(limit))]:
            t = clean_display_text(cache.txt[i] or "")
            if not t or not _looks_like_display_line(t):
                continue
            if is_apparatus_line(t) or is_title_or_contents_line(t):
                continue
            out.append(t)
        return out
    params: Dict[str, Any] = {"source": source, "lim": limit}
    filters = ["source = :source", f"{text_field} IS NOT NULL"]
    if category is not None and category != "":
        filters.append("category = :category")
        params["category"] = category
    order = "id ASC"
    if table == "poem_nodes":
        order = "book_number NULLS FIRST, line_number NULLS FIRST, id ASC"
    sql = f"""
        SELECT {text_field} AS text
        FROM {table}
        WHERE {' AND '.join(filters)}
        ORDER BY {order}
        LIMIT :lim
    """
    try:
        rows = db.execute(text(sql), params).fetchall()
    except Exception:
        # Fallback without book/line ordering
        sql = f"""
            SELECT {text_field} AS text FROM {table}
            WHERE {' AND '.join(filters)}
            ORDER BY id ASC LIMIT :lim
        """
        try:
            rows = db.execute(text(sql), params).fetchall()
        except Exception:
            return []
    out: list[str] = []
    for row in rows:
        t = clean_display_text(row._mapping.get("text") or "")
        if not t or not _looks_like_display_line(t):
            continue
        if is_apparatus_line(t) or is_title_or_contents_line(t):
            continue
        out.append(t)
    return out


def rhyme_unit_for_work(
    db: Session,
    table: str,
    source: str,
    category: Optional[str],
) -> tuple[int, str]:
    """Dominant rhyme cell for this work — cached. Ascertained from the work's lines."""
    key = _work_rhyme_cache_key(table, source, category)
    hit = _work_rhyme_unit_cache.get(key)
    if hit is not None:
        return hit
    lines = fetch_work_verse_lines(db, table, source, category)
    if len(lines) < 4:
        # Thin work: fall back to whatever we have
        period, label = infer_rhyme_unit(lines) if lines else (2, "couplet")
    else:
        period, label = infer_rhyme_unit(lines)
    _work_rhyme_unit_cache[key] = (period, label)
    return period, label


def _fetch_line_run(
    db: Session,
    table: str,
    row_id: int,
    source: str,
    category: Optional[str],
    *,
    before: int,
    after: int,
) -> tuple[list[str], list[str], str]:
    """Preceding lines (reading order), following lines, seed text."""
    packed = passage_neighbors_for_hit(
        db,
        {"table": table, "id": row_id, "source": source, "category": category},
        before=before,
        after=after,
        max_chars_each=4000,
        include_short_lines=True,
    )
    seed = clean_display_text((packed.get("seed") or {}).get("text") or "")
    before_rows = list(reversed(packed.get("before") or []))
    after_rows = packed.get("after") or []
    return (
        [r["text"] for r in before_rows],
        [r["text"] for r in after_rows],
        seed,
    )


def _verse_end_rhymes(left: str, right: str) -> bool:
    left_keys = _end_rhyme_keys(left)
    right_keys = _end_rhyme_keys(right)
    return bool(
        {re.sub(r"[012]", "", key) for key in left_keys}
        & {re.sub(r"[012]", "", key) for key in right_keys}
    )


def _align_period_start(neighborhood: list[str], seed_i: int, period: int) -> int:
    """Pick the start index of the period cell that contains seed_i.

    Fill out an open seed with its partner; do not modulo-back into a prior
    complete couplet (that is further text, not edge completion).
    """
    n = len(neighborhood)
    if n <= 0:
        return 0
    seed_i = max(0, min(seed_i, n - 1))
    if period <= 1:
        return seed_i
    # Couplet: prefer the line that actually shares an end-rhyme with the seed.
    if period == 2:
        sk = _end_rhyme_keys(neighborhood[seed_i])
        if sk and seed_i + 1 < n:
            nk = _end_rhyme_keys(neighborhood[seed_i + 1])
            if sk & nk:
                return seed_i
        if sk and seed_i > 0:
            pk = _end_rhyme_keys(neighborhood[seed_i - 1])
            if sk & pk:
                return seed_i - 1
        if seed_i > 0 and _verse_end_rhymes(neighborhood[seed_i], neighborhood[seed_i - 1]):
            return seed_i - 1
        if seed_i + 1 < n and _verse_end_rhymes(neighborhood[seed_i], neighborhood[seed_i + 1]):
            return seed_i
        # Open hit → fill out forward; closed hit → keep this line.
        if seed_i + 1 < n and not _strong_verse_stop(neighborhood[seed_i]):
            return seed_i
        if (
            seed_i > 0
            and _verse_period_stop(neighborhood[seed_i])
            and not _strong_verse_stop(neighborhood[seed_i - 1])
        ):
            return seed_i - 1
        if _verse_period_stop(neighborhood[seed_i]):
            return seed_i
        return seed_i
    start = seed_i - (seed_i % period)
    return max(0, start)


def _immediate_following_line(
    db: Session,
    table: str,
    row_id: int,
    source: str,
    category: Optional[str],
) -> str:
    """Next non-empty row in this work, including a shard under four words."""
    text_field = TABLE_TEXT_FIELDS.get(table)
    if not text_field or row_id is None or not source:
        return ""
    cache = _lexical_cache_for_table(db, table)
    if cache is not None:
        if cache.pos.get(int(row_id)) is None:
            cache = None
        else:
            filter_cat = bool(category)
            idxs = _lexical_work_indices(
                cache, source, category, filter_category=filter_cat
            )
            taken = 0
            for i in idxs:
                if int(cache.ids[i]) <= int(row_id):
                    continue
                taken += 1
                nxt = clean_display_text(cache.txt[i] or "").strip()
                if nxt:
                    return nxt
                if taken >= 4:
                    break
            return ""
    params: Dict[str, Any] = {"source": source, "id": int(row_id)}
    filters = ["source = :source", "id > :id", f"{text_field} IS NOT NULL"]
    if category:
        filters.append("category = :category")
        params["category"] = category
    sql = f"""
        SELECT {text_field} AS text
        FROM {table}
        WHERE {' AND '.join(filters)}
        ORDER BY id ASC
        LIMIT 4
    """
    try:
        rows = db.execute(text(sql), params).fetchall()
    except Exception:
        return ""
    for row in rows:
        nxt = clean_display_text(row._mapping.get("text") or "").strip()
        if nxt:
            return nxt
    return ""


def expand_verse_rhyme_unit(
    db: Session,
    table: str,
    row_id: int,
    source: str,
    category: Optional[str],
    seed_text: str,
) -> tuple[str, dict[str, Any]]:
    """
    Expand a verse hit to a defendable Sense span.

    Start from the rhyme-period cell that contains the seed. If the seed line
    (or the first later line) already ends on .!? or ;:, cut there — do not
    drag Sir Plume in after ``perish all!"``. Only when the cell is still open
    (comma / enjambment) grow line-by-line to a strong stop (shepherd’s-dog
    simile → ``wood:``). Same-sound echo never crosses a strong stop.

    ABLATION A6_no_window_gen: verse window — rhyme cell, strong-stop cut,
    enjambment grow, crumb coalesce. Pair with Motif-sentence unswamp for
    prose/notes. SENSE_IR_ABLATIONS.md §3.4.
    """
    seed = clean_display_text(seed_text)
    period, scheme = rhyme_unit_for_work(db, table, source, category)
    period = max(2, min(int(period or 2), _MAX_RHYME_PERIOD))
    pad = max(period * 3, 10)
    before, after, seed_row = _fetch_line_run(
        db, table, row_id, source, category, before=pad, after=pad
    )
    if seed_row:
        seed = seed_row
    # Neighbor fetch skips a row under four words. A split exclamation's
    # other half is often that short ("sir, politely so!"). Pull the
    # immediate next row so the join can see it. A line that already
    # clears the sense floor never takes this branch.
    if short_exclamation_head(seed):
        nxt = _immediate_following_line(db, table, row_id, source, category)
        if nxt and should_join_verse_crumb(seed, nxt) and nxt not in after:
            after = [nxt, *after]
    # HTML-wrap shards (…dogs to / Thames,) must join before rhyme cells.
    raw_neighborhood = before + ([seed] if seed else []) + after
    neighborhood = coalesce_verse_crumbs(raw_neighborhood)
    if seed and neighborhood:
        # Re-locate seed after coalesce (may have been absorbed into a longer line).
        seed_i = 0
        for i, L in enumerate(neighborhood):
            if L == seed or seed in L or L in seed:
                seed_i = i
                seed = L
                break
        else:
            seed_i = min(len(before), len(neighborhood) - 1)
    else:
        seed_i = len(before)
    if seed_i >= len(neighborhood):
        seed_i = max(0, len(neighborhood) - 1)

    start = _align_period_start(neighborhood, seed_i, period)
    end = min(len(neighborhood), start + period)
    starts_rhyming_pair = (
        period == 2
        and start == seed_i
        and seed_i + 1 < len(neighborhood)
        and _verse_end_rhymes(neighborhood[seed_i], neighborhood[seed_i + 1])
    )
    # Seed already closes Sense → keep period lines through the seed only.
    if _strong_verse_stop(neighborhood[seed_i]) and not starts_rhyming_pair:
        end = seed_i + 1

    unit_lines = [L for L in neighborhood[start:end] if (L or "").strip()]
    cursor = end

    # Same-sound echo only while still open (never past a strong stop).
    if unit_lines and not _strong_verse_stop(unit_lines[-1]):
        first_keys = {k for L in unit_lines if (k := _end_rhyme_key(L))}
        while first_keys and cursor + period <= len(neighborhood):
            nxt = [L for L in neighborhood[cursor : cursor + period] if (L or "").strip()]
            if len(nxt) < period:
                break
            nxt_keys = {k for L in nxt if (k := _end_rhyme_key(L))}
            if not nxt_keys or not nxt_keys <= first_keys:
                break
            # Stop echo at the first strong stop inside the next cell.
            take: list[str] = []
            stopped = False
            for L in nxt:
                take.append(L)
                if _strong_verse_stop(L):
                    stopped = True
                    break
            unit_lines.extend(take)
            cursor += period
            if stopped:
                break

    # Trim: first strong stop at or after the seed (drop trailing open lines).
    seed_idx = None
    for i, L in enumerate(unit_lines):
        if L == seed or (seed and seed in (L or "")):
            seed_idx = i
            break
    if seed_idx is None:
        seed_idx = 0
    cut_at = None
    for i in range(seed_idx + int(starts_rhyming_pair), len(unit_lines)):
        if _strong_verse_stop(unit_lines[i]):
            cut_at = i
            break
    if cut_at is not None:
        unit_lines = unit_lines[: cut_at + 1]
    elif unit_lines and not _strong_verse_stop(unit_lines[-1]):
        # Still open — grow to sentence end or closed-couplet ;:
        grown = list(unit_lines)
        max_extra = period * 3
        for L in neighborhood[cursor : cursor + max_extra]:
            if not (L or "").strip():
                continue
            grown.append(L)
            if _strong_verse_stop(L):
                break
        unit_lines = grown

    # A semicolon closes the couplet line and leaves the picture open.
    span = _verse_image_span(neighborhood, seed_i)
    if span is not None:
        lo, hi = span
        wider = [L for L in neighborhood[lo:hi] if (L or "").strip()]
        if wider and any(seed == L or (seed and seed in L) for L in wider):
            unit_lines = wider

    if (
        len(unit_lines) < 2
        and len(neighborhood) > 1
        and not _verse_period_stop(neighborhood[seed_i])
    ):
        partner_i = seed_i + 1 if seed_i + 1 < len(neighborhood) else seed_i - 1
        lo, hi = sorted((seed_i, partner_i))
        unit_lines = [L for L in neighborhood[lo : hi + 1] if (L or "").strip()]
        # The partner line can itself be mid-sentence; finish it.
        if unit_lines and not _strong_verse_stop(unit_lines[-1]):
            for L in neighborhood[hi + 1 : hi + 1 + period * 3]:
                if not (L or "").strip():
                    continue
                unit_lines.append(L)
                if _strong_verse_stop(L):
                    break

    text = "\n".join(unit_lines).strip() or seed
    cell_closed = bool(unit_lines) and _strong_verse_stop(unit_lines[-1])

    if seed and seed not in unit_lines and not unit_lines:
        unit_lines = [seed]
        text = seed
        cell_closed = _strong_verse_stop(seed)

    meta = {
        "display_kind": "verse",
        "rhyme_unit": period,
        "rhyme_scheme": scheme,
        "line_count": len(unit_lines),
        "rhyme_scope": "work",
        "cut": "couplet_stop" if cell_closed else "open",
    }
    return text, meta


_MIDLINE_CAESURA = re.compile(r'[,;:—–]["\'\u201d\u2019)\]]*(?=\s+\S)')


def verse_caesura_hemistichs(line: str) -> list[str]:
    """Split a reconstructed verse line at midline caesurae.

    Line-final punctuation is a line end, not a caesura. The first hemistich
    is the line-to-caesura span; later pieces are caesura-to-end.
    """
    text = clean_display_text(line or "").strip()
    if not text:
        return []
    parts: list[str] = []
    start = 0
    for match in _MIDLINE_CAESURA.finditer(text):
        rest = text[match.end() :].strip()
        if not rest:
            break
        piece = text[start : match.end()].strip()
        if piece:
            parts.append(piece)
        start = match.end()
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts or [text]


_VERSE_LINE_PAUSE = re.compile(r'[,—–]["\'\u201d\u2019)\]]*\s*$')


def _verse_line_open(line: str) -> bool:
    """True when Sense is still running at the end of this line.

    A comma or dash is a pause, not an automatic run-on. An unpunctuated
    line, or a dangling function-word edge, is still open.
    """
    text = (line or "").strip()
    if not text:
        return False
    if line_ends_dangling(text):
        return True
    if _strong_verse_stop(text):
        return False
    if _VERSE_LINE_PAUSE.search(text):
        return False
    return True


def verse_sense_two_pointer(lines: list[str], seed_i: int) -> tuple[int, int]:
    """Look back and forward from the seed to the surrounding sense stops.

    Returns ``[lo, hi)``. A closed neighbor stays out. An open previous line,
    a lowercase continuation, or a crumb join pulls that neighbor in so a
    line-to-caesura shard is read with the rest of its line.
    """
    n = len(lines)
    if n <= 0:
        return 0, 0
    seed_i = max(0, min(int(seed_i), n - 1))
    lo = seed_i
    while lo > 0:
        prev = lines[lo - 1]
        cur = lines[lo]
        continues = should_join_verse_crumb(prev, cur) or (
            bool(cur[:1].islower()) and _verse_line_open(prev)
        )
        if _verse_line_open(prev) or continues:
            lo -= 1
            continue
        break
    hi = seed_i + 1
    while hi < n:
        prev = lines[hi - 1]
        nxt = lines[hi]
        continues = should_join_verse_crumb(prev, nxt) or (
            bool(nxt[:1].islower()) and _verse_line_open(prev)
        )
        if _verse_line_open(prev) or continues:
            hi += 1
            continue
        break
    return lo, hi


def _relocate_verse_seed(neighborhood: list[str], seed: str, before_n: int) -> tuple[list[str], int, str]:
    if seed and neighborhood:
        for i, line in enumerate(neighborhood):
            if line == seed or seed in line:
                return neighborhood, i, line
        return neighborhood, min(before_n, len(neighborhood) - 1), seed
    if neighborhood:
        return neighborhood, min(before_n, len(neighborhood) - 1), seed
    return neighborhood, 0, seed


def expand_verse_sense_span(
    db: Session,
    table: str,
    row_id: int,
    source: str,
    category: Optional[str],
    seed_text: str,
) -> tuple[str, dict[str, Any]]:
    """Join a verse hit to its sense span with lookback and a forward pointer.

    Crumbs coalesce first so a line-to-caesura shard is rebuilt as one line.
    Two pointers then walk to the previous and next sense stops. Caesura
    hemistichs are recorded on that reconstructed line.
    """
    seed = clean_display_text(seed_text)
    period, _scheme = rhyme_unit_for_work(db, table, source, category)
    period = max(2, min(int(period or 2), _MAX_RHYME_PERIOD))
    pad = max(period * 3, 10)
    before, after, seed_row = _fetch_line_run(
        db, table, row_id, source, category, before=pad, after=pad
    )
    if seed_row:
        seed = seed_row
    needs_next = bool(seed) and (
        short_exclamation_head(seed)
        or _verse_line_open(seed)
        or seed[:1].islower()
        or not is_searchable_sense_text(seed, table=table, category=category)
    )
    if needs_next:
        nxt = _immediate_following_line(db, table, row_id, source, category)
        if nxt and nxt not in after:
            after = [nxt, *after]
    raw_neighborhood = before + ([seed] if seed else []) + after
    neighborhood = coalesce_verse_crumbs(raw_neighborhood)
    neighborhood, seed_i, seed = _relocate_verse_seed(neighborhood, seed, len(before))
    if not neighborhood:
        text = seed
        unit_lines = [seed] if seed else []
        seed_i = 0
    else:
        lo, hi = verse_sense_two_pointer(neighborhood, seed_i)
        unit_lines = [line for line in neighborhood[lo:hi] if (line or "").strip()]
        text = "\n".join(unit_lines).strip() or seed
    seed_line = seed
    if unit_lines:
        for line in unit_lines:
            if seed and (line == seed or seed in line):
                seed_line = line
                break
        else:
            seed_line = unit_lines[min(seed_i, len(unit_lines) - 1)]
    hemistichs = verse_caesura_hemistichs(seed_line)
    cell_closed = bool(unit_lines) and not _verse_line_open(unit_lines[-1])
    meta = {
        "display_kind": "verse",
        "rhyme_unit": period,
        "line_count": len(unit_lines),
        "cut": "sense_stop" if cell_closed else "open",
        "span": "two_pointer",
        "seed_line": seed_line,
        "caesura_hemistichs": hemistichs,
        "line_to_caesura": hemistichs[0] if hemistichs else seed_line,
        "has_sentence": bool(re.search(r"[.!?…]", text or "")),
    }
    return text, meta


def ensure_sentence_unit(text: str) -> str:
    """Sense chunk: every prose-facing output contains at least one sentence span.

    Skips abbreviation dots (``cent. per cent.``) so the first ``.`` is not a false cut.
    Does not cut on ``;:`` — those close verse lines but in prose often introduce
    a quotation (``…said Essay: "I must own…"``). Fill out through a real stop.
    """
    t = (text or "").strip()
    if not t:
        return t
    # Already complete on a real prose stop (.!?) — keep. Trailing ;: alone is
    # not "done" when more text follows; ends_with_sentence_punct still allows
    # verse callers to treat a closed couplet line as finished.
    if re.search(r'[.!?…]["\'\u201c\u201d\u2018\u2019)\]]*\s*$', t) and not ends_with_abbrev_period(t):
        return t
    for m in re.finditer(r'[.!?…]["\')\]]*', t):
        if m.end() < 12:
            continue
        if t[m.start()] == "." and ends_with_abbrev_period(t[: m.end()]):
            continue
        return t[: m.end()].rstrip()
    return t


def _normalize_speaker(raw: Optional[str]) -> str:
    sp = (raw or "").strip()
    if sp.lower() in {"", "no speaker", "none", "narrator"}:
        return ""
    return sp


def expand_play_speech_unit(
    db: Session,
    table: str,
    row_id: int,
    source: str,
    category: Optional[str],
    seed_text: str,
    *,
    max_extra_lines: int = 12,
    max_chars: int = 1200,
) -> tuple[str, dict[str, Any]]:
    """
    Clip a play hit to the continuous speech of the seed's speaker.
    Stops at the next character cue (or act/scene break), so dialogue
    cards do not swallow the following speech.
    """
    seed = clean_display_text(seed_text)
    text_field = TABLE_TEXT_FIELDS.get(table)
    empty_meta = {
        "display_kind": "speech",
        "speaker": "",
        "rhyme_unit": None,
        "rhyme_scheme": None,
        "line_count": 1 if seed else 0,
        "has_sentence": bool(re.search(r"[.!?…]", seed or "")),
    }
    if not text_field or not seed:
        return seed, empty_meta

    cache = _lexical_cache_for_table(db, table)
    if cache is not None and cache.pos.get(int(row_id)) is not None:
        seed_i = cache.pos[int(row_id)]
        if str(cache.source[seed_i] or "") == source and (
            category is None or cache.category[seed_i] == category
        ):
            sm = _lexical_cache_row_map(cache, seed_i)
            speaker = _normalize_speaker(sm.get("speaker"))
            act = sm.get("act_number")
            scene = sm.get("scene_number")
            parts = [seed]
            empty_meta["speaker"] = speaker
            if ends_with_sentence_punct(seed) and not speaker:
                return seed, empty_meta
            filter_cat = category is not None
            idxs = _lexical_work_indices(
                cache, source, category, filter_category=filter_cat
            )
            taken = 0
            for j in idxs:
                if int(cache.ids[j]) <= int(row_id):
                    continue
                taken += 1
                if taken > max_extra_lines:
                    break
                rm = _lexical_cache_row_map(cache, j)
                nxt = clean_display_text(rm.get("text") or "")
                if not nxt:
                    continue
                if not _looks_like_display_line(nxt):
                    break
                nxt_speaker = _normalize_speaker(rm.get("speaker"))
                if speaker and nxt_speaker and nxt_speaker != speaker:
                    break
                if speaker and not nxt_speaker:
                    break
                if not speaker and nxt_speaker:
                    break
                if (
                    act is not None
                    and rm.get("act_number") is not None
                    and rm.get("act_number") != act
                ):
                    break
                if (
                    scene is not None
                    and rm.get("scene_number") is not None
                    and rm.get("scene_number") != scene
                ):
                    break
                parts.append(nxt)
                joined = "\n".join(parts)
                if ends_with_sentence_punct(nxt) or len(joined) >= max_chars:
                    break
            text_out = "\n".join(parts).strip() or seed
            text_out = ensure_sentence_unit(text_out)
            return text_out, {
                "display_kind": "speech",
                "speaker": speaker,
                "rhyme_unit": None,
                "rhyme_scheme": None,
                "line_count": len(parts),
                "has_sentence": ends_with_sentence_punct(text_out)
                or bool(re.search(r"[.!?…]", text_out)),
                "act_number": act,
                "scene_number": scene,
            }

    # Local alias — module ``text`` is often shadowed by display-span locals
    # elsewhere; keep SQLAlchemy ``text()`` bound for pyright.
    from sqlalchemy import text as sql_text

    params: Dict[str, Any] = {"source": source, "id": row_id}
    filters = ["source = :source", "id = :id"]
    if category is not None:
        filters.append("category = :category")
        params["category"] = category

    try:
        seed_row = db.execute(
            sql_text(
                f"SELECT id, {text_field} AS text, speaker, act_number, scene_number "
                f"FROM {table} WHERE {' AND '.join(filters)}"
            ),
            params,
        ).fetchone()
    except Exception:
        return seed, empty_meta

    if not seed_row:
        return seed, empty_meta

    sm = seed_row._mapping
    speaker = _normalize_speaker(sm.get("speaker"))
    act = sm.get("act_number")
    scene = sm.get("scene_number")
    parts = [seed]
    empty_meta["speaker"] = speaker

    if ends_with_sentence_punct(seed) and not speaker:
        return seed, empty_meta

    fwd_params: Dict[str, Any] = {
        "source": source,
        "id": row_id,
        "lim": max_extra_lines,
    }
    fwd_filters = ["source = :source", "id > :id", f"{text_field} IS NOT NULL"]
    if category is not None:
        fwd_filters.append("category = :category")
        fwd_params["category"] = category

    try:
        rows = db.execute(
            sql_text(
                f"SELECT id, {text_field} AS text, speaker, act_number, scene_number "
                f"FROM {table} WHERE {' AND '.join(fwd_filters)} "
                f"ORDER BY id ASC LIMIT :lim"
            ),
            fwd_params,
        ).fetchall()
    except Exception:
        rows = []

    for row in rows:
        rm = row._mapping
        nxt = clean_display_text(rm.get("text") or "")
        if not nxt:
            continue
        if not _looks_like_display_line(nxt):
            break
        nxt_speaker = _normalize_speaker(rm.get("speaker"))
        # New character cue — end this speech (even if seed had no speaker label).
        if speaker and nxt_speaker and nxt_speaker != speaker:
            break
        if speaker and not nxt_speaker:
            # Stage direction / unlabeled row mid-speech — stop rather than glue.
            break
        if not speaker and nxt_speaker:
            break
        if act is not None and rm.get("act_number") is not None and rm.get("act_number") != act:
            break
        if scene is not None and rm.get("scene_number") is not None and rm.get("scene_number") != scene:
            break
        parts.append(nxt)
        joined = "\n".join(parts)
        if ends_with_sentence_punct(nxt) or len(joined) >= max_chars:
            break

    text = "\n".join(parts).strip() or seed
    text = ensure_sentence_unit(text)
    return text, {
        "display_kind": "speech",
        "speaker": speaker,
        "rhyme_unit": None,
        "rhyme_scheme": None,
        "line_count": len(parts),
        "has_sentence": ends_with_sentence_punct(text) or bool(re.search(r"[.!?…]", text)),
        "act_number": act,
        "scene_number": scene,
    }


def expand_display_unit(
    db: Session,
    table: str,
    row_id: int,
    source: str,
    category: Optional[str],
    seed_text: str,
    *,
    contain_query: Optional[str] = None,
) -> tuple[str, dict[str, Any]]:
    """
    Defendable display span:
      · Footnote / note / index — hit sentence ± one neighbor (never a remarks dump)
      · Play — continuous speech of the seed speaker (stop at next cue)
      · Verse — exactly one inferred rhyme-period cell
        (plus consecutive same-sound-echo cells only)
      · Chapter prose (Gulliver &c.) — one focused sentence, no neighbor pad
      · Other prose — ≥ one sentence, modest forward grow
    """
    seed = clean_display_text(seed_text)
    if looks_like_footnote_hit(category) or table == "poem_annotation_nodes":
        # Display keeps ±1 neighbor; Ask scoring uses Motif sentence alone.
        text = focus_footnote_unit(
            seed, contain_query=contain_query, neighbor_sentences=1
        )
        return text, {
            "display_kind": "footnote",
            "rhyme_unit": None,
            "rhyme_scheme": None,
            "line_count": 1,
            "has_sentence": bool(re.search(r"[.!?…]", text or "")),
        }
    if table == "play_nodes":
        return expand_play_speech_unit(db, table, row_id, source, category, seed)
    if looks_like_verse_hit(table, seed, category):
        verse_text, meta = expand_verse_rhyme_unit(
            db, table, row_id, source, category, seed
        )
        meta = {
            **meta,
            "has_sentence": bool(re.search(r"[.!?…]", verse_text or "")),
        }
        # Do NOT call expand_to_period here — that was swallowing extra couplets.
        return verse_text, meta

    # Chapter / Miscellanies / Gulliver prose: focus one sentence, but first
    # heal ECCO page splits (seed ending mid-clause → pull following rows).
    src = (source or "").lower()
    if table in _PROSE_TABLES or src in {"gulliver", "miscellanies"}:
        if src in {"gulliver", "miscellanies"} or table == "chapter_prose_nodes":
            # Wider soft caps — Motif-sentence snips were cutting Admiration &c.
            soft, hard = (420, 720) if src == "gulliver" else (400, 700)
            if src == "miscellanies":
                soft, hard = (520, 1100)
            if src in {"tale_of_a_tub", "mechanical_operation", "memoirs_scriblerus"}:
                soft, hard = (480, 1000)
            working = seed
            # Page-broken prose: grow forward until a real stop (.!?), not ;/: alone.
            # Also heal mid-clause starts ("that he carried the Trade…").
            if working and (
                working[:1].islower()
                or not re.search(r"[.!?…][\"'”’)\]]*\s*$", working)
            ):
                working = expand_to_period(
                    db,
                    table,
                    row_id,
                    source,
                    category,
                    working,
                    max_extra_lines=6 if src == "miscellanies" else 4,
                    max_chars=max(hard * 2, 1600),
                )
                # ECCO page joins are the same sentence — prefer spaces over newlines.
                working = re.sub(r"\s*\n\s*", " ", working).strip()
            # Prefer the Motif sentence, but don't amputate a short clause that
            # already fits — keep the healed span when focus would only shorten.
            focused = focus_prose_unit(
                working, soft_max=soft, hard_max=hard, contain_query=contain_query
            )
            if (
                focused
                and working
                and len(focused) < len(working)
                and working[:1].islower()
            ):
                text = working if len(working) <= hard else focused
            else:
                text = focused or working
        else:
            expanded = expand_to_period(
                db, table, row_id, source, category, seed, max_extra_lines=4
            )
            if not ends_with_sentence_punct(expanded):
                expanded = expand_to_period(
                    db,
                    table,
                    row_id,
                    source,
                    category,
                    seed,
                    max_extra_lines=8,
                    max_chars=1200,
                )
            text = focus_prose_unit(
                ensure_sentence_unit(expanded),
                soft_max=280,
                hard_max=480,
                contain_query=contain_query,
            )
        return text, {
            "display_kind": "prose",
            "rhyme_unit": None,
            "rhyme_scheme": None,
            "has_sentence": ends_with_sentence_punct(text) or bool(re.search(r"[.!?…]", text)),
            "line_count": 1,
        }

    expanded = expand_to_period(db, table, row_id, source, category, seed, max_extra_lines=4)
    if not ends_with_sentence_punct(expanded):
        expanded = expand_to_period(
            db, table, row_id, source, category, seed, max_extra_lines=8, max_chars=1200
        )
    text = ensure_sentence_unit(expanded)
    return text, {
        "display_kind": "prose",
        "rhyme_unit": None,
        "rhyme_scheme": None,
        "has_sentence": ends_with_sentence_punct(text) or bool(re.search(r"[.!?…]", text)),
    }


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
    include_short_lines: bool = False,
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

    cache = _lexical_cache_for_table(db, table)
    category = hit.get("category")
    if cache is not None and cache.pos.get(int(row_id)) is not None:
        seed_i = cache.pos[int(row_id)]
        if str(cache.source[seed_i] or "") == source:
            sm = _lexical_cache_row_map(cache, seed_i)
            seed = _row_to_passage_line(
                sm,
                seed_text or clean_display_text(sm.get("text") or ""),
            )
            filter_cat = category is not None
            idxs = _lexical_work_indices(
                cache, source, category, filter_category=filter_cat
            )

            def _cached_side(direction: str, limit: int) -> list[Dict[str, Any]]:
                ordered = list(reversed(idxs)) if direction == "before" else idxs
                out: list[Dict[str, Any]] = []
                total = 0
                taken = 0
                for j in ordered:
                    rid = int(cache.ids[j])
                    if direction == "before" and rid >= int(row_id):
                        continue
                    if direction == "after" and rid <= int(row_id):
                        continue
                    taken += 1
                    if taken > max(0, int(limit)):
                        break
                    rm = _lexical_cache_row_map(cache, j)
                    nxt = clean_display_text(rm.get("text") or "")
                    if not nxt or (
                        not include_short_lines and not _looks_like_display_line(nxt)
                    ):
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
                "before": _cached_side("before", before),
                "after": _cached_side("after", after),
            }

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
            if not nxt or (not include_short_lines and not _looks_like_display_line(nxt)):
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


def _enrich_contain_query(item: Dict[str, Any], ask: Optional[str]) -> Optional[str]:
    probe = (
        str(item.get("widen_probe") or item.get("probe_query") or "").strip()
        or None
    )
    claim_form = str(item.get("sense_claim_form") or "").strip() or None
    claim_kind = str(item.get("sense_claim") or "")
    if (
        claim_kind in {"exact", "dnb_alias"}
        and claim_form
        and (" " in claim_form or "-" in claim_form)
    ):
        return claim_form
    return probe or ask


def _prefetch_enrich_score_embeds(
    results: List[Dict[str, Any]], ask: Optional[str]
) -> None:
    """Embed the Motif windows enrich will score, before the per-hit loop."""
    texts: list[str] = []
    if ask:
        texts.append(ask)
    for result in results:
        seed = str(result.get("text") or "")
        if not seed or result.get("similarity") is None:
            continue
        contain = _enrich_contain_query(result, ask)
        table = result.get("table") or ""
        category = str(result.get("category") or "")
        if result.get("lexical_hit") or result.get("exact_match"):
            q = (contain or ask or "").strip()
            raw = clean_display_text(seed)
            if not q or not raw or lexical_match_score(q, raw) < 0.5:
                continue
            footnoteish = table == "poem_annotation_nodes" or looks_like_footnote_hit(
                category
            )
            window = score_window_for_ask(raw, q, table=table, category=category)
            if not window:
                window = raw
            focus = window if footnoteish else motif_cosine_focus(window, q)
            if focus:
                texts.append(focus)
            continue
        q = (ask or "").strip()
        lock = (contain or ask or "").strip()
        raw = clean_display_text(seed)
        if not q or not lock or not raw:
            continue
        if lexical_match_score(lock, raw) < 0.5:
            continue
        footnoteish = table == "poem_annotation_nodes" or looks_like_footnote_hit(
            category
        )
        prose_table = table in {
            "chapter_prose_nodes",
            "short_general_nodes",
            "general_nodes",
        } or not table
        if not (footnoteish or prose_table):
            continue
        window = score_window_for_ask(raw, lock, table=table, category=category)
        if not window or lexical_match_score(lock, window) < 0.5:
            continue
        focus = window if footnoteish else motif_cosine_focus(window, q)
        if focus:
            texts.append(focus)
        if footnoteish:
            continue
        residue = raw
        if focus and focus in raw:
            residue = " ".join(raw.replace(focus, " ", 1).split())
        elif window in raw:
            residue = " ".join(raw.replace(window, " ", 1).split())
        else:
            residue = ""
        if len(residue) >= 40:
            texts.append(residue)
    cleaned = [clean_display_text(t) for t in texts if clean_display_text(t)]
    if cleaned:
        embed_texts(cleaned)


def enrich_results_with_sentence_context(
    db: Session,
    results: List[Dict[str, Any]],
    *,
    query: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Attach match_text and expand display text to a defendable unit:
    footnote / index → seed only; play → one speaker's continuous speech;
    prose → one focused sentence (prefer the clause that holds the Ask token);
    verse → one rhyme-scheme round.
    """
    enriched: List[Dict[str, Any]] = []
    ask = (query or "").strip() or None
    # One Ask embed for the whole enrich pass — unswamp may lift several Motif windows.
    ask_embedding = None
    if ask:
        try:
            ask_embedding = embed_text(ask)
        except Exception:
            ask_embedding = None
    # Score the same Motif windows the loop will cosine, in one embed pass.
    try:
        _prefetch_enrich_score_embeds(results, ask)
    except Exception:
        pass
    for result in results:
        item = dict(result)
        seed = item.get("text") or ""
        if not (item.get("match_text") or "").strip():
            item["match_text"] = seed
        table = item.get("table") or ""
        row_id = item.get("id")
        source = item.get("source") or ""
        # Period / probe / Motif-claim seat: focus on the cue the line names
        # (foresight, Thomas More), not the sterile Ask (foreknowledge, Utopia)
        # — Ask-focus misses the token and clips the swamp before the Motif.
        probe = (
            str(item.get("widen_probe") or item.get("probe_query") or "").strip()
            or None
        )
        claim_form = str(item.get("sense_claim_form") or "").strip() or None
        claim_kind = str(item.get("sense_claim") or "")
        if (
            claim_kind in {"exact", "dnb_alias"}
            and claim_form
            and (" " in claim_form or "-" in claim_form)
        ):
            contain = claim_form
        else:
            contain = probe or ask
        if table and row_id is not None and source:
            expanded, meta = expand_display_unit(
                db,
                table,
                int(row_id),
                source,
                item.get("category"),
                seed,
                contain_query=contain,
            )
            item["text"] = expanded
            item["full_text"] = expanded
            item["display_unit"] = meta
            # Systemic: when the focused unit carries the Motif lock, that unit
            # is match_text — never leave the swamp head as the scored span.
            prior_mt = str(item.get("match_text") or seed or "").strip()
            healed_start = bool(
                expanded
                and prior_mt[:1].islower()
                and str(expanded)[:1].isupper()
            )
            if (
                contain
                and expanded
                and lexical_match_score(contain, expanded) >= 0.5
            ):
                item["match_text"] = expanded
            elif healed_start:
                # Peri Bathous &c.: Motif lock was "durable" while contain was
                # invent lemma "stability" — still promote the sentence start.
                item["match_text"] = expanded
            elif not prior_mt:
                item["match_text"] = expanded
            if meta.get("speaker"):
                item["speaker"] = meta["speaker"]
            elif table == "play_nodes" and "speaker" not in item:
                item["speaker"] = ""
            # Motif-window Ask %: Motif inject already scored Motif focus once.
            # Do not re-run deep prose_motif_rank here — common Motifs
            # (Island × 80 chapter rows) made enrich crawl. Deep unswamp only
            # for Sense neighbors that never got a Motif-focus embed.
            if ask and item.get("similarity") is not None:
                if item.get("lexical_hit") or item.get("exact_match"):
                    focused = motif_inject_focus_cosine(
                        contain or ask,
                        seed,
                        table=table,
                        category=str(item.get("category") or ""),
                        query_embedding=ask_embedding,
                    )
                    if focused is not None:
                        item["similarity"] = max(
                            float(item.get("similarity") or 0), float(focused)
                        )
                else:
                    item["similarity"] = unswamp_ask_cosine(
                        ask,
                        seed,
                        float(item.get("similarity") or 0),
                        table=table,
                        category=str(item.get("category") or ""),
                        query_embedding=ask_embedding,
                        window_query=contain,
                    )
        variants = []
        for variant in item.get("variants") or []:
            v = dict(variant)
            v_seed = v.get("text") or ""
            if not (v.get("match_text") or "").strip():
                v["match_text"] = v_seed
            v_table = v.get("table") or table
            v_id = v.get("id")
            v_source = v.get("source") or source
            v_probe = (
                str(v.get("widen_probe") or v.get("probe_query") or probe or "").strip()
                or None
            )
            v_claim = str(v.get("sense_claim_form") or claim_form or "").strip() or None
            if (
                str(v.get("sense_claim") or item.get("sense_claim") or "") == "exact"
                and v_claim
                and (" " in v_claim or "-" in v_claim)
            ):
                v_contain = v_claim
            else:
                v_contain = v_probe or ask
            if v_table and v_id is not None and v_source:
                v_expanded, v_meta = expand_display_unit(
                    db,
                    v_table,
                    int(v_id),
                    v_source,
                    v.get("category") or item.get("category"),
                    v_seed,
                    contain_query=v_contain,
                )
                v["text"] = v_expanded
                v["full_text"] = v_expanded
                v["display_unit"] = v_meta
                if (
                    v_contain
                    and v_expanded
                    and lexical_match_score(v_contain, v_expanded) >= 0.5
                ):
                    v["match_text"] = v_expanded
                elif not (v.get("match_text") or "").strip():
                    v["match_text"] = v_expanded
                if v_meta.get("speaker"):
                    v["speaker"] = v_meta["speaker"]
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


def is_lacuna_stub(text: str | None) -> bool:
    """True for a manuscript gap: stars, then ``Desunt cœtera``.

    That Latin means "the rest is missing." It is not a sentence, and the
    one word ``Desunt`` sits near other ``des-`` words in Sense SLM (gte-small).
    """
    raw = text or ""
    if raw.count("*") < 6:
        return False
    kept = 0
    for word in _SENSE_WORD.findall(raw):
        low = word.lower().replace("œ", "oe").replace("æ", "ae")
        if low not in _LACUNA_TOKENS:
            kept += 1
            if kept > 2:
                return False
    return True


def is_searchable_sense_text(
    text: str,
    *,
    table: Optional[str] = None,
    category: Optional[str] = None,
) -> bool:
    cleaned = clean_display_text(text)
    if is_apparatus_line(cleaned):
        return False
    if is_title_or_contents_line(cleaned):
        return False
    # ``Ver. N`` / editor-prose guards exist for Gutenberg leaks in *verse*
    # tables. Club footnotes live in poem_annotation_nodes and legitimately
    # open with ``Ver. 244`` — do not kill them here.
    footnoteish = table == "poem_annotation_nodes" or looks_like_footnote_hit(
        category
    )
    if not footnoteish and is_editor_prose_in_verse(cleaned):
        return False
    if is_lacuna_stub(cleaned):
        return False
    if len(cleaned) < MIN_SENSE_CHARS:
        return False
    words = _SENSE_WORD.findall(cleaned)
    return len(words) >= MIN_SENSE_WORDS


_VERSE_TABLES = frozenset({"poem_nodes", "play_nodes"})
_SENTENCE_END = re.compile(r"[.!?;:][\"'\u201d\u2019)\]]*$")
_HEADING_STOP = re.compile(r"\s[.!?]$")
MAX_HEADING_WORDS = 12


def is_prose_fragment_or_heading(raw: str, table: Optional[str] = None) -> bool:
    """Prose row that is not a sentence: a cut-off clause or a chapter subtitle.

    Verse lines are exempt (a comma-ended line is a line). In prose, a row
    that does not close with sentence punctuation is a fragment of one, and a
    short row whose stop is set off by a space (``the bathos .``) is a printed
    heading, which the scrape keeps spaced from its stop.
    """
    if table in _VERSE_TABLES:
        return False
    text = str(raw or "").strip()
    if not text:
        return False
    if not _SENTENCE_END.search(text):
        return True
    return bool(
        _HEADING_STOP.search(text)
        and len(_SENSE_WORD.findall(text)) <= MAX_HEADING_WORDS
    )


def is_searchable_sound_text(text: str) -> bool:
    cleaned = clean_display_text(text)
    if is_apparatus_line(cleaned):
        return False
    if is_editor_prose_in_verse(cleaned):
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


def is_verse_sound_candidate(
    table: str,
    text: str,
    category: Optional[str] = None,
) -> bool:
    """Strict form gate for verse Sound; notes/prose never enter this lane."""
    if is_excluded_sound_category(category or ""):
        return False
    if looks_like_footnote_hit(category):
        return False
    cleaned = clean_display_text(text)
    if not is_searchable_sound_text(cleaned):
        return False
    if re.match(r"^\s*\[?\s*Ver\.\s*\d+", cleaned, flags=re.IGNORECASE):
        return False
    if not looks_like_verse_hit(table, cleaned, category):
        return False
    if "\n" in cleaned and len(re.findall(r"[a-zA-Z']+", cleaned)) > MAX_SOUND_WORDS:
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
    # Two-letter closed class — Motif floor is 2 so ``up`` can lock.
    "he", "we", "me", "us", "it", "am", "ye", "oh", "ah",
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
    Capitalized stopwords in a multi-token Ask are surname material
    (Thomas More) — not English ``more`` filler.
    """
    if not token:
        return False
    if token.lower() in _LEXICAL_STOP:
        # Bare stop alone is never a name; titled stop beside another token is.
        if sole or not any(c.isupper() for c in token) or len(token) < 3:
            return False
        return True
    if "-" in token:
        return True
    if not any(c.isupper() for c in token):
        return False
    if first and not sole and token[0].isupper() and token[1:].islower():
        return False
    return True


def query_is_person_motif(query: str) -> bool:
    """True when the Ask reads as a person name (two+ name-like chunks).

    Person Motifs need the name as a name — adjacent phrase or literal
    forename-surname hyphen — never composed-anywhere stems (``Sir Thomas``
    + unrelated ``more``) and never forename-hyphen-anything.
    """
    chunks = _query_chunks_original(query)
    if len(chunks) < 2:
        return False
    return all(
        _token_is_name_like(c, first=False, sole=False) for c in chunks[:2]
    )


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


def content_keyword_spans(query: str) -> List[str]:
    """
    Short motif / keyword Asks where the exact token matters more than Sense SLM (gte-small)
    neighborhood (\"dogs\" must not become Iliad feast/prey; \"automaton\" must
    not become \"train\"). Case-insensitive; 1–2 content words, little filler.
    Length floor is 2 so dog / wit / art / up still lock; lowercase stopwords stay out.
    Capitalized stopwords in a multi-word Ask stay (Thomas More — not Thomas-only).
    """
    chunks = _query_chunks_original(query)
    if not chunks or len(chunks) > 3:
        return []
    multi = len(chunks) >= 2
    content: List[str] = []
    for c in chunks:
        if len(c) < 2:
            continue
        cl = c.lower()
        if cl in _LEXICAL_STOP and not (multi and c[0].isupper()):
            continue
        content.append(cl)
    if 1 <= len(content) <= 2:
        return content
    return []


# US/UK / period Motif spelling pairs — whole-token only (offense↔offence, not presence).
_SPELLING_BRIDGES: dict[str, tuple[str, ...]] = {
    "offense": ("offence",),
    "offence": ("offense",),
    "defense": ("defence",),
    "defence": ("defense",),
    "pretense": ("pretence",),
    "pretence": ("pretense",),
    "rigor": ("rigour",),
    "rigour": ("rigor",),
    "vigor": ("vigour",),
    "vigour": ("vigor",),
    # Dunciad Variorum prints Greek Νοῦς; Postgres ILIKE is not Greek-case-folding.
    "nous": ("νοῦς", "νους", "Νοῦς", "Νους"),
}


# Residual of a doctrine noun already looks finished — keep it; do not peel
# another adjective layer (…alism must not collapse to a short geographic root).
_ISM_FINISHED_TAILS = (
    "al", "ic", "ive", "ous", "ent", "ant", "ar", "ory", "ary",
)


_INFLECTION_VARIANT_CACHE: dict[str, tuple[str, ...]] = {}
_INFLECTION_VARIANT_CACHE_MAX = 8000
_TOKEN_RX_CACHE: dict[str, re.Pattern[str]] = {}
_HYPHEN_HEAD_RX_CACHE: dict[str, re.Pattern[str]] = {}
_TOKEN_RX_CACHE_MAX = 8000


def _token_rx(form: str) -> re.Pattern[str]:
    rx = _TOKEN_RX_CACHE.get(form)
    if rx is None:
        if len(_TOKEN_RX_CACHE) >= _TOKEN_RX_CACHE_MAX:
            _TOKEN_RX_CACHE.clear()
        rx = re.compile(rf"(?<![a-z0-9]){re.escape(form)}(?![a-z0-9])")
        _TOKEN_RX_CACHE[form] = rx
    return rx


def _hyphen_head_rx(form: str) -> re.Pattern[str]:
    rx = _HYPHEN_HEAD_RX_CACHE.get(form)
    if rx is None:
        if len(_HYPHEN_HEAD_RX_CACHE) >= _TOKEN_RX_CACHE_MAX:
            _HYPHEN_HEAD_RX_CACHE.clear()
        rx = re.compile(rf"(?<![a-z0-9]){re.escape(form)}(?=-)")
        _HYPHEN_HEAD_RX_CACHE[form] = rx
    return rx


def _english_inflection_variants(token: str) -> List[str]:
    """Surface forms for Motif lexical lock (plural ±s, light POS bridges).

    Whole-token only — not substring stemming (demon must not claim demonstrate).
    Bridges: -al→noun (tribal→tribe; never -ical scrap peels),
    -ical↔period -icable (impractical↔impracticable), -ion↔verb stem,
    -ive↔-ate, -antry→-ant/-antic, -ability↔-able, -ibility↔-ible,
    -ency/-ancy↔-ent/-ant (not -ence/-ance), -ism/-ist family (finished
    residual or silent-e lemma; never a shorter peel of a finished residual),
    and a small US/UK spelling map (offense↔offence).
    """
    t = (token or "").lower().strip()
    cached = _INFLECTION_VARIANT_CACHE.get(t)
    if cached is not None:
        return list(cached)
    if len(t) < 3 or not re.fullmatch(r"[a-z]+(?:-[a-z]+)*", t):
        out = [t] if t else []
        if len(_INFLECTION_VARIANT_CACHE) >= _INFLECTION_VARIANT_CACHE_MAX:
            _INFLECTION_VARIANT_CACHE.clear()
        _INFLECTION_VARIANT_CACHE[t] = tuple(out)
        return list(out)
    out: List[str] = []
    seen: set[str] = set()

    def add(form: str) -> None:
        raw = (form or "").strip()
        if not raw:
            return
        # ASCII Motifs casefold; keep Greek spelling-bridge glyphs (Νοῦς) intact
        # so Postgres ILIKE can see them (no Greek case-folding in default locales).
        f = raw.lower() if raw.isascii() else raw
        if f in seen or len(f) < 3:
            return
        seen.add(f)
        out.append(f)

    def add_plural(base: str) -> None:
        if not base or not base.isascii() or base.endswith("s"):
            return
        # Participles / deverbal adjectives are not plural nouns
        # (disproportioned↛disproportioneds). Adverbs in -ently/-antly stay
        # singular (transparently↛transparentlies). Do NOT block bare -ly/-ic/-al
        # — that killed butterfly→butterflies and animal→animals.
        if base.endswith(
            ("ed", "ing", "ous", "ive", "ate", "ated", "ible", "able", "ently", "antly")
        ):
            return
        if base.endswith("y") and len(base) > 3 and base[-2] not in "aeiou":
            add(base[:-1] + "ies")
        elif base.endswith(("s", "x", "z")) or base.endswith(("ch", "sh")):
            add(base + "es")
        else:
            add(base + "s")

    def add_singular(form: str) -> None:
        if not form.isascii():
            return
        # Adjectives in -ous are not plurals (rigorous↛rigorou).
        if form.endswith("ous"):
            return
        if form.endswith("ies") and len(form) > 4:
            add(form[:-3] + "y")
        elif form.endswith(("sses", "xes", "zes", "ches", "shes")) and len(form) > 4:
            add(form[:-2])
        elif form.endswith("ves") and len(form) > 4:
            add(form[:-3] + "f")
            add(form[:-3] + "fe")
        # len > 4 keeps ``nous`` from collapsing to ``nou``.
        elif form.endswith("s") and not form.endswith("ss") and len(form) > 4:
            add(form[:-1])

    add(t)
    for alt in _SPELLING_BRIDGES.get(t, ()):
        add(alt)
    # Adjective -al → noun stems (tribal→tribe / trib; national→nation).
    # Do NOT peel -ical/-cial/-tial/… (impractical↛impractic scrap). Those
    # keep a period -able twin instead (impractical→impracticable, ECCO Motif).
    if t.endswith("al") and len(t) >= 5:
        if t.endswith(("ical", "cial", "tial", "sial", "nial", "rial", "ual")):
            if t.endswith("ical") and len(t) >= 10:
                # impractical → impracticable (drop -al, add -able).
                add(t[:-2] + "able")
        else:
            stem = t[:-2]
            if len(stem) >= 3 and re.search(r"[aeiouy]", stem):
                add(stem)
                add(stem + "e")
    # Period -icable → modern -ical (impracticable→impractical).
    # Drop -able, then add -al onto the shared stem (impractic + al).
    if t.endswith("icable") and len(t) >= 10:
        add(t[:-4] + "al")
    # Noun -ion → verb stem (transgression→transgress). Only peel when the
    # stem looks like a finished verb; bare ``disproport`` from disproportion
    # is scrap. Stem must stay long so passion↛pass, nation↛nat.
    if t.endswith("ion") and len(t) >= 8:
        stem = t[:-3]
        if (
            len(stem) >= 6
            and re.search(r"[aeiouy]", stem)
            and stem.endswith(
                ("ss", "ct", "mit", "cess", "fess", "gress", "press", "duct", "scrib")
            )
        ):
            add(stem)
            add(stem + "e")
        # Participial period form: disproportion→disproportioned only.
        # Never initiation→initiationed / completion→completioned.
        if t.endswith("ortion") and len(t) >= 12:
            add(t + "ed")
    # Noun -ation/-ition → verb stem (initiation→initiate; completion→complete).
    # Parallel to -ution→-ute below. Motif-injects initiated / initiates so
    # Similar does not miss inflection Motif (Mechanical Operation gold).
    if (
        t.endswith(("ation", "ition"))
        and not t.endswith("ution")
        and len(t) >= 9
    ):
        stem = t[:-3]  # initiation → initiat
        if len(stem) >= 5 and re.search(r"[aeiouy]", stem):
            verb = stem + "e"
            add(verb)
            add(stem + "ed")
            add(stem + "ing")
            if not verb.endswith("s"):
                add(verb + "s")
    # completion / deletion: -etion → -ete (complete / delete).
    if t.endswith("etion") and len(t) >= 9:
        stem = t[:-3]  # completion → complet
        if len(stem) >= 5 and re.search(r"[aeiouy]", stem):
            verb = stem + "e"
            add(verb)
            add(stem + "ed")
            add(stem + "ing")
            if not verb.endswith("s"):
                add(verb + "s")
    # disproportioned → disproportion (period participle → Motif noun).
    if t.endswith("ioned") and len(t) >= 12:
        add(t[:-2])
        add(t[:-2] + "s")
    # Verb-like -ss → -ion noun (transgress→transgression).
    if t.endswith("ss") and len(t) >= 6:
        add(t + "ion")
        add(t + "ions")
    # Adjective -ive → verb in -ate (vegetative→vegetate). Short stems skipped
    # so active↛acte / passive↛passe. Do NOT bridge activity↔active — those
    # are distinct Motifs (Gulliver agility vs EoM moving principle).
    if t.endswith("ive") and len(t) >= 7:
        stem = t[:-3]
        if len(stem) >= 5 and re.search(r"[aeiouy]", stem):
            add(stem + "e")
            if stem.endswith("at"):
                add(stem + "ion")
                add(stem + "ions")
    # Verb -ate → adjective/noun (vegetate→vegetative / vegetation).
    if t.endswith("ate") and len(t) >= 7:
        root = t[:-3]
        if len(root) >= 4 and re.search(r"[aeiouy]", root):
            add(root + "ative")
            add(root + "ation")
            add(root + "ations")
    # Verb -ute → noun -ution (attribute→attribution). ``attribute`` ends in
    # -ute, not -ate — without this, Ask “attribution” Motif-injects nothing
    # and Similar falls into sterile period-fork invent (quitted / crediting).
    if t.endswith("ute") and not t.endswith("uteute") and len(t) >= 7:
        stem = t[:-1]  # attribute → attribut
        if len(stem) >= 5 and re.search(r"[aeiouy]", stem):
            add(stem + "ion")
            add(stem + "ions")
    if t.endswith("ution") and len(t) >= 9:
        stem = t[:-3]  # attribution → attribut
        ute = stem + "e"  # attribute
        if (
            len(ute) >= 7
            and ute.endswith("ute")
            and stem + "ion" == t
            and re.search(r"[aeiouy]", stem)
        ):
            add(ute)
            add(ute + "d")
            add(stem + "ing")
            if not ute.endswith("s"):
                add(ute + "s")
    # Quality noun -antry → agent / adjective (pedantry→pedant / pedantic).
    if t.endswith("antry") and len(t) >= 8:
        agent = t[:-2]  # pedant
        if len(agent) >= 5:
            add(agent)
            add(agent + "ic")
            add_plural(agent)
    # Quality noun -ability ↔ adjective -able (claim/retrieve only).
    # Ask cosine must stay the vector score — never crown Motif lock to 1.00.
    if t.endswith("ability") and len(t) >= 9:
        stem = t[:-7]
        if len(stem) >= 3 and re.search(r"[aeiouy]", stem):
            add(stem + "able")
            add(stem + "ably")
    elif t.endswith("abilities") and len(t) >= 11:
        stem = t[:-9]
        if len(stem) >= 3 and re.search(r"[aeiouy]", stem):
            add(stem + "able")
            add(stem + "ably")
            add(stem + "ability")
    if t.endswith("able") and not t.endswith("ableable") and len(t) >= 6:
        stem = t[:-4]
        if len(stem) >= 3 and re.search(r"[aeiouy]", stem):
            add(stem + "ability")
            add(stem + "abilities")
            add(stem + "ably")
    # Quality noun -ibility ↔ adjective -ible (intelligibility→intelligible).
    # Parallel to -ability↔-able: peel 7-letter suffix, attach -ible/-ibly.
    # Keep -ivity/-active distinct (activity↛active).
    if t.endswith("ibility") and len(t) >= 10:
        stem = t[:-7]  # intelligibility → intellig
        if len(stem) >= 4 and re.search(r"[aeiouy]", stem):
            add(stem + "ible")
            add(stem + "ibly")
    elif t.endswith("ibilities") and len(t) >= 12:
        stem = t[:-9]  # intelligibilities → intellig
        if len(stem) >= 4 and re.search(r"[aeiouy]", stem):
            add(stem + "ible")
            add(stem + "ibly")
            add(stem + "ibility")
    if (
        t.endswith("ible")
        and not t.endswith("ibleible")
        and len(t) >= 6
    ):
        stem = t[:-4]  # intelligible → intellig
        if len(stem) >= 4 and re.search(r"[aeiouy]", stem):
            add(stem + "ibility")
            add(stem + "ibilities")
            add(stem + "ibly")
    # Quality noun -ency/-ancy ↔ adjective -ent/-ant (transparency→transparent;
    # pregnancy→pregnant). Parallel to -ability↔-able. Not -ence/-ance (sentence
    # ↛ sentent; conference↛conferent). Stem floor keeps agency↛agent.
    if t.endswith("ency") and len(t) >= 7:
        stem = t[:-4]  # transparency → transpar
        if len(stem) >= 3 and re.search(r"[aeiouy]", stem):
            add(stem + "ent")
            add(stem + "ently")
    elif t.endswith("ancies") and len(t) >= 10:
        stem = t[:-7]
        if len(stem) >= 3 and re.search(r"[aeiouy]", stem):
            add(stem + "ant")
            add(stem + "antly")
            add(stem + "ancy")
    elif t.endswith("ancy") and len(t) >= 7:
        stem = t[:-4]  # pregnancy → pregn
        if len(stem) >= 3 and re.search(r"[aeiouy]", stem):
            add(stem + "ant")
            add(stem + "antly")
    elif t.endswith("encies") and len(t) >= 10:
        stem = t[:-7]
        if len(stem) >= 3 and re.search(r"[aeiouy]", stem):
            add(stem + "ent")
            add(stem + "ently")
            add(stem + "ency")
    if (
        t.endswith("ent")
        and not t.endswith("ment")
        and len(t) >= 8
    ):
        stem = t[:-3]  # transparent → transpar
        if len(stem) >= 5 and re.search(r"[aeiouy]", stem):
            add(stem + "ency")
            add(stem + "encies")
            add(stem + "ently")
    if (
        t.endswith("ant")
        and not t.endswith(("want", "plant", "grant", "chant", "meant"))
        and len(t) >= 7
    ):
        stem = t[:-3]  # pregnant → pregn
        if len(stem) >= 4 and re.search(r"[aeiouy]", stem):
            add(stem + "ancy")
            add(stem + "ancies")
            add(stem + "antly")
    # Deverbal -ening → -en verb (+ silent-e base when -en is causative on a
    # finished vowel+consonant root). awakening→awaken/awake; not opening→ope
    # (root < 4) or frightening→frighte (consonant cluster before -en).
    if t.endswith("ening") and len(t) >= 9:
        en_verb = t[:-3]  # awakening → awaken
        if len(en_verb) >= 5 and re.search(r"[aeiouy]", en_verb):
            add(en_verb)
            add_plural(en_verb)
            if en_verb.endswith("en") and len(en_verb) >= 6:
                root = en_verb[:-2]  # awak / fright
                if (
                    len(root) >= 4
                    and root[-1] not in "aeiou"
                    and root[-2] in "aeiouy"
                ):
                    add(root + "e")
                    add_plural(root + "e")
                    add(root + "ed")
                    add(root + "ing")
    # Doctrine -ism ↔ agent / finished residual / silent-e lemma.
    # Finished residuals stay whole; bare shorter peels are not generated.
    if t.endswith("ism") and len(t) >= 7:
        stem = t[:-3]
        if len(stem) >= 4 and re.search(r"[aeiouy]", stem):
            if stem.endswith(_ISM_FINISHED_TAILS):
                add(stem)
                add_plural(stem)
            elif len(stem) >= 6:
                add(stem + "e")
            # Agent form: long residual, or a short doctrine noun whose
            # residual is exactly four letters. Mid-length residuals that
            # are already standalone concrete nouns stay out.
            if len(stem) >= 6 or (len(stem) == 4 and len(t) <= 8):
                add(stem + "ist")
                add(stem + "istic")
                add_plural(stem + "ist")
    if t.endswith("ist") and not t.endswith("istic") and len(t) >= 6:
        stem = t[:-3]
        if len(stem) >= 4 and re.search(r"[aeiouy]", stem):
            add(stem + "ism")
            if stem.endswith(_ISM_FINISHED_TAILS):
                add(stem)
                add_plural(stem)
            elif len(stem) >= 6:
                add(stem + "e")
            add(stem + "istic")
    # Quality noun ↔ -ous adjective (rigor/rigour→rigorous; danger→dangerous).
    # Skip -ious/-eous reverse (curious↛curi). Skip short stems (fame↛fameous).
    # Skip -ent/-ant adjectives (transparent↛transparentous).
    if t.endswith("our") and len(t) >= 6:
        add(t[:-3] + "orous")
    elif t.endswith("or") and not t.endswith(("oor", "ior")) and len(t) >= 5:
        add(t + "ous")
    elif (
        len(t) >= 6
        and not t.endswith(
            (
                "ous", "ing", "ed", "ly", "ion", "ive", "ate", "al", "ic", "y",
                "ism", "ist", "ent", "ant", "ency", "ancy", "ence", "ance",
            )
        )
    ):
        # danger→dangerous, poison→poisonous (not fame→fameous: too short)
        add(t + "ous")
    if t.endswith("ous") and not t.endswith(("ious", "eous")) and len(t) >= 8:
        stem = t[:-3]
        if len(stem) >= 5 and re.search(r"[aeiouy]", stem):
            add(stem)
            if stem.endswith("or"):
                add(stem[:-2] + "our")
    add_singular(t)
    # Pluralize every singular form collected (tribe→tribes, not only the Ask token).
    for form in list(out):
        add_singular(form)
        add_plural(form)
    base = t
    # Abstract / doctrine nouns are not verb bases — skip travel→travelling style.
    # Also skip finished participles (disproportioned↛disproportioneding) and
    # -fly nouns (butterfly↛butterflied).
    if (
        len(base) >= 5
        and not base.endswith("s")
        and not base.endswith(
            (
                "ism", "ist", "ness", "ment", "ion", "ity", "ous", "ical",
                "ance", "ence", "ancy", "ency", "ship", "hood", "dom", "able",
                "ibility", "ability", "abilities", "ibly", "ably",
                "ent", "ant", "ently", "antly",
                "ed", "ing", "er", "ers", "ate", "ated", "ioned", "fly",
            )
        )
    ):
        add_derived_forms(base, add)
    if len(_INFLECTION_VARIANT_CACHE) >= _INFLECTION_VARIANT_CACHE_MAX:
        _INFLECTION_VARIANT_CACHE.clear()
    _INFLECTION_VARIANT_CACHE[t] = tuple(out)
    return out


def add_derived_forms(base: str, add) -> None:
    """Agent / participle forms of a verb-like base (travel → traveller, travelling).

    Whole-token only. Consonant doubling is limited to a final single ``l``
    (British travelled), so man never claims manner.
    """
    vowel_l = base.endswith("l") and not base.endswith("ll") and base[-2] in "aeiou"
    if base.endswith("e"):
        for suf in ("d", "r", "rs"):
            add(base + suf)
        add(base[:-1] + "ing")
    elif base.endswith("y") and base[-2] not in "aeiou":
        for suf in ("ied", "ier", "iers"):
            add(base[:-1] + suf)
        add(base + "ing")
    else:
        for suf in ("ing", "ed", "er", "ers"):
            add(base + suf)
        if vowel_l:
            for suf in ("ling", "led", "ler", "lers"):
                add(base + suf)


# Combining prefixes that often take a hyphen (neo-/post-/proto-/ante-/anti-/…).
_COMBINING_HYPHEN_PREFIXES = tuple(
    sorted(
        (
            "counter",
            "pseudo",
            "proto",
            "quasi",
            "multi",
            "trans",
            "inter",
            "intra",
            "infra",
            "supra",
            "ultra",
            "super",
            "under",
            "ante",
            "anti",
            "post",
            "semi",
            "meta",
            "mono",
            "poly",
            "neo",
            "pan",
        ),
        key=len,
        reverse=True,
    )
)


def closed_to_hyphen_form(token: str) -> Optional[str]:
    """If closed and a combining prefix + word-stem fit, return one ``prefix-stem``.

    Mere addition beside existing hyphen→compact / inflection handling.
    """
    t = (token or "").strip().lower()
    if len(t) < 8 or "-" in t or not re.fullmatch(r"[a-z]+", t):
        return None
    for pref in _COMBINING_HYPHEN_PREFIXES:
        if not t.startswith(pref):
            continue
        rest = t[len(pref) :]
        if len(rest) < 4 or not re.search(r"[aeiouy]", rest):
            return None
        try:
            from training.period_vocab import ecco_freq

            if int(ecco_freq(rest) or 0) > 0:
                return f"{pref}-{rest}"
            for form in _english_inflection_variants(rest)[:8]:
                if int(ecco_freq(form) or 0) > 0:
                    return f"{pref}-{rest}"
        except Exception:
            return f"{pref}-{rest}"
        return None
    return None


def _hyphen_motif_parts(spans: List[str]) -> Optional[List[str]]:
    """Parts of a single hyphenated Motif for two-word Motif search/lock rules.

    Space↔hyphen of the whole form is handled elsewhere. This only splits when
    both halves are long enough that a first-half hyphen-head search is the
    same move as a spaced two-word Motif (and short name-like halves stay whole).
    """
    if len(spans) != 1 or "-" not in spans[0]:
        return None
    parts = [p for p in spans[0].split("-") if p]
    if len(parts) != 2:
        return None
    if any("-" in p for p in parts):
        return None
    if len(parts[0]) < 4 or len(parts[1]) < 4:
        return None
    return parts


def lexical_anchor_spans(query: str) -> List[str]:
    """Names + short keyword motifs that deserve ILIKE / exact-text priority."""
    seen = set()
    out: List[str] = []
    for span in name_spans_from_query(query) + content_keyword_spans(query):
        if span and span not in seen:
            seen.add(span)
            out.append(span)
    return out


def query_is_lexical_anchor(query: str) -> bool:
    """True when embedding-only neighbors should yield to exact-text hits."""
    if query_has_distinctive_names(query):
        return True
    return bool(content_keyword_spans(query))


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
    """Lexical anchors first (names + short keywords), then plural/singular variants."""
    tokens: List[str] = []
    for span in lexical_anchor_spans(query):
        tokens.append(span)
        parts = [p for p in span.split("-") if p]
        if len(parts) >= 4:
            for i in range(len(parts) - 1):
                tokens.append(f"{parts[i]}-{parts[i + 1]}")
        elif len(parts) == 2:
            tokens.append(span)
        # Surface-form variants (plural ↔ singular) — hyphenated names stay as-is.
        if "-" not in span:
            tokens.extend(_english_inflection_variants(span))
    seen = set()
    out = []
    for t in tokens:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def lexical_search_patterns(query: str) -> List[str]:
    """ILIKE patterns for names and short keyword motifs (incl. plural/singular)."""
    patterns: List[str] = []
    spans = content_keyword_spans(query)
    motif_parts = _hyphen_motif_parts(spans)
    # Two-word Motifs (or a long hyphenated Motif split into halves): the
    # phrase itself, then a hyphen of the first word (paper money →
    # paper-credit). Do not search the later word as a hyphen head
    # (brazen head must not flood on head-ache / head-dress).
    if len(spans) >= 2 or motif_parts:
        parts = motif_parts or spans
        patterns.append(" ".join(parts))
        patterns.append("-".join(parts))
        head = parts[0]
        if "-" not in head and len(head) >= 4:
            patterns.append(f"{head}-")
        for span in parts:
            patterns.append(span)
            if "-" not in span:
                patterns.extend(_english_inflection_variants(span))
        # Keep the unbroken hyphenated surface when we split for Motif rules.
        if motif_parts and spans:
            whole = spans[0]
            patterns.append(whole)
            patterns.append(whole.replace("-", " "))
            compact = whole.replace("-", "")
            if len(compact) >= 6:
                patterns.append(compact)
    else:
        # distinctive_query_tokens already includes one inflection pass.
        # Re-inflecting each variant (disproportioned→disproportioneding) made
        # ILIKE OR-clauses explode and hung Similar Motif inject.
        for token in distinctive_query_tokens(query):
            patterns.append(token)
            patterns.append(token.replace("-", " "))
            compact = token.replace("-", "")
            if len(compact) >= 6:
                patterns.append(compact)
        if len(spans) == 1:
            hyp = closed_to_hyphen_form(spans[0])
            if hyp:
                patterns.append(hyp)
    seen = set()
    out = []
    for p in patterns:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def lexical_fetch_patterns(query: str) -> List[str]:
    """Motif retrieve patterns — Ask + inflection (incl. shorter peels).

    Shorter morphology bridges are required (awakening→awake). Substring
    floods (accountable inside unaccountable) are stopped at SQL with
    word-boundary match in ``fetch_lexical_hits``, not by dropping peels.
    No Ask table.
    """
    return lexical_search_patterns(query)


_KINSHIP_TAILS = frozenset(
    {
        "child", "children", "mother", "mothers", "father", "fathers",
        "son", "sons", "daughter", "daughters", "parent", "parents",
        "sire", "sires", "dam", "dame", "sister", "sisters", "brother",
        "brothers", "uncle", "aunt", "niece", "nephew", "cousin", "kin",
        "husband", "wife", "heir", "offspring", "grandchild", "grandchildren",
    }
)


def _kin_compound_forms(span: str, hay: str) -> tuple[bool, bool]:
    """(has a kinship compound, has any other compound) headed by ``span`` in ``hay``.

    ``grand`` heads ``grand-children`` / ``grand-mother``: a family word that
    only shares a first syllable with the idiom ``grand tour``.
    """
    forms = _english_inflection_variants(span) if "-" not in span else [span.lower()]
    kin = other = False
    for form in forms:
        for m in re.finditer(rf"(?<![a-z0-9]){re.escape(form)}-([a-z]+)", hay):
            if m.group(1) in _KINSHIP_TAILS:
                kin = True
            else:
                other = True
    return kin, other


def kinship_compound_leak(query: str, text: str) -> bool:
    """True when a multi-word Ask reaches this line only through a kinship compound.

    ``grand tour`` must not surface ``grand-mother`` / ``grand-children`` lines.
    A line that carries the whole phrase is never a leak.
    """
    spans = content_keyword_spans(query)
    if len(spans) < 2:
        return False
    hay = clean_display_text(text).lower()
    if not hay or _adjacent_phrase_hit(query, hay):
        return False
    return any(_kin_compound_forms(span, hay)[0] for span in spans)


def _coordinated_phrase_ask(query: str) -> bool:
    """``madness and dulness`` / ``courage or wisdom`` — either pole can seat."""
    return bool(re.search(r"\b(?:and|or|&)\b", query or "", flags=re.I))


def _liberty_metonym_seat(spans: list[str], hay: str) -> bool:
    """``freedom`` / ``liberty`` alone can seat a free-* frozen Ask (no speech)."""
    if "free" not in {s.lower() for s in spans}:
        return False
    return any(
        re.search(rf"(?<![a-z0-9]){re.escape(form)}(?![a-z0-9])", hay)
        for form in ("freedom", "freedoms", "freely", "liberty", "liberties")
    )


def lone_word_drift(query: str, text: str) -> bool:
    """True when a multi-word Ask meets this line only through one of its words.

    The line lacks the whole phrase but carries a token built on a single
    span (grand -> grandsires, grandeur; free speech -> Iliad "speech").
    That is the word's drift, not the idiom. Adjacent phrase, both stems
    (composed), rare-pole hyphen Motif (paper-credit), liberty metonym
    (freedom / liberty), or a coordinated Motif pole are not drift.
    """
    spans = content_keyword_spans(query)
    if len(spans) < 2:
        return False
    hay = clean_display_text(text).lower()
    if not hay:
        return False
    # Full idiom — never drift. Do not use bare lexical_match_score here:
    # a common-word hyphen (free-born) used to score 1.0 and skip this filter.
    # Person Motifs: composed-anywhere stems are not the name (Sir Thomas + more).
    if _adjacent_phrase_hit(query, hay) or (
        not query_is_person_motif(query)
        and all_content_stems_present(query, text)
    ):
        return False
    if phrase_named_by_hyphen_compound(query, text):
        return False
    if _liberty_metonym_seat(spans, hay):
        return False
    hay_compact = re.sub(r"[^a-z0-9]", "", hay)
    hay_folded = re.sub(r"[\s\-]+", "-", hay)
    if _coordinated_phrase_ask(query) and any(
        _composed_span_present(span, hay, hay_compact, hay_folded) for span in spans
    ):
        return False
    stems = [sp.lower()[:5] for sp in spans if len(sp) >= 4]
    tokens = re.findall(r"[a-z]+", hay)
    return any(tok.startswith(st) for tok in tokens for st in stems)


def _span_lexical_hit(
    span: str, hay: str, hay_compact: str, hay_folded: str, *, kin_ok: bool = True
) -> float:
    """Best score for one anchor span in text (0..1). Whole-token only.

    ``kin_ok=False`` (a span of a multi-word Ask) ignores a hyphen head whose
    only compounds are kinship words.
    """
    best = 0.0
    forms = _english_inflection_variants(span) if "-" not in span else [span]
    if "-" not in span:
        hyp = closed_to_hyphen_form(span)
        if hyp:
            forms = list(forms) + [hyp]
    for form in forms:
        compact = form.replace("-", "")
        spaced = form.replace("-", " ")
        # Whole-token regex cannot hit unless the letters are already present.
        form_l = form.lower()
        token_hit = form_l in hay and bool(_token_rx(form).search(hay))
        hyphen_head = form_l in hay and bool(_hyphen_head_rx(form).search(hay))
        if hyphen_head and not kin_ok and not token_hit:
            kin, other = _kin_compound_forms(form, hay)
            hyphen_head = other or not kin
        if token_hit or hyphen_head:
            return 1.0
        if "-" in span or "-" in form:
            spaced_hit = spaced.lower() in hay and bool(_token_rx(spaced).search(hay))
            compact_hit = bool(
                len(compact) >= 6
                and compact.lower() in hay_compact
                and _token_rx(compact).search(hay_compact)
            )
            if spaced_hit or compact_hit:
                best = max(best, 1.0 if form == span else 0.92)
    if best >= 0.92:
        return float(best)
    parts = [p for p in span.split("-") if p]
    if len(parts) >= 2:
        hit_compounds = 0
        compounds = [f"{parts[i]}-{parts[i + 1]}" for i in range(len(parts) - 1)]
        for comp in compounds:
            spaced_comp = comp.replace("-", " ")
            if (
                (comp in hay_folded and _token_rx(comp).search(hay_folded))
                or (spaced_comp in hay and _token_rx(spaced_comp).search(hay))
            ):
                hit_compounds += 1
        if compounds:
            best = max(best, 0.45 * (hit_compounds / len(compounds)))
    return float(min(1.0, best))


def _hyphen_head_on_hay(span: str, hay: str) -> bool:
    """Hyphen-head check against already cleaned, lowercased text."""
    if not span or not hay:
        return False
    forms = _english_inflection_variants(span) if "-" not in span else [span.lower()]
    for form in forms:
        if form in hay and _hyphen_head_rx(form).search(hay):
            kin, other = _kin_compound_forms(form, hay)
            if kin and not other:
                continue
            return True
    return False


def query_span_is_hyphen_head(span: str, text: str) -> bool:
    """True when ``span`` is the first element of a hyphenated compound in ``text``.

    ``paper`` in ``paper-credit``. A lone ``paper`` with no hyphen is not.
    """
    hay = clean_display_text(text).lower()
    return _hyphen_head_on_hay(span, hay)


def _adjacent_phrase_hit(query: str, hay: str) -> bool:
    """True when the two content words sit next to each other (space or hyphen)."""
    spans = content_keyword_spans(query)
    if len(spans) < 2:
        return False
    forms_a = (
        _english_inflection_variants(spans[0]) if "-" not in spans[0] else [spans[0]]
    )
    forms_b = (
        _english_inflection_variants(spans[1]) if "-" not in spans[1] else [spans[1]]
    )
    for a in forms_a:
        for b in forms_b:
            if re.search(
                rf"(?<![a-z0-9]){re.escape(a)}[\s\-]+{re.escape(b)}(?![a-z0-9])",
                hay,
            ):
                return True
    return False


def phrase_named_by_hyphen_compound(query: str, text: str) -> bool:
    """True when a two-word prompt is written as a hyphen compound of its Motif pole.

    ``paper money`` / ``Blest paper-credit!`` — the archive names the *rarer*
    Motif word as the head of a compound. ``free speech`` / ``free-born`` is
    not that: ``free`` is the common word, so a free-* hyphen is not the
    idiom. ``brazen head`` / ``head-ache`` is not: a later prompt word as a
    hyphen head is a different compound.

    Person Motifs (``Thomas More``): never lock on forename-hyphen-anything
    (``Thomas-a-Kempis``). Only the literal ``thomas-more`` compound (or the
    adjacent phrase) counts.
    """
    spans = content_keyword_spans(query)
    if len(spans) < 2:
        return False
    hay = clean_display_text(text).lower()
    if _adjacent_phrase_hit(query, hay):
        return True
    if query_is_person_motif(query):
        a, b = spans[0], spans[1]
        return bool(
            re.search(
                rf"(?<![a-z0-9]){re.escape(a)}-{re.escape(b)}(?![a-z0-9])", hay
            )
            or re.search(
                rf"(?<![a-z0-9]){re.escape(b)}-{re.escape(a)}(?![a-z0-9])", hay
            )
        )
    # Only the distinctive Motif span may lock as a hyphen head. Common-word
    # heads (free-born for free speech) are single-word drift, not Motif.
    pole = rare_motif_pole(spans) or spans[0]
    return query_span_is_hyphen_head(pole, text)


_LEXICAL_SCORE_CACHE: dict[tuple[str, str], float] = {}
_LEXICAL_SCORE_CACHE_MAX = 40000


def _lexical_lock_possible(query: str, text: str) -> bool:
    """False only when no Motif form is even a substring, so lock cannot reach 0.5.

    Fetch still runs the full scorer whenever a form might be present. A miss
    here cannot drop a row the scorer would keep.
    """
    spans = lexical_anchor_spans(query)
    if not spans:
        return False
    hay = clean_display_text(text).lower()
    if not hay:
        return False
    hay_compact = re.sub(r"[^a-z0-9]", "", hay)
    forms: list[str] = []
    for span in spans:
        forms.append(span)
        if "-" not in span:
            forms.extend(_english_inflection_variants(span))
            hyp = closed_to_hyphen_form(span)
            if hyp:
                forms.append(hyp)
        else:
            forms.extend(p for p in span.split("-") if p)
    for form in forms:
        raw = (form or "").lower().strip()
        if len(raw) < 2:
            continue
        if raw in hay:
            return True
        spaced = raw.replace("-", " ")
        if spaced != raw and spaced in hay:
            return True
        compact = re.sub(r"[^a-z0-9]", "", raw)
        if len(compact) >= 6 and compact in hay_compact:
            return True
    return False


def lexical_match_score(query: str, text: str) -> float:
    key = (query or "", text or "")
    cached = _LEXICAL_SCORE_CACHE.get(key)
    if cached is not None:
        return cached
    score = _lexical_match_score_uncached(query, text)
    if len(_LEXICAL_SCORE_CACHE) >= _LEXICAL_SCORE_CACHE_MAX:
        _LEXICAL_SCORE_CACHE.clear()
    _LEXICAL_SCORE_CACHE[key] = score
    return score


def _lexical_match_score_uncached(query: str, text: str) -> float:
    """
    Lexical Motif *lock* score (whole-token; never bare substring).

    One content span: 1.0 if that token (or inflection) is on the line.
    Two+ content spans (\"tribal horde\"), or one long hyphenated Motif
    split into halves: 1.0 only if the words sit together (or a hyphen
    compound of the first word, ``paper-credit``). Otherwise a partial
    fraction capped below 0.5 so tribe-alone / head-ache cannot wipe
    Sense SLM (gte-small) neighbors for the full Motif. Claim/inject use
    ``content_stem_match_score`` instead when the Motif is multi-word.
    """
    spans = lexical_anchor_spans(query)
    if not spans:
        return 0.0
    hay = clean_display_text(text).lower()
    hay_compact = re.sub(r"[^a-z0-9]", "", hay)
    hay_folded = re.sub(r"[\s\-]+", "-", hay)
    content = content_keyword_spans(query)
    motif_parts = _hyphen_motif_parts(content)

    per = [
        _span_lexical_hit(
            span, hay, hay_compact, hay_folded, kin_ok=len(spans) == 1 and not motif_parts
        )
        for span in spans
    ]
    if len(per) == 1 and not motif_parts:
        return float(per[0])
    if len(per) == 1 and motif_parts:
        # Full hyphenated / spaced / compact form still locks at 1.0.
        if per[0] >= 0.92:
            return float(per[0])
        # Same two-word Motif rules as a spaced Ask: adjacent halves, or a
        # hyphen compound headed by the first half.
        if _adjacent_parts_hit(motif_parts, hay) or _hyphen_head_on_hay(
            motif_parts[0], hay
        ):
            return 1.0
        part_hits = [
            _span_lexical_hit(p, hay, hay_compact, hay_folded, kin_ok=False)
            for p in motif_parts
        ]
        matched = sum(1 for s in part_hits if s >= 0.92)
        if matched == 0:
            return float(max(part_hits) if part_hits else 0.0)
        return float(0.25 * (matched / len(part_hits)))
    if _adjacent_phrase_hit(query, hay) or phrase_named_by_hyphen_compound(
        query, text
    ):
        return 1.0
    matched = sum(1 for s in per if s >= 0.92)
    if matched == 0:
        return float(max(per) if per else 0.0)
    # Partial (1 of 2, …) — below inject/lock threshold (0.5).
    return float(0.25 * (matched / len(per)))


def _adjacent_parts_hit(parts: List[str], hay: str) -> bool:
    """True when two Motif halves sit next to each other (space or hyphen)."""
    if len(parts) < 2:
        return False
    forms_a = (
        _english_inflection_variants(parts[0]) if "-" not in parts[0] else [parts[0]]
    )
    forms_b = (
        _english_inflection_variants(parts[1]) if "-" not in parts[1] else [parts[1]]
    )
    for a in forms_a:
        for b in forms_b:
            if re.search(
                rf"(?<![a-z0-9]){re.escape(a)}[\s\-]+{re.escape(b)}(?![a-z0-9])",
                hay,
            ):
                return True
    return False


def content_stem_match_score(query: str, text: str) -> float:
    """Best single content-span hit (inflection OK). Multi-word Motif claim fuel."""
    spans = content_keyword_spans(query)
    if not spans:
        return 0.0
    hay = clean_display_text(text).lower()
    hay_compact = re.sub(r"[^a-z0-9]", "", hay)
    hay_folded = re.sub(r"[\s\-]+", "-", hay)
    return float(
        max(
            (
                _span_lexical_hit(
                    span, hay, hay_compact, hay_folded, kin_ok=len(spans) == 1
                )
                for span in spans
            ),
            default=0.0,
        )
    )


def rare_motif_pole(spans: List[str]) -> str:
    """Rarer / longer content span — Motif anchor for composed multi-word Asks."""
    cleaned = [s for s in (spans or []) if s]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return cleaned[0]

    def rarity_key(span: str) -> tuple:
        freq = 10**9
        try:
            from training.period_vocab import ecco_freq

            freq = int(ecco_freq(span) or 0) or 10**9
        except Exception:
            freq = 10**9
        return (freq, -len(span), span)

    return min(cleaned, key=rarity_key)


# Cross-forms for Motif composed seats (speech↔speak). Not full WordNet —
# just the pairs Augustan Motif Asks miss through inflection alone.
_COMPOSED_SPAN_ALIASES: dict[str, tuple[str, ...]] = {
    "speech": ("speak", "speaks", "speaking", "spoken", "speaker"),
    "speak": ("speech", "speeches"),
    "free": ("freedom", "freedoms", "freely", "liberty", "liberties"),
}


def _composed_span_present(
    span: str, hay: str, hay_compact: str, hay_folded: str
) -> bool:
    """Whole-token Motif span, alias (speech↔speak), or extension (free→freedom).

    Stem length ≥ 4 and +3 letters blocks man→manner while allowing free→freedom.
    """
    if _span_lexical_hit(span, hay, hay_compact, hay_folded, kin_ok=False) >= 0.92:
        return True
    s = (span or "").lower()
    for alias in _COMPOSED_SPAN_ALIASES.get(s, ()):
        if _span_lexical_hit(alias, hay, hay_compact, hay_folded, kin_ok=False) >= 0.92:
            return True
    if len(s) < 4:
        return False
    return any(
        tok.startswith(s) and len(tok) >= len(s) + 3
        for tok in re.findall(r"[a-z]+", hay)
    )


def all_content_stems_present(query: str, text: str) -> bool:
    """True when every multi-word Motif stem appears on the line (any order/distance).

    Adjacent phrase lock stays stricter (``lexical_match_score`` 1.0). This is the
    composed-notion admit: ``leaden … age`` without requiring collocation, while
    ``tribal`` alone still fails ``tribal horde``. ``freedom of speech`` seats
    ``free speech`` via free→freedom.
    """
    spans = content_keyword_spans(query)
    if len(spans) < 2:
        return False
    hay = clean_display_text(text).lower()
    hay_compact = re.sub(r"[^a-z0-9]", "", hay)
    hay_folded = re.sub(r"[\s\-]+", "-", hay)
    return all(
        _composed_span_present(span, hay, hay_compact, hay_folded) for span in spans
    )


def ask_surface_on_line(ask: str, text: str) -> bool:
    """True when the Ask's own content spans (light plural only) appear on the line.

    Does **not** count morphology bridges (-ibility→-ible, -ability→-able).
    Used to tell Peachum-class surface exact (soft) from Motif-inflection exact.
    """
    spans = content_keyword_spans(ask)
    if not spans:
        return False
    hay = clean_display_text(text or "").lower()
    if not hay:
        return False
    for span in spans:
        s = (span or "").lower().strip()
        if len(s) < 3 or "-" in s:
            if s and re.search(rf"(?<![a-z0-9]){re.escape(s)}(?![a-z0-9])", hay):
                return True
            continue
        forms = [s]
        if not s.endswith("s"):
            forms.append(s + "s")
        elif s.endswith("ies") and len(s) > 4:
            forms.append(s[:-3] + "y")
        elif s.endswith("s") and not s.endswith("ss") and len(s) > 4:
            forms.append(s[:-1])
        for form in forms:
            if re.search(rf"(?<![a-z0-9]){re.escape(form)}(?![a-z0-9])", hay):
                return True
    return False


def matched_content_stem(query: str, text: str) -> str:
    """First content span (or inflection) that is whole-token on the line."""
    spans = content_keyword_spans(query)
    if not spans:
        return ""
    hay = clean_display_text(text).lower()
    hay_compact = re.sub(r"[^a-z0-9]", "", hay)
    hay_folded = re.sub(r"[\s\-]+", "-", hay)
    for span in spans:
        if _span_lexical_hit(span, hay, hay_compact, hay_folded) >= 0.92:
            # Prefer the surface form actually on the line when an inflection hit.
            forms = _english_inflection_variants(span) if "-" not in span else [span]
            for form in forms:
                if re.search(rf"(?<![a-z0-9]){re.escape(form)}(?![a-z0-9])", hay) or re.search(
                    rf"(?<![a-z0-9]){re.escape(form)}(?=-)", hay
                ):
                    return form
            return span
    return ""


def motif_query_embeddings(query: str, query_embedding=None):
    """Ask vector plus Motif-form / content-token vectors for ranking.

    Multi-word: phrase + each content token (\"tribal horde\" → tribe lines).
    One-word morphology: Ask + inflection Motifs (intelligibility → intelligible)
    so Motif-exact prose is not scored only against the abstract noun while the
    line writes the adjective — that left Memoirs/Tub/Gulliver stuck ~0.23.
    """
    import torch

    q = (query or "").strip()
    if not q:
        return torch.empty(0)
    vecs = [query_embedding if query_embedding is not None else embed_text(q)]
    seen = {q.lower()}
    content = content_keyword_spans(q)
    if len(content) >= 2:
        for span in content:
            key = span.lower()
            if key in seen:
                continue
            seen.add(key)
            vecs.append(embed_text(span))
    elif len(content) == 1:
        # Inflection Motifs only — not every ILIKE pattern (avoids junk plurals
        # dominating embeds). Cap so Ask search stays snappy.
        for form in _english_inflection_variants(content[0])[:6]:
            key = form.lower()
            if key in seen:
                continue
            seen.add(key)
            vecs.append(embed_text(form))
        hyp = closed_to_hyphen_form(content[0])
        if hyp and hyp.lower() not in seen:
            seen.add(hyp.lower())
            vecs.append(embed_text(hyp))
    return torch.stack(vecs)


def max_motif_cosine(query_vecs, row_embeddings):
    """Row-wise max cosine against Ask phrase and content-token vectors."""
    import torch
    import torch.nn.functional as F

    if query_vecs is None or getattr(query_vecs, "numel", lambda: 0)() == 0:
        return None
    if query_vecs.ndim == 1:
        query_vecs = query_vecs.unsqueeze(0)
    # [k, n]
    import ml

    sims = ml.cosine_similarity(
        query_vecs.unsqueeze(1), row_embeddings.unsqueeze(0), dim=2
    )
    return sims.max(dim=0).values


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
    ("poem_annotation_nodes", "text"),
    ("short_general_nodes", "text"),
    ("chapter_prose_nodes", "text"),
    ("general_nodes", "text"),
]


def _multiword_lexical_sql(
    text_field: str, query: str, params: Dict[str, Any]
) -> tuple[str, str]:
    """Phrase first, then first-word hyphen, then both tokens — never OR %head%."""
    spans = content_keyword_spans(query)
    col = f"CAST({text_field} AS TEXT)"
    clauses: List[str] = []
    params["ph"] = f"%{' '.join(spans)}%"
    params["jh"] = f"%{'-'.join(spans)}%"
    clauses.append(f"{col} ILIKE :ph")
    clauses.append(f"{col} ILIKE :jh")
    head = spans[0]
    has_head_hyphen = "-" not in head and len(head) >= 4
    if has_head_hyphen:
        params["hd"] = f"%{head}-%"
        clauses.append(f"{col} ILIKE :hd")
    and_parts: List[str] = []
    for i, span in enumerate(spans):
        forms = _english_inflection_variants(span) if "-" not in span else [span]
        ors = []
        for j, form in enumerate(forms):
            key = f"t{i}_{j}"
            params[key] = f"%{form}%"
            ors.append(f"{col} ILIKE :{key}")
        and_parts.append("(" + " OR ".join(ors) + ")")
    if and_parts:
        clauses.append("(" + " AND ".join(and_parts) + ")")
    where = "(" + " OR ".join(clauses) + ")"
    if has_head_hyphen:
        order = (
            f"(CASE WHEN {col} ILIKE :ph OR {col} ILIKE :jh THEN 0 "
            f"WHEN {col} ILIKE :hd THEN 1 ELSE 2 END), id"
        )
    else:
        order = (
            f"(CASE WHEN {col} ILIKE :ph OR {col} ILIKE :jh THEN 0 ELSE 1 END), id"
        )
    return where, order


def fetch_lexical_hits(
    db: Session,
    query: str,
    sources: Optional[List[str]] = None,
    works: Optional[List[str]] = None,
    categories: Optional[List[str]] = None,
    limit_per_table: int = 80,
    max_total: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Pull rows that actually contain the query's distinctive names/tokens."""
    import literary_works

    # Inflection peels + word-boundary SQL (not bare %stem% substring flood).
    patterns = lexical_fetch_patterns(query)
    if not patterns:
        return []
    spans = content_keyword_spans(query)
    # Cap per-table harder when many OR patterns (still no Ask hardcode).
    lim = int(limit_per_table)
    if len(patterns) >= 4:
        lim = min(lim, 40)
    stop_at = int(max_total) if max_total and max_total > 0 else None

    hits: List[Dict[str, Any]] = []
    for table_name, text_field in SOUND_TEXT_TABLES:
        if stop_at is not None and len(hits) >= stop_at:
            break
        filters = [f"{text_field} IS NOT NULL"]
        params: Dict[str, Any] = {}
        if len(spans) >= 2:
            where, order = _multiword_lexical_sql(text_field, query, params)
            filters.append(where)
        else:
            # Word-boundary match for whole Motif tokens — ILIKE %able% also
            # hits unaccountable and hung Motif inject. Hyphen heads stay ILIKE.
            like_clauses = []
            for i, pat in enumerate(patterns):
                key = f"p{i}"
                raw_pat = (pat or "").strip()
                if raw_pat.endswith("-") and " " not in raw_pat:
                    like_clauses.append(
                        f"CAST({text_field} AS TEXT) ILIKE :{key}"
                    )
                    params[key] = f"%{raw_pat}%"
                else:
                    # POSIX word boundaries (Postgres); case-insensitive.
                    like_clauses.append(
                        f"CAST({text_field} AS TEXT) ~* :{key}"
                    )
                    params[key] = (
                        r"[[:<:]]" + re.escape(raw_pat) + r"[[:>:]]"
                    )
            filters.append("(" + " OR ".join(like_clauses) + ")")
            hyphen_pats = [p for p in patterns if p.endswith("-") and " " not in p]
            order = "id"
            if hyphen_pats:
                cases = " OR ".join(
                    f"CAST({text_field} AS TEXT) ILIKE :h{i}"
                    for i in range(len(hyphen_pats))
                )
                for i, pat in enumerate(hyphen_pats):
                    params[f"h{i}"] = f"%{pat}%"
                order = f"(CASE WHEN {cases} THEN 0 ELSE 1 END), id"

        scope_clause, scope_params = literary_works.build_scope_filter(sources, works)
        if scope_clause:
            filters.append(scope_clause)
            params.update(scope_params)
        elif categories:
            filters.append("category = ANY(:categories)")
            params["categories"] = categories

        # general_nodes has no scansion columns. Selecting them aborts the
        # transaction; a contrary probe reuses this session, so the next
        # query would die with InFailedSqlTransaction.
        scansion = ""
        if table_name in TABLES_WITH_SYLLABLES:
            scansion = ", meter, syllable_count, stress_notation"
        sql = f"""
            SELECT id, source, category, {text_field} AS text{scansion}
            FROM {table_name}
            WHERE {" AND ".join(filters)}
            ORDER BY {order}
            LIMIT :lim
        """
        params["lim"] = lim
        rows = None
        # In-memory Motif lexical only for real SQLAlchemy sessions. Fake /
        # stub db objects (unit tests) must take the SQL path so a failed
        # table still rollbacks and the next table can run.
        try:
            from sqlalchemy.orm import Session as _SaSession
        except Exception:  # pragma: no cover
            _SaSession = ()  # type: ignore[misc, assignment]
        if (
            not sources
            and not works
            and not categories
            and isinstance(db, _SaSession)
        ):
            cached_rows = _lexical_cached_table_rows(
                db, table_name, text_field, query, patterns, spans, lim
            )
            if cached_rows is not None:
                rows = cached_rows
        if rows is None:
            try:
                rows = db.execute(text(sql), params).fetchall()
            except Exception:
                # Preserve session hygiene: a meter/abort on one table must
                # not leave InFailedSqlTransaction for the next table.
                try:
                    db.rollback()
                except Exception:
                    pass
                continue
        for row in rows:
            row_map = row._mapping if hasattr(row, "_mapping") else row
            if is_excluded_sense_category(row_map.get("category") or ""):
                continue
            text_content = clean_display_text(row_map["text"] or "")
            if not text_content:
                continue
            # Line-broken primary prose (Rape dedicatory, Bathos notes) scrapes
            # without a stop — Motif still lives on the shard. Stitch to a
            # sentence instead of dropping the work. Skip stitch under Motif
            # inject max_total — expand_to_period × flood rows hung Similar.
            if is_prose_fragment_or_heading(row_map["text"], table_name):
                if (
                    table_name not in _PROSE_TABLES
                    or not _lexical_lock_possible(query, text_content)
                    or lexical_match_score(query, text_content) < 0.5
                ):
                    continue
                if stop_at is None:
                    stitched = expand_to_period(
                        db,
                        table_name,
                        int(row_map["id"]),
                        str(row_map["source"] or ""),
                        row_map.get("category"),
                        text_content,
                        max_extra_lines=8,
                        max_chars=1200,
                    )
                    text_content = clean_display_text(stitched or "")
                    if not text_content or is_prose_fragment_or_heading(
                        text_content, table_name
                    ):
                        continue
                # Inject path: keep the shard; enrich stitches display later.
            # ILIKE %cat% also hits catch — require a real lexical score.
            # Multi-word Motifs: only the full AND Motif (every stem) injects /
            # crowns 1.00 — tribe-alone must not latch \"tribal horde\".
            if (
                not _lexical_lock_possible(query, text_content)
                or lexical_match_score(query, text_content) < 0.5
            ):
                continue
            # Motif sentence, not chapter swamp. DNB alias / Motif inject both
            # consume this path — shipping the blob made Utopia→Thomas More
            # show the Brutus swamp while claiming exact.
            locked = motif_lock_span(
                text_content,
                query,
                table=table_name,
                category=row_map.get("category"),
            )
            if locked and lexical_match_score(query, locked) >= 0.5:
                text_content = locked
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
            if stop_at is not None and len(hits) >= stop_at:
                break
    return hits


def rank_by_relation(
    results: List[Dict[str, Any]],
    relation: str = "similar",
    limit: int = 20,
    score_key: str = "similarity",
) -> List[Dict[str, Any]]:
    """Rank cosine scores: similar (high), opposite (low), orthogonal (near 0).

    Bound the sort — ``reserve_verse_hits`` used to pass ``len(results)`` and
    sort the whole corpus for opposite (no Sense floor). That hung
    ``POST /scriblerus/search`` and Next rewrote the stall as HTTP 500.
    """
    import heapq

    rel = (relation or "similar").lower()
    if limit <= 0 or not results:
        return []
    n = max(1, int(limit))
    # Prefer linear-time select when the pool dwarfs the desk.
    if len(results) > max(n * 4, 256):
        if rel == "opposite":
            return heapq.nsmallest(n, results, key=lambda x: float(x.get(score_key) or 0))
        if rel == "orthogonal":
            return heapq.nsmallest(
                n, results, key=lambda x: abs(float(x.get(score_key) or 0))
            )
        return heapq.nlargest(n, results, key=lambda x: float(x.get(score_key) or 0))
    ranked = list(results)
    if rel == "opposite":
        ranked.sort(key=lambda x: float(x.get(score_key) or 0))
    elif rel == "orthogonal":
        ranked.sort(key=lambda x: abs(float(x.get(score_key) or 0)))
    else:
        ranked.sort(key=lambda x: float(x.get(score_key) or 0), reverse=True)
    return ranked[:n]


def diversify_by_source(
    results: List[Dict[str, Any]],
    limit: int,
    *,
    max_share: float = 0.35,
    min_cap: int = 2,
) -> List[Dict[str, Any]]:
    """
    Soft fairness after score ranking — keep large sources (Iliad) in, prevent
    them from owning the desk.

    1. First seat: best hit from each distinct ``source`` (score order).
    2. Fill remaining slots by score, capping any one source at
       ``max(min_cap, round(limit * max_share))``.
    3. If still short, spill deferred hits by score (Iliad can return here).
    """
    if not results or limit <= 0:
        return list(results[: max(0, limit)])
    cap = max(min_cap, int(round(limit * max_share)))
    out: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    deferred: List[Dict[str, Any]] = []
    seen_first: set[str] = set()

    # Round 1 — one best line per source so Dunciad / EoM are not buried.
    # Skip a second source when the text is the same poem under another
    # imprint (Universal Prayer in Essay on Man 1751 vs Elwin).
    for r in results:
        src = str(r.get("source") or "") or "_unknown"
        if src in seen_first:
            continue
        if any(results_overlap(r, seated) for seated in out):
            continue
        seen_first.add(src)
        out.append(r)
        counts[src] = counts.get(src, 0) + 1
        if len(out) >= limit:
            return out

    taken = {(r.get("table"), r.get("id")) for r in out}
    for r in results:
        key = (r.get("table"), r.get("id"))
        if key in taken:
            continue
        if any(results_overlap(r, seated) for seated in out):
            continue
        src = str(r.get("source") or "") or "_unknown"
        if counts.get(src, 0) < cap:
            out.append(r)
            counts[src] = counts.get(src, 0) + 1
            taken.add(key)
            if len(out) >= limit:
                return out
        else:
            deferred.append(r)

    for r in deferred:
        if len(out) >= limit:
            break
        if any(results_overlap(r, seated) for seated in out):
            continue
        out.append(r)
    return out


def reserve_verse_hits(
    results: List[Dict[str, Any]],
    relation: str,
    limit: int,
) -> List[Dict[str, Any]]:
    """Keep verse in a shortlist when higher-scoring prose/notes would fill it.

    Used on Similar (Club notes + general prose) and Contrary (pole probes).
    A long Variorum remark or chapter passage can outscore a couplet that
    writes the Motif; without reserved seats the couplet never reaches the desk.
    """
    if limit <= 0 or not results:
        return []
    verse = [r for r in results if str(r.get("table") or "") in _VERSE_TABLES]
    prose = [r for r in results if str(r.get("table") or "") not in _VERSE_TABLES]
    verse_seats = min(len(verse), limit if not prose else limit // 2)
    if verse and prose and verse_seats < 1:
        verse_seats = 1
    prose_seats = max(0, limit - verse_seats)
    if len(verse) < verse_seats:
        prose_seats += verse_seats - len(verse)
        verse_seats = len(verse)
    if len(prose) < prose_seats:
        verse_seats = min(len(verse), verse_seats + (prose_seats - len(prose)))
        prose_seats = len(prose)
    seated_v = diversify_by_source(
        rank_by_relation(verse, relation, max(verse_seats * 4, verse_seats)),
        verse_seats,
    )
    seated_p = diversify_by_source(
        rank_by_relation(prose, relation, max(prose_seats * 4, prose_seats)),
        prose_seats,
    )
    out = seated_v + seated_p
    if len(out) < limit:
        taken = {(r.get("table"), r.get("id")) for r in out}
        # Bound the fill pass — never sort the full corpus (opposite flood).
        rest = [
            r
            for r in rank_by_relation(list(results), relation, max(limit * 4, limit))
            if (r.get("table"), r.get("id")) not in taken
        ]
        out.extend(rest[: limit - len(out)])
    return out[:limit]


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
    """How many rows already have gte-small (Sense SLM) FLOAT[] vectors in Postgres."""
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


def _sense_similarities(query_embedding, motif_vecs, row_embeddings):
    if motif_vecs is not None and getattr(motif_vecs, "shape", (0,))[0] > 1:
        similarities = max_motif_cosine(motif_vecs, row_embeddings)
    else:
        similarities = None
    if similarities is None:
        import ml

        similarities = ml.cosine_similarity(
            query_embedding.unsqueeze(0), row_embeddings
        )
    return similarities


def _sense_similarities_full(query_embedding, motif_vecs, matrix) -> List[float]:
    """``_sense_similarities`` over a whole cached table, motif path chunked.

    Per-row cosines do not depend on which other rows share the call, so this
    equals the 2048-row SQL batches exactly; chunking only bounds the
    k × rows × dim motif broadcast.
    """
    if motif_vecs is not None and getattr(motif_vecs, "shape", (0,))[0] > 1:
        out: List[float] = []
        for start in range(0, matrix.shape[0], _MOTIF_COSINE_CHUNK):
            part = max_motif_cosine(
                motif_vecs, matrix[start:start + _MOTIF_COSINE_CHUNK]
            )
            if part is None:
                break
            out.extend(part.tolist())
        else:
            return out
    return _sense_similarities(query_embedding, None, matrix).tolist()


def _sql_sense_pages(
    db: Session,
    table: str,
    text_col: str,
    is_jsonb: bool,
    where_clause: str,
    params: dict,
    *,
    opposite_scan: bool,
    max_syllables: Optional[int],
    query_embedding,
    motif_vecs,
):
    """Yield ``(sim_list, kept_rows)`` per 2048-row SQL page."""
    import torch

    has_syllables = table in TABLES_WITH_SYLLABLES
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

            emb = row_map['embedding']
            if not emb:
                continue

            raw_text = row_map['txt']
            # Opposite/orthogonal: cosine first, then clean only the
            # shortlist. Regex-cleaning every corpus row made desk
            # ``POST /search`` hang until Next rewrote it as 500.
            if opposite_scan:
                embeddings.append(emb)
                kept_rows.append((row_map, raw_text, category))
                continue

            extracted = extract_text_from_row(
                {'text': raw_text} if is_jsonb else {'line': raw_text}
            )
            text_content = clean_display_text(extracted)
            if not is_searchable_sense_text(
                text_content, table=table, category=category
            ):
                continue
            if is_prose_fragment_or_heading(extracted, table):
                continue

            syllable_count = row_map['syllable_count'] if has_syllables else cheap_syllable_count(text_content)
            if max_syllables and syllable_count and syllable_count > max_syllables:
                continue

            embeddings.append(emb)
            kept_rows.append((row_map, text_content, syllable_count, category))

        if embeddings:
            row_embeddings = torch.tensor(embeddings, dtype=torch.float32)
            similarities = _sense_similarities(query_embedding, motif_vecs, row_embeddings)
            sim_list = similarities.tolist()
            del row_embeddings, similarities, embeddings
            yield sim_list, kept_rows

        offset += len(rows)
        if len(rows) < _VECTOR_BATCH:
            break


def _cached_sense_positions(
    db: Session, table: str, text_col: str, where_clause: str, params: dict
):
    """``(cache, positions)`` for rows matching ``where_clause``, in id order.

    Filters stay in SQL (ids only) so scope/category/syllable semantics are
    Postgres's own. Ids missing from the cache mean new rows: reload once.
    """
    cache = _sense_table_cache(db, table, text_col)
    if cache is None:
        return None
    # Unscoped Sense scans already hold every embedded row in id order.
    # Skip the per-table id round-trip; scoped filters still ask Postgres.
    if (
        not params
        and (where_clause or "").strip() == "embedding IS NOT NULL"
        and cache.ids
    ):
        return cache, list(range(len(cache.ids)))
    db_started = time.perf_counter()
    ids = db.execute(
        text(f"SELECT id FROM {table} WHERE {where_clause} ORDER BY id"), params
    ).scalars().all()
    print(
        f"[timing] db=sense_ids table={table} rows={len(ids)} "
        f"ms={int((time.perf_counter() - db_started) * 1000)}",
        flush=True,
    )
    for attempt in range(2):
        positions = [cache.pos.get(row_id) for row_id in ids]
        if all(p is not None for p in positions):
            return cache, positions
        if attempt == 0:
            cache = _sense_table_cache(db, table, text_col, reload=True)
            if cache is None:
                return None
    return None


def _cached_sense_pages(
    cache: _SenseTableCache,
    positions: List[int],
    table: str,
    is_jsonb: bool,
    *,
    opposite_scan: bool,
    max_syllables: Optional[int],
    query_embedding,
    motif_vecs,
):
    """``_sql_sense_pages`` over the cache, keeping its 2048-row page cuts.

    The opposite pool sorts and early-breaks per page, so page boundaries
    are part of the result.
    """
    sims: Optional[List[float]] = None
    for start in range(0, len(positions), _VECTOR_BATCH):
        kept_vec: List[int] = []
        kept_rows = []
        for i in positions[start:start + _VECTOR_BATCH]:
            category = cache.category[i]
            if is_excluded_sense_category(category):
                continue
            vec_row = cache.emb_row[i]
            if vec_row < 0:
                continue
            row_map = {
                'id': cache.ids[i],
                'source': cache.source[i],
                'syllable_count': cache.syllables[i],
            }
            if opposite_scan:
                kept_rows.append((row_map, cache.txt[i], category))
            else:
                info = _sense_similar_info(cache, i, table, is_jsonb)
                if not info:
                    continue
                text_content, syllable_count = info
                if max_syllables and syllable_count and syllable_count > max_syllables:
                    continue
                kept_rows.append((row_map, text_content, syllable_count, category))
            kept_vec.append(vec_row)
        if kept_rows:
            if sims is None:
                sims = _sense_similarities_full(query_embedding, motif_vecs, cache.matrix)
            yield [sims[j] for j in kept_vec], kept_rows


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
    lexical_strict: Optional[bool] = None,
    inject_lexical: Optional[bool] = None,
    lexical_limit: Optional[int] = None,
    retain: Optional[int] = None,
    candidate_cap: Optional[int] = None,
    enrich_results: bool = True,
    exclude_table: Optional[str] = None,
    exclude_id: Optional[int] = None,
    drop_near_query: bool = False,
    on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
    motif_only: bool = False,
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
        lexical_strict: None → strict for keyword/name anchors; False keeps embedding
            neighbors for synonym-seed probes; True always requires exact-text
        inject_lexical: None → inject exact-text boosts for similar Asks; False skips
            (Motif-pole antithesis probes — avoid flooding probe_sim to ~1.0 on "land")
        lexical_limit: per-table cap for that exact-text inject (default 80)
        retain: keep this many probe neighbors instead of ``limit`` (Contrary heap)
        candidate_cap: optional pool size before diversify (Contrary probes pass a
            thinner cap; default is retain*4 / limit*4 floored at CLUSTER_POOL)
        enrich_results: expand each hit to its display sentence. The Contrary
            heap turns this off and expands only the lines it keeps.
        exclude_table / exclude_id: drop this row (Sense · same seed)
        drop_near_query: drop hits that largely reprint the query text
        on_progress: optional callback with {table, offset, candidates, step, message}
        motif_only: if True, never run the Sense corpus scan — Motif/lexical
            hits only (Contrary Motif probes; avoids ~80s empty-Motif scans)
    
    Returns:
        List of search results with similarity scores, ranked by relation
    """
    import literary_works

    similar_timing = (relation or "similar").lower() == "similar"
    search_started = time.perf_counter()
    query_embedding = embed_text(query)
    # Multi-word Motif: also embed each content token so tribe lines are not
    # underscored by a weak \"tribal horde\" phrase vector alone.
    motif_vecs = motif_query_embeddings(query, query_embedding=query_embedding)
    if similar_timing:
        print(
            f"[timing] similar helper=embed_query q={query!r} "
            f"ms={int((time.perf_counter() - search_started) * 1000)}",
            flush=True,
        )
    # Contrary heap: scan a wider pool, then diversify down to ``retain``.
    # Cutting to ``retain`` by score alone lets chapter prose evict verse
    # before a poem source gets a seat.
    if candidate_cap is not None:
        candidate_cap = max(int(candidate_cap), 1)
    else:
        candidate_cap = (
            max(int(retain) * 4, CLUSTER_POOL)
            if retain
            else max(limit * 4, CLUSTER_POOL)
        )
    
    # Verse, Club footnotes (poem_annotation_nodes), and the prose the reader
    # quotes. general_nodes holds Dunciad letter / Scriblerus / Aristarchus /
    # testimonies. Misc stays out.
    tables = [
        ('poem_nodes',            'line', False),
        ('play_nodes',            'line', False),
        ('poem_annotation_nodes', 'text', False),
        ('short_general_nodes',   'text', False),
        ('chapter_prose_nodes',   'text', False),
        ('general_nodes',         'text', True),
    ]
    
    results = []
    rel_scan = (relation or "similar").lower()
    opposite_scan = rel_scan in {"opposite", "orthogonal"}
    # Opposite/orthogonal: hard-cap the Sense pool while scanning. A cosine
    # ceiling alone still keeps most of the corpus and hung the desk proxy.
    opposite_pool_limit = max(
        int(candidate_cap or OPPOSITE_SCAN_POOL),
        OPPOSITE_SCAN_POOL,
        int(limit) * 4,
    )
    step = 0

    def _ping(table: str, offset: int, *, message: str | None = None) -> None:
        nonlocal step
        if not on_progress:
            return
        # Mid-scan offset ticks are noise (only a running row count). Skip them.
        if message is None:
            return
        step += 1
        try:
            on_progress(
                {
                    "step": step,
                    "table": table,
                    "offset": offset,
                    "candidates": len(results),
                    "message": message,
                }
            )
        except Exception:
            pass

    _TABLE_LABEL = {
        "poem_nodes": "verse",
        "play_nodes": "plays",
        "poem_annotation_nodes": "notes",
        "short_general_nodes": "short prose",
        "chapter_prose_nodes": "prose",
        "general_nodes": "prose",
    }

    # Motif inject: pull exact text early so Motif ranks first. Only skip the
    # corpus scan when name_lock is on — Research passes name_lock=False and
    # still needs Sense neighbors (Motif alone is not the whole desk).
    do_inject = (
        inject_lexical
        if inject_lexical is not None
        else (relation or "similar").lower() == "similar"
    )
    multi_motif = len(content_keyword_spans(query)) >= 2
    # name_lock=False must disable wipe/early-skip. Do not OR with
    # query_is_lexical_anchor — that forced Motif-only desks on Research Asks.
    will_lock = (
        lexical_strict
        if lexical_strict is not None
        else (
            False
            if multi_motif
            else (bool(name_lock) and query_is_lexical_anchor(query))
        )
    )
    motif_injected_early = False
    motif_fetch_done = False
    if (
        do_inject
        and (relation or "similar").lower() == "similar"
        and lexical_search_patterns(query)
    ):
        _ping(
            "lexical",
            0,
            message=f"Looking up Motif text · “{(query or '').strip()[:40]}”",
        )
        before_n = len(results)
        # Collect Motif rows first; score only a shortlist. Scoring every
        # lexical hit (short-stem floods × prose × 80/table) made inject crawl
        # for minutes before the corpus scan even started.
        pre_score_cap = max(MOTIF_INJECT_CAP * 3, 48)
        raw_hits: List[Dict[str, Any]] = []
        fetch_lim = int(lexical_limit) if lexical_limit else 48
        # Stop table walk once we have a Motif shortlist — do not OR-scan every
        # SOUND_TEXT_TABLE for attribute-scale floods.
        fetch_stop = pre_score_cap * 2
        for hit in fetch_lexical_hits(
            db,
            query,
            sources,
            works,
            categories,
            limit_per_table=fetch_lim,
            max_total=fetch_stop,
        ):
            if (
                exclude_table
                and exclude_id is not None
                and hit.get("table") == exclude_table
                and int(hit.get("id") or 0) == int(exclude_id)
            ):
                continue
            if lexical_match_score(query, hit["text"]) < 0.5:
                continue
            raw_hits.append(hit)
            if len(raw_hits) >= fetch_stop:
                break
        motif_fetch_done = True
        if len(raw_hits) > pre_score_cap:
            # Prefer Ask-surface Motif, then stronger match, then diversify.
            ask_l = (query or "").strip().lower()

            def _inject_pref(h: Dict[str, Any]) -> tuple:
                t = (h.get("text") or "").lower()
                ask_on = 1 if ask_l and ask_l in t else 0
                return (ask_on, lexical_match_score(query, h.get("text") or ""))

            raw_hits.sort(key=_inject_pref, reverse=True)
            by_source: dict[str, int] = {}
            trimmed: List[Dict[str, Any]] = []
            for hit in raw_hits:
                src = str(hit.get("source") or "")
                if by_source.get(src, 0) >= max(2, pre_score_cap // 8):
                    continue
                by_source[src] = by_source.get(src, 0) + 1
                trimmed.append(hit)
                if len(trimmed) >= pre_score_cap:
                    break
            raw_hits = trimmed
        for hit in raw_hits:
            # One Motif-focus embed per hit. prose_motif_rank_cosine re-embeds
            # focus + forms + residue and made common Motifs (Island × 80 prose
            # rows) crawl for tens of seconds. Enrich unswamps the shortlist.
            raw = hit["text"]
            ask_sim = motif_inject_focus_cosine(
                query,
                raw,
                table=hit.get("table"),
                category=hit.get("category"),
                query_embedding=query_embedding,
                motif_vecs=motif_vecs,
            )
            if ask_sim is None:
                continue
            # Ship the Motif sentence, not the chapter swamp head. Otherwise
            # enrich may re-focus with a sterile Ask (Utopia) and clip before
            # the Motif while claim still reads the full blob.
            locked = motif_lock_span(
                raw,
                query,
                table=hit.get("table"),
                category=hit.get("category"),
            )
            display = (
                locked
                if locked and lexical_match_score(query, locked) >= 0.5
                else raw
            )
            is_exact = True
            results.append({
                "table": hit["table"],
                "id": hit["id"],
                "source": hit["source"],
                "category": hit["category"],
                "text": display,
                "full_text": display,
                "match_text": display,
                "similarity": ask_sim,
                "lexical_hit": True,
                "exact_match": is_exact,
                "exact_surface": ask_surface_on_line(query, display),
                "syllable_count": hit.get("syllable_count"),
            })
        if len(results) > before_n:
            motif_injected_early = True
            injected = results[before_n:]
            prior = results[:before_n]
            raw_inject_n = len(injected)
            if raw_inject_n > MOTIF_INJECT_CAP:
                injected = diversify_by_source(
                    rank_by_relation(injected, relation or "similar", len(injected)),
                    MOTIF_INJECT_CAP,
                    max_share=0.35,
                    min_cap=2,
                )
            results = prior + injected
            _search_debug(
                f"[search_literature] Motif inject: {len(injected)} exact hits"
                + (
                    f" (capped from {raw_inject_n})"
                    if raw_inject_n > len(injected)
                    else ""
                )
                + (" · lock skips corpus" if will_lock else " · corpus scan continues")
            )

    _search_debug(f"[search_literature] relation received = {relation!r}")
    # Motif-only (Contrary): never fall through to a full corpus scan when the
    # Motif string is rare (passivity) — that path was ~80s and stream timeouts.
    # Similar name_lock still skips corpus only when Motif inject already hit.
    # Also skip Sense corpus when Motif inject already seated lexical Motif —
    # otherwise sterile modern Asks (impractical→impracticable) burn ~45–300s
    # on Impudence-class embedding neighbors after Motif is already on the desk.
    motif_lex_seated = motif_injected_early and any(
        r.get("lexical_hit") or r.get("exact_match") for r in results
    )
    if motif_only or (will_lock and results) or (
        motif_lex_seated and (relation or "similar").lower() == "similar"
    ):
        tables = []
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
        table_started = time.perf_counter()
        _ping(
            table,
            0,
            message=(
                f"Scoring Sense neighbors · "
                f"{_TABLE_LABEL.get(table, table.replace('_', ' '))}"
            ),
        )

        # include_vectors needs the stored doubles, which the cache drops.
        cached = (
            None
            if include_vectors
            else _cached_sense_positions(db, table, text_col, where_clause, params)
        )
        fast_similar = (
            cached is not None
            and not opposite_scan
            and not include_vectors
        )
        if fast_similar:
            pages = []
        elif cached is not None:
            pages = _cached_sense_pages(
                cached[0],
                cached[1],
                table,
                is_jsonb,
                opposite_scan=opposite_scan,
                max_syllables=max_syllables,
                query_embedding=query_embedding,
                motif_vecs=motif_vecs,
            )
        else:
            pages = _sql_sense_pages(
                db,
                table,
                text_col,
                is_jsonb,
                where_clause,
                params,
                opposite_scan=opposite_scan,
                max_syllables=max_syllables,
                query_embedding=query_embedding,
                motif_vecs=motif_vecs,
            )

        if fast_similar:
            cache, positions = cached
            floor = (
                MIN_SENSE_SIMILARITY
                if min_similarity is None
                else float(min_similarity)
            )
            sims = _sense_similarities_full(
                query_embedding, motif_vecs, cache.matrix
            )
            pending: List[tuple[float, int, str, Any, str]] = []
            for i in positions:
                category = cache.category[i]
                if is_excluded_sense_category(category):
                    continue
                vec_row = cache.emb_row[i]
                if vec_row < 0:
                    continue
                info = _sense_similar_info(cache, i, table, is_jsonb)
                if not info:
                    continue
                text_content, syllable_count = info
                if (
                    max_syllables
                    and syllable_count
                    and syllable_count > max_syllables
                ):
                    continue
                if (
                    exclude_table
                    and exclude_id is not None
                    and table == exclude_table
                    and int(cache.ids[i]) == int(exclude_id)
                ):
                    continue
                similarity = float(sims[vec_row])
                if similarity < floor:
                    continue
                pending.append(
                    (similarity, i, text_content, syllable_count, category)
                )
            # The later reserve only ranks a bounded window. Keep that window,
            # plus any Motif row already injected, so pin can still restore it.
            rank_window = max((int(candidate_cap or 0) * 2) * 4, int(candidate_cap or 0) * 2, 1)
            if candidate_cap and len(pending) > max(rank_window * 4, 256):
                import heapq

                keep_idx = {
                    item[1]
                    for item in heapq.nlargest(
                        rank_window, pending, key=lambda item: item[0]
                    )
                }
                lexical_ids = {
                    int(r.get("id"))
                    for r in results
                    if (r.get("lexical_hit") or r.get("exact_match"))
                    and r.get("table") == table
                    and r.get("id") is not None
                }
                pending = [
                    item
                    for item in pending
                    if item[1] in keep_idx or int(cache.ids[item[1]]) in lexical_ids
                ]
            for similarity, i, text_content, syllable_count, category in pending:
                results.append(
                    {
                        "table": table,
                        "id": cache.ids[i],
                        "source": cache.source[i],
                        "category": category,
                        "text": text_content,
                        "full_text": text_content,
                        "similarity": similarity,
                        "syllable_count": syllable_count,
                    }
                )

        for sim_list, kept_rows in pages:
            if opposite_scan:
                # Rank this batch's raw cosines, then clean only the
                # seats that could enter the bounded opposite pool.
                floor = (
                    MIN_SENSE_SIMILARITY
                    if min_similarity is None
                    else float(min_similarity)
                )
                batch_cands: List[tuple[float, int]] = []
                for i, similarity in enumerate(sim_list):
                    sim = float(similarity)
                    if rel_scan == "opposite" and sim > MAX_SENSE_SIMILARITY_OPPOSITE:
                        continue
                    # Orthogonal: near-zero band; skip strong similar.
                    if rel_scan == "orthogonal" and sim >= floor:
                        continue
                    row_map = kept_rows[i][0]
                    if (
                        exclude_table
                        and exclude_id is not None
                        and table == exclude_table
                        and int(row_map["id"]) == int(exclude_id)
                    ):
                        continue
                    batch_cands.append((_opposite_rank_key(sim, rel_scan), i))
                batch_cands.sort(key=lambda x: x[0])
                for key, i in batch_cands:
                    if len(results) >= opposite_pool_limit:
                        worst = max(
                            _opposite_rank_key(
                                float(r.get("similarity") or 0), rel_scan
                            )
                            for r in results
                        )
                        if key >= worst:
                            break
                    row_map, raw_text, category = kept_rows[i]
                    similarity = float(sim_list[i])
                    extracted = extract_text_from_row(
                        {'text': raw_text} if is_jsonb else {'line': raw_text}
                    )
                    if is_prose_fragment_or_heading(extracted, table):
                        continue
                    text_content = clean_display_text(extracted)
                    if not is_searchable_sense_text(
                        text_content, table=table, category=category
                    ):
                        continue
                    syllable_count = (
                        row_map['syllable_count']
                        if has_syllables
                        else cheap_syllable_count(text_content)
                    )
                    if (
                        max_syllables
                        and syllable_count
                        and syllable_count > max_syllables
                    ):
                        continue
                    result = {
                        'table': table,
                        'id': row_map['id'],
                        'source': row_map['source'],
                        'category': category,
                        'text': text_content,
                        'full_text': text_content,
                        'similarity': similarity,
                        'syllable_count': syllable_count,
                    }
                    if include_vectors:
                        result['embedding'] = row_map['embedding']
                    _push_opposite_pool(
                        results,
                        result,
                        relation=rel_scan,
                        limit=opposite_pool_limit,
                    )
            else:
                for i, (row_map, text_content, syllable_count, category) in enumerate(kept_rows):
                    if (
                        exclude_table
                        and exclude_id is not None
                        and table == exclude_table
                        and int(row_map["id"]) == int(exclude_id)
                    ):
                        continue
                    similarity = float(sim_list[i])
                    # Motif lexical lock is applied after ranking (inject +
                    # claim stamp). Never run lexical_match_score on every
                    # corpus row here — that regex-scans ~100k lines and
                    # cooks the machine while the desk pinwheels empty.
                    # Do NOT unswamp here — per-row re-embed of long prose
                    # makes Ask search take forever. Enrich re-scores the
                    # shortlisted Motif window after ranking.
                    floor = MIN_SENSE_SIMILARITY if min_similarity is None else float(min_similarity)
                    # print("FLOOR!? ", floor)
                    if similarity < floor:
                        # print("ARE WE RETURNING EARLY?")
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

        # Trim early so results don't grow to the full corpus.
        # Score-only cuts bury verse under notes/prose and let one source
        # (Iliad) fill every seat before Gulliver is scanned. Reserve verse
        # seats, then diversify inside those pools.
        # Collapse Motif-sentence + swamp duplicates first so prose Motif
        # exacts rank on the Motif sentence — not a diluted chapter blob.
        # Opposite already kept a bounded pool during the scan.
        trim_started = time.perf_counter()
        before_trim = len(results)
        results = collapse_duplicate_row_hits(results)
        if (not opposite_scan) and len(results) > candidate_cap * 3:
            full_pool = results
            pool = full_pool
            # reserve_verse_hits only ranks this window; a larger floor pool
            # cannot change the seated rows, and Motif pins still see every hit.
            rank_window = max((int(candidate_cap) * 2) * 4, int(candidate_cap) * 2)
            if len(pool) > max(rank_window * 4, 256):
                pool = rank_by_relation(pool, relation, rank_window)
            trimmed = reserve_verse_hits(pool, relation, candidate_cap * 2)
            results = pin_lexical_motif_hits(full_pool, trimmed)
        if similar_timing:
            print(
                f"[timing] similar db_scan table={table} kept={len(results)} "
                f"before_trim={before_trim} "
                f"trim_ms={int((time.perf_counter() - trim_started) * 1000)} "
                f"ms={int((time.perf_counter() - table_started) * 1000)}",
                flush=True,
            )
        # print("oy vey 1 : ", [i for i in results])

    if similar_timing:
        print(
            f"[timing] similar helper=corpus_scan q={query!r} "
            f"ms={int((time.perf_counter() - search_started) * 1000)}",
            flush=True,
        )
    rank_started = time.perf_counter()
    
    if on_progress:
        _ping(
            "rank",
            0,
            message="Ranking Sense neighbors",
        )
    _search_debug(f"[search_literature] after per-table loop: {len(results)} results, relation={relation!r}")

    # Names and short keywords (automaton, Ebn-Hai) often miss Sense SLM (gte-small).
    # Early Motif inject already ran when do_inject — do not re-scan ILIKE
    # (even when early scored 0 — a second full-table walk doubled Similar time).
    # name_lock wipe still applies after the corpus pass when will_lock.
    if (
        not motif_injected_early
        and not motif_fetch_done
        and do_inject
        and (relation or "similar").lower() == "similar"
        and lexical_search_patterns(query)
    ):
        seen = {(r.get("table"), r.get("id")) for r in results}
        late_stop = max(MOTIF_INJECT_CAP * 2, 32)
        for hit in fetch_lexical_hits(
            db,
            query,
            sources,
            works,
            categories,
            limit_per_table=int(lexical_limit) if lexical_limit else 48,
            max_total=late_stop,
        ):
            if (
                exclude_table
                and exclude_id is not None
                and hit.get("table") == exclude_table
                and int(hit.get("id") or 0) == int(exclude_id)
            ):
                continue
            lex = lexical_match_score(query, hit["text"])
            if lex < 0.5:
                continue
            key = (hit["table"], hit["id"])
            # Lexical inject must not rewrite Ask cosine to ~1.0. That crowns
            # Motif locks as fake semantic scores and poisons hybrid ranking.
            # Score the Motif sentence (prose centrality), not the chapter blob.
            if key in seen:
                for i, r in enumerate(results):
                    if (r.get("table"), r.get("id")) == key:
                        results[i] = stamp_motif_sentence_rank(
                            r,
                            query,
                            query_embedding=query_embedding,
                            motif_vecs=motif_vecs,
                        )
                        break
                continue
            stamped = stamp_motif_sentence_rank(
                {
                    "table": hit["table"],
                    "id": hit["id"],
                    "source": hit["source"],
                    "category": hit["category"],
                    "text": hit["text"],
                    "full_text": hit["text"],
                    "syllable_count": hit.get("syllable_count"),
                },
                query,
                query_embedding=query_embedding,
                motif_vecs=motif_vecs,
            )
            if not stamped.get("exact_match"):
                continue
            seen.add(key)
            results.append(stamped)

    # Multi-word Motifs: never wipe Sense SLM (gte-small) for a partial stem latch —
    # only a true full-phrase lexical set may replace embedding neighbors.
    if will_lock and (relation or "similar").lower() == "similar":
        # Wipe embedding-only only when the *full* Motif is on the line.
        lexical_kept = [
            r for r in results
            if lexical_match_score(query, r.get("text") or "") >= 0.5
        ]
        # Keyword / name Ask: prefer exact-text (incl. plural/singular variants).
        # If the surface form misses the archive entirely, keep embedding neighbors
        # rather than returning an empty desk (plural Ask, singular only in text).
        if lexical_kept:
            results = lexical_kept
        else:
            _search_debug(
                f"[search_literature] lexical anchor {query!r}: "
                "no exact-text hits after inflection variants — keeping Sense neighbors"
            )
    if exclude_table and exclude_id is not None:
        results = [
            r
            for r in results
            if not (
                r.get("table") == exclude_table
                and int(r.get("id") or 0) == int(exclude_id)
            )
        ]
    # Motif-sentence rank before text-dedupe / verse reserve so Tub/Memoirs
    # prose exacts are not diluted or evicted by chapter-blob copies.
    results = collapse_duplicate_row_hits(results)
    deduped = dedupe_results(results)
    _search_debug(f"[##search_literature] after dedupe_results: {len(deduped)}")

    # Reserved verse half so Dunciad notes / chapter prose cannot own the desk.
    # Source diversify still runs inside each pool via reserve_verse_hits.
    pool = int(retain) if retain is not None else max(limit * 4, CLUSTER_POOL)
    if drop_near_query:
        pool = max(pool, limit * 6)
    ranked = pin_lexical_motif_hits(
        deduped, reserve_verse_hits(deduped, relation, pool)
    )
    _search_debug(
        f"[##search_literature] after rank+diversify: {len(ranked)}, "
        f"sample sources: {[r.get('source') for r in ranked[:8]]}"
    )

    # Pairwise clustering is for the desk-sized Similar list. The Contrary
    # heap is only a few dozen lines, and distinct sentences of one concept
    # must not collapse into a single card.
    clustered = ranked if retain is not None else cluster_overlapping_results(ranked)
    _search_debug(f"[##search_literature] after cluster_overlapping_results: {len(clustered)}")

    enrich_n = limit * 3 if drop_near_query else limit
    keep_n = int(retain) if retain is not None else int(limit)
    # Motif exact rows often sit at low Ask cosine (disproportioned @ 0.22).
    # Cosine top-N then drops them, period-fork invent fires, and Motif never
    # reaches Research — force lexical Motif hits into the retained head.
    head = list(clustered[:enrich_n if enrich_results else keep_n])
    if (relation or "similar").lower() == "similar" and query:
        seen_keys = {(r.get("table"), r.get("id")) for r in head}
        for r in clustered:
            key = (r.get("table"), r.get("id"))
            if key in seen_keys:
                continue
            if not (
                r.get("lexical_hit")
                or lexical_match_score(query, r.get("text") or "") >= 0.5
            ):
                continue
            head.append(r)
            seen_keys.add(key)
    if not enrich_results:
        enriched = head[: max(keep_n, len([r for r in head if r.get("lexical_hit")]))]
        # Prefer Motif exacts when still over the desk size.
        if len(enriched) > keep_n:
            lex = [r for r in enriched if r.get("lexical_hit")
                   or lexical_match_score(query, r.get("text") or "") >= 0.5]
            rest = [r for r in enriched if r not in lex]
            enriched = (lex + rest)[: max(keep_n, len(lex))]
    else:
        enriched = enrich_results_with_sentence_context(
            db, head, query=query
        )
        # Seed-line dedupe runs *before* rhyme expansion. Two Dunciad lines
        # that expand to the same couplet must collapse on display text.
        enriched = dedupe_results(enriched)
        if retain is None:
            enriched = cluster_overlapping_results(enriched)
        # After enrich, Motif exacts must still survive the desk cut.
        if len(enriched) > keep_n:
            lex = [
                r for r in enriched
                if r.get("lexical_hit")
                or lexical_match_score(query, r.get("text") or "") >= 0.5
            ]
            rest = [r for r in enriched if r not in lex]
            enriched = (lex + rest)[: max(keep_n, len(lex))]
    if drop_near_query:
        enriched = [
            r
            for r in enriched
            if text_overlap_ratio(query, r.get("text") or "") < 0.75
        ]
        enriched = enriched[:limit]
    _search_debug(f"[##search_literature] after enrich: {len(enriched)}")

    final = finalize_results(enriched, include_vectors=include_vectors)
    _search_debug(f"[##search_literature] final: {len(final)}")
    if similar_timing:
        print(
            f"[timing] similar helper=rank_cluster q={query!r} "
            f"ms={int((time.perf_counter() - rank_started) * 1000)} hits={len(final)}",
            flush=True,
        )
        print(
            f"[timing] similar helper=search_literature q={query!r} "
            f"ms={int((time.perf_counter() - search_started) * 1000)} hits={len(final)}",
            flush=True,
        )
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
