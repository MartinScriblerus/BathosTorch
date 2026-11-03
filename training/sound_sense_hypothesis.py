"""
Sound neighbors and Sense, on the verse archive.

A seed word that occurs in a poem is matched to other lines by the rhyme
pairs those poems actually write: two nearby lines in the same poem whose
last words rhyme with each other. The family of a seed is every last word
chained to that couplet by further couplets in the archive. Dictionary
neighbors of the seed word are not the family. Sense is the cosine of a
fresh MiniLM vector of the seed word against the stored line vector.
Only poem_nodes are scored. Footnotes, indexes, and the prose tables are not.

Nothing here is written into Search, Similar, or Sound matches.
"""

from __future__ import annotations

import random
import re
import threading
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable, Iterable, Optional

WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")
_FOLD = str.maketrans({"Æ": "AE", "æ": "ae", "Œ": "OE", "œ": "oe"})
_APOS = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u02bb": "'",
        "\u02bc": "'",
        "\u2032": "'",
        "\u00b4": "'",
        "\uff07": "'",
    }
)
_ANN_PREFIX = re.compile(r"(?i)^\s*(?:line\s+\d+\b|l\.\s*\d+\b|\d+\s*[.)])")
PRIMARY_CONDITION = "seed_mid_line"
RHYME_POSITION = "seed_in_rhyme_position"
DUMP_WORDS = (
    "cat",
    "apron",
    "bellows",
    "brittle",
    "compassion",
    "defied",
    "den",
    "leaning",
    "lived",
    "lover's",
    "miserable",
    "murder",
    "permit",
    "pious",
    "proved",
    "quick",
    "ranged",
    "soothes",
    "threw",
    "visions",
)

FUNCTION_WORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "of", "to", "in", "on", "at",
        "for", "by", "with", "from", "as", "is", "are", "was", "were", "be",
        "been", "that", "this", "his", "her", "its", "their", "our", "my",
        "your",
    }
)

DRAW_SEED = 18102026
CONFIRM_SEED = 18102027
CONFIRM_MOD = 5
INSPECTION_SEED = "cat"
INSPECTION_K = 20
NEIGHBOR_K = 10
PER_END_WORD = 2
PER_BAND = 12
N_SHUFFLE = 20
E4_SHUFFLES = 500
PERCENTILE_RULE = (
    "Co-primary with the cosine gap, declared before this run's cosines are read. "
    "For a scored line, the percentile is the share of exploratory verse lines with a vector "
    "and without the seed's lemma whose cosine to the seed is strictly below that line, "
    "plus half the share tied with it, on a 0 to 100 scale. "
    "The seed's percentile is the weighted mean of its scored lines. "
    "A repeated end-word pair keeps its occurrence count as the weight, split across the lines drawn for that pair. "
    "The reported percentile is the unweighted mean of the seed percentiles. "
    "A seed enters when the draw has at least 5 scored lines with vectors. "
    "No pass bar is set on the percentile."
)
N_SIGN = 5000
N_BOOT = 2000
MIN_COUNT = 8
MIN_CLASS = 10
MIN_SEED_COUPLETS = 3
MAX_SEED_COUPLETS = 30
PER_COUPLET_PARTNERS = 2
N_LINE_DRAWS = 5
MIN_N = 300
MAX_CLASS = 40
MAX_NEIGHBOR_SET = NEIGHBOR_K
MIN_KEPT = 5
MIN_POEM_POOL = 5
MIN_POEM_SEEDS = 8
MIN_SHUFFLE_SEEDS = 8
P_BAR = 0.01
D_BAR = 0.2
LENGTH_SLACK = 0.15
LENGTH_FLOOR = 12
NOT_VERSE = ("ftn", "index", "remark")
NOT_SCORED_TABLES = (
    "chapter_prose_nodes",
    "play_nodes",
    "general_nodes",
    "short_general_nodes",
    "misc_rows",
    "poem_annotation_nodes",
)

ScoreFn = Callable[[str, str], float]


@dataclass
class LineRec:
    i: int
    id: int
    source: str
    category: str
    book: Optional[int]
    line_number: Optional[int]
    text: str
    end_word: str
    rhyme: Optional[str]
    group: int
    pos: int
    n_chars: int
    tokens: frozenset[str]


@dataclass
class VerseIndex:
    lines: list[LineRec]
    groups: list[list[int]]
    rhyme_of: dict[str, list[int]]
    end_rhyme: dict[str, str]
    counts: Counter[str]
    rhyme_fn: Callable[[str], Optional[str]]
    partner: dict[int, int] = field(default_factory=dict)
    family_root: dict[str, str] = field(default_factory=dict)
    census: dict[str, Any] = field(default_factory=dict)
    end_counts: Counter[str] = field(default_factory=Counter)
    dropped_latin: int = 0
    dropped_annotation: int = 0
    latin_sample: list[dict[str, Any]] = field(default_factory=list)
    pair_count: dict[str, Counter[str]] = field(default_factory=dict)
    lines_by_end: dict[str, list[int]] = field(default_factory=dict)
    couplet_hits: Counter[str] = field(default_factory=Counter)
    couplets: list[tuple[int, int]] = field(default_factory=list)
    n_skipped: int = 0
    short_end_before: int = 0
    short_end_after: int = 0


@dataclass
class SeedJob:
    word: str
    band: str
    count: int
    rhyme: str
    roots: tuple[str, ...]
    excluded_n: int
    class_size: int
    kept: list[int] = field(default_factory=list)
    loose: list[int] = field(default_factory=list)
    poem: list[int] = field(default_factory=list)
    poem_books: int = 0
    kept_open: list[int] = field(default_factory=list)
    loose_open: list[int] = field(default_factory=list)
    thin_chain: bool = False
    partner_degree: int = 0
    picks: list[dict[str, Any]] = field(default_factory=list)
    pool_size: int = 0
    n_families: int = 0


_LATIN_WORD = re.compile(
    r"\b(atque|quae|quod|quoque|sed|nec|etiam|inter|per|ad|ex|cum|non|est|in)\b",
    re.IGNORECASE,
)
ILIAD_SOURCE = "pope_iliad"


def _row_source_category_book(rec: dict[str, Any]) -> tuple[str, str, Any]:
    source = str(rec.get("source") or "")
    category = str(rec.get("category") or source)
    book = rec.get("book")
    if book is None:
        book = rec.get("book_number")
    return source, category, book


def poem_group_key(rec: dict[str, Any]) -> str:
    """Edition, text, and book. The split used before the leakage audit."""
    source, category, book = _row_source_category_book(rec)
    return f"{source}|{category}|{book}"


def text_family_key(rec: dict[str, Any]) -> str:
    """One work in one edition, every book of that printing together.

    A second edition stays its own family. An unmapped category stays with
    its own books and does not join a different text.
    """
    from literary_works import LITERARY_WORKS

    source, category, _book = _row_source_category_book(rec)
    cat_key = category.split(".")[-1] if category else ""
    whole = None
    for work in LITERARY_WORKS.values():
        if work.get("source") != source:
            continue
        cats = [str(item) for item in (work.get("categories") or [])]
        prefixes = [str(item) for item in (work.get("category_prefixes") or [])]
        if not cats and not prefixes:
            whole = str(work.get("id") or source)
            continue
        if category in cats or cat_key in cats or any(
            category.startswith(prefix) or cat_key.startswith(prefix) for prefix in prefixes
        ):
            return f"{source}|{work.get('id')}"
    if whole:
        return f"{source}|{whole}"
    return f"{source}|{category}"


def _confirmation_token(unit: str) -> bool:
    token = f"{CONFIRM_SEED}|{unit}"
    return zlib.crc32(token.encode()) % CONFIRM_MOD == 0


def is_poem_group_confirmation(rec: dict[str, Any]) -> bool:
    """The pre-audit split. Kept so the leakage comparison can name it."""
    return _confirmation_token(poem_group_key(rec))


def is_confirmation_row(rec: dict[str, Any]) -> bool:
    """One text family in five is reserved. Declared before any poetic-method gap is read."""
    return _confirmation_token(text_family_key(rec))


def looks_latin(text: str, toks: list[str]) -> bool:
    """A line with no English function words and a Latin shape. English verse stays."""
    if len(toks) < 4:
        return False
    if sum(1 for tok in toks if tok in FUNCTION_WORDS) >= 1:
        return False
    if toks[-1].endswith(("ebat", "abat", "ibat", "atur", "itur", "untur")):
        return True
    latinish = sum(
        1
        for tok in toks
        if tok.endswith(("um", "ae", "ibus", "orum", "arum", "am", "is", "os"))
    )
    if latinish >= max(3, len(toks) // 2):
        return True
    return bool(_LATIN_WORD.search(text or ""))


def verse_category(category: str) -> bool:
    text = (category or "").lower()
    if not text:
        return False
    return not any(mark in text for mark in NOT_VERSE)


def _fold_text(text: str) -> str:
    return (text or "").translate(_FOLD).translate(_APOS)


def tokens_before_apostrophe(text: str) -> list[str]:
    """Ligatures folded, curly apostrophes still splitting the word."""
    folded = (text or "").translate(_FOLD)
    return [m.group(0).lower() for m in WORD_RE.finditer(folded)]


def tokens_of(text: str) -> list[str]:
    return [m.group(0).lower() for m in WORD_RE.finditer(_fold_text(text))]


def lemma_forms(word: str) -> frozenset[str]:
    """Inflections of one seed. Whole tokens only, so a longer word is not a hit."""
    word = (word or "").lower()
    forms: set[str] = set()

    def add(form: str) -> None:
        if form and len(form) >= 3:
            forms.add(form)

    add(word)
    if word.endswith("'s") or word.endswith("'d"):
        add(word[:-2])
        add(word[:-2] + "ed")
        add(word[:-2] + "e")
    add(word + "'s")
    if word.endswith("ies") and len(word) > 4:
        add(word[:-3] + "y")
    elif word.endswith("es") and len(word) > 4 and not word.endswith("ss"):
        add(word[:-2])
    elif word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        add(word[:-1])
    else:
        if word.endswith("y") and len(word) > 3 and word[-2] not in "aeiou":
            add(word[:-1] + "ies")
        else:
            add(word + "s")
    if word.endswith("ing") and len(word) > 5:
        stem = word[:-3]
        add(stem)
        add(stem + "e")
    elif word.endswith("ed") and len(word) > 4:
        add(word[:-2])
        add(word[:-1])
    else:
        add(word + "ed")
        add(word + "ing")
        if word.endswith("e") and len(word) > 3:
            add(word[:-1] + "ing")
    return frozenset(forms)


def line_has_lemma(tokens: frozenset[str] | set[str], forms: frozenset[str]) -> bool:
    return any(tok in forms for tok in tokens)


def rhyme_surface(word: str) -> str:
    """Form the rhyme table sees. The stored end word keeps its apostrophe."""
    text = (word or "").lower().replace("o'er", "over").replace("e'er", "ever")
    if text.endswith("'d") and len(text) > 2:
        text = text[:-2] + "ed"
    return text.replace("'", "")


def annotation_line(text: str) -> bool:
    """Editorial notes that start with a line number, not the poem's own line."""
    return bool(_ANN_PREFIX.match(text or ""))


def _end_word(toks: list[str]) -> str:
    return toks[-1] if toks else ""


def _as_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def build_index(
    records: Iterable[dict[str, Any]],
    rhyme_of_word: Callable[[str], Optional[str]],
) -> VerseIndex:
    """Order lines within each book so ±2 is the printed neighborhood."""
    pending: list[tuple[tuple, dict[str, Any], list[str]]] = []
    skipped = 0
    latin_n = 0
    annotation_n = 0
    short_before = 0
    short_after = 0
    latin_sample: list[dict[str, Any]] = []
    for rec in records:
        text = str(rec.get("text") or rec.get("line") or "")
        if text.count("*") >= 6:
            skipped += 1
            continue
        toks = tokens_of(text)
        if len(toks) < 3:
            skipped += 1
            continue
        end = _end_word(toks)
        source = str(rec.get("source") or "")
        category = str(rec.get("category") or source)
        if not verse_category(category):
            skipped += 1
            continue
        if annotation_line(text):
            skipped += 1
            annotation_n += 1
            continue
        if looks_latin(text, toks):
            skipped += 1
            latin_n += 1
            if len(latin_sample) < 12:
                latin_sample.append(
                    {
                        "id": rec.get("id"),
                        "source": source,
                        "category": category,
                        "line_number": _as_int(rec.get("line_number")),
                        "text": text,
                    }
                )
            continue
        book = _as_int(rec.get("book"))
        line_number = _as_int(rec.get("line_number"))
        try:
            row_id = int(rec.get("id"))
        except (TypeError, ValueError):
            skipped += 1
            continue
        before_end = _end_word(tokens_before_apostrophe(text))
        if len(before_end) <= 2:
            short_before += 1
        if len(end) <= 2:
            short_after += 1
        sort_key = (
            source,
            category,
            book if book is not None else -1,
            line_number if line_number is not None else 10**12,
            row_id,
        )
        pending.append(
            (
                sort_key,
                {
                    "id": row_id,
                    "source": source,
                    "category": category,
                    "book": book,
                    "line_number": line_number,
                    "text": text,
                    "end_word": end,
                    "rhyme": None,
                    "n_chars": len(text),
                    "tokens": frozenset(toks),
                },
                toks,
            )
        )
    pending.sort(key=lambda row: row[0])

    lines: list[LineRec] = []
    counts: Counter[str] = Counter()
    group_ids: dict[tuple[str, Optional[int]], int] = {}
    groups: list[list[int]] = []
    for _key, payload, toks in pending:
        gkey = (payload["source"], payload["category"], payload["book"])
        if gkey not in group_ids:
            group_ids[gkey] = len(groups)
            groups.append([])
        gid = group_ids[gkey]
        pos = len(groups[gid])
        rec = LineRec(
            i=len(lines),
            id=payload["id"],
            source=payload["source"],
            category=payload["category"],
            book=payload["book"],
            line_number=payload["line_number"],
            text=payload["text"],
            end_word=payload["end_word"],
            rhyme=payload["rhyme"],
            group=gid,
            pos=pos,
            n_chars=payload["n_chars"],
            tokens=payload["tokens"],
        )
        lines.append(rec)
        groups[gid].append(rec.i)
        counts.update(toks)

    index = VerseIndex(
        lines=lines,
        groups=groups,
        rhyme_of={},
        end_rhyme={},
        counts=counts,
        rhyme_fn=rhyme_of_word,
        dropped_latin=latin_n,
        dropped_annotation=annotation_n,
        latin_sample=latin_sample,
        n_skipped=skipped,
        short_end_before=short_before,
        short_end_after=short_after,
    )
    index.end_counts = Counter(ln.end_word for ln in lines if ln.end_word)
    _link_poetic_rhymes(index)
    return index


def _link_poetic_rhymes(index: VerseIndex) -> None:
    """Record couplet edges. Do not merge them into a component."""
    partner: dict[int, int] = {}
    pair_count: dict[str, Counter[str]] = defaultdict(Counter)
    couplet_hits: Counter[str] = Counter()
    couplets: list[tuple[int, int]] = []
    for group in index.groups:
        free = set(group)
        ordered = list(group)
        for pos, i in enumerate(ordered):
            if i not in free:
                continue
            left = index.lines[i]
            if left.line_number is None or not left.end_word:
                continue
            for j in ordered[pos + 1 : pos + 4]:
                if j not in free:
                    continue
                right = index.lines[j]
                if right.line_number is None:
                    continue
                gap = right.line_number - left.line_number
                if gap > 2:
                    break
                if gap < 1:
                    continue
                key_l = index.rhyme_fn(rhyme_surface(left.end_word))
                key_r = index.rhyme_fn(rhyme_surface(right.end_word))
                if not key_l or key_l != key_r:
                    continue
                partner[i] = j
                partner[j] = i
                free.discard(i)
                free.discard(j)
                pair_count[left.end_word][right.end_word] += 1
                pair_count[right.end_word][left.end_word] += 1
                for token in left.tokens | right.tokens:
                    couplet_hits[token] += 1
                left.rhyme = right.end_word
                right.rhyme = left.end_word
                couplets.append((i, j) if i < j else (j, i))
                break
    lines_by_end: dict[str, list[int]] = defaultdict(list)
    for ln in index.lines:
        if ln.end_word:
            lines_by_end[ln.end_word].append(ln.i)
    index.partner = partner
    index.pair_count = pair_count
    index.couplet_hits = couplet_hits
    index.couplets = couplets
    index.lines_by_end = dict(lines_by_end)
    index.rhyme_of = dict(lines_by_end)
    index.family_root = {word: word for word in lines_by_end}
    index.end_rhyme = dict(index.family_root)


def seed_end_words(index: VerseIndex, word: str) -> tuple[list[str], set[str]]:
    """Couplet labels, and W0: the end words of couplets that contain the seed."""
    word = word.lower()
    labels: list[str] = []
    w0: set[str] = set()
    seen: set[tuple[int, int]] = set()
    for ln in index.lines:
        if word not in ln.tokens:
            continue
        other_i = index.partner.get(ln.i)
        if other_i is None:
            continue
        pair = (min(ln.i, other_i), max(ln.i, other_i))
        if pair in seen:
            continue
        seen.add(pair)
        other = index.lines[other_i]
        labels.append(f"{ln.end_word}/{other.end_word}")
        if ln.end_word:
            w0.add(ln.end_word)
        if other.end_word:
            w0.add(other.end_word)
    return labels, w0


def hop_weights(index: VerseIndex, word: str) -> tuple[str, Counter[str], list[int], int]:
    """One hop from W0. A partner of a partner is not included."""
    labels, w0 = seed_end_words(index, word)
    if not w0:
        return ("", Counter(), [], 0)
    weights: Counter[str] = Counter()
    for src in w0:
        for partner, n in index.pair_count.get(src, {}).items():
            if partner in w0 or partner == word:
                continue
            weights[partner] += n
    if not weights:
        return ("; ".join(labels), Counter(), [], 0)
    ranked = sorted(weights, key=lambda item: (-weights[item], item))
    admitted = set(ranked[:MAX_CLASS])
    lines: list[int] = []
    seen: set[int] = set()
    for left_i, right_i in index.couplets:
        left = index.lines[left_i]
        right = index.lines[right_i]
        pick: Optional[int] = None
        if left.end_word in w0 and right.end_word in admitted:
            pick = right_i
        elif right.end_word in w0 and left.end_word in admitted:
            pick = left_i
        if pick is None or pick in seen:
            continue
        seen.add(pick)
        lines.append(pick)
    lines.sort(key=lambda i: (-weights[index.lines[i].end_word], index.lines[i].id))
    return ("; ".join(labels), weights, lines, len(lines))


def poetic_family(index: VerseIndex, word: str) -> tuple[str, tuple[str, ...], list[int]]:
    """W0's direct couplet partners, and the lines that end on those partners."""
    label, weights, lines, _full = hop_weights(index, word)
    ranked = tuple(sorted(weights, key=lambda item: (-weights[item], item))[:MAX_CLASS])
    return (label, ranked, lines)


def source_couplets(index: VerseIndex, word: str) -> list[dict[str, Any]]:
    word = word.lower()
    out = []
    seen: set[tuple[int, int]] = set()
    for ln in index.lines:
        if word not in ln.tokens:
            continue
        other_i = index.partner.get(ln.i)
        if other_i is None:
            continue
        pair = (min(ln.i, other_i), max(ln.i, other_i))
        if pair in seen:
            continue
        seen.add(pair)
        other = index.lines[other_i]
        out.append(
            {
                "poem": ln.category,
                "source": ln.source,
                "book": ln.book,
                "left": {
                    "id": ln.id,
                    "line_number": ln.line_number,
                    "end_word": ln.end_word,
                    "text": ln.text,
                },
                "right": {
                    "id": other.id,
                    "line_number": other.line_number,
                    "end_word": other.end_word,
                    "text": other.text,
                },
            }
        )
    return out


def line_draw_key(seed: str, draw: int) -> str:
    """The random line is keyed on the seed and the draw. The partner word is not part of the key."""
    return f"{DRAW_SEED}|{draw}|{seed.lower()}"


def draw_rng_for(word: str, draw: int) -> random.Random:
    """One fixed stream per seed and draw, so later seeds do not shift earlier ones."""
    return random.Random(zlib.crc32(line_draw_key(word, draw).encode()))


def _partner_rank(index: VerseIndex, ends: set[str]) -> list[tuple[str, int]]:
    """Top partner words of this couplet's own end words, not of the seed's other couplets."""
    weights: Counter[str] = Counter()
    for src in ends:
        for partner, n in index.pair_count.get(src, {}).items():
            if partner in ends:
                continue
            weights[partner] += n
    ranked = sorted(weights, key=lambda item: (-weights[item], item))
    return [(item, weights[item]) for item in ranked[:PER_COUPLET_PARTNERS]]


def _partner_pool(
    index: VerseIndex,
    partner: str,
    ends: set[str],
    excluded: set[int],
) -> list[int]:
    """Lines that end in the partner and rhyme with this couplet in some other couplet."""
    pool: list[int] = []
    for i in index.lines_by_end.get(partner, []):
        if i in excluded:
            continue
        ln = index.lines[i]
        if ln.end_word != partner:
            continue
        other = index.partner.get(i)
        if other is None or other in excluded:
            continue
        if index.lines[other].end_word not in ends:
            continue
        pool.append(i)
    return pool


def _couplet_condition(ends: set[str], word: str) -> str:
    """The seed as an end word is a direct rhyme. Mid-line is the sense-then-sound hop."""
    if word in ends:
        return RHYME_POSITION
    return PRIMARY_CONDITION


def distinct_seed_couplets(index: VerseIndex, word: str) -> list[dict[str, Any]]:
    """One row per unordered end-word pair and condition. Weight is how many copies collapsed."""
    word = word.lower()
    buckets: dict[tuple[tuple[str, ...], str], dict[str, Any]] = {}
    for couplet in source_couplets(index, word):
        ends = {couplet["left"]["end_word"], couplet["right"]["end_word"]}
        cond = _couplet_condition(ends, word)
        key = (tuple(sorted(ends)), cond)
        row = buckets.get(key)
        if row is None:
            row = {
                "couplet": "/".join(key[0]),
                "condition": cond,
                "weight": 0,
                "ends": ends,
                "example": couplet,
                "instance_ids": [],
            }
            buckets[key] = row
        row["weight"] += 1
        row["instance_ids"].append([couplet["left"]["id"], couplet["right"]["id"]])
    return sorted(buckets.values(), key=lambda item: (item["condition"], item["couplet"]))


def draw_scored_lines(
    index: VerseIndex,
    word: str,
    draw: int,
    condition: str = PRIMARY_CONDITION,
    types: Optional[list[dict[str, Any]]] = None,
    removed: Optional[set[int]] = None,
) -> list[dict[str, Any]]:
    """One draw per distinct end-word pair. The pair's copy count is a weight, not more draws."""
    word = word.lower()
    excluded = exclusion_set(index, word)
    excluded.update(seed_couplet_lines(index, word))
    rng = draw_rng_for(word, draw)
    forms = lemma_forms(word)
    picks: list[dict[str, Any]] = []
    used: set[int] = set()
    for couplet in types if types is not None else distinct_seed_couplets(index, word):
        if couplet["condition"] != condition:
            continue
        ends = set(couplet["ends"])
        example = couplet["example"]
        for partner, count in _partner_rank(index, ends):
            raw = [i for i in _partner_pool(index, partner, ends, excluded) if i not in used]
            pool = []
            for i in raw:
                if line_has_lemma(index.lines[i].tokens, forms):
                    if removed is not None:
                        removed.add(i)
                    continue
                pool.append(i)
            if not pool:
                continue
            pick = rng.choice(sorted(pool))
            used.add(pick)
            ln = index.lines[pick]
            if ln.end_word != partner:
                raise AssertionError(f"{ln.end_word} is not the partner {partner}")
            picks.append(
                {
                    "line": pick,
                    "partner": partner,
                    "pair_count": count,
                    "couplet": couplet["couplet"],
                    "condition": couplet["condition"],
                    "couplet_weight": couplet["weight"],
                    "couplet_poem": example["poem"],
                    "couplet_source": example["source"],
                    "couplet_book": example["book"],
                    "left_id": example["left"]["id"],
                    "right_id": example["right"]["id"],
                    "left_text": example["left"]["text"],
                    "right_text": example["right"]["text"],
                    "pool": len(pool),
                }
            )
    return picks


def qualifying_seeds(index: VerseIndex) -> list[str]:
    """Content words in 3 to 30 couplets that have at least one drawable partner line."""
    found: list[str] = []
    for word, hits in index.couplet_hits.items():
        if word in FUNCTION_WORDS or len(word) < 3:
            continue
        if hits < MIN_SEED_COUPLETS or hits > MAX_SEED_COUPLETS:
            continue
        if draw_scored_lines(index, word, 0):
            found.append(word)
    found.sort()
    return found


def seed_couplet_lines(index: VerseIndex, word: str) -> set[int]:
    """Both lines of every couplet that contains the seed. Those stay out of the score."""
    word = word.lower()
    out: set[int] = set()
    for ln in index.lines:
        if word not in ln.tokens:
            continue
        out.add(ln.i)
        other = index.partner.get(ln.i)
        if other is not None:
            out.add(other)
    return out


def class_hubs(index: VerseIndex, roots: tuple[str, ...] | list[str], limit: int = 8) -> list[dict[str, Any]]:
    counts: Counter[str] = Counter()
    for root in roots:
        for i in index.rhyme_of.get(root, []):
            counts[index.lines[i].end_word] += 1
    return [{"word": word, "lines": n} for word, n in counts.most_common(limit)]


def exclusion_set(index: VerseIndex, word: str) -> set[int]:
    """Lines that contain the word, plus two lines either side in that book."""
    word = word.lower()
    out: set[int] = set()
    for group in index.groups:
        hits = [p for p, i in enumerate(group) if word in index.lines[i].tokens]
        for p in hits:
            lo = max(0, p - 2)
            hi = min(len(group), p + 3)
            out.update(group[lo:hi])
    return out


def occurrence_count(index: VerseIndex, word: str) -> int:
    word = word.lower()
    return sum(1 for ln in index.lines if word in ln.tokens)


def select_neighbors(
    index: VerseIndex,
    cand: list[int],
    seed: str,
    k: int,
    score_of: ScoreFn,
    *,
    per_word: int = PER_END_WORD,
) -> list[int]:
    """At most `per_word` lines of one last word, taken round-robin so one class cannot fill the set."""
    ranked = sorted(
        cand,
        key=lambda i: (-float(score_of(seed, index.lines[i].end_word)), index.lines[i].id),
    )
    by_word: dict[str, list[int]] = {}
    for i in ranked:
        end = index.lines[i].end_word
        bucket = by_word.setdefault(end, [])
        if len(bucket) < per_word:
            bucket.append(i)
    words = sorted(by_word, key=lambda w: (-float(score_of(seed, w)), w))
    kept: list[int] = []
    for round_i in range(per_word):
        for word in words:
            if round_i < len(by_word[word]):
                kept.append(by_word[word][round_i])
            if len(kept) >= k:
                return kept
    return kept


def _class_candidates(
    index: VerseIndex,
    roots: tuple[str, ...] | list[str],
    excluded: set[int],
    seed: str,
) -> list[int]:
    seed = seed.lower()
    root_set = set(roots)
    out = []
    for root in root_set:
        for i in index.rhyme_of.get(root, []):
            ln = index.lines[i]
            if i in excluded or seed in ln.tokens or ln.end_word == seed:
                continue
            out.append(i)
    return out


def _length_window(index: VerseIndex, kept: list[int]) -> tuple[int, int]:
    if not kept:
        return (0, 10**9)
    lengths = sorted(index.lines[i].n_chars for i in kept)
    mid = lengths[len(lengths) // 2]
    slack = max(LENGTH_FLOOR, int(round(LENGTH_SLACK * mid)))
    return (max(0, mid - slack), mid + slack)


def _in_window(index: VerseIndex, i: int, lo: int, hi: int) -> bool:
    n = index.lines[i].n_chars
    return lo <= n <= hi


def _draw(rng: random.Random, pool: list[int], n: int) -> list[int]:
    pool = sorted(set(pool))
    if n <= 0 or not pool:
        return []
    if len(pool) <= n:
        return pool
    return sorted(rng.sample(pool, n))


def eligible_words(index: VerseIndex) -> list[tuple[str, int, str]]:
    """Content words that sit in a poetic couplet with a large enough family."""
    found: list[tuple[str, int, str]] = []
    for word, count in index.counts.items():
        if count < MIN_COUNT or len(word) < 3 or word in FUNCTION_WORDS:
            continue
        if index.couplet_hits[word] == 0 or index.couplet_hits[word] > MAX_SEED_COUPLETS:
            continue
        label, _roots, lines = poetic_family(index, word)
        if not label:
            continue
        others = sum(1 for i in lines if word not in index.lines[i].tokens)
        if others < MIN_CLASS:
            continue
        found.append((word, count, label))
    found.sort(key=lambda row: (row[1], row[0]))
    return found


def split_bands(
    words: list[tuple[str, int, str]],
) -> dict[str, list[tuple[str, int, str]]]:
    n = len(words)
    if n == 0:
        return {"rare": [], "mid": [], "common": []}
    a = n // 3
    b = (2 * n) // 3
    if a == 0:
        a = 1 if n > 1 else 0
    if b <= a:
        b = min(n, a + 1)
    return {
        "rare": words[:a],
        "mid": words[a:b],
        "common": words[b:],
    }


def draw_seeds(
    bands: dict[str, list[tuple[str, int, str]]],
    rng: random.Random,
) -> list[tuple[str, str, int, str]]:
    """(word, band, count, rhyme) in band order, then word order."""
    drawn: list[tuple[str, str, int, str]] = []
    for band in ("rare", "mid", "common"):
        rows = list(bands.get(band) or [])
        if not rows:
            continue
        take = min(PER_BAND, len(rows))
        pick = rng.sample(rows, take)
        pick.sort(key=lambda row: row[0])
        for word, count, rhyme in pick:
            drawn.append((word, band, count, rhyme))
    return drawn


def _band_edges(
    bands: dict[str, list[tuple[str, int, str]]],
) -> tuple[int, int, int]:
    """min eligible count, top of rare, top of mid."""
    rare = bands.get("rare") or []
    mid = bands.get("mid") or []
    common = bands.get("common") or []
    all_rows = rare + mid + common
    if not all_rows:
        return (MIN_COUNT, MIN_COUNT, MIN_COUNT)
    min_c = min(c for _w, c, _r in all_rows)
    rare_hi = max((c for _w, c, _r in rare), default=min_c - 1)
    mid_hi = max((c for _w, c, _r in mid), default=rare_hi)
    if not mid and common:
        mid_hi = rare_hi
    return (min_c, rare_hi, mid_hi)


def end_word_band(word: str, count: int, edges: tuple[int, int, int]) -> str:
    min_c, rare_hi, mid_hi = edges
    if word in FUNCTION_WORDS or len(word) < 3 or count < min_c:
        return "other"
    if count <= rare_hi:
        return "rare"
    if count <= mid_hi:
        return "mid"
    return "common"


def couplet_key(ln: LineRec) -> tuple:
    if ln.line_number is None:
        return ("line", ln.group, ln.id)
    pair = (ln.line_number + 1) // 2
    return ("pair", ln.group, pair)


def partner_index(index: VerseIndex, i: int) -> Optional[int]:
    return index.partner.get(i)


def _end_freq_window(index: VerseIndex, kept: list[int]) -> tuple[int, int]:
    freqs = [
        index.end_counts[index.lines[i].end_word]
        for i in kept
        if index.lines[i].end_word
    ]
    if not freqs:
        return (1, 10**9)
    return (max(1, min(freqs) // 2), max(freqs) * 2)


def build_jobs(
    index: VerseIndex,
    seeds: list[tuple[str, str, int, str]],
    _score_of: ScoreFn,
    rng: random.Random,
) -> list[SeedJob]:
    jobs: list[SeedJob] = []
    for word, band, count, rhyme in seeds:
        label, weights, family_lines, degree = hop_weights(index, word)
        roots = tuple(sorted(weights, key=lambda item: (-weights[item], item))[:MAX_CLASS])
        excluded = exclusion_set(index, word)
        excluded.update(seed_couplet_lines(index, word))
        cand = [
            i
            for i in family_lines
            if i not in excluded
            and word not in index.lines[i].tokens
            and index.lines[i].end_word != word
        ]

        picks = draw_scored_lines(index, word, 0)
        kept = [int(pick["line"]) for pick in picks]
        thin = len(kept) < MIN_KEPT
        lo, hi = _length_window(index, kept)
        freq_lo, freq_hi = _end_freq_window(index, kept)
        blocked = set(excluded)
        blocked.update(family_lines)
        loose_pool = [
            i
            for i, ln in enumerate(index.lines)
            if i not in blocked
            and _in_window(index, i, lo, hi)
            and word not in ln.tokens
            and freq_lo <= index.end_counts[ln.end_word] <= freq_hi
        ]
        loose = _draw(rng, loose_pool, len(kept))
        kept_open = [
            int(pick["line"])
            for pick in picks
            if index.lines[int(pick["line"])].source != ILIAD_SOURCE
        ]
        open_lo, open_hi = _length_window(index, kept_open)
        open_flo, open_fhi = _end_freq_window(index, kept_open)
        loose_open_pool = [
            i
            for i in loose_pool
            if index.lines[i].source != ILIAD_SOURCE
            and _in_window(index, i, open_lo, open_hi)
            and open_flo <= index.end_counts[index.lines[i].end_word] <= open_fhi
        ]
        loose_open = _draw(rng, loose_open_pool, len(kept_open))
        books = {index.lines[i].group for i in excluded}
        poem_pool = [
            i
            for i in loose_pool
            if index.lines[i].group in books
        ]
        poem = _draw(rng, poem_pool, len(kept)) if len(poem_pool) >= MIN_POEM_POOL else []
        jobs.append(
            SeedJob(
                word=word,
                band=band,
                count=count,
                rhyme=label or rhyme,
                roots=roots,
                excluded_n=len(excluded),
                class_size=len(cand),
                kept=kept,
                loose=loose,
                poem=poem,
                poem_books=len(books),
                kept_open=kept_open,
                loose_open=loose_open,
                thin_chain=thin,
                partner_degree=degree,
                picks=picks,
                pool_size=sum(int(pick["pool"]) for pick in picks),
                n_families=len({str(pick["couplet"]) for pick in picks}),
            )
        )
    return jobs


def shuffle_rhyme_map(
    index: VerseIndex,
    edges: tuple[int, int, int],
    rng: random.Random,
) -> list[Optional[str]]:
    """Permute which line wears which poetic family, inside a frequency band.

    The multiset of family labels stays, so class sizes stay. This is not a
    dictionary pronunciation map.
    """
    bands: dict[str, list[int]] = defaultdict(list)
    assigned: list[Optional[str]] = [ln.rhyme for ln in index.lines]
    for ln in index.lines:
        if not ln.rhyme:
            continue
        band = end_word_band(ln.end_word, index.counts[ln.end_word], edges)
        bands[band].append(ln.i)
    for idxs in bands.values():
        chunk = [assigned[i] for i in idxs]
        rng.shuffle(chunk)
        for i, key in zip(idxs, chunk):
            assigned[i] = key
    return assigned


def neighbors_under_map(
    index: VerseIndex,
    assigned: list[Optional[str]],
    rhyme: str | tuple[str, ...] | list[str],
    excluded: set[int],
    seed: str,
    k: int,
    rng: random.Random,
) -> list[int]:
    seed = seed.lower()
    roots = {rhyme} if isinstance(rhyme, str) else set(rhyme)
    cand = []
    for i, key in enumerate(assigned):
        if key not in roots or i in excluded:
            continue
        ln = index.lines[i]
        if seed in ln.tokens or ln.end_word == seed:
            continue
        cand.append(i)
    if len(cand) < MIN_KEPT:
        return []
    return _draw(rng, cand, k)


def cohens_d(xs: list[float]) -> Optional[float]:
    n = len(xs)
    if n < 2:
        return None
    mean = sum(xs) / n
    var = sum((x - mean) ** 2 for x in xs) / (n - 1)
    if var <= 1e-18:
        return None
    return mean / (var ** 0.5)


def sign_flip_p(xs: list[float], rng: random.Random, n_perm: int = N_SIGN) -> Optional[float]:
    if not xs:
        return None
    n = len(xs)
    obs = abs(sum(xs) / n)
    ge = 0
    for _ in range(n_perm):
        total = 0.0
        for x in xs:
            total += x if rng.random() < 0.5 else -x
        if abs(total / n) + 1e-12 >= obs:
            ge += 1
    return (ge + 1) / (n_perm + 1)


def bootstrap_ci(
    xs: list[float],
    rng: random.Random,
    n_boot: int = N_BOOT,
) -> tuple[Optional[float], Optional[float]]:
    if not xs:
        return (None, None)
    n = len(xs)
    means = []
    for _ in range(n_boot):
        total = 0.0
        for _j in range(n):
            total += xs[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    lo = means[int(0.025 * (n_boot - 1))]
    hi = means[int(0.975 * (n_boot - 1))]
    return (lo, hi)


def cluster_bootstrap_se(
    values: list[float],
    clusters: list[str],
    rng: random.Random,
    n_boot: int = N_BOOT,
) -> Optional[float]:
    """Standard error of the mean when whole poem groups are resampled together."""
    if not values or len(values) != len(clusters):
        return None
    by: dict[str, list[float]] = defaultdict(list)
    for value, cluster in zip(values, clusters):
        by[str(cluster)].append(value)
    keys = list(by)
    if len(keys) < 2:
        return None
    means: list[float] = []
    for _ in range(n_boot):
        drawn = [keys[rng.randrange(len(keys))] for _key in keys]
        sample = [item for key in drawn for item in by[key]]
        if not sample:
            continue
        means.append(sum(sample) / len(sample))
    if len(means) < 2:
        return None
    center = sum(means) / len(means)
    var = sum((item - center) ** 2 for item in means) / (len(means) - 1)
    return var ** 0.5


def percentile_rank(value: float, reference: Iterable[float]) -> Optional[float]:
    """Share strictly below, plus half the ties, on a 0 to 100 scale."""
    below = 0
    ties = 0
    n = 0
    for item in reference:
        n += 1
        if item < value:
            below += 1
        elif item == value:
            ties += 1
    if n == 0:
        return None
    return (below + 0.5 * ties) / n * 100.0


def line_weights_of(picks: list[dict[str, Any]]) -> list[float]:
    """Pair occurrence count, split across the lines drawn for that pair."""
    n_in: Counter[str] = Counter(str(pick["couplet"]) for pick in picks)
    return [
        float(pick["couplet_weight"]) / n_in[str(pick["couplet"])]
        for pick in picks
    ]


def weighted_mean(values: list[float], weights: list[float]) -> Optional[float]:
    num = 0.0
    den = 0.0
    for value, weight in zip(values, weights):
        if weight <= 0:
            continue
        num += weight * value
        den += weight
    if den <= 0:
        return None
    return num / den


def _mean(xs: list[float]) -> Optional[float]:
    if not xs:
        return None
    return sum(xs) / len(xs)


def stat_block(xs: list[float], rng: random.Random) -> dict[str, Any]:
    mean = _mean(xs)
    lo, hi = bootstrap_ci(xs, rng)
    return {
        "n": len(xs),
        "mean": mean,
        "d": cohens_d(xs),
        "p": sign_flip_p(xs, rng),
        "ci_low": lo,
        "ci_high": hi,
    }


def _gap(sense_kept: Optional[float], sense_base: Optional[float], n_kept: int) -> Optional[float]:
    if sense_kept is None or sense_base is None or n_kept < MIN_KEPT:
        return None
    return sense_kept - sense_base


def one_vote_gap(
    index: VerseIndex,
    jobs: list[SeedJob],
    sense_of: Callable[[str, list[int]], Optional[float]],
) -> Optional[float]:
    """Each couplet contributes one cosine: the higher of its kept lines."""
    gaps: list[float] = []
    for job in jobs:
        if len(job.kept) < MIN_KEPT or not job.loose:
            continue
        best: dict[tuple, float] = {}
        # sense_of on a single line via a one-item list
        for i in job.kept:
            key = couplet_key(index.lines[i])
            val = sense_of(job.word, [i])
            if val is None:
                continue
            if key not in best or val > best[key]:
                best[key] = val
        if len(best) < MIN_KEPT:
            continue
        vote = sum(best.values()) / len(best)
        base = sense_of(job.word, job.loose)
        if base is None:
            continue
        gaps.append(vote - base)
    return _mean(gaps)


def judge(
    loose: dict[str, Any],
    poem: dict[str, Any],
    shuffle_loose_max: Optional[float],
    shuffle_poem_max: Optional[float],
    n_shuffle: int,
    without_iliad: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    def _pos(mean: Any) -> bool:
        return isinstance(mean, (int, float)) and mean > 0

    def _p(block: dict[str, Any]) -> bool:
        p = block.get("p")
        return isinstance(p, (int, float)) and p < P_BAR

    def _d(block: dict[str, Any]) -> bool:
        d = block.get("d")
        return isinstance(d, (int, float)) and d >= D_BAR

    poem_n = int(poem.get("n") or 0)
    bars = [
        {
            "id": "loose_mean",
            "label": "Mean gap above 0",
            "ok": _pos(loose.get("mean")),
        },
        {
            "id": "loose_p",
            "label": "Sign-flip p under 0.01",
            "ok": _p(loose),
        },
        {
            "id": "loose_d",
            "label": "Cohen's d at least 0.2",
            "ok": _d(loose),
        },
        {
            "id": "poem_n",
            "label": "Same-poem gap on at least 8 seeds",
            "ok": poem_n >= MIN_POEM_SEEDS,
        },
        {
            "id": "poem_mean",
            "label": "Same-poem mean gap above 0",
            "ok": poem_n >= MIN_POEM_SEEDS and _pos(poem.get("mean")),
        },
        {
            "id": "shuffle",
            "label": "Real gap above every shuffled rhyme map",
            "ok": (
                n_shuffle >= N_SHUFFLE
                and _pos(loose.get("mean"))
                and isinstance(shuffle_loose_max, (int, float))
                and float(loose["mean"]) > float(shuffle_loose_max)
            ),
        },
        {
            "id": "shuffle_poem",
            "label": "Same-poem gap above every shuffled map",
            "ok": (
                n_shuffle >= N_SHUFFLE
                and poem_n >= MIN_POEM_SEEDS
                and _pos(poem.get("mean"))
                and isinstance(shuffle_poem_max, (int, float))
                and float(poem["mean"]) > float(shuffle_poem_max)
            ),
        },
        {
            "id": "without_iliad",
            "label": "Mean gap without the Iliad is positive and its interval excludes zero",
            "ok": (
                isinstance(without_iliad, dict)
                and int(without_iliad.get("n") or 0) >= MIN_POEM_SEEDS
                and _pos(without_iliad.get("mean"))
                and isinstance(without_iliad.get("ci_low"), (int, float))
                and float(without_iliad["ci_low"]) > 0
            ),
        },
    ]
    return {"holds": all(b["ok"] for b in bars), "bars": bars}


def inspection_rows(
    index: VerseIndex,
    _score_of: ScoreFn,
    sense_of: Optional[Callable[[list[int]], Optional[float]]] = None,
) -> dict[str, Any]:
    word = INSPECTION_SEED
    n_occ = occurrence_count(index, word)
    if n_occ <= 0:
        return {
            "seed": word,
            "found": False,
            "rhyme": None,
            "occurrences": 0,
            "excluded": 0,
            "class_size": 0,
            "note": "“cat” does not occur in this verse archive, so there is no cat printout.",
            "couplets": [],
            "lines": [],
        }
    label, roots, _family = poetic_family(index, word)
    couples = source_couplets(index, word)
    if not roots:
        return {
            "seed": word,
            "found": True,
            "rhyme": None,
            "occurrences": n_occ,
            "excluded": len(exclusion_set(index, word)),
            "class_size": 0,
            "couplets": [],
            "note": (
                f"“cat” occurs on {n_occ} line(s). "
                "None of those lines sits in a couplet the poem rhymes, so there is no poetic family to show."
            ),
            "lines": [],
        }
    _label, weights, family_lines, _degree = hop_weights(index, word)
    excluded = exclusion_set(index, word)
    excluded.update(seed_couplet_lines(index, word))
    cand = [
        i
        for i in family_lines
        if i not in excluded and word not in index.lines[i].tokens
    ]

    def _pair_weight(_seed_word: str, end_word: str, pair_weights: Counter[str] = weights) -> float:
        return float(pair_weights.get(end_word, 0))

    kept = select_neighbors(index, cand, word, INSPECTION_K, _pair_weight)
    rhyme = label
    rows = []
    for i in kept:
        ln = index.lines[i]
        partner = partner_index(index, i)
        other = index.lines[partner] if partner is not None else None
        sense = sense_of([i]) if sense_of else None
        rows.append(
            {
                "id": ln.id,
                "source": ln.source,
                "book": ln.book,
                "line_number": ln.line_number,
                "text": ln.text,
                "end_word": ln.end_word,
                "sound": float(_pair_weight(word, ln.end_word)),
                "sense": sense,
                "couplet": (
                    {
                        "id": other.id,
                        "line_number": other.line_number,
                        "text": other.text,
                    }
                    if other is not None
                    else None
                ),
            }
        )
    hubs = class_hubs(index, roots)
    hub_text = ", ".join(f"{hub['word']} {hub['lines']}" for hub in hubs) or "none"
    note = (
        f"“cat” occurs on {n_occ} line(s). "
        f"The poems rhyme {rhyme}. "
        f"The couplet that contains cat is shown above and is not scored. "
        f"{len(excluded)} lines are set aside. "
        f"{len(cand)} other lines end on a word that rhymes with that couplet in some other couplet. "
        f"Showing {len(rows)} of them. "
        f"Lines in class: {hub_text}. "
        "Dictionary rhymes of the word cat are not this list."
    )
    return {
        "seed": word,
        "found": True,
        "rhyme": rhyme,
        "occurrences": n_occ,
        "hubs": hubs,
        "excluded": len(excluded),
        "class_size": len(cand),
        "couplets": couples,
        "note": note,
        "lines": rows,
    }


def method_note(
    index: VerseIndex,
    bands: dict[str, list[tuple[str, int, str]]],
    n_lines: int,
) -> dict[str, Any]:
    def _span(rows: list[tuple[str, int, str]]) -> Optional[list[int]]:
        if not rows:
            return None
        counts = [c for _w, c, _r in rows]
        return [min(counts), max(counts)]

    return {
        "archive_lines": n_lines,
        "neighbor_k": NEIGHBOR_K,
        "inspection_k": INSPECTION_K,
        "per_end_word": PER_END_WORD,
        "per_band": PER_BAND,
        "shuffles": N_SHUFFLE,
        "draw_seed": DRAW_SEED,
        "confirm_seed": CONFIRM_SEED,
        "latin_sample": list(index.latin_sample),
        "poetry": dict(index.census),
        "bands": {
            name: {"n_eligible": len(rows), "count_span": _span(rows)}
            for name, rows in (("rare", bands["rare"]), ("mid", bands["mid"]), ("common", bands["common"]))
        },
        "rules": [
            "Scored lines are poem_nodes only. Chapter prose, plays, general nodes, and footnote or index categories are not scored. A line with no English function word and a Latin shape is not scored.",
            "A rhyme is two nearby lines in one poem whose last words rhyme with each other. W0 is those end words. Neighbors are lines ending in a word that shares a couplet with W0 somewhere else. A partner of that partner is not included. A dictionary rhyme of the seed word is not enough, and the withdrawn dictionary run is not a baseline.",
            "The couplet that contains the seed is shown and is never scored. Lines are ranked by how often that pair co-occurs, not by phonetic similarity to the seed. At most forty partner words and ten lines are kept, and at most two lines share one last word.",
            "A seed that sits in more than thirty couplets is not drawn. If fewer than five one-hop lines remain, that seed stays out of the mean.",
            "Sense is the cosine of a fresh MiniLM vector of the seed word and the stored vector of the line.",
            "The loose baseline matches length and how often the last word ends a line. The same-poem baseline is that draw inside the books where the seed occurs.",
            "The null permutes which line wears which couplet-chain label inside a frequency band, twenty times. Class sizes stay. It is not a pronunciation map.",
            "The mean gap with the Iliad left out must be positive, and its bootstrap interval must sit above zero. That bar is set before the run is read.",
            "One poem group in five is reserved with confirmation seed 18102027 and is not scored in this run.",
        ],
    }


def _round(value: Any, places: int = 4) -> Any:
    if isinstance(value, float):
        return round(value, places)
    return value


def _round_block(block: dict[str, Any]) -> dict[str, Any]:
    return {key: _round(val, 4 if key != "d" else 3) for key, val in block.items()}


def desk_form_sentence(archive_sources: set[str]) -> str:
    """Couplet versus blank only from Sound-desk marks. Thin or unjoined stays untested."""
    try:
        from training.round import load_active_round
        from training.scansion import classify_poem_forms
    except Exception as exc:
        return (
            "Couplet versus blank is not testable. "
            f"Desk marks could not be read ({type(exc).__name__})."
        )
    active = load_active_round()
    if not active:
        return (
            "Couplet versus blank is not testable. "
            "No Sound-desk corpus is loaded, so poems are not classified."
        )
    path = active.get("annotated_path") or active.get("raw_path")
    if not path:
        return (
            "Couplet versus blank is not testable. "
            "The active Sound round has no corpus file."
        )
    try:
        import json
        from pathlib import Path

        records = []
        with Path(path).open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                records.append(json.loads(line))
        forms = classify_poem_forms(records)
    except Exception as exc:
        return (
            "Couplet versus blank is not testable. "
            f"Desk marks did not classify ({type(exc).__name__})."
        )
    n_c = sum(1 for v in forms.values() if v == "couplet")
    n_b = sum(1 for v in forms.values() if v == "blank")
    overlap = [pid for pid, form in forms.items() if pid in archive_sources and form in {"couplet", "blank"}]
    if n_b < 5:
        return (
            "Couplet versus blank is not testable. "
            f"Desk marks classify {n_c} couplet poem(s) and {n_b} blank poem(s). "
            "Blank verse is too thin."
        )
    if len(overlap) < 5:
        return (
            "Couplet versus blank is not testable. "
            f"Desk marks classify {n_c} couplet poem(s) and {n_b} blank poem(s). "
            f"{len(overlap)} of those poem ids match an archive source, which is too few to split the gap."
        )
    return (
        f"Desk marks classify {n_c} couplet poem(s) and {n_b} blank poem(s), "
        f"with {len(overlap)} ids matched to the archive. "
        "The split itself is the same gap, restricted to those sources."
    )


def form_gaps(
    index: VerseIndex,
    jobs: list[SeedJob],
    sense_of: Callable[[str, list[int]], Optional[float]],
    forms_by_source: dict[str, str],
) -> dict[str, Optional[float]]:
    out: dict[str, Optional[float]] = {}
    for form in ("couplet", "blank"):
        gaps: list[float] = []
        allowed = {src for src, kind in forms_by_source.items() if kind == form}
        for job in jobs:
            kept = [i for i in job.kept if index.lines[i].source in allowed]
            if len(kept) < MIN_KEPT or not job.loose:
                continue
            a = sense_of(job.word, kept)
            b = sense_of(job.word, job.loose)
            gap = _gap(a, b, len(kept))
            if gap is not None:
                gaps.append(gap)
        out[form] = _mean(gaps)
    return out


def _dist_ints(values: list[int]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "min": None, "median": None, "mean": None, "max": None}
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "min": ordered[0],
        "median": ordered[len(ordered) // 2],
        "mean": round(sum(ordered) / len(ordered), 2),
        "max": ordered[-1],
    }


def _band_words(index: VerseIndex) -> list[str]:
    found = [
        word
        for word, hits in index.couplet_hits.items()
        if word not in FUNCTION_WORDS
        and len(word) >= 3
        and MIN_SEED_COUPLETS <= hits <= MAX_SEED_COUPLETS
    ]
    found.sort()
    return found


def _pick_row(index: VerseIndex, pick: dict[str, Any]) -> dict[str, Any]:
    ln = index.lines[int(pick["line"])]
    return {
        "condition": pick["condition"],
        "partner": pick["partner"],
        "pair_count": pick["pair_count"],
        "couplet_weight": pick["couplet_weight"],
        "from_couplet": pick["couplet"],
        "couplet_ids": [pick["left_id"], pick["right_id"]],
        "id": ln.id,
        "source": ln.source,
        "category": ln.category,
        "book": ln.book,
        "line_number": ln.line_number,
        "end_word": ln.end_word,
        "text": ln.text,
    }


def _type_row(row: dict[str, Any]) -> dict[str, Any]:
    example = row["example"]
    return {
        "pair": row["couplet"],
        "condition": row["condition"],
        "weight": row["weight"],
        "poem": example["poem"],
        "source": example["source"],
        "book": example["book"],
        "instance_ids": row["instance_ids"],
        "left": example["left"],
        "right": example["right"],
    }


def iter_diagnostics(index: VerseIndex) -> Iterable[dict[str, Any]]:
    """Line choices only. The primary set is mid-line. No sense cosine and no gap."""
    yield {
        "type": "status",
        "preview": (
            "Primary seeds are mid-line. Repeated couplets are one weighted draw. "
            "No sense gap is computed."
        ),
    }
    iliad_words = set()
    for ln in index.lines:
        if ln.source == ILIAD_SOURCE:
            iliad_words.update(ln.tokens)
    band = _band_words(index)
    pool_sizes: list[int] = []
    family_counts: list[int] = []
    scored_ns: list[int] = []
    poem_scored: Counter[str] = Counter()
    enough_for_mean = 0
    primary: list[str] = []
    rhyme_position_n = 0
    never_iliad = 0
    by_word: dict[str, list[dict[str, Any]]] = {}
    line_seeds: dict[int, set[str]] = defaultdict(set)
    for word in band:
        types = distinct_seed_couplets(index, word)
        picks = draw_scored_lines(index, word, 0, PRIMARY_CONDITION, types)
        if draw_scored_lines(index, word, 0, RHYME_POSITION, types):
            rhyme_position_n += 1
        if not picks:
            continue
        primary.append(word)
        by_word[word] = picks
        if word not in iliad_words:
            never_iliad += 1
        pool_sizes.append(sum(int(pick["pool"]) for pick in picks))
        family_counts.append(len({str(pick["couplet"]) for pick in picks}))
        scored_ns.append(len(picks))
        if len(picks) >= MIN_KEPT:
            enough_for_mean += 1
        for pick in picks:
            line_i = int(pick["line"])
            line_seeds[line_i].add(word)
            ln = index.lines[line_i]
            poem_scored[f"{ln.source}|{ln.category}"] += 1
    poem_verse: Counter[str] = Counter()
    for ln in index.lines:
        poem_verse[f"{ln.source}|{ln.category}"] += 1
    reused = sorted(line_seeds, key=lambda i: (-len(line_seeds[i]), index.lines[i].id))[:20]
    reused_rows = []
    for line_i in reused:
        ln = index.lines[line_i]
        reused_rows.append(
            {
                "id": ln.id,
                "seeds": len(line_seeds[line_i]),
                "source": ln.source,
                "category": ln.category,
                "book": ln.book,
                "line_number": ln.line_number,
                "end_word": ln.end_word,
                "text": ln.text,
            }
        )
    ligature_ends = sorted(
        word for word in index.end_counts if any(ch in word for ch in "æÆœŒ")
    )
    dump = []
    for word in DUMP_WORDS:
        types = distinct_seed_couplets(index, word)
        mid = by_word.get(word) or draw_scored_lines(index, word, 0, PRIMARY_CONDITION)
        rhyme_picks = draw_scored_lines(index, word, 0, RHYME_POSITION)
        other_draws = []
        for draw in range(1, N_LINE_DRAWS):
            other_draws.append(
                [
                    {
                        "condition": pick["condition"],
                        "partner": pick["partner"],
                        "from_couplet": pick["couplet"],
                        "couplet_weight": pick["couplet_weight"],
                        "id": index.lines[int(pick["line"])].id,
                        "end_word": index.lines[int(pick["line"])].end_word,
                    }
                    for pick in draw_scored_lines(index, word, draw, PRIMARY_CONDITION)
                ]
            )
        dump.append(
            {
                "word": word,
                "couplets": index.couplet_hits[word],
                "distinct_pairs": len({row["couplet"] for row in types}),
                "in_iliad": word in iliad_words,
                "primary": word in by_word,
                "types": [_type_row(row) for row in types],
                "lines": [_pick_row(index, pick) for pick in mid],
                "rhyme_position_lines": [_pick_row(index, pick) for pick in rhyme_picks],
                "other_draws": other_draws,
            }
        )
    yield {
        "type": "diagnostics",
        "diagnostics": _jsonable(
            {
                "n_qualify": len(primary),
                "n_band": len(band),
                "n_rhyme_position": rhyme_position_n,
                "n_never_iliad": never_iliad,
                "min_n": MIN_N,
                "minimum_met": len(primary) >= MIN_N,
                "n_with_at_least_five_lines": enough_for_mean,
                "couplet_span": [MIN_SEED_COUPLETS, MAX_SEED_COUPLETS],
                "per_couplet_partners": PER_COUPLET_PARTNERS,
                "primary_condition": PRIMARY_CONDITION,
                "line_draws": N_LINE_DRAWS,
                "draw_shown": 0,
                "gap": "not computed",
                "cluster_bootstrap": "not run",
                "pool": _dist_ints(pool_sizes),
                "scored_lines": _dist_ints(scored_ns),
                "families": _dist_ints(family_counts),
                "dropped_annotation": index.dropped_annotation,
                "dropped_latin": index.dropped_latin,
                "short_end_before": index.short_end_before,
                "short_end_after": index.short_end_after,
                "end_word_d": index.end_counts.get("d", 0),
                "ligature_end_words": ligature_ends,
                "aeacides_lines": index.end_counts.get("aeacides", 0),
                "verse_lines": len(index.lines),
                "poem_verse": dict(poem_verse.most_common()),
                "poem_scored": dict(poem_scored.most_common()),
                "reused_lines": reused_rows,
            }
        ),
    }
    yield {"type": "dump", "dump": _jsonable(dump)}
    yield {"type": "done"}


def iter_report_from_index(
    index: VerseIndex,
    score_of: ScoreFn,
    sense_of: Callable[[str, list[int]], Optional[float]],
    *,
    archive_sources: Optional[set[str]] = None,
    forms_by_source: Optional[dict[str, str]] = None,
) -> Iterable[dict[str, Any]]:
    """Yield status, inspection, input/output, results, outcome. Sense is injected."""
    words = eligible_words(index)
    bands = split_bands(words)
    edges = _band_edges(bands)
    draw_rng = random.Random(DRAW_SEED)
    seeds = draw_seeds(bands, draw_rng)
    yield {
        "type": "status",
        "preview": f"Scoring last-word sound for {len(seeds)} seeds and for cat…",
    }
    base_rng = random.Random(DRAW_SEED + 1)
    jobs = build_jobs(index, seeds, score_of, base_rng)

    def _sense_cat(idxs: list[int]) -> Optional[float]:
        return sense_of(INSPECTION_SEED, idxs)

    inspection = inspection_rows(index, score_of, _sense_cat)
    yield {"type": "inspection", "inspection": _jsonable(inspection)}

    outputs = []
    loose_gaps: list[float] = []
    poem_gaps: list[float] = []
    open_gaps: list[float] = []
    kept_by_source: Counter[str] = Counter()
    for job in jobs:
        kept_s = sense_of(job.word, job.kept) if job.kept else None
        loose_s = sense_of(job.word, job.loose) if job.loose else None
        poem_s = sense_of(job.word, job.poem) if job.poem else None
        loose_g = None if job.thin_chain else _gap(kept_s, loose_s, len(job.kept))
        if (
            job.poem
            and kept_s is not None
            and poem_s is not None
            and len(job.kept) >= MIN_KEPT
        ):
            poem_g: Optional[float] = kept_s - poem_s
        else:
            poem_g = None
        open_s = sense_of(job.word, job.kept_open) if len(job.kept_open) >= MIN_KEPT else None
        open_b = sense_of(job.word, job.loose_open) if job.loose_open else None
        open_g = None if len(job.kept_open) < MIN_KEPT else _gap(open_s, open_b, len(job.kept_open))
        if loose_g is not None:
            loose_gaps.append(loose_g)
        if poem_g is not None:
            poem_gaps.append(poem_g)
        if open_g is not None:
            open_gaps.append(open_g)
        for i in job.kept:
            kept_by_source[index.lines[i].source] += 1
        outputs.append(
            {
                "word": job.word,
                "band": job.band,
                "count": job.count,
                "rhyme": job.rhyme,
                "excluded": job.excluded_n,
                "class_size": job.class_size,
                "partner_degree": job.partner_degree,
                "hubs": class_hubs(index, job.roots),
                "kept": len(job.kept),
                "thin_chain": job.thin_chain,
                "scored_lines": [
                    {
                        "id": index.lines[i].id,
                        "source": index.lines[i].source,
                        "category": index.lines[i].category,
                        "book": index.lines[i].book,
                        "line_number": index.lines[i].line_number,
                        "end_word": index.lines[i].end_word,
                        "text": index.lines[i].text,
                    }
                    for i in job.kept
                ],
                "sense_mean": kept_s,
                "loose_mean": loose_s,
                "loose_gap": loose_g,
                "poem_n": len(job.poem),
                "poem_mean": poem_s,
                "poem_gap": poem_g,
                "in_mean": loose_g is not None,
            }
        )

    yield {
        "type": "io",
        "inputs": _jsonable(method_note(index, bands, len(index.lines))),
        "outputs": _jsonable(outputs),
    }
    yield {
        "type": "status",
        "preview": f"Shuffling the rhyme map {N_SHUFFLE} times…",
    }

    shuffle_rng = random.Random(DRAW_SEED + 2)
    stat_rng = random.Random(DRAW_SEED + 3)
    loose_shuf: list[float] = []
    poem_shuf: list[float] = []
    excluded_cache = {
        job.word: exclusion_set(index, job.word) | seed_couplet_lines(index, job.word)
        for job in jobs
    }
    for _perm in range(N_SHUFFLE):
        assigned = shuffle_rhyme_map(index, edges, shuffle_rng)
        perm_loose: list[float] = []
        perm_poem: list[float] = []
        for job in jobs:
            if job.thin_chain:
                continue
            picked = neighbors_under_map(
                index,
                assigned,
                job.roots or (job.rhyme,),
                excluded_cache[job.word],
                job.word,
                NEIGHBOR_K,
                shuffle_rng,
            )
            if len(picked) < MIN_KEPT or not job.loose:
                continue
            kept_s = sense_of(job.word, picked)
            loose_s = sense_of(job.word, job.loose)
            gap = _gap(kept_s, loose_s, len(picked))
            if gap is not None:
                perm_loose.append(gap)
            if job.poem and kept_s is not None:
                poem_s = sense_of(job.word, job.poem)
                if poem_s is not None and len(job.kept) >= MIN_KEPT:
                    perm_poem.append(kept_s - poem_s)
        if len(perm_loose) >= MIN_SHUFFLE_SEEDS:
            mean_l = _mean(perm_loose)
            if mean_l is not None:
                loose_shuf.append(mean_l)
        if len(perm_poem) >= MIN_SHUFFLE_SEEDS:
            mean_p = _mean(perm_poem)
            if mean_p is not None:
                poem_shuf.append(mean_p)

    loose_block = stat_block(loose_gaps, stat_rng)
    poem_block = stat_block(poem_gaps, stat_rng)
    open_block = stat_block(open_gaps, random.Random(DRAW_SEED + 4))
    loose_max = max(loose_shuf) if loose_shuf else None
    poem_max = max(poem_shuf) if poem_shuf else None
    verdict = judge(
        loose_block, poem_block, loose_max, poem_max, len(loose_shuf), open_block
    )

    couplet_sentence = (
        "Couplet vote stays unrun until every bar holds."
    )
    forms_sentence = (
        "Couplet versus blank stays unrun until every bar holds."
    )
    if verdict["holds"]:
        vote = one_vote_gap(index, jobs, sense_of)
        if vote is None:
            couplet_sentence = (
                "One vote per couplet did not produce a gap. "
                "Too few couplets cleared five lines."
            )
        else:
            couplet_sentence = (
                "One vote per couplet, using the higher Sense cosine in the pair, "
                f"moves the mean gap to {vote:.3f}."
            )
        if forms_by_source:
            split = form_gaps(index, jobs, sense_of, forms_by_source)

            def _fmt_gap(value: Optional[float]) -> str:
                if not isinstance(value, float):
                    return "unavailable"
                return f"{value:.3f}"

            forms_sentence = (
                "The same gap on desk-classified poems: "
                f"couplet {_fmt_gap(split.get('couplet'))}, "
                f"blank {_fmt_gap(split.get('blank'))}."
            )
        else:
            forms_sentence = desk_form_sentence(archive_sources or set())
            # desk_form_sentence does not compute the split when ids fail to join.
            # When they would join, the sentence already says the split is the same gap.
            # A numeric split needs forms_by_source, which the live path fills when ids match.

    results = {
        "n_seeds_drawn": len(jobs),
        "n_in_mean": len(loose_gaps),
        "n_thin_chain": sum(1 for job in jobs if job.thin_chain),
        "loose": loose_block,
        "poem": poem_block,
        "shuffle_loose": loose_shuf,
        "shuffle_poem": poem_shuf,
        "shuffle_loose_max": loose_max,
        "shuffle_poem_max": poem_max,
        "n_shuffle": len(loose_shuf),
        "without_iliad": open_block,
        "kept_by_source": dict(kept_by_source.most_common()),
        "class_distribution": _size_dist([job.class_size for job in jobs]),
        "neighbor_distribution": _size_dist([len(job.kept) for job in jobs]),
        "partner_distribution": _size_dist([job.partner_degree for job in jobs]),
        "max_class": MAX_CLASS,
        "max_neighbor_set": MAX_NEIGHBOR_SET,
    }
    summary = _summary(
        verdict, loose_block, poem_block, loose_max, poem_max, len(loose_shuf), open_block
    )
    outcome = {
        "holds": verdict["holds"],
        "bars": verdict["bars"],
        "summary": summary,
        "couplet_vote": couplet_sentence,
        "forms": forms_sentence,
    }
    yield {"type": "results", "results": _jsonable(results), "outcome": _jsonable(outcome)}
    yield {"type": "done"}


def _size_dist(values: list[int]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "min": None, "median": None, "mean": None, "max": None}
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "min": ordered[0],
        "median": ordered[len(ordered) // 2],
        "mean": sum(ordered) / len(ordered),
        "max": ordered[-1],
    }


def _summary(
    verdict: dict[str, Any],
    loose: dict[str, Any],
    poem: dict[str, Any],
    loose_max: Optional[float],
    poem_max: Optional[float],
    n_shuffle: int,
    without_iliad: Optional[dict[str, Any]] = None,
) -> str:
    def fmt(value: Any, places: int = 3) -> str:
        if not isinstance(value, (int, float)):
            return "unavailable"
        return f"{value:.{places}f}"

    open_mean = "unavailable"
    open_n = 0
    if without_iliad:
        open_mean = fmt(without_iliad.get("mean"))
        open_n = without_iliad.get("n") or 0
    measured = (
        "Exploratory. Neighbors are the poems' own couplet chains. "
        "The dictionary run is withdrawn and is not a baseline. "
        "This pass is not a confirmation. "
        "One poem group in five is reserved and is not scored here. "
        f"Mean gap {fmt(loose.get('mean'))} "
        f"(one hop from the seed couplet, minus lines matched on length and last-word frequency, n={loose.get('n')}). "
        f"Cohen's d {fmt(loose.get('d'), 2)}. "
        f"Sign-flip p {fmt(loose.get('p'), 4)}. "
        f"95% bootstrap interval {fmt(loose.get('ci_low'))} to {fmt(loose.get('ci_high'))}. "
        f"Same-poem mean gap {fmt(poem.get('mean'))} on {poem.get('n')} seed(s). "
        f"Without the Iliad, mean gap {open_mean} on {open_n} seed(s). "
        "That gap must be positive and its interval must exclude zero. "
        f"Largest of {n_shuffle} shuffled gaps {fmt(loose_max)}. "
        f"Largest shuffled same-poem gap {fmt(poem_max)}."
    )
    if verdict["holds"]:
        return "The sound–sense gap holds on this archive. " + measured
    return "The sound–sense gap does not hold on this archive. " + measured


def _jsonable(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


@lru_cache(maxsize=20000)
def rhyme_key(word: str) -> Optional[str]:
    import prosody_analyzer

    key = prosody_analyzer.get_rhyme_phones(rhyme_surface(word))
    return str(key) if key else None


def phonetic_score(seed: str, end_word: str, cache: dict[tuple[str, str], float]) -> float:
    key = (seed, end_word)
    if key in cache:
        return cache[key]
    import prosody_analyzer

    analysis = prosody_analyzer.analyze_prosody(seed, include_phoneme_sequence=True)
    try:
        raw = prosody_analyzer.phonetic_similarity(analysis, end_word, poetic=True)
        val = float(raw[0] if isinstance(raw, tuple) else raw)
    except Exception:
        val = 0.0
    cache[key] = val
    return val


def _vector(values: Any) -> Optional[list[float]]:
    if values is None:
        return None
    if isinstance(values, str):
        raw = values.strip().strip("{}[]")
        if not raw:
            return None
        try:
            return [float(part) for part in raw.split(",")]
        except ValueError:
            return None
    try:
        return [float(part) for part in values]
    except (TypeError, ValueError):
        return None


def load_poem_rows(db: Any) -> list[dict[str, Any]]:
    from sqlalchemy import text as sql_text

    result = db.execute(
        sql_text(
            """
            SELECT id, source, category, book_number, line_number, line, embedding
            FROM poem_nodes
            WHERE line IS NOT NULL AND embedding IS NOT NULL
            """
        )
    )
    rows = []
    for row in result:
        mapping = row._mapping if hasattr(row, "_mapping") else row
        emb = _vector(mapping["embedding"])
        if not emb:
            continue
        rows.append(
            {
                "id": mapping["id"],
                "source": mapping["source"],
                "category": mapping["category"],
                "book": mapping["book_number"],
                "line_number": mapping["line_number"],
                "text": mapping["line"],
                "embedding": emb,
            }
        )
    return rows


def poetry_census(db: Any) -> dict[str, Any]:
    """Counts for the tables this test does not score."""
    from sqlalchemy import text as sql_text

    not_scored: dict[str, Any] = {}
    for name in NOT_SCORED_TABLES:
        try:
            not_scored[name] = int(db.execute(sql_text(f"SELECT count(*) FROM {name}")).scalar() or 0)
        except Exception:
            not_scored[name] = None
    poem_rows = int(db.execute(sql_text("SELECT count(*) FROM poem_nodes")).scalar() or 0)
    dropped = int(
        db.execute(
            sql_text(
                """
                SELECT count(*) FROM poem_nodes
                WHERE category ILIKE '%ftn%'
                   OR category ILIKE '%index%'
                   OR category ILIKE '%remark%'
                """
            )
        ).scalar()
        or 0
    )
    return {
        "scored_table": "poem_nodes",
        "poem_nodes_rows": poem_rows,
        "dropped_footnote_index_remark": dropped,
        "not_scored": not_scored,
    }


def attach_embeddings(
    index: VerseIndex,
    rows_in_index_order: list[Optional[list[float]]],
):
    import numpy as np

    dims = Counter(len(v) for v in rows_in_index_order if v)
    if not dims:
        raise RuntimeError("No stored MiniLM vectors on the verse lines.")
    dim = dims.most_common(1)[0][0]
    mat = np.zeros((len(index.lines), dim), dtype="float32")
    good = np.zeros(len(index.lines), dtype=bool)
    for i, vec in enumerate(rows_in_index_order):
        if not vec or len(vec) != dim:
            continue
        mat[i] = np.asarray(vec, dtype="float32")
        good[i] = True
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat = mat / np.clip(norms, 1e-8, None)
    return mat, good


def embed_seed_matrix(words: list[str]):
    import numpy as np

    import ml

    if not words:
        return {}
    vecs = ml.embed(words).detach().cpu().numpy().astype("float32")
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = vecs / np.clip(norms, 1e-8, None)
    return {word: vecs[i] for i, word in enumerate(words)}


def make_sense_fn(mat, good, vectors: dict[str, Any]):
    import numpy as np

    def sense_of(word: str, idxs: list[int]) -> Optional[float]:
        vec = vectors.get(word)
        if vec is None or not idxs:
            return None
        keep = [i for i in idxs if good[i]]
        if not keep:
            return None
        sims = mat[keep] @ np.asarray(vec, dtype="float32")
        return float(sims.mean())

    return sense_of


def load_form_map(archive_sources: set[str]) -> Optional[dict[str, str]]:
    """Desk poem id → couplet|blank, only when enough ids are archive sources."""
    try:
        import json
        from pathlib import Path

        from training.round import load_active_round
        from training.scansion import classify_poem_forms

        active = load_active_round() or {}
        path = active.get("annotated_path") or active.get("raw_path")
        if not path or not Path(path).exists():
            return None
        records = []
        with Path(path).open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        forms = classify_poem_forms(records)
    except Exception:
        return None
    matched = {pid: form for pid, form in forms.items() if pid in archive_sources}
    n_b = sum(1 for form in matched.values() if form == "blank")
    if n_b < 5 or len(matched) < 5:
        return None
    return matched


_RUN_LOCK = threading.Lock()


def iter_live(db: Any) -> Iterable[dict[str, Any]]:
    """Read the archive, score real lines, yield the four sections."""
    if not _RUN_LOCK.acquire(blocking=False):
        yield {"type": "error", "error": "A run is already in progress."}
        yield {"type": "done"}
        return
    try:
        yield from _iter_live_locked(db)
    finally:
        _RUN_LOCK.release()


def _iter_live_locked(db: Any) -> Iterable[dict[str, Any]]:
    yield {"type": "status", "preview": "Reading verse lines from the archive…"}
    try:
        raw_rows = load_poem_rows(db)
    except Exception as exc:
        yield {"type": "error", "error": f"Archive read failed ({type(exc).__name__})."}
        yield {"type": "done"}
        return
    if not raw_rows:
        yield {"type": "error", "error": "The verse archive has no stored vectors."}
        yield {"type": "done"}
        return

    explore_rows = [row for row in raw_rows if not is_confirmation_row(row)]
    confirm_rows = [row for row in raw_rows if is_confirmation_row(row)]
    for row in explore_rows:
        toks = tokens_of(str(row.get("text") or ""))
        end = toks[-1] if toks else ""
        row["rhyme"] = rhyme_key(end) if end else None
    index = build_index(explore_rows, rhyme_key)
    confirm_poems = []
    seen_poems: set[str] = set()
    for row in confirm_rows:
        key = f"{row.get('source')}|{row.get('category')}|{row.get('book')}"
        if key in seen_poems:
            continue
        seen_poems.add(key)
        confirm_poems.append(key)
    try:
        index.census = poetry_census(db)
    except Exception:
        index.census = {"scored_table": "poem_nodes", "not_scored": {}}
    index.census["verse_lines_scored"] = len(index.lines)
    index.census["rows_not_used"] = index.n_skipped
    index.census["dropped_latin"] = index.dropped_latin
    index.census["dropped_annotation"] = index.dropped_annotation
    index.census["confirmation"] = {
        "seed": CONFIRM_SEED,
        "mod": CONFIRM_MOD,
        "rows": len(confirm_rows),
        "poems": confirm_poems,
        "scored": False,
    }
    index.census["iliad_lines"] = sum(1 for ln in index.lines if ln.source == ILIAD_SOURCE)
    index.census["iliad_source"] = ILIAD_SOURCE
    try:
        yield from iter_diagnostics(index)
    except Exception as exc:
        yield {"type": "error", "error": f"The run stopped ({type(exc).__name__}: {exc})"[:300]}
        yield {"type": "done"}
