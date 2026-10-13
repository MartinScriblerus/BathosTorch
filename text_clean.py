"""Shared OCR / scrape text cleanup.

Used at insert time (db.py) and again for display (scriblerus_search)
so Sound, Sense, and the UI see the same string.
"""

from __future__ import annotations

import re

# ECCO / UMich dumps often embed the two-character sequence \n as a soft
# line-wrap marker inside a sentence (not a real newline). Treat those as
# spaces — never as the letter "n", and never as a hard break.
_ESCAPED_NEWLINE = re.compile(r"\\r\\n|\\n|\\r")

# Memoirs-style glued newline-as-n — only when `n` is clearly not a letter
# of an English word. Broad patterns like (?<=[a-z])n(?=[A-Z]) ate "in"/"an";
# (?<=["”])n(?=[a-z]) ate "never"/"nine" after opening quotes.
_NEWLINE_AS_N_AFTER_STOP = re.compile(r"(?<=[.!?…])n(?=[A-Z“\"'‘])")
_NEWLINE_AS_N_LEADING = re.compile(r"(?:(?<=\s)|^)n(?=[A-Z“\"'‘])")
# Memoirs-style glued starts: "nfirst hint…" / "nFaithfully…"
_NEWLINE_AS_N_LEADING_LOWER = re.compile(
    r"(?:(?<=\s)|^)n(?=("
    r"first|then|than|that|this|with|from|for|the|and|but|not|when|where|"
    r"which|their|there|these|those|upon|into|without|within|through|"
    r"between|before|because|faithfully|constantly|accompany|all|its"
    r")\b)",
    re.IGNORECASE,
)
# Long glued tokens only (avoid short rights like "the"/"in" that eat real final-n words).
_NEWLINE_AS_N_BEFORE_LONG = re.compile(
    r"(?<=[a-z]{3})n(?=(?:"
    r"without|through|between|before|because|another|against|"
    r"within|whether|whereas|whatever|themselves|something|"
    r"faithfully|constantly|accompany|alterations"
    r")\b)",
    re.IGNORECASE,
)
# "wouldnfaithfully" / "couldnconstantly" — modal + glued adverb (Memoirs).
_NEWLINE_AS_N_MODAL = re.compile(
    r"\b(would|could|should|shall|might|must|had|has)n(?=("
    r"faithfully|constantly|accompany|without|through|between|before|"
    r"because|another|against|within|first|then|that|this|with|from"
    r")\b)",
    re.IGNORECASE,
)
# "Portraitsnby" — proper noun glued to a short preposition.
_NEWLINE_AS_N_AFTER_PROPER = re.compile(r"([A-Z][a-z]{4,})n(by|of|to|at)\b")


def repair_newline_as_n(text: str) -> str:
    """Turn scrapers' literal 'n' stand-ins for newlines back into spaces.

    Kept narrow on purpose: broader glues deleted real letters (in/on/an,
    never/nine after quotes) from Gulliver, Tub, Miscellanies, etc.
    """
    t = text
    t = _NEWLINE_AS_N_AFTER_STOP.sub(" ", t)
    t = _NEWLINE_AS_N_LEADING.sub("", t)
    t = _NEWLINE_AS_N_LEADING_LOWER.sub("", t)
    t = _NEWLINE_AS_N_BEFORE_LONG.sub(" ", t)
    t = _NEWLINE_AS_N_MODAL.sub(r"\1 ", t)
    t = _NEWLINE_AS_N_AFTER_PROPER.sub(r"\1 \2", t)
    return t


_APPARATUS_LINE = re.compile(
    r"""
    ^\s*
    (?:
        \[? \d{1,4} \]? \.?          # 12  [12]  12.
      | ver\.? \s* \d* \.?           # Ver.  Ver. 12
      | [\[\]\{\}\(\)]+              # stray braces from dual-column notes
    )
    \s*$
    """,
    re.IGNORECASE | re.VERBOSE,
)


def is_apparatus_line(text: str | None) -> bool:
    """True for empty rows, printed line numbers, and brace crumbs.

    These look like scrape residue in the UI and should not be stored
    as verse or searched as Sense/Sound hits.
    """
    if text is None:
        return True
    stripped = str(text).strip()
    if not stripped:
        return True
    if stripped in {"—", "–", "-", "|", "/", "\\"}:
        return True
    return bool(_APPARATUS_LINE.match(stripped))


_CONTENTS_HEAD = re.compile(r"(?i)^\s*(the\s+)?contents\b")
_MEMOIRS_TITLE = re.compile(r"(?i)memoirs of the extraordinary life")


def is_title_or_contents_line(text: str | None) -> bool:
    """True for TOC/title-page blobs (not verse, not a usable Sense hit)."""
    if is_apparatus_line(text):
        return True
    stripped = str(text).strip()
    if _MEMOIRS_TITLE.search(stripped):
        return True
    if _CONTENTS_HEAD.search(stripped):
        return True
    letters = re.sub(r"[^A-Za-z]", "", stripped)
    if len(letters) >= 24:
        upper = sum(1 for c in letters if c.isupper())
        if upper / len(letters) >= 0.62:
            return True
    return False


def clean_display_text(text: str) -> str:
    """Normalize scraper junk but keep poetic line breaks."""
    if not text:
        return ""
    cleaned = str(text)
    # Soft-wrap markers in ECCO dumps → spaces (not the letter n, not hard breaks).
    cleaned = _ESCAPED_NEWLINE.sub(" ", cleaned)
    cleaned = cleaned.replace("\\t", " ")
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")

    cleaned = re.sub(r"[\u00ad¬∣]\n?", "", cleaned)
    cleaned = re.sub(r"(\w)∣(\w)", r"\1\2", cleaned)
    # ECCO/TCP soft hyphen is often a plain ASCII pipe: Foun|dation → Foundation.
    cleaned = re.sub(r"(?<=[A-Za-z])\|(?=[A-Za-z])", "", cleaned)

    cleaned = repair_newline_as_n(cleaned)
    # Stray "n The" after a soft wrap that lost its backslash.
    cleaned = re.sub(r"(?:(?<=\s)|^)(?:n\s+){1,}(?=[A-Z“\"'])", "", cleaned)

    cleaned = re.sub(r"\s*\[\d{1,4}\]\s*$", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\[\d{1,4}\]", "", cleaned)
    cleaned = re.sub(r"^\s*p\.\s*\d+\.?\s*$", "", cleaned, flags=re.MULTILINE | re.IGNORECASE)
    cleaned = re.sub(r"\s+p\.\s*\d+\.?\s*$", "", cleaned, flags=re.MULTILINE | re.IGNORECASE)

    lines = [re.sub(r" +", " ", line).strip(" \\") for line in cleaned.split("\n")]
    lines = [line for line in lines if line and not re.fullmatch(r"\[?\d{1,4}\]?", line)]
    return "\n".join(lines)


_STRONG_VERSE_STOP = re.compile(r"[.!?…;:][\"'”’)\]]*\s*$")
_DANGLING_LINE_END = re.compile(
    r"(?i)\b(to|of|and|or|a|an|the|in|on|with|from|by|where|than|as|for|at|"
    r"into|unto|upon|over|under|their|his|her|its|our|your|my)$"
)
# Soft max words for one coalesced pentameter-ish cell (allows alexandrines).
_VERSE_CRUMB_MAX_WORDS = 14

# Period after these tokens is abbreviation, not a Sense/verse sentence stop.
# ``cent.`` (per cent.) is the Sir Balaam / Moral Essays case.
_ABBREV_BEFORE_DOT = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "st",
        "prof",
        "rev",
        "hon",
        "gen",
        "col",
        "sgt",
        "viz",
        "etc",
        "vol",
        "&c",
        "cent",
        "esq",
        "jr",
        "sr",
    }
)
_ABBREV_PERIOD_TAIL = re.compile(
    r"([A-Za-z&]+)\.[\s\"'\u201c\u201d\u2018\u2019)\]]*$"
)


def ends_with_abbrev_period(text: str | None) -> bool:
    """True when the line's final ``.`` is ``Mr.`` / ``cent.`` / ``&c.`` &c., not a stop."""
    t = (text or "").strip()
    if not t:
        return False
    m = _ABBREV_PERIOD_TAIL.search(t)
    if not m:
        return False
    return m.group(1).lower() in _ABBREV_BEFORE_DOT


def _verse_word_count(line: str) -> int:
    return len(re.findall(r"[A-Za-z']+", line or ""))


def should_join_verse_crumb(left: str, right: str) -> bool:
    """True when ``left`` + ``right`` look like one broken scrape line, not two verses."""
    a = (left or "").strip()
    b = (right or "").strip()
    if not a or not b:
        return False
    # ``…cent.`` + ``per cent.,`` — abbrev period is not a crumb barrier.
    if ends_with_abbrev_period(a):
        if _verse_word_count(a) + _verse_word_count(b) <= _VERSE_CRUMB_MAX_WORDS:
            return True
    elif _STRONG_VERSE_STOP.search(a):
        return False
    if _verse_word_count(a) + _verse_word_count(b) > _VERSE_CRUMB_MAX_WORDS:
        return False
    if _DANGLING_LINE_END.search(a):
        return True
    if _verse_word_count(a) <= 3:
        return True
    if _verse_word_count(b) <= 2:
        return True
    # Continuation of an open line (enjambed lowercase start).
    if b[:1].islower():
        return True
    return False


def coalesce_verse_crumbs(lines: list[str]) -> list[str]:
    """Join HTML-wrap shards into reading lines (Dunciad ``…dogs to`` + ``Thames,``)."""
    out: list[str] = []
    for raw in lines:
        line = clean_display_text(raw or "").strip()
        if not line:
            continue
        if out and should_join_verse_crumb(out[-1], line):
            out[-1] = f"{out[-1].rstrip()} {line.lstrip()}"
            out[-1] = re.sub(r" +", " ", out[-1]).strip()
        else:
            out.append(line)
    return out


def looks_like_index_blob(text: str | None) -> bool:
    """True for TOC/index dump rows that landed in poem_nodes (Dunciad apparatus)."""
    t = (text or "").strip()
    if len(t) < 120:
        return False
    if re.search(r"(?i)its nymphs|\bibid\b|good sense grammar", t):
        return True
    # Dense page-number debris: many bare integers in one "line".
    nums = re.findall(r"\b\d{2,4}\b", t)
    if len(t) > 160 and len(nums) >= 4:
        return True
    return False
