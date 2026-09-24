"""Shared OCR / scrape text cleanup.

Used at insert time (db.py) and again for display (scriblerus_search)
so Sound, Sense, and the UI see the same string.
"""

from __future__ import annotations

import re

# Conservative repairs only: literal newline-as-`n` after punctuation / before a capital.
# Aggressive mid-word glues (inthe → it the, innocent → in ocent) destroyed real English
# in Pope's letters and similar prose.
_NEWLINE_AS_N_AFTER_PUNCT = re.compile(
    r"(?<=[.!?;:,…\"'”’)\]])n(?=[A-Za-z“\"'‘])"
)
_NEWLINE_AS_N_BEFORE_CAP = re.compile(r"(?<=[a-z,.!?;:\"'”’)])n(?=[A-Z])")
_NEWLINE_AS_N_LEADING = re.compile(r"(?:(?<=\s)|^)n\s*(?=[A-Z“\"'])")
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
_NEWLINE_AS_N_AFTER_PROPER = re.compile(r"([A-Z][a-z]{4,})n(by|in|of|to|at|on)\b")


def repair_newline_as_n(text: str) -> str:
    """Turn scrapers' literal 'n' stand-ins for newlines back into spaces.

    Kept narrow on purpose: broader glues deleted real letters (in/on/an/men)
    from Pope letters and other prose.
    """
    t = text
    t = _NEWLINE_AS_N_AFTER_PUNCT.sub(" ", t)
    t = _NEWLINE_AS_N_BEFORE_CAP.sub(" ", t)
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
    cleaned = cleaned.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\r", "\n").replace("\\t", " ")
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")

    cleaned = re.sub(r"[\u00ad¬∣]\n?", "", cleaned)
    cleaned = re.sub(r"(\w)∣(\w)", r"\1\2", cleaned)

    cleaned = repair_newline_as_n(cleaned)
    cleaned = re.sub(r"(?:(?<=\s)|^)(?:n\s+){1,}(?=[A-Z“\"'])", "", cleaned)

    cleaned = re.sub(r"\s*\[\d{1,4}\]\s*$", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\[\d{1,4}\]", "", cleaned)
    cleaned = re.sub(r"^\s*p\.\s*\d+\.?\s*$", "", cleaned, flags=re.MULTILINE | re.IGNORECASE)
    cleaned = re.sub(r"\s+p\.\s*\d+\.?\s*$", "", cleaned, flags=re.MULTILINE | re.IGNORECASE)

    lines = [re.sub(r" +", " ", line).strip(" \\") for line in cleaned.split("\n")]
    lines = [line for line in lines if line and not re.fullmatch(r"\[?\d{1,4}\]?", line)]
    return "\n".join(lines)
