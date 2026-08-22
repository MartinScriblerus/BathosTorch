"""Shared OCR / scrape text cleanup.

Used at insert time (db.py) and again for display (scriblerus_search)
so Sound, Sense, and the UI see the same string.
"""

from __future__ import annotations

import re

_NEWLINE_AS_N_AFTER_PUNCT = re.compile(
    r"(?<=[.!?;:,…\"'”’)\]])n(?=[A-Za-z“\"'‘])"
)
_NEWLINE_AS_N_BEFORE_CAP = re.compile(r"(?<=[a-z])n(?=[A-Z])")
_NEWLINE_AS_N_LEADING = re.compile(r"(?:(?<=\s)|^)n\s*(?=[A-Z“\"'])")
_NEWLINE_AS_N_BEFORE_WORD = re.compile(
    r"(?<=[a-z]{3})n(?=(?:"
    r"without|through|between|before|because|another|against|"
    r"within|whether|whereas|whatever|themselves|something|"
    r"which|where|there|these|those|their|them|then|than|that|"
    r"with|from|have|into|upon|your|were|what|when|whom|"
    r"and|the|for|not|but|his|her|him|has|had|was|are|you|our|"
    r"all|any|can|each|even|ever|more|most|much|only|over|some|such|very|yet|of"
    r")\b)",
    re.IGNORECASE,
)
_NEWLINE_AS_N_TO = re.compile(r"(?<=[a-z]{3})(?<!i)n(?=to\b)", re.IGNORECASE)
_NEWLINE_AS_N_SHORT_LEFT = re.compile(
    r"\b(of|to|in|on|or|as|at|an|by|if|is|it|no|so|up|he|me|my|we|us)n(?=[a-z]{3,})",
    re.IGNORECASE,
)


def repair_newline_as_n(text: str) -> str:
    """Turn scrapers' literal 'n' stand-ins for newlines back into spaces."""
    t = text
    t = _NEWLINE_AS_N_AFTER_PUNCT.sub(" ", t)
    t = _NEWLINE_AS_N_BEFORE_CAP.sub(" ", t)
    t = _NEWLINE_AS_N_LEADING.sub("", t)
    t = _NEWLINE_AS_N_BEFORE_WORD.sub(" ", t)
    t = _NEWLINE_AS_N_TO.sub(" ", t)
    t = _NEWLINE_AS_N_SHORT_LEFT.sub(r"\1 ", t)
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
    cleaned = re.sub(r"(?:(?<=\s)|^)(?:n\s+){1,}(?=[A-Za-z“\"'])", "", cleaned)
    cleaned = re.sub(r"\s+n(?:\s+n)+\s+", " ", cleaned)

    cleaned = re.sub(r"\s*\[\d{1,4}\]\s*$", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*p\.\s*\d+\.?\s*$", "", cleaned, flags=re.MULTILINE | re.IGNORECASE)
    cleaned = re.sub(r"\s+p\.\s*\d+\.?\s*$", "", cleaned, flags=re.MULTILINE | re.IGNORECASE)

    lines = [re.sub(r" +", " ", line).strip(" \\") for line in cleaned.split("\n")]
    lines = [line for line in lines if line and not re.fullmatch(r"\[?\d{1,4}\]?", line)]
    return "\n".join(lines)
