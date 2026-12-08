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


# A fragment counts as its own word only when ECCO has seen it often.
# "tion" (a few hundred) is the broken half of "mention", not a word.
# The healed form can be rarer ("threatning", "sonnets").
_N_SPLIT_FRAGMENT_MIN = 1000
_N_SPLIT_HEALED_MIN = 100
_N_SPLIT = re.compile(r"\b([A-Za-z][A-Za-z']{0,14}) ([A-Za-z][A-Za-z']{1,14})\b")
# A dropped opening n leaves a lowercase token ECCO has barely seen
# (uptial, ightly). A real word stays (omen, ether). Five is the
# period-vocab floor for "this form exists."
_LEADING_N_BARE_MAX = 5
_LEADING_N_WORD = re.compile(r"\b([a-z][a-z']{4,})\b")
_APOSTROPHE = frozenset({"'", "’", "‘", "´"})


def _join_split_n(match: re.Match[str]) -> str:
    """Put back an n that a soft-wrap stored as a space: ``me tion`` → ``mention``."""
    left, right = match.group(1), match.group(2)
    try:
        from training.period_vocab import ecco_freq
    except Exception:
        return match.group(0)
    healed = f"{left}n{right}"
    if ecco_freq(healed) < _N_SPLIT_HEALED_MIN:
        return match.group(0)
    left_word = ecco_freq(left) >= _N_SPLIT_FRAGMENT_MIN
    right_word = ecco_freq(right) >= _N_SPLIT_FRAGMENT_MIN
    if left_word and right_word:
        return match.group(0)
    letter = "N" if left.isupper() and right.isupper() else "n"
    return f"{left}{letter}{right}"


def repair_split_n(text: str) -> str:
    """Rejoin a word whose letter n was saved as a space.

    Peri Bathous stored ``me tion`` and ``whe ever``. Two real words
    (``in deed``) stay apart. A pair that does not rejoin does not
    swallow the next word (``mother to gue`` is tongue, not mothernto).
    """
    if not text or " " not in text:
        return text
    parts: list[str] = []
    cursor = 0
    while cursor < len(text):
        match = _N_SPLIT.search(text, cursor)
        if match is None:
            parts.append(text[cursor:])
            break
        joined = _join_split_n(match)
        if joined == match.group(0):
            # The right token may be the left half of the real split.
            parts.append(text[cursor : match.start() + len(match.group(1))])
            cursor = match.start() + len(match.group(1))
            continue
        parts.append(text[cursor : match.start()])
        parts.append(joined)
        cursor = match.end()
    return "".join(parts)


def should_join_split_word(left: str, right: str) -> bool:
    """Join two chunks only when a hyphen or corpus evidence supports one word."""
    a = (left or "").rstrip()
    b = (right or "").lstrip()
    if a.endswith(("-", "\u00ad")):
        return True

    left_match = re.search(r"([A-Za-z']+)$", a)
    right_match = re.match(r"([A-Za-z']+)", b)
    if not left_match or not right_match or not right_match.group(1)[:1].islower():
        return False

    left_word = left_match.group(1)
    right_word = right_match.group(1)
    if not 1 <= len(left_word) <= 4:
        return False
    try:
        from training.period_vocab import ecco_freq
    except Exception:
        return False

    if ecco_freq(left_word + right_word) < _N_SPLIT_HEALED_MIN:
        return False
    return not (
        ecco_freq(left_word) >= _N_SPLIT_FRAGMENT_MIN
        and ecco_freq(right_word) >= _N_SPLIT_FRAGMENT_MIN
    )


def repair_dropped_leading_n(text: str) -> str:
    """Put back an opening n that the scrape dropped: ``uptial`` → ``nuptial``.

    Only a lowercase token ECCO does not know, whose n-form it does.
    ``umber'd`` stays (the apostrophe-d is umbered, not numbered).
    ``in oxious`` is left for the space-n join (innoxious).
    """
    if not text:
        return text
    try:
        from training.period_vocab import ecco_freq
    except Exception:
        return text

    def repl(match: re.Match[str]) -> str:
        tok = match.group(1)
        nxt = text[match.end() : match.end() + 2]
        if nxt[:1] in _APOSTROPHE and nxt[1:2].lower() == "d":
            return tok
        if ecco_freq(tok) >= _LEADING_N_BARE_MAX:
            return tok
        healed = "n" + tok
        if ecco_freq(healed) < _N_SPLIT_HEALED_MIN:
            return tok
        prev = re.search(r"([A-Za-z']+)\s+$", text[: match.start()])
        # "in oxious" is innoxious; "or atus" is ornatus. Prefixing n
        # would make a different word.
        if prev and ecco_freq(prev.group(1) + "n" + tok) >= _LEADING_N_BARE_MAX:
            return tok
        return healed

    return _LEADING_N_WORD.sub(repl, text)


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


# Wikisource / TCP scrape chrome — not Club prose. Matches whole rows or
# sentence fragments left after a long editorial note was tokenized.
_SCRAPE_META_LINE = re.compile(
    r"(?i)"
    r"https?://\S+"
    r"|www\.\S+"
    r"|en\.wikisource\.org"
    r"|while this work is included within the works of the rev"
    r"|is not attributed to anyone other than"
    r"|see the note regarding this poem"
    r"|benjamin motte to jonathan swift attributing"
)


def is_scrape_metadata_line(text: str | None) -> bool:
    """True for Wikisource editorial notes, bare URLs, and TCP chrome."""
    if text is None:
        return True
    stripped = str(text).strip()
    if not stripped:
        return True
    if _SCRAPE_META_LINE.search(stripped):
        return True
    # A row that is only a URL path / wiki title crumb.
    if re.fullmatch(r"https?://\S+", stripped):
        return True
    return False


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
    if is_scrape_metadata_line(stripped):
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


_ZERO_WIDTH = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
_SPACE_BEFORE_PUNCT = re.compile(r"(?<=[A-Za-z0-9)\u201d\u2019'])\s+([,;:.!?])(?=\s|$)")
_SPLIT_DROP_CAP = re.compile(r"^(\s*)([A-Z]) ([A-Z][a-z]{3,})\b")


def repair_split_drop_cap(text: str) -> str:
    """Rejoin an initial capital stored apart (``H Appiness`` → ``Happiness``).

    Joined only when the corpus knows the whole word and does not know
    the capital as a word of its own (``A Man`` stays).
    """
    match = _SPLIT_DROP_CAP.match(text or "")
    if not match or match.group(2) in {"A", "I", "O"}:
        return text
    try:
        from training.period_vocab import ecco_freq
    except Exception:
        return text
    word = match.group(2) + match.group(3).lower()
    if ecco_freq(word.lower()) < _N_SPLIT_HEALED_MIN:
        return text
    return match.group(1) + match.group(2) + match.group(3).lower() + text[match.end():]


# Dunciad HTML left the CSS class name in the text: ``…weighs, inline Virg.``
# Also glued forms: ``inlineVirg.`` / ``inlineAREDE.]`` / ``inline"Charles``.
# Keep a real lowercase use (``an inline gloss``). ``(?-i:[A-Z…])`` so
# IGNORECASE does not treat ``gloss`` as a capital follow.
_INLINE_HTML_LEAK = re.compile(
    r"""
    (?:
        # class + short marginal cite (keep the comma before it)
        \s* \binline\b \s*
        (?:Virg|Hor(?:at)?|Milton|Pers|Ov(?:id)?|Juv(?:enal)?) \.?
      | (?<![A-Za-z]) inline (?=(?-i:[A-Z"“‘']))         # inlineVirg / inline"
      | (?<![A-Za-z]) \binline\b (?=\s+(?-i:[A-Z"“‘']))  # Angel inline To
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)


def strip_inline_html_leak(text: str) -> str:
    """Remove scraped ``inline`` class crumbs (and ``inline Virg.`` cite tails)."""
    if not text:
        return ""
    return _INLINE_HTML_LEAK.sub("", text)


# ECCO/TCP gap markers where Greek (etc.) never made it into the dump
# (``<span class="gap">〈 in non-Latin alphabet 〉``). Real Greek already in
# the text (Νοῦς) is never wrapped this way — leave those alone. Do not
# delete the gap: that leaves broken English ("in the, or the art of…").
_NON_LATIN_STANDIN = re.compile(
    r"(?:〈\s*(?:in\s+non-Latin\s+alphabet|◊)\s*〉\s*)+",
    re.IGNORECASE,
)


def strip_non_latin_standins(text: str) -> str:
    """Replace ECCO non-Latin gaps with ``[Gk.]``; keep real Greek letters."""
    if not text:
        return ""
    cleaned = _NON_LATIN_STANDIN.sub("[Gk.]", text)
    return re.sub(r"[ \t]{2,}", " ", cleaned)


def clean_display_text(text: str) -> str:
    """Normalize scraper junk but keep poetic line breaks."""
    if not text:
        return ""
    cleaned = str(text)
    # Historical long-s (ſ) is a typographic s, not the letter f.
    cleaned = cleaned.replace("\u017f", "s")
    # Soft-wrap markers in ECCO dumps → spaces (not the letter n, not hard breaks).
    cleaned = _ESCAPED_NEWLINE.sub(" ", cleaned)
    cleaned = cleaned.replace("\\t", " ")
    cleaned = _ZERO_WIDTH.sub("", cleaned)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")

    cleaned = re.sub(r"[\u00ad¬∣]\n?", "", cleaned)
    cleaned = re.sub(r"(\w)∣(\w)", r"\1\2", cleaned)
    # ECCO/TCP soft hyphen is often a plain ASCII pipe: Foun|dation → Foundation.
    cleaned = re.sub(r"(?<=[A-Za-z])\|(?=[A-Za-z])", "", cleaned)

    cleaned = strip_inline_html_leak(cleaned)
    cleaned = strip_non_latin_standins(cleaned)
    cleaned = repair_newline_as_n(cleaned)
    # ``me\ntion`` has already become ``me tion``. Put the letter back
    # when the two halves are one word.
    cleaned = repair_split_n(cleaned)
    cleaned = repair_dropped_leading_n(cleaned)
    # Stray "n The" after a soft wrap that lost its backslash.
    cleaned = re.sub(r"(?:(?<=\s)|^)(?:n\s+){1,}(?=[A-Z“\"'])", "", cleaned)

    cleaned = re.sub(r"\s*\[\d{1,4}\]\s*$", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\[\d{1,4}\]", "", cleaned)
    cleaned = re.sub(r"^\s*p\.\s*\d+\.?\s*$", "", cleaned, flags=re.MULTILINE | re.IGNORECASE)
    cleaned = re.sub(r"\s+p\.\s*\d+\.?\s*$", "", cleaned, flags=re.MULTILINE | re.IGNORECASE)

    lines = [re.sub(r" +", " ", line).strip(" \\") for line in cleaned.split("\n")]
    lines = [_SPACE_BEFORE_PUNCT.sub(r"\1", line) for line in lines]
    lines = [line for line in lines if line and not re.fullmatch(r"\[?\d{1,4}\]?", line)]
    return repair_split_drop_cap("\n".join(lines))


_STRONG_VERSE_STOP = re.compile(r"[.!?…;:][\"'”’)\]]*\s*$")
_DANGLING_LINE_END = re.compile(
    r"(?i)\b(to|of|and|or|a|an|the|in|on|with|from|by|where|than|as|for|at|"
    r"into|unto|upon|over|under|their|his|her|its|our|your|my)$"
)


def line_ends_dangling(text: str | None) -> bool:
    """True when the line stops on a function word (``…no other than``)."""
    return bool(_DANGLING_LINE_END.search((text or "").strip()))
# Soft max words for one coalesced pentameter-ish cell (allows alexandrines).
_VERSE_CRUMB_MAX_WORDS = 14

# Period after these tokens is abbreviation, not a Sense/verse sentence stop.
# ``cent.`` (per cent.) is the Sir Balaam / Moral Essays case.
# ``ver.`` / ``vv.`` are verse cues in Warburton / Dunciad notes ("from ver. 19").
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
        "ver",
        "vv",
        "cf",
        "ibid",
        "ib",
        "p",
        "pp",
        "ll",
    }
)
# Multi-dot Latin / editorial abbrevs. Token-before-dot alone would see ``e.``
# in ``i.e.`` and amputate Warburton lemmas (``Alike in ignorance, &c. ] i.e.``).
_DOTTED_LATIN_ABBREV_TAIL = re.compile(
    r"(?i)\b(?:i\.e|e\.g|a\.d|b\.c|n\.b|q\.v|p\.s|v\.i|v\.s)\."
    r"[\s\"'\u201c\u201d\u2018\u2019)\]]*$"
)
_ABBREV_PERIOD_TAIL = re.compile(
    r"([A-Za-z&]+)\.[\s\"'\u201c\u201d\u2018\u2019)\]]*$"
)


def ends_with_abbrev_period(text: str | None) -> bool:
    """True when the line's final ``.`` is ``Mr.`` / ``cent.`` / ``&c.`` / ``i.e.``, not a stop."""
    t = (text or "").strip()
    if not t:
        return False
    if _DOTTED_LATIN_ABBREV_TAIL.search(t):
        return True
    m = _ABBREV_PERIOD_TAIL.search(t)
    if not m:
        return False
    return m.group(1).lower() in _ABBREV_BEFORE_DOT


# Title / honorific crumbs from NLTK ``sent_tokenize`` (Pope letters ``than Mr.`` /
# ``As for Mrs.``). Not ``&c.`` / ``etc.`` — those often close a letter.
_TITLE_ABBREV_MERGE = frozenset(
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
        "esq",
        "jr",
        "sr",
    }
)


def abbrev_token_at_end(text: str | None) -> str:
    """Lowercased token before a final abbreviation period, else empty."""
    t = (text or "").strip()
    if not t:
        return ""
    m = _ABBREV_PERIOD_TAIL.search(t)
    if not m:
        return ""
    tok = m.group(1).lower()
    return tok if tok in _ABBREV_BEFORE_DOT else ""


def should_merge_abbrev_sentence_crumb(left: str | None, right: str | None) -> bool:
    """True when ``left`` was amputated on a title abbrev and ``right`` continues it.

    ``…than Mr.`` + ``Gay and my Lady…`` → merge. ``Your, &c.`` + next letter → not.
    """
    ab = abbrev_token_at_end(left)
    if ab not in _TITLE_ABBREV_MERGE:
        return False
    nxt = (right or "").strip()
    if not nxt:
        return False
    # Continuation of the name / phrase after Mr./Mrs./Dr.…
    # Underscore runs are TCP redactions names (``Mr. _____ _____``).
    return nxt[0].isalpha() or nxt[0] in "_*"


_NOTE_MARKER = re.compile(r"\s*\[\s*\d{1,3}\s*\]")


def strip_note_markers(text: str) -> str:
    """Drop editor footnote anchors (``[ 3 ]``) left inline by the web source."""
    out = _NOTE_MARKER.sub("", text or "")
    return re.sub(r"\s+([.,;:!?])", r"\1", out) if out != text else out


def is_broken_page_continuation(previous: str, following: str) -> bool:
    """True when two ECCO prose chunks are one sentence split by a page."""
    p = " ".join((previous or "").split()).strip()
    f = " ".join((following or "").split()).strip()
    if not p or not f:
        return False
    if re.search(r"[.!?…][\"'”’)\]]*\s*$", p):
        return False
    if p[-1:] in {",", ":", ";"}:
        return True
    if f[:1].islower():
        return True
    return bool(
        re.match(
            r"(?i)^(?:that|of the|in the|with|from|by|to|and|but|nor|or|as|"
            r"which|who|whom|whose|so|then|therefore)\b",
            f,
        )
    )


def split_sentences(text: str) -> list[str]:
    """Split on . ! ? …, leaving abbreviation periods inside the sentence.

    Do not start a new sentence on a lowercase letter. Augustan prose often
    continues after ``!`` / ``?`` (Gulliver ``views! that a prince…``); treating
    that bang as a hard stop made Motif focus open mid-clause.
    """
    t = " ".join((text or "").split())
    if not t:
        return []
    parts: list[str] = []
    start = 0
    i = 0
    closers = "\"'”’)”"
    while i < len(t):
        if t[i] in ".!?…":
            end = i + 1
            while end < len(t) and t[end] in closers:
                end += 1
            chunk = t[start:end]
            if t[i] == "." and ends_with_abbrev_period(chunk):
                i += 1
                continue
            if end == len(t) or t[end].isspace():
                j = end
                while j < len(t) and t[j].isspace():
                    j += 1
                # Lowercase continuation = same rhetorical period, not a new sentence.
                if j < len(t) and t[j].islower():
                    i += 1
                    continue
                piece = chunk.strip()
                if piece:
                    parts.append(piece)
                while end < len(t) and t[end].isspace():
                    end += 1
                start = end
                i = end
                continue
        i += 1
    tail = t[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _verse_word_count(line: str) -> int:
    return len(re.findall(r"[A-Za-z']+", line or ""))


def short_exclamation_head(line: str) -> bool:
    """True for a shard like ``Blest paper-credit!``, not a finished verse line.

    Cap is 5 so Moral Essays ``The same for ever!`` still rejoins
    ``and described by all`` (4 words). Longer closed lines stay out
    (``Ye gods! shall Cibber's son, without rebuke!``).
    """
    a = (line or "").strip()
    if not a or a.rstrip()[-1:] not in "!?":
        return False
    if re.match(r"(?i)^(\d+\b|[A-Z]\.\s)|inline\b", a):
        return False
    return _verse_word_count(a) <= 5


def should_join_verse_crumb(left: str, right: str) -> bool:
    """True when ``left`` + ``right`` look like one broken scrape line, not two verses.

    Word-count is a cutoff for *further* joining of ordinary lines. It does not
    block filling out a broken edge (lowercase wrap, dangling preposition,
    short shard) at the front or back of the hit.
    """
    a = (left or "").strip()
    b = (right or "").strip()
    if not a or not b:
        return False
    # ``…cent.`` + ``per cent.,`` — abbrev period is not a crumb barrier.
    if ends_with_abbrev_period(a):
        if _verse_word_count(a) + _verse_word_count(b) <= _VERSE_CRUMB_MAX_WORDS:
            return True
    elif _STRONG_VERSE_STOP.search(a):
        # A short exclamation split from the rest of its own line
        # ("Blest paper-credit!" / "last and best supply!").
        # A short period is a citation crumb ("Virg." / "ibid."), not that split.
        if (
            short_exclamation_head(a)
            and b[:1].islower()
            and _verse_word_count(a) + _verse_word_count(b) <= _VERSE_CRUMB_MAX_WORDS
        ):
            return True
        return False
    # Fill-out: complete the broken edge — never word-gated.
    if b[:1].islower():
        return True
    if _DANGLING_LINE_END.search(a):
        return True
    if _verse_word_count(a) <= 3 or _verse_word_count(b) <= 2:
        return True
    # Further text: two ordinary lines stay apart past the crumb budget.
    return False


def coalesce_verse_crumbs(lines: list[str]) -> list[str]:
    """Join HTML-wrap shards into reading lines (Dunciad ``…dogs to`` + ``Thames,``)."""
    out: list[str] = []
    for raw in lines:
        line = clean_display_text(raw or "").strip()
        if not line:
            continue
        if out and should_join_verse_crumb(out[-1], line):
            # Bare ``.`` / ``;`` crumbs glue without a space (``Queen`` + ``.``).
            if re.fullmatch(r"[.!?;:,]+", line):
                out[-1] = f"{out[-1].rstrip()}{line}"
            else:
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


# Later-editor life/notes that leak into Volume One poem buckets (Elwin,
# Johnson, Wakefield attributions, Guardian criticism, &c.).
_EDITOR_PROSE_IN_VERSE = re.compile(
    r"(?i)\b("
    r"pope'?s?|philips|johnson|warburton|bowles|warton|wakefield|spence|"
    r"voltaire|tonson|guardian|biograph|criticism|versification|"
    r"de\s*quincey|caryll|theocritus|ecologues?|versifiers|satirist|"
    r"scoffing critic|indubitably|oversights|english critics|"
    r"especial credit|lyric measure|warbler|accuser|"
    r"inferior to the pastorals|mr\.\s*pope|dr\.\s*johnson|eulogium|"
    r"contemporary criticism|self-love is blind|anonymously|conjectures|"
    r"biographers|table talk|cowper|lord kames|gray remarks|"
    r"mechanic art|harsh cadence|harmonious poet|english trumpet|"
    r"tuning his lines|later pieces|stock ideas|sarcastic vein|"
    r"incongruities|commenced with no\.?|again at ver"
    r")\b"
)
_PAGE_MARKER = re.compile(r"(?i)^\[?\s*pg\.?\s*\d+\s*\]?$")
# Dunciad-style footnote stored as a poem row: "Ver . 473. Make Nature still ] …"
_EDITOR_NOTE_LEAD = re.compile(r"(?i)^\s*ver\s*\.\s*\d+\b")
_EDITOR_FRAGMENT = re.compile(
    r"(?i)^("
    r"a freedom, a flow|"
    r"these papers|"
    r"in no\.|"
    r"\d+, and in no|"
    r"said voltaire|"
    r"this i had from|"
    r"nature scarce affords|"
    r"the english critics|"
    r"the absurdities|"
    r"the nicest observers|"
    r"the defence, which|"
    r"this part, however|"
    r"in true poetic|"
    r"he told spence|"
    r"he certainly went|"
    r"he has reduced|"
    r"he has employed|"
    r"he does, indeed|"
    r"he took especial|"
    r"his eclogues|"
    r"his stanza"
    r")"
)
_ANNOTATOR_NAMES = r"(?:Wakefield|Warburton|Bowles|Warton|Johnson|Elwin)"
# ``appears.—Wakefield.`` → keep the verse stop.
_ANNOTATOR_AFTER_STOP = re.compile(
    rf"\s*\.\s*[—–\-]\s*{_ANNOTATOR_NAMES}\.?\s*$",
    re.IGNORECASE,
)
# ``appears—Wakefield.`` / ``appears — Wakefield``
_ANNOTATOR_DASH_TAIL = re.compile(
    rf"\s*[—–\-]\s*{_ANNOTATOR_NAMES}\.?\s*$",
    re.IGNORECASE,
)


def strip_annotator_attribution(text: str | None) -> str:
    """Drop trailing ``.—Wakefield.``-style editor tags from otherwise good verse."""
    t = (text or "").strip()
    if not t:
        return ""
    if _ANNOTATOR_AFTER_STOP.search(t):
        return _ANNOTATOR_AFTER_STOP.sub(".", t).strip()
    return _ANNOTATOR_DASH_TAIL.sub("", t).strip()


# Volume One poem ingest only — long Elwin essay rows; not a Sense search gate
# (couplets / prose Motif poles are routinely >95 chars).
_VOLUME_ONE_POEM_MAX_CHARS = 95


def is_editor_prose_in_verse(text: str | None) -> bool:
    """True for later-editor prose / page crumbs wrongly stored as poem lines.

    Volume One Gutenberg HTML nests Elwin/Johnson notes inside pastoral
    poem spans; those must not become Club Sense hits. Length is *not*
    checked here — that would kill real couplets at search time.
    """
    if text is None:
        return True
    t = str(text).strip()
    if not t:
        return True
    if is_apparatus_line(t):
        return True
    if _PAGE_MARKER.match(t) or _EDITOR_NOTE_LEAD.match(t):
        return True
    if _EDITOR_PROSE_IN_VERSE.search(t):
        return True
    if _EDITOR_FRAGMENT.search(t):
        return True
    return False


def is_volume_one_poem_line_leak(text: str | None) -> bool:
    """Ingest-only: editor prose *or* overlong row in Volume One poem buckets."""
    t = (text or "").strip()
    if not t:
        return True
    if is_editor_prose_in_verse(t):
        return True
    return len(t) > _VOLUME_ONE_POEM_MAX_CHARS
