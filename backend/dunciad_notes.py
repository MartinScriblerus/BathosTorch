"""
Dunciad commentary is a different kind of text from the verse it glosses.

The scraper used to split every note into sentences and store each as a
`PoemNode` ("verse"), so fragments like "this Poem hath had, yet knoweth he
how to receive it with more modesty.)" surfaced as if Pope had written them.
Here consecutive fragments of one note are reassembled into a single
`PoemAnnotationNode` carrying its attributed author, when the text signs it.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Optional, Sequence, Tuple

import nodes

# Variorum notes sign themselves at the end ("... Scribl.", "SCRIBLERUS.").
# Only a trailing signature counts; an unsigned note has no known author.
_SIGNATURE_TAIL = re.compile(r"\b([A-Z][A-Za-z]{2,10})\s?\.?\s*\)?\s*\Z")
_SCRIBLERUS_STEM = "scribl"

# A fragment that opens "Ver. 55." starts a new note, even when the scraper
# gave the whole run one line number (Book IV remarks came out as one node).
_VER_START = re.compile(r"^\s*Ver\s*\.\s*\d")

# Gap in scrape order that still counts as the same note (stray blank rows).
_MAX_ID_GAP = 3


def note_author(text: str) -> Optional[str]:
    """Author a note signs itself with, or None when unsigned."""
    m = _SIGNATURE_TAIL.search((text or "").strip())
    if m and m.group(1).lower().startswith(_SCRIBLERUS_STEM):
        return "Scriblerus"
    return None


def join_fragments(fragments: Sequence[str]) -> str:
    return re.sub(r"\s+", " ", " ".join(f.strip() for f in fragments if f and f.strip())).strip()


def group_note_fragments(
    rows: Iterable[Tuple[object, int, int, str]],
) -> List[Tuple[int, int, str, Optional[str]]]:
    """
    rows: (order, book_number, line_number, text) in scrape order, where
    `order` is any increasing int (list index or DB id).
    Returns (book_number, line_number, note_text, author) per whole note.
    """
    groups: List[list] = []
    for order, book, line, text in rows:
        if not (text or "").strip():
            continue
        if (
            groups
            and groups[-1][0] == (book, line)
            and order - groups[-1][2] <= _MAX_ID_GAP
            and not _VER_START.match(text or "")
        ):
            groups[-1][1].append(text)
            groups[-1][2] = order
        else:
            groups.append([(book, line), [text], order])
    out = []
    for (book, line), parts, _ in groups:
        body = join_fragments(parts)
        out.append((book, line, body, note_author(body)))
    return out


def assemble_note_nodes(poem_nodes: Sequence[nodes.PoemNode]) -> List[nodes.PoemAnnotationNode]:
    """Scraper-side: sentence-split PoemNode notes → whole annotation nodes."""
    rows = [(i, n.book_number, n.line_number, n.line) for i, n in enumerate(poem_nodes)]
    result = []
    for book, line, body, author in group_note_fragments(rows):
        node = nodes.PoemAnnotationNode(book_number=book, line_number=line, text=body)
        node.author = author
        result.append(node)
    return result
