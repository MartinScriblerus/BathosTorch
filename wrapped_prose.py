"""Rejoin hard-wrapped prose lines (Gutenberg ~65-col wraps) into whole sentences."""
from __future__ import annotations

import re
from typing import Iterable, Iterator

_SENTENCE_END = re.compile(r"""[.!?:;]["'”’)\]]*$""")
# A trailing initial or title ("Dr.", "Mr.", "P.") is not a sentence end.
_ABBREV_END = re.compile(r"\b(?:Dr|Mr|Mrs|Ms|St|Lord|Sir|vs|[A-Z])\.$")


def join_wrapped_lines(lines: Iterable[str]) -> Iterator[str]:
    """Yield whole sentences from consecutive wrapped lines.

    A line that ends a sentence flushes the buffer; a short standalone line
    such as a heading or signature still flushes on its own when it ends in
    sentence punctuation, and a trailing buffer is always emitted.
    """
    buf: list[str] = []
    for raw in lines:
        line = (raw or "").strip()
        if not line:
            continue
        buf.append(line)
        if _SENTENCE_END.search(line) and not _ABBREV_END.search(line):
            yield " ".join(buf)
            buf = []
    if buf:
        yield " ".join(buf)
