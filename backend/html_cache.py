"""Fetch remote source HTML once, cache under html_sources/, parse with BS4.

Playwright is not required. Gutenberg.org often 503s; we try /files/ first,
then the PGLAF mirror, then /cache/epub/. Non-200 and gateway-error bodies
are rejected instead of being treated as the book.
"""

from __future__ import annotations

import hashlib
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
HTML_SOURCES = ROOT / "html_sources"

_UA = "ScriblerBot/1.0 (local corpus rebuild; +https://www.gutenberg.org/policy/robot_access.html)"
_ERROR_MARKERS = (
    "504 Gateway",
    "503 Service",
    "502 Bad Gateway",
    "Error 404",
    "Attention Required",
    "Just a moment",
)


def gutenberg_files_url(ebook_id: int) -> str:
    return f"https://www.gutenberg.org/files/{ebook_id}/{ebook_id}-h/{ebook_id}-h.htm"


def gutenberg_cache_url(ebook_id: int) -> str:
    return f"https://www.gutenberg.org/cache/epub/{ebook_id}/pg{ebook_id}-images.html"


def pglaf_files_url(ebook_id: int) -> str:
    s = str(ebook_id)
    prefix = "/".join(s[:-1])
    return f"https://gutenberg.pglaf.org/{prefix}/{s}/{s}-h/{s}-h.htm"


def gutenberg_urls(ebook_id: int) -> list[str]:
    return [
        gutenberg_files_url(ebook_id),
        pglaf_files_url(ebook_id),
        gutenberg_cache_url(ebook_id),
        f"https://www.gutenberg.org/cache/epub/{ebook_id}/pg{ebook_id}.html",
    ]


class SoupNode:
    """Playwright-locator-shaped wrapper around a BeautifulSoup tag."""

    def __init__(self, tag):
        self._tag = tag

    def select(self, selector: str) -> list["SoupNode"]:
        return [SoupNode(tag) for tag in self._tag.select(selector)]

    def get_text(self, separator: str = "", strip: bool = False) -> str:
        return self._tag.get_text(separator, strip=strip)

    def find_all(self, *args, **kwargs):
        return [SoupNode(tag) for tag in self._tag.find_all(*args, **kwargs)]

    def find(self, *args, **kwargs):
        tag = self._tag.find(*args, **kwargs)
        return SoupNode(tag) if tag is not None else None

    @property
    def tag(self):
        return self._tag

    async def inner_text(self) -> str:
        return self._tag.get_text("\n")

    async def get_attribute(self, name: str):
        if name == "class":
            cls = self._tag.get("class")
            if not cls:
                return None
            return " ".join(cls) if isinstance(cls, list) else str(cls)
        return self._tag.get(name)


def cache_path(name: str) -> Path:
    HTML_SOURCES.mkdir(parents=True, exist_ok=True)
    return HTML_SOURCES / name


def url_cache_name(url: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", url.split("://", 1)[-1])[-80:]
    digest = hashlib.sha1(url.encode()).hexdigest()[:8]
    return f"remote_{digest}_{slug}.html"


def _looks_like_error(html: str) -> str | None:
    if len(html) < 2000:
        head = html[:400].lower()
        if any(m.lower() in head for m in _ERROR_MARKERS):
            return "tiny error page"
        if "<p" not in html.lower() and "<div" not in html.lower():
            return "no content tags"
    for marker in _ERROR_MARKERS:
        if marker in html[:2000]:
            return marker
    return None


def fetch_url(url: str, timeout: int = 45, retries: int = 3) -> str:
    if url.startswith("file://"):
        path = Path(urllib.request.url2pathname(url[7:] if url.startswith("file://") else url))
        return path.read_text(encoding="utf-8", errors="replace")

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(url, headers={"User-Agent": _UA})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                if status != 200:
                    raise urllib.error.HTTPError(url, status, f"HTTP {status}", resp.headers, None)
                raw = resp.read()
            html = raw.decode("utf-8", errors="replace")
            reason = _looks_like_error(html)
            if reason:
                raise RuntimeError(f"{url}: rejected body ({reason})")
            return html
        except Exception as exc:
            last_err = exc
            print(f"[fetch] attempt {attempt}/{retries} failed: {exc}")
            if attempt < retries:
                time.sleep(2 * attempt)
    raise RuntimeError(f"Could not fetch {url}") from last_err


def load_html(cache_name: str, urls: list[str], *, refresh: bool = False) -> tuple[str, str]:
    """Return (html, source_label). Uses the cache when it already looks valid."""
    path = cache_path(cache_name)
    if path.is_file() and path.stat().st_size > 2000 and not refresh:
        html = path.read_text(encoding="utf-8", errors="replace")
        if not _looks_like_error(html):
            return html, str(path)

    last_err: Exception | None = None
    for url in urls:
        try:
            print(f"[fetch] {url}")
            html = fetch_url(url)
            path.write_text(html, encoding="utf-8")
            return html, url
        except Exception as exc:
            last_err = exc
            print(f"[fetch] skip {url}: {exc}")

    if path.is_file() and path.stat().st_size > 2000:
        print(f"[fetch] falling back to existing {path}")
        return path.read_text(encoding="utf-8", errors="replace"), str(path)

    raise RuntimeError(f"No usable HTML for {cache_name}") from last_err


def select_nodes(html: str, selectors: list[str]) -> tuple[list[SoupNode], str]:
    soup = BeautifulSoup(html, "html.parser")
    for selector in selectors:
        tags = soup.select(selector)
        if tags:
            return [SoupNode(t) for t in tags], selector
    return [], selectors[0] if selectors else ""
