"""Compact DNB (1885–1900) alias resolver for Sense widen probes.

Club Sense retrieve stays Postgres. This module only suggests *which probe*
to try next when an Ask is an institutional name, periodical title, or other
entity phrase the 19c Dictionary of National Biography glosses under another
label (Society of Friends → Quakers; Spectator → Addison).

Offline build (Wikisource Page: OCR, public domain)::

    python -m training.dnb_aliases
    python -m training.dnb_aliases --volumes 1,20   # small smoke cache

Ask-time code never hits the network (``ensure_cached(download=False)``).
Cache lives under ``data/dnb_aliases/`` (gitignored). Typical size is a few MB
of inverted keys — not a passage index and not merged into Club Sense.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = REPO_ROOT / "data" / "dnb_aliases"
ALIASES_REL = "aliases.json"
META_REL = "build_meta.json"

API = "https://en.wikisource.org/w/api.php"
USER_AGENT = "ScriblerBot/0.1 (local DNB alias build; scholarly research tool)"
# allpages apnamespace=104 (Page:) — do not include the "Page:" title prefix.
DNB_PAGE_PREFIX = "Dictionary of National Biography volume "
# Long enough for mid-article periodical titles (Addison’s Spectator ~4–5 pages in).
# Leads are not stored on disk — only the compact alias map is.
LEAD_CHARS = 28000
MAX_PROBES_PER_KEY = 4
ASK_TIME_LIMIT = 3

# Role / identity words that often sit next to institutional aliases in DNB leads.
_IDENTITY_CANON = {
    "quaker": "quakers",
    "quakers": "quakers",
    "friend": "friends",
    "friends": "friends",
}

_STOP_PROBE = {
    "the",
    "and",
    "for",
    "his",
    "her",
    "who",
    "was",
    "born",
    "died",
    "son",
    "daughter",
    "see",
    "vol",
    "page",
    "sir",
    "lord",
    "lady",
    "mrs",
    "miss",
    "dr",
}

_ALIASES: dict[str, list[dict[str, str]]] | None = None
_ALIASES_OVERRIDE: dict[str, list[dict[str, str]]] | None = None


def _norm_key(text: str) -> str:
    s = (text or "").lower()
    s = s.replace("ﬂ", "fl").replace("ﬁ", "fi")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if s.startswith("the "):
        s = s[4:]
    return s


def _probe_ok(probe: str) -> bool:
    p = " ".join((probe or "").split()).strip()
    if not p or len(p) > 40:
        return False
    tokens = re.findall(r"[a-z]+(?:-[a-z]+)?", p.lower())
    if not tokens or len(tokens) > 4:
        return False
    if all(t in _STOP_PROBE for t in tokens):
        return False
    if any(t in {"faith", "god", "love", "man", "men", "world"} for t in tokens):
        return False
    return True


def set_alias_index(index: dict[str, list[dict[str, str]]] | None) -> None:
    """Unit-test override. Pass None to clear and reload from disk."""
    global _ALIASES, _ALIASES_OVERRIDE
    _ALIASES_OVERRIDE = {k: list(v) for k, v in index.items()} if index is not None else None
    _ALIASES = None


def reset_cache() -> None:
    global _ALIASES, _ALIASES_OVERRIDE
    _ALIASES = None
    _ALIASES_OVERRIDE = None


def ensure_cached(*, download: bool = False) -> bool:
    """True when the alias map is on disk. Never downloads at Ask time."""
    path = CACHE_DIR / ALIASES_REL
    if path.is_file():
        return True
    if not download:
        return False
    try:
        build_alias_index()
    except Exception as e:
        print(f"dnb_aliases: build failed ({e})")
        return False
    return path.is_file()


def _load_index() -> dict[str, list[dict[str, str]]]:
    global _ALIASES
    if _ALIASES_OVERRIDE is not None:
        return _ALIASES_OVERRIDE
    if _ALIASES is not None:
        return _ALIASES
    path = CACHE_DIR / ALIASES_REL
    if not path.is_file():
        _ALIASES = {}
        return _ALIASES
    with path.open(encoding="utf-8") as f:
        raw = json.load(f)
    keys = raw.get("keys") if isinstance(raw, dict) else None
    out: dict[str, list[dict[str, str]]] = {}
    if isinstance(keys, dict):
        for k, rows in keys.items():
            nk = _norm_key(str(k))
            if not nk or not isinstance(rows, list):
                continue
            cleaned: list[dict[str, str]] = []
            for row in rows:
                if not isinstance(row, dict):
                    continue
                probe = str(row.get("probe") or "").strip()
                kind = str(row.get("kind") or "alias").strip() or "alias"
                head = str(row.get("headword") or "").strip()
                if not _probe_ok(probe):
                    continue
                cleaned.append(
                    {"probe": probe, "kind": kind, **({"headword": head} if head else {})}
                )
            if cleaned:
                out[nk] = cleaned
    _ALIASES = out
    return _ALIASES


def lookup_rows(ask: str, *, limit: int = ASK_TIME_LIMIT) -> list[dict[str, str]]:
    """Alias rows for ``ask`` (empty when cache missing / no hit)."""
    key = _norm_key(ask)
    if not key:
        return []
    ensure_cached(download=False)
    rows = list(_load_index().get(key) or [])
    # Prefer short identity bridges (Quakers) over long person dumps.
    def _row_rank(r: dict[str, str]) -> tuple[int, int, str]:
        probe = str(r.get("probe") or "")
        return (
            _KIND_RANK.get(str(r.get("kind")), 9),
            len(probe.split()),
            probe.lower(),
        )

    rows.sort(key=_row_rank)
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    ask_n = key
    for row in rows:
        probe = _clean_person_probe(str(row.get("probe") or ""))
        pk = _norm_key(probe)
        if not pk or pk == ask_n or pk in seen or not _probe_ok(probe):
            continue
        kind = str(row.get("kind") or "")
        # Single-token keys that are work titles stay; identity tokens via aka/cooccur.
        if len(pk.split()) == 1 and kind not in {"work_title", "aka", "cooccur", "role"}:
            continue
        headword = str(row.get("headword") or "")
        if _ambiguous_person_surname_probe(probe, headword, kind):
            # Spectator→Addison: promote ``Joseph Addison`` instead of dropping.
            # Bare Robinson still expands to Ralph Robinson (Utopia translator).
            full = _clean_person_probe(_headword_to_full_name(headword))
            if not full or not _probe_ok(full):
                continue
            probe = full
            pk = _norm_key(probe)
            if not pk or pk == ask_n or pk in seen:
                continue
        seen.add(pk)
        out.append({**row, "probe": probe})
        if len(out) >= max(1, int(limit)):
            break
    return out


def resolve_probes(ask: str, *, limit: int = ASK_TIME_LIMIT) -> list[str]:
    """Probe strings for widen (order preserved, deduped).

    Prefers short identity / work-title bridges (Quakers, Spectator→Addison)
    over biography headwords (George Fox) so Club lexical search hits first.
    Adds a simple singular for *-s identity tokens (Quakers→Quaker).
    """
    rows = lookup_rows(ask, limit=max(int(limit) * 3, 6))
    prefer = [r for r in rows if str(r.get("kind")) in {"cooccur", "aka", "work_title"}]
    rest = [r for r in rows if r not in prefer]
    # Short probes before multi-word person dumps.
    prefer.sort(key=lambda r: (len(str(r.get("probe") or "").split()), str(r.get("probe"))))
    out: list[str] = []
    seen: set[str] = set()

    def push(probe: str) -> None:
        t = " ".join((probe or "").split()).strip()
        k = _norm_key(t)
        if not t or not k or k in seen or not _probe_ok(t):
            return
        seen.add(k)
        out.append(t)

    for row in prefer + rest:
        probe = str(row.get("probe") or "")
        push(probe)
        # Quakers → also Quaker (Club lines use both).
        toks = probe.split()
        if len(toks) == 1 and toks[0].endswith("s") and len(toks[0]) > 4:
            push(toks[0][:-1])
        if len(out) >= max(1, int(limit)):
            break
    return out[: max(1, int(limit))]


# --- extraction (offline) -------------------------------------------------


_SECTION_RE = re.compile(
    r"<section\s+begin=(?P<name>[^/>]+)/>"
    r"(?P<body>.*?)"
    r"(?:<section\s+end=(?P=name)/>|$)",
    re.I | re.S,
)
_SECTION_MARK_RE = re.compile(
    r"<section\s+(?P<kind>begin|end)=(?P<name>[^/>]+)\s*/>",
    re.I,
)
_HEADWORD_RE = re.compile(
    r"'{0,3}\[\[Author:[^\]]+\|'''?(?P<sur>[A-Z][A-Z\s\-']+)'''?,?\s*"
    r"(?P<fore>[A-Z][A-Za-z\-']+(?:\s+[A-Z][A-Za-z\-']+)*)'''?\]\]"
    r"|"
    r"'''(?P<sur2>[A-Z][A-Z\s\-']+)''',\s*"
    r"(?P<fore2>[A-Z][A-Za-z\-']+(?:\s+[A-Z][A-Za-z\-']+)*)",
)
_DATES_ROLE_RE = re.compile(
    r"\(\s*[^)]{0,40}\)\s*,\s*(?P<role>[a-z][a-z\s\-]{1,40}?)(?:,|\.|$)",
    re.I,
)
_AKA_RE = re.compile(
    r"(?:commonly called|known as|otherwise called|styled|alias)\s+"
    r"['‘’\"“”]?(?P<alias>[A-Z][A-Za-z][A-Za-z\s\-']{1,40})",
)
_FOUNDER_RE = re.compile(
    r"(?:founder|foundress|originator)\s+of\s+(?:the\s+)?"
    r"(?P<inst>Society of Friends|Church of [A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?|"
    r"[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,3})",
)
_INST_RE = re.compile(
    r"\b(?P<inst>Society of Friends|Society of Jesus|Church of England|"
    r"Church of Scotland|Church of Ireland|House of Commons|House of Lords|"
    r"Royal Society|East India Company)\b"
)
_QUOTED_TITLE_RE = re.compile(
    r"['‘’]"
    r"(?P<title>[A-Z][A-Za-z]+(?:[\s\-][A-Z][A-Za-z]+)*)"
    r"s?\.?"
    r"['‘’]"
)


def _title_key(title: str) -> str:
    """Collapse trivial plural/signature variants (Spectators → Spectator)."""
    t = (title or "").strip()
    if t.endswith("s") and len(t) > 4 and not t.endswith("ss"):
        return t[:-1]
    return t
_OR_ALIAS_RE = re.compile(
    r"\b(?P<a>Society of Friends)\s*,?\s+or\s+(?:the\s+)?"
    r"['‘’]?(?P<b>Quakers?)['‘’]?",
    re.I,
)
_OR_ALIAS_RE2 = re.compile(
    r"\b(?P<a>Quakers?)\s*,?\s+or\s+(?:the\s+)?"
    r"['‘’]?(?P<b>Society of Friends)['‘’]?",
    re.I,
)


def _wiki_to_plain(text: str) -> str:
    s = text or ""
    s = re.sub(r"<noinclude>.*?</noinclude>", " ", s, flags=re.I | re.S)
    s = re.sub(r"\{\{[^{}]*\}\}", " ", s)
    # Nested templates once more.
    s = re.sub(r"\{\{[^{}]*\}\}", " ", s)
    s = re.sub(r"\[\[(?:Author|File|Image|Category):[^\]]*\]\]", " ", s, flags=re.I)
    s = re.sub(r"\[\[[^\|\]]*\|([^\]]+)\]\]", r"\1", s)
    s = re.sub(r"\[\[([^\]]+)\]\]", r"\1", s)
    s = re.sub(r"'{2,}", "", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"&nbsp;", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def _headword_forms(section_name: str, plain: str) -> list[str]:
    """Natural-order name probes from DNB section title / lead."""
    name = (section_name or "").strip()
    name = re.sub(r"\s*\([^)]*\)\s*$", "", name).strip()
    forms: list[str] = []
    if "," in name:
        sur, _, rest = name.partition(",")
        sur = sur.strip()
        fore = rest.strip()
        if sur and fore:
            forms.append(f"{fore} {sur}")
            if len(sur) >= 4:
                forms.append(sur)
    m = _HEADWORD_RE.search(plain)
    if m:
        sur = (m.group("sur") or m.group("sur2") or "").strip(" ,'")
        fore = (m.group("fore") or m.group("fore2") or "").strip(" ,'")
        sur = re.sub(r"\s+", " ", sur.title())
        fore = re.sub(r"\s+", " ", fore)
        if sur and fore:
            forms.insert(0, f"{fore} {sur}")
    # Dedup preserving order.
    out: list[str] = []
    seen: set[str] = set()
    for f in forms:
        k = _norm_key(f)
        if k and k not in seen and _probe_ok(f):
            seen.add(k)
            out.append(f)
    return out


_KIND_RANK = {"aka": 0, "cooccur": 1, "work_title": 2, "role": 3, "headword": 4}


def _clean_person_probe(probe: str) -> str:
    """Drop OCR/wiki junk from person-shaped probes."""
    p = " ".join((probe or "").split())
    p = p.strip(' "\'“”‘’')
    p = re.sub(r"\s*\([^)]*\)\s*", " ", p)
    p = re.sub(r"\bd\d{3,4}\b", " ", p, flags=re.I)
    p = re.sub(r"\b\d{4}\b", " ", p)
    p = re.sub(r'["“”]+', "", p)
    p = re.sub(r"\s+", " ", p).strip(" ,;:")
    # "Ralph, fl. Robinson" (Utopia translator) → "Ralph Robinson"
    m = re.match(
        r"^([A-Za-z][A-Za-z'-]+),\s*(?:fl\.?\s*)?([A-Za-z][A-Za-z'-]+)$",
        p,
    )
    if m:
        return f"{m.group(1)} {m.group(2)}"
    return p


def _headword_to_full_name(headword: str) -> str:
    """``Addison, Joseph`` / ``Robinson, Ralph, fl.`` → forename + surname."""
    hw = " ".join(str(headword or "").split()).strip()
    if "," not in hw:
        return ""
    sur, _, rest = hw.partition(",")
    sur = sur.strip()
    # Drop fl. / dates after the forename.
    fore = re.sub(r",?\s*fl\.?.*$", "", rest, flags=re.I)
    fore = re.sub(r"\b\d{4}\b", " ", fore)
    fore = re.sub(r"\s+", " ", fore).strip(" ,;:")
    if not sur or not fore:
        return ""
    return f"{fore} {sur}"


def _ambiguous_person_surname_probe(probe: str, headword: str, kind: str) -> bool:
    """Bare surname from a person headword — floods Club (Utopia→Robinson).

    Ralph Robinson translated More's Utopia; probing ``Robinson`` alone hits
    every Robinson in the archive (Gulliver's Captain William Robinson), not
    the translator or Crusoe. Keep ``Thomas More`` / ``Ralph Robinson``.
    """
    if str(kind or "") != "work_title":
        return False
    toks = " ".join((probe or "").split()).split()
    if len(toks) != 1:
        return False
    hw = str(headword or "")
    return "," in hw


def _add_edge(
    edges: dict[str, list[dict[str, str]]],
    key: str,
    probe: str,
    *,
    kind: str,
    headword: str,
) -> None:
    nk = _norm_key(key)
    probe = _clean_person_probe(probe)
    pk = _norm_key(probe)
    if not nk or not pk or nk == pk or not _probe_ok(probe):
        return
    headword = _clean_person_probe(headword) or headword
    row = {"probe": probe, "kind": kind, "headword": headword}
    bucket = edges.setdefault(nk, [])
    for i, old in enumerate(bucket):
        if _norm_key(old.get("probe", "")) == pk:
            if _KIND_RANK.get(kind, 9) < _KIND_RANK.get(str(old.get("kind")), 9):
                bucket[i] = row
            return
    if len(bucket) < MAX_PROBES_PER_KEY:
        bucket.append(row)
        return
    # Replace the weakest row when a stronger kind arrives.
    worst_i = max(
        range(len(bucket)),
        key=lambda i: _KIND_RANK.get(str(bucket[i].get("kind")), 9),
    )
    if _KIND_RANK.get(kind, 9) < _KIND_RANK.get(str(bucket[worst_i].get("kind")), 9):
        bucket[worst_i] = row


def _periodical_title_hits(plain: str) -> list[str]:
    """Quoted titles that look like periodicals/works, not random quoted words."""
    counts: dict[str, int] = {}
    display: dict[str, str] = {}
    for m in _QUOTED_TITLE_RE.finditer(plain):
        title = m.group("title").strip()
        if len(title) < 3 or title.lower() in _STOP_PROBE:
            continue
        if not re.match(r"^[A-Z][A-Za-z]+(?:[\s\-][A-Z][A-Za-z]+)*$", title):
            continue
        if len(title.split()) > 3:
            continue
        key = _title_key(title)
        counts[key] = counts.get(key, 0) + 1
        display.setdefault(key, _title_key(title))
    out: list[str] = []
    for key, n in counts.items():
        title = display[key]
        cue = re.search(
            rf"(?:the|first|wrote|appeared|number|essay|paper)\s+"
            rf"['‘’]?{re.escape(title)}s?",
            plain,
            re.I,
        ) or re.search(
            rf"['‘’]{re.escape(title)}s?['‘’]\s+(?:appeared|was|is|carefully)",
            plain,
            re.I,
        )
        # Single-token titles need ≥2 hits (Spectator / Spectators). A lone
        # citation quote with a nearby verb is still usually not authorship.
        if len(title.split()) == 1:
            if n >= 2:
                out.append(title)
            continue
        if n >= 2 or cue:
            out.append(title)
    return out


def extract_edges_from_article(section_name: str, raw_body: str) -> dict[str, list[dict[str, str]]]:
    """Build inverted alias edges from one DNB article lead (wikitext or plain)."""
    plain = _wiki_to_plain(raw_body)[:LEAD_CHARS]
    if len(plain) < 40:
        return {}
    headword = _clean_person_probe(
        re.sub(r"\s*\([^)]*\)\s*$", "", (section_name or "").strip())
    )
    edges: dict[str, list[dict[str, str]]] = {}
    hw_forms = [_clean_person_probe(f) for f in _headword_forms(section_name, plain)]
    hw_forms = [f for f in hw_forms if f and _probe_ok(f)]

    # Bidirectional institutional aliases stated explicitly.
    for rx in (_OR_ALIAS_RE, _OR_ALIAS_RE2):
        for m in rx.finditer(plain):
            a, b = m.group("a"), m.group("b")
            _add_edge(edges, a, b, kind="aka", headword=headword)
            _add_edge(edges, b, a, kind="aka", headword=headword)

    for m in _AKA_RE.finditer(plain):
        alias = m.group("alias").strip(" ,.;:")
        for form in hw_forms[:2]:
            _add_edge(edges, alias, form, kind="aka", headword=headword)
            _add_edge(edges, form, alias, kind="aka", headword=headword)

    # Founder / originator: institution → person (after identity aliases).
    for m in _FOUNDER_RE.finditer(plain):
        inst = m.group("inst").strip()
        for form in hw_forms[:2]:
            _add_edge(edges, inst, form, kind="headword", headword=headword)

    institutions = [m.group("inst") for m in _INST_RE.finditer(plain)]
    low = plain.lower()
    role_m = _DATES_ROLE_RE.search(plain)
    role = (role_m.group("role") if role_m else "").strip().lower()
    role_tok = role.split()[0] if role else ""
    role_canon = _IDENTITY_CANON.get(role_tok)

    # Denomination bridge from co-occurrence in the same lead — not every member name.
    if (
        "society of friends" in low
        and ("quaker" in low or role_canon == "quakers")
    ):
        _add_edge(edges, "Society of Friends", "Quakers", kind="cooccur", headword=headword)
        _add_edge(edges, "Quakers", "Society of Friends", kind="cooccur", headword=headword)

    # Quoted periodical / work titles → person (Spectator → Addison).
    for title in _periodical_title_hits(plain):
        for form in hw_forms[:2]:
            _add_edge(edges, title, form, kind="work_title", headword=headword)
            if " " in form:
                sur = form.rsplit(" ", 1)[-1]
                if len(sur) >= 5:
                    _add_edge(edges, title, sur, kind="work_title", headword=headword)

    # Do NOT map every institution mention to every member (fills the bucket with
    # Fry/Forster noise and crowds out Quakers / founders).

    return edges


def _merge_edges(
    dst: dict[str, list[dict[str, str]]],
    src: dict[str, list[dict[str, str]]],
) -> None:
    for key, rows in src.items():
        for row in rows:
            _add_edge(
                dst,
                key,
                str(row.get("probe") or ""),
                kind=str(row.get("kind") or "alias"),
                headword=str(row.get("headword") or ""),
            )


# --- Wikisource crawl -----------------------------------------------------


def _api_get(params: dict[str, Any], *, retries: int = 8) -> dict[str, Any]:
    q = urllib.parse.urlencode({**params, "format": "json"})
    req = urllib.request.Request(
        f"{API}?{q}",
        headers={"User-Agent": USER_AGENT},
    )
    delay = 1.0
    last_err: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code not in {429, 500, 502, 503, 504}:
                raise
            # Honor Retry-After when present.
            ra = e.headers.get("Retry-After") if e.headers else None
            wait = float(ra) if ra and str(ra).isdigit() else delay
            print(f"dnb_aliases: HTTP {e.code}; sleep {wait:.1f}s (try {attempt + 1})")
            time.sleep(wait)
            delay = min(delay * 1.8, 45.0)
        except urllib.error.URLError as e:
            last_err = e
            print(f"dnb_aliases: network error; sleep {delay:.1f}s")
            time.sleep(delay)
            delay = min(delay * 1.8, 45.0)
    assert last_err is not None
    raise last_err


def _list_volume_pages(volume: int) -> list[str]:
    """All Page: titles for one DNB volume (zero-padded for 1–9)."""
    pad = f"{volume:02d}"
    prefix = f"{DNB_PAGE_PREFIX}{pad}.djvu/"
    titles: list[str] = []
    cont: dict[str, str] | None = None
    while True:
        params: dict[str, Any] = {
            "action": "query",
            "list": "allpages",
            "apnamespace": 104,
            "apprefix": prefix,
            "aplimit": "500",
        }
        if cont:
            params.update(cont)
        data = _api_get(params)
        for row in data.get("query", {}).get("allpages", []):
            t = str(row.get("title") or "")
            if t:
                titles.append(t)
        cont = data.get("continue")
        if not cont:
            break
        time.sleep(0.25)
    # Natural page order.
    def page_num(t: str) -> int:
        m = re.search(r"/(\d+)$", t)
        return int(m.group(1)) if m else 0

    titles.sort(key=page_num)
    return titles


def _fetch_revisions(titles: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for i in range(0, len(titles), 20):
        chunk = titles[i : i + 20]
        params = {
            "action": "query",
            "prop": "revisions",
            "rvslots": "main",
            "rvprop": "content",
            "titles": "|".join(chunk),
        }
        data = _api_get(params)
        for page in (data.get("query") or {}).get("pages", {}).values():
            title = str(page.get("title") or "")
            revs = page.get("revisions") or []
            if not title or not revs:
                continue
            content = (
                revs[0].get("slots", {}).get("main", {}).get("*")
                or revs[0].get("*")
                or ""
            )
            out[title] = str(content)
        time.sleep(0.6)
    return out


def build_alias_index(
    *,
    volumes: list[int] | None = None,
    out_dir: Path | None = None,
    merge: bool = False,
) -> Path:
    """Crawl Wikisource DNB Page: leads and write a compact alias map."""
    dest = Path(out_dir or CACHE_DIR)
    dest.mkdir(parents=True, exist_ok=True)
    vols = volumes or list(range(1, 64))
    edges: dict[str, list[dict[str, str]]] = {}
    if merge and (dest / ALIASES_REL).is_file():
        with (dest / ALIASES_REL).open(encoding="utf-8") as f:
            prev = json.load(f)
        prev_keys = prev.get("keys") if isinstance(prev, dict) else None
        if isinstance(prev_keys, dict):
            for k, rows in prev_keys.items():
                if isinstance(rows, list):
                    for row in rows:
                        if isinstance(row, dict) and row.get("probe"):
                            _add_edge(
                                edges,
                                str(k),
                                str(row.get("probe")),
                                kind=str(row.get("kind") or "alias"),
                                headword=str(row.get("headword") or ""),
                            )
            print(f"dnb_aliases: merged {len(edges)} existing keys")
    buffers: dict[str, str] = {}
    finalized: set[str] = set()
    pages_seen = 0
    articles = 0

    def flush(name: str, force: bool = False) -> None:
        nonlocal articles
        if name in finalized:
            buffers.pop(name, None)
            return
        body = buffers.get(name) or ""
        if not force and len(body) < min(120, LEAD_CHARS // 4):
            return
        if len(body) >= LEAD_CHARS or force:
            part = extract_edges_from_article(name, body[:LEAD_CHARS])
            if part:
                _merge_edges(edges, part)
                articles += 1
            finalized.add(name)
            buffers.pop(name, None)

    def append_chunk(name: str, chunk: str) -> bool:
        """Append text to an open article lead. Returns True if still open."""
        if not name or name in finalized:
            return False
        if not (chunk or "").strip():
            return True
        buffers[name] = (buffers.get(name) or "") + "\n" + chunk
        if len(buffers[name]) >= LEAD_CHARS:
            flush(name, force=True)
            return False
        return True

    for vol in vols:
        print(f"dnb_aliases: volume {vol:02d} …", flush=True)
        open_name: str | None = None
        try:
            titles = _list_volume_pages(vol)
        except Exception as e:
            print(f"dnb_aliases: skip volume {vol}: {e}")
            continue
        if not titles:
            print(f"dnb_aliases: volume {vol:02d} empty")
            continue
        # Stream in batches so we do not hold a whole volume in RAM.
        for i in range(0, len(titles), 40):
            batch = titles[i : i + 40]
            texts = _fetch_revisions(batch)
            for title in batch:
                raw = texts.get(title) or ""
                pages_seen += 1
                pos = 0
                for m in _SECTION_MARK_RE.finditer(raw):
                    before = raw[pos : m.start()]
                    if open_name:
                        if not append_chunk(open_name, before):
                            open_name = None
                    kind = m.group("kind").lower()
                    name = m.group("name").strip().strip('"').strip("'")
                    if kind == "begin":
                        if open_name and open_name != name:
                            flush(open_name, force=True)
                        open_name = None if name in finalized else name
                        if open_name:
                            buffers.setdefault(open_name, buffers.get(open_name) or "")
                    else:
                        # DNB Page: files often emit end= on the *first* page
                        # while the biography continues unmarked. Finalize only
                        # when a new begin arrives, LEAD_CHARS hits, or volume ends.
                        pass
                    pos = m.end()
                trailing = raw[pos:]
                if open_name:
                    if not append_chunk(open_name, trailing):
                        open_name = None
            if pages_seen % 200 == 0:
                print(
                    f"dnb_aliases: {pages_seen} pages, "
                    f"{len(edges)} keys, {articles} articles with edges"
                )
        if open_name:
            flush(open_name, force=True)
        # End of volume: flush any remaining open section leads.
        for name in list(buffers):
            flush(name, force=True)

    payload = {
        "version": 1,
        "source": "wikisource:Dictionary of National Biography, 1885-1900",
        "volumes": vols,
        "keys": edges,
    }
    path = dest / ALIASES_REL
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    meta = {
        "pages_seen": pages_seen,
        "articles_with_edges": articles,
        "keys": len(edges),
        "volumes": vols,
        "bytes": path.stat().st_size,
    }
    with (dest / META_REL).open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(
        f"dnb_aliases: wrote {path} ({meta['bytes']} bytes, "
        f"{meta['keys']} keys from {articles} articles)"
    )
    reset_cache()
    return path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--volumes",
        default="",
        help="Comma list or ranges, e.g. 1,20 or 1-3,20 (default: 1-63)",
    )
    p.add_argument(
        "--merge",
        action="store_true",
        help="Merge into an existing aliases.json instead of replacing it",
    )
    args = p.parse_args(argv)
    vols: list[int] = []
    if args.volumes.strip():
        for part in args.volumes.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                a, _, b = part.partition("-")
                vols.extend(range(int(a), int(b) + 1))
            else:
                vols.append(int(part))
    else:
        vols = list(range(1, 64))
    # Stable unique.
    seen: set[int] = set()
    ordered: list[int] = []
    for v in vols:
        if v not in seen and 1 <= v <= 63:
            seen.add(v)
            ordered.append(v)
    build_alias_index(volumes=ordered, merge=bool(args.merge))


if __name__ == "__main__":
    main()
