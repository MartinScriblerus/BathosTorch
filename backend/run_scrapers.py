"""
Runner for scrapers.py.

1. Load each source's HTML from html_sources/ (fetch+cache if missing).
2. Select DOM nodes with BeautifulSoup (no Playwright).
3. Run the scraper, sanity-check the result, then push to Postgres.
4. Backfill missing MiniLM embeddings so Sense works without a second command.

A failed source does not abort the rest. Re-run a subset:
    python run_scrapers.py memoirs_scriblerus gulliver
"""

from __future__ import annotations

import asyncio
import traceback

import nltk
from nltk.tokenize import sent_tokenize

import html_cache
import scrapers
from db import push_scraper_output, clear_source, clear_source_categories, _flatten

from dotenv import load_dotenv
load_dotenv()

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab")


def _g(ebook_id: int) -> list[str]:
    return html_cache.gutenberg_urls(ebook_id)


# cache: filename under html_sources/
# urls: tried in order if the cache is missing or looks like an error page
# selectors: first CSS selector that matches wins
SOURCES = {
    "volume_one": {
        "cache": "volume_one.html",
        "urls": _g(32190),
        "selectors": [
            "body > p, div.poem, h2, h3, h4",
            "div.chapter p, div.poem, h2, h3, h4",
            "p, div.poem, h2, h3, h4",
        ],
        "min_items": 2000,
        "must_contain": ["In that soft season"],
    },
    "moral_essays": {
        "cache": "moral_essays.html",
        "urls": _g(2428),
        "selectors": [
            "body > p, h3, h4, blockquote p",
            "div.chapter p, h3, h4, blockquote p",
            "p, h3, h4",
        ],
        "min_items": 800,
        "must_contain": ["Of all the causes which conspire"],
    },
    "elwin_popeworks": {
        "cache": "elwin_popeworks.html",
        "urls": _g(43271),
        "selectors": [
            "body > p, div.poem, h2, h3",
            "div.chapter p, div.poem, h2, h3",
            "p, div.poem, h2, h3",
        ],
        "skip_category_prefixes": ["rol_"],
        "min_items": 1500,
        "must_contain": ["Of all the causes which conspire"],
    },
    "rape_of_the_lock": {
        "scraper": "elwin_popeworks",
        "cache": "elwin_popeworks.html",
        "urls": _g(43271),
        "selectors": [
            "body > p, div.poem, h2, h3",
            "div.chapter p, div.poem, h2, h3",
            "p, div.poem, h2, h3",
        ],
        # Editor's introduction is not ingested.
        "only_category_prefixes": ["rol_"],
        "skip_category_prefixes": ["rol_elwin_intro"],
        "min_items": 700,
        "must_contain": ["What dire offence"],
    },
    "three_hours": {
        "cache": "three_hours.html",
        "urls": _g(37667),
        "selectors": ["body > p", "div.chapter p", "p"],
        "min_items": 200,
        "must_contain": ["Welcome, my bride"],
    },
    "tale_of_a_tub": {
        "cache": "tale_of_a_tub.html",
        "urls": _g(4737),
        "selectors": ["body > p", "div.chapter p", "p"],
        "min_items": 200,
        "must_contain": ["Whoever has an ambition"],
    },
    "beggars_opera": {
        "cache": "beggars_opera.html",
        "urls": _g(2421),
        "selectors": ["body > p", "div.chapter p", "p"],
        "min_items": 200,
        "must_contain": ["Peachum"],
    },
    "gulliver": {
        "cache": "gulliver.html",
        "urls": _g(829),
        "selectors": ["div.chapter", "div.chapter p", "p"],
        "min_items": 200,
        "must_contain": ["Lilliput", "Brobdingnag"],
    },
    "warburton_eoc": {
        "cache": "elwin_popeworks.html",
        "urls": _g(43271),
        "selectors": ["p"],
        "db_source": "elwin_popeworks",
        "clear": False,
        "clear_categories": ["warburton_essay_on_eoc"],
        "min_items": 80,
        "must_contain": ["An Essay."],
    },
    "warburton_eom": {
        "cache": "elwin_popeworks.html",
        "urls": _g(43271),
        "selectors": ["p"],
        "db_source": "essay_on_man_1751",
        "clear": False,
        "clear_categories": [
            "warburton_essay_on_man_appendix",
            "warburton_essay_on_man_notes",
            "warburton_universal_prayer_notes",
        ],
        "min_items": 80,
        "must_contain": ["vindicate the ways of God"],
    },
    "elwin_later_poems": {
        "cache": "elwin_popeworks.html",
        "urls": _g(43271),
        "selectors": ["div.poem"],
        "db_source": "elwin_popeworks",
        "clear": False,
        "clear_categories": [
            "unfortunate_lady_poem",
            "eloisa_poem",
            "universal_prayer_poem",
        ],
        "min_items": 80,
        "must_contain": ["What beck", "In these deep solitudes", "Father of all"],
    },
    "peri_bathous": {
        "cache": "peri_bathous.html",
        "urls": [
            "https://en.wikisource.org/wiki/The_Works_of_the_Rev._Jonathan_Swift/Volume_17/Martinus_Scriblerus,_or_the_Art_of_Sinking_In_Poetry",
        ],
        "selectors": ["div.mw-parser-output p", "div.mw-parser-output"],
        "min_items": 20,
    },
    "dunciad_1743_paratext": {
        "cache": "dunciad_book4.html",
        "urls": ["https://en.wikisource.org/wiki/The_Dunciad"],
        "selectors": ["div.mw-parser-output"],
        "db_source": "dunciad",
        "clear": False,
        "clear_categories": [
            f"fourbk_dunciad.{key}" for _, key in scrapers._DUNCIAD_1743_PARATEXT
        ],
        "min_items": 80,
        "must_contain": [
            "I Have long had a design",
            "Nature of Dunciad",
            "Cibber",
        ],
    },
    "dunciad_book4": {
        "cache": "dunciad_book4.html",
        "urls": ["https://en.wikisource.org/wiki/The_Dunciad/Book_4"],
        "selectors": [
            "div.mw-parser-output > p, span.ws-poem-line",
            "div.mw-parser-output",
        ],
        "db_source": "dunciad",
        "clear": False,
        "clear_categories": [
            "fourbk_dunciad.dunciad_summaries",
            "fourbk_dunciad.dunciad_poem",
            "fourbk_dunciad.dunciad_ftns",
            "fourbk_dunciad.dunciad_ftns_remarks",
            "fourbk_dunciad.dunciad_appendices",
        ],
        "min_items": 100,
    },
    "essay_on_man_1751": {
        "cache": "essay_on_man_index.html",
        "urls": ["https://en.wikisource.org/wiki/An_Essay_on_Man"],
        "selectors": ["div.mw-parser-output"],
        "min_items": 200,
        "must_contain": ["AWAKE, my St"],
    },
    "dunciad": {
        "cache": "dunciad.html",
        "urls": [],
        "selectors": ["div.fullview-main"],
        "min_items": 500,
    },
    "pope_letters": {
        "cache": "pope_letters.html",
        "urls": [],
        "selectors": ["div.fullview-main"],
        "min_items": 50,
    },
    "miscellanies": {
        "cache": "miscellanies.html",
        "urls": [],
        "selectors": ["div.fullview-main"],
        "min_items": 200,
        "must_contain": [
            "melancholy Object",
            "honest Man as his good Name",
            "sweet Fop",
        ],
    },
    "memoirs_scriblerus": {
        "cache": "memoirs_scriblerus.html",
        "urls": [],
        "selectors": ["div.fullview-main"],
        "min_items": 200,
        "must_contain": ["Paw-Waw", "Ebn-Hai"],
    },
    "pope_iliad": {
        "cache": "pope_iliad.html",
        "urls": html_cache.gutenberg_urls(6130),
        "selectors": ["div.chapter"],
        "min_items": 15000,
        "must_contain": ["Achilles"],
    },
    # Wikisource verse/prose — scrapers fetch their own pages; cache is for run_one gating.
    "parnell_hermit": {
        "cache": "parnell_hermit.html",
        "urls": [
            "https://en.wikisource.org/wiki/The_Poetical_Works_of_Thomas_Parnell/Poem_23",
        ],
        "selectors": ["div.mw-parser-output", "div.poem"],
        "min_items": 200,
        "must_contain": ["Far in a wild", "seraph"],
    },
    "gay_trivia": {
        "cache": "gay_trivia.html",
        "urls": ["https://en.wikisource.org/wiki/Trivia_(Gay)/Part_1"],
        "selectors": ["div.mw-parser-output", "div.poem"],
        "min_items": 500,
        "must_contain": ["Through winter streets", "Trivia"],
    },
    "gay_shepherds_week": {
        "cache": "gay_shepherds_week.html",
        "urls": [
            "https://en.wikisource.org/wiki/The_Shepherd%27s_Week/Prologue",
        ],
        "selectors": ["div.mw-parser-output", "div.poem", "span.ws-poem-line"],
        "min_items": 400,
        "must_contain": ["Lobbin", "Blouzelinda"],
    },
    "mechanical_operation": {
        "cache": "mechanical_operation.html",
        "urls": [
            "https://en.wikisource.org/wiki/The_Works_of_the_Rev._Jonathan_Swift/Volume_2/"
            "A_Discourse_concerning_the_Mechanical_Operation_of_the_Spirit",
        ],
        "selectors": ["div.mw-parser-output p", "div.mw-parser-output"],
        "min_items": 15,
        "must_contain": ["Enthusiast", "spirit"],
    },
    "battle_of_the_books": {
        "cache": "battle_of_the_books.html",
        "urls": [
            "https://en.wikisource.org/wiki/The_Works_of_the_Rev._Jonathan_Swift/Volume_2/"
            "The_Battle_of_the_Books/A_full_and_true_Account_of_the_Battle,_%26c.",
        ],
        "selectors": ["div.mw-parser-output p", "div.mw-parser-output"],
        "min_items": 15,
        "must_contain": ["Whoever", "Ancient", "Modern"],
    },
}


class SourceSanityError(RuntimeError):
    pass


def _item_text(item) -> str:
    if item is None:
        return ""
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        text = item.get("text") or item.get("line") or ""
        return text if isinstance(text, str) else str(text)
    for attr in ("line", "text"):
        value = getattr(item, attr, None)
        if isinstance(value, str) and value:
            return value
    return ""


def _result_stats(result) -> tuple[int, str]:
    items = [item for _, item in _flatten(result)]
    blob = "\n".join(_item_text(item) for item in items)
    return len(items), blob


def check_sanity(name: str, config: dict, result) -> None:
    count, blob = _result_stats(result)
    min_items = config.get("min_items", 1)
    if count < min_items:
        raise SourceSanityError(
            f"{name}: only {count} items (need >= {min_items}); not writing"
        )
    for needle in config.get("must_contain") or []:
        if needle.lower() not in blob.lower():
            raise SourceSanityError(
                f"{name}: missing expected text {needle!r}; not writing"
            )


def _log_result(name: str, result) -> None:
    if isinstance(result, dict):
        total = sum(len(v) if isinstance(v, list) else 1 for v in result.values())
        print(f"[result] {name}: {len(result)} categories, {total} items")
        for cat, items in result.items():
            if isinstance(items, list):
                print(f"  - {cat}: {len(items)}")
            elif isinstance(items, dict):
                print(f"  - {cat}: dict {len(items)} keys")
    elif isinstance(result, list):
        print(f"[result] {name}: list of {len(result)}")
    else:
        print(f"[result] {name}: {type(result).__name__}")


async def run_one(name: str, config: dict) -> None:
    cache_name = config["cache"]
    html, origin = html_cache.load_html(cache_name, config.get("urls") or [])
    print(f"[html] {name}: {origin} ({len(html)} bytes)")

    selectors = config.get("selectors") or [config["selector"]]
    divs, used_selector = html_cache.select_nodes(html, selectors)
    print(f"[scrape] {name}: {len(divs)} nodes with '{used_selector}'")
    if not divs:
        raise SourceSanityError(f"{name}: selector matched nothing: {selectors}")

    result = await scrapers.SCRAPERS[config.get("scraper", name)](divs, sent_tokenize)
    if isinstance(result, dict):
        only = tuple(config.get("only_category_prefixes") or ())
        skip = tuple(config.get("skip_category_prefixes") or ())
        result = {
            cat: items for cat, items in result.items()
            if (not only or cat.startswith(only)) and not (skip and cat.startswith(skip))
        }
    _log_result(name, result)
    check_sanity(name, config, result)

    db_source = config.get("db_source", name)
    if config.get("clear", True):
        print(f"[db] {name}: clearing {db_source}...")
        clear_source(db_source)
    elif config.get("clear_categories"):
        print(f"[db] {name}: clearing categories {config['clear_categories']}...")
        clear_source_categories(db_source, config["clear_categories"])

    print(f"[db] {name}: pushing as source={db_source}...")
    push_scraper_output(db_source, result)
    print(f"[done] {name}")


async def run_all(only: list[str] | None = None) -> None:
    names = only or list(SOURCES.keys())
    ok: list[str] = []
    failed: list[tuple[str, str]] = []

    for name in names:
        if name not in SOURCES:
            print(f"[skip] {name}: not in SOURCES")
            continue
        if SOURCES[name].get("scraper", name) not in scrapers.SCRAPERS:
            print(f"[skip] {name}: not a known scraper")
            continue
        try:
            await run_one(name, SOURCES[name])
            ok.append(name)
        except Exception as exc:
            failed.append((name, str(exc)))
            print(f"[fail] {name}: {exc}")
            traceback.print_exc()

    print("\n=== scrape summary ===")
    print(f"ok: {ok or 'none'}")
    if failed:
        print("failed:")
        for name, err in failed:
            print(f"  - {name}: {err}")

    print("\n[embed] backfilling missing MiniLM vectors...")
    try:
        from backfill_embeddings import main as embed_missing
        embed_missing()
    except Exception as exc:
        print(f"[embed] skipped: {exc}")


if __name__ == "__main__":
    import sys
    requested = sys.argv[1:] or None
    asyncio.run(run_all(requested))
