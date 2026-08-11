"""
Runner for scrapers.py.

This does three things:
1. Launches a headless browser (Playwright), navigates to each source
   page, and collects the `div` elements each scraper function expects
   as its `divs` argument.
2. Runs the appropriate scraper against those divs.
3. Pushes the resulting nodes into Postgres (via db.py).
"""

import asyncio
import nltk
from playwright.async_api import async_playwright

import scrapers
from db import push_scraper_output, clear_source
from nltk.tokenize import sent_tokenize

from dotenv import load_dotenv
load_dotenv()

# Make sure the punkt tokenizer data is available before anything calls
# sent_tokenize. This is a one-time download, cached afterward.
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

peri_bathous_url='https://en.wikisource.org/wiki/The_Works_of_the_Rev._Jonathan_Swift/Volume_17/Martinus_Scriblerus,_or_the_Art_of_Sinking_In_Poetry'
three_hours_url='https://www.gutenberg.org/cache/epub/37667/pg37667-images.html'
moral_essays_url='https://www.gutenberg.org/cache/epub/2428/pg2428-images.html'
iliad_odyssey_url='https://www.gutenberg.org/cache/epub/6130/pg6130-images.html'
volume_one_url='https://www.gutenberg.org/cache/epub/32190/pg32190-images.html'
tale_of_a_tub_url='https://www.gutenberg.org/cache/epub/4737/pg4737-images.html'
beggars_opera_url='https://www.gutenberg.org/cache/epub/2421/pg2421-images.html'
swift_miscellanies_url='https://www.gutenberg.org/cache/epub/623/pg623-images.html'
elwin_popeworks_url='https://www.gutenberg.org/files/43271/43271-h/43271-h.htm'
gulliver_url='https://www.gutenberg.org/files/829/829-h/829-h.htm'
pope_letters_url='	https://quod.lib.umich.edu/e/ecco/004809116.0001.002?rgn=main;view=fulltext'
memoirs_scriblerus_url='https://quod.lib.umich.edu/e/ecco/004809278.0001.000?rgn=main;view=fulltext'
dunciad_url='https://quod.lib.umich.edu/e/ecco/004809160.0001.000?rgn=main;view=fulltext'
miscellanies_url='https://quod.lib.umich.edu/e/ecco/004898469.0001.000?rgn=main;view=fulltext'


# Each entry: scraper name -> (source URL, CSS selector for the divs
# that scraper expects to iterate over).
SOURCES = {
    # Gutenberg books - some use div.chapter, others use body > p depending on format
    'volume_one':          {'url': volume_one_url, 'selector': 'body > p'},  # cache/epub format
    'moral_essays':         {'url': moral_essays_url, 'selector': 'body > p'},  # cache/epub format
    'elwin_popeworks':      {'url': elwin_popeworks_url, 'selector': 'body > p'},  # files format with body > p
    'three_hours':          {'url': three_hours_url, 'selector': 'body > p'},  # cache/epub format
    'tale_of_a_tub':        {'url': tale_of_a_tub_url, 'selector': 'body > p'},  # cache/epub format
    'beggars_opera':        {'url': beggars_opera_url, 'selector': 'body > p'},  # cache/epub format
    'gulliver':             {'url': gulliver_url, 'selector': 'div.chapter'},  # files format with div.chapter
    
    # Wikisource - use mw-parser-output p for content
    'peri_bathous':         {'url': peri_bathous_url, 'selector': 'div.mw-parser-output p'},
    
    # TCP-ECCO - downloaded HTML files (Cloudflare blocks live scraping)
    'dunciad':              {'url': 'file:///Users/matthewreilly/Documents/twilio-prax/html_sources/dunciad.html', 'selector': 'div.fullview-main'},
    'pope_letters':         {'url': 'file:///Users/matthewreilly/Documents/twilio-prax/html_sources/pope_letters.html', 'selector': 'div.fullview-main'},
    'miscellanies':         {'url': 'file:///Users/matthewreilly/Documents/twilio-prax/html_sources/miscellanies.html', 'selector': 'div.fullview-main'},
    'memoirs_scriblerus':   {'url': 'file:///Users/matthewreilly/Documents/twilio-prax/html_sources/memoirs_scriblerus.html', 'selector': 'div.fullview-main'},
}


async def get_divs(page, url: str, selector: str):
    await page.goto(url, wait_until="networkidle")
    return await page.locator(selector).all()


async def run_one(browser, name: str, config: dict):
    if config['url'] == 'TODO':
        print(f"[skip] {name}: no URL configured in SOURCES yet")
        return

    page = await browser.new_page()
    try:
        print(f"[fetch] {name}: {config['url']}")
        divs = await get_divs(page, config['url'], config['selector'])
        print(f"[scrape] {name}: {len(divs)} divs found with selector '{config['selector']}'")
        
        if len(divs) == 0:
            print(f"[WARNING] {name}: No divs found! Check selector and URL.")
            return

        scraper_fn = scrapers.SCRAPERS[name]
        result = await scraper_fn(divs, sent_tokenize)
        
        # Log what the scraper returned
        if isinstance(result, dict):
            categories = list(result.keys())
            total_items = sum(len(v) if isinstance(v, list) else 1 for v in result.values())
            print(f"[result] {name}: returned {len(categories)} categories with {total_items} total items")
            for cat, items in result.items():
                if isinstance(items, list):
                    print(f"  - {cat}: {len(items)} items")
                elif isinstance(items, dict):
                    print(f"  - {cat}: dict with {len(items)} keys")
        elif isinstance(result, list):
            print(f"[result] {name}: returned list with {len(result)} items")
        else:
            print(f"[result] {name}: returned {type(result).__name__}")

        # Clear existing data to make this idempotent
        print(f"[db] {name}: clearing existing data...")
        clear_source(name)
        
        print(f"[db] {name}: pushing results to Postgres...")
        push_scraper_output(name, result)
        print(f"[done] {name}")
    finally:
        await page.close()


async def run_all(only: list[str] | None = None):
    """Run every configured scraper, or a subset if `only` is given, e.g.
    `run_all(['gulliver', 'dunciad'])`."""
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        try:
            names = only or list(SOURCES.keys())
            for name in names:
                if name not in scrapers.SCRAPERS:
                    print(f"[skip] {name}: not a known scraper")
                    continue
                await run_one(browser, name, SOURCES[name])
        finally:
            await browser.close()


if __name__ == "__main__":
    import sys
    # `python run_scrapers.py` -> run everything configured
    # `python run_scrapers.py gulliver dunciad` -> run just those
    requested = sys.argv[1:] or None
    asyncio.run(run_all(requested))
