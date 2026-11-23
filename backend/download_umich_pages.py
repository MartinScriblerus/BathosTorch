"""
Helper script to download the umich.edu pages using Playwright with proper
browser context to handle Cloudflare challenges.
"""

import asyncio
from playwright.async_api import async_playwright
from pathlib import Path

# URLs to download
URLS = {
    'pope_letters': 'https://quod.lib.umich.edu/e/ecco/004809116.0001.002?rgn=main;view=fulltext',
    'memoirs_scriblerus': 'https://quod.lib.umich.edu/e/ecco/004809278.0001.000?rgn=main;view=fulltext',
    'dunciad': 'https://quod.lib.umich.edu/e/ecco/004809160.0001.000?rgn=main;view=fulltext',
    'miscellanies': 'https://quod.lib.umich.edu/e/ecco/004898469.0001.000?rgn=main;view=fulltext',
}

async def download_page(browser, name: str, url: str, output_dir: Path):
    """Download a single page with Cloudflare handling."""
    page = await browser.new_page()
    try:
        print(f"[{name}] Navigating to {url}...")
        await page.goto(url, wait_until="networkidle", timeout=60000)
        
        # Wait a bit for any Cloudflare challenges to complete
        print(f"[{name}] Waiting for page to fully load...")
        await page.wait_for_timeout(5000)
        
        # Check if we got past Cloudflare
        title = await page.title()
        if "Just a moment" in title:
            print(f"[{name}] Cloudflare challenge detected, waiting longer...")
            await page.wait_for_timeout(10000)
        
        # Get the HTML
        html = await page.content()
        
        # Save to file
        output_file = output_dir / f"{name}.html"
        output_file.write_text(html, encoding='utf-8')
        
        print(f"[{name}] Saved {len(html)} bytes to {output_file}")
        
    except Exception as e:
        print(f"[{name}] Error: {e}")
    finally:
        await page.close()


async def main():
    output_dir = Path(__file__).resolve().parents[1] / 'html_sources'
    output_dir.mkdir(exist_ok=True)
    
    async with async_playwright() as p:
        # Use a non-headless browser for better Cloudflare handling
        browser = await p.chromium.launch(headless=False)
        
        try:
            for name, url in URLS.items():
                await download_page(browser, name, url, output_dir)
                # Add delay between requests
                await asyncio.sleep(2)
        finally:
            await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
