# ScriblerBot

Sound and sense search over a Scriblerus Club corpus. The Next UI lives in `scribler-bot/`.

## Scrape & Run

 The API talks to Postgres on `localhost:5432`. Credentials in `.env` / `database.py` (`postgres:postgres`) match Docker’s default image, so if you previously ran Postgres in Docker, that corpus lives in a Docker volume and disappears from `localhost:5432` whenever Docker Desktop is stopped. Homebrew `postgresql@15` is a different cluster (same port when Docker is off). This project’s path is local Postgres.

```bash
# 1. Postgres (Homebrew)
brew services start postgresql@15
pg_isready -h localhost -p 5432

# 2. Python env (from repo root)
source venv/bin/activate
# first time only:
#   python -m venv venv && source venv/bin/activate
#   pip install -r requirements.txt   # or the packages already in venv
#   playwright install chromium
#   nltk downloads happen automatically in run_scrapers.py

# 3. Create typed tables (needed once; restore also creates them)
python db.py

# 4. Preferred: restore the canonical snapshot instead of re-scraping
pg_restore --clean --if-exists -h localhost -U postgres -d postgres \
  backups/scriblerus-20260822.dump

# 4b. Or scrape (fetches/caches HTML, parses, inserts + prosody + MiniLM)
python run_scrapers.py
# subset: python run_scrapers.py memoirs_scriblerus gulliver
# one source failing does not abort the rest; bad output is not written

# 5. Optional: re-embed only (safe; skips rows that already have a vector)
python backfill_embeddings.py

# 6. API (original command)
uvicorn main:app --reload
# quieter on an 8GB Mac: ./run_api.sh --no-reload

# 7. Frontend (proxies /api-backend → http://127.0.0.1:8000)
cd scribler-bot && npm install && npm run dev
```

`.env` should contain:

```
DATABASE_URL="postgresql+psycopg2://postgres:postgres@localhost:5432/postgres"
```

### Corpus snapshot

`backups/scriblerus-20260822.dump` is the current canonical Postgres dump (custom `-Fc` format, about 160 MB, **44k embedded rows**). That size is fine to keep on disk. It is gitignored (`backups/*.dump`) — restore from it locally; do not commit it.

```bash
# write a new snapshot after a scrape you trust
mkdir -p backups
pg_dump -Fc -h localhost -U postgres -d postgres -f backups/scriblerus-YYYYMMDD.dump

# restore (wipes existing tables in that database)
pg_restore --clean --if-exists -h localhost -U postgres -d postgres \
  backups/scriblerus-20260822.dump
```

Older dumps in `backups/` can be deleted once you no longer need them.

Re-scrape only if you change a parser. Gutenberg and some Wikisource fetches 403 from this environment; ECCO pages on quod.lib.umich.edu are blocked. Keep `html_sources/dunciad.html`, `miscellanies.html`, `memoirs_scriblerus.html`, and `pope_letters.html` (those are the irreplaceable TCP-ECCO snapshots, already in git). Other HTML under `html_sources/` is a local fetch cache and is gitignored.

---

## How scraping is wired

```
run_scrapers.py          html_cache: local snapshot or fetch+retry, BS4 select
        │
        ▼
scrapers.py              Per-work state machine → nodes.py objects
        │
        ▼
db.py                    Flatten → typed tables; analyze_prosody() on insert
        │
        ▼
backfill_embeddings.py   all-MiniLM-L6-v2 into embedding FLOAT[]
        │
        ▼
main.py                  /scriblerus/search (Sense) + /search-by-sound (Sound)
```

### `run_scrapers.py`

Orchestrator only — no Playwright. `html_cache.py` loads `html_sources/{cache}` or fetches a URL list (Gutenberg `/files/`, PGLAF mirror, then `/cache/epub/`). Non-200 and gateway-error bodies are rejected. `SOURCES` maps a scraper name to:

- **cache** / **urls** / **selectors** — local snapshot, remote fallbacks, first CSS selector that matches
- **min_items** / **must_contain** — sanity gate; a thin or empty parse does not `clear_source`
- optional **db_source**, **clear**, **clear_categories** — Book 4 of the Dunciad writes into the same `dunciad` source without wiping Books 1–3

`python run_scrapers.py` runs every key in `SOURCES`. Extra argv names run a subset. After any successful source it backfills missing `embedding` values.

### `scrapers.py`

One async function per work. Each walks `divs` (or sentence-tokenized text from them) with regex start/end markers and emits a dict of category → list of `nodes.py` instances (Memoirs / Peri Bathous / Pope letters return a bare list). `SCRAPERS` at the bottom of the file is the name → function registry.

| Source | Origin | Typical node types |
|---|---|---|
| `volume_one` | Gutenberg | mixed verse / prose / play |
| `moral_essays` | Gutenberg | `PoemNode` (epistles; Essay on Man is separate) |
| `essay_on_man_1751` | Wikisource | `PoemNode` |
| `elwin_popeworks` | Gutenberg | poems + commentary (`PoemNode`, `GeneralNode`, …) |
| `three_hours` | Gutenberg | `PlayNode` + intros |
| `tale_of_a_tub` | Gutenberg | `ChapterProseNode` / short prose |
| `beggars_opera` | Gutenberg | `PlayNode` |
| `gulliver` | Gutenberg | `ChapterProseNode` by part |
| `peri_bathous` | Wikisource | short / general prose |
| `dunciad` | local `html_sources/dunciad.html` | Variorum books I–III, notes |
| `dunciad_book4` | Wikisource | same `dunciad` source, Book IV verse/notes |
| `dunciad_1743_paratext` | Wikisource (cached) | 1743 prefaces, Aristarchus, appendices, indices |
| `pope_letters` | local HTML | letters |
| `miscellanies` | local HTML | whole paragraphs by piece |
| `memoirs_scriblerus` | local HTML | `ChapterProseNode` (e.g. Ebn-Hai-Paw-Waw) |
| `pope_iliad` | local `html_sources/pope_iliad.html` (Gutenberg 6130) | `PoemNode` books 1–24, Pope preface/arguments |

TCP-ECCO HTML already lives in `html_sources/`. Do not delete those files; live scrape of quod.lib.umich.edu is blocked.

### `nodes.py` → tables in `db.py`

| Class | Table | Prosody on scrape? |
|---|---|---|
| `PoemNode` | `poem_nodes` | yes (full line) |
| `PoemAnnotationNode` | `poem_annotation_nodes` | no |
| `PlayNode` | `play_nodes` | yes, except stage directions |
| `ShortGeneralNode` | `short_general_nodes` | yes |
| `ChapterProseNode` | `chapter_prose_nodes` | first sentence only |
| `GeneralNode` | `general_nodes` | no |
| leftover dict/str | `misc_rows` | no |

Every row also has `source` (scraper name) and `category` (dict key from that scraper). Re-running a scraper calls `clear_source()` first so rows are not duplicated.

**Whose text.** Searchable rows are Pope, the Scriblerus Club, and notes he printed in the work (Dunciad footnotes, the Fermor preface). Later editors (Elwin, Buckley) are not stored as final text. Printed line numbers, blank rows, and `{`/`}` crumbs are dropped at insert.

### Search columns

- **Sound** uses `prosody_vector` / live phonetic scoring (`prosody_analyzer.py`), written during `push_scraper_output`.
- **Sense** uses `embedding` (`all-MiniLM-L6-v2`). `run_scrapers.py` fills missing vectors at the end; `backfill_embeddings.py` does the same if you run it alone.

---

## After a scrape

Restart the API so it sees new rows. If Sense still looks stale, `POST /scriblerus/clear-cache` (or restart) after embeddings finish.
