# Echo to the Sense

Repository: **ScriblerBot**. Echo to the Sense is a local dual concordance to writings by the Scriblerus Club. Sense search asks what a passage is about. Contrary search looks for passages that oppose the Ask. Sound search asks how a verse line chimes.

## Repository Layout

- **`backend/`** — FastAPI server (`main.py`), LangGraph research pipeline (`research_graph.py`), Sense/Sound retrieval (`scriblerus_search.py`, `scriblerus_sound.py`), Sense SLM embedder (`ml.py`), prosody analyzer (`prosody_analyzer.py`), DB models, and scrapers.
- **`training/`** — Evaluation harnesses, Sense/Sound IR metrics, ablation markers, and unit tests (`pyproject.toml` adds `backend/` to `pythonpath`).
- **`scribler-bot/`** — Next.js UI (proxies `/api-backend` to `http://127.0.0.1:8000`).
- **`data/`** — Offline lookup caches (DNB aliases and ECCO period vocabulary).

## Environment & Configuration

Create a `.env` file in the repository root with local database connection string (and OpenRouter key if running benchmarks):

```env
DATABASE_URL="postgresql+psycopg2://postgres:postgres@localhost:5432/postgres"
OPENROUTER_API_KEY="<your-key-here>" # Required for benchmarks
```

> **Optional Private Datasets:** This public repository does not ship private, hand-labeled Sense/Sound pads. Authorized contributors looking to run the full local **Create Data** workspace should restore the ignored files from [`MartinScriblerus/ScriblerBot-data`](https://github.com/MartinScriblerus/ScriblerBot-data) into the repo root and `scribler-bot/public/`. Without them, **Research** still builds and runs normally, while **SensePad** hydrates an empty local overlay and the **Sound** desk falls back to a manual file picker.

---

## First-Time Setup

### 1. Start PostgreSQL
Ensure Homebrew `postgresql@15` is running on port `5432`:
```bash
brew services start postgresql@15
pg_isready -h localhost -p 5432
```

> **Note on PostgreSQL:** This project uses a local Homebrew `postgresql@15` instance on `localhost:5432`. If you previously ran Postgres in Docker with default `postgres:postgres` credentials, stop Docker Desktop first so port `5432` doesn't collide with an empty or separate Docker volume.

### 2. Set up the Python environment
From the repository root, create and activate your virtual environment:
```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
playwright install chromium
```

### 3. Initialize and populate the database
Create the typed tables (required once; snapshot restoration also creates them):
```bash
python backend/db.py
```

**Option A: Restore the canonical snapshot (Recommended)**
```bash
pg_restore --clean --if-exists -h localhost -U postgres -d postgres \
  backups/scriblerus-20260822.dump
```

**Option B: Scrape from scratch**
Fetches/caches HTML, parses texts, analyzes prosody, and generates `gte-small` Sense embeddings:
```bash
# Scrape all sources
python backend/run_scrapers.py

# Or scrape a specific subset (a single failure won't abort the run)
python backend/run_scrapers.py memoirs_scriblerus gulliver
```
*(NLTK data downloads automatically when running `backend/run_scrapers.py`.)*

*(Optional)* To backfill missing vector embeddings without re-scraping (safe to re-run; skips rows that already have a vector):
```bash
python backend/backfill_embeddings.py
```

---

## Day-to-Day Usage

Once the database is populated, you only need two terminal tabs to run the full stack:

### 1. Start Ollama & the FastAPI Backend
```bash
source venv/bin/activate
./run_api.sh --restart-ollama

# For quieter memory usage on an 8GB Mac:
./run_api.sh --no-reload
```

### 2. Start the Next.js Frontend
Proxies `/api-backend` to `http://127.0.0.1:8000`:
```bash
cd scribler-bot
npm install # First time only
npm run dev
```

---

## Corpus Snapshot

`backups/scriblerus-20260822.dump` is the current canonical Postgres dump (custom `-Fc` format, about 160 MB). It is gitignored (`backups/*.dump`) — restore from it locally; do not commit it.

```bash
# write a new snapshot after a scrape you trust
mkdir -p backups
pg_dump -Fc -h localhost -U postgres -d postgres -f backups/scriblerus-YYYYMMDD.dump

# restore (wipes existing tables in that database)
pg_restore --clean --if-exists -h localhost -U postgres -d postgres \
  backups/scriblerus-20260822.dump
```

The current local PostgreSQL database contains **42,900 rows**, all with embeddings. `search_literature` searches six of these tables, totaling **41,020 rows**; it excludes `misc_rows` (1,880 rows).

| Table | Embedded rows |
| :--- | ---: |
| `poem_nodes` | 32,982 |
| `chapter_prose_nodes` | 2,683 |
| `short_general_nodes` | 2,299 |
| `play_nodes` | 1,394 |
| `general_nodes` | 1,355 |
| `poem_annotation_nodes` | 307 |
| `misc_rows` | 1,880 |

The active Sound round `sound-corpus-7` (`training/out/active_round.json`) was built from **1,395 lines** and **1,483 links** across **7 poems**, producing **4,870 sound pairs**.

Older dumps in `backups/` can be deleted once you no longer need them.

Re-scrape only if you change a parser. Gutenberg and some Wikisource fetches 403 from this environment; ECCO pages on quod.lib.umich.edu are blocked. Keep `html_sources/dunciad.html`, `miscellanies.html`, `memoirs_scriblerus.html`, and `pope_letters.html` (those are the irreplaceable TCP-ECCO snapshots, already in git). Other HTML under `html_sources/` is a local fetch cache and is gitignored.

---

## How Scraping is Wired

```
backend/run_scrapers.py          html_cache: local snapshot or fetch+retry, BS4 select
        │
        ▼
scrapers.py              Per-work state machine → nodes.py objects
        │
        ▼
db.py                    Flatten → typed tables; analyze_prosody() on insert
        │
        ▼
backfill_embeddings.py   thenlper/gte-small (Sense SLM) into embedding FLOAT[]
        │
        ▼
main.py                  /scriblerus/search (Sense) + /search-by-sound (Sound)
```

### `backend/run_scrapers.py`

Orchestrator only — no Playwright. `html_cache.py` loads `html_sources/{cache}` or fetches a URL list (Gutenberg `/files/`, PGLAF mirror listing, then `/cache/epub/`). Non-200 and gateway-error bodies are rejected. `SOURCES` maps a scraper name to:

- **cache** / **urls** / **selectors** — local snapshot, remote fallbacks, first CSS selector that matches
- **min_items** / **must_contain** — sanity gate; a thin or empty parse does not `clear_source`
- optional **db_source**, **clear**, **clear_categories** — Book 4 of the Dunciad writes into the same `dunciad` source without wiping Books 1–3

`python backend/run_scrapers.py` runs every key in `SOURCES`. Extra argv names run a subset. After any successful source it backfills missing `embedding` values.

### How `scrapers.py` works

One async function per literary work. Each walks `divs` (or sentence-tokenized text from them) with regex start/end markers and emits a dict of category → list of `nodes.py` instances (Memoirs / Peri Bathous / Pope letters return a bare list). `SCRAPERS` at the bottom of the file is the name → function registry.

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

### `nodes.py` → Tables in `db.py`

| Class | Table | Prosody on scrape? |
| :--- | :--- | :--- |
| `PoemNode` | `poem_nodes` | Yes (full line) |
| `PoemAnnotationNode` | `poem_annotation_nodes` | No |
| `PlayNode` | `play_nodes` | Yes, except stage directions |
| `ShortGeneralNode` | `short_general_nodes` | Yes |
| `ChapterProseNode` | `chapter_prose_nodes` | First sentence only |
| `GeneralNode` | `general_nodes` | No |
| Leftover `dict`/`str` | `misc_rows` | No |

Every row also stores `source` (scraper name) and `category` (dictionary key from that scraper). Re-running a scraper calls `clear_source()` first so rows are never duplicated.

### Search Columns

* **Sound:** Uses `prosody_vector` and live phonetic scoring (`prosody_analyzer.py` via CMUdict / `pronouncing`), written during `push_scraper_output`. Exploring from a line also uses a **Sound tape** (shared variation, demotions, contour, joins, in-line chime)—see `TOOL_METHODS.md`.
* **Sense:** Uses `embedding` from **`thenlper/gte-small` (Sense SLM)**. Legacy rollback uses `all-MiniLM-L6-v2` via `reembed.py rollback`. Do not confuse this with masked language models (e.g., MacBERTh), which are not sentence retrievers. `backend/run_scrapers.py` fills missing vectors at the end of a run, or you can run `backend/backfill_embeddings.py` standalone.

> **Methods Log:** See `TOOL_METHODS.md` for the running build capture (Greimas Ask, desk gold, quizzes, tape) and deployment checklist (*restart API + Next → Try quiz → Save mix → Ask / Explore sound*). Do not re-embed `gte-small` for that pass.

---

## After a Scrape

Restart the API so it picks up new rows. If Sense results still look stale after embeddings finish, call `POST /scriblerus/clear-cache` (or restart the server).

---

## Ask / LangGraph

### Execution & UI Model
* **Runtime:** A query enters via `POST /scriblerus/ask` → `research_graph.step_research()` → `_run_until_wait()` → `build_langgraph().invoke(...)`. State initializes via `new_state()` and persists in an in-memory `_threads` dictionary (using pinned `langgraph`—no hand-rolled loop).
* **Interface:** Rather than using an anythropomorphic chatbot, the UI renders results in **line cards** (`citations`). Distinctive Sense hits (`role: echo`) surface stronger Sound controls. Each card exposes two actions: **Provide context** and **Explore sound**.

### Retrieval Paths
There is **no separate topic table**, and external dictionaries/corpora are never indexed as second search collections—all Club matches come from the PostgreSQL Club corpus, combining `gte-small` vectors with lexical Motif matches:

* **Similar Path:** Starts with the user's raw Ask unchanged. When widening beyond a literal term, `_next_sense_query` expands through a typed ladder: curated motif synonyms → **`dnb_alias`** → period spelling / Ollama period forks → `period_vocab` (`gte-small` neighbors ∩ ECCO attestation) → semantic neighbors and aside-mined short motifs. Do not hand-map modern themes onto Club works or pin `sources` on narrow queries.
* **Contrary Path:** Runs an independent branch inside the same graph shell (`search` / `reassess` / `guide`). Instead of widening the original term, it invents opposing conceptual Motif foils, probes them Motif-only, and seats passages that sustain a genuine thematic contrast.

---

### DNB Aliases (Entity & Periodical Bridges)

Modern-language queries often need to resolve to anachronistic 18th-century terms (for example, bridging *"Society of Friends"* to *"Quakers"* or *"George Fox"*).

* **How it works:** `training/dnb_aliases.py` crawls public-domain *Dictionary of National Biography* (1885–1900) leads on Wikisource once, extracts sparse edges, and writes a compact inverted map to `data/dnb_aliases/aliases.json` (committed to git).
* **Zero setup for users:** `./run_api.sh` verifies the file exists at startup; Ask-time never makes live network or Wikidata calls.
* **Where it runs:**
  1. **Pass 0 search:** Immediately after the initial Ask and Motif synonym probes, up to two `dnb_alias` probes run against Club Sense (`DNB alias · probing …`) before `reassess` or `widen`.
  2. **Widen ladder:** Sits second in `_next_sense_query` (`curated_motif` → **`dnb_alias`** → `period_spelling` → `period_fork` → `period_vocab` → neighbors).

```bash
# Maintainers only — refresh the shipped map (slow due to Wikisource rate limits)
python -m training.dnb_aliases                 # Volumes 1–63
python -m training.dnb_aliases --volumes 1,20 --merge
```

### Similar Path (LangGraph Topology)

This section covers the **Similar** Ask loop. Contrary invent/probe runs as a separate branch inside the same graph shell (`search` / `reassess` / `guide`), seating Motif foils instead of widen pebbles.

```
POST /scriblerus/ask
        │
        ▼
dispatch → intent → search (Postgres gte-small; floor = _sense_floor)
        │
        ▼
language / topic / echo → reassess
        │
        ├── thin + unused next query ──▶ widen ──────▶ search
        ├── unused approved line ──────▶ bear_down ──▶ search
        ├── scatter (fat pass, low mean) ▶ need_focus (WAIT)
        └── else ──────────────────────▶ brief / guide (WAIT) ──▶ followup
```

* **Node contract & streaming:** Every node is `_lg_node`-wrapped and must return a **new** `dict` (LangGraph drops `None` or same-object returns). Requests with `Accept: text/event-stream` stream `preview` labels followed by `done`; standard `curl` requests receive a single JSON body from `step_research()`.
* **Wait states (`awaiting_user`):** Pauses only at `intent` (chat), `guide` (round complete), or `need_focus` (scatter—prompts the reader for a tighter motif while keeping current cards visible). `widen` and `bear_down` never wait.

```bash
# Inspect current Mermaid graph topology
PYTHONPATH=backend:. python3 -c "from research_graph import build_langgraph; print(build_langgraph().get_graph().draw_mermaid())"
```

| From | Router | Destinations |
| :--- | :--- | :--- |
| `dispatch` | `state["phase"]` | Active node, or `followup` if paused at `guide` / `need_focus` |
| `intent` | Research vs. chat | `search`, `brief`, or `END` |
| `reassess` | `_reassess` verdict | `widen`, `bear_down`, `END` (`need_focus`), or `brief` |
| `widen` / `bear_down` | Always | `search` |
| `brief` | Always | `END` |
| `followup` | Next motif vs. chat | `search` or `intent` |

#### Card Actions & Tuning Knobs
* **UI output:** `citations` are approved lines; `echo` marks lines that stand apart as strong Sound seeds.
* **Provide context (`POST /scriblerus/context`):** Language signs lines and expands surrounding couplet pairs while span Sense relevance holds. Both language and validator checks must sign the note (uses neither Ollama nor NLTK POS).
* **Explore sound (`POST /scriblerus/search-by-sound`, `from_line=true`):** Uses CMU rhyme, stress, and onsets (`poetic=True`), not Sense cosine. Verse → Verse stays on the Ridge couplet path. The **Prose** toggle scores 2-clause cola windows, then shows the full sentence that holds the hit. Sliding cola windows that share a clause collapse to the higher-scoring card. Cold **Sound Search** scores every eligible verse line.
* **Configuration defaults (`research_graph.py`):** Restart the API after editing—`_COMPILED_GRAPH` is cached in memory.
  * `TARGET_HITS=12`, `MAX_LOOPS=3`
  * `claim_sim()` / Similar consideration floor: `0.40`
  * `unsupported_approve_sim()`: returns `claim_sim()`, default `0.40` (for Motif-less Matches)
  * `_next_sense_query` ladder: `curated_motif` → `dnb_alias` → `period_spelling` → `period_fork` → `period_vocab` → `neighbors`
  * Sound scoring: `prosody_analyzer.py` + `scriblerus_sound.py` (see `TODO.md`)

---

### Sanity Checks & Smoke Tests

A healthy research Ask returns `phase: "guide"` or `"need_focus"`, `awaiting_user: true`, and populated `citations` (`stats.loop` counts Similar widen passes only).

```bash
# 1. Compile check and pipeline status
python3 -m py_compile backend/research_graph.py
PYTHONPATH=backend:. python3 -c "from research_graph import status, new_state; print(status()['pipeline']); print(new_state({'question':'fairyland'})['phase'])"

# 2. In-process research step check
PYTHONPATH=backend:. python3 - << 'PY'
from research_graph import step_research, _threads
_threads.clear()
d = step_research(None, {"question": "fairyland", "limit": 8})
print(d["phase"], d["awaiting_user"], d["verdict"], d["stats"])
print("cites", len(d.get("citations") or []), "preview", d.get("preview"))
PY

# 3. Live HTTP endpoint checks
curl -s http://127.0.0.1:8000/health | python3 -m json.tool
curl -s -X POST http://127.0.0.1:8000/scriblerus/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"fairyland"}' | python3 -m json.tool
```

---

### Similar Claim Bars

| Bar | Constant | Role |
| :--- | :--- | :--- |
| **Consideration (`0.40`)** | `claim_sim()` / `RESEARCH_MIN_SIM` / tune-popout Similar floor | Minimum threshold for a line to be scored, sit in *Not Followed*, receive a sentence boost, or carry `concept_similarity`. Raising the popout raises this floor. |
| **Unsupported Matches (`0.40`)** | `unsupported_approve_sim()` | Minimum threshold for Motif-less bare Ask-cosine hits to enter **Matches**. Motif-exact, period-exact, DNB, and held `concept_hold` seats bypass this bar. |

`unsupported_approve_sim()` returns `claim_sim()`, so both bars move together when the popout floor changes. Promotion into Matches still gates through `_similar_pass_for_matches` / `_hit_hold_worthy`.

---

### Contrary Search Pipeline

Contrary retrieval runs in an isolated branch of `backend/research_graph.py` and never modifies Similar widen ladders or claim bars:

1. **Invent & vet:** Checks curated `_MOTIF_ANTONYMS` first; otherwise prompts local `qwen2.5:3b` to invent opposing concepts (`_llm_contrary_concepts` / `_discover_generic_contrary_poles`). Live desk invent leads with up to three corpus `anchor_lines` after `Target term: {Ask}` so a new ask can follow the archive sense. The foil desk shows those lines. Frozen eval and `FOIL_CACHE_ONLY` stay **bare-term only** (`SCRIBLER_CONTRARY_ANCHOR_INVENT=0`); appending lines on that path would change the `foil_cache` key.
2. **Filter & archive gate:** Drops Ask-morphology invent junk and root-stem nonces prior to verification. Archive-absent poles can be retained as semantic-only foils, with a limited period-translation attempt to seat attested period foils alongside them.
3. **Structured verify (`_verify_contrary_concepts`):** Requires explicit contrast (`binary_incompatible` or `salient_dimension`), a checkable contrast sentence, and `opposite_of` naming the Ask. Timeouts fail closed without blacklisting poles as same-kind neighbors.
4. **Bounded Ollama budget:** Caps invent/retry spins (`_CONTRARY_REINVENT_MAX`, barren rounds). Retry prompts retain rejected-neighbor history so `foil_cache` can hit exact prior user strings — a **retry** invent is a different cache key than the first fork.
5. **Motif-only probing & desk sift:** Probes run with `motif_only=True`, up to five foils per retrieve (`_CONTRARY_PROBE_POLE_MAX = 5`), into a shared heap of 32 (`_CONTRARY_HEAP`). The final desk holds 12 passages live (`_CONTRARY_CONCEPT_DESK_CAP = 12`) and 7 in offline evaluation, shared across foils. Dense/bare Ask-cosine serves only as a fallback when no Motif foil held.
6. **Post-graph rerank & hygiene:** A fresh Ask clears search memos; bi-encoder and cross-encoder rerankers score only the bounded final list (`SCRIBLER_CONTRARY_RERANK` / `CONTRARY_OUTPUT_CE`). Offline evaluation then removes relaxed-gate lines scoring below the weakest strict line; the live desk retains those lines with their penalties. SSE streams remain JSON-safe with heartbeats.

#### Evaluation harness and frozen scores

Contrary invent/cache contracts, gold-harvest `run_tag` steps, rerank reproduction, ablation switches, Pareto tables, and Sound@k / Ridge tables live in [`TOOL_METHODS.md`](TOOL_METHODS.md). Open work lives in [`TODO.md`](TODO.md).

The canonical Contrary baseline is the full-pipeline run `training/out/pipeline_eval/full26_stepBCD_20261220/summary.json`.

### Models used for retrieval and reranking

- **Sense index:** stock `thenlper/gte-small`, a 12-layer BERT encoder producing 384-dimensional vectors (33.36M parameters). `ml.score_map` calibrates cosine scores at cutoffs.
- **Contrary bi-encoder:** `training/out/contrary_embedder`, a separate fine-tuned `gte-small` (33.36M parameters, maximum sequence length 256). It was trained for 4 epochs on 167 examples from 117 training Asks (`training/out/contrary_embedder/eval_summary.json`). Enabled by default with `SCRIBLER_CONTRARY_RERANK=1`.
- **Contrary cross-encoder:** `cross-encoder/ms-marco-MiniLM-L-6-v2`, 6 layers, 384 hidden dimensions, 22.71M parameters. `CONTRARY_OUTPUT_CE=1` enables output scoring; `CONTRARY_CE_REPAIR=1` reclones memory-mapped weights if the probe returns non-finite scores. Both default to enabled. The earlier per-pole sift, `CONTRARY_CE`, defaults to `0`.
- **Sound ranker:** Ridge v4 with 13 features and α=100, fitted on 1,913 positive pairs and 11,478 contrasts.

### Frozen benchmark summaries

**Similar — all splits (`split=all`), n=168 queries, 1,279 marked passages — run tag `retrieval_similar` (retrieval mode).** Source: `training/out/pipeline_eval/retrieval_similar/summary.json`.

| MRR | MRR 95% CI | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Recall@10 | MAP | nDCG@10 |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.7294 | [0.6720, 0.7809] | 0.6250 | 0.7976 | 0.8631 | 0.9107 | 0.4630 | 0.4060 | 0.4605 |

**Similar — all splits (`split=all`), n=168 queries, 1,279 marked passages — run tag `prepush_20261227_132600_similar_full` (full graph).** Source: `training/out/pipeline_eval/prepush_20261227_132600_similar_full/summary.json`.

| MRR | MRR 95% CI | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Recall@10 | MAP | nDCG@10 |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.7043 | [0.6430, 0.7632] | 0.6012 | 0.7917 | 0.8393 | 0.8750 | 0.4214 | 0.3677 | 0.4342 |

**Contrary — test split, n=26 queries, 124 marked passages — run tag `full26_stepBCD_20261220` (canonical full-pipeline baseline).** Source: `training/out/pipeline_eval/full26_stepBCD_20261220/summary.json`.

| MRR | MRR 95% CI | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Recall@10 | MAP | nDCG@10 |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.3558 | [0.1987, 0.5000] | 0.2308 | 0.4615 | 0.5000 | 0.5385 | 0.1289 | 0.0873 | 0.1148 |

**Contrary — test split, n=26 queries, 124 marked passages — run tag `contrary_parity_20261227_145652` (December 27 diagnostic).** Source: `training/out/pipeline_eval/contrary_parity_20261227_145652/summary.json`.

| MRR | MRR 95% CI | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Recall@10 | MAP | nDCG@10 |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.3462 | [0.1827, 0.5160] | 0.2692 | 0.4231 | 0.5000 | 0.5000 | 0.1418 | 0.0958 | 0.1101 |

**Contrary — test split, n=26 queries, 98 returned passages — run tag `contrary_ablation_r3_ce_offline` (historical frozen-pool replay).** Source: `training/out/pipeline_eval/contrary_ablation_r3_ce_offline/summary.json`.

| MRR | MRR 95% CI | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Recall@10 | MAP | nDCG@10 |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.3635 | [0.1923, 0.5321] | 0.3077 | 0.3846 | 0.4615 | 0.5000 | 0.1322 | 0.0908 | 0.1421 |

**Active Sound round `sound-corpus-7` — test split, same-poem pool, n=80 queries (all from Addison's *Campaign*), defaults policy.** Source: `training/out/active_round.json`.

| MRR | MAP | Recall@1 | nDCG@1 | Recall@3 | nDCG@3 | Recall@5 | nDCG@5 | Recall@10 | nDCG@10 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.3663 | 0.3277 | 0.1938 | 0.2250 | 0.3937 | 0.3173 | 0.4688 | 0.3474 | 0.6625 | 0.4114 |

**Ridge v4 — leave-one-poem-out held-out poems, run tag `prosody/ridge_v4_final`.** Values are macro averages over poems. Source: `training/out/prosody/ridge_v4_final/sound_weights_ridge_v4.json`.

| Held-out set | Queries | MRR | Sound@1 | Sound@3 | Sound@5 | nDCG@5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rhyme in, Scriblerian poems (6) | 678 | 0.6410 | 0.3565 | 0.4912 | 0.5662 | 0.5130 |
| Rhyme in, all poems (7) | 878 | 0.6055 | 0.3335 | 0.4766 | 0.5548 | 0.4914 |
| Rhyme out, Scriblerian poems (6) | 474 | 0.1987 | 0.0491 | 0.1255 | 0.1875 | 0.1382 |

### Run the Contrary evaluation

The default interactive desk uses `SCRIBLER_CONTRARY_ANCHOR_INVENT=1`. `training/eval_pipeline.py` forces `SCRIBLER_CONTRARY_ANCHOR_INVENT=0`. Copy the cache first so new entries are written only to the temporary copy and `foil_cache.json` stays clean. Use a new run tag each time, because the harness resumes an existing run.

```bash
(
  set -euo pipefail
  EVAL_TMP="$(mktemp -d /tmp/scribler_eval.XXXXXX)"
  cp foil_cache.json "$EVAL_TMP/foil_cache.json"
  export SCRIBLER_OLLAMA_CACHE="$EVAL_TMP/foil_cache.json"
  export PYTHONPATH="$PWD/backend:$PWD"
  PYTHONHASHSEED=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OLLAMA_SEED=42 \
  SCRIBLER_CONTRARY_ANCHOR_INVENT=0 \
  SCRIBLER_CONTRARY_RERANK=1 CONTRARY_CE=0 \
  CONTRARY_OUTPUT_CE=1 CONTRARY_CE_REPAIR=1 CONTRARY_CE_MIN=-999.0 \
  venv/bin/python -m training.eval_pipeline \
    --pad contrary_gold_enriched.jsonl \
    --mode full --relations opposite --split test --limit 100 --seed 42 \
    --run "contrary_eval_$(date +%Y%m%d_%H%M%S)"
  echo "Temporary evaluation cache: $SCRIBLER_OLLAMA_CACHE"
)
```

Compare the nested `entries` objects of the original and temporary caches to count new entries. See [`TOOL_METHODS.md`](TOOL_METHODS.md) for the mode boundary and slice metrics.

### Python test suite

```bash
(
  TEST_TMP="$(mktemp -d /tmp/scribler_test.XXXXXX)"
  cp foil_cache.json "$TEST_TMP/foil_cache.json"
  SCRIBLER_OLLAMA_CACHE="$TEST_TMP/foil_cache.json" venv/bin/python -m pytest -q
)
```

Current result (December 27, 2026): **928 passed, 3 skipped, 2 xfailed**.

---

## Contrary Foil Steering (Human-in-the-Loop)

* **Terminology:** The UI relation `opposite` and backend term `contrary` refer to the same pipeline—standardized here as **Contrary** (in contrast to **Similar**, which uses cosine similarity and is untouched by steering).
* **Why steer manually:** Because cosine similarity cannot distinguish *"near"* from *"opposed"*, Contrary relies on invented and verified foils. When automatic gates seat a weak foil, steering lets a reader **Keep** true opposites and **Drop** poor foils in real time—logging every choice as training data for future fine-tuning.

### Implementation Status

| Phase | Scope | State |
| :--- | :--- | :--- |
| **1** | Event log, log endpoint, per-Ask browser ban list, and richer foil provenance on the SSE receipt | Built |
| **2** | Foil table with Keep / Drop in the right rail, phrase-exact bans, optional reasons, and live search steering | Built |
| **2b** | Replacement proposals (Keeps stay pinned; the standard invent path fills empty slots) | Built (basic) |
| **3** | Training export split by Ask (`python -m training.hitl_contrary_export`) | Built (basic; not yet run on real labels) |
| **4** | Opt-in ablations (`SCRIBLER_HITL_REPLAY` / `--hitl-replay` built, default off; `--hitl-ft-model` pending fine-tuned weights) | Partly built |

### Steered Search Flow
Steering never pauses execution—the search runs identically to an unsteered query, surfacing foil cards as they are seated so you can act on them or ignore them:

```mermaid
flowchart LR
    A[Ask, Contrary] --> B[Invent and vet foils]
    B --> C[Verify and seat on desk]
    C --> D[Retrieve and claim lines]
    C -. contrary_fan receipt .-> E[Foil cards]
    E -->|Keep / Lock In| F[Pin in contrary_poles]
    E -->|Drop / Kick Out| G[Add to Ask ban list]
    G -->|next run: contrary_banned| B
    G -->|hide that foil's lines now| D
    E -->|any action| H[(hitl_contrary_events.jsonl)]
    D -->|run finished| H
```

### Phase 1: Event Logging, Bans & Provenance

* **Event log:** `training/hitl_contrary.py` appends one JSON line per event to `training/hitl_contrary_events.jsonl` via `POST /scriblerus/feedback/contrary` (`GET` returns counts). Similar-path events are rejected so Similar cannot pollute the log.
* **Asynchronous reason tags:** Typed reasons append as new `annotate` rows referencing the original `event_id` without mutating existing lines, letting you annotate in a second window without blocking search. `merged_events()` joins them on export.
* **Multi-window concurrency:** Writes acquire a file lock, and every event records `window_id` (per browser tab) and `thread_id`.
* **Per-Ask ban list:** `scribler-bot/app/utils/hitlContrary.ts` stores dropped foils in `localStorage` keyed by the full Ask phrase (supporting multi-word Asks). Bans expire after 24 hours, can be cleared per Ask, and travel in the request as `contrary_banned` (when empty, the payload is unchanged).
* **Read-only provenance:** Each path in `contrary_fan` includes `origin`, `via`, `period_from`, `contrast_axis`, `contrast_sentence`, and `cues` for UI display only—no retrieval or claim gate reads them.
* **Run record:** When a Contrary run finishes, the client logs a `final_retrieve` event listing seated foils and line counts; untouched foils count as implicit accepts.

#### Evaluation Hygiene

> **Before You Annotate:** Add the Asks you intend to run *without steering* to `training/hitl_heldout_asks.txt` (one per line). Run `python -m training.hitl_contrary_summary` at any time to inspect Keeps, Drops, reasons, and untouched foils per Ask—it warns and exits non-zero if a held-out Ask contains steering events, and Phase 3 training exports automatically exclude every listed Ask.

No word lists are hardcoded: reason tags are free-form strings, and the default pipeline never reads the event log. To keep evaluations unbiased:
1. Freeze held-out Asks before annotating, and split every export by Ask.
2. Live events never feed back into the default pipeline; they apply only via the opt-in toggles in Phase 4.
3. Replaying your own steering decisions on the Asks that generated them measures an **upper-bound oracle ceiling**, not an unbiased generalization estimate.
4. Labels evaluate only foils proposed by the system—indicating which proposals are weak, not which foil would have been optimal.

---

### Phase 2: Right-Rail Foil Desk & Live Steering

* **Foil table (`scribler-bot/app/components/FoilDesk.tsx`):** Replaces Similar's *"Not followed"* cosine ticker in the right rail (Contrary has no cosine cutoff). Rows group into **Kept**, **Open**, and **Dropped**, persist across updates, and scroll cleanly.
* **Keep | Drop toggle:** Connected two-state control per row. **Keep** pins the foil; **Drop** bans it for the current Ask and hides its lines immediately. Clicking the active side again logs an `undo` event so mis-clicks leave no training label. Clicking **Keep** on a Dropped row lifts the ban and pins it (use **Search again** to fetch lines if the running search already skipped retrieval for that foil).
* **Plain-English rejection reasons:** Candidates dropped by search appear as **Open** rows with one-line explanations mapped from internal drop codes (`_WHY_PLAIN`, e.g., *"It is the opposite of a different word, not of the Ask"*), allowing you to rescue them via **Keep**. Seated foils that hold zero lines display why (e.g., *"Line restates the Ask without opposing it (3 of 4 lines)"*).
* **Live in-flight steering:** Every Keep or Drop posts a full snapshot to `POST /scriblerus/steer/contrary` (`backend/live_steering.py`, keyed by tab and Ask). Running searches check this state before verify, after verify, before each foil's retrieval, and at roster assembly—halting unstarted work for dropped foils (in-flight verify calls still complete).
* **Trust model for Kept foils:** Because the reader judges the foil rather than individual lines, a Kept foil is stamped `user` and bypasses automated Ollama-invent guards (weak anti-paraphrase, foreign axis, too general, Ask-end staging, two-evidence rule, and session reject list). Its lines must still name the foil and cannot merely restate the Ask. If a foil is marked both Kept and Dropped, **Dropped wins**.
* **Soft flags (*foreign antonym axis*):** Foils flagged as *"Its dictionary opposite is a different word; kept for you to judge"* (decided by near-ties across five cosine comparisons) proceed to verify and stay visible on the desk, but their lines do not claim unless you explicitly **Keep** them—guarding against false friends like *"Self-denial"* under *"initiation"*. Flagged foils do not count toward the Motif floor of `3` (set `CONTRARY_FOREIGN_AXIS_HARD=1` to restore hard drops).
* **Search again (`contrary_fill`):** Appears after any steering change, re-running with your Keeps pinned, Drops banned, and standard invent/vet filling only the remaining open slots (logging new proposals as `propose` events).
* **Optional drop reasons:** Dropping a foil reveals optional reason chips and a text input that attach asynchronously as an `annotate` event.
* **Whole-phrase, Ask-scoped bans:** `_pole_user_banned` normalizes full phrases (`secular_official`, `secular official`, and `secular officials` match as one ban, without banning standalone `secular` or `official`). Unlike the legacy Ollama `Ignore` hint, `contrary_banned` is enforced as a hard roster filter per Ask and included in the result cache key.

---

### Phases 3 & 4: Dataset Export & Oracle Replay

* **Dataset export (`python -m training.hitl_contrary_export`):** Writes `train.jsonl`, `dev.jsonl`, and `manifest.json` to `training/out/hitl_contrary/`. Each `(Ask, foil)` pair resolves to the last decision per window; disagreements across windows mark the pair `disputed` and exclude it from both splits. Splits are deterministic by Ask hash, exclude `training/hitl_heldout_asks.txt`, and record the source log's SHA-256 in `manifest.json`.
* **Oracle replay (`SCRIBLER_HITL_REPLAY=1` or `python -m training.eval_contrary_poles --hitl-replay`):** Seeds an Ask with its agreed Keeps and Drops. Always report this as an **oracle ceiling**—it never applies to held-out Asks or Similar queries.
* **Pending (`--hitl-ft-model`):** Not yet built (pending fine-tuned model weights).

### Known Limits

* The period-translation gate (`period_foil_ask_blind`, `period_child_closer_to_foil`) can still drop polysemous parallels that sit closer to the Ask in embedding space (e.g., `plain` for `down to earth`).
* Foils flagged with *foreign antonym axis* seat with zero lines until manually Kept.
* Replacement proposals (`Search again`) pass through the standard invent/vet gates, so a roster may remain short if gates reject all new proposals (override by Keeping a rejected candidate).
* Rejected candidates that vanish before reaching a recorded drop appear as *"Rejected before search"*.
* Steering labels judge foils rather than individual lines; a valid foil may still yield zero lines for the reason displayed on its desk row.

---

### Contrary Ablation Evaluation Notes

Harness commands, gate switches, and design notes live in [`TOOL_METHODS.md`](TOOL_METHODS.md).

---

## Ollama (Research Sidecar)

Matches always come from **PostgreSQL + `thenlper/gte-small` (Sense SLM)**. Ollama never writes gold or invents Matches—it acts strictly as a **narrow probe inventor** when deterministic lookup paths fall short:

| Role | Small / Deterministic Path | Ollama Fallback (Last Resort) |
| :--- | :--- | :--- |
| **Contrary poles** | Curated `_MOTIF_ANTONYMS` when mapped | Invent antitheses (`−` Sense SLM neighbors) |
| **Sterile Similar** | `curated` → **`dnb_alias`** → `period_spelling` → `period_vocab` → `neighbors` | Period forks before `period_vocab`, when Motif has not claimed Matches |
| **Long Ask** | Heuristic motif compression | Motif compression if heuristic is weak |

### Setup & Workflow
Install Ollama once from [ollama.com](https://ollama.com) so the CLI is on your `PATH`, then use `./run_api.sh` day-to-day (no separate terminal for `ollama serve` is needed):

```bash
# Default: starts ollama serve if needed, pulls qwen2.5:3b (~1.9 GB) if missing, and launches uvicorn
./run_api.sh
curl -s http://127.0.0.1:8000/health | python3 -m json.tool   # Expects "ollama": true

# Optional flags
./run_api.sh --skip-ollama     # API only (poles/forks will be thin)
./run_api.sh --restart-ollama  # Recover if the desk reports a Metal / library creation error

# Larger machines only (memory preflight still applies)
OLLAMA_MODEL=llama3.1:8b ./run_api.sh
```

* **Memory safety & Docker:** Invent refuses to cold-load a model that exceeds available memory and reports it on the desk. Native Ollama + `./run_api.sh` is the recommended local path; Docker is not required for local desk use.
* **Stack dependencies:** Sense and Ask ranking use PostgreSQL `gte-small` `FLOAT[]` vectors + PyTorch cosine (loaded from local disk). Sense pad / `Sense@k` gold evaluation does **not** require Ollama, LangSmith is never required, and Chroma (`ingest_chroma.py`) is unused.
* **Vector sanity check:** `postgres_vectors.embedded` should contain tens of thousands of rows after a dump restore or scrape; if it reads `0`, restore the canonical dump or run `python backend/backfill_embeddings.py`.

```bash
# Quick Contrary pole tests (non-determinism is expected; contract the filters and sample poles)
python -m pytest training/test_contrary_poles.py -q
python -m training.eval_contrary_poles          # Requires Ollama; outputs neighbor-rate report
```

---

## Create Data (`Sound Desk`, `Sense Pad`, `Prosody Review`, `Paired Review`)

The **Create Data** view in the UI contains four tabs (full methodology lives in [`TOOL_METHODS.md`](TOOL_METHODS.md)):

| Tab | Component | Export File | Purpose |
| :--- | :--- | :--- | :--- |
| **Sound desk** | `ScansionDesk` | `corpus.jsonl` | Hand-marked meter, links, and intensity → *Calibrate Sound* → *Try quiz* → *Save mix* |
| **Sense pad** | `SensePad` | `sense_pad.jsonl` | Hermetic Ask ↔ passage gold on **Similar / Contrary**. Orthogonal / Neither is measured in eval, not marked as pad gold. The schema allows `train` / `dev` / `test`; the current shared pad is entirely `train`. |
| **Prosody Review** | `ProsodyReview` | review judgments | Human tiers for Sound candidates against a pinned seed |
| **Paired Review** | `PairedReview` | `paired_review.jsonl` | Dual-channel marks: Sound lock × Sense of the Ask. Literary glosses are derived. Private; gitignored. |

### Two-tier Sound search

* **Cold Sound Search** scores every eligible verse line. The reader who starts from the search bar has opted to be thorough. Cold search stays verse.
* **Find Sound Match** on a Sense card can hop Verse or Prose. A prose hit is scored on a cola window and displayed as the full containing sentence.
* Record: [`TOOL_METHODS.md`](TOOL_METHODS.md) § Two-tier Sound search.

### Shared-File Bootstrap (Authorized Contributors)
* **Sound desk:** Restore `sound_corpus.jsonl` to the repository root and `scribler-bot/public/sound_corpus.jsonl` from the private data repository. Your first visit seeds browser `localStorage` from the shared file if present; afterward, your local bag is never overwritten automatically (clicking **Load shared corpus** merges missing shared poems without overwriting existing work). If absent, use the manual file picker.
* **Sense pad:** Restore `sense_pad.jsonl` and `scribler-bot/public/sense_pad.jsonl` from the private data repository. Browser marks layer on top of that baseline (or start empty via the file picker if absent). Export your full bag back to the private data repository when promoting gold—**never commit private labels to this public repository**.
* **Isolation:** Sense pad edits do not alter live `gte-small` ranking, claim bars, or Sound *Save mix* priors; Sound and Sense bags remain completely separate.

### Promote Sound desk markings (bag → private data → local seed)

Desk **Add to bag** / **Stash** write **browser `localStorage` only**. They do **not** change git. To train, quiz, Save-mix, or share gold:

1. **Export the bag** (not a single poem, unless you truly want poem-only backup): Sound desk → **Download corpus.jsonl**. That file should contain every poem you intend as shared gold (e.g. the six classics + `epistle_arbuthnot`).
2. **Local seed (this checkout):** copy the bag onto the ignored paths (already gitignored via `/sound_corpus*.jsonl`):
   ```bash
   cp ~/Downloads/corpus.jsonl sound_corpus.jsonl
   cp ~/Downloads/corpus.jsonl scribler-bot/public/sound_corpus.jsonl
   ```
   Hard-refresh Create Data → Sound desk → **Load shared corpus** (merges poems the bag lacks; your open marks still win).
3. **Private data repo** ([`MartinScriblerus/ScriblerBot-data`](https://github.com/MartinScriblerus/ScriblerBot-data)): commit the **same bag** as `sound_corpus.jsonl` there (and optionally a poem-only snapshot such as `sound_corpus.epistle_arbuthnot.jsonl`). **Do not** `git add` these files in the public ScriblerBot repo.
4. **Calibrate / eval on this machine:** Calibrate Sound → upload `sound_corpus.jsonl` (or the Downloads export) → **Try quiz** → **Save mix**. For CLI rounds: annotate → `python -m training.pipeline build …` → `python -m training.eval_sound <round_id> …`.
5. **Other machines / fresh clones:** pull from `ScriblerBot-data`, restore the two paths in step 2, then Load shared corpus / Calibrate as above.

| Artifact | Role |
| :--- | :--- |
| Browser bag (`localStorage`) | Working marks; not durable |
| Poem JSONL (`epistle_arbuthnot.jsonl`) | Optional single-poem backup |
| Bag JSONL (`corpus.jsonl` → `sound_corpus.jsonl`) | Shared Sound gold |
| Calibrate **Save mix** | Live Research Sound weights / prior for this checkout |

### Sense IR (`Pad Metrics & Figures`)

Runners, metrics, ablation wiring, and the fine-tuning roadmap are in [`TOOL_METHODS.md`](TOOL_METHODS.md) and [`TODO.md`](TODO.md).

---

### Sense Vector Smoke Checks

Long Asks are compressed to a short motif before `gte-small` embedding (via Ollama if running, or a content-word heuristic fallback). Self-consistency checks compare live `gte-small` vectors against stored PostgreSQL `FLOAT[]` vectors (expected cosine `~1.0`).

```bash
# Fast check: vector coverage + live-vs-stored cosine consistency
python -m training.eval_sense --skip-probes

# Full check: includes motif probes and long-Ask compression (slower)
python -m training.eval_sense
python -m training.eval_sense --json

# Live API smoke endpoint
curl -s -X POST http://127.0.0.1:8000/scriblerus/ask/smoke -H 'content-type: application/json' -d '{}'
```
*(Sound pipeline verification remains `POST /scriblerus/train/test` + `python -m training.eval_sound`.)*

---

### Related Documentation

* **[`TOOL_METHODS.md`](TOOL_METHODS.md)** — Pipeline mechanics, gates, eval harnesses, and frozen scores
* **[`TODO.md`](TODO.md)** — Open Sound, Sense/IR, and Sanity/Product checklists
* **[`Safe_SoundSense_Harness.md`](Safe_SoundSense_Harness.md)** — Prosody regression boundary
* **[`CONTRARY_GOLD_EVAL_HISTORY.md`](CONTRARY_GOLD_EVAL_HISTORY.md)** — Append-only Contrary gold eval history
* **[`docs/RESEARCH_NOTES.md`](docs/RESEARCH_NOTES.md)** — Offline research notes

---

## Copyright, Academic Use & Intellectual Property Notice

**Copyright:** © 2026 Matthew Reilly. All Rights Reserved.

* **Permitted Non-Commercial & Review Use:** Individual literary scholars, researchers, reviewers, and prospective employers are expressly permitted to clone, inspect, and execute this software locally on their own machines for non-commercial humanities research, scholarly citation, and technical evaluation.
* **Reserved Commercial & Derivative Rights:** No license is granted to redistribute, sublicense, host as a service, fork into commercial or derivative software products, extract proprietary annotation schemas/rubrics, or use any code, weights, datasets, or written materials in this repository for training, fine-tuning, or evaluating third-party machine learning models without explicit prior written permission from the author.
