# Echo to the Sense

Repository: **ScriblerBot**. Echo to the Sense is a local dual concordance to writings by the Scriblerus Club. Sense search asks what a passage is about. Sound search asks how a verse line goes. Contrary search looks for passages that oppose the Ask.

## Repository Layout

- **`backend/`** — FastAPI server (`main.py`), LangGraph research pipeline (`research_graph.py`), Sense/Sound retrieval (`scriblerus_search.py`, `scriblerus_sound.py`), Sense SLM embedder (`ml.py`), prosody analyzer (`prosody_analyzer.py`), DB models, and scrapers.
- **`training/`** — Evaluation harnesses, Sense/Sound IR metrics, ablation markers, and unit tests (`pyproject.toml` adds `backend/` to `pythonpath`).
- **`scribler-bot/`** — Next.js UI (proxies `/api-backend` to `http://127.0.0.1:8000`).
- **`data/`** — Offline lookup caches (DNB aliases and ECCO period vocabulary).

## Environment & Configuration

Create a `.env` file in the repository root with your local database connection string (and your OpenRouter key if running benchmarks):

```env
DATABASE_URL="postgresql+psycopg2://postgres:postgres@localhost:5432/postgres"
OPENROUTER_API_KEY="your-key-here" # Required for benchmarks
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
*(NLTK data downloads automatically when running `backend/run_scrapers.py`.)*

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

`backups/scriblerus-20260822.dump` is the current canonical Postgres dump (custom `-Fc` format, about 160 MB and **44k embedded rows**). It is gitignored (`backups/*.dump`) — restore from it locally; do not commit it.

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
* **Interface:** Rather than returning an anthropomorphized chat essay, the UI renders retrieved **line cards** (`citations`). Distinctive Sense hits (`role: echo`) surface stronger Sound controls. Each card exposes two actions: **Provide context** and **Explore sound**.

### Retrieval Paths
There is **no separate topic table**, and external dictionaries/corpora are never indexed as second search collections—all Club matches come from a single PostgreSQL `gte-small` vector index:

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
  * `claim_sim()` / Similar consideration floor: `~0.40`
  * `UNSUPPORTED_APPROVE_SIM`: `0.55` (for Motif-less Matches)
  * `_next_sense_query` ladder: `curated_motif` → `dnb_alias` → `period_spelling` → `period_fork` → `period_vocab` → `neighbors`
  * Sound scoring: `prosody_analyzer.py` + `scriblerus_sound.py` (see `SOUND_TODO.md`)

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

### Similar Claim Bars (`0.40` vs. `0.55`)

Do not conflate these two thresholds when reading tests or ablations:

| Bar | Constant | Role |
| :--- | :--- | :--- |
| **Consideration (`~0.40`)** | `claim_sim()` / tune-popout Similar floor | Minimum threshold for a line to be scored, sit in *Not Followed*, receive a sentence boost, or carry `concept_similarity`. Raising the popout raises this floor. |
| **Unsupported Matches (`0.55`)** | `UNSUPPORTED_APPROVE_SIM` | Minimum threshold for Motif-less bare Ask-cosine hits to enter **Matches**. Motif-exact, period-exact, DNB, and held `concept_hold` seats bypass this bar. |

Because `unsupported_approve_sim()` evaluates `max(claim_sim(), 0.55)`, raising the popout floor above `0.55` raises the Matches bar as well. Sentence checks can stamp scores below `0.55`, but promotion into Matches still gates through `_similar_pass_for_matches` / `_hit_hold_worthy`.

---

### Contrary Search Pipeline

Contrary retrieval runs in an isolated branch of `backend/research_graph.py` and never modifies Similar widen ladders or claim bars:

1. **Invent & vet:** Checks curated `_MOTIF_ANTONYMS` first; otherwise prompts local `qwen2.5:3b` to invent opposing concepts (`_llm_contrary_concepts` / `_discover_generic_contrary_poles`). Live desk invent appends up to two corpus `anchor_lines` after `Target term: {Ask}` so a new ask can follow the archive sense. Frozen eval and `FOIL_CACHE_ONLY` stay **bare-term only** (`SCRIBLER_CONTRARY_ANCHOR_INVENT=0`); appending lines on that path would change the `foil_cache` key. Those lines stay in the backend search log. The desk does not show them.
2. **Filter & archive gate:** Drops Ask-morphology invent junk and root-stem nonces prior to verification. Archive-absent poles hard-drop while attested Motif nouns stay.
3. **Structured verify (`_verify_contrary_concepts`):** Requires explicit contrast (`binary_incompatible` or `salient_dimension`), a checkable contrast sentence, and `opposite_of` naming the Ask. Timeouts fail closed without blacklisting poles as same-kind neighbors.
4. **Bounded Ollama budget:** Caps invent/retry spins (`_CONTRARY_REINVENT_MAX`, barren rounds). Retry prompts retain rejected-neighbor history so `foil_cache` can hit exact prior user strings — a **retry** invent is a different cache key than the first fork.
5. **Motif-only probing & desk sift:** Probes run with `motif_only=True` and a per-pole desk cap (`_CONTRARY_CONCEPT_DESK_CAP = 3`). Dense/bare Ask-cosine serves only as a fallback when no Motif foil held.
6. **Post-graph rerank & hygiene:** A fresh Ask clears search memos; bi-encoder and cross-encoder rerankers reorder only the bounded final list (`SCRIBLER_CONTRARY_RERANK` / `CONTRARY_OUTPUT_CE`). SSE streams remain JSON-safe with heartbeats.

#### Stabilization Contract (`Invent → foil_cache → Verify`)

Stabilize caching and verification **here** rather than re-running the full evaluation pad:

| Step | Code | Contract |
| :--- | :--- | :--- |
| **Build invent user** | `_contrary_invent_user` | Live desk: `Target term: {Ask}` plus up to two corpus anchor lines (+ lifecycle bags). Eval, gold harvest, and `FOIL_CACHE_ONLY`: bare-term only. Do **not** append anchor lines on the frozen eval path. |
| **Disk cache** | `_chat` + `SCRIBLER_OLLAMA_CACHE` / `FOIL_CACHE_ONLY` | SHA-256 of model + messages + options + format. Prompt or options drift → miss (live Ollama, or hard fail under `FOIL_CACHE_ONLY=1`). |
| **Vet / verify** | `_vet_invented_poles` → `_verify_contrary_concepts` | Fast-seat / explain-shield / thin-desk logic decides survivors and whether a **retry invent** (new user string → new cache key) runs. |
| **Eval harness** | `PYTHONHASHSEED=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m training.eval_pipeline --mode full --relations opposite` | Uses `foil_cache.json` + `OLLAMA_SEED=42`. `PYTHONHASHSEED=2` stabilizes the initial pole-probe ordering for **Balance**. The offline flags keep reranking on the local model cache, so a Hugging Face 403 or network stall does not interrupt the run. Smoke invent **and** retry keys on a handful of Asks before another 26-ask loop. |

> **Cache Safety:** Do not modify existing `foil_cache.json` entry values when debugging—copy the file first if you need a writable sandbox.

#### Post-Graph Neural Reranking

The live Contrary graph performs all candidate discovery, admission, retries, and Ollama foil generation before either neural reranker executes. `backend/research_graph.py:_snapshot()` caps the completed Contrary list (`7` candidates by default) and passes it to `_rerank_contrary_output()`. The rerankers do not add candidates or feed scores back into graph traversal.

1. **Fine-tuned bi-encoder (`SCRIBLER_CONTRARY_RERANK=1`):** A lazy singleton at `training/out/contrary_embedder` encodes the Ask and saved final passages in one batched `SentenceTransformer.encode(...)` call, recording cosine order in `contrary_embed_score`. If that checkpoint is absent, this stage fails open and the graph order stands.
2. **Cross-encoder (`CONTRARY_OUTPUT_CE=1`, default):** A lazy `cross-encoder/ms-marco-MiniLM-L-6-v2` singleton scores each saved passage against the foil's contrast query. `_contrary_ce_pair_query` uses the verified `contrast_sentence` when present, otherwise the foil regarding the shared axis, opposite of the Ask. Finite scores are stored as `contrary_ce_score`. A load or predict failure leaves the list unreordered by the cross-encoder.
3. **Score and desk filter:** Available component scores are converted to ranks and averaged into `contrary_output_rerank_score`. A line that cleared a relaxed gate (`ask_lemma_overlap`, thin Motif evidence, or concept similarity below `0.30`) then has `contrary_gate_penalty` subtracted. That line stays on the desk only when its penalized score is at least the weakest score among lines that passed the strict claim check. If that filter would empty the desk, the ranked list is kept. Pole-bound lines, phrase fragments, and failed Motif-sense checks still drop before this stage.

### Reproducing the Current Live Contrary Reranker Safely

> **Evaluation Rule:** Treat a live graph run and a frozen post-graph rerank as two separate claims. Never overwrite an existing `training/out/pipeline_eval/` run directory.

#### 1. Verify Contrary contracts
```bash
PYTHONPATH=backend:. venv/bin/python -m pytest \
  training/test_contrary_concepts.py \
  training/test_hitl_contrary.py \
  training/test_eval_pipeline.py -q
```

#### 2. Generate a fresh candidate-generation baseline
Run with current live CE repair settings enabled, but with the fine-tuned output bi-encoder disabled:
```bash
PYTHONHASHSEED=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTHONPATH=backend:. \
SCRIBLER_OLLAMA_CACHE="$PWD/foil_cache.json" OLLAMA_SEED=42 \
SCRIBLER_CONTRARY_ANCHOR_INVENT=0 \
SCRIBLER_CONTRARY_RERANK=0 CONTRARY_CE=0 CONTRARY_OUTPUT_CE=1 CONTRARY_CE_REPAIR=1 \
CONTRARY_CE_MIN=-999.0 \
venv/bin/python -m training.eval_pipeline \
  --pad contrary_gold_enriched.jsonl \
  --mode full --relations opposite --split test --limit 100 --seed 42 \
  --run contrary_a2_<YYYYMMDD>
```

#### 3. Verify live bi-encoder wiring
Run the same full pipeline with `SCRIBLER_CONTRARY_RERANK=1` into a **new** directory:
```bash
PYTHONHASHSEED=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTHONPATH=backend:. \
SCRIBLER_OLLAMA_CACHE="$PWD/foil_cache.json" OLLAMA_SEED=42 \
SCRIBLER_CONTRARY_ANCHOR_INVENT=0 \
SCRIBLER_CONTRARY_RERANK=1 CONTRARY_CE=0 CONTRARY_OUTPUT_CE=1 CONTRARY_CE_REPAIR=1 \
CONTRARY_CE_MIN=-999.0 \
venv/bin/python -m training.eval_pipeline \
  --pad contrary_gold_enriched.jsonl \
  --mode full --relations opposite --split test --limit 100 --seed 42 \
  --run contrary_row3_live_<YYYYMMDD>
```

#### 4. Assert candidate set identity
Both summaries must contain the same 26 test queries. Verify candidate identity before interpreting MRR:
```bash
python - <<'PY'
import json
from pathlib import Path

base = "contrary_a2_<YYYYMMDD>"
treatment = "contrary_row3_live_<YYYYMMDD>"
root = Path("training/out/pipeline_eval")

def rows(run):
    path = root / run / "per_query.jsonl"
    return {
        row["ask"]: row
        for row in map(json.loads, path.read_text().splitlines())
    }

a, b = rows(base), rows(treatment)
assert set(a) == set(b)
for ask in a:
    a_text = [hit["text"] for hit in a[ask].get("top_hits", [])]
    b_text = sorted(hit["text"] for hit in b[ask].get("top_hits", []))
    assert sorted(a_text) == b_text, f"candidate set changed for {ask}"
print("candidate sets preserved for all 26 queries")
PY
```

#### 5. Run clean offline post-graph attribution
Rerank the saved A2 candidate pool offline without entering `step_research()` or calling Ollama:
```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
SCRIBLER_CONTRARY_RERANK=1 CONTRARY_CE=0 CONTRARY_OUTPUT_CE=1 CONTRARY_CE_REPAIR=1 \
CONTRARY_CE_MIN=-999.0 \
PYTHONPATH=backend:. \
venv/bin/python -m training.replay_contrary_output \
  training/out/pipeline_eval/contrary_a2_<YYYYMMDD>/per_query.jsonl \
  --gold contrary_gold_enriched.jsonl
```

#### 6. Verify the historical frozen benchmark
```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
SCRIBLER_CONTRARY_RERANK=1 CONTRARY_CE=0 CONTRARY_OUTPUT_CE=1 CONTRARY_CE_REPAIR=1 \
CONTRARY_CE_MIN=-999.0 \
PYTHONPATH=backend:. \
venv/bin/python -m training.replay_contrary_output \
  training/out/pipeline_eval/contrary_ablation_r2_fullpool/per_query.jsonl \
  --gold contrary_gold_enriched.jsonl \
  --expected-summary training/out/pipeline_eval/contrary_ablation_r3_ce_offline/summary.json
```

> **Benchmark Invariants:** The historical replay must report **MRR `0.3635`**, **Hit@1 `0.3077`**, and **nDCG@10 `0.1421`**. Evaluate any fresh live baseline independently: candidate identity and reachability are hard invariants, and metric shifts must be reported as a new versioned baseline rather than compared directly against the historical R2 pool.

---

### Preliminary Contrary Reranking Ablation

* **Saved artifacts:**
  * Baseline graph: `training/out/pipeline_eval/contrary_ablation_r1_baseline/`
  * Post-graph bi-encoder: `training/out/pipeline_eval/contrary_ablation_r2_fullpool/`
  * Offline post-graph bi-encoder + repaired CE: `training/out/pipeline_eval/contrary_ablation_r3_ce_offline/`
* **Fixed invariants across runs:** All three summaries contain `26` `split=test` Contrary queries and `98` returned passages (`mean_returned=3.8`, `queries_returning_nothing=3`, `errors=0`, `marked_found_anywhere=0.1452`). Row 3 is a strict identity-preserving reorder of every Row 2 candidate. *(Note: The older Row 1 artifact records `n_returned` per query but stores only the first five passage texts, so full Row 1 text identity cannot be reconstructed, though candidate-count aggregates are identical.)*

| Configuration | MRR | Hit@1 | MAP | nDCG@5 | nDCG@10 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Row 1 — baseline graph | 0.2897 | 0.1538 | 0.0764 | 0.1179 | 0.1220 |
| Row 2 — + fine-tuned bi-encoder | 0.3122 | 0.1923 | 0.0801 | 0.1213 | 0.1261 |
| Row 3 — + repaired cross-encoder | **0.3635** | **0.3077** | **0.0908** | **0.1365** | **0.1421** |

| Slice | Row 1 MRR / Hit@1 | Row 2 MRR / Hit@1 | Row 3 MRR / Hit@1 |
| :--- | ---: | ---: | ---: |
| Satiric (14 queries) | 0.3452 / 0.2143 | 0.3119 / 0.1429 | **0.4190 / 0.3571** |
| Monosemous (12 queries) | 0.4028 / 0.2500 | 0.3431 / 0.1667 | **0.4681 / 0.4167** |
| Polysemous (10 queries) | 0.2200 / 0.1000 | **0.3500 / 0.3000** | 0.3333 / **0.3000** |
| Anachronism (8 queries) | 0.2500 / 0.1250 | 0.2500 / 0.1250 | 0.2292 / 0.1250 |

**Key Takeaways:**
* **Overall lift (Row 1 → Row 3):** **+25.5% MRR**, **+100.0% Hit@1**, **+18.8% MAP**, **+15.8% nDCG@5**, and **+16.5% nDCG@10**.
* **Slice behavior:** Top-rank recovery is strongest on **satiric** and **monosemous** queries. The bi-encoder accounts for the full **polysemous** lift; the cross-encoder adds no further gain on that slice.
* **Known boundaries:** Candidate recall (`marked_found_anywhere=0.1452`) and anachronism MRR remain the primary bottlenecks. `mild_orthogonal` has zero test queries in this split and is not evaluated here.

---

### Frontier LLM Pareto Comparison

`training/pareto_llm_eval.py` reranks the same saved Row 2 candidate pool offline without re-entering graph retrieval or invoking Ollama. Before prompting each model, candidates are shuffled with `random.Random(42)`, and returned indices are repaired to a valid permutation so reranking cannot drop candidates. Telemetry subtracts the `1500 ms` pacing delay from reported mean latency to isolate net inference time.

| Model | Net Rerank Latency | Parameters | Queries | MRR | Hit@1 | MAP | nDCG@5 | nDCG@10 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Row 1 — baseline graph | 0 ms / <1 ms | 33.36M base encoder | 26 | 0.2897 | 0.1538 | 0.0764 | 0.1179 | 0.1220 |
| Row 2 — + bi-encoder | ~12 ms | +33.36M reranker | 26 | 0.3122 | 0.1923 | 0.0801 | 0.1213 | 0.1261 |
| Row 3 — + cross-encoder | ~28 ms | +22.7M CE | 26 | **0.3635** | **0.3077** | 0.0908 | **0.1365** | **0.1421** |
| `openai/gpt-4o` | ~715 ms | Provider undisclosed | 23 | 0.2891 | 0.1739 | 0.0657 | 0.1247 | 0.1248 |
| `anthropic/claude-opus-4.5` | ~3582 ms | Provider undisclosed | 26 | 0.3397 | 0.2308 | **0.0904** | 0.1346 | 0.1313 |

*(Note: The `gpt-4o` artifact covers `n=23` scored queries after three provider errors, with `mean_returned=4.0` across those 23 rows. The Claude artifact routed through an OpenAI-compatible endpoint while retaining the provider identifier in `pareto_meta.model`.)*

| Slice | Row 1 MRR / Hit@1 | Row 2 MRR / Hit@1 | Row 3 MRR / Hit@1 | `gpt-4o` | `claude-opus-4.5` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Satiric | 0.3452 / 0.2143 | 0.3119 / 0.1429 | **0.4190 / 0.3571** | 0.2208 / 0.0833 | 0.3214 / 0.1429 |
| Monosemous | 0.4028 / 0.2500 | 0.3431 / 0.1667 | **0.4681 / 0.4167** | 0.3288 / 0.1818 | 0.4167 / 0.2500 |
| Polysemous | 0.2200 / 0.1000 | **0.3500 / 0.3000** | 0.3333 / **0.3000** | 0.3148 / 0.2222 | 0.2833 / 0.2000 |
| Anachronism | 0.2500 / 0.1250 | 0.2500 / 0.1250 | 0.2292 / 0.1250 | 0.2190 / 0.1429 | **0.3125 / 0.2500** |

**Interpretation:**
* **Speed & overall accuracy:** The local **Row 3** reranker achieves the highest overall MRR (`0.3635`) and Hit@1 (`0.3077`) while running more than an order of magnitude faster than either frontier API (`~28 ms` vs. `715–3582 ms`).
* **Slice specialization:** Row 3 leads on **satiric** and **monosemous** queries, whereas **Claude Opus 4.5** leads on **anachronism** queries (`0.3125` MRR / `0.2500` Hit@1).
* **Parameter accounting:** Parameter counts reflect disclosed local checkpoint weights only; no claim is made regarding undisclosed commercial API parameter counts.

### Cross-Genre Sound &amp; Sense Audit (35-Pair Diagnostic Benchmark)

`training/eval_paired_review.py` scores a private 35-pair Paired Review diagnostic set. Each pair carries a root Ask, a seed window, and a candidate, labeled for Sound Lock and for Sense of the Ask. The gold file and the LLM caches stay outside this repository. Ollama and OpenRouter rows reuse those caches.

| System | Sound ROC-AUC | Sound PR-AUC | Sound F1 | Pairwise Sense F1 | Mean Latency | Latency Ratio | Cost / 1k Pairs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `scriblerus_sound.py` | 0.5921 | 0.5934 | **0.5625** | — | 22.7 ms | 1.00× | $0.00 |
| `qwen2.5:3b` Local SLM | 0.4013 | 0.5248 | 0.0833 | 0.2727 | 783 ms | 34.5× | $0.00 |
| `openai/gpt-4o` | **0.6217** | **0.6294** | 0.5000 | 0.6875 | 1,152 ms | 50.8× | $0.59 |
| `anthropic/claude-opus-4.5` | 0.5230 | 0.5549 | 0.4848 | **0.8824** | 1,137 ms | 50.1× | $1.41 |

`scriblerus_sound.py` does not emit a Sense Match, so its Pairwise Sense F1 is blank.

**Slice highlights:**
* **Poem → Poem:** Sound ROC-AUC **0.7857** on the unchanged Verse → Verse path.
* **Poem → Prose:** Sound ROC-AUC **0.5600** after the hard ±25% stress cutoff was replaced with smooth Gaussian length-ratio decay.
* **Cold/Hot Sound hops:** Sound ROC-AUC **0.9583**.
* **Semantic inflation check:** **−0.2132**. Pairs marked Sense without Sound score below Neither, so the phonetic channel shows no semantic leakage.

**Retriever vs. post-retrieval verifier:**
* Claude Opus 4.5 is a strong **post-retrieval verifier**. Given a pair that has already been selected, it reads Sense well (**0.8824** Pairwise Sense F1). That is an O(1) judgment on one candidate. It is a poor acoustic judge (**0.4848** Sound F1) and remains about **50×** slower, at **$1.41 / 1k pairs**, than the local deterministic retrieval channels (**22.7 ms**, **$0.00**).
* The local Sound and Sense channels are **retrievers**. They rank the archive cheaply. A frontier model is better reserved for checking a short list after retrieval.
* On the **n=22** cross-genre pairs, leave-one-ask-out Ridge (α=100) looks strong in-sample (**0.7436** ROC-AUC) and collapses when an Ask is held out (**0.0769**). The zero-shot deterministic cross-genre features (**0.4615**) generalize better on this sample. A learned cross-genre ranker should wait for a larger cross-genre corpus.

### Figures & Frozen-Pool Evaluation

* [Pareto frontier](docs/figures/contrary_pareto_frontier.svg)
* [Diagnostic slice breakdown](docs/figures/contrary_diagnostic_slices.svg)
* [Frozen-pool ablation progression](docs/figures/contrary_ablation_progression.svg)

```bash
# Reproduce the vector figures offline (no API calls)
python training/pareto_figures.py

# Run the frozen-pool LLM harness only when evaluating a specific provider
python training/pareto_llm_eval.py \
  --provider ollama \
  --model qwen2.5:7b
```
*(OpenAI and Anthropic runs require `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` in `.env`. The harness never calls an external provider unless explicitly executed and always scores the saved 98-passage pool.)*

> **Public Repo vs. Full Artifact Setup:** A fresh clone includes all source code, evaluation harnesses, and SVG figures, and runs baseline retrieval out of the box (the fine-tuned Contrary bi-encoder fails open safely when `training/out/contrary_embedder` is absent). To reproduce the live **Row 3 neural-reranking configuration** (`MRR 0.3635`), restore the fine-tuned bi-encoder checkpoint, Cross-Encoder weights, shared Sense/Sound pads, and corpus dump from [`MartinScriblerus/ScriblerBot-data`](https://github.com/MartinScriblerus/ScriblerBot-data) (or regenerate them via `training/`).

---

## Discussion

> *Initial `v0.1` methodological boundaries—this section outlines empirical scope and limitations rather than a completed theoretical or historical argument.*

### Domain-Supervised Small Models vs. Zero-Shot Generalists
This comparison is intentionally asymmetric: the local bi-encoder is fine-tuned on this repository's Contrary judgments, whereas `gpt-4o` and `claude-opus-4.5` rerank the saved pool zero-shot. Rather than isolating parameter scale, this setup tests a practical Pareto question: whether compact, domain-grounded supervision outperforms direct use of a frontier API on rhetorical inversion.

* **Accuracy:** On the frozen sample, the local **Row 3** pipeline achieves the highest overall MRR (`0.3635` vs. `0.3397` for Claude and `0.2891` for GPT-4o) and Hit@1 (`0.3077` vs. `0.2308` and `0.1739`). Its satiric Hit@1 (`0.3571`) is **2.5×** Claude's (`0.1429`) and **4.3×** GPT-4o's (`0.0833`). While consistent with a specialist advantage, these aggregate figures do not isolate which specific component or training signal drove the lift.
* **Latency & cost:** Row 3 requires `~28 ms` of measured warm CPU reranking with zero per-query token cost, compared to `715 ms` net for GPT-4o and `3,582 ms` net for Claude (after subtracting the `1,500 ms` pacing interval). Because provider parameter counts are undisclosed and local vs. cloud serving environments differ, treat this as an operational comparison rather than a controlled hardware benchmark.

### Candidate-Pool Parity & Sample Size
* All three local rows evaluate `26` test queries and `98` returned passages (`mean_returned=3.8`, three zero-result queries, zero errors, and fixed `marked_found_anywhere=0.1452`). Row 3 strictly reorders the Row 2 pool without adding or dropping candidates.
* Claude evaluates the full 26-query set, whereas GPT-4o completed `23` queries due to three provider errors (`MRR 0.2891` over `n=23`; counting failed queries as zero yields a normalized 26-query MRR of `~0.2557`). Do not read GPT-4o's score as a complete 26-query paired comparison.
* Doubling Hit@1 (`0.1538` → `0.3077`) and lifting MRR (`0.2897` → `0.3635`) are descriptive gains on a small, single-curator test set—not proof of statistical significance or broad generalization. Bootstrap intervals are preserved in the saved summaries; multi-annotator replication, paired query-level tests, and a larger held-out collection are required for stronger claims.

### Upstream Recall Ceiling
Because rerankers run *after* candidate discovery, post-graph ordering cannot recover gold passages missing from the 98-candidate pool (`Recall@10` remains `0.1322` and `marked_found_anywhere` is `0.1452`, meaning ~85% of marked passages never enter the evaluated ranking). Expanding upstream Contrary recall, period-vocabulary coverage, and prosody-aware indexing are the primary next retrieval targets—alongside **anachronism**, where Claude's slice MRR (`0.3125`) currently outperforms Row 3 (`0.2292`).

### Known Gap: Motif-Surface Polysemy
* **Problem:** Invent may seat a valid foil (`sedate` → `excited`), while Motif injection pulls wrong senses of that surface form (e.g., *"excite attention"* alongside *"passionately excited"*). Off-sense lines often park in asides and stay hidden from final Match metrics.
* **Policy (defer hard gates):** **Do not** add one-off collocation rules yet, as they overfit individual Asks. Document examples and train later.
* **Labeling & harvest workflow:**
  * Mark **on-sense** Contrary passages on the Sense pad; append **off-sense** Motif-named lines to `training/out/contrary_motif_sense.jsonl` (or annotate `CONTRARY_CE_SHADOW=1` rows in `training/out/contrary_ce_shadow.jsonl`) as `{ask, foil, passage, sense: on|off}` to build `{foil}: opposite of {ask}` training triples.
  * For logging-only harvest after pad freeze, `eval_pipeline --mode full` emits `[##fine-tuning-log]` candidate lines for zero-hold foils and unranked asides (do not treat these as live claim changes). See [`SENSE_IR_CHALLENGES.md`](SENSE_IR_CHALLENGES.md) (C7) and [`SENSE_IR_ABLATIONS.md`](SENSE_IR_ABLATIONS.md) (§3.3).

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

Use these configurations when comparing pipeline variants by toggling individual components on or off against the full desk. These notes apply to **Contrary** only; Similar uses its own retrieval harness (`eval_pipeline --mode retrieval`).

---

#### How to Run Locally

From the repository root, with `venv` active and PostgreSQL (plus Ollama for `--mode full`) running:

**1. Unit & contract tests** *(no live Ollama invent required for most)*:
```bash
python -m pytest training/test_contrary_concepts.py training/test_hitl_contrary.py -q
```

**2. Nested Contrary gate ablations** *(null one or more gates and compare against a clean full desk)*:
```bash
# Disable a single gate (combine multiple with commas: weak_anti,foreign_axis,ask_surface,ask_ce_rank)
# Registry: training/sense_ablation_markers.py → CONTRARY_GATE_ABLATIONS
PYTHONHASHSEED=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
SCRIBLER_CONTRARY_ABLATION=weak_anti python -m training.eval_pipeline \
  --mode full --relations opposite

# Restore the legacy hard drop for the foreign-axis gate
PYTHONHASHSEED=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
CONTRARY_FOREIGN_AXIS_HARD=1 python -m training.eval_pipeline \
  --mode full --relations opposite
```

**3. Non-blocking Shadow CE logging**:
```bash
CONTRARY_CE_SHADOW=1 ./run_api.sh
```
Run a Contrary Ask in the UI and watch the API terminal for `@@C7 CE SHADOW · ask=… · n=… · floor=-8.8 · would_drop=…` and per-line `keep?` / `DROP? @score` diagnostics. Rows append to `training/out/contrary_ce_shadow.jsonl` (override via `CONTRARY_CE_SHADOW_LOG`).

**4. Sense IR baselines & probes**:
```bash
python -m training.eval_nli_vs_msmarco                               # Optional NLI vs. ms-marco probe (no live pipeline changes)
python -m training.eval_pipeline --mode retrieval                    # Similar A1 baseline (no Ollama invent)
PYTHONHASHSEED=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m training.eval_pipeline --mode full --relations opposite    # Full Contrary desk baseline
python -m training.eval_sense_pad                                    # Pad gold evaluation
```

> **Runtime Note:** Full-desk Asks take **~4–5 minutes** each with Ollama. Use `--mode retrieval` / pad-pool for day-to-day checks and sample Asks for `--mode full`. Leave-one-out switches for whole Similar stages (`A3`–`A6`) are documented but not yet wired—only the Contrary nested gates and baselines above are runnable today.

---

#### Active Ablation & Feature Switches

All switches default to production behavior and are never set automatically by the UI. Combine multiple `SCRIBLER_CONTRARY_ABLATION` IDs with commas (`weak_anti,foreign_axis`); see `CONTRARY_GATE_ABLATIONS` in `training/sense_ablation_markers.py`.

| Switch | Effect | Compare Against |
| :--- | :--- | :--- |
| `SCRIBLER_CONTRARY_ABLATION=weak_anti` | Skip the weak anti-paraphrase gate | Full desk |
| `SCRIBLER_CONTRARY_ABLATION=foreign_axis` | Skip the foreign antonym-axis gate | Full desk |
| `SCRIBLER_CONTRARY_ABLATION=ask_surface` | Skip the Ask-surface contrast lane | Full desk |
| `SCRIBLER_CONTRARY_ABLATION=user_kept_trust` | Re-vet Kept foils like any unvetted invent | Full desk with the same Keeps |
| `CONTRARY_FOREIGN_AXIS_HARD=1` | **Restore** hard drops for the foreign-antonym-axis gate | Default (soft flag only) |
| `SCRIBLER_CONTRARY_ABLATION=ask_ce_rank` | Disable Ask-conditioned cross-encoder line ordering | `Precision@k` of top lines against line labels (held counts unchanged) |
| `SCRIBLER_CONTRARY_ABLATION=verify_echo_retry` | Batch verification only (disable one-at-a-time re-asks on template echoes) | Foil precision; Ollama seconds per Ask |
| `CONTRARY_CE_REPAIR=0` | Disable memory-copy repair for the output cross-encoder | Default repaired CE (use `0` only to reproduce known `NaN` behavior) |
| `SCRIBLER_CONTRARY_ABLATION=multiword_hyphen_check` | Disable hyphen/space down-checks for multiword foils (`down to earth` ↔ `down-to-earth`) | Foils lost as one-token weak anti-paraphrase; archive-absent share |
| `SCRIBLER_CONTRARY_ABLATION=period_child_closer_to_foil` | Require WordNet evidence only for period children (skip nearer-the-foil-than-Ask check) | Period parallels seated per archive-absent foil |
| `SCRIBLER_CONTRARY_ABLATION=period_foil_ask_blind` | Period-translate archive-absent foils using the legacy Ask-aware prompt | Period parallels seated per archive-absent foil; share surviving Motif-end gate |
| `CONTRARY_MOTIF_LEX_ASK_MAX=0.08` | **Restore** the legacy Ask-cosine ceiling band | Default (no band) |
| `CONTRARY_MOTIF_ASK_STAGE_STRICT=1` | **Walk-back:** require Ask-end staging even for verified Motif reverses | Default (Motif-naming a verified foil suffices; logs `@@C7 MOTIF-NAME-ONLY WATCH` if dominant) |
| `SCRIBLER_HITL_REPLAY=1` | Seed each Ask with its past agreed Keeps/Drops (**oracle ceiling**) | Default (non-held-out Asks only) |

---

#### Design Rationale & Mechanics

##### Why Contrary Has No Ask-Cosine Cutoff
While cosine similarity works well for **Similar**, it fails on **Contrary** because words on the same topic embed close together whether they agree or oppose—meaning a true foil often sits mid-to-high in embedding space, and a cosine cap rejects the very lines that name it. Consequently, the Contrary tune-popout floor and the legacy `0.08` Ask-cosine ceiling band are disabled.

Cosine still participates in three specific ways:
* **Far-pole acceptance:** Lines very far from the Ask (`Ask cosine <= -0.14`) with no Motif evidence can still claim as embedding-only holds.
* **Noise floor:** `NEIGHBOR_PROBE_MIN` (`0.12`) filters pure noise out of the initial candidate pool.
* **Multi-hop reject:** Distant multi-hop lines (reached via a third bridge word) still require cross-encoder validation or an archive surface to avoid rejection *(treat this rule as its own ablation row before modifying it)*.

##### The Verification Sentence & Echo Mitigation
During verification, `qwen2.5:3b` generates a `contrast_sentence` for each candidate, feeding the explain gate (`_contrary_contrast_explain_ok`), the sift cross-encoder query (`_contrary_ce_pair_query`), and the `rationale` field in training exports. In batched calls, the small model occasionally emits identical template sentences with only the final word swapped and contradictory flags (surfaced on the desk as *"the verifier wrote the same sentence for every candidate"*).

Four design variants address this (evaluate against foil precision on Keep/Drop labels, lines held per kept foil, and Ollama seconds per Ask):
1. **Batch free sentence:** Legacy behavior (restored via `verify_echo_retry`).
2. **Targeted single-candidate retry *(built)*:** When a batch echoes a template across three or more candidates (`_template_echo_names`), only those candidates are re-queried individually and their verdicts replaced—incurring zero extra calls when batches are clean.
3. **Structured composition:** Composing `axis`, `target_end`, and `concept_end` fields into a sentence in code.
4. **Sentence-free ranking query *(built for ranking)*:** `_contrary_ask_ce_query` formats `{foil}: opposite of {ask}`, preventing echoed verifier sentences from corrupting final line order (while the sift query still prefers the verifier sentence).

##### Shadow Cross-Encoder (`CONTRARY_CE_SHADOW=1`)
Scores each Contrary sift candidate with the repaired Ask-rank MiniLM (`{foil}: opposite of {ask}`) and attaches `ce_shadow_score` and `ce_shadow_would_drop` (`True` when `score < CONTRARY_CE_SHADOW_FLOOR`, defaulting to **`-8.8`** from the Phase-2 held-vs-aside proxy) without affecting claims, filters, or ranking.
* **Usage:** Use shadow logs for offline ablation evals and fine-tuning features; enable the live gate only after recalibrating `CONTRARY_CE_MIN`.
* **Labeling Motif-surface polysemy:** Shadow rows are the right place to hand-tag `sense=on|off` when an unranked aside names a foil in the wrong sense (e.g., *"excite attention"* under `sedate` → `excited`), since the Sense pad never sees unranked lines.

##### Output Ranking & Cross-Encoder Repair
* **Output ranking:** After final Contrary capping and fair-strata selection, `_rerank_contrary_output()` optionally reorders the returned list using the fine-tuned bi-encoder and the `{foil}: opposite of {ask}` cross-encoder query without thresholding, dropping, or revising graph admission. (Legacy Ask-CE helper fields remain in the codebase but are excluded from post-graph ablation trajectories.)
* **Cross-encoder repair:** On affected Torch/Transformers CPU stacks, memory-mapped MiniLM weights can return `NaN` for every pair. Live search defaults to `_contrary_ce_probe_and_repair()` (`CONTRARY_CE_REPAIR=1`), verifying finite probe scores and falling back without reranking if inference still fails (`CONTRARY_CE_REPAIR=0` restores the diagnostic no-repair path). Because output CE scores no longer gate or drop candidates, low logits affect rank order only.
* **Terminology (`Neighbor`):** Replaces the earlier term *"cousin"* for words near the Ask in embedding space or WordNet (synonym, parent, child, or sibling). Identifiers reflect this (`wn_taxonomic_relative`, `neighbors_only`, `contrary_ask_neighbor_stems`), while legacy `OLLAMA_COUSIN_VERIFY_*` and `SCRIBLER_COUSIN_OLLAMA` environment variables remain supported.
* **Regression check:** Re-run `python -m pytest training/ -q` after pipeline changes (Contrary invent/verify contracts and Similar unsupported-bar tests are aligned to the `0.40` consideration / `0.55` Motif-less Matches gates), and log any new failures alongside the ablation switch that produced them.

---

## Ollama (Research Sidecar)

Matches always come from **PostgreSQL + `thenlper/gte-small` (Sense SLM)**. Ollama never writes gold or invents Matches—it acts strictly as a **narrow probe inventor** when deterministic lookup paths fall short:

| Role | Small / Deterministic Path | Ollama Fallback (Last Resort) |
| :--- | :--- | :--- |
| **Contrary poles** | Curated `_MOTIF_ANTONYMS` when mapped | Invent antitheses (`−` Sense SLM neighbors) |
| **Sterile Similar** | `curated` → **`dnb_alias`** → `period_vocab` → `neighbors` | Period forks last |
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

| Runner | Scope | Output |
| :--- | :--- | :--- |
| `python -m training.eval_pipeline --mode retrieval\|full` | Corpus / Research vs. pad gold | `training/out/pipeline_eval/<run>/` + **`training/out/sense_ir/<run>/figures.html`** |
| `python -m training.eval_sense_pad` | Hermetic pad-pool Sense SLM cliff | **`training/out/sense_ir/hermetic_sense_pad/figures.html`** |

* **Metrics & reporting:** Tracks `Hit@5`/`@10`, `Recall@k`, `Precision@k` (floor), `MRR`, and `MAP` (`nDCG@5`/`@10` activates once Motif-fit ranks `1 = best` are present on the pad). Report **Similar** and **Contrary** separately, breaking out Match kind and Satiric tags when available. Sound IR (`training/eval_sound.py`) is a separate instrument—never overwrite its metrics or figures.
* **Ablation roadmap:** Standard leave-one-out ablations are planned across the Research RAG pipeline (*synonym invent → period pull [ECCO/DNB] → conceptual poles → window generation [sentence · verse unit] → claim*; see [`SENSE_IR_ABLATIONS.md`](SENSE_IR_ABLATIONS.md)). Currently, only the nested **Contrary** gate switches (`training/sense_ablation_markers.py`) and baselines are wired—do not wire Similar leave-one-outs until Contrary gold freezes. Day-to-day Similar checks use `--mode retrieval`. Contrary Motif gold needs `--mode full --relations opposite`.

#### Ablation Roadmap & Rules

Standard IR terminology uses **ablation** (avoid informal *"peel"*). Primary metrics measure **leave-one-out** impact of each stage against the full desk across the Research RAG pipeline (*synonym invent → period pull [ECCO/DNB] → conceptual poles → window generation [sentence · verse unit] → claim*; narrative order follows the pipeline, though cut order does not affect leave-one-out numbers).

* **Current wiring:** Only nested **Contrary** gate switches (`CONTRARY_GATE_ABLATIONS` + `SCRIBLER_CONTRARY_ABLATION` in `training/sense_ablation_markers.py`) and baselines are runnable today (see *Contrary Ablation Evaluation Notes → How to Run Locally*). Do **not** wire Similar leave-one-outs until Contrary gold freezes.
* **Runtime & honesty (`A1`):** Full-desk runs take `~4–5 min/Ask`—prefer `retrieval` / pad-pool day-to-day and sample for `full`. Note that `--mode retrieval` defaults to Similar; `retrieval` + `opposite` is **not** equivalent to live Motif-only Contrary (always use `--mode full --relations opposite`).
* **Similar thresholds & widen stops:** Similar uses `0.40` for consideration vs. `0.55` for Motif-less Matches (see *Similar Claim Bars*). Motif-held desks still check ECCO `period_spelling` and then **stop** before running slow `period_fork` generation.

---

### Fine-Tuning Roadmap (Distinguishing the Two Paths)

Contrary already uses a live fine-tuned post-graph bi-encoder plus cross-encoder (**Row 3**). By contrast, the base `thenlper/gte-small` model used for Sense retrieval and PostgreSQL vectors remains stock (with score-level calibration)—Sense-pad rows do not fine-tune it today.

If a future base Sense-encoder fine-tune is approved after labels, freeze, baselines, and ablations (see [`SENSE_IR_TODO.md`](SENSE_IR_TODO.md) and [`SENSE_IR_ABLATIONS.md`](SENSE_IR_ABLATIONS.md) §7):

| Step | Plan |
| :--- | :--- |
| **Order** | Mark → freeze pad → baselines → wire ablations → **then** fine-tune → re-eval held-out Asks |
| **Primary target** | Contrastive **`gte-small`** (Sentence Transformers / PyTorch): Similar `(Ask, passage)` positives, Contrary as hard negatives, corpus neighbors as easy negatives |
| **Splits** | `train` / `val` / `test` **by Ask** (no Ask leakage across splits) |
| **Export** | Preserve strata in pair dumps (`match_kind`, Satiric, ranks, Motif-rich vs. sterile) |
| **Done criteria** | Held-out Ask `MRR` / `MAP` / `nDCG` (when ranks exist) improve over stock under identical retrieval settings (train-Ask gains alone do not count) |
| **Optional next** | Small cross-encoder reranker if embedding fine-tuning plateaus |
| **Defer** | Qwen / Ollama invent fine-tuning until ablations prove invent quality is the bottleneck |
| **Out of scope** | Sound / prosody; desk routing rules such as *"pole repeats Ask"* cue searches (RAG policy, not an embedding target) |

> **Checkpoint Rule:** Save fine-tuned weights alongside stock checkpoints—never overwrite the live default until held-out evaluation approves the swap.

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

* **[`TOOL_METHODS.md`](TOOL_METHODS.md)** — Running methods (hops, Sound tape, Sense ranking proposals, quality gates)
* **[`SENSE_IR_TODO.md`](SENSE_IR_TODO.md)** — Sense IR labeling, baselines, ablations, and fine-tuning checklist
* **[`SENSE_IR_ABLATIONS.md`](SENSE_IR_ABLATIONS.md)** — Leave-one-out ablation design and pipeline vs. fine-tuning boundaries
* **[`SENSE_IR_CHALLENGES.md`](SENSE_IR_CHALLENGES.md)** — Evaluation challenges (graded relevance, polysemy, period motifs, satire axis)
* **[`PRODUCT_PLAN_SENSE_SOUND.md`](PRODUCT_PLAN_SENSE_SOUND.md)** — Remaining Sound/Sense product requirements, form diagnostics, and isolation boundaries
* **[`SANITY_LEGITIMACY_TODOS.md`](SANITY_LEGITIMACY_TODOS.md)** — External baselines, annotator agreement, fusion foils, and glossary `query != Ask`
* **[`SOUND_TODO.md`](SOUND_TODO.md)** — Sound roadmap and `Sound@k` metrics

---

## Copyright, Academic Use & Intellectual Property Notice

**Copyright:** © 2026 Matthew Reilly. All Rights Reserved.

* **Permitted Non-Commercial & Review Use:** Individual literary scholars, researchers, reviewers, and prospective employers are expressly permitted to clone, inspect, and execute this software locally on their own machines for non-commercial humanities research, scholarly citation, and technical evaluation.
* **Reserved Commercial & Derivative Rights:** No license is granted to redistribute, sublicense, host as a service, fork into commercial or derivative software products, extract proprietary annotation schemas/rubrics, or use any code, weights, datasets, or written materials in this repository for training, fine-tuning, or evaluating third-party machine learning models without explicit prior written permission from the author.
