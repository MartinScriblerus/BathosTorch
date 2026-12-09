# ScriblerBot

Sound and sense search over a Scriblerus Club corpus.

## Repo layout

- `backend/` — FastAPI server (`main.py`), LangGraph research pipeline (`research_graph.py`), Sense/Sound retrieval (`scriblerus_search.py`, `scriblerus_sound.py`), Sense SLM embedder (`ml.py`), prosody analyzer, DB models, and scrapers.
- `training/` — Evaluation harnesses, Sense/Sound IR metrics, ablation markers, and unit tests (`pyproject.toml` puts `backend/` on `pythonpath`).
- `scribler-bot/` — Next.js UI (proxies `/api-backend` → `http://127.0.0.1:8000`).
- `data/` — Shipped offline widen caches (DNB aliases, ECCO period vocab).

## Scrape & Run

 The API talks to Postgres on `localhost:5432`. Credentials in `.env` / `backend/database.py` (`postgres:postgres`) match Docker’s default image, so if you previously ran Postgres in Docker, that corpus lives in a Docker volume and disappears from `localhost:5432` whenever Docker Desktop is stopped. Homebrew `postgresql@15` is a different cluster (same port when Docker is off). This project’s path is local Postgres.

```bash
# 1. Postgres (Homebrew)
brew services start postgresql@15
pg_isready -h localhost -p 5432

# 2. Python env (from repo root)
source venv/bin/activate
# first time only:
#   python -m venv venv && source venv/bin/activate
#   pip install -r requirements.txt   # includes langgraph; or the packages already in venv
#   playwright install chromium
#   nltk downloads happen automatically in backend/run_scrapers.py
# Cursor / Pylance: interpreter is venv/bin/python (see .vscode/settings.json).
# Do not use the leftover .venv — that is why "Import langgraph.graph could not be resolved".

# 3. Create typed tables (needed once; restore also creates them)
python backend/db.py

# 4. Preferred: restore the canonical snapshot instead of re-scraping
pg_restore --clean --if-exists -h localhost -U postgres -d postgres \
  backups/scriblerus-20260822.dump

# 4b. Or scrape (fetches/caches HTML, parses, inserts + prosody + Sense SLM (gte-small))
python backend/run_scrapers.py
# subset: python backend/run_scrapers.py memoirs_scriblerus gulliver
# one source failing does not abort the rest; bad output is not written

# 5. Optional: re-embed only (safe; skips rows that already have a vector)
python backend/backfill_embeddings.py

# 6. Day-to-day: one command (Ollama + API). Widen caches ship in git.
./run_api.sh
# quieter on an 8GB Mac: ./run_api.sh --no-reload

# 7. Frontend (proxies /api-backend → http://127.0.0.1:8000)
cd scribler-bot && npm install && npm run dev
```

The public application repository does not ship private hand-labeled Sense /
Sound pads. For a full local Create Data workspace, authorized contributors
restore the ignored files from the private
[`MartinScriblerus/ScriblerBot-data`](https://github.com/MartinScriblerus/ScriblerBot-data)
repository into the repo root and `scribler-bot/public/`. Without those files,
Research still builds and runs, while SensePad hydrates an empty local overlay
and the Sound desk falls back to the file picker.

**After the first restore:** `git pull` then `./run_api.sh` is enough for Ask. DNB aliases and ECCO period-vocab JSON are committed so non-techies never crawl Wikisource or fetch HF by hand. (UI is still `npm run dev` in `scribler-bot/` until a Docker one-shot wraps both.)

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
backfill_embeddings.py   thenlper/gte-small (Sense SLM) into embedding FLOAT[]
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

**Whose text.** Searchable rows are Pope, the Scriblerus Club, and notes he printed in the work (Dunciad footnotes, the Fermor preface). Later editors (Elwin, Buckley) are not stored as final text — including Volume One Gutenberg “intro” buckets that mixed Johnson/Elwin life-notes under poem labels (removed from Postgres; scraper no longer writes them). Printed line numbers, blank rows, and `{`/`}` crumbs are dropped at insert. Lexical exact-token Matches (e.g. the word *admiration* in Gulliver) remain intentional.

### Search columns

- **Sound** uses `prosody_vector` / live phonetic scoring (`prosody_analyzer.py`), written during `push_scraper_output`. Explore-from-a-line also uses a **Sound tape** (shared variation, demotions, contour, joins, in-line chime) — see `TOOL_METHODS.md`.
- **Sense** uses `embedding` from **`thenlper/gte-small` (Sense SLM)**. Legacy rollback: `all-MiniLM-L6-v2` via `reembed.py rollback`. Do not confuse with **MLMs** (MacBERTh &c. — masked LMs, not sentence retrievers). `run_scrapers.py` fills missing vectors at the end; `backfill_embeddings.py` does the same if you run it alone.

**Methods log.** `TOOL_METHODS.md` is the running capture (Greimas Ask, desk gold, quizzes, tape). It includes **Putting this build on the site**: restart API + Next, Try quiz, Save mix if you want the new prior live, then Ask / Explore sound. Do not re-embed Sense SLM (gte-small) for this pass.

---

## After a scrape

Restart the API so it sees new rows. If Sense still looks stale, `POST /scriblerus/clear-cache` (or restart) after embeddings finish.

---

## Ask / LangGraph

Live Ask is `POST /scriblerus/ask` → `research_graph.step_research()` → `_run_until_wait()` → `build_langgraph().invoke(...)`. There is no second hand-rolled loop. `langgraph` is pinned in `requirements.txt`. Threads live in `_threads` (in-memory); `new_state()` builds the first `ResearchState`.

The product is **line cards**, not a topical essay. Specialists `_note` internally. The reader sees **Provide context** and **Explore sound** on a card. Distinctive Sense hits (`role: echo`) get a stronger Sound control.

There is **no topic table**. The next Sense query is a **typed widen fan-out**: curated motif synonyms → **`dnb_alias`** (19c DNB entity / periodical bridges) → `period_vocab` (Sense SLM (gte-small) neighbors ∩ ECCO attestation from `croqaz/vintage-words`) → semantic Sense SLM (gte-small) neighbors → aside-mined short motifs → Ollama period forks. Club Matches still come from **one** Postgres gte-small (Sense SLM) retrieve; vintage-words and DNB never become a second corpus index. The user’s Ask is the first query, unchanged. Do not map “dystopia” → Dunciad or pin sources on narrow.

### DNB aliases (entity / periodical bridges)

**Problem.** Club lines often name the *other* label (“Quakers”, “Addison”) while a modern Ask uses the institutional or periodical name (“Society of Friends”, “Spectator”). Motif synonym lists and ECCO word freqs do not bridge those.

**What it is.** An offline, general alias map built from the public-domain *Dictionary of National Biography* (1885–1900) on Wikisource — not a hand list of eval Asks, and not ODNB. `training/dnb_aliases.py` crawls DNB Page: leads once, extracts sparse edges (founder / “also known as” / Society↔Quakers co-occurrence / repeated quoted work titles), and writes a compact inverted map at `data/dnb_aliases/aliases.json` (**committed** — tens of KB to a few MB, not the full DNB text).

**Users / Docker:** do nothing. Clone includes the map; `./run_api.sh` checks it is present. Ask-time never downloads.

```bash
# Maintainers only — refresh the shipped map (slow; Wikisource rate limits)
python -m training.dnb_aliases                 # volumes 1–63
python -m training.dnb_aliases --volumes 1,20 --merge
```

**Where it sits in the RAG flow (early enough to help):**

1. **Pass 0 search** — after the Ask retrieve (and Motif synonym probes), up to **two** `dnb_alias` probes are retrieved against Club Sense immediately (`DNB alias · probing …`). Example: Ask “Society of Friends” → probe “Quakers” / “George Fox” in the same loop, before reassess / widen.
2. **Widen** — `_next_sense_query` order is `curated_motif` → **`dnb_alias`** → `period_spelling` → `period_fork` → `period_vocab` → neighbors. Trail stamp: `relation: dnb_alias`.
3. **Not** a DNB passage index, Wikidata live call, or Club re-embed.

**Cost / noise guards:**

| Guard | Effect |
|---|---|
| Offline cache only | Ask-time = dict lookup; empty cache → no-op |
| ≤2 pass-0 probes; ≤3 widen candidates | Bounds extra Postgres retrieves |
| No member-name flood | Institutions do not map to every Quaker biography |
| Work titles need repetition | One random “Spectator” citation ≠ authorship |
| Same Club retrieve | No second embedding space; no DNB text in Matches |

**Not hardcoding.** Edges come from DNB lead extraction for any headword/institution/title the crawl sees — including Asks beyond the Quaker / Spectator examples. Rebuild the cache to widen coverage; do not add Ask→probe rows by hand for evals.

Sound scoring is **CMUdict** (`pronouncing` in `prosody_analyzer.py`). We are not using RiTa.js -- it wraps the same dictionary and does not improve corpus ranking. Provide context also does **not** use NLTK POS. Sense stays **thenlper/gte-small (Sense SLM)** in Postgres. Finally, we do not re-embed on MacBERTh / historical BERT (those are MLMs, not sentence retrievers; the Ask is modern English against Augustan lines).

### Topology

```
POST /scriblerus/ask
        │
        ▼
dispatch          Resume by phase (intent on a new thread; followup after guide / need_focus).
        │
        ▼
intent            Greeting / how-to → reply, END. Else research; sense_query = the motif.
        │
        ▼
search            Postgres gte-small (Sense SLM) cosine (poem / play / short prose / chapter).
                  Floor = _sense_floor (eases on later widen loops).
                  Caches unused neighbor queries from hit texts (_nearby_queries).
        │
        ▼
language → topic → echo     Heuristic legibility / validity; tag unique-high as echo.
        │                   No Sound scan here.
        ▼
reassess          Approve this pass into approved_hits. Then, in order:
                    thin + unused next query + loops < MAX_LOOPS → widen
                    unused good hit line and not yet _bore_down → bear_down
                    this pass scattershot (many hits, low mean) → need_focus (WAIT)
                    else → brief / guide (WAIT)
        │
        ├── widen     clear source/work filters; sense_query = unused neighbor; → search
        ├── bear_down sense_query = unused approved line (echo / highest cosine first); → search
        ├── need_focus WAIT. Reply with a line, speaker, or tighter motif.
        ▼
brief / guide     Citations are the product. WAIT.
        │
        ▼
followup          After guide: new motif, reset approved. After need_focus: keep cards, Sense the focus.
```

LangGraph’s dict schema drops a node that returns `None` or the same object. Every node is `_lg_node`-wrapped and must return a **new** dict. `_lg_node` stamps `state["preview"]` from `_PREVIEW`: one short label per graph node (search is `Sense retrieve` / `Sense, wider` / `Sense a hit` depending on how that node was entered). `POST /scriblerus/ask` with `Accept: text/event-stream` streams those labels (`type=preview`) then a `type=done` snapshot; the UI reads that stream through `/api/scriblerus/ask` so the spinner tracks the live pass. Curl without the Accept header still gets one JSON body from `step_research()`.

**Wait** (`awaiting_user`) is at `intent` (chat), `guide` (round done), or `need_focus` (scatter). Widen / Bear down never wait — they loop on rules. The UI does not ask “reply yes to retrieve.”
Draw it:

```bash
python3 -c "from research_graph import build_langgraph; print(build_langgraph().get_graph().draw_mermaid())"
```

### Conditional edges

| From | Router | Destinations |
|---|---|---|
| `dispatch` | `state["phase"]` | live node, or `followup` if paused at guide / need_focus |
| `intent` | research vs chat | `search`, `brief`, or `END` |
| `reassess` | `_reassess` verdict | `widen`, `bear_down`, `END` (need_focus), or `brief` |
| `widen` / `bear_down` | always | `search` |
| `brief` | always | `END` |
| `followup` | next motif vs chat | `search` or `intent` |

### What the reader sees

JSON still has `channel`, `role`, `approved` for the pipeline. The UI does not show those labels. `citations` are approved lines. `echo` = stands apart (good Sound seed). `answer` is empty when there are lines; on `need_focus` it asks for a tighter motif and the cards stay.

**Provide context** (`POST /scriblerus/context`): language reader signs each line; Agent 4 adds **couplet pairs** (two lines before and two after per span) while mean Sense SLM (gte-small) relevance to the seed (and a little to the Ask) does not fall. The first signed couplet-pair is the baseline. A **drop** in that span score cuts the window — the dropped pair is not kept. Then the note is composed and **both** must sign it (language: window lines still signed; validator: note cosine to the cut window ≥ 0.18). Scene hint is stripped if validator refuses. No Ollama. No NLTK POS. Card verse display (`expand_verse_rhyme_unit`) stops on a closed rhyme cell ending in `.!?…` **or** `;:` — it only grows toward a fuller sentence when the cell has no stop (so `gore;` / `shore;` stays a couplet, not a stolen third line).

**Explore sound** (`POST /scriblerus/search-by-sound`, `from_line=true`): CMU rhyme / stress / onsets / phone shape (`poetic=True`). That score is **not** Sense SLM (gte-small) cosine — Augustan lines share meter and rhyme, so raw Sound % looks inflated next to Sense. The UI does not print a Sound percentage. Seed line excluded. No global Sound-edge dropdown.

### How to refine

All knobs and nodes are in `research_graph.py` unless noted. Restart the API after Python edits (`_COMPILED_GRAPH` is cached).

**Tune the cycle (no new models):**

| Knob | Default | Effect |
|---|---|---|
| `TARGET_HITS` | 12 | “enough” is `min(target, 8)` approved lines |
| `MAX_LOOPS` | 3 | extra **widen** passes only (bear_down is separate, once) |
| `RESEARCH_RANGE_MIN` | 0.35 | first Sense floor |
| `_sense_floor` | −0.03 per widen loop, min 0.22 | later pebbles can still surface |
| `claim_sim()` / `RESEARCH_MIN_SIM` | **0.40** (tune popout can raise it) | Similar **consideration** floor — score, Not Followed, sentence boost |
| `UNSUPPORTED_APPROVE_SIM` | **0.55** | Similar **Matches** seat for Motif-less bare Ask-cosine (`unsupported_approve_sim()` = `max(claim_sim(), 0.55)`) |
| `RESEARCH_ON_TARGET_MEAN` | 0.60 | below this, a fat pass is “scatter” → `need_focus` |
| `_reassess` order | thin→widen, then multi-path bear_down on peer tops, then scatter wait | peer band `BEAR_DOWN_PEER_BAND` (0.05); elite merge `MERGE_SCORE_BAND` |
| Exact lexical hits | always held | if they exceed `target_n` / limit, `target_n` expands to fit them |
| `_PREVIEW` | one label per node | spinner copy; `_preview_for` picks search vs search_wide vs search_hit |
| `_next_sense_query` | curated_motif → **dnb_alias** → period_spelling → period_fork → period_vocab → neighbors | next widen pebble; trail stamps `relation` / `ecco_n` |
| `_bear_down_seed` | unused approved line, echo then cosine | the “test what we have” query |
| `_circle_out` | couplet=2, max_each=8 | language signs lines; Agent 4 cuts on the first span-score drop |

**Add a node:** write a function that takes/returns `ResearchState`, wrap with `_lg_node`, `g.add_node(...)`, wire edges in `build_langgraph()`. Internal log = `_note`; user-facing = `_append`. Do not wait except at `_guide` / `_narrow`/`need_focus`. Always `return dict(...)` (or a new dict from `_lg_node`).

**Improve retrieve without swapping Sense SLM (gte-small):** mine better next queries from hit lines (`_queries_from_vector_hits`), ease `_sense_floor`, or raise the echo gap in `_unique_high_matches`. The base gte-small Sense encoder and stored archive vectors remain stock/calibrated today; this does **not** mean Contrary is untuned. Row 3 uses a separately fine-tuned `training/out/contrary_embedder` plus the repaired Contrary cross-encoder on the final post-graph list, as described below. An optional future Sense-encoder fine-tune would remain a separate experiment — do not re-embed on a historical MLM.

**Improve Sound:** `prosody_analyzer.phonetic_similarity(..., poetic=True)` and the `from_line` floor in `scriblerus_sound.py`. Keep CMU. Do not add RiTa for ranking. Sound hygiene and verse↔prose experiments: **`SOUND_TODO.md`**. Prosody regression boundaries: **`Safe_SoundSense_Harness.md`**. Remaining product needs and explicit prohibitions: **`PRODUCT_PLAN_SENSE_SOUND.md`**.

**Do not:** regex → Club-work tables, out-of-corpus phrase lists, wiki surveys, NLTK POS on context, pinning `sources` in `_narrow`.

### Test

```bash
python3 -m py_compile backend/research_graph.py
PYTHONPATH=backend:. python3 -c "from research_graph import status, new_state; print(status()['pipeline']); print(new_state({'question':'fairyland'})['phase'])"

PYTHONPATH=backend:. python3 - << 'PY'
from research_graph import step_research, _threads
_threads.clear()
d = step_research(None, {"question": "fairyland", "limit": 8})
print(d["phase"], d["awaiting_user"], d["verdict"], d["stats"])
print("cites", len(d.get("citations") or []), "preview", d.get("preview"))
PY

curl -s http://127.0.0.1:8000/scriblerus/ask/status | python3 -m json.tool
curl -s -X POST http://127.0.0.1:8000/scriblerus/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"fairyland"}' | python3 -m json.tool
```

A healthy research Ask returns `phase: guide` or `need_focus`, `awaiting_user: true`, and **citations**. `stats.loop` counts widen passes only.

### Similar claim bars (0.40 vs 0.55)

These are **two different bars**. Do not conflate them when reading tests or ablations.

| Bar | Constant | Role |
| --- | --- | --- |
| **Consideration (~0.40)** | `claim_sim()` / tune-popout Similar floor | A line may be scored, sit in Not Followed, get a sentence boost, or carry `concept_similarity`. Raising the popout raises this floor. |
| **Unsupported Matches (0.55)** | `UNSUPPORTED_APPROVE_SIM` | Motif-less bare Ask-cosine may enter **Matches** only at/above this. Motif exact / period exact / DNB / held `concept_hold` seats bypass it. |

`unsupported_approve_sim()` is `max(claim_sim(), 0.55)`, so a popout floor above 0.55 becomes the Matches bar too. Sentence check can stamp scores below 0.55; promotion onto Matches still goes through `_similar_pass_for_matches` / `_hit_hold_worthy`. Soft `_approve_hits` may stamp dual-signed lines for ranking, but desk hold / reassess / probe-prepare use the unsupported credential for Motif-less rows.

### Contrary search pipeline (current approach)

Contrary retrieval lives strictly in its own branch of `backend/research_graph.py` (never alters the Similar path):

1. **Invent & vet (Questions & Angles):** Curated `_MOTIF_ANTONYMS` first; otherwise local `qwen2.5:3b` invents opposing concepts (`invent/generic`, optional cached-anchor `invent/retry`, and `invent/period` only when the Motif floor of 3 poles is not yet met).
2. **Filter & archive gate:** Ask-morphology invent junk is dropped before verify — `mis-/dis-` + Ask Motif (`misattributing` for attribution) and modern invent gerunds (`discrediting`, `equivocating`). Archive-absent poles are hard-dropped; attested Motif nouns stay on the desk (shorter surfaces like `passive` for `passivity` attach as retrieve cues only). Empty Contrary copy only says “measured / Tried” for Motif-probed concepts — filter rejects read as rejected invent, not searched foils.
3. **Structured verify (`_verify_contrary_concepts`):** Requires Mohammad/Cruse contrast (`binary_incompatible` or `salient_dimension`) and enforces `opposite_of` as a required JSON schema field so `qwen2.5:3b` cannot omit it and trip `opposite_not_ask`. Verify timeouts fail closed without blacklisting poles as same-kind neighbors.
4. **Bounded Ollama budget:** At most `_CONTRARY_REINVENT_MAX = 3` reinvents and `_CONTRARY_BARREN_MAX = 1` barren retry round; `period refill` skips after a timeout or 0-pole pass; retry rounds retain rejected-neighbor history instead of looping blind.
5. **Motif-only probing & fair desk sift:** Contrary probes run with `motif_only=True` (no 80s full-corpus fallback scans). Early approval in `_search` and final sifting in `_reassess` both enforce `_CONTRARY_CONCEPT_DESK_CAP = 3` per pole so a single Motif cannot flood Matches. Cached polysemy checks (`_soft_contrary_motif_sense_ok`) drop false-friend senses (e.g. remainder `rest`, adverb `still`, geographic `level`). Bare embedding-only (`dense`, Ask cosine ≤ −0.14) lines only serve as fallback when no concept-validated Contrary poles landed.
6. **Memory & streaming hygiene:** Each fresh Ask clears per-process search memos (`reset_search_caches()`); transient probe caches are dropped after search/turn; `_threads` is a bounded LRU (`_MAX_THREADS = 16`). The live post-graph Contrary bi-encoder and repaired cross-encoder default on (`SCRIBLER_CONTRARY_RERANK=1`, `CONTRARY_OUTPUT_CE=1`, `CONTRARY_CE_REPAIR=1`). Early CE sift/gating defaults off (`CONTRARY_CE=0`) to preserve candidate generation. Both neural models score the bounded final citation list; explicit reranker `=0` values preserve unreranked ablation behavior. SSE emits JSON-safe payloads (`_json_safe`) with 5s proxy heartbeats and 8s Ollama wait pulses.

### Contrary post-graph neural reranking

The live Contrary graph still performs candidate discovery, admission, retries, and Ollama foil generation before either neural reranker runs. `backend/research_graph.py:_snapshot()` caps the completed Contrary list (7 candidates by default) and then calls `_rerank_contrary_output()`. The rerankers reorder that bounded list only; they do not add, drop, threshold-filter, or otherwise feed candidates back into graph traversal.

1. **Fine-tuned bi-encoder.** With `SCRIBLER_CONTRARY_RERANK=1`, the lazy singleton at `training/out/contrary_embedder` encodes the Ask and saved final passages in one batched `SentenceTransformer.encode(...)` call. It records cosine order in `contrary_embed_score`.
2. **Cross-encoder.** With `CONTRARY_OUTPUT_CE=1` (the default), the lazy `cross-encoder/ms-marco-MiniLM-L-6-v2` singleton jointly scores each final `(Ask-conditioned contrast query, passage)` pair in one batched `CrossEncoder.predict(...)` call. `CONTRARY_CE_REPAIR=1` is the live default so memory-mapped CPU weights are copied before scoring on the affected Torch/Transformers stack. Early `CONTRARY_CE` sift defaults off; setting `CONTRARY_CE=1` opts back into the pre-cap CE path.

Both models are CPU-only and load once per process. The installed `CrossEncoder.predict()` uses `.eval()` and `torch.inference_mode()` and defaults to batch size 32. A warm 7-pair CE prediction measured approximately **28 ms** on this machine; graph retrieval and Ollama remain the dominant runtime costs.

**Flags and ablation isolation.** `run_api.sh` exports the reranker defaults with `${FLAG:-1}`, so `SCRIBLER_CONTRARY_RERANK=0`, `CONTRARY_CE=0`, and/or `CONTRARY_CE_REPAIR=0` remain explicit opt-outs. `training/eval_pipeline.py` does not override these values. For a frozen candidate-only replay, `contrary_ablation_r3_ce_offline` reads all final passages from `contrary_ablation_r2_fullpool/per_query.jsonl` and never enters `step_research()` or calls Ollama.

**Deterministic evaluation state.** Full Contrary runs use `SCRIBLER_OLLAMA_CACHE=foil_cache.json` by default in `training/eval_pipeline.py`, with `OLLAMA_SEED=42` and temperature `0` in `_chat()`. The cache keys exact model/messages/options/format requests; cache hits happen before Ollama preflight. This removes repeated Ollama calls only for exact prompt replays. An offline post-graph CE evaluation avoids that dependency entirely by using the saved final candidate pool.

### Reproducing the current live Contrary reranker safely

Treat a live graph run and a frozen post-graph rerank as two separate claims.
Never overwrite an existing `training/out/pipeline_eval/` run directory.

First verify the Contrary contracts:

```bash
PYTHONPATH=backend:. venv/bin/python -m pytest \
  training/test_contrary_concepts.py \
  training/test_hitl_contrary.py \
  training/test_eval_pipeline.py -q
```

Generate a fresh **candidate-generation baseline** with the current live CE
repair settings but without the fine-tuned output bi-encoder:

```bash
PYTHONPATH=backend:. \
SCRIBLER_OLLAMA_CACHE="$PWD/foil_cache.json" OLLAMA_SEED=42 \
SCRIBLER_CONTRARY_RERANK=0 CONTRARY_CE=0 CONTRARY_OUTPUT_CE=1 CONTRARY_CE_REPAIR=1 \
CONTRARY_CE_MIN=-999.0 \
venv/bin/python -m training.eval_pipeline \
  --pad contrary_gold_enriched.jsonl \
  --mode full --relations opposite --split test --limit 100 --seed 42 \
  --run contrary_a2_<YYYYMMDD>
```

Verify live wiring by running the same full pipeline with the output bi-encoder
enabled into a **new** directory:

```bash
PYTHONPATH=backend:. \
SCRIBLER_OLLAMA_CACHE="$PWD/foil_cache.json" OLLAMA_SEED=42 \
SCRIBLER_CONTRARY_RERANK=1 CONTRARY_CE=0 CONTRARY_OUTPUT_CE=1 CONTRARY_CE_REPAIR=1 \
CONTRARY_CE_MIN=-999.0 \
venv/bin/python -m training.eval_pipeline \
  --pad contrary_gold_enriched.jsonl \
  --mode full --relations opposite --split test --limit 100 --seed 42 \
  --run contrary_row3_live_<YYYYMMDD>
```

The two summaries must contain the same 26 test queries. Compare candidate
identity before interpreting MRR. With fresh directories named as above:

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

For the clean post-graph attribution, rerank the saved A2 candidate pool
offline. This does not enter `step_research()` or call Ollama:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
SCRIBLER_CONTRARY_RERANK=1 CONTRARY_CE=0 CONTRARY_OUTPUT_CE=1 CONTRARY_CE_REPAIR=1 \
CONTRARY_CE_MIN=-999.0 \
PYTHONPATH=backend:. \
venv/bin/python -m training.replay_contrary_output \
  training/out/pipeline_eval/contrary_a2_<YYYYMMDD>/per_query.jsonl \
  --gold contrary_gold_enriched.jsonl
```

To prove the historical frozen benchmark instead:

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

The historical replay must report MRR `0.3635`, Hit@1 `0.3077`, and nDCG@10
`0.1421`. The current live baseline should be evaluated independently:
candidate identity and reachability are hard invariants; metric changes must be
reported as a new versioned baseline rather than compared as if its candidate
pool were the historical R2 pool.

### Preliminary Contrary reranking ablation

Saved artifacts:

- Baseline graph: `training/out/pipeline_eval/contrary_ablation_r1_baseline/`
- Post-graph bi-encoder: `training/out/pipeline_eval/contrary_ablation_r2_fullpool/`
- Offline post-graph bi-encoder + repaired CE: `training/out/pipeline_eval/contrary_ablation_r3_ce_offline/`

All three summaries contain 26 `split=test` Contrary queries and 98 returned passages. `mean_returned=3.8`, `queries_returning_nothing=3`, `errors=0`, and `marked_found_anywhere=0.1452` stay fixed across summaries. Row 3 is a strict identity-preserving reorder of every Row 2 candidate. The older Row 1 artifact stores `n_returned` for every query but only the first five texts, so exact Row 1 text identity cannot be reconstructed from that artifact; the candidate-count aggregates are nevertheless identical.

| Configuration | MRR | Hit@1 | MAP | nDCG@5 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Row 1 — baseline graph | 0.2897 | 0.1538 | 0.0764 | 0.1179 | 0.1220 |
| Row 2 — + fine-tuned bi-encoder | 0.3122 | 0.1923 | 0.0801 | 0.1213 | 0.1261 |
| Row 3 — + repaired cross-encoder | **0.3635** | **0.3077** | **0.0908** | **0.1365** | **0.1421** |

| Slice | Row 1 MRR / Hit@1 | Row 2 MRR / Hit@1 | Row 3 MRR / Hit@1 |
| --- | ---: | ---: | ---: |
| satiric (14 queries) | 0.3452 / 0.2143 | 0.3119 / 0.1429 | **0.4190 / 0.3571** |
| monosemous (12) | 0.4028 / 0.2500 | 0.3431 / 0.1667 | **0.4681 / 0.4167** |
| polysemous (10) | 0.2200 / 0.1000 | **0.3500 / 0.3000** | 0.3333 / **0.3000** |
| anachronism (8) | 0.2500 / 0.1250 | 0.2500 / 0.1250 | 0.2292 / 0.1250 |

Row 1 → Row 3 lifts are **+25.5% MRR**, **+100.0% Hit@1**, **+18.8% MAP**, **+15.8% nDCG@5**, and **+16.5% nDCG@10**. The strongest empirical gains are top-rank recovery for satiric and monosemous queries. The bi-encoder contributes the full observed polysemous lift; CE does not further improve that slice. Candidate recall (`marked_found_anywhere=0.1452`) and anachronism MRR remain primary limitations. `mild_orthogonal` has zero test queries, so this artifact does not support a Mild-Orthogonal claim.

### Frontier LLM Pareto comparison

`training/pareto_llm_eval.py` reranks the same saved Row 2 candidate pool without re-entering graph retrieval or invoking Ollama. Before each model prompt, it shuffles the candidate list with `random.Random(42)`; returned indices are repaired to a permutation so reranking cannot drop candidates. LLM telemetry subtracts the 1500 ms pacing delay from reported mean latency to show net inference time.

| Model | Rerank latency, net | Parameters | Queries | MRR | Hit@1 | MAP | nDCG@5 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Row 1 — baseline graph | 0 ms / <1 ms | 33.36M base encoder | 26 | 0.2897 | 0.1538 | 0.0764 | 0.1179 | 0.1220 |
| Row 2 — + bi-encoder | ~12 ms | +33.36M reranker | 26 | 0.3122 | 0.1923 | 0.0801 | 0.1213 | 0.1261 |
| Row 3 — + cross-encoder | ~28 ms | +22.7M CE | 26 | **0.3635** | **0.3077** | 0.0908 | **0.1365** | **0.1421** |
| `openai/gpt-4o` | ~715 ms | provider undisclosed | 23 | 0.2891 | 0.1739 | 0.0657 | 0.1247 | 0.1248 |
| `anthropic/claude-opus-5.5` | ~3582 ms | provider undisclosed | 26 | 0.3397 | 0.2308 | **0.0904** | 0.1346 | 0.1313 |

The GPT-4o artifact has 23 scored queries after three provider errors; its metric denominator is therefore `n=23`, not 26. Its reported `mean_returned=4.0` is the mean for those 23 completed rows. The Claude artifact was routed through the compatible OpenAI-style endpoint but retains the provider model identifier in `pareto_meta.model`.

| Slice | Row 1 MRR / Hit@1 | Row 2 MRR / Hit@1 | Row 3 MRR / Hit@1 | gpt-4o | Claude Opus 5.5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| satiric | 0.3452 / 0.2143 | 0.3119 / 0.1429 | **0.4190 / 0.3571** | 0.2208 / 0.0833 | 0.3214 / 0.1429 |
| monosemous | 0.4028 / 0.2500 | 0.3431 / 0.1667 | **0.4681 / 0.4167** | 0.3288 / 0.1818 | 0.4167 / 0.2500 |
| polysemous | 0.2200 / 0.1000 | **0.3500 / 0.3000** | 0.3333 / **0.3000** | 0.3148 / 0.2222 | 0.2833 / 0.2000 |
| anachronism | 0.2500 / 0.1250 | 0.2500 / 0.1250 | 0.2292 / 0.1250 | 0.2190 / 0.1429 | **0.3125 / 0.2500** |

**Interpretation.** The local Row 3 reranker is the best observed overall MRR/Hit@1 point and is over an order of magnitude faster than either frontier endpoint. Claude Opus 5.5 is the strongest anachronism point in this artifact, while Row 3 has the strongest satiric and monosemous results. No claim is made for public API parameter counts; those footprints are undisclosed.

Figures:

- [Pareto frontier](docs/figures/contrary_pareto_frontier.svg)
- [Diagnostic slice breakdown](docs/figures/contrary_diagnostic_slices.svg)
- [Frozen-pool ablation progression](docs/figures/contrary_ablation_progression.svg)

Reproduce the vector figures without API calls:

```bash
python training/pareto_figures.py
```

Run the search interface locally:

```bash
./run_api.sh --no-reload
cd scribler-bot && npm install && npm run dev
```

Run the frozen-pool LLM harness only when explicitly evaluating a provider:

```bash
python training/pareto_llm_eval.py \
  --provider ollama \
  --model qwen2.5:7b
```

OpenAI and Anthropic runs use `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`; the harness never calls a provider until it is executed and always scores the saved 98-passage pool.

### Setup & Local Artifact Note

A fresh clone of this public repository includes all source code, evaluation harnesses, and interactive Pareto/ablation figures. It can run baseline retrieval out of the box; the fine-tuned Contrary bi-encoder fails open safely when `training/out/contrary_embedder` is absent. Reproducing the live **Row 3 neural-reranking configuration** (`MRR 0.3635`) requires restoring the fine-tuned bi-encoder checkpoint, Cross-Encoder weights, shared Sense/Sound pads, and corpus dump from `MartinScriblerus/ScriblerBot-data` (or producing equivalent artifacts through `training/`).

## Discussion

*Initial v0.1 methodological boundaries; this section is a results discussion, not a completed theoretical or historical argument.*

**Domain-supervised small models vs. zero-shot generalists.** The comparison is intentionally asymmetric: the local bi-encoder is trained on the repository's Contrary judgments, while `gpt-4o` and `claude-opus-5.5` rerank the saved pool without domain fine-tuning. That setup tests a practical Pareto question rather than model scale in isolation: whether compact, domain-grounded supervision improves retrieval enough to justify its training cost over direct use of a frontier endpoint. On this frozen sample, the local Row 3 pipeline has the best overall MRR (`0.3635` versus `0.3397` for Claude and `0.2891` for GPT-4o) and the best Hit@1 (`0.3077` versus `0.2308` and `0.1739`). Its satiric Hit@1 (`0.3571`) is 2.5× Claude's (`0.1429`) and 4.3× GPT-4o's (`0.0833`). These results are consistent with a specialist advantage on rhetorical inversion, but do not identify which model component or training signal caused the gain.

The cost comparison also favors the specialist on this workload. The final local cross-encoder requires approximately 28 ms of measured warm reranking on CPU and no per-query token charge, versus 715 ms net for GPT-4o and 3,582 ms net for Claude after subtracting the 1,500 ms pacing interval. Provider parameter counts are undisclosed, and local vs. cloud latency includes different serving environments, so this is an operational comparison rather than a controlled hardware benchmark.

**Candidate-pool parity and sample size.** All three local rows evaluate 26 test queries and 98 returned passages, with `mean_returned=3.8`, three zero-result queries, no errors, and fixed `marked_found_anywhere=0.1452`. Row 3 strictly reorders the full Row 2 pool and adds or drops no candidates. Claude evaluates the same 26-query set. GPT-4o completed 23 queries; its reported MRR (`0.2891`) therefore uses `n=23`. If its three failed queries are counted as zero instead of excluded, the 26-query normalized MRR is approximately `0.2557`. The GPT-4o result should consequently not be read as a complete 26-query paired comparison.

Doubling Hit@1 from 0.1538 to 0.3077 and improving MRR from 0.2897 to 0.3635 are descriptive gains on a small, single-curator test set. They are not yet evidence of statistical significance or broad generalization. Bootstrap intervals are preserved in the saved summaries; a multi-annotator replication with inter-annotator reliability, query-level paired tests, and a larger held-out collection is required before stronger claims.

**Reranking precision is bounded by upstream recall.** The rerankers operate after candidate discovery. Overall `Recall@10` remains `0.1322` and `marked_found_anywhere` is `0.1452`; therefore, roughly 85% of marked passages never enter the evaluated ranking. This is why the ablation establishes only the contribution of post-graph ordering to the fixed pool. It does not establish recall gains, and it cannot recover a gold passage absent from the 98 candidates. The next retrieval-stage targets are broader contrary recall, period-vocabulary expansion, and prosody-aware indexing; anachronism remains a separate weakness, where Claude's slice MRR (`0.3125`) exceeds Row 3 (`0.2292`).

**Known gap — Motif-surface polysemy (defer hard gate; label for CE / FT).**  
Invent may seat a fair foil (`sedate` → `excited`) while Motif inject still pulls **wrong uses** of that surface: `excite attention` (arouse interest) beside `passionately excited` (agitated). Soft polysemy aside exists; coverage is incomplete. Final Match metrics hide the miss (offsense lines park as asides / never reach Sense pad ranks). **Do not** harden a one-off collocation rule yet — overfits other Asks. Document examples and train later. Label path: Sense pad can mark the **on-sense** Contrary passage; for **offsense** Motif-named lines that never rank, append to `training/out/contrary_motif_sense.jsonl` (or annotate `CONTRARY_CE_SHADOW=1` rows in `training/out/contrary_ce_shadow.jsonl`) as `{ask, foil, passage, sense: on|off}`. Cross-encoder improve needs those triples under query `{foil}: opposite of {ask}` — held-vs-aside proxy alone mixes many failure modes. Ablation harvest (logging only): `eval_pipeline --mode full` writes ``[##fine-tuning-log]`` candidate lines for zero-hold foils / non-ranked asides — use after pad freeze, not as a live claim change. Details: [`SENSE_IR_CHALLENGES.md`](SENSE_IR_CHALLENGES.md) C7; [`SENSE_IR_ABLATIONS.md`](SENSE_IR_ABLATIONS.md) §3.3.

### Contrary foil steering (human-in-the-loop)

**Naming.** The UI relation `opposite` and the older backend word `contrary` are one path. This document says **Contrary**. The only split that matters is **Contrary vs Similar**. Similar uses cosine similarity and is never touched by anything below. Contrary exists because cosine cannot tell "near" from "opposed", so it needs foils that are chosen, checked and then searched.

**Why steer by hand.** The automatic gates sometimes seat a weak foil, so a whole Matches list can come from one bad word. Steering lets a reader keep the foils that read as true opposites and drop the ones that do not. Every choice is also logged as annotation data for later fine-tuning.

**Status.**

| Phase | What | State |
| --- | --- | --- |
| 1 | Event log, log endpoint, per-Ask ban list in the browser, richer foil provenance on the SSE receipt | Built |
| 2 | Foil table with Keep / Drop in the right rail, phrase-exact bans, optional reasons, live steering of a running search | Built |
| 2b | Replacement proposals: Keeps stay pinned, the normal invent path fills the empty slots | Built (basic) |
| 3 | Training export, split by Ask: `python -m training.hitl_contrary_export` | Built (basic; not yet run on real labels) |
| 4 | Opt-in ablations: `SCRIBLER_HITL_REPLAY` / `--hitl-replay` built, default off. `--hitl-ft-model` not built (no fine-tuned model exists) | Partly built |

**How a steered search flows.** Nothing pauses. The search runs exactly as it does without steering. Foil cards appear as foils are seated, and you may act or ignore them.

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

**What is built in phase 1.**

- **Log.** `training/hitl_contrary.py` appends one JSON line per event to `training/hitl_contrary_events.jsonl`. `POST /scriblerus/feedback/contrary` writes it and `GET` returns counts. Similar events are refused, so Similar cannot write here by accident.
- **Reasons can come late.** A typed reason is a new `annotate` row that points at the original `event_id`. Old lines are never edited. This lets you annotate in a second window without slowing the search. `merged_events()` joins them for export.
- **Many windows.** Writes take a file lock, and every event carries a `window_id` (one per browser tab) and a `thread_id`.
- **Ban list.** `scribler-bot/app/utils/hitlContrary.ts` keeps dropped foils in `localStorage`, keyed by the whole Ask phrase, so multi-word Asks work. A ban expires after 24 hours and can be cleared per Ask. It is sent as `contrary_banned`, for that Ask only. With no bans, the payload is unchanged.
- **Provenance.** Each path in `contrary_fan` now carries `origin`, `via`, `period_from`, `contrast_axis`, `contrast_sentence` and `cues`. These fields are read-only. No retrieval or claim gate reads them.
- **Run record.** When a Contrary run finishes, the client logs a `final_retrieve` event with the foils seated and how many lines each held. Foils nobody touched count as implicit accepts.

**Eval hygiene.** No word lists are involved: reason tags are free strings and the pipeline never reads the log. To keep evals honest:

1. Freeze the held-out Asks before annotating, and split every export by Ask.
2. Live events never feed back into the default pipeline. They reach it only through the opt-in toggles in phase 4.
3. Replaying your own decisions on the Asks that produced them is an upper bound, not an unbiased estimate. Report it as the oracle ceiling.
4. You only judge foils the system proposed. The labels say which proposals are weak, not which foil would have been best.

**Before you annotate.** List the Asks you will run but not steer in `training/hitl_heldout_asks.txt` (one per line). Then run `python -m training.hitl_contrary_summary` any time to see Keeps, Drops, reasons and untouched foils per Ask. It warns, and exits non-zero, if a held-out Ask has any steering events. The training export (phase 3) will exclude every listed Ask.

**What is built in phase 2.**

- **Foil table.** `scribler-bot/app/components/FoilDesk.tsx` lists every foil seen for the Ask in the right-hand rail, where Similar shows its "Not followed" ticker. For Contrary that ticker is hidden, because it was a cosine cutoff list and Contrary has no cosine cutoff. Rows are grouped **Kept**, **Open**, **Dropped**, and the table scrolls. A row never disappears once seen, even if a later event carries a shorter roster.
- **Keep | Drop.** One connected button per row. **Keep** pins the foil. **Drop** bans it for this Ask and hides its lines at once. Click the lit side again to undo. An undo is logged as an `undo` event, so a mis-clicked Drop leaves no training label. To bring one foil back, click **Keep** on its Dropped row (this removes the ban and pins it); a search already running skipped that foil's retrieval, so use **Search again** to fetch its lines.
- **Why a foil was rejected.** Candidates the search dropped are listed as Open rows with a one-line reason in plain English (for example "It is the opposite of a different word, not of the Ask"). You can Keep one to rescue it. A foil that was seated but held no lines says why (for example "Line restates the Ask without opposing it (3 of 4 lines)"). The reasons come from the pipeline's own drop codes (`_WHY_PLAIN`); nothing is invented for the display.
- **Live steering.** Every Keep or Drop posts a full snapshot to `POST /scriblerus/steer/contrary` (`backend/live_steering.py`, keyed by browser tab and Ask). A search that is already running reads it before verify, after verify, before each foil's retrieve, and when it builds the roster. A Drop therefore stops work that has not started. A verify call already in flight still finishes.
- **A Kept foil is trusted as a foil.** The reader judged the foil, not each line. A Kept foil is stamped `user` and skips the checks built for unvetted Ollama invents: weak anti-paraphrase, foreign axis, too general, Ask-end staging, the two-evidence rule, and the session reject list. Its lines still have to name the foil and must not merely restate the Ask. A name that is both Kept and Dropped stays dropped.
- **Soft flags.** A foil can stay on the desk with a note beside it. Today the only one is *foreign antonym axis* ("Its dictionary opposite is a different word; kept for you to judge"). That check compares five cosine scores and is decided by near-ties, so it no longer drops a foil by itself. A flagged foil still goes to verify and stays on the desk, but its lines do not claim until you **Keep** it (Keep trusts the foil), because the same check guards against false friends such as "Self-denial" under initiation. It never counts toward the Motif floor of 3. `CONTRARY_FOREIGN_AXIS_HARD=1` restores the old hard drop.
- **Search again.** Once you change something a button appears. It re-runs with your Keeps pinned and your Drops banned, then asks the normal invent and vet path for only the foils still missing (`contrary_fill`). Each new proposal is logged as a `propose` event.
- **Optional reason.** After a Drop, a small row offers reason chips and a text box. Skip it and nothing is lost. It is attached later as an `annotate` event.
- **Whole-phrase bans.** `_pole_user_banned` compares the whole foil. `secular_official`, `secular official` and `secular officials` are the same ban. `secular` and `official` alone are different foils and are not banned by it.
- **A real filter.** The older Ignore list is only a hint to Ollama; its hard filter is switched off in `_drop_ignored_poles` on purpose (tests lock that). Bans are separate (`contrary_banned`) and are enforced in the roster step.
- **Scoped to one Ask.** The ban list travels with each request and replaces the backend copy every time. A new Ask starts from its own list, and the result cache key includes the bans.

**What is built in phases 3 and 4.**

- **Export.** `python -m training.hitl_contrary_export` writes `train.jsonl`, `dev.jsonl` and `manifest.json` under `training/out/hitl_contrary/`. A label is one judgement per (Ask, foil): the last decision per window. Two windows that disagree make the pair `disputed`, and disputed pairs go to neither file. The split is by Ask, from a hash of the Ask, so an Ask never changes sides as the log grows. Asks in `training/hitl_heldout_asks.txt` are excluded. The manifest records the events file's SHA-256 so a model can name its data.
- **Replay.** `SCRIBLER_HITL_REPLAY=1` (or `python -m training.eval_contrary_poles --hitl-replay`) seeds an Ask with its past agreed Keeps and Drops. It is an **oracle**: it shows what the pipeline would do if it already knew your labels. Report it as a ceiling. It never applies to held-out Asks or to Similar.
- **Not built.** `--hitl-ft-model`. There is no fine-tuned model to load.

**Known limits.**

- The period-translation step (`period_foil_ask_blind`, `period_child_closer_to_foil`) still drops polysemous parallels that sit nearer the Ask in embedding space (`plain` for `down to earth`).
- A foil flagged *foreign antonym axis* seats with no lines until you Keep it.
- Replacement proposals use the same gates as any invented foil, so a short roster can stay short when the gates reject everything the model proposes. Keep a rejected candidate to override them.
- The run's rejected-candidate list only holds names that reached a recorded drop. A name that vanishes earlier shows "Rejected before search".
- Labels judge foils, not lines. A foil can be right and still hold nothing for a reason shown on its row.

### Contrary ablation eval notes

Use these when comparing pipeline variants. **Ablation** means switching one part off (or on) and measuring the change against the full desk. Run Contrary only; Similar has its own harness (`eval_pipeline --mode retrieval` defaults Similar).

#### How to run locally

From the repo root, with `venv` active and Postgres + (for `full`) Ollama up:

```bash
# Unit / contract tests (no live Ollama invent required for most)
python -m pytest training/test_contrary_concepts.py training/test_hitl_contrary.py -q

# Nested Contrary gate ablation (null one gate; compare to a clean full desk)
SCRIBLER_CONTRARY_ABLATION=weak_anti python -m training.eval_pipeline \
  --mode full --relations opposite
# Comma-separated gates: weak_anti,foreign_axis,ask_surface,ask_ce_rank,…
# Registry: training/sense_ablation_markers.py → CONTRARY_GATE_ABLATIONS

# Soft foreign-axis vs old hard drop
CONTRARY_FOREIGN_AXIS_HARD=1 python -m training.eval_pipeline \
  --mode full --relations opposite

# Shadow CE (non-blocking): terminal @@C7 CE SHADOW lines + JSONL
CONTRARY_CE_SHADOW=1 ./run_api.sh
# then run a Contrary Ask in the UI — watch the API terminal for:
#   @@C7 CE SHADOW · ask=… · n=… · floor=-8.8 · would_drop=…
# and per-line keep?/DROP? @score. Log file (override with CONTRARY_CE_SHADOW_LOG):
#   training/out/contrary_ce_shadow.jsonl

# Optional: NLI vs ms-marco probe (does not change the live pipeline)
python -m training.eval_nli_vs_msmarco   # if present; see script docstring

# Sense IR baselines (pad gold)
python -m training.eval_pipeline --mode retrieval   # Similar A1; no Ollama invent dig
python -m training.eval_pipeline --mode full --relations opposite   # real Contrary desk
python -m training.eval_sense_pad
```

Full-desk Asks take about **4–5 minutes** each with Ollama. Prefer `retrieval` / pad-pool day-to-day; sample Asks for `full`. Leave-one-out of whole Similar stages (A3–A6) is **documented but not wired** yet — only Contrary nested gates + baselines above are runnable today.

**What is wired today.** All switches default to production behaviour. None is set by the UI.

| Switch | Effect | Compare against |
| --- | --- | --- |
| `SCRIBLER_CONTRARY_ABLATION=weak_anti` | Skip the weak anti-paraphrase gate | Full desk |
| `SCRIBLER_CONTRARY_ABLATION=foreign_axis` | Skip the foreign antonym-axis gate | Full desk |
| `SCRIBLER_CONTRARY_ABLATION=ask_surface` | Skip the Ask-surface contrast lane | Full desk |
| `SCRIBLER_CONTRARY_ABLATION=user_kept_trust` | Re-vet Kept foils like any invent | Full desk with the same Keeps |
| `CONTRARY_FOREIGN_AXIS_HARD=1` | **Restore** the hard drop for the foreign-antonym-axis gate (soft flag by default) | Default (flag only) |
| `SCRIBLER_CONTRARY_ABLATION=ask_ce_rank` | No Ask-conditioned cross-encoder ordering of lines | Precision@k of the first lines against your line labels; held counts do not change |
| `SCRIBLER_CONTRARY_ABLATION=verify_echo_retry` | Batch verification only; no one-at-a-time re-ask when the model echoes one sentence | Foil precision; Ollama seconds per Ask |
| `CONTRARY_CE_REPAIR=0` | Disable memory-copy repair for the output cross-encoder | Default repaired CE; use `0` only for the known-NaN ablation |
| `SCRIBLER_CONTRARY_ABLATION=multiword_hyphen_check` | No hyphen/space down-check for multiword foils (`down to earth` ↔ `down-to-earth`) | Foils lost as one-token weak anti-paraphrase; archive-absent share |
| `SCRIBLER_CONTRARY_ABLATION=period_child_closer_to_foil` | Period children need WordNet evidence only (no nearer-the-foil-than-the-Ask test) | Period parallels seated per archive-absent foil |
| `SCRIBLER_CONTRARY_ABLATION=period_foil_ask_blind` | Period-translate an archive-absent foil with the old Ask-aware prompt | Period parallels seated per archive-absent foil; share that survive the Motif-end gate |
| `CONTRARY_MOTIF_LEX_ASK_MAX=0.08` | **Restore** the old Ask-cosine band (off by default now) | Default (no band) |
| `CONTRARY_MOTIF_ASK_STAGE_STRICT=1` | **Walk-back:** require Ask-end staging even for verified Motif reverses (Motif-name-only claims off) | Default: Motif-naming a verified foil is enough; terminal `@@C7 MOTIF-NAME-ONLY WATCH` if those holds dominate (desk stays quiet) |
| `SCRIBLER_HITL_REPLAY=1` | Seed each Ask with its past agreed Keeps/Drops (oracle) | Default, on non-held-out Asks only |

Combine gate ids with commas (`weak_anti,foreign_axis`). The registry is `training/sense_ablation_markers.py` (`CONTRARY_GATE_ABLATIONS`).

**Why there is no Ask-cosine cutoff on Contrary.** Cosine similarity is a good cutoff for Similar. For Contrary it is a poor one, because words on the same topic embed close together whether they agree or oppose, so a real foil often sits mid-to-high in embedding space. A cosine cap rejects exactly the lines that name the foil. The Contrary tune-popout floor was removed, and the Ask-band that rejected Motif-word lines at Ask cosine 0.08 and above is now off. Cosine still appears in two places that only *accept*: a line far from the Ask (Ask cosine at or below −0.14) with no Motif evidence may still claim as an embedding-only hold, and the probe floor `NEIGHBOR_PROBE_MIN` (0.12) keeps pure noise out of the candidate pool. One cosine-conditional **reject** remains: a distant multi-hop line (reached through a third word) needs cross-encoder validation or an archive surface, otherwise it is rejected. Treat that as its own ablation row before changing it.

**The verification sentence.** The verifier (`qwen2.5:3b`) writes a `contrast_sentence` for each candidate. It feeds three things: the explain gate (`_contrary_contrast_explain_ok`), the cross-encoder query that scores lines (`_contrary_ce_pair_query`), and the `rationale` field in the training export. In a batch the small model sometimes writes one template sentence for every candidate with only the last word swapped, and sets contradictory flags. When that happens the sentence says nothing about any one candidate. The desk notes it ("the verifier wrote the same sentence for every candidate"). Variants, and what is built:

1. Batch free sentence (the old behaviour; `verify_echo_retry` restores it).
2. One candidate per call, so there is nothing to copy. **Built, only where needed:** when the batch echoes a template for three or more candidates (`_template_echo_names`), just those candidates are re-asked one at a time and their verdicts replaced. No extra calls when the batch is clean.
3. Structured fields (`axis`, `target_end`, `concept_end`) composed into a sentence in code.
4. No sentence: the cross-encoder query is built from the foil and the Ask only. **Built for ranking** (`_contrary_ask_ce_query`: `{foil}: opposite of {ask}`), so an echoed sentence can never reach the line order. The sift's own query still prefers the sentence.

Score each on foil precision against your Keep/Drop labels, lines held per kept foil, and Ollama seconds per Ask.

**Shadow CE (non-blocking).** `CONTRARY_CE_SHADOW=1` scores each Contrary sift candidate with the repaired ask-rank MiniLM (`{foil}: opposite of {ask}`) and attaches `ce_shadow_score` and `ce_shadow_would_drop` (true when score &lt; `CONTRARY_CE_SHADOW_FLOOR`, default **-8.8** from the Phase-2 held-vs-aside proxy). Nothing in claim, filter, or ranking reads these fields. The API terminal always prints a `@@C7 CE SHADOW` summary and up to ~24 per-line `keep?` / `DROP? @score` lines while shadow is on (so the numbers stay top of mind during markups). Rows also append to `training/out/contrary_ce_shadow.jsonl` (`CONTRARY_CE_SHADOW_LOG` overrides the path). Use for ablation evals and fine-tune features; turn the gate on only after recalibrating `CONTRARY_CE_MIN`. **Motif-surface polysemy:** shadow rows are the natural place to hand-tag `sense=on|off` when an aside Motif-names the foil in the wrong use (`excite attention` under `sedate`→`excited`) — Sense pad never sees lines that never rank.

**Output ranking.** After the graph's final Contrary cap and fair-strata selection, `_rerank_contrary_output()` optionally reorders the returned list with the fine-tuned bi-encoder and the Ask-conditioned cross-encoder query `{foil}: opposite of {ask}`. Neither stage thresholds, removes, or revises graph admission. Legacy Ask-CE helper fields remain in the code but are not part of the post-graph ablation's candidate trajectory.

**Cross-encoder repair.** On the affected Torch/Transformers CPU stack, memory-mapped MiniLM weights can produce NaN for every pair. Live search now defaults to `_contrary_ce_probe_and_repair()` (`CONTRARY_CE_REPAIR=1`), verifies finite probe scores, and falls back without reranking if inference still fails. `CONTRARY_CE_REPAIR=0` restores the diagnostic no-repair path. Because output CE scores no longer gate or drop candidates, low logits only affect order.

**Terminology.** *Neighbor* is the term for a word that sits near the Ask in embedding space or in WordNet (a synonym, parent, child or sibling). It replaces the earlier "cousin". Identifiers changed to match (`wn_taxonomic_relative`, `neighbors_only`, `contrary_ask_neighbor_stems`). The old `OLLAMA_COUSIN_VERIFY_*` and `SCRIBLER_COUSIN_OLLAMA` environment names are still read.

**Hygiene.**

1. Freeze `training/hitl_heldout_asks.txt` before you steer, and never annotate those Asks.
2. Report replay as the oracle ceiling, never as a result.
3. Compare variants on the same Asks, with Ollama and the corpus unchanged between runs. Full-desk runs take about 4 to 5 minutes per Ask.
4. Labels exist only for foils the pipeline proposed, so precision is measured and recall is not.
5. Re-run `python -m pytest training/ -q` after pipeline changes. Contrary invent/verify contracts and Similar unsupported-bar tests were aligned to the live gates (0.40 consideration / 0.55 Motif-less Matches). Record any new failures with the ablation switch that produced them.

### Ollama (research sidecar — expected for desk use)

Matches still come from **Postgres gte-small (Sense SLM)**. Ollama does **not** write gold or invent Matches. It invents **Motif probes** the widen / Contrary pipeline would otherwise hardcode:

| Role | Small / deterministic path | Ollama (only if that fails / last resort) |
|---|---|---|
| Contrary poles | Curated `_MOTIF_ANTONYMS` when mapped | Invent antitheses (− Sense SLM (gte-small) neighbors) |
| Sterile Similar | curated → **dnb_alias** → period_vocab → neighbors | period forks last |
| Long Ask | heuristic motif compress | motif compress if heuristic weak |

**Smallness (real + rhetorical):** Matches are always Sense SLM (gte-small) + Postgres. Ollama is a large model used as a **narrow probe inventor** when there is no clear deterministic antonym — not a generative search engine, not gold, not chat.

**Workflow:**

```bash
# One-time: install Ollama from https://ollama.com (CLI on PATH).
# Then day-to-day:
./run_api.sh
# → starts ollama serve if needed, pulls qwen2.5:3b if missing, then uvicorn (no weights loaded)
curl -s http://127.0.0.1:8000/health | python3 -m json.tool   # ollama: true

./run_api.sh --skip-ollama     # API only (poles/forks thin)
./run_api.sh --restart-ollama  # desk says "Metal" / failed to create library
# Bigger machine only: OLLAMA_MODEL=llama3.1:8b ./run_api.sh (the memory preflight still applies)
```

Yes, quantized `qwen2.5:3b` (~1.9 GB) must exist once — `run_api.sh` pulls it when tags lack it. Invent refuses to cold-load a model that would not fit in memory and says so on the desk. You do not need a separate terminal for `ollama serve`, and you do not need to run `eval_contrary_poles` for day-to-day Ask.

**Docker?** Not required for local desk use. Native Ollama + `./run_api.sh` is the path. Dockerize later if you want a shared server image (Ollama container + API); Mac GPU / first-pull size make it a worse default than the shell bootstrap.

**Test loop (non-determinism is expected — contract the filters, sample live poles):**

```bash
python -m pytest training/test_contrary_poles.py -q
python -m training.eval_contrary_poles          # needs Ollama; neighbor-rate report
```

Sense pad / Sense@k gold does **not** require Ollama. LangSmith is never required. Chroma / `ingest_chroma.py` is unused.

Sense and Ask ranking use **Postgres gte-small (Sense SLM) FLOAT[]** + PyTorch cosine. Hugging Face here is that Sense SLM (gte-small) already on disk. Ollama is local (no cloud token bill).

`postgres_vectors.embedded` should be tens of thousands if the dump/backfill ran. If it is 0, restore the dump or run `python backfill_embeddings.py`.

---

## Create Data (Sound desk + Sense pad)

In the app: **Create Data** has two tabs. Method detail lives in [`TOOL_METHODS.md`](TOOL_METHODS.md).

| Tab | Component | Export | Purpose |
|---|---|---|---|
| **Sound desk** | `ScansionDesk` | `corpus.jsonl` | Hand-marked meter, links, intensity → Calibrate Sound → Try quiz → Save mix |
| **Sense pad** | `SensePad` | `sense_pad.jsonl` | Hermetic Ask↔passage gold on Greimas **Similar / Contrary / Orthogonal**; stance × register spaces; train/dev/test |

**Sound desk shared-file bootstrap.** Authorized local work may restore `sound_corpus.jsonl` to the repo root and `scribler-bot/public/sound_corpus.jsonl` from the private data repository. The desk keeps its work in browser `localStorage`; the first visit seeds from the shared file when present. After that the bag is local and is never re-seeded, even if emptied deliberately. **Load shared corpus** adds any shared poems your bag lacks and never overwrites a poem you already have. If the shared file is absent, use the file picker; Research itself is unaffected. Do not commit newly restored private pads to this public application repository.

**Sense pad shared-file bootstrap.** Authorized local work may restore `sense_pad.jsonl` and `scribler-bot/public/sense_pad.jsonl` from the private data repository. Browser marks grow as a local overlay on top of that baseline. If the shared file is absent, the pad starts empty and imports through the file picker. Download the full bag to the private data repository when promoting gold; do not add the private labels to this public application repository. Quality gates still report distinct Asks, per-axis counts, hermetic holdout, reportable space, and figurative coverage.

Sense pad does **not** change live gte-small (Sense SLM) ranking, claim bars, or Sound Save-mix. Sound and Sense bags stay separate.

### Sense IR (pad metrics + figures)

| Runner | What | Output |
|---|---|---|
| `python -m training.eval_pipeline --mode retrieval\|full` | Corpus / Research vs pad gold | `training/out/pipeline_eval/<run>/` + **`training/out/sense_ir/<run>/figures.html`** |
| `python -m training.eval_sense_pad` | Hermetic pad-pool Sense SLM cliff | **`training/out/sense_ir/hermetic_sense_pad/figures.html`** |

Metrics: Hit@5/@10, Recall@k, Precision@k (floor), MRR, MAP. **nDCG@5/@10** unlocks once Motif-fit ranks (1 = best) are on the pad. Report Similar and Contrary separately; break out Match kind and Satiric when tagged. Sound IR (`training/eval_sound.py`) is a separate instrument — do not overwrite its metrics or figures.

**Ablations (Sense/Similar stages planned; Contrary nested gates wired).** Standard IR term is **ablation**. Informal “peel” is avoided. Story = Research RAG pipeline: synonym invent → period pull (ECCO/DNB channels) → conceptual poles → window generation (sentence · verse unit) → claim. Primary metrics: **leave-one-out** of each stage vs full desk; narrative order follows the pipeline (cut order does not change leave-one-out numbers). Subphases are named complexity — not a second Ollama matrix. Draft: **`SENSE_IR_ABLATIONS.md`**. Registry: `training/sense_ablation_markers.py` (`CONTRARY_GATE_ABLATIONS` + `SCRIBLER_CONTRARY_ABLATION`). **Copy-paste local commands:** README § *Contrary ablation eval notes* → *How to run locally* (gates, Shadow CE terminal, `eval_pipeline`, pad). Full-desk ~4–5 min/Ask — prefer `retrieval` / pad-pool; sample for `full`. Do **not** wire Similar leave-one-out until Contraries gold freezes. **A1 honesty:** `--mode retrieval` defaults Similar; `retrieval` + `opposite` ≠ live Motif-only Contrary — use `--mode full --relations opposite`. **Similar bars:** 0.40 consideration vs 0.55 Motif-less Matches (see § *Similar claim bars*). **Similar widen:** Motif-held desks still try ECCO `period_spelling` then STOP before slow `period_fork` invent.

**Fine-tuning (distinguish the two paths).** Contrary already has a live fine-tuned post-graph bi-encoder plus cross-encoder (Row 3). The base gte-small used for Sense retrieval and Postgres vectors is stock, with a score-level calibration; Sense-pad rows do not fine-tune it today. If a future base Sense-encoder fine-tune is approved after labels, freeze, baselines, and ablations:

| Step | Plan |
|---|---|
| **Order** | Mark → freeze pad → baselines → wire ablations → **then** fine-tune → re-eval held-out Asks |
| **Primary target** | Contrastive **gte-small** (Sentence Transformers / PyTorch): Similar (Ask, passage) positives; Contrary as hard negatives; corpus neighbors as easy negatives |
| **Splits** | Train / val / test **by Ask** (same Ask must not leak across splits) |
| **Export** | Keep strata in the pair dump (`match_kind`, Satiric, ranks, Motif-rich vs sterile) |
| **Done means** | Held-out Ask MRR / MAP / nDCG (when ranks exist) move vs stock under identical retrieve settings — train-Ask gains alone do not count |
| **Optional next** | Small cross-encoder reranker if embedding FT plateaus |
| **Defer** | Qwen / Ollama invent fine-tune until ablations show invent quality is the bottleneck |
| **Out of scope** | Sound / prosody; desk routing such as “pole repeats Ask” cue search (RAG policy, not an embedding learnable) |

Checkpoint FT weights beside stock; do not overwrite the live default until held-out eval says so. Full checklist: **`SENSE_IR_TODO.md`** (Fine-tuning). Pipeline vs FT boundary: **`SENSE_IR_ABLATIONS.md`** §7.

Running methods (hops, tape, Sense ranking proposal, quality gates): **`TOOL_METHODS.md`**.  
Sense IR labeling → baselines → ablations → fine-tune: **`SENSE_IR_TODO.md`**.
Eval challenges (graded relevance / ablations; polysemy, period motif, satire axis): **`SENSE_IR_CHALLENGES.md`**.
Remaining Sound/Sense product needs, form diagnostics, and explicit protection boundaries: **`PRODUCT_PLAN_SENSE_SOUND.md`**.
**Publishable legitimacy** (external baselines, annotator agreement, fusion foil, glossary query≠Ask): **`SANITY_LEGITIMACY_TODOS.md`**. Sound plan + **Sound@k**: **`SOUND_TODO.md`**.

<!-- EARLY METHODS IDEAS

1. Object
A fixed multi-work corpus (Pope, Swift, Gay, and related pieces), stored as verse lines and prose passages with embeddings.

2. Sense
thenlper/gte-small (Sense SLM) cosine retrieval over Postgres vectors. Rank modes: similar / contrary / orthogonal. Scope = collection lumps and optional nested works. No generative paraphrase of hits.

3. Sound
Symbolic prosody (CMU + stress/meter features; ScansionDesk links). Ranking blends rhyme, partial phone identity, and meter. Unit of attention = the poetic line / rhyme-period cell where possible—not document chunks and not ASR phone streams.

4. Composition (non-negotiable)
Sense and Sound stay separate. Hops are attributed (sense hit → sound neighbors), not collapsed into one embedding. That separation is the design claim.

5. Human supervision
Create Data → Sound desk: hand-marked prosodic structure and links; Calibrate Sound reweights rhyme / partial / meter — not neural fine-tuning of Sense SLM (gte-small). Create Data → Sense pad: Ask↔passage gold on similar / contrary (`sense_pad.jsonl`, shared + local); hermetic Sense@k when gates are met — not Save-mix, not a snap Sense SLM (gte-small) fine-tune. Holdout Sound@k reports MRR / Recall@10 / MAP; Chicago AA end-words supply a couplet prior. Cross-check: Sense@k on Sound gold should stay low if channels are separate.

**Sense vector smoke (assurance):** long Asks are compressed to a short motif before Sense SLM (gte-small) embed (Ollama if up, else a content-word heuristic). To verify vectors are live and ranked correctly:

```bash
python -m training.eval_sense --skip-probes   # fast: coverage + live↔stored cosine
python -m training.eval_sense                 # + motif probes + long-Ask (slower)
python -m training.eval_sense --json
curl -s -X POST localhost:8000/scriblerus/ask/smoke -H 'content-type: application/json' -d '{}'
```

Self-consistency compares live gte-small (Sense SLM) to Postgres FLOAT[] (should be ~1.0). Motif probes run full corpus Sense searches. Sound remains `POST /scriblerus/train/test` + `training/eval_sound.py`.

6. What this is not
Not a substitute for critical editions; not a claim of SOTA retrieval; not an evaluation bake-off against nonexistent poetry-prosody baselines. Success = whether the instrument supports interpretive moves a concordance or chat interface discourages.

## Copyright, Academic Use & Intellectual Property Notice

**Copyright:** © 2026 Matthew Reilly. All Rights Reserved.

**Permitted Non-Commercial & Review Use:** Individual literary scholars, researchers, reviewers, and prospective employers are expressly permitted to clone, inspect, and execute this software locally on their own machines for non-commercial humanities research, scholarly citation, and technical evaluation.

**Reserved Commercial & Derivative Rights:** No license is granted to redistribute, sublicense, host as a service, fork into commercial or derivative software products, extract proprietary annotation schemas/rubrics, or use any code, weights, datasets, or written materials in this repository for training, fine-tuning, or evaluating third-party machine learning models without explicit prior written permission from the author.

7. Status
Early public demo. Corpus and UI will change; method commitments above are the stable core. -->