# TOOL_METHODS

Running capture of how ScriblerBot actually works. Not Research UI copy. Not a wishlist.

Last updated: 2026-10-09 — Name-echo ≠ Sense claim; Prosodic vs desk; dual-space.

When a method changes, rewrite the relevant section. Do not treat this file as gold for scores.

---

## Under the hood

You have two flashlights, not one super-flashlight.

**Sense** is “what is this about?” It is MiniLM looking at meaning. Ask a motif, pick similar / contrary / neither (the Greimas square on the Research desk). That list is the fan of senses.

**Sound** is “how does this line *go*?” Beat, rhyme, mid-line cut, run-on, a crest on a word. The dictionary (CMU) knows how *words* are stressed. You, on the desk, know how the *verse* is stressed. When those disagree, you usually keep the verse. That is the spine.

We do not mash the two flashlights into one brightness. If cadence locks while the idea sits aside, that is interesting — we **label** it. We do not average it into a better meaning score.

### Why separate retrieval works *together* better (the paradox)

Keeping Sense and Sound apart is what makes them valuable **as a pair**.

Pope: the Sound must *seem* an Echo to the Sense. That sentence only has force if “echo” can fail. If you fuse MiniLM with CMU into one brightness, every hop looks like mild similarity and you lose the literary cases the product is built to mark:

| Join | Needs two independent scores |
|---|---|
| **Echo** | Sense near Ask *and* Sound locks — couplet that fits the motif |
| **Irony / failed hop** | Strong Sound, weak Sense — Sound-only chiming without kinship |
| **Bridge** | Sense A → Sound-neighbor Z → Sense B — parallel meanings associated with same sound |
| **Sense-only / muted** | Meaning hit with no lock — still a Match |

**Compose at the path layer, not the score layer.** Ask retrieves by Sense; cards may show Sound boxes; Explore sound fans phonetic neighbors of a held line; Echo lens tags fit / irony / bridge. We never average ranks and never treat Sound@k as Sense gold. Policy and hop types live in `training/dual_space.py`.

The Club corpus is necessary (both hops land in the same archive) but not sufficient. Without separate engines, we only have a searchable dump. Without the desk gold, Sound collapses to “dictionary/parser says these lines are alike” — the failure mode when a Save-mix ranker floods Explore.

Training by Line Tape
While we are training by line, each line does not produce an “atmosphere number.” Think of a **tape** running left to right. Down the tape sit parallel tracks:

1. the iambs you expected  
2. the breaks you allowed (trochee, spondee etc.)  
3. places the dictionary stomped and user kept the iamb (where the in-line rising or falling scansion overrides CMU word-based scansion) 
4. intensity (level / rise / fall, or an **arch** peaking on one word)  
5. in-line chime (assonance, consonance, internal rhyme — equal)  
6. syntax joins (caesura, enjambment)

**Poetic similarity** is: do two tapes share those tracks? Two regular couplet lines that only share “both iambic” score **zero** on unusual rhythm. Sharing a first-foot trochee, or sharing the places you refused a dictionary stomp, or sharing a run-on, *does* count.

Meter lets a line sit slightly off ordinary speech, so several spoken orders hover nearby; the beat then **narrows** which ones you hear. We do not score “how ambiguous.” We keep **boxes**: shared variation, shared spine, shared crest, shared join, carried chime, cadence-while-the-idea-pulls-aside. A box is a register you can find. Two boxes lighting together is tension.

The app never quotes that argument. Cards say things like “Shared variation” or “Couplet.”

---

## Stance

Pope: the Sound must *seem* an Echo to the Sense. Over this archive an Ask opens a **fan of senses**. Sound may echo one of them, fail, or bridge to another. The product marks those cases.

- Sense retrieves (MiniLM). Sound annotates and fans phonetically (CMU + desk).
- Do not fuse MiniLM with CMU. Do not average ranks. Do not treat Sound exams as Sense gold.
- The **desk is the Sound model.** Dictionary stress is a word-level proposal. Prosodic (if wired) is another proposal — see **Vs Prosodic** and **Prosodic (optional double-check)**.
- **Club Sense stays one corpus.** Diachronic HF material may change *which probe* we try next; it must not collapse EEBO/ECCO/poetry dumps into the same nearest-neighbor index as Club lines.

---

## Two engines

| Channel | Representation | Teacher | Live use |
|---|---|---|---|
| Sense | `all-MiniLM-L6-v2` in Postgres | optional Ask↔line; stock MiniLM by default | `POST /scriblerus/ask` |
| Sound | CMU ARPABET + tape + desk prior | ScansionDesk links and feet | labels on Sense hits; Explore sound from a held line |

Torch is MiniLM **runtime**. It is not a second literary model.

---

## Datasets
### Live — Sense corpus (Matches)

| Dataset | Where | Role |
|---|---|---|
| **Scriblerus Club corpus** | Local Postgres (`poem_nodes`, `play_nodes`, `short_general_nodes`, `chapter_prose_nodes`, …); restore from `backups/*.dump` or scrape | **The Sense retrieve space**. MiniLM `embedding FLOAT[]` per row. Whose text: Pope, Club, and notes printed in the work — not later editors as final text. |
| **all-MiniLM-L6-v2** | HF `sentence-transformers/all-MiniLM-L6-v2` (local cache) | Query + row vectors; also MiniLM WordPiece neighbor bank for widen cousins. Not fine-tuned on desk JSONL. |

Club scrape sources (all → Postgres; see `literary_works.py` / `run_scrapers.py`): Volume One, Moral Essays, Elwin edition of Pope's early poems, Essay on Man, Dunciad (+ Book 4 / 1743), Iliad, letters, Miscellanies, Memoirs of Scriblerus, Peri Bathous, Tale of a Tub, Battle of the Books, Mechanical Operation, Gulliver, Beggar’s Opera, Three Hours, Parnell Hermit, Gay Trivia / Shepherd’s Week. Upstream HTML: Gutenberg, Wikisource, and TCP-ECCO Michigan snapshots under `html_sources/` (Michigan re-fetch is unreliable; keep the committed snapshots).

### Live — Sound

| Dataset | Where | Role |
|---|---|---|
| **CMU Pronouncing Dictionary** | `pronouncing` (API); `cmu-pronouncing-dictionary` (ScansionDesk) | Phones, rhyme parts, dictionary stress. |
| **Pyphen `en_US`** | pkg | Syllable fallback when CMU misses a word. |
| **Active Sound round** | `training/out/active_round.json` (+ round dirs) | Ranker weights / meter-and-words prior after Calibrate → **Save mix**. Try quiz does not persist. |
| **Chicago rhyme prior** | Built from `.pgold` → `training/out/chicago_rhyme_prior.json` | End-chime *rarity* class for Sound — not couplet mix gold. Default builders: pope + dryden + swift under `data/chicago_rhyme/`. |

### Live — Ask widen (probes only; not Matches)

Club retrieve stays one Postgres MiniLM call. These change **which Sense query** we try next and how the decision trail labels the edge.

| Dataset | Where | Role |
|---|---|---|
| **Hand motif map** | `_MOTIF_SYNONYMS` in `research_graph.py` | `curated_motif` — small period near-synonym lists for short Asks. Not WordNet. |
| **vintage-words (ECCO)** | HF `croqaz/vintage-words` → `words-v2/words-ECCO.json`; cache `data/period_vocab/` | `period_vocab` — frequency census (~18c print attestation). Primary gate: MiniLM neighbors ∩ high ECCO count. **Not** a passage index. |
| **vintage-words (EEBO)** | Same HF set → `words-v2/words-EEBO.json` | Secondary boost only (earlier trajectory). Not a separate live search. |
| **Aside mine + glue blocklist** | Hit / Not-followed lines; `_WIDEN_BLOCKLIST` | `aside_motif` — short motifs from weak neighbors; never faith dumps as probes. |
| **Ollama (optional)** | Local HTTP | Long-Ask motif compress; `period_fork` last resort; HUD chips. Never writes gold. |

Fetch period freqs once (gitignored JSON): `python -m training.period_vocab`. Ask-time code does **not** download (`ensure_cached(download=False)`). Without the cache, widen skips `period_vocab` and falls through to semantic cousins / asides / forks.

Gutenberg word freqs ship inside the vintage-words HF release; we **do not** load them. Passages from ECCO/EEBO/PULPO must not be dumped into the Club MiniLM index.

### Offline — build / train / eval

| Dataset | Where | Role |
|---|---|---|
| **HTML scrape cache** | `html_sources/` | Ingest only. |
| **NLTK punkt** | Auto via scrapers | Sentence split at scrape time. |
| **Chicago Rhyming Poetry Corpus** | `data/chicago_rhyme/*.pgold` | Build AA end-word pairs + rarity prior. pope / addison / shakespeare / milton / byron may sit on disk; not default live prior authors. |
| **ScansionDesk bag → JSONL** | Browser `localStorage` → export `corpus.jsonl` → `training/data/<round>/` | Desk gold for Sound calibrate / quizzes. |
| **Sound / Sense pair JSONL** | `training/out/` (`sound_pairs`, `sense_pairs`, axes) | Sound@k, Sense@k, cross-eval. Sense pairs stay sparse until user marks Ask↔line. |
| **Sense feedback log** | `training/out/sense_feedback.jsonl` | Optional Ask↔line gold → sense pairs. |
| **cmudict + g2p_en** | Fine-tune annotate path | Phone fill on desk JSONL (training), distinct from live `pronouncing`. |
| **prosody_seed JSONL** | repo sample | Pipeline demo only. |

### Present but not Ask

| Thing | Status |
|---|---|
| `chroma_db` / `ingest_chroma.py` | Unused alternate vectorstore. Do not treat as live Sense. |
| HF chat `/generate` router | Placeholder; not the Ask loop. |
| RiTa.js / WordNet / NLTK POS on context | Explicitly not ranking or Provide-context. |
| MacBERTh / historical BERT re-embed | Rejected: MLMs, not sentence retrievers; Ask is modern English against Augustan lines. |
| Audio / ASR soft layer | Axis sketched; off. |
| vintage-v2 / Formal_Poetry_Periodized / PULPO / PoeTree / `pre1600` / book-metadata | Candles for a *second* index later — see **Worth next**. Not live. |

---

## Greimas UI (Sense axes)

Research Ask: **similar** / **contrary** / **orthogonal**. The square figure is on the Ask desk. Sound sits **on** those hits; it does not pick the axis.

`training/pipeline.py` `SEMIOTIC_AXES`. Dual policy: `training/dual_space.py`.

---

## Dual hops

- `echo_fit` — cadence locks with the Ask axis  
- `echo_contrary` — opposite idea, yet sounds alike  
- `bridge_out` — idea sits aside, yet cadence locks  
- `sense_only` — meaning without any cadence locks  
- `aside_unfollowed` — Sense opened the line; the graph dropped it  

Ollama is a HUD only. It never writes gold.

---

## Create Data (ScansionDesk)

**Line facts:** expected meter, feet (rhythmic and metric inversions), enjambment (run-on), caesura, feminine ending, **Intensity** (level / rising / falling; split at a caesura; **arch** = click a word so the line rises to it then falls). Intensity is not intended as a second stress mark.

**Sound links:** end-rhyme family; in-line family (internal / assonance / consonance, equal). Figures optional.

Run-on and caesura do **not** enter the couplet-partner quiz. They **do** sit on the tape (syntax track).

---

## Sound scoring

`phonetic_similarity` still has end-rhyme, in-line equal-mean, shared phones, unique rhythm (shared *unusual* foot only).

**Spondee rule:** a spondee you marked is a spondee; a CMU spondee you balanced to the meter stays the meter. Live predictor = template, then a CMU disagreement only where this form marks that type at that place.

**Tape** (`training/sound_tape.py`): `line_tape` / `tape_overlap` / `poetic_similarity`. Explore-from-a-line blends **70% phonetic + 30% tape** when tape is non-zero. Ask Sense **order does not change**; boxes may appear on the card.

**Linear ranker** — numpy, couplet gold vs same-poem non-partners. Unique-rhythm weight stays tiny on a couplet quiz because most partners are two regular lines. That quiz is not the variation quiz.

**Chicago** — rarity of an end-chime, not mix gold.

---

## Assessment (Try quiz)

Each exam is one question.

1. **Couplet Sound** — chime vs mute in the whole poem; then this pair among other last-word chimes. Hidden gold is skipped, not a miss. 
<!-- Milton is a blank-verse check, not a couplet score. << MILTON REMOVED FOR NOW >> -->
2. **Dictionary vs desk (word)** — CMU rhyming-part vs marked end-rhyme.
3. **Line scansion** — always-iamb vs CMU-as-scanner vs live predictor. Desk spondee remains gold. (Prosodic fits here as a fourth automatic column — see below.)
4. **Stressed chime** — in-line marks vs stress vs sitting with a substitution.
5. **Prosody features** — can end-rhyme / in-line / desk meter *rank* a marked partner? In-line uses **desk syllable spans** (1-based `position` + optional `sound` hint); whole-line phone bags only if spans are missing. Explore Sound still scores whole-line `inline_sound` until a later pass.
6. **Shared variation (new)** — which other line shares this unusual foot? Gold = desk. Guessed maps on unmarked lines are in the pool, not gold.
7. **Work kinship** — same work vs other couplet works vs blank.

**Save mix** writes the ranker and the meter-and-words prior. Research uses the **last saved** round until you Save again. Try quiz does not persist.

---

## Prosodic (optional double-check — not live yet)

Wire Prosodic only as a **second automatic opinion on scansion-shaped numbers**. Desk marks stay gold. Sense cosines, claim bars, period `ecco_n`, Soft fill / Not followed, and Explore Sound@k are **out of Prosodic’s domain** — do not “check every number.”

### Do wire (proposal / quiz opponent / OOV)

| File | What to add |
|---|---|
| `prosody_analyzer.py` | Optional Prosodic `best_parse` (or equivalent) beside CMU stress / syllable / rhyme helpers. Return it as a **named proposal**, never overwrite desk feet. |
| `training/scansion.py` | Line-scansion exam: add Prosodic as a column next to always-iamb / CMU-as-scanner / live predictor. Gold remains desk. |
| `training/eval_sound.py` | Dictionary-vs-desk and rhyme-class sanity: Prosodic rhyme/meter as alternate automatic guess for reporting, not mix gold. |
| `annotate_prosody.py` + `training/round.py` | OOV phone fill: Prosodic/espeak as a fallback peer to `g2p_en` when CMU misses — still training annotate, not Research gold. |
| `scribler-bot/app/components/ScansionDesk.tsx` | Optional “Prosodic baseline” chrome next to CMU word stress (same role as dictionary proposal). Human mark wins on conflict. |

### Do not wire

| File / path | Why not |
|---|---|
| `research_graph.py` Sense scores / claim bar / typed widen | Different channel (MiniLM, ECCO attestation). |
| `scriblerus_sound.py` Explore-from-line ranker / Save-mix apply | Prosodic is not a Club neighbor index; auto-applying it as ranker is how Explore got flooded. |
| `training/sound_ranker.py` / `training/out/active_round.json` | Ranker is taught by desk links; Prosodic must not become Save-mix weights. |
| `training/sound_tape.py` box labels | Tape tracks are desk-taught; Prosodic has no intensity arch / shared-variation gold. |
| Sense feedback / MiniLM re-embed | Out of scope. |

**Pattern:** one Prosodic baseline next to CMU in Calibrate / Try quiz / desk proposal UI. Leave Ask Sense order and Sound@k alone.

---

## Torch / what is not trained

MiniLM is not fine-tuned on desk JSONL. Sound ranker is not a joint Sense+Sound net. Audio soft layer stays off. Prosodic is not trained on desk JSONL and is not a live Research dependency until explicitly wired as above.

---

## Research Ask (graph)

`research_graph.py`: MiniLM search → cards. Sound revises the list (couplet/triplet bind, cadence lock, tape boxes). It does not become the Sense score.

### Claim bar and sterile Asks

- Matches need an exact lexical claim or Ask-cosine ≥ `RESEARCH_MIN_SIM` (0.56). Range floor is lower so weak neighbors can feed asides / Not followed.
- **Name-echo ≠ Sense.** If Sound `name_echo_score` is high and lexical token score is not, park as `name_echo_not_motif` (live scores — no word lists). MiniLM surface leakage must not paint Matches.
- **Matches require a claim.** No below-claim soft-fill into Matches. Sterile widen must not replace a stronger Ask-cosine neighbor with a weaker probe hold (`sterile_ask_keep`; reject possessive crumbs like `Tow'r's` as probes).
- Contrary Matches need Ask-cosine ≤ `RESEARCH_MAX_SIM_OPPOSITE` (−0.10). Near-zero “lowest cosine” noise is Not followed / off_target — MiniLM rarely inverts abstract motifs into true antitheses. No soft-fill Matches on the contrary axis.
- Modern sterile Asks (no Club claim) get a short **probe fan-out** budget (`STERILE_FANOUT_MAX` = 3). A strong *probe* hold can keep Ask-proximity lines (`PROBE_HOLD_ASK_FLOOR` = 0.38) without rewriting Sense % to the probe cosine.
- Do not hardcode modern→period maps per Ask ([moden word] → …). Fan-out is neighbor + attestation + blocklist.

### Typed widen (Phase 1 live)

Priority for the next Sense query (`_next_sense_query` / sterile refresh):

1. **`curated_motif`** — `_MOTIF_SYNONYMS`
2. **`period_vocab`** — MiniLM neighbors ∩ ECCO attestation (`training/period_vocab.py`), then `_widen_query_ok(..., semantic=True)` + glue blocklist
3. **`semantic_cousin`** — MiniLM vocab neighbors without period gate
4. **`aside_motif`** — short motifs mined from Not followed / range-floor hits
5. **`period_fork`** — Ollama suggestions last

Decision trail / widen notes stamp `relation` and optional `ecco_n`. Spelling is **not** normalized before retrieve (orthography is signal). Live Matches still paint from Club Postgres only.

---

## Putting this build on the site

The UI and API must both be running **this code**. Old API + new UI will omit boxes; old UI + new API will still rank from-line with the tape but you will not see the labels.

1. **API** (repo root, venv on): restart `uvicorn main:app --reload` (or `./run_api.sh`). `training/sound_tape.py`, `scriblerus_sound.py`, `training/dual_space.py`, and `training/period_vocab.py` load as used.
2. **Period vocab cache** (once per machine): `python -m training.period_vocab` so sterile widen can use ECCO attestation.
3. **Frontend:** `cd scribler-bot && npm run dev` (port 3000). Hard-refresh if Intensity/arch or Calibrate copy looks stale. Build stamp on Calibrate: `0.3.5-sound-tape`.
4. **Desk gold into live Sound:** Create Data → export JSONL → Calibrate → **Try quiz** (read the “Shared variation” exam) → **Save mix** if you want this file’s prior and ranker in Research. Until Save, Research still uses the previous round.
5. **See the tape working:** Research Ask as usual (Sense order unchanged). Cards may show a gold line of box labels. **Explore sound** on a verse card ranks neighbors with phonetic + tape; `#n` is still Sound, not Sense. `tape 0.xx` in the small score row is the overlap.
6. **Intensity arch** is already on the desk (Intensity mode, click a word). Mark it if you want crests in the JSONL; the scanner reads contour when present. It does not need a re-scrape.
7. Do not re-embed MiniLM. Do not treat the new quiz as a couplet score. Do not ingest EEBO/ECCO passages into Club Sense.

---

## Worth next (from the diachronic plan — only if they earn keep)

Phase 1 (freqs as probe evidence) is done. Phase 2 candidates are **separate retrieve spaces**, never a dump into Club MiniLM.

| Idea | Worth doing? | Why |
|---|---|---|
| **Prosodic as quiz / OOV / desk proposal** | Yes, when you have bandwidth | Second automatic scansion opinion — see **Prosodic (optional double-check)**. Not a Sense auditor; not Save-mix gold. |
| **Corpus heal: soft hyphens + Dunciad crumbs** | Live helper | `python -m training.heal_corpus --all` then `python backfill_embeddings.py`. ASCII `Foun\|dation` → `Foundation` in `text_clean`; Dunciad HTML-wrap shards merge / index blobs drop. Not a full rescrape. |
| **Deploy hygiene for `period_vocab`** | Yes, soon | Without `data/period_vocab/`, the new edge is silent. Document / script fetch beside API bring-up; optional one-shot fetch on first sterile Ask is fine, but keep Ask free of hard network dependency. |
| **Surface `relation` / `ecco_n` on the desk** | Yes, small | Trail already carries the stamp. A quiet “period vocab → [historical term] (ECCO n)” in Not followed / pass log makes the fan-out auditable without new indexes. |
| **Second intellectual index (`croqaz/vintage-v2` / EEBO+ECCO passages)** | Maybe later | Only as a **named second space** with date / genre filters, feeding typed edges (`intellectual_antecedent`, …) while Club Matches stay primary. Worth it when Club sterile fan-out is healthy *and* you have disk/GPU budget. Merging into Club nearest-neighbor would muddy Scriblerian Sense. |
| **Formal poetry corpora (Formal_Poetry_Periodized, PULPO, PoeTree)** | Later, Sound-adjacent | Useful for literary-form / cadence cousins — closer to Sound/tape kinship than Club motif Sense. Not a substitute Club index. |
| **`pre1600` genealogy space** | Later niche | Typed long-history edge (Latin–Greek / early modern antecedents). Do not auto-widen every Ask into antiquity. |
| **`book-metadata` graph** | Later | Filters and provenance for a second index — not a Sense score. |
| **Spelling normalizer on retrieve** | No | Destroys the orthographic edge vintage-words is meant to respect. |
| **Hardcoded modern→period Ask maps** | No | Already rejected; use attestation + MiniLM + blocklist. |

---

## Still not a method (on purpose)

Clustering the whole corpus by tape and then reading Sense neighbors of each cluster — human join, not an auto-topic. No “ambiguity score.” No Empson (or anyone) quoted in the UI. No single MegaIndex of Club + ECCO + poetry. No Prosodic (or CMU) as universal number auditor — only scansion-shaped proposals.

---

## How to extend this file

Dated rewrite when a quiz, desk mark, hop, ranking piece, or dataset wiring changes. Ideas that are not live stay in **Worth next** (honest triage) or **Still not a method** — not mixed into live engine tables.
