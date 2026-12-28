# TOOL_METHODS

Running capture of how ScriblerBot actually works. Not Research UI copy. Not a wishlist.

Last updated: 2026-12-27 — Synced evaluation/live Contrary modes and frozen benchmarks; canonical Contrary baseline `full26_stepBCD_20261220`. Prior: 2026-12-22 — Prose Sound hop shows the full sentence that holds a cola hit; sliding cola windows no longer reprint as separate cards. Prior: 2026-12-21 — Figures Sound@k popup removed (Prosody Evaluation stays). Prior same day: live-desk throughput + Figures header blurbs. Prior: 2026-12-19 — Live Contrary invent appends corpus anchor lines; frozen eval stays bare-term. Prior: 2026-12-18 — Two-tier Sound search (thorough cold / 2,500 hop); Paired Review marks Sound × Sense cells. Prior: 2026-12-15 — Invent contract is bare-term only (no enrich-on-miss / `with_anchors`); path-layer hops; drop named-contrast author branding.

When a method changes, rewrite the relevant section. Frozen scores and eval harnesses below are checked against `training/out/` and the current code.

---

## Under the hood
You have two flashlights, not one super-flashlight.
Sense is “what is this about?” It is the Sense SLM (gte-small) looking at meaning. On the Research desk, Ask a motif and pick similar / contrary / neither (full Greimas square — retrieve + fan). Motif gold on the Sense pad is Similar / Contrary only; the neither-band is measured in eval and dual-space, not marked as Motif identity.
Sound is “how does this line go?” Beat, rhyme, mid-line cut, run-on, a crest on a word. The dictionary (CMU) knows how words are stressed. You, on the desk, know how the verse is stressed. When those disagree, you usually keep the verse. That is the spine.
We do not mash the two flashlights into one brightness. If cadence locks while the idea sits aside, that is interesting — we label it. We do not average it into a better meaning score.

### Why separate retrieval works *together* better (the paradox)
Keeping Sense and Sound apart is what makes them valuable as a pair.
Pope: the Sound must seem an Echo to the Sense. That sentence only has force if “echo” can fail. If you fuse Sense SLM (gte-small) with CMU into one brightness, every hop looks like mild similarity and you lose the literary cases the product is built to mark:

Join	Needs two independent scores
Echo
	Sense near Ask and Sound locks — couplet that fits the motif
Irony / failed hop
	Strong Sound, weak Sense — Sound-only chiming without kinship
Bridge
	Sense A → Sound-neighbor Z → Sense B — parallel meanings associated with same sound
Sense-only / muted
	Meaning hit with no lock — still a Match

Compose at the path layer, not the score layer. Ask retrieves by Sense; cards may show Sound boxes; Explore sound fans phonetic neighbors of a held line; Echo lens tags fit / irony / bridge. We never average ranks and never treat Sound@k as Sense gold. Policy and hop types live in training/dual_space.py.
Keeping the engines separate—paired with human-verified desk gold—is also what stops Sound from collapsing into “the dictionary says these lines are alike” (the Save-mix flood failure mode), while relying on the shared Club corpus so both hops resolve inside the same archive.

### Evaluation Design & Historical Polysemy Failure Modes

• Historical Diachronic Polysemy vs. Period-Attested Synonymy: Retrieving historical concepts requires separating true period equivalents (wit, judgment, understanding for intelligence) from exact-string false friends (eighteenth-century intelligence as espionage or news in The Beggar's Opera or The Intelligencer) without penalizing lexical matches.
• Secondary-Cue Overindexing in Query Expansion: Unconstrained synonym or LLM fork expansion drifts from abstract cognitive faculties toward adjacent social person-types (shifting from mental wit to "neighbouring Wits"), inflating raw cosine similarity while displacing genuine thematic matches.
• Orthogonal Annotation of Satiric Voice: Treating Satiric inversion (such as The Dunciad's praise of Dulness or bookish blockheads) as a cross-cutting diagnostic metadata tag rather than a relevance demotion allows evaluation across both Similar and Contrary poles without corrupting live retrieval ranking.
• Foil-Level Validity vs. Passage-Level Surface Polysemy: Even when the pipeline generates a valid conceptual contrary (such as excited opposing sedate), corpus probing pulls off-sense polysemous usages ("excite attention" alongside "passionately excited"), demonstrating why foil-level human-in-the-loop filtering cannot replace passage-level cross-encoder sense disambiguation.
• Metric Separation (Cosine vs. Gold Motif Hold Rate): Because lexical distractors and social-type drift raise mean query cosine while hurting conceptual recall, retrieval evaluation reports gold motif hold rates and stratified slice metrics rather than aggregate embedding similarity.


### Contrary invent → foil_cache → verify (stabilize here)

Full-pad MRR loops are the wrong tool for invent/cache regressions. Touch these surfaces in `backend/research_graph.py`:

1. **`_contrary_invent_user` / `_llm_contrary_concepts`** — Live desk invent leads with up to three corpus `anchor_lines` after `Target term: {Ask}` so foil invention can follow the archive sense. The foil desk shows those lines. Frozen eval, gold harvest (`scripts/enrich_gold.py`), and `FOIL_CACHE_ONLY` stay **bare-term only** (`SCRIBLER_CONTRARY_ANCHOR_INVENT=0`) and restore the December 20 invention prompts and schema. Cache keys hash model + messages + options + format.
2. **`_chat` + `SCRIBLER_OLLAMA_CACHE=foil_cache.json`** — hit before Ollama preflight. `FOIL_CACHE_ONLY=1` hard-fails on miss (including **retry** invent keys, which differ from the first fork).
3. **`_vet_invented_poles` → `_verify_contrary_concepts`** — fast-seat, explain-shield, and thin-desk pad decide whether a **retry invent** (different prompt, different cache key) runs.
4. **Smoke before pad** — one Ask with `SCRIBLER_OLLAMA_CACHE` set: confirm invent (and any retry) hits cache, then verify poles. Do not re-run 26 Asks to debug a prompt hash.

See **Frozen Contrary / Sound evaluation** below for the stabilization contract.

### Deterministic Cache-Aside Evaluation
To isolate retrieval and reranking performance (MRR, MAP, NDCG@k) from LLM generation variance, our evaluation harness implements a Cache-Aside (Lazy Loading) pattern over the generative foil module. During the frozen baseline run (r1_baseline), a local LLM (Ollama, fixed at temperature=0 and OLLAMA_SEED=42) populates a persistent JSON key-value store (foil_cache.json) keyed by exact model, prompt messages, and schema parameters. The historical Row 2 run `contrary_ablation_r2_fullpool` used the full pipeline, and Row 3 `contrary_ablation_r3_ce_offline` reranked its saved candidates offline. Cache hits resolve before preflight checks. On a miss, the default harness calls Ollama and writes the response to the configured cache; `FOIL_CACHE_ONLY=1` hard-fails on a miss.

### Live-desk throughput & online–offline parity (2026-12-21)

Cold Contrary wall time is dominated by Ollama invent + line reads; non-Ollama Sense work was trimmed without changing retrieval semantics, gates, or invent prompts. Live invention defaults to `num_predict=512`; offline evaluation defaults to `num_predict=768`.

- **In-memory Sense / lexical matrices** (`backend/scriblerus_search.py`) — each corpus table’s non-null embeddings load once into a normalized float32 matrix (`_SenseTableCache`); Motif cosine scans chunk that matrix instead of re-materializing vectors from Postgres per Ask. Parallel lexical caches cover Sound text tables. Bounded query-embed and display-text caches cut repeat work on warm Asks.
- **Single structured invent + self-vet** (`backend/research_graph.py`) — live Contrary invent returns one JSON object that already carries `invent_self_vet`; Python gates (`_python_vet_self_vetted_poles`) run in-memory and skip the separate Ollama verify pass when the batch is self-vetted. `keep_alive` defaults to **15m** (`OLLAMA_KEEP_ALIVE`) so invent and the following search do not cold-load Qwen twice.
- **SHA-256 `foil_cache.json` parity** — `_contrary_ollama_cache_key` / `_chat` hash model + messages + options + format with `hashlib.sha256` over canonical JSON. Offline eval (`training/eval_pipeline.py` via `SCRIBLER_OLLAMA_CACHE`) can read a copy of the same store. Live and offline keys differ because their prompts, schemas, and generation limits differ; see **Evaluation Parity vs. Live Desk**.
- **Figures UI consolidation** (`scribler-bot/` only) — each figure modal carries one 2–3 sentence summary in the fixed header; body captions removed. The live-mix **Sound@k** Figures card was removed as slop; frozen Ridge v4 **Prosody Evaluation** stays. Ask input uses a calm teal focus ring with spellcheck/autofill chrome suppressed.

### Prosody Evaluation


###Training by Line Tape
Think of a **tape** running left to right across a poetic line. Down the tape sit parallel tracks:
1. the iambs you expected  
2. the breaks you allowed (trochee, spondee etc.)  
3. places the dictionary stomped and user kept the iamb (where the in-line rising or falling scansion overrides CMU word-based scansion) 
4. intensity (level / rise / fall, or an **arch** peaking on one word)  
5. in-line chime (assonance, consonance, internal rhyme — equal)  
6. syntax joins (caesura, enjambment)

**Poetic similarity** is: do two tapes share those tracks? Two regular couplet lines that only share “both iambic” score **zero** on unusual rhythm. Sharing a first-foot trochee, or sharing the places you refused a dictionary stomp, or sharing a run-on, *does* count.

Meter lets a line sit slightly off ordinary speech, so several spoken orders hover nearby; the beat then **narrows** which ones you hear. We do not score “how ambiguous.” We keep **boxes**: shared variation, shared spine, shared crest, shared join, carried chime, cadence-while-the-idea-pulls-aside. A box is a register you can find. Two boxes lighting together is tension.

**How Sound is taught and ordered (product rules, not a borrowed agent ontology)**
1. **Desk as teacher** — marks install a *way of hearing*, not a full generative memory of the poem. Gold is recognition / expectation for quizzes and Save-mix, not “reproduce Pope.”
2. **Several representations** — Sense and Sound stay two flashlights; compose at the path (echo / irony / bridge), never one fused brightness.
3. **Default meter fades; marked differences remain** — “both iambic” ≈ 0 on unique rhythm; substitutions, refused CMU stomps, and in-line chimes are what higher ranks should speak of.
4. **Frame then in-line** — template meter and couplet end-chime first; assonance/consonance as Pass B among that neighborhood (see above).
5. **No compact universal scansion law** — CMU / Prosodic propose; desk gold teaches *this* archive’s hearing. Automatic parsers do not overwrite the lesson.
6. **Calibrate as credit-assignment** — Save-mix tells which Sound cues earned weight on your marks; it does not claim to have measured Beauty.


### Sound Pass A / Pass B (frame, then in-line evidence)

Assonance / consonance / internal marks are **not demoted as evidence** — they are demoted as *first admission*.

| Pass | Role | What counts |
|---|---|---|
| **A — frame** | Admit neighbors | End-rhyme, distinctive phone bags / bigrams, meter tape (breaks, demotions, joins). `defer_inline=True` so mid-line chime cannot open the door. |
| **B — in-line evidence** | Re-rank survivors only | Whole-line in-line chime on Explore (`training/sound_passes.py`). Desk **span** positions on Calibrate’s in-line quiz column. |

Explore-from-line: Pass A → phonetic floor → Pass B blend (~75% frame / ~25% in-line). Calibrate Save-mix weights still describe the four families; the *order of use* (frame first, mid-line among survivors) is the method.

### Design rhetoric



**Scholarly asides (not design drivers)**




**Poetry ↔ prose Sound hop:** Verse → Verse stays on the Ridge couplet path. A Prose target, or a prose seed, uses a separate texture lane: cola windows and stress/tape gates. The structural end-rhyme slot is masked, while line-final rhyme phonemes remain in the texture features. The card highlights the winning colon and shows the full sentence that holds it. Checklist leftovers: [Sound](TODO.md#sound). **Paper / legitimacy terminology + baselines:** [Sanity/Product](TODO.md#sanityproduct) (keep **Sound@k**; map Ask→query, pad→gold judgments, hop→path label).

### Design validation (claims → this implementation)

These tests check that the code does what the design says. They are not evidence that the design is right. A passing invariant means the intended behavior is implemented. The merge ablation below compares late fusion with an early-fusion foil that the live product does not run, so its headline restates the design choice and measures no product outcome.

We do **not** attribute ARPABET mixes, Sense SLM (gte-small), or Save-mix percents to any theorist. We do claim the following product rules are *operational* here, and we keep tests so those claims hold when the code moves:

| Claim | Behavior under test | Where |
|---|---|---|
| Several representations / path-layer hops | Named hops (echo_fit, bridge_out, sense_only); strong Sound + weak Sense ≠ echo_similar | `training/test_design_invariants.py` |
| Default meter fades; differences remain | Two unmarked regular iambs → inversion 0; shared trochee beats regular peer | same + `test_sound_tape.py` |
| Frame then in-line | `defer_inline` Pass A; Pass B reorders survivors only | same + `test_sound_passes.py` |
| Desk spans as in-line gold | Span-aware partner ranking on Calibrate exam | `test_scansion.py` |

**Eval suite (report-only — does not change live Ask / Explore / Save-mix)** — `training/eval_design.py`:

| Question | Method | Headline |
|---|---|---|
| **Merge** | Late fusion (`fuse_ranks` after separate Sense/Sound ranks) vs early foil (one Sense+Sound score per candidate) | Path composition / late merge is the product claim |
| **Layers** | Leave-one-track-out on tape poetic blend (inversion, demotion, contour, syntax, inline) | Which tracks carry score on a pair (control) |
| **Order / weight** | Pass B β sensitivity (0 → live 0.25 → 0.5 → 1) among Pass A survivors | Frame-then-inline order as a result |
| **Variation control** | Essay on Criticism micro-set (ten low words / Ajax labour vs smooth control) | Author-labeled rhythm cases; layer quality control, not merge proof |

Run: `python -m pytest training/test_design_invariants.py training/test_sound_passes.py training/test_eval_design.py -q`

**Sense IR eval (pad gold)** — two runners; Sound IR stays in `training/eval_sound.py` and is never overwritten here.

| Runner | Question | Metrics | Figures |
|---|---|---|---|
| `training/eval_pipeline.py` | Does Research return marked pad passages? | Hit@k, Recall@k, Precision@k (floor), MRR, MAP; **nDCG@5/@10 only when Motif-fit ranks 1–5 exist** | `training/out/pipeline_eval/<run>/report.html` (legacy) **and** `training/out/sense_ir/<run>/figures.html` (**new**) |
| `training/eval_sense_pad.py` | Hermetic cliff: stock Sense SLM ranks **pad pool only** (no Motif inject / widen / claim bar) | Same Similar metrics + Contrary **axis/pair separation** (farthest-cosine is a weak diagnostic only) | `training/out/sense_ir/hermetic_sense_pad/figures.html` |

Embedder: **`thenlper/gte-small` (Sense SLM)**. Legacy rollback: `all-MiniLM-L6-v2` via `reembed.py rollback`. Masked LMs (MacBERTh &c.) are **MLMs**, not this Sense SLM.

- `--mode retrieval` — `search_literature` only; Similar by default. Contrary is opt-in (farthest vectors ≠ Research Contrary).
- `--mode full` — LangGraph Matches the reader sees; real Contrary test (needs Ollama when poles invent).

```
caffeinate -i python -m training.eval_pipeline --mode retrieval
caffeinate -i python -m training.eval_pipeline --mode full --sample 40
python -m training.eval_pipeline --report training/out/pipeline_eval/<run>
python -m training.eval_sense_pad
```

Canonical Contrary eval (`--mode full --relations opposite`), using a temporary cache copy:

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

`PYTHONHASHSEED=2` stabilizes the initial pole-probe ordering for **Balance**. `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` keep reranking on the local model cache, so a Hugging Face 403 or network stall does not interrupt the run.

Shared metric helpers: `training/sense_ir_metrics.py`. Figure renderer: `training/sense_ir_figures.py`. **Ablations** (standard IR term; informal “peel” retired): markers only until pad freeze — RAG pipeline story, subphases, and leave-one-out protocol in [Sense/IR](TODO.md#senseir); registry `training/sense_ablation_markers.py` (A0–A7: synonym invent · period pull · concept poles · window gen). Prefer `retrieval` / pad-pool day-to-day; sample Asks for `--mode full` (~4–5 min/Ask with Ollama).

Saved Similar retrieval result (`retrieval_similar`, all splits, n=168 queries, 1,279 marked passages): MRR 0.7294, Recall@10 0.4630, and `opposite_pole_leak=0.1135`. The full-graph Similar run `prepush_20261227_132600_similar_full` (all splits, n=168) has MRR 0.7043 and Recall@10 0.4214. Canonical full-graph Contrary results are in `full26_stepBCD_20261220` (test split, n=26).

If a change breaks an invariant, either fix the code or rewrite the rhetoric — do not brand weights after a theorist. Live features are not removed by design ablations.

---

## Two Engines: Stance on Sound vs Sense

- Sense retrieves (Sense SLM / gte-small). Sound annotates and fans phonetically (CMU + desk).
- Do not fuse Sense SLM (gte-small) with CMU. Do not average ranks. Do not treat Sound exams as Sense gold.
- The **desk is the Sound model.** Dictionary stress is a word-level proposal. Prosodic (if wired) is another proposal — see **Vs Prosodic** and **Prosodic (optional double-check)**.
- **Club Sense stays one corpus.** Diachronic HF material may change *which probe* we try next; it must not collapse EEBO/ECCO/poetry dumps into the same nearest-neighbor index as Club lines.

| Channel | Representation | Teacher | Live use |
|---|---|---|---|
| Sense | `thenlper/gte-small` (Sense SLM) in Postgres | optional Ask↔line; stock gte-small (Sense SLM) by default | `POST /scriblerus/ask` |
| Sound | CMU ARPABET + tape + desk prior | ScansionDesk links and feet | labels on Sense hits; Explore sound from a held line |

Torch is Sense SLM (gte-small) **runtime**. It is not a second literary model.

---

## Datasets
### Live — Sense corpus (Matches)

| Dataset | Where | Role |
|---|---|---|
| **Scriblerus Club corpus** | Local Postgres (`poem_nodes`, `play_nodes`, `short_general_nodes`, `chapter_prose_nodes`, …); restore from `backups/*.dump` or scrape | **The Sense retrieve space**. Sense SLM (gte-small) `embedding FLOAT[]` per row. Whose text: Pope, Club, and notes printed in the work — not later editors as final text. Volume One Gutenberg `*_intro` buckets (Johnson/Elwin life-notes under Temple of Fame / Pastorals / etc.) are **deleted from the DB** and no longer scraped; Discourse on Pastorals + verse stay. |
| **thenlper/gte-small (Sense SLM)** | HF `thenlper/gte-small` (local cache) | Stock base query + row vectors; a score-level map is applied at cosine cutoffs. It is not fine-tuned on desk JSONL. The live Contrary Row 3 improvement is a separate `training/out/contrary_embedder` plus cross-encoder that reranks only the final Contrary list; it does not replace this Sense index. |

Club scrape sources (all → Postgres; see `literary_works.py` / `run_scrapers.py`): Volume One, Moral Essays, Elwin edition of Pope's early poems, Essay on Man, Dunciad (+ Book 4 / 1743), Iliad, letters, Miscellanies, Memoirs of Scriblerus, Peri Bathous, Tale of a Tub, Battle of the Books, Mechanical Operation, Gulliver, Beggar’s Opera, Three Hours, Parnell Hermit, Gay Trivia / Shepherd’s Week. Upstream HTML: Gutenberg, Wikisource, and TCP-ECCO Michigan snapshots under `html_sources/` (Michigan re-fetch is unreliable; keep the committed snapshots).

### Live — Sound

| Dataset | Where | Role |
|---|---|---|
| **CMU Pronouncing Dictionary** | `pronouncing` (API); `cmu-pronouncing-dictionary` (ScansionDesk) | Phones, rhyme parts, dictionary stress. |
| **Pyphen `en_US`** | pkg | Syllable fallback when CMU misses a word. |
| **Active Sound round** | `training/out/active_round.json` (+ round dirs) | Ranker weights / meter-and-words prior after Calibrate → **Save mix**. Try quiz does not persist. |
| **Chicago rhyme prior** | Built from `.pgold` → `training/out/chicago_rhyme_prior.json` | End-chime *rarity* class for Sound — not couplet mix gold. Default builders: pope + dryden + swift under `data/chicago_rhyme/`. |

### Live — Ask widen (probes only; not Matches)

Club retrieve stays within the Postgres Club corpus, using gte-small (Sense SLM) vectors and lexical matches. These change **which Sense query** we try next and how the decision trail labels the edge.

| Dataset | Where | Role |
|---|---|---|
| **Hand Motif lists (hardcode)** | `_MOTIF_SYNONYMS` / `_MOTIF_ANTONYMS` in `research_graph.py` | Live **probe strings** only for a few known Motifs. Not pad gold. Not Matches. |
| **vintage-words (ECCO)** | HF `croqaz/vintage-words` → `words-v2/words-ECCO.json`; cache `data/period_vocab/` | `period_vocab` — frequency census (~18c print attestation). Primary gate: Sense SLM (gte-small) neighbors ∩ high ECCO count. **Not** a passage index. |
| **vintage-words (EEBO)** | Same HF set → `words-v2/words-EEBO.json` | Secondary boost only (earlier trajectory). Not a separate live search. |
| **Aside mine + glue blocklist** | Hit / Not-followed lines; `_WIDEN_BLOCKLIST` | `aside_motif` — short motifs from weak neighbors; never faith dumps as probes. |
| **Ollama (desk sidecar)** | Local HTTP · default model `qwen2.5:3b` (Ollama’s ~1.9 GB Q4 GGUF; override `OLLAMA_MODEL`) | Contrary pole invention **when the hand antonym list misses**; long-Ask motif compress; `period_fork` last; HUD chips (opt-in, off by default). Never writes gold or Matches. Not an 8B / unquantized / 70B desk default. |

Fetch period freqs once (gitignored JSON): `python -m training.period_vocab`. Ask-time code does **not** download (`ensure_cached(download=False)`). Without the cache, widen skips `period_vocab` and falls through to semantic neighbors / asides / forks.

Similar search also checks suggested period expressions and searches accepted terms alongside the Ask. It retains separate Ask and period-term similarity scores; period retrieval includes exact-text candidates, but its period score is recomputed semantically. Suggested words absent from ECCO are corrected only when there is one unambiguous attested single-edit or adjacent-transposition candidate. Attested and ambiguous forms are left unchanged; an unavailable ECCO cache is logged.

Gutenberg word freqs ship inside the vintage-words HF release; we **do not** load them. Passages from ECCO/EEBO/PULPO must not be dumped into the Club Sense SLM (gte-small) index.

### Offline — build / train / eval

| Dataset | Where | Role |
|---|---|---|
| **HTML scrape cache** | `html_sources/` | Ingest only. |
| **NLTK punkt** | Auto via scrapers | Sentence split at scrape time. |
| **Chicago Rhyming Poetry Corpus** | `data/chicago_rhyme/*.pgold` | Build AA end-word pairs + rarity prior. pope / addison / shakespeare / milton / byron may sit on disk; not default live prior authors. |
| **ScansionDesk bag → JSONL** | Browser `localStorage` → export `corpus.jsonl` → `training/data/<round>/` | Desk gold for Sound calibrate / quizzes. |
| **Sense pad (shared + local)** | `sense_pad.jsonl` (repo root) + `scribler-bot/public/sense_pad.jsonl` (UI default); browser overlay for local growth | Hermetic Sense@k Ask↔passage Motif gold (Similar / Contrary). Orthogonal / hard-negatives constructed in eval. Not Save-mix. |
| **Sound / Sense pair JSONL** | `training/out/` (`sound_pairs`, `sense_pairs`, axes) | Sound@k, Sense@k, cross-eval. Sense pairs stay sparse until Sense pad / Keep-gold fills them. |
| **Sense feedback log** | `training/out/sense_feedback.jsonl` | Optional Ask↔line marks from Research — persist only; do not treat as pad gold without review. |
| **cmudict + g2p_en** | Fine-tune annotate path | Phone fill on desk JSONL (training), distinct from live `pronouncing`. |
| **prosody_seed JSONL** | repo sample | Pipeline demo only. |
| **sound_corpus.jsonl** | repo root + `scribler-bot/public/sound_corpus.jsonl` (UI default), hand-marked | The author's Sound markup: the active round `sound-corpus-7` was built from 1,395 lines and 1,483 links across 7 poems (`training/out/active_round.json`). The same file also retains `input_counts` of 976 lines and 967 links; the separate `prosody/sound-gold-freeze-v1` freeze records 976 lines. The Sound desk seeds its corpus bag from it on first visit in a browser, and **Load shared corpus** adds any poems the bag lacks. Poems you marked in the browser always win. To use it for Calibrate, download the bag as `corpus.jsonl` or upload this file directly. |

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

## Sense display units (verse cards)

Ask Matches expand a verse hit to a **rhyme-period cell** (`expand_verse_rhyme_unit` in `scriblerus_search.py`): usually a couplet, then same-sound echo only while the cell is still open. A **strong stop** (`.?!` or closed-couplet `;:`) ends the span — that is what keeps Sir Plume from riding in after `perish all!`.

**Product rule — abbreviation periods are not stops.** Trailing `Mr.` / `Dr.` / `viz.` / `etc.` / `&c.` / **`cent.`** (as in Moral Essays Sir Balaam: *shower of cent. per cent.*) must not amputate the Echo card. Shared helper: `text_clean.ends_with_abbrev_period`. Used by:

| Path | Behavior |
|---|---|
| `_strong_verse_stop` | Abbrev `.` → keep growing / coalesce |
| `coalesce_verse_crumbs` | Join `…cent.` + `per cent.,` into one reading line |
| `clip_to_sentence_end` / `ensure_sentence_unit` | Skip abbrev dots when cutting prose |

Do **not** disable period-stops globally. Narrow abbrev list + crumb join is the product shape; add tokens when new false cuts appear in testing.

---

## Greimas UI (Sense axes)

The square stays in the conceptual apparatus; where it appears differs:

| Surface | Axes | Role |
|---|---|---|
| **Research Ask** | similar / contrary / **orthogonal** | Live retrieve + Greimas sort; Sound sits **on** those hits |
| **Sense pad (Motif gold)** | similar / contrary only (`opposite` in JSON) | Hermetic Ask↔passage judgments — not a third Motif checkbox |
| **Eval / dual_space / pipeline** | ~S1 / orthogonal / hard-negatives | Sense@k support tests; Sound-locked non-echo / irony / bridge |

Quality gates on the pad light for Distinct Asks + Similar + Contrary — see **Sense@k pad**. `training/pipeline.py` `SEMIOTIC_AXES`. Dual policy: `training/dual_space.py`.

---

## Two-tier Sound search

Cold **Sound Search** and a Sense-card hop are different jobs.

| Path | Trigger | Full phonetic score | Form |
|---|---|---|---|
| **Thorough** | Cold click on Sound Search | Every eligible line. No 2,500 cap. | Verse by default. Prose stays out until a Sound-sentence channel exists. |
| **Shortlist** | Sound search started from a Sense card, not Explore | 2,500 cheap-gate rows | Same form rules as typed search |
| **Hop** | **Find Sound Match** on a held line (`from_line=true`) | Verse→Verse: 2,500 shortlist, Pass A then Pass B. Prose target: cola-window texture scan | Verse card stays poem + play. **Prose** toggle searches notes / chapter prose |

The reader who opens Sound Search from the start has opted to be thorough. A second hop from a Sense card stays fast. Cold Sound Search remains verse. Cross-genre hops score a 2-clause cola window, then the desk prints the whole sentence around that window so a hit is readable as prose.

Live payload fields: `search_tier` (`thorough` \| `shortlist` \| `hop`), `examined_count`, `score_cap` (`null` when thorough, else `2500`).

## Dual hops

Live chips still use the internal ids. Paired Review marks the two binaries first; the literary names are glosses.

| Test cell | Sound | Sense of the Ask | Live / literary gloss |
|---|---|---|---|
| Sound + Sense of the Ask | locks | Similar or Contrary | `echo_fit` / `echo_contrary` |
| Sound without Sense | locks | neither, or another Motif | `ironic_sound`; `bridge_out` if another Motif is named |
| Sense without Sound | does not lock | Similar or Contrary | `sense_only` · muted Sense |
| Neither | does not lock | neither | distractor |

- `echo_fit` — cadence locks with the Ask axis  
- `echo_contrary` — opposite idea, yet sounds alike  
- `bridge_out` — idea sits aside, yet cadence locks  
- `sense_only` — meaning without any cadence locks  
- `aside_unfollowed` — Sense opened the line; the graph dropped it  

A Sense **false friend** (surface word present, period sense wrong) is a Sense diagnostic on the mark, not a fifth Sound × Sense cell. Create Data → **Paired Review** collects Ask, optional seed line, candidate, form, search tier, the two judgments, optional other Motif, and that false-friend flag. Marks stay in the browser until `paired_review.jsonl` is downloaded.  

---

## Two Sense pipes (do not confuse them)

The product has two separate Sense paths. Mixing them up makes the hand Motif lists look like “cheating the pad.”

### Pipe A — Sense pad / Sense@k (measure Motif gold)

| | |
|---|---|
| **What** | You mark Ask ↔ passage as Similar or Contrary on the Sense pad (`sense_pad.jsonl`). |
| **How scored** | Stock `thenlper/gte-small` (Sense SLM) embeds the Ask and ranks **pad passages** (plus distractors). Gold = your marks. |
| **Does not use** | `_MOTIF_ANTONYMS`, `_MOTIF_SYNONYMS`, Ollama, Motif inject, or live claim floors. |
| **Why it can score poorly** | Sense SLM may not place your Contrary passage near the Ask. That is a real retrieval failure — not a missing hardcode. |
| **CLI** | `python -m training.eval_sense_pad` · Check Sense UI (measure only). Figures → `training/out/sense_ir/hermetic_sense_pad/figures.html`. |
| **nDCG** | Blocked until Motif-fit ranks 1–5 are on the pad; Hit / Recall / P@k floor / MRR / MAP always run. |

Pad eval never reads the hand lists. A high Sense@k score means Sense SLM ranked your gold well — not that the desk hardcodes Answers.

### Pipe B — Live Research Ask (retrieve Club Matches)

| | |
|---|---|
| **What** | Ask → Sense SLM (gte-small) cosine over Club Postgres → Matches / Not followed → widen / bear-down. |
| **Matches** | Always archive lines scored to the Ask (or to a Motif **probe** then re-anchored to the Ask). |
| **Contrary probes** | Need a *query string that stands against the Ask*. Sense SLM (gte-small) does not invent literary antonyms. |
| **Probe invention order** | (1) Hand list `_MOTIF_ANTONYMS` if the Ask Motif is mapped — deterministic. (2) Else Ollama invents antithesis poles, minus Sense SLM (gte-small) neighbors (butterfly→moth blocked). (3) Probe that pole through `search_literature` with `motif_only=True`, except when the pole string contains the Ask: then the cues that do not contain the Ask are the search. Claim verse, or one prose or play sentence that holds the evidence, by the retain bar below. A paragraph is not a hold. Round-robin poles so land/thrift cannot drown substance couplets. |
| **Smallness** | Matches stay Sense SLM (gte-small) + Postgres. Ollama runs a **quantized local 3B** (`qwen2.5:3b`) only as a **narrow probe inventor** when step (1) has no answer — not a generative search engine, not gold, not chat, not an unquantized weight dump. |

Hand lists are a **bootstrap for known Club Motifs** on the live desk. They are not Sense pad answers. Unexpected Asks rely on Ollama (or stay empty / embedding-only backstop) rather than an ever-growing hardcode table.

**Ollama workflow:** `./run_api.sh` starts `ollama serve` if needed (one resident model, one request at a time), pulls `qwen2.5:3b` once (already quantized in Ollama’s library), and unloads any other resident model. It never loads weights. Override with `OLLAMA_MODEL` on a machine with more memory. Day-to-day Ask does not require `eval_contrary_poles`; that CLI is optional lab sampling. Gates: `training/test_contrary_poles.py`.

**Ask wait cue:** when invent / long-Ask compress / period-fork actually calls Ollama (not curated or session-cache), the Ask spinner preview says so — e.g. “Ollama inventing Motif poles — expect a short wait…”. Mapped Motifs stay silent on this path.

**Invent (unmapped Contrary):** still on — hand map first, else Ollama invents poles (generic + period prompts), neighbor-filter, Sense SLM (gte-small) retrieve. No Motif hardcode required for unexpected Asks. Empty invent is not cached; desk copy names the real failure (low memory / timeout / down / **Metal** / server / neighbors-only).

**Contrary quality gates (2026-11):** after invent, weak anti-paraphrase drops associative junk (`horticulture`→`fermentation`); foreign WN antonym-axis blocks off-Ask hubs (`denial` under `initiation`); phrase-foil promote rebuilds classical pairs (`leaden age`+`golden`→`golden age`, never `leaden golden`); Ask-surface contrast seats explicit `no/not/without A` lines and protects them (and Motif probes of the same couplet) through soft/CE sift so they are not parked as `motif_claim_thin`. Nested leave-one-out: `SCRIBLER_CONTRARY_ABLATION=weak_anti,foreign_axis,ask_surface` — see `TODO.md` §3.3 / `CONTRARY_GATE_ABLATIONS`.

**Known — Motif-surface polysemy (label, don’t hard-gate yet):** invent foil OK (`sedate`→`excited`) can still Motif-pull wrong uses (`excite attention` vs `passionately excited`). Soft polysemy aside incomplete; Matches/Sense pad hide asides. Tag Shadow CE / `contrary_motif_sense.jsonl` for CE FT — [Sense/IR](TODO.md#senseir) C7.

*Memory preflight.* On Apple Silicon, Metal model buffers are wired memory; a load that pushes wired memory near physical RAM freezes or reboots the Mac (an 8B Q4 needs ~4.9 GB, which an 8 GB machine with ~2.6 GB already wired cannot hold). Before an uncached chat, after checking the disk cache, `_ollama_preflight` reads the pulled model size (`/api/tags`), whether it is already resident (`/api/ps`), and wired memory (`vm_stat`). A cold load is refused with status `low_memory` unless `total − wired − model ≥ OLLAMA_MIN_HEADROOM_GB` (default 2.0). Already-resident models skip the check. The preflight never loads weights; the wait cue only shows when invent will actually run.

*Metal runner death.* `/api/tags` can look fine while `/api/chat` fails fast with “failed to create library”. Desk copy reports `metal`; recover with `./run_api.sh --restart-ollama` (quits the menu-bar app, `killall ollama`, restarts `serve`). Startup does not probe chat, because a chat probe loads weights.

*Budget.* Contrary concept invent / verify: defaults `num_ctx` 3072 and 60 s timeout (`OLLAMA_CONCEPT_*`). Live invention uses `OLLAMA_CONTRARY_INVENT_NUM_PREDICT` (default 512); offline evaluation invention uses `OLLAMA_CONCEPT_NUM_PREDICT` (default 768, minimum 512). Period forks stay smaller/faster. One chat at a time (`_ollama_chat_lock`), `keep_alive` so retries do not cold-load twice. Live Ollama tests are opt-in (`SCRIBLER_LIVE_OLLAMA=1`) so plain `pytest` never loads weights.

*Opposing concepts (structured).* Unmapped live Contrary invent receives up to three corpus anchor lines that establish the target's archive sense. Offline evaluation invents from the bare target. Then Qwen answers a JSON schema (Ollama `format`): per concept the target quality it opposes (`sense`), the `concept`, `relation` (antonym / contrary / complementary / thematic), a short `rationale`, and 2–5 `cues`. `_parse_contrary_concepts` validates and dedupes (stem), drops target restatements and non-word strings; malformed output → status `malformed` (one retry, then honest desk copy). Then the Sense SLM (gte-small) neighbor filter, then one batched Qwen **kind check** (`_verify_contrary_concepts`), before any line search: drops same-kind candidates when another pole survives, prunes cues, and converts a later sense to the period word (`later_sense` / `period_term`) or drops it when no period word exists. The later word is not searched, including as a neighbor pole. Credit is the period word for a coin/paper opposition; plastic-as-material is not. Sense SLM (gte-small) neighbors (butterfly→moth) are not search poles and are not follow paths, even when another pole survives, and even if the kind check would have labelled moth an antonym. If every named pole is a Sense SLM (gte-small) neighbor, invent status is `neighbors_only` and those names are not searched. Sense SLM (gte-small) cannot tell neighbors from true antonyms in the same cosine band (dragonfly↔butterfly 0.61, war↔peace 0.61). The neighbor **word-bank** block is the first gate; invented names like `dragonfly` are often absent from that bank. After verification, `_prune_unverified_ask_neighbor_poles` drops poles that verification marked `same_kind` (except morphological contraries) and removes duplicate stems. It does not drop poles solely for Ask↔pole cosine, although `_CONTRARY_UNVERIFIED_POLE_MAX` (0.44) remains defined for the neighbor-band helper. Hand-list pairs such as war/peace do not go through this prune. If verification returns no verdicts because of a timeout, parse error, or empty response, the unverified poles in that batch are dropped.

*Passage evidence tiers.* Each concept retrieves through the existing Sense SLM (gte-small) + lexical path; one item per passage, every retrieving concept on `contrary_concepts`. `_evaluate_contrary_hit` quotes words from the passage: **strong** = the concept's own word (or a close inflection — adverbial "still" is not "stillness"); **plausible** = ≥2 model-suggested cue words (interpretive); **semantic** = a line the neighborhood reading kept (`contrary_read`), even with none of the opposing word; **association** = concept-near by cosine, ≤1 cue, or only the target's own word ("time flies"); **dense** = embedding-only Ask-cosine ≤ −0.14 with no concept evidence (still claimable, labelled unvalidated). Rank: strong > plausible = semantic > dense > association. The desk `Ask` score is adjustable through the UI (cosine to the Ask); concept cosine shows separately as `concept`.

*When the pole contains the Ask (keep).* Stem buckets miss this (`chromatic` → `chromat`, `monochromatic` → `monochr`), so `_pole_repeats_ask` is a substring check on an Ask word of length ≥ 5. Three rules, one retain path:

1. `_contrary_queries_for_pole` — that pole string is not a search. Up to four of its cues that do not themselves contain the Ask are the search. Ordinary poles still search the pole, not the cues.
2. `_poles_in_ask_sense` — drop a far pole (cosine < 0.32) only when another pole both repeats the Ask and has cosine ≥ 0.55. Prefix negations of the Ask do not serve as such anchors. No such anchor, and every pole stays (permanence vs butterfly is 0.29 and must stay).
3. `_read_contrary_lines` — up to two Ollama readings, eight lines each. Pole-word lines go first, round-robin across poles, so one pole cannot fill the window. JSON `{"keep":[ints]}`. A keep sets `contrary_read` and `_hit_contrary_claim_worthy` returns true. That is the retain bar. Empty invent and a failed read stamp nothing.

*Chromatic desk, 2026-10-15 — this is the result to keep.* Before these three rules the desk was 0 matches (mean Ask 0.29, bar ≤ −0.14): Sense SLM (gte-small)'s Chromatic vector is color, monochromatic is ~0.77 because it contains the word, and diatonic at ~0.25 is another sense, not a measured contrary. After: 3 matches, 43 not followed, mean Ask 0.27.

The hold this path is for is the black-and-white one:

> If white and black blend, soften, or unite / A thousand ways, is there no black or white?

Essay on Man, Epistle II. Ask 0.32. Desk: Interpretive contrary · opposes via “monochromatic” · cue words “white”, “black” · concept 1.00. Both cues are in the line. That is the perfect Contrary of this Ask.

The same cue search also held two black-only lines (Rape of the Lock, “black omens”, Ask 0.27, semantic “other value”; Trivia, “black youth”, Ask 0.21, same copy). Those are the overfit on the single cue “black”. The one-color line (speckled, and the white — one option, not a black-and-white picture) was not in the reading window, so it was not kept. Do not hardcode it, and do not add a second show path to force it.

*Reinvent until the desk has three holds.* The desk does not close while another Ollama antonym round is still in process or still possible for this search. If an Ollama invent (not a hand list, not poles the session forced) has fewer than three evidenced lines, those pole names are marked exhausted, the cache entry is dropped, and invent runs again with those names forbidden. Offline evaluation allows up to two reinvention rounds; the live desk sets this reinvention budget to zero and uses its separate empty-desk recovery pass. A repeated set of forbidden names still consumes a round. A low Ask cosine alone does not count and does not close the desk. One kept line — the Iliad clay couplet — does not end it either. Ollama abort, a hand list, or poles the session forced are the cases where another round is not possible. Empty after the budget is the answer.

*Verb and noun are both searched.* When the target is both a part of speech (collapse the act, and a collapse), invent returns one antonym for each and both are retrieved. Neither sense is dropped to make room for a side trait. Ask cosine and the evidence rank sort the lines. A word for the target's own condition is still the same kind. Sense antonyms come from `senses` / `direct_antonym` (`via: direct`). Compared `poles` stay characteristics even if the model stamps `pos: noun` — that stamp must not promote an incidental word (bustle, dull, idle) into a one-word antonym of the Ask. `opposite_of` that only echoes the Ask is the model pasting the target back; that pole is dropped, not searched. A contrast has to name the trait it reverses (`quality` / `sense`). One word holds only when verify marks `one_word_ok` on a real verb or noun sense whose opposite is not the Ask pasted back.

*Characteristic inversion is a combination.* When there is no direct antonym, the target is inverted by a representation that combines several reversed characteristics, not by one incidental word. A characteristic keep needs two quoted evidence words, or two tagged poles that both fire in the line. One pole word above −0.14 is still not a hold.

*One pole word above −0.14 is not a hold.* `_hit_contrary_claim_worthy` requires two quoted evidence words in that band. The coins desk of “abundant”, “plastic”, and “common” (each evidence word only itself, concept 1.00) is that failure: the word is in another sense. “Common” from “common currency” does not clear. “White” and “black” in the same line do. A keep from the line reading can still hold a line that contains the opposing word, including “Blest paper-credit!” or the Curll sentence that barters faith for lucre. A keep of a line with none of that word does not hold: the Iliad reprisal couplet, the Dunciad tongue couplet, and the Criticism stanza are not contraries of coins. The reading window is only lines retrieved for a pole, best verse of each pole first, and it does not pad itself with Similar neighbors of the Ask. The keep does not rescue a different word on the same stem (“bulls” is not “bullion”), a line that only quotes same-kind neighbors of the Ask (penny against pound is still coins), or one word of a phrase pole (“moderns” is not “modern currency”). Same-kind stems are measured at retrieve and again when a keep is applied. They do not count unless the pole itself contains the Ask. The Pathetic/mechanical sentence is one evidence word (“mechanical”) at Ask 0.24, so this cut does not hold it unless the reading keeps it and the word is in the line.

*Prior behavior, if a later change must undo this.* Delete the `contrary_read` early return in `_hit_contrary_claim_worthy`, stop substituting cues in `_contrary_queries_for_pole`, and stop the far-pole drop in `_poles_in_ask_sense`. The empty Chromatic desk comes back, including the loss of the Essay on Man couplet. Do not do that to chase the speckled line. Gates: `training/test_contrary_concepts.py`.

---

## Create Data

Four tabs in the Create Data workspace (`UIContainer`): **Sound desk**, **Sense pad**, **Prosody Review**, and **Paired Review**. Separate bags, separate files — never fuse.

### Sound desk (ScansionDesk)

**Line facts:** expected meter, feet (rhythmic and metric inversions), enjambment (run-on), caesura, feminine ending, **Intensity** (level / rising / falling; split at a caesura; **arch** = click a word so the line rises to it then falls). Intensity is not intended as a second stress mark.

**Sound links:** end-rhyme family; in-line family (internal / assonance / consonance, equal). Figures optional.

Run-on and caesura do **not** enter the couplet-partner quiz. They **do** sit on the tape (syntax track).

Export: `corpus.jsonl` → Calibrate Sound → Try quiz → Save mix.

### Sense pad (SensePad)

**What it is:** you judge **Ask + pasted passage** pairs (**Similar / Contrary** only). Not a poem importer. Hard negatives for Sense@k are constructed in eval — not a pad marking axis. UI **Build Motif pairs** queues Asks that still need the other pole (same Ask → Similar + Contrary) so axis checks have something to score.

**Durable gold — no redo:** the scientific unit is **Ask + axis + passage + optional Club `source`**. A future import may attach Sound marks by normalized text plus stable source/ID, without re-marking Sense. No per-row train/test, bridge-word, or private-note UI — those were ML/scratch jargon. If eval needs a holdout, the **system** chooses Asks after the fact.

**Club vs general:** pick Club work from the list (`peri_bathous`, …) for stable keys. Outside-Club text is a general judgment tool only.

**Misread corrected:** “ironic / earnest × work / play” was an illustration of **different Asks**, **not** a metadata grid.

| Layer | Where | Role |
|---|---|---|
| Examples bag | browser + download | Personal gold until you promote a file |
| Shared file | `sense_pad.jsonl` / `public/` | Optional team baseline when someone commits one |

Does **not** write Sound `corpus.jsonl` or Save-mix. Keep Sound and Sense bags separate; a future exact-text attachment is only a data-contract proposal (see `TODO.md`).

---

## Sound scoring

`phonetic_similarity` still has end-rhyme, in-line equal-mean, shared phones, unique rhythm (shared *unusual* foot only).

**Spondee rule:** a spondee you marked is a spondee; a CMU spondee you balanced to the meter stays the meter. Live predictor = template, then a CMU disagreement only where this form marks that type at that place.

**Tape** (`training/sound_tape.py`): `line_tape` / `tape_overlap` / `poetic_similarity`. Explore-from-a-line blends **70% phonetic + 30% tape** when tape is non-zero. Ask Sense **order does not change**; boxes may appear on the card.

**Explore Sound UI (product):** one ranked neighbor list — hop chip + label on each card. Do **not** also print a citation strip of the same lines (that was doubled Iliad/Venus rows). Axis checkboxes filter that list. Tape boxes that fire on ≥ half the current neighbors are **suppressed** (e.g. “Beat vs dictionary” / shared spine) — a label on every card describes the set, not the hit.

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
5. **Prosody features** — can end-rhyme / in-line / desk meter *rank* a marked partner? UI copy: frame cues first; in-line among survivors. In-line uses **desk syllable spans** (1-based `position` + optional `sound` hint); whole-line phone bags only if spans are missing. Explore Sound uses Pass A (`defer_inline`) then Pass B whole-line in-line re-rank among survivors.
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
| `research_graph.py` Sense scores / claim bar / typed widen | Different channel (Sense SLM / gte-small, ECCO attestation). |
| `scriblerus_sound.py` Explore-from-line ranker / Save-mix apply | Prosodic is not a Club neighbor index; auto-applying it as ranker is how Explore got flooded. |
| `training/sound_ranker.py` / `training/out/active_round.json` | Ranker is taught by desk links; Prosodic must not become Save-mix weights. |
| `training/sound_tape.py` box labels | Tape tracks are desk-taught; Prosodic has no intensity arch / shared-variation gold. |
| Sense feedback / Sense SLM re-embed | Out of scope. |

**Pattern:** one Prosodic baseline next to CMU in Calibrate / Try quiz / desk proposal UI. Leave Ask Sense order and Sound@k alone.

---

## Torch / what is not trained

gte-small (Sense SLM) is not fine-tuned on desk JSONL. Sound ranker is not a joint Sense+Sound net. Audio soft layer stays off. Prosodic is not trained on desk JSONL and is not a live Research dependency until explicitly wired as above.

---

## Research Ask (graph)

`research_graph.py`: Sense SLM (gte-small) search → cards. Sound revises the list (couplet/triplet bind, cadence lock, tape boxes). It does not become the Sense score.

### Claim bar and sterile Asks

- Matches need an exact lexical claim or Ask-cosine ≥ `RESEARCH_MIN_SIM` (0.40). Range floor is lower so weak neighbors can feed asides / Not followed.
- **Tune popout** (search row, closed until opened). Similar bar 0.25–0.70, default 0.40. The bar is a floor: a line at 0.99 still clears 0.40 or 0.70. Contrary bar 0.00–0.40, shown as how far below zero a line must sit, default 0.14 (cosine −0.14). Max results 4–80, default **no max**. With no max, Similar shows every claim-worthy line in the ranked neighborhood (`UNCAPPED_FETCH` = 80); Contrary shows 12 passages live or 7 in offline evaluation. A set max cuts the list after the claim. Exact wording still counts below the Similar bar. A contrary line kept by two cue words, or by the line reading, stays kept; the contrary slider moves only the embedding-only holds. Orthogonal ignores both bars. The popout does not retune Sense SLM (gte-small) and does not rewrite stored vectors. Gates: `training/test_ask_bars.py`.
- **Name-echo ≠ Sense.** If Sound `name_echo_score` is high and lexical token score is not, park as `name_echo_not_motif` (live scores — no word lists). Sense SLM (gte-small) surface leakage must not paint Matches.
- **Matches require a claim.** No below-claim soft-fill into Matches. Sterile widen must not replace a stronger Ask-cosine neighbor with a weaker probe hold (`sterile_ask_keep`; reject possessive crumbs like `Tow'r's` as probes).
- Contrary Motif poles: **curated `_MOTIF_ANTONYMS` first** (deterministic); **Ollama only when the map misses** (`_discover_contrary_poles` − Sense SLM (gte-small) neighbors). Smallness claim: Sense SLM (gte-small) Matches spine; quantized `qwen2.5:3b` invents probes only for unexpected Asks, behind a memory preflight, and reads the neighborhood once when a pole contains the Ask (`contrary_read`). Probe poles with `search_literature(..., motif_only=True)`, or the pole's cues when the pole string contains the Ask. **Sentence-shaped claim** (verse, or one prose/play sentence; a paragraph is clipped to the sentence that holds the evidence). A line claims on Ask-cosine ≤ `RESEARCH_MAX_SIM_OPPOSITE` (−0.14), on `contrary_read`, or on strong/plausible evidence that quotes at least two words from the line. One pole word above that ceiling is not a hold. Holds capped (`RESEARCH_ANTITHESIS_HOLD_MAX`). Session-cached. The Chromatic keep is the Essay on Man black-and-white couplet — see **When the pole contains the Ask**. Gates: `training/test_contrary_poles.py`, `training/test_contrary_concepts.py`. Pad Motif pairs remain eval gold. No soft-fill Matches on the contrary axis. Volume One editor length gate is **ingest-only**.
- Modern sterile Asks (no Club claim) get a short **probe fan-out** budget (`STERILE_FANOUT_MAX`). A strong *probe* hold can keep Ask-proximity lines (`PROBE_HOLD_ASK_FLOOR` = 0.38) without rewriting Sense % to the probe cosine. Period forks: invent+verify (Ollama), lexical lines that **name** the cue, Ask % stays Ask-cosine (Motif-window unswamp on the cue sentence). Dilute period seats (Ask under claim) are **capped** (`PERIOD_ONLY_MATCH_CAP` = 5), preferring sentence Motif fit then Ask — not cue density. Exact under claim does **not** get the +1.0 sort tier. Light **cue-stripped Ask**: re-score Ask on the sentence with the period cue word removed (`ask_sans_cue`); if removing the cue collapses Ask below half the full-sentence score, park (social-type “Wits” vs faculty Motif). Negative sentence Ask parks. A far probe word (scourge for Fascism) does not qualify. Detail: `TODO.md` → Similar desk gates.
- Do not replace fan-out with a closed modern→android synonym table. **Curated Club poles** (`curated_motif`) and book-derived motif lattices are fan-out *bait* (see **Sense ranking**); neighbor + attestation + blocklist still run.

### Typed widen (Phase 1 live)

Priority for the next Sense query (`_next_sense_query` / sterile refresh):

1. **`curated_motif`** — hand `_MOTIF_SYNONYMS` (live probe bait, not pad gold)
2. **`dnb_alias`** — offline DNB entity/title aliases (`_dnb_alias_queries`). Empty for many person Asks is OK — not a break.
3. **`period_spelling`** — ECCO words for a one-word Ask of at least 6 characters. For a sterile modern Ask, same-family ECCO words within edit distance 4 are tried first. Other ECCO words within edit distance 3 are kept when the word cosine is ≥ `PERIOD_FORK_WORD_MIN` (0.32). **Always tried even when Motif exact is already held** (`bolingbroke`→`bolinbroke`). Motif-held STOP skips slow `period_fork` invent afterward — not spelling. A high-cosine neighbor that merely occurs in ECCO (`limit` for `convergence`) is not the historical spelling.
4. **`period_fork`** — Ollama period words (only when Motif has not claimed Matches; Motif-held STOP avoids minutes of invent). Same word-cosine gate; empty reply is not cached.
5. **`period_vocab`** — neighbors in the word bank ∩ ECCO attestation (`training/period_vocab.py`), then `_widen_query_ok(..., semantic=True)` + glue blocklist. The bank is the model's whole vocabulary (about 20,000 words) plus every ECCO word the model has no token for, embedded once on the first Ask that needs it. **The vectors are cached on disk** (`_load_word_vecs`) in `.hf_cache/word_bank_<hash>.pt`, about 90 MB and git-ignored.
6. **`semantic_neighbor`** — Sense SLM (gte-small) vocab neighbors without period gate
7. **`aside_motif`** — short motifs mined from Not followed / range-floor hits

Decision trail / widen notes stamp `relation` and optional `ecco_n`. Spelling is **not** normalized before retrieve (orthography is signal). Live Matches still paint from Club Postgres only.

---

## Sense ranking: what flat IR flattens (and what would be valid)

This section is the honest brief against treating Sense like a search-engine leaderboard. It is **live method talk**, not a shipped re-ranker.

### What the product does today (Sense)

1. Embed the Ask with stock thenlper/gte-small (Sense SLM).
2. Cosine against Club row embeddings; sort by Greimas axis (similar = high; contrary = low; orthogonal ≈ |sim|→0).
3. **Claim bar** gates Matches (exact / synonym-exact / Ask-cosine ≥ 0.40; contrary Motif-pole or Ask-cosine ≤ −0.14; sterile probes with Ask floor).
4. **Widen / bear-down / need-focus** change the *next Sense query* or dig into a held line — path machinery, not a second relevance model.
5. Sound may **label** hits (echo / irony / bridge); it does **not** rewrite Sense %.

Desk feedback today: **Not a match** and ↑↓ append to `training/out/sense_feedback.jsonl` and can chart in Figures. That log **persists**. Nothing **learns** from it into the next Ask (no re-ranker, no Sense SLM (gte-small) fine-tune). “Keep as Sense gold” exists in the API more than in the UI. Sound already has real gold + train/test; Sense almost does not (`sense_pairs.jsonl` often empty).

### The cheat-sheet fantasy (why it feels broken)

A natural IR wish: *“Here are the ten best Club lines for `robot`, in order — learn that.”*

That wish **badly flattens** Club Sense for three reasons:

1. **No UI / no contract for ranked teaching.** You cannot hand the system a total order *d₁ ≻ … ≻ d₁₀* for an Ask. You get dismissals and local rank nudges — scraps, not a neighborhood.
2. **No transfer.** Even a perfect top-10 for `robot` does not help the next user Ask `puppies` (or `pride`, or `dulness`). Flat cosine + per-query gold only teaches *that* query (or near paraphrases). The next motif is another point in the space. Ranking gold is a **cheat sheet that expires at the next Ask**, not a way of reading the archive.
3. **Wrong unit of literary Sense.** For a modern sterile Ask such as `robot`, the interesting Club move is often not “highest cosine to the modern token,” but a **fan-out into period argument** — e.g. Pope’s *machinery* as genre apparatus / complex making, *automaton* / *engine* / *mechanic* as Club poles. Sense SLM (gte-small) may score those lines ~0.28 to `robot` (whole-line embed vs short modern Ask). That soft score is **encoder shallowness**, not proof the reading is wrong. Collapsing the Ask to the first thin synonym frame (e.g. sci‑fi “android bodies”) and then denying asides that do not fit that frame is **bad reading and bad agent design**.

So: you cannot say “here are the ten ranked answers for robot” in a way that teaches Sense; and if you could, it would not help `puppies`. The instrument’s bet — two engines, Greimas axes, typed widen, late hops — is the alternative to that cheat sheet.

### What Sound got right that Sense has not (yet)

| | Sound | Sense today |
|---|---|---|
| Teacher | ScansionDesk links / feet / spans | Almost no Ask↔line gold; feedback log unused by rank |
| Rank meaning | Pass A frame → Pass B in-line among survivors; Save-mix credit-assignment | One cosine list + claim bar |
| Eval | Sound@k / MRR on desk pairs; poem holdout | `eval_sense` = plumbing smoke (coverage, self-cosine, motif probes) — not human Sense@k |
| Transfer | Tape tracks / Pass A·B are *procedures* that apply to new lines | Per-Ask cosine does not transfer |

Sound ranks **cues that generalize** (shared unusual foot, end-chime family). Sense currently ranks **proximity to one string**.

### Proposed valid Sense “ranking” (path-first — not a fused score)

Do **not** replace Sense SLM (gte-small) with “average Sense+Sound.” Do **not** fine-tune Sense SLM (gte-small) on ten robot lines. Rank and display Sense as a **small stack of named layers**, analogous to Sound Pass A/B:

| Layer | Role | What earns a place | Desk show |
|---|---|---|---|
| **S0 — Admit** | Candidate pool | Club retrieve under current Ask *or* active widen probe; range floor feeds Not followed | Pool / aside counts |
| **S1 — Claim** | May enter Matches | Exact Ask token; **curated period motif form** on the line; or Ask-cosine ≥ claim bar; contrary: strong Ask-neg *or* antithesis-probe claim | `exact · machine` / `probe · machinery` / `Ask 0.62` — never lie “Meaning matches” on weak cosine alone |
| **S2 — Axis fit** | Greimas order *within* claimed set | Similar / contrary / orthogonal as now — but only among S1 survivors | Axis chip |
| **S3 — Path / fan-out** | How we got here | Typed widen stamp (`curated_motif`, `period_vocab`, `aside_motif`, …); optional **fan-out note** from a Sense pad (“robot → machinery as genre apparatus”) | Quiet trail: `period · machinery` |
| **S4 — Sound on Sense** | Label only | Echo / irony / bridge / muted — **does not reorder Sense %** | Hop chip |

**Order of use (Sense Pass A then B, metaphorically):**

1. **Frame Sense (admit + claim)** — Can this line enter Club Sense for *this* Ask without pretending cosine said so? Lexical / period-motif claim and honest probe holds beat soft near-zero noise.
2. **Axis among survivors** — Greimas sorts the claimed set; it does not promote below-claim junk to look like antithesis or kinship.
3. **Fan-out as method** — Sterile modern Asks *must* try period probes mined from near-floor asides (e.g. *machinery* at 0.28) and curated Club poles — not only HF neighbors of the modern word. Bear-down digs a held line; it cannot invent a claim from an empty Matches list.
4. **Compose with Sound at the path** — After Sense claim, Sound labels the join. No fused brightness.

That is a **valid ranking story**: rank *stages of reading*, then order within a stage. It generalizes to `puppies` the same way Sound Pass A/B generalizes to a new couplet — by procedure, not by memorizing another top-10.

### Sense@k pad (eval gold — hermetic)

**Live UI:** Create Data → **Sense pad** (`scribler-bot/app/components/SensePad.tsx`). Motif gold is Greimas **Similar / Contrary** only. **Orthogonal / Neither** stays on Research retrieve + eval hard-negatives / dual-space ~S1 — not a pad mark. Does **not** write Sound `corpus.jsonl` or Save-mix.

**Shared file (default) + local growth:**

| Layer | Path | Role |
|---|---|---|
| Shared baseline | `sense_pad.jsonl` (repo root) + `scribler-bot/public/sense_pad.jsonl` (UI fetch) | Product pad authors commit back |
| Local overlay | browser `localStorage` | Research marks grow here until download + replace shared |

Pad loads shared first, merges local on top (local wins on id). Deploy/sync later — interface is ready to grow out from research origin without a server write path.

Each gold row: Ask + Similar/Contrary + passage + unit + `split` (train|dev|test) + optional note / Club source. Orthogonal is not pad gold.

**Progress tiers (UI raises the bar when you clear one):**

| Tier | Distinct Asks | Similar / Contrary | Role |
|---|---|---|---|
| **Pilot** | 25 | 15 / 15 | Smoke the pad + first Sense@k — **not** peer review |
| **Workshop / demo** | 60 | 40 / 40 | Method sketch / talk |
| **Paper-facing** | 120 | 80 / 80 | Minimum serious Sense@k + Sense SLM (gte-small) ablations; hold out Asks in **eval code** |

25 was never “enough for a paper.” For an SLM / Sense retrieval claim, plan on the **paper** tier (and ideally more golds per Ask, multiple Club works, reported CIs).

- **Hermetic:** closed-book pad-pool cosine with Ask holdout — no Motif inject, widen, period invent, or claim-bar tuning on the held-out Asks.
- **Metrics (Similar):** Hit@5/@10, Recall@k, Precision@k (floor), MRR, MAP; nDCG@5/@10 when Motif-fit ranks exist. **Contrary headline:** axis / pair separation (not farthest cosine). Hard-neg strata are **constructed** (mid-cosine &c.), not pad Neither marks. Report-only.
- **Live runner:** `python -m training.eval_sense_pad` or Research nav → **Check Sense**. API `POST /scriblerus/sense/pad-eval`. Pipeline IR: `python -m training.eval_pipeline`. Smoke coverage: `training/eval_sense.py`. **Sound@k** remains `training/eval_sound.py` — separate figures and metrics.
- **Sense IR figures:** `training/out/sense_ir/<run>/figures.html` (new). Do not confuse with Sound quiz / Calibrate charts.
- **Do not** let Research “Not a match” alone define gold.
- **Ablations** (synonym invent · period pull ECCO/DNB · conceptual poles · window gen sentence/verse; irony future): [Sense/IR](TODO.md#senseir) §3 names subphases (verify, evidence tiers, rhyme-cell quirks) without multiplying the Ollama matrix; leave-one-out vs full desk. Inert `ABLATION:` comments in `research_graph.py` / `scriblerus_search.py` + `training/sense_ablation_markers.py`. **Not wired** while Contraries are marked.

**Remaining product needs:** [Sanity/Product](TODO.md#sanityproduct) — explicit form diagnostics, a separately evaluated sentence-Sound experiment, exact-text reuse, and the prohibition against changing Sense or Contrary behavior through prosody work.

### Book-scale training detail vs Sense SLM (gte-small) fine-tune

Author expertise (e.g. a book on Pope and Swift) is high-value **if** it enters as **method and lattices**, not as a small ranked cheat sheet:

| Contribute | Use | Avoid |
|---|---|---|
| Motif lattices / reading bridges (modern Ask → Club poles; contrary poles) | Sense pad gold; Methods examples; Research fan-out | “Robot = android”; one gloss that vetoes asides |
| Exemplary Ask↔line sets (Similar / Contrary) | Frozen Sense@k test/dev | Tuning live claim bar on the test set |
| Sterile/modern case studies (`robot` → machinery as genre apparatus) | Pad rows + widen audits | Fine-tuning Sense SLM (gte-small) on &lt;100 pairs |
| Contrary exemplars that cosine fails; hard negatives | Antithesis-probe design; constructed Sense@k negatives | Pretending mid/near-zero cosine *is* Motif gold |

**Fine-tune the base Sense SLM (gte-small)?** The live system already uses learned Contrary reranking, but it has **not** replaced the base gte-small Sense encoder or Postgres vectors:

- **Live Row 3, tuned:** `training/out/contrary_embedder` is a fine-tuned bi-encoder; the repaired Contrary cross-encoder adds a second post-graph score. They score only the completed Contrary candidate list, after which gate penalties reorder lines and, in offline evaluation, may remove relaxed-gate lines.
- **Still stock, calibrated:** the gte-small base model behind general Sense retrieval and stored archive vectors is not fine-tuned on desk JSONL. `embed_calibration.json` maps its scores without changing its model weights.

A future base-encoder fine-tune requires large, diverse Ask↔line supervision and a held-out test pad — thousands of varied motifs, not a snap fit to one chapter's examples. Until then, stock/calibrated gte-small remains the Sense index; path-first ranking, Sense@k, and the protected Row 3 rerankers remain separate mechanisms.

**Credits priority (honest):** Sense@k pad + claim/label honesty + sterile aside→probe mining + book lattices into `curated_motif` / pad notes — **not** feedback→re-ranker vaporware and **not** fine-tune-from-ten-lines.

### Labels and UI honesty (Sense cards)

When a line is held by motif exact or probe, the desk should say so (`exact · machinery`, `probe · automaton`). Echo must not say “Meaning matches” when Ask-cosine is weak unless a motif claim held the line. Otherwise the UI ratifies the flat-IR fantasy the path layer was built to refuse.

---

## Putting this build on the site

The UI and API must both be running **this code**. Old API + new UI will omit boxes; old UI + new API will still rank from-line with the tape but you will not see the labels.

1. **API** (repo root, venv on): restart `uvicorn main:app --reload` (or `./run_api.sh`). `training/sound_tape.py`, `scriblerus_sound.py`, `training/dual_space.py`, and `training/period_vocab.py` load as used.
2. **Period vocab cache** (once per machine): `python -m training.period_vocab` so sterile widen can use ECCO attestation.
3. **Frontend:** `cd scribler-bot && npm run dev` (port 3000). Hard-refresh if Intensity/arch or Calibrate copy looks stale. Build stamp on Calibrate: `0.3.5-sound-tape`.
4. **Desk gold into live Sound:** Create Data → **Sound desk** → export `corpus.jsonl` → Calibrate → **Try quiz** (read the “Shared variation” exam) → **Save mix** if you want this file’s prior and ranker in Research. Until Save, Research still uses the previous round.
5. **Sense@k pad (eval, not live rank):** Create Data → **Sense pad** → mark Similar / Contrary Motif golds → watch quality gates → **Download `sense_pad.jsonl`** and commit to repo root + `scribler-bot/public/` when promoting shared. Local overlay grows without deploy. Orthogonal / Neither is Research + eval, not a pad mark. Does not change Ask ranking until a separate hermetic eval consumes the file.
5b. **Paired Review:** Create Data → **Paired Review** → mark Sound lock and Sense of the Ask on a candidate → **Download `paired_review.jsonl`**. Does not write Sound gold or the Sense pad.
6. **See the tape working:** Research Ask as usual (Sense order unchanged). Cards may show a gold line of box labels. **Explore sound** on a verse card ranks neighbors with phonetic + tape; `#n` is still Sound, not Sense. `tape 0.xx` in the small score row is the overlap.
7. **Intensity arch** is already on the desk (Intensity mode, click a word). Mark it if you want crests in the JSONL; the scanner reads contour when present. It does not need a re-scrape.
8. Do not re-embed Sense SLM (gte-small). Do not treat the new quiz as a couplet score. Do not ingest EEBO/ECCO passages into Club Sense. Do not treat Sense pad rows as Save-mix or Sense SLM (gte-small) fine-tune fuel.

---

## Worth next (from the diachronic plan — only if they earn keep)

Phase 1 (freqs as probe evidence) is done. Phase 2 candidates are **separate retrieve spaces**, never a dump into Club Sense SLM (gte-small).

| Idea | Worth doing? | Why |
|---|---|---|
| **Prosodic as quiz / OOV / desk proposal** | Yes, when you have bandwidth | Second automatic scansion opinion — see **Prosodic (optional double-check)**. Not a Sense auditor; not Save-mix gold. |
| **Corpus heal: soft hyphens + Dunciad crumbs** | Live helper | `python -m training.heal_corpus --all` then `python backfill_embeddings.py`. ASCII `Foun\|dation` → `Foundation` in `text_clean`; Dunciad HTML-wrap shards merge / index blobs drop. Not a full rescrape. |
| **Deploy hygiene for `period_vocab`** | Yes, soon | Without `data/period_vocab/`, the new edge is silent. Document / script fetch beside API bring-up; optional one-shot fetch on first sterile Ask is fine, but keep Ask free of hard network dependency. |
| **Surface `relation` / `ecco_n` on the desk** | Yes, small | Trail already carries the stamp. A quiet “period vocab → [historical term] (ECCO n)” in Not followed / pass log makes the fan-out auditable without new indexes. |
| **Second intellectual index (`croqaz/vintage-v2` / EEBO+ECCO passages)** | Maybe later | Only as a **named second space** with date / genre filters, feeding typed edges (`intellectual_antecedent`, …) while Club Matches stay primary. Worth it when Club sterile fan-out is healthy *and* you have disk/GPU budget. Merging into Club nearest-neighbor would muddy Scriblerian Sense. |
| **Formal poetry corpora (Formal_Poetry_Periodized, PULPO, PoeTree)** | Later, Sound-adjacent | Useful for literary-form / cadence neighbors — closer to Sound/tape kinship than Club motif Sense. Not a substitute Club index. |
| **`pre1600` genealogy space** | Later niche | Typed long-history edge (Latin–Greek / early modern antecedents). Do not auto-widen every Ask into antiquity. |
| **`book-metadata` graph** | Later | Filters and provenance for a second index — not a Sense score. |
| **Spelling normalizer on retrieve** | No | Destroys the orthographic edge vintage-words is meant to respect. |
| **Sense@k hermetic pad + path-first Sense layers** | Pad gold live; Sense@k scaffold | `python -m training.eval_sense_pad` on frozen `sense_pad.jsonl` (Ask holdout, pad-pool cosine). Next: full base Sense-encoder run + Club-retrieve ablate + validate existing path labels. No live fine-tune of the **base** gte-small Sense index; Contrary Row 3 reranking remains separately tuned and live. See **Sense@k pad**. |
| **Sentence-level Sound** | Conditional experiment | Requires separate sentence/prose gold and its own holdout eval. Do not change verse Sound@k or Sense retrieval. See `TODO.md` and `Safe_SoundSense_Harness.md`. |
| **Book-derived motif lattices (fan-out bait / pad gold)** | Yes, as lattices | Pope–Swift reading bridges into `curated_motif` + Sense@k rows — not per-Ask top-10 cheat sheets. |
| **Closed modern→toy-synonym Ask maps** | No | Reject android-style collapse; attestation + Sense SLM (gte-small) + blocklist + Club poles. |
| **Fine-tune the base Sense SLM (gte-small) on small Sense feedback** | No (for now) | This is distinct from the already-live, separately fine-tuned Contrary Row 3 reranker. Revisit base-model tuning only with large diverse gold + a frozen test. |

---

## Still not a method (on purpose)

Clustering the whole corpus by tape and then reading Sense neighbors of each cluster — human join, not an auto-topic. No “ambiguity score.” No Empson (or anyone) quoted in the UI. No single MegaIndex of Club + ECCO + poetry. No Prosodic (or CMU) as universal number auditor — only scansion-shaped proposals.

---

> **Historical record (October 2026):** The October couplet, holdout, Sense-pad, calibration, and early Sound results in the following sections are retained as a dated lab record. Several of these October figures have no corresponding saved JSON in the current `training/out/`; treat this record as unverified for paper drafting. Current benchmark figures are under **Frozen Contrary / Sound evaluation**.

## Couplet sense and the Similar bar (20 Oct 2026, re-run after the test review)

The couplet question is whether a repeated end-word pair (breath/death) carries a parallel sense in the rest of the line. The score is Sense SLM (gte-small) cosine of the two lines (the tables below are Sense SLM (gte-small); the site now runs gte-small, and only the gte-small re-run further down has been repeated). The end word is deleted before the cosine, because sharing that word was the rule that grouped the lines. A word inside the line stays. Either line may match either line: each line takes the max cosine against the other couplet's two lines, those two maxes are averaged, and the two directions are averaged. The lines were re-embedded after the end word was removed. Stored embeddings were not changed.

Status: exploratory. The scoring was revised several times after earlier numbers were read, so the intervals do not correct for those choices. The reserved families are not scored. Scored on the text-family holdout (one work in one edition in five, `CONFIRM_SEED` 18102027, `CONFIRM_MOD` 5): 32,592 exploratory rows of 34,662, 30,466 indexed verse lines, 11,694 two-line couplets. One engine produces the table, the page, and the CLI: `training.couplet_overlap` holds the pairs, the controls, and the interval. `training.couplet_pair_sense` holds the couplet unit and the stream.

What a pair and a control are:

- A pair is two instances of the same unordered end-word pair. The gap is the pair mean minus the mean of couplets that share only one of the two end words, one value per end-word pair, then averaged over pairs.
- A line printed twice is one utterance. Pairs whose lines have the same words (case and punctuation ignored) are set aside. So are pairs where the lines share at least 70% of their words on average, which is a line printed again with a word or two changed. A one-end-word control whose shared line is such a reprint is set aside the same way.
- The control comes from the same place as the pair. Same book is compared with one-end-word couplets in that book, drawn at the same line distance (bins of at most 10, 50, 200, and more than 200 lines, weighted by where the pairs sit). Another book of the same work is compared with one-end-word couplets from that work's other books. A different work is compared with one-end-word couplets from other works.
- The interval resamples poem groups (edition, text, and book). Pairs from one poem are one draw.
- The 1712 and 1715 *Rape of the Lock* editions, the four-book *Dunciad* where it rewrites the three-book ending, and the saber/shield pair are left off.

Set aside in this run: 126 exact reprints, 71 near reprints, 271 pairs for the rules above.

| Where the other couplet sits | Both end words | One end word | Gap | Pair-weighted gap | Interval | Types | Pairs | Poem groups |
|---|---|---|---|---|---|---|---|---|
| Same work and same book | 0.2691 | 0.2336 | 0.0355 | 0.0248 | 0.0259–0.0393 | 503 | 2,125 | 59 |
| Another book or epistle of the same work | 0.2571 | 0.2267 | 0.0304 | 0.0215 | 0.0233–0.0326 | 1,213 | 30,724 | 143 |
| A different work | 0.2117 | 0.1991 | 0.0127 | 0.0104 | 0.0085–0.0150 | 985 | 16,936 | 174 |

The gap column gives each end-word pair one vote. The pair-weighted column weights each end-word pair by how many couplet pairs it contributed. One vote per pair asks whether repeated couplets in general sit closer, and a pair that occurs twice counts as much as one that occurs forty times. Pair weighting lets common rhymes decide. Both columns are positive and both are small.

Two more cuts come out of the same run, and the page shows both under the main table.

| Cut | Same book | Another book of the work | A different work |
|---|---|---|---|
| The *Iliad* left out (pairs and controls) | 0.0067 (−0.0049 to 0.0227), 112 types | 0.0118 (0.0028–0.0198), 261 types | 0.0112 (0.0052–0.0145), 493 types |
| Near reprints kept (diagnostic) | 0.0522 (0.0347–0.0574) | 0.0321 (0.0250–0.0349) | 0.0131 (0.0092–0.0154) |
| End words still in the line (reference) | 0.0751 | 0.0744 | 0.0602 |

Reading it: the gaps are 0.01–0.04 in cosine, where the lines of one couplet sit near 0.27. The *Iliad* carries most of the same-book and another-book gap. Take it out and the same-book interval crosses zero, and another book falls to about 0.012. Across works about 0.011 remains with a narrow interval. A line printed again with a word changed adds about 0.017 to the same-book gap, which is why those pairs are set aside. Matching the same-book controls to the line distance of the pairs moved the same-book gap from 0.0356 to 0.0355, so distance was not driving it. The end-word reference column replays the grouping rule, so it is larger and it is not the result.

It does not call Research Ask, so a recall tweak (lexical lock, verse seats, poles, the line reading) does not move it. There is no separate meaning inside the vector. The desk's sense is that angle plus the claim rules. A line at 0.30 does not clear 0.56.

CLI: `PYTHONSAFEPATH=1 PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ./venv/bin/python -m training.couplet_pair_sense` (about two minutes). `... -m training.couplet_pair_sense topic` lists the fed/led couplets. `... -m training.couplet_overlap` prints the highest-cosine pairs.

Stored vectors, rhyme words still in the line, poem-group exploratory set. The Figures list keeps couplets the same printing says again: the *Iliad* formulas and catalogues, and Gay’s Thursday refrain as one row. The 1712 and 1715 *Rape of the Lock* are left off, and so is the four-book *Dunciad* where it rewrites the three-book ending. Figures → Sound neighbors and sense. The list is `scribler-bot/public/high_couplet_pairs.json`. CLI: `PYTHONSAFEPATH=1 PYTHONPATH=. ./venv/bin/python -m training.export_high_pairs`.

The Similar bar is a floor (0.56 was the default at the time of this October run; the current default is 0.40). A line at 0.99 still clears 0.56, and it still clears a bar set at 0.70. The slider's upper end (0.70) is the highest floor the reader can require. It does not hide lines above that cosine. Exact wording still counts below the floor. The contrary slider is the distance below zero (0.00–0.40, default 0.14, sent as −0.14) and moves only embedding-only holds.

The bar sweep asks what the Similar bar would surface. One line from a Pope poem is the query. The curve is the share of queries whose other couplet instance clears each bar from 0.20 to 0.80. The comparison is matched: a repeated couplet takes the best of its partners in one place, and the control takes the best of the same number of one-end-word couplets from that same place (four replicate draws). Bins: same book, another book of that work, another of Pope's poems, Pope's Iliad, another Club writer. It reads stored vectors with the end words still in the line, because that is what Ask reads, so it measures retrieval and is not the couplet-sense test above. Reprints of one line are set aside as in the couplet test. Search is not called. Figures → Sound neighbors and sense → **Run the bar sweep**. CLI: `PYTHONSAFEPATH=1 PYTHONPATH=. ./venv/bin/python -m training.couplet_bar_sweep`. HTTP test name: `bar`.

Re-run 20 Oct 2026, family holdout, 925 queries from Pope's poems out of 11,694 couplets. Each cell is the share of queries whose other instance clears the bar, then the share for the matched one-end-word control. The last row is the mean number of other lines that clear.

| Where the other couplet sits | Types | 0.30 | 0.40 | 0.56 | 0.70 |
|---|---|---|---|---|---|
| Same book | 60 | 0.55 / 0.27 | 0.20 / 0.08 | 0.02 / 0.00 | 0.00 / 0.00 |
| Another book of the same work | 145 | 0.52 / 0.28 | 0.22 / 0.09 | 0.03 / 0.01 | 0.01 / 0.00 |
| Another of Pope's poems | 366 | 0.57 / 0.39 | 0.24 / 0.11 | 0.03 / 0.00 | 0.00 / 0.00 |
| Pope's Iliad | 671 | 0.70 / 0.51 | 0.36 / 0.21 | 0.03 / 0.01 | 0.00 / 0.00 |
| Another Club writer | 272 | 0.45 / 0.30 | 0.16 / 0.09 | 0.01 / 0.00 | 0.00 / 0.00 |
| Other lines that also clear | 925 | 1,509 | 152 | 3.2 | 0.1 |

At the default 0.56 the other instance of a repeated couplet clears for about one query in thirty, and the matched control clears for about one in a hundred. At 0.30 the other instance clears for about half, against a quarter to a half for the control, and about 1,500 other lines clear with it. The earlier table (19 Oct, one in five clearing at 0.56 for another book) is withdrawn. Its repeated couplets included lines printed twice with a word changed, and its control took a mean of four draws while the couplet took the best of its partners. The sweep does not hear the Tune sliders.

## Cross-couplet rhyme (19 Oct 2026)

Question: among line pairs whose end words are different words, are rhyming ones more similar in sense than matched non-rhyming ones? Exploratory verse only, reprints collapsed, reserved fifth not scored. Sound is the end word only. Sense is Sense SLM (gte-small) with the end word deleted from both lines, re-embedded, not written back. R1 is a direct couplet pairing somewhere in the archive. R2 is the same CMUdict rhyme from the last stressed vowel. Controls differ under both definitions, sit in the same distance bin and the same same-poem or different-poem stratum, and match end-word frequency and line length within two tokens. The effect is the matched gap in standard deviations of line-pair cosine. The interval resamples poem groups. The pre-declared bar was an effect of at least 0.05 with the interval above zero, under both R1 and R2, surviving the end-word covariate, the unrelated-end-word tercile, the Iliad cut, the no-shared-word cut, and a word-type permutation.

Verdict: not supported.

| Check | R1 | R2 |
|---|---|---|
| Pooled | 0.055 SD, interval −0.001 to 0.104, 241,831 pairs | 0.046 SD, interval −0.008 to 0.089, 309,864 pairs |
| Same poem, distance at least 3 | 0.076 SD, interval 0.029 to 0.113, 58,174 pairs | 0.061 SD, interval 0.011 to 0.099, 77,240 pairs |
| Different poems | 0.048 SD, interval crosses zero, 183,657 pairs | 0.041 SD, interval crosses zero, 232,624 pairs |
| With end-word similarity | 0.047 SD, interval crosses zero | 0.038 SD, interval crosses zero |
| Unrelated end words | 0.058 SD, interval crosses zero | 0.034 SD, interval crosses zero |
| Iliad excluded | 0.043 SD, interval crosses zero | 0.029 SD, interval crosses zero |
| No shared content word | 0.050 SD, interval crosses zero | 0.042 SD, interval crosses zero |
| Word-type permutation | above 99.4% of nulls | above every null |

Inside one poem both definitions clear 0.05 with the interval above zero. The pooled test does not, and neither do the cuts that take end-word meaning, the Iliad, or shared diction out. The permutation says the pooled gap is not a shuffle of rhyme labels. It does not meet the 0.05 bar on its own. Unweighted family averages: R1 0.081 over 176 families, R2 0.049 over 216. The five largest families are about 16–18% of the pairs. What this design cannot answer: a cross-couplet rhyme is a coincidence, not the poet's choice of that pairing; CMUdict mismatches period pronunciation; no sound feature beyond the end word is computed. The no-shared-content-word row is a cut from this 19 Oct run. The couplet score above keeps a shared word inside the line.

## Holdout leakage (20 Oct 2026)

A reserved line leaks when an exploratory line has the same tokens, token Jaccard at least 0.9, or stored cosine at least 0.95. No sense gap is computed. Verse filter only.

Poem-group split (edition, text, and book), the split the 19 Oct cross-couplet table used: 6,158 reserved lines, 26,288 exploratory. 125 reserved lines have a near-duplicate on the exploratory side. 118 are the same tokens. 92 are another book of the same Elwin text. 27 are an Iliad formula in another book. 5 are the Dunciad. 1 is a moral essay. None are a different edition of the same poem.

The holdout is now one text family in five. A family is one work in one edition, every book of that printing together (`text_family_key`). A second edition stays its own family. Seed and modulus are unchanged. Re-audit of that boundary: 1,977 reserved lines, 30,469 exploratory, 29 families, 5 reserved. Temple of Fame (523), Pastorals (478), Epistle to Bathurst (417), Eloisa (366), Epistle to Bolingbroke (193). Near-duplicates across that boundary: 2. Both are a line shared by different works, so they stay in different families. "Sweet to the world, and grateful to the skies" is Temple of Fame and Epilogue to the Satires II. "Dumque thymo pascentur apes, dum rore cicadæ" is Winter and Gay's Friday. The new reserved rows are not scored. CLI: `PYTHONSAFEPATH=1 PYTHONPATH=. ./venv/bin/python -m training.holdout_leak`.

## Test review (20 Oct 2026)

What the test battery can and cannot say, after a read of the doc, the statistical modules, and the saved results.

**Fixed in code, with the numbers re-run**

| Flaw | Effect | Fix |
|---|---|---|
| Reprints counted as agreement. The old copy rule compared lowercased text with punctuation kept, so a comma or a changed word made a repeated line count as a new couplet agreeing. | The same-book gap read 0.061. With reprints set aside it reads 0.036. The bar sweep said one in five at 0.56. It is one in thirty. | `reprint_kind` compares words, and a 70% word overlap counts as a reprint, for pairs and for controls. |
| The "another book of the work" row used a control drawn from any work, the same draw as the "different work" row. | The different-work gap read 0.004 because its control included same-work couplets, which score higher. It reads 0.014 with a control from other works. | Controls are drawn from the same place as the pair. |
| The interval in the UI and CLI resampled couplet types. Couplets from one poem are not independent. | Intervals too narrow. The doc said poems. | One engine. The interval resamples poem groups. |
| Bar sweep compared the best of several partners with the mean of four control draws. | The couplet side wins by having more draws. | Best of the same number of draws, from the same place. |
| Same-book controls were not matched on line distance, which the cross-couplet test does. | None. Matching moved the same-book gap from 0.0356 to 0.0355. | Controls are drawn inside distance bins and weighted by where the pairs sit. |
| Sense@k pad reported means with no interval, over a 20% Ask holdout, while nothing is tuned on the pad. The pair and axis checks used all Asks and the MRR used the holdout. | A headline from about 28 Asks with no uncertainty. | Every Ask is scored and Asks are resampled for the interval. The holdout block stays. |
| Sound@k paired bootstrap resampled queries. Both ends of a couplet are queries and one poem supplies many. | Intervals too tight with six poems in the saved mix. | Poems are resampled. The result says which unit it resampled. |
| Sound@k quiz took the first 80 seeds in file order. | Only the opening lines of one poem were scored (80 seeds of a poem with 368 marked pairs). | A fixed-seed random draw of seeds, up to the cap. Leave-one-poem-out uses up to 200 per poem. |
| The fitted Sound ranker was fit on all six mix poems, then scored on one of them. | The "calibrated" row of the saved Sound@k round had seen its own test poem. | Leave-one-poem-out refits the ranker on the other five poems for each held-out poem. |
| Module text said the couplet question was written before the cosines were read. | False. The scoring changed several times after numbers were read. | Replaced with an exploratory status. |


**Sense pad results (20 Oct 2026, all 200 rows, stock gte-small (Sense SLM)).** 158 Asks, 104 Similar and 96 Contrary marks, 23 Asks with both poles. Similar ranking over all 94 Asks that have a Similar mark: MRR 0.367 (0.284–0.450, resampling Asks), Recall@1 0.237, Recall@5 0.447. The 20% holdout alone (32 Asks) reads 0.355 with an interval of 0.158–0.575. Contrary: Similar marks sit at cosine 0.285 and Contrary marks at 0.175, a gap of 0.110 (0.082–0.139). Where an Ask has both poles, the Similar passage is closer on 16 of 23.

Baselines for that MRR (200-row pad, 94 Asks, pool of 200 passages, 20 Oct 2026): random order 0.029, keyword overlap with the Ask 0.254, MiniLM (legacy) cosine 0.362. 67 of the 94 Asks have Similar passages that share no content word with the Ask. Removing the Ask's own Contrary passages from the pool does not change the MRR. The pad is the hard case on purpose, and MiniLM (legacy) is about 12 times random and about 1.4 times a keyword search on it.

**Embedder comparison (20 Oct 2026, 200-row pad, 94 Asks, `training/compare_embedders.py`).** MiniLM (legacy) 23M: MRR 0.371. all-mpnet-base-v2 109M: 0.455 (+0.085, interval 0.010 to 0.164 against MiniLM (legacy)). gte-small 33M: 0.451 (+0.080, 0.026 to 0.139). bge-small 0.330, bge-base 0.355, bge-large 335M 0.357. Size does not predict the score. The best of six was picked on this pad, so the gain is probably a little overstated. gte-small cosines are compressed (raw Similar–Contrary gap 0.031 against 0.110 for MiniLM (legacy); 0.57 against 0.62 standard deviations on mismatch cases), so every cosine threshold tuned on MiniLM (legacy) needs re-checking before the site switches. gte-small's checkpoint is float16: loaded as is, CPU training turned every weight to NaN after one step and ran about 15 times slower. `ml.py`, the comparison and the training now load it as float32.

*Adapting gte-small to ECCO-TCP text failed.* 300 steps of unsupervised SimCSE on 60,000 passages (CC0 `Vintage-LLM/ECCO`, Club authors and pad-overlapping passages left out) took 4.5 minutes. The loss fell to 0.0001, which means the task became trivial, and the pad MRR fell from 0.451 to 0.103 (−0.348, interval −0.436 to −0.261). The adapted model is worse and is not used. A gentler recipe (lower rate, fewer steps, or a different objective) is untested.

Re-run on the 209-row file (`sense_pad (15).jsonl`, via Check Sense upload, 20 Oct 2026): Similar MRR over all 99 Asks 0.364 (0.287–0.445), Similar cosine 0.282 against Contrary 0.175, mismatch-only gap 0.076 (0.048–0.105), Similar closer on 78% of the 32 Asks with both poles. The nine added rows moved nothing outside the interval. The project baseline file still holds the 200 rows until "Save as project baseline" is pressed in the pad.

The pad holds mismatch cases. 94 of the 96 Contrary marks and 69 of the 104 Similar marks quote none of the Ask's words (Coins against "Blest paper-credit!", Clockwork against "A mechanical help to the Pathetic"). That is the work of marking the passages a keyword search cannot find, and it is what makes the Contrary side a real test of cosine. The pooled gap above is partly lexical: 35 Similar marks use an Ask word, and only 2 Contrary marks do. The like-for-like comparison is mismatch against mismatch: Similar 0.250 against Contrary 0.172, a gap of 0.078 (0.048–0.107). Check Sense shows this line. Cosine separates the poles on the mismatch cases by about 0.08, and it does so unevenly: about 70% of same-Ask comparisons.

**Moving the site from MiniLM (legacy) to gte-small (20 Oct 2026).** gte-small's cosines sit high and bunched (random line pairs: mean 0.77, sd 0.024, against MiniLM (legacy) 0.16, sd 0.09), so none of the cutoffs written against MiniLM (legacy) (0.35, 0.42, 0.56, and the negative Contrary bars) would mean the same thing. Centring on the archive mean gives sd 0.084, close to MiniLM (legacy)'s. Adding one constant dimension gives cos' = 0.9 × cos(centred) + 0.10, exactly, so the shift lives in the vectors and no cutoff in the code changes. The 0.10 was chosen on the Sense pad so that the share of pairs above each MiniLM (legacy) cutoff matches: Similar-marked 0.62 / 0.31 / 0.15 / 0.04 for MiniLM (legacy) against 0.62 / 0.30 / 0.19 / 0.02 for gte-small at 0.25 / 0.35 / 0.42 / 0.56; Contrary-marked 0.17 / 0.03 / 0.01 / 0 against 0.19 / 0.03 / 0.01 / 0; random Ask–passage 0.06 / 0.01 / 0 / 0 against 0.04 / 0.01 / 0 / 0. Pad mean cosine: Similar 0.297 (MiniLM legacy 0.285), Contrary 0.180 (0.175), random 0.124 (0.122). This matches how many pairs pass each bar. It does not make the two models agree on which pairs: the correlation of their cosines on random line pairs is 0.54 to 0.61. Cutoffs that were set by reading MiniLM (legacy) results are therefore a starting point, not a verified setting, and should be rechecked on your own Asks after the switch. *Superseded the same day by the score-level map below.* This version was live briefly: the settings were in `embed_calibration.json`, applied in `ml.embed`, and stored vectors had been rewritten the same way (385 wide). Those calibrated vectors are kept in `embedding_old`, and the previous settings in `embed_calibration.prev.json`.

**Cost of the calibration (20 Oct 2026, 94 Asks).** Centring keeps the cutoffs meaningful but it changes the ranking, which a straight-line map of the scores would not. Pad Similar MRR: MiniLM (legacy) 0.370; raw gte-small 0.451 (+0.080, interval 0.022 to 0.142); the centred, offset gte-small now live 0.413 (+0.043, interval −0.023 to 0.117, within noise). A score-level straight-line map would keep 0.451 and match the cutoffs equally well (sd 0.082, Similar 0.300, Contrary 0.179 against MiniLM (legacy)'s 0.285 and 0.175), but a vector cannot carry a slope above 1, so it would have to be applied at about ten cosine call sites and the archive re-embedded raw. Partial centring does not fix it within what vectors can carry: 0.25 gives 0.458 but needs a negative offset, which vectors cannot hold either. The user chose the score-level map, and it is what is live now (next paragraph).

**Live now: raw gte-small with a score-level map (20 Oct 2026).** Design decisions, in the order they were made:

- *Why gte-small, not mpnet.* Pad MRR 0.451 against 0.455 (the difference is noise), at 33M parameters against 109M, so the cheaper model was chosen. It is a small, open, locally run model, with no API and no data leaving the machine. No bigger model was needed.
- *Why not fine-tune on 18th-century text.* The one attempt (ECCO-TCP, SimCSE) collapsed the model (above). The stock model stays.
- *Where the map lives.* Vectors are stored raw (384 wide, `embedding` column). `ml.score_map` applies cos' = 3.5095 × cos − 2.5677 wherever a cosine meets a cutoff: `ml.cosine_similarity` and `ml.cosine_matrix` replaced the direct cosine calls in `scriblerus_search.py` and `research_graph.py` (about ten sites, including `_cos_rows` and the motif cosine). A straight line keeps every ranking, so the pad MRR is the raw model's 0.451, not the centred model's 0.413. Any code that takes a cosine of two stored vectors without those two functions sees raw gte cosines (about 0.76) and must not compare them with a cutoff.
- *How the line was fitted.* `python reembed.py fit` encodes the 158 Asks in the pad against 8,000 sampled archive lines with both models, and gives gte-small MiniLM (legacy)'s mean and spread. Result (Ask × archive line):

| | mean | sd | median | 99th | 99.9th |
|---|---|---|---|---|---|
| MiniLM (legacy) | 0.115 | 0.074 | 0.111 | 0.308 | 0.404 |
| gte-small mapped | 0.115 | 0.074 | 0.113 | 0.298 | 0.384 |
| gte-small raw | 0.764 | 0.021 | 0.764 | 0.816 | 0.841 |

- *Check after the swap.* The live `embedding` column has 34,662 poem lines, all 384 wide, none missing. Random line against line, mapped: mean 0.140, sd 0.084, 99th percentile 0.350 (MiniLM legacy random line pairs: 0.158, 0.090). Close, not identical, because the line was fitted on Ask against line and this is line against line.
- *What the map does not do.* It matches the overall distribution of scores and not which pairs score high (the two models' cosines correlate at 0.54 to 0.61 on random line pairs). The mapped upper tail is slightly thinner (0.298 against 0.308 at the 99th percentile), so cutoffs near the top fire a little less often. Cutoffs set by reading MiniLM (legacy) results are not verified, and need a look on the reader's own Asks. Not yet done: a live Ask run by hand after the swap, and the pad evaluation through the live code path.
- *Not covered by the re-embed.* `ingest_chroma.py` keeps its own MiniLM (legacy) Chroma store. The word-bank lookup in `research_graph.py` is not touched by `reembed.py` and has not been checked.
- *Operation.* `./run_api.sh` uses gte-small unless `SCRIBLER_EMBED_MODEL` is set. `backfill_embeddings.py` (called after scraping) embeds through `ml.embed`, so new rows are raw gte-small. `reembed.py` commands: `keep-minilm`, `fill`, `fit`, `swap`, `status`, `rollback`. MiniLM vectors are kept as `embedding_minilm`, the centred vectors as `embedding_old`. Rollback: `python reembed.py rollback`, then `SCRIBLER_EMBED_MODEL=all-MiniLM-L6-v2`. The weights are in the project's `.hf_cache/` (git-ignored).
- *Tests.* `training/test_embed_calibration.py`, 6 tests, all pass: the old centred-vector map (affine in cosine, unit length), the score map is a straight line and keeps ranking, no calibration leaves a cosine alone, `cosine_matrix` applies the map, `fit_score_map` reproduces the target mean and spread. `training/test_compare_embedders.py` and `training/test_adapt_embedder.py` cover the comparison and the (failed) adaptation scripts. At the time, one unrelated test, `test_contrary_concepts.py::test_two_word_later_prompt_is_still_searched`, failed; it passes in the December 27, 2026 suite.
- *Tables above that used MiniLM (legacy).* The couplet, cross-couplet, bar-sweep and holdout sections were produced with stored MiniLM (legacy) vectors. Only the gte-small couplet re-run (below) has been repeated. Re-running the others on the live vectors has not been done.

**Couplet test re-run with gte-small (20 Oct 2026).** Same families split, same masked lines, same controls; only the embedder changed (`SCRIBLER_EMBED_MODEL=thenlper/gte-small`). Gap per end-word pair, end word deleted, other words kept, with MiniLM (legacy)'s figure in brackets: same book 0.0094 [0.0355], another book of the work 0.0081 [0.0304], different work 0.0032 [0.0127]. gte-small cosines are compressed, so compare the ratio: the gte-small gap is 0.25 to 0.27 of the MiniLM (legacy) gap in all three rows, and the pad's Similar–Contrary gap on mismatch cases is 0.23 of MiniLM (legacy)'s. Against the instrument's own pole gap the couplet gap is 0.46 (MiniLM legacy / gte-small) and 0.52 (gte-small). *Iliad* left out, gte-small [MiniLM legacy]: same book 0.0027 (0.0003 to 0.0058) [0.0067, interval crossing 0], another book 0.0024 (−0.0003 to 0.0049) [0.0118, 0.0028 to 0.0198], different work 0.0029 (0.0017 to 0.0042) [0.0112]. Near reprints kept: 0.0141 / 0.0084 / 0.0034. Reading: the gap is not a MiniLM (legacy) artifact. A different, better-scoring model gives the same ordering and the same size relative to its own scale. Nothing else changes: the gap is small, much of it comes from the *Iliad*, and the numbers are still exploratory. The "end words still in" reference row in that run used stored MiniLM (legacy) vectors, so it is not comparable.

**Sound@k, each poem held out in turn (20 Oct 2026).** No new marking: the same gold, six test sets instead of one. For each of the six mix poems the calibrated weights and the fitted ranker are refit on the other five, then all four mixes are scored on the held-out poem. 678 quiz lines (up to 200 per poem, drawn at random). `python -m training.eval_sound <round_id> --write`, and every Calibrate run now does it.

| Held-out poem | Lines | Built-in | Equal | Couplet guess | Fitted |
|---|---|---|---|---|---|
| Addison, *Campaign* | 200 | 0.334 | 0.323 | 0.329 | 0.333 |
| Gay, *Shepherd's Week* Monday | 124 | 0.540 | 0.560 | 0.569 | 0.560 |
| Gay, *Shepherd's Week* Prologue | 96 | 0.529 | 0.540 | 0.542 | 0.538 |
| Pope, *Essay on Criticism* | 47 | 0.663 | 0.651 | 0.670 | 0.697 |
| Pope, *Rape of the Lock* | 148 | 0.573 | 0.575 | 0.574 | 0.580 |
| Swift, *Description of a Shower* | 63 | 0.814 | 0.815 | 0.824 | 0.832 |
| Average of poems | | 0.576 | 0.577 | 0.585 | 0.590 |

Paired differences in MRR, resampling poems: fitted against equal +0.008 (0.002 to 0.018), fitted against built-in +0.010 (0.003 to 0.020), equal against built-in +0.002 (−0.008 to 0.013), couplet guess against built-in +0.007 (−0.001 to 0.019). Reading: with each poem held out, the fitted ranker is ahead of the built-in mix by about one point of MRR, and the interval clears zero. It is the best mix in three poems (*Essay on Criticism*, *Rape of the Lock*, *Shower*), the couplet guess is best in the two Gay poems, and the built-in mix is best on *Campaign*. The one-poem round that said no mix differed was a single poem in which the fitted mix did not help. The gain is small, the gaps between poems are far larger than the gaps between mixes (0.33 to 0.83), and six poems is few. Do not read it as "the ranker is good". Read it as "the ranker is not worse, and slightly better on Pope".

**Open, not fixed**

- Every published number is exploratory. The reserved five families have never been scored, so there is no confirmatory result for any claim.
- The *Iliad* carries the couplet gap. Outside it the same-book interval crosses zero. A claim about Pope's couplets needs the other poems to show it on their own, and the poem groups outside the *Iliad* are few (34 for same book).
- Sense SLM (gte-small) cosine measures topical closeness. A gap of 0.01–0.04 on lines near 0.27 does not say the sound carries a shared meaning. It says repeated couplets sit slightly closer than couplets that share one end word.
- The Sense pad has one rater and no agreement figure. Its pool is the pad's own passages, so the Similar ranking is easier than ranking Club lines, and Check Sense says nothing about Club retrieval. The Contrary side is the hard side, and it is what the pad was built to hold. See the pad results below.
- Sound@k with six held-out poems rests on six poems. The interval resamples poems, and six blocks give a percentile interval that is probably still a little narrow. The 1-point gain for the fitted ranker is small, and it is not the same size in every poem (see the table above).
- The contrary and widen tests (`test_contrary_*`) use canned model replies. They check code paths when Ollama answers a certain way and say nothing about whether the model answers that way. At the time of that review, one test failed (`test_two_word_later_prompt_is_still_searched`); it passes in the December 27, 2026 suite.
- The seed-word test (`sound_sense_hypothesis`) and the cross-couplet test were not rebuilt in this review. The seed-word result is withdrawn. The cross-couplet table is the 19 Oct run on the poem-group split.

## Line-order sound sequences (20 Dec 2026)

Question: does keeping consonance and assonance in line order help the Sound ranker? The v4 ranker reads them as unordered bags. The test channels (`line_consonance`, `line_assonance`) take the desk-marked syllables of each line and keep their phonemes in left-to-right order. Leave-one-poem-out Ridge, α = 100, up to 200 queries per held-out poem, unweighted. MRR is the macro over the five Scriblerian poems. Rhyme out drops end rhyme from both the features and the gold pairs. `python -m training.eval_line_stress_seq` writes `training/out/prosody/ridge_line_stress_seq/`.

**Leave-one-poem-out held-out poems — run tag `prosody/ridge_line_stress_seq`.** Source: `training/out/prosody/ridge_line_stress_seq/summary.json`.

| Channels | MRR, rhyme in | MRR, rhyme out | Sound@5, rhyme in |
|---|---|---|---|
| v4 bags (live) | 0.6413 | 0.1975 | 0.5662 |
| Line sequences replace the bags | 0.6327 | 0.1914 | 0.5807 |
| Bags plus line sequences | 0.6330 | 0.1909 | 0.5839 |

Verdict: not wired. In sample, the line-order channels separate gold pairs that share only some phones from distractors in the same poem. Held out, strict left-to-right order lowers MRR by 0.6 to 0.9 points with rhyme in and with rhyme out. The likely causes are that an echo across feet is often inverted or shifted, so line order misses it, and that the extra channels overfit five training poems. Sound@5 rises slightly while MRR falls, so the sequences move some gold into the top five without putting it first. The live v4 Sound ranker keeps the bags and leaves out both sequence channels.

## How to extend this file

Dated rewrite when a quiz, desk mark, hop, ranking piece, or dataset wiring changes. Ideas that are not live stay in **Worth next** (honest triage) or **Still not a method** — not mixed into live engine tables.

---

## Contrary gold harvest and eval harness

Merged from the former Contrary gold eval runbook.

# Contrary gold eval runbook

## Current process

- [ ] Warm/finalize `a2_baseline` with the full top-100 pool.
- [ ] Record reachable/unreachable counts and median best rank.
- [ ] Preserve `contrary_gold_enriched.jsonl` as the next run's input.
- [ ] Reuse `foil_cache.json`; do not regenerate foils unless prompts/model change.
- [ ] Run ablation evals with the same gold, cache, seed, and run tag convention.
- [ ] Append each completed run to `CONTRARY_GOLD_EVAL_HISTORY.md`.

## Baseline

```bash
python scripts/enrich_gold.py \
  --input contrary_gold_enriched.jsonl \
  --output contrary_gold_enriched.jsonl \
  --foil-cache foil_cache.json \
  --run-tag "a2_baseline" \
  --cause "Untuned contrary retriever baseline (top-100 pool)"
```

First run after enabling the disk cache:

```bash
python scripts/enrich_gold.py \
  --input contrary_gold_enriched.jsonl \
  --output contrary_gold_enriched.jsonl \
  --foil-cache foil_cache.json \
  --run-tag "a2_baseline" \
  --cause "Untuned contrary retriever baseline (top-100 pool)" \
  --reprocess-completed
```

## Ablations

Canonical Contrary eval. Pin the hash seed, keep the reranker offline, and use a temporary cache copy:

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

`PYTHONHASHSEED=2` stabilizes the initial pole-probe ordering for **Balance**. `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` keep reranking on the local model cache, so a Hugging Face 403 or network stall does not interrupt the run.

Tag later passes consistently, for example:

```bash
python scripts/enrich_gold.py \
  --input contrary_gold_enriched.jsonl \
  --output contrary_gold_enriched.jsonl \
  --foil-cache foil_cache.json \
  --run-tag "a3_full_ft" \
  --cause "Full fine-tuned retriever comparison"
```

## Invariants

- Keep `reachable`, `best_rank`, `reachability_history`, and `unlocked_by`.
- Do not delete existing history or overwrite `foil_cache.json`.
- A cache hit bypasses Ollama preflight; a cold miss requires Ollama.
- Use a new `run_tag` for every meaningful retriever/model change.



---

## Frozen Contrary / Sound evaluation

#### Stabilization Contract (`Invent → foil_cache → Verify`)

Stabilize caching and verification **here** rather than re-running the full evaluation pad:

| Step | Code | Contract |
| :--- | :--- | :--- |
| **Build invent user** | `_contrary_invent_user` | Live desk: `Target term: {Ask}` plus up to three corpus anchor lines, listed first (+ lifecycle bags). Eval, gold harvest, and `FOIL_CACHE_ONLY`: bare-term only. Do **not** append anchor lines on the frozen eval path. |
| **Disk cache** | `_chat` + `SCRIBLER_OLLAMA_CACHE` / `FOIL_CACHE_ONLY` | SHA-256 of model + messages + options + format. Prompt or options drift → miss (live Ollama, or hard fail under `FOIL_CACHE_ONLY=1`). |
| **Vet / verify** | `_vet_invented_poles` → `_verify_contrary_concepts` | Fast-seat / explain-shield / thin-desk logic decides survivors and whether a **retry invent** (new user string → new cache key) runs. |
| **Eval harness** | `PYTHONHASHSEED=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SCRIBLER_CONTRARY_ANCHOR_INVENT=0 SCRIBLER_OLLAMA_CACHE=<temporary copy> python -m training.eval_pipeline --mode full --relations opposite` | Use a temporary copy of `foil_cache.json` + `OLLAMA_SEED=42`. `PYTHONHASHSEED=2` stabilizes the initial pole-probe ordering for **Balance**. The offline flags keep reranking on the local model cache, so a Hugging Face 403 or network stall does not interrupt the run. Smoke invent **and** retry keys on a handful of Asks before another 26-ask loop. |

> **Cache Safety:** Do not modify existing `foil_cache.json` entry values when debugging—copy the file first if you need a writable sandbox.

#### Evaluation Parity vs. Live Desk

`_contrary_anchor_invent_enabled()` selects the mode. The live default is `SCRIBLER_CONTRARY_ANCHOR_INVENT=1`. `training/eval_pipeline.py` always sets the flag to `0`, and `FOIL_CACHE_ONLY=1` also selects offline evaluation mode.

| Stage | Offline Evaluation Mode (`SCRIBLER_CONTRARY_ANCHOR_INVENT=0`) | Live Interactive Mode (`SCRIBLER_CONTRARY_ANCHOR_INVENT=1`, default) |
| :--- | :--- | :--- |
| **Invention** | December 20 bare-term user prompt, generic/retry/period system prompts, and `_CONTRARY_EVAL_CONCEPT_SCHEMA`. Default `num_predict=768` (`OLLAMA_CONCEPT_NUM_PREDICT`). Lowercase recovery is disabled. | Adds up to three corpus anchor lines and live invention instructions. Uses the live schema with `invent_self_vet` and default `num_predict=512` (`OLLAMA_CONTRARY_INVENT_NUM_PREDICT`). Can retry a thin capitalized Ask in lowercase. |
| **Retry budgets** | Up to 2 invention spins and 2 reinvention rounds. | 1 invention spin and 0 reinvention rounds; a separate recovery pass can run when the desk is empty. |
| **Vetting** | Uses the December 20 contrast-check prompt (`_CONTRARY_EVAL_EXPLAIN_CHECK_PROMPT`) and verification rescue rule. Runs separate verification for invented poles. | Uses the updated contrast check, Python vetting of self-vetted poles, additional cross-POS, stock-foil, and rationale checks, lexical-reverse promotion, and verification memoization. |
| **Intermediate desk limits** | Shortlist picks `max(limit, contrary_pole_min() * 2)`. Early approval takes at most 8 lines. Reassess uses `max(contrary_pole_min() * 2, min(max(count, 8), 12))`. Per-foil share counts invented foil slots and is capped at 7. | Shortlist, early approval, and reassess limits are at least 12. Per-foil share is divided among foils that actually have lines. |
| **Final desk** | `_cap_display` keeps 7 passages by default. | `_cap_display` keeps 12 passages by default (`_CONTRARY_CONCEPT_DESK_CAP`). |
| **Relaxed-gate lines** | After reranking, drops relaxed-gate lines below the weakest strict line, unless that would empty the desk. | Subtracts gate penalties to reorder lines and retains relaxed-gate lines that cleared the claim gate. |
| **Reader steering** | Benchmark runs use no reader Keeps or Drops unless opt-in HITL replay is enabled. | Reader Keep pins foils; Drop bans foils and skips their unstarted work through `_live_ban_skip`. |

The canonical frozen baseline remains `training/out/pipeline_eval/full26_stepBCD_20261220/`. The December 27 diagnostic `contrary_parity_20261227_145652` improved on the pre-fix run, but its results still differ from December 20. Its temporary cache gained **48** entries (4,075 → 4,123), found by comparing the nested `entries` objects. Offline evaluation therefore still makes some uncached model calls; use a temporary cache copy for every run.

**Retrieval paths.** `backend/scriblerus_search.py:search_literature` searches six PostgreSQL tables (poems, plays, poem annotations, short prose, chapter prose, and general prose). Similar search embeds the Ask and combines vector similarity with lexical matches. Contrary Motif probes call it with `motif_only=True`, which skips the Sense corpus scan and returns Motif/lexical hits. Each Contrary retrieve probes at most 5 foils (`_CONTRARY_PROBE_POLE_MAX`) and shares a heap of 32 lines (`_CONTRARY_HEAP`). The early sift cross-encoder (`CONTRARY_CE`, default `0`) scores at most 6 lines per foil and 36 pairs by default.

#### Post-Graph Neural Reranking

The live Contrary graph performs all candidate discovery, admission, retries, and Ollama foil generation before either neural reranker executes. `backend/research_graph.py:_snapshot()` calls `_cap_display()`, which caps the completed Contrary list at `7` candidates in offline evaluation and `12` on the live desk by default, and passes it to `_rerank_contrary_output()`. The rerankers do not add candidates or feed scores back into graph traversal.

1. **Fine-tuned bi-encoder (`SCRIBLER_CONTRARY_RERANK=1`, default):** A lazy singleton at `training/out/contrary_embedder` encodes the Ask and saved final passages in one batched `SentenceTransformer.encode(...)` call, recording cosine order in `contrary_embed_score`. If that checkpoint is absent, this stage fails open and the graph order stands.
2. **Cross-encoder (`CONTRARY_OUTPUT_CE=1`, default):** A lazy `cross-encoder/ms-marco-MiniLM-L-6-v2` singleton scores each saved passage against the foil's contrast query. `_contrary_ce_pair_query` uses the verified `contrast_sentence` when present, otherwise the foil regarding the shared axis, opposite of the Ask. Finite scores are stored as `contrary_ce_score`. A load or predict failure leaves the list unreordered by the cross-encoder.
3. **Score and desk filter:** Available component scores are converted to ranks and averaged into `contrary_output_rerank_score`. A line that cleared a relaxed gate (`ask_lemma_overlap`, thin Motif evidence, or concept similarity below `0.30`) then has `contrary_gate_penalty` subtracted. In offline evaluation, that line stays on the desk only when its penalized score is at least the weakest score among lines that passed the strict claim check. If that filter would empty the desk, the ranked list is kept. On the live desk, the penalty changes the order and the relaxed line remains. Pole-bound lines, phrase fragments, and failed Motif-sense checks still drop before this stage.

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
(
  set -euo pipefail
  EVAL_TMP="$(mktemp -d /tmp/scribler_eval.XXXXXX)"
  cp foil_cache.json "$EVAL_TMP/foil_cache.json"
  export SCRIBLER_OLLAMA_CACHE="$EVAL_TMP/foil_cache.json"
PYTHONHASHSEED=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTHONPATH=backend:. \
OLLAMA_SEED=42 \
SCRIBLER_CONTRARY_ANCHOR_INVENT=0 \
SCRIBLER_CONTRARY_RERANK=0 CONTRARY_CE=0 CONTRARY_OUTPUT_CE=1 CONTRARY_CE_REPAIR=1 \
CONTRARY_CE_MIN=-999.0 \
venv/bin/python -m training.eval_pipeline \
  --pad contrary_gold_enriched.jsonl \
  --mode full --relations opposite --split test --limit 100 --seed 42 \
  --run contrary_a2_<YYYYMMDD>
)
```

#### 3. Verify live bi-encoder wiring
Run the same full pipeline with `SCRIBLER_CONTRARY_RERANK=1` into a **new** directory:
```bash
(
  set -euo pipefail
  EVAL_TMP="$(mktemp -d /tmp/scribler_eval.XXXXXX)"
  cp foil_cache.json "$EVAL_TMP/foil_cache.json"
  export SCRIBLER_OLLAMA_CACHE="$EVAL_TMP/foil_cache.json"
PYTHONHASHSEED=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTHONPATH=backend:. \
OLLAMA_SEED=42 \
SCRIBLER_CONTRARY_ANCHOR_INVENT=0 \
SCRIBLER_CONTRARY_RERANK=1 CONTRARY_CE=0 CONTRARY_OUTPUT_CE=1 CONTRARY_CE_REPAIR=1 \
CONTRARY_CE_MIN=-999.0 \
venv/bin/python -m training.eval_pipeline \
  --pad contrary_gold_enriched.jsonl \
  --mode full --relations opposite --split test --limit 100 --seed 42 \
  --run contrary_row3_live_<YYYYMMDD>
)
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

> **Benchmark Invariants:** The canonical full-pipeline baseline is `full26_stepBCD_20261220` (**MRR `0.3558`**, **Hit@1 `0.2308`**, **nDCG@10 `0.1148`**). The separate historical frozen-pool replay must report **MRR `0.3635`**, **Hit@1 `0.3077`**, and **nDCG@10 `0.1421`**. Evaluate any fresh live baseline independently: candidate identity and reachability are hard invariants, and metric shifts must be reported as a new versioned baseline rather than compared directly against the historical R2 pool.

---

### Canonical Contrary Baseline — `full26_stepBCD_20261220`

**Contrary — test split, n=26 queries, 124 marked passages — run tag `full26_stepBCD_20261220` (full pipeline).** Source: `training/out/pipeline_eval/full26_stepBCD_20261220/summary.json`.

The run returned 106 passages (mean 4.1), with 1 query returning nothing and 0 errors. It found 18 of 124 marked passages (`marked_found_anywhere=0.1452`) and missed 106. The 95% bootstrap intervals resample queries 1,000 times (`bootstrap_ci`, seed 7). A dash means the summary stores no interval for that metric.

| Metric | Value | 95% bootstrap CI |
| :--- | ---: | :---: |
| MRR | 0.3558 | [0.1987, 0.5000] |
| MAP | 0.0873 | [0.0423, 0.1514] |
| Hit@1 | 0.2308 | — |
| Hit@3 | 0.4615 | — |
| Hit@5 | 0.5000 | [0.3077, 0.6923] |
| Hit@10 | 0.5385 | [0.3462, 0.7308] |
| Hit@20 | 0.5385 | — |
| Recall@1 | 0.0462 | — |
| Recall@3 | 0.0997 | — |
| Recall@5 | 0.1116 | [0.0603, 0.1758] |
| Recall@10 | 0.1289 | [0.0731, 0.1982] |
| Recall@20 | 0.1289 | — |
| Precision@1 | 0.2308 | — |
| Precision@3 | 0.1667 | — |
| Precision@5 | 0.1154 | — |
| Precision@10 | 0.0654 | [0.0423, 0.0923] |
| Precision@20 | 0.0327 | — |
| nDCG@5 | 0.1110 | [0.0600, 0.1678] |
| nDCG@10 | 0.1148 | [0.0623, 0.1709] |

**Contrary slices — test split, n=26 queries — run tag `full26_stepBCD_20261220`.** Monosemous queries are neither polysemous nor anachronistic. Polysemous and anachronism queries may overlap. Satiric means the query has any satiric gold passage. `mild_orthogonal` has 0 test queries.

| Slice | Queries | Marked passages | MRR [95% CI] | Hit@1 | Hit@5 [95% CI] | Hit@10 [95% CI] |
| :--- | ---: | ---: | :---: | ---: | :---: | :---: |
| All | 26 | 124 | 0.3558 [0.1987, 0.5000] | 0.2308 | 0.5000 [0.3077, 0.6923] | 0.5385 [0.3462, 0.7308] |
| Monosemous | 12 | 60 | 0.4097 [0.2014, 0.6320] | 0.2500 | 0.5833 [0.3333, 0.8333] | 0.6667 [0.4167, 0.9167] |
| Polysemous | 10 | 45 | 0.3833 [0.1333, 0.6667] | 0.3000 | 0.5000 [0.2000, 0.8000] | 0.5000 [0.2000, 0.8000] |
| Anachronism | 8 | 38 | 0.2292 [0.0000, 0.5000] | 0.1250 | 0.3750 [0.0000, 0.7500] | 0.3750 [0.0000, 0.7500] |
| Satiric | 14 | 73 | 0.3929 [0.2024, 0.6071] | 0.2143 | 0.5714 [0.3571, 0.7857] | 0.6429 [0.4286, 0.8571] |

**Contrary slice recall and ranking — test split, n=26 queries — run tag `full26_stepBCD_20261220`.**

| Slice | Queries | Recall@5 [95% CI] | Recall@10 [95% CI] | MAP [95% CI] | nDCG@5 [95% CI] | nDCG@10 [95% CI] | Precision@10 [95% CI] | Marked found anywhere |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| All | 26 | 0.1116 [0.0603, 0.1758] | 0.1289 [0.0731, 0.1982] | 0.0873 [0.0423, 0.1514] | 0.1110 [0.0600, 0.1678] | 0.1148 [0.0623, 0.1709] | 0.0654 [0.0423, 0.0923] | 0.1452 |
| Monosemous | 12 | 0.1431 [0.0570, 0.2584] | 0.1806 [0.0806, 0.3083] | 0.1181 [0.0410, 0.2333] | 0.1339 [0.0539, 0.2279] | 0.1448 [0.0684, 0.2356] | 0.0833 [0.0500, 0.1250] | 0.1833 |
| Polysemous | 10 | 0.1019 [0.0367, 0.1671] | 0.1019 [0.0367, 0.1671] | 0.0769 [0.0283, 0.1302] | 0.1231 [0.0340, 0.2199] | 0.1201 [0.0339, 0.2143] | 0.0600 [0.0200, 0.1000] | 0.1333 |
| Anachronism | 8 | 0.0774 [0.0000, 0.1548] | 0.0774 [0.0000, 0.1548] | 0.0461 [0.0000, 0.0938] | 0.0931 [0.0000, 0.1951] | 0.0893 [0.0000, 0.1900] | 0.0500 [0.0000, 0.1000] | 0.1053 |
| Satiric | 14 | 0.1371 [0.0619, 0.2398] | 0.1514 [0.0762, 0.2538] | 0.1037 [0.0383, 0.2051] | 0.1166 [0.0447, 0.2018] | 0.1177 [0.0516, 0.1969] | 0.0786 [0.0429, 0.1143] | 0.1644 |

**Contrary slice hits at additional cutoffs — test split, n=26 queries — run tag `full26_stepBCD_20261220`.**

| Slice | Queries | Hit@3 | Hit@20 | Recall@1 | Recall@3 | Mean returned | Queries returning nothing |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 26 | 0.4615 | 0.5385 | 0.0462 | 0.0997 | 4.1 | 1 |
| Monosemous | 12 | 0.5000 | 0.6667 | 0.0528 | 0.1292 | 4.6 | 0 |
| Polysemous | 10 | 0.5000 | 0.5000 | 0.0567 | 0.0876 | 3.9 | 0 |
| Anachronism | 8 | 0.3750 | 0.3750 | 0.0208 | 0.0595 | 3.1 | 1 |
| Satiric | 14 | 0.5714 | 0.6429 | 0.0452 | 0.1269 | 3.9 | 1 |

**Contrary diagnostic comparison — test split, n=26 queries, 124 marked passages — run tags `full26_stepBCD_20261220`, `prepush_20261227_132600_contrary`, and `contrary_parity_20261227_145652`.**

| Run tag | MRR [95% CI] | Hit@1 | Hit@10 | Recall@10 | MAP | nDCG@10 | Satiric Hit@1 (n=14) | Queries returning nothing |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full26_stepBCD_20261220` | 0.3558 [0.1987, 0.5000] | 0.2308 | 0.5385 | 0.1289 | 0.0873 | 0.1148 | 0.2143 | 1 |
| `prepush_20261227_132600_contrary` | 0.2203 [0.0857, 0.3707] | 0.1923 | 0.3462 | 0.1450 | 0.0923 | 0.1288 | 0.1429 | 8 |
| `contrary_parity_20261227_145652` | 0.3462 [0.1827, 0.5160] | 0.2692 | 0.5000 | 0.1418 | 0.0958 | 0.1101 | 0.3571 | 1 |

### Similar Retrieval Baseline — `retrieval_similar`

**Similar — all splits (`split=all`), n=168 queries, 1,279 marked passages — run tag `retrieval_similar` (retrieval mode).** Source: `training/out/pipeline_eval/retrieval_similar/summary.json`.

| MRR [95% CI] | Hit@1 | Hit@5 | Hit@10 | Recall@10 [95% CI] | MAP | nDCG@10 | Marked found anywhere |
| :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| 0.7294 [0.6720, 0.7809] | 0.6250 | 0.8631 | 0.9107 | 0.4630 [0.4205, 0.5034] | 0.4060 | 0.4605 | 0.6966 |

### Preliminary Contrary Reranking Ablation

This earlier ablation is preserved as a historical comparison. The canonical baseline for paper drafting is `full26_stepBCD_20261220`.

* **Saved artifacts:**
  * Baseline graph: `training/out/pipeline_eval/contrary_ablation_r1_baseline/`
  * Post-graph bi-encoder: `training/out/pipeline_eval/contrary_ablation_r2_fullpool/`
  * Offline post-graph bi-encoder + repaired CE: `training/out/pipeline_eval/contrary_ablation_r3_ce_offline/`
* **Fixed invariants across runs:** All three summaries contain `26` `split=test` Contrary queries and `98` returned passages (`mean_returned=3.8`, `queries_returning_nothing=3`, `errors=0`, `marked_found_anywhere=0.1452`). Row 3 is a strict identity-preserving reorder of every Row 2 candidate. *(Note: The older Row 1 artifact records `n_returned` per query but stores only the first five passage texts, so full Row 1 text identity cannot be reconstructed, though candidate-count aggregates are identical.)*

**Contrary — test split, n=26 queries, 98 returned passages — historical run tags `contrary_ablation_r1_baseline` (Row 1), `contrary_ablation_r2_fullpool` (Row 2), and `contrary_ablation_r3_ce_offline` (Row 3).**

| Configuration | MRR | Hit@1 | MAP | nDCG@5 | nDCG@10 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Row 1 — baseline graph | 0.2897 | 0.1538 | 0.0764 | 0.1179 | 0.1220 |
| Row 2 — + fine-tuned bi-encoder | 0.3122 | 0.1923 | 0.0801 | 0.1213 | 0.1261 |
| Row 3 — + repaired cross-encoder | **0.3635** | **0.3077** | **0.0908** | **0.1365** | **0.1421** |

**Contrary — test split, n=26 queries, 98 returned passages — historical run tags `contrary_ablation_r1_baseline` (Row 1), `contrary_ablation_r2_fullpool` (Row 2), and `contrary_ablation_r3_ce_offline` (Row 3).**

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

**Contrary — test split, n=26 queries (GPT-4o: n=23 completed queries) — run tags `contrary_ablation_r1_baseline`, `contrary_ablation_r2_fullpool`, `contrary_ablation_r3_ce_offline`, `pareto_openai-gpt-4o`, and `pareto_anthropic-claude-opus-4.5`.**

| Model | Net Rerank Latency | Parameters | Queries | MRR | Hit@1 | MAP | nDCG@5 | nDCG@10 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Row 1 — baseline graph | 0 ms / <1 ms | 33.36M base encoder | 26 | 0.2897 | 0.1538 | 0.0764 | 0.1179 | 0.1220 |
| Row 2 — + bi-encoder | ~12 ms | +33.36M reranker | 26 | 0.3122 | 0.1923 | 0.0801 | 0.1213 | 0.1261 |
| Row 3 — + cross-encoder | ~28 ms | +22.7M CE | 26 | **0.3635** | **0.3077** | 0.0908 | **0.1365** | **0.1421** |
| `openai/gpt-4o` | ~715 ms | Provider undisclosed | 23 | 0.2891 | 0.1739 | 0.0657 | 0.1247 | 0.1248 |
| `anthropic/claude-opus-4.5` | ~3582 ms | Provider undisclosed | 26 | 0.3397 | 0.2308 | **0.0904** | 0.1346 | 0.1313 |

*(Note: The `gpt-4o` artifact covers `n=23` scored queries after three provider errors, with `mean_returned=4.0` across those 23 rows. The Claude artifact routed through an OpenAI-compatible endpoint while retaining the provider identifier in `pareto_meta.model`.)*

**Contrary — test split, n=26 queries (GPT-4o: n=23 completed queries) — run tags `contrary_ablation_r1_baseline`, `contrary_ablation_r2_fullpool`, `contrary_ablation_r3_ce_offline`, `pareto_openai-gpt-4o`, and `pareto_anthropic-claude-opus-4.5`.** GPT-4o slices contain 12 satiric, 11 monosemous, 9 polysemous, and 7 anachronism queries.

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

**Paired Review diagnostic set — n=35 pairs — external report `paired_review_eval_report.json`.** Source: `/Users/matthewreilly/Desktop/scribler_backup/paired_review/paired_review_eval_report.json`.

| System | Sound ROC-AUC | Sound PR-AUC | Sound F1 | Pairwise Sense F1 | Mean Latency | Latency Ratio | Cost / 1k Pairs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `scriblerus_sound.py` | 0.5921 | 0.5934 | **0.5625** | — | 22.7 ms | 1.00× | $0.00 |
| `qwen2.5:3b` Local SLM | 0.4013 | 0.5248 | 0.0833 | 0.2727 | 783 ms | 34.5× | $0.00 |
| `openai/gpt-4o` | **0.6217** | **0.6294** | 0.5000 | 0.6875 | 1,152 ms | 50.8× | $0.59 |
| `anthropic/claude-opus-4.5` | 0.5230 | 0.5549 | 0.4848 | **0.8824** | 1,137 ms | 50.1× | $1.41 |

`scriblerus_sound.py` does not emit a Sense Match, so its Pairwise Sense F1 is blank.

**Architectural takeaways:**
* **Deterministic Sound retrieval:** `scriblerus_sound.py` reaches **0.5625** Sound F1 and **0.5921** overall ROC-AUC at **22.7 ms/pair** and **$0.00** cost, about **51×** faster than the frontier LLMs.
* **Direction and origin:** ROC-AUC is **0.7857** on Poem → Poem, **0.5600** on Poem → Prose after smooth Gaussian stress decay, and **0.9583** on Cold/Hot Sound hops.
* **Acoustic–semantic decoupling:** The semantic-inflation check is **−0.2132**, so Sound does not leak Sense.
* **Model baselines:** `qwen2.5:3b` (Local SLM) reaches **0.0833** Sound F1 and **0.4013** ROC-AUC at **783 ms**. `openai/gpt-4o` reaches **0.5000** Sound F1, **0.6217** ROC-AUC, and **0.6875** Pairwise Sense F1 at **1,152 ms** and **$0.59 / 1k pairs**. `anthropic/claude-opus-4.5` reaches **0.4848** Sound F1, **0.5230** ROC-AUC, and **0.8824** Pairwise Sense F1 at **1,137 ms** and **$1.41 / 1k pairs**.
* Offline research notes live in [`docs/RESEARCH_NOTES.md`](docs/RESEARCH_NOTES.md).

**Slice highlights:**
* **Poem → Poem:** Sound ROC-AUC **0.7857** on the unchanged Verse → Verse path.
* **Poem → Prose:** Sound ROC-AUC **0.5600** after the hard ±25% stress cutoff was replaced with smooth Gaussian length-ratio decay.
* **Cold/Hot Sound hops:** Sound ROC-AUC **0.9583**.
* **Semantic inflation check:** **−0.2132**. Pairs marked Sense without Sound score below Neither, so the phonetic channel shows no semantic leakage.

**Retriever vs. post-retrieval verifier:**
* Claude Opus 4.5 is a strong **post-retrieval verifier**. Given a pair that has already been selected, it reads Sense well (**0.8824** Pairwise Sense F1). That is an O(1) judgment on one candidate. It is a poor acoustic judge (**0.4848** Sound F1) and remains about **50×** slower, at **$1.41 / 1k pairs**, than the local deterministic retrieval channels (**22.7 ms**, **$0.00**).
* The local Sound and Sense channels are **retrievers**. They rank the archive cheaply. A frontier model is better reserved for checking a short list after retrieval.
* On the **n=22** cross-genre pairs, leave-one-ask-out Ridge (α=100) looks strong in-sample (**0.7436** ROC-AUC) and collapses when an Ask is held out (**0.0769**). The zero-shot deterministic cross-genre features (**0.4615**) generalize better on this sample. A learned cross-genre ranker should wait for a larger cross-genre corpus.

### Prosody / Sound@k Evals & Ablations

`training/eval_sound.py` is the verse Sound instrument. Leave-one-poem-out Ridge holds out one poem at a time and ranks Sound candidates for the held-out poem. These results are separate from the Contrary retrieval benchmark above.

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

**Leave-one-poem-out Ridge (v1, historical).** Held-out poems: Scriblerian-5 n=478 queries, All-6 n=678 queries. Run tag `prosody/ridge_lopo/v1`; Ridge values are from `training/out/prosody/ridge_lopo/v1/report.json`, and Defaults and Calibrated values match `training/out/prosody/ridge_ablation_rhyme/v1/side_by_side.json`.

| Policy | Scriblerian-5 MRR | Scriblerian-5 Sound@5 | All-6 MRR | All-6 Sound@5 |
| :--- | ---: | ---: | ---: | ---: |
| Defaults | 0.4970 | 0.6236 | 0.4573 | 0.5845 |
| Calibrated | 0.6844 | 0.7973 | 0.6337 | 0.7615 |
| Ridge / unweighted (α=100) | **0.6944** | **0.8094** | **0.6474** | **0.7695** |

Calibration and Ridge both lift verse Sound retrieval well above the default mix.

**End-rhyme ablation.** Removing `end_rhyme` is the largest prosody cut. On the v4 Ridge leave-one-poem-out run, Scriblerian-5 MRR falls from **0.6410** (n=678 queries, 6 poems) to **0.1987** (n=474 queries, 6 poems) when end-rhyme is removed. The internal artifact key remains `scriblerian_5` for v3 and v4, although those versions include 6 Scriblerian poems.

**Leave-one-poem-out held-out poems — run tags `prosody/ridge_ablation_rhyme/v2`, `v3`, and `v4`.** Rhyme-in uses α=100. The v2 and v3 rhyme-out values use their best α=1; v4 rhyme-out uses α=100.

| Ablation | Rhyme-in MRR | Rhyme-out MRR |
| :--- | ---: | ---: |
| v2 Ridge LOPO, Scriblerian-5 | 0.6900 | 0.2258 |
| v3 Ridge LOPO, Scriblerian-5 | 0.6392 | 0.2098 |
| v4 Ridge LOPO, Scriblerian-5 | 0.6410 | 0.1987 |

**Feature ablations on v4.** Dropping contour lowers Scriblerian-6 MRR by **0.0093** and Arbuthnot MRR by **0.0236**, so contour stays. Assonance and vowel are effectively interchangeable (difference within **0.01** MRR); v4 keeps vowel. Added stress-onset and line-stress-sequence features do not improve the locked v4 mix (Scriblerian-5 MRR **0.6327–0.6376** against a **0.641** baseline).

**Matched Sound sample against a zero-shot LLM** (`n=140`, same-poem pool ≤ 12; run tag `prosody/ridge_v4_final`, source `training/out/prosody/ridge_v4_final/llm_baseline_benchmark.json`):

| Policy | MRR | Sound@5 | nDCG@5 |
| :--- | ---: | ---: | ---: |
| Defaults | **0.8929** | 0.9714 | 0.7383 |
| Calibrated | 0.8862 | 0.9857 | 0.7974 |
| Ridge v4 LOPO | 0.8819 | 0.9786 | 0.7999 |
| Zero-shot `gpt-4o-mini` | 0.8615 | **1.0000** | **0.8407** |

On that matched sample the local Sound policies already rank verse echoes at least as well as the zero-shot LLM on MRR, at a small fraction of the latency.

**Cross-genre Paired Review ablations** (`n=22`; external report `paired_review_eval_report.json`):

| Variant | ROC-AUC |
| :--- | ---: |
| Full cross-genre features | 0.4615 |
| Without cadence | 0.4615 |
| Unweighted texture | 0.4359 |
| Semantic cosine | 0.3504 |

Cadence does not change the cross-genre result. Semantic cosine is the weakest of these variants. The Smooth Gaussian stress-length decay is the change associated with the **+0.0724** Poem → Prose AUC gain.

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

> **Public Repo vs. Full Artifact Setup:** A fresh clone includes all source code, evaluation harnesses, and SVG figures, and runs baseline retrieval out of the box (the fine-tuned Contrary bi-encoder fails open safely when `training/out/contrary_embedder` is absent). To reproduce the **Row 3 neural-reranking configuration** (canonical baseline `full26_stepBCD_20261220`, `MRR 0.3558`; historical frozen-pool replay `contrary_ablation_r3_ce_offline`, `MRR 0.3635`), restore the fine-tuned bi-encoder checkpoint, Cross-Encoder weights, shared Sense/Sound pads, and corpus dump from [`MartinScriblerus/ScriblerBot-data`](https://github.com/MartinScriblerus/ScriblerBot-data) (or regenerate them via `training/`).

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
  * For logging-only harvest after pad freeze, `eval_pipeline --mode full` emits `[##fine-tuning-log]` candidate lines for zero-hold foils and unranked asides (do not treat these as live claim changes). See [`TODO.md`](TODO.md#senseir) (§3.3).

---


### Sense IR (`Pad Metrics & Figures`)

| Runner | Scope | Output |
| :--- | :--- | :--- |
| `python -m training.eval_pipeline --mode retrieval\|full` | Corpus / Research vs. pad gold | `training/out/pipeline_eval/<run>/` + **`training/out/sense_ir/<run>/figures.html`** |
| `python -m training.eval_sense_pad` | Hermetic pad-pool Sense SLM cliff | **`training/out/sense_ir/hermetic_sense_pad/figures.html`** |

* **Metrics & reporting:** Tracks `Hit@5`/`@10`, `Recall@k`, `Precision@k` (floor), `MRR`, and `MAP` (`nDCG@5`/`@10` activates once Motif-fit ranks `1 = best` are present on the pad). Report **Similar** and **Contrary** separately, breaking out Match kind and Satiric tags when available. Sound IR (`training/eval_sound.py`) is a separate instrument—never overwrite its metrics or figures.
* **Ablation roadmap:** Standard leave-one-out ablations are planned across the Research RAG pipeline (*synonym invent → period pull [ECCO/DNB] → conceptual poles → window generation [sentence · verse unit] → claim*; see [`TODO.md`](TODO.md#senseir)). Currently, only the nested **Contrary** gate switches (`training/sense_ablation_markers.py`) and baselines are wired—do not wire Similar leave-one-outs until Contrary gold freezes. Day-to-day Similar checks use `--mode retrieval`. Contrary Motif gold needs `--mode full --relations opposite`.

#### Ablation Roadmap & Rules

Standard IR terminology uses **ablation** (avoid informal *"peel"*). Primary metrics measure **leave-one-out** impact of each stage against the full desk across the Research RAG pipeline (*synonym invent → period pull [ECCO/DNB] → conceptual poles → window generation [sentence · verse unit] → claim*; narrative order follows the pipeline, though cut order does not affect leave-one-out numbers).

* **Current wiring:** Only nested **Contrary** gate switches (`CONTRARY_GATE_ABLATIONS` + `SCRIBLER_CONTRARY_ABLATION` in `training/sense_ablation_markers.py`) and baselines are runnable today (see *Contrary Ablation Evaluation Notes → How to Run Locally*). Do **not** wire Similar leave-one-outs until Contrary gold freezes.
* **Runtime & honesty (`A1`):** Full-desk runs take `~4–5 min/Ask`—prefer `retrieval` / pad-pool day-to-day and sample for `full`. Note that `--mode retrieval` defaults to Similar; `retrieval` + `opposite` is **not** equivalent to live Motif-only Contrary (always use `--mode full --relations opposite`).
* **Similar thresholds & widen stops:** Similar uses `0.40` for both consideration and Motif-less Matches by default (see *Similar Claim Bars*). Motif-held desks still check ECCO `period_spelling` and then **stop** before running slow `period_fork` generation.

---

### Fine-Tuning Roadmap (Distinguishing the Two Paths)

Contrary already uses a live fine-tuned post-graph bi-encoder plus cross-encoder (**Row 3**). By contrast, the base `thenlper/gte-small` model used for Sense retrieval and PostgreSQL vectors remains stock (with score-level calibration)—Sense-pad rows do not fine-tune it today.

If a future base Sense-encoder fine-tune is approved after labels, freeze, baselines, and ablations (see [`TODO.md`](TODO.md#senseir) §7):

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
# Copy the cache before running either ablation; use a new run tag for each run.
(
  EVAL_TMP="$(mktemp -d /tmp/scribler_eval.XXXXXX)"
  cp foil_cache.json "$EVAL_TMP/foil_cache.json"
  export SCRIBLER_OLLAMA_CACHE="$EVAL_TMP/foil_cache.json"
  export PYTHONHASHSEED=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  export SCRIBLER_CONTRARY_ANCHOR_INVENT=0

  # Disable a single gate (combine multiple with commas: weak_anti,foreign_axis,ask_surface,ask_ce_rank)
  # Registry: training/sense_ablation_markers.py → CONTRARY_GATE_ABLATIONS
  SCRIBLER_CONTRARY_ABLATION=weak_anti python -m training.eval_pipeline \
    --pad contrary_gold_enriched.jsonl --mode full --relations opposite \
    --split test --limit 100 --seed 42 --run "contrary_weak_anti_$(date +%Y%m%d_%H%M%S)"

  # Restore the legacy hard drop for the foreign-axis gate
  CONTRARY_FOREIGN_AXIS_HARD=1 python -m training.eval_pipeline \
    --pad contrary_gold_enriched.jsonl --mode full --relations opposite \
    --split test --limit 100 --seed 42 --run "contrary_foreign_axis_$(date +%Y%m%d_%H%M%S)"
)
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
# Full Contrary desk baseline: use the temporary-cache command under
# "Reproducing the Current Live Contrary Reranker Safely" above.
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
* **Output ranking:** After final Contrary capping and fair-strata selection, `_rerank_contrary_output()` reorders the returned list using the fine-tuned bi-encoder (`SCRIBLER_CONTRARY_RERANK=1`) and the cross-encoder (`CONTRARY_OUTPUT_CE=1`). `_contrary_ce_pair_query` prefers the verified `contrast_sentence`, then falls back to the foil and shared axis opposite the Ask. The separate Ask-rank cross-encoder uses `{foil}: opposite of {ask}`. `_apply_contrary_gate_penalties()` then applies gate penalties: offline evaluation can drop relaxed-gate lines, while the live desk only reorders them. (Legacy Ask-CE helper fields remain in the codebase but are excluded from post-graph ablation trajectories.)
* **Cross-encoder repair:** On affected Torch/Transformers CPU stacks, memory-mapped MiniLM weights can return `NaN` for every pair. Live search defaults to `_contrary_ce_probe_and_repair()` (`CONTRARY_CE_REPAIR=1`), verifying finite probe scores and falling back without reranking if inference still fails (`CONTRARY_CE_REPAIR=0` restores the diagnostic no-repair path). Output CE scores themselves affect rank order; the subsequent gate-penalty filter can still drop relaxed-gate lines in offline evaluation.
* **Terminology (`Neighbor`):** Replaces the earlier term *"cousin"* for words near the Ask in embedding space or WordNet (synonym, parent, child, or sibling). Identifiers reflect this (`wn_taxonomic_relative`, `neighbors_only`, `contrary_ask_neighbor_stems`), while legacy `OLLAMA_COUSIN_VERIFY_*` and `SCRIBLER_COUSIN_OLLAMA` environment variables remain supported.
* **Regression check:** Re-run the full suite with `python -m pytest -q` (`training/` and `tests/`) after pipeline changes, pointing `SCRIBLER_OLLAMA_CACHE` at a temporary copy. The December 27, 2026 run had **928 passed, 3 skipped, 2 xfailed**. Similar consideration and Motif-less Matches both default to `0.40`. Log any new failures alongside the ablation switch that produced them.

---
