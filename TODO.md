# TODO

Open checklists for Sound, Sense/IR, and Sanity/Product. Methods and frozen scores live in [`TOOL_METHODS.md`](TOOL_METHODS.md). Setup lives in [`README.md`](README.md).

Sense labeling, ablation, and hard-case notes that remain are in **Sense/IR** below.

## Current status — December 27, 2026

### Completed

- [x] Restore evaluation-parity behavior for `SCRIBLER_CONTRARY_ANCHOR_INVENT=0`: December 20 invention prompts and schema, `num_predict=768`, 2 invention spins, 2 reinvention rounds, contrast check, and 7-passage desk cap. Keep the live default at `SCRIBLER_CONTRARY_ANCHOR_INVENT=1`.
- [x] Verify the full test suite: **928 passed, 3 skipped, 2 xfailed**.
- [x] Preserve `training/out/pipeline_eval/full26_stepBCD_20261220` as the canonical Contrary baseline (test split, n=26; MRR 0.3558, Hit@1 0.2308).

### Paper drafting

- [ ] Draft the main Contrary results from `full26_stepBCD_20261220` and Similar results from `retrieval_similar` (all splits, n=168), naming each split, query count, and run tag.
- [ ] Report slice sizes and 95% bootstrap confidence intervals; present small-slice findings as descriptive.
- [ ] Label the earlier 98-passage reranking ablation and v1 Sound Ridge results as historical when citing them.

### Remaining evaluation work and post-paper tasks

- [ ] Eliminate the remaining **48** cache misses recorded in the temporary cache of `contrary_parity_20261227_145652`, then confirm zero new nested `entries` and compare rankings against `full26_stepBCD_20261220`.
- [ ] After the paper, warm a separate v2 cache under `SCRIBLER_CONTRARY_ANCHOR_INVENT=1` for full live-to-eval parity. `training/eval_pipeline.py` currently forces the flag to `0`, so this requires an approved way to select live mode.
- [ ] Keep `foil_cache.json` and all frozen `training/out/` baselines unchanged when creating new evaluation runs.

---

## Sound

# Sound / prosody — TODO & strategy (verse ↔ prose)

**Status:** planning checklist only. Not live ranking code.  
**Locks:** keep **dual independent retrievers** (sense embedding vs symbolic sound); compose with **path labels** (echo / opposite-chime / orthogonal / opens-other-motif), never one fused score — `TOOL_METHODS.md`, `Safe_SoundSense_Harness.md`.
**Sense FT stays separate:** `TODO.md` does not retune prosody.  
**Publishable baselines / agreement / fusion foil:** [Sanity/Product](TODO.md#sanityproduct).  
**Metric name to keep:** **`Sound@k`** (holdout MRR / Recall@k / MAP for phonetic–prosodic retrieval).

---

## How to integrate Sound across prose and poetry (held design)

Do **not** invent fake feet on prose or dump prose into phonetic neighbor retrieval under the verse scorer.

| Channel | Unit | Role |
|---|---|---|
| **Sound-line** (live) | Poetic line + annotated prosody tape | Scansion, couplet phonetic retrieval, structural end-rhyme, calibrated weights / Pass A·B |
| **Sound-sentence** (planned) | Sentence = period (enjambment OK) | Portable echoes: assonance, consonance, alliteration, stress clumps, soft near-rhyme — **including** terminal chime **without** couplet privilege |

**Current priority / veto policy:**

| Situation | Who leads |
|---|---|
| Verse scansion / couplet phonetic retrieval | **Line channel** (sentence may propose kin) |
| Verse ↔ prose sound path | **Sentence channel only** — line channel **silent on prose** |
| Prose ↔ prose | Sentence channel; **noise filter** vetoes note/glossary floods |
| Glossary / `lemma: gloss` notes | Phrase / exact sense matcher — not a sound channel |

**Practical bridge (when built):** scale maps, not one list — line↔sentence, couplet/stanza↔paragraph. Soft veto + form detector (`verse` \| `prose` \| `note`) before any RRF of ranks. Ablate line-only / sentence-only / both / veto on·off before claiming the design in a paper.

**Today’s code posture:** default phonetic neighbor retrieval from a line (`from_line=true`) scores **poem + play**; the separate **Prose** toggle searches prose through cola windows. Cold Sound Search scores every eligible verse line. Sense-card follow-ups and Explore hops stay on the 2,500 shortlist. Typed sound search may touch prose tables for named or long queries, but thorough verse search does not add prose: that remains a Sound-sentence job. The 2,500 full-score cap is a shortlist led by uncommon phones. A shared word or a rhyme can enter, but it does not skip the phonetic floor. A perfect rhyme, a shared coda (near rhyme), and a shared vowel with a real coda (assonance) all count, at the line end and inside the line against the rhyme word. A perfect rhyme ranks above the other two. A bare vowel with an empty coda does not match every word that uses that vowel. Length is not an automatic gate (an explicit syllable band still is). Sound@k still calls `phonetic_similarity` with Pass A deferred off.

---

## Speedrun TODO — current Sound design debt

Ordered for payoff. Fix hygiene before new channels. **No ranking-code chase until sense gold grades freeze** (hygiene docs OK).

### A. Retrieval hygiene (live `prosody_analyzer` / `scriblerus_sound`)

1. **Phone bigrams are N=2, stress-stripped, rarity-weighted Jaccard** — a pair of common phones counts 0.35, a mixed pair 1.0, a pair of rare phones 1.6. Common digrams still contribute, so a real run of ordinary phones does not go to zero. Corpus IDF was not added (it would need a second index and would move whenever the archive grows).
2. **No N→N−1 / skeleton backoff** — low bigram overlap only multiplies the score; then phonetic floor drops the hit. Document floors; add a measured backoff only if empty neighbor rates stay high after (1).
3. **Content-phone concat skips function words then glues neighbors** — false cross-gap bigrams. Prefer within-word bigrams for scoring (offline interior-phone pattern already does) or insert an explicit boundary token.
4. **Tokenization `\b\w+\b`** — breaks contractions; strips hyphen compounds. Align with a single clean-word policy before CMU.
5. **Homographs always first pronunciation** — heteronyms silently wrong. Log multi-pronunciation rate; optional context later — not first.
6. **OOV** — live path approximates via grapheme heuristic; prosody annotation UI OOV drops phones (false adjacency). Unify: approximate or mark gap; never silently splice neighbors.
7. **Self / near-self** — line-seeded retrieval uses exclude id + text-overlap ≥ 0.75; typed sound search does not. Require exclude on line-seeded UI; consider overlap filter for identical lines.
8. **Prose tables** — keep line-seeded retrieval verse-only until Sound-sentence; for typed sound, tag form in results and cap note/category floods (noise-filter precursor).
9. **Stored `prosody_vector`** — written on ingest; live sound **re-analyzes** text (correct). Do not pretend blob cosine is **Sound@k**. Cap / document the 20-phone truncation if anything ever reads the blob for IR.
10. **Word windows (6–24)** — only named non-verse queries. Audit unique-span cherry-picks; disable or tighten if prose self-slices dominate.

### B. Annotation / gold / eval

11. **Prosody gold is verse** (`sound_corpus.jsonl` — lines, links, tape). Keep calibrated weights and **Sound@k** on that unit; do not dilute with prose marks until sentence-channel gold exists.
12. **Sense gold ↔ sound attach** — same normalized Club text + source; prosody marks attach later without redoing Sense judgments. Keep a first-class `form` distinction (`verse` \| `prose` \| `note`) when evaluating; see `TODO.md`.
13. **Eval split** — hold **Sound@k** / MRR / MAP (`eval_sound.py`) separate from sense@k. Cross-check: sense@k on sound gold should stay low if channels are separate.
14. **Pass A / Pass B** — frame vs in-line chime. Any prose lane must not break verse Pass A admission or calibrated weights.
15. **Figures** — sound neighbors vs sense on high couplet pairs stay diagnostic; do not merge into one brightness figure.
16. **Annotator agreement** on links / feet — see [Sanity/Product](TODO.md#sanityproduct) §1.

### C. Build when A–B are honest

17. **Sound-sentence feature recipe** — period-bounded spans; portable mid-line cues only; no meter-template admission on prose.
18. **Form detector + soft veto** — log disagreements; prefer soft down-weight over hard kill so ablation can see sentence-only wins.
19. **Noise filter** — “top-10 are 90% notes / prose” diagnosis.
20. **Ablation matrix** — sense-only; +line; +sentence; +both; veto on/off; filter on/off — on hand-labeled **path labels**, not raw %.
21. **Early-fusion foil** vs late path labels — [Sanity/Product](TODO.md#sanityproduct) §3.

---

## Strategy tracks

### 1. Fine-tuning

| Do | Don’t |
|---|---|
| **First:** sense gold FT on gte-small / optional CE after freeze + ablations (`TODO.md`) | Fuse sound features into the sense embedding |
| **Sound “FT” = calibrate, not neural (near term):** ranking weights from annotation quizzes; rhyme prior; scansion prior | RiTa or a second neural phone encoder “because IR” |
| **Later sound learnable (only if calibrated ceiling is clear):** small reranker over **hand features** with poem holdout | End-to-end phone LM that erases annotator stress authority |
| **Preference data:** phonetic-retrieval keep/skip, link types, path labels once stable | Train on sense motifs as if they were sound gold |

**Order:** annotation quality → **Sound@k** baseline → weight calibrate → (optional) feature reranker → only then any neural sound experiment.

### 2. Prosody × meaning (path labels — not a satire detector)

**Better than a binary “irony detector”:** keep **named path labels** so failure is visible.

| Path label (UI chip) | Signal | Use |
|---|---|---|
| **Echo** | Sense near query **and** sound locks | Motif line/sentence that fits |
| **Opposite chime** | Sound locks; sense in opposite band vs query | Cadence with contrary motif |
| **Orthogonal** | Strong sound; sense neither near nor opposite | Chime without kinship — failed re-entry |
| **Opens another Motif** | Sound neighbor pulls toward a motif that isn’t this query | Sense A → sound Z → sense B |
| **Faint chime** | Sound kinship below trust floor | Thin phonetic neighbor |
| **Satiric** (sense gold flag) | Voice / inverted wisdom — stacks with evidence type | Annotation + eval strata only — **not** a sound score |

**Rules:**

- Sound may **label** sense hits; it must **not** rewrite sense similarity.  
- Satire ≠ “low sense + high sound” alone — need motif / satiric gold. Sound is a **witness**.  
- Path-label × satiric strata: report **n** and CIs; descriptive only ([Sanity/Product](TODO.md#sanityproduct) §7).  

### 3. Reading across prosody-mapped gold (verse annotation → prose match)

**Goal:** verse prosody gold remains authority for **line** craft; prose matches only through the **sentence** bridge when the echo is portable.

| Step | What |
|---|---|
| **Gold** | Verse: links, feet, contour, joins. Sense: query↔passage with optional `form`. Prose sound gold: rare, deliberate sentence-echo pairs (not Variorum notes). |
| **Index** | Line index for phonetic neighbor retrieval; future sentence index for portable cues — DF/IDF so unique windows die and function-noise is cut. |
| **Query** | Seed verse line → Pass A/B on verse. Optional “also prose” runs **Sound-sentence only** into prose tables; **separate lane**, never interleaved unsorted with couplet locks. |
| **Align** | Scale map for UI: prose sentence beside verse line; do not paint iambs on prose chapters. |
| **Eval** | (a) **Sound@k** verse holdout unchanged; (b) tagged verse→prose recall@k on hand pairs; (c) fool-line rate (weak prose flooding). |

---

## UI path layer (product — after numbers; design lock)

- Chips on phonetic neighbors: **Echo / Opposite chime / Orthogonal / Opens another Motif / Faint chime**  
- Short **breadcrumb trail** (query → seed line → followed neighbor) for backtrack — not a graph  
- No path controls in the query box; no live “satire” chip from path labels  

---

## Phase order (Sound)

1. **Now (docs / parallel):** Hygiene notes; keep line-seeded retrieval verse-only; finish sense grades.  
2. **Then:** **Sound@k** + calibrated weights trustworthy; Pass A/B invariants tested; annotator agreement subset.  
3. **Then:** Sound-sentence recipe + form detector + soft veto + noise filter; ablate; fusion foil.  
4. **Later:** Optional feature reranker; verse→prose lane; RRF only when separate ranks exist.  
5. **Not:** Fake feet on prose; notes as sound channels; fused sense∪sound embedder; MegaIndex.  

---

## One-line motto

Verse owns scansion; **sentence-sound is the shared bridge**; path labels name echo and failure; calibrate before you train; prose joins only when the noise filter holds; **Sound@k** stays the named metric.


---

## Sense/IR

# Sense IR — RAG pipeline, ablations, and a single research story

> **Editor note (summary draft).** Working summary for a later fill/edit pass.
> Wording, emphasis, and examples may change. Runtime retrieve is **unchanged**
> by the markers that point here. This draft reframes ablations around the
> under-the-hood Research RAG pipeline (invent → pull → sift → window → claim),
> not around recent bug chapters.

**Terminology.** **Ablation** = run with one component removed (or nulled) and
compare IR metrics. Informal “peel” is not used in project docs.
For **papers / legitimacy** (query not “Ask”, gold judgments not “pad”, path
label not “hop”; keep **Sound@k**): [Sanity/Product](TODO.md#sanityproduct).

**Companions.** [Sense/IR](TODO.md#senseir) ·
[Sense/IR](TODO.md#senseir) · [`README.md`](README.md) ·
[`TOOL_METHODS.md`](TOOL_METHODS.md) (Pipe B detail) · inert registry
`training/sense_ablation_markers.py` ·
[Sanity/Product](TODO.md#sanityproduct).

---

## 1. Motif, synonym, concept, window (not the same)

These names mark **different products** of the desk. Collapsing them obscures
both the pipeline and the ablation story.

| Term | What it is | What it is not |
|---|---|---|
| **Motif** | The research idea the Ask is about. Similar / Contrary gold and Motif-fit ranks judge Motif. | Not a probe string; not a span of text |
| **Synonym / Motif fork** | Same-side *invent*: a period (or near) word that means the Motif so sterile modern Asks can pull Club material (`unify` → `unite` / `union`) | Not the Motif; not a Contrary pole |
| **Concept / pole** | Opposite-side *reckoning*: a structured opposing idea (`concept` + `quality` + `cues`), verified, then retrieved and evidence-ranked | Not a synonym; not “low Ask cosine” |
| **Window** | The unit scored and shown once a cue seats: Motif-bearing **sentence** (prose/note) or **verse rhyme-unit / couplet** | Not the Motif; generated *after* pull |

**Order of operations (dependence):**

1. Ask names the **Motif**.  
2. Retrieve on the Ask.  
3. If thin: invent **synonyms / Motif forks**; widen with **period pull** (ECCO vocab, DNB aliases) and sifted neighbors.  
4. Contraries: Motif → optional synonym → invent **opposing concepts** → verify kind → probe → evidence tiers → claim.  
5. Only then generate the **window** (sentence or verse unit) and score Ask / Motif fit there.  
6. Credential Matches: Motif / period / DNB / concept seat (or high unsupported Ask bar) — not “any synonym appeared” and not “any span cleared 0.40.”

**Similar Ask bars (do not conflate):**

| Bar | Value | Means |
|---|---|---|
| Consideration (`claim_sim`) | **0.40** (tune popout can raise) | Score / Not Followed / sentence boost |
| Unsupported Matches (`unsupported_approve_sim`) | **0.40** | Motif-less bare Ask-cosine may enter Matches only here (returns `claim_sim()`) |

Windowing cannot lead invent. Synonym invent cannot replace conceptual poles.
Embedding-only near-zero is not Contrary reckoning.

---

## 2. The Research RAG pipeline (what ablations cut)

Club Motif IR is not bare Ask-cosine. The live desk is a **pipeline**:

```
Motif (Ask)
  → invent same-side synonyms / Motif forks          [Similar]
  → invent opposite-side concepts / poles + verify   [Contrary]
  → pull material (Ask retrieve + ECCO + DNB + widen)
  → sift (neighbor / morphology hygiene; Motif seat bar)
  → generate window (prose sentence · verse rhyme-unit)
  → score + claim Matches
```

**ECCO** and **DNB** are **pull channels** in that pipeline — not decorative
period features. Motif-fork invent is the LLM **synonym** channel feeding the
same pull→sift stack. **Conceptual poles** are the Contrary half of invent.
**Window generation** defines the IR object (what Ask cosine and the reader see).

**GUARDRAIL — do not harm Similar while fixing Contrary.** Ablation markers and
latency hooks on Similar helpers (`_similar_period_*`, Motif seat, synonym invent)
are intentional and stay. Runtime patches for Contrary invent / multi-foil /
probe stalls must use Contrary-only branches (see `_run_sense` `contrary_thin`
fork and antithesis probes). Changing Similar floors, Motif-fork invent, period
pull ranking, or Match seat rules as a side-effect of a Contrary bugfix is a
regression — keep paths separate even when they share a file.

**Eval honesty — A1 `retrieval` ≠ live Contrary pull.** Live Contrary skips the
Ask corpus scan (`contrary_probe_only`) and retrieves Motif-lemma probes only
(`motif_only=True` → invent → verify → antithesis probe → evidence).  
`python -m training.eval_pipeline --mode retrieval` still calls
`search_literature(..., relation=…)` — fine for **Similar** A1; for
**opposite** it scores Ask-corpus / embedding-opposition candidates, **not**
the Motif-pole set the desk shows. Use `--mode full --relations opposite` for
real Contrary Hit/MRR. Default A1 relations stay `similar` for that reason.
Do not treat A1-opposite numbers as A5 (conceptual poles) evidence.

**Subphase policy (do not explode the matrix).** Remainder regex, soft garbage
sense, CE shortlist, cue-not-query, repeats-Ask routing = **A5 subphases** —
document and sample-diagnose; do **not** add each as a full-desk leave-one-out
row. Leave-one-out A3–A6 stays unwired until Contraries gold/ranks freeze
(§6 / `TODO.md`).

**Contrary CE sift (optional stage).** After invent fan-out is real, a small
cross-encoder reranks a **per-pole shortlist** of already-retrieved candidates
(`CONTRARY_CE=1`, `@@C7`/`@@C8` prints). Query = Ask+pole, passage = line.
Never wired into Similar retrieve or Motif-fork invent.

Primary ablations cut **stages**. Subphases inside each stage are real and
documented in §3; they are **acknowledged complexity**, not a second matrix of
full-desk Ollama runs.

---

## 3. Subphases (what actually happens — and how ablations navigate them)

Each headline cut (A3–A6) removes a **stage**. Inside every stage the desk
already runs several quality / text-idiosyncrasy steps. For IR metrics and a
single story:

- **Primary table:** leave-one-out of the whole stage vs full desk (A2).  
- **Honesty in write-up:** name the subphases so readers know what “−synonym
  invent” or “−window” actually disables.  
- **Nested sub-cuts:** optional later diagnostics on a **small** Ask sample —
  not part of the default matrix (Ollama ~4–5 min/Ask). Prefer logging which
  subphase dropped a cue over multiplying ablations.

### 3.1 Same-side synonym invent (A3) — quality before pull

Sterile modern Asks rarely seat Club Motif on the Ask string alone. The desk
**invents period synonyms**, then only the survivors become retrieve probes.

| Subphase | What happens | Failure mode if weak |
|---|---|---|
| **Invent** | Ollama proposes Motif-fork strings (`_llm_period_forks` / Similar prompt) | Empty invent; modern coinages; social “Wits” overindex |
| **ECCO correct** | Single-edit / transposition fix against period freqs (`_correct_period_forks`) | Misspelled invent never matches Club orthography |
| **same_meaning verify** | Second Ollama pass: keep only terms judged true synonyms of the Ask | Related-topic junk kept as Motif kin |
| **Archive-sense filter** | Club sentences for the fork must still support the Ask Motif | True period synonym dropped when Ask never appears in archive (sterile Ask tension — fail-open rules matter) |
| **Refill** | If fewer than `PERIOD_FORK_MIN_KEEP` survivors, invent again with rejected words banned | Thin Motif window (one cue only) |
| **Shape + fan budget** | Shape gate + `STERILE_FANOUT_MAX` before search | Runaway probe loops |
| **Probe retrieve** | Search accepted forks; stamp `period_fork`; score with `window_query=fork` | Motif cue seats but swamp head still shown/scored |
| **Post-seat sift** | Cue-stripped Ask, period-only cap, sentence Motif floors | Exact/period overindex (Intelligence → social Wits) |

**Ablation navigation.** A3 kills the stage at invent (empty fork list) so verify /
archive / refill never run — that is the right primary cut for “does synonym
invent earn keep?” Optional later diagnostics (sample only): verify-off vs
archive-filter-off, if the paper needs to separate invent quality from Club
sense gating. Do **not** confuse A3 with ECCO word-bank pull (A4) or modern
`semantic_neighbor` widen — those are different channels.

### 3.2 Period material pull (A4) — ECCO and DNB as pipeline channels

Period pull is how **non-Ask strings** enter the widen neighborhood before sift.

**ECCO / `period_vocab` channel**

| Subphase | What happens |
|---|---|
| Cache load | Offline ECCO freqs into the Sense word bank (`_hf_word_bank`) so period words the modern tokenizer never learned can still be neighbors |
| Neighbor propose | Ask-near words attested in period counts, typed `period_vocab` |
| Sift | Widen gates + sterile-neighbor / morphology / letter-shape hygiene (junk paths burn budget) |
| Retrieve | Surviving probes search Club like any widen query |

**DNB alias channel**

| Subphase | What happens |
|---|---|
| Resolve | Offline DNB-style entity/title aliases → probe strings (`_dnb_alias_queries`) |
| Widen OK | Semantic allow when stems diverge (Friends ↛ Quakers still must pass sense gate) |
| Hold | `dnb_alias_hold` seats person/title Motif; adjacent-name lock — not a free keyword dump |

**Ablation navigation.** A4 is one **pipeline-stage** cut: period material never
enters pull→sift. Because person Motifs and vocab Motifs fail differently, wire
**ECCO vs DNB as strata or light sub-cuts** under A4 — same story chapter, not
peer thesis chapters beside invent and poles. Sift/orthography stays under A4
(and A3’s fan budget), not a headline ablation. Interaction note: Motif-fork
invent also uses ECCO correction (§3.1); leave-one-out A3 vs A4 still attributes
credit cleanly; a cumulative ladder would entangle them.

### 3.3 Contrary conceptual reckoning (A5) — what the step actually does

Contrary is not “retrieve farthest from the Ask.” It is automated **conceptual
reckoning** then evidence-gated retrieve. (Detail also in
[`TOOL_METHODS.md`](TOOL_METHODS.md) Pipe B.)

| Subphase | What happens | Failure mode if weak |
|---|---|---|
| **Hand map first** | `_MOTIF_ANTONYMS` when present — deterministic bootstrap | Unmapped Asks never reach invent |
| **Optional Ask synonym** | Period word that *means* the target (same-side), to anchor invent | Loose trait treated as synonym |
| **Sense / direct antonym** | Verb and noun senses both kept when both are real; direct antonym when one POS | Dropping one POS loses Club seats |
| **Characteristic poles** | If no direct antonym: reverse primary qualities → structured `{concept, quality, cues}` | Incidental trait poles (bustle for collapse) |
| **Parse + dedupe** | Validate JSON; drop target restatements / non-words | `malformed` invent status |
| **Neighbor filter** | Drop Sense-SLM near neighbors (butterfly→moth) even if labeled antonym | Neighbors-only desk |
| **Kind verify** | Batched Ollama: `same_kind` false and `opposes` true; prune cues; period-term for later senses | Same-kind “antonyms”; empty cues |
| **Query choice** | Ordinary pole searches the pole; if pole *repeats the Ask* (below), search cues that do not (`white`, `black`) | Empty Chromatic-class desks |
| **Retrieve + round-robin** | Each concept retrieves; poles share the reading window so one pole cannot drown others | Land/thrift drowning substance couplets |
| **Evidence tiers** | Quote from the passage: **strong** (pole word) · **semantic** (contrary_read keep) · **dense** (embedding-only) (Ask ≤ ceiling, no concept evidence) · **association** (weak) | One cue word / same-kind stems counting as opposition |
| **Claim / reinvent** | Hold needs evidenced opposition; reinvent poles (budgeted) until enough holds or exhausted | Closing on embedding-only near-zero alone |

#### What “pole repeats Ask” means

Not “the pole is synonymous with the Ask.” It means the **pole string contains
an Ask content word as a substring** (Ask word length ≥ 5), so searching the
pole would mostly re-retrieve the Ask’s own sense.

**Canonical case.** Ask `chromatic` → invent pole `monochromatic`. Stem buckets
miss this (`chromat` vs `monochr`). Sense SLM also scores them near each other
(~0.77) because of shared material — that is **affix nearness**, not Motif
Contrary. Searching `monochromatic` floods color/Ask-sense lines; the Essay on
Man black-and-white couplet is reached by searching cues `white` / `black`
instead.

**Desk rules when it fires** (`_pole_repeats_ask`):

1. Do **not** use the pole string as the Sense query — use up to four cues that
   do not themselves repeat the Ask.  
2. If another pole both repeats the Ask and is Ask-near (≥ 0.55), drop far poles
   that are likely a different sense of the Ask (`diatonic` vs color).  
3. Evidence may still count cue words on a repeats-Ask pole (white/black show
   monochromatic opposition).

So: repeats-Ask is a **query-routing and sense-anchor** idiosyncrasy inside
conceptual reckoning — not a gold label and not a Match kind.

**Ablation navigation.** A5 removes conceptual invent+verify+evidence together
(fall back toward embedding-only / Ask-only Contrary). That matches the research
claim: Motif Contrary ≠ embedding opposition. Nested diagnostics later (sample):
verify-off, evidence-tier demotion, or no-reinvent — only if the paper must
separate invent quality from claim policy. Round-robin and cue-substitution
(including repeats-Ask) are idiosyncrasy handlers *inside* A5, not separate
matrix rows.

#### A5 nested gate ablations (Contrary tests — wired lightly)

Live desk gates that often decide Motif foils vs junk. **Not** default matrix
rows. Full switch table + Shadow CE notes: [`TOOL_METHODS.md`](TOOL_METHODS.md) § *Contrary
ablation evaluation notes*.

**How to run locally** (repo root, `venv` on, Postgres + Ollama for `full`):

```bash
# Contract tests for Contrary / HITL
python -m pytest training/test_contrary_concepts.py training/test_hitl_contrary.py -q

# Null one (or several) nested gates vs a clean full desk.
# comma-separated: weak_anti,foreign_axis,ask_surface,ask_ce_rank,verify_echo_retry,…
# For the old hard drop, replace the ablation variable with CONTRARY_FOREIGN_AXIS_HARD=1.
(
  EVAL_TMP="$(mktemp -d /tmp/scribler_eval.XXXXXX)"
  cp foil_cache.json "$EVAL_TMP/foil_cache.json"
  SCRIBLER_OLLAMA_CACHE="$EVAL_TMP/foil_cache.json" \
  SCRIBLER_CONTRARY_ANCHOR_INVENT=0 SCRIBLER_CONTRARY_ABLATION=weak_anti \
  python -m training.eval_pipeline \
    --pad contrary_gold_enriched.jsonl --mode full --relations opposite \
    --split test --limit 100 --seed 42 --run "contrary_ablation_$(date +%Y%m%d_%H%M%S)"
)

# Shadow CE (non-blocking): API terminal prints @@C7 CE SHADOW + JSONL
CONTRARY_CE_SHADOW=1 ./run_api.sh
# → training/out/contrary_ce_shadow.jsonl  (CONTRARY_CE_SHADOW_LOG overrides)

# Sense IR baselines
python -m training.eval_pipeline --mode retrieval          # Similar A1
# Full Contrary desk: use the canonical evaluation command in README.md
python -m training.eval_sense_pad
```

| Gate id | What it nulls | Typical Ask / failure |
|---|---|---|
| `weak_anti` | Associative invent drop (`fermentation` under horticulture) | Invent seats near-topic junk |
| `foreign_axis` | Off-Ask WN antonym hubs (soft flag by default; `CONTRARY_FOREIGN_AXIS_HARD=1` restores drop) | `denial` under `initiation` |
| `ask_surface` | Ask-surface contrast retrieve + sift protect | `No light, but rather darkness visible` parks as `motif_claim_thin` |
| `ask_ce_rank` | Ask-conditioned MiniLM line order (`{foil}: opposite of {ask}`) | Precision@k of first lines |
| `verify_echo_retry` | One-at-a-time re-ask when verify echoes one template | Foil precision / Ollama seconds |
| `multiword_hyphen_check` | Hyphen↔space second look for multiword foils | `down to earth` / `down-to-earth` |
| `period_child_closer_to_foil` | Nearer-foil-than-Ask evidence for period children | Period parallels of archive-absent Motifs |
| `period_foil_ask_blind` | Ask-blind period-translate prompt (skip → old Ask-aware) | Period parallels that Motif-end would reject |
| `user_kept_trust` | Trust in reader-Kept foils (re-vet like invent) | Kept foils the gates would have dropped |
| `phrase_foil` | (doc / unit only) bare head → `golden age` | `leaden age` drops `golden` before promote |

Registry: `CONTRARY_GATE_ABLATIONS` in `training/sense_ablation_markers.py`.
Helper: `research_graph._contrary_ablation_skip`. Default env empty = production.
Shadow CE is **not** an ablation skip — it is opt-in scoring
(`CONTRARY_CE_SHADOW=1`) that never gates claim.

**Recent process notes (Contrary invent → claim):**

1. **Phrase foils.** Multi-word Ask + bare invent head → head-swap Motif
   (`leaden age` + `golden` → `golden age`). Prefer replacing the distinctive
   head, not the short frame (`leaden golden` is same-polarity near-Ask).
2. **Ask-surface contrast.** Explicit `no/not/without A` lines seat beside
   Motif-foil probes. Soft/CE Motif-lemma sift must re-attach them (and Motif
   probes of the same couplet) so they are not parked as `motif_claim_thin`.
3. **Period invent.** Generic + period contrary prompts still run; empty
   invent retries ban rejects. Weak anti must not wipe reconstructable phrase
   foils before promote.
4. **Similar period pull (do not break).** `_next_sense_query`: curated → DNB →
   **period_spelling even when Motif held** → Motif-held STOP (skip slow
   `period_fork` invent). Empty DNB for a person Ask is OK; ECCO spelling
   (`bolingbroke`→`bolinbroke`) is the orthography channel.
5. **Motif-surface polysemy (known; defer hard gate).** Fair invent foil can
   still Motif-inject wrong *uses*: Ask `sedate` → foil `excited` is fine as
   opposition, but `excite attention` (arouse interest) is not the same Motif
   use as `passionately excited` (agitated). Soft `_contrary_polysemy_*`
   aside helps; Match metrics hide survivors that never hold. Label for CE /
   fine-tune (`contrary_ce_shadow.jsonl` + planned
   `contrary_motif_sense.jsonl`) rather than a collocation hard-drop now —
   see [Sense/IR](TODO.md#senseir) C7 / README Contrary
   pipeline.

   **Ablation harvest (logging only — no claim/rank change).** Full-desk
   Contrary eval (`python -m training.eval_pipeline --mode full --relations
   opposite`) appends human lines to
   `training/out/pipeline_eval/<run>/fine_tuning_candidates.txt` and stderr,
   stamped ``[##fine-tuning-log] <label> …``. Labels capture what **never
   ranks** but still burns Motif-probe space: `foil_zero_hold` /
   `foil_dropped` / `motif_surface_polysemy` / `foil_thin_evidence` /
   `non_ranked_aside` (+ aside-reason tallies). Use this bag as the candidate
   set for a later Motif-sense annotation pass → CE / gte FT; do **not** treat
   it as a live gate during initial pad annotation.

### 3.4 Window generation (A6) — navigating text idiosyncrasies

Windows define **what is measured**. Idiosyncrasies differ by genre:

**Verse (poem lines)**

| Idiosyncrasy | Handler |
|---|---|
| Couplet / rhyme cell is the Motif unit, not one DB row | `expand_verse_rhyme_unit` — rhyme-period cell, then grow while open |
| Strong stop (`.?!` or closed-couplet `;:`) | Cut — do not drag Sir Plume after `perish all!` |
| Enjambment / comma-open cell | Grow line-by-line to a strong stop |
| HTML-wrap / short exclamation crumbs (`sir, politely so!`) | Coalesce crumbs / join short heads before cell logic |
| Motif focus must not amputate a couplet back to one line | Verse display skips Motif-sentence shrink (`_focus_hit_display_to_motif`) |

**Chapter prose / short prose**

| Idiosyncrasy | Handler |
|---|---|
| Motif word mid-paragraph; swamp head is another sentence | `score_window_for_ask` / `_sentence_containing_lexical` — Motif sentence only for score |
| Lowercase continuation after `!?` | `_heal_mid_sentence_start` |
| Long blobs dilute Ask cosine | `unswamp_ask_cosine` with `window_query` = cue; display may still show neighbors |

**Notes / Variorum / footnotes**

| Idiosyncrasy | Handler |
|---|---|
| 50k remark dumps | `focus_footnote_unit` — hit sentence ± neighbor for *display* |
| Score must not re-swamp | Scoring uses Motif sentence alone (`neighbor_sentences=0` in score path) |
| Cue in apparatus, not poem | Period fork `window_query` locks the note sentence that holds the cue |

**Ablation navigation.** A6 disables Motif-sentence lock **and** verse
rhyme-unit expansion together as one stage cut (wrong unit scored/shown).
Report **prose vs verse vs note strata** — the handlers differ, the research
point is the same: Motif IR needs the right textual unit. Leave invent/pull on
(leave-one-out); otherwise you measure a different candidate set, not “same
Motifs, wrong windows.” Optional later: prose-only vs verse-only window kill on
a tiny sample if strata disagree.

---

## 4. Does the order of cuts matter?

### 4.1 Metric protocol: leave-one-out against full desk (primary)

**Full desk (A2) − one stage**, each cut independent on the same frozen Ask
sample. Under leave-one-out, **computation order does not change Hit@k / MRR /
MAP / nDCG**: `Full − synonym invent` and `Full − period pull` are separate
experiments. You need not decide whether to “cut synonym first” or “cut period
first” for the numbers to be comparable. Each cut asks: *does this stage earn
keep on this gold stratum?*

That is the right primary design for a project moving toward a **single story**
without a combinatorial peel ladder under Ollama (~4–5 min/Ask).

### 4.2 Narrative order (story / paper): follow the pipeline

Report and argue in pipeline order — not bugfix chronology:

1. Bare Ask-cosine is not Motif IR (A0/A1 vs A2).  
2. Same-side **synonym invent** seats sterile modern Asks (A3).  
3. **Period material pull** (ECCO + DNB channels) feeds the sift stack (A4).  
4. **Conceptual poles** make Contrary Motif IR possible (A5).  
5. **Window generation** makes Motif measurable (A6).  
6. Sift / orthography — supporting path control under pull, not the thesis.  
7. Irony / Satiric — annotate now; retrieve later (A7).

### 4.3 Synonym invent vs period pull — not interchangeable

They interact (ECCO corrects invent; archive-sense filters forks) but answer
different questions. Primary Similar invent cut is **Motif-fork synonym invent
(A3)**, not “all modern neighbors.” Period pull (A4) is ECCO/DNB channels into
widen. Cumulative ladders (Full → −A → −A−B) make residual order-dependent —
optional follow-up only, sampled hard. Window cuts assume invent/pull still ran.

### 4.4 Strata each cut should move

| Cut | Strata expected to move |
|---|---|
| − synonym invent (A3) | Sterile modern Asks; Near-word (incl. period dress); Similar Hit/MRR |
| − period pull (A4) | Period-vocab seats; person/title Motifs (DNB stratum) |
| − conceptual poles (A5) | Contrary Hit/MRR/MAP; concept-evidence holds |
| − window generation (A6) | nDCG / rank quality; prose vs verse vs note strata |
| Baselines only | Motif-less floor flood; embedding cliff vs live desk |

Always break out Similar vs Contrary, Match kind, Motif-rich vs sterile Asks,
and Satiric when tagged.

---

## 5. Planned ablation matrix (small — Ollama-aware)

Markers: `training/sense_ablation_markers.py` and `ABLATION:` comments in code.
**None change live retrieve until explicitly wired.**

| ID | Kind | Ollama? | Pipeline stage | Hypothesis |
|---|---|---|---|---|
| `A0_pad_pool` | Baseline | No | Embedding only | Ask↔gold nearness without dig |
| `A1_retrieval` | Baseline | No | Pull without invent dig | Corpus Matches vs gold (**Similar** path; opposite here ≠ Motif Contrary) |
| `A2_full` | Baseline | Yes | Full pipeline | Live desk vs gold (real Contrary / A5 path) |
| `A3_no_synonym_invent` | Ablation | Yes* | Same-side invent | Without Motif-fork invent (+ its verify/archive subphases), sterile Asks lose period Motif seats |
| `A4_no_period_pull` | Ablation | No/light | Period pull channels | Without ECCO and/or DNB widen, period/entity material never enters sift |
| `A5_no_concept_poles` | Ablation | Yes* | Opposite-side invent | Without concept invent+verify+evidence, Contrary → embedding-only/Ask-only |
| `A6_no_window_gen` | Ablation | No/light | Window generation | Without Motif-sentence + verse rhyme-unit windows, wrong units are scored/shown |
| `A7_irony` | Future | — | (not built) | Satiric annotate only |

\*Empty-fork / skip-concept stubs; `--sample` so matrices do not take days.

**Subphase policy:** primary cuts = whole stage. Nested subphase ablations =
optional, sampled, documented in §3 — not default rows.

---

## 6. Wire the harness now? (before Contraries ranking)

**Recommendation: not yet.** Keep markers and this draft; do **not** code live
ablation flags or a full leave-one-out runner before Contraries marking/ranking
stabilize.

| Why wait | Why markers are enough now |
|---|---|
| New facets will emerge while you mark Contraries (Satiric, Match kind Exact/Near-word/Figurative, repeats-Ask desks) — the matrix may need a stratum tweak | IDs, hooks, and subphases are pinned so wiring later is mechanical |
| Ablations against a moving pad waste Ollama (~4–5 min/Ask) and muddy the freeze | A0/A1 already run without invent dig |
| Wiring cuts into retrieve mid-labeling risks changing what the desk shows while gold is still being written | Eval should follow freeze, not lead it |

**After** Contraries + ranks + Match kinds look stable: freeze pad → A0/A1 →
sampled A2 → wire leave-one-out A3–A6 (empty invent / skip poles / skip windows)
→ **then** fine-tune. That order is already in [Sense/IR](TODO.md#senseir).

While marking, watch for facets the matrix should absorb later (examples):
repeats-Ask / cue-route desks; characteristic-vs-direct antonym; verse vs note
windows; social-Wits overindex. Add a stratum or nested diagnostic — do not
rebuild the headline story.

---

## 7. Fine-tune follow-ups this pipeline points to

Ablations measure whether desk **stages** earn keep. Fine-tune improves the
**embedder** (and maybe invent later). Do not confuse them.

| Follow-up | What it targets | What it does *not* replace |
|---|---|---|
| **Contrastive gte-small** on frozen Similar positives + Contrary hard negatives | Ask↔passage ranking: figurative / period seats; neighbors-vs-antonyms band (butterfly/moth vs war/peace both ~0.6) | Synonym invent, ECCO/DNB pull, conceptual invent, window generation |
| **Strata-aware export** | Keep `match_kind`, Satiric, ranks, Motif-rich vs sterile in the pair export so training can up-weight hard Motif cases | Live retrieve gates before freeze |
| **Held-out Ask splits** | Prove Motif IR gains generalize | Train-Ask-only wins |
| **Optional reranker** | If embedding fine-tune plateaus on figurative/period | Full RAG redesign |
| **Defer Qwen invent fine-tune** | Preference data on good vs bad forks/poles *after* ablations show invent quality is the bottleneck | First milestone — chat FT on ~1.5k labels is unlikely to pay |

**Repeats-Ask / Chromatic path → fine-tune?** Only indirectly. Embedding
fine-tune can help the black-and-white couplet rank nearer the Ask as Contrary
Motif and can soften affix-neighbor confusion. It will **not** learn “search cues
instead of `monochromatic`” — that remains desk routing (A5 subphase). Ablate
A5 to show conceptual reckoning earns keep; fine-tune so stock cosine is less
blind on the passages that reckoning seats.

**Order:** labels → freeze → baselines → ablations → fine-tune → re-eval held-out
Asks (stock vs FT under identical retrieve settings). Detail:
[Sense/IR](TODO.md#senseir) Fine-tuning.

---

## 8. IR readiness (after ratings + Contraries)

| Instrument | Command | Ollama? |
|---|---|---|
| Pad-pool cliff | `python -m training.eval_sense_pad` | No |
| Corpus retrieve | `python -m training.eval_pipeline --mode retrieval` | No |
| Full desk | `python -m training.eval_pipeline --mode full` | Yes (~4–5 min/Ask) |

**A1 vs A2 on Contraries.** Day-to-day A1 = `--mode retrieval` (defaults
`similar`). Contrary Motif gold needs `--mode full --relations opposite`
(sampled). Do not compare A1-opposite Hit@k to live desk Contraries.

**Metrics:** Hit@k, Recall@k, Precision@k (floor), MRR, MAP; **nDCG@5/@10** when
ranks exist. Contrary on opposing Motif gold — not farthest cosine.

**Budget.** Day-to-day A0/A1 → freeze → sampled A2 → leave-one-out A3–A6 in
narrative order. Prefer retrieval-mode when the stage needs no invent.

---

## 9. Labeling posture (Contraries now)

- Prefer Club passages; set Club source.  
- Rank 1 = best Motif fit on that pole (Satiric may Rank 1).  
- Match kind (one): Exact > Near-word > Figurative. Period synonyms = Near-word; Period is not a pad choice (RAG provenance ≠ gold).  
- Satiric stacks when inverted Motif is the point (annotation; A7 later).  
- Do not gold invent-fork social “Wits” as faculty Intelligence.  

---

## 10. Preserve

- Sound / prosody eval stays a separate instrument.  
- No Motif word-list hardcoding as the primary retrieve policy.  
- Ablation markers must not silently change desk behavior.  
- Do not wire leave-one-out flags until Contraries gold is frozen.  
- Single research story = Motif IR via invent + period pull + conceptual poles
  + windowed claim — with subphases named, not multiplied into a second matrix.


---

## Sanity/Product

# Sanity & legitimacy TODOs (publishable IR / system paper)

**Docs only until annotation is finished — no ranking-code changes in this pass.**  
**Keep `Sound@k` as the metric name** (phonetic / prosodic retrieval@k). Everything else below uses standard IR / evaluation terms.

Companion plans: [Sense/IR](TODO.md#senseir), [Sound](TODO.md#sound), [Sense/IR](TODO.md#senseir). Product Methods may still say UI words; **papers and legitimacy checklists use this glossary.**

---

## Glossary (idiosyncratic → expected)

| Product / internal | Use in papers & this file |
|---|---|
| Ask | **query** |
| Sense pad / pad | **gold relevance judgments** (annotated query–passage set) |
| Sound desk / Scansion desk | **prosody annotation interface** |
| Shore gold / freeze pad | **freeze the test collection** (versioned snapshot) |
| Match / Matches | **retrieved hit(s)** / ranked results |
| Match kind (Exact / Near-word / Figurative) | **relevance evidence type** (exact term / near-synonym or period form / figurative) |
| Motif | **information-need motif** (define once; Club topical unit) |
| Contrary / opposite relation | **opposite** retrieval / antonym-oriented ranking |
| foil / pole | **opposite-concept candidate** |
| claim bar / unsupported bar | **admission threshold** / relevance cutoff |
| Not Followed | **non-selected candidates** (retrieved, not admitted) |
| widen | **query expansion** |
| bear down | **focused re-query** from an admitted hit |
| Explore sound | **phonetic neighbor retrieval** |
| hop / Echo lens | **dual-channel path label** (after sense hit + sound neighbors) |
| Echo / Opposite chime / Orthogonal / Opens another Motif / Faint chime | path-label chips → **echo** / **opposite-chime** / **orthogonal** / **opens-other-motif** / **faint-chime** |
| two flashlights | **dual independent retrievers** (sense embedding vs symbolic sound) |
| full desk | **full pipeline evaluation** (includes optional local LLM invent) |
| pad-pool | **in-collection embedding eval** (gold passages only; no live dig) |
| HITL Keep/Drop | **human-in-the-loop preference labels** |
| Save-mix | **calibrated sound ranking weights** |
| Dulness / critic | **noise / apparatus filter** (notes flooding top-k) |
| **Sound@k** | **Sound@k** (keep) — holdout MRR / Recall@k / MAP for phonetic–prosodic retrieval |

---

## Why this file exists

Internal “is this legitimate?” answers are incomplete without **external baselines**, **annotator reliability**, **fusion foils**, and **honest strata counts**. This checklist turns that critique into ordered work. No code until gold ranking / opposite labels stabilize.

---

## Priority checklist

### 0. Finish annotation (blocking)

- [ ] Complete **opposite** (and similar) graded relevance + ranks on gold judgments  
- [ ] Tag **satiric** (voice / inverted-wisdom) where intended — stacks with evidence type  
- [ ] **Freeze** a versioned test collection; lock train/val/test **by query** (no query leakage)  
- [ ] Document **single-annotator** status as a limitation until §1 lands  

### 1. Gold reliability (weakest link)

- [ ] Second annotator on a **subset** (queries and/or passages)  
- [ ] Report agreement: Cohen’s κ and/or Krippendorff’s α on relation, evidence type, satiric, coarse rank band  
- [ ] Prosody gold: agreement on link / foot conflicts (category less established — say so)  
- [ ] If still single-annotator at submit: explicit Limitations paragraph — metrics partly measure expert taste  

### 2. External sense baselines (IR claim lives here)

On the **frozen** collection, same metrics (Hit@k / MRR / MAP / nDCG when grades exist):

- [ ] **BM25** (or strong lexical baseline)  
- [x] **Off-the-shelf dense retriever** for Similar — saved run `retrieval_similar`; add a comparable full-corpus Contrary baseline if needed  
- [x] **Full Motif / RAG pipeline** — saved runs `full26_stepBCD_20261220` (Contrary) and `prepush_20261227_132600_similar_full` (Similar)  
- [ ] Optional: one **larger retrieve-only** embedder — not a generative “answer” baseline  
- [ ] Opposite relation reported **separately** from similar  

### 3. Fusion foil (dual-channel claim)

“Separate channels preserve failed echo” needs a head-to-head, not design rhetoric:

- [ ] **Early fusion:** one combined sense+sound score per candidate  
- [ ] **Late path:** separate ranks + **path labels** (product behavior)  
- [ ] Metrics: Motif / sense@k **and** rates of orthogonal / faint-chime (failed re-entry)  
- [ ] Replace or supplement the invariant-only merge test that currently restates design without product outcome  

### 4. Ablations (after freeze; sample full pipeline)

- [ ] Fixed **query sample** (~20–40 hard opposite queries) for leave-one-out / gate switches  
- [ ] One **full-collection** full-pipeline run (may take ~a day) for headline figures only  
- [ ] Do **not** multiply every switch × all queries  
- [ ] Nested opposite gates: tiny sample diagnostics  

### 5. Fine-tune (only after §0–4 baselines exist)

- [ ] Contrastive fine-tune gte-small on frozen pairs; checkpoint beside stock  
- [ ] Re-eval held-out **queries** under identical settings (stock vs FT)  
- [ ] Sound stays **calibrate weights** first — no sense∪sound fused embedder  

### 6. Cross sense ↔ sound story

- [ ] Factorial on sample: sense {stock \| FT} × sound {off \| calibrated phonetic retrieval}  
- [ ] Report **path-label rates**: echo / opposite-chime / orthogonal / opens-other-motif  
- [ ] Sense@k on Sound@k gold should stay low if channels are separate (sanity cross-check)  

### 7. Satiric / path strata (descriptive)

- [ ] Path labels are a **witness**, not a satire detector  
- [ ] Per-stratum rates: report **n** and confidence intervals  
- [ ] Present as descriptive; no autonomous “satire sniffer” product claim  

### 8. Contamination

- [ ] One Limitations sentence: canonical literature (and commentary) likely in pretraining  
- [ ] Optional check on less-canonical apparatus / prose so gains aren’t only famous-verse memorization  

### 9. Users & venue framing

- [ ] **IR / system paper:** offline eval + interface — do not claim “interactive evaluation” without users  
- [ ] **CHIIR / HCI:** small qualitative study (path trail + orthogonal chip) if that is the venue  
- [ ] Pick one framing; don’t mix  

### 10. Terminology hygiene (ongoing)

- [ ] Abstract / intro / tables use this glossary  
- [ ] Define Club-specific motif once; avoid unexplained pad / desk / Ask / hop in camera-ready text  
- [ ] **Sound@k** may remain as the named sound metric  

---

## Suggested paper claim shape (scoped)

1. **Motif IR:** pipeline beats BM25 + dense-only on frozen expert judgments (similar and opposite separately).  
2. **Dual channel:** late path vs early fusion — fusion hurts visibility of orthogonal / failed re-entry (or report null).  
3. **Small local stack:** open weights + human annotation; exploratory retrieval, not an answer machine.  
4. **Limitations:** annotator count, contamination, satiric **n**, no user study unless performed.  

---

## Explicitly out of scope for legitimacy theater

- Product chrome that says alignment / antifascist  
- Generative API baselines that write essays instead of ranking corpus lines  
- Treating Sound@k as sense gold or sense FT as prosody  

---

## Phase order (aligned with sense/sound plans)

1. Finish grades + freeze (§0)  
2. Agreement subset (§1)  
3. External baselines + fusion foil (§2–3)  
4. Sampled ablations + one full run for figures (§4)  
5. Fine-tune + re-eval (§5)  
6. Path-label × sound factorial; satiric descriptive tables (§6–7)  
7. Contamination + venue framing; camera-ready glossary pass (§8–10)  
8. UI path trail / chips — after numbers exist (product), still no politics in chrome  


---

# Sound / Sense remaining product needs

**Status:** current product decision register for Sound, Sense, and their
composition. This file is intentionally short.

Use `TODO.md` for Sound implementation hygiene, `TODO.md` and
`TODO.md` for Sense evaluation and retrieval work, and
`Safe_SoundSense_Harness.md` as the mandatory regression boundary for any
prosody training or scoring update.

---

## Non-negotiable protection boundary

Every Sound/prosody update is subordinate to the existing Sense and Contrary
evaluation contracts. The following are **prohibited** in a Sound/prosody
change:

- Do not change `backend/ml.py`, `SCRIBLER_EMBED_MODEL`, stored Postgres
  embeddings, `embed_calibration.json`, or `embed_calibration.prev.json`.
- Do not re-embed the archive as part of a Sound or prosody experiment.
- Do not train, overwrite, or route through
  `training/out/contrary_embedder`.
- Do not change Contrary gold, `foil_cache.json`, HITL events, held-out Ask
  files, Shadow CE logs, saved Contrary runs, or Contrary evaluation history.
- Do not use Sense-pad, Contrary-gold, or HITL Contrary rows as prosody
  training data.
- Do not let Sound scoring admit, reject, or reorder Sense or Contrary
  candidates. Sound may add descriptive metadata after Sense ranking.
- Do not tune a Sound path on held-out Sense/Contrary queries.
- Do not mix `Sound@k` and Sense@k artifacts, figures, metrics, or output
  directories.
- Do not replace the global Sense model, calibration, claim bars, or
  Contrary rerankers as a side effect of a prosody update.
- Do not promote any update until `Safe_SoundSense_Harness.md` has passed,
  including protected-artifact hashes and the frozen Contrary replay.

Any proposal that conflicts with this boundary is a separate Sense or
Contrary project and requires explicit, separate approval.

---

## Remaining viable product needs

### 1. Explicit `form` metadata

Add a stable form distinction:

- `verse`
- `prose`
- `note`

SensePad already captures the unit (`line`, `sentence`, `paragraph`) and a
free-form note. A first-class `form` field would improve later diagnostics
without changing the current Sense gold relation, grade, or retrieval order.

**Need:** distinguish source form in exports and evaluation strata.

**Not allowed:** infer form changes into `source`, relation, split, grade, or
live candidate ranking without a separately evaluated retrieval change.

### 2. Verse/prose/note diagnostic

Add a direct explanation of corpus-form pressure on a result set:

- fraction of verse, prose, and notes in the top-k results
- note/apparatus flooding by source and work
- verse retention before and after a retrieval ablation

Existing retrieval already contains verse-reservation and prose/note
handling. The remaining need is measurement and legibility, not another
architecture.

### 3. Sentence-level Sound experiment

A general Sound-sentence channel is conditionally viable. The existing Prose toggle already scores cola windows and displays the containing sentence; the separate indexed and evaluated sentence channel described here remains planned.

Requirements:

- separate sentence/prose gold, not `sound_corpus.jsonl` verse labels
- separate candidate pool and evaluation
- no fabricated feet or scansion for prose
- no coupling to verse `Sound@k`
- explicit comparison of line-only, sentence-only, and routed alternatives

The line channel remains authoritative for verse scansion and structural
couplet rhyme. The sentence channel may be tested only for portable phonetic
effects and explicitly labeled verse↔prose or prose↔prose pairs.

### 4. Exact-text reuse between separate Sound and Sense bags

Keep the bags separate. A later attachment or import step may link Sound marks
to existing Sense judgments on:

1. normalized text
2. stable source key
3. source row ID when available

This contract must never force Sense re-marking or rewrite Sense judgments.

### 5. Validate the existing path-label interaction

Path labels, Sound hops, and the hop trail already exist. The remaining
product question is whether users can distinguish and use:

- same-sense cadence lock
- opposite-sense cadence lock
- orthogonal or failed re-entry
- a Sound hop that opens another motif

Next work should be qualitative observation or a small interaction study, not
additional vocabulary, fictional architecture, or another brightness score.

### 6. Contrary upstream recall

This is a real remaining retrieval need, but it is **not a Sound/prosody task**.
The current Contrary gains are primarily post-graph reranking gains; most
marked passages never enter the final evaluated pool.

Keep this work in the Sense/Contrary roadmap:

- broader Contrary recall
- period-vocabulary expansion
- anachronistic query handling
- dedicated polysemy and mild-orthogonal evidence

Do not use prosody indexing or Sound experiments to alter Contrary recall
until a separate Contrary hypothesis and evaluation are approved.

---

## Do not build

- A fused Sense+Sound embedding or shared training loss
- A combined `MiniLM`/CMU/CMU-prior checkpoint
- Prose or note scansion
- A combined Sense/Sound annotation bag
- Early fusion or rank fusion into Contrary results
- A “pandemonium,” demon, authority, or critic subsystem
- More path-label rhetoric before the existing interaction is tested
- Fine-tuning from a thin or mixed Sound/Sense dataset
- RRF over channels whose independent ranks have not first been validated

---

## Useful operational commands

Run the existing Sense and Sound evaluations from their own frozen inputs:

```bash
python -m training.eval_sense_pad
python -m training.eval_pipeline --mode retrieval --relations similar
python -m training.eval_sound <saved-round-id>
```

For a new prosody experiment, follow
`Safe_SoundSense_Harness.md` and use
`training/out/prosody/<experiment-name>/<version>/`; never reuse a Contrary
or live Sense output directory.

---

## Source-of-truth documents

- Sound work: `TODO.md`
- Sound methods and existing mechanics: `TOOL_METHODS.md`
- Sense labels and evaluation: `TODO.md`
- Sense pipeline ablations: `TODO.md`
- Sense hard cases: `TODO.md`
- Evaluation legitimacy: `TODO.md`
- Prosody regression boundary: `Safe_SoundSense_Harness.md`

