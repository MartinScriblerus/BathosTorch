# Research Notes

Offline working notes for Echo to the Sense / ScriblerBot. Canonical frozen tables live in [`TOOL_METHODS.md`](../TOOL_METHODS.md). Seeded from [`README.md`](../README.md). These sections are for human editing between development sessions.

## 1. Core Thesis: Acoustic–Semantic Decoupling

Sound retrieval and Sense retrieval are separate channels. A passage can echo the sound of a seed without sharing its sense.

- `scriblerus_sound.py` reaches **0.5625** Sound F1 and **0.5921** overall ROC-AUC on the 35-pair Paired Review diagnostic.
- The semantic-inflation check is **−0.2132**. Pairs marked Sense without Sound score below Neither, so the phonetic channel shows no semantic leakage.
- On the cross-genre 2×2 grid, mean `gte-small` semantic similarity stays near **0.77–0.79** across Sound+Sense, Sound without Sense, Sense without Sound, and Neither.

_Offline notes:_

## 2. Contrary Benchmarks & Ablations

The canonical frozen Contrary benchmark is **`full26_stepBCD_20261220`**: full pipeline, **test split, n=26 queries**, **124** marked passages, and **106** returned passages.

| Canonical run | MRR | MRR 95% CI | Hit@1 | MAP | nDCG@5 | nDCG@10 |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: |
| `full26_stepBCD_20261220` | 0.3558 | [0.1987, 0.5000] | 0.2308 | 0.0873 | 0.1110 | 0.1148 |

Similar retrieval on **all splits, n=168 queries** (`retrieval_similar`) reaches MRR **0.7294** and Hit@1 **0.6250**.

**Historical reranking ablation.** This earlier frozen pool evaluates **26** test queries and **98** returned passages. Later rerankers only reorder that saved candidate pool. Rows 1–3 are `contrary_ablation_r1_baseline`, `contrary_ablation_r2_fullpool`, and `contrary_ablation_r3_ce_offline`.

| Configuration | MRR | Hit@1 | MAP | nDCG@5 | nDCG@10 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Row 1 — baseline graph | 0.2897 | 0.1538 | 0.0764 | 0.1179 | 0.1220 |
| Row 2 — + fine-tuned bi-encoder | 0.3122 | 0.1923 | 0.0801 | 0.1213 | 0.1261 |
| Row 3 — + repaired cross-encoder | **0.3635** | **0.3077** | **0.0908** | **0.1365** | **0.1421** |

- **Reranking progression:** Row 1 → Row 3 is **+25.5% MRR** and doubles Hit@1. The bi-encoder supplies the first lift. The repaired cross-encoder supplies the rest.
- **Slices:** Satiric and monosemous queries gain the most top-rank recovery. The bi-encoder accounts for the polysemous lift. Anachronism remains the weak slice.
- **Frontier comparison:** Claude Opus 4.5 reaches **0.3397** MRR / **0.2308** Hit@1 at about **3,582 ms**. GPT-4o reaches **0.2891** MRR / **0.1739** Hit@1 at about **715 ms**. Both remain below Row 3 overall.
- **Recall ceiling:** `marked_found_anywhere=0.1452` in both the historical ablation and `full26_stepBCD_20261220`. Most marked Contrary passages never enter the evaluated candidate pool, so reranking cannot recover them.
- **Gate ablations:** Nested Contrary gates can be switched off one at a time (`weak_anti`, `foreign_axis`, `ask_surface`, `ask_ce_rank`, and the other registered gates). Those switches are available for comparison against the full desk.
- **Ask-cosine:** Contrary does not use an Ask-cosine cutoff. Words on the same topic can sit close together whether they agree or oppose.

_Offline notes:_

Cached foils & frozen pool: Upstream foil expansion uses pre-cached period foils (foil_cache.json) to construct the frozen 26-query / 98-passage candidate pool. Row 2, Row 3, GPT-4o, and Claude Opus 4.5 score the saved Row 2 pool; GPT-4o completed 23 of the 26 queries. Row 1 has the same passage count, but its artifact stores only the first five passage texts per query, so full Row 1 identity cannot be reconstructed.

**Diagnostic note (December 27, 2026):** With `SCRIBLER_CONTRARY_ANCHOR_INVENT=0`, `contrary_parity_20261227_145652` completed all 26 test queries with MRR **0.3462**, Hit@1 **0.2692**, and Satiric Hit@1 **0.3571**. It recovered from the pre-fix `prepush_20261227_132600_contrary` run (MRR **0.2203**), but it did not exactly reproduce December 20: returned passages or gold ranks differed on **19** of 26 queries. Comparing the nested `entries` objects shows **48** new entries in its temporary cache (4,075 → 4,123). `full26_stepBCD_20261220` (MRR **0.3558**, Hit@1 **0.2308**) remains the frozen baseline.



## 3. Prosody Benchmarks & Ablations

Verse Sound retrieval is evaluated separately with `training/eval_sound.py`. Leave-one-poem-out Ridge holds out one poem at a time.

The active round is **`sound-corpus-7`**, using Ridge v4 (13 features, α=100). On leave-one-poem-out, its Scriblerian macro MRR is **0.6410** and Sound@5 is **0.5662** (n=678 queries); across all 7 poems, MRR is **0.6055** and Sound@5 is **0.5548** (n=878). The active round's separate 80-query test, all from Addison's *Campaign*, records defaults MRR **0.3663** and nDCG@5 **0.3474**.

**Historical v1 results** (`prosody/ridge_lopo/v1` and `prosody/ridge_ablation_rhyme/v1`; Scriblerian-5 n=478, All-6 n=678). These precede the active v4 ranker, and the saved Sound@5 values differ substantially between versions.

| Policy | Scriblerian-5 MRR | Scriblerian-5 Sound@5 | All-6 MRR | All-6 Sound@5 |
| :--- | ---: | ---: | ---: | ---: |
| Defaults | 0.4970 | 0.6236 | 0.4573 | 0.5845 |
| Calibrated | 0.6844 | 0.7973 | 0.6337 | 0.7615 |
| Ridge / unweighted (α=100) | **0.6944** | **0.8094** | **0.6474** | **0.7695** |

- **End-rhyme:** End-rhyme is the dominant verse Sound feature. On v4 Ridge leave-one-poem-out, Scriblerian-5 MRR falls from **0.6410** to **0.1987** when end-rhyme is removed. The rhyme-out evaluation also removes end-rhyme gold pairs and covers 474 queries, compared with 678 with rhyme in.
- **Contour:** Keeping contour is worth **+0.0093** Scriblerian-6 MRR and **+0.0236** Arbuthnot MRR.
- **Assonance vs. vowel:** The two are effectively interchangeable. v4 keeps vowel.
- **Extra stress features:** Added stress-onset and line-stress-sequence features do not beat the locked v4 mix.
- **Matched LLM sample:** On `n=140` same-poem Sound queries, Ridge v4 MRR is **0.8819** and zero-shot `gpt-4o-mini` MRR is **0.8615**.
- **Cross-genre Paired Review:** Full cross-genre features score **0.4615** ROC-AUC. Removing cadence leaves **0.4615**. Unweighted texture is **0.4359**. Semantic cosine is **0.3504**.

_Offline notes:_

## 4. Pareto Analysis: Deterministic Rules vs. Local SLM vs. Frontier LLMs (Retriever vs. Post-Retrieval Verifier)

Paired Review diagnostic set, n=35 pairs. Source: external `paired_review_eval_report.json` (`/Users/matthewreilly/Desktop/scribler_backup/paired_review/`).

| System | Sound ROC-AUC | Sound PR-AUC | Sound F1 | Pairwise Sense F1 | Mean Latency | Latency Ratio | Cost / 1k Pairs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `scriblerus_sound.py` | 0.5921 | 0.5934 | **0.5625** | — | 22.7 ms | 1.00× | $0.00 |
| `qwen2.5:3b` Local SLM | 0.4013 | 0.5248 | 0.0833 | 0.2727 | 783 ms | 34.5× | $0.00 |
| `openai/gpt-4o` | **0.6217** | **0.6294** | 0.5000 | 0.6875 | 1,152 ms | 50.8× | $0.59 |
| `anthropic/claude-opus-4.5` | 0.5230 | 0.5549 | 0.4848 | **0.8824** | 1,137 ms | 50.1× | $1.41 |

- **Retriever:** `scriblerus_sound.py` ranks the archive cheaply at **22.7 ms/pair** and **$0.00**, about **51×** faster than the frontier LLMs.
- **Local SLM:** `qwen2.5:3b` reaches **0.0833** Sound F1 and **0.4013** ROC-AUC at **783 ms**.
- **Post-retrieval verifier:** Claude Opus 4.5 reads Sense well (**0.8824** Pairwise Sense F1) once a pair has already been selected, but it is a weaker acoustic judge (**0.4848** Sound F1) at **1,137 ms** and **$1.41 / 1k pairs**.
- **GPT-4o:** **0.5000** Sound F1, **0.6217** ROC-AUC, and **0.6875** Pairwise Sense F1 at **1,152 ms** and **$0.59 / 1k pairs**.

_Offline notes:_

## 5. Cross-Genre Mechanics (Poem ↔ Prose) & Sample-Size Guardrails (n=22 vs. n=1,913 Ridge)

- **Poem → Poem:** Sound ROC-AUC **0.7857**.
- **Poem → Prose:** Sound ROC-AUC **0.5600** after smooth Gaussian stress decay.
- **Cold/Hot Sound hops:** Sound ROC-AUC **0.9583**.
- **n=22 cross-genre Ridge:** Leave-one-ask-out Ridge (α=100) is strong in-sample (**0.7436** ROC-AUC) and collapses when an Ask is held out (**0.0769**). Deterministic cross-genre features (**0.4615**) generalize better on this sample.
- **n=1,913 Ridge:** The active v4 Sound Ridge ranker was fitted on 1,913 positive pairs and 11,478 contrasts across 7 poems. The figure 2,010 is the number of rows in the current Sense pad (`training/out/sense_ir/hermetic_sense_pad/summary.json`). A learned cross-genre ranker should wait for a larger cross-genre corpus before being compared with that scale.

_Offline notes:_

## 6. Future Roadmap

- **Silver cross-genre supervision:** Mine silver Poem ↔ Prose pairs from verse embedded in *Peri Bathous*.
- **Offline/pre-filtered top-K collision experiments:** Try Intersect collision experiments against an offline or pre-filtered top-K Sound candidate set.

_Offline notes:_

Because the leave-one-ask-out Ridge ablation proved that supervised re-weighting collapses on small pilot samples (n=22: 0.7436 in-sample vs. 0.0769 held-out) while generalizing cleanly at n=2,010 (0.6944 MRR), any learned cross-genre or joint Prosody × Contrary model must be trained on a 2,500+ pair silver dataset while keeping our 35-pair Paired Review set strictly frozen as the held-out gold test split:
1. Silver Sound + Contrary Collision Mining (~1,500 pairs):
	• Sample high-confidence acoustic pairs from our verse Sound corpus (Sound >= 0.65, where scriblerus_sound.py achieves 0.7857+ ROC-AUC) and score them with our repaired Contrary cross-encoder (0.3635 MRR).
	• Partition into three balanced training tiers: Positives (High Sound + High Contrary collisions) vs. Hard Negatives (High Sound + Neutral/Similar Sense and High Contrary + Low Sound).
2. Silver Poem ↔ Prose Anchors From Embedded Verse (~1,000 pairs):
	• Extract verse couplets quoted directly inside prose commentary across Peri Bathous, The Dunciad Variorum notes, and Pope's Letters, pairing each couplet with its immediate prose gloss (positive) against length-matched unrelated prose cola (negative).
3. Lightweight Joint Feature Classifier (Zero Runtime LLM Overhead):
	• Train a compact pairwise MLP or regularized logistic/Ridge classifier over concatenated acoustic features (M_texture, stress contour, Gaussian length ratio) and semantic/contrary features (bi-encoder + cross-encoder margin) on the 2,500+ silver split.
	• Benchmark strictly against the frozen 35-pair paired_review_gold.jsonl test set (tracking overall ROC-AUC lift above 0.5921 and Poem → Prose lift above 0.5600) before wiring any learned collision reranker back into the live UI.

> **Status note:** The roadmap above refers to historical results. The 0.6944 MRR is v1 Ridge (`prosody/ridge_lopo/v1`), and 2,010 is the Sense-pad row count; active v4 Ridge uses 1,913 positive pairs and has Scriblerian MRR 0.6410. The 0.3635 Contrary MRR is the historical frozen-pool replay; the canonical Contrary baseline is `full26_stepBCD_20261220` (MRR 0.3558).

## 7. Challenges to Intersect / Merging Flashlights

Intersect shines two flashlights on the archive at once: one for oppositional sense, and one for prosodic echo. The difficulty is that those beams do not naturally overlap.

- **Sparse overlap:** A passage can be a strong Contrary and a weak Sound match, or the reverse. Requiring both beams to land on the same passage can leave very few collisions.
- **Score blending:** If a high Contrary score can compensate for a weak Sound score, weak acoustic matches can enter the list. A Prosody floor keeps the Sound beam from being outvoted by the Contrary beam.
- **Seed choice:** The Acoustic Seed decides what “sounds like this” means. A bare one-word query is a poor acoustic seed. The #1 Similar passage gives the Sound beam a real passage to echo.
- **Latency:** Contrary retrieval has to invent and search foils. Intersect inherits that cost when it reuses the Contrary desk.
- **Genre mismatch:** Poem ↔ Prose Sound matching is less settled than Poem → Poem matching, so a collision across genres is harder to trust.
- **Independence:** If the Sound beam is allowed to absorb Sense, Intersect stops being a true collision of two separate readings.


8. Pipeline Architecture & Retrieval Mechanics


A. Prosodic Tokenization vs. Sub-Word BPE Tokens

Standard language models and dense embedders tokenize text using sub-word Byte-Pair Encoding (BPE)—splitting words into semantic/orthographic chunks (un-, constitut-, -ional) that erase pronunciation, lexical stress, and syllable boundaries. Because BPE tokens carry zero acoustic metadata, frontier LLMs (GPT-4o, Claude Opus 4.5) and local SLMs (qwen2.5:3b) are structurally handicapped on phonetic and metrical similarity.
Our acoustic channel (scriblerus_sound.py) replaces BPE tokenization with a deterministic phonological representation:
• ARPAbet Phoneme & Stress Parsing (CMU Pronouncing Dictionary): Every word is decomposed into explicit vowel nuclei with lexical stress markers (0 unstressed, 1 primary, 2 secondary) and consonantal onsets/codas—allowing the scorer to distinguish true acoustic echoes (jayl / scale \(\leftrightarrow \) veil / fail) from orthographic false friends.
• Prosodic Contour & Tape Alignment: Line-level stress sequences capture iambic/trochaic cadence and medial caesurae (contour), while phoneme-sequence alignment (tape) detects internal alliteration, assonance, and consonance independent of terminal rhyme.
• Content-Word Focus: High-frequency unstressed function words (the, of, and, to) are downweighted inside M_texture so phonetic overlap locks onto stressed lexical anchors rather than syntactic glue.

B. How Ridge Calibration Lifts Verse Sound (0.4970 → 0.6944 MRR)

Raw acoustic heuristics treat all phonetic coincidences equally, allowing random vowel overlap to outrank true metrical/rhyme echoes.
• Feature Disentanglement: Trained across 1,913 positive Scriblerian verse pairs and 11,478 contrasts using L2-regularized Ridge regression (α=100) to prevent poem-specific memorization, the active v4 model learns the empirical hierarchy of 18th-century heroic couplets.
• Signal Isolation: Ridge heavily up-weights terminal end-rhyme (M_boundary)—which ablation proves carries the dominant verse signal (0.6410 → 0.1987 MRR when removed)—alongside prosodic contour (+0.0236 on Arbuthnot), while suppressing noisy background phoneme coincidences in ~1 ms at query time.

C. How Bi-Encoder + Cross-Encoder Reranking Lifts Contrary Retrieval (0.2897 → 0.3635 MRR)

> **Status note:** This subsection describes the historical frozen-pool ablation (`contrary_ablation_r1_baseline` → `contrary_ablation_r3_ce_offline`). The canonical full-pipeline baseline `full26_stepBCD_20261220` has MRR 0.3558 and Hit@1 0.2308; its polysemous slice (n=10) has MRR 0.3833, with 95% CI [0.1333, 0.6667].

In standard embedding space, antonyms cluster right next to synonyms ("arbitrary tyranny" and "constitutional liberty" share the same political neighborhood), causing naive vector search to flood top ranks with agreements rather than oppositions.
1. Stage 1 — Motif-Gated Foil Generation & Fine-Tuned Bi-Encoder (0.2897 → 0.3122 MRR): Local LLM foil generation maps an Ask to period-grounded oppositional poles (e.g., "vortex" → "stillness", "motionless"). Our fine-tuned bi-encoder reshapes embedding geometry so historical oppositions pull toward those foils while modern anachronisms are pushed apart—driving the main lift on polysemous queries.
2. Stage 2 — Repaired Cross-Encoder Reranker (0.3122 → 0.3635 MRR, 2× Hit@1): Whereas a bi-encoder compresses query and passage into separate frozen vectors before comparison, the cross-encoder concatenates [Ask + Foil] and [Candidate Passage] and runs full token-level self-attention across both simultaneously—detecting rhetorical inversions (Not X, but Y antitheses and ironic reversals) that vector dot-products miss.

D. Bridging the Poetry \(\leftrightarrow \) Prose Gulf

Crossing between verse and prose breaks conventional prosody tools because prose lacks line breaks, terminal rhymes, and regular meter. Three structural adaptations bridge that gap:
1. Rhetorical cola Windowing (12–42 Words): Rather than scoring sprawling multi-sentence paragraphs (which act as "phoneme sponges" via sheer token volume) or tiny fragments, prose is segmented along 18th-century rhetorical pivots (;, :, —) and rejoined across hard line wraps into 12–42 word periods matching the breath and syntactic weight of a 2-line heroic couplet.
2. Genre-Aware Channel Re-Weighting: When crossing into or out of prose, the structural end-rhyme slot in M_boundary is dropped so unrhymed periods are not penalized, shifting weight onto stressed content-word M_texture. Line-final rhyme phonemes remain available to the texture features.
3. Smooth Gaussian Length/Stress Decay (0.4400 → 0.5600 Poem → Prose ROC-AUC): Replacing a rigid ±25% stress-count cliff (which hard-zeroed valid cross-genre matches whenever a prose clause ran a few syllables longer than a couplet) with a smooth Gaussian decay preserved genuine acoustic echoes across unequal clause lengths.

E. Dual Human-in-the-Loop (HITL) Annotation & Audit Desks

Rather than relying solely on static offline benchmarks, the interface embeds two lightweight HITL annotation desks directly into the retrieval loop:
1. Contrary Foil HITL Desk: Surfaces candidate foils with corpus-support indicators (1/3–3/3), allowing the scholar to Keep, Drop, or regenerate foils in real time—preventing polysemous drift (e.g., dropping idiomatic "rest" in "all the rest" while keeping "stillness") before reranking the selected passages from the 41,020-row searchable archive.
2. Paired Review 2×2 Diagnostic Desk (Sound × Sense): Enables recursive, user-steered hopping (Verse ↔ Prose, Cold/Hot Sound chains) with explicit window selection (seed_lines / split_cola) and structured 2×2 grading (Sound locks / does not lock × Sense · same / contrary / neither + Seed-Window Sense). This turns interactive close reading into a balanced diagnostic gold set (n=35) that audits channel decoupling (−0.2132 semantic inflation), catches cross-genre edge cases, and benchmarks deterministic rules against frontier LLMs without polluting supervised training splits.