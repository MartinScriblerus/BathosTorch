# Sound / prosody — TODO & strategy (verse ↔ prose)

**Status:** planning checklist only. Not live ranking code.  
**Locks:** keep **dual independent retrievers** (sense embedding vs symbolic sound); compose with **path labels** (echo / opposite-chime / orthogonal / opens-other-motif), never one fused score — `TOOL_METHODS.md`, `Safe_SoundSense_Harness.md`.
**Sense FT stays separate:** `SENSE_IR_TODO.md` does not retune prosody.  
**Publishable baselines / agreement / fusion foil:** [`SANITY_LEGITIMACY_TODOS.md`](SANITY_LEGITIMACY_TODOS.md).  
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

**Today’s code posture:** phonetic neighbor retrieval from a line (`from_line=true`) scores **poem + play only** — short prose was flooding weak floors. Cold Sound Search scores every eligible verse line. Sense-card follow-ups and Explore hops stay on the 2,500 shortlist. Typed sound search may touch prose tables for named or long queries, but thorough verse search does not add prose: that remains a Sound-sentence job. The 2,500 full-score cap is a shortlist led by uncommon phones. A shared word or a rhyme can enter, but it does not skip the phonetic floor. A perfect rhyme, a shared coda (near rhyme), and a shared vowel with a real coda (assonance) all count, at the line end and inside the line against the rhyme word. A perfect rhyme ranks above the other two. A bare vowel with an empty coda does not match every word that uses that vowel. Length is not an automatic gate (an explicit syllable band still is). Sound@k still calls `phonetic_similarity` with Pass A deferred off.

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
12. **Sense gold ↔ sound attach** — same normalized Club text + source; prosody marks attach later without redoing Sense judgments. Keep a first-class `form` distinction (`verse` \| `prose` \| `note`) when evaluating; see `PRODUCT_PLAN_SENSE_SOUND.md`.
13. **Eval split** — hold **Sound@k** / MRR / MAP (`eval_sound.py`) separate from sense@k. Cross-check: sense@k on sound gold should stay low if channels are separate.
14. **Pass A / Pass B** — frame vs in-line chime. Any prose lane must not break verse Pass A admission or calibrated weights.
15. **Figures** — sound neighbors vs sense on high couplet pairs stay diagnostic; do not merge into one brightness figure.
16. **Annotator agreement** on links / feet — see [`SANITY_LEGITIMACY_TODOS.md`](SANITY_LEGITIMACY_TODOS.md) §1.

### C. Build when A–B are honest

17. **Sound-sentence feature recipe** — period-bounded spans; portable mid-line cues only; no meter-template admission on prose.
18. **Form detector + soft veto** — log disagreements; prefer soft down-weight over hard kill so ablation can see sentence-only wins.
19. **Noise filter** — “top-10 are 90% notes / prose” diagnosis.
20. **Ablation matrix** — sense-only; +line; +sentence; +both; veto on/off; filter on/off — on hand-labeled **path labels**, not raw %.
21. **Early-fusion foil** vs late path labels — [`SANITY_LEGITIMACY_TODOS.md`](SANITY_LEGITIMACY_TODOS.md) §3.

---

## Strategy tracks

### 1. Fine-tuning

| Do | Don’t |
|---|---|
| **First:** sense gold FT on gte-small / optional CE after freeze + ablations (`SENSE_IR_TODO.md`) | Fuse sound features into the sense embedding |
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
- Path-label × satiric strata: report **n** and CIs; descriptive only ([`SANITY_LEGITIMACY_TODOS.md`](SANITY_LEGITIMACY_TODOS.md) §7).  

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
