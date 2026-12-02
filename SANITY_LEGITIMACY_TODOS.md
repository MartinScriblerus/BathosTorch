# Sanity & legitimacy TODOs (publishable IR / system paper)

**Docs only until annotation is finished — no ranking-code changes in this pass.**  
**Keep `Sound@k` as the metric name** (phonetic / prosodic retrieval@k). Everything else below uses standard IR / evaluation terms.

Companion plans: [`SENSE_IR_TODO.md`](SENSE_IR_TODO.md), [`SOUND_TODO.md`](SOUND_TODO.md), [`SENSE_IR_ABLATIONS.md`](SENSE_IR_ABLATIONS.md). Product Methods may still say UI words; **papers and legitimacy checklists use this glossary.**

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
- [ ] **Off-the-shelf dense retriever** (e.g. stock gte-small / MiniLM cosine, no Motif pipeline)  
- [ ] **Full Motif / RAG pipeline** (current system)  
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
