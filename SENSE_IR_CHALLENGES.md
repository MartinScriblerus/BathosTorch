# Sense IR — eval challenges (graded relevance + ablations)

Lasting checklist of hard cases to **mark**, **grade**, and **ablate** once query examples are finished.  
Hand grades stay deferred until the gold set for a query is complete — use this list to catch the best challenges while labeling.

Companion plan: [`SENSE_IR_TODO.md`](SENSE_IR_TODO.md). Gold: `sense_pad.jsonl` (+ `scribler-bot/public/sense_pad.jsonl`).  
**Paper / legitimacy terminology:** [`SANITY_LEGITIMACY_TODOS.md`](SANITY_LEGITIMACY_TODOS.md) (query · gold judgments · evidence type; keep **Sound@k**).

## Axis rule (query = Intelligence)

**The query is Intelligence** — modern faculty information-need motif (mental capacity).

| Kind | What it is |
|---|---|
| **Period motif** | Period language for that same query: faculty **wit**, **judgment**, **understanding**, **intellect**. These **are** Intelligence in period dress. Annotation: **similar** + near-synonym/period-form evidence. Real motif seats — keep them. |
| **Exact on query** | The corpus string **Intelligence** / **INTELLIGENCER**. Period print often uses that word in the **spy / news** sense — that exact-term hit is fine. Motif-sense fit (faculty vs spy) is the eval challenge, not a reason to deny Exact. |
| **Fork overindex (bad)** | Invent/RAG period expansion also surfaces social-type **“Wits”** / “neighbouring Wits”. That is **secondary cue overindex**, not the query. Do not gold as motif similar. Cue-stripped query / cap should park these. |
| **Opposite** | Dulness, false-wit satire, anti-wit prudence against the query motif — not a demotion of real period seats. |
| **Satiric / Persona (voice)** | Optional gold tags on **either** pole. **Satiric** = inverted / false-wisdom motif — cool hits; **may grade 1**. **Persona** = title / character voice. **Disambiguation for annotation only** — must not gate or reorder live retrieve. Filters cross similar+opposite; strata in `eval_sense_pad` and fine-tune export. |

Grades (1 = best) only after that query’s similar / opposite sets stabilize. Satiric is not a demotion tier.

---

## Challenge set

### C1 — Exact query string, period spy/news sense
| Passage | Notes |
|---|---|
| Peachum “For the sake of **Intelligence**” | Exact on query. Period spy/news sense — fine as Exact; faculty motif may grade low / challenge sense glosses later. |
| “The **INTELLIGENCER**.” | Exact/title morphology. Same: Exact ok; motif faculty fit weak. |

**Annotation:** similar + Exact allowed; grade after examples finish.  
**Eval / ablations:** sense glosses (not built); soft-exact floors — do not punish period-motif seats while filtering Exact sense noise. See [`SENSE_IR_ABLATIONS.md`](SENSE_IR_ABLATIONS.md).

### C2 — Period motif (real) vs invent-fork social Wits (overindex)
| Passage | Notes |
|---|---|
| Warburton “art and **wit**”; Clink “judge of **wit**” / **understanding**; Essay “**judgment**”; Foss–Scriblerus “**understanding**” | **Are** the query (Intelligence) in period form. Similar + near-synonym/period-form evidence. |
| Baeotia “neighbouring **Wits**”; bare social “wits” person-type | Fork overindex on a secondary cue — **not** the query. Park; not motif gold. |

**Eval / ablations:** −cue-stripped query; period-only cap order; invent variance (keep `understanding` when same_meaning passes). Report motif hold rate on gold period similars — not mean query cosine alone.

### C3 — Satiric voice (cool high-grade motif)
| Passage | Notes |
|---|---|
| Battle of the Books — wisdom to idiots / wits without understanding | **Opposite + Satiric** — cool motif; may grade 1. Invent may still seat as similar. |
| Miscellanies Discretion of the dullest | **Opposite + Satiric**. |
| Bookful blockhead | **Opposite + Satiric** figurative. |

**Annotation:** Voice → Satiric (either pole). Filter **Satiric** crosses similar/opposite lists.  
**Eval:** stratum `satiric=true`; do not treat as demotion. Later sense glosses for invent confusion. Path-label × satiric strata: descriptive **n** + CIs — [`SANITY_LEGITIMACY_TODOS.md`](SANITY_LEGITIMACY_TODOS.md) §7.

### C4 — Cap / invent swap drops period motif
Judgment-heavy cap fill; Warburton / Clink / Scriblerus drop while mean query cosine ticks up.  
**Measure:** MRR/Hit on gold period similars for query=Intelligence. Ablate cap / cue-strip / invent seed.

### C5 — Bare cosine distractor
Fool’s-cap &c. clears admission floor without motif seat — not gold; precision@k with motif-only labels.

### C6 — Graded relevance (after examples finish)
Grade similars (period motif vs Exact spy-sense) and opposites; freeze test collection → baseline → ablations in `SENSE_IR_TODO.md`. nDCG only once grades exist. External baselines + agreement: [`SANITY_LEGITIMACY_TODOS.md`](SANITY_LEGITIMACY_TODOS.md).

### C7 — Contrary Motif-surface polysemy (foil OK; line use wrong)
Invent foil can be a real opposite while Motif inject pulls **other senses** of the same surface. Canonical: Ask **`sedate`** → foil **`excited`** (fair contrary) → corpus also yields **`excite attention`** (arouse interest) beside **`passionately excited`** (agitated / Motif use). Soft polysemy aside exists; hard collocation gates deferred (overfit risk). Final Matches / Sense pad ranks **never see** many offsense hits — they park as asides.

| Passage (illustrative) | Label |
|---|---|
| `passionately excited` under Ask=sedate, foil=excited | **on-sense** Motif use — Sense pad Contrary gold OK |
| `excite attention` under same Ask+foil | **offsense** — Motif-named, wrong use; not pad gold |

**Where to mark (pad cannot):** Sense pad only stores ranked / pasted Motif gold. For aside / never-ranked offsense lines: hand-tag Shadow CE rows (`CONTRARY_CE_SHADOW=1` → `training/out/contrary_ce_shadow.jsonl`) or append `{ask, foil, passage, sense: on\|off}` to `training/out/contrary_motif_sense.jsonl` (planned bag; commit when promoting). HITL Keep/Drop is **foil**-level only — does not label line sense.

**How the cross-encoder improves:** CE query is `{foil}: opposite of {ask}` vs passage. Held-vs-aside proxy mixes thin evidence, Ask overlap, CE floor, and true offsense. Train / calibrate CE (and later gte-small hard negs) on **explicit on vs off Motif-use triples** for the same Ask+foil; report precision@k that offsense Motif-named lines are demoted. Do not treat invent FT alone as the fix — invent can keep `excited`; sift must learn the use.

**Eval / ablations:** foil-roster + `polysemy_offsense` aside rate; Shadow CE agreement with hand `sense` tags. Live hard gate only after labeled pairs show a general pattern. Pipeline: [`SENSE_IR_ABLATIONS.md`](SENSE_IR_ABLATIONS.md) §3.3 note 5; [`README.md`](README.md) Contrary pipeline.

**Harvest stamp (eval only):** A2 full Contrary runs emit
``[##fine-tuning-log] <label> …`` lines (stderr +
`training/out/pipeline_eval/<run>/fine_tuning_candidates.txt`). Priority labels
for C7 refinement: `motif_surface_polysemy`, `foil_zero_hold`,
`non_ranked_aside` / `foil_thin_evidence`, plus `aside_reason_tally` per Ask.
Does not change Matches. Promote tagged rows into `contrary_motif_sense.jsonl`
in a later pass — finish pad annotation first without fearing claim regressions.

---

## Ablation hooks

Pipeline story + subphases + leave-one-out protocol: **`SENSE_IR_ABLATIONS.md`**. Registry: `training/sense_ablation_markers.py`. Prefer **ablation** over informal “peel.”

| Ablation ID | Challenges |
|---|---|
| A3 −synonym invent (motif forks + verify/archive) | C2, C4, sterile modern queries |
| A4 −period pull (ECCO / DNB channels) | C2 period seats; person/title motif |
| A5 −conceptual poles (opposite invent + evidence) | C3; opposite motif ≠ low cosine; **C7 Motif-surface polysemy** |
| A6 −window gen (motif sentence · verse rhyme-unit) | C4 display/score drift; prose vs verse |
| Sense glosses — not built | C1, C3, C7 |
| Soft polysemy / CE shadow (not a stage cut) | C7 — label asides before hardening |
| A7 irony — future (Satiric annotate only) | C3 |

Report by evidence type + challenge id. Stage cuts only by default; subphase nesting is optional/sampled — Ollama ~4–5 min/query. Prefer `--sample` for full pipeline; one overnight full-collection run for figures after freeze.

## Preserve

- No motif word-list hardcoding in retrieval.
- Sound eval separate (`Sound@k`).
- Local overlay may still hold old poles — refresh from shared JSONL before grading.
