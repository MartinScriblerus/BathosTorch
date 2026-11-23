# Sense IR — eval challenges (UI rank + ablations)

Lasting checklist of hard cases to **mark**, **rank**, and **ablate** once Ask examples are finished.  
Hand ranks stay deferred until the pad set for an Ask is complete — use this list to catch the best challenges while labeling.

Companion plan: [`SENSE_IR_TODO.md`](SENSE_IR_TODO.md). Gold: `sense_pad.jsonl` (+ `scribler-bot/public/sense_pad.jsonl`).

## Axis rule (Ask = Intelligence)

**The Ask is Intelligence** — modern faculty Motif (mental capacity).

| Kind | What it is |
|---|---|
| **Period Motif** | Period language for that same Ask: faculty **wit**, **judgment**, **understanding**, **intellect**. These **are** Intelligence in period dress. UI: **Similar + Period**. Real Motif seats — keep them. |
| **Exact on Ask** | The corpus string **Intelligence** / **INTELLIGENCER**. Period print often uses that word in the **spy / news** sense — that Exact hit is fine. Motif-sense fit (faculty vs spy) is the eval challenge, not a reason to deny Exact. |
| **Fork overindex (bad)** | Invent/RAG period fork also surfaces social-type **“Wits”** / “neighbouring Wits”. That is **secondary under-the-hood cue overindex**, not the Ask. Do not gold as Motif Similar. Cue-stripped Ask / cap should park these. |
| **Contrary** | Dulness, false-wit satire, anti-wit prudence against the Ask Motif — not a demotion of real Period seats. |
| **Satiric / Persona (Voice)** | Optional pad tags on **either** pole. **Satiric** = inverted / false-wisdom Motif — cool hits; **may Rank 1**. **Persona** = title / character voice. **Disambiguation for annotation only** — must not gate or reorder live retrieve. Filters cross Similar+Contrary; strata in `eval_sense_pad` and fine-tune export. |

Ranks (1 = best) only after that Ask’s Similar / Contrary sets stabilize. Satiric is not a demotion tier.

---

## Challenge set

### C1 — Exact Ask, period spy/news sense
| Passage | Notes |
|---|---|
| Peachum “For the sake of **Intelligence**” | Exact on Ask. Period spy/news sense — fine as Exact; faculty Motif may rank low / challenge sense glosses later. |
| “The **INTELLIGENCER**.” | Exact/title morphology. Same: Exact ok; Motif faculty fit weak. |

**UI:** Similar + Exact allowed; rank after examples finish.  
**Eval / ablations:** sense glosses (not built); soft-exact floors — do not punish Period Motif seats while filtering Exact sense noise. See [`SENSE_IR_ABLATIONS.md`](SENSE_IR_ABLATIONS.md).

### C2 — Period Motif (real) vs invent-fork social Wits (overindex)
| Passage | Notes |
|---|---|
| Warburton “art and **wit**”; Clink “judge of **wit**” / **understanding**; Essay “**judgment**”; Foss–Scriblerus “**understanding**” | **Are** the Ask (Intelligence) in period form. Similar + Period. |
| Baeotia “neighbouring **Wits**”; bare social “wits” person-type | Fork overindex on a secondary cue — **not** the Ask. Park; not Motif gold. |

**Eval / ablations:** −cue-stripped Ask; period-only cap order; invent variance (keep `understanding` when same_meaning passes). Report Motif hold rate on gold Period Similars — not mean Ask alone.

### C3 — Satiric voice (cool high-rank Motif)
| Passage | Notes |
|---|---|
| Battle of the Books — wisdom to idiots / wits without understanding | **Contrary + Satiric** — cool Motif; may Rank 1. Invent may still seat as Similar. |
| Miscellanies Discretion of the dullest | **Contrary + Satiric**. |
| Bookful blockhead | **Contrary + Satiric** figurative. |

**UI:** Voice → Satiric (either pole). Filter **Satiric** crosses Similar/Contrary lists.  
**Eval:** stratum `satiric=true`; do not treat as demotion. Later sense glosses for invent confusion.

### C4 — Cap / invent swap drops Period Motif
Judgment-heavy cap fill; Warburton / Clink / Scriblerus drop while mean Ask ticks up.  
**Measure:** MRR/Hit on gold Period Similars for Ask=Intelligence. Ablate cap / cue-strip / invent seed.

### C5 — Bare cosine distractor
Fool’s-cap &c. clears Ask floor without Motif seat — not gold; precision@k with Motif-only labels.

### C6 — Graded rank (after examples finish)
Rank Similars (Period Motif vs Exact spy-sense) and Contraries; freeze pad → baseline → ablations in `SENSE_IR_TODO.md`. nDCG only once ranks exist.

---

## Ablation hooks

Pipeline story + subphases + leave-one-out protocol: **`SENSE_IR_ABLATIONS.md`**. Registry: `training/sense_ablation_markers.py`. Prefer **ablation** over informal “peel.”

| Ablation ID | Challenges |
|---|---|
| A3 −synonym invent (Motif forks + verify/archive) | C2, C4, sterile modern Asks |
| A4 −period pull (ECCO / DNB channels) | C2 period seats; person/title Motif |
| A5 −conceptual poles (Contrary invent + evidence) | C3; Contrary Motif ≠ low cosine |
| A6 −window gen (Motif sentence · verse rhyme-unit) | C4 display/score drift; prose vs verse |
| Sense glosses — not built | C1, C3 |
| A7 irony — future (Satiric annotate only) | C3 |

Report by Match kind + challenge id. Stage cuts only by default; subphase nesting is optional/sampled — Ollama ~4–5 min/Ask.

## Preserve

- No Motif word-list hardcoding in retrieval.
- Sound eval separate.
- Local overlay may still hold old poles — refresh from shared JSONL before ranking.
