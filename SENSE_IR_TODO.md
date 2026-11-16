# Sense IR — short plan (labeling → baseline → ablations → fine-tune)

Human-readable checklist. Not exhaustive. Sound / prosody eval stays separate.

**Hard cases for UI rank + ablations:** [`SENSE_IR_CHALLENGES.md`](SENSE_IR_CHALLENGES.md). Ask **Intelligence** = modern faculty Motif; **wit / judgment / understanding** = period forms of that Ask (Similar + Period). Exact corpus “Intelligence” is often period spy/news (Exact fine). Bad case = invent-fork social **Wits** overindex — not the Ask. Hold hand ranks until each Ask’s examples are finished.

## Architecture (plain words)

This is a **RAG** system: retrieve passages from Postgres/pgvector with **gte-small**, then use a local chat model (**Ollama** / Qwen) for period-cue invent and research dig. Orchestration is **LangGraph** (LangChain ecosystem)—not a thin “call the API” wrapper. Fine-tuning below targets the **retriever** (embeddings / optional reranker), not the chat model first.

## What you are building toward

1. Finish Sense pad **Similar** marks + **ranks** (1 = best among that Ask’s Similars).
2. Same ranks for **Contrary**.
3. Tag how each passage matches the Ask (**Match** on the card).
4. Freeze a pad snapshot → run **full** pipeline as the “did we break it?” baseline.
5. **Then** design/run fine ablations (not before gold is stable).
6. **Only after** baselines + ablations: fine-tune gte-small (optional reranker); re-eval on held-out Asks.

## Labels on each passage (UI)

| Control | Meaning |
|---|---|
| **Rank (1 = best)** | Order Motif fit among *this Ask’s* Similar *or* Contrary marks. Satiric/persona tags widen the ceiling across both poles. Leave extras **unranked**. |
| **Exact** | Ask’s own words (or clear inflection) on the line. |
| **Near-word** | Synonym / close cousin names the same idea. |
| **Figurative / motif** | Same idea without naming it. |
| **Period form** | Older / period wording for the Ask on the line. |
| **Satiric** | Inverted / false-wisdom Motif — cool hit; may Rank 1 on either pole. **Annotation only** — does not change live retrieve. Eval stratum + fine-tune export. |
| **Persona** | Title / character voice for the Ask. Either pole. Same: annotation / training label, not a retrieval gate. |

Do **not** mark “mismatch” or “sterile hit.” Sterile Asks (modern Motif thin in the archive) show up in inventory later — not as a stamp on a gold line. Text dupes (local overlay × shared): Sense pad **Prune text dupes** (also runs on load).

## Eval runners (already real)

| Command | Role |
|---|---|
| `python -m training.eval_pipeline --mode full` | **Baseline** — live RAG Matches (Ollama when inventing poles). |
| `python -m training.eval_pipeline --mode retrieval` | Corpus retrieve without dig. |
| `python -m training.eval_sense_pad` | Embedding-only cliff on the gold pad pool (no live dig / no Ollama). |

Figures: `training/out/sense_ir/<run>/figures.html`.  
nDCG@5/@10 unlocks once ranks exist (1 = best → DCG gains). Hit / MRR / MAP always run.

## Similar desk gates (plain words — landed)

These curb period-cue flood and wrong-sense exacts **without** Motif word lists.

| Gate | What it does |
|---|---|
| **Exact rank tier** | Exact wording gets the +1.0 sort boost only when Ask ≥ claim (0.40). Soft exacts (e.g. spy-sense “Intelligence” @ 0.32) sort on Ask alone (`exact_soft`). |
| **Period-only cap** | At most **5** Matches that are period seats with Ask under claim. Prefer **sentence Motif fit**, then Ask, then period-cue cosine — not cue density alone. |
| **Negative sentence** | Period seat with sentence Ask cosine &lt; 0 → Not followed. |
| **Cue-stripped Ask** (light) | For period seats, re-score Ask on the displayed sentence **with the period cue word removed** (`ask_sans_cue`). If the full sentence had some Ask signal (≥ 0.12) but removing the cue drops Ask below half of that, park the line (social-type “Wits” vs faculty “art and wit”). Unscored hits are not parked by this gate. |
| **Period Motif window** | Unswamp Ask against the sentence that holds the period cue (`window_query`), not the swamp paragraph head. |
| **Lexical pool rank** | Score all lexical period hits, then keep Motif-best — not first-N by DB order. |

**Not yet (pinned, not built):** Ask **sense glosses** (Ollama invent short senses for a polysemous Ask; rank lines by gloss fit) — likely next if wit-as-person vs wit-as-faculty stays noisy. Stricter same-meaning verify / soft-exact sentence floors still deferred.

## Ablations (later — pin now, build after labels)

Coarse peels already: pad-only embeddings / retrieval / full RAG.  
Next peels (after frozen pad): −Motif inject · −anti-fan gates · Motif-exact-only desk · optional −unswamp · optional −cue-stripped Ask.  
Report by Match kind + Motif-rich vs thin Asks — not one mean that hides figurative failure.

## Fine-tuning (after ablations — do not skip ahead)

**Order:** finish labels + ranks → freeze pad → lock **train / val / test by Ask** (same Ask must not leak across splits) → baselines → ablations → then fine-tune → re-run the same evals on held-out Asks.

**What to train (~1,500 labels — stay realistic):**

| Target | Role |
|---|---|
| **gte-small (primary)** | Contrastive training in **PyTorch** (Sentence Transformers): Similar (Ask, passage) positives; Contrary as hard negatives; non-gold neighbors as easy negatives. Improves Ask↔passage ranking (figurative / period seats especially). |
| **Small reranker (optional)** | Cross-encoder on the same pairs if embedding fine-tune plateaus. |
| **Qwen / Ollama (not first)** | Chat fine-tune on this label size is unlikely to pay off; revisit later only for invent/verify preference data. |

**Done means:** held-out **Ask** metrics move (MRR / MAP / nDCG when ranks exist). Train-Ask gains alone do not count. Always report stock gte-small vs fine-tuned under identical retrieval settings.

### Prospective next steps (when gold + baselines exist)

1. **Export pairs from the frozen pad** — Similar → positive; Contrary → hard negative; sample corpus neighbors as easy negatives. Keep Ask-level split ids **and** annotation strata (`match_kind`, `satiric`, `persona`, ranks) in the export — those labels are for training/ablations, not for changing stock retrieve before fine-tune lands.
2. **Train/val/test by Ask** — write a small split file; never put the same Ask in train and test.
3. **Contrastive fine-tune gte-small** — Sentence Transformers + PyTorch; short run; checkpoint beside stock weights (do not overwrite the live default until eval says so).
4. **Re-embed eval paths only first** — pad-pool + retrieval evals with the new weights; compare to stock baseline figures under the same freeze.
5. **If held-out MRR/MAP/nDCG rise** — optional full RAG re-embed (or dual-model switch via `SCRIBLER_EMBED_MODEL`) and re-run ablations.
6. **If embedding fine-tune plateaus** — try a small cross-encoder reranker on the same pairs; same held-out Asks.
7. **Defer Qwen fine-tune** until invent/verify has preference labels worth learning; not part of the first fine-tune milestone.
8. **Sound stays out of this pass** — Sense embedding fine-tune does not retune prosody.

## Backfill

```bash
python -m training.backfill_sense_pad_match_kind --dry-run
python -m training.backfill_sense_pad_match_kind
```

Writes **Exact** / **Near-word** only when high-confidence and unset. Never auto-ranks. Never auto-figurative / period.

## Preserve

- All Sound / prosody tests and figures.
- All existing Sense pad rows (additive fields only).
- Shared + local overlay merge behavior.
