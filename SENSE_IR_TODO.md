# Sense IR — short plan (labeling → baseline → ablations → fine-tune)

Human-readable checklist. Not exhaustive. Sound / prosody eval stays separate (`Sound@k`).

**Paper / legitimacy language:** use [`SANITY_LEGITIMACY_TODOS.md`](SANITY_LEGITIMACY_TODOS.md) (glossary + external baselines, agreement, fusion foil).  
**Hard cases for graded relevance + ablations:** [`SENSE_IR_CHALLENGES.md`](SENSE_IR_CHALLENGES.md). Query **Intelligence** = modern faculty information-need motif; **wit / judgment / understanding** = period forms of that query (similar + period expansion). Exact corpus “Intelligence” is often period spy/news (exact-term evidence fine). Bad case = invent-fork social **Wits** overindex — not the query. Hold graded ranks until each query’s examples are finished.

## Architecture (plain words)

This is a **RAG** system: retrieve passages from Postgres/pgvector with **gte-small**, then use a local chat model (**Ollama** / Qwen) for period-cue invent and research dig. Orchestration is **LangGraph** (LangChain ecosystem)—not a thin “call the API” wrapper. Fine-tuning below targets the **retriever** (embeddings / optional reranker), not the chat model first.

## What you are building toward

1. Finish gold **similar** judgments + **grades** (1 = best among that query’s similars).
2. Same grades for **opposite**.
3. Tag **relevance evidence type** on each passage (exact term / near-synonym or period form / figurative).
4. **Freeze** the test collection → run **full pipeline evaluation** as the “did we break it?” baseline.
5. **Then** design/run fine ablations (not before gold is stable).
6. **Only after** baselines + ablations: fine-tune gte-small (optional reranker); re-eval on held-out **queries**.

## Labels on each passage (annotation UI)

| Control | Meaning |
|---|---|
| **Grade (1 = best)** | Order information-need fit among *this query’s* similar *or* opposite marks. Satiric may grade 1. Leave extras **ungraded**. |
| **Evidence type (one only)** | How the motif is **named**. Priority if several seem true: **Exact > Near-synonym/period form > Figurative**. |
| **Exact** | Query’s own wording (or clear inflection) on the line — even awkward sense (spy “Intelligence”). |
| **Near-synonym / period form** | A motif-naming word **other than the query string**: synonym, **period form**, or close neighbor (`employ`←Activity, `wit`←Intelligence, `unite`←unify). Period dress is this type — not a separate mark. |
| **Figurative** | Motif **without** a motif-naming word. Use only when Exact and Near-synonym do not apply. |
| **Period form (retired UI choice)** | Live RAG period expansion / ECCO is retrieve provenance, not gold. Old `period` rows still load; re-mark as Near-synonym/period form when you touch them. |
| **Satiric** | Voice flag — **stacks** with any evidence type. Inverted / false-wisdom motif; may grade 1. Annotation / eval / fine-tune only. |
| **Persona** | Legacy field (UI retired). Prefer Satiric for inverted motif. |

**Example.** Query `Activity` · “Present to grasp… / The whole **employ** of body and of mind.” → **Near-synonym** (`employ` names the motif). Literarily figurative, but IR strata follow the naming word. Mark Figurative only if no such word seats the motif.

Do **not** mark “mismatch” or “sterile hit.” Thin modern motifs in the archive show up in inventory later — not as a stamp on a gold line. Text dupes (local overlay × shared): prune on load in the annotation UI.

## Eval runners (already real)

| Command | Role |
|---|---|
| `python -m training.eval_pipeline --mode full` | **Baseline** — live RAG hits (Ollama when inventing opposite-concepts). Real opposite / conceptual-poles path. |
| `python -m training.eval_pipeline --mode retrieval` | Corpus retrieve without dig (defaults similar). `opposite` here ≠ Motif opposite pipeline. |
| `python -m training.eval_sense_pad` | Embedding-only cliff on the gold passage pool (no live dig / no Ollama). |

Figures: `training/out/sense_ir/<run>/figures.html`.  
nDCG@5/@10 unlocks once grades exist (1 = best → DCG gains). Hit / MRR / MAP always run.

**Cost:** full pipeline ~4–5 min/query with Ollama. Prefer retrieval / in-collection eval day-to-day; `--sample N` for full; one overnight full-collection run for headline figures after freeze. See [`SANITY_LEGITIMACY_TODOS.md`](SANITY_LEGITIMACY_TODOS.md).

## Similar admission gates (plain words — landed)

These curb period-cue flood and wrong-sense exacts **without** motif word lists.

| Gate | What it does |
|---|---|
| **Exact rank tier** | Exact wording gets the +1.0 sort boost only when query cosine ≥ admission threshold (0.40). Soft exacts (e.g. spy-sense “Intelligence” @ 0.32) sort on query cosine alone. |
| **Period-only cap** | At most **5** hits that are period seats with query under admission. Prefer **sentence motif fit**, then query cosine, then period-cue cosine — not cue density alone. |
| **Negative sentence** | Period seat with sentence query cosine &lt; 0 → non-selected. |
| **Cue-stripped query** (light) | For period seats, re-score query on the displayed sentence **with the period cue word removed**. If the full sentence had some query signal (≥ 0.12) but removing the cue drops below half of that, park the line. |
| **Period motif window** | Score query against the sentence that holds the period cue, not the swamp paragraph head. |
| **Lexical pool rank** | Score all lexical period hits, then keep motif-best — not first-N by DB order. |

**Not yet (pinned, not built):** query **sense glosses** (Ollama invent short senses for a polysemous query; rank lines by gloss fit). Stricter same-meaning verify / soft-exact sentence floors still deferred.

## Ablations (later — pin now, build after labels)

**Term:** use **ablation** (standard IR/ML). Informal “peel” is retired in docs.

**Story:** Motif similar/opposite ≠ bare query-cosine. Research RAG pipeline chapters (narrative order): synonym invent (A3) · period pull ECCO/DNB (A4) · conceptual poles (A5) · window generation sentence/verse (A6) · irony future (A7). Sift/orthography under pull — not the thesis. **Metrics:** leave-one-out vs full pipeline (cut *order* does not change those numbers); report in pipeline order. Subphases documented in **`SENSE_IR_ABLATIONS.md` §3** — acknowledge complexity; do not multiply into a second Ollama matrix by default.

**Already runnable baselines:** in-collection gold pool · `eval_pipeline --mode retrieval` · `eval_pipeline --mode full` (sample).  
**Marked, not wired:** `training/sense_ablation_markers.py` (A3–A7).  
**Opposite gate diagnostics (light):** `CONTRARY_GATE_ABLATIONS` + env
`SCRIBLER_CONTRARY_ABLATION=…` for sampled leave-one-out / unit tests — see `SENSE_IR_ABLATIONS.md` §3.3.

Report by evidence type + motif-rich vs thin queries + similar/opposite — not one mean that hides figurative failure.

**External baselines + fusion foil** (BM25, dense-only, early vs late path): [`SANITY_LEGITIMACY_TODOS.md`](SANITY_LEGITIMACY_TODOS.md) §§2–3 — required for a publishable IR claim.

## Fine-tuning (after ablations — do not skip ahead)

**Order:** finish labels + grades → freeze test collection → lock **train / val / test by query** → baselines (incl. external) → **wire** leave-one-out ablations → fine-tune → re-run the same evals on held-out queries.

**Do not code the ablation runner before opposite marking/grading stabilize** — new facets will emerge; keep [`SENSE_IR_ABLATIONS.md`](SENSE_IR_ABLATIONS.md) markers. Wire after freeze.

**What to train (~1,500 labels — stay realistic):**

| Target | Role |
|---|---|
| **gte-small (primary)** | Contrastive training in **PyTorch** (Sentence Transformers): similar (query, passage) positives; opposite as hard negatives; non-gold neighbors as easy negatives. |
| **Small reranker (optional)** | Cross-encoder on the same pairs if embedding fine-tune plateaus. |
| **Qwen / Ollama (not first)** | Chat fine-tune on this label size is unlikely to pay off; revisit later only for invent/verify preference data. |

**Routing vs fine-tune.** Cases like query `chromatic` → opposite-concept `monochromatic` (search cues `white`/`black`, not the pole string) stay **RAG policy** (A5 subphase). Fine-tune can help opposite passages rank; it does not replace cue-routing.

**Motif-surface polysemy (C7).** Foil can be fine (`sedate`→`excited`) while Motif lines mix uses (`excite attention` vs `passionately excited`). Sense pad marks on-sense Contrary gold; **offsense asides never rank** — collect them in Shadow CE JSONL tags or `training/out/contrary_motif_sense.jsonl`. Cross-encoder / optional reranker FT needs those Ask+foil+passage `on|off` triples; invent FT alone does not teach line sense. Defer live hard gates until labels exist — [`SENSE_IR_CHALLENGES.md`](SENSE_IR_CHALLENGES.md) C7.

**Ablation FT harvest (now, logging only).** `training.eval_pipeline --mode full` writes ``[##fine-tuning-log]`` lines for zero-hold foils + non-ranked asides (`fine_tuning_candidates.txt`). Treat that file as the candidate pool for a Motif-sense annotation → FT refinement pass after the pad freezes — not a reason to change claim during initial annotation.

**Done means:** held-out **query** metrics move (MRR / MAP / nDCG when grades exist). Train-query gains alone do not count. Always report stock gte-small vs fine-tuned under identical retrieval settings.

### Prospective next steps (when gold + baselines exist)

1. **Export pairs from the frozen collection** — similar → positive; opposite → hard negative; sample corpus neighbors as easy negatives. Keep query-level split ids **and** annotation strata (evidence type, satiric, grades).
2. **Train/val/test by query** — never put the same query in train and test.
3. **Contrastive fine-tune gte-small** — short run; checkpoint beside stock weights.
4. **Re-embed eval paths only first** — in-collection + retrieval evals; compare to stock under the same freeze.
5. **If held-out MRR/MAP/nDCG rise** — optional full re-embed / dual-model switch; re-run ablations.
6. **If embedding fine-tune plateaus** — small cross-encoder reranker; same held-out queries.
7. **Defer Qwen fine-tune** until invent/verify has preference labels worth learning.
8. **Sound stays out of this pass** — sense embedding fine-tune does not retune prosody. Sound calibrate / sentence bridge / path labels: **`SOUND_TODO.md`**. Legitimacy cross-story: **`SANITY_LEGITIMACY_TODOS.md`**.

## Backfill

```bash
python -m training.backfill_sense_pad_match_kind --dry-run
python -m training.backfill_sense_pad_match_kind
```

Writes **Exact** / Near-synonym only when high-confidence and unset. Never auto-grades. Never auto-figurative / period.

## Preserve

- All Sound / prosody tests and figures (`Sound@k`).
- All existing gold judgment rows (additive fields only).
- Shared + local overlay merge behavior.
