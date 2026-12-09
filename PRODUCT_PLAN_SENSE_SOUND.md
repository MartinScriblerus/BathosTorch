# Sound / Sense remaining product needs

**Status:** current product decision register for Sound, Sense, and their
composition. This file is intentionally short.

Use `SOUND_TODO.md` for Sound implementation hygiene, `SENSE_IR_TODO.md` and
`SENSE_IR_ABLATIONS.md` for Sense evaluation and retrieval work, and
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

A Sound-sentence channel is conditionally viable, but it does not exist today.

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

Check whether Dunciad Book 4 is present:

```bash
psql -h localhost -U postgres -d postgres -c "
  SELECT category, book_number, COUNT(*)
  FROM poem_nodes
  WHERE source = 'dunciad'
    AND book_number = 4
  GROUP BY 1, 2
  ORDER BY 1;
"
```

If the corpus is absent:

```bash
python run_scrapers.py dunciad_book4
```

Only as part of a separately approved corpus/Sense restoration:

```bash
python backfill_embeddings.py
```

`backfill_embeddings.py` changes Sense embedding state and is therefore
**not part of a prosody experiment**.

Run the existing Sense and Sound evaluations from their own frozen inputs:

```bash
python -m training.eval_sense_pad
python -m training.eval_pipeline
python -m training.eval_sound <saved-round-id>
```

For a new prosody experiment, follow
`Safe_SoundSense_Harness.md` and use
`training/out/prosody/<experiment-name>/<version>/`; never reuse a Contrary
or live Sense output directory.

---

## Source-of-truth documents

- Sound work: `SOUND_TODO.md`
- Sound methods and existing mechanics: `TOOL_METHODS.md`
- Sense labels and evaluation: `SENSE_IR_TODO.md`
- Sense pipeline ablations: `SENSE_IR_ABLATIONS.md`
- Sense hard cases: `SENSE_IR_CHALLENGES.md`
- Evaluation legitimacy: `SANITY_LEGITIMACY_TODOS.md`
- Prosody regression boundary: `Safe_SoundSense_Harness.md`
