# Safe Sound/Sense Harness

**Purpose:** provide one repeatable acceptance harness for every upcoming
prosody, Sound, or Sound/Sense experiment while preserving the existing
Contrary pipeline, checkpoints, datasets, calibration, and measured gains.

**Default decision:** if a required check is unavailable, ambiguous, or not
run, the prosody update is **not promotable**.

---

## 1. Non-negotiable invariants

Prosody work must not:

1. Change or retrain the Contrary bi-encoder or cross-encoder.
2. Change `SCRIBLER_EMBED_MODEL`, stored Postgres Sense vectors,
   `embed_calibration.json`, or the global `backend/ml.py` scoring semantics.
3. Change or regenerate Contrary gold, HITL labels, foil cache, held-out Ask
   files, Shadow CE logs, or Contrary evaluation histories.
4. Put prosody weights in `training/out/contrary_embedder`.
5. Train a prosody model from Sense-pad, Contrary-gold, or HITL Contrary rows.
6. Make Sound@k dependent on Contrary metrics, or Contrary metrics dependent
   on Sound@k.
7. Reorder, admit, reject, or drop Contrary candidates through Sound scoring.
   Sound may annotate a result after Sense ranking; it must not change rank.
8. Replace a frozen baseline artifact in place. Every meaningful run gets a
   new run/experiment identifier and a preserved before/after comparison.

---

## 2. Protected Contrary zone

Treat these as immutable unless the task is explicitly, separately approved
Contrary work:

### Models and global Sense state

- `training/out/contrary_embedder/`
- `.hf_cache/` snapshots used by the Contrary cross-encoder
- `backend/ml.py`
- `embed_calibration.json`
- `embed_calibration.prev.json`
- Postgres embedding columns and any re-embedding output

### Data and labels

- `contrary_gold_enriched.jsonl`
- `contrary_gold*.jsonl`
- `foil_cache.json`
- `sense_pad.jsonl`
- `scribler-bot/public/sense_pad.jsonl`
- `training/hitl_heldout_asks.txt`
- `training/hitl_contrary_events.jsonl`
- `training/out/contrary_ce_shadow.jsonl`
- `training/out/contrary_motif_sense.jsonl`, when present

### Contrary evaluation record

- `CONTRARY_GOLD_EVAL_HISTORY.md`
- saved runs under `training/out/pipeline_eval/`
- saved reports under `training/out/sense_ir/`
- `docs/figures/` Contrary figures and their source data

### Contrary runtime logic

Changes here require a separately scoped Contrary review:

- `backend/research_graph.py`
- `backend/scriblerus_search.py`
- `training/eval_pipeline.py`
- `training/train_contrary_embedder.py`
- `training/hitl_contrary*.py`

**Important:** Git cannot protect ignored private data or generated
checkpoints. The protection check must hash these artifacts before work as
well as inspect `git diff`.

---

## 3. Approved prosody namespace

All new prosody training and evaluation outputs must stay under a dedicated
namespace:

```text
training/out/prosody/<experiment-name>/<version>/
```

Recommended contents:

```text
config.json
input-manifest.json
training-pairs.jsonl
eval-predictions.jsonl
eval-summary.json
checkpoint/
contrary-protected.sha256
```

Do not use `training/out/contrary_embedder`, `CONTRARY_*` environment
variables, `SCRIBLER_EMBED_MODEL`, or Contrary model identifiers for prosody
experiments.

Preferred new environment-variable prefix:

```text
SCRIBLER_PROSODY_*
```

Primary prosody inputs are the Sound desk corpus and derived Sound pairs:

- `sound_corpus.jsonl`
- `scribler-bot/public/sound_corpus.jsonl`
- `training/out/<sound-round>/sound_pairs.jsonl`

The Sound round's `active_round.json`, Sound weights, ranker, scansion prior,
and Sound UI state are separate from Contrary weights, but they are still
mutable project state. Snapshot them before an active-live experiment.

---

## 4. Required preflight

Run before editing, ingesting, calibrating, training, or switching an active
round:

```bash
git --no-pager status --short
git --no-pager diff --name-only
```

1. Record the branch and commit:

   ```bash
   git --no-pager rev-parse --abbrev-ref HEAD
   git --no-pager rev-parse HEAD
   ```

2. Record the protected-file manifest in the experiment directory. Include:
   - Contrary gold and cache files
   - HITL and held-out files
   - `embed_calibration*.json`
   - `training/out/contrary_embedder/**`
   - frozen Contrary `summary.json` and `per_query.jsonl`
   - current `training/out/active_round.json`, if live Sound behavior is in
     scope

   Use SHA-256 hashes; file names and sizes are not sufficient.

3. Record the Sound corpus and pair-file hashes plus the split policy, random
   seed, poem/query identifiers, and code revision.

4. Confirm that every output path begins with:

   ```text
   training/out/prosody/
   ```

5. Stop if the experiment proposes any of the following:
   - `SCRIBLER_EMBED_MODEL` override
   - archive re-embedding
   - writes to `training/out/contrary_embedder`
   - edits to `embed_calibration*.json`
   - mutation of Contrary gold/cache/history
   - early or late fusion into Contrary candidate ranking

---

## 5. Fast regression gate

Run the fastest gate for every prosody code change:

```bash
python -m pytest \
  training/test_eval_sound.py \
  training/test_sound_passes.py \
  training/test_contrary_concepts.py \
  training/test_hitl_contrary.py \
  training/test_eval_pipeline.py \
  -q
```

If the change touches scansion, add:

```bash
python -m pytest \
  training/test_scansion.py \
  training/test_rhyme_kinds.py \
  training/test_rhyme_pair_sense.py \
  training/test_end_rhyme_structure.py \
  -q
```

If the change touches shared retrieval, graph behavior, `prosody_analyzer`,
`scriblerus_sound`, `dual_space`, or result decoration, run:

```bash
python -m pytest training/ -q
```

Any new failure is a regression unless it is demonstrated to be pre-existing
on the exact pre-change commit.

---

## 6. Evaluation gates

### Sound gate

Use `training/eval_sound.py` with the frozen corpus and Sound pairs.

Required comparison:

- defaults
- calibrated weights
- linear Sound ranker, when enough pairs exist
- the prosody experiment

Required report:

- MRR
- Recall@1, Recall@3, Recall@5, Recall@10
- MAP
- nDCG@5 and nDCG@10
- poem-held-out or leave-one-poem-out result
- query count and poem count
- confidence interval
- unseen-poem performance

Do not claim lift from a run that fits and evaluates the same poem.

### Contrary gate

Use the frozen candidate pools recorded in the prior Contrary ablation runs;
do not re-enter graph retrieval when testing a post-graph prosody concern.

Required invariants:

- same test queries
- same 98 final passages and candidate identity, for the recorded Row 2/3
  artifact
- no added, removed, or substituted candidates
- no change to graph admission, rejection, or candidate count
- `SCRIBLER_CONTRARY_RERANK=1`
- `CONTRARY_CE=1`
- `CONTRARY_CE_REPAIR=1`

Recorded Row 3 reference point:

| MRR | Hit@1 | MAP | nDCG@5 | nDCG@10 |
|---:|---:|---:|---:|---:|
| 0.3635 | 0.3077 | 0.0908 | 0.1365 | 0.1421 |

The update passes only if the frozen Contrary replay is unchanged. A Sound
improvement that reduces any Contrary metric is not promotable on that basis
alone.

### Channel-separation gate

Report Sense-on-Sound separability through `training/eval_cross.py` as a
diagnostic:

- Sense-only retrieval on Sound gold should remain meaningfully below the
  Sound policy.
- Sound calibration or prosody training must not become a claim that Sense
  retrieval improved.
- If Sound annotations appear on Contrary results, verify that result order
  and candidate identity are byte-for-byte equivalent after removing the
  annotation-only fields.

---

## 7. Promotion matrix

| Change type | Tests required | Promotion rule |
|---|---|---|
| Sound docs only | None | No protected artifact/code changes |
| Sound-ranker config only | Fast regression + Sound@k | No Contrary or global Sense mutation |
| `prosody_analyzer` or Sound search | Full `training/` tests + Sound@k + Contrary frozen replay | Candidate identity and Contrary metrics unchanged |
| `dual_space` or result decoration | Full `training/` tests + Contrary order comparison | Sense/Contrary rank unchanged after removing Sound metadata |
| Global `ml.py`, DB vectors, or calibration | **Blocked by this harness** | Needs a separate Contrary/Sense project and explicit approval |
| Contrary output directory/checkpoint | **Blocked by this harness** | Never used by prosody work |
| Live activation of `active_round.json` | Sound active-round snapshot + replay | Restore or preserve prior round; do not conflate with model promotion |

---

## 8. Postflight and sign-off

1. Recompute all protected SHA-256 hashes and compare them to preflight.
2. Run:

   ```bash
   git --no-pager diff --name-only
   git --no-pager status --short
   ```

3. Confirm no protected private/generated artifact changed unexpectedly.
4. Store one `eval-summary.json` in the experiment directory containing:
   - experiment name and code commit
   - corpus, pair, gold, and protected-artifact hashes
   - train/validation/test poem or query split IDs
   - random seed
   - baseline and treatment metrics
   - Contrary candidate-identity result
   - tests run
   - outcome: `pass`, `fail`, or `not-promotable`
5. Promotion is allowed only when:
   - protected hashes match;
   - required tests pass;
   - Sound evaluation is reproducible on held-out poems;
   - the frozen Contrary replay is unchanged;
   - no Contrary data was used to train the Sound/prosody model.

---

## 9. Stop conditions

Stop immediately and restore the last approved state if any of these occur:

- `training/out/contrary_embedder` changes.
- `contrary_gold_enriched.jsonl`, `foil_cache.json`, or Contrary history
  changes.
- Postgres embeddings or `embed_calibration*.json` change.
- A prosody training run uses Sense-pad or Contrary/HITL labels.
- Contrary candidates or their order change in the frozen comparison.
- Contrary MRR, Hit@1, MAP, or nDCG decreases.
- Sound and Sense evaluation output directories are mixed.
- A run cannot be reproduced from the saved config, hashes, seed, and split.

---

## 10. One-line rule

**Prosody may learn a separate score; it may not change the Contrary
candidate set, the Contrary orderer, the global Sense embedder, or their
frozen evidence.**
