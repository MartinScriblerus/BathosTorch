# Contrary gold eval runbook

## Current process

- [ ] Warm/finalize `a2_baseline` with the full top-100 pool.
- [ ] Record reachable/unreachable counts and median best rank.
- [ ] Preserve `contrary_gold_enriched.jsonl` as the next run's input.
- [ ] Reuse `foil_cache.json`; do not regenerate foils unless prompts/model change.
- [ ] Run ablation evals with the same gold, cache, seed, and run tag convention.
- [ ] Append each completed run to `CONTRARY_GOLD_EVAL_HISTORY.md`.

## Baseline

```bash
python scripts/enrich_gold.py \
  --input contrary_gold_enriched.jsonl \
  --output contrary_gold_enriched.jsonl \
  --foil-cache foil_cache.json \
  --run-tag "a2_baseline" \
  --cause "Untuned contrary retriever baseline (top-100 pool)"
```

First run after enabling the disk cache:

```bash
python scripts/enrich_gold.py \
  --input contrary_gold_enriched.jsonl \
  --output contrary_gold_enriched.jsonl \
  --foil-cache foil_cache.json \
  --run-tag "a2_baseline" \
  --cause "Untuned contrary retriever baseline (top-100 pool)" \
  --reprocess-completed
```

## Ablations

```bash
python -m training.eval_pipeline \
  --mode full \
  --relations opposite
```

Tag later passes consistently, for example:

```bash
python scripts/enrich_gold.py \
  --input contrary_gold_enriched.jsonl \
  --output contrary_gold_enriched.jsonl \
  --foil-cache foil_cache.json \
  --run-tag "a3_full_ft" \
  --cause "Full fine-tuned retriever comparison"
```

## Invariants

- Keep `reachable`, `best_rank`, `reachability_history`, and `unlocked_by`.
- Do not delete existing history or overwrite `foil_cache.json`.
- A cache hit bypasses Ollama preflight; a cold miss requires Ollama.
- Use a new `run_tag` for every meaningful retriever/model change.

