# Contrary gold evaluation history

Append-only. Add runs; do not rewrite earlier entries.

## 2026-12-06 — a2_baseline

- Input: `sense_pad.jsonl`, filtered to `relation=opposite`.
- Scope: 168 contrary queries / 731 gold rows.
- Output: `contrary_gold_enriched.jsonl`.
- Status: interrupted after `Party` (3 rows); 167 queries remained.
- Determinism: Ollama `temperature=0`, `seed=42`.
- Cache: `foil_cache.json`; exact model request and prompt key.
- Resume: completed `run_tag` queries skip unless `--reprocess-completed`.
- Retrieval: full Contrary pipeline, top 100.
- Reachability history and first false-to-true unlock are stored on each gold item.

One-time cache-warming restart:

```bash
python scripts/enrich_gold.py \
  --input contrary_gold_enriched.jsonl \
  --output contrary_gold_enriched.jsonl \
  --foil-cache foil_cache.json \
  --run-tag "a2_baseline" \
  --cause "Untuned contrary retriever baseline (top-100 pool)" \
  --reprocess-completed
```

Normal interrupted-run resume:

```bash
python scripts/enrich_gold.py \
  --input contrary_gold_enriched.jsonl \
  --output contrary_gold_enriched.jsonl \
  --foil-cache foil_cache.json \
  --run-tag "a2_baseline" \
  --cause "Untuned contrary retriever baseline (top-100 pool)"
```

