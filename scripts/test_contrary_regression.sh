#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="backend:${PYTHONPATH:-}"

python -m pytest \
  training/test_contrary_concepts.py \
  training/test_hitl_contrary.py \
  training/test_eval_pipeline.py \
  -q
