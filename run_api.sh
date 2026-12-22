#!/usr/bin/env bash
# Start the research stack: Ollama (Motif poles / forks) + API.
#
# Default: --reload with watchfiles (required for --reload-exclude to work).
# Without watchfiles, uvicorn StatReload polls the whole tree and pegs a CPU.
# Use --no-reload for a quieter process (restart manually after Python edits).
# Use --skip-ollama to start API only (unmapped Contrary invent off).
# Use --restart-ollama to kill + restart the daemon (Metal "failed to create library").
# This script never loads model weights. Invent loads them on demand, and the API
# refuses the load when it would not fit in memory (OLLAMA_MIN_HEADROOM_GB).
set -euo pipefail
cd "$(dirname "$0")"

PORT="${PORT:-8000}"
OLLAMA_HOST="${OLLAMA_HOST:-127.0.0.1}"
OLLAMA_PORT="${OLLAMA_PORT:-11434}"
OLLAMA_URL="http://${OLLAMA_HOST}:${OLLAMA_PORT}"
# ~1.9 GB Q4 invent model — fits an 8 GB Apple Silicon Mac beside MiniLM + Next.
OLLAMA_MODEL="${OLLAMA_MODEL:-qwen2.5:3b}"
export OLLAMA_MODEL
# Same pinned-foil file as training/eval_pipeline.py. Hits skip Ollama;
# a cold miss still writes the new request back into this file.
export SCRIBLER_OLLAMA_CACHE="${SCRIBLER_OLLAMA_CACHE:-$PWD/foil_cache.json}"
export OLLAMA_SEED="${OLLAMA_SEED:-42}"
# Live Contrary invent reads corpus anchor lines. Eval turns this off.
export SCRIBLER_CONTRARY_ANCHOR_INVENT="${SCRIBLER_CONTRARY_ANCHOR_INVENT:-1}"
# Live Contrary search defaults to final post-graph bi-encoder + repaired CE.
# Early stage-1 CE sift is opt-in. Explicit 0 values remain intact for ablations.
export SCRIBLER_CONTRARY_RERANK="${SCRIBLER_CONTRARY_RERANK:-1}"
export CONTRARY_CE="${CONTRARY_CE:-0}"
export CONTRARY_OUTPUT_CE="${CONTRARY_OUTPUT_CE:-1}"
export CONTRARY_CE_REPAIR="${CONTRARY_CE_REPAIR:-1}"
# Embedder: ml.py names it (gte-small). Override with SCRIBLER_EMBED_MODEL only when
# you have also rolled the stored vectors back (`python reembed.py rollback`).
if [[ -n "${SCRIBLER_EMBED_MODEL:-}" ]]; then
  export SCRIBLER_EMBED_MODEL
  echo "Embedder · ${SCRIBLER_EMBED_MODEL} (override)"
fi
SKIP_OLLAMA=0
RESTART_OLLAMA=0
UV_ARGS=()
for arg in "$@"; do
  if [[ "$arg" == "--skip-ollama" ]]; then
    SKIP_OLLAMA=1
  elif [[ "$arg" == "--restart-ollama" ]]; then
    RESTART_OLLAMA=1
  else
    UV_ARGS+=("$arg")
  fi
done

start_ollama_daemon() {
  echo "Ollama · starting daemon (ollama serve, 1 model, 1 request at a time)…"
  OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1 \
    nohup ollama serve > /tmp/scribler-ollama.log 2>&1 &
  disown || true
  for _ in $(seq 1 40); do
    if curl -sf -m 1 "${OLLAMA_URL}/api/tags" >/dev/null 2>&1; then
      echo "Ollama · up on :${OLLAMA_PORT}"
      return 0
    fi
    sleep 0.5
  done
  echo "ERROR: ollama serve did not become ready. See /tmp/scribler-ollama.log"
  return 1
}

restart_ollama_daemon() {
  echo "Ollama · restarting daemon (quit app + killall + serve)…"
  osascript -e 'quit app "Ollama"' >/dev/null 2>&1 || true
  killall ollama 2>/dev/null || true
  sleep 1
  start_ollama_daemon
}

# Free memory held by models this desk does not use (e.g. an 8B left resident).
# `ollama stop` only unloads; it never loads.
unload_other_models() {
  local name
  while read -r name; do
    [[ -z "${name}" || "${name}" == "${OLLAMA_MODEL}" ]] && continue
    echo "Ollama · unloading resident ${name} (not the invent model)"
    ollama stop "${name}" >/dev/null 2>&1 || true
  done < <(ollama ps 2>/dev/null | awk 'NR>1 {print $1}')
}

ensure_ollama() {
  if [[ "$SKIP_OLLAMA" -eq 1 ]]; then
    echo "Ollama · skipped (--skip-ollama)"
    return 0
  fi
  if ! command -v ollama >/dev/null 2>&1; then
    echo "ERROR: ollama not on PATH. Install from https://ollama.com then re-run ./run_api.sh"
    exit 1
  fi

  if [[ "$RESTART_OLLAMA" -eq 1 ]]; then
    restart_ollama_daemon || exit 1
  elif curl -sf -m 2 "${OLLAMA_URL}/api/tags" >/dev/null 2>&1; then
    echo "Ollama · already up on :${OLLAMA_PORT}"
  else
    start_ollama_daemon || exit 1
  fi

  # First run downloads weights (~2 GB). Later runs are a quick tags check.
  if curl -sf -m 5 "${OLLAMA_URL}/api/tags" | grep -q "\"${OLLAMA_MODEL}\""; then
    echo "Ollama · model ${OLLAMA_MODEL} present (not loaded — loads on first unmapped Contrary)"
  else
    echo "Ollama · pulling ${OLLAMA_MODEL} (one-time download)…"
    ollama pull "${OLLAMA_MODEL}"
  fi

  unload_other_models
}

# Offline widen caches (shipped in git for easy setup). Warn if missing; do not
# block Ask — Motif / forks still work. Non-techies should not rebuild DNB.
ensure_widen_caches() {
  local dnb="data/dnb_aliases/aliases.json"
  local ecco="data/period_vocab/words-v2/words-ECCO.json"
  if [[ -f "$dnb" ]]; then
    echo "Widen · DNB aliases present ($(wc -c <"$dnb" | tr -d ' ') bytes)"
  else
    echo "Widen · DNB aliases missing ($dnb) — entity bridges off until restored from git"
  fi
  if [[ -f "$ecco" ]]; then
    echo "Widen · ECCO period vocab present"
  else
    echo "Widen · ECCO freqs missing — fetching once (needs network)…"
    if ./venv/bin/python -m training.period_vocab; then
      echo "Widen · ECCO period vocab ready"
    else
      echo "Widen · ECCO fetch failed — sterile period_vocab edges will be skipped"
    fi
  fi
}

ensure_widen_caches
ensure_ollama

if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Port $PORT already in use — stopping the existing listener..."
  for pid in $(lsof -nP -iTCP:"$PORT" -sTCP:LISTEN -t 2>/dev/null); do
    kill "$pid" 2>/dev/null || true
  done
  sleep 1
  if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "ERROR: could not free port $PORT. Run: lsof -i :$PORT"
    exit 1
  fi
fi

export PYTHONPATH="${PWD}/backend:${PWD}:${PYTHONPATH:-}"
# Sense embedder lives in ./.hf_cache — never phone the Hub on Ask (proxy 403
# / retry storms made Motif inject + corpus sit for minutes).
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

if [[ "${UV_ARGS[0]:-}" == "--no-reload" ]]; then
  echo "Starting http://127.0.0.1:$PORT (no reload; first import can take ~10s)…"
  exec ./venv/bin/uvicorn main:app --app-dir backend --host 127.0.0.1 --port "$PORT"
fi

echo "Starting http://127.0.0.1:$PORT (reload; watching backend/ and training/ *.py)…"
exec ./venv/bin/uvicorn main:app --app-dir backend --host 127.0.0.1 --port "$PORT" --reload \
  --reload-dir backend \
  --reload-dir training \
  --reload-include '*.py' \
  --reload-exclude '__pycache__'
