#!/usr/bin/env bash
# Start the API.
#
# Default: --reload with watchfiles (required for --reload-exclude to work).
# Without watchfiles, uvicorn StatReload polls the whole tree and pegs a CPU.
# Use --no-reload for a quieter process (restart manually after Python edits).
set -euo pipefail
cd "$(dirname "$0")"

PORT="${PORT:-8000}"

if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Port $PORT already in use — stopping the existing listener..."
  # Prefer killing only uvicorn on that port
  for pid in $(lsof -nP -iTCP:"$PORT" -sTCP:LISTEN -t 2>/dev/null); do
    kill "$pid" 2>/dev/null || true
  done
  sleep 1
  if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "ERROR: could not free port $PORT. Run: lsof -i :$PORT"
    exit 1
  fi
fi

if [[ "${1:-}" == "--no-reload" ]]; then
  echo "Starting http://127.0.0.1:$PORT (no reload; first import can take ~10s)..."
  exec ./venv/bin/uvicorn main:app --host 127.0.0.1 --port "$PORT"
fi

echo "Starting http://127.0.0.1:$PORT (reload; watching *.py only)..."
exec ./venv/bin/uvicorn main:app --host 127.0.0.1 --port "$PORT" --reload \
  --reload-dir . \
  --reload-include '*.py' \
  --reload-exclude 'venv' \
  --reload-exclude '.venv' \
  --reload-exclude 'scribler-bot' \
  --reload-exclude 'html_sources' \
  --reload-exclude '.git' \
  --reload-exclude '__pycache__'
