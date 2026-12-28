#!/usr/bin/env bash
# Run the jev-compatible sidecar. BigRabbit must be serving on :1919 (we only
# call its /v1/score; we never modify or restart it).
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/uvicorn ]; then
  echo "creating venv + installing fastapi/uvicorn ..."
  python3 -m venv .venv
  .venv/bin/pip install -q fastapi uvicorn
fi
PORT="${JEV_PORT:-1921}"
exec .venv/bin/uvicorn jev_api:app --host 0.0.0.0 --port "$PORT"
