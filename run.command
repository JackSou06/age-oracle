#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [ -x .venv/bin/python ]; then
  AGE_ORACLE_PYTHON="$PWD/.venv/bin/python"
elif [ -x ../../work/age-oracle-venv/bin/python ]; then
  AGE_ORACLE_PYTHON="$PWD/../../work/age-oracle-venv/bin/python"
else
  python3 -m venv .venv
  AGE_ORACLE_PYTHON="$PWD/.venv/bin/python"
  "$AGE_ORACLE_PYTHON" -m pip install -r requirements.lock.txt
fi
if [ ! -f frontend/dist/index.html ]; then
  echo 'Missing frontend build. Run: cd frontend && npm ci && npm run build'
  exit 1
fi
echo "Age Oracle: http://127.0.0.1:${AGE_ORACLE_PORT:-8000}"
echo 'Press Control-C to stop. Sessions last one hour and reset when the server restarts.'
exec "$AGE_ORACLE_PYTHON" -m uvicorn backend.main:app --host 127.0.0.1 --port "${AGE_ORACLE_PORT:-8000}"
