#!/usr/bin/env bash
# Build the venv: scripts/bootstrap.sh [VENV_DIR, default <repo>/.venv]
# Same script here and on a rented box. Needs Python 3.12 (override with PYTHON=/path/to/python3.12) and
# uses whatever pip index the machine is configured with.
# Installs env/requirements-lock.txt (exact set, no re-resolve) when it exists, else env/requirements.txt.
set -euo pipefail
ROOT=$(dirname "$(dirname "$(readlink -f "$0")")")
VENV=${1:-$ROOT/.venv}
PYTHON=${PYTHON:-python3.12}

echo ">> [$(date +%T)] venv $VENV from $("$PYTHON" -V)"
"$PYTHON" -m venv "$VENV"
PY=$VENV/bin/python

if [ -f "$ROOT/env/requirements-lock.txt" ]; then
  echo ">> [$(date +%T)] pip install (lock)"
  "$PY" -m pip install -q --no-deps --retries 10 --timeout 60 -r "$ROOT/env/requirements-lock.txt"
else
  echo ">> [$(date +%T)] pip install (top-level pins)"
  "$PY" -m pip install -q --retries 10 --timeout 60 -r "$ROOT/env/requirements.txt"
fi

echo ">> [$(date +%T)] pip check"
"$PY" -m pip check
echo ">> [$(date +%T)] done: $VENV"
