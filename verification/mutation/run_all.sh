#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
if [ -n "${PYTHON:-}" ]; then exec "$PYTHON" experiment.py "$@"; fi
if [ -x ../ULT_CNN/.venv/Scripts/python.exe ]; then exec ../ULT_CNN/.venv/Scripts/python.exe experiment.py "$@"; fi
exec python3 experiment.py "$@"
