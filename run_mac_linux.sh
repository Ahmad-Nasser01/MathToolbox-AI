#!/usr/bin/env bash
# First run: creates .venv and installs packages (a few minutes, needs internet).
# Later runs start at once. Needs Python 3.10, 3.11 or 3.12 (the OCR package does not support 3.13+).
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  PY=""
  for c in python3.12 python3.11 python3.10 python3; do
    if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(not (3,10) <= sys.version_info[:2] <= (3,12))'; then PY="$c"; break; fi
  done
  if [ -z "$PY" ]; then echo "Python 3.10-3.12 not found. Install Python 3.12 from python.org and run again."; exit 1; fi
  echo "Creating virtual environment with $PY ..."
  "$PY" -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt || { rm -rf .venv; echo "Setup failed; run again."; exit 1; }
fi
.venv/bin/python -m streamlit run mathtoolbox/app.py
