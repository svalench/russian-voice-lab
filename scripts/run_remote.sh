#!/bin/zsh
set -euo pipefail
cd "${0:A:h:h}"
python="${VOICE_LAB_PYTHON:-.venv/bin/python}"
[[ -x "$python" ]] || { print -u2 "Сначала выполните ./scripts/setup_remote.sh"; exit 1; }
exec "$python" scripts/run_remote.py "$@"
