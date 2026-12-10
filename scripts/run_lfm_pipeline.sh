#!/bin/zsh
set -euo pipefail
cd "${0:A:h:h}"
export VOICE_LAB_LFM_MODE=pipeline
exec .venv/bin/python scripts/run_lfm.py
