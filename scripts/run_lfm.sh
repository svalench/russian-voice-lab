#!/bin/zsh
set -euo pipefail
cd "${0:A:h:h}"
exec .venv/bin/python scripts/run_lfm.py
