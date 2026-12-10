#!/bin/zsh
set -euo pipefail
cd "${0:A:h:h}"
knowledge=1
for arg in "$@"; do
  case "$arg" in
    --without-knowledge) knowledge=0 ;;
    --help|-h) print "Usage: ./scripts/setup_remote.sh [--without-knowledge]"; exit 0 ;;
    *) print -u2 "Неизвестный параметр: $arg"; exit 1 ;;
  esac
done
[[ "$(uname -m)" == arm64 ]] || { print -u2 "Требуется Mac с Apple Silicon, без Rosetta."; exit 1; }
command -v uv >/dev/null || { print -u2 "Установите uv: brew install uv"; exit 1; }
command -v npm >/dev/null || { print -u2 "Установите Node.js: brew install node"; exit 1; }
export UV_CACHE_DIR="$PWD/.cache/uv" UV_PYTHON_INSTALL_DIR="$PWD/.cache/python"
export HF_HOME="$PWD/.cache/huggingface" HF_HUB_DISABLE_TELEMETRY=1
extras=(--extra remote)
[[ "$knowledge" == 1 ]] && extras+=(--extra knowledge)
uv sync --frozen "${extras[@]}"
npm ci --cache .cache/npm --ignore-scripts --no-audit --no-fund
.venv/bin/python scripts/prepare.py assets
# No local language model or Qwen TTS weights in this mode.
.venv/bin/python scripts/prepare.py models --only-asr
.venv/bin/python scripts/download_silero.py
.venv/bin/python scripts/build_reactions.py
if [[ "$knowledge" == 1 ]]; then
  .venv/bin/python scripts/setup_knowledge.py
  .venv/bin/python scripts/build_knowledge.py --rebuild
fi
print "Готово. Скопируйте .env.example в .env и задайте адрес API, модель и при необходимости ключ."
print "Проверка: ./scripts/run_remote.sh --check-api"
print "Запуск: ./scripts/run_remote.sh → http://127.0.0.1:8765"
