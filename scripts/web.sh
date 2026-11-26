#!/usr/bin/env bash
# Запуск локального веб-пульта после проверки Python / CUDA / Tesla P100.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ! -d .venv ]]; then
  echo "ERROR: .venv not found. Run ./scripts/install_p100.sh or create .venv first." >&2
  exit 2
fi
# shellcheck disable=SC1091
source .venv/bin/activate

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"

python -m autopilot check
exec python -m autopilot web --host "$HOST" --port "$PORT" "$@"
