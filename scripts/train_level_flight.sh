#!/usr/bin/env bash
# Обучение только Stage 1 (горизонтальный полёт). Переменные RUN_NAME / DEVICE / NUM_ENVS можно переопределить.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ! -d .venv ]]; then
  echo "ERROR: .venv not found. Follow README.md installation steps first." >&2
  exit 2
fi
# shellcheck disable=SC1091
source .venv/bin/activate

RUN_NAME="${RUN_NAME:-level_flight_v001}"
DEVICE="${DEVICE:-cuda:0}"
NUM_ENVS="${NUM_ENVS:-128}"
NUM_STEPS="${NUM_STEPS:-64}"
MINIBATCH_SIZE="${MINIBATCH_SIZE:-2048}"
TIMESTEPS="${TIMESTEPS:-5000000}"

if [[ "$DEVICE" == cuda* ]]; then
  python -m autopilot check
fi

exec python -m autopilot train \
  --run-name "$RUN_NAME" \
  --device "$DEVICE" \
  --start-stage 1 \
  --no-auto-curriculum \
  --num-envs "$NUM_ENVS" \
  --num-steps "$NUM_STEPS" \
  --minibatch-size "$MINIBATCH_SIZE" \
  --epochs 4 \
  --total-timesteps "$TIMESTEPS" \
  --eval-interval 10 \
  --eval-envs 128 \
  --save-interval 10
