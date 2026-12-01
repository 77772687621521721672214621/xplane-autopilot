#!/usr/bin/env bash
# Дообучение чекпоинта под GPU (Tesla P100 / CUDA).
#
#   ./scripts/finetune_xplane.sh [чекпоинт] [выходной_чекпоинт]
#
# Переменные окружения:
#   PYTHON=...        интерпретатор с torch+CUDA (по умолчанию python)
#   DEVICE=cuda:0     устройство обучения
#   RUN_NAME=...      каталог прогона в runs/
#   MAX_UPDATES=300   ограничение числа PPO-апдейтов (для быстрого прогона)
#   TOTAL_TIMESTEPS=50000000
#   PRESET=p100_speed (p100_standard/p100_fast/p100_speed/p100_turbo/p100_extreme)
set -euo pipefail
cd "$(dirname "$0")/.."

CKPT="${1:-stage_4_done.pt}"
OUT="${2:-stage_5_xplane.pt}"
RUN="${RUN_NAME:-goalpilot_stage5_xplane}"
DEVICE="${DEVICE:-cuda:0}"
MAX_UPDATES="${MAX_UPDATES:-300}"
# stage_4_done.pt уже прошёл ~5.5 млрд шагов, поэтому бюджет должен быть выше
# текущего global_step; сессию ограничивает --max-updates.
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-6000000000}"
PY="${PYTHON:-python}"
LR="${LR:-}"
# Вес бонуса энтропии. При батче 1M (p100_speed) прежние 0.005 разгоняют sigma:
# на замерах ent полз от -1.0 к -0.3, а score падал 0.585 -> 0.574 -> 0.569.
# С 0.001 энтропия держится около -1.2, score растёт 0.585 -> 0.596.
# ВАЖНО: ent_coef — live-параметр, и при --resume значение из чекпоинта перетирает
# умолчание, поэтому передаём его флагом явно.
ENT_COEF="${ENT_COEF:-0.001}"
# Число эпох PPO на rollout: 4 — консервативно, 2 — примерно вдвое быстрее по
# времени на шаг среды (апдейт = основной расход на P100, см. README 3.7).
EPOCHS="${EPOCHS:-4}"
# Частоты eval/save по умолчанию берутся из пресета (у p100_speed это 40 и 20):
# задавайте переменные, только если нужен свой режим.
EVAL_ARGS=(); [[ -n "${EVAL_INTERVAL:-}" ]] && EVAL_ARGS=(--eval-interval "$EVAL_INTERVAL")
SAVE_ARGS=(); [[ -n "${SAVE_INTERVAL:-}" ]] && SAVE_ARGS=(--save-interval "$SAVE_INTERVAL")
# Пресеты (замеры scripts/bench_speed.py на P100): p100_standard 2k сред ~250k sps,
# p100_fast 8k ~440k, p100_speed 32k ~573k. p100_turbo/extreme — эксперименты.
# p100_speed = 32768 сред x 32 шага => 1,048,576 шагов за апдейт.
PRESET="${PRESET:-p100_speed}"

if [[ ! -f "$CKPT" ]]; then
  echo "checkpoint not found: $CKPT" >&2
  exit 1
fi

echo "[finetune] $CKPT -> $OUT (device=$DEVICE, run=$RUN, updates=$MAX_UPDATES, preset=$PRESET, epochs=$EPOCHS)"
LR_ARGS=()
[[ -n "$LR" ]] && LR_ARGS=(--lr "$LR")
"$PY" -m autopilot train \
  --resume "$CKPT" \
  "${LR_ARGS[@]}" \
  --run-name "$RUN" \
  --start-stage 5 \
  --allow-unvalidated-stage \
  --device "$DEVICE" \
  --preset "$PRESET" \
  --epochs "$EPOCHS" \
  --ent-coef "$ENT_COEF" \
  --action-delay 3 \
  --mix-current 0.85 \
  --total-timesteps "$TOTAL_TIMESTEPS" \
  --max-updates "$MAX_UPDATES" \
  "${EVAL_ARGS[@]}" \
  "${SAVE_ARGS[@]}"

LATEST="runs/$RUN/checkpoints/latest.pt"
BEST="runs/$RUN/checkpoints/best.pt"
[[ -f "$LATEST" ]] || { echo "no checkpoint produced: $LATEST" >&2; exit 1; }
if [[ "${SAVE_BEST:-0}" == "1" && -f "$BEST" ]]; then
  cp -f "$BEST" "$OUT"
else
  cp -f "$LATEST" "$OUT"
fi
echo "[finetune] saved $OUT ($(stat -c%s "$OUT" 2>/dev/null || wc -c < "$OUT") bytes)"
