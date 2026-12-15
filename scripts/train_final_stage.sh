#!/usr/bin/env bash
# Продолжение ILS-обучения с последнего этапа curriculum в экономичном режиме.
#
# По умолчанию продолжает runs/ils_s4_flare (стартовал с best.pt прогона ils_s2_fix_h)
# с этапа 4 (flare & touchdown) и включает авто-переход на финальный этап 5
# (full ILS + crosswind), как только success этапа 4 дотянет до порога
# (0.35 = min(advance_success, 0.9 * ILS_STAGE_CEILING[3])).
#
# Награда: на пробеге не штрафуется скорость/высота (раньше это давало -12/шаг и делало
# успешную посадку хуже аварии), добавлены умеренные w_vz_flare и w_hdg_align.
# REWARD_VERSION оставлен 13, чтобы сохранить живые веса fix_h (иначе возврат -2000).
#
# Скорость: пресет p100_speed — 32768 сред, rollout 32 шага, minibatch 65536 (~600k sps на P100,
# ~1.7 ГиБ VRAM из 12 ГиБ). Это максимум пропускной способности карты.
# Экономичный режим (если GPU нужен кому-то ещё):
#   NUM_ENVS=8192 MINIBATCH=16384 EVAL_INTERVAL=50 ./scripts/train_final_stage.sh
#
# На одном GPU держим ровно один тренер: прочие процессы `python -m autopilot train` гасятся
# по SIGTERM (это корректная остановка с сохранением latest.pt).
#
# Примеры:
#   ./scripts/train_final_stage.sh                     # этап 4 -> авто 5 (штатный путь), максимальная скорость
#   STAGE=5 ./scripts/train_final_stage.sh             # принудительно финальный этап
#   NUM_ENVS=8192 ./scripts/train_final_stage.sh       # экономичный режим
set -euo pipefail
cd "$(dirname "$0")/.." || exit 1
# Интерпретатор берём по явному пути: `source .venv/bin/activate` под `set -u`
# может не сработать в неинтерактивной сессии (тогда тренер падает с "python: not found").
PY=".venv/bin/python"
if [[ ! -x "$PY" ]]; then
  PY="$(command -v python3 || command -v python || true)"
fi
if [[ -z "$PY" ]]; then
  echo "ERROR: не найден python (нужен .venv или python3 в PATH)" >&2
  exit 3
fi

RUN="${RUN:-ils_s5_crosswind}"
STAGE="${STAGE:-5}"                  # 4 = flare & touchdown, 5 = full ILS + crosswind
NUM_ENVS="${NUM_ENVS:-32768}"        # максимум скорости: 32k сред (p100_speed)
MINIBATCH="${MINIBATCH:-65536}"
EVAL_ENVS="${EVAL_ENVS:-64}"
EVAL_INTERVAL="${EVAL_INTERVAL:-40}"  # как в p100_speed: редкая оценка экономит больше, чем даёт
TOTAL="${TOTAL:-60000000000}"
MIX="${MIX:-0.5}"                   # 0.35 держит повторение пройденных этапов (не даёт забыть s1)
ANCHOR="${ANCHOR:-0.2}"
LR="${LR:-1e-5}"                     # fine-tune этапа 4: 1e-4 на этой стадии разваливал s1 (ret -730 в прошлой сессии)
RUNDIR="runs/$RUN"
LOG="$RUNDIR/train.log"
CKPT="$RUNDIR/checkpoints/latest.pt"

if [[ ! -f "$CKPT" ]]; then
  echo "ERROR: нет $CKPT — продолжать нечего (RUN=$RUN)" >&2
  exit 2
fi

stop_trainer() {   # $1 = pid; SIGTERM = штатная остановка с записью latest.pt
  local pid="$1"
  kill -0 "$pid" 2>/dev/null || return 0
  echo "  SIGTERM -> $pid (штатное сохранение latest.pt)"
  kill -TERM "$pid" 2>/dev/null || true
  for _ in $(seq 1 60); do
    kill -0 "$pid" 2>/dev/null && sleep 1 || return 0
  done
  echo "  ! $pid не завершился за 60 с — не трогаю" >&2
}

echo "== освобождение GPU: один тренер на карту =="
mapfile -t PIDS < <(pgrep -f 'python.*-m autopilot train' || true)
for pid in ${PIDS[@]+"${PIDS[@]}"}; do
  stop_trainer "$pid"
done

# Снимок чекпоинта перед сменой этапа: если старт окажется неудачным, есть куда вернуться.
SNAP="$RUNDIR/checkpoints/latest_before_stage${STAGE}.pt"
if [[ ! -f "$SNAP" ]]; then
  cp "$CKPT" "$SNAP"
  echo "  снимок: $SNAP"
fi

mkdir -p "$RUNDIR"
{
  echo
  echo "=== $(date '+%Y-%m-%d %H:%M:%S') запуск: run=$RUN stage=$STAGE envs=$NUM_ENVS mb=$MINIBATCH eval_envs=$EVAL_ENVS ==="
} >> "$LOG"

nohup "$PY" -u -m autopilot train --task ils \
  --run-name "$RUN" --resume auto \
  --preset p100_speed \
  --num-envs "$NUM_ENVS" --minibatch-size "$MINIBATCH" --eval-envs "$EVAL_ENVS" \
  --total-timesteps "$TOTAL" \
  --start-stage "$STAGE" --allow-unvalidated-stage \
  --eval-interval "$EVAL_INTERVAL" --save-interval 25 \
  --lr "$LR" --no-adapt-lr --target-kl 0.01 --gamma 0.9997 \
  --entropy-mode mc --ent-coef 0.003 \
  --mix-current "$MIX" --anchor-kl-coef "$ANCHOR" \
  --advance-success 0.35 --separate-vf \
  >> "$LOG" 2>&1 &
PID=$!
echo "$PID" > "$RUNDIR/trainer.pid"
echo "started $RUN (pid $PID, stage $STAGE)  ->  tail -f $LOG"
