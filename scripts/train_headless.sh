#!/usr/bin/env bash
# Фоновое обучение без UI (не обрывается при закрытии терминала); аргументы пробрасываются в train.
cd "$(dirname "$0")/.." || exit 1
if [ -d .venv ]; then source .venv/bin/activate; fi
NAME="goalpilot_$(date +%Y%m%d_%H%M%S)"
mkdir -p "runs/$NAME"
nohup python -u -m autopilot train --run-name "$NAME" "$@" > "runs/$NAME/train.log" 2>&1 &
echo $! > "runs/$NAME/trainer.pid"
echo "started $NAME (pid $!)  ->  tail -f runs/$NAME/train.log"
