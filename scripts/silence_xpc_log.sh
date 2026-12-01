#!/usr/bin/env bash
# XPCLog.txt плагина XPlaneConnect пишется с LOG_TRACE на каждый GETD/DREF-запрос:
# при опросе 16 dataref на 25 Гц это ~80 КБ/с (~7 ГБ в сутки) и лишние fflush.
# Скрипт заменяет файл симлинком на /dev/null (обратимо: бэкап XPCLog.txt.bak).
#
# Использование: scripts/silence_xpc_log.sh ["/путь/к/X-Plane 11"]
set -euo pipefail

XP_DIR="${1:-$HOME/.local/share/Steam/steamapps/common/X-Plane 11}"
LOG="$XP_DIR/XPCLog.txt"

if [[ ! -d "$XP_DIR" ]]; then
    echo "X-Plane directory not found: $XP_DIR" >&2
    exit 1
fi

if [[ -L "$LOG" && "$(readlink -f "$LOG")" == "/dev/null" ]]; then
    echo "already silenced: $LOG -> /dev/null"
    exit 0
fi

if [[ -f "$LOG" && ! -L "$LOG" ]]; then
    mv -f "$LOG" "$LOG.bak"
    echo "backup: $LOG.bak"
fi

ln -sfn /dev/null "$LOG"
echo "silenced: $LOG -> /dev/null"
echo "revert with: rm -f \"$LOG\" && mv \"$LOG.bak\" \"$LOG\""
