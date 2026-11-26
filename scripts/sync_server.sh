#!/usr/bin/env bash
# Безопасный перенос проекта на Debian-сервер по SSH без перезаписи серверного .venv и сохранённых весов в runs/.
# Пример: ./scripts/sync_server.sh user@192.168.1.50 ~/xplane-autopilot
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# -lt 1 ]]; then
  echo "Использование: $0 <user@server> [удалённый_каталог]" >&2
  exit 2
fi

TARGET="$1"
REMOTE_DIR="${2:-xplane-autopilot}"

rsync -avz --delete \
  --exclude='.venv/' \
  --exclude='runs/' \
  --exclude='__pycache__/' \
  --exclude='.pytest_cache/' \
  --exclude='.git/' \
  --exclude='*.tmp' \
  ./ "${TARGET}:${REMOTE_DIR}/"

echo "Синхронизация завершена (каталоги .venv и runs на сервере не тронуты)."
echo "Дальше на сервере: ssh ${TARGET} 'cd ${REMOTE_DIR} && bash scripts/check_debian_p100.sh'"
