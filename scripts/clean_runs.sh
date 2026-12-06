#!/usr/bin/env bash
# Чистка старых прогонов обучения с защитой эталонных весов.
#
# Эталон «удержания полёта» — best/goal_best_07156.pt (task=goal, obs_dim=24,
# best_score≈0.869 на шаге 5.23B). Его копии защищены chmod 444 (+ chattr +i на
# сервере) и проверяются по sha256 до и после чистки, чтобы удаление старых
# прогонов никогда не могло испортить эталон.
#
# Использование:
#   ./scripts/clean_runs.sh              # только показать, что будет удалено (dry-run)
#   DRY_RUN=0 ./scripts/clean_runs.sh    # реально удалить
set -euo pipefail
cd "$(dirname "$0")/.."

# Прогоны, которые остаются: актуальный (s2/s3), его источник и база для отката.
KEEP_RUNS=(ils_s2_fix_h ils_s2_fix_e ils_v7_from_v1 ils_v5_fresh)
# Защищённые веса (не удаляются никогда).
PROTECTED=(best/goal_best_07156.pt goal_best_07156.pt backups/best_s2_frozen/goal_best_07156.pt)
SHA_FILE=backups/best_s2_frozen/goal_best_07156.sha256
DRY_RUN="${DRY_RUN:-1}"

verify_weights() {
  local missing=0
  for f in "${PROTECTED[@]}"; do
    [[ -f "$f" ]] || { echo "ОШИБКА: нет защищённого файла $f" >&2; missing=1; }
  done
  [[ $missing -eq 0 ]] || return 1
  if [[ -f "$SHA_FILE" ]]; then
    ( cd "$(dirname "$SHA_FILE")" && sha256sum -c "$(basename "$SHA_FILE")" ) || return 1
  else
    echo "ПРЕДУПРЕЖДЕНИЕ: нет $SHA_FILE, сверка sha256 пропущена" >&2
  fi
}

keep() {
  local name=$1
  for k in "${KEEP_RUNS[@]}"; do [[ "$name" == "$k" ]] && return 0; done
  return 1
}

echo "== Проверка эталонных весов =="
verify_weights

echo
echo "== Прогоны к удалению (остаются: ${KEEP_RUNS[*]}) =="
total=0
for d in runs/*/; do
  [[ -d "$d" ]] || continue
  name=$(basename "$d")
  if keep "$name"; then
    echo "  keep    $name"
    continue
  fi
  sz=$(du -sh "$d" | cut -f1)
  total=$((total + $(du -sk "$d" | cut -f1)))
  echo "  delete  $name ($sz)"
  [[ "$DRY_RUN" == "0" ]] && rm -rf -- "$d"
done

echo
echo "== Старые архивы/копии кода в backups/ =="
for f in backups/*.tar.gz backups/pre_p1_* backups/old_stages; do
  [[ -e "$f" ]] || continue
  echo "  delete  $f"
  [[ "$DRY_RUN" == "0" ]] && rm -rf -- "$f"
done

echo
echo "== web.log =="
if [[ -f web.log ]]; then
  echo "  truncate web.log ($(du -h web.log | cut -f1))"
  if [[ "$DRY_RUN" == "0" ]]; then
    # web.log пишет веб-пульт, запущенный от root, поэтому обычный truncate может не сработать.
    if ! truncate -s 0 web.log 2>/dev/null; then
      echo "  ! нет прав на web.log (владелец root): sudo truncate -s 0 web.log" >&2
    fi
  fi
fi

echo
echo "== Повторная проверка эталонных весов =="
verify_weights

echo
if [[ "$DRY_RUN" == "0" ]]; then
  echo "Готово. Освобождено ~$((total / 1024)) MiB в runs/."
else
  echo "Dry-run: удалилось бы ~$((total / 1024)) MiB. Для удаления: DRY_RUN=0 $0"
fi
