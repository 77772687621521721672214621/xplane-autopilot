#!/usr/bin/env bash
# Диагностика Debian-сервера с Tesla P100 (sm_60) перед запуском обучения.
# Проверяет драйвер (нужен <= 580, желательно 560..580), persistenced, Python (3.11-3.13), torch и Ollama.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== 1. Система и Python ==="
if [[ -f /etc/debian_version ]]; then
  echo "Debian: $(cat /etc/debian_version)"
fi
PY_BIN="python3"
if [[ -x .venv/bin/python ]]; then
  PY_BIN=".venv/bin/python"
  echo "Найден venv: $PY_BIN"
fi
PY_VER="$("$PY_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")')"
PY_MINOR="$("$PY_BIN" -c 'import sys; print(sys.version_info.minor)')"
echo "Python: $PY_VER"
if [[ "$PY_MINOR" -ge 14 ]]; then
  echo "WARNING: для torch==2.14.1+cu126 (последний с sm_60) нужен Python 3.11-3.13."
fi

echo "=== 2. Драйвер NVIDIA и Tesla P100 ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,driver_version,memory.total,persistence_mode --format=csv,noheader || true
  DRV="$("nvidia-smi" --query-gpu=driver_version --format=csv,noheader | head -n1 | cut -d. -f1 || echo 0)"
  if [[ "$DRV" -ge 590 ]]; then
    echo "ERROR: ветка драйвера $DRV выбросила Pascal (sm_60)! Нужна ветка 560..580."
  elif [[ "$DRV" -gt 0 && "$DRV" -lt 550 ]]; then
    echo "WARNING: драйвер $DRV староват для cu126 и Ollama на Pascal; на Debian 12 лучше поставить 560..580 из backports/CUDA repo."
  fi
  PMODE="$("nvidia-smi" --query-gpu=persistence_mode --format=csv,noheader | head -n1 || echo Disabled)"
  if [[ "$PMODE" != "Enabled" ]]; then
    echo "TIP: включи persistence mode (sudo apt install nvidia-persistenced && sudo systemctl enable --now nvidia-persistenced)."
  fi
else
  echo "ERROR: nvidia-smi не найден. На Debian без монитора ставь:"
  echo "  sudo apt install --no-install-recommends nvidia-driver firmware-misc-nonfree nvidia-kernel-dkms nvidia-persistenced"
fi

echo "=== 3. PyTorch / CUDA ==="
if "$PY_BIN" -c "import torch" >/dev/null 2>&1; then
  "$PY_BIN" -m autopilot check || true
else
  echo "PyTorch не установлен. На P100 ставь:"
  echo "  pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126"
fi

echo "=== 4. Ollama ==="
if command -v ollama >/dev/null 2>&1; then
  ollama ps 2>/dev/null || echo "ollama ps недоступен (возможно ollama serve ещё не запущен)"
  echo "TIP: на P100 12GB запускай с OLLAMA_CONTEXT_LENGTH=4096, чтобы Qwen не забрал всю VRAM."
else
  echo "ollama не установлена (нужна только для вкладки Qwen-супервайзера)."
fi
