#!/usr/bin/env bash
# Установка окружения под Tesla P100 (Pascal, sm_60).
# PyTorch ставим отдельно в pinned-версии 2.14.1 (последняя с готовыми Pascal-сборками под CUDA 12.6).
set -euo pipefail
cd "$(dirname "$0")/.."

FORCE=0; [ "${1:-}" = "--force" ] && FORCE=1
TORCH_VERSION="${TORCH_VERSION:-2.14.1}"
INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"

echo "python: $(python3 --version)"
if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi -L || echo "WARNING: nvidia-smi failed (driver problem?)"
else echo "WARNING: nvidia-smi not found - is the NVIDIA driver installed on this machine?"; fi

[ -d .venv ] || python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip

if python -c "import torch" 2>/dev/null; then
  echo "torch already installed: $(python -c 'import torch; print(torch.__version__)')"
  if [ "$FORCE" -ne 1 ]; then
    echo "Leaving it untouched (use --force to reinstall).  Checking it instead:"
  else
    echo "--force given: reinstalling torch==$TORCH_VERSION"
    pip install --force-reinstall "torch==$TORCH_VERSION" --index-url "$INDEX"
  fi
else
  echo "Checking that torch==$TORCH_VERSION is installable for THIS Python from $INDEX ..."
  if ! pip install --dry-run "torch==$TORCH_VERSION" --index-url "$INDEX" >/dev/null; then
    echo "ERROR: pip cannot resolve torch==$TORCH_VERSION from $INDEX for $(python --version)."
    echo "       Use a Python version that has a wheel (see https://download.pytorch.org/whl/cu126/torch/),"
    echo "       or check the PyTorch release notice about Pascal support."
    exit 1
  fi
  pip install "torch==$TORCH_VERSION" --index-url "$INDEX"
fi

pip install -r requirements.txt
echo "---- compatibility check ----"
python -m autopilot check
