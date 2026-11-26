"""Проверка совместимости среды для train: `python train_gpu.py [флаги]` == `python -m autopilot train [флаги]`."""
import sys
from autopilot.cli import main

if __name__ == "__main__":
    main(["train"] + sys.argv[1:])
