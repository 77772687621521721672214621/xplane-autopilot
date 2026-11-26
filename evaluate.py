"""Проверка совместимости для eval: `python evaluate.py [флаги]` == `python -m autopilot eval [флаги]`."""
import sys
from autopilot.cli import main

if __name__ == "__main__":
    main(["eval"] + sys.argv[1:])
