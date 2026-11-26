#!/usr/bin/env bash
# Запуск консольного TUI-монитора из любой директории.
cd "$(dirname "$0")/.." || exit 1
if [ -d .venv ]; then source .venv/bin/activate; fi
exec python -m autopilot tui "$@"
