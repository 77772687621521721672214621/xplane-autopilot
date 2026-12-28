"""
cli.py
======
Единая точка входа:   python -m autopilot <команда> [опции]

  tui     консольный интерфейс (по умолчанию)
  infer   веб-кокпит и роутер инференса для X-Plane 11 (http://127.0.0.1:1489)
  web     локальный веб-пульт управления обучением (http://127.0.0.1:8080)
  fly     быстрый полёт goal-политики во встроенном симуляторе по задатчикам
  train   обучение PPO без UI (все флаги: python -m autopilot train -h)
  bc      BC-тюнинг политики по JSONL-логу из X-Plane (--data/--checkpoint)
  compare сравнение двух чекпоинтов на одинаковых Sim-to-Real сценариях
  plot    PNG-графики обучения (metrics.jsonl) или полёта (bridge/infer/eval)
  eval    оценка чекпоинта на наборе целевых сценариев
  mission единый диспетчер миссии (Goal -> ILS -> Rollout, симулятор и X-Plane 11)
  bench   стресс-бенчмарк посадки: PPO против классического PID-регулятора
  bridge  UDP-мост к X-Plane 11 (RREF или плагин XPlaneConnect; по умолчанию только чтение --shadow)
  check   проверка PyTorch / CUDA / Tesla P100 перед обучением
  test    прогон всех модульных тестов
  sim     быстрый дымовой тест физики и среды
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List, Optional

USAGE = __doc__


def main(argv: Optional[List[str]] = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv and not argv[0].startswith("-") else "tui"
    rest = argv[1:] if argv and not argv[0].startswith("-") else argv

    # Для 25 Гц инференса на CPU: задаём лимит потоков OpenMP/OpenBLAS ДО `import torch`,
    # иначе libgomp/OpenBLAS поднимают 12 потоков в активном spin-wait (~800% CPU).
    if cmd in ("infer", "bridge", "mission", "fly"):
        for var, val in (
            ("OMP_NUM_THREADS", "1"),
            ("OPENBLAS_NUM_THREADS", "1"),
            ("MKL_NUM_THREADS", "1"),
            ("NUMEXPR_NUM_THREADS", "1"),
            ("OMP_WAIT_POLICY", "PASSIVE"),
            ("GOMP_SPINCOUNT", "0"),
        ):
            os.environ.setdefault(var, val)

    if cmd in ("-h", "--help", "help") or (argv and argv[0] in ("-h", "--help")):
        print(USAGE)
        return
    if cmd == "tui":
        from .ui.tui import main as tui_main
        tui_main(rest)
    elif cmd == "web":
        from .ui.web import main as web_main
        web_main(rest)
    elif cmd == "infer":
        from .ui.infer import main as infer_main
        infer_main(rest)
    elif cmd == "fly":
        from .rl.fly import main as fly_main
        fly_main(rest)
    elif cmd == "train":
        from .rl.config import build_parser, explicit_params
        args = build_parser().parse_args(rest)
        # Явно переданные флаги важнее значений из чекпоинта при --resume
        args.explicit_params = explicit_params(rest)
        from .core import run_training
        run_training(args)
    elif cmd == "bc":
        from .rl.bc import main as bc_main
        bc_main(rest)
    elif cmd == "compare":
        from .rl.compare import main as compare_main
        compare_main(rest)
    elif cmd == "plot":
        from .rl.plot import main as plot_main
        plot_main(rest)
    elif cmd == "eval":
        from .rl.evaluate import main as eval_main
        eval_main(rest)
    elif cmd == "mission":
        from .bridge.mission import main as mission_main
        mission_main(rest)
    elif cmd in ("bench", "benchmark"):
        from .rl.benchmark import main as bench_main
        bench_main(rest)
    elif cmd == "bridge":
        from .bridge.xplane import main as bridge_main
        bridge_main(rest)
    elif cmd == "check":
        from .check import run_checks
        sys.exit(run_checks())
    elif cmd == "test":
        import unittest
        root = Path(__file__).resolve().parents[1]
        suite = unittest.defaultTestLoader.discover(str(root / "tests"), top_level_dir=str(root))
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        sys.exit(0 if result.wasSuccessful() else 1)
    elif cmd == "sim":
        import runpy
        runpy.run_module("autopilot.sim.flight_env", run_name="__main__")
    else:
        print(f"unknown command: {cmd}\n{USAGE}")
        sys.exit(2)
