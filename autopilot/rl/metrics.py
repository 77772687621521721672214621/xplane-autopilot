"""
metrics.py
==========
Агрегация статистик PPO по всем мини-батчам (без зависимости от torch).

* `MetricAccumulator` считает взвешенное по числу сэмплов среднее по всем мини-батчам апдейта.
* `should_stop_kl` реализует раннюю остановку эпох по среднему KL эпохи (оценщик k3):
  проверка идёт целиком по эпохе, чтобы один шумный мини-батч не обрывал обучение.
  При `target_kl <= 0` проверка отключена.
"""

from __future__ import annotations

import math
from typing import Dict


class MetricAccumulator:
    def __init__(self) -> None:
        self.sums: Dict[str, object] = {}
        self.weight = 0.0
        self.count = 0

    def add(self, values: Dict[str, object], weight: float) -> None:
        for k, v in values.items():
            self.sums[k] = self.sums[k] + v * weight if k in self.sums else v * weight
        self.weight += weight
        self.count += 1

    def mean(self) -> Dict[str, float]:
        if self.weight <= 0:
            return {}
        return {k: float(v) / self.weight for k, v in self.sums.items()}


def should_stop_kl(epoch_mean_kl: float, target_kl: float) -> bool:
    if target_kl <= 0:
        return False
    return (not math.isfinite(epoch_mean_kl)) or epoch_mean_kl > target_kl
