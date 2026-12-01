"""
state.py
========
Структура состояния обучения и проверка совместимости чекпоинтов (без зависимости от torch).

В каждом полном чекпоинте (checkpoints/*.pt) хранятся:
    ckpt_version, obs_dim, obs_spec_version, action_dist, policy_config,
    model, optimizer, train_state, rng (CPU/CUDA/среды) и аргументы запуска args.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List

CKPT_VERSION = 2
ACTION_DIST = "tanh_gaussian"


class CheckpointError(RuntimeError):
    """Чекпоинт несовместим с текущей версией архитектуры или наблюдений."""


@dataclass
class TrainState:
    global_step: int = 0
    update: int = 0
    stage: int = 1
    stage_start_step: int = 0
    best_score: float = -1.0
    reward_rms: List[float] = field(default_factory=lambda: [0.0, 1.0, 1e-4])    # среднее, дисперсия, счётчик
    live_params: Dict[str, Any] = field(default_factory=dict)
    reward_weights: Dict[str, float] = field(default_factory=dict)
    last_agent_change_update: Dict[str, int] = field(default_factory=dict)
    # Версия функции награды (goal_env.REWARD_VERSION). Если она отличается от текущей,
    # веса награды из чекпоинта не восстанавливаются: они относятся к другой шкале.
    reward_version: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TrainState":
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**known)


def check_meta(ck: Dict[str, Any], obs_dim: int, obs_spec_version: int) -> None:
    """Выбрасывает CheckpointError, если чекпоинт нельзя безопасно загрузить в текущую модель."""
    ver = ck.get("ckpt_version")
    if ver != CKPT_VERSION:
        raise CheckpointError(
            f"checkpoint format version {ver!r} (this code needs {CKPT_VERSION}): it was written by an older / newer "
            "release (e.g. before the tanh-squashed policy and the 24-value observation). Start a new run.")
    if ck.get("obs_dim") != obs_dim or ck.get("obs_spec_version") != obs_spec_version:
        raise CheckpointError(
            f"observation mismatch: checkpoint obs_dim={ck.get('obs_dim')} spec={ck.get('obs_spec_version')}, "
            f"environment obs_dim={obs_dim} spec={obs_spec_version}")
    if ck.get("action_dist") != ACTION_DIST:
        raise CheckpointError(f"action distribution {ck.get('action_dist')!r} != {ACTION_DIST!r}")
