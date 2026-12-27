"""
takeoff_pilot.py
================
Инференс политики взлёта: сборка её наблюдения из телеметрии и логика передачи
управления маршрутной политике.

`TakeoffFlightEnv` обучался на собственной кинематической модели, и его 24-мерное
наблюдение — то же `goal`-наблюдение, но с тремя отличиями (см.
`TakeoffFlightEnv._observation` / `_air_data`):

* высота — **AGL** относительно ВПП (в среде `alt` стартует с 0), цель `h_t = 300` м;
* в слоте тангажа лежит `theta = pitch + gamma`, где `gamma = atan2(vz, ias)`;
* угловые скорости `p = q = r = 0` и скольжение `beta = 0` — в среде они не моделируются.

Поэтому мост `build_goal_observation` (MSL-высота, живой тангаж, реальные p/q/r)
даёт политике взлёта смещённое наблюдение: ошибка по высоте съезжает на высоту
аэродрома, слот тангажа — на угол набора. Здесь собирается точное наблюдение и
автоматика включения/передачи (см. `TakeoffPilot`).

Пример (живой X-Plane):
    python -m autopilot mission --goal-checkpoint models/cruise.pt \\
        --ils-checkpoint models/landing.pt --takeoff-checkpoint models/takeoff.pt \\
        --rwy-hdg 90 --rwy-elev 12 --xplane --control
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import torch

from ..sim.dynamics import DEG
from ..sim.goal_env import GOAL_OBS_DIM, build_goal_observation
from .policy import ActorCriticNet

TAKEOFF_OBS_DIM: int = GOAL_OBS_DIM


@dataclass
class TakeoffPilotConfig:
    """Геометрия ВПП и критерии включения/передачи управления."""

    rwy_heading_deg: float = 0.0
    rwy_elev_m: float = 0.0
    climb_alt_m: float = 300.0          # = TakeoffEnvConfig.climb_alt_m (цель наблюдения)
    target_ias_ms: float = 42.0
    #: 2 м, а не 0.5: X-Plane `y_agl` на земле показывает высоту ЦТ над полосой
    #: (у C172 со стойками ~1.0-1.2 м), а с MSL-оценкой это ~0-0.3 м. Порог должен
    #: пропускать оба варианта, иначе политика взлёта не включится на ВПП.
    engage_max_agl_m: float = 2.0
    engage_max_ias_ms: float = 8.0
    engage_max_hdg_err_deg: float = 8.0
    handoff_agl_m: float = 120.0        # передача goal-политике: 120 м AGL
    handoff_min_vz_ms: float = 0.5
    handoff_max_roll_deg: float = 12.0


def _t(x: float, dev: torch.device) -> torch.Tensor:
    return torch.as_tensor(float(x), dtype=torch.float32, device=dev)


def build_takeoff_observation(si: Dict[str, Any], ctrl: Sequence[float],
                              cfg: TakeoffPilotConfig,
                              dev: Optional[torch.device] = None) -> torch.Tensor:
    """24-мерное наблюдение ровно как у `TakeoffFlightEnv` (AGL, theta=pitch+gamma, pqr=0)."""
    dev = dev or torch.device("cpu")
    ias = max(1.0, float(si["ias"]))
    # AGL из X-Plane (`y_agl`) точнее, чем MSL минус угаданная высота ВПП.
    agl = float(si["agl"]) if "agl" in si else (float(si["h"]) - float(cfg.rwy_elev_m))
    agl = max(0.0, agl)
    gamma = math.atan2(float(si["vz"]), ias)
    theta = max(-0.4, min(0.4, float(si["theta"]) + gamma))
    zero = 0.0
    return build_goal_observation(
        _t(agl, dev), _t(ias, dev), _t(si["vz"], dev), _t(si["phi"], dev), _t(theta, dev),
        _t(zero, dev), _t(zero, dev), _t(zero, dev), _t(zero, dev), _t(si["psi"], dev),
        _t(cfg.climb_alt_m, dev), _t(cfg.target_ias_ms, dev),
        _t(float(cfg.rwy_heading_deg) * DEG, dev),
        _t(1.0, dev), _t(1.0, dev), _t(1.0, dev),
        torch.as_tensor(list(ctrl)[:4], dtype=torch.float32, device=dev),
    )


class TakeoffPilot:
    """Политика взлёта + критерии включения на ВПП и передачи маршрутной политике."""

    def __init__(self, policy: ActorCriticNet, cfg: Optional[TakeoffPilotConfig] = None,
                 device: Optional[torch.device] = None) -> None:
        self.policy = policy
        self.cfg = cfg or TakeoffPilotConfig()
        self.dev = device or next(policy.parameters()).device

    def agl(self, si: Dict[str, Any], agl: Optional[float] = None) -> float:
        """Высота над ВПП: явное значение (AGL из X-Plane) или MSL минус высота ВПП."""
        if agl is not None:
            return float(agl)
        if "agl" in si:
            return float(si["agl"])
        return float(si["h"]) - float(self.cfg.rwy_elev_m)

    def hdg_err_deg(self, psi: float) -> float:
        err = (float(psi) - float(self.cfg.rwy_heading_deg) * DEG + math.pi) % (2.0 * math.pi) - math.pi
        return abs(err) / DEG

    def ready_to_engage(self, si: Dict[str, Any], agl: Optional[float] = None) -> bool:
        """Включаться только стоя на ВПП по оси: иначе первый же шаг уводит с полосы."""
        c = self.cfg
        return (self.agl(si, agl) <= c.engage_max_agl_m
                and float(si["ias"]) <= c.engage_max_ias_ms
                and self.hdg_err_deg(float(si["psi"])) <= c.engage_max_hdg_err_deg)

    def should_handoff(self, si: Dict[str, Any], agl: Optional[float] = None) -> bool:
        """Маршрутной политике отдаём набор без просадки и с крыльями ровно."""
        c = self.cfg
        return (self.agl(si, agl) >= c.handoff_agl_m
                and float(si["vz"]) >= c.handoff_min_vz_ms
                and abs(float(si["phi"])) <= c.handoff_max_roll_deg * DEG)

    def observation(self, si: Dict[str, Any], ctrl: Sequence[float]) -> torch.Tensor:
        return build_takeoff_observation(si, ctrl, self.cfg, self.dev)

    @torch.inference_mode()
    def action(self, si: Dict[str, Any], ctrl: Optional[Sequence[float]] = None) -> List[float]:
        """Детерминированное действие политики взлёта для текущей телеметрии."""
        ctrl = si["ctrl"] if ctrl is None else ctrl
        obs = self.observation(si, ctrl)
        return [float(x) for x in self.policy.get_deterministic_action(obs).detach().cpu().tolist()]
