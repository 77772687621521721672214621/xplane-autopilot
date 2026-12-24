"""
mission.py
==========
Единый диспетчер миссии (Phase / Mission Manager): связывает маршрутную политику (`goal`, 24 признака)
и посадочную политику (`ils`, 28 признаков — или резервный PID-пилот при отсутствии ILS-чекпоинта),
включая плавное смешивание рулей, уход на второй круг (Go-Around) и фазу пробега по ВПП (Rollout).

Работает в двух режимах:
    1) Встроенный 6-DoF симулятор (`simulate_mission_trajectory`) для проверки и визуализации Replay в Web UI;
    2) Живой UDP-мост к X-Plane 11 (`run_xplane_mission`).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from ..check import configure_fp32_eager
from ..rl.benchmark import PIDILSPilot
from ..rl.policy import ActorCriticNet
from ..rl.takeoff_pilot import TakeoffPilot, TakeoffPilotConfig
from .trim import PrecisionTrim, PrecisionTrimConfig
from ..sim.dynamics import DEG, I_E, I_H, I_N, I_PHI, I_PSI, I_THETA, I_U
from ..sim.goal_env import GoalEnvConfig, build_goal_observation, wrap_pi
from ..sim.ils_env import (
    GS_FULL_SCALE_RAD,
    GS_TAN,
    ILS_OBS_DIM,
    ILSEnvConfig,
    ILSFlightEnv,
    LOC_ANT_N_M,
    LOC_FULL_SCALE_RAD,
    RWY_HALF_WIDTH_M,
    TDZ_N_M,
)
from .xplane import (
    XPC_PORT,
    BridgeConfig,
    ControlSmoother,
    check_safety_envelope,
    install_sigterm_handler,
    make_udp_client,
    no_telemetry_hint,
    throttle_action,
    transport_label,
    xplane_raw_to_si,
)


class MissionPhase(str, Enum):
    TAKEOFF = "TAKEOFF"
    CRUISE = "CRUISE"
    ILS_APPROACH = "ILS_APPROACH"
    FLARE = "FLARE"
    ROLLOUT = "ROLLOUT"
    GO_AROUND = "GO_AROUND"
    LANDED = "LANDED"


@dataclass
class MissionConfig:
    rwy_heading_deg: float = 0.0
    rwy_elev_m: float = 0.0
    capture_dist_m: float = 2600.0      # зона обучения ILS-политики (s1/s2: 1500..3400 м)
    capture_loc_dot: float = 0.8
    #: Передача ILS-политике только когда самолёт уже почти на оси: ILS-сеть обучена
    #: на |lat| <= 150-220 м (s2/s5) и на дальности 2200..4200 м (s2..s5), а с
    #: латералью 130-140 м на 4500 м она выходит из распределения и разбивается за 9 с
    #: (замер миссии: `simulate_mission_trajectory` 4800 м / lat 220). Маршрутная
    #: (goal) политика держит ось хуже: её остаточное смещение на 2600 м — 12..25 м
    #: (замер `sweep_track`: e на −2600 м = 23..25 м при ветре 0..5, разброс между
    #: ветрами ±1 м), поэтому ждём |e_pos| <= capture_lat_m = 30 м (это внутри s2).
    capture_lat_m: float = 30.0
    capture_hdg_deg: float = 15.0
    blend_steps: int = 20               # 0.8 с плавного кросс-блендинга при смене политики
    cruise_alt_m: float = 260.0
    cruise_ias_ms: float = 45.0
    approach_ias_ms: float = 42.0
    touchdown_ias_ms: float = 36.0
    go_around_alt_m: float = 280.0
    enable_go_around: bool = True
    #: Страховочный слой поверх обученной политики взлёта: обученная сеть стартовала
    #: всегда по оси (|hdg| <= 8°, боковое смещение < 0.3 м), а в живом симуляторе полоса,
    #: ветер и точка старта дают снос. Добавка ограничена `assist_max`, поэтому поведение
    #: политики она не подменяет, а только удерживает ось и крылья.
    takeoff_assist: bool = True
    assist_rud_gain: float = 1.2
    assist_ail_gain: float = 1.0
    assist_max: float = 0.35
    #: Интегральная доводка курса/высоты (см. `bridge/trim.py`): политика маршрута
    #: останавливается внутри допуска обучения (|ΔH| 6..10 м, |Δкурс| 2..4°), и на
    #: приборе это выглядит как «не доворачивает до заданного курса».
    precision_trim: bool = True
    #: В динамике (и в симе) курс меняется от РН/скольжения, а элерон только кренит,
    #: поэтому курс тримим РУЛЁМ (ниже), элеронный интеграл по умолчанию выключен:
    #: замер — с ним равновесная ошибка курса росла (−5.9° -> −6.8°), т.к. сеть на
    #: крен отвечает противоположным РН (phi −5° -> РН +0.07).
    trim_hdg_ki: float = 0.0
    #: Интеграл по РН — МЕДЛЕННЫЙ (ki 0.15): при ki 1.0 он в фазе П-доводки
    #: раскачивал рыскание (замер `dbg_trace`: r ±3°/с, период ~7 с, e 15..50 м).
    #: С ki 0.15 контур устойчив: phi_max 3°, e на −2600 м = 23..25 м при ветре 0..5.
    trim_rud_ki: float = 0.15
    trim_rud_max: float = 0.30
    trim_alt_ki: float = 0.0015
    trim_max: float = 0.12
    trim_dt: float = 0.04
    #: Зона интегрирования трима: ошибки больше зоны отрабатывает политика,
    #: иначе интеграл насыщается на переходных процессах (см. `bridge/trim.py`).
    trim_band_hdg_deg: float = 5.0
    trim_band_alt_m: float = 0.0
    #: Контур удержания оси (маршрут и заход ILS): наводимся на точку оси ВПП впереди
    #: и компенсируем снос по ИЗМЕРЕННОМУ путевому углу. Политика ветра не видит и
    #: летит с нулевым углом упреждения: замер `simulate_mission_trajectory` (4800 м,
    #: lat 220, ветер 5 м/с) — e=+56..+197 м на всей трассе, самолёт прошёл над ВПП
    #: на 150 м в фазе CRUISE; а в заходе ILS-сеть держит боковое смещение ~+20 м
    #: (её допуск обучения) и касается у кромки (e=+21.3 при кромке 22.5).
    #: Закон: ψ_cmd = ψ + k * wrap(γ_цели - γ_путевой), γ_цели = atan2(-e, track_aim_m).
    track_aim_m: float = 900.0        # дальность точки прицеливания по оси, м
    track_gain: float = 1.0           # доля ошибки путевого угла в задатчик курса
    track_tau_s: float = 0.8          # сглаживание оценки путевого угла, с
    track_max_deg: float = 25.0       # ограничение поправки курса, °
    #: П-доводка курса РУЛЁМ в маршруте: у сети отклик РН на ошибку курса слабый
    #: (0.029/град, замер: ошибка курса 3° -> РН +0.06) плюс смещение +0.14 РН на нуле.
    #: Без П-доводки контур по путевому углу раскачивался: замер `sweep_track` (штиль)
    #: e на −3000/−2600 м = +46.5/+21.8 м, захват ILS только на −895 м.
    #: РН в этом контуре — штатный канал курса (в динамике курсом управляет РН, а не крен).
    track_rud_kp: float = 0.6         # РН на рад ошибки курса
    #: Демпфер рыскания (Д-составляющая по `si["r"]`): в динамике psi_dot ≈ r, без
    #: демпфирования П-доводка раскачивала контур (замер: kp 1.2, штиль — e=+43 м на
    #: −2600 м, захвата нет; kp 0.6, ветер 5 м/с — то же). В X-Plane это штатный yaw damper.
    track_rud_kd: float = 2.0         # РН на рад/с рыскания
    track_rud_max: float = 0.40       # потолок П/Д-добавки к РН
    #: Упреждение сноса в ЗАХОДЕ ILS: медленный интеграл бокового смещения в задатчик
    #: курса ILS-сети (через `psi_ref`). Контур `_track_psi` в заходе не годится: сеть
    #: сама держит луч (loc_dot/e) и быстрый внешний контур по курсу с ней конфликтует —
    #: замер с `_track_psi` в заходе: e 14.9 -> 22.9 м и уход на второй круг (calm),
    #: e +26 м на выравнивании (ветер 3). С медленным интегралом: касание e +5.7 (штиль),
    #: +21.3 (ветер 3) — внутри кромки 22.5 м.
    #: Заход ILS: сеть ветра не видит, её равновесие по боковому смещению — e≈+6 м на
    #: каждый м/с сноса (замер `sweep_ils`: ветер 3 -> e=+32..+38 м, ветер 5 -> +45..+64 м
    #: при ki 0.0022). Смещение задатчика курса `psi_ref` на −k*e разворачивает сеть
    #: против сноса. Интеграл (ki) убирает остаток; П (kp) — быстрый отклик без
    #: накопления (у чистого интеграла был перелёт: ветер 0, ki 0.008 -> e=−18 м).
    #: Замер `sweep_ils` (заход с 2600 м, порывы 0.8 м/с), касание (|e|, vz, курс):
    #: kp 0.0/ki 0.008 — штиль e=−18..+8 (перелёт интеграла), ветер 5 e=+45..+64 (за кромкой);
    #: kp 0.40/ki 0.004 — штиль (−1.3, −2.15, 0.3°), ветер 3 (13.1, −2.09, 2.4°),
    #: ветер 5 (22.3, −2.02, 3.7°) — все три успешны.
    ils_xtrim_kp_deg: float = 0.40
    ils_xtrim_ki_deg: float = 0.004
    ils_xtrim_max_deg: float = 10.0
    #: Страховочная доводка выравнивания (аналог `takeoff_assist`): сеть касается с
    #: вертикальной скоростью -3.3 м/с при допуске -2.6 м/с (замер миссии 4800 м, штиль
    #: и ветер 3 м/с: vz=-3.30/-3.42 на h=1.6 м) и с ошибкой курса ~10° при допуске 12°.
    #: Добавки ограничены `flare_assist_max`/`flare_decrab_max` — это не подмена
    #: политики, а гашение «плюха» и выравнивание носа по оси (de-crab) рулём.
    flare_assist: bool = True
    flare_vz_target_ms: float = -0.7
    flare_vz_gain: float = 0.20
    flare_assist_max: float = 0.35
    flare_decrab_gain: float = 1.5
    flare_decrab_max: float = 0.45
    #: Выравнивание носа по оси (de-crab) начинается НИЗКО: в заходе с боковым ветром
    #: снос компенсируется углом упреждения, а снос носа на ось с 20 м даёт боковой
    #: дрейф со скоростью ветра (замер: ветер 5 м/с, касание e=+22.3 м при e=+8.6 на
    #: торце — +14 м за 10 с выравнивания). Рампа: с `from` (8 м) до `full` (3 м).
    flare_decrab_from_agl_m: float = 8.0
    flare_decrab_full_agl_m: float = 3.0


def compute_ils_geometry_scalar(n_pos: float, e_pos: float, h: float, rwy_elev: float = 0.0) -> Tuple[float, float, float, float, float]:
    """Возвращает (dist_thr, dist_tdz, h_gs, gs_err, loc_dot, gs_dot) в локальных координатах ВПП."""
    agl = h - rwy_elev
    dist_thr = -n_pos
    dist_tdz = TDZ_N_M - n_pos
    dist_loc = max(LOC_ANT_N_M - n_pos, 300.0)
    h_gs = rwy_elev + max(dist_tdz, 0.0) * GS_TAN
    gs_err = h - h_gs
    loc_dot = max(-2.0, min(2.0, math.atan2(e_pos, dist_loc) / LOC_FULL_SCALE_RAD))
    gs_dot = max(-2.0, min(2.0, math.atan2(gs_err, max(dist_tdz, 150.0)) / GS_FULL_SCALE_RAD))
    return dist_thr, h_gs, gs_err, loc_dot, gs_dot


def _agl(si: Dict[str, Any], rwy_elev_m: float) -> float:
    """Высота над землёй: из X-Plane (`y_agl`) если датчик есть, иначе MSL минус ВПП."""
    if "agl" in si:
        return float(si["agl"])
    return float(si["h"]) - float(rwy_elev_m)


def safety_limits(phase: MissionPhase, on_ground: bool
                  ) -> Tuple[Optional[float], Optional[float]]:
    """Пороги аварийного конверта (min_h, min_ias) для фазы.

    На земле проверки «малая высота» и «сваливание» неприменимы: IAS на стоянке ~0 и
    при ветре бывает отрицательным (в Балаnдино было -10.8 м/с), а высота равна высоте
    аэродрома. Раньше конверт срабатывал сразу после «Старта» на ВПП
    («near stall IAS -10.8 m/s») и выключал override до начала разбега.
    """
    if on_ground:
        return None, None
    if phase == MissionPhase.TAKEOFF:
        return None, 12.0
    if phase in (MissionPhase.ILS_APPROACH, MissionPhase.FLARE, MissionPhase.ROLLOUT, MissionPhase.LANDED):
        return -5.0, 30.0
    return 50.0, 30.0


def build_ils_obs_scalar(
    si: Dict[str, Any],
    n_pos: float,
    e_pos: float,
    rwy_hdg_rad: float,
    rwy_elev_m: float,
    v_approach: float,
    v_touchdown: float,
    on_ground: bool,
    dev: torch.device,
    psi_ref_rad: Optional[float] = None,
) -> torch.Tensor:
    """Собирает 28-мерный вектор наблюдения для ILS-политики из словаря СИ-телеметрии.

    `psi_ref_rad` — задатчик курса для признака `hdg_err` (по умолчанию ось ВПП).
    Через него миссия подаёт упреждение против сноса (`ils_int`), не меняя саму сеть:
    политика видит «курс не совпадает с задатчиком» и доворачивает.
    """
    agl = max(0.0, _agl(si, rwy_elev_m))
    dist_tdz = TDZ_N_M - n_pos
    _, _, gs_err, loc_dot, gs_dot = compute_ils_geometry_scalar(n_pos, e_pos, float(si["h"]), rwy_elev_m)
    psi_ref = rwy_hdg_rad if psi_ref_rad is None else float(psi_ref_rad)
    hdg_err = ((psi_ref - float(si["psi"]) + math.pi) % (2.0 * math.pi)) - math.pi
    in_flare = (not on_ground) and (agl <= 20.0)
    v_tgt = 0.0 if on_ground else (v_touchdown if in_flare else v_approach)
    ctrl = si["ctrl"]
    vec = [
        loc_dot,
        gs_dot,
        max(-2.0, min(2.0, e_pos / 200.0)),
        max(-2.0, min(2.0, gs_err / 50.0)),
        max(-0.5, min(3.0, dist_tdz / 2000.0)),
        max(0.0, min(3.0, agl / 200.0)),
        max(-3.0, min(3.0, (float(si["ias"]) - v_tgt) / 10.0)),
        max(-2.0, min(2.0, float(si["vz"]) / 10.0)),
        max(-math.pi, min(math.pi, float(si["phi"]))),
        max(-math.pi / 2, min(math.pi / 2, float(si["theta"]))),
        float(si["beta"]),
        max(-2.0, min(2.0, float(si["p"]))),
        max(-2.0, min(2.0, float(si["q"]))),
        max(-2.0, min(2.0, float(si["r"]))),
        math.sin(hdg_err),
        math.cos(hdg_err),
        hdg_err / math.pi,
        (float(si["ias"]) - 42.0) / 20.0,
        (v_tgt - 42.0) / 20.0,
        1.0 if in_flare else 0.0,
        1.0, 1.0, 1.0, 1.0,
        max(-1.0, min(1.0, float(ctrl[0]))),
        max(-1.0, min(1.0, float(ctrl[1]))),
        max(-1.0, min(1.0, float(ctrl[2]))),
        max(-1.0, min(1.0, float(ctrl[3]))),
    ]
    return torch.tensor(vec, dtype=torch.float32, device=dev)


class MissionPilot:
    """Конечный автомат диспетчера миссии: Route (Goal) -> ILS -> Flare -> Rollout -> Go-Around."""

    def __init__(
        self,
        goal_policy: Optional[ActorCriticNet],
        ils_policy: Optional[ActorCriticNet],
        cfg: Optional[MissionConfig] = None,
        device: Optional[torch.device] = None,
        takeoff_policy: Optional[ActorCriticNet] = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else MissionConfig()
        self.dev = device or torch.device("cpu")
        self.goal_policy = goal_policy
        self.ils_policy = ils_policy
        # Политика взлёта видит AGL и свой тангаж (см. `rl/takeoff_pilot.py`), поэтому
        # включается только стоя на ВПП и отдаёт управление по высоте/набору.
        self.takeoff = (TakeoffPilot(takeoff_policy,
                                     TakeoffPilotConfig(rwy_heading_deg=self.cfg.rwy_heading_deg,
                                                        rwy_elev_m=self.cfg.rwy_elev_m),
                                     device=self.dev)
                        if takeoff_policy is not None else None)
        self.takeoff_engaged = False
        self.trim = PrecisionTrim(PrecisionTrimConfig(ki_hdg=self.cfg.trim_hdg_ki,
                                                      ki_rud=self.cfg.trim_rud_ki,
                                                      ki_alt=self.cfg.trim_alt_ki,
                                                      max_hdg=self.cfg.trim_max,
                                                      max_rud=self.cfg.trim_rud_max,
                                                      max_alt=self.cfg.trim_max,
                                                      dt=self.cfg.trim_dt,
                                                      band_hdg=math.radians(abs(self.cfg.trim_band_hdg_deg)),
                                                      band_alt=abs(self.cfg.trim_band_alt_m)))
        self.phase = MissionPhase.CRUISE
        self.blend_left = 0
        self.prev_cmd = [0.0, 0.0, 0.0, 0.0]
        self.go_around_count = 0
        self._trim_phase: Optional[MissionPhase] = None
        self.ils_int = 0.0
        self._prev_n: Optional[float] = None
        self._prev_e: Optional[float] = None
        self._gtrack: Optional[float] = None

    def update_phase(self, n_pos: float, e_pos: float, h: float, psi: float, phi: float, ias: float,
                     on_ground: bool, vz: float = 0.0, agl: Optional[float] = None) -> MissionPhase:
        c = self.cfg
        agl = (h - c.rwy_elev_m) if agl is None else float(agl)
        # Взлёт отдельной фазой: пока она активна, критерии пробега/посадки не
        # применяются (на ВПП `on_ground` всегда True иначе сразу ушли бы в ROLLOUT).
        if self.takeoff is not None:
            si_min = {"h": h, "ias": ias, "vz": vz, "phi": phi, "psi": psi,
                      "theta": 0.0, "ctrl": [0.0, 0.0, 0.0, 0.0]}
            if self.phase == MissionPhase.TAKEOFF:
                if not self.takeoff.should_handoff(si_min, agl=agl):
                    return self.phase
                self.phase = MissionPhase.CRUISE
                self.blend_left = c.blend_steps
                self.trim.reset()
                return self.phase
            if (not self.takeoff_engaged and on_ground
                    and self.takeoff.ready_to_engage(si_min, agl=agl)):
                self.takeoff_engaged = True
                self.phase = MissionPhase.TAKEOFF
                self.blend_left = c.blend_steps
                return self.phase
        rwy_rad = c.rwy_heading_deg * DEG
        dist_thr, _, gs_err, loc_dot, gs_dot = compute_ils_geometry_scalar(n_pos, e_pos, h, c.rwy_elev_m)
        hdg_err_deg = abs((((rwy_rad - psi + math.pi) % (2.0 * math.pi)) - math.pi) / DEG)

        prev = self.phase
        if on_ground or (self.phase in (MissionPhase.ROLLOUT, MissionPhase.LANDED) and agl <= 1.0):
            self.phase = MissionPhase.LANDED if ias <= 5.0 else MissionPhase.ROLLOUT
        elif self.phase in (MissionPhase.ILS_APPROACH, MissionPhase.FLARE):
            # Проверка критериев ухода на второй круг при сильном отклонении в ближней зоне.
            # Отклонение по глиссаде проверяем только ДО выравнивания: у торца h_gs
            # падает к нулю, и нормальный «вывешенный» самолёт на 2-3 м выше глиссады
            # даёт |gs_dot| > 1.45 при полной шкале 0.7°, то есть уход на второй круг
            # прямо на выравнивании (замер: calm_far, GO_AROUND на n=+125, e=18.8 м).
            gs_dev = abs(gs_dot) > 1.45 and self.phase == MissionPhase.ILS_APPROACH
            if c.enable_go_around and agl < 90.0 and dist_thr < 1500.0 and (abs(loc_dot) > 1.45 or gs_dev or abs(phi / DEG) > 35.0):
                self.phase = MissionPhase.GO_AROUND
                self.go_around_count += 1
            elif agl <= 20.0:
                self.phase = MissionPhase.FLARE
            else:
                self.phase = MissionPhase.ILS_APPROACH
        elif self.phase == MissionPhase.GO_AROUND:
            if agl >= c.go_around_alt_m - 25.0 and dist_thr > 1500.0 and abs(loc_dot) < c.capture_loc_dot:
                self.phase = MissionPhase.ILS_APPROACH
        else:
            # Перехват лучей ILS из маршрутного полёта: только в зоне обучения ILS-политики
            if (-50.0 <= dist_thr <= c.capture_dist_m and abs(loc_dot) <= c.capture_loc_dot
                    and abs(e_pos) <= c.capture_lat_m and hdg_err_deg <= c.capture_hdg_deg):
                self.phase = MissionPhase.ILS_APPROACH

        if self.phase != prev and (
            (prev in (MissionPhase.CRUISE, MissionPhase.GO_AROUND) and self.phase == MissionPhase.ILS_APPROACH)
            or (prev in (MissionPhase.ILS_APPROACH, MissionPhase.FLARE) and self.phase == MissionPhase.GO_AROUND)
        ):
            self.blend_left = c.blend_steps
        return self.phase

    def _goal_action(self, si: Dict[str, Any], h_t: float, v_t: float, psi_t: float) -> List[float]:
        if self.goal_policy is None:
            return list(self.prev_cmd)
        obs = build_goal_observation(
            torch.tensor(si["h"], dtype=torch.float32, device=self.dev),
            torch.tensor(si["ias"], dtype=torch.float32, device=self.dev),
            torch.tensor(si["vz"], dtype=torch.float32, device=self.dev),
            torch.tensor(si["phi"], dtype=torch.float32, device=self.dev),
            torch.tensor(si["theta"], dtype=torch.float32, device=self.dev),
            torch.tensor(si["p"], dtype=torch.float32, device=self.dev),
            torch.tensor(si["q"], dtype=torch.float32, device=self.dev),
            torch.tensor(si["r"], dtype=torch.float32, device=self.dev),
            torch.tensor(si["beta"], dtype=torch.float32, device=self.dev),
            torch.tensor(si["psi"], dtype=torch.float32, device=self.dev),
            torch.tensor(h_t, dtype=torch.float32, device=self.dev),
            torch.tensor(v_t, dtype=torch.float32, device=self.dev),
            torch.tensor(psi_t, dtype=torch.float32, device=self.dev),
            torch.tensor(1.0, dtype=torch.float32, device=self.dev),
            torch.tensor(1.0, dtype=torch.float32, device=self.dev),
            torch.tensor(1.0, dtype=torch.float32, device=self.dev),
            torch.tensor(si["ctrl"], dtype=torch.float32, device=self.dev),
        )
        act = self.goal_policy.get_deterministic_action(obs).cpu().tolist()
        # Та же резидуальная поправка по скорости, что среда применяет в `GoalEnv.step`:
        # политика обучена с ней, поэтому без неё в X-Plane она недожмёт газ.
        kp = float(GoalEnvConfig().spd_trim_kp)
        if kp:
            act[3] = max(-1.0, min(1.0, act[3] - kp * (float(si["ias"]) - float(v_t))))
        return act

    def _reset_track(self) -> None:
        self._prev_n = None
        self._prev_e = None
        self._gtrack = None

    def _track_psi(self, n_pos: float, e_pos: float, psi: float,
                   aim_m: Optional[float] = None, gain: Optional[float] = None) -> float:
        """Задатчик курса по путевому углу: наведение на точку оси + компенсация сноса.

        Координаты `n_pos`/`e_pos` — вдоль/поперёк оси ВПП, `psi` — курс относительно
        оси (как их отдаёт `xplane_raw_to_si` после поворота на курс ВПП).
        `aim_m`/`gain` — переопределение дальности точки прицеливания и усиления
        (в заходе ILS дальность большая, чтобы контур работал как оценка угла сноса).
        """
        c = self.cfg
        dt = max(1e-3, float(c.trim_dt))
        if self._prev_n is None:
            self._prev_n, self._prev_e = n_pos, e_pos
            return psi
        dn = n_pos - self._prev_n
        de = e_pos - self._prev_e
        self._prev_n, self._prev_e = n_pos, e_pos
        if dn * dn + de * de > 1e-6:
            g_inst = math.atan2(de, dn)
            if self._gtrack is None:
                self._gtrack = g_inst
            else:
                a = min(1.0, dt / max(1e-3, float(c.track_tau_s)))
                d = ((g_inst - self._gtrack + math.pi) % (2.0 * math.pi)) - math.pi
                self._gtrack = ((self._gtrack + a * d + math.pi) % (2.0 * math.pi)) - math.pi
        aim = float(c.track_aim_m if aim_m is None else aim_m)
        k = float(c.track_gain if gain is None else gain)
        g_des = math.atan2(-e_pos, max(200.0, aim))
        if self._gtrack is None:
            return psi + g_des
        corr = ((g_des - self._gtrack + math.pi) % (2.0 * math.pi)) - math.pi
        lim = math.radians(abs(float(c.track_max_deg)))
        corr = max(-lim, min(lim, k * corr))
        return psi + corr

    def _assist_takeoff(self, act: List[float], si: Dict[str, Any]) -> List[float]:
        """Ограниченная PD-доводка поверх политики: удержание оси ВПП и крыльев.

        Не переучивает модель и не меняет её команду больше чем на `assist_max` —
        это «страховочный пилот», который гасит снос и раскачку на разбеге.
        """
        c = self.cfg
        limit = abs(float(c.assist_max))
        hdg_err = ((float(c.rwy_heading_deg) * DEG - float(si["psi"]) + math.pi)
                   % (2.0 * math.pi)) - math.pi
        out = list(act)
        out[2] = max(-1.0, min(1.0, out[2] + max(-limit, min(limit, c.assist_rud_gain * hdg_err))))
        out[1] = max(-1.0, min(1.0, out[1] + max(-limit, min(limit, -c.assist_ail_gain * float(si["phi"])))))
        return out

    def step_command(
        self,
        si: Dict[str, Any],
        n_pos: float,
        e_pos: float,
        on_ground: bool,
        fallback_pid_act: Optional[List[float]] = None,
    ) -> Tuple[List[float], MissionPhase]:
        c = self.cfg
        agl = _agl(si, c.rwy_elev_m)
        phase = self.update_phase(n_pos, e_pos, float(si["h"]), float(si["psi"]), float(si["phi"]),
                                  float(si["ias"]), on_ground, vz=float(si.get("vz", 0.0)), agl=agl)
        rwy_rad = c.rwy_heading_deg * DEG
        if phase != self._trim_phase:
            # Смена фазы — новый контур: триммеры и оценка путевого угла с нуля.
            self.trim.reset()
            self._reset_track()
            self._trim_phase = phase

        if phase == MissionPhase.TAKEOFF and self.takeoff is not None:
            raw_act = self.takeoff.action(si, si["ctrl"])
            if c.takeoff_assist:
                raw_act = self._assist_takeoff(raw_act, si)
        elif phase in (MissionPhase.CRUISE, MissionPhase.GO_AROUND):
            if phase == MissionPhase.GO_AROUND:
                h_t, v_t, psi_t = c.rwy_elev_m + c.go_around_alt_m, 50.0, rwy_rad
            else:
                psi_t = self._track_psi(n_pos, e_pos, float(si["psi"]))
                # Профиль высоты — по глиссаде (3°): к точке захвата ILS самолёт приходит
                # НА глиссаде. Прежний пол 150 м держал самолёт на 40-65 м выше глиссады
                # в ближней зоне (замер calm_far: h=150 при h_gs=85 на n=−1318) — ILS-сеть
                # с такой ошибкой не справлялась и миссия уходила на второй круг.
                h_t = c.rwy_elev_m + max(60.0, min(c.cruise_alt_m, (TDZ_N_M - n_pos) * GS_TAN))
                v_t = c.cruise_ias_ms
            raw_act = self._goal_action(si, h_t, v_t, psi_t)
            hdg_err = ((psi_t - float(si["psi"]) + math.pi) % (2.0 * math.pi)) - math.pi
            if (c.track_rud_kp > 0.0 or c.track_rud_kd > 0.0) and phase == MissionPhase.CRUISE:
                d_rud = c.track_rud_kp * hdg_err - c.track_rud_kd * float(si.get("r", 0.0))
                d_rud = max(-c.track_rud_max, min(c.track_rud_max, d_rud))
                raw_act[2] = max(-1.0, min(1.0, raw_act[2] + d_rud))
            if c.precision_trim:
                # Убираем постоянное смещение политики (|ΔH| 6..10 м, |Δкурс| 2..4°).
                raw_act = self.trim.apply(raw_act, hdg_err, h_t - float(si["h"]))
        elif self.ils_policy is not None:
            if phase == MissionPhase.ILS_APPROACH and not on_ground:
                bias = math.radians(abs(c.ils_xtrim_kp_deg)) * e_pos
                if c.ils_xtrim_ki_deg > 0.0:
                    ki = math.radians(abs(c.ils_xtrim_ki_deg))
                    lim = math.radians(abs(c.ils_xtrim_max_deg)) / ki
                    self.ils_int = max(-lim, min(lim, self.ils_int + e_pos * c.trim_dt))
                    bias += ki * self.ils_int
                lim = math.radians(abs(c.ils_xtrim_max_deg))
                psi_ref = rwy_rad - max(-lim, min(lim, bias))
            else:
                self.ils_int = 0.0
                psi_ref = rwy_rad
            obs = build_ils_obs_scalar(si, n_pos, e_pos, rwy_rad, c.rwy_elev_m, c.approach_ias_ms,
                                       c.touchdown_ias_ms, on_ground, self.dev, psi_ref_rad=psi_ref)
            raw_act = self.ils_policy.get_deterministic_action(obs).cpu().tolist()
            if c.precision_trim and phase == MissionPhase.ILS_APPROACH and not on_ground:
                # Доводка курса до задатчика (с упреждением сноса): сеть летит с
                # остаточной ошибкой курса 3.5°. На выравнивании элерон не трогаем —
                # интеграл там раскачивал крен (phi 21..23° на h=1.6 м), там работает
                # рулевая доводка `flare_decrab` ниже.
                hdg_err = ((psi_ref - float(si["psi"]) + math.pi) % (2.0 * math.pi)) - math.pi
                raw_act = self.trim.apply(raw_act, hdg_err, 0.0)
            if c.flare_assist and phase == MissionPhase.FLARE and not on_ground:
                vz = float(si.get("vz", 0.0))
                d_elev = max(-c.flare_assist_max, min(c.flare_assist_max,
                                                      c.flare_vz_gain * (c.flare_vz_target_ms - vz)))
                hdg_err = ((rwy_rad - float(si["psi"]) + math.pi) % (2.0 * math.pi)) - math.pi
                agl = float(si["h"]) - c.rwy_elev_m
                lo, hi = float(c.flare_decrab_full_agl_m), float(c.flare_decrab_from_agl_m)
                w = 1.0 if hi <= lo else max(0.0, min(1.0, (hi - agl) / (hi - lo)))
                d_rud = w * max(-c.flare_decrab_max, min(c.flare_decrab_max, c.flare_decrab_gain * hdg_err))
                raw_act = list(raw_act)
                raw_act[0] = max(-1.0, min(1.0, raw_act[0] + d_elev))
                raw_act[2] = max(-1.0, min(1.0, raw_act[2] + d_rud))
        elif fallback_pid_act is not None:
            raw_act = list(fallback_pid_act)
        else:
            raw_act = self._goal_action(si, c.rwy_elev_m + max(0.0, (TDZ_N_M - n_pos) * GS_TAN), c.approach_ias_ms, rwy_rad)

        if self.blend_left > 0:
            alpha = 1.0 - (self.blend_left - 1) / max(1, c.blend_steps)
            act = [(1.0 - alpha) * p + alpha * cur for p, cur in zip(self.prev_cmd, raw_act)]
            self.blend_left -= 1
        else:
            act = raw_act
        self.prev_cmd = list(act)
        return act, phase


@torch.no_grad()
def simulate_mission_trajectory(
    goal_ckpt: Optional[str] = None,
    ils_ckpt: Optional[str] = None,
    dist_m: float = 4800.0,
    lat_m: float = 220.0,
    hdg_deg: float = -25.0,
    crosswind_ms: float = 5.0,
    perturbed: bool = True,
    device: Optional[str] = None,
    seed: int = 1234,
) -> Dict[str, Any]:
    """Прогоняет 1 полный полёт миссии (Маршрут -> Захват ILS -> Глиссада -> Выравнивание -> Пробег) и возвращает JSON для Web Replay."""
    configure_fp32_eager()
    dev = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    goal_net = ActorCriticNet.from_checkpoint(goal_ckpt, dev) if goal_ckpt else None
    ils_net = ActorCriticNet.from_checkpoint(ils_ckpt, dev) if ils_ckpt else None

    # Лимит шагов считается ОТ ГЕОМЕТРИИ, а не берётся константой. Прежние 2000 шагов
    # (80 с при 25 Гц) меньше, чем нужно на саму глиссаду: от 4800 м при 3° до торца
    # ~4580 м по земле, это ~110 с на 42 м/с. Из-за этого mission гарантированно
    # заканчивалась в ILS_APPROACH/go_around без касания даже при идеальном пилоте.
    ils_dt = 0.04
    track_m = float(dist_m) + TDZ_N_M
    need_s = track_m / 38.0 + 45.0          # 38 м/с — нижняя граница скорости захода
    env = ILSFlightEnv(ILSEnvConfig(num_envs=1, device=str(dev),
                                    max_episode_steps=int(need_s / ils_dt) + 200,
                                    use_cuda_graph=False), seed=seed)
    pid_fallback = PIDILSPilot(1, dev, dt=env.dt)
    h_start = max(240.0, (dist_m + TDZ_N_M) * GS_TAN + 20.0)
    env.reset_ils_scenario(dist_m=dist_m, lat_m=lat_m, gs_off_m=20.0, hdg_deg=hdg_deg, ias_ms=46.0, flare=True, seed=seed)
    env.dyn.state[0, I_H] = h_start
    if perturbed:
        env.dyn.wind_mean[0, 1] = float(crosswind_ms)
        env.dyn.gust_sigma[0, :] = 0.8

    pilot = MissionPilot(goal_net, ils_net, MissionConfig(cruise_alt_m=h_start), device=dev)

    t_s, n_m, e_m, h_m, h_gs_m = [], [], [], [], []
    loc_dots, gs_dots, ias_ms, vz_ms, phi_deg, theta_deg = [], [], [], [], [], []
    hdg_err_deg: List[float] = []
    rwy_rad_sim = pilot.cfg.rwy_heading_deg * DEG
    elev, ail, rud, thr, phases = [], [], [], [], []

    terminated, truncated, success = False, False, False
    td_snapshot = (False, 0.0, 0.0, 0.0, 0.0)
    for step in range(env.cfg.max_episode_steps):
        tel = env.dyn.telemetry()
        s = env.dyn.state
        ctrl = env.dyn.current_action()[0].cpu().tolist()
        si = {
            "h": float(tel["h"][0]), "ias": float(tel["ias"][0]), "vz": float(tel["vz"][0]),
            "phi": float(tel["phi"][0]), "theta": float(tel["theta"][0]),
            "p": float(tel["p"][0]), "q": float(tel["q"][0]), "r": float(tel["r"][0]),
            "beta": float(tel["beta"][0]), "psi": float(tel["psi"][0]),
            "ctrl": [ctrl[0], ctrl[1], ctrl[2], 2.0 * ctrl[3] - 1.0],
        }
        np0, ep0 = float(s[0, I_N]), float(s[0, I_E])
        pid_act = pid_fallback.act(env)[0].cpu().tolist() if ils_net is None else None
        cmd, phase = pilot.step_command(si, np0, ep0, bool(env.on_ground[0]), fallback_pid_act=pid_act)

        _, h_gs0, _, loc0, gs0 = compute_ils_geometry_scalar(np0, ep0, si["h"])
        t_s.append(round(step * env.dt, 2))
        n_m.append(round(np0, 2))
        e_m.append(round(ep0, 2))
        h_m.append(round(si["h"], 2))
        h_gs_m.append(round(h_gs0, 2))
        loc_dots.append(round(loc0, 3))
        gs_dots.append(round(gs0, 3))
        ias_ms.append(round(si["ias"], 2))
        vz_ms.append(round(si["vz"], 2))
        phi_deg.append(round(si["phi"] / DEG, 2))
        theta_deg.append(round(si["theta"] / DEG, 2))
        hdg_err_deg.append(round((((rwy_rad_sim - si["psi"] + math.pi) % (2.0 * math.pi)) - math.pi) / DEG, 2))
        elev.append(round(cmd[0], 3))
        ail.append(round(cmd[1], 3))
        rud.append(round(cmd[2], 3))
        thr.append(round(0.5 * (cmd[3] + 1.0), 3))
        phases.append(phase.value)

        _, _, term, trunc, info = env.step(torch.tensor([cmd], dtype=torch.float32, device=dev))
        if bool(term[0]) or bool(trunc[0]):
            terminated = bool(term[0])
            truncated = bool(trunc[0])
            if info["episode_ids"].numel():
                success = bool(info["episode_success"][0].item() > 0.5)
                if "episode_td_recorded" in info and bool(info["episode_td_recorded"][0].item()):
                    td_snapshot = (True, float(info["episode_td_vz"][0]), float(info["episode_td_lat"][0]),
                                   float(info["episode_td_dist"][0]), float(info["episode_td_hdg_deg"][0]))
            break

    td_rec = bool(env.td_recorded[0].item()) or td_snapshot[0]
    if td_snapshot[0]:
        _, td_vz, td_lat, td_dist, td_hdg = td_snapshot
    else:
        td_vz, td_lat, td_dist, td_hdg = (float(env.td_vz[0]), float(env.td_lat[0]),
                                          float(env.td_dist_err[0]), float(env.td_hdg_deg[0]))
    return {
        "mode": "mission_ppo_ils" if (goal_net and ils_net) else ("mission_ppo_pid" if goal_net else "pid_ils"),
        "goal": {"dist_m": dist_m, "lat_m": lat_m, "hdg_deg": hdg_deg, "crosswind_ms": crosswind_ms, "perturbed": perturbed},
        "dt_s": round(env.dt, 4),
        "steps": len(t_s),
        "terminated": terminated,
        "truncated": truncated,
        "success": success,
        "go_arounds": pilot.go_around_count,
        "touchdown": {
            "recorded": td_rec,
            "vz_ms": round(td_vz, 2) if td_rec else None,
            "lat_err_m": round(td_lat, 2) if td_rec else None,
            "dist_err_m": round(td_dist, 1) if td_rec else None,
            "hdg_err_deg": round(td_hdg, 2) if td_rec else None,
        },
        "final_phase": phases[-1] if phases else "CRUISE",
        "final_ias_ms": ias_ms[-1] if ias_ms else 0.0,
        "final_lat_err_m": e_m[-1] if e_m else 0.0,
        "series": {
            "t_s": t_s, "n_m": n_m, "e_m": e_m, "h_m": h_m, "h_gs_m": h_gs_m,
            "loc_dot": loc_dots, "gs_dot": gs_dots,
            "ias_ms": ias_ms, "vz_ms": vz_ms, "phi_deg": phi_deg, "theta_deg": theta_deg,
            "hdg_err_deg": hdg_err_deg,
            "elev": elev, "ail": ail, "rud": rud, "thr": thr, "phase": phases,
        },
    }


def run_xplane_mission(
    goal_ckpt: str,
    ils_ckpt: Optional[str],
    takeoff_ckpt: Optional[str] = None,
    host: str = "127.0.0.1",
    port: int = 49000,
    local_port: int = 49005,
    hz: int = 25,
    shadow: bool = True,
    rwy_n: float = 0.0,
    rwy_e: float = 0.0,
    rwy_elev_m: float = 0.0,
    rwy_hdg_deg: float = 0.0,
    device: Optional[str] = None,
    max_steps: int = 0,
    transport: str = "auto",
    xpc_port: int = XPC_PORT,
    elev_scale: float = 1.00,
    ail_scale: float = 0.85,
    rud_scale: float = 0.65,
    smooth_tau: float = 0.10,
    smooth_rate: float = 3.0,
    safety: bool = True,
    record: Optional[str] = None,
) -> None:
    """Подключает единого диспетчера миссии к X-Plane 11 по UDP (RREF/DREF или плагин XPlaneConnect)."""
    configure_fp32_eager()
    install_sigterm_handler()
    dev = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    goal_net = ActorCriticNet.from_checkpoint(goal_ckpt, dev)
    ils_net = ActorCriticNet.from_checkpoint(ils_ckpt, dev) if ils_ckpt else None
    takeoff_net = ActorCriticNet.from_checkpoint(takeoff_ckpt, dev) if takeoff_ckpt else None
    client, channel_kind = make_udp_client(host, port, local_port, transport, xpc_port)
    client.subscribe(hz)
    pilot = MissionPilot(goal_net, ils_net, MissionConfig(rwy_heading_deg=rwy_hdg_deg, rwy_elev_m=rwy_elev_m),
                         device=dev, takeoff_policy=takeoff_net)

    dt = 1.0 / max(1, hz)
    rwy_rad = rwy_hdg_deg * DEG
    bridge_cfg = BridgeConfig(elev_scale=elev_scale, ail_scale=ail_scale, rud_scale=rud_scale,
                              smooth_tau=smooth_tau, smooth_rate=smooth_rate, safety=safety,
                              record=record)
    smoother = ControlSmoother(bridge_cfg, dt)
    if record:
        Path(record).parent.mkdir(parents=True, exist_ok=True)
    record_fp = open(record, "a", encoding="utf-8") if record else None
    channel = transport_label(channel_kind, host, port, local_port, xpc_port)
    print(f"[mission] X-Plane {channel} | shadow={shadow} | rwy=({rwy_n:.0f},{rwy_e:.0f}) hdg={rwy_hdg_deg:.0f}°", flush=True)
    if takeoff_net is not None:
        print("[mission] политика взлёта: включение на ВПП (|hdg-ось| <= 8 град, IAS <= 8 м/с), "
              "передача маршрутной политике на 120 м AGL", flush=True)
    if not shadow:
        client.set_override(True)
    step = 0
    t_start = time.time()
    last_warn = 0.0
    anchored = False
    try:
        while not max_steps or step < max_steps:
            t0 = time.time()
            raw = client.poll()
            if not client.ready():
                now = time.time()
                if now - t_start > 3.0 and now - last_warn > 30.0:
                    last_warn = now
                    print(no_telemetry_hint(channel_kind, xpc_port), flush=True)
                time.sleep(dt)
                continue
            si = xplane_raw_to_si(raw)
            if not smoother.initialized:
                smoother.reset(*si["ctrl"])
            # X-Plane OpenGL: local_x = East (+), local_z = South (+) => North = -local_z
            n_world = -float(raw.get("local_z", 0.0))
            e_world = float(raw.get("local_x", 0.0))
            if not anchored and rwy_n == 0.0 and rwy_e == 0.0:
                # Геометрия миссии считается от торца ВПП. Без привязки ось оказывалась
                # в точке старта симулятора (километры от аэродрома), и после передачи
                # управления цель по курсу уводила самолёт в сторону.
                rwy_n, rwy_e = n_world, e_world
                print(f"[mission] ось ВПП привязана к позиции: N={rwy_n:.1f} E={rwy_e:.1f}",
                      flush=True)
            anchored = True
            dn, de = n_world - rwy_n, e_world - rwy_e
            n_pos = dn * math.cos(rwy_rad) + de * math.sin(rwy_rad)
            e_pos = -dn * math.sin(rwy_rad) + de * math.cos(rwy_rad)
            agl = _agl(si, rwy_elev_m)
            # Порог 1.5 м: с `y_agl` X-Plane на земле показывает высоту ЦТ над полосой
            # (~1 м у C172), с MSL-оценкой это ~0..0.3 м. Оба варианта = «на земле».
            on_ground = agl <= 1.5

            min_h, min_ias = safety_limits(pilot.phase, on_ground)
            reason = (check_safety_envelope(si, min_h=min_h, min_ias=min_ias)
                      if safety else None)
            if reason and not shadow:
                print(f"[mission] АВАРИЙНЫЙ СБРОС override: {reason}", flush=True)
                client.set_override(False)
                break

            cmd, phase = pilot.step_command(si, n_pos, e_pos, on_ground)
            if shadow:
                sent = list(si["ctrl"])
            else:
                sent = list(smoother.update(cmd[0], cmd[1], cmd[2], cmd[3]))
                client.send_controls(sent[0], sent[1], sent[2],
                                     throttle_action(sent[3], bridge_cfg.throttle_idle, bridge_cfg.throttle_gamma))
            if record_fp is not None:
                record_fp.write(json.dumps({
                    "time": time.time(), "step": step, "transport": channel_kind,
                    "mode": "mission_shadow" if shadow else "mission_control",
                    "phase": phase.value, "sent": sent, "cmd": list(cmd),
                    # `act` — что реально ушло в сим (в shadow это ручка пилота):
                    # по этим парам (obs_*, act) работает `autopilot bc`.
                    "act": [round(float(x), 6) for x in sent],
                    "obs_takeoff": ([round(float(x), 6) for x in
                                     pilot.takeoff.observation(si, si["ctrl"]).detach().cpu().tolist()]
                                    if (pilot.takeoff is not None and phase == MissionPhase.TAKEOFF)
                                    else None),
                    "telemetry": si,
                }, default=float) + "\n")
                record_fp.flush()
            if step % max(1, hz) == 0:
                print(f"[mission:{phase.value}] agl={agl:5.1f}м N={n_pos:6.0f}м E={e_pos:+5.1f}м ias={si['ias']:4.1f}м/с", flush=True)
            step += 1
            slp = dt - (time.time() - t0)
            if slp > 0:
                time.sleep(slp)
    except KeyboardInterrupt:
        print("\n[mission] остановлено оператором.", flush=True)
    finally:
        if not shadow:
            try:
                client.set_override(False)
            except Exception:
                pass
        if record_fp is not None:
            record_fp.close()
        client.close()


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(prog="autopilot mission", description="Единый автопилот миссии (Маршрут Goal -> ILS -> Посадка и пробег).")
    ap.add_argument("--goal-checkpoint", default=None, help="Чекпоинт goal-политики (24 признака)")
    ap.add_argument("--ils-checkpoint", default=None, help="Чекпоинт ils-политики (28 признаков; если нет — резервный PID)")
    ap.add_argument("--takeoff-checkpoint", default=None,
                    help="Чекпоинт политики взлёта (24 признака); включает фазу TAKEOFF")
    ap.add_argument("--xplane", action="store_true", help="Подключиться к X-Plane 11 по UDP (иначе автономный прогон симулятора)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=49000)
    ap.add_argument("--local-port", type=int, default=49005)
    ap.add_argument("--transport", choices=("auto", "rref", "xpc"), default="auto",
                    help="канал связи: auto (RREF, затем плагин XPlaneConnect), rref, xpc (работает при --disable_networking)")
    ap.add_argument("--xpc-port", type=int, default=XPC_PORT,
                    help=f"UDP-порт плагина XPlaneConnect (по умолчанию {XPC_PORT})")
    ap.add_argument("--hz", type=int, default=25)
    ap.add_argument("--control", action="store_true", help="Активное управление X-Plane (иначе только --shadow)")
    ap.add_argument("--dist", type=float, default=4800.0)
    ap.add_argument("--lat", type=float, default=220.0)
    ap.add_argument("--hdg", type=float, default=-25.0)
    ap.add_argument("--rwy-hdg", type=float, default=0.0, help="Курс ВПП, ° (взлёт и ось ILS)")
    ap.add_argument("--rwy-elev", type=float, default=0.0, help="Высота ВПП, м MSL (AGL при взлёте)")
    ap.add_argument("--crosswind", type=float, default=5.0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--elev-scale", type=float, default=1.00)
    ap.add_argument("--ail-scale", type=float, default=0.85)
    ap.add_argument("--rud-scale", type=float, default=0.65)
    ap.add_argument("--smooth-tau", type=float, default=0.10)
    ap.add_argument("--smooth-rate", type=float, default=3.0)
    ap.add_argument("--no-safety", action="store_true", help="отключить аварийный сброс override")
    ap.add_argument("--record", default=None, help="JSONL с телеметрией/рулями для plot")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--json-out", default=None, help="Сохранить полную траекторию миссии в JSON-файл")
    args = ap.parse_args(argv)

    if args.xplane:
        if not args.goal_checkpoint:
            raise ValueError("--goal-checkpoint is required with --xplane")
        run_xplane_mission(args.goal_checkpoint, args.ils_checkpoint, host=args.host, port=args.port,
                           local_port=args.local_port, hz=args.hz, shadow=not args.control, device=args.device,
                           takeoff_ckpt=args.takeoff_checkpoint, rwy_hdg_deg=args.rwy_hdg,
                           rwy_elev_m=args.rwy_elev,
                           transport=args.transport, xpc_port=args.xpc_port,
                           elev_scale=args.elev_scale, ail_scale=args.ail_scale, rud_scale=args.rud_scale,
                           smooth_tau=args.smooth_tau, smooth_rate=args.smooth_rate,
                           safety=not args.no_safety, record=args.record)
        return

    res = simulate_mission_trajectory(
        goal_ckpt=args.goal_checkpoint, ils_ckpt=args.ils_checkpoint,
        dist_m=args.dist, lat_m=args.lat, hdg_deg=args.hdg, crosswind_ms=args.crosswind, device=args.device,
    )
    if args.json_out:
        from pathlib import Path
        Path(args.json_out).write_text(json.dumps(res, ensure_ascii=False, allow_nan=False))
    elif args.json:
        print(json.dumps(res, ensure_ascii=False, allow_nan=False))
    else:
        td = res["touchdown"]
        print(f"[mission:{res['mode']}] phase={res['final_phase']} success={res['success']} steps={res['steps']} "
              f"go_arounds={res['go_arounds']} td_vz={td['vz_ms']}м/с td_lat={td['lat_err_m']}м "
              f"td_dist={td['dist_err_m']}м final_ias={res['final_ias_ms']}м/с")
