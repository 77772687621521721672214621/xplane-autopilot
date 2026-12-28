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
from .runways import (
    RunwayEnd,
    RunwayFrame,
    approach_end,
    find_runway,
    nearest_runway,
)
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
    #: Переход «прямо на точку»: точка входа в створ («Посадить») или точки маршрута.
    TRANSIT = "TRANSIT"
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
    #: Пороги ухода на второй круг + выдержка (debounce), чтобы одиночный тик или
    #: расхождение высоты apt.dat с мешем X-Plane не срывали нормальную посадку.
    go_around_loc_dot: float = 1.85
    go_around_gs_dot: float = 1.95
    go_around_bank_deg: float = 45.0
    go_around_hold_steps: int = 20      # 0.8 с устойчивого отклонения при 25 Гц
    #: Страховочный слой поверх обученной политики взлёта: обученная сеть стартовала
    #: всегда по оси (|hdg| <= 8°, боковое смещение < 0.3 м), а в живом симуляторе полоса,
    #: ветер и точка старта дают снос. Добавка ограничена `assist_max`, поэтому поведение
    #: политики она не подменяет, а только удерживает ось и крылья.
    takeoff_assist: bool = True
    assist_rud_gain: float = 1.2
    assist_ail_gain: float = 1.0
    assist_max: float = 0.35
    #: Удержание осевой ВПП на разбеге (`on_ground=True`): у `takeoff.pt` есть
    #: статический сдвиг РН (+0.60 вправо) из-за кинематической модели среды, что в
    #: X-Plane выворачивает переднюю стойку вправо. На земле руление ведётся
    #: ПД+И контуром по курсу оси и боковому смещению `e_pos`.
    takeoff_ground_rud_kp: float = 1.6
    takeoff_ground_rud_kd: float = 0.6
    takeoff_ground_rud_ki: float = 0.25
    takeoff_ground_lat_gain: float = 0.015
    takeoff_ground_lat_max_deg: float = 12.0
    takeoff_ground_rud_max: float = 0.45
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
    trim_roll_ki: float = 0.08
    trim_roll_max: float = 0.10
    trim_max: float = 0.12
    trim_dt: float = 0.04
    #: Зона интегрирования трима: ошибки больше зоны отрабатывает политика,
    #: иначе интеграл насыщается на переходных процессах (см. `bridge/trim.py`).
    trim_band_hdg_deg: float = 5.0
    trim_band_alt_m: float = 0.0
    trim_band_roll_deg: float = 10.0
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
    #: --- Пороги аварийного конверта (AGL, не MSL) ---
    #: Взлётная политика набирает 120 м AGL на IAS 29 м/с, а в маршруте стоял порог 30 м/с:
    #: живой тест 2026-12-25 — «near stall IAS 29.0 m/s» сразу после передачи, override снят
    #: на 120 м и самолёт остался без пилота. C172 в чистой конфигурации сваливается на
    #: ~24.7 м/с, поэтому 22 м/с — нижняя граница, а не 30.
    min_ias_cruise: float = 22.0
    #: Минимальная высота НАД ЗЕМЛЁЙ в маршруте/переходе (раньше было 50 м MSL — на
    #: аэродроме, стоящем на 220 м, это ничего не проверяло).
    min_agl_cruise: float = 30.0
    #: Пол высоты для задатчика: h_t >= (земля под самолётом + запас). Без него вторая
    #: попытка взлёта с `--rwy-elev 0` вела самолёт к 60 м MSL при полосе на 220 м.
    terrain_clearance_m: float = 60.0
    #: --- Заход «из любого места» (кнопка «Посадить») ---
    gate_dist_m: float = 5500.0          # точка входа в створ: столько метров до торца по оси
    gate_above_m: float = 20.0           # насколько выше профиля оси приходим в точку входа
    gate_capture_m: float = 600.0        # «пришли в точку» — в пределах стольких метров
    gate_extend_m: float = 3000.0        # «удлинить заход», если пришли слишком высоко
    #: --- Пробег (ROLLOUT): вместо ILS-сети — газ в idle, ось держим рулём ---
    rollout_rud_kp: float = 0.5
    rollout_rud_kd: float = 0.5
    rollout_rud_max: float = 0.30
    #: Тормозить колёсами (X-Plane, dataref `l/r_brake_add`), когда IAS ниже порога.
    rollout_brake_below_ms: float = 12.0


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


def safety_limits(phase: MissionPhase, on_ground: bool,
                  cfg: Optional["MissionConfig"] = None) -> Tuple[Optional[float], Optional[float]]:
    """Пороги аварийного конверта: (min_agl, min_ias). Высота — НАД ЗЕМЛЁЙ, не MSL.

    На земле проверки «малая высота» и «сваливание» неприменимы: IAS на стоянке ~0 и
    при ветре бывает отрицательным (в Балаnдино было -10.8 м/с), а высота равна высоте
    аэродрома. Раньше конверт срабатывал сразу после «Старта» на ВПП
    («near stall IAS -10.8 m/s») и выключал override до начала разбега.

    Раньше здесь были «min_h = 50 м MSL» и «min_ias = 30 м/с»:
      * MSL-высота ничего не значит на аэродроме, который сам стоит на 220 м;
      * порог 30 м/с срабатывал сразу после передачи от взлётной политики (она набирает
        120 м AGL на IAS 29 м/с): живой тест 2026-12-25 — взлёт отработал, а на 120 м
        «near stall IAS 29.0 m/s» снял override и самолёт остался без пилота.
    """
    c = cfg if cfg is not None else MissionConfig()
    if on_ground:
        return None, None
    if phase == MissionPhase.TAKEOFF:
        return None, 12.0
    if phase in (MissionPhase.ILS_APPROACH, MissionPhase.FLARE, MissionPhase.ROLLOUT, MissionPhase.LANDED):
        return -5.0, 30.0
    return float(c.min_agl_cruise), float(c.min_ias_cruise)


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
                                                      ki_roll=self.cfg.trim_roll_ki,
                                                      max_hdg=self.cfg.trim_max,
                                                      max_rud=self.cfg.trim_rud_max,
                                                      max_alt=self.cfg.trim_max,
                                                      max_roll=self.cfg.trim_roll_max,
                                                      dt=self.cfg.trim_dt,
                                                      band_hdg=math.radians(abs(self.cfg.trim_band_hdg_deg)),
                                                      band_alt=abs(self.cfg.trim_band_alt_m),
                                                      band_roll=math.radians(abs(self.cfg.trim_band_roll_deg))))
        self.phase = MissionPhase.CRUISE
        self.blend_left = 0
        self.prev_cmd = [0.0, 0.0, 0.0, 0.0]
        self.go_around_count = 0
        self._ga_bad_steps = 0
        self.last_go_around_reason: str = ""
        self._trim_phase: Optional[MissionPhase] = None
        self.ils_int = 0.0
        self._takeoff_rud_int = 0.0
        self._prev_n: Optional[float] = None
        self._prev_e: Optional[float] = None
        self._gtrack: Optional[float] = None
        #: Кэшируем коэффициент трима скорости один раз (вместо создания GoalEnvConfig на 25 Гц).
        self._spd_trim_kp: float = float(GoalEnvConfig().spd_trim_kp)
        # --- Операторский контур («Пилот» на пульте `autopilot infer`) ---
        #: Задатчики «Лететь»: высота MSL, скорость м/с, курс °магнитный.
        self.targets: Optional[Dict[str, float]] = None
        #: Очередь точек маршрута (n, e, h MSL, ias) — «прямо на точку» по очереди.
        self.route: List[Tuple[float, float, float, float]] = []
        #: Текущая цель перехода: точка входа в створ или точка маршрута.
        self._transit: Optional[Tuple[float, float, float, float]] = None
        #: Оператор нажал «Посадить»: после перехода идём по оси, ловим ILS и садимся.
        self.landing: bool = False
        #: После пролёта последней точки маршрута автоматически перейти к посадке.
        self.auto_land: bool = False
        self._extend_count: int = 0
        #: Последние фактически отработанные цели (для телеметрии и UI).
        self.last_targets: Dict[str, float] = {}

    # ------------------------------------------------------------------ пульт «Пилот»
    def set_runway(self, hdg_mag_deg: float, elev_m: float) -> None:
        """Полоса стала известна (справочник `apt.dat` или сам X-Plane): ось/порог для всех политик."""
        self.cfg.rwy_heading_deg = float(hdg_mag_deg)
        self.cfg.rwy_elev_m = float(elev_m)
        if self.takeoff is not None:
            self.takeoff.cfg.rwy_heading_deg = float(hdg_mag_deg)
            self.takeoff.cfg.rwy_elev_m = float(elev_m)
        self._reset_track()
        self.ils_int = 0.0
        self._takeoff_rud_int = 0.0
        if self.landing and self.phase == MissionPhase.TRANSIT:
            self._transit = self._gate_target()

    def go_around(self) -> None:
        """Ручная команда «Уход на второй круг»: набор по оси, затем возврат на точку входа."""
        self.landing = True
        self.route = []
        self.targets = None
        self._transit = None
        self._extend_count = 0
        self.go_around_count += 1
        self.phase = MissionPhase.GO_AROUND
        self.blend_left = self.cfg.blend_steps
        self.trim.reset()

    def hold_current(self, si: Dict[str, Any]) -> Dict[str, float]:
        """Зафиксировать текущие высоту, скорость и курс в режиме CRUISE."""
        hdg = (float(si["psi"]) / DEG) % 360.0
        alt = round(float(si["h"]), 1)
        ias = round(max(32.0, float(si["ias"])), 1)
        self.set_targets(alt, ias, round(hdg, 1), switch=True)
        return {"alt": alt, "ias": ias, "hdg": round(hdg, 1)}

    def arm_takeoff(self, keep_route: bool = False) -> None:
        """Кнопка «Взлёт»: снова разрешаем политике взлёта включиться на ВПП."""
        self.takeoff_engaged = False
        if not keep_route:
            self._transit = None
            self.route = []
            self.auto_land = False
        self.landing = False
        self._extend_count = 0
        if self.phase != MissionPhase.TAKEOFF:
            self.phase = MissionPhase.CRUISE
            self.blend_left = self.cfg.blend_steps

    def set_targets(self, alt_m: Optional[float], ias_ms: Optional[float],
                    hdg_deg: Optional[float], switch: bool = True) -> None:
        """Задатчики «Лететь» (высота MSL / скорость м/с / курс °магнитный).

        `switch=True` — нажали «Лететь» (фаза CRUISE, маршрут/заход сбрасываются);
        `switch=False` — просто обновляем числа на лету (подкрутили ALT в полёте).
        """
        t = dict(self.targets or {})
        if alt_m is not None:
            t["alt"] = float(alt_m)
        if ias_ms is not None:
            t["ias"] = float(ias_ms)
        if hdg_deg is not None:
            t["hdg"] = float(hdg_deg)
        self.targets = t or None
        if not switch or self.targets is None:
            return
        # На земле/разбеге не перебиваем фазу; в воздухе (даже из ILS/GO_AROUND) оператор может уйти в CRUISE.
        if self.phase in (MissionPhase.TAKEOFF, MissionPhase.ROLLOUT, MissionPhase.LANDED):
            return
        self.route = []
        self._transit = None
        self.landing = False
        self.auto_land = False
        self._extend_count = 0
        self.phase = MissionPhase.CRUISE
        self.blend_left = self.cfg.blend_steps

    def set_route(self, points: List[Tuple[float, float, float, float]], land_after: bool = False) -> None:
        """Маршрут по точкам (n, e, высота MSL, IAS): летим «прямо на точку» по очереди.

        Если `land_after=True`, после последней точки автоматически запускается заход и посадка.
        """
        self.route = [(float(p[0]), float(p[1]), float(p[2]), float(p[3])) for p in points]
        self.landing = False
        self.auto_land = bool(land_after)
        self._extend_count = 0
        if not self.route:
            return
        self._transit = self.route.pop(0)
        if self.phase not in (MissionPhase.TAKEOFF, MissionPhase.ROLLOUT, MissionPhase.LANDED):
            self.phase = MissionPhase.TRANSIT
            self.blend_left = self.cfg.blend_steps

    def update_transit_targets(self, alt_m: Optional[float], ias_ms: Optional[float]) -> None:
        """Обновляет крейсерскую высоту/скорость прямо во время полёта по маршруту (TRANSIT).

        Последнюю точку подхода перед GATE при включённой автопосадке не поднимает выше профиля,
        чтобы не сломать снижение к полосе.
        """
        if self.landing or self._transit is None:
            return
        n_t, e_t, h_t, v_t = self._transit
        is_last = len(self.route) == 0
        if not (is_last and self.auto_land):
            new_h = float(alt_m) if alt_m is not None else h_t
            new_v = float(ias_ms) if ias_ms is not None else v_t
            self._transit = (n_t, e_t, new_h, new_v)
        elif ias_ms is not None:
            self._transit = (n_t, e_t, h_t, float(ias_ms))
        if self.route:
            end = len(self.route) - 1 if self.auto_land else len(self.route)
            for idx in range(end):
                rn, re, rh, rv = self.route[idx]
                self.route[idx] = (
                    rn, re,
                    float(alt_m) if alt_m is not None else rh,
                    float(ias_ms) if ias_ms is not None else rv,
                )

    def request_landing(self) -> None:
        """Кнопка «Посадить»: переход на точку входа в створ -> ось/глиссада -> ILS -> посадка."""
        self.landing = True
        self.auto_land = False
        self.route = []
        self.targets = None
        self._extend_count = 0
        self._transit = self._gate_target()
        if self.phase not in (MissionPhase.TAKEOFF, MissionPhase.ILS_APPROACH, MissionPhase.FLARE,
                              MissionPhase.ROLLOUT, MissionPhase.LANDED):
            self.phase = MissionPhase.TRANSIT
            self.blend_left = self.cfg.blend_steps

    def _gate_target(self) -> Tuple[float, float, float, float]:
        """Точка входа в створ: `gate_dist_m` до торца по оси, чуть выше профиля оси."""
        c = self.cfg
        n_g = -abs(float(c.gate_dist_m))
        h_axis = c.rwy_elev_m + max(60.0, min(c.cruise_alt_m, (TDZ_N_M - n_g) * GS_TAN))
        return (n_g, 0.0, h_axis + float(c.gate_above_m), float(c.cruise_ias_ms))

    def _terrain_floor(self, si: Dict[str, Any], h_t: float) -> float:
        """Пол высоты: не ниже (земля под самолётом + запас). В X-Plane земля = h − y_agl,
        в симуляторе — высота ВПП. Без него попытка взлёта с `--rwy-elev 0` вела самолёт
        к 60 м MSL при полосе на 220 м, и он спокойно сел в поле."""
        agl = _agl(si, self.cfg.rwy_elev_m)
        floor = float(si["h"]) - agl + float(self.cfg.terrain_clearance_m)
        return max(float(h_t), floor)

    def _update_transit(self, n_pos: float, e_pos: float, h: float) -> None:
        """Пришли в точку перехода: следующая точка маршрута, точка входа или «на полку»."""
        c = self.cfg
        if self._transit is None:
            self.phase = MissionPhase.CRUISE
            return
        n_t, e_t, _h_t, _v_t = self._transit
        if math.hypot(n_t - n_pos, e_t - e_pos) > float(c.gate_capture_m):
            return
        if self.route:
            self._transit = self.route.pop(0)
            return
        if self.auto_land and not self.landing:
            # Маршрут завершён -> автоматически заходим на посадку через точку входа в створ.
            self.auto_land = False
            self.landing = True
            self.targets = None
            self._extend_count = 0
            self._transit = self._gate_target()
            self.phase = MissionPhase.TRANSIT
            self.blend_left = c.blend_steps
            return
        if self.landing:
            # Пришли к точке входа. Если самолёт сильно выше профиля оси — уходим дальше
            # по оси («на полку») и возвращаемся: иначе глиссаду срежем сверху.
            h_axis = c.rwy_elev_m + max(60.0, min(c.cruise_alt_m, (TDZ_N_M - n_pos) * GS_TAN))
            if h > h_axis + 120.0 and self._extend_count < 2:
                self._extend_count += 1
                n_far = n_t - abs(float(c.gate_extend_m))
                h_far = c.rwy_elev_m + max(60.0, min(c.cruise_alt_m, (TDZ_N_M - n_far) * GS_TAN))
                self._transit = (n_far, 0.0, h_far, float(c.cruise_ias_ms))
                return
            self._extend_count = 0
            self._transit = None
            self.phase = MissionPhase.CRUISE        # дальше — профиль оси и захват ILS
            return
        self._transit = None
        self.phase = MissionPhase.CRUISE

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
                self.phase = MissionPhase.TRANSIT if self._transit is not None else MissionPhase.CRUISE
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
            # Проверка критериев ухода на второй круг с выдержкой (debounce):
            # одиночный тик или небольшое отклонение на короткой прямой не срывают посадку.
            reasons: List[str] = []
            if agl < 90.0 and dist_thr < 1500.0:
                if abs(loc_dot) > float(c.go_around_loc_dot):
                    reasons.append(f"LOC={loc_dot:+.2f}")
                if self.phase == MissionPhase.ILS_APPROACH and abs(gs_dot) > float(c.go_around_gs_dot):
                    reasons.append(f"GS={gs_dot:+.2f}")
                if abs(phi / DEG) > float(c.go_around_bank_deg):
                    reasons.append(f"bank={phi / DEG:+.0f}°")
            if c.enable_go_around and reasons:
                self._ga_bad_steps += 1
            else:
                self._ga_bad_steps = 0
            if c.enable_go_around and self._ga_bad_steps >= max(1, int(c.go_around_hold_steps)):
                self.phase = MissionPhase.GO_AROUND
                self.go_around_count += 1
                self.last_go_around_reason = ", ".join(reasons)
                self._ga_bad_steps = 0
            elif agl <= 20.0:
                self.phase = MissionPhase.FLARE
            else:
                self.phase = MissionPhase.ILS_APPROACH
        elif self.phase == MissionPhase.GO_AROUND:
            if self.landing and agl >= c.go_around_alt_m - 25.0:
                # Уход на второй круг по кнопке «Посадить»: не зависаем в наборе по оси
                # (прежнее условие `dist_thr > 1500` после пролёта торца недостижимо —
                # dist_thr отрицателен), а заново идём на точку входа в створ.
                self._transit = self._gate_target()
                self.phase = MissionPhase.TRANSIT
            elif agl >= c.go_around_alt_m - 25.0 and dist_thr > 1500.0 and abs(loc_dot) < c.capture_loc_dot:
                self.phase = MissionPhase.ILS_APPROACH
        else:
            # Перехват лучей ILS: только если идём на посадку (или в автономной миссии без задатчиков/маршрута).
            allow_ils = (self.targets is None and not self.route and (self.landing or self._transit is None))
            if (allow_ils and -50.0 <= dist_thr <= c.capture_dist_m and abs(loc_dot) <= c.capture_loc_dot
                    and abs(e_pos) <= c.capture_lat_m and hdg_err_deg <= c.capture_hdg_deg):
                self.phase = MissionPhase.ILS_APPROACH
            elif self.phase == MissionPhase.TRANSIT:
                self._update_transit(n_pos, e_pos, h)
            elif self.landing and self.phase == MissionPhase.CRUISE and self.targets is None:
                # Промах: прошли торец, а ILS так и не захватили — снова на точку входа.
                if dist_thr < -200.0:
                    self._transit = self._gate_target()
                    self.phase = MissionPhase.TRANSIT

        if self.phase != prev and (
            (prev in (MissionPhase.CRUISE, MissionPhase.TRANSIT, MissionPhase.GO_AROUND)
             and self.phase == MissionPhase.ILS_APPROACH)
            or (prev in (MissionPhase.ILS_APPROACH, MissionPhase.FLARE) and self.phase == MissionPhase.GO_AROUND)
            or self.phase == MissionPhase.TRANSIT
        ):
            self.blend_left = c.blend_steps
        return self.phase

    @torch.inference_mode()
    def _goal_action(self, si: Dict[str, Any], h_t: float, v_t: float, psi_t: float) -> List[float]:
        if self.goal_policy is None:
            return list(self.prev_cmd)
        vals = torch.tensor(
            [si["h"], si["ias"], si["vz"], si["phi"], si["theta"], si["p"], si["q"], si["r"],
             si["beta"], si["psi"], h_t, v_t, psi_t, 1.0, 1.0, 1.0],
            dtype=torch.float32, device=self.dev,
        )
        obs = build_goal_observation(
            vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7],
            vals[8], vals[9], vals[10], vals[11], vals[12], vals[13], vals[14], vals[15],
            torch.tensor(si["ctrl"], dtype=torch.float32, device=self.dev),
        )
        act = self.goal_policy.get_deterministic_action(obs).cpu().tolist()
        # Та же резидуальная поправка по скорости, что среда применяет в `GoalEnv.step`:
        # политика обучена с ней, поэтому без неё в X-Plane она недожмёт газ.
        if self._spd_trim_kp:
            act[3] = max(-1.0, min(1.0, act[3] - self._spd_trim_kp * (float(si["ias"]) - float(v_t))))
        return act

    def _reset_track(self) -> None:
        self._prev_n = None
        self._prev_e = None
        self._gtrack = None

    def _update_track(self, n_pos: float, e_pos: float) -> None:
        """Оценка путевого угла по смещению в системе ВПП (общая для `_track_psi` и `_track_point_psi`)."""
        c = self.cfg
        dt = max(1e-3, float(c.trim_dt))
        if self._prev_n is None:
            self._prev_n, self._prev_e = n_pos, e_pos
            return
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

    def _track_point_psi(self, n_pos: float, e_pos: float, psi: float,
                         n_t: float, e_t: float) -> float:
        """Задатчик курса «прямо на точку» (n_t, e_t) с компенсацией сноса по путевому углу.

        Тот же закон, что `_track_psi`, но цель — произвольная точка (точка входа в створ
        или точка маршрута): курс = текущий курс + k*(требуемый путевой угол − фактический).
        """
        c = self.cfg
        first = self._prev_n is None
        self._update_track(n_pos, e_pos)
        g_des = math.atan2(e_t - e_pos, n_t - n_pos)
        if first or self._gtrack is None:
            return psi + g_des
        corr = ((g_des - self._gtrack + math.pi) % (2.0 * math.pi)) - math.pi
        lim = math.radians(abs(float(c.track_max_deg)))
        corr = max(-lim, min(lim, float(c.track_gain) * corr))
        return psi + corr

    def _track_psi(self, n_pos: float, e_pos: float, psi: float,
                   aim_m: Optional[float] = None, gain: Optional[float] = None) -> float:
        """Задатчик курса по путевому углу: наведение на точку оси + компенсация сноса.

        Координаты `n_pos`/`e_pos` — вдоль/поперёк оси ВПП, `psi` — магнитный курс.
        `aim_m`/`gain` — переопределение дальности точки прицеливания и усиления
        (в заходе ILS дальность большая, чтобы контур работал как оценка угла сноса).
        """
        c = self.cfg
        first = self._prev_n is None
        self._update_track(n_pos, e_pos)
        if first:
            return psi
        aim = float(c.track_aim_m if aim_m is None else aim_m)
        k = float(c.track_gain if gain is None else gain)
        g_des = math.atan2(-e_pos, max(200.0, aim))
        if self._gtrack is None:
            return psi + g_des
        corr = ((g_des - self._gtrack + math.pi) % (2.0 * math.pi)) - math.pi
        lim = math.radians(abs(float(c.track_max_deg)))
        corr = max(-lim, min(lim, k * corr))
        return psi + corr

    def _assist_takeoff(
        self,
        act: List[float],
        si: Dict[str, Any],
        e_pos: float = 0.0,
        on_ground: bool = False,
    ) -> List[float]:
        """Удержание осевой ВПП на разбеге и крыльев/курса на начальном наборе.

        На земле (`on_ground=True`) заменяет РН и элероны чистым ПД+И контуром по
        оси ВПП и боковому смещению `e_pos`, чтобы статический сдвиг сети (+0.60 РН)
        не выворачивал переднюю стойку вправо. В воздухе оставляет ограниченную
        доводку поверх политики в пределах `assist_max`.
        """
        c = self.cfg
        limit = abs(float(c.assist_max))
        rwy_rad = float(c.rwy_heading_deg) * DEG
        out = list(act)
        if on_ground:
            lat_lim = math.radians(abs(float(c.takeoff_ground_lat_max_deg)))
            lat_corr = max(-lat_lim, min(lat_lim, -float(c.takeoff_ground_lat_gain) * float(e_pos)))
            psi_des = rwy_rad + lat_corr
            hdg_err = ((psi_des - float(si["psi"]) + math.pi) % (2.0 * math.pi)) - math.pi
            rmax = abs(float(c.takeoff_ground_rud_max))
            if c.takeoff_ground_rud_ki > 0.0 and float(si.get("ias", 0.0)) > 2.0:
                cap = 0.5 * rmax / c.takeoff_ground_rud_ki
                self._takeoff_rud_int = max(-cap, min(cap, self._takeoff_rud_int + hdg_err * c.trim_dt))
            rud = (c.takeoff_ground_rud_kp * hdg_err
                   - c.takeoff_ground_rud_kd * float(si.get("r", 0.0))
                   + c.takeoff_ground_rud_ki * self._takeoff_rud_int)
            out[2] = max(-rmax, min(rmax, rud))
            out[1] = max(-limit, min(limit, -c.assist_ail_gain * float(si["phi"])))
            return out

        self._takeoff_rud_int = 0.0
        hdg_err = ((rwy_rad - float(si["psi"]) + math.pi) % (2.0 * math.pi)) - math.pi
        out[2] = max(-1.0, min(1.0, out[2] + max(-limit, min(limit, c.assist_rud_gain * hdg_err))))
        out[1] = max(-1.0, min(1.0, out[1] + max(-limit, min(limit, -c.assist_ail_gain * float(si["phi"])))))
        return out

    @torch.inference_mode()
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
            self._takeoff_rud_int = 0.0
            self._trim_phase = phase

        if phase == MissionPhase.TAKEOFF and self.takeoff is not None:
            raw_act = self.takeoff.action(si, si["ctrl"])
            if c.takeoff_assist:
                raw_act = self._assist_takeoff(raw_act, si, e_pos=e_pos, on_ground=on_ground)
        elif phase in (MissionPhase.CRUISE, MissionPhase.TRANSIT, MissionPhase.GO_AROUND):
            if phase == MissionPhase.GO_AROUND:
                h_t, v_t, psi_t = c.rwy_elev_m + c.go_around_alt_m, 50.0, rwy_rad
            elif phase == MissionPhase.TRANSIT and self._transit is not None:
                # Переход «прямо на точку»: точка входа в створ или точка маршрута.
                n_t, e_t, h_t, v_t = self._transit
                h_t = self._terrain_floor(si, h_t)
                psi_t = self._track_point_psi(n_pos, e_pos, float(si["psi"]), n_t, e_t)
            elif self.targets is not None:
                # «Лететь»: задатчики с пульта (высота MSL, скорость, курс °магнитный).
                # Курс не задан — держим тот, что был (после взлёта это ось ВПП).
                h_t = self._terrain_floor(si, float(self.targets.get("alt", si["h"])))
                v_t = float(self.targets.get("ias", c.cruise_ias_ms))
                psi_t = float(self.targets["hdg"]) * DEG if "hdg" in self.targets else float(si["psi"])
            else:
                psi_t = self._track_psi(n_pos, e_pos, float(si["psi"]))
                # Профиль высоты — по глиссаде (3°): к точке захвата ILS самолёт приходит
                # НА глиссаде. Прежний пол 150 м держал самолёт на 40-65 м выше глиссады
                # в ближней зоне (замер calm_far: h=150 при h_gs=85 на n=−1318) — ILS-сеть
                # с такой ошибкой не справлялась и миссия уходила на второй круг.
                h_t = self._terrain_floor(si, c.rwy_elev_m + max(60.0, min(c.cruise_alt_m, (TDZ_N_M - n_pos) * GS_TAN)))
                v_t = c.cruise_ias_ms
            self.last_targets = {"alt": round(float(h_t), 1), "ias": round(float(v_t), 1),
                                 "hdg": round((float(psi_t) / DEG) % 360.0, 1)}
            raw_act = self._goal_action(si, h_t, v_t, psi_t)
            hdg_err = ((psi_t - float(si["psi"]) + math.pi) % (2.0 * math.pi)) - math.pi
            if (c.track_rud_kp > 0.0 or c.track_rud_kd > 0.0) and phase in (MissionPhase.CRUISE, MissionPhase.TRANSIT):
                d_rud = c.track_rud_kp * hdg_err - c.track_rud_kd * float(si.get("r", 0.0))
                d_rud = max(-c.track_rud_max, min(c.track_rud_max, d_rud))
                raw_act[2] = max(-1.0, min(1.0, raw_act[2] + d_rud))
            if c.precision_trim:
                # Убираем постоянное смещение политики (курс, высота и статический крен от винта).
                raw_act = self.trim.apply(raw_act, hdg_err, h_t - float(si["h"]), phi=float(si["phi"]))
        elif phase in (MissionPhase.ROLLOUT, MissionPhase.LANDED) and on_ground:
            # Пробег: газ в idle, ось держим рулём, элероны в ноль. ILS-сеть обучена только
            # заходу/выравниванию: на земле она давала руль +0.59 и крутила самолёт по кругу
            # (живой тест 2026-12-25: разворот на 180° за 10 с и IAS 18 м/с на месте).
            hdg_err = ((rwy_rad - float(si["psi"]) + math.pi) % (2.0 * math.pi)) - math.pi
            d_rud = c.rollout_rud_kp * hdg_err - c.rollout_rud_kd * float(si.get("r", 0.0))
            d_rud = max(-c.rollout_rud_max, min(c.rollout_rud_max, d_rud))
            raw_act = [0.0, 0.0, d_rud, -1.0]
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


def _num(v: Any) -> Optional[float]:
    """Число из JSON пульта; None для пустых/нечисловых значений."""
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _read_control(path: str) -> Optional[Dict[str, Any]]:
    """Читает JSON пульта «Пилот»; None — если файла нет или он битый (миссию не роняем)."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _apply_action(pilot: MissionPilot, act: str, body: Dict[str, Any],
                  frame: Optional[RunwayFrame], si: Dict[str, Any]) -> None:
    """Одна команда пульта: «Взлёт» / «Лететь» / «Посадить» / «По точкам»."""
    alt, ias, hdg = _num(body.get("alt")), _num(body.get("ias")), _num(body.get("hdg"))
    if act == "takeoff":
        pilot.set_targets(alt, ias, None, switch=False)     # после отрыва курс — ось ВПП
        pilot.arm_takeoff()
    elif act == "fly":
        pilot.set_targets(alt, ias, hdg, switch=True)
    elif act == "land":
        pilot.request_landing()
    elif act == "route":
        points: List[Tuple[float, float, float, float]] = []
        for row in (body.get("route") or []):
            try:
                rlat, rlon = float(row[0]), float(row[1])
            except (TypeError, ValueError, IndexError):
                continue
            if frame is None:
                continue                                    # без системы ВПП маршрут не построить
            ralt = _num(row[2]) if len(row) > 2 else None
            rias = _num(row[3]) if len(row) > 3 else None
            rn, re = frame.to_local(rlat, rlon)
            points.append((rn, re, ralt if ralt is not None else float(si["h"]),
                           rias if rias is not None else pilot.cfg.cruise_ias_ms))
        if points:
            pilot.set_targets(alt, ias, hdg, switch=False)
            pilot.set_route(points)


def _apply_control(pilot: MissionPilot, ctrl: Dict[str, Any], seen_seq: Any,
                   frame: Optional[RunwayFrame], si: Dict[str, Any]) -> Any:
    """Применяет control-файл пульта: новую команду (`seq` изменился) и/или задатчики на лету."""
    seq = ctrl.get("seq")
    act = str(ctrl.get("action") or "").strip().lower()
    if seq != seen_seq:
        _apply_action(pilot, act, ctrl, frame, si)
        return seq
    if pilot.targets is not None and act == "fly":
        # Подкрутили ALT/IAS/HDG в полёте: числа обновляем, фазу не трогаем.
        pilot.set_targets(_num(ctrl.get("alt")), _num(ctrl.get("ias")), _num(ctrl.get("hdg")), switch=False)
    return seen_seq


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
    rwy_elev_m: Optional[float] = None,
    rwy_hdg_deg: Optional[float] = None,
    rwy_ref: Optional[str] = None,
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
    control_file: Optional[str] = None,
    action: Optional[str] = None,
    targets: Optional[Dict[str, float]] = None,
) -> None:
    """Подключает единого диспетчера миссии к X-Plane 11 по UDP (RREF/DREF или плагин XPlaneConnect).

    Полоса: `rwy_ref` (`USSS/26R`) -> справочник `apt.dat`; иначе по координатам самолёта
    (`apt.dat`: на земле — ближайший порог, в воздухе — конец с ближайшей точкой входа в
    створ); иначе — ручные `rwy_hdg_deg`/`rwy_elev_m`; иначе — из самого X-Plane (курс на
    земле и `h − y_agl` как высота ВПП). Ручной ввод курса/высоты больше не обязателен:
    в живом тесте 2026-12-25 `--rwy-elev 0` при полосе на 220 м увёл самолёт в поле.

    `control_file` — JSON пульта «Пилот» (`{"seq":N,"action":"takeoff|fly|land|route",
    "alt":..,"ias":..,"hdg":..,"route":[[lat,lon,alt,ias],...]}`), опрашивается на лету.
    """
    configure_fp32_eager()
    install_sigterm_handler()
    dev = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    goal_net = ActorCriticNet.from_checkpoint(goal_ckpt, dev)
    ils_net = ActorCriticNet.from_checkpoint(ils_ckpt, dev) if ils_ckpt else None
    takeoff_net = ActorCriticNet.from_checkpoint(takeoff_ckpt, dev) if takeoff_ckpt else None
    client, channel_kind = make_udp_client(host, port, local_port, transport, xpc_port)
    client.subscribe(hz)
    pilot = MissionPilot(goal_net, ils_net,
                         MissionConfig(rwy_heading_deg=float(rwy_hdg_deg or 0.0),
                                       rwy_elev_m=float(rwy_elev_m or 0.0)),
                         device=dev, takeoff_policy=takeoff_net)

    dt = 1.0 / max(1, hz)
    bridge_cfg = BridgeConfig(elev_scale=elev_scale, ail_scale=ail_scale, rud_scale=rud_scale,
                              smooth_tau=smooth_tau, smooth_rate=smooth_rate, safety=safety,
                              record=record)
    smoother = ControlSmoother(bridge_cfg, dt)
    if record:
        Path(record).parent.mkdir(parents=True, exist_ok=True)
    record_fp = open(record, "a", encoding="utf-8") if record else None
    channel = transport_label(channel_kind, host, port, local_port, xpc_port)
    print(f"[mission] X-Plane {channel} | shadow={shadow}", flush=True)
    if takeoff_net is not None:
        print("[mission] политика взлёта: включение на ВПП (|hdg-ось| <= 8 град, IAS <= 8 м/с), "
              "передача маршрутной политике на 120 м AGL", flush=True)
    # --- Полоса и её система координат (n — вдоль оси захода, e — вправо) ---
    state: Dict[str, Any] = {"runway": None, "frame": None, "resolved": False}
    if rwy_ref:
        found = find_runway(rwy_ref)
        if found is not None:
            state["runway"] = found
        else:
            print(f"[mission] полоса {rwy_ref!r} в apt.dat не найдена — определю по координатам", flush=True)

    def resolve_runway(si: Dict[str, Any], agl: float, on_ground: bool) -> None:
        """Один раз определяет полосу/ось/порог и сообщает их пилоту."""
        if state["resolved"]:
            return
        lat, lon = si.get("lat"), si.get("lon")
        decl_deg = float(si.get("decl", 0.0)) / DEG
        rwy: Optional[RunwayEnd] = state["runway"]
        src = f"apt.dat {rwy_ref}" if (rwy is not None and rwy_ref) else "apt.dat"
        if rwy is None and lat is not None and lon is not None:
            rwy = (nearest_runway(lat, lon, radius_km=8.0) if on_ground
                   else approach_end(lat, lon, gate_m=5500.0))
            src = "apt.dat: ближайший порог" if on_ground else "apt.dat: поиск полосы"
        if rwy is not None:
            hdg_mag = (rwy.hdg_true_deg + decl_deg) % 360.0
            if rwy_hdg_deg is not None:                       # ручное переопределение
                hdg_mag = float(rwy_hdg_deg)
                src += " + ручной курс"
            pilot.set_runway(hdg_mag, rwy.elev_m if rwy_elev_m is None else float(rwy_elev_m))
            state["runway"] = rwy
            state["frame"] = RunwayFrame.from_runway(rwy)
            state["resolved"] = True
            print(f"[mission] полоса {rwy.ref} ({rwy.airport}): ось {hdg_mag:.1f}° магн. "
                  f"(истинный {rwy.hdg_true_deg:.1f}° + склонение {decl_deg:+.1f}°), порог "
                  f"{rwy.lat:.5f},{rwy.lon:.5f}, высота {pilot.cfg.rwy_elev_m:.0f} м [{src}]", flush=True)
            return
        # Справочника нет: привязываемся к самому самолёту (курс и высота из X-Plane).
        hdg_mag = float(si["psi"]) / DEG if rwy_hdg_deg is None else float(rwy_hdg_deg)
        elev = (float(si["h"]) - agl) if rwy_elev_m is None else float(rwy_elev_m)
        pilot.set_runway(hdg_mag, elev)
        if lat is not None and lon is not None:
            state["frame"] = RunwayFrame.from_anchor(lat, lon, hdg_mag - decl_deg)
            src = "привязка к самолёту (lat/lon)"
        else:
            src = "привязка к самолёту (local_x/z)"
        state["resolved"] = True
        print(f"[mission] ось ВПП: курс {hdg_mag:.1f}° магн., высота порога {elev:.0f} м [{src}]", flush=True)

    if not shadow:
        client.set_override(True)
    step = 0
    t_start = time.time()
    last_warn = 0.0
    anchored = False
    seen_seq: Any = None
    start_action = str(action or "").strip().lower() or None
    start_targets = dict(targets or {})
    brake = 0.0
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
            agl = _agl(si, float(pilot.cfg.rwy_elev_m))
            # Порог 1.5 м: с `y_agl` X-Plane на земле показывает высоту ЦТ над полосой
            # (~1 м у C172), с MSL-оценкой это ~0..0.3 м. Оба варианта = «на земле».
            on_ground = agl <= 1.5
            resolve_runway(si, agl, on_ground)
            frame: Optional[RunwayFrame] = state["frame"]
            lat, lon = si.get("lat"), si.get("lon")
            if frame is not None and lat is not None and lon is not None:
                # Система ВПП из справочника apt.dat: координаты самолёта -> (n, e) в метрах.
                n_pos, e_pos = frame.to_local(lat, lon)
            else:
                # Запасной путь (нет apt.dat/координат): локальные координаты X-Plane от
                # точки привязки. Без привязки ось оказывалась в точке старта симулятора
                # (километры от аэродрома), и цель по курсу уводила самолёт в сторону.
                if not anchored:
                    rwy_n, rwy_e = n_world, e_world
                    anchored = True
                    print(f"[mission] точка привязки: N={rwy_n:.1f} E={rwy_e:.1f}", flush=True)
                dn, de = n_world - rwy_n, e_world - rwy_e
                rwy_rad = pilot.cfg.rwy_heading_deg * DEG
                n_pos = dn * math.cos(rwy_rad) + de * math.sin(rwy_rad)
                e_pos = -dn * math.sin(rwy_rad) + de * math.cos(rwy_rad)

            # --- Пульт «Пилот»: команды и задатчики из control-файла (5 Гц) ---
            if control_file and step % 5 == 0:
                ctrl = _read_control(control_file)
                if ctrl is not None:
                    seen_seq = _apply_control(pilot, ctrl, seen_seq, frame, si)
            elif start_action and step == 0:
                _apply_action(pilot, start_action, start_targets, frame, si)
                start_action = None

            # Пороги конверта считаем по AGL (земля под самолётом), а не по MSL.
            min_agl, min_ias = safety_limits(pilot.phase, on_ground, pilot.cfg)
            si_safety = dict(si)
            si_safety["h"] = agl
            reason = (check_safety_envelope(si_safety, min_h=min_agl, min_ias=min_ias)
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
                # Тормоза на пробеге: плавно (1.5/с) до 0.7, когда IAS уже мала.
                brake_t = (0.7 if (phase in (MissionPhase.ROLLOUT, MissionPhase.LANDED) and on_ground
                                   and float(si["ias"]) < float(pilot.cfg.rollout_brake_below_ms)) else 0.0)
                brake += max(-1.5 * dt, min(1.5 * dt, brake_t - brake))
                client.set_brakes(brake)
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
                client.set_brakes(0.0)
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
    ap.add_argument("--rwy-hdg", type=float, default=None,
                    help="Курс ВПП, ° магнитный (по умолчанию — из справочника apt.dat или из X-Plane)")
    ap.add_argument("--rwy-elev", type=float, default=None,
                    help="Высота ВПП, м MSL (по умолчанию — из apt.dat или h − y_agl в X-Plane)")
    ap.add_argument("--rwy", default=None, metavar="ICAO/НОМЕР",
                    help="Полоса для взлёта/посадки, напр. USSS/26R (по умолчанию — по координатам из apt.dat)")
    ap.add_argument("--control-file", default=None,
                    help="JSON пульта «Пилот»: action (takeoff|fly|land|route), alt, ias, hdg, route")
    ap.add_argument("--action", choices=("takeoff", "fly", "land"), default=None,
                    help="Стартовая команда без пульта: взлёт / полёт по задатчикам / посадка")
    ap.add_argument("--alt", type=float, default=None, help="Задатчик высоты, м MSL (для --action fly)")
    ap.add_argument("--ias", type=float, default=None, help="Задатчик скорости, м/с")
    ap.add_argument("--hdg-target", type=float, default=None, help="Задатчик курса, ° магнитный")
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
                           rwy_elev_m=args.rwy_elev, rwy_ref=args.rwy,
                           transport=args.transport, xpc_port=args.xpc_port,
                           elev_scale=args.elev_scale, ail_scale=args.ail_scale, rud_scale=args.rud_scale,
                           smooth_tau=args.smooth_tau, smooth_rate=args.smooth_rate,
                           safety=not args.no_safety, record=args.record,
                           control_file=args.control_file, action=args.action,
                           targets={"alt": args.alt, "ias": args.ias, "hdg": args.hdg_target})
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
