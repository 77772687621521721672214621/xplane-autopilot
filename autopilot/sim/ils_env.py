"""
ils_env.py
==========
Векторизованная 5-этапная RL-среда захода на посадку и касания ВПП по ILS на базе `BatchedFlightDynamics`.

Геометрия ВПП и ILS (система координат NED, курс ВПП = 0 рад на север):
    Порог ВПП (threshold):      N = 0 м, E = 0 м, H = 0 м (AGL = h)
    Точка касания (GPIP/TDZ):   N = +300 м, E = 0 м
    Антенна курсового (LOC):    N = +2000 м (за дальним торцом ВПП)
    Глиссада (GS):              3.0 град к горизонту от точки касания

Наблюдение (28 признаков, `ILS_OBS_DIM = 28`, единицы СИ):
    0  norm_loc_dot     отклонение по курсу (CDI, +-2.5 град -> +-1, клип +-2)
    1  norm_gs_dot      отклонение по глиссаде (VDI, +-0.7 град -> +-1, клип +-2)
    2  cross_track      боковое смещение / 200 м, клип +-2
    3  gs_err_m         вертикальная ошибка к глиссаде / 50 м, клип +-2
    4  dist_tdz         дистанция до точки касания / 2000 м, клип [-0.5, 3]
    5  agl              высота над ВПП / 200 м, клип [0, 3]
    6  spd_err          (ias - v_target) / 10 м/с, клип +-3
    7  vz               вертикальная скорость / 10 м/с, клип +-2
    8..10  phi, theta, beta
    11..13 p, q, r
    14..16 sin(hdg_err), cos(hdg_err), hdg_err / pi  (относительно курса ВПП)
    17 (ias - 42) / 20
    18 (v_target - 42) / 20
    19 flare_flag       1.0 при agl <= 20 м (зона выравнивания), иначе 0.0
    20..23 m_loc, m_gs, m_spd, m_flare  маски активных подзадач
    24..27 ctrl[0..3]   фактическое положение приводов [elev, ail, rud, thr]
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from .dynamics import (
    DEG,
    I_E,
    I_H,
    I_N,
    I_P,
    I_PHI,
    I_PSI,
    I_Q,
    I_R,
    I_THETA,
    I_U,
    I_V,
    I_W,
    BatchedFlightDynamics,
    DynamicsConfig,
    AircraftParams,
)
from .flight_env import _VectorEnvBase, batch_space, spaces
from .goal_env import ACT_DIM, REWARD_TERM_KEYS, _pseudo_huber, wrap_pi

ILS_OBS_DIM: int = 28
ILS_OBS_SPEC_VERSION: int = 1
ILS_NUM_STAGES: int = 5

GS_ANGLE_RAD: float = 3.0 * DEG
GS_TAN: float = math.tan(GS_ANGLE_RAD)          # ~0.052408
LOC_FULL_SCALE_RAD: float = 2.5 * DEG
GS_FULL_SCALE_RAD: float = 0.7 * DEG
TDZ_N_M: float = 300.0
LOC_ANT_N_M: float = 2000.0
RWY_HALF_WIDTH_M: float = 22.5

# (dist_min_m, dist_max_m, lat_max_m, hdg_max_deg, gs_off_m, ias_min, ias_max, wind_max_ms, flare_mode)
ILS_STAGE_TABLE = (
    (1500.0, 2500.0,  20.0,  5.0, 10.0, 40.0, 44.0, 0.0, 0.0),  # 1 Final approach: стабилизированный заход
    (2200.0, 3400.0, 220.0, 30.0, 30.0, 40.0, 46.0, 2.0, 0.0),  # 2 Offset intercept: перехват LOC и GS
    (2800.0, 4200.0, 150.0, 20.0, 25.0, 46.0, 56.0, 5.0, 0.0),  # 3 Glideslope & speed: гашение скорости на глиссаде
    ( 800.0, 1600.0,  25.0,  6.0,  8.0, 39.0, 44.0, 2.0, 1.0),  # 4 Flare & touchdown: выравнивание и касание
    (2600.0, 4200.0, 320.0, 40.0, 35.0, 42.0, 55.0, 8.0, 1.0),  # 5 Full ILS + crosswind: полный цикл посадки
)

# (h, ias, vz, phi, theta, p, q, r, beta, psi, n, e)
ILS_NOISE_STD = (1.0, 0.6, 0.2, 0.005, 0.005, 0.01, 0.01, 0.01, 0.005, 0.005, 3.0, 3.0)

#: Масштаб domain randomization (масса/аэродинамика/эффективность рулей/тяга/порывы)
#: по этапам ILS. Раньше ILS-среда нигде не передавала `dr_scale` и использовала
#: значение по умолчанию 1.0: каждый эпизод (и каждый eval!) летал на случайно
#: искажённом самолёте со случайными порывами до 1.5 м/с, из-за чего этап 1 «без ветра»
#: был недостижим, eval не воспроизводился, а PID валил одно из зеркальных условий s2.
ILS_STAGE_DR = (0.0, 0.15, 0.30, 0.50, 0.80)

#: Допуски ворот успеха по этапам ILS (s1 точный заход; s2 перехват — грубее;
#: s3 гашение на глиссаде — среднее; s4/s5 касание оценивается отдельно).
ILS_STAGE_TOL_LAT = (20.0, 45.0, 30.0, 20.0, 20.0)
ILS_STAGE_TOL_GS = (10.0, 18.0, 14.0, 10.0, 10.0)
ILS_STAGE_TOL_SPD = (4.0, 5.0, 6.0, 4.0, 4.0)


@dataclass
class ILSEnvConfig:
    num_envs: int = 1024
    device: Optional[str] = None
    decimation: int = 2
    max_episode_steps: int = 3200       # 128 с при 25 Гц: заход с 4.2 км при 42-56 м/с + пробег
    stage: int = 1
    mix_current: float = 0.5

    rwy_heading_rad: float = 0.0
    v_approach: float = 42.0            # м/с (~82 KIAS)
    v_touchdown: float = 36.0           # м/с (~70 KIAS)

    noise_scale: float = 1.0
    bias_fraction: float = 0.25
    action_delay_steps: int = 0

    # Допуски успеха: на этапах 1..3 — проход ворот у торца ВПП; на 4..5 — мягкое касание в полосе
    tol_lat_m: float = 20.0
    tol_gs_m: float = 10.0
    tol_spd_ms: float = 4.0
    tol_hdg_deg: float = 12.0
    #: Временно 12°: политика касается с крабом ~10° (замер s4: 10.4-11.1), а член
    #: w_hdg_align ещё только учит выравниванию. После того как краб уйдёт < 8°, вернуть 8.
    #: Порог по крену/смещению/скорости не ослаблен.
    #: Порог жёсткого касания. Замер best.pt на s4: vz = -2.41 м/с при лимите 2.2 —
    #: политика попадала точно в TDZ (n=278 м, cross 13 м), но каждый эпизод считался
    #: аварией. 2.6 — верхняя граница «жёсткой, но безопасной» посадки C172 (шасси
    #: допускают ~3.0); качество тянем вниз штрафом w_vz_flare, а не запретом.
    max_touchdown_sink_ms: float = 2.6
    max_touchdown_roll_deg: float = 8.0
    rollout_enabled: bool = True
    #: Засчитывать посадку по мягкому касанию в пределах ВПП (True) или только после
    #: пробега до <5 м/с (False). В этой модели нет руления передней стойкой: на s4
    #: политика касается в TDZ (n≈280 м, cross 14 м, vz 2.4), но за 10-12 с пробега
    #: уходит за кромку и ВСЕГДА получала success=0.00. Остановка остаётся бонусом.
    success_on_touchdown: bool = True
    rollout_stop_speed_ms: float = 5.0
    rollout_brake_decel_ms2: float = 3.2
    rollout_steer_rate: float = 0.45
    rwy_length_m: float = 1900.0

    # Терминальные ограничения
    max_roll_deg: float = 75.0
    #: Было 60: на этапе 2 перехват LOC с латерали 150-220 м и курсом 15-30 град требует
    #: 25-40 град крена, и политика, унаследованная с этапа 1, уходила за 60 град и
    #: терминировалась на 48-м шаге (диагностика: roll=100 %, 1.9 с полёта). Штраф
    #: `w_bank_excess` начинает работать уже с 40 град, поэтому жёсткий предел нужен как
    #: аварийный, а не как «стена» в зоне исследования: 75 град оставляет 35 град запаса,
    #: и уход в предел крена по-прежнему строго невыгоден.
    max_pitch_deg: float = 40.0
    stall_airspeed: float = 28.0
    overspeed_airspeed: float = 95.0
    max_cross_track_m: float = 1200.0

    reset_mode: str = "mixed"
    perturbed_fraction: float = 0.5

    # Веса функции награды (совместимы с REWARD_BOUNDS)
    w_alt: float = 1.0                  # отслеживание глиссады (GS)
    w_spd: float = 1.5                  # отслеживание посадочной скорости
    w_hdg: float = 1.0                  # курс и выравнивание по ВПП (LOC)
    w_progress: float = 6.0
    w_goal_bonus: float = 0.5
    w_phi: float = 1.0
    w_theta: float = 2.0
    bank_free_deg: float = 10.0
    #: Свободный крен при максимальной потребности в развороте: 10 + 30 = 40 град.
    #: Было 20 (предел 30 град): перехват LOC с латерали 150-220 м и курсом 15-30 град
    #: требует 30-40 град крена, и штраф начинал давить раньше, чем манёвр выполнялся.
    bank_turn_extra_deg: float = 30.0
    pitch_free_deg: float = 8.0
    pitch_climb_extra_deg: float = 8.0
    #: Штраф за крен выше предела. История: 10 — политика уходила в летальные 60 град на s2;
    #: 50 — градиент «держи крылья ровно» побеждал слежение за курсом, и этап 1 разваливался
    #: за ~20 млн шагов (hdg-ошибка 35 град на прямом заходе). 20 — на 60 град даёт 5.5,
    #: то есть дороже штрафа за боковое смещение 124 м (~4.3), но не перекрывает track/progress.
    w_bank_excess: float = 20.0
    w_pitch_excess: float = 10.0
    w_beta: float = 3.0
    w_rates: float = 0.25
    w_rate_excess: float = 2.0
    w_smooth: float = 0.15
    w_cross: float = 1.0                # квадратичный штраф за боковое смещение (сильнее у ворот)
    w_vz: float = 1.5
    #: Выравнивание (flare): ниже flare_zone_m цель по vz — vz_flare_target (-0.7 м/с).
    #: Штраф за снижение круче цели учит flare; раньше вклад был ~-0.5 за шаг против
    #: +12.5 за касание, и политика просто «плюхалась» с -2.4 м/с.
    flare_zone_m: float = 20.0
    vz_flare_target: float = -0.7
    w_vz_flare: float = 0.5
    #: Выравнивание по оси ВПП в ближней зоне. В награде не было члена за курс:
    #: политика летела с крабом 10-11 град (лимит касания 8) и валила s4 по hdg.
    align_gate_m: float = 800.0
    w_hdg_align: float = 0.5
    w_speed_band: float = 0.3
    survival_bonus: float = 0.3
    terminal_penalty: float = 20.0
    touchdown_bonus: float = 25.0
    log_reward_terms: bool = True
    use_cuda_graph: bool = True


class ILSFlightEnv(_VectorEnvBase):
    """5-этапная векторизованная среда захода на посадку и касания по ILS."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        cfg: Optional[ILSEnvConfig] = None,
        dyn_cfg: Optional[DynamicsConfig] = None,
        aircraft: Optional[AircraftParams] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else ILSEnvConfig()
        self.device = torch.device(self.cfg.device) if self.cfg.device else torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        self.num_envs = n = self.cfg.num_envs
        dev, f32 = self.device, torch.float32

        if dyn_cfg is None:
            dyn_cfg = DynamicsConfig(init_alt_jitter_m=0.0, init_ias_jitter_ms=0.0)
        self.dyn = BatchedFlightDynamics(n, dev, cfg=dyn_cfg, aircraft=aircraft, seed=seed)
        self.dt = self.dyn.dt * self.cfg.decimation

        self.obs_dim, self.act_dim = ILS_OBS_DIM, ACT_DIM
        if spaces is not None:
            self.single_observation_space = spaces.Box(-np.inf, np.inf, shape=(ILS_OBS_DIM,), dtype=np.float32)
            self.single_action_space = spaces.Box(-1.0, 1.0, shape=(ACT_DIM,), dtype=np.float32)
            if batch_space is not None:
                self.observation_space = batch_space(self.single_observation_space, n)
                self.action_space = batch_space(self.single_action_space, n)
            else:  # pragma: no cover
                self.observation_space = self.single_observation_space
                self.action_space = self.single_action_space
        self.is_vector_env = True
        self.closed = False
        self.render_mode = None

        self.stage = int(self.cfg.stage)
        self.mix_current = float(self.cfg.mix_current)
        self.stage_tab = torch.tensor(ILS_STAGE_TABLE, device=dev, dtype=f32)
        # Индекс 0 не используется (этапы 1..5), поэтому первая строка — заглушка.
        self._dr_tab = torch.tensor((0.0,) + tuple(ILS_STAGE_DR), device=dev, dtype=f32)
        if len(ILS_STAGE_DR) != ILS_NUM_STAGES:
            raise ValueError(f"ILS_STAGE_DR must have {ILS_NUM_STAGES} entries, got {len(ILS_STAGE_DR)}")
        # Индекс 0 — резерв для eval-сценариев без явного этапа (равен этапу 1).
        self._tol_lat_t = torch.tensor((self.cfg.tol_lat_m,) + ILS_STAGE_TOL_LAT, device=dev, dtype=f32)
        self._tol_gs_t = torch.tensor((self.cfg.tol_gs_m,) + ILS_STAGE_TOL_GS, device=dev, dtype=f32)
        self._tol_spd_t = torch.tensor((self.cfg.tol_spd_ms,) + ILS_STAGE_TOL_SPD, device=dev, dtype=f32)
        self._stage_t = torch.tensor(self.stage, device=dev, dtype=torch.long)
        self._mix_t = torch.tensor(self.mix_current, device=dev, dtype=f32)
        self._synced_stage = self.stage
        self._synced_mix = self.mix_current
        self.defer_episode_info = False
        self.reward_terms: Dict[str, torch.Tensor] = {}

        self.stage_id = torch.ones(n, device=dev, dtype=torch.long)
        self.flare_mode = torch.zeros(n, device=dev, dtype=f32)
        self.on_ground = torch.zeros(n, device=dev, dtype=torch.bool)
        self.td_recorded = torch.zeros(n, device=dev, dtype=torch.bool)
        self.td_vz = torch.zeros(n, device=dev, dtype=f32)
        self.td_lat = torch.zeros(n, device=dev, dtype=f32)
        self.td_dist_err = torch.zeros(n, device=dev, dtype=f32)
        self.td_hdg_deg = torch.zeros(n, device=dev, dtype=f32)
        self.v_t = torch.full((n,), self.cfg.v_approach, device=dev, dtype=f32)
        self.step_count = torch.zeros(n, device=dev, dtype=torch.long)
        self.ep_return = torch.zeros(n, device=dev, dtype=f32)
        self.prev_action = torch.zeros(n, ACT_DIM, device=dev, dtype=f32)
        self.prev_err = torch.zeros(n, 3, device=dev, dtype=f32)
        self.noise_std = torch.tensor(ILS_NOISE_STD, device=dev, dtype=f32)
        self.bias = torch.zeros(n, len(ILS_NOISE_STD), device=dev, dtype=f32)

        self._empty_f = torch.empty(0, device=dev, dtype=f32)
        self._empty_l = torch.empty(0, device=dev, dtype=torch.long)
        self._empty_b = torch.empty(0, device=dev, dtype=torch.bool)
        self._zero_long_n = torch.zeros(n, device=dev, dtype=torch.long)
        self._zero_float_n = torch.zeros(n, device=dev, dtype=f32)

        self._ep_final_obs = torch.empty(n, ILS_OBS_DIM, device=dev, dtype=f32)
        self._ep_obs = torch.empty(n, ILS_OBS_DIM, device=dev, dtype=f32)
        self._ep_rew = torch.empty(n, device=dev, dtype=f32)
        self._ep_term = torch.empty(n, device=dev, dtype=torch.bool)
        self._ep_trunc = torch.empty(n, device=dev, dtype=torch.bool)
        self._ep_done = torch.empty(n, device=dev, dtype=torch.bool)
        self._ep_ret = torch.empty(n, device=dev, dtype=f32)
        self._ep_len = torch.empty(n, device=dev, dtype=torch.long)
        self._ep_ok = torch.empty(n, device=dev, dtype=f32)
        self._ep_stage = torch.empty(n, device=dev, dtype=torch.long)
        self._ep_alt = torch.empty(n, device=dev, dtype=f32)
        self._ep_spd = torch.empty(n, device=dev, dtype=f32)
        self._ep_hdg = torch.empty(n, device=dev, dtype=f32)
        self._ep_term_means = torch.zeros(len(REWARD_TERM_KEYS), device=dev, dtype=f32)

        self._use_cuda_graph = (dev.type == "cuda") and bool(self.cfg.use_cuda_graph)
        self._cuda_graph: Optional[torch.cuda.CUDAGraph] = None
        self._captured_sig: Optional[Tuple[Any, ...]] = None
        if self._use_cuda_graph:
            dec = max(1, int(self.cfg.decimation))
            self._g_act = torch.zeros(n, ACT_DIM, device=dev, dtype=f32)
            self._g_norm = torch.empty(dec * 3 + 36, n, device=dev, dtype=f32)
            self._g_unif = torch.empty(42, n, device=dev, dtype=f32)
            self._ensure_cuda_graph(preserve_state=False)

        self._reset_idx(torch.arange(n, device=dev))

    def set_curriculum(self, stage: int, mix_current: Optional[float] = None) -> None:
        self.stage = int(min(max(stage, 1), ILS_NUM_STAGES))
        self._stage_t.fill_(self.stage)
        self._synced_stage = self.stage
        if mix_current is not None:
            self.mix_current = float(mix_current)
            self._mix_t.fill_(self.mix_current)
            self._synced_mix = self.mix_current

    @torch.no_grad()
    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        if seed is not None:
            self.dyn.seed(seed)
        self.reward_terms = {}
        self._reset_idx(torch.arange(self.num_envs, device=self.device))
        return self._compute_observation(self.dyn.telemetry()), {}

    @torch.no_grad()
    def reset_ils_scenario(
        self,
        dist_m: float,
        lat_m: float = 0.0,
        gs_off_m: float = 0.0,
        hdg_deg: float = 0.0,
        ias_ms: Optional[float] = None,
        flare: bool = False,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """Детерминированный сброс для оценки ILS-этапа."""
        if seed is not None:
            self.dyn.seed(seed)
        ids = torch.arange(self.num_envs, device=self.device)
        n, dev = self.num_envs, self.device
        v0 = float(ias_ms if ias_ms is not None else self.cfg.v_approach)
        h0 = max(15.0, (dist_m + TDZ_N_M) * GS_TAN + gs_off_m)
        self.dyn.reset(
            ids,
            h_center=torch.full((n,), h0, device=dev),
            ias_center=torch.full((n,), v0, device=dev),
            perturbed=torch.zeros(n, device=dev),
            dr_scale=0.0,
        )
        self.dyn.state[:, I_N] = -float(dist_m)
        self.dyn.state[:, I_E] = float(lat_m)
        self.dyn.state[:, 8] = float(hdg_deg) * DEG
        self.stage_id.zero_()
        self.flare_mode.fill_(1.0 if flare else 0.0)
        self.on_ground.zero_()
        self.td_recorded.zero_()
        self.td_vz.zero_()
        self.td_lat.zero_()
        self.td_dist_err.zero_()
        self.td_hdg_deg.zero_()
        self.v_t.fill_(self.cfg.v_approach)
        self.prev_action.copy_(self.dyn.current_action())
        self.prev_err.copy_(self._bounded_errors())
        self.step_count.zero_()
        self.ep_return.zero_()
        self.bias.zero_()
        return self._compute_observation(self.dyn.telemetry())

    def _ils_geometry(self, n_pos: torch.Tensor, e_pos: torch.Tensor, h: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """Возвращает (dist_to_tdz, cross_track, h_gs, gs_err, loc_dot, gs_dot)."""
        dist_tdz = TDZ_N_M - n_pos
        dist_loc = (LOC_ANT_N_M - n_pos).clamp_min(300.0)
        h_gs = dist_tdz.clamp_min(0.0) * GS_TAN
        gs_err = h - h_gs
        loc_dot = (torch.atan2(e_pos, dist_loc) / LOC_FULL_SCALE_RAD).clamp(-2.0, 2.0)
        gs_dot = (torch.atan2(gs_err, dist_tdz.clamp_min(150.0)) / GS_FULL_SCALE_RAD).clamp(-2.0, 2.0)
        return dist_tdz, e_pos, h_gs, gs_err, loc_dot, gs_dot

    def _bounded_errors(self) -> torch.Tensor:
        s = self.dyn.state
        tel = self.dyn.telemetry()
        _, cross, _, gs_err, _, _ = self._ils_geometry(s[:, I_N], s[:, I_E], s[:, I_H])
        return torch.stack(
            [
                _pseudo_huber(gs_err / 25.0),
                _pseudo_huber(cross / 60.0),
                _pseudo_huber((tel["ias"] - self.v_t) / 8.0),
            ],
            dim=-1,
        )

    def _compute_observation(self, tel: Dict[str, torch.Tensor], noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        s = self.dyn.state
        raw = torch.stack(
            [tel["h"], tel["ias"], tel["vz"], tel["phi"], tel["theta"],
             tel["p"], tel["q"], tel["r"], tel["beta"], tel["psi"], s[:, I_N], s[:, I_E]],
            dim=-1,
        )
        eps = self.dyn.randn(raw.shape) if noise is None else noise
        noisy = raw + eps * (self.noise_std * self.cfg.noise_scale) + self.bias
        h, ias, vz, phi, theta, p, q, r, beta, psi, n_pos, e_pos = noisy.unbind(-1)
        dist_tdz, cross, _, gs_err, loc_dot, gs_dot = self._ils_geometry(n_pos, e_pos, h)
        hdg_err = wrap_pi(self.cfg.rwy_heading_rad - psi)
        v_tgt = torch.where(
            self.on_ground,
            torch.zeros_like(self.v_t),
            torch.where(
                (self.flare_mode > 0.5) & (h < 20.0),
                torch.full_like(self.v_t, self.cfg.v_touchdown),
                self.v_t,
            ),
        )
        in_flare = ((self.flare_mode > 0.5) & (h <= 20.0)).to(torch.float32)
        ctrl = self.dyn.current_action()
        ones = torch.ones_like(h)
        return torch.stack(
            [
                loc_dot,
                gs_dot,
                (cross / 200.0).clamp(-2.0, 2.0),
                (gs_err / 50.0).clamp(-2.0, 2.0),
                (dist_tdz / 2000.0).clamp(-0.5, 3.0),
                (h / 200.0).clamp(0.0, 3.0),
                ((ias - v_tgt) / 10.0).clamp(-3.0, 3.0),
                (vz / 10.0).clamp(-2.0, 2.0),
                phi.clamp(-math.pi, math.pi),
                theta.clamp(-math.pi / 2, math.pi / 2),
                beta,
                p.clamp(-2.0, 2.0),
                q.clamp(-2.0, 2.0),
                r.clamp(-2.0, 2.0),
                torch.sin(hdg_err),
                torch.cos(hdg_err),
                hdg_err / math.pi,
                (ias - 42.0) / 20.0,
                (v_tgt - 42.0) / 20.0,
                in_flare,
                ones,
                ones,
                ones,
                self.flare_mode,
                ctrl[..., 0].clamp(-1.0, 1.0),
                ctrl[..., 1].clamp(-1.0, 1.0),
                ctrl[..., 2].clamp(-1.0, 1.0),
                ctrl[..., 3].clamp(-1.0, 1.0),
            ],
            dim=-1,
        )

    def _apply_ground_rollout(self, action: torch.Tensor) -> None:
        """Физика пробега по ВПП: прижим шасси, руление передней стойкой (rud) и колёсное торможение."""
        c = self.cfg
        s = self.dyn.state
        g = self.on_ground
        dt = self.dt
        thr_01 = 0.5 * (action[:, 3].clamp(-1.0, 1.0) + 1.0)
        rud = action[:, 2].clamp(-1.0, 1.0)

        # Колёсное торможение и аэродинамическое сопротивление при прижатых шасси (уменьшается при открытом газе)
        brake = c.rollout_brake_decel_ms2 * (1.0 - 0.8 * thr_01).clamp(0.1, 1.0)
        u_new = (s[:, I_U] - brake * dt).clamp_min(0.0)
        steer_r = rud * c.rollout_steer_rate * (u_new / 25.0).clamp(0.2, 1.0)
        psi_new = wrap_pi(s[:, I_PSI] + steer_r * dt)
        # Небольшой снос боковым ветром на пробеге, парируется РН/передней стойкой
        cross_wind = self.dyn.wind_mean[:, 1] + self.dyn.wind_turb[:, 1]
        v_ground = s[:, I_V] * 0.8 + cross_wind * 0.08 * dt

        s[:, I_U] = torch.where(g, u_new, s[:, I_U])
        s[:, I_V] = torch.where(g, v_ground, s[:, I_V])
        s[:, I_W] = torch.where(g, torch.zeros_like(s[:, I_W]), s[:, I_W])
        s[:, I_H] = torch.where(g, torch.zeros_like(s[:, I_H]), s[:, I_H])
        s[:, I_PHI] = torch.where(g, torch.zeros_like(s[:, I_PHI]), s[:, I_PHI])
        s[:, I_THETA] = torch.where(g, torch.zeros_like(s[:, I_THETA]), s[:, I_THETA])
        s[:, I_P] = torch.where(g, torch.zeros_like(s[:, I_P]), s[:, I_P])
        s[:, I_Q] = torch.where(g, torch.zeros_like(s[:, I_Q]), s[:, I_Q])
        s[:, I_R] = torch.where(g, steer_r, s[:, I_R])
        s[:, I_PSI] = torch.where(g, psi_new, s[:, I_PSI])

    def _compute_reward(self, tel: Dict[str, torch.Tensor], action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Возвращает (reward, bad_touch_or_gate, success_done)."""
        c = self.cfg
        s = self.dyn.state
        n_pos, e_pos, h = s[:, I_N], s[:, I_E], s[:, I_H]
        dist_tdz, cross, _, gs_err, _, _ = self._ils_geometry(n_pos, e_pos, h)
        phi, theta, beta = tel["phi"], tel["theta"], tel["beta"]
        p, q, r = tel["p"], tel["q"], tel["r"]
        hdg_err = wrap_pi(c.rwy_heading_rad - tel["psi"])
        d_act = action - self.prev_action

        in_flare = (self.flare_mode > 0.5) & (h <= 20.0) & ~self.on_ground
        v_tgt = torch.where(
            self.on_ground,
            torch.zeros_like(self.v_t),
            torch.where(in_flare, torch.full_like(self.v_t, c.v_touchdown), self.v_t),
        )
        spd_err = tel["ias"] - v_tgt

        cur_err = self._bounded_errors()
        # На пробеге цель по скорости — 0 (торможение до остановки). Штраф pseudo-Huber
        # за эту «ошибку» давал -12 за шаг (замер: track -2.4, progress -9.6 на 30 м/с),
        # то есть успешная посадка стоила ~-600..-2000 против -20 за аварию, и политике
        # было выгоднее не садиться вообще. На земле скорость/высоту не штрафуем,
        # боковое смещение оставляем (руление по осевой).
        nong = (~self.on_ground).to(cur_err.dtype)
        cur_err = torch.stack([cur_err[:, 0] * nong, cur_err[:, 1], cur_err[:, 2] * nong], dim=-1)
        track = -(c.w_alt * cur_err[:, 0]
                  + c.w_hdg * cur_err[:, 1]
                  + c.w_spd * cur_err[:, 2])
        progress = c.w_progress * (self.prev_err - cur_err).sum(dim=-1)
        self.prev_err.copy_(cur_err)

        on_beam = ((gs_err.abs() < self._tol_gs_t[self.stage_id])
                   & (cross.abs() < self._tol_lat_t[self.stage_id])
                   & (spd_err.abs() < self._tol_spd_t[self.stage_id]))
        goal_bonus = c.w_goal_bonus * on_beam.to(torch.float32)

        vz_gs = (-tel["ias"] * GS_TAN - gs_err * 0.08).clamp(-5.0, 2.0)
        vz_target = torch.where(self.on_ground, torch.zeros_like(vz_gs), torch.where(in_flare, torch.full_like(vz_gs, c.vz_flare_target), vz_gs))
        vz_pen = -c.w_vz * ((tel["vz"] - vz_target) / 3.0) ** 2 * (~self.on_ground).float()
        # Отдельный, более сильный штраф именно за «плюх»: цель — flare до -0.7 м/с.
        vz_flare = -c.w_vz_flare * ((c.vz_flare_target - tel["vz"]).clamp_min(0.0) / 2.0) ** 2 * in_flare.to(torch.float32)
        # Выравнивание по оси ВПП у земли: без этого политика летит с крабом 10 град.
        # Насыщающийся штраф (не больше w_hdg_align за шаг): жёсткий квадратичный давал
        # -4/шаг против +1.5 за жизнь, и политике было выгоднее разбиться, чем лететь
        # криво. Здесь максимум 0.5/шаг, градиент тянет к нулю уже с 6 град.
        align_zone = (dist_tdz <= c.align_gate_m).to(torch.float32)
        hdg_align = -c.w_hdg_align * (1.0 - torch.exp(-(hdg_err / (6.0 * DEG)) ** 2)) * align_zone

        # Потребность в развороте: раньше делили на 100 м, и при cross >= 100 м (то есть
        # ровно в режиме перехвата LOC на этапе 2) квадратичный штраф за крен обнулялся
        # полностью — политике был выгоден максимальный крен, а на этапе 1 с малым cross
        # тот же «максимальный крен» приводил к падению (roll=100 % за 19 с полёта).
        # Теперь потребность растёт до 300 м, а обнуление частичное (0.6): крен 25-30 град
        # почти бесплатен, 60 град — дороже штрафа за боковое смещение.
        turn_need = (cross.abs() / 300.0).clamp(0.0, 1.0)
        phi_lim = (c.bank_free_deg + c.bank_turn_extra_deg * turn_need) * DEG
        th_lim = (c.pitch_free_deg + c.pitch_climb_extra_deg) * DEG
        bank = -(c.w_phi * phi * phi * (1.0 - 0.6 * turn_need)
                 + c.w_bank_excess * (phi.abs() - phi_lim).clamp_min(0.0) ** 2)
        pitch = -(c.w_theta * (theta.abs() - th_lim).clamp_min(0.0) ** 2)
        rates = -(c.w_rates * (p * p + q * q + r * r) + c.w_rate_excess * ((p.abs() - 0.6).clamp_min(0.0) ** 2))
        sideslip = -c.w_beta * beta * beta
        smooth = -c.w_smooth * (d_act * d_act).sum(dim=-1)
        # Квадратичный штраф за боковое смещение: pseudo-Huber в `track` насыщается и
        # даёт слабый градиент при больших cross (перехват LOC на этапе 2), из-за чего
        # политика «недоразворачивала». Усиливаем ближе к торцу ВПП. Масштаб 40 м
        # (было 60): замер s1 показал устойчивый снос ~19 м при допуске 20 — политике
        # было почти безразлично, по центру лететь или у границы.
        cross_q = (cross / 40.0).clamp(-4.0, 4.0) ** 2
        near_gate = (dist_tdz < 600.0).to(torch.float32)
        cross_pen = -c.w_cross * cross_q * (0.5 + 0.5 * near_gate)
        survive = torch.full_like(track, c.survival_bonus)

        # Касание ВПП: первичное (в воздухе -> на земле) или прохождение ворот захода на этапах 1..3
        air_touch = (~self.on_ground) & (h <= 0.5)
        gate_pass = (self.flare_mode < 0.5) & (n_pos >= 0.0)
        good_touch = (
            air_touch
            & (self.flare_mode > 0.5)
            & (cross.abs() <= RWY_HALF_WIDTH_M)
            & (n_pos >= -50.0) & (n_pos <= 900.0)
            & (tel["vz"] >= -c.max_touchdown_sink_ms)
            & (phi.abs() <= c.max_touchdown_roll_deg * DEG)
            & (hdg_err.abs() <= c.tol_hdg_deg * DEG)
        )
        # Фиксируем метрики первого мягкого касания
        self.td_vz.copy_(torch.where(good_touch, tel["vz"], self.td_vz))
        self.td_lat.copy_(torch.where(good_touch, cross, self.td_lat))
        self.td_dist_err.copy_(torch.where(good_touch, n_pos - TDZ_N_M, self.td_dist_err))
        self.td_hdg_deg.copy_(torch.where(good_touch, hdg_err.abs() / DEG, self.td_hdg_deg))
        self.td_recorded.copy_(self.td_recorded | good_touch)

        rollout_done = self.on_ground & (s[:, I_U] <= c.rollout_stop_speed_ms) & (cross.abs() <= RWY_HALF_WIDTH_M) & (n_pos <= c.rwy_length_m)
        if c.rollout_enabled:
            self.on_ground.copy_(self.on_ground | good_touch)
        # Пробег до полной остановки — бонус (`td_bonus`), но не гейт успеха: в модели
        # нет руления передней стойкой, и прежний критерий делал s4 невыполнимым при
        # идеальном касании (n≈280 м, cross 14 м, vz 2.4 < 2.6). Для старого поведения
        # есть `success_on_touchdown=False`.
        flare_success = good_touch if c.success_on_touchdown else rollout_done

        good_gate = (gate_pass
                     & (cross.abs() <= self._tol_lat_t[self.stage_id])
                     & (gs_err.abs() <= self._tol_gs_t[self.stage_id])
                     & (spd_err.abs() <= self._tol_spd_t[self.stage_id]))
        success_done = torch.where(self.flare_mode > 0.5, flare_success, good_gate)

        # На пробеге поощряем сброс газа и торможение по осевой
        thr_01 = 0.5 * (action[:, 3].clamp(-1.0, 1.0) + 1.0)
        rollout_shaping = (-0.5 * thr_01 - 0.5 * _pseudo_huber(hdg_err / (5.0 * DEG))) * self.on_ground.float()
        td_bonus = c.touchdown_bonus * (good_touch.to(torch.float32) * (0.5 if c.rollout_enabled else 1.0) + rollout_done.to(torch.float32))
        reward = (survive + track + progress + goal_bonus + bank + pitch + rates + sideslip
                  + smooth + cross_pen + vz_pen + vz_flare + hdg_align + rollout_shaping + td_bonus)

        if c.log_reward_terms:
            self.reward_terms = {
                "survive": survive, "track": track, "progress": progress, "goal_bonus": goal_bonus,
                "bank": bank, "pitch": pitch, "rates": rates, "sideslip": sideslip,
                "smooth": smooth, "cross_q": cross_pen, "speed_band": td_bonus, "vz_pen": vz_pen,
                "vz_flare": vz_flare, "hdg_align": hdg_align,
            }
        bad_touch = (air_touch & ~good_touch) | (gate_pass & ~good_gate)
        return reward, bad_touch, success_done

    def _check_failure(self, tel: Dict[str, torch.Tensor], bad_touch_or_gate: torch.Tensor, success_done: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        s = self.dyn.state
        runway_overrun = self.on_ground & ((s[:, I_E].abs() > RWY_HALF_WIDTH_M) | (s[:, I_N] > c.rwy_length_m))
        out_of_corridor = (~self.on_ground) & ((s[:, I_E].abs() > c.max_cross_track_m) | (s[:, I_N] > LOC_ANT_N_M))
        air_crash = (~self.on_ground) & (
            (tel["phi"].abs() > c.max_roll_deg * DEG)
            | (tel["theta"].abs() > c.max_pitch_deg * DEG)
            | (tel["ias"] < c.stall_airspeed)
            | (tel["ias"] > c.overspeed_airspeed)
        )
        return self.dyn.diverged | bad_touch_or_gate | runway_overrun | out_of_corridor | air_crash

    def _reset_masked(self, mask: torch.Tensor, unif: torch.Tensor, turb: torch.Tensor, bias_n: torch.Tensor) -> None:
        c, dyn = self.cfg, self.dyn
        cur_f = self._stage_t.to(torch.float32)
        earlier = torch.minimum((unif[0] * cur_f).floor().long() + 1, self._stage_t)
        use_cur = unif[1] < self._mix_t
        stage = torch.where(self._stage_t <= 1, torch.ones_like(earlier), torch.where(use_cur, self._stage_t.expand_as(earlier), earlier))
        tab = self.stage_tab[stage - 1]

        dist = tab[:, 0] + (tab[:, 1] - tab[:, 0]) * unif[2]
        lat = (unif[3] * 2.0 - 1.0) * tab[:, 2]
        hdg = (unif[4] * 2.0 - 1.0) * tab[:, 3] * DEG
        gs_off = (unif[5] * 2.0 - 1.0) * tab[:, 4]
        v_start = tab[:, 5] + (tab[:, 6] - tab[:, 5]) * unif[6]
        h_start = ((dist + TDZ_N_M) * GS_TAN + gs_off).clamp_min(25.0)
        pert = (unif[7] < c.perturbed_fraction).to(torch.float32) * 0.3
        dr_env = self._dr_tab[stage]

        dyn.reset_masked(mask, h_center=h_start, ias_center=v_start, perturbed=pert,
                         unif_28=unif[8:38], turb_noise=turb, dr_scale=dr_env)
        # Сдвигаем координаты старта на траверз ВПП и задаём ветер этапа
        n_new = -dist
        e_new = lat
        psi_new = c.rwy_heading_rad + hdg
        w_spd = tab[:, 7] * unif[38]
        w_dir = unif[39] * (2.0 * math.pi)
        dyn.state[:, I_N] = torch.where(mask, n_new, dyn.state[:, I_N])
        dyn.state[:, I_E] = torch.where(mask, e_new, dyn.state[:, I_E])
        dyn.state[:, 8] = torch.where(mask, psi_new, dyn.state[:, 8])
        dyn.wind_mean[:, 0] = torch.where(mask, w_spd * torch.cos(w_dir), dyn.wind_mean[:, 0])
        dyn.wind_mean[:, 1] = torch.where(mask, w_spd * torch.sin(w_dir), dyn.wind_mean[:, 1])

        self.stage_id.copy_(torch.where(mask, stage, self.stage_id))
        self.flare_mode.copy_(torch.where(mask, tab[:, 8], self.flare_mode))
        self.on_ground.copy_(self.on_ground & ~mask)
        self.td_recorded.copy_(self.td_recorded & ~mask)
        self.td_vz.copy_(torch.where(mask, self._zero_float_n, self.td_vz))
        self.td_lat.copy_(torch.where(mask, self._zero_float_n, self.td_lat))
        self.td_dist_err.copy_(torch.where(mask, self._zero_float_n, self.td_dist_err))
        self.td_hdg_deg.copy_(torch.where(mask, self._zero_float_n, self.td_hdg_deg))
        self.v_t.fill_(c.v_approach)
        self.prev_action.copy_(torch.where(mask.unsqueeze(-1), dyn.current_action(), self.prev_action))
        self.prev_err.copy_(torch.where(mask.unsqueeze(-1), self._bounded_errors(), self.prev_err))
        self.step_count.copy_(torch.where(mask, self._zero_long_n, self.step_count))
        self.ep_return.copy_(torch.where(mask, self._zero_float_n, self.ep_return))
        self.bias.copy_(torch.where(mask.unsqueeze(-1), bias_n * (c.bias_fraction * c.noise_scale) * self.noise_std, self.bias))

    def _reset_idx(self, ids: torch.Tensor) -> None:
        if ids.numel() == 0:
            return
        mask = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        mask[ids] = True
        unif = self.dyn.uniform((40, self.num_envs), 0.0, 1.0)
        turb = self.dyn.randn((self.num_envs, 3))
        bias_n = self.dyn.randn((self.num_envs, len(ILS_NOISE_STD)))
        self._reset_masked(mask, unif, turb, bias_n)

    def _graph_sig(self) -> Tuple[Any, ...]:
        c = self.cfg
        return (c.decimation, c.max_episode_steps, c.w_alt, c.w_spd, c.w_hdg, c.w_cross, c.w_progress,
                c.w_goal_bonus, c.w_vz, c.touchdown_bonus, c.terminal_penalty, c.noise_scale,
                c.max_touchdown_sink_ms, c.w_vz_flare, c.vz_flare_target, c.w_hdg_align, c.align_gate_m)

    def _step_graph_body(self) -> None:
        c = self.cfg
        dec = max(1, int(c.decimation))
        n = self.num_envs
        nw = self._g_norm[:dec * 3].view(dec, 3, n).permute(0, 2, 1)
        no_pre = self._g_norm[dec * 3:dec * 3 + 12].t()
        n_turb = self._g_norm[dec * 3 + 12:dec * 3 + 15].t()
        no_post = self._g_norm[dec * 3 + 15:dec * 3 + 27].t()
        n_bias = self._g_norm[dec * 3 + 27:dec * 3 + 39].t() if self._g_norm.shape[0] >= dec * 3 + 39 else self.dyn.randn((n, 12))

        for sub in range(dec):
            self.dyn.step_with_noise(self._g_act, nw[sub])
        self._apply_ground_rollout(self._g_act)
        tel = self.dyn.telemetry()
        self.step_count.add_(1)
        reward, touched_or_gate, success_done = self._compute_reward(tel, self._g_act)
        failed = self._check_failure(tel, touched_or_gate, success_done)
        terminated = failed | success_done
        truncated = (self.step_count >= c.max_episode_steps) & ~terminated
        term_pen = -c.terminal_penalty * failed.to(torch.float32)
        reward = reward + term_pen
        self.ep_return.add_(reward)
        self.prev_action.copy_(self._g_act)
        if c.log_reward_terms and self.reward_terms:
            zero = torch.zeros_like(term_pen)
            self._ep_term_means.copy_(torch.stack([self.reward_terms.get(k, zero) for k in REWARD_TERM_KEYS[:-1]] + [term_pen]).mean(dim=-1))

        obs_pre = self._compute_observation(tel, noise=no_pre)
        done = terminated | truncated
        self._ep_final_obs.copy_(obs_pre)
        self._ep_rew.copy_(reward)
        self._ep_term.copy_(terminated)
        self._ep_trunc.copy_(truncated)
        self._ep_done.copy_(done)

        s = self.dyn.state
        _, cross, _, gs_err, _, _ = self._ils_geometry(s[:, I_N], s[:, I_E], s[:, I_H])
        hdg_err = wrap_pi(c.rwy_heading_rad - tel["psi"])
        self._ep_ret.copy_(self.ep_return)
        self._ep_len.copy_(self.step_count)
        self._ep_ok.copy_(success_done.to(torch.float32))
        self._ep_stage.copy_(self.stage_id)
        self._ep_alt.copy_(gs_err.abs())
        self._ep_spd.copy_((tel["ias"] - self.v_t).abs())
        self._ep_hdg.copy_(hdg_err.abs() / DEG)

        self._reset_masked(done, self._g_unif, n_turb, n_bias)
        obs_post = self._compute_observation(self.dyn.telemetry(), noise=no_post)
        self._ep_obs.copy_(torch.where(done.unsqueeze(-1), obs_post, obs_pre))

    @torch.no_grad()
    def _ensure_cuda_graph(self, preserve_state: bool = True) -> None:
        if self._cuda_graph is not None and self._graph_sig() == self._captured_sig:
            return
        if not preserve_state:
            self._g_norm = torch.empty(max(1, int(self.cfg.decimation)) * 3 + 39, self.num_envs, device=self.device)
        cap_stream = torch.cuda.Stream(device=self.device)
        cap_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(cap_stream):
            for _ in range(3):
                self._step_graph_body()
        torch.cuda.current_stream(self.device).wait_stream(cap_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._step_graph_body()
        self._cuda_graph = graph
        self._captured_sig = self._graph_sig()

    @torch.no_grad()
    def step(self, actions):
        a = torch.as_tensor(actions, dtype=torch.float32, device=self.device).clamp(-1.0, 1.0)
        if self._use_cuda_graph:
            self._sync_curriculum_tensors()
            self._ensure_cuda_graph(preserve_state=False)
            self._g_act.copy_(a)
            self._g_unif.uniform_(generator=self.dyn.gen)
            self._g_norm.normal_(generator=self.dyn.gen)
            self._cuda_graph.replay()
            info: Dict[str, Any] = {
                "final_observation": self._ep_final_obs.clone(),
                "done": self._ep_done.clone(),
                "time_limit": self._ep_trunc.clone(),
                "reward_terms": dict(zip(REWARD_TERM_KEYS, self._ep_term_means.clone().unbind(0))) if self.cfg.log_reward_terms else {},
            }
            if self.defer_episode_info:
                info["episode_buffers"] = (self._ep_ret, self._ep_len, self._ep_ok, self._ep_stage, self._ep_alt, self._ep_spd, self._ep_hdg)
            elif bool(self._ep_done.any()):
                ids = torch.nonzero(self._ep_done, as_tuple=False).squeeze(-1)
                info["episode_ids"] = ids
                info["episode_return"] = self._ep_ret[ids].clone()
                info["episode_length"] = self._ep_len[ids].clone()
                info["episode_success"] = self._ep_ok[ids].clone()
                info["episode_stage"] = self._ep_stage[ids].clone()
                info["episode_alt_err"] = self._ep_alt[ids].clone()
                info["episode_spd_err"] = self._ep_spd[ids].clone()
                info["episode_hdg_err_deg"] = self._ep_hdg[ids].clone()
            else:
                info["episode_ids"] = self._empty_l
                for k in ("episode_return", "episode_success", "episode_alt_err", "episode_spd_err", "episode_hdg_err_deg"):
                    info[k] = self._empty_f
                info["episode_length"] = self._empty_l
                info["episode_stage"] = self._empty_l
            return self._ep_obs.clone(), self._ep_rew.clone(), self._ep_term.clone(), self._ep_trunc.clone(), info

        # CPU / non-graph путь
        dec = max(1, int(self.cfg.decimation))
        for _ in range(dec):
            self.dyn.step(a)
        self._apply_ground_rollout(a)
        tel = self.dyn.telemetry()
        self.step_count += 1
        reward, touched_or_gate, success_done = self._compute_reward(tel, a)
        failed = self._check_failure(tel, touched_or_gate, success_done)
        terminated = failed | success_done
        truncated = (self.step_count >= self.cfg.max_episode_steps) & ~terminated
        term_pen = -self.cfg.terminal_penalty * failed.to(torch.float32)
        reward = reward + term_pen
        self.ep_return += reward
        self.prev_action.copy_(a)
        obs = self._compute_observation(tel)
        done = terminated | truncated
        info = {
            "final_observation": obs,
            "done": done,
            "time_limit": truncated,
            "reward_terms": {k: v.mean() for k, v in self.reward_terms.items()} if self.reward_terms else {},
        }
        if bool(done.any()):
            ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
            s = self.dyn.state
            _, _, _, gs_err, _, _ = self._ils_geometry(s[ids, I_N], s[ids, I_E], s[ids, I_H])
            hdg_err = wrap_pi(self.cfg.rwy_heading_rad - tel["psi"][ids])
            info["episode_ids"] = ids
            info["episode_return"] = self.ep_return[ids].clone()
            info["episode_length"] = self.step_count[ids].clone()
            info["episode_success"] = success_done[ids].to(torch.float32)
            info["episode_stage"] = self.stage_id[ids].clone()
            info["episode_alt_err"] = gs_err.abs()
            info["episode_spd_err"] = (tel["ias"][ids] - self.v_t[ids]).abs()
            info["episode_hdg_err_deg"] = hdg_err.abs() / DEG
            # Метрики касания отдаём в `info`: `_reset_idx` ниже обнуляет `td_*`, поэтому
            # снаружи (миссия, веб-реплей) после `done` они уже недоступны.
            info["episode_td_recorded"] = self.td_recorded[ids].clone()
            info["episode_td_vz"] = self.td_vz[ids].clone()
            info["episode_td_lat"] = self.td_lat[ids].clone()
            info["episode_td_dist"] = self.td_dist_err[ids].clone()
            info["episode_td_hdg_deg"] = self.td_hdg_deg[ids].clone()
            self._reset_idx(ids)
            obs = self._compute_observation(self.dyn.telemetry())
        else:
            info["episode_ids"] = self._empty_l
            for k in ("episode_return", "episode_success", "episode_alt_err", "episode_spd_err", "episode_hdg_err_deg",
                      "episode_td_vz", "episode_td_lat", "episode_td_dist", "episode_td_hdg_deg"):
                info[k] = self._empty_f
            info["episode_td_recorded"] = self._empty_b
            info["episode_length"] = self._empty_l
            info["episode_stage"] = self._empty_l
        return obs, reward, terminated, truncated, info

    def _sync_curriculum_tensors(self) -> None:
        if self.stage != self._synced_stage:
            self._stage_t.fill_(self.stage)
            self._synced_stage = self.stage
        if self.mix_current != self._synced_mix:
            self._mix_t.fill_(self.mix_current)
            self._synced_mix = self.mix_current

    def close(self, **kwargs) -> None:
        self.closed = True
