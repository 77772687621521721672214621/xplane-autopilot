"""
goal_env.py
===========
Целевая (goal-conditioned) векторизованная RL-среда с curriculum-обучением поверх `BatchedFlightDynamics`.

Цели (сэмплируются для каждой среды на эпизод):
    целевая высота h_t [м MSL], приборная скорость v_t [м/с], курс psi_t [рад]
    и маска 0/1 по каждой оси (выключенные цели игнорируются).

Наблюдение (24 признака, единая функция `build_goal_observation` для сима и моста):
    0  грубая ошибка высоты   clip((h - h_t)/200, +-2) * m_alt
    1  точная ошибка высоты   clip((h - h_t)/20,  +-1) * m_alt
    2  ошибка скорости        clip((ias - v_t)/10, +-3) * m_spd
    3  вертикальная скорость  clip(vz/10, +-2)
    4  крен phi (рад)         clip(+-pi)
    5  тангаж theta (рад)     clip(+-pi/2)
    6..8 угловые скорости p, q, r clip(+-2)
    9  скольжение beta (рад)
    10 sin(ошибки курса) * m_hdg
    11 cos(ошибки курса) * m_hdg
    12 ошибка курса / pi * m_hdg
    13 (h - 1500)/1000        абсолютная высота (контекст плотности/тяги)
    14 (ias - 55)/20          абсолютная скорость
    15 (h_t - 1500)/1000 * m_alt
    16 (v_t - 55)/20     * m_spd
    17..19 флаги активных целей m_alt, m_spd, m_hdg
    20..23 фактическое положение приводов (с учётом лага), в [-1, 1]

Действие: [elevator, aileron, rudder, throttle] в [-1, 1].
Curriculum (этапы 1..5) задаётся таблицей `STAGE_TABLE` со смешанным повтором прошлых этапов.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from .dynamics import BatchedFlightDynamics, AircraftParams, DynamicsConfig, DEG
from .flight_env import _VectorEnvBase, spaces, batch_space

GOAL_OBS_DIM: int = 24
OBS_SPEC_VERSION: int = 2          # повышать при любом изменении формата наблюдений (проверяется при загрузке .pt)
ACT_DIM: int = 4
NUM_STAGES: int = 5
SENSOR_KEYS = ("h", "ias", "vz", "phi", "theta", "p", "q", "r", "beta", "psi")

# Колонки: alt_delta_max [м], spd_delta_max [м/с], hdg_delta_max [град],
#          p_change (вероятность сдвига цели), p_inactive (вероятность отключения оси)
STAGE_TABLE = (
    (0.0, 0.0, 0.0, 0.0, 0.0),        # 1 стабилизация горизонтального полёта
    (80.0, 0.0, 0.0, 0.9, 0.0),       # 2 управление высотой (набор/снижение)
    (0.0, 8.0, 0.0, 0.9, 0.0),        # 3 управление скоростью
    (0.0, 0.0, 90.0, 0.9, 0.0),       # 4 управление курсом (развороты)
    (120.0, 10.0, 150.0, 0.6, 0.15),  # 5 комбинированные манёвры
)


def wrap_pi(x: torch.Tensor) -> torch.Tensor:
    return torch.remainder(x + math.pi, 2.0 * math.pi) - math.pi


def build_goal_observation(
    h, ias, vz, phi, theta, p, q, r, beta, psi,
    h_t, v_t, psi_t, m_alt, m_spd, m_hdg, ctrl,
) -> torch.Tensor:
    """Единая нормализация наблюдений из телеметрии (единицы СИ, радианы)."""
    pi = math.pi
    alt_err = h - h_t
    spd_err = ias - v_t
    hdg_err = wrap_pi(psi_t - psi)
    return torch.stack(
        [
            (alt_err / 200.0).clamp(-2.0, 2.0) * m_alt,
            (alt_err / 20.0).clamp(-1.0, 1.0) * m_alt,
            (spd_err / 10.0).clamp(-3.0, 3.0) * m_spd,
            (vz / 10.0).clamp(-2.0, 2.0),
            phi.clamp(-pi, pi),
            theta.clamp(-pi / 2, pi / 2),
            p.clamp(-2.0, 2.0),
            q.clamp(-2.0, 2.0),
            r.clamp(-2.0, 2.0),
            beta,
            torch.sin(hdg_err) * m_hdg,
            torch.cos(hdg_err) * m_hdg,
            hdg_err / pi * m_hdg,
            (h - 1500.0) / 1000.0,
            (ias - 55.0) / 20.0,
            (h_t - 1500.0) / 1000.0 * m_alt,
            (v_t - 55.0) / 20.0 * m_spd,
            m_alt,
            m_spd,
            m_hdg,
            ctrl[..., 0].clamp(-1.0, 1.0),
            ctrl[..., 1].clamp(-1.0, 1.0),
            ctrl[..., 2].clamp(-1.0, 1.0),
            ctrl[..., 3].clamp(-1.0, 1.0),
        ],
        dim=-1,
    )


@dataclass
class GoalEnvConfig:
    num_envs: int = 1024
    device: Optional[str] = None
    decimation: int = 2                 # шагов физики на шаг политики (dt=0.02 -> 25 Гц)
    max_episode_steps: int = 960        # 38.4 с при 25 Гц (кратно num_steps=64; хватает для набора +80..120 м на C172)
    stage: int = 1
    mix_current: float = 0.5            # вероятность текущего этапа при сбросе (остальное — повтор 1..current)

    # Допустимые диапазоны старта и целей внутри лётного конверта C172SP
    start_alt_range: Tuple[float, float] = (600.0, 1800.0)
    start_ias_range: Tuple[float, float] = (48.0, 62.0)
    alt_limits: Tuple[float, float] = (300.0, 3500.0)
    spd_limits: Tuple[float, float] = (42.0, 66.0)

    # Шум датчиков, смещение нуля (bias) на эпизод и задержка команд для Sim-to-Real к X-Plane
    noise_scale: float = 1.0
    bias_fraction: float = 0.3
    action_delay_steps: int = 0

    # Допуски успеха на конце эпизода (Stage 1: 20 м / 3 м/с / 8 град)
    tol_alt: float = 20.0
    tol_spd: float = 3.0
    tol_hdg_deg: float = 8.0

    # Терминальные ограничения
    crash_altitude: float = 50.0
    max_roll_deg: float = 65.0
    max_pitch_deg: float = 50.0
    stall_airspeed: float = 30.0
    overspeed_airspeed: float = 100.0

    # Режим сброса: "trimmed", "perturbed" или "mixed"
    reset_mode: str = "mixed"
    perturbed_fraction: float = 0.7
    stage1_trim_prob: float = 0.5       # доля триммированных стартов на Stage 1 в "mixed" (остальные с амплитудой 0.35)

    # Веса функции награды (каждый компонент пишется в reward_terms)
    w_alt: float = 1.0
    w_spd: float = 0.5
    w_hdg: float = 1.0
    w_progress: float = 5.0
    w_goal_bonus: float = 0.5
    w_phi: float = 1.0
    w_theta: float = 2.0
    bank_free_deg: float = 10.0         # свободный крен без заданного разворота
    bank_turn_extra_deg: float = 25.0   # дополнительный допустимый крен при активном развороте
    pitch_free_deg: float = 6.0
    pitch_climb_extra_deg: float = 10.0
    w_bank_excess: float = 10.0
    w_pitch_excess: float = 10.0
    w_beta: float = 3.0
    w_rates: float = 0.25
    w_rate_excess: float = 2.0
    w_smooth: float = 0.15
    w_vz: float = 1.2                   # штраф за вертикальную скорость / отклонение от vz_target
    w_speed_band: float = 0.5           # удерживает скорость в разумном коридоре при отключённой цели по IAS
    survival_bonus: float = 0.5
    terminal_penalty: float = 20.0
    log_reward_terms: bool = True
    use_cuda_graph: bool = True


REWARD_TERM_KEYS = (
    "survive", "track", "progress", "goal_bonus", "bank", "pitch",
    "rates", "sideslip", "smooth", "speed_band", "vz_pen", "terminal_penalty",
)


# СКО шума датчиков (h м, ias м/с, vz м/с, phi, theta, p, q, r, beta, psi)
NOISE_STD = (1.0, 0.6, 0.2, 0.005, 0.005, 0.01, 0.01, 0.01, 0.005, 0.005)


def _pseudo_huber(e: torch.Tensor) -> torch.Tensor:
    """~e^2 около нуля и ~2|e| на больших ошибках: ограниченный градиент и масштаб."""
    return 2.0 * (torch.sqrt(1.0 + e * e) - 1.0)


class GoalFlightEnv(_VectorEnvBase):
    """Векторизованная целевая полётная среда (все буферы на `self.device`)."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        cfg: Optional[GoalEnvConfig] = None,
        dyn_cfg: Optional[DynamicsConfig] = None,
        aircraft: Optional[AircraftParams] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else GoalEnvConfig()
        self.device = torch.device(self.cfg.device) if self.cfg.device else torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        self.num_envs = n = self.cfg.num_envs
        dev, f32 = self.device, torch.float32

        if dyn_cfg is None:  # высоты и скорости старта задаёт сама среда
            dyn_cfg = DynamicsConfig(init_alt_jitter_m=0.0, init_ias_jitter_ms=0.0)
        self.dyn = BatchedFlightDynamics(n, dev, cfg=dyn_cfg, aircraft=aircraft, seed=seed)
        self.dt = self.dyn.dt * self.cfg.decimation

        self.obs_dim, self.act_dim = GOAL_OBS_DIM, ACT_DIM
        if spaces is not None:
            self.single_observation_space = spaces.Box(-np.inf, np.inf, shape=(GOAL_OBS_DIM,), dtype=np.float32)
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
        self.reward_terms: Dict[str, torch.Tensor] = {}
        self.mix_current = float(self.cfg.mix_current)
        self.stage_tab = torch.tensor(STAGE_TABLE, device=dev, dtype=f32)
        self._stage_t = torch.tensor(self.stage, device=dev, dtype=torch.long)
        self._mix_t = torch.tensor(self.mix_current, device=dev, dtype=f32)
        self._synced_stage = self.stage
        self._synced_mix = self.mix_current
        self.defer_episode_info = False

        self.h_t = torch.zeros(n, device=dev, dtype=f32)
        self.v_t = torch.zeros(n, device=dev, dtype=f32)
        self.psi_t = torch.zeros(n, device=dev, dtype=f32)
        self.m_alt = torch.ones(n, device=dev, dtype=f32)
        self.m_spd = torch.ones(n, device=dev, dtype=f32)
        self.m_hdg = torch.ones(n, device=dev, dtype=f32)
        self.stage_id = torch.ones(n, device=dev, dtype=torch.long)
        self.step_count = torch.zeros(n, device=dev, dtype=torch.long)
        self.ep_return = torch.zeros(n, device=dev, dtype=f32)
        self.prev_action = torch.zeros(n, ACT_DIM, device=dev, dtype=f32)
        self.prev_err = torch.zeros(n, 3, device=dev, dtype=f32)
        self.noise_std = torch.tensor(NOISE_STD, device=dev, dtype=f32)
        self.bias = torch.zeros(n, len(NOISE_STD), device=dev, dtype=f32)

        # Закэшированные буферы на GPU, чтобы не аллоцировать их на каждом шаге
        self._track_w_vals = (self.cfg.w_alt, self.cfg.w_spd, self.cfg.w_hdg)
        self._track_w = torch.tensor(self._track_w_vals, device=dev, dtype=f32)
        self._empty_f = torch.empty(0, device=dev, dtype=f32)
        self._empty_l = torch.empty(0, device=dev, dtype=torch.long)
        self._zero_long_n = torch.zeros(n, device=dev, dtype=torch.long)
        self._zero_float_n = torch.zeros(n, device=dev, dtype=f32)

        # Предвыделенные выходные буферы эпизодов (используются в CUDAGraph и zero-alloc rollout)
        self._ep_final_obs = torch.empty(n, GOAL_OBS_DIM, device=dev, dtype=f32)
        self._ep_obs = torch.empty(n, GOAL_OBS_DIM, device=dev, dtype=f32)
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

        # Кольцевой буфер задержки команд (0..action_delay_steps) для переноса на X-Plane UDP
        self._delay_max = max(0, int(self.cfg.action_delay_steps))
        self._hist_ptr = 0
        if self._delay_max > 0:
            self._act_hist = torch.zeros(n, self._delay_max + 1, ACT_DIM, device=dev, dtype=f32)
            self._act_delay = torch.zeros(n, device=dev, dtype=torch.long)
            self._env_ar = torch.arange(n, device=dev, dtype=torch.long)

        self._use_cuda_graph = (dev.type == "cuda") and bool(self.cfg.use_cuda_graph)
        self._cuda_graph: Optional[torch.cuda.CUDAGraph] = None
        self._captured_sig: Optional[Tuple[Any, ...]] = None
        if self._use_cuda_graph:
            dec = max(1, int(self.cfg.decimation))
            self._g_act = torch.zeros(n, ACT_DIM, device=dev, dtype=f32)
            self._g_act_exec = torch.zeros(n, ACT_DIM, device=dev, dtype=f32)
            self._g_unif = torch.empty(47, n, device=dev, dtype=f32)
            self._g_norm = torch.empty(dec * 3 + 33, n, device=dev, dtype=f32)
            self._ensure_cuda_graph(preserve_state=False)

        self._reset_idx(torch.arange(n, device=dev))

    # API curriculum и ручного задания целей
    def set_curriculum(self, stage: int, mix_current: Optional[float] = None) -> None:
        """Вступает в силу для новых эпизодов после этого вызова."""
        self.stage = int(min(max(stage, 1), NUM_STAGES))
        self._stage_t.fill_(self.stage)
        self._synced_stage = self.stage
        if mix_current is not None:
            self.mix_current = float(mix_current)
            self._mix_t.fill_(self.mix_current)
            self._synced_mix = self.mix_current

    @torch.no_grad()
    def set_goals(
        self,
        altitude_m: Optional[float] = None,
        airspeed_ms: Optional[float] = None,
        heading_deg: Optional[float] = None,
        env_ids: Optional[torch.Tensor] = None,
    ) -> None:
        """Задаёт абсолютные цели (курс в градусах); None отключает ось."""
        ids = env_ids if env_ids is not None else torch.arange(self.num_envs, device=self.device)
        tel = self.dyn.telemetry()
        c = self.cfg
        if altitude_m is None:
            self.m_alt[ids], self.h_t[ids] = 0.0, tel["h"][ids]
        else:
            self.m_alt[ids], self.h_t[ids] = 1.0, float(min(max(altitude_m, c.alt_limits[0]), c.alt_limits[1]))
        if airspeed_ms is None:
            self.m_spd[ids], self.v_t[ids] = 0.0, tel["ias"][ids]
        else:
            self.m_spd[ids], self.v_t[ids] = 1.0, float(min(max(airspeed_ms, c.spd_limits[0]), c.spd_limits[1]))
        if heading_deg is None:
            self.m_hdg[ids], self.psi_t[ids] = 0.0, tel["psi"][ids]
        else:
            self.m_hdg[ids] = 1.0
            self.psi_t[ids] = wrap_pi(torch.tensor(heading_deg * DEG, device=self.device))

    @torch.no_grad()
    def reset_with_deltas(
        self,
        alt_delta: float,
        spd_delta: float,
        hdg_delta_deg: float,
        active: Tuple[bool, bool, bool] = (True, True, True),
        seed: Optional[int] = None,
        perturbed: bool = False,
    ) -> torch.Tensor:
        """Сброс всех сред с фиксированным смещением цели относительно старта (для eval)."""
        if seed is not None:
            self.dyn.seed(seed)
        ids = torch.arange(self.num_envs, device=self.device)
        self._reset_idx(ids, fixed=(alt_delta, spd_delta, hdg_delta_deg, active), perturbed=perturbed)
        return self._compute_observation(self.dyn.telemetry())

    # Стандартный интерфейс VectorEnv
    @torch.no_grad()
    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        if seed is not None:
            self.dyn.seed(seed)
        self.reward_terms = {}
        self._reset_idx(torch.arange(self.num_envs, device=self.device))
        return self._compute_observation(self.dyn.telemetry()), {}

    def _sync_curriculum_tensors(self) -> None:
        if self.stage != self._synced_stage:
            self._stage_t.fill_(self.stage)
            self._synced_stage = self.stage
        if self.mix_current != self._synced_mix:
            self._mix_t.fill_(self.mix_current)
            self._synced_mix = self.mix_current

    def _graph_sig(self) -> Tuple[Any, ...]:
        c, dc = self.cfg, self.dyn.cfg
        return (
            c.decimation, c.max_episode_steps, c.start_alt_range, c.start_ias_range,
            c.alt_limits, c.spd_limits, c.noise_scale, c.bias_fraction, c.action_delay_steps,
            c.tol_alt, c.tol_spd, c.tol_hdg_deg, c.crash_altitude, c.max_roll_deg,
            c.max_pitch_deg, c.stall_airspeed, c.overspeed_airspeed, c.reset_mode,
            c.perturbed_fraction, c.stage1_trim_prob,
            c.w_alt, c.w_spd, c.w_hdg, c.w_progress, c.w_goal_bonus,
            c.w_phi, c.w_theta, c.bank_free_deg, c.bank_turn_extra_deg,
            c.pitch_free_deg, c.pitch_climb_extra_deg, c.w_bank_excess, c.w_pitch_excess,
            c.w_beta, c.w_rates, c.w_rate_excess, c.w_smooth, c.w_vz, c.w_speed_band,
            c.survival_bonus, c.terminal_penalty, c.log_reward_terms,
            self.dyn.dr_scale, dc.gust_tau_s, dc.max_body_speed, dc.max_body_rate,
        )

    def _step_graph_body(self) -> None:
        """Единый цикл шага среды + безветвящегося сброса по маске `done` (захватывается в CUDAGraph)."""
        c = self.cfg
        dec = max(1, int(c.decimation))
        n = self.num_envs
        nw = self._g_norm[:dec * 3].view(dec, 3, n).permute(0, 2, 1)
        no_pre = self._g_norm[dec * 3:dec * 3 + 10].t()
        n_turb = self._g_norm[dec * 3 + 10:dec * 3 + 13].t()
        no_post = self._g_norm[dec * 3 + 13:dec * 3 + 23].t()
        n_bias = self._g_norm[dec * 3 + 23:dec * 3 + 33].t()

        terminated: Optional[torch.Tensor] = None
        tel = None
        for sub in range(dec):
            self.dyn.step_with_noise(self._g_act_exec, nw[sub])
            tel = self.dyn.telemetry()
            term_step = self._check_termination(tel)
            terminated = term_step if terminated is None else (terminated | term_step)
        assert terminated is not None and tel is not None
        self.step_count.add_(1)

        reward = self._compute_reward(tel, self._g_act)
        truncated = (self.step_count >= c.max_episode_steps) & ~terminated
        term_pen = -c.terminal_penalty * terminated.to(torch.float32)
        reward = reward + term_pen
        self.ep_return.add_(reward)
        self.prev_action.copy_(self._g_act)

        if c.log_reward_terms and self.reward_terms:
            self._ep_term_means.copy_(
                torch.stack([self.reward_terms[k] for k in REWARD_TERM_KEYS[:-1]] + [term_pen]).mean(dim=-1)
            )
            self.reward_terms["terminal_penalty"] = term_pen

        obs_pre = self._compute_observation(tel, noise=no_pre)
        done = terminated | truncated
        self._ep_final_obs.copy_(obs_pre)
        self._ep_rew.copy_(reward)
        self._ep_term.copy_(terminated)
        self._ep_trunc.copy_(truncated)
        self._ep_done.copy_(done)

        alt_err = tel["h"] - self.h_t
        spd_err = tel["ias"] - self.v_t
        hdg_err = wrap_pi(self.psi_t - tel["psi"])
        ok = (
            ((alt_err.abs() < c.tol_alt) | (self.m_alt < 0.5))
            & ((spd_err.abs() < c.tol_spd) | (self.m_spd < 0.5))
            & ((hdg_err.abs() < c.tol_hdg_deg * DEG) | (self.m_hdg < 0.5))
            & truncated
        )
        self._ep_ret.copy_(self.ep_return)
        self._ep_len.copy_(self.step_count)
        self._ep_ok.copy_(ok.to(torch.float32))
        self._ep_stage.copy_(self.stage_id)
        self._ep_alt.copy_(alt_err.abs())
        self._ep_spd.copy_(spd_err.abs())
        self._ep_hdg.copy_(hdg_err.abs() / DEG)

        # Безветвящийся in-place сброс по маске `done` (ноль CPU-ветвлений и ноль повторного шума у живых сред)
        self._reset_masked(done, self._g_unif[:19], self._g_unif[19:], n_turb, n_bias)
        obs_post = self._compute_observation(self.dyn.telemetry(), noise=no_post)
        self._ep_obs.copy_(torch.where(done.unsqueeze(-1), obs_post, obs_pre))

    @torch.no_grad()
    def _ensure_cuda_graph(self, preserve_state: bool = True) -> None:
        sig = self._graph_sig()
        if self._cuda_graph is not None and sig == self._captured_sig:
            return
        # При перехвате графа сохраняем и возвращаем состояние текущих сред, чтобы прогрев не исказил эпизод
        saved = None
        if preserve_state:
            saved = {
                "state": self.dyn.state.clone(), "act": self.dyn.act.clone(), "tau": self.dyn.tau.clone(),
                "wm": self.dyn.wind_mean.clone(), "wt": self.dyn.wind_turb.clone(),
                "gs": self.dyn.gust_sigma.clone(), "div": self.dyn.diverged.clone(),
                "prm": {k: v.clone() for k, v in self.dyn.prm.items()},
                "h_t": self.h_t.clone(), "v_t": self.v_t.clone(), "psi_t": self.psi_t.clone(),
                "m_alt": self.m_alt.clone(), "m_spd": self.m_spd.clone(), "m_hdg": self.m_hdg.clone(),
                "stage_id": self.stage_id.clone(), "step_count": self.step_count.clone(),
                "ep_return": self.ep_return.clone(), "prev_action": self.prev_action.clone(),
                "prev_err": self.prev_err.clone(), "bias": self.bias.clone(),
            }
            if self._delay_max > 0:
                saved["act_hist"] = self._act_hist.clone()
                saved["act_delay"] = self._act_delay.clone()

        # Обновляем кэш весов _track_w до захвата графа, чтобы не переаллоцировать внутри захвата
        w_vals = (self.cfg.w_alt, self.cfg.w_spd, self.cfg.w_hdg)
        self._track_w_vals = w_vals
        self._track_w = torch.tensor(w_vals, device=self.device, dtype=torch.float32)

        self._g_unif.zero_()
        self._g_norm.zero_()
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
        self._captured_sig = sig

        if saved is not None:
            self.dyn.state.copy_(saved["state"]); self.dyn.act.copy_(saved["act"]); self.dyn.tau.copy_(saved["tau"])
            self.dyn.wind_mean.copy_(saved["wm"]); self.dyn.wind_turb.copy_(saved["wt"])
            self.dyn.gust_sigma.copy_(saved["gs"]); self.dyn.diverged.copy_(saved["div"])
            for k, v in saved["prm"].items():
                self.dyn.prm[k].copy_(v)
            self.h_t.copy_(saved["h_t"]); self.v_t.copy_(saved["v_t"]); self.psi_t.copy_(saved["psi_t"])
            self.m_alt.copy_(saved["m_alt"]); self.m_spd.copy_(saved["m_spd"]); self.m_hdg.copy_(saved["m_hdg"])
            self.stage_id.copy_(saved["stage_id"]); self.step_count.copy_(saved["step_count"])
            self.ep_return.copy_(saved["ep_return"]); self.prev_action.copy_(saved["prev_action"])
            self.prev_err.copy_(saved["prev_err"]); self.bias.copy_(saved["bias"])
            if self._delay_max > 0:
                self._act_hist.copy_(saved["act_hist"])
                self._act_delay.copy_(saved["act_delay"])

    @torch.no_grad()
    def step(self, actions):
        a = torch.as_tensor(actions, dtype=torch.float32, device=self.device).clamp(-1.0, 1.0)
        c = self.cfg
        if self._delay_max > 0:
            slots = self._delay_max + 1
            self._hist_ptr = (self._hist_ptr + 1) % slots
            self._act_hist[:, self._hist_ptr, :] = a
            read_idx = (self._hist_ptr - self._act_delay) % slots
            a_exec = self._act_hist[self._env_ar, read_idx]
        else:
            a_exec = a

        if self._use_cuda_graph:
            self._sync_curriculum_tensors()
            self._ensure_cuda_graph(preserve_state=True)
            assert self._cuda_graph is not None
            self._g_act.copy_(a)
            self._g_act_exec.copy_(a_exec)
            self._g_unif.uniform_(generator=self.dyn.gen)
            self._g_norm.normal_(generator=self.dyn.gen)
            self._cuda_graph.replay()

            obs = self._ep_obs.clone()
            reward = self._ep_rew.clone()
            terminated = self._ep_term.clone()
            truncated = self._ep_trunc.clone()
            final_obs = self._ep_final_obs.clone()
            done = self._ep_done.clone()
            rt_dict = (
                dict(zip(REWARD_TERM_KEYS, self._ep_term_means.clone().unbind(0)))
                if c.log_reward_terms else {}
            )
            info: Dict[str, Any] = {
                "final_observation": final_obs,
                "done": done,
                "time_limit": truncated,
                "reward_terms": rt_dict,
            }
            if self.defer_episode_info:
                info["episode_buffers"] = (
                    self._ep_ret, self._ep_len, self._ep_ok, self._ep_stage,
                    self._ep_alt, self._ep_spd, self._ep_hdg,
                )
            elif bool(done.any()):
                ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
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
            return obs, reward, terminated, truncated, info

        terminated: Optional[torch.Tensor] = None
        tel = None
        for _ in range(max(1, c.decimation)):
            self.dyn.step(a_exec)
            tel = self.dyn.telemetry()
            term_step = self._check_termination(tel)
            terminated = term_step if terminated is None else (terminated | term_step)
        assert terminated is not None and tel is not None
        self.step_count += 1

        reward = self._compute_reward(tel, a)
        truncated = (self.step_count >= c.max_episode_steps) & ~terminated
        term_pen = -c.terminal_penalty * terminated.to(torch.float32)
        reward = reward + term_pen
        if c.log_reward_terms and self.reward_terms:
            self.reward_terms["terminal_penalty"] = term_pen
        self.ep_return += reward
        self.prev_action.copy_(a)

        obs = self._compute_observation(tel)
        done = terminated | truncated
        info: Dict[str, Any] = {
            "final_observation": obs,
            "done": done,
            "time_limit": truncated,
            "reward_terms": {k: v.mean() for k, v in self.reward_terms.items()} if self.reward_terms else {},
        }

        if bool(done.any()):
            ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
            alt_err = tel["h"][ids] - self.h_t[ids]
            spd_err = tel["ias"][ids] - self.v_t[ids]
            hdg_err = wrap_pi(self.psi_t[ids] - tel["psi"][ids])
            ok = (
                ((alt_err.abs() < c.tol_alt) | (self.m_alt[ids] < 0.5))
                & ((spd_err.abs() < c.tol_spd) | (self.m_spd[ids] < 0.5))
                & ((hdg_err.abs() < c.tol_hdg_deg * DEG) | (self.m_hdg[ids] < 0.5))
                & truncated[ids]
            )
            info["episode_ids"] = ids
            info["episode_return"] = self.ep_return[ids].clone()
            info["episode_length"] = self.step_count[ids].clone()
            info["episode_success"] = ok.to(torch.float32)
            info["episode_stage"] = self.stage_id[ids].clone()
            info["episode_alt_err"] = alt_err.abs()
            info["episode_spd_err"] = spd_err.abs()
            info["episode_hdg_err_deg"] = hdg_err.abs() / DEG
            self._reset_idx(ids)
            obs = obs.clone()
            obs[ids] = self._compute_observation(self.dyn.telemetry(ids), ids=ids)
        else:
            info["episode_ids"] = self._empty_l
            for k in ("episode_return", "episode_success", "episode_alt_err", "episode_spd_err", "episode_hdg_err_deg"):
                info[k] = self._empty_f
            info["episode_length"] = self._empty_l
            info["episode_stage"] = self._empty_l

        return obs, reward, terminated, truncated, info

    def close(self, **kwargs) -> None:
        self.closed = True

    # Внутренние расчёты наблюдений, наград и сброса
    def _compute_observation(
        self,
        tel: Dict[str, torch.Tensor],
        ids: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        raw = torch.stack([tel[k] for k in SENSOR_KEYS], dim=-1)
        bias = self.bias if ids is None else self.bias[ids]
        eps = self.dyn.randn(raw.shape) if noise is None else noise
        noisy = raw + eps * (self.noise_std * self.cfg.noise_scale) + bias
        h, ias, vz, phi, theta, p, q, r, beta, psi = noisy.unbind(-1)
        if ids is None:
            h_t, v_t, psi_t = self.h_t, self.v_t, self.psi_t
            m_alt, m_spd, m_hdg = self.m_alt, self.m_spd, self.m_hdg
            ctrl = self.dyn.current_action()
        else:
            h_t, v_t, psi_t = self.h_t[ids], self.v_t[ids], self.psi_t[ids]
            m_alt, m_spd, m_hdg = self.m_alt[ids], self.m_spd[ids], self.m_hdg[ids]
            ctrl = self.dyn.current_action(ids)
        return build_goal_observation(
            h, ias, vz, phi, theta, p, q, r, beta, psi,
            h_t, v_t, psi_t, m_alt, m_spd, m_hdg, ctrl,
        )

    def _bounded_errors(self, h, ias, psi, ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Тензор [N, 3] pseudo-Huber от нормированных ошибок высоты, скорости и курса."""
        if ids is None:
            h_t, v_t, psi_t = self.h_t, self.v_t, self.psi_t
            m_alt, m_spd, m_hdg = self.m_alt, self.m_spd, self.m_hdg
        else:
            h_t, v_t, psi_t = self.h_t[ids], self.v_t[ids], self.psi_t[ids]
            m_alt, m_spd, m_hdg = self.m_alt[ids], self.m_spd[ids], self.m_hdg[ids]
        return torch.stack(
            [
                _pseudo_huber((h - h_t) / 50.0) * m_alt,
                _pseudo_huber((ias - v_t) / 10.0) * m_spd,
                _pseudo_huber(wrap_pi(psi_t - psi) / 0.5) * m_hdg,
            ],
            dim=-1,
        )

    def _compute_reward(self, tel: Dict[str, torch.Tensor], action: torch.Tensor) -> torch.Tensor:
        """Вычисляет награду с учётом активных манёвров (при развороте/наборе не душим крен/тангаж до порога)."""
        c = self.cfg
        alt_err = tel["h"] - self.h_t
        spd_err = tel["ias"] - self.v_t
        hdg_err = wrap_pi(self.psi_t - tel["psi"])
        phi, theta, beta = tel["phi"], tel["theta"], tel["beta"]
        p, q, r = tel["p"], tel["q"], tel["r"]
        d_act = action - self.prev_action

        cur_err = self._bounded_errors(tel["h"], tel["ias"], tel["psi"])
        w_vals = (c.w_alt, c.w_spd, c.w_hdg)
        if w_vals != self._track_w_vals:
            self._track_w_vals = w_vals
            self._track_w = torch.tensor(w_vals, device=self.device, dtype=torch.float32)
        track = -(cur_err * self._track_w).sum(dim=-1)
        progress = c.w_progress * (self.prev_err - cur_err).sum(dim=-1)
        self.prev_err.copy_(cur_err)
        within = (
            ((alt_err.abs() < c.tol_alt) | (self.m_alt < 0.5))
            & ((spd_err.abs() < c.tol_spd) | (self.m_spd < 0.5))
            & ((hdg_err.abs() < c.tol_hdg_deg * DEG) | (self.m_hdg < 0.5))
        ).to(torch.float32)
        goal_bonus = c.w_goal_bonus * within

        turn_need = self.m_hdg * (hdg_err.abs() / 0.5).clamp(0.0, 1.0)
        climb_need = self.m_alt * (alt_err.abs() / 50.0).clamp(0.0, 1.0)
        # При выключенной оси высоты (m_alt == 0) отключаем и целевую vz, и штраф vz_pen (pitch всё равно ограничен)
        vz_target = (-alt_err / 20.0).clamp(-4.5, 3.0) * self.m_alt
        vz_pen = -c.w_vz * ((tel["vz"] - vz_target) / 5.0) ** 2 * self.m_alt
        phi_lim = (c.bank_free_deg + c.bank_turn_extra_deg * turn_need) * DEG
        th_lim = (c.pitch_free_deg + c.pitch_climb_extra_deg * climb_need) * DEG
        bank = -(c.w_phi * phi * phi * (1.0 - turn_need) + c.w_bank_excess * (phi.abs() - phi_lim).clamp_min(0.0) ** 2)
        pitch = -(c.w_theta * theta * theta * (1.0 - climb_need) + c.w_pitch_excess * (theta.abs() - th_lim).clamp_min(0.0) ** 2)
        rates = -(c.w_rates * (p * p + q * q + r * r)
                  + c.w_rate_excess * ((p.abs() - 0.6).clamp_min(0.0) ** 2 + (q.abs() - 0.4).clamp_min(0.0) ** 2
                                       + (r.abs() - 0.3).clamp_min(0.0) ** 2))
        sideslip = -c.w_beta * beta * beta
        smooth = -c.w_smooth * (d_act * d_act).sum(dim=-1)
        band = ((tel["ias"] - 55.0).abs() - 12.0).clamp_min(0.0) / 10.0
        speed_band = -c.w_speed_band * band * band * (1.0 - self.m_spd)
        survive = torch.full_like(track, c.survival_bonus)

        total = survive + track + progress + goal_bonus + bank + pitch + rates + sideslip + smooth + speed_band + vz_pen
        if c.log_reward_terms:
            self.reward_terms = {
                "survive": survive, "track": track, "progress": progress, "goal_bonus": goal_bonus,
                "bank": bank, "pitch": pitch, "rates": rates, "sideslip": sideslip,
                "smooth": smooth, "speed_band": speed_band, "vz_pen": vz_pen,
            }
        else:
            self.reward_terms = {}
        return total

    def _check_termination(self, tel: Dict[str, torch.Tensor]) -> torch.Tensor:
        c = self.cfg
        return (
            (tel["h"] < c.crash_altitude)
            | (tel["phi"].abs() > c.max_roll_deg * DEG)
            | (tel["theta"].abs() > c.max_pitch_deg * DEG)
            | (tel["ias"] < c.stall_airspeed)
            | (tel["ias"] > c.overspeed_airspeed)
            | tel["diverged"]
        )

    def _sample_stages(self, n: int) -> torch.Tensor:
        cur = self.stage
        if cur <= 1:
            return torch.ones(n, device=self.device, dtype=torch.long)
        earlier = (self.dyn.uniform((n,), 0.0, 1.0) * cur).floor().long().clamp(max=cur - 1) + 1
        use_cur = self.dyn.uniform((n,), 0.0, 1.0) < self.mix_current
        return torch.where(use_cur, torch.full_like(earlier, cur), earlier)

    def _sample_delta(self, max_abs: torch.Tensor, p_change: torch.Tensor) -> torch.Tensor:
        n = max_abs.shape[0]
        change = self.dyn.uniform((n,), 0.0, 1.0) < p_change
        mag = self.dyn.uniform((n,), 0.2, 1.0) * max_abs
        sign = torch.where(self.dyn.uniform((n,), 0.0, 1.0) < 0.5, -1.0, 1.0)
        return torch.where(change, sign * mag, torch.zeros_like(mag))

    @torch.no_grad()
    def _reset_masked(
        self,
        mask: torch.Tensor,
        env_unif_19: torch.Tensor,
        dyn_unif_28: torch.Tensor,
        turb_noise: torch.Tensor,
        bias_noise: torch.Tensor,
    ) -> None:
        """Безветвящийся in-place сброс по маске `mask` [N] (совместим с CUDAGraph)."""
        c, dyn = self.cfg, self.dyn
        cur_f = self._stage_t.to(torch.float32)
        earlier = torch.minimum((env_unif_19[0] * cur_f).floor().long() + 1, self._stage_t)
        use_cur = env_unif_19[1] < self._mix_t
        stage = torch.where(
            self._stage_t <= 1,
            torch.ones_like(earlier),
            torch.where(use_cur, self._stage_t.expand_as(earlier), earlier),
        )
        tab = self.stage_tab[stage - 1]

        def sdelta(ui: int, max_abs: torch.Tensor, p_chg: torch.Tensor) -> torch.Tensor:
            chg = env_unif_19[ui] < p_chg
            mag = (0.2 + 0.8 * env_unif_19[ui + 1]) * max_abs
            sgn = torch.where(env_unif_19[ui + 2] < 0.5, -1.0, 1.0)
            return torch.where(chg, sgn * mag, torch.zeros_like(mag))

        d_alt = sdelta(2, tab[:, 0], tab[:, 3])
        d_spd = sdelta(5, tab[:, 1], tab[:, 3])
        d_hdg = sdelta(8, tab[:, 2], tab[:, 3]) * DEG
        inact = env_unif_19[11:14].t() < tab[:, 4:5]
        none_act = inact.all(dim=-1)
        inact0 = inact[:, 0] & ~none_act
        inact1, inact2 = inact[:, 1], inact[:, 2]

        h_start = c.start_alt_range[0] + (c.start_alt_range[1] - c.start_alt_range[0]) * env_unif_19[14]
        v_start = c.start_ias_range[0] + (c.start_ias_range[1] - c.start_ias_range[0]) * env_unif_19[15]
        if c.reset_mode == "trimmed":
            pert = self._zero_float_n
        elif c.reset_mode == "perturbed":
            pert = torch.ones_like(self._zero_float_n)
        else:
            pert_gen = (env_unif_19[16] < c.perturbed_fraction).to(torch.float32)
            s1_pert = (env_unif_19[17] >= c.stage1_trim_prob).to(torch.float32) * 0.35
            pert = torch.where(stage == 1, s1_pert, pert_gen)

        dyn.reset_masked(mask, h_center=h_start, ias_center=v_start, perturbed=pert, unif_28=dyn_unif_28, turb_noise=turb_noise)
        tel = dyn.telemetry()
        h0, v0, psi0 = tel["h"], tel["ias"], tel["psi"]

        h_t_new = torch.where(inact0, h0, (h0 + d_alt).clamp(c.alt_limits[0], c.alt_limits[1]))
        v_t_new = torch.where(inact1, v0, (v0 + d_spd).clamp(c.spd_limits[0], c.spd_limits[1]))
        psi_t_new = torch.where(inact2, psi0, wrap_pi(psi0 + d_hdg))

        self.h_t.copy_(torch.where(mask, h_t_new, self.h_t))
        self.v_t.copy_(torch.where(mask, v_t_new, self.v_t))
        self.psi_t.copy_(torch.where(mask, psi_t_new, self.psi_t))
        self.m_alt.copy_(torch.where(mask, (~inact0).to(torch.float32), self.m_alt))
        self.m_spd.copy_(torch.where(mask, (~inact1).to(torch.float32), self.m_spd))
        self.m_hdg.copy_(torch.where(mask, (~inact2).to(torch.float32), self.m_hdg))
        self.stage_id.copy_(torch.where(mask, stage, self.stage_id))

        act_new = dyn.current_action()
        mask_2d = mask.unsqueeze(-1)
        self.prev_action.copy_(torch.where(mask_2d, act_new, self.prev_action))
        if self._delay_max > 0:
            hist_new = act_new.unsqueeze(1).expand(-1, self._delay_max + 1, -1)
            self._act_hist.copy_(torch.where(mask[:, None, None], hist_new, self._act_hist))
            delay_new = (env_unif_19[18] * float(self._delay_max + 1)).floor().long().clamp(max=self._delay_max)
            self._act_delay.copy_(torch.where(mask, delay_new, self._act_delay))
        err_new = self._bounded_errors(h0, v0, psi0)
        self.prev_err.copy_(torch.where(mask_2d, err_new, self.prev_err))
        self.step_count.copy_(torch.where(mask, self._zero_long_n, self.step_count))
        self.ep_return.copy_(torch.where(mask, self._zero_float_n, self.ep_return))
        bias_new = bias_noise * (c.bias_fraction * c.noise_scale) * self.noise_std
        self.bias.copy_(torch.where(mask_2d, bias_new, self.bias))

    @torch.no_grad()
    def _reset_idx(self, ids: torch.Tensor, fixed=None, perturbed: Optional[bool] = None) -> None:
        n = int(ids.numel())
        if n == 0:
            return
        self._sync_curriculum_tensors()
        c, dyn, dev = self.cfg, self.dyn, self.device

        if fixed is None:
            stage = self._sample_stages(n)
            tab = self.stage_tab[stage - 1]
            d_alt = self._sample_delta(tab[:, 0], tab[:, 3])
            d_spd = self._sample_delta(tab[:, 1], tab[:, 3])
            d_hdg = self._sample_delta(tab[:, 2], tab[:, 3]) * DEG
            inactive = dyn.uniform((n, 3), 0.0, 1.0) < tab[:, 4:5]
            none_active = inactive.all(dim=-1)
            inactive[:, 0] = inactive[:, 0] & ~none_active      # всегда оставляем хотя бы одну активную цель
            self.stage_id[ids] = stage
        else:
            alt_d, spd_d, hdg_d, active = fixed
            d_alt = torch.full((n,), float(alt_d), device=dev)
            d_spd = torch.full((n,), float(spd_d), device=dev)
            d_hdg = torch.full((n,), float(hdg_d) * DEG, device=dev)
            inactive = torch.tensor([not a for a in active], device=dev).expand(n, 3).clone()
            self.stage_id[ids] = 0

        h_start = dyn.uniform((n,), c.start_alt_range[0], c.start_alt_range[1])
        v_start = dyn.uniform((n,), c.start_ias_range[0], c.start_ias_range[1])
        if perturbed is not None:
            pert = torch.full((n,), float(perturbed), device=dev)
        elif c.reset_mode == "trimmed":
            pert = torch.zeros(n, device=dev)
        elif c.reset_mode == "perturbed":
            pert = torch.ones(n, device=dev)
        else:
            pert = (dyn.uniform((n,), 0.0, 1.0) < c.perturbed_fraction).to(torch.float32)
            # Для Stage 1: с вероятностью stage1_trim_prob точный трим (0.0), иначе мягкое возмущение 0.35 (без CPU-sync)
            is_stage1 = self.stage_id[ids] == 1
            s1_trim = dyn.uniform((n,), 0.0, 1.0) < c.stage1_trim_prob
            s1_pert = (~s1_trim).to(torch.float32) * 0.35
            pert = torch.where(is_stage1, s1_pert, pert)

        dyn.reset(ids, h_center=h_start, ias_center=v_start, perturbed=pert)
        tel = dyn.telemetry(ids)
        h0, v0, psi0 = tel["h"], tel["ias"], tel["psi"]

        h_t = (h0 + d_alt).clamp(c.alt_limits[0], c.alt_limits[1])
        v_t = (v0 + d_spd).clamp(c.spd_limits[0], c.spd_limits[1])
        psi_t = wrap_pi(psi0 + d_hdg)
        self.h_t[ids] = torch.where(inactive[:, 0], h0, h_t)
        self.v_t[ids] = torch.where(inactive[:, 1], v0, v_t)
        self.psi_t[ids] = torch.where(inactive[:, 2], psi0, psi_t)
        self.m_alt[ids] = (~inactive[:, 0]).to(torch.float32)
        self.m_spd[ids] = (~inactive[:, 1]).to(torch.float32)
        self.m_hdg[ids] = (~inactive[:, 2]).to(torch.float32)

        self.prev_action[ids] = dyn.current_action(ids)
        if self._delay_max > 0:
            self._act_hist[ids] = self.prev_action[ids].unsqueeze(1).expand(-1, self._delay_max + 1, -1)
            if fixed is not None and not perturbed:
                self._act_delay[ids] = 0
            else:
                self._act_delay[ids] = (
                    dyn.uniform((n,), 0.0, float(self._delay_max + 1)).floor().long().clamp(max=self._delay_max)
                )
        self.prev_err[ids] = self._bounded_errors(h0, v0, psi0, ids=ids)
        self.step_count[ids] = 0
        self.ep_return[ids] = 0.0
        self.bias[ids] = dyn.randn((n, len(NOISE_STD))) * (c.bias_fraction * c.noise_scale) * self.noise_std
