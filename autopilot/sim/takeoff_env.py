"""
takeoff_env.py
==============
Каркас RL-среды взлёта C172SP: разбег по ВПП -> подъём передней стойки (rotation)
-> отрыв -> набор высоты круга.

`BatchedFlightDynamics` не содержит шасси и контакта с ВПП, поэтому для первых
этапов взлёта используется лёгкая кинематическая модель земли. После отрыва
состояние можно передать в `GoalFlightEnv`/ILS. Наблюдение — те же 24 признака,
что и в `goal_env`; цели: высота круга, IAS и курс ВПП.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch

from .dynamics import DEG
from .goal_env import ACT_DIM, GOAL_OBS_DIM, build_goal_observation, wrap_pi
from .flight_env import _VectorEnvBase

TAKEOFF_NUM_STAGES: int = 5
TAKEOFF_STAGES = (
    #: Этап 1 засчитывает отрыв и набор 20 м (см. `stage_alt` в `step`), поэтому
    #: «roll» в названии — только первая половина навыка.
    ("Lineup, roll & liftoff", "Разбег по осевой, подъём передней стойки на Vr, отрыв, набор 20 м."),
    ("Rotation", "Подъём передней стойки на Vr, отрыв при достижении скорости."),
    ("Initial climb", "Набор 50 м над ВПП, уборка крена, стабилизация IAS."),
    ("Climb to pattern", "Набор высоты круга 300 м без просадки скорости."),
    ("Crosswind takeoff", "Боковой ветер, компенсация сноса и координация рулей."),
)


@dataclass
class TakeoffEnvConfig:
    num_envs: int = 256
    device: Optional[str] = None
    dt: float = 0.04                  # 25 Гц, как у политики
    #: Верхний предел эпизода (160 с). Фактический лимит задаётся по этапу
    #: (`stage_episode_steps`): 48 с не хватало даже на s3, а s4-s5 (300 м) при таком
    #: лимите были физически недостижимы (после разбега остаётся 33 с = 132 м).
    max_episode_steps: int = 4000
    #: Лимит шагов по этапам curriculum: разбег/отрыв ~20 с, s3 (120 м) ~80 с,
    #: s4-s5 (300 м при цели набора 2 м/с) ~150 с. При общем лимите 48 с авто-переход
    #: на s4 не мог сработать ни при какой политике.
    stage_episode_steps: Tuple[int, ...] = (1200, 1200, 2400, 4000, 4000)
    stage: int = 1
    mix_current: float = 0.7
    runway_length_m: float = 1500.0
    runway_width_m: float = 30.0
    runway_heading_deg: float = 0.0
    v_rotate_ms: float = 27.0         # Vr C172 ~52 kt
    v_liftoff_ms: float = 29.0
    target_ias_ms: float = 42.0
    climb_alt_m: float = 300.0
    thrust_accel_ms2: float = 4.2
    drag_k: float = 0.0022
    rolling_friction_ms2: float = 0.15
    max_speed_ms: float = 55.0
    crosswind_max_ms: float = 8.0
    tol_alt_m: float = 10.0
    tol_ias_ms: float = 6.0
    tol_hdg_deg: float = 15.0
    #: Награда переработана после прогона takeoff_v1: при базовом +0.15 за шаг и success
    #: +60 политике было выгоднее стоять на полосе (0.15*1200 = +180), чем рисковать
    #: взлётом: eval s1 = 0.00, alt_err = 30 м, speed = 4.5 м/с (газ сброшен). Теперь
    #: «ничего не делать» даёт 0, успех +500, авария -500, скорость/тангаж/высота
    #: оплачиваются заметно сильнее.
    w_progress: float = 0.05
    w_centerline: float = 0.5
    w_rotation: float = 1.0
    w_climb: float = 0.05
    w_smooth: float = 0.15
    w_success: float = 500.0
    w_crash: float = -500.0
    #: Штраф за «не оторвались» при достигнутой Vr: без него политика катится по полосе
    #: до вылета за торец, потому что +скорость перевешивает -60 за overrun.
    w_no_rotate: float = 0.5
    #: Штраф за тайм-лимит на земле (не взлетели за 48 с).
    w_timeout: float = 100.0
    #: Курс: без этого члена политика набирала 200 м, но разворачивалась на 116 град
    #: (eval s1: alt_err 96 м, hdg_err 116) — успех требует |hdg| <= 15.
    w_heading: float = 2.0
    #: Мягкий штраф за переразгон выше полосы успеха (42 +- 6 м/с).
    w_speed_hi: float = 0.1
    #: И за недобор скорости: без него политика набирала 200 м на 34 м/с (spd_err 7.7
    #: при допуске 6), потому что высота в потенциале в 20 раз дороже скорости.
    w_speed_lo: float = 0.1
    # --- Воздух (после отрыва) ------------------------------------------------------
    #: Штраф за крен в воздухе. Замер `scripts/diag_takeoff.py` на `takeoff_v1` (503M
    #: шагов): политика отрывается только с принудительным +0.5 elevator, и через 3 с
    #: крен 20 град, через 5 с — 46 град, высота 1.6 м, снижение -0.9 м/с, терминация по
    #: крену. До этого отрыв заканчивался аварией (-500), поэтому политика выучила «не
    #: отрываться»: на разбеге elevator -0.66, eval s1 = 0.00 на 500M шагов.
    w_bank_air: float = 2.0
    #: Выдерживание вертикальной скорости набора (цель `vz_target_air`). Нейтральный руль
    #: в этой модели даёт питч-таргет 0.06 рад и (pitch-0.08)*IAS*0.35 < 0, то есть
    #: «ничего не делать» в воздухе означает снижение и аварию.
    w_vz_air: float = 0.5
    vz_target_air: float = 2.0
    #: Цель набора по этапам. С единой целью 2 м/с s4 не укладывался в лимит эпизода:
    #: идеальный пилот доходил до 290 м на 157.4 с из 160 (замер
    #: `scripts/diag_takeoff.py --mode scripted --stage 4`), а обученная политика не
    #: добирала 20 м (eval s4 alt_err = 20.1). Для 300 м нужен набор ~3 м/с.
    stage_vz_target: Tuple[float, ...] = (2.0, 2.0, 2.5, 3.0, 3.0)
    #: Потолок ошибки крена в штрафе (рад): 90 град не должны стоить -6 за шаг.
    cap_bank_air: float = 0.8
    #: Стоимость «руля от себя» в окне подъёма передней стойки. На земле тангаж зажат в
    #: [0, 0.22], поэтому отрицательный elevator ничего не менял и не имел ни одного
    #: градиента: политика уехала в -0.66, а шум исследования почти не выводил её в плюс
    #: (для отрыва нужно 8 шагов подряд с elevator > 0.07).
    w_nose_down: float = 0.1
    #: Логировать компоненты награды: без этого в metrics.jsonl `reward_terms` пустой и
    #: совет из docs/NEXT_SESSION_RU.md «смотреть газ/тангаж» выполнить нельзя.
    log_reward_terms: bool = True
    seed: Optional[int] = None


class TakeoffFlightEnv(_VectorEnvBase):
    """Векторизованный каркас взлёта (кинематика ВПП -> набор высоты)."""

    metadata = {"render_modes": []}

    def __init__(self, cfg: Optional[TakeoffEnvConfig] = None, seed: Optional[int] = None) -> None:
        self.cfg = cfg or TakeoffEnvConfig()
        self.device = torch.device(self.cfg.device) if self.cfg.device else torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu")
        self.num_envs = n = self.cfg.num_envs
        self.obs_dim, self.act_dim = GOAL_OBS_DIM, ACT_DIM
        self.dt = float(self.cfg.dt)
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(int(seed if seed is not None else (self.cfg.seed or 0)))
        dev, f32 = self.device, torch.float32
        self.phase = torch.zeros(n, device=dev, dtype=torch.long)   # 0 разбег, 1 воздух
        self.speed = torch.zeros(n, device=dev, dtype=f32)
        self.dist = torch.zeros(n, device=dev, dtype=f32)
        self.lateral = torch.zeros(n, device=dev, dtype=f32)
        self.alt = torch.zeros(n, device=dev, dtype=f32)
        self.vz = torch.zeros(n, device=dev, dtype=f32)
        self.pitch = torch.zeros(n, device=dev, dtype=f32)
        self.roll = torch.zeros(n, device=dev, dtype=f32)
        self.heading = torch.zeros(n, device=dev, dtype=f32)
        self.crosswind = torch.zeros(n, device=dev, dtype=f32)
        self.step_count = torch.zeros(n, device=dev, dtype=torch.long)
        self.prev_action = torch.zeros(n, ACT_DIM, device=dev, dtype=f32)
        self._stage_steps = torch.tensor(self.cfg.stage_episode_steps, device=dev, dtype=torch.long)
        self._stage_vz = torch.tensor(self.cfg.stage_vz_target, device=dev, dtype=f32)
        self.crash = torch.zeros(n, device=dev, dtype=torch.bool)
        self.success = torch.zeros(n, device=dev, dtype=torch.bool)
        self.ep_return = torch.zeros(n, device=dev, dtype=f32)
        self.phi = torch.zeros(n, device=dev, dtype=f32)
        self.stage_id = torch.ones(n, device=dev, dtype=torch.long)
        self.dyn = self            # совместимость с Trainer: env.dyn.gen
        self.reset()

    def _u(self, lo: float, hi: float, shape=None) -> torch.Tensor:
        r = torch.rand(shape or (self.num_envs,), generator=self.gen, device=self.device, dtype=torch.float32)
        return lo + (hi - lo) * r

    @torch.no_grad()
    def reset(self, seed: Optional[int] = None, options=None):
        if seed is not None:
            self.gen.manual_seed(int(seed))
        n = self.num_envs
        cur = max(1, min(TAKEOFF_NUM_STAGES, int(self.cfg.stage)))
        stage = torch.ones(n, device=self.device, dtype=torch.long)
        if cur > 1:
            stage = torch.where(self._u(0, 1) < self.cfg.mix_current,
                                torch.full_like(stage, cur),
                                (self._u(0, 1) * cur).floor().long().clamp(1, cur))
        self.stage_id.copy_(stage)
        self.phase.zero_()
        self.speed.zero_()
        self.dist.zero_()
        self.lateral.copy_((self._u(-1, 1) * (1.0 if cur >= 5 else 0.25)).clamp(-3.0, 3.0))
        self.alt.zero_()
        self.vz.zero_()
        self.pitch.zero_()
        self.roll.zero_()
        self.heading.fill_(float(self.cfg.runway_heading_deg) * DEG)
        self.crosswind.copy_(torch.where(stage >= 5, self._u(-self.cfg.crosswind_max_ms, self.cfg.crosswind_max_ms),
                                         torch.zeros(n, device=self.device)))
        self.step_count.zero_()
        self.prev_action.zero_()
        self.crash.zero_()
        self.success.zero_()
        self.ep_return.zero_()
        self.phi.zero_()
        return self._observation(), {}

    def _air_data(self) -> Tuple[torch.Tensor, ...]:
        ias = self.speed.clamp_min(1.0)
        gamma = torch.atan2(self.vz, ias)
        theta = (self.pitch + gamma).clamp(-0.4, 0.4)
        zero = torch.zeros_like(ias)
        return ias, zero, self.vz, self.roll, theta, zero, zero, zero, zero

    def _observation(self) -> torch.Tensor:
        ias, _, vz, phi, theta, p, q, r, beta = self._air_data()
        h_t = torch.full_like(ias, self.cfg.climb_alt_m)
        v_t = torch.full_like(ias, self.cfg.target_ias_ms)
        psi_t = torch.full_like(ias, float(self.cfg.runway_heading_deg) * DEG)
        ones = torch.ones_like(ias)
        return build_goal_observation(self.alt, ias, vz, phi, theta, p, q, r, beta, self.heading,
                                      h_t, v_t, psi_t, ones, ones, ones, self.prev_action)

    @torch.no_grad()
    def step(self, actions):
        a = torch.as_tensor(actions, dtype=torch.float32, device=self.device).clamp(-1, 1)
        c = self.cfg
        thr = 0.5 * (a[:, 3] + 1.0)
        ground = self.phase == 0

        # Разбег: тяга, сопротивление, трение; РН удерживает осевую линию.
        accel = c.thrust_accel_ms2 * thr - c.drag_k * self.speed * self.speed - c.rolling_friction_ms2
        self.speed.copy_(torch.where(ground, (self.speed + accel * self.dt).clamp(0, c.max_speed_ms), self.speed))
        self.dist.copy_(torch.where(ground, self.dist + self.speed * self.dt, self.dist))
        side = a[:, 2] * 0.10 * self.dt * (self.speed / max(1.0, c.v_rotate_ms)) + self.crosswind * 0.002
        self.lateral.copy_(torch.where(ground, self.lateral + side, self.lateral))
        rotate = self.speed >= 0.82 * c.v_rotate_ms
        pitch_rate = torch.where(rotate, a[:, 0].clamp_min(0.0) * 0.22 * self.dt, -0.05 * self.pitch * self.dt)
        self.pitch.copy_(torch.where(ground, (self.pitch + pitch_rate).clamp(0.0, 0.22), self.pitch))
        self.roll.copy_(torch.where(ground, (a[:, 1] * 0.02 * self.dt).clamp(-0.05, 0.05), self.roll))

        liftoff = ground & (self.speed >= c.v_liftoff_ms) & (self.pitch >= 4.0 * DEG)
        self.phase.copy_(torch.where(liftoff, torch.ones_like(self.phase), self.phase))
        self.alt.copy_(torch.where(liftoff, torch.full_like(self.alt, 0.5), self.alt))
        self.vz.copy_(torch.where(liftoff, torch.full_like(self.vz, 0.8), self.vz))

        # Набор: энергетическая модель (тяга/сопротивление/наклон траектории).
        air = ~ground
        gamma = torch.atan2(self.vz, self.speed.clamp_min(1.0))
        acc_air = c.thrust_accel_ms2 * thr - c.drag_k * self.speed * self.speed - 9.80665 * torch.sin(gamma)
        self.speed.copy_(torch.where(air, (self.speed + acc_air * self.dt).clamp(0, c.max_speed_ms), self.speed))
        desired_vz = (a[:, 0] * 3.0 + (self.pitch - 0.08) * self.speed * 0.35).clamp(-3.0, 4.0)
        self.vz.copy_(torch.where(air, self.vz + (desired_vz - self.vz) * min(1.0, self.dt / 0.5), self.vz))
        self.alt.copy_(torch.where(air, (self.alt + self.vz * self.dt).clamp_min(0.0), self.alt))
        self.roll.copy_(torch.where(air, (self.roll + a[:, 1] * 0.5 * self.dt).clamp(-0.8, 0.8), self.roll))
        self.heading.copy_(wrap_pi(self.heading + a[:, 2] * 0.45 * self.dt))
        pitch_target = (0.06 + a[:, 0] * 0.10).clamp(-0.2, 0.3)
        self.pitch.copy_(torch.where(air, self.pitch + (pitch_target - self.pitch) * self.dt, self.pitch))

        overrun = ground & (self.dist > c.runway_length_m)
        crash_air = air & ((self.alt <= 0.0) | (self.roll.abs() > 55 * DEG) | (self.pitch.abs() > 30 * DEG)
                           | (self.speed < 24.0))
        self.crash.copy_(self.crash | overrun | crash_air)
        hdg_err = wrap_pi(self.heading - float(c.runway_heading_deg) * DEG)
        # Этапы 1–2 засчитывают отрыв/набор, 3 — 120 м, 4–5 — высоту круга 300 м.
        stage_alt = torch.where(self.stage_id <= 2, torch.full_like(self.alt, 30.0),
                                torch.where(self.stage_id == 3, torch.full_like(self.alt, 120.0),
                                            torch.full_like(self.alt, c.climb_alt_m)))
        ok = (air & (self.alt >= stage_alt - c.tol_alt_m)
              & ((self.speed - c.target_ias_ms).abs() <= c.tol_ias_ms)
              & (hdg_err.abs() <= c.tol_hdg_deg * DEG))
        self.success.copy_(self.success | ok)

        d_act = a - self.prev_action
        # Потенциальный shaping: оплачиваем РАЗНОСТЬ потенциала (скорость + высота), а не
        # скорость за каждый шаг. Иначе «медленно катиться 48 с» приносило больше, чем
        # успешный взлёт (замер: политика держала газ ~0.1 и 9 м/с на eval).
        phi = c.w_progress * self.speed + c.w_climb * self.alt
        hdg_err = wrap_pi(self.heading - float(c.runway_heading_deg) * DEG)
        air_f = (~ground).to(torch.float32)
        # Воздух: единственные члены, которые учат держать крылья и набор. Без них отрыв
        # гарантированно заканчивался аварией (-500), и «катиться по полосе» было выгоднее
        # любого риска (замер: eval s1 = 0.00 на 500M шагов, elevator -0.66 на разбеге).
        bank = self.roll.clamp(-c.cap_bank_air, c.cap_bank_air)
        vz_t = self._stage_vz[(self.stage_id - 1).clamp(0, self._stage_vz.numel() - 1)]
        vz_err = (self.vz - vz_t).clamp(-3.0, 3.0)
        rot_gate = ground & (self.speed > 0.8 * c.v_rotate_ms)
        limit = self._stage_steps[(self.stage_id - 1).clamp(0, self._stage_steps.numel() - 1)]
        terms = {
            "progress": phi - self.phi,
            "centerline": -c.w_centerline * (self.lateral / c.runway_width_m) ** 2,
            "heading": -c.w_heading * (1.0 - torch.cos(hdg_err)),
            "speed_hi": -c.w_speed_hi * (self.speed - (c.target_ias_ms + c.tol_ias_ms)).clamp_min(0.0),
            "speed_lo": -c.w_speed_lo * ((c.target_ias_ms - c.tol_ias_ms) - self.speed).clamp_min(0.0),
            "rotation": c.w_rotation * torch.where(rot_gate, self.pitch, torch.zeros_like(self.pitch)),
            "bank_air": -c.w_bank_air * air_f * bank * bank,
            "vz_air": -c.w_vz_air * air_f * vz_err * vz_err,
            "nose_down": -c.w_nose_down * rot_gate.to(torch.float32) * (-a[:, 0]).clamp_min(0.0),
            "smooth": -c.w_smooth * (d_act * d_act).sum(-1),
            "no_rotate": -c.w_no_rotate * (ground & (self.speed > c.v_rotate_ms)).to(torch.float32),
            "timeout": -c.w_timeout * ((self.step_count + 1 >= limit) & ground).to(torch.float32),
        }
        reward = (terms["progress"] + terms["centerline"] + terms["heading"] + terms["speed_hi"]
                  + terms["speed_lo"] + terms["rotation"] + terms["bank_air"] + terms["vz_air"]
                  + terms["nose_down"] + terms["smooth"] + terms["no_rotate"] + terms["timeout"])
        self.phi.copy_(phi)
        self.prev_action.copy_(a)
        self.step_count += 1
        truncated = self.step_count >= limit
        terminated = self.crash | self.success
        done = terminated | truncated
        terminal = torch.where(self.success, torch.full_like(reward, c.w_success),
                               torch.where(self.crash, torch.full_like(reward, c.w_crash),
                                           torch.zeros_like(reward)))
        terms["terminal"] = terminal
        reward = reward + terminal
        self.ep_return += reward
        final_obs = self._observation()
        final_alt_err = (self.alt - c.climb_alt_m).abs()
        final_spd_err = (self.speed - c.target_ias_ms).abs()
        final_hdg_err = wrap_pi(self.heading - float(c.runway_heading_deg) * DEG).abs() / DEG
        ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
        ep_return = self.ep_return.clone()
        ep_len = self.step_count.clone()
        # Тренер (`ppo.py`) складывает компоненты в буфер [K] через torch.stack, то есть
        # ждёт 0-мерные тензоры: усредняем по средам одним stack+mean, а не 13 редукций.
        reward_terms = (dict(zip(terms.keys(), torch.stack(tuple(terms.values())).mean(-1).unbind(0)))
                        if c.log_reward_terms else {})
        info = {"done": done, "time_limit": truncated.clone(), "terminated": terminated,
                "final_observation": final_obs.clone(),
                "reward_terms": reward_terms,
                "success": self.success.clone(), "stage": self.stage_id.clone(),
                "episode_return": ep_return.clone(),
                "final_alt_err_m": final_alt_err,
                "final_stage_alt_err_m": (self.alt - stage_alt).abs(),
                "final_spd_err_ms": final_spd_err,
                "final_hdg_err_deg": final_hdg_err}
        if ids.numel():
            info.update(
                episode_ids=ids,
                episode_return=ep_return[ids],
                episode_length=ep_len[ids],
                episode_success=self.success[ids].to(torch.float32),
                episode_stage=self.stage_id[ids],
                episode_alt_err=final_alt_err[ids],
                episode_spd_err=final_spd_err[ids],
                episode_hdg_err_deg=final_hdg_err[ids],
            )
            self._reset_ids(ids)
        else:
            empty_l = torch.empty(0, device=self.device, dtype=torch.long)
            empty_f = torch.empty(0, device=self.device, dtype=torch.float32)
            info.update(episode_ids=empty_l, episode_length=empty_l, episode_stage=empty_l,
                        episode_alt_err=empty_f, episode_spd_err=empty_f, episode_hdg_err_deg=empty_f)
        return final_obs, reward, terminated, truncated, info

    @torch.no_grad()
    def _reset_ids(self, ids: torch.Tensor) -> None:
        m = int(ids.numel())
        cur = max(1, min(TAKEOFF_NUM_STAGES, int(self.cfg.stage)))
        stage = torch.ones(m, device=self.device, dtype=torch.long)
        if cur > 1:
            stage = torch.where(self._u(0, 1, (m,)) < self.cfg.mix_current,
                                torch.full_like(stage, cur),
                                (self._u(0, 1, (m,)) * cur).floor().long().clamp(1, cur))
        self.stage_id[ids] = stage
        self.phase[ids] = 0
        self.speed[ids] = 0
        self.dist[ids] = 0
        self.lateral[ids] = (self._u(-1, 1, (m,)) * (1.0 if cur >= 5 else 0.25)).clamp(-3.0, 3.0)
        self.alt[ids] = 0
        self.vz[ids] = 0
        self.pitch[ids] = 0
        self.roll[ids] = 0
        self.heading[ids] = float(self.cfg.runway_heading_deg) * DEG
        self.crosswind[ids] = torch.where(
            stage >= 5, self._u(-self.cfg.crosswind_max_ms, self.cfg.crosswind_max_ms, (m,)),
            torch.zeros(m, device=self.device))
        self.step_count[ids] = 0
        self.prev_action[ids] = 0
        self.crash[ids] = False
        self.success[ids] = False
        self.ep_return[ids] = 0
        self.phi[ids] = 0

    def stage_target_alt(self) -> torch.Tensor:
        """Целевая высота успеха для текущего этапа curriculum."""
        return torch.where(self.stage_id <= 2, torch.full_like(self.alt, 30.0),
                           torch.where(self.stage_id == 3, torch.full_like(self.alt, 120.0),
                                       torch.full_like(self.alt, float(self.cfg.climb_alt_m))))

    def set_curriculum(self, stage: int, mix_current: Optional[float] = None) -> None:
        self.cfg.stage = max(1, min(TAKEOFF_NUM_STAGES, int(stage)))
        if mix_current is not None:
            self.cfg.mix_current = float(mix_current)

    def close(self, **kwargs) -> None:
        pass


@torch.no_grad()
def evaluate_takeoff(policy, env: TakeoffFlightEnv, stages: Optional[Sequence[int]] = None,
                     seed: int = 1234) -> Dict[int, Dict[str, float]]:
    """Оценка успеха взлёта по этапам (для авто-curriculum и отчётов)."""
    stages = list(stages) if stages is not None else list(range(1, TAKEOFF_NUM_STAGES + 1))
    out: Dict[int, Dict[str, float]] = {}
    for stage in stages:
        env.set_curriculum(stage, mix_current=1.0)
        obs, _ = env.reset(seed=seed + stage)
        n = env.num_envs
        success = torch.zeros(n, device=env.device)
        alt_err = torch.zeros(n, device=env.device)
        spd_err = torch.zeros(n, device=env.device)
        hdg_err = torch.zeros(n, device=env.device)
        alive = torch.ones(n, device=env.device, dtype=torch.bool)
        for _ in range(env.cfg.max_episode_steps):
            action = policy.get_deterministic_action(obs)
            obs, _, term, trunc, info = env.step(action)
            done = info["done"]
            if bool(done.any()):
                ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
                success[ids] = info["success"][ids].to(torch.float32)
                alt_err[ids] = info["final_stage_alt_err_m"][ids]
                spd_err[ids] = info["final_spd_err_ms"][ids]
                hdg_err[ids] = info["final_hdg_err_deg"][ids] * DEG
                alive[ids] = False
                if not bool(alive.any()):
                    break
        out[stage] = {
            "success": float(success.mean().item()),
            "alt_err_m": float(alt_err.mean().item()),
            "spd_err_ms": float(spd_err.mean().item()),
            "hdg_err_deg": float(hdg_err.mean().item() / DEG),
        }
    return out


if __name__ == "__main__":
    # Smoke: 256 разбегов + отрыв под полным газом.
    env = TakeoffFlightEnv(TakeoffEnvConfig(num_envs=256, stage=1, device="cpu"), seed=1)
    env.reset(seed=1)
    act = torch.tensor([[0.35, 0.0, 0.0, 1.0]] * env.num_envs)
    for _ in range(400):
        obs, rew, term, trunc, info = env.step(act)
    print(f"phase air={int((env.phase == 1).sum())}/{env.num_envs}, alt={env.alt.mean():.1f} m, "
          f"speed={env.speed.mean():.1f} m/s, crashes={int(env.crash.sum())}, success={int(env.success.sum())}")

