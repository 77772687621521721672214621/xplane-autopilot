"""
flight_env.py
=============
Векторизованная GPU-среда для базовой стабилизации (удержание высоты и крыльев без целей по курсу).
Используется также для общих базовых примитивов Gymnasium (`_VectorEnvBase`, `spaces`, `batch_space`)
и быстрого дымового теста `python -m autopilot sim`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

try:  # подстраиваемся под установленный gymnasium, если его нет — мягко откатываемся на object
    import gymnasium as gym
    from gymnasium import spaces
    from gymnasium.vector import VectorEnv as _VectorEnvBase
    try:
        from gymnasium.vector.utils import batch_space
    except Exception:  # pragma: no cover
        batch_space = None
except ImportError:  # pragma: no cover
    gym = None
    spaces = None
    batch_space = None
    _VectorEnvBase = object

from .dynamics import (
    BatchedFlightDynamics,
    AircraftParams,
    DynamicsConfig,
    DEG,
)

OBS_DIM: int = 9
ACT_DIM: int = 4

TARGET_ALTITUDE_M: float = 1000.0
TARGET_AIRSPEED_MS: float = 55.0

ALT_SCALE: float = 50.0
SPD_SCALE: float = 20.0
VZ_SCALE: float = 10.0

OBS_NOISE_SCALE = (1.0, 1.0, 1.0, 0.35, 0.20, 0.5, 0.5, 0.3, 0.1)


def build_observation(
    h: torch.Tensor,
    ias: torch.Tensor,
    vz: torch.Tensor,
    phi: torch.Tensor,
    theta: torch.Tensor,
    p: torch.Tensor,
    q: torch.Tensor,
    r: torch.Tensor,
    beta: torch.Tensor,
    h_target: float | torch.Tensor = TARGET_ALTITUDE_M,
    v_target: float | torch.Tensor = TARGET_AIRSPEED_MS,
) -> torch.Tensor:
    """Нормализация 9-компонентного наблюдения для простой среды горизонтального полёта (СИ, рад)."""
    pi = math.pi
    return torch.stack(
        [
            ((h - h_target) / ALT_SCALE).clamp(-2.0, 2.0),
            ((ias - v_target) / SPD_SCALE).clamp(-5.0, 5.0),
            (vz / VZ_SCALE).clamp(-2.0, 2.0),
            phi.clamp(-pi, pi),
            theta.clamp(-pi / 2, pi / 2),
            p.clamp(-2.0, 2.0),
            q.clamp(-2.0, 2.0),
            r.clamp(-2.0, 2.0),
            beta,
        ],
        dim=-1,
    )


@dataclass
class FlightEnvConfig:
    num_envs: int = 2048
    max_episode_steps: int = 1000          # 20 с при 50 Гц
    target_altitude: float = TARGET_ALTITUDE_M
    target_airspeed: float = TARGET_AIRSPEED_MS
    randomize_targets: bool = False
    target_alt_range: float = 100.0
    target_spd_range: float = 5.0

    obs_noise_level: float = 0.015
    obs_bias_level: float = 0.005

    crash_altitude: float = 50.0
    max_roll_deg: float = 65.0
    max_pitch_deg: float = 50.0
    stall_airspeed: float = 30.0
    overspeed_airspeed: float = 100.0

    w_alt: float = 1.0
    w_attitude: float = 2.0
    w_beta: float = 3.0
    w_rates: float = 0.3
    w_smooth: float = 0.1
    survival_bonus: float = 1.0
    terminal_penalty: float = 50.0

    device: Optional[str] = None


class FlightEnv(_VectorEnvBase):
    """Простая векторизованная среда горизонтального полёта (все тензоры на `self.device`)."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        cfg: Optional[FlightEnvConfig] = None,
        dyn_cfg: Optional[DynamicsConfig] = None,
        aircraft: Optional[AircraftParams] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else FlightEnvConfig()
        if self.cfg.device is not None:
            self.device = torch.device(self.cfg.device)
        else:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        self.num_envs = self.cfg.num_envs
        n, dev = self.num_envs, self.device

        self.dyn = BatchedFlightDynamics(n, dev, cfg=dyn_cfg, aircraft=aircraft, seed=seed)
        self.dt = self.dyn.dt

        self.obs_dim, self.act_dim = OBS_DIM, ACT_DIM
        if spaces is not None:
            self.single_observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)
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

        f32 = torch.float32
        self.h_target = torch.full((n,), self.cfg.target_altitude, device=dev, dtype=f32)
        self.v_target = torch.full((n,), self.cfg.target_airspeed, device=dev, dtype=f32)
        self.step_count = torch.zeros(n, device=dev, dtype=torch.long)
        self.ep_return = torch.zeros(n, device=dev, dtype=f32)
        self.prev_action = torch.zeros(n, ACT_DIM, device=dev, dtype=f32)
        self.sensor_bias = torch.zeros(n, OBS_DIM, device=dev, dtype=f32)
        self.noise_scale = torch.tensor(OBS_NOISE_SCALE, device=dev, dtype=f32)

        self._reset_idx(torch.arange(n, device=dev))

    @torch.no_grad()
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        if seed is not None:
            self.dyn.seed(seed)
        self._reset_idx(torch.arange(self.num_envs, device=self.device))
        obs = self._compute_observation(self.dyn.telemetry())
        return obs, {}

    @torch.no_grad()
    def step(
        self, actions
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        a = torch.as_tensor(actions, dtype=torch.float32, device=self.device).clamp(-1.0, 1.0)

        self.dyn.step(a)
        self.step_count += 1
        tel = self.dyn.telemetry()

        reward = self._compute_reward(tel, a)
        terminated = self._check_termination(tel)
        truncated = (self.step_count >= self.cfg.max_episode_steps) & ~terminated
        reward = reward - self.cfg.terminal_penalty * terminated.to(torch.float32)

        self.ep_return += reward
        self.prev_action.copy_(a)

        obs = self._compute_observation(tel)
        done = terminated | truncated

        info: Dict[str, Any] = {
            "final_observation": obs,
            "done": done,
            "time_limit": truncated,
            "alt_error": tel["h"] - self.h_target,
        }

        if bool(done.any()):
            ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
            info["episode_return"] = self.ep_return[ids].clone()
            info["episode_length"] = self.step_count[ids].clone()
            info["episode_ids"] = ids
            self._reset_idx(ids)
            obs = self._compute_observation(self.dyn.telemetry())
        else:
            empty = torch.empty(0, device=self.device)
            info["episode_return"] = empty
            info["episode_length"] = empty.long()
            info["episode_ids"] = empty.long()

        return obs, reward, terminated, truncated, info

    def close(self, **kwargs) -> None:
        self.closed = True

    def _compute_observation(self, tel: Dict[str, torch.Tensor]) -> torch.Tensor:
        clean = build_observation(
            tel["h"], tel["ias"], tel["vz"], tel["phi"], tel["theta"],
            tel["p"], tel["q"], tel["r"], tel["beta"],
            self.h_target, self.v_target,
        )
        c = self.cfg
        noise = self.dyn.randn(clean.shape) * (c.obs_noise_level * self.noise_scale)
        return clean + noise + self.sensor_bias

    def _compute_reward(self, tel: Dict[str, torch.Tensor], action: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        alt_err = tel["h"] - self.h_target
        phi, theta, beta = tel["phi"], tel["theta"], tel["beta"]
        p, q, r = tel["p"], tel["q"], tel["r"]
        d_act = action - self.prev_action
        return (
            -c.w_alt * (alt_err / ALT_SCALE) ** 2
            - c.w_attitude * (phi ** 2 + theta ** 2)
            - c.w_beta * beta ** 2
            - c.w_rates * (p ** 2 + q ** 2 + r ** 2)
            - c.w_smooth * (d_act ** 2).sum(dim=-1)
            + c.survival_bonus
        )

    def _check_termination(self, tel: Dict[str, torch.Tensor]) -> torch.Tensor:
        c = self.cfg
        crash = tel["h"] < c.crash_altitude
        structural = (tel["phi"].abs() > c.max_roll_deg * DEG) | (tel["theta"].abs() > c.max_pitch_deg * DEG)
        stall = tel["ias"] < c.stall_airspeed
        overspeed = tel["ias"] > c.overspeed_airspeed
        return crash | structural | stall | overspeed | tel["diverged"]

    @torch.no_grad()
    def _reset_idx(self, ids: torch.Tensor) -> None:
        n = int(ids.numel())
        if n == 0:
            return
        c = self.cfg
        if c.randomize_targets:
            self.h_target[ids] = c.target_altitude + self.dyn.uniform((n,), -c.target_alt_range, c.target_alt_range)
            self.v_target[ids] = c.target_airspeed + self.dyn.uniform((n,), -c.target_spd_range, c.target_spd_range)
        else:
            self.h_target[ids] = c.target_altitude
            self.v_target[ids] = c.target_airspeed

        self.dyn.reset(ids, h_center=self.h_target[ids], ias_center=self.v_target[ids])
        self.prev_action[ids] = self.dyn.current_action()[ids]
        self.step_count[ids] = 0
        self.ep_return[ids] = 0.0
        self.sensor_bias[ids] = (
            self.dyn.randn((n, OBS_DIM)) * (c.obs_bias_level * self.dyn.dr_scale) * self.noise_scale
        )


# Дымовой тест среды и замер пропускной способности GPU: `python -m autopilot.sim.flight_env`
if __name__ == "__main__":
    env = FlightEnv(FlightEnvConfig(num_envs=2048), seed=0)
    obs, _ = env.reset(seed=0)
    print(f"device={env.device}  obs={tuple(obs.shape)}  finite={bool(torch.isfinite(obs).all())}")

    hold = env.dyn.current_action().clone()
    ep_len, ep_ret = [], []
    t0 = time.time()
    steps = 500
    for _ in range(steps):
        obs, rew, term, trunc, info = env.step(hold)
        if info["episode_length"].numel():
            ep_len.append(info["episode_length"].float())
            ep_ret.append(info["episode_return"])
    if env.device.type == "cuda":
        torch.cuda.synchronize()
    dt_wall = time.time() - t0
    if ep_len:
        print(f"open-loop trim hold: {torch.cat(ep_len).mean().item():.0f} mean steps before termination "
              f"({int(torch.cat(ep_len).numel())} episodes ended)")
    else:
        print(f"open-loop trim hold: no terminations in {steps} steps")
    print(f"throughput: {steps * env.num_envs / dt_wall:,.0f} env-steps/s")

    obs, _ = env.reset()
    lens = []
    for _ in range(300):
        act = torch.empty(env.num_envs, ACT_DIM, device=env.device).uniform_(-1, 1)
        obs, rew, term, trunc, info = env.step(act)
        if info["episode_length"].numel():
            lens.append(info["episode_length"].float())
    if lens:
        print(f"random policy: mean episode length {torch.cat(lens).mean().item():.1f} steps")
    print(f"reward range: [{rew.min().item():.2f}, {rew.max().item():.2f}]  obs finite={bool(torch.isfinite(obs).all())}")
    if env.device.type == "cuda":
        print(f"peak VRAM: {torch.cuda.max_memory_allocated() / 1e6:.1f} MB")
