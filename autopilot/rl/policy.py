"""
policy.py
=========
Actor-Critic с общим MLP-стволом и распределением **tanh-squashed Gaussian**:

    u ~ N(mean, std)            ненормированный сэмпл до tanh ("raw action"), пишется в буфер PPO
    a = tanh(u)                 действие для среды, строго в (-1, 1)
    log pi(a|s) = log N(u; mean, std) - sum_i log(1 - tanh(u_i)^2)

Якобиан вычисляется через численно устойчивое тождество:
    log(1 - tanh(u)^2) = 2 * (log 2 - u - softplus(-2u)),
чтобы не получать -inf в float32 на насыщенных краях |a| -> 1.
Энтропия оценивается несмещённо по свежему репараметризованному сэмплу u_s ~ N(mean, std).
Детерминированный инференс для eval: tanh(mean).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..sim.goal_env import ACT_DIM, GOAL_OBS_DIM, OBS_SPEC_VERSION
from ..sim.ils_env import ILS_OBS_DIM, ILS_OBS_SPEC_VERSION
from .state import ACTION_DIST, CKPT_VERSION, CheckpointError, check_meta

_LOG2 = math.log(2.0)
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


def log_one_minus_tanh_sq(u: torch.Tensor) -> torch.Tensor:
    """Устойчивый расчёт log(1 - tanh(u)^2) для любых значений u."""
    return 2.0 * (_LOG2 - u - F.softplus(-2.0 * u))


def _init_linear(layer: nn.Linear, gain: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


def _build_mlp(in_dim: int, hidden: Sequence[int]) -> Tuple[nn.Sequential, int]:
    layers = []
    last = in_dim
    for h in hidden:
        layers += [_init_linear(nn.Linear(last, h), math.sqrt(2.0)), nn.Tanh()]
        last = h
    return nn.Sequential(*layers), last


class ActorCriticNet(nn.Module):
    LOG_STD_MIN = -5.0
    LOG_STD_MAX = 1.0

    def __init__(self, obs_dim: int = GOAL_OBS_DIM, act_dim: int = ACT_DIM, hidden: Sequence[int] = (256, 256),
                 init_log_std: float = -1.0, separate_vf: bool = False) -> None:
        super().__init__()
        self.obs_dim, self.act_dim = int(obs_dim), int(act_dim)
        self.hidden = tuple(int(h) for h in hidden)
        self.separate_vf = bool(separate_vf)
        if self.separate_vf:
            self.backbone, last = _build_mlp(self.obs_dim, self.hidden)
            self.critic_backbone, c_last = _build_mlp(self.obs_dim, self.hidden)
        else:
            self.backbone, last = _build_mlp(self.obs_dim, self.hidden)
            self.critic_backbone, c_last = self.backbone, last
        self.actor_mean = _init_linear(nn.Linear(last, self.act_dim), 0.01)
        self.critic = _init_linear(nn.Linear(c_last, 1), 1.0)
        self.log_std = nn.Parameter(torch.full((self.act_dim,), float(init_log_std)))

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Возвращает (mean до tanh, log_std, value) форм [B, A], [B, A], [B]."""
        feat = self.backbone(obs)
        c_feat = self.critic_backbone(obs) if self.separate_vf else feat
        mean = self.actor_mean(feat)
        value = self.critic(c_feat).squeeze(-1)
        log_std = self.log_std.clamp(self.LOG_STD_MIN, self.LOG_STD_MAX).expand_as(mean)
        return mean, log_std, value

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        c_feat = self.critic_backbone(obs) if self.separate_vf else self.backbone(obs)
        return self.critic(c_feat).squeeze(-1)

    def get_action_and_value(
        self, obs: torch.Tensor, raw_action: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Возвращает (action, log_prob, entropy, value, raw_action)."""
        mean, log_std, value = self.forward(obs)
        std = log_std.exp()
        if raw_action is None:
            raw_action = (mean + std * torch.randn_like(mean)).detach()
        log_gauss = -0.5 * ((raw_action - mean) / std) ** 2 - log_std - _HALF_LOG_2PI
        log_prob = (log_gauss - log_one_minus_tanh_sq(raw_action)).sum(-1)
        u_s = mean + std * torch.randn_like(mean)                       # свежий сэмпл для оценки энтропии с градиентом
        entropy = (0.5 + _HALF_LOG_2PI + log_std + log_one_minus_tanh_sq(u_s)).sum(-1)
        return torch.tanh(raw_action), log_prob, entropy, value, raw_action

    def actor_params(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """(mean, log_std) без головы критика — для якорной KL на мини-батче."""
        feat = self.backbone(obs)
        mean = self.actor_mean(feat)
        log_std = self.log_std.clamp(self.LOG_STD_MIN, self.LOG_STD_MAX).expand_as(mean)
        return mean, log_std

    def evaluate_actions(
        self, obs: torch.Tensor, raw_action: torch.Tensor, entropy_mode: str = "mc"
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """log π(a|s), энтропия и V(s) за ОДИН проход по стволу (для ppo_update).

        Возвращает (log_prob, entropy, value, mean, log_std).

        `entropy_mode`:
          * "mc" — Монте-Карло оценка энтропии tanh-сжатой гауссианы: сэмпл u_s ~ N(mean, std)
            и член log(1 - tanh²u). Именно tanh-якобиан делает энтропию НЕмонотонной по
            log_std: при насыщении tanh она падает, поэтому бонус за энтропию не разгоняет
            sigma бесконечно. Замер: на P100 этот путь стоит ~1% времени апдейта.
          * "analytic" — sum(log_std), то есть энтропия гауссианы ДО tanh. Дешевле на ~1%,
            но у неё нет ограничителя: с положительным ent_coef log_std растёт линейно
            по апдейтам (наблюдали -3.97 → -2.52 за 130 апдейтов, std 0.42 → 0.55), и на
            длинном прогоне политика становится слишком шумной. Только для экспериментов.
        """
        mean, log_std, value = self.forward(obs)
        std = log_std.exp()
        log_gauss = -0.5 * ((raw_action - mean) / std) ** 2 - log_std - _HALF_LOG_2PI
        log_prob = (log_gauss - log_one_minus_tanh_sq(raw_action)).sum(-1)
        if entropy_mode == "analytic":
            entropy = log_std.sum(-1)
        else:
            u_s = mean + std * torch.randn_like(mean)
            entropy = (0.5 + _HALF_LOG_2PI + log_std + log_one_minus_tanh_sq(u_s)).sum(-1)
        return log_prob, entropy, value, mean, log_std

    @torch.no_grad()
    def get_deterministic_action(self, obs) -> torch.Tensor:
        """Детерминированное действие tanh(mean) для оценки качества политики."""
        p = next(self.parameters())
        obs = torch.as_tensor(obs, dtype=torch.float32, device=p.device)
        squeeze = obs.dim() == 1
        if squeeze:
            obs = obs.unsqueeze(0)
        mean, _, _ = self.forward(obs)
        act = torch.tanh(mean)
        return act.squeeze(0) if squeeze else act

    def config(self) -> Dict:
        cfg: Dict = {"obs_dim": self.obs_dim, "act_dim": self.act_dim, "hidden": list(self.hidden)}
        if self.separate_vf:
            cfg["separate_vf"] = True
        return cfg

    def checkpoint_meta(self, obs_spec_version: Optional[int] = None) -> Dict:
        spec = OBS_SPEC_VERSION if obs_spec_version is None else int(obs_spec_version)
        return {"ckpt_version": CKPT_VERSION, "obs_dim": self.obs_dim, "obs_spec_version": spec,
                "action_dist": ACTION_DIST, "policy_config": self.config()}

    @classmethod
    def from_checkpoint(cls, path: str, device: Optional[torch.device] = None) -> "ActorCriticNet":
        """Загружает чекпоинт (полный или только веса), проверяя совместимость формата."""
        device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        ck = torch.load(path, map_location=device, weights_only=False)
        exp_dim, exp_spec = (
            (ILS_OBS_DIM, ILS_OBS_SPEC_VERSION) if ck.get("obs_dim") == ILS_OBS_DIM
            else (GOAL_OBS_DIM, OBS_SPEC_VERSION)
        )
        check_meta(ck, exp_dim, exp_spec)
        net = cls(**ck["policy_config"]).to(device)
        net.load_state_dict(ck["model"])
        net.eval()
        return net
