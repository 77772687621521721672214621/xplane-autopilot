"""
ppo_update.py
=============
Один полный шаг оптимизации PPO по собранному батчу с корректным взвешиванием метрик.

Вход `batch`: obs [B, D], raw_action [B, A] (до tanh), logp [B], adv [B], ret [B], value [B].
Выход: усреднённые по всем сэмплам мини-батчей потери, энтропия, KL (оценщик k3), clipfrac,
норма градиента до клиппинга, explained_var и число шагов оптимизатора.
"""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn

from .metrics import MetricAccumulator, should_stop_kl


def ppo_update(policy: nn.Module, optimizer: torch.optim.Optimizer, batch: Dict[str, torch.Tensor], hp: Any) -> Dict[str, float]:
    obs, raw, old_logp = batch["obs"], batch["raw_action"], batch["logp"]
    adv, ret, old_val = batch["adv"], batch["ret"], batch["value"]
    B = obs.shape[0]
    mb = max(1, min(int(hp.minibatch_size), B))

    var_y = ret.var()
    explained_var = float(1.0 - (ret - old_val).var() / (var_y + 1e-8))

    acc = MetricAccumulator()
    n_opt, epochs_run, stopped, epoch_kl = 0, 0, False, 0.0
    policy.train()
    for _ in range(int(hp.epochs)):
        perm = torch.randperm(B, device=obs.device)
        epoch_acc = MetricAccumulator()
        for start in range(0, B - mb + 1, mb):
            idx = perm[start:start + mb]
            _, new_logp, entropy, new_val, _ = policy.get_action_and_value(obs[idx], raw[idx])
            log_ratio = new_logp - old_logp[idx]
            ratio = log_ratio.exp()
            with torch.no_grad():
                kl = ((ratio - 1.0) - log_ratio).mean()                     # k3-оценщик приближённого KL
                clipfrac = ((ratio - 1.0).abs() > hp.clip_coef).float().mean()
            mb_adv = adv[idx]
            mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
            pg_loss = torch.max(-mb_adv * ratio, -mb_adv * ratio.clamp(1.0 - hp.clip_coef, 1.0 + hp.clip_coef)).mean()
            v_loss = 0.5 * ((new_val - ret[idx]) ** 2).mean()
            ent = entropy.mean()
            loss = pg_loss - hp.ent_coef * ent + hp.vf_coef * v_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(policy.parameters(), hp.max_grad_norm)
            optimizer.step()

            w = float(idx.numel())
            acc.add({"pg_loss": pg_loss.detach(), "value_loss": v_loss.detach(), "entropy": ent.detach(),
                     "approx_kl": kl, "clipfrac": clipfrac, "grad_norm": grad_norm.detach(), "loss": loss.detach()}, w)
            epoch_acc.add({"approx_kl": kl}, w)
            n_opt += 1
        epochs_run += 1
        epoch_kl = epoch_acc.mean().get("approx_kl", 0.0)
        if should_stop_kl(epoch_kl, float(hp.target_kl)):
            stopped = True
            break

    out = acc.mean()
    out.update(explained_var=explained_var, optimizer_updates=float(n_opt), epochs_run=float(epochs_run),
               kl_early_stop=float(stopped), epoch_kl_last=float(epoch_kl))
    return out
