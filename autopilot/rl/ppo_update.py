"""
ppo_update.py
=============
Один полный шаг оптимизации PPO по собранному батчу с корректным взвешиванием метрик.

Вход `batch`: obs [B, D], raw_action [B, A] (до tanh), logp [B], adv [B], ret [B], value [B].
Выход: усреднённые по всем сэмплам мини-батчей потери, энтропия, KL (оценщик k3), clipfrac,
норма градиента до клиппинга, explained_var, KL до якорной политики (`anchor_kl`, если включён)
и число шагов оптимизатора.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from .metrics import MetricAccumulator, should_stop_kl


def _gaussian_kl(mean_a: torch.Tensor, log_std_a: torch.Tensor,
                 mean_b: torch.Tensor, log_std_b: torch.Tensor) -> torch.Tensor:
    """KL(A || B) для диагональных гауссовых распределений (якорь A -> текущая политика B)."""
    var_a = (2.0 * log_std_a).exp()
    var_b = (2.0 * log_std_b).exp()
    return ((log_std_b - log_std_a) + (var_a + (mean_a - mean_b) ** 2) / (2.0 * var_b) - 0.5).sum(dim=-1)


def ppo_update(
    policy: nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: Dict[str, torch.Tensor],
    hp: Any,
    anchor_policy: Optional[nn.Module] = None,
    stage: int = 1,
) -> Dict[str, float]:
    obs, raw, old_logp = batch["obs"], batch["raw_action"], batch["logp"]
    adv, ret, old_val = batch["adv"], batch["ret"], batch["value"]
    B = obs.shape[0]
    mb = max(1, min(int(hp.minibatch_size), B))
    entropy_mode = str(getattr(hp, "entropy_mode", "mc") or "mc")

    var_y = ret.var()
    explained_var = float(1.0 - (ret - old_val).var() / (var_y + 1e-8))

    acc = MetricAccumulator()
    n_opt, epochs_run, stopped, epoch_kl = 0, 0, False, 0.0
    policy.train()
    anchor_coef = float(getattr(hp, "anchor_kl_coef", 0.0) or 0.0)
    use_anchor = anchor_policy is not None and anchor_coef > 0.0
    # fp16 только для matmul: параметры и все потери остаются во float32, поэтому
    # GradScaler не нужен, а на P100 (нет tensor cores, но fp16 FMA идёт вдвое быстрее
    # fp32) это заметно ускоряет апдейт. Экспериментально, по умолчанию выключено.
    autocast = bool(getattr(hp, "ppo_autocast", False)) and obs.is_cuda
    for _ in range(int(hp.epochs)):
        # Перемешиваем весь батч один раз за эпоху: мини-батчи затем режутся срезами
        # (views), и на каждый шаг оптимизатора не приходится 6 fancy-index копий.
        perm = torch.randperm(B, device=obs.device)
        obs_p, raw_p, logp_p = obs[perm], raw[perm], old_logp[perm]
        adv_p, ret_p = adv[perm], ret[perm]
        epoch_acc = MetricAccumulator()
        for start in range(0, B - mb + 1, mb):
            o = obs_p[start:start + mb]
            # Один проход по стволу: и log π, и энтропия, и V(s)
            if autocast:
                with torch.autocast("cuda", dtype=torch.float16):
                    new_logp, entropy, new_val, mean_cur, log_std_cur = policy.evaluate_actions(
                        o, raw_p[start:start + mb], entropy_mode)
                # Потери и KL считаем во float32: fp16 хватает только на matmul.
                new_logp, entropy, new_val = new_logp.float(), entropy.float(), new_val.float()
                mean_cur, log_std_cur = mean_cur.float(), log_std_cur.float()
            else:
                new_logp, entropy, new_val, mean_cur, log_std_cur = policy.evaluate_actions(
                    o, raw_p[start:start + mb], entropy_mode)
            log_ratio = new_logp - logp_p[start:start + mb]
            ratio = log_ratio.exp()
            with torch.no_grad():
                kl = ((ratio - 1.0) - log_ratio).mean()                     # k3-оценщик приближённого KL
                clipfrac = ((ratio - 1.0).abs() > hp.clip_coef).float().mean()
            mb_adv = adv_p[start:start + mb]
            mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
            pg_loss = torch.max(-mb_adv * ratio, -mb_adv * ratio.clamp(1.0 - hp.clip_coef, 1.0 + hp.clip_coef)).mean()
            v_loss = 0.5 * ((new_val - ret_p[start:start + mb]) ** 2).mean()
            ent = entropy.mean()
            loss = pg_loss - hp.ent_coef * ent + hp.vf_coef * v_loss
            anc_kl_val = None
            if use_anchor:
                # Якорь считается только по актору: критик для KL не нужен.
                with torch.no_grad():
                    mean_anc, log_std_anc = anchor_policy.actor_params(o)
                # Якорь (доверительная область вокруг лучшей политики) действует на ВСЕ сэмплы:
                # маскировка по флагам осей цели (obs[18]/obs[19]) почти всегда давала 1.0 — эти
                # оси активны на большинстве этапов — и фактически отключала регуляризацию.
                anc_kl = _gaussian_kl(mean_anc, log_std_anc, mean_cur, log_std_cur).mean()
                loss = loss + anchor_coef * anc_kl
                anc_kl_val = anc_kl.detach()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(policy.parameters(), hp.max_grad_norm)
            optimizer.step()

            w = float(o.shape[0])
            mb_stats = {"pg_loss": pg_loss.detach(), "value_loss": v_loss.detach(), "entropy": ent.detach(),
                        "approx_kl": kl, "clipfrac": clipfrac, "grad_norm": grad_norm.detach(), "loss": loss.detach()}
            if anc_kl_val is not None:
                mb_stats["anchor_kl"] = anc_kl_val
            acc.add(mb_stats, w)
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
