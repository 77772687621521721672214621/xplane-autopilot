#!/usr/bin/env python3
"""
probe_speed_loop.py
===================
Проверка гипотезы «систематическая ошибка по IAS — структурная»: у политики нет
интеграла ошибки скорости в наблюдениях, а канал газа медленный (tau = 0.5 с).

Меряем НЕ переобучением, а обёрткой поверх готового чекпойнта:
    a[газ]    += kp * (-spd_err) + ki * (-I_spd)
    a[руль н] += -kbeta * beta
и смотрим `success` на сценариях этапов 5/6/7 тем же критерием, что и eval
(удержание допуска 32 шага, читаем `env._ep_ok`).

Если ни одна точка сетки не поднимает success — гипотеза неверна, и лечить надо
не интеграл, а время/сценарии. Если поднимает — интеграл надо вшивать в obs (B2).

Только чтение состояния и арифметика: чекпойнт и среда не меняются.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autopilot.check import configure_fp32_eager                        # noqa: E402
from autopilot.rl.evaluate import GOAL_SUITES                           # noqa: E402
from autopilot.rl.policy import ActorCriticNet                          # noqa: E402
from autopilot.sim.goal_env import GoalEnvConfig, GoalFlightEnv         # noqa: E402

#: Индексы в наблюдении (см. `build_goal_observation`): 2 — ошибка IAS, 9 — скольжение,
#: 17 — маска оси скорости.
O_SPD, O_BETA, O_MSPD = 2, 9, 18


@torch.no_grad()
def run(policy, env, goals, stage, per, seed, kp, ki, kbeta, kp_alt=0.0):
    """Один прогон сценариев этапа; возвращает (success, удар, средняя |dV|)."""
    g = len(goals)
    dev = env.device
    alt = torch.cat([torch.full((per,), float(a), device=dev) for a, _, _ in goals])
    spd = torch.cat([torch.full((per,), float(b), device=dev) for _, b, _ in goals])
    hdg = torch.cat([torch.full((per,), float(c), device=dev) for _, _, c in goals])
    st = torch.full((alt.shape[0],), int(stage), device=dev, dtype=torch.long)
    obs = env.reset_with_deltas(alt, spd, hdg, seed=seed, perturbed=False, stage=st)
    integ = torch.zeros_like(alt)
    ok = torch.zeros_like(alt)
    crash = torch.zeros_like(alt)
    dv_sum = torch.zeros_like(alt)
    dv_n = torch.zeros_like(alt)
    live = torch.ones_like(alt)
    steps = int(env.cfg.max_episode_steps)
    for _ in range(steps + 2):
        a = policy.get_deterministic_action(obs).clone()
        spd_err = obs[:, O_SPD] * 10.0                      # м/с (уже с маской)
        integ = (integ + (-spd_err) * env.dt) * (spd_err.abs() > 1e-6).float()
        a[:, 3] = (a[:, 3] + kp * (-spd_err) + ki * integ).clamp(-1.0, 1.0)
        if kbeta:
            a[:, 2] = (a[:, 2] - kbeta * obs[:, O_BETA]).clamp(-1.0, 1.0)
        obs, _, _, _, _ = env.step(a)
        done = env.step_count == 0
        live_n = live * (~done).float()
        tail = live_n * (env.step_count >= steps - 128).float()
        dv_sum += spd_err.abs() * tail
        dv_n += tail
        new = done & (live > 0.5)
        ok = torch.where(new, env._ep_ok, ok)
        crash = torch.where(new, env._ep_term.to(alt.dtype), crash)
        live = torch.where(done, torch.zeros_like(live), live)
        if int((live < 0.5).sum().item()) == int(live.numel()):
            break
    return float(ok.mean().item()), float(crash.mean().item()), float((dv_sum / dv_n.clamp_min(1.0)).mean().item())


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Замер обёртки-трима поверх goal-политики.")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--stages", type=int, nargs="*", default=[5, 6, 7])
    ap.add_argument("--per", type=int, default=48)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default=None)
    ap.add_argument("--grid", default="0,0,0;0.1,0,0;0.2,0,0;0.1,0.02,0;0.1,0.02,0.5")
    args = ap.parse_args(argv)

    configure_fp32_eager()
    dev = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    policy = ActorCriticNet.from_checkpoint(args.checkpoint, dev)
    policy.eval()
    base = env = None
    print(f"[probe] {args.checkpoint} | этапы {args.stages} | {args.per} сред/сценарий")
    for spec in args.grid.split(";"):
        kp, ki, kb = (float(x) for x in spec.split(","))
        row = []
        for stage in args.stages:
            goals = GOAL_SUITES[stage]
            n = args.per * len(goals)
            if base is None or env.num_envs != n:
                if env is not None:
                    env.close()
                base = GoalEnvConfig(num_envs=n, device=str(dev))
                env = GoalFlightEnv(cfg=base, seed=7919)
            succ, crash, dv = run(policy, env, goals, stage, args.per, args.seed, kp, ki, kb)
            row.append(f"s{stage} {succ:.3f} (crash {crash:.2f}, |dV| {dv:.2f})")
        print(f"  kp={kp:<4} ki={ki:<5} kbeta={kb:<4} | " + " | ".join(row), flush=True)
    if env is not None:
        env.close()


if __name__ == "__main__":
    main()
