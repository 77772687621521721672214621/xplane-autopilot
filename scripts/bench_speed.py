#!/usr/bin/env python3
"""
bench_speed.py
==============
Замер скорости PPO-пайплайна с разделением по фазам: где реально уходит время.

    rollout — T шагов (policy.get_action_and_value + env.step + копии в буферы)
    update  — ppo_update по батчу T*N (4 эпохи, с anchor-KL как в тренере)
    eval    — evaluate_stages на eval_env

Печатает ms на апдейт и эквивалентный sps по каждой фазе, а также итоговый sps
апдейта (rollout + update) — именно эту цифру показывает тренер в metrics.jsonl.

Примеры:
    python scripts/bench_speed.py --sweep          # сравнить типовые конфигурации
    python scripts/bench_speed.py --num-envs 32768 --num-steps 32 --minibatch-size 65536
    python scripts/bench_speed.py --sweep --eval   # плюс стоимость eval
"""

from __future__ import annotations

import argparse
import sys
import time
import types
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autopilot.rl.policy import ActorCriticNet          # noqa: E402
from autopilot.rl.ppo_update import ppo_update         # noqa: E402
from autopilot.sim.goal_env import GOAL_OBS_DIM, GoalEnvConfig, GoalFlightEnv  # noqa: E402

# Конфигурации для --sweep: (num_envs, num_steps, minibatch_size, комментарий)
SWEEP: Tuple[Tuple[int, int, int, str], ...] = (
    (2048, 64, 16384, "p100_standard / прежний stage6"),
    (8192, 64, 32768, "p100_fast"),
    (16384, 64, 65536, "16k сред"),
    (32768, 32, 65536, "p100_speed / p100_extreme"),
    (32768, 64, 65536, "32k сред, rollout 64"),
)


def _hp(epochs: int, minibatch_size: int, anchor_kl_coef: float,
        entropy_mode: str = "mc", ppo_autocast: bool = False) -> types.SimpleNamespace:
    """Гиперпараметры в том же виде, в котором их читает ppo_update."""
    return types.SimpleNamespace(
        minibatch_size=minibatch_size, epochs=epochs, clip_coef=0.2, ent_coef=0.005, vf_coef=0.5,
        max_grad_norm=0.5, target_kl=0.03, anchor_kl_coef=anchor_kl_coef, entropy_mode=entropy_mode,
        ppo_autocast=ppo_autocast,
    )


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize()


def _timed(fn, dev: torch.device, repeats: int) -> float:
    """Среднее время fn() по `repeats` запускам, с синхронизацией GPU."""
    fn()                                 # прогрев (CUDAGraph, автозагрузка ядер)
    _sync(dev)
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    _sync(dev)
    return (time.perf_counter() - t0) / repeats


def _build(envs: int, steps: int, seed: int, dev: torch.device, hidden: Sequence[int]):
    """Среда + политика + предвыделенные буферы rollout (как в Trainer.run)."""
    env = GoalFlightEnv(cfg=GoalEnvConfig(num_envs=envs, device=str(dev), stage=5,
                                          action_delay_steps=3), seed=seed)
    # Тот же режим, что у тренера на GPU: буферы эпизодов без clone на каждом шаге.
    env.defer_episode_info = True
    policy = ActorCriticNet(GOAL_OBS_DIM, 4, tuple(hidden)).to(dev)
    obs, _ = env.reset(seed=seed)
    buf = {
        "obs": torch.zeros(steps, envs, GOAL_OBS_DIM, device=dev),
        "raw": torch.zeros(steps, envs, 4, device=dev),
        "logp": torch.zeros(steps, envs, device=dev),
        "val": torch.zeros(steps, envs, device=dev),
        "rew": torch.zeros(steps, envs, device=dev),
        "done": torch.zeros(steps, envs, device=dev),
        "ret": torch.zeros(steps, envs, device=dev),
        "final": torch.zeros(steps, envs, GOAL_OBS_DIM, device=dev),
        "trunc": torch.zeros(steps, envs, device=dev),
        "ret_acc": torch.zeros(envs, device=dev),
        "term_step": torch.empty(21, device=dev),
        "term_sums": torch.zeros(21, device=dev),
    }
    return env, policy, obs, buf


def bench_config(envs: int, steps: int, minibatch: int, epochs: int, repeats: int,
                 anchor_kl_coef: float, dev: torch.device, hidden: Sequence[int],
                 do_eval: bool, eval_envs: int, entropy_mode: str = "mc",
                 ppo_autocast: bool = False) -> Dict[str, float]:
    """Замер rollout/update для одной конфигурации; возвращает словарь метрик."""
    env, policy, obs, buf = _build(envs, steps, 1, dev, hidden)
    batch = steps * envs
    mb = max(1, min(minibatch, batch))
    state = {"obs": obs}

    def rollout() -> None:
        policy.eval()
        ret_acc = buf["ret_acc"]
        ret_acc.zero_()
        with torch.inference_mode():
            for t in range(steps):
                cur = state["obs"]
                buf["obs"][t].copy_(cur)
                action, logp, _, value, raw = policy.get_action_and_value(cur)
                buf["raw"][t].copy_(raw)
                buf["logp"][t].copy_(logp)
                buf["val"][t].copy_(value)
                nxt, rew, _, _, info = env.step(action)
                state["obs"] = nxt
                done = info["done"]
                buf["rew"][t].copy_(rew)
                buf["done"][t].copy_(done)
                ret_acc.mul_(0.998).add_(rew)
                buf["ret"][t].copy_(ret_acc)
                ret_acc.masked_fill_(done, 0.0)
                rt = info.get("reward_terms")           # 21 слагаемое — тот же stack, что в тренере
                if rt:
                    torch.stack([rt[k] for k in rt], out=buf["term_step"])
                    buf["term_sums"].add_(buf["term_step"])
                buf["final"][t].copy_(info["final_observation"])
                buf["trunc"][t].copy_(info["time_limit"])

    t_rollout = _timed(rollout, dev, repeats)

    anchor = ActorCriticNet(GOAL_OBS_DIM, 4, tuple(hidden)).to(dev)
    anchor.eval()
    opt = torch.optim.Adam(policy.parameters(), lr=1e-3, eps=1e-8)
    flat_obs = buf["obs"].reshape(-1, GOAL_OBS_DIM)
    flat_raw = buf["raw"].reshape(-1, 4)
    with torch.no_grad():
        _, logp, _, val, _ = policy.get_action_and_value(flat_obs, flat_raw)
    batch_dict = {
        "obs": flat_obs, "raw_action": flat_raw, "logp": logp,
        "adv": torch.randn(batch, device=dev), "ret": torch.randn(batch, device=dev), "value": val,
    }
    hp = _hp(epochs, mb, anchor_kl_coef, entropy_mode, ppo_autocast)
    t_update = _timed(lambda: ppo_update(policy, opt, batch_dict, hp, anchor_policy=anchor),
                      dev, repeats)

    out: Dict[str, float] = {
        "num_envs": envs, "num_steps": steps, "minibatch": mb, "batch": batch, "epochs": epochs,
        "rollout_ms": t_rollout * 1e3, "update_ms": t_update * 1e3,
        "total_ms": (t_rollout + t_update) * 1e3,
        "rollout_sps": batch / t_rollout, "update_sps": batch / t_update,
        "sps": batch / (t_rollout + t_update),
    }

    if do_eval:
        from autopilot.rl.evaluate import evaluate_stages
        eval_env = GoalFlightEnv(cfg=GoalEnvConfig(num_envs=eval_envs, device=str(dev)), seed=2)
        t_eval = _timed(lambda: evaluate_stages(policy, eval_env, [1, 2, 3, 4, 5], seed=1234),
                        dev, 1)
        out["eval_ms"] = t_eval * 1e3
        # wall-clock с учётом eval каждые 20 апдейтов
        out["wall_sps_with_eval"] = batch * 20 / (t_eval + 20 * (t_rollout + t_update))

    del env, policy, anchor, opt, buf, batch_dict
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out


def _print_row(r: Dict[str, float], note: str = "") -> None:
    print(f"{int(r['num_envs']):>7} {int(r['num_steps']):>4} {int(r['batch']):>10,} "
          f"{int(r['minibatch']):>7,} {r['rollout_ms']:>8.0f}ms {r['update_ms']:>8.0f}ms "
          f"{r['total_ms']:>8.0f}ms {r['sps']:>10,.0f}  {note}", flush=True)
    if "eval_ms" in r:
        print(f"{'':>7} {'':>4} {'':>10} {'':>7} eval {r['eval_ms']:>6.0f}ms -> "
              f"wall-clock sps (eval каждые 20 апдейтов): {r['wall_sps_with_eval']:,.0f}",
              flush=True)


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Замер скорости PPO: rollout / update / eval.")
    ap.add_argument("--sweep", action="store_true", help="прогнать набор типовых конфигураций")
    ap.add_argument("--num-envs", type=int, default=32768)
    ap.add_argument("--num-steps", type=int, default=32)
    ap.add_argument("--minibatch-size", type=int, default=65536)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--hidden", default="256,256")
    ap.add_argument("--anchor-kl-coef", type=float, default=0.02,
                    help="0 = без якорной KL")
    ap.add_argument("--device", default="")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--eval", action="store_true", help="дополнительно замерить evaluate_stages")
    ap.add_argument("--eval-envs", type=int, default=256)
    ap.add_argument("--entropy-mode", default="mc", choices=("mc", "analytic"))
    ap.add_argument("--ppo-autocast", action="store_true", help="fp16-autocast для matmul апдейта")
    args = ap.parse_args(argv)

    dev = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    hidden = tuple(int(h) for h in str(args.hidden).split(",") if h.strip())
    print(f"device={dev} torch={torch.__version__} anchor_kl={args.anchor_kl_coef} "
          f"epochs={args.epochs} repeats={args.repeats}", flush=True)
    print(f"{'envs':>7} {'T':>4} {'batch':>10} {'mb':>7} {'rollout':>9} {'update':>9} "
          f"{'total':>9} {'sps':>10}  note", flush=True)

    configs = ([(e, s, mb, note) for e, s, mb, note in SWEEP] if args.sweep
               else [(args.num_envs, args.num_steps, args.minibatch_size, "")])
    for envs, steps, minibatch, note in configs:
        r = bench_config(envs, steps, minibatch, args.epochs, args.repeats, args.anchor_kl_coef,
                         dev, hidden, args.eval, args.eval_envs, args.entropy_mode, args.ppo_autocast)
        _print_row(r, note)


if __name__ == "__main__":
    main()
