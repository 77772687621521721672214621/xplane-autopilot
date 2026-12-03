#!/usr/bin/env python3
"""
diag_stage_gap.py
=================
Разложение разрыва между этапами curriculum по отдельным рычагам сложности.

Мотив: `score` этапа 6 упал до 0.30 против 0.48 на этапе 5, и по одному числу
невозможно понять, что именно виновато — сами сценарии (манёвр крупнее), жёсткость
допуска успеха (x0.8), уровень возмущений (DR/порывы x1.3, шум x1.25) или всё сразу.
Дообучать политику «в надежде» при этом бессмысленно: если потолок этапа физический,
никакая награда его не поднимет.

Что считается (по каждому конфигу рычагов):
  * `success` — доля эпизодов, где допуск удержан `success_hold_steps` подряд;
  * `crash` — доля аварий (терминальных исходов);
  * `reach 8/16/24/32` — до какой длины серии внутри допуска дотянул эпизод. Это
    решающая метрика: «20-28 из 32» значит «чуть не хватает стабильности» (лечится
    наградой), «5-10» значит «дело не в награде, а в физике/возмущениях»;
  * `in tol %` и `only X out` по осям — какая ось рвёт серию (высота / скорость / курс);
  * `|err|/tol` по последним 128 шагам — насколько глубоко внутри коридора живёт
    политика и какой оси не хватает точности.

Запуск:
    python scripts/diag_stage_gap.py --checkpoint stage_5_r9svf_best_0607.pt
    python scripts/diag_stage_gap.py --checkpoint ... --stages 6 7 --per 64
    python scripts/diag_stage_gap.py --checkpoint ... --json-out /tmp/gap.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autopilot.check import configure_fp32_eager                       # noqa: E402
from autopilot.rl.evaluate import GOAL_SUITES                          # noqa: E402
from autopilot.rl.policy import ActorCriticNet                         # noqa: E402
from autopilot.sim.dynamics import DEG                                 # noqa: E402
from autopilot.sim.goal_env import GoalEnvConfig, GoalFlightEnv, wrap_pi  # noqa: E402

#: Длины серий, которые печатаем (последняя = критерий успеха по умолчанию).
REACH_STEPS: Tuple[int, ...] = (8, 16, 24, 32)
#: Окно в конце эпизода для статистики «насколько глубоко внутри коридора».
TAIL_STEPS: int = 128


def _full(v: float, n: int, dev: torch.device) -> torch.Tensor:
    return torch.full((n,), float(v), device=dev, dtype=torch.float32)


@torch.no_grad()
def run_pass(
    policy: ActorCriticNet,
    base_cfg: GoalEnvConfig,
    goals: Sequence[Tuple[float, float, float]],
    stage: int,
    per: int,
    seed: int,
) -> Dict[str, object]:
    """Один прогон фиксированных сценариев в одной векторной среде.

    `stage` задаёт допуск/шум/DR через таблицы среды, поэтому один и тот же вызов с
    разными `base_cfg.stage_*_mult` изолирует вклад каждого рычага.
    """
    g = len(goals)
    total = per * g
    cfg = replace(base_cfg, num_envs=total)
    env = GoalFlightEnv(cfg=cfg, seed=7919)
    dev = env.device
    try:
        alt = torch.cat([_full(a, per, dev) for a, _, _ in goals])
        spd = torch.cat([_full(b, per, dev) for _, b, _ in goals])
        hdg = torch.cat([_full(c, per, dev) for _, _, c in goals])
        stage_t = torch.full((total,), int(stage), device=dev, dtype=torch.long)

        was_defer = env.defer_episode_info
        env.defer_episode_info = True          # буферы эпизодов читаем напрямую, без sync
        try:
            obs = env.reset_with_deltas(alt, spd, hdg, seed=seed, perturbed=False, stage=stage_t)
            steps = int(env.cfg.max_episode_steps)
            tol_a0, tol_s0, tol_h0 = float(cfg.tol_alt), float(cfg.tol_spd), float(cfg.tol_hdg_deg)
            zeros = torch.zeros(total, device=dev)
            ok = zeros.clone()
            crash = torch.zeros(total, dtype=torch.bool, device=dev)
            finished = torch.zeros(total, dtype=torch.bool, device=dev)
            streak_max = zeros.clone()
            cur = zeros.clone()
            live_n = zeros.clone()
            in_a, in_s, in_h = zeros.clone(), zeros.clone(), zeros.clone()
            only_a, only_s, only_h = zeros.clone(), zeros.clone(), zeros.clone()
            tail_a, tail_s, tail_h = zeros.clone(), zeros.clone(), zeros.clone()
            tail_n = zeros.clone()

            for _ in range(steps + 2):
                obs, _, _, _, _ = env.step(policy.get_deterministic_action(obs))
                # Авто-сброс внутри шага обнуляет step_count: это и есть признак `done`,
                # доступный без чтения info (defer_episode_info=True их не собирает).
                done = env.step_count == 0
                live = ~done & ~finished
                tel = env.dyn.telemetry()
                tol = env._tol_scale
                ea = (tel["h"] - env.h_t).abs()
                es = (tel["ias"] - env.v_t).abs()
                eh = wrap_pi(env.psi_t - tel["psi"]).abs() / DEG
                ina = ea < tol_a0 * tol
                ins = es < tol_s0 * tol
                inh = eh < tol_h0 * tol
                within = ina & ins & inh
                lf = live.to(torch.float32)
                cur = torch.where(live, torch.where(within, cur + 1.0, zeros), cur)
                streak_max = torch.maximum(streak_max, torch.where(live, cur, zeros))
                live_n += lf
                in_a += ina.to(torch.float32) * lf
                in_s += ins.to(torch.float32) * lf
                in_h += inh.to(torch.float32) * lf
                only_a += ((~ina) & ins & inh).to(torch.float32) * lf
                only_s += ((~ins) & ina & inh).to(torch.float32) * lf
                only_h += ((~inh) & ina & ins).to(torch.float32) * lf
                tm = lf * (env.step_count >= steps - TAIL_STEPS).to(torch.float32)
                tail_a += (ea / (tol_a0 * tol)) * tm
                tail_s += (es / (tol_s0 * tol)) * tm
                tail_h += (eh / (tol_h0 * tol)) * tm
                tail_n += tm
                new = done & ~finished
                ok = torch.where(new, env._ep_ok, ok)
                crash = crash | (new & env._ep_term)
                finished = finished | done
                if int(finished.sum().item()) == total:
                    break
        finally:
            env.defer_episode_info = was_defer
    finally:
        env.close()

    def block(t: torch.Tensor) -> torch.Tensor:      # [total] -> [g, per]
        return t.reshape(g, per)

    # Эпизод, дошедший до успеха, по определению набрал полную серию.
    full = float(max(REACH_STEPS))
    streak_final = torch.where(ok > 0.5, torch.full_like(streak_max, full), streak_max)
    denom = live_n.clamp_min(1.0)
    tail_d = tail_n.clamp_min(1.0)
    return {
        "success": float(ok.mean().item()),
        "crash": float(crash.to(torch.float32).mean().item()),
        "success_by_goal": block(ok).mean(dim=1).tolist(),
        "reach": {k: float((streak_final >= k).to(torch.float32).mean().item()) for k in REACH_STEPS},
        "in_tol": {
            "alt": float((in_a / denom).mean().item()),
            "spd": float((in_s / denom).mean().item()),
            "hdg": float((in_h / denom).mean().item()),
        },
        "only_out": {
            "alt": float((only_a / denom).mean().item()),
            "spd": float((only_s / denom).mean().item()),
            "hdg": float((only_h / denom).mean().item()),
        },
        "tail_ratio": {
            "alt": float((tail_a / tail_d).mean().item()),
            "spd": float((tail_s / tail_d).mean().item()),
            "hdg": float((tail_h / tail_d).mean().item()),
        },
    }


def build_configs(stages: Sequence[int]):
    """Набор прогонов: (подпись, этап, цели, tol_mult, dr_mult, noise_mult).

    Для каждого этапа сравниваем «как есть» с двумя усечёнными вариантами (только
    допуск / только возмущения) и, дополнительно, цели предыдущего этапа под текущими
    рычагами — это разделяет вклад сценариев, точности и возмущений.
    """
    out = []
    for s in stages:
        prev = max(1, s - 1)
        base = GOAL_SUITES[s]
        out.append((f"s{s} как есть", s, base, (None,), (None,), (None,)))
        out.append((f"s{s} только допуск x0.80", s, base, (0.80,), (1.0,), (1.0,)))
        out.append((f"s{s} только DR x1.30 / шум x1.25", s, base, (1.0,), (1.30,), (1.25,)))
        if s > 1:
            out.append((f"цели s{prev} / рычаги s{s}", s, GOAL_SUITES[prev], (0.80,), (1.30,), (1.25,)))
            out.append((f"цели s{prev} / рычаги s{prev}", prev, GOAL_SUITES[prev], (1.0,), (1.0,), (1.0,)))
        out.append((f"цели s{s} / рычаги s{prev}", s, base, (1.0,), (1.0,), (1.0,)))
    seen, uniq = set(), []
    for row in out:                     # дубли подписей схлопываем (s6 и s5-база)
        if row[0] not in seen:
            seen.add(row[0])
            uniq.append(row)
    return uniq


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Разложение разрыва сложности по этапам curriculum.")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--stages", type=int, nargs="*", default=[5, 6])
    ap.add_argument("--per", type=int, default=64, help="сред на сценарий")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default=None)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)

    configure_fp32_eager()
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    policy = ActorCriticNet.from_checkpoint(args.checkpoint, device)
    policy.eval()
    base_cfg = GoalEnvConfig(num_envs=1, device=str(device))
    num = len(base_cfg.stage_tol_mult)

    rows = []
    print(f"[diag] {args.checkpoint} | этапы {args.stages} | {args.per} сред на сценарий")
    for label, stage, goals, tol_m, dr_m, noise_m in build_configs(args.stages):
        # Таблицы этапов: `None` = взять реальную таблицу из конфига («как есть»),
        # иначе элемент 0 (сценарный/eval-сброс) = 1.0 и все этапы = заданный множитель.
        def _tab(values, real):
            return tuple(real) if values[0] is None else (1.0,) + tuple(values) * (num - 1)

        cfg = replace(
            base_cfg,
            stage_tol_mult=_tab(tol_m, base_cfg.stage_tol_mult),
            stage_dr_mult=_tab(dr_m, base_cfg.stage_dr_mult),
            stage_noise_mult=_tab(noise_m, base_cfg.stage_noise_mult),
        )
        m = run_pass(policy, cfg, goals, stage, args.per, args.seed)
        rows.append({"label": label, "stage": stage, "goals": list(goals), **m})
        r, it, oo, tr = m["reach"], m["in_tol"], m["only_out"], m["tail_ratio"]
        print(f"  {label:<28} succ {m['success']:.3f} | crash {m['crash']:.2f} | "
              f"reach 8/16/24/32 {r[8]:.2f}/{r[16]:.2f}/{r[24]:.2f}/{r[32]:.2f} | "
              f"in-tol a/s/h {it['alt']:.2f}/{it['spd']:.2f}/{it['hdg']:.2f} | "
              f"only-out a/s/h {oo['alt']:.2f}/{oo['spd']:.2f}/{oo['hdg']:.2f} | "
              f"|e|/tol a/s/h {tr['alt']:.2f}/{tr['spd']:.2f}/{tr['hdg']:.2f}")
        print(f"  {'':<28} по сценариям: " +
              " ".join(f"{g}:{v:.2f}" for g, v in zip(goals, m["success_by_goal"])))

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rows, indent=2, ensure_ascii=False))
        print(f"[diag] JSON -> {args.json_out}")


if __name__ == "__main__":
    main()
