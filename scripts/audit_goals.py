#!/usr/bin/env python3
"""
audit_goals.py
==============
Проверка целей curriculum и eval-наборов на **энергетическую выполнимость**.

Мотив: цель, до которой самолёт физически не успевает долететь за эпизод, не может
быть достигнута никакой политикой. Тогда `success` на этапе упирается в потолок,
`--advance-success` не срабатывает (curriculum стоит), а авто-тюнер весов наград
крутит веса, реагируя на симптом, а не на причину.

Что считается:
  * кривая избыточной мощности Ps(V) = (T_avail - D) * V на высоте трима;
  * максимальная скороподъёмность и максимальный набор высоты за эпизод;
  * требуемая энергия на манёвр (набор/снижение высоты + изменение кинетической);
  * запас по времени на набор/снижение и на разворот при крене 45 град;
  * вердикт по каждому сценарию `GOAL_SUITES` и доля невыполнимых целей в сэмплере
    `STAGE_TABLE` (magnitude = (0.2 + 0.8 * u) * max_abs).

Запуск:
    python scripts/audit_goals.py             # таблица по всем этапам
    python scripts/audit_goals.py --stage 5   # только один этап
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autopilot.rl.evaluate import GOAL_SUITES                                  # noqa: E402
from autopilot.sim.dynamics import (DEG, G, RHO0, BatchedFlightDynamics,       # noqa: E402
                                    DynamicsConfig)
from autopilot.sim.goal_env import (STAGE_TABLE, GoalEnvConfig, GoalFlightEnv)  # noqa: E402

#: Крен, который считаем верхней границей для оценки времени разворота.
TURN_BANK_DEG: float = 45.0
#: Скорости (IAS, м/с), по которым строим кривую избыточной мощности.
IAS_GRID: Tuple[float, ...] = (30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 65.0)
#: Запас по бюджету, при котором сценарий считается комфортным (не «на пределе»).
SAFE_MARGIN: float = 0.90


def _nominal_dyn(alt: float) -> BatchedFlightDynamics:
    """Номинальный самолёт без domain randomization и без ветра."""
    cfg = DynamicsConfig(init_alt_jitter_m=0.0, init_ias_jitter_ms=0.0,
                         wind_mean_max_ms=0.0, gust_sigma_max_ms=0.0)
    dyn = BatchedFlightDynamics(1, torch.device("cpu"), cfg=cfg, seed=0)
    dyn.dr_scale = 0.0
    return dyn


def excess_power_curve(alt: float) -> List[Tuple[float, float, float]]:
    """[(IAS, Ps Вт, ROC м/с)] на высоте `alt` при полном газе."""
    dyn = _nominal_dyn(alt)
    ac = dyn.ac
    sigma = float(dyn.sigma_from_alt(torch.tensor([alt]))[0])
    out: List[Tuple[float, float, float]] = []
    for ias in IAS_GRID:
        tas = ias / math.sqrt(sigma)
        qs = 0.5 * RHO0 * ias * ias * ac.S
        cl = ac.mass * G / qs
        drag = qs * (ac.CD0 + ac.k_induced * cl * cl)
        thrust = float(dyn._thrust_available(torch.tensor([tas]), torch.tensor([sigma]),
                                             {"thrust": torch.ones(1)})[0])
        ps = (thrust - drag) * tas
        out.append((ias, ps, ps / (ac.mass * G)))
    return out


def episode_seconds(max_episode_steps: int, decimation: int, dt: float) -> float:
    """Длительность эпизода в секундах по шагам политики."""
    return max_episode_steps * decimation * dt


def _budget_env() -> GoalFlightEnv:
    """Среда на CPU — источник истины о бюджете манёвра (`_goal_budget`).

    Аудит вызывает ровно тот код, которым тренировка клипует цели, поэтому таблица не может
    «разойтись» с реальностью (раньше здесь была независимая формула — и она врала).
    """
    return GoalFlightEnv(GoalEnvConfig(num_envs=2, device="cpu"), seed=0)


def maneuver_budget(env: GoalFlightEnv, dh: float, dv: float, dpsi_deg: float,
                    alt: float, ias0: float) -> Dict[str, float]:
    """(t_need, t_avail, e_need, e_avail) в СИ для одного манёвра."""
    one = lambda x: torch.tensor([float(x)], dtype=torch.float32)  # noqa: E731
    mass = env.dyn.ac.mass * env.dyn.prm["mass"][:1]
    t_need, t_avail, e_need, e_avail = env._goal_budget(
        one(dh), one(dv), one(dpsi_deg) * DEG, one(alt), one(ias0), mass)
    return {"t_need": float(t_need[0]), "t_avail": float(t_avail),
            "e_need": float(e_need[0]), "e_avail": float(e_avail[0])}


def verdict(b: Dict[str, float]) -> Tuple[str, float]:
    """('ok'|'tight'|'FAIL', худшая доля бюджета)."""
    worst = max(b["t_need"] / max(b["t_avail"], 1e-9),
                max(b["e_need"], 0.0) / max(b["e_avail"], 1e-9))
    mark = "ok   " if worst <= SAFE_MARGIN else ("tight" if worst <= 1.0 else "FAIL ")
    return mark, worst


def audit(alt: float = 1000.0, ias0: float = 55.0, max_episode_steps: int = 960,
          decimation: int = 2, dt: float = 0.02,
          stages: Tuple[int, ...] = ()) -> Dict[str, object]:
    """Печатает таблицу выполнимости целей и возвращает сводку."""
    t_ep = episode_seconds(max_episode_steps, decimation, dt)
    curve = excess_power_curve(alt)
    ac = _nominal_dyn(alt).ac
    # Среда — источник истины о бюджете манёвра (тот же код, что клипует цели в тренировке).
    env = _budget_env()
    best_ias, best_ps, best_roc = max(curve, key=lambda row: row[1])
    ps_at_start = min(curve, key=lambda row: abs(row[0] - ias0))[1]
    # Оптимистичный потолок: вся избыточная мощность уходит в набор на наивыгоднейшей
    # скорости, без разворота, без разгона и без запаса на стабилизацию.
    avail_kj_opt = best_ps * t_ep / 1000.0
    max_dh_opt = avail_kj_opt * 1000.0 / (ac.mass * G)
    # Практический потолок: то же, но на скорости не ниже нижней границы коридора IAS,
    # где политика обязана держать цель по скорости (start_ias_range = 45..65 м/с).
    ps_practical = max(ps for ias, ps, _ in curve if ias >= 45.0)
    avail_kj = ps_practical * t_ep / 1000.0
    max_dh = avail_kj * 1000.0 / (ac.mass * G)

    print(f"=== Энергетический аудит целей (ALT {alt:.0f} м, IAS0 {ias0:.0f} м/с) ===")
    print(f"эпизод {max_episode_steps} шагов x {decimation} x {dt:.2f} с = {t_ep:.1f} с")
    print(f"Ps({ias0:.0f}) = {ps_at_start / 1000:.1f} кВт, max Ps = {best_ps / 1000:.1f} кВт "
          f"при IAS {best_ias:.0f} м/с")
    print(f"потолок бюджета: {avail_kj_opt:.0f} кДж -> максимум +{max_dh_opt:.0f} м за эпизод "
          f"(оптимистично: без разгона, разворота и стабилизации)")
    print(f"практический потолок (IAS >= 45 м/с): {avail_kj:.0f} кДж -> +{max_dh:.0f} м")
    for ias, ps, roc in curve:
        print(f"    IAS {ias:3.0f}: Ps {ps / 1000:6.1f} кВт, ROC {roc:+5.2f} м/с "
              f"({roc * 196.85:+5.0f} fpm)")
    print()

    turn_rate_dps = (G * math.tan(TURN_BANK_DEG * DEG) / ias0) / DEG
    print(f"разворот при крене {TURN_BANK_DEG:.0f} град и {ias0:.0f} м/с: "
          f"{turn_rate_dps:.1f} град/с (180 град = {180.0 / turn_rate_dps:.0f} с)\n")

    summary: Dict[str, object] = {"t_episode_s": t_ep, "avail_kj": avail_kj,
                                 "max_climb_m": max_dh, "best_roc_ms": best_roc,
                                 "best_ias": best_ias, "stages": {}, "sampler": {}}
    chosen = stages or tuple(sorted(GOAL_SUITES))
    print("eval-наборы GOAL_SUITES (сценарные цели НЕ клиппятся в среде — они обязаны "
          "проходить бюджет сами):")
    for stage in chosen:
        rows = []
        for goal in GOAL_SUITES[stage]:
            b = maneuver_budget(env, goal[0], goal[1], goal[2], alt, ias0)
            mark, worst = verdict(b)
            rows.append({"goal": goal, "worst": worst, "mark": mark, **b})
            print(f"  s{stage} dH={goal[0]:+6.0f} м dV={goal[1]:+5.1f} м/с dpsi={goal[2]:+6.0f} град | "
                  f"время {b['t_need']:5.1f}/{b['t_avail']:.1f} с "
                  f"({100 * b['t_need'] / b['t_avail']:3.0f}%) "
                  f"энергия {b['e_need'] / 1000:7.0f}/{b['e_avail'] / 1000:6.0f} кДж "
                  f"({100 * b['e_need'] / b['e_avail']:4.0f}%) | {mark}")
        summary["stages"][stage] = rows
    print()

    print("сэмплер тренировочных целей STAGE_TABLE (magnitude = (0.2 + 0.8u) * max, затем клип):")
    print("  показан ЭФФЕКТИВНЫЙ манёвр после клипа — если этапы не отличаются, "
          "curriculum бессмыслен")
    for stage, (alt_max, spd_max, hdg_max, _p_chg, _p_inact) in enumerate(STAGE_TABLE, start=1):
        if chosen and stage not in chosen:
            continue
        eff = []
        for frac in (0.2, 0.6, 1.0):
            dh, dv, dpsi = frac * alt_max, frac * spd_max, frac * hdg_max
            b = maneuver_budget(env, dh, dv, dpsi, alt, ias0)
            scale = min(1.0, b["t_avail"] / max(b["t_need"], 1e-9),
                        b["e_avail"] / max(b["e_need"], 1.0))
            eff.append((frac, dh * scale, dv * scale, dpsi * scale))
        summary["sampler"][stage] = eff
        txt = "; ".join(f"{100 * f:3.0f}% -> ({dh:4.0f} м, {dv:3.1f} м/с, {dpsi:3.0f} град)"
                        for f, dh, dv, dpsi in eff)
        print(f"  s{stage}: {txt}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Аудит выполнимости целей curriculum/eval")
    ap.add_argument("--alt", type=float, default=1000.0, help="высота трима, м")
    ap.add_argument("--ias0", type=float, default=55.0, help="стартовая IAS, м/с")
    ap.add_argument("--max-episode-steps", type=int, default=960, help="шагов политики в эпизоде")
    ap.add_argument("--decimation", type=int, default=2, help="шагов физики на шаг политики")
    ap.add_argument("--dt", type=float, default=0.02, help="шаг физики, с")
    ap.add_argument("--stage", type=int, default=0, help="только один этап (0 = все)")
    args = ap.parse_args()
    audit(alt=args.alt, ias0=args.ias0, max_episode_steps=args.max_episode_steps,
          decimation=args.decimation, dt=args.dt,
          stages=(args.stage,) if args.stage else ())


if __name__ == "__main__":
    main()
