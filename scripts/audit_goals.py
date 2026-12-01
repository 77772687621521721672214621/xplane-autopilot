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
from autopilot.sim.goal_env import STAGE_TABLE                                # noqa: E402

#: Крен, который считаем верхней границей для оценки времени разворота.
TURN_BANK_DEG: float = 45.0
#: Осторожная оценка вертикальной скорости снижения на малом газе, м/с.
DESCENT_RATE_MAX: float = 6.0
#: Скорости (IAS, м/с), по которым строим кривую избыточной мощности.
IAS_GRID: Tuple[float, ...] = (30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 65.0)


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


def _verdict(needed_kj: float, avail_kj: float, t_move: float, t_turn: float,
             t_ep: float) -> Tuple[bool, str]:
    """Итог по сценарию: хватает ли энергии и времени (запас 15% на стабилизацию)."""
    reasons = []
    if needed_kj > avail_kj:
        reasons.append(f"энергия {100 * needed_kj / avail_kj:.0f}% бюджета")
    if t_move + t_turn > 0.85 * t_ep:
        reasons.append(f"время {t_move + t_turn:.0f} с из {t_ep:.0f} с")
    return (not reasons), "; ".join(reasons)


def audit(alt: float = 1000.0, ias0: float = 55.0, max_episode_steps: int = 960,
          decimation: int = 2, dt: float = 0.02,
          stages: Tuple[int, ...] = ()) -> Dict[str, object]:
    """Печатает таблицу выполнимости целей и возвращает сводку."""
    t_ep = episode_seconds(max_episode_steps, decimation, dt)
    curve = excess_power_curve(alt)
    ac = _nominal_dyn(alt).ac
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
                                 "best_ias": best_ias, "stages": {}, "impossible_share": {}}
    chosen = stages or tuple(range(1, len(GOAL_SUITES) + 1))
    sigma = float(_nominal_dyn(alt).sigma_from_alt(torch.tensor([alt]))[0])
    print("eval-наборы GOAL_SUITES:")
    for stage in chosen:
        rows = []
        for dh_m, dv_ms, dpsi_deg in GOAL_SUITES[stage]:
            v1 = ias0 / math.sqrt(sigma)
            v2 = v1 + dv_ms / math.sqrt(sigma)
            need_kj = (ac.mass * G * dh_m + 0.5 * ac.mass * (v2 * v2 - v1 * v1)) / 1000.0
            t_move = (dh_m / max(0.5, best_roc)) if dh_m > 0 else (abs(dh_m) / DESCENT_RATE_MAX)
            t_turn = abs(dpsi_deg) / turn_rate_dps
            ok, why = _verdict(max(0.0, need_kj), avail_kj, t_move, t_turn, t_ep)
            rows.append({"goal": (dh_m, dv_ms, dpsi_deg), "need_kj": need_kj,
                         "t_move_s": t_move, "t_turn_s": t_turn, "ok": ok, "why": why})
            mark = "ok  " if ok else "FAIL"
            print(f"  s{stage} dH={dh_m:+6.0f} м dV={dv_ms:+5.0f} м/с dpsi={dpsi_deg:+6.0f} град | "
                  f"энергия {need_kj:7.0f} кДж, набор {t_move:4.0f} с, разворот {t_turn:4.0f} с | "
                  f"{mark} {why}")
        summary["stages"][stage] = rows
    print()

    print("сэмплер тренировочных целей STAGE_TABLE (magnitude = (0.2 + 0.8u) * max):")
    print("  (только по высоте: доля с одновременным разгоном выше — энергия общая)")
    for stage, (alt_max, _spd, _hdg, _p_chg, _p_inact) in enumerate(STAGE_TABLE, start=1):
        if chosen and stage not in chosen:
            continue
        lo, hi = 0.2 * alt_max, alt_max
        impossible = 0.0 if hi <= max_dh else min(1.0, (hi - max(max_dh, lo)) / max(1e-6, hi - lo))
        print(f"  s{stage}: |dH| = {lo:5.0f}..{hi:5.0f} м -> невыполнимо {100 * impossible:3.0f}% "
              f"сэмплов (потолок {max_dh:.0f} м)")
        summary["impossible_share"][stage] = impossible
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
