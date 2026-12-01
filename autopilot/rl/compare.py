"""
compare.py
==========
Сравнение двух чекпоинтов на ОДНИХ И ТЕХ ЖЕ сценариях с Sim-to-Real условиями:
задержка управления 1-3 такта, domain randomization рулей/демпфирования/тяги и
шум датчиков. Печатает таблицу для отчёта/презентации.

Запуск:
    python -m autopilot compare --a stage_4_done.pt --b stage_5_xplane.pt
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from ..check import configure_fp32_eager
from ..sim.dynamics import DEG
from ..sim.goal_env import GoalEnvConfig, GoalFlightEnv, wrap_pi
from .policy import ActorCriticNet


@dataclass
class Scenario:
    alt: float       # ΔH, м
    spd: float       # ΔIAS, м/с
    hdg: float       # Δкурс, град


def make_scenarios(n: int = 50, seed: int = 2024) -> List[Scenario]:
    """Смесь вертикальных, скоростных, курсовых и комбинированных манёвров."""
    rng = random.Random(seed)
    out: List[Scenario] = []
    for i in range(n):
        kind = i % 5
        if kind == 0:
            s = Scenario(rng.uniform(-80.0, 80.0), 0.0, 0.0)
        elif kind == 1:
            s = Scenario(0.0, rng.uniform(-6.0, 6.0), 0.0)
        elif kind == 2:
            s = Scenario(0.0, 0.0, rng.uniform(-120.0, 120.0))
        elif kind == 3:
            s = Scenario(rng.uniform(-60.0, 60.0), rng.uniform(-5.0, 5.0), rng.uniform(-90.0, 90.0))
        else:
            s = Scenario(rng.uniform(-30.0, 30.0), rng.uniform(-3.0, 3.0), rng.uniform(-45.0, 45.0))
        if abs(s.alt) < 1.0 and abs(s.spd) < 0.1 and abs(s.hdg) < 1.0:
            s.alt = 30.0
        out.append(s)
    return out


@torch.inference_mode()
def run_scenarios(
    policy: ActorCriticNet,
    scenarios: Sequence[Scenario],
    device: torch.device,
    seed: int = 1234,
    delay: int = 3,
    max_steps: int = 960,
    perturbed: bool = True,
) -> Dict[str, Any]:
    """Один прогон политики на фиксированном наборе сценариев; метрики по эпизодам."""
    n = len(scenarios)
    cfg = GoalEnvConfig(
        num_envs=n, device=str(device), stage=5, action_delay_steps=max(1, int(delay)),
        action_delay_min=1, max_episode_steps=int(max_steps),
        reset_mode="perturbed" if perturbed else "trimmed",
        # Единый стенд для сравнения: старт 1000 м / 55 м/с, без учебных завалов ±60°.
        # Иначе оба чекпоинта падают на случайных высотах и метрики теряют смысл.
        start_alt_range=(1000.0, 1000.0), start_ias_range=(55.0, 55.0),
        alt_limits=(300.0, 3500.0), spd_limits=(42.0, 62.0),
        hard_spawn_fraction=0.0,
    )
    env = GoalFlightEnv(cfg, seed=seed)
    obs, _ = env.reset(seed=seed)
    tel = env.dyn.telemetry()
    dev = env.device

    d_alt = torch.tensor([s.alt for s in scenarios], device=dev)
    d_spd = torch.tensor([s.spd for s in scenarios], device=dev)
    d_hdg = torch.tensor([s.hdg * DEG for s in scenarios], device=dev)
    env.h_t.copy_(torch.clamp(tel["h"] + d_alt, cfg.alt_limits[0], cfg.alt_limits[1]))
    env.v_t.copy_(torch.clamp(tel["ias"] + d_spd, cfg.spd_limits[0], cfg.spd_limits[1]))
    env.psi_t.copy_(wrap_pi(tel["psi"] + d_hdg))
    env.m_alt.fill_(1.0)
    env.m_spd.fill_(1.0)
    env.m_hdg.fill_(1.0)
    env.stage_id.fill_(5)
    env.prev_action.copy_(env.dyn.current_action())
    env.prev_err.copy_(env._bounded_errors(tel["h"], tel["ias"], tel["psi"]))

    z = torch.zeros(n, device=dev)
    sum_alt, sum_spd, max_roll = z.clone(), z.clone(), z.clone()
    steps = z.clone()
    osc = z.clone()
    signs = torch.zeros(n, device=dev, dtype=torch.long)
    success = z.clone()
    crashes = z.clone()
    final_alt, final_spd = z.clone(), z.clone()
    active = torch.ones(n, device=dev, dtype=torch.bool)

    policy.eval()
    for _ in range(int(max_steps)):
        tel = env.dyn.telemetry()
        m = active.to(torch.float32)
        sum_alt += (tel["h"] - env.h_t).abs() * m
        sum_spd += (tel["ias"] - env.v_t).abs() * m
        max_roll = torch.maximum(max_roll, tel["phi"].abs() / DEG * m)
        p = tel["p"]
        sign = torch.sign(p) * (p.abs() > 0.15)
        osc += (active & (sign != 0) & (signs != 0) & (sign != signs)).to(torch.float32)
        signs = torch.where((sign != 0) & active, sign, signs)
        steps += m

        action = policy.get_deterministic_action(obs)
        obs, _, term, trunc, info = env.step(action)
        done = info["done"]
        if bool(done.any()):
            ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
            success[ids] = info["episode_success"]
            final_alt[ids] = info["episode_alt_err"]
            final_spd[ids] = info["episode_spd_err"]
            crashes[ids] = term[ids].to(torch.float32)
            active[ids] = False
            signs[ids] = 0
            if not bool(active.any()):
                break

    denom = steps.clamp_min(1.0)
    alt_err = (sum_alt / denom).mean().item()
    spd_err = (sum_spd / denom).mean().item()
    return {
        "episodes": n,
        "alt_err_m": alt_err,
        "spd_err_ms": spd_err,
        "max_roll_deg": max_roll.mean().item(),
        "osc_per_episode": osc.mean().item(),
        "crashes": int(crashes.sum().item()),
        "success_pct": 100.0 * success.mean().item(),
        "final_alt_err_m": final_alt[steps > 0].mean().item() if bool((steps > 0).any()) else float("nan"),
        "final_spd_err_ms": final_spd[steps > 0].mean().item() if bool((steps > 0).any()) else float("nan"),
        "delay_steps": int(delay),
        "perturbed": bool(perturbed),
    }


def _fmt_pair(a: float, b: float, digits: int = 2) -> Tuple[str, str, str]:
    """Три строки: A, B и изменение B-A с знаком."""
    diff = b - a
    return (f"{a:.{digits}f}", f"{b:.{digits}f}", f"{diff:+.{digits}f}")


def compare_checkpoints(
    a: str,
    b: str,
    scenarios: Optional[Sequence[Scenario]] = None,
    device: Optional[str] = None,
    seed: int = 1234,
    delay: int = 3,
    max_steps: int = 960,
    n_scenarios: int = 50,
) -> Dict[str, Any]:
    configure_fp32_eager()
    dev = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    scens = list(scenarios) if scenarios is not None else make_scenarios(n_scenarios)
    nets = []
    for path in (a, b):
        net = ActorCriticNet.from_checkpoint(path, dev)
        net.eval()
        nets.append(net)
        print(f"[compare] loaded {path}: obs={net.obs_dim} act={net.act_dim} device={dev}", flush=True)
    print(f"[compare] {len(scens)} identical scenarios, delay={delay} steps, DR=on, seed={seed}", flush=True)
    res_a = run_scenarios(nets[0], scens, dev, seed=seed, delay=delay, max_steps=max_steps)
    res_b = run_scenarios(nets[1], scens, dev, seed=seed, delay=delay, max_steps=max_steps)
    return {"a": res_a, "b": res_b, "scenarios": [asdict(s) for s in scens],
            "checkpoint_a": a, "checkpoint_b": b}


def print_table(result: Dict[str, Any]) -> None:
    a, b = result["a"], result["b"]
    rows = [
        ("Средняя ошибка высоты", "alt_err_m", "м", 1),
        ("Средняя ошибка скорости", "spd_err_ms", "м/с", 2),
        ("Макс. крен (средний по эпизодам)", "max_roll_deg", "°", 1),
        ("Раскачки PIO (на эпизод)", "osc_per_episode", "", 2),
        ("Свалы / аварии", "crashes", "шт", 0),
        ("Успешные эпизоды", "success_pct", "%", 1),
        ("Финальная ошибка высоты", "final_alt_err_m", "м", 1),
        ("Финальная ошибка скорости", "final_spd_err_ms", "м/с", 2),
    ]
    print("\n" + "=" * 74)
    print(f"Сравнение: {result['checkpoint_a']}  vs  {result['checkpoint_b']}")
    print(f"Сценариев: {a['episodes']}, задержка управления: {a['delay_steps']} шага, DR+шум: да")
    print("-" * 74)
    print(f"{'метрика':36s} {'A':>9s} {'B':>9s} {'B-A':>9s}")
    print("-" * 74)
    for label, key, unit, digits in rows:
        fa, fb, fd = _fmt_pair(float(a.get(key, float('nan'))), float(b.get(key, float('nan'))), digits)
        suffix = f" {unit}" if unit else ""
        print(f"{label:36s} {fa:>9s} {fb:>9s} {fd:>9s}  {suffix}")
    print("=" * 74 + "\n")


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(prog="autopilot compare", description="Сравнение двух чекпоинтов на одинаковых сценариях.")
    ap.add_argument("--a", required=True, help="базовый чекпоинт, например stage_4_done.pt")
    ap.add_argument("--b", required=True, help="новый чекпоинт, например stage_5_xplane.pt")
    ap.add_argument("--scenarios", type=int, default=50, help="число одинаковых сценариев (по умолчанию 50)")
    ap.add_argument("--delay", type=int, default=3, help="макс. задержка управления в шагах (1-3)")
    ap.add_argument("--max-steps", type=int, default=960, help="длина эпизода в шагах политики (25 Гц)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default=None)
    ap.add_argument("--json-out", default=None, help="сохранить полный результат в JSON")
    args = ap.parse_args(argv)
    res = compare_checkpoints(args.a, args.b, device=args.device, seed=args.seed,
                              delay=args.delay, max_steps=args.max_steps,
                              n_scenarios=args.scenarios)
    print_table(res)
    if args.json_out:
        from pathlib import Path
        Path(args.json_out).write_text(json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False))
        print(f"[compare] JSON saved to {args.json_out}")


if __name__ == "__main__":
    main()
