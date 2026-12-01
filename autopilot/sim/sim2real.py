"""
sim2real.py
===========
Воспроизводимый анализ разрыва Sim-to-Real между батчевой моделью Cessna 172SP
(`BatchedFlightDynamics`) и X-Plane 11.

Запуск:
    python -m autopilot.sim.sim2real

Измерения на ступенчатом отклонении руля: установившаяся и пиковая угловая
скорость, время достижения 90% установившейся, обратное рыскание |r|/|p| при
отклонении элеронов и прирост IAS на ступеньке газа.

Ориентиры X-Plane 11 (C172SP, 55 м/с / ~107 kt) заданы диапазонами в
`XPLANE_REF`: это коридор, в который должна попадать рандомизированная среда,
чтобы политика не была хрупкой к калибровке конкретного самолёта.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

from .dynamics import DEG, A_AIL, A_ELEV, A_RUD, A_THR, BatchedFlightDynamics, DynamicsConfig

XPLANE_REF: Dict[str, Tuple[float, float]] = {
    "roll_rate_deg_s": (35.0, 100.0),       # полный элерон, установившееся вращение
    "roll_t90_s": (0.20, 0.90),
    "pitch_rate_deg_s": (10.0, 50.0),       # РВ 0.8, средний q за 0.3..1.3 с
    "yaw_rate_deg_s": (8.0, 40.0),          # РН 1.0, средний r за 0.3..1.3 с
    "adverse_yaw_ratio": (0.10, 1.00),      # |r|/|p| в первые 0.5 с отклонения элеронов
    "thrust_accel_ms2": (0.15, 1.20),       # полный газ, среднее ускорение IAS за 6 с
    "surface_tau_s": (0.08, 0.30),          # инерция привода
    "udp_delay_steps": (1.0, 3.0),          # задержка UDP при 25 Гц
}


@dataclass
class StepMetric:
    """Результат одной ступеньки: удобно печатать и сравнивать в тестах."""

    channel: str
    amplitude: float
    peak_rate_dps: float
    steady_rate_dps: float
    t90_s: float
    extra: Dict[str, float]


def _make_dyn(device: Optional[torch.device] = None, dr_scale: float = 0.0) -> BatchedFlightDynamics:
    cfg = DynamicsConfig(
        init_alt_jitter_m=0.0,
        init_ias_jitter_ms=0.0,
        random_heading=False,
        wind_mean_max_ms=0.0,
        gust_sigma_max_ms=0.0,
    )
    dyn = BatchedFlightDynamics(1, device or torch.device("cpu"), cfg=cfg, seed=7)
    dyn.dr_scale = float(dr_scale)
    dyn.reset(h_center=1000.0, ias_center=55.0, perturbed=False)
    return dyn


@torch.no_grad()
def step_response(
    channel: str,
    amplitude: float = 0.35,
    duration_s: float = 6.0,
    dr_scale: float = 0.0,
    device: Optional[torch.device] = None,
) -> StepMetric:
    """Ступенька одним рулём из триммированного горизонтального полёта."""
    dyn = _make_dyn(device, dr_scale)
    trim = dyn.current_action().clone()
    channel_idx = {"elev": A_ELEV, "ail": A_AIL, "rud": A_RUD, "thr": A_THR}[channel]
    action = trim.clone()
    action[:, channel_idx] = (action[:, channel_idx] + amplitude).clamp(-1.0, 1.0)

    rate_key = {"elev": "q", "ail": "p", "rud": "r", "thr": "ias"}[channel]
    rates = []
    t = []
    steps = int(round(duration_s / dyn.dt))
    for i in range(steps):
        dyn.step(action)
        rates.append(dyn.telemetry()[rate_key][0].item())
        t.append((i + 1) * dyn.dt)

    if channel == "thr":
        accel = (rates[-1] - rates[0]) / duration_s
        return StepMetric("thr", amplitude, float(rates[-1]), float(rates[-1]),
                          duration_s, {"accel_ms2": float(accel), "ias0": float(rates[0])})

    signs = 1.0 if amplitude >= 0 else -1.0
    signed = [signs * float(r) for r in rates]
    peak = max(signed)
    tail = max(1, int(1.0 / dyn.dt))
    steady = sum(signed[-tail:]) / tail
    t90 = duration_s
    for ti, val in zip(t, signed):
        if steady > 1e-9 and val >= 0.9 * steady:
            t90 = ti
            break
    # Ранний участок 0.3..1.3 с: у полного РВ/РН установившееся значение искажено
    # сваливанием и развитием крена, поэтому для сравнения берём средний отклик.
    lo_i, hi_i = int(0.3 / dyn.dt), max(int(0.3 / dyn.dt) + 1, int(1.3 / dyn.dt))
    early = signed[lo_i:hi_i]
    early_mean = sum(early) / max(1, len(early))
    extra: Dict[str, float] = {
        "rate_key": rate_key,
        "sign_ok": 1.0 if peak > 0 else 0.0,
        "early_rate_dps": early_mean / DEG,
    }
    if channel == "ail":
        extra["adverse_yaw_ratio"] = _adverse_yaw_ratio(amplitude, dr_scale, device)
    return StepMetric(channel, amplitude, peak / DEG, steady / DEG, t90, extra)


@torch.no_grad()
def _adverse_yaw_ratio(amplitude: float, dr_scale: float, device: Optional[torch.device]) -> float:
    """|r|/|p| в первые 0.5 с отклонения элеронов (обратное рыскание)."""
    dyn = _make_dyn(device, dr_scale)
    act = dyn.current_action().clone()
    act[:, A_AIL] = (act[:, A_AIL] + amplitude).clamp(-1.0, 1.0)
    p_peak = r_peak = 0.0
    for _ in range(int(0.5 / dyn.dt)):
        dyn.step(act)
        tel = dyn.telemetry()
        p_peak = max(p_peak, abs(float(tel["p"][0])))
        r_peak = max(r_peak, abs(float(tel["r"][0])))
    return r_peak / (p_peak + 1e-9)


def nominal_report(device: Optional[torch.device] = None) -> Dict[str, float]:
    """Числовые метрики номинальной модели (без domain randomization)."""
    roll = step_response("ail", 1.0, dr_scale=0.0, device=device)
    pitch = step_response("elev", 0.8, dr_scale=0.0, device=device)
    yaw = step_response("rud", 1.0, dr_scale=0.0, device=device)
    thrust = step_response("thr", 1.0, dr_scale=0.0, device=device)
    from .goal_env import GoalEnvConfig

    return {
        "roll_rate_deg_s": abs(roll.steady_rate_dps),
        "roll_t90_s": roll.t90_s,
        "pitch_rate_deg_s": abs(pitch.extra.get("early_rate_dps", pitch.steady_rate_dps)),
        "yaw_rate_deg_s": abs(yaw.extra.get("early_rate_dps", yaw.steady_rate_dps)),
        "adverse_yaw_ratio": roll.extra.get("adverse_yaw_ratio", float("nan")),
        "thrust_accel_ms2": thrust.extra.get("accel_ms2", float("nan")),
        "surface_tau_s": DynamicsConfig().tau_surfaces,
        "udp_delay_steps": float(GoalEnvConfig().action_delay_steps),
    }


def randomization_report(n: int = 512, seed: int = 11) -> Dict[str, float]:
    """Проверяет, что domain randomization реально покрывает коридор X-Plane."""
    from .goal_env import GoalEnvConfig, GoalFlightEnv

    env = GoalFlightEnv(GoalEnvConfig(num_envs=n, device="cpu"), seed=seed)
    keys = ("eff_a", "eff_e", "eff_r", "clp", "cmq", "cnr", "thrust")
    out: Dict[str, float] = {}
    for k in keys:
        v = env.dyn.prm[k].detach()
        out[f"{k}_min"] = float(v.min().item())
        out[f"{k}_max"] = float(v.max().item())
        out[f"{k}_mean"] = float(v.mean().item())
    out["udp_delay_min"] = float(env._act_delay.min().item())
    out["udp_delay_max"] = float(env._act_delay.max().item())
    return out


def main() -> None:
    rep = nominal_report()
    rnd = randomization_report()
    print("Sim-to-Real C172SP: номинальная среда vs X-Plane 11")
    print(f"{'метрика':26s} {'среда':>10s}  {'X-Plane 11':>16s}  статус")
    checks = []
    for key, (lo, hi) in XPLANE_REF.items():
        val = rep.get(key)
        if val is None:
            continue
        ok = lo <= val <= hi
        checks.append(ok)
        print(f"{key:26s} {val:10.2f}  {f'{lo:.2f}..{hi:.2f}':>16s}  {'OK' if ok else 'OUT'}")
    print("\nDomain randomization (512 эпизодов):")
    for k in ("eff_a", "eff_e", "eff_r", "clp", "cmq", "cnr", "thrust"):
        print(f"  {k:8s} {rnd[f'{k}_min']:.2f} .. {rnd[f'{k}_max']:.2f} (mean {rnd[f'{k}_mean']:.2f})")
    print(f"  UDP delay {rnd['udp_delay_min']:.0f} .. {rnd['udp_delay_max']:.0f} шагов "
          f"(при 25 Гц это {rnd['udp_delay_min'] / 25:.2f}..{rnd['udp_delay_max'] / 25:.2f} с)")
    print(f"\nИтог: {sum(checks)}/{len(checks)} метрик в коридоре X-Plane.")


if __name__ == "__main__":
    main()
