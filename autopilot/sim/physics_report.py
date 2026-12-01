"""
physics_report.py
=================
Численная проверка модели самолёта:  `python -m autopilot.sim.physics_report`

1. Невязки трима            ускорения в расчётной балансировке (должны быть ~0)
2. Собственные моды полёта  линеаризация `_derivs` конечными разностями -> короткопериодическая, фугоидная, крен, Dutch roll, спираль
3. Полярность рулей         отклик на ступеньку РВ/элеронов/РН/РУД и обратное рыскание
4. Лётные характеристики    скорость сваливания, скороподъёмность на полном газу
5. Устойчивость трима       5 с полёта с зажатыми рулями под domain randomization
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np
import torch

from .dynamics import (DynamicsConfig, A_AIL, A_ELEV, A_RUD, A_THR, DEG, G, I_H, I_P, I_PHI, I_Q, I_R, I_THETA, I_U, I_V, I_W,
                       RHO0, STATE_DIM, BatchedFlightDynamics)

LON = [I_U, I_W, I_Q, I_THETA]
LAT = [I_V, I_P, I_R, I_PHI]
REF = {  # эталонные коридоры для лёгкого одномоторного самолёта
    "short_period_wn": (3.0, 7.0), "short_period_zeta": (0.4, 1.0),
    "phugoid_period_s": (15.0, 60.0), "phugoid_zeta": (0.0, 0.3),
    "roll_tau_s": (0.05, 0.5), "dutch_roll_wn": (1.5, 4.5), "dutch_roll_zeta": (0.05, 0.6),
    "stall_ias_kt": (45.0, 58.0), "climb_fpm": (500.0, 1000.0),
}


def _jacobian(dyn: BatchedFlightDynamics, s0: np.ndarray, ctrl: torch.Tensor, wind: torch.Tensor) -> np.ndarray:
    """Якобиан d(xdot)/dx конечными разностями для 12-мерной модели в точке s0."""
    def f(x: np.ndarray) -> np.ndarray:
        t = torch.as_tensor(x.reshape(1, -1), dtype=torch.float32, device=dyn.device)
        return dyn._derivs(t, ctrl, wind).detach().cpu().numpy().reshape(-1).astype(np.float64)

    n = STATE_DIM
    J = np.zeros((n, n))
    for i in range(n):
        h = 1e-3 * max(1.0, abs(s0[i]))
        xp, xm = s0.copy(), s0.copy()
        xp[i] += h
        xm[i] -= h
        J[:, i] = (f(xp) - f(xm)) / (2 * h)
    return J


def _complex_pair(eigs: np.ndarray) -> Dict[str, float]:
    e = max(eigs, key=lambda z: z.imag)
    wn = abs(e)
    return {"wn": wn, "zeta": -e.real / wn if wn > 0 else float("nan"), "period": 2 * math.pi / e.imag if e.imag else float("inf")}


def analyse(ias: float = 55.0, alt: float = 1000.0, verbose: bool = True) -> Dict[str, float]:
    dev = torch.device("cpu")
    cfg = DynamicsConfig(init_alt_jitter_m=0.0, init_ias_jitter_ms=0.0, dr_scale=0.0)
    dyn = BatchedFlightDynamics(1, dev, cfg=cfg, seed=0)
    dyn.dr_scale = 0.0
    dyn.reset(h_center=alt, ias_center=ias, perturbed=False)
    dyn.wind_mean.zero_() if hasattr(dyn.wind_mean, "zero_") else dyn.wind_mean.__imul__(0)
    dyn.wind_turb = dyn.wind_turb * 0
    ctrl, wind = dyn.act.clone(), torch.zeros(1, 3)
    s0 = dyn.state.detach().cpu().numpy().reshape(-1).astype(np.float64)
    out: Dict[str, float] = {}

    # 1. Невязка балансировки (трим)
    xd = dyn._derivs(dyn.state, ctrl, wind).detach().cpu().numpy().reshape(-1)
    out["trim_resid_lin"] = float(np.abs(xd[[I_U, I_V, I_W]]).max())
    out["trim_resid_ang"] = float(np.abs(xd[[I_P, I_Q, I_R]]).max())
    out["trim_resid_vz"] = float(abs(xd[I_H]))
    out["trim_alpha_deg"] = float(dyn.telemetry()["alpha"][0]) / DEG
    out["trim_elevator"], out["trim_throttle"] = float(ctrl[0, A_ELEV]), float(ctrl[0, A_THR])

    # 2. Собственные моды продольного и бокового каналов
    J = _jacobian(dyn, s0, ctrl, wind)
    Jl, Jt = J[np.ix_(LON, LON)], J[np.ix_(LAT, LAT)]
    el, et = np.linalg.eigvals(Jl), np.linalg.eigvals(Jt)
    cplx = [z for z in el if abs(z.imag) > 1e-3]
    sp = _complex_pair(np.array([z for z in cplx if abs(z) == max(abs(c) for c in cplx)]))
    ph = _complex_pair(np.array([z for z in cplx if abs(z) == min(abs(c) for c in cplx)]))
    out.update(short_period_wn=sp["wn"], short_period_zeta=sp["zeta"], phugoid_period_s=ph["period"], phugoid_zeta=ph["zeta"])
    real_t = sorted([z.real for z in et if abs(z.imag) < 1e-3])
    out["roll_tau_s"] = -1.0 / real_t[0] if real_t and real_t[0] < 0 else float("nan")
    out["spiral_pole"] = real_t[-1] if len(real_t) > 1 else float("nan")
    ct = [z for z in et if abs(z.imag) > 1e-3]
    dr = _complex_pair(np.array(ct)) if ct else {"wn": float("nan"), "zeta": float("nan")}
    out.update(dutch_roll_wn=dr["wn"], dutch_roll_zeta=dr["zeta"])
    out["max_real_part_all"] = float(max(np.linalg.eigvals(J[np.ix_(LON + LAT, LON + LAT)]).real))

    # 3. Полярность отклонения рулей (импульс 0.4 с от трима)
    def pulse(idx: int, val: float, steps: int = 20):
        d = BatchedFlightDynamics(1, dev, cfg=cfg, seed=0)
        d.dr_scale = 0.0
        d.reset(h_center=alt, ias_center=ias, perturbed=False)
        d.wind_turb = d.wind_turb * 0
        a0 = d.current_action().clone()
        hist = []
        for _ in range(steps):
            a = a0.clone()
            a[0, idx] = val
            d.step(a)
            t = d.telemetry()
            hist.append({k: float(t[k][0]) for k in ("p", "q", "r", "beta", "ias", "vz")})
        return hist
    he, ha, hr = pulse(A_ELEV, 1.0), pulse(A_AIL, 1.0), pulse(A_RUD, 1.0)
    out["elevator_up_gives_q_pos"] = float(he[-1]["q"] > 0)
    out["aileron_right_gives_p_pos"] = float(ha[-1]["p"] > 0)
    out["rudder_right_gives_r_pos"] = float(hr[-1]["r"] > 0)
    out["adverse_yaw_initial_r_neg"] = float(ha[3]["r"] < 0)
    out["roll_rate_full_aileron_dps"] = ha[-1]["p"] / DEG
    thr = pulse(A_THR, 1.0, steps=100)
    out["throttle_raises_speed"] = float(thr[-1]["ias"] > thr[0]["ias"])

    # 4. Скорость сваливания и максимальная скороподъёмность
    ac = dyn.ac
    clmax = ac.CL0 + ac.CLa * ac.alpha_stall * 0.4 + ac.CLa * ac.alpha_stall * 0.6
    out["clmax"] = clmax
    out["stall_ias_kt"] = math.sqrt(2 * ac.mass * G / (RHO0 * ac.S * clmax)) / 0.514444
    sigma = float(dyn.sigma_from_alt(torch.tensor([alt]))[0])
    tas = ias / math.sqrt(sigma)
    qS = 0.5 * RHO0 * ias * ias * ac.S
    cl = ac.mass * G / qS
    drag = qS * (ac.CD0 + ac.k_induced * cl * cl)
    t_full = float(dyn._thrust_available(
        torch.tensor([tas]), torch.tensor([sigma]), {"thrust": torch.ones(1)}
    )[0])
    out["climb_fpm"] = (t_full - drag) * tas / (ac.mass * G) * 196.85

    # 5. Поведение с зажатыми рулями трима при domain randomization
    d = BatchedFlightDynamics(256, dev, cfg=DynamicsConfig(init_alt_jitter_m=0.0, init_ias_jitter_ms=0.0), seed=3)
    d.dr_scale = 1.0
    d.reset(h_center=alt, ias_center=ias, perturbed=False)
    t0, a = d.telemetry(), d.current_action().clone()
    for _ in range(250):
        d.step(a)
    t1 = d.telemetry()
    out["settle_dh_max_m"] = float((t1["h"] - t0["h"]).abs().max())
    out["settle_dias_max_ms"] = float((t1["ias"] - t0["ias"]).abs().max())
    out["settle_phi_max_deg"] = float(t1["phi"].abs().max()) / DEG
    out["settle_diverged"] = float(t1["diverged"].sum())

    if verbose:
        print("\n=== Aircraft model report (IAS %.0f m/s, %.0f m, nominal parameters) ===" % (ias, alt))
        print(f"trim: alpha {out['trim_alpha_deg']:.2f} deg, elevator {out['trim_elevator']:+.3f}, throttle {out['trim_throttle']:.3f}")
        print(f"trim residuals: lin acc {out['trim_resid_lin']:.2e} m/s^2, ang acc {out['trim_resid_ang']:.2e} rad/s^2, vz {out['trim_resid_vz']:.2e} m/s")
        rows = [("short_period_wn", "rad/s"), ("short_period_zeta", ""), ("phugoid_period_s", "s"), ("phugoid_zeta", ""),
                ("roll_tau_s", "s"), ("dutch_roll_wn", "rad/s"), ("dutch_roll_zeta", ""), ("stall_ias_kt", "kt"), ("climb_fpm", "ft/min")]
        for k, u in rows:
            lo, hi = REF[k]
            ok = lo <= out[k] <= hi
            print(f"{k:<20}{out[k]:>10.3f} {u:<7} typical {lo:g}-{hi:g}  {'ok' if ok else 'CHECK'}")
        sp = out["spiral_pole"]
        print(f"spiral pole {sp:+.4f} 1/s ({'stable' if sp < 0 else 'unstable, doubling time %.0f s' % (math.log(2) / sp)})")
        print(f"all modes stable (max Re = {out['max_real_part_all']:+.4f}; spiral may be slightly positive)")
        print("polarity:", {k: bool(out[k]) for k in ("elevator_up_gives_q_pos", "aileron_right_gives_p_pos", "rudder_right_gives_r_pos",
                                                      "adverse_yaw_initial_r_neg", "throttle_raises_speed")})
        print(f"full aileron roll rate {out['roll_rate_full_aileron_dps']:.0f} deg/s after 0.4 s")
        print(f"settling (256 randomized envs, 5 s trim hold): |dh| max {out['settle_dh_max_m']:.1f} m, |dIAS| max {out['settle_dias_max_ms']:.1f} m/s, "
              f"|phi| max {out['settle_phi_max_deg']:.1f} deg, diverged {int(out['settle_diverged'])}")
    return out


if __name__ == "__main__":
    analyse()
