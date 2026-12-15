"""
diag_ils_s2.py
==============
Почему эпизоды этапа ILS не выживают: прогон детерминированной политики на
сценариях `evaluate.ILS_SUITES` с замером ошибок в момент прохода ворот и
классификацией причины терминации каждого эпизода.

Пример:
    python scripts/diag_ils_s2.py --checkpoint runs/ils_v7_from_v1/checkpoints/best.pt --stage 2
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autopilot.check import configure_fp32_eager
from autopilot.rl.evaluate import ILS_SUITES
from autopilot.rl.policy import ActorCriticNet
from autopilot.sim.dynamics import DEG, I_E, I_H, I_N
from autopilot.sim.ils_env import LOC_ANT_N_M, RWY_HALF_WIDTH_M, ILSEnvConfig, ILSFlightEnv

PRIORITY = ("success", "gate", "roll", "pitch", "stall", "overspeed",
            "corridor", "runway", "diverged", "time_limit")


def _gate_ok(env: ILSFlightEnv, n_pos, s, h, tel) -> torch.Tensor:
    dist_tdz, cross, _, gs_err, _, _ = env._ils_geometry(n_pos, s[:, I_E], h)
    spd_err = tel["ias"] - env.v_t
    st = env.stage_id
    return ((cross.abs() <= env._tol_lat_t[st]) & (gs_err.abs() <= env._tol_gs_t[st])
            & (spd_err.abs() <= env._tol_spd_t[st]))


def _run_scenario(policy, env, stage: int, scen, seed: int, device) -> None:
    dist_m, lat_m, gs_off_m, hdg_deg, ias_ms, flare = scen
    obs = env.reset_ils_scenario(dist_m, lat_m, gs_off_m, hdg_deg,
                                 ias_ms=ias_ms, flare=flare, seed=seed)
    env.stage_id.fill_(int(stage))

    n, dev = env.num_envs, env.device
    # Без авто-reset: иначе состояние, по которому сработала терминация, уже перезаписано
    # новым эпизодом и причину падения не классифицировать.
    env._reset_masked = lambda *a, **k: None     # type: ignore[assignment]
    prev_n = env.dyn.state[:, I_N].clone()
    gate_seen = torch.zeros(n, dtype=torch.bool, device=dev)
    gate_vals = torch.zeros((n, 3), device=dev)
    reason = torch.zeros(n, dtype=torch.long, device=dev)
    finished = torch.zeros(n, dtype=torch.bool, device=dev)
    steps = 0

    c = env.cfg
    for steps in range(c.max_episode_steps + 2):
        obs, _, _, _, info = env.step(policy.get_deterministic_action(obs))
        s, tel = env.dyn.state, env.dyn.telemetry()
        n_pos, h, e_pos = s[:, I_N], s[:, I_H], s[:, I_E]
        crossed = (~gate_seen) & (prev_n < 0.0) & (n_pos >= 0.0)
        if bool(crossed.any()):
            _, cross, _, gs_err, _, _ = env._ils_geometry(n_pos, e_pos, h)
            gate_vals[crossed, 0] = cross[crossed]
            gate_vals[crossed, 1] = gs_err[crossed]
            gate_vals[crossed, 2] = (tel["ias"] - env.v_t)[crossed]
            gate_seen |= crossed
        prev_n = n_pos.clone()

        done = info["done"] & ~finished
        if bool(done.any()):
            air = ~env.on_ground
            phi, theta, ias = tel["phi"], tel["theta"], tel["ias"]
            # Успех берём из среды, а не из допусков ворот на конечном состоянии:
            # жёсткое касание при попадании в ворота раньше считалось «success».
            success_now = torch.zeros(env.num_envs, device=env.device)
            ids = info["episode_ids"]
            if ids.numel():
                success_now[ids] = info["episode_success"]
            flare_done = done & (env.flare_mode > 0.5)
            if bool(flare_done.any()):
                vzz = tel["vz"][flare_done]
                hdg = (env.cfg.rwy_heading_rad - tel["psi"][flare_done] + math.pi) % (2 * math.pi) - math.pi
                print(f"  касание/пробег: n={n_pos[flare_done].mean():.0f}м "
                      f"|cross|={e_pos[flare_done].abs().mean():.1f}м vz={vzz.mean():.2f} "
                      f"(|vz|max {vzz.abs().max():.2f}) ias={tel['ias'][flare_done].mean():.1f} "
                      f"|hdg|={hdg.abs().mean() / DEG:.1f} (max {hdg.abs().max() / DEG:.1f}) "
                      f"phi={tel['phi'][flare_done].abs().max() / DEG:.1f} "
                      f"success={int((success_now > 0.5)[flare_done].sum())}/{int(flare_done.sum())}", flush=True)
            ok = gate_seen & _gate_ok(env, n_pos, s, h, tel)
            masks: Dict[str, torch.Tensor] = {
                "success": info["done"] & ~info["time_limit"] & (success_now > 0.5),
                "roll": air & (phi.abs() > c.max_roll_deg * DEG),
                "pitch": air & (theta.abs() > c.max_pitch_deg * DEG),
                "stall": air & (ias < c.stall_airspeed),
                "overspeed": air & (ias > c.overspeed_airspeed),
                "corridor": air & ((e_pos.abs() > c.max_cross_track_m) | (n_pos > LOC_ANT_N_M)),
                "runway": env.on_ground & ((e_pos.abs() > RWY_HALF_WIDTH_M) | (n_pos > c.rwy_length_m)),
                "diverged": env.dyn.diverged,
                "time_limit": info["time_limit"],
            }
            pending = done.clone()
            for i, name in enumerate(PRIORITY, start=1):
                m = masks.get(name)
                if m is None:
                    continue
                sel = pending & m
                reason[sel] = i
                pending &= ~sel
            reason[pending] = PRIORITY.index("gate") + 1   # терминация без явной маски = плохие ворота
            finished |= done
        if bool(finished.all()):
            break

    tol_lat = float(env._tol_lat_t[int(stage)].item())
    tol_gs = float(env._tol_gs_t[int(stage)].item())
    tol_spd = float(env._tol_spd_t[int(stage)].item())
    print(f"stage {stage} dist={dist_m:.0f} lat={lat_m:+.0f} gs_off={gs_off_m:+.0f} hdg={hdg_deg:+.0f} "
          f"ias={ias_ms:.0f} flare={int(flare)} | steps={steps} finished={int(finished.sum())}/{n} "
          f"gates={int(gate_seen.sum())}", flush=True)
    if bool(gate_seen.any()):
        g = gate_vals[gate_seen]
        print(f"  ворота: |cross|={g[:, 0].abs().mean():.1f}m (допуск {tol_lat:.0f}, max {g[:, 0].abs().max():.1f}) | "
              f"|gs|={g[:, 1].abs().mean():.1f}m (допуск {tol_gs:.0f}, max {g[:, 1].abs().max():.1f}) | "
              f"|spd|={g[:, 2].abs().mean():.2f} (допуск {tol_spd:.0f}, max {g[:, 2].abs().max():.2f})", flush=True)
    names = ["—"] + list(PRIORITY)
    counts = {names[i]: int((reason == i).sum()) for i in range(1, len(names)) if int((reason == i).sum())}
    total = sum(counts.values()) or 1
    print("  причины: " + ", ".join(f"{k}={v} ({100 * v // total}%)" for k, v in counts.items()), flush=True)


def analyse(checkpoint: str, stage: int, num_envs: int, device: str, seed: int) -> None:
    configure_fp32_eager()
    policy = ActorCriticNet.from_checkpoint(checkpoint, torch.device(device))
    env = ILSFlightEnv(ILSEnvConfig(num_envs=num_envs, device=device, use_cuda_graph=False), seed=seed)
    for scen in ILS_SUITES[stage]:
        _run_scenario(policy, env, stage, scen, seed, device)


def main() -> None:
    ap = argparse.ArgumentParser(description="Диагностика причин провала этапа ILS.")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--stage", type=int, default=2)
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    analyse(args.checkpoint, int(args.stage), int(args.num_envs), str(args.device), int(args.seed))


if __name__ == "__main__":
    main()
