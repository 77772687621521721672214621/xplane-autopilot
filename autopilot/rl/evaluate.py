"""
evaluate.py
===========
Детерминированная оценка политики на фиксированном наборе целевых манёвров и прогон
одиночной 16-секундной траектории для визуального контроля в веб-пульте.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from ..check import configure_fp32_eager
from ..sim.dynamics import DEG
from ..sim.goal_env import GoalFlightEnv, GoalEnvConfig, NUM_STAGES, wrap_pi
from ..sim.ils_env import ILSFlightEnv, ILSEnvConfig, ILS_OBS_DIM
from .policy import ActorCriticNet

Goal = Tuple[float, float, float]  # (d_alt м, d_spd м/с, d_hdg град)
ILSScenario = Tuple[float, float, float, float, float, bool]  # (dist_m, lat_m, gs_off_m, hdg_deg, ias_ms, flare)

GOAL_SUITES: Dict[int, List[Goal]] = {
    1: [(0.0, 0.0, 0.0)],
    2: [(70.0, 0.0, 0.0), (-70.0, 0.0, 0.0), (35.0, 0.0, 0.0)],
    3: [(0.0, 6.0, 0.0), (0.0, -6.0, 0.0)],
    4: [(0.0, 0.0, 60.0), (0.0, 0.0, -85.0), (0.0, 0.0, 25.0)],
    5: [(60.0, 5.0, 90.0), (-80.0, -6.0, -120.0), (90.0, 8.0, -60.0), (-40.0, 4.0, 140.0)],
}

ILS_SUITES: Dict[int, List[ILSScenario]] = {
    1: [(2000.0, 0.0, 0.0, 0.0, 42.0, False)],
    2: [(2600.0, 150.0, 15.0, -20.0, 42.0, False), (2600.0, -150.0, -15.0, 20.0, 42.0, False)],
    3: [(3400.0, 80.0, 10.0, -10.0, 52.0, False), (3400.0, -80.0, -10.0, 10.0, 48.0, False)],
    4: [(1200.0, 10.0, 0.0, 0.0, 41.0, True), (1200.0, -10.0, 0.0, 0.0, 41.0, True)],
    5: [(3200.0, 220.0, 20.0, -25.0, 48.0, True), (3200.0, -220.0, -15.0, 25.0, 46.0, True)],
}


@torch.no_grad()
def run_goal(
    policy: ActorCriticNet,
    env: GoalFlightEnv,
    goal: Goal,
    seed: int = 1234,
    perturbed: bool = False,
) -> Dict[str, float]:
    """Прогоняет по одному полному эпизоду на каждую среду и считает агрегированные метрики."""
    n, dev = env.num_envs, env.device
    obs = env.reset_with_deltas(goal[0], goal[1], goal[2], seed=seed, perturbed=perturbed)

    finished = torch.zeros(n, dtype=torch.bool, device=dev)
    success = torch.zeros(n, device=dev)
    survived = torch.zeros(n, dtype=torch.bool, device=dev)
    alt_err = torch.zeros(n, device=dev)
    spd_err = torch.zeros(n, device=dev)
    hdg_err = torch.zeros(n, device=dev)

    for _ in range(env.cfg.max_episode_steps + 2):
        action = policy.get_deterministic_action(obs)
        obs, _, _, _, info = env.step(action)
        ids = info["episode_ids"]
        if ids.numel():
            sel = ~finished[ids]
            new = ids[sel]
            ep_ok = info["episode_success"][sel]
            success[new] = ep_ok
            survived[new] = info["time_limit"][ids][sel] | (ep_ok > 0.5)
            alt_err[new] = info["episode_alt_err"][sel]
            spd_err[new] = info["episode_spd_err"][sel]
            hdg_err[new] = info["episode_hdg_err_deg"][sel]
            finished[new] = True
        if bool(finished.all()):
            break

    surv_f = survived.float()
    surv_sum = surv_f.sum()
    if float(surv_sum.item()) > 0.0:
        mask = surv_f
        denom = surv_sum
    else:
        mask = finished.float()
        denom = mask.sum().clamp_min(1.0)
    return {
        "success": success.mean().item(),
        "survival": surv_f.mean().item(),
        "alt_err_m": (alt_err * mask).sum().item() / denom.item(),
        "spd_err_ms": (spd_err * mask).sum().item() / denom.item(),
        "hdg_err_deg": (hdg_err * mask).sum().item() / denom.item(),
    }


@torch.no_grad()
def simulate_trajectory(
    policy: ActorCriticNet,
    env: GoalFlightEnv,
    goal: Goal = (0.0, 0.0, 0.0),
    seed: int = 1234,
    perturbed: bool = False,
) -> Dict[str, Any]:
    """Прогоняет 1 полный эпизод (среда 0) и записывает пошаговую траекторию для графиков."""
    was_training = policy.training
    policy.eval()
    obs = env.reset_with_deltas(goal[0], goal[1], goal[2], seed=seed, perturbed=perturbed)

    target_h = float(env.h_t[0].item())
    target_v = float(env.v_t[0].item())
    target_psi_deg = float(env.psi_t[0].item()) / DEG

    t_s: List[float] = []
    h_m: List[float] = []
    ias_ms: List[float] = []
    hdg_err_deg: List[float] = []
    vz_ms: List[float] = []
    phi_deg: List[float] = []
    theta_deg: List[float] = []
    elev: List[float] = []
    ail: List[float] = []
    rud: List[float] = []
    thr: List[float] = []

    terminated = False
    truncated = False
    success = False
    fin_alt_err = 0.0
    fin_spd_err = 0.0
    fin_hdg_err = 0.0

    for step_idx in range(env.cfg.max_episode_steps):
        tel = env.dyn.telemetry()
        t_s.append(round(step_idx * env.dt, 3))
        h_m.append(round(float(tel["h"][0].item()), 2))
        ias_ms.append(round(float(tel["ias"][0].item()), 2))
        hdg_err_deg.append(round(float(wrap_pi(env.psi_t - tel["psi"])[0].item()) / DEG, 2))
        vz_ms.append(round(float(tel["vz"][0].item()), 2))
        phi_deg.append(round(float(tel["phi"][0].item()) / DEG, 2))
        theta_deg.append(round(float(tel["theta"][0].item()) / DEG, 2))

        action = policy.get_deterministic_action(obs)
        a0 = action[0].detach().cpu().tolist()
        elev.append(round(float(a0[0]), 3))
        ail.append(round(float(a0[1]), 3))
        rud.append(round(float(a0[2]), 3))
        thr.append(round(0.5 * (float(a0[3]) + 1.0), 3))

        obs, _, term, trunc, info = env.step(action)
        ep_ids = info["episode_ids"]
        if ep_ids.numel() and int((ep_ids == 0).sum().item()) > 0:
            pos = int(torch.nonzero(ep_ids == 0, as_tuple=False)[0].item())
            terminated = bool(term[0].item())
            truncated = bool(trunc[0].item())
            success = bool(float(info["episode_success"][pos].item()) > 0.5)
            fin_alt_err = float(info["episode_alt_err"][pos].item())
            fin_spd_err = float(info["episode_spd_err"][pos].item())
            fin_hdg_err = float(info["episode_hdg_err_deg"][pos].item())
            break

    policy.train(was_training)
    return {
        "goal": {"alt_delta_m": goal[0], "spd_delta_ms": goal[1], "hdg_delta_deg": goal[2], "perturbed": perturbed},
        "target_h_m": round(target_h, 2),
        "target_ias_ms": round(target_v, 2),
        "target_hdg_deg": round(target_psi_deg, 2),
        "dt_s": round(env.dt, 4),
        "steps": len(t_s),
        "terminated": terminated,
        "truncated": truncated,
        "success": success,
        "final_alt_err_m": round(fin_alt_err, 2),
        "final_spd_err_ms": round(fin_spd_err, 2),
        "final_hdg_err_deg": round(fin_hdg_err, 2),
        "series": {
            "t_s": t_s,
            "h_m": h_m,
            "ias_ms": ias_ms,
            "hdg_err_deg": hdg_err_deg,
            "vz_ms": vz_ms,
            "phi_deg": phi_deg,
            "theta_deg": theta_deg,
            "elev": elev,
            "ail": ail,
            "rud": rud,
            "thr": thr,
        },
    }


@torch.no_grad()
def run_ils_scenario(
    policy: ActorCriticNet,
    env: ILSFlightEnv,
    scen: ILSScenario,
    seed: int = 1234,
) -> Dict[str, float]:
    """Прогоняет один детерминированный сценарий захода/посадки по ILS."""
    n, dev = env.num_envs, env.device
    dist_m, lat_m, gs_off_m, hdg_deg, ias_ms, flare = scen
    obs = env.reset_ils_scenario(dist_m, lat_m, gs_off_m, hdg_deg, ias_ms=ias_ms, flare=flare, seed=seed)

    finished = torch.zeros(n, dtype=torch.bool, device=dev)
    success = torch.zeros(n, device=dev)
    survived = torch.zeros(n, dtype=torch.bool, device=dev)
    alt_err = torch.zeros(n, device=dev)
    spd_err = torch.zeros(n, device=dev)
    hdg_err = torch.zeros(n, device=dev)

    for _ in range(env.cfg.max_episode_steps + 2):
        action = policy.get_deterministic_action(obs)
        obs, _, _, _, info = env.step(action)
        ids = info["episode_ids"]
        if ids.numel():
            sel = ~finished[ids]
            new = ids[sel]
            ep_ok = info["episode_success"][sel]
            success[new] = ep_ok
            survived[new] = info["time_limit"][ids][sel] | (ep_ok > 0.5)
            alt_err[new] = info["episode_alt_err"][sel]
            spd_err[new] = info["episode_spd_err"][sel]
            hdg_err[new] = info["episode_hdg_err_deg"][sel]
            finished[new] = True
        if bool(finished.all()):
            break

    surv_f = survived.float()
    mask = surv_f if float(surv_f.sum().item()) > 0.0 else finished.float()
    denom = mask.sum().clamp_min(1.0).item()
    return {
        "success": success.mean().item(),
        "survival": surv_f.mean().item(),
        "alt_err_m": (alt_err * mask).sum().item() / denom,
        "spd_err_ms": (spd_err * mask).sum().item() / denom,
        "hdg_err_deg": (hdg_err * mask).sum().item() / denom,
    }


def evaluate_stages(
    policy: ActorCriticNet,
    env: Any,
    stages: Sequence[int],
    seed: int = 1234,
    verbose: bool = False,
    perturbed: bool = False,
) -> Dict[int, Dict[str, float]]:
    """Средние метрики по всем тестовым сценариям каждого выбранного этапа (Goal или ILS)."""
    was_training = policy.training
    policy.eval()
    is_ils = isinstance(env, ILSFlightEnv)
    out: Dict[int, Dict[str, float]] = {}
    for s in stages:
        rows = []
        if is_ils:
            for gi, scen in enumerate(ILS_SUITES[s]):
                m = run_ils_scenario(policy, env, scen, seed=seed + gi)
                rows.append(m)
                if verbose:
                    print(f"  ils s{s} dist={scen[0]:.0f}m lat={scen[1]:+.0f}m flare={scen[5]} | "
                          f"success={m['success']:.2f} survive={m['survival']:.2f} "
                          f"|gs|={m['alt_err_m']:.1f}m |spd|={m['spd_err_ms']:.2f} |hdg|={m['hdg_err_deg']:.1f}deg")
        else:
            for gi, goal in enumerate(GOAL_SUITES[s]):
                m = run_goal(policy, env, goal, seed=seed + gi, perturbed=perturbed)
                rows.append(m)
                if verbose:
                    print(f"  stage {s} goal alt={goal[0]:+6.0f}m spd={goal[1]:+5.1f}m/s hdg={goal[2]:+6.0f}deg | "
                          f"success={m['success']:.2f} survive={m['survival']:.2f} "
                          f"|alt|={m['alt_err_m']:.1f}m |spd|={m['spd_err_ms']:.2f} |hdg|={m['hdg_err_deg']:.1f}deg")
        out[s] = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
    policy.train(was_training)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Оценка обученного чекпоинта на целевых сценариях.")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--stages", type=int, nargs="*", default=list(range(1, NUM_STAGES + 1)))
    ap.add_argument("--alt-delta", type=float, default=None)
    ap.add_argument("--spd-delta", type=float, default=0.0)
    ap.add_argument("--hdg-delta", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default=None)
    ap.add_argument("--trajectory", action="store_true", help="прогнать 1 эпизод и вернуть пошаговую траекторию в JSON")
    ap.add_argument("--perturbed", action="store_true", help="добавить стартовые возмущения при оценке и --trajectory")
    ap.add_argument("--json-out", default=None, help="путь для записи JSON-результата (опционально)")
    args = ap.parse_args(argv)

    configure_fp32_eager()
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    policy = ActorCriticNet.from_checkpoint(args.checkpoint, device)

    is_ils = policy.obs_dim == ILS_OBS_DIM
    if args.trajectory:
        if is_ils:
            from ..bridge.mission import simulate_mission_trajectory
            traj = simulate_mission_trajectory(ils_ckpt=args.checkpoint, perturbed=args.perturbed, device=str(device), seed=args.seed)
        else:
            goal = (args.alt_delta or 0.0, args.spd_delta, args.hdg_delta)
            env = GoalFlightEnv(GoalEnvConfig(num_envs=1, device=str(device)), seed=args.seed)
            traj = simulate_trajectory(policy, env, goal=goal, seed=args.seed, perturbed=args.perturbed)
        text = json.dumps(traj, allow_nan=False)
        if args.json_out:
            Path(args.json_out).write_text(text)
        else:
            print(text, flush=True)
        return

    env = (
        ILSFlightEnv(ILSEnvConfig(num_envs=args.num_envs, device=str(device)), seed=args.seed)
        if is_ils else
        GoalFlightEnv(GoalEnvConfig(num_envs=args.num_envs, device=str(device)), seed=args.seed)
    )

    if args.alt_delta is not None and not is_ils:
        goal = (args.alt_delta, args.spd_delta, args.hdg_delta)
        print(f"custom goal alt={goal[0]:+.0f} m, spd={goal[1]:+.1f} m/s, hdg={goal[2]:+.0f} deg")
        print(run_goal(policy, env, goal, seed=args.seed, perturbed=args.perturbed))
    else:
        evaluate_stages(policy, env, args.stages, seed=args.seed, verbose=True, perturbed=args.perturbed)


if __name__ == "__main__":
    main()
