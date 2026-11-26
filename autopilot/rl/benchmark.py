"""
benchmark.py
============
Классический каскадный PID-регулятор захода по ILS и стресс-бенчмарк (500 эпизодов при сильном боковом ветре,
сдвиге ветра и смещении ±220 м) для сравнения обученной PPO-политики против классической ТАУ.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from ..check import configure_fp32_eager
from ..sim.dynamics import DEG, I_E, I_H, I_N, I_PHI, I_PSI, I_THETA, I_U
from ..sim.ils_env import GS_TAN, ILSEnvConfig, ILSFlightEnv, TDZ_N_M
from .policy import ActorCriticNet


class PIDILSPilot:
    """Векторизованный каскадный классический PID-автопилот для ILS-захода, выравнивания и пробега."""

    def __init__(self, num_envs: int, device: torch.device, dt: float = 0.04) -> None:
        self.n = int(num_envs)
        self.dev = device
        self.dt = float(dt)
        self.int_loc = torch.zeros(self.n, device=device)
        self.int_gs = torch.zeros(self.n, device=device)
        self.int_ias = torch.zeros(self.n, device=device)

    def reset(self, mask: Optional[torch.Tensor] = None) -> None:
        if mask is None:
            self.int_loc.zero_()
            self.int_gs.zero_()
            self.int_ias.zero_()
        else:
            keep = ~mask
            self.int_loc.mul_(keep)
            self.int_gs.mul_(keep)
            self.int_ias.mul_(keep)

    @torch.no_grad()
    def act(self, env: ILSFlightEnv) -> torch.Tensor:
        s = env.dyn.state
        tel = env.dyn.telemetry()
        n_pos, e_pos, h = s[:, I_N], s[:, I_E], s[:, I_H]
        _, cross, _, gs_err, _, _ = env._ils_geometry(n_pos, e_pos, h)

        hdg_err = torch.remainder(env.cfg.rwy_heading_rad - tel["psi"] + math.pi, 2.0 * math.pi) - math.pi
        in_flare = (env.flare_mode > 0.5) & (h <= 18.0) & ~env.on_ground
        on_ground = env.on_ground

        # 1. Латеральный канал (LOC + упреждение курса + интеграл от бокового сноса)
        self.int_loc = (self.int_loc + cross * self.dt).clamp(-200.0, 200.0)
        intercept_hdg = (-cross * 0.008 - 0.0015 * self.int_loc).clamp(-0.6, 0.6)
        psi_cmd_err = torch.remainder(intercept_hdg + (env.cfg.rwy_heading_rad - tel["psi"]) + math.pi, 2.0 * math.pi) - math.pi
        phi_tgt = (psi_cmd_err * 1.4).clamp(-28.0 * DEG, 28.0 * DEG)
        ail = (2.8 * (phi_tgt - tel["phi"]) - 0.9 * tel["p"]).clamp(-1.0, 1.0)
        # В воздухе — демпфер рыскания и координация, на пробеге — удержание оси ВПП передней стойкой
        rud_air = (-1.6 * tel["beta"] - 0.45 * tel["r"] + 0.15 * ail).clamp(-1.0, 1.0)
        rud_ground = (4.5 * hdg_err - 0.08 * cross - 0.6 * tel["r"]).clamp(-1.0, 1.0)
        rud = torch.where(on_ground, rud_ground, rud_air)

        # 2. Вертикальный канал (глиссада 3° и выравнивание перед касанием)
        self.int_gs = (self.int_gs + gs_err * self.dt).clamp(-120.0, 120.0)
        vz_tgt = torch.where(
            in_flare,
            torch.full_like(h, -0.65),
            (-tel["ias"] * GS_TAN - 0.14 * gs_err - 0.015 * self.int_gs).clamp(-4.8, 1.8),
        )
        theta_tgt = torch.where(
            in_flare,
            torch.full_like(h, 4.5 * DEG) + (vz_tgt - tel["vz"]) * 0.05,
            ((vz_tgt - tel["vz"]) * 0.085).clamp(-12.0 * DEG, 12.0 * DEG),
        )
        elev = (2.6 * (theta_tgt - tel["theta"]) - 0.95 * tel["q"]).clamp(-1.0, 1.0)
        elev = torch.where(on_ground, torch.zeros_like(elev), elev)
        ail = torch.where(on_ground, torch.zeros_like(ail), ail)

        # 3. Автомат тяги (сброс газа в ноль на выравнивании у земли и на пробеге)
        v_tgt = torch.where(in_flare, torch.full_like(tel["ias"], env.cfg.v_touchdown), env.v_t)
        spd_err = v_tgt - tel["ias"]
        self.int_ias = (self.int_ias + spd_err * self.dt).clamp(-20.0, 20.0)
        thr_air = (-0.15 + 0.22 * spd_err + 0.04 * self.int_ias).clamp(-1.0, 1.0)
        thr = torch.where(on_ground | ((env.flare_mode > 0.5) & (h < 6.0)), torch.full_like(thr_air, -1.0), thr_air)

        return torch.stack([elev, ail, rud, thr], dim=-1)


@torch.no_grad()
def _eval_pilot(
    pilot_name: str,
    act_fn,
    env: ILSFlightEnv,
    num_episodes: int,
    dist_m: float,
    lat_offset_m: float,
    crosswind_ms: float,
    wind_shear_ms: float,
    seed: int,
    reset_fn=None,
) -> Dict[str, Any]:
    n, dev = env.num_envs, env.device
    torch.manual_seed(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)

    # Формируем общие начальные условия по числу нужных эпизодов (порциями по n)
    done_count = 0
    succ_list: List[float] = []
    surv_list: List[float] = []
    td_lat_list: List[float] = []
    td_vz_list: List[float] = []
    td_dist_list: List[float] = []
    effort_list: List[float] = []

    batches = max(1, math.ceil(num_episodes / n))
    for bi in range(batches):
        obs = env.reset_ils_scenario(dist_m=dist_m, lat_m=0.0, gs_off_m=0.0, hdg_deg=0.0, ias_ms=48.0, flare=True, seed=seed + bi)
        # Индивидуальный разброс ±lat_offset_m, курса ±22° и базовый боковой ветер
        u1 = torch.rand(n, device=dev, generator=gen) * 2.0 - 1.0
        u2 = torch.rand(n, device=dev, generator=gen) * 2.0 - 1.0
        u3 = torch.rand(n, device=dev, generator=gen)
        env.dyn.state[:, I_E] = u1 * float(lat_offset_m)
        env.dyn.state[:, I_PSI] = u2 * (22.0 * DEG)
        sign_w = torch.where(u3 < 0.5, -1.0, 1.0)
        env.dyn.wind_mean[:, 1] = sign_w * float(crosswind_ms)
        env.dyn.gust_sigma[:, :] = 1.2
        env.prev_err.copy_(env._bounded_errors())
        obs = env._compute_observation(env.dyn.telemetry())
        if reset_fn is not None:
            reset_fn()

        finished = torch.zeros(n, dtype=torch.bool, device=dev)
        ep_succ = torch.zeros(n, device=dev)
        ep_surv = torch.zeros(n, device=dev)
        ep_effort = torch.zeros(n, device=dev)
        prev_a = env.dyn.current_action().clone()
        steps_cnt = torch.zeros(n, device=dev)

        for _ in range(env.cfg.max_episode_steps + 2):
            # Сдвиг ветра (wind shear) на малой высоте < 180 м AGL
            h_cur = env.dyn.state[:, I_H]
            shear = torch.where((h_cur > 15.0) & (h_cur < 180.0), sign_w * float(wind_shear_ms) * ((180.0 - h_cur) / 165.0), 0.0)
            env.dyn.wind_mean[:, 1] = sign_w * float(crosswind_ms) + shear

            act = act_fn(obs, env)
            alive = ~finished
            ep_effort += (act - prev_a).abs().mean(dim=-1) * alive.float()
            steps_cnt += alive.float()
            prev_a = act

            obs, _, term, trunc, info = env.step(act)
            ids = info["episode_ids"]
            if ids.numel():
                sel = ~finished[ids]
                new = ids[sel]
                ok = info["episode_success"][sel]
                ep_succ[new] = ok
                ep_surv[new] = (info["time_limit"][ids][sel] | (ok > 0.5)).float()
                finished[new] = True
            if bool(finished.all()):
                break

        take = min(n, num_episodes - done_count)
        succ_list.extend(ep_succ[:take].cpu().tolist())
        surv_list.extend(ep_surv[:take].cpu().tolist())
        effort_list.extend((ep_effort[:take] / steps_cnt[:take].clamp_min(1.0)).cpu().tolist())
        td_mask = env.td_recorded[:take]
        if bool(td_mask.any()):
            td_lat_list.extend(env.td_lat[:take][td_mask].abs().cpu().tolist())
            td_vz_list.extend(env.td_vz[:take][td_mask].abs().cpu().tolist())
            td_dist_list.extend(env.td_dist_err[:take][td_mask].abs().cpu().tolist())
        done_count += take

    def _mean(xs: List[float]) -> Optional[float]:
        return round(sum(xs) / len(xs), 3) if xs else None

    return {
        "pilot": pilot_name,
        "episodes": len(succ_list),
        "success_pct": round(100.0 * sum(succ_list) / max(1, len(succ_list)), 1),
        "survival_pct": round(100.0 * sum(surv_list) / max(1, len(surv_list)), 1),
        "touchdowns": len(td_lat_list),
        "mae_td_lat_m": _mean(td_lat_list),
        "mae_td_vz_ms": _mean(td_vz_list),
        "mae_td_dist_m": _mean(td_dist_list),
        "mean_ctrl_effort": round(sum(effort_list) / max(1, len(effort_list)), 4),
    }


def run_stress_benchmark(
    ils_checkpoint: Optional[str] = None,
    num_episodes: int = 500,
    crosswind_ms: float = 8.0,
    wind_shear_ms: float = 3.5,
    lat_offset_m: float = 220.0,
    dist_m: float = 2800.0,
    device: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Сравнивает базовый PID-автопилот (и PPO-политику, если задан ILS-чекпоинт) на стресс-тестах."""
    configure_fp32_eager()
    dev = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    batch_n = min(max(1, int(num_episodes)), 256 if dev.type == "cuda" else 64)
    env = ILSFlightEnv(ILSEnvConfig(num_envs=batch_n, device=str(dev), max_episode_steps=2600, use_cuda_graph=False), seed=seed)

    pid = PIDILSPilot(batch_n, dev, dt=env.dt)
    results: List[Dict[str, Any]] = [
        _eval_pilot(
            "PID (классический)",
            lambda _obs, e: pid.act(e),
            env,
            num_episodes=num_episodes,
            dist_m=dist_m,
            lat_offset_m=lat_offset_m,
            crosswind_ms=crosswind_ms,
            wind_shear_ms=wind_shear_ms,
            seed=seed,
            reset_fn=pid.reset,
        )
    ]

    if ils_checkpoint:
        policy = ActorCriticNet.from_checkpoint(ils_checkpoint, dev)
        results.insert(
            0,
            _eval_pilot(
                f"PPO ({Path(ils_checkpoint).name})",
                lambda obs, _e: policy.get_deterministic_action(obs),
                env,
                num_episodes=num_episodes,
                dist_m=dist_m,
                lat_offset_m=lat_offset_m,
                crosswind_ms=crosswind_ms,
                wind_shear_ms=wind_shear_ms,
                seed=seed,
            ),
        )

    return {
        "conditions": {
            "episodes": int(num_episodes),
            "dist_m": float(dist_m),
            "lat_offset_m": float(lat_offset_m),
            "crosswind_ms": float(crosswind_ms),
            "wind_shear_ms": float(wind_shear_ms),
            "device": str(dev),
        },
        "results": results,
    }


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(prog="autopilot benchmark", description="Стресс-бенчмарк посадки: PPO vs PID.")
    ap.add_argument("--ils-checkpoint", default=None, help="Путь к чекпоинту ILS .pt (если не указан — тестируется только PID)")
    ap.add_argument("--episodes", type=int, default=500, help="Число стресс-эпизодов (по умолчанию 500)")
    ap.add_argument("--crosswind", type=float, default=8.0, help="Боковой ветер, м/с (по умолчанию 8.0)")
    ap.add_argument("--wind-shear", type=float, default=3.5, help="Сдвиг ветра на малой высоте, м/с (по умолчанию 3.5)")
    ap.add_argument("--lat-offset", type=float, default=220.0, help="Макс. начальное смещение по курсу ВПП, м")
    ap.add_argument("--dist", type=float, default=2800.0, help="Дистанция старта до порога ВПП, м")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--json", action="store_true", help="Вывести результат строго в JSON")
    args = ap.parse_args(argv)

    rep = run_stress_benchmark(
        ils_checkpoint=args.ils_checkpoint,
        num_episodes=args.episodes,
        crosswind_ms=args.crosswind,
        wind_shear_ms=args.wind_shear,
        lat_offset_m=args.lat_offset,
        dist_m=args.dist,
        device=args.device,
        seed=args.seed,
    )
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, allow_nan=False), flush=True)
        return
    c = rep["conditions"]
    print(f"=== Стресс-бенчмарк ({c['episodes']} эп., ветер {c['crosswind_ms']} м/с + сдвиг {c['wind_shear_ms']} м/с, ±{c['lat_offset_m']} м) ===")
    for r in rep["results"]:
        print(f"  {r['pilot']:20s} | успех {r['success_pct']:5.1f}% | выжив {r['survival_pct']:5.1f}% | "
              f"|lat|={r['mae_td_lat_m']} м | |vz|={r['mae_td_vz_ms']} м/с | |ΔTDZ|={r['mae_td_dist_m']} м | "
              f"рули={r['mean_ctrl_effort']:.4f}")
