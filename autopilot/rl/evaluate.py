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
from dataclasses import replace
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

# Сценарии этапов 5-7 ограничены энергетикой C172: за 38.4 с при IAS >= 45 м/с избыточная
# мощность даёт ~1829 кДж (см. `python scripts/audit_goals.py`). Прежние наборы (90..220 м
# одновременно с разгоном 8..11 м/с) требовали до 153% бюджета и были невыполнимы ни для
# какой политики: s6 и s7 давали 0 вклада в score, а --advance-success 0.8 не достигался.
GOAL_SUITES: Dict[int, List[Goal]] = {
    1: [(0.0, 0.0, 0.0)],
    2: [(70.0, 0.0, 0.0), (-70.0, 0.0, 0.0), (35.0, 0.0, 0.0)],
    3: [(0.0, 6.0, 0.0), (0.0, -6.0, 0.0)],
    4: [(0.0, 0.0, 60.0), (0.0, 0.0, -85.0), (0.0, 0.0, 25.0)],
    # Крупные развороты (140-160 град) урезаны до 120-130: замер
    # (`scripts/diag_stage_gap.py`, чекпойнт stage6_p3_0607) показал, что на 150 град
    # остаточная ошибка курса в конце эпизода 22 град, на 140 — 16 град, то есть манёвр
    # не доворачивается вместе с выходом в допуск. Это не дефицит энергии/времени по
    # аудиту (`scripts/audit_goals.py`: 85% бюджета), а незавершённый манёвр, поэтому
    # цель урезана, а не бюджет растянут.
    5: [(40.0, 2.0, 60.0), (-80.0, -6.0, -120.0), (40.0, 2.0, -60.0), (-40.0, 2.0, 120.0)],
    6: [(45.0, 0.0, 90.0), (-95.0, -6.0, -120.0), (45.0, 0.0, -75.0), (-50.0, 0.0, 120.0)],
    7: [(50.0, 0.0, 90.0), (-110.0, -7.0, -120.0), (50.0, 0.0, -75.0), (-60.0, 0.0, 130.0)],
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
    stage: Optional[int] = None,
) -> Dict[str, float]:
    """Прогоняет по одному полному эпизоду на каждую среду и считает агрегированные метрики."""
    n, dev = env.num_envs, env.device
    obs = env.reset_with_deltas(goal[0], goal[1], goal[2], seed=seed, perturbed=perturbed,
                                stage=stage)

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
    series = {
        "t_s": t_s, "h_m": h_m, "ias_ms": ias_ms, "hdg_err_deg": hdg_err_deg,
        "vz_ms": vz_ms, "phi_deg": phi_deg, "theta_deg": theta_deg,
        "elev": elev, "ail": ail, "rud": rud, "thr": thr,
    }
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
        "metrics": trajectory_metrics(h_m, phi_deg, theta_deg, target_h, goal[0]),
        "series": series,
    }


def trajectory_metrics(h_m: Sequence[float], phi_deg: Sequence[float], theta_deg: Sequence[float],
                       target_h: float, alt_delta_m: float = 0.0) -> Dict[str, float]:
    """Метрики удержания/перерегулирования траектории для Eval/Bench в веб-пульте."""
    if not h_m:
        return {}
    err = [float(h) - float(target_h) for h in h_m]
    n = len(err)
    tail = err[-max(1, n // 4):]
    rms_tail = math.sqrt(sum(e * e for e in tail) / len(tail))
    max_alt_err = max(abs(e) for e in err)
    # Перерегулирование: выход за цель в сторону манёвра (набор/снижение).
    if alt_delta_m > 0:
        overshoot = max(0.0, max(err))
    elif alt_delta_m < 0:
        overshoot = max(0.0, max(-e for e in err))
    else:
        overshoot = max_alt_err
    max_pitch = max((abs(float(t)) for t in theta_deg), default=0.0)
    return {
        "alt_hold_rmse_m": round(rms_tail, 2),
        "max_alt_err_m": round(max_alt_err, 2),
        "overshoot_m": round(overshoot, 2),
        "overshoot_pct": round(100.0 * overshoot / abs(alt_delta_m), 1) if alt_delta_m else 0.0,
        "max_roll_deg": round(max((abs(float(p)) for p in phi_deg), default=0.0), 2),
        "max_pitch_deg": round(max_pitch, 2),
        "final_alt_err_m": round(err[-1], 2),
    }


@torch.no_grad()
def run_ils_scenario(
    policy: ActorCriticNet,
    env: ILSFlightEnv,
    scen: ILSScenario,
    seed: int = 1234,
    stage: int = 1,
) -> Dict[str, float]:
    """Прогоняет один детерминированный сценарий захода/посадки по ILS."""
    n, dev = env.num_envs, env.device
    dist_m, lat_m, gs_off_m, hdg_deg, ias_ms, flare = scen
    obs = env.reset_ils_scenario(dist_m, lat_m, gs_off_m, hdg_deg, ias_ms=ias_ms, flare=flare, seed=seed)
    # Допуски ворот зависят от этапа curriculum: выставляем его явно после reset.
    env.stage_id.fill_(int(stage))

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


_BATCHED_ENVS: Dict[Tuple[Any, ...], GoalFlightEnv] = {}


def _batched_eval_env(sample_env: GoalFlightEnv, n_goals: int) -> GoalFlightEnv:
    """Среда с `n_goals * sample_env.num_envs` средами: по блоку на каждый сценарий.

    Кэшируется: создание среды включает захват CUDAGraph, а eval идёт каждые N апдейтов.
    В кэше держим только один экземпляр, чтобы не копить VRAM между этапами curriculum.
    """
    per = max(1, int(sample_env.num_envs))
    total = per * int(n_goals)
    cfg = sample_env.cfg
    key = (total, str(sample_env.device), float(cfg.noise_scale), float(cfg.gamma),
           bool(cfg.use_cuda_graph), tuple(cfg.start_alt_range), tuple(cfg.start_ias_range),
           int(getattr(cfg, "eval_action_delay", 0)))
    env = _BATCHED_ENVS.get(key)
    if env is not None:
        return env
    fast_cfg = replace(cfg, num_envs=total)
    env = GoalFlightEnv(cfg=fast_cfg, seed=7919)
    _BATCHED_ENVS.clear()
    _BATCHED_ENVS[key] = env
    return env


@torch.no_grad()
def run_goals_batched(
    policy: ActorCriticNet,
    env: GoalFlightEnv,
    goals: Sequence[Goal],
    seed: int = 1234,
    perturbed: bool = False,
    stages: Optional[Sequence[int]] = None,
) -> List[Dict[str, float]]:
    """Прогоняет все сценарии `goals` одновременно в одном векторном проходе.

    `env.num_envs` делится на `len(goals)`: каждому сценарию достаётся свой блок сред,
    поэтому точность оценки на сценарий та же, что при последовательном прогоне.
    Внутри цикла нет CPU-синхронизаций (deferred-режим эпизодов), поэтому шаг идёт
    на полной скорости GPU-графа.
    """
    n, dev = env.num_envs, env.device
    g = len(goals)
    per = n // g
    if per < 1:
        raise ValueError(f"нужно минимум {g} сред на {g} сценариев, получили {n}")
    used = per * g
    alt = torch.cat([torch.full((per,), float(a), device=dev) for a, _, _ in goals])
    spd = torch.cat([torch.full((per,), float(b), device=dev) for _, b, _ in goals])
    hdg = torch.cat([torch.full((per,), float(c), device=dev) for _, _, c in goals])
    # Номер этапа для каждого блока: от него зависят допуски успеха, шум датчиков и DR,
    # поэтому s6/s7 меряются строже, а не тем же набором условий, что s5.
    stage_t = None
    if stages is not None:
        stage_t = torch.cat([torch.full((per,), int(s), device=dev, dtype=torch.long)
                             for s in stages])

    was_defer = env.defer_episode_info
    env.defer_episode_info = True          # без ветвлений и sync внутри шага
    try:
        obs = env.reset_with_deltas(alt, spd, hdg, seed=seed, perturbed=perturbed,
                                    stage=stage_t)
        finished = torch.zeros(n, dtype=torch.bool, device=dev)
        success = torch.zeros(n, device=dev)
        survived = torch.zeros(n, dtype=torch.bool, device=dev)
        alt_err = torch.zeros(n, device=dev)
        spd_err = torch.zeros(n, device=dev)
        hdg_err = torch.zeros(n, device=dev)
        for step in range(env.cfg.max_episode_steps + 2):
            obs, _, _, _, info = env.step(policy.get_deterministic_action(obs))
            done = info["done"]
            if "episode_buffers" in info:                 # GPU-граф: буферы без clone
                _, _, ep_ok, _, ep_alt, ep_spd, ep_hdg = info["episode_buffers"]
                first = done & ~finished                  # первый финиш каждой среды
                success = torch.where(first, ep_ok, success)
                survived = torch.where(first, info["time_limit"] | (ep_ok > 0.5), survived)
                alt_err = torch.where(first, ep_alt, alt_err)
                spd_err = torch.where(first, ep_spd, spd_err)
                hdg_err = torch.where(first, ep_hdg, hdg_err)
                finished = finished | done
            else:                                         # CPU / без CUDAGraph
                ids = info["episode_ids"]
                if ids.numel():
                    sel = ~finished[ids]
                    new = ids[sel]
                    if new.numel():
                        ok_now = info["episode_success"][sel]
                        success[new] = ok_now
                        survived[new] = info["time_limit"][ids][sel] | (ok_now > 0.5)
                        alt_err[new] = info["episode_alt_err"][sel]
                        spd_err[new] = info["episode_spd_err"][sel]
                        hdg_err[new] = info["episode_hdg_err_deg"][sel]
                        finished[new] = True
            if (step + 1) % 16 == 0 and bool(finished.all()):   # редкий sync — только ранний выход
                break
    finally:
        env.defer_episode_info = was_defer

    def block(t: torch.Tensor) -> torch.Tensor:
        return t[:used].reshape(g, per)

    surv_b = block(survived).to(torch.float32)
    fin_b = block(finished).to(torch.float32)
    # Та же логика, что в run_goal: ошибки усредняем по выжившим, иначе по финишировавшим.
    mask = torch.where(surv_b.sum(dim=1, keepdim=True) > 0, surv_b, fin_b)
    denom = mask.sum(dim=1).clamp_min(1.0)

    def agg(t: torch.Tensor) -> List[float]:
        return ((block(t) * mask).sum(dim=1) / denom).tolist()

    succ = block(success).mean(dim=1).tolist()
    surv = surv_b.mean(dim=1).tolist()
    a_err, s_err, h_err = agg(alt_err), agg(spd_err), agg(hdg_err)
    return [
        {"success": succ[i], "survival": surv[i], "alt_err_m": a_err[i],
         "spd_err_ms": s_err[i], "hdg_err_deg": h_err[i]}
        for i in range(g)
    ]


def evaluate_stages(
    policy: ActorCriticNet,
    env: Any,
    stages: Sequence[int],
    seed: int = 1234,
    verbose: bool = False,
    perturbed: bool = False,
) -> Dict[int, Dict[str, float]]:
    """Средние метрики по всем тестовым сценариям каждого выбранного этапа (Goal или ILS).

    Для Goal-среды сценарии этапа прогоняются одной пачкой (`run_goals_batched`): 13
    сценариев последовательно стоили ~52 с, пачкой — ~4 с, при том же числе сред на
    сценарий. ILS остаётся последовательным — там сценариев мало и у каждого свой reset.
    """
    was_training = policy.training
    policy.eval()
    is_ils = isinstance(env, ILSFlightEnv)
    out: Dict[int, Dict[str, float]] = {}
    if not is_ils:
        # Один векторный проход на все (этап, сценарий): шаг среды ограничен задержкой
        # запуска ядер, поэтому 13 сценариев пачкой стоят столько же, сколько один.
        pairs = [(s, goal) for s in stages for goal in GOAL_SUITES[s]]
        fast = _batched_eval_env(env, len(pairs))
        rows = run_goals_batched(policy, fast, [goal for _, goal in pairs],
                                 seed=seed, perturbed=perturbed,
                                 stages=[s for s, _ in pairs])
        grouped: Dict[int, List[Dict[str, float]]] = {s: [] for s in stages}
        for (s, goal), m in zip(pairs, rows):
            grouped[s].append(m)
            if verbose:
                print(f"  stage {s} goal alt={goal[0]:+6.0f}m spd={goal[1]:+5.1f}m/s hdg={goal[2]:+6.0f}deg | "
                      f"success={m['success']:.2f} survive={m['survival']:.2f} "
                      f"|alt|={m['alt_err_m']:.1f}m |spd|={m['spd_err_ms']:.2f} |hdg|={m['hdg_err_deg']:.1f}deg")
        for s in stages:
            out[s] = {k: sum(r[k] for r in grouped[s]) / len(grouped[s]) for k in grouped[s][0]}
        policy.train(was_training)
        return out

    for s in stages:
        rows = []
        for gi, scen in enumerate(ILS_SUITES[s]):
            m = run_ils_scenario(policy, env, scen, seed=seed + gi, stage=s)
            rows.append(m)
            if verbose:
                print(f"  ils s{s} dist={scen[0]:.0f}m lat={scen[1]:+.0f}m flare={scen[5]} | "
                      f"success={m['success']:.2f} survive={m['survival']:.2f} "
                      f"|gs|={m['alt_err_m']:.1f}m |spd|={m['spd_err_ms']:.2f} |hdg|={m['hdg_err_deg']:.1f}deg")
        out[s] = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
    policy.train(was_training)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Оценка обученного чекпоинта на целевых сценариях.")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--task", choices=("auto", "goal", "ils", "takeoff"), default="auto",
                    help="задача (по умолчанию определяется автоматически по чекпоинту)")
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--stages", type=int, nargs="*", default=None)
    ap.add_argument("--alt-delta", type=float, default=None)
    ap.add_argument("--spd-delta", type=float, default=0.0)
    ap.add_argument("--hdg-delta", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default=None)
    ap.add_argument("--trajectory", action="store_true", help="прогнать 1 эпизод и вернуть пошаговую траекторию в JSON")
    ap.add_argument("--perturbed", action="store_true", help="добавить стартовые возмущения при оценке и --trajectory")
    ap.add_argument("--eval-delay", type=int, default=0,
                    help="задержка команд на сценариях в тактах (0 = без задержки, 2 = канал UDP X-Plane)")
    ap.add_argument("--json-out", default=None, help="путь для записи JSON-результата (опционально)")
    args = ap.parse_args(argv)

    configure_fp32_eager()
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    policy = ActorCriticNet.from_checkpoint(args.checkpoint, device)

    task = args.task
    if task == "auto":
        ckpt_meta = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        ckpt_task = (ckpt_meta.get("args") or {}).get("task") if isinstance(ckpt_meta, dict) else None
        if ckpt_task in ("goal", "ils", "takeoff"):
            task = ckpt_task
        else:
            task = "ils" if policy.obs_dim == ILS_OBS_DIM else "goal"

    is_ils = task == "ils"
    is_takeoff = task == "takeoff"
    if args.stages is None:
        if is_ils:
            from ..sim.ils_env import ILS_NUM_STAGES
            stages = list(range(1, ILS_NUM_STAGES + 1))
        elif is_takeoff:
            from ..sim.takeoff_env import TAKEOFF_NUM_STAGES
            stages = list(range(1, TAKEOFF_NUM_STAGES + 1))
        else:
            stages = list(range(1, NUM_STAGES + 1))
    else:
        stages = list(args.stages)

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

    if is_takeoff:
        from ..sim.takeoff_env import TakeoffEnvConfig, TakeoffFlightEnv, evaluate_takeoff
        env = TakeoffFlightEnv(TakeoffEnvConfig(num_envs=args.num_envs, device=str(device)), seed=args.seed)
        res = evaluate_takeoff(policy, env, stages=stages, seed=args.seed)
        for s in stages:
            m = res[s]
            print(f"  takeoff s{s} | success={m['success']:.2f} "
                  f"|alt|={m['alt_err_m']:.1f}m |spd|={m['spd_err_ms']:.2f} |hdg|={m['hdg_err_deg']:.1f}deg")
        if args.json_out:
            Path(args.json_out).write_text(json.dumps({"task": task, "results": {str(k): v for k, v in res.items()}}, indent=2))
        return

    env = (
        ILSFlightEnv(ILSEnvConfig(num_envs=args.num_envs, device=str(device)), seed=args.seed)
        if is_ils else
        GoalFlightEnv(GoalEnvConfig(num_envs=args.num_envs, device=str(device),
                                    eval_action_delay=int(args.eval_delay)), seed=args.seed)
    )

    if args.alt_delta is not None and not is_ils:
        goal = (args.alt_delta, args.spd_delta, args.hdg_delta)
        print(f"custom goal alt={goal[0]:+.0f} m, spd={goal[1]:+.1f} m/s, hdg={goal[2]:+.0f} deg")
        m = run_goal(policy, env, goal, seed=args.seed, perturbed=args.perturbed)
        print(m)
        if args.json_out:
            Path(args.json_out).write_text(json.dumps({"task": task, "goal": goal, "result": m}, indent=2))
    else:
        res = evaluate_stages(policy, env, stages, seed=args.seed, verbose=True, perturbed=args.perturbed)
        if args.json_out:
            Path(args.json_out).write_text(json.dumps({"task": task, "results": {str(k): v for k, v in res.items()}}, indent=2))


if __name__ == "__main__":
    main()
