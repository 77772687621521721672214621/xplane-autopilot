"""
diag_takeoff.py
===============
Почему взлёт не отрывается: пошаговый разбор `TakeoffFlightEnv` — что делает политика
(газ/тангаж/руль), на какой секунде и по какой причине завершается эпизод.

Два режима:

* `--mode scripted` — эталонный скриптовый пилот (полный газ, подъём передней стойки на
  Vr, затем выдерживание скорости/курса/вертикальной скорости). Если он не даёт
  `success`, проблема в среде/награде, а не в PPO.
* `--mode policy` — детерминированная политика из чекпоинта. `--elev-bias` / `--thr-bias`
  добавляют постоянное смещение к действию, чтобы проверить гипотезу «политика не тянет
  штурвал на разбеге»: при положительном `--elev-bias` отрыв должен случиться.

Примеры:
    python scripts/diag_takeoff.py --mode scripted --stage 1
    python scripts/diag_takeoff.py --checkpoint runs/takeoff_v1/checkpoints/latest.pt --stage 1
    python scripts/diag_takeoff.py --checkpoint runs/takeoff_v1/checkpoints/latest.pt --stage 1 --elev-bias 0.5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autopilot.sim.dynamics import DEG
from autopilot.sim.takeoff_env import TAKEOFF_NUM_STAGES, TakeoffEnvConfig, TakeoffFlightEnv

REASONS = ("success", "air_alt0", "air_roll", "air_pitch", "air_slow", "overrun",
           "ground_timeout", "air_timeout")


def _classify(phase: torch.Tensor, alt: torch.Tensor, roll: torch.Tensor, pitch: torch.Tensor,
              speed: torch.Tensor, dist: torch.Tensor, success: torch.Tensor,
              truncated: torch.Tensor, cfg: TakeoffEnvConfig) -> torch.Tensor:
    """Причина завершения эпизода по состоянию ПЕРЕД авто-reset (индекс в REASONS)."""
    air = phase == 1
    reason = torch.full_like(phase, len(REASONS) - 1)          # air_timeout по умолчанию
    reason = torch.where(truncated & ~air, torch.full_like(reason, REASONS.index("ground_timeout")), reason)
    reason = torch.where(air & (speed < 24.0), torch.full_like(reason, REASONS.index("air_slow")), reason)
    reason = torch.where(air & (pitch.abs() > 30 * DEG), torch.full_like(reason, REASONS.index("air_pitch")), reason)
    reason = torch.where(air & (roll.abs() > 55 * DEG), torch.full_like(reason, REASONS.index("air_roll")), reason)
    reason = torch.where(air & (alt <= 0.0), torch.full_like(reason, REASONS.index("air_alt0")), reason)
    reason = torch.where(~air & (dist > cfg.runway_length_m), torch.full_like(reason, REASONS.index("overrun")), reason)
    reason = torch.where(success, torch.full_like(reason, REASONS.index("success")), reason)
    return reason


def _scripted_action(env: TakeoffFlightEnv, spd_t: float, vz_t: float, hdg_t: float) -> torch.Tensor:
    """Эталонный пилот: полный газ на разбеге, отрыв на Vr, затем выдерживание режима."""
    c = env.cfg
    n, dev = env.num_envs, env.device
    air = env.phase == 1
    sp, vz, roll = env.speed, env.vz, env.roll
    hdg_err = env.heading - hdg_t

    thr = torch.where(air, ((spd_t - sp) * 0.4 + 0.75).clamp(0.0, 1.0), torch.ones(n, device=dev))
    elev_ground = torch.where(sp >= 0.82 * c.v_rotate_ms, torch.ones(n, device=dev),
                              torch.zeros(n, device=dev))
    elev_air = (0.2 + 1.2 * (vz_t - vz)).clamp(-0.3, 1.0)
    return torch.stack([
        torch.where(air, elev_air, elev_ground),
        (-2.0 * roll).clamp(-1.0, 1.0),
        (-2.0 * hdg_err).clamp(-1.0, 1.0),
        2.0 * thr - 1.0,
    ], dim=-1)


def _fmt_row(t: int, env: TakeoffFlightEnv, act: Optional[torch.Tensor], fin: torch.Tensor) -> str:
    alive = ~fin
    if int(alive.sum().item()) == 0:
        alive = torch.ones_like(fin)

    def m(x: torch.Tensor) -> float:
        return float(x[alive].mean().item())

    row = (f"{t * env.dt:6.1f}s  spd {m(env.speed):5.1f}  pitch {m(env.pitch) / DEG:5.1f}  "
           f"alt {m(env.alt):5.1f}  vz {m(env.vz):5.2f}  roll {m(env.roll) / DEG:5.1f}  "
           f"hdg_err {m(env.heading) / DEG:6.1f}  air {int((env.phase[alive] == 1).sum().item()):5d}")
    if act is not None:
        row += (f"  elev {m(act[:, 0]):5.2f} thr {m(0.5 * (act[:, 3] + 1.0)):4.2f}"
                f"  rud {m(act[:, 2]):5.2f}")
    return row


@torch.no_grad()
def run(mode: str, checkpoint: Optional[str], stage: int, num_envs: int, device: str,
        every: int, elev_bias: float, thr_bias: float, seed: int) -> int:
    policy = None
    if mode == "policy":
        if not checkpoint:
            print("--mode policy требует --checkpoint", file=sys.stderr)
            return 2
        from autopilot.rl.policy import ActorCriticNet
        policy = ActorCriticNet.from_checkpoint(checkpoint, device=torch.device(device))
        print(f"[diag] checkpoint={checkpoint} device={device}")

    env = TakeoffFlightEnv(TakeoffEnvConfig(num_envs=num_envs, stage=stage, device=device,
                                            mix_current=1.0), seed=seed)
    env.reset(seed=seed)
    # Без авто-reset: иначе состояние, по которому сработала терминация, уже перезаписано
    # новым эпизодом и причину падения не классифицировать.
    env._reset_ids = lambda ids: None      # type: ignore[assignment]
    n, dev = env.num_envs, env.device
    fin = torch.zeros(n, dtype=torch.bool, device=dev)
    reason = torch.full((n,), -1, dtype=torch.long, device=dev)
    success_any = torch.zeros(n, dtype=torch.bool, device=dev)
    max_alt = torch.zeros(n, device=dev)

    hdg_t = float(env.cfg.runway_heading_deg) * DEG
    print(f"[diag] mode={mode} stage={stage} envs={n} runway={env.cfg.runway_length_m:.0f} m "
          f"Vr={env.cfg.v_rotate_ms:.1f} Vlo={env.cfg.v_liftoff_ms:.1f} "
          f"tgt_ias={env.cfg.target_ias_ms:.1f}")
    print(_fmt_row(0, env, None, fin))

    t = 0
    act = None
    for t in range(env.cfg.max_episode_steps):
        if mode == "scripted":
            act = _scripted_action(env, env.cfg.target_ias_ms, 2.2, hdg_t)
        else:
            act = policy.get_deterministic_action(env._observation())
            if elev_bias or thr_bias:
                act = act.clone()
                act[:, 0] = (act[:, 0] + elev_bias).clamp(-1.0, 1.0)
                act[:, 3] = (act[:, 3] + thr_bias).clamp(-1.0, 1.0)

        phase_prev, alt_prev = env.phase.clone(), env.alt.clone()
        roll_prev, pitch_prev = env.roll.clone(), env.pitch.clone()
        spd_prev, dist_prev = env.speed.clone(), env.dist.clone()

        _, _, _, _, info = env.step(act)
        done = info["done"]
        max_alt.copy_(torch.maximum(max_alt, env.alt))
        if bool(done.any()):
            new = done & ~fin
            if bool(new.any()):
                ids = torch.nonzero(new).squeeze(-1)
                reason[ids] = _classify(phase_prev[ids], alt_prev[ids], roll_prev[ids], pitch_prev[ids],
                                        spd_prev[ids], dist_prev[ids], info["success"][ids],
                                        info["time_limit"][ids], env.cfg)
                success_any[ids] = info["success"][ids]
            fin |= done
        if (t + 1) % every == 0 or bool(fin.all()):
            print(_fmt_row(t + 1, env, act, fin))
        if bool(fin.all()):
            break

    counts = {name: 0 for name in REASONS}
    for i in torch.nonzero(fin).squeeze(-1).tolist():
        counts[REASONS[int(reason[i].item())]] += 1
    total = max(1, int(fin.sum().item()))
    print(f"\n[result] эпизодов {total}/{n} ({(t + 1) * env.dt:.1f} с), "
          f"success {float(success_any.float().mean().item()):.2f}, "
          f"max_alt {float(max_alt.mean().item()):.1f} м")
    print("[reasons] " + "  ".join(f"{k}:{v}" for k, v in counts.items() if v) +
          (f"  незавершённых:{n - total}" if total < n else ""))
    return 0 if bool(success_any.any()) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Диагностика среды взлёта (почему не отрывается)")
    ap.add_argument("--mode", choices=("scripted", "policy"), default="scripted")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--stage", type=int, default=1, choices=range(1, TAKEOFF_NUM_STAGES + 1))
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--every", type=int, default=50, help="печатать строку каждые N шагов")
    ap.add_argument("--elev-bias", type=float, default=0.0, help="смещение действия elevator (политика)")
    ap.add_argument("--thr-bias", type=float, default=0.0, help="смещение действия throttle (политика)")
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args(argv)
    return run(a.mode, a.checkpoint, a.stage, a.num_envs, a.device, a.every,
               a.elev_bias, a.thr_bias, a.seed)


if __name__ == "__main__":
    sys.exit(main())
