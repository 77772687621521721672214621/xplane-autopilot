"""
bc.py
=====
Лёгкий BC-тюнинг политики по логам X-Plane 11 (JSONL из `autopilot bridge --record`).

Формат строки (лишние поля игнорируются):
    {"obs": [24 числа], "act": [elev, ail, rud, throttle] в [-1,1], ...}

Обучение — supervised MSE по детерминированному действию tanh(mean). Это не заменяет
PPO, а быстро подтягивает форму кривой управления под конкретный самолёт/джойстик.

Запуск:
    python -m autopilot bc --data xplane.jsonl --checkpoint stage_4_done.pt \
        --out stage_5_xplane.pt
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from ..sim.goal_env import ACT_DIM, GOAL_OBS_DIM
from .policy import ActorCriticNet
from .state import CKPT_VERSION, check_meta


def load_jsonl_dataset(path: str, obs_dim: int = GOAL_OBS_DIM,
                       act_dim: int = ACT_DIM,
                       obs_key: str = "obs") -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Читает obs/act из JSONL, отбрасывая битые/несовместимые строки."""
    obs_rows: List[List[float]] = []
    act_rows: List[List[float]] = []
    skipped = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            if not isinstance(rec, dict):
                skipped += 1
                continue
            # obs_key="obs_takeoff" — наблюдение политики взлёта (AGL, theta=pitch+gamma).
            obs = rec.get(obs_key) if obs_key in rec else rec.get("obs", rec.get("observation"))
            act = rec.get("act", rec.get("manual"))
            if not isinstance(obs, (list, tuple)) or not isinstance(act, (list, tuple)):
                skipped += 1
                continue
            if len(obs) != obs_dim or len(act) != act_dim:
                skipped += 1
                continue
            try:
                o = [float(x) for x in obs]
                a = [max(-1.0, min(1.0, float(x))) for x in act]
            except (TypeError, ValueError):
                skipped += 1
                continue
            if not all(math.isfinite(x) for x in o + a):
                skipped += 1
                continue
            obs_rows.append(o)
            act_rows.append(a)
    if not obs_rows:
        raise ValueError(f"no usable samples in {path} (skipped {skipped})")
    return (torch.tensor(obs_rows, dtype=torch.float32),
            torch.tensor(act_rows, dtype=torch.float32),
            skipped)


def _load_policy(path: str, device: torch.device) -> Tuple[ActorCriticNet, Dict[str, Any]]:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck.get("policy_config")
    if not isinstance(cfg, dict) or "model" not in ck:
        raise ValueError(f"{path} is not a policy checkpoint (no policy_config/model)")
    net = ActorCriticNet(**cfg).to(device)
    net.load_state_dict(ck["model"])
    if "ckpt_version" in ck:
        check_meta(ck, int(cfg.get("obs_dim", GOAL_OBS_DIM)), int(ck.get("obs_spec_version", 2)))
    return net, ck


@torch.no_grad()
def evaluate_bc(net: ActorCriticNet, obs: torch.Tensor, act: torch.Tensor,
                weights: torch.Tensor) -> float:
    net.eval()
    pred = torch.tanh(net(obs)[0])
    return float((weights * (pred - act) ** 2).mean().item())


def train_bc(
    checkpoint: str,
    data: str,
    out: str,
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 1e-4,
    device: Optional[str] = None,
    val_split: float = 0.1,
    freeze_trunk: bool = False,
    throttle_weight: float = 1.0,
    seed: int = 0,
    verbose: bool = True,
    obs_key: str = "obs",
) -> Dict[str, Any]:
    """Дообучает политику supervised-регрессией на записанных действиях."""
    dev = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    net, src_ck = _load_policy(checkpoint, dev)
    obs, act, skipped = load_jsonl_dataset(data, net.obs_dim, net.act_dim, obs_key=obs_key)
    obs, act = obs.to(dev), act.to(dev)
    n = obs.shape[0]
    if n < 8:
        raise ValueError(f"too few samples for BC: {n}")

    if freeze_trunk:
        for p in net.backbone.parameters():
            p.requires_grad_(False)
        if net.separate_vf:
            for p in net.critic_backbone.parameters():
                p.requires_grad_(False)

    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=gen).to(dev)
    n_val = max(1, int(n * max(0.0, min(0.5, val_split)))) if n >= 16 else 0
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    w = torch.ones(net.act_dim, device=dev)
    w[-1] = float(throttle_weight)
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=lr)
    bs = max(8, int(batch_size))
    eval_idx = val_idx if n_val else perm
    before = evaluate_bc(net, obs[eval_idx], act[eval_idx], w)
    best_val = float("inf")
    hist: List[float] = []

    net.train()
    for epoch in range(max(1, int(epochs))):
        order = tr_idx[torch.randperm(tr_idx.numel(), generator=gen).to(dev)]
        total, count = 0.0, 0
        for start in range(0, order.numel(), bs):
            idx = order[start:start + bs]
            pred = torch.tanh(net(obs[idx])[0])
            loss = (w * (pred - act[idx]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad], 1.0)
            opt.step()
            total += float(loss.item()) * idx.numel()
            count += int(idx.numel())
        hist.append(total / max(1, count))
        if n_val:
            best_val = min(best_val, evaluate_bc(net, obs[val_idx], act[val_idx], w))
        if verbose and (epoch == 0 or (epoch + 1) % max(1, epochs // 5) == 0 or epoch + 1 == epochs):
            val = f" val={best_val:.5f}" if n_val else ""
            print(f"[bc] epoch {epoch + 1}/{epochs} train={hist[-1]:.5f}{val}", flush=True)
    after = evaluate_bc(net, obs[eval_idx], act[eval_idx], w)

    meta = dict(src_ck)
    meta.setdefault("ckpt_version", CKPT_VERSION)
    meta["model"] = net.state_dict()
    meta["optimizer"] = opt.state_dict()
    # Сохраняем совместимость с PPO resume: train_state/args/rng остаются от источника.
    meta["bc"] = {
        "data": str(data), "samples": n, "skipped": skipped, "epochs": int(epochs),
        "lr": float(lr), "val_loss_before": before, "val_loss_after": after,
        "freeze_trunk": bool(freeze_trunk), "throttle_weight": float(throttle_weight),
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(meta, out)
    return {"out": str(out), "samples": n, "skipped": skipped,
            "val_loss_before": before, "val_loss_after": after, "train_loss": hist[-1] if hist else None}


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(prog="autopilot bc", description="BC-дообучение политики по логам X-Plane.")
    ap.add_argument("--data", required=True, help="JSONL с полями obs[24] и act[4]")
    ap.add_argument("--checkpoint", required=True, help="исходный чекпоинт .pt")
    ap.add_argument("--out", default="stage_4_done_bc.pt", help="куда сохранить (по умолчанию stage_4_done_bc.pt)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--val-split", type=float, default=0.1)
    ap.add_argument("--freeze-trunk", action="store_true", help="обучать только головы актора (быстрее)")
    ap.add_argument("--throttle-weight", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--obs-key", default="obs",
                    help="поле наблюдения в JSONL (obs | obs_takeoff)")
    args = ap.parse_args(argv)
    res = train_bc(args.checkpoint, args.data, args.out, epochs=args.epochs,
                   batch_size=args.batch_size, lr=args.lr, device=args.device,
                   val_split=args.val_split, freeze_trunk=args.freeze_trunk,
                   throttle_weight=args.throttle_weight, seed=args.seed, obs_key=args.obs_key)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
