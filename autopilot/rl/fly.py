"""
fly.py
======
Полёт goal-политики в штатном симуляторе по АБСОЛЮТНЫМ целям, с потоковой телеметрией.

Зачем отдельно от `mission`: миссия ставит самолёт на глиссаду и пытается сесть
(посадочная часть ещё не обучена), поэтому «просто полететь и подержать 1200 м»
через неё выглядит как поломка. Здесь ровно то, что нужно для проверки автопилота:
целевая высота / скорость / курс, эпизоды автоматически перезапускаются, а каждая
строка телеметрии пишется в JSONL в том же формате, что и мост X-Plane
(`telemetry` / `targets` / `act`), поэтому один пульт показывает и сим, и живой сим.

Запуск:
    python -m autopilot fly --checkpoint best.pt --alt 1200 --ias 55 --hdg 90
    python -m autopilot fly --checkpoint best.pt --alt 1200 --seconds 30 --record /tmp/t.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any, Dict, Optional

import torch

from ..check import configure_fp32_eager
from ..sim.dynamics import DEG
from ..sim.goal_env import GoalEnvConfig, GoalFlightEnv, wrap_pi
from .policy import ActorCriticNet


def _rec(step: int, tel: Dict[str, torch.Tensor], act: torch.Tensor,
         targets: Dict[str, Optional[float]]) -> Dict[str, Any]:
    """Одна строка телеметрии — те же ключи, что пишет `bridge/xplane.py`."""
    return {
        "time": time.time(), "step": step, "transport": "sim", "mode": "sim",
        "act": [round(float(x), 6) for x in act[0].detach().cpu().tolist()],
        "targets": targets,
        "telemetry": {k: float(tel[k][0].item()) for k in
                      ("h", "ias", "vz", "phi", "theta", "psi", "p", "q", "r", "beta")},
    }


@torch.no_grad()
def fly(checkpoint: str, alt: Optional[float], ias: Optional[float], hdg: Optional[float],
        seconds: float, device: str, seed: int = 1234, record: Optional[str] = None,
        quiet: bool = False) -> int:
    """Летит по абсолютным целям `seconds` секунд; возвращает число шагов."""
    configure_fp32_eager()
    dev = torch.device(device)
    policy = ActorCriticNet.from_checkpoint(checkpoint, dev)
    policy.eval()
    env = GoalFlightEnv(GoalEnvConfig(num_envs=1, device=str(dev), use_cuda_graph=False,
                                      max_episode_steps=int(seconds / 0.04) + 400),
                        seed=seed)
    dt = float(env.dt)

    # Один и тот же seed -> одно и то же стартовое состояние, поэтому дельты, посчитанные
    # от него, дают РОВНО абсолютные цели (а не «на сколько изменить»).
    env.reset_with_deltas(0.0, 0.0, 0.0, seed=seed, perturbed=False)
    tel0 = env.dyn.telemetry()
    h0 = float(tel0["h"][0].item())
    v0 = float(tel0["ias"][0].item())
    psi0 = float(tel0["psi"][0].item())
    d_alt = 0.0 if alt is None else float(alt) - h0
    d_spd = 0.0 if ias is None else float(ias) - v0
    d_hdg = 0.0 if hdg is None else math.remainder(math.radians(float(hdg)) - psi0, 2 * math.pi)
    active = (alt is not None, ias is not None, hdg is not None)
    obs = env.reset_with_deltas(d_alt, d_spd, d_hdg / DEG, active=active, seed=seed,
                                perturbed=False)
    targets = {"alt": alt, "ias": ias, "hdg": hdg}
    print(f"[fly] {checkpoint} | старт h={h0:.0f} м, IAS={v0:.1f} м/с, курс={psi0 / DEG:.0f}° | "
          f"цели: h={alt if alt is not None else '—'}, IAS={ias if ias is not None else '—'}, "
          f"курс={hdg if hdg is not None else '—'}", flush=True)

    # --- Планировщик фаз -------------------------------------------------------
    # Манёвр выполняется ПО ОЧЕРЕДИ, как это делает лётчик и как политику учили (по одной
    # оси + выполнимые комбинации). Замер: одновременные «+356 м, +13 м/с и разворот» для
    # C172 невыполнимы — на 41 м/с весь избыток мощности уходит в набор, IAS стоит, и
    # выглядит это как «автопилот не работает».
    def _phase(ph: str, h: float, v: float, psi: float) -> str:
        if ph == "climb":
            return "accel" if alt is None or abs(h - alt) < 20.0 else "climb"
        if ph == "accel":
            if ias is not None and abs(v - ias) < 1.5:
                return "turn" if hdg is not None else "hold"
            return "accel" if ias is not None else "hold"
        if ph == "turn":
            err = abs(math.degrees(float(wrap_pi(torch.tensor(math.radians(hdg)) - psi))))
            return "hold" if err < 5.0 else "turn"
        return "hold"

    phase = "climb" if alt is not None else ("accel" if ias is not None else
                                             ("turn" if hdg is not None else "hold"))

    def _apply(ph: str) -> None:
        """Активная ось идёт к цели, остальные ДЕРЖАТ защёлкнутый ориентир фазы.

        Ориентир (ref_*) фиксируется на входе в фазу и не пересчитывается каждый шаг: иначе
        ошибка по неактивной оси всегда ноль, политика её не видит и уходит в фугоиду
        (замер: h 1003↔928, IAS 31↔56 при цели 1200/55).
        """
        tgt_h = float(alt) if (alt is not None and ph in ("climb", "hold")) else ref_h
        tgt_v = float(ias) if (ias is not None and ph in ("accel", "hold")) else ref_v
        tgt_psi = (math.remainder(math.radians(float(hdg)), 2 * math.pi)
                   if (hdg is not None and ph in ("turn", "hold")) else ref_psi)
        env.m_alt[0] = 1.0 if alt is not None else 0.0
        env.m_spd[0] = 1.0 if ias is not None else 0.0
        env.m_hdg[0] = 1.0 if hdg is not None else 0.0
        env.h_t[0], env.v_t[0], env.psi_t[0] = tgt_h, tgt_v, tgt_psi

    ref_h, ref_v, ref_psi = h0, v0, psi0
    _apply(phase)

    fp = open(record, "w") if record else None
    n_steps = int(seconds / dt)
    step = 0
    try:
        while step < n_steps:
            act = policy.get_deterministic_action(obs)
            obs, _, term, trunc, _ = env.step(act)
            step += 1
            tel = env.dyn.telemetry()
            if fp is not None:
                r = _rec(step, tel, act, targets)
                r["phase"] = phase
                fp.write(json.dumps(r, allow_nan=False) + "\n")
                fp.flush()
            h_now, v_now, psi_now = (float(tel["h"][0]), float(tel["ias"][0]),
                                     float(tel["psi"][0]))
            new_phase = _phase(phase, h_now, v_now, psi_now)
            if new_phase != phase:
                # Вход в новую фазу: защёлкиваем ориентиры по текущему состоянию и
                # переключаем активную ось. Так каждый этап полёта остаётся выполнимым.
                phase = new_phase
                ref_h, ref_v, ref_psi = h_now, v_now, psi_now
                _apply(phase)
            if not quiet and step % max(1, int(1.0 / dt)) == 0:
                eh = 0.0 if alt is None else h_now - float(alt)
                ev = 0.0 if ias is None else v_now - float(ias)
                ehg = 0.0 if hdg is None else math.degrees(
                    float(wrap_pi(torch.tensor(math.radians(float(hdg))) - psi_now)))
                print(f"[fly] t={step * dt:5.1f}s {phase:5} h={h_now:6.1f} ({eh:+5.1f}) "
                      f"IAS={v_now:5.1f} ({ev:+4.1f}) hdg={psi_now / DEG:5.0f} ({ehg:+5.1f}) "
                      f"phi={float(tel['phi'][0]) / DEG:+5.1f}° "
                      f"thr={0.5 * (float(act[0, 3]) + 1):.2f}", flush=True)
            # Свой перезапуск эпизода: иначе встроенный сброс подставит СЭМПЛИРОВАННЫЕ
            # цели curriculum, и «держи 1200 м» превратится в случайный манёвр.
            if bool(term[0].item()) or bool(trunc[0].item()):
                obs = env.reset_with_deltas(d_alt, d_spd, d_hdg / DEG, active=active,
                                            seed=seed, perturbed=False)
                phase = "climb" if alt is not None else ("accel" if ias is not None else
                                                         ("turn" if hdg is not None else "hold"))
                ref_h, ref_v, ref_psi = h0, v0, psi0
                _apply(phase)
    except KeyboardInterrupt:
        print("[fly] остановлено пользователем", flush=True)
    finally:
        if fp is not None:
            fp.close()
        env.close()
    return step


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="autopilot fly",
                                 description="Полёт goal-политики в штатном симуляторе по абсолютным целям.")
    ap.add_argument("--checkpoint", required=True, help="goal-чекпойнт (24 признака)")
    ap.add_argument("--alt", type=float, default=None, help="целевая высота, м")
    ap.add_argument("--ias", type=float, default=None, help="целевая приборная скорость, м/с")
    ap.add_argument("--hdg", type=float, default=None, help="целевой курс, град")
    ap.add_argument("--seconds", type=float, default=40.0, help="длительность полёта, с")
    ap.add_argument("--device", default=None, help="cuda:0 / cpu (по умолчанию автовыбор)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--record", default=None, metavar="PATH.jsonl")
    args = ap.parse_args(argv)
    dev = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    n = fly(args.checkpoint, args.alt, args.ias, args.hdg, args.seconds, dev,
            seed=args.seed, record=args.record)
    print(f"[fly] готово: {n} шагов", flush=True)


if __name__ == "__main__":
    main()
