"""
plot.py
=======
PNG-графики полёта из данных моста X-Plane (`--record flight.jsonl`) или из
eval-траектории (`autopilot eval --trajectory --json-out traj.json`).

Запуск:
    python -m autopilot plot --log flight.jsonl --out flight.png
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

RAD2DEG = 180.0 / math.pi


def _floats(xs: Sequence[Any]) -> List[float]:
    out: List[float] = []
    for x in xs:
        try:
            v = float(x)
        except (TypeError, ValueError):
            out.append(float("nan"))
            continue
        out.append(v if math.isfinite(v) else float("nan"))
    return out


def _target_series(value: Any, n: int) -> List[Any]:
    """Уставка в траектории бывает скаляром (target_h_m) или списком по времени."""
    if value is None:
        return []
    if isinstance(value, (int, float)):
        return [float(value)] * n
    try:
        return list(value)
    except TypeError:
        return []


def _from_trajectory(obj: Dict[str, Any]) -> Dict[str, Any]:
    s = obj.get("series") or {}
    ts = _floats(s.get("t_s") or [])
    n = len(ts)
    return {
        "t": ts,
        "h": _floats(s.get("h_m") or []),
        "ias": _floats(s.get("ias_ms") or []),
        "phi": _floats(s.get("phi_deg") or []),
        "theta": _floats(s.get("theta_deg") or []),
        "elev": _floats(s.get("elev") or []),
        "ail": _floats(s.get("ail") or []),
        "rud": _floats(s.get("rud") or []),
        "thr": _floats(s.get("thr") or []),
        "target_h": _target_series(obj.get("target_h_m"), n),
        "target_ias": _target_series(obj.get("target_ias_ms"), n),
        "target_hdg": _target_series(obj.get("target_hdg_deg"), n),
        "goal": obj.get("goal") or {},
        "source": "eval/mission trajectory",
    }


def _from_bridge_jsonl(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    t: List[float] = []
    h: List[float] = []
    ias: List[float] = []
    phi: List[float] = []
    theta: List[float] = []
    elev: List[float] = []
    ail: List[float] = []
    rud: List[float] = []
    thr: List[float] = []
    tgt_h: List[float] = []
    tgt_ias: List[float] = []
    tgt_hdg: List[float] = []
    t0 = None
    for r in rows:
        tel = r.get("telemetry")
        if not isinstance(tel, dict):
            continue
        now = r.get("time")
        if now is None:
            now = r.get("step", len(t))
        if t0 is None:
            t0 = float(now)
        t.append(float(now) - t0)
        h.append(tel.get("h"))
        ias.append(tel.get("ias"))
        phi.append(float(tel.get("phi", 0.0)) * RAD2DEG)
        theta.append(float(tel.get("theta", 0.0)) * RAD2DEG)
        sent = r.get("sent") or r.get("act") or [0, 0, 0, 0]
        elev.append(sent[0])
        ail.append(sent[1])
        rud.append(sent[2])
        thr.append(sent[3])
        tg = r.get("targets") or {}
        tgt_h.append(tg.get("alt"))
        tgt_ias.append(tg.get("ias"))
        tgt_hdg.append(tg.get("hdg"))
    return {
        "t": t, "h": _floats(h), "ias": _floats(ias), "phi": _floats(phi),
        "theta": _floats(theta), "elev": _floats(elev), "ail": _floats(ail),
        "rud": _floats(rud), "thr": _floats(thr),
        "target_h": tgt_h, "target_ias": tgt_ias, "target_hdg": tgt_hdg,
        "goal": {}, "source": "X-Plane bridge JSONL",
    }


def load_flight(path: str) -> Dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    stripped = text.strip()
    if not stripped:
        raise ValueError(f"empty log: {path}")
    rows: List[Dict[str, Any]] = []
    for line in stripped.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            rec = None
        if isinstance(rec, dict):
            rows.append(rec)
        else:
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                raise ValueError(f"not a JSONL bridge log or JSON trajectory: {path}")
            if isinstance(obj, dict) and "series" in obj:
                return _from_trajectory(obj)
    if len(rows) == 1 and "series" in rows[0]:
        return _from_trajectory(rows[0])
    data = _from_bridge_jsonl(rows)
    if not data["t"]:
        raise ValueError(f"no telemetry records in {path}")
    return data


def _downsample(seq: Sequence[Any], step: int) -> List[Any]:
    return list(seq)[::max(1, step)]


def plot_flight(log: str, out: str, title: Optional[str] = None, dpi: int = 140) -> str:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - зависит от окружения
        raise RuntimeError("matplotlib is required for plotting: pip install matplotlib") from exc

    data = load_flight(log)
    n = len(data["t"])
    step = max(1, n // 6000)
    t = _downsample(data["t"], step)
    ds = {k: _floats(_downsample(data[k], step))
          for k in ("h", "ias", "phi", "theta", "elev", "ail", "rud", "thr")}

    fig, axes = plt.subplots(4, 1, figsize=(12.5, 10.5), sharex=True)
    fig.patch.set_facecolor("white")
    ax_h, ax_v, ax_att, ax_ctrl = axes

    ax_h.plot(t, ds["h"], color="#0369a1", lw=2.0, label="Высота")
    tgt_h = data.get("target_h")
    if tgt_h and any(v is not None for v in tgt_h):
        ax_h.plot(t, _floats(_downsample(tgt_h, step)), color="#16a34a", lw=1.6,
                  ls="--", label="Уставка ALT")
    ax_h.set_ylabel("H, м")
    ax_h.set_title(title or f"Полёт: {Path(log).name} ({data['source']})")

    ax_v.plot(t, ds["ias"], color="#7c3aed", lw=2.0, label="IAS")
    tgt_ias = data.get("target_ias")
    if tgt_ias and any(v is not None for v in tgt_ias):
        ax_v.plot(t, _floats(_downsample(tgt_ias, step)), color="#16a34a", lw=1.6,
                  ls="--", label="Уставка IAS")
    ax_v.set_ylabel("IAS, м/с")

    ax_att.plot(t, ds["phi"], color="#ea580c", lw=1.8, label="Крен φ")
    ax_att.plot(t, ds["theta"], color="#0891b2", lw=1.8, label="Тангаж θ")
    ax_att.axhline(0.0, color="#94a3b8", lw=0.8)
    ax_att.set_ylabel("Углы, °")

    ax_ctrl.plot(t, ds["elev"], color="#2563eb", lw=1.4, label="elev")
    ax_ctrl.plot(t, ds["ail"], color="#dc2626", lw=1.4, label="ail")
    ax_ctrl.plot(t, ds["rud"], color="#65a30d", lw=1.4, label="rud")
    ax_ctrl.set_ylabel("Рули, [-1,1]")
    ax_ctrl.set_xlabel("Время, с")
    thr_ax = ax_ctrl.twinx()
    thr_ax.plot(t, ds["thr"], color="#a16207", lw=1.4, ls=":", label="throttle")
    thr_ax.set_ylabel("Газ [0,1]")
    thr_ax.set_ylim(-0.05, 1.05)

    for ax in (ax_h, ax_v, ax_att, ax_ctrl):
        ax.grid(True, alpha=0.25)
        ax.set_facecolor("#f8fafc")
        ax.legend(loc="best", fontsize=9, framealpha=0.75)
    thr_ax.legend(loc="upper right", fontsize=9, framealpha=0.75)

    goal = data.get("goal") or {}
    if goal:
        caption = (f"ΔH={goal.get('alt_delta_m', 0):+.0f} м  "
                   f"ΔV={goal.get('spd_delta_ms', 0):+.1f} м/с  "
                   f"ΔКурс={goal.get('hdg_delta_deg', 0):+.0f}°")
        fig.text(0.99, 0.01, caption, ha="right", va="bottom", fontsize=9, color="#475569")

    fig.tight_layout(rect=(0, 0.02, 1, 1))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    print(f"[plot] {n} точек -> {out}", flush=True)
    return out


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(prog="autopilot plot", description="PNG-графики телеметрии полёта.")
    ap.add_argument("--log", required=True, help="JSONL из bridge --record или JSON eval-траектории")
    ap.add_argument("--out", default="flight.png", help="путь PNG (по умолчанию flight.png)")
    ap.add_argument("--title", default=None)
    ap.add_argument("--dpi", type=int, default=140)
    args = ap.parse_args(argv)
    plot_flight(args.log, args.out, title=args.title, dpi=args.dpi)


if __name__ == "__main__":
    main()
