"""
plot.py
=======
PNG-графики для двух типов логов (определяются автоматически):
  1. Полёты: JSONL из моста X-Plane (`--record`), записи веб-кокпита (`● REC`) или
     JSON-траектории (`autopilot eval --trajectory` / `autopilot mission --json-out`).
  2. Обучение PPO: `runs/<name>/metrics.jsonl` (eval по этапам, награда, ошибки
     трекинга, энтропия и `approx_kl`).

Запуск:
    python -m autopilot plot --log flight.jsonl --out flight.png
    python -m autopilot plot --log runs/myrun/metrics.jsonl --out training.png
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
        # Роутер `infer` пишет phi/theta уже в градусах (есть h_ft/ap), а bridge --record — в радианах.
        in_deg = ("ap" in r) or ("h_ft" in tel)
        scale = 1.0 if in_deg else RAD2DEG
        phi.append(float(tel.get("phi", 0.0)) * scale)
        theta.append(float(tel.get("theta", 0.0)) * scale)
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


def load_training_log(path: str) -> Dict[str, Any]:
    """Читает `runs/<name>/metrics.jsonl` и разделяет записи `train` и `eval`."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    train: List[Dict[str, Any]] = []
    evals: List[Dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(rec, dict):
            continue
        kind = rec.get("type")
        if kind == "train":
            train.append(rec)
        elif kind == "eval":
            evals.append(rec)
    if not train and not evals:
        raise ValueError(f"no training/eval records in {path}")
    return {"train": train, "evals": evals, "source": "PPO training metrics.jsonl"}


def is_training_log(path: str) -> bool:
    """Определяет, является ли JSONL-файл журналом обучения (`metrics.jsonl`)."""
    try:
        with Path(path).open("r", encoding="utf-8", errors="replace") as fp:
            for _ in range(40):
                line = fp.readline()
                if not line:
                    break
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if isinstance(rec, dict) and rec.get("type") in ("train", "eval", "event"):
                    return True
    except (OSError, ValueError):
        return False
    return False


def plot_training(log: str, out: str, title: Optional[str] = None, dpi: int = 150) -> str:
    """Строит 2×2 дашборд обучения PPO (eval по этапам, награда, ошибки, энтропия/KL)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - зависит от окружения
        raise RuntimeError("matplotlib is required for plotting: pip install matplotlib") from exc

    data = load_training_log(log)
    train = data["train"]
    evals = data["evals"]

    bg = "#0b1120"
    panel = "#111827"
    grid_c = "#1e293b"
    fg = "#e2e8f0"
    muted = "#94a3b8"

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))
    fig.patch.set_facecolor(bg)
    ax_ev, ax_ret, ax_err, ax_ent = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    def _style(ax, ttl: str) -> None:
        ax.set_facecolor(panel)
        ax.set_title(ttl, color=fg, fontsize=11, pad=8)
        ax.grid(True, ls="--", lw=0.6, color=grid_c, alpha=0.9)
        ax.tick_params(colors=muted, labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#1f2937")

    # 1. Eval score + per-stage success
    _style(ax_ev, "Eval: общий score и этапы")
    if evals:
        ex = [float(r.get("update", r.get("step", i))) for i, r in enumerate(evals)]
        ax_ev.plot(ex, _floats([r.get("score") for r in evals]), color="#22c55e", lw=2.4, label="score")
        stage_keys = sorted(
            {str(k) for r in evals for k in (r.get("results") or {}).keys()},
            key=lambda s: int(s) if s.isdigit() else 999,
        )
        palette = ["#38bdf8", "#a78bfa", "#f472b6", "#fb923c", "#ef4444", "#2dd4bf", "#c084fc"]
        for idx, sk in enumerate(stage_keys):
            ys = [
                (r.get("results") or {}).get(sk, {}).get("success")
                if isinstance((r.get("results") or {}).get(sk), dict) else None
                for r in evals
            ]
            ax_ev.plot(ex, _floats(ys), color=palette[idx % len(palette)], lw=1.4, label=f"s{sk}")
        ax_ev.set_ylim(-0.03, 1.05)
        ax_ev.legend(loc="best", fontsize=8.5, facecolor=panel, edgecolor="#334155", labelcolor=fg)
    else:
        ax_ev.text(0.5, 0.5, "нет записей eval", color=muted, ha="center", va="center", transform=ax_ev.transAxes)

    # 2. Episode return
    _style(ax_ret, "Награда за эпизод (ep_return)")
    if train:
        tx = [float(r.get("update", r.get("step", i))) for i, r in enumerate(train)]
        rets = _floats([r.get("ep_return") for r in train])
        if any(math.isfinite(v) for v in rets):
            ax_ret.plot(tx, rets, color="#a78bfa", lw=1.6, label="ep_return")
        else:
            ax_ret.plot(tx, _floats([r.get("value_loss") for r in train]), color="#38bdf8", lw=1.6, label="value_loss")
        ax_ret.legend(loc="best", fontsize=8.5, facecolor=panel, edgecolor="#334155", labelcolor=fg)

    # 3. Tracking errors
    _style(ax_err, "Ошибки трекинга (train)")
    if train:
        tx = [float(r.get("update", r.get("step", i))) for i, r in enumerate(train)]
        alt_e = _floats([r.get("alt_err_m") for r in train])
        hdg_e = _floats([r.get("hdg_err_deg") for r in train])
        spd_e = _floats([r.get("spd_err_ms") for r in train])
        plotted = False
        if any(math.isfinite(v) for v in alt_e):
            ax_err.plot(tx, alt_e, color="#22c55e", lw=1.5, label="ΔH (м)")
            plotted = True
        if any(math.isfinite(v) for v in hdg_e):
            ax_err.plot(tx, hdg_e, color="#facc15", lw=1.5, label="ΔHDG (°)")
            plotted = True
        if any(math.isfinite(v) for v in spd_e):
            ax_err.plot(tx, spd_e, color="#38bdf8", lw=1.3, ls="--", label="ΔV (м/с)")
            plotted = True
        if plotted:
            ax_err.legend(loc="best", fontsize=8.5, facecolor=panel, edgecolor="#334155", labelcolor=fg)

    # 4. Entropy & approx_kl
    _style(ax_ent, "Энтропия и approx_kl")
    if train:
        tx = [float(r.get("update", r.get("step", i))) for i, r in enumerate(train)]
        ent = _floats([r.get("entropy") for r in train])
        kl = _floats([r.get("approx_kl") for r in train])
        if any(math.isfinite(v) for v in ent):
            ax_ent.plot(tx, ent, color="#4ade80", lw=1.5, label="entropy")
        kl_ax = ax_ent.twinx()
        kl_ax.tick_params(colors="#fb923c", labelsize=9)
        for sp in kl_ax.spines.values():
            sp.set_color("#1f2937")
        if any(math.isfinite(v) for v in kl):
            kl_ax.plot(tx, kl, color="#f97316", lw=1.1, alpha=0.85, label="approx_kl")

    if title:
        fig.suptitle(title, color=fg, fontsize=13, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.96 if title else 1.0))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, facecolor=bg)
    plt.close(fig)
    print(f"[plot] train={len(train)} eval={len(evals)} -> {out}", flush=True)
    return out


def plot_auto(log: str, out: str, title: Optional[str] = None, dpi: int = 140) -> str:
    """Автоматически выбирает график обучения (`metrics.jsonl`) или полёта."""
    if is_training_log(log):
        return plot_training(log, out, title=title, dpi=dpi)
    return plot_flight(log, out, title=title, dpi=dpi)


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(prog="autopilot plot",
                                 description="PNG-графики обучения (metrics.jsonl) или телеметрии полёта.")
    ap.add_argument("--log", required=True, help="metrics.jsonl обучения, JSONL полёта или JSON траектории")
    ap.add_argument("--out", default="flight.png", help="путь PNG (по умолчанию flight.png)")
    ap.add_argument("--title", default=None)
    ap.add_argument("--dpi", type=int, default=140)
    args = ap.parse_args(argv)
    plot_auto(args.log, args.out, title=args.title, dpi=args.dpi)


if __name__ == "__main__":
    main()
