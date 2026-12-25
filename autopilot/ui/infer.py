"""
infer.py
========
Локальный пульт ИНФЕРЕНСА: запуск полёта/миссии на готовых чекпойнтах и живое
управление задатчиками (высота / скорость / курс) на лету через --control-file.

Запуск:
    python -m autopilot infer                 # http://127.0.0.1:1489
    python -m autopilot infer --port 1489 --host 0.0.0.0
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

from .runctl import PROJECT_ROOT, python_executable

_MODES = {
    "goal_control": ["--control"],                        # прямой полёт (bridge, управление)
    "goal_shadow": [],                                    # прямой полёт (bridge, shadow)
    "fly": [],                                            # полёт в штатном симуляторе (без X-Plane)
    "sim": [],                                            # встроенный 6-DoF симулятор миссии
    "shadow": ["--xplane"],                               # миссия в X-Plane (только чтение)
    "control": ["--xplane", "--control"],                 # миссия в X-Plane (управление)
    "mission": [],                                        # полная миссия: маршрут + посадка
    "takeoff": ["--xplane", "--control"],                 # взлёт с ВПП + миссия в X-Plane
}


#: Роли моделей -> канонические файлы финальных сетей (ровно три, chmod 444).
_MODEL_ROLES: Dict[str, str] = {
    "goal": "models/cruise.pt",
    "ils": "models/ils_landing.pt",
    "takeoff": "models/takeoff.pt",
}
#: Какие роли обязательны для режима: без них запуск отклоняется с понятной ошибкой,
#: а не падением внутри миссии (раньше ILS можно было не выбрать — миссия молча
#: подставляла резервный PID, и посадка шла «не той» логикой).
_MODE_ROLES: Dict[str, tuple] = {
    "goal_control": ("goal",),
    "goal_shadow": ("goal",),
    "fly": ("goal",),
    "sim": ("goal", "ils"),
    "mission": ("goal", "ils"),
    "shadow": ("goal", "ils"),
    "control": ("goal", "ils"),
    "takeoff": ("goal", "ils", "takeoff"),
}
#: Режимы, которым нужна геометрия ВПП: ось ILS и высота порога (глиссада, выравнивание).
_RWY_MODES = ("takeoff", "control", "shadow")
#: Режимы, где параметры сценария (dist/lat/hdg/crosswind) задают начальное положение.
_SIM_SCENARIO_MODES = ("sim", "mission")


def _ckpt_list(root: Path) -> Dict[str, List[str]]:
    """Модели для пульта, разложенные по ролям (goal / ils / takeoff).

    Сначала финальная тройка из `models/` — по одной модели на роль и первой в списке.
    Если `models/` пуст (чистое дерево после обучения), падаем на legacy-поиск:
    корень + `checkpoints/` + `best/` + `runs/*/checkpoints/best.pt`.
    """
    root = Path(root)
    out: Dict[str, List[str]] = {"goal": [], "ils": [], "takeoff": []}
    for role, rel in _MODEL_ROLES.items():
        if (root / rel).exists():
            out[role].append(rel)
    if all(out.values()):
        return out                                   # финальная тройка на месте
    best = sorted(root.glob("best/*.pt"))
    best_names = {p.name for p in best}
    cands = (
        sorted(root.glob("models/*.pt"))
        + best
        + [p for p in sorted(root.glob("*.pt")) if p.name not in best_names]
        + sorted(root.glob("checkpoints/*.pt"))
        + sorted(root.glob("runs/*/checkpoints/best.pt"))
    )
    for p in cands:
        rel = str(p.relative_to(root))
        low = p.name.lower()
        role = "takeoff" if "takeoff" in low else ("ils" if ("ils" in low or "ils" in str(p.parent).lower()) else "goal")
        if rel not in out[role]:
            out[role].append(rel)
    return out


def _model_defaults(root: Path) -> Dict[str, str]:
    """Каноническая модель на роль, если файл есть (её пульт и подставляет по умолчанию)."""
    return {role: (rel if (Path(root) / rel).exists() else "") for role, rel in _MODEL_ROLES.items()}


class InferApp:
    """Один активный процесс полёта/миссии + живые задатчики и телеметрия."""

    def __init__(self, root: Path = PROJECT_ROOT) -> None:
        self.root = Path(root)
        self.proc: Optional[subprocess.Popen] = None
        self.mode = "goal_control"
        self.cmd = ""
        self.log_path = self.root / "artifacts" / "infer.log"
        self.rec_path = self.root / "artifacts" / "infer_telemetry.jsonl"
        self.control_path = self.root / "artifacts" / "infer_control.json"
        self.targets: Dict[str, Optional[float]] = {"alt": 1000.0, "ias": 55.0, "hdg": 67.0}
        self.started_at = 0.0
        self._lock = threading.Lock()

    def running(self) -> bool:
        p = self.proc
        return p is not None and p.poll() is None

    def _tail(self, path: Path, n: int = 40) -> List[str]:
        try:
            with open(path, "r", errors="replace") as f:
                return f.readlines()[-n:]
        except OSError:
            return []

    def _telemetry(self) -> Optional[Dict[str, Any]]:
        """Последняя строка телеметрии в плоском виде для пульта."""
        lines = self._tail(self.rec_path, 1)
        if not lines:
            return None
        try:
            rec = json.loads(lines[-1])
        except ValueError:
            return None
        tel = rec.get("telemetry") if isinstance(rec.get("telemetry"), dict) else rec
        tgt = rec.get("targets") or {}
        rad2deg = 180.0 / 3.141592653589793
        out: Dict[str, Any] = {"phase": rec.get("phase") or rec.get("mode")}
        for k in ("h", "ias", "vz"):
            if isinstance(tel.get(k), (int, float)):
                out[k] = float(tel[k])
        if "h" in out:
            out["h_ft"] = out["h"] * 3.28084
        if "ias" in out:
            out["ias_kt"] = out["ias"] * 1.94384
        if isinstance(tel.get("phi"), (int, float)):
            out["phi"] = float(tel["phi"]) * rad2deg
        if isinstance(tel.get("theta"), (int, float)):
            out["theta"] = float(tel["theta"]) * rad2deg
        if isinstance(tel.get("psi"), (int, float)):
            out["hdg"] = (float(tel["psi"]) * rad2deg) % 360.0
        for dst, src in (("t_alt", "alt"), ("t_ias", "ias"), ("t_hdg", "hdg")):
            if isinstance(tgt.get(src), (int, float)):
                out[dst] = float(tgt[src])
        if "t_hdg" in out:
            out["t_hdg"] = out["t_hdg"] % 360.0
        for k in ("dist", "lat"):
            if isinstance(rec.get(k), (int, float)):
                out[k] = float(rec[k])
        sent = rec.get("sent") if isinstance(rec.get("sent"), list) else rec.get("cmd")
        if isinstance(sent, list) and len(sent) >= 4:
            out["elev"], out["ail"], out["rud"], out["thr"] = [float(x) for x in sent[:4]]
        return out

    def status(self) -> Dict[str, Any]:
        return {
            "running": self.running(),
            "mode": self.mode,
            "cmd": self.cmd,
            "elapsed": round(time.time() - self.started_at, 1) if self.running() else 0.0,
            "targets": self.targets,
            "log": [ln.rstrip("\n") for ln in self._tail(self.log_path, 35)],
            "telemetry": self._telemetry(),
            "checkpoints": _ckpt_list(self.root),
            "defaults": _model_defaults(self.root),
        }

    def _pick(self, body: Dict[str, Any], role: str) -> str:
        """Модель для роли: из запроса, иначе каноническая из `models/` (если есть)."""
        rel = str(body.get(f"{role}_checkpoint") or "").strip()
        if rel:
            return rel
        default = _MODEL_ROLES[role]
        return default if (self.root / default).exists() else ""

    def _write_control_file(self, targets: Dict[str, Optional[float]]) -> None:
        self.control_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.control_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(targets), encoding="utf-8")
        tmp.replace(self.control_path)

    def set_targets(self, body: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            updated: Dict[str, Optional[float]] = dict(self.targets)
            for k in ("alt", "ias", "hdg"):
                if k in body:
                    v = body[k]
                    updated[k] = None if v in (None, "") else float(v)
            self.targets = updated
            self._write_control_file(updated)
            return {"ok": True, "targets": updated}

    def start(self, body: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if self.running():
                return {"ok": False, "error": "уже запущено"}
            mode = str(body.get("mode") or "goal_control")
            if mode not in _MODES:
                return {"ok": False, "error": f"неизвестный режим {mode!r}"}
            goal = self._pick(body, "goal")
            ils = self._pick(body, "ils")
            takeoff = self._pick(body, "takeoff")
            missing = [r for r in _MODE_ROLES[mode] if not {"goal": goal, "ils": ils, "takeoff": takeoff}[r]]
            if missing:
                roles = ", ".join(_MODEL_ROLES[r] for r in missing)
                return {"ok": False, "error": f"режиму {mode} не хватает моделей: {roles}"}
            for name in (goal, ils, takeoff):
                if name and not (self.root / name).exists():
                    return {"ok": False, "error": f"нет файла {name}"}

            is_goal = mode in ("goal_shadow", "goal_control")
            is_fly = mode == "fly"
            for k in ("alt", "ias", "hdg"):
                v = body.get(k)
                self.targets[k] = None if v in (None, "") else float(v)
            self._write_control_file(self.targets)

            if is_goal:
                cmd = [python_executable(), "-m", "autopilot", "bridge", "--checkpoint", goal,
                       "--control-file", str(self.control_path), "--no-safety"] + _MODES[mode]
            elif is_fly:
                cmd = [python_executable(), "-m", "autopilot", "fly", "--checkpoint", goal, "--seconds", "3600"]
            else:
                cmd = [python_executable(), "-m", "autopilot", "mission", "--goal-checkpoint", goal]
                if ils:
                    cmd += ["--ils-checkpoint", ils]
                # Политику взлёта подключаем только в режиме взлёта: иначе в миссии
                # «с текущего места» она молча включалась бы на ВПП (IAS<=8, курс=ось).
                if takeoff and mode == "takeoff":
                    cmd += ["--takeoff-checkpoint", takeoff]
                cmd += _MODES[mode]

            if mode not in ("sim", "fly", "mission"):
                transport = str(body.get("transport") or "xpc").strip().lower()
                port_val = int(body.get("port") or (49009 if transport == "xpc" else 49000))
                cmd += ["--host", str(body.get("host") or "127.0.0.1"), "--transport", transport]
                cmd += ["--xpc-port", str(port_val)] if transport == "xpc" else ["--port", str(port_val)]

            if mode in _RWY_MODES:
                # Ось ILS и высота порога: нужны не только взлёту, но и заходу в X-Plane
                # (раньше `--rwy-hdg/--rwy-elev` уходили только в режим takeoff, и миссия
                # в X-Plane считала ось по курсу 0° и порог на высоте 0 м).
                for key, flag in (("rwy_hdg", "--rwy-hdg"), ("rwy_elev", "--rwy-elev")):
                    val = body.get(key)
                    if val not in (None, ""):
                        cmd += [flag, str(float(val))]
            if is_goal or is_fly:
                keys = (("alt", "--alt"), ("ias", "--ias"), ("hdg", "--hdg"))
            elif mode in _SIM_SCENARIO_MODES:
                # Сценарий встроенного симулятора; в X-Plane dist/lat/hdg не используются.
                keys = (("dist", "--dist"), ("lat", "--lat"), ("hdg", "--hdg"), ("crosswind", "--crosswind"))
            else:
                keys = ()
            for key, flag in keys:
                val = body.get(key)
                if val not in (None, ""):
                    cmd += [flag, str(float(val))]
            cmd += ["--record", str(self.rec_path)]

            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.rec_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "w") as log:
                log.write("# " + " ".join(cmd) + "\n")
                log.flush()
                self.proc = subprocess.Popen(cmd, cwd=str(self.root), stdout=log, stderr=subprocess.STDOUT)
            self.mode, self.cmd, self.started_at = mode, " ".join(cmd), time.time()
            return {"ok": True, "mode": mode}

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            if not self.running():
                return {"ok": True, "note": "не запущено"}
            assert self.proc is not None
            # SIGINT сначала: мост ловит KeyboardInterrupt и снимает override в X-Plane.
            # SIGTERM/kill — только как страховка, они оставляют рули залипшими.
            for sig, timeout in ((signal.SIGINT, 4.0), (signal.SIGTERM, 3.0)):
                try:
                    self.proc.send_signal(sig)
                    self.proc.wait(timeout=timeout)
                    break
                except Exception:
                    continue
            else:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            return {"ok": True}


HTML = """<!doctype html><html lang="ru"><head><meta charset="utf-8">
<title>Автопилот — Пульт полёта</title><style>
:root{--bg:#0b0f14;--panel:#131922;--panel2:#0e141b;--bd:#222c38;--fg:#e2e8f0;--mu:#8b9bb4;--ac:#38bdf8;--ok:#22c55e;--bad:#ef4444;--warn:#f59e0b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:13.5px/1.45 system-ui,sans-serif}
header{padding:12px 18px;border-bottom:1px solid var(--bd);display:flex;gap:10px;align-items:center;background:var(--panel)}
h1{font-size:15px;margin:0;font-weight:700}main{padding:14px 18px;display:grid;gap:14px;grid-template-columns:330px 1fr;align-items:start}
@media(max-width:960px){main{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--bd);border-radius:10px;padding:14px}
.card h3{margin:0 0 10px;font-size:13px;color:var(--ac);text-transform:uppercase;letter-spacing:.4px}
label{display:block;margin:8px 0 4px;color:var(--mu);font-size:11.5px}
select,input{width:100%;background:#090d12;color:var(--fg);border:1px solid var(--bd);border-radius:7px;padding:7px 9px;font-size:13px}
button{background:var(--ac);color:#04101f;border:0;border-radius:7px;padding:8px 12px;font-weight:700;cursor:pointer;font-size:12.5px}
button.sec{background:#232d3a;color:var(--fg)}button.bad{background:var(--bad);color:#fff}
button.step{background:#1b2430;color:var(--fg);padding:5px 8px;font-size:12px;border:1px solid var(--bd)}
button:disabled{opacity:.45;cursor:default}
.pill{font-size:11.5px;padding:2px 9px;border-radius:999px;background:#232d3a;color:var(--fg);font-weight:600}
.pill.ok{background:rgba(34,197,94,.18);color:var(--ok)}.pill.bad{background:rgba(239,68,68,.18);color:var(--bad)}
.row{display:flex;gap:8px;align-items:center}.row>*{flex:1}
.kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
.kpi{background:var(--panel2);border:1px solid var(--bd);border-radius:8px;padding:10px 12px}
.kpi .lbl{font-size:11px;color:var(--mu)}.kpi .val{font-size:19px;font-weight:700;font-family:ui-monospace,monospace;margin-top:2px}
.kpi .sub{font-size:11px;color:var(--mu);font-family:ui-monospace,monospace;margin-top:2px}
.mcp{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:12px}
.mcp-box{background:var(--panel2);border:1px solid var(--bd);border-radius:8px;padding:10px}
.mcp-box .title{font-size:11px;color:var(--mu);margin-bottom:4px}
.mcp-btns{display:flex;gap:4px;margin-top:6px}.mcp-btns button{flex:1}
.bars{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-top:12px}
.bar-wrap{background:var(--panel2);border:1px solid var(--bd);border-radius:8px;padding:8px 10px}
.bar-track{height:6px;background:#1e293b;border-radius:99px;overflow:hidden;margin-top:6px}
.bar-fill{height:100%;background:var(--ac);width:50%;transition:width .15s}
pre{margin:0;white-space:pre-wrap;font-size:11.5px;max-height:240px;overflow:auto;color:#9fb0c3;background:#090d12;border:1px solid var(--bd);border-radius:8px;padding:10px;font-family:ui-monospace,monospace}
.hidden{display:none}
</style></head><body>
<header>
 <h1>Автопилот X-Plane</h1>
 <span id="pill" class="pill bad">off</span>
 <span id="mode" class="pill">goal_control</span>
 <span id="phasePill" class="pill">—</span>
 <span style="flex:1"></span>
 <span id="elapsed" style="color:var(--mu);font-family:ui-monospace,monospace"></span>
</header>
<main>
 <div class="card">
  <h3>Подключение и запуск</h3>
  <label>Режим работы</label>
  <select id="rmode" onchange="syncMode()">
   <option value="takeoff" selected>X-Plane: взлёт с ВПП + миссия (все 3 модели)</option>
   <option value="control">X-Plane: миссия с текущего места (Goal + ILS)</option>
   <option value="shadow">X-Plane: миссия, только расчёт команд (shadow)</option>
   <option value="goal_control">X-Plane: полёт по задатчикам ALT/IAS/HDG (только Goal)</option>
   <option value="goal_shadow">X-Plane: полёт по задатчикам, shadow (только Goal)</option>
   <option value="sim">Симулятор: полная миссия (без X-Plane)</option>
   <option value="mission">Симулятор: Mission + ILS</option>
   <option value="fly">Симулятор: полёт по задатчикам (только Goal)</option>
  </select>
  <div id="modeHint" style="margin:6px 0 2px;color:var(--mu);line-height:1.35"></div>
  <label>Модель маршрута (Goal)</label><select id="goal"></select>
  <div id="ilsWrap" style="display:none">
   <label>Модель посадки (ILS)</label><select id="ils"></select>
  </div>
  <div id="toWrap" style="display:none">
   <label>Модель взлёта (Takeoff)</label><select id="takeoff"></select>
  </div>
  <div id="rwyWrap" style="display:none">
   <div class="row"><div><label>Курс ВПП, ° (магнитный, ось)</label><input id="rwyhdg" type="number" value="0"></div>
    <div><label>Высота ВПП, м MSL</label><input id="rwyelev" type="number" value="0"></div></div>
  </div>
  <div id="ilsParams" style="display:none">
   <div class="row"><div><label>Удаление до торца, м</label><input id="dist" type="number" value="4800"></div>
    <div><label>Боковое смещение, м</label><input id="lat" type="number" value="220"></div></div>
   <div class="row"><div><label>Начальное отклонение курса, °</label><input id="mhdg" type="number" value="-25"></div>
    <div><label>Боковой ветер, м/с</label><input id="crosswind" type="number" value="3"></div></div>
  </div>
  <div id="xpWrap">
   <label>Канал X-Plane</label>
   <select id="transport" onchange="$('port').value=this.value==='xpc'?49009:49000">
    <option value="xpc" selected>XPlaneConnect (xpc : 49009)</option>
    <option value="rref">Встроенный UDP RREF (49000)</option>
   </select>
   <div class="row"><div><label>Host</label><input id="host" value="127.0.0.1"></div>
    <div><label>Порт</label><input id="port" value="49009"></div></div>
  </div>
  <div class="row" style="margin-top:14px">
   <button id="start">Старт</button>
   <button id="stop" class="bad">Стоп</button>
  </div>
  <div id="msg" style="margin-top:8px;color:var(--warn);font-size:12px"></div>
 </div>

 <div style="display:flex;flex-direction:column;gap:14px">
  <div class="card" id="mcpCard">
   <h3>Живые задатчики (меняются на лету)</h3>
   <div class="mcp">
    <div class="mcp-box">
     <div class="title">Высота, м</div>
     <input id="alt" type="number" step="10" value="1000">
     <div class="mcp-btns">
      <button class="step" onclick="nudge('alt',-100)">-100</button>
      <button class="step" onclick="nudge('alt',-10)">-10</button>
      <button class="step" onclick="nudge('alt',10)">+10</button>
      <button class="step" onclick="nudge('alt',100)">+100</button>
     </div>
    </div>
    <div class="mcp-box">
     <div class="title">Скорость, м/с</div>
     <input id="ias" type="number" step="1" value="55">
     <div class="mcp-btns">
      <button class="step" onclick="nudge('ias',-5)">-5</button>
      <button class="step" onclick="nudge('ias',-1)">-1</button>
      <button class="step" onclick="nudge('ias',1)">+1</button>
      <button class="step" onclick="nudge('ias',5)">+5</button>
     </div>
    </div>
    <div class="mcp-box">
     <div class="title">Курс, ° (0–359)</div>
     <input id="hdg" type="number" step="1" value="67">
     <div class="mcp-btns">
      <button class="step" onclick="nudgeHdg(-15)">-15</button>
      <button class="step" onclick="nudgeHdg(-5)">-5</button>
      <button class="step" onclick="nudgeHdg(5)">+5</button>
      <button class="step" onclick="nudgeHdg(15)">+15</button>
     </div>
    </div>
   </div>
   <div class="row" style="margin-top:10px;gap:12px">
    <button class="sec" onclick="applyTargets()">Применить задатчики на лету</button>
    <label style="display:flex;align-items:center;gap:6px;margin:0;cursor:pointer;color:var(--fg);font-size:12.5px;flex:0 0 auto">
     <input id="randChk" type="checkbox" style="width:auto" onchange="toggleRand()"> Рандом маршрута (вверх/вниз, курс)
    </label>
   </div>
  </div>

  <div class="card">
   <h3>Приборы и рули</h3>
   <div class="kpis">
    <div class="kpi"><div class="lbl">Высота</div><div class="val" id="kAlt">—</div><div class="sub" id="kAltSub">—</div></div>
    <div class="kpi"><div class="lbl">Скорость (IAS)</div><div class="val" id="kSpd">—</div><div class="sub" id="kSpdSub">—</div></div>
    <div class="kpi"><div class="lbl">Курс (HDG)</div><div class="val" id="kHdg">—</div><div class="sub" id="kHdgSub">—</div></div>
    <div class="kpi"><div class="lbl">Крен (Roll)</div><div class="val" id="kPhi">—</div><div class="sub" id="kTheta">тангаж —</div></div>
    <div class="kpi"><div class="lbl">Верт. скорость</div><div class="val" id="kVz">—</div><div class="sub" id="kDist">—</div></div>
    <div class="kpi"><div class="lbl">Газ (Throttle)</div><div class="val" id="kThr">—</div><div class="sub" id="kRud">руль —</div></div>
   </div>
   <div class="bars">
    <div class="bar-wrap"><div class="row"><span class="lbl">Элероны</span><span id="vAil" class="sub">—</span></div><div class="bar-track"><div id="bAil" class="bar-fill"></div></div></div>
    <div class="bar-wrap"><div class="row"><span class="lbl">Руль высоты</span><span id="vElev" class="sub">—</span></div><div class="bar-track"><div id="bElev" class="bar-fill"></div></div></div>
    <div class="bar-wrap"><div class="row"><span class="lbl">Руль направл.</span><span id="vRud" class="sub">—</span></div><div class="bar-track"><div id="bRud" class="bar-fill"></div></div></div>
    <div class="bar-wrap"><div class="row"><span class="lbl">Газ</span><span id="vThr" class="sub">—</span></div><div class="bar-track"><div id="bThr" class="bar-fill" style="background:var(--ok)"></div></div></div>
   </div>
  </div>

  <div class="card">
   <h3>Лог процесса</h3>
   <pre id="log"></pre>
  </div>
 </div>
</main><script>
const $ = id => document.getElementById(id);
let ck = {}, defs = {}, randTimer = null;
function syncMode(){
  const m = $("rmode").value;
  const isGoal = (m === "goal_control" || m === "goal_shadow");
  const isFly = (m === "fly");
  const mission = !isGoal && !isFly;
  const needsRwy = (m === "takeoff" || m === "control" || m === "shadow");
  const simScenario = (m === "sim" || m === "mission");
  $("ilsWrap").style.display = mission ? "block" : "none";
  $("toWrap").style.display = (m === "takeoff") ? "block" : "none";
  $("rwyWrap").style.display = needsRwy ? "block" : "none";
  $("ilsParams").style.display = simScenario ? "block" : "none";
  $("xpWrap").style.display = (simScenario || isFly) ? "none" : "block";
  const hints = {
    takeoff: "X-Plane: взлёт с ВПП (Takeoff) -> 120 м AGL -> маршрут (Goal) -> заход ILS (модель ILS) -> посадка. Нужны все три модели; поставь самолёт на ВПП, курс/высота ВПП — ось и порог (магнитный курс, м MSL).",
    control: "X-Plane, миссия с текущего места (без взлёта): Goal + ILS. Курс/высота ВПП — ось ILS и глиссада. Чтобы начать со взлёта, выбери режим «взлёт с ВПП».",
    shadow: "X-Plane, миссия без управления (только расчёт команд в лог): Goal + ILS, ось по курсу/высоте ВПП.",
    goal_control: "Только модель Goal: полёт по задатчикам ALT / IAS / HDG (X-Plane, управление). ILS и взлёт не используются.",
    goal_shadow: "Только модель Goal, без управления (расчёт команд). ILS и взлёт не используются.",
    sim: "Встроенный симулятор: полная миссия маршрут -> захват ILS -> посадка (Goal + ILS). Параметры сценария (удаление/смещение/курс/ветер) — ниже.",
    mission: "Встроенный симулятор: Mission + ILS (то же, что «полная миссия»).",
    fly: "Встроенный симулятор: только модель Goal, полёт по задатчикам ALT / IAS / HDG."
  };
  $("modeHint").textContent = hints[m] || "";
  const mcp = $("mcpCard"); if(mcp) mcp.style.display = (isGoal || isFly) ? "block" : "none";
}
function randTargets(){
  const curAlt = Number($("alt").value || 1000);
  const curHdg = Number($("hdg").value || 0);
  const dAlt = (Math.floor(Math.random() * 7) - 3) * 50;      // -150..+150 м
  const nextAlt = Math.max(600, Math.min(2500, curAlt + dAlt));
  const nextIas = nextAlt > curAlt ? (45 + Math.floor(Math.random() * 10))   // при наборе 45..54 м/с
                                   : (46 + Math.floor(Math.random() * 13));  // иначе 46..58 м/с
  const dHdg = Math.floor(Math.random() * 121) - 60;           // -60..+60°
  $("alt").value = nextAlt;
  $("ias").value = nextIas;
  $("hdg").value = ((Math.round(curHdg + dHdg) % 360) + 360) % 360;
  applyTargets();
}
function toggleRand(){
  if(randTimer){ clearInterval(randTimer); randTimer = null; }
  if($("randChk").checked){
    randTargets();
    randTimer = setInterval(randTargets, 25000);
  }
}
function fill(sel, items, pref){
  const el = $(sel), prev = el.value;
  el.innerHTML = "";
  (items||[]).forEach(v=>{const o=document.createElement("option");o.value=v;o.textContent=v;el.appendChild(o);});
  if(prev && [...el.options].some(o=>o.value===prev)) el.value = prev;
  else if(pref && [...el.options].some(o=>o.value===pref)) el.value = pref;
}
function fmt(v, d){ return (v===undefined||v===null||!Number.isFinite(Number(v))) ? "—" : Number(v).toFixed(d); }
function setBar(bId, vId, val, isThr){
  if(val===undefined||val===null||!Number.isFinite(Number(val))){ $(vId).textContent="—"; $(bId).style.width="0%"; return; }
  const x = Number(val);
  $(vId).textContent = (isThr ? (x*100).toFixed(0)+"%" : x.toFixed(2));
  const pct = isThr ? Math.max(0, Math.min(100, x*100)) : Math.max(0, Math.min(100, (x+1)*50));
  $(bId).style.width = pct.toFixed(0) + "%";
}
async function applyTargets(){
  await post("api/targets", {alt:$("alt").value, ias:$("ias").value, hdg:$("hdg").value});
}
function nudge(id, delta){
  const el = $(id); el.value = Math.round((Number(el.value||0) + delta)*10)/10;
  applyTargets();
}
function nudgeHdg(delta){
  const el = $("hdg"); let v = (Math.round(Number(el.value||0) + delta) % 360 + 360) % 360;
  el.value = v; applyTargets();
}
async function poll(){
  try{
    const s = await (await fetch("api/status")).json();
    $("pill").textContent = s.running ? "running" : "off";
    $("pill").className = "pill " + (s.running ? "ok" : "bad");
    $("mode").textContent = s.mode;
    $("elapsed").textContent = s.running ? s.elapsed + " s" : "";
    if(s.checkpoints){ const j = JSON.stringify(s.checkpoints) + JSON.stringify(s.defaults || {});
      if(j !== JSON.stringify(ck) + JSON.stringify(defs)){ ck = s.checkpoints; defs = s.defaults || {};
      fill("goal", ck.goal, defs.goal); fill("ils", ck.ils, defs.ils); fill("takeoff", ck.takeoff || [], defs.takeoff); } }
    const t = s.telemetry || {};
    $("phasePill").textContent = t.phase || "—";
    $("kAlt").textContent = t.h !== undefined ? fmt(t.h, 1) + " м" : "—";
    $("kAltSub").textContent = (t.h_ft !== undefined ? fmt(t.h_ft, 0) + " ft" : "—") + (t.t_alt !== undefined ? " · цель " + fmt(t.t_alt, 0) + " м" : "");
    $("kSpd").textContent = t.ias !== undefined ? fmt(t.ias, 1) + " м/с" : "—";
    $("kSpdSub").textContent = (t.ias_kt !== undefined ? fmt(t.ias_kt, 0) + " kt" : "—") + (t.t_ias !== undefined ? " · цель " + fmt(t.t_ias, 1) : "");
    $("kHdg").textContent = t.hdg !== undefined ? fmt(t.hdg, 0) + "°" : "—";
    $("kHdgSub").textContent = t.t_hdg !== undefined ? "цель " + fmt(t.t_hdg, 0) + "°" : "—";
    $("kPhi").textContent = t.phi !== undefined ? fmt(t.phi, 1) + "°" : "—";
    $("kTheta").textContent = "тангаж " + (t.theta !== undefined ? fmt(t.theta, 1) + "°" : "—");
    $("kVz").textContent = t.vz !== undefined ? fmt(t.vz, 2) + " м/с" : "—";
    $("kDist").textContent = t.dist !== undefined ? ("до торца " + fmt(t.dist, 0) + " м") : "горизонтальный полёт";
    $("kThr").textContent = t.thr !== undefined ? fmt(t.thr*100, 0) + "%" : "—";
    $("kRud").textContent = "руль " + fmt(t.rud, 2);
    setBar("bAil", "vAil", t.ail, false);
    setBar("bElev", "vElev", t.elev, false);
    setBar("bRud", "vRud", t.rud, false);
    setBar("bThr", "vThr", t.thr, true);
    $("log").textContent = (s.log||[]).join("\\n");
    $("start").disabled = s.running; $("stop").disabled = !s.running;
  } catch(e){}
}
async function post(url, body){
  const r = await fetch(url, {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify(body||{})});
  const j = await r.json(); $("msg").textContent = j.ok ? "" : (j.error||"ошибка"); poll();
}
$("start").onclick = () => {
  const m = $("rmode").value;
  const mission = !(m === "goal_control" || m === "goal_shadow" || m === "fly");
  const needsRwy = (m === "takeoff" || m === "control" || m === "shadow");
  post("api/start", {goal_checkpoint:$("goal").value, ils_checkpoint: mission ? $("ils").value : "",
    takeoff_checkpoint: (m === "takeoff") ? $("takeoff").value : "",
    rwy_hdg: needsRwy ? $("rwyhdg").value : "",
    rwy_elev: needsRwy ? $("rwyelev").value : "",
    mode:m, transport:$("transport").value, host:$("host").value, port:$("port").value,
    alt:$("alt").value, ias:$("ias").value,
    hdg: mission ? $("mhdg").value : $("hdg").value,
    dist:$("dist").value, lat:$("lat").value, crosswind:$("crosswind").value});
};
$("stop").onclick = () => post("api/stop");
syncMode(); poll(); setInterval(poll, 1000);
</script></body></html>"""


class _Handler(BaseHTTPRequestHandler):
    app: InferApp

    def log_message(self, fmt: str, *args) -> None:
        return

    def _send(self, code: int, payload: Any, ctype: str = "application/json") -> None:
        body = payload.encode("utf-8") if isinstance(payload, str) else json.dumps(
            payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", f"{ctype}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:                            # noqa: N802
        if self.path in ("/", "/index.html"):
            return self._send(HTTPStatus.OK, HTML, "text/html")
        if self.path == "/api/status":
            return self._send(HTTPStatus.OK, self.app.status())
        return self._send(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self) -> None:                           # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            return self._send(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "bad json"})
        if self.path == "/api/start":
            res = self.app.start(body)
            return self._send(HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST, res)
        if self.path == "/api/targets":
            return self._send(HTTPStatus.OK, self.app.set_targets(body))
        if self.path == "/api/stop":
            return self._send(HTTPStatus.OK, self.app.stop())
        return self._send(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not found"})


def create_server(host: str = "127.0.0.1", port: int = 1489,
                  root: Path = PROJECT_ROOT) -> ThreadingHTTPServer:
    app = InferApp(root)
    handler = type("InferHandler", (_Handler,), {"app": app})
    return ThreadingHTTPServer((host, int(port)), handler)


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(prog="autopilot infer",
                                description="Локальный пульт инференса автопилота")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=1489)
    a = p.parse_args(argv)
    srv = create_server(a.host, a.port)
    print(f"[infer] http://{a.host}:{a.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
