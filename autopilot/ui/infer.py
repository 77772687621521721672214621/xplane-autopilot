"""
infer.py
========
Локальный пульт «Пилот»: один процесс миссии в X-Plane и четыре кнопки —
**Взлёт / Лететь / Посадить / Стоп** (плюс маршрут по точкам).

Никаких «режимов» и ручного ввода полосы: процесс запускается один раз
(`autopilot mission --xplane --control --control-file ...`), а кнопки пишут команды
в `artifacts/infer_control.json`. Полосу пилот берёт сам из X-Plane: справочник
`apt.dat` + координаты самолёта (`autopilot/bridge/runways.py`), высота порога — из
`apt.dat` или `h − y_agl`. Модели — финальная тройка из `models/`.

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

#: Роли моделей -> канонические файлы финальных сетей (ровно три, chmod 444).
_MODEL_ROLES: Dict[str, str] = {
    "goal": "models/cruise.pt",
    "ils": "models/ils_landing.pt",
    "takeoff": "models/takeoff.pt",
}
#: Команды пульта (уходят в `action` control-файла и в `--action` при запуске).
_ACTIONS = ("takeoff", "fly", "land", "route")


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
    """Один активный процесс «Пилота» + команды с пульта (control-файл) и телеметрия."""

    def __init__(self, root: Path = PROJECT_ROOT) -> None:
        self.root = Path(root)
        self.proc: Optional[subprocess.Popen] = None
        self.cmd = ""
        self.log_path = self.root / "artifacts" / "infer.log"
        self.rec_path = self.root / "artifacts" / "infer_telemetry.jsonl"
        self.control_path = self.root / "artifacts" / "infer_control.json"
        #: Содержимое control-файла: команда (`seq` растёт на каждое нажатие) + задатчики.
        self.control: Dict[str, Any] = {"seq": 0, "action": "", "alt": 1000.0, "ias": 46.0,
                                        "hdg": None, "rwy": "", "route": []}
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
        for k in ("agl", "lat", "lon"):
            if isinstance(tel.get(k), (int, float)):
                out[k] = float(tel[k])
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
            "action": self.control.get("action") or "",
            "cmd": self.cmd,
            "elapsed": round(time.time() - self.started_at, 1) if self.running() else 0.0,
            "control": dict(self.control),
            "targets": {k: self.control.get(k) for k in ("alt", "ias", "hdg")},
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

    def _write_control_file(self) -> None:
        self.control_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.control_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.control, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.control_path)

    @staticmethod
    def _num(v: Any) -> Optional[float]:
        return None if v in (None, "") else float(v)

    def _apply_fields(self, body: Dict[str, Any]) -> Optional[str]:
        """Переносит поля запроса в control; возвращает текст ошибки или None."""
        for k in ("alt", "ias", "hdg"):
            if k in body:
                self.control[k] = self._num(body[k])
        if "rwy" in body:
            self.control["rwy"] = str(body.get("rwy") or "").strip().upper()
        if "route" in body:
            try:
                self.control["route"] = _parse_route(body.get("route"))
            except ValueError as exc:
                return str(exc)
        return None

    def set_targets(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """Подкрутить задатчики на лету (без новой команды: `seq` не меняется)."""
        with self._lock:
            err = self._apply_fields(body)
            if err:
                return {"ok": False, "error": err}
            self._write_control_file()
            return {"ok": True, "targets": {k: self.control.get(k) for k in ("alt", "ias", "hdg")}}

    def action(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """Кнопка пульта на лету: «Взлёт» / «Лететь» / «Посадить» / «По точкам»."""
        with self._lock:
            act = str(body.get("action") or "").strip().lower()
            if act not in _ACTIONS:
                return {"ok": False, "error": f"неизвестная команда {act!r}"}
            err = self._apply_fields(body)
            if err:
                return {"ok": False, "error": err}
            if act == "route" and not self.control.get("route"):
                return {"ok": False, "error": "маршрут пуст: нужны строки «широта, долгота»"}
            self.control["seq"] = int(self.control.get("seq") or 0) + 1
            self.control["action"] = act
            self._write_control_file()
            return {"ok": True, "action": act, "seq": self.control["seq"]}

    def start(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """Запускает «Пилота» (один процесс миссии в X-Plane) с первой командой."""
        with self._lock:
            if self.running():
                return {"ok": False, "error": "уже запущено"}
            act = str(body.get("action") or "fly").strip().lower()
            if act not in _ACTIONS:
                return {"ok": False, "error": f"неизвестная команда {act!r}"}
            missing = [role for role, rel in _MODEL_ROLES.items() if not (self.root / rel).exists()]
            if missing:
                files = ", ".join(_MODEL_ROLES[role] for role in ("goal", "ils", "takeoff") if role in missing)
                return {"ok": False, "error": f"не хватает моделей: {files}"}
            err = self._apply_fields(body)
            if err:
                return {"ok": False, "error": err}
            if act == "route" and not self.control.get("route"):
                return {"ok": False, "error": "маршрут пуст: нужны строки «широта, долгота»"}
            self.control["seq"] = int(self.control.get("seq") or 0) + 1
            self.control["action"] = act
            self._write_control_file()

            cmd = [python_executable(), "-m", "autopilot", "mission",
                   "--goal-checkpoint", _MODEL_ROLES["goal"],
                   "--ils-checkpoint", _MODEL_ROLES["ils"],
                   "--takeoff-checkpoint", _MODEL_ROLES["takeoff"],
                   "--xplane", "--control",
                   "--control-file", str(self.control_path),
                   "--record", str(self.rec_path)]
            transport = str(body.get("transport") or "xpc").strip().lower()
            port_val = int(body.get("port") or (49009 if transport == "xpc" else 49000))
            cmd += ["--host", str(body.get("host") or "127.0.0.1"), "--transport", transport]
            cmd += ["--xpc-port", str(port_val)] if transport == "xpc" else ["--port", str(port_val)]
            rwy = str(body.get("rwy") or self.control.get("rwy") or "").strip().upper()
            if rwy:
                # Ручное указание полосы (иначе пилот находит её сам по apt.dat и координатам).
                cmd += ["--rwy", rwy]

            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.rec_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "w") as log:
                log.write("# " + " ".join(cmd) + "\n")
                log.flush()
                self.proc = subprocess.Popen(cmd, cwd=str(self.root), stdout=log, stderr=subprocess.STDOUT)
            self.cmd, self.started_at = " ".join(cmd), time.time()
            return {"ok": True, "action": act, "seq": self.control["seq"]}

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


def _parse_route(text: Any) -> List[List[float]]:
    """Маршрут из текста пульта: строки «широта, долгота[, высота, скорость]»."""
    if isinstance(text, (list, tuple)):
        return [[float(x) for x in row] for row in text]
    rows: List[List[float]] = []
    raw = str(text or "").replace(";", "\n").replace("\t", " ")
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p for p in line.replace(",", " ").split() if p]
        try:
            vals = [float(p) for p in parts]
        except ValueError as exc:
            raise ValueError(f"строка маршрута не числа: {line!r}") from exc
        if len(vals) < 2:
            raise ValueError(f"нужны хотя бы широта и долгота: {line!r}")
        rows.append(vals[:4])
    return rows


HTML = """<!doctype html><html lang="ru"><head><meta charset="utf-8">
<title>Автопилот — Пилот</title><style>
:root{--bg:#0b0f14;--panel:#131922;--panel2:#0e141b;--bd:#222c38;--fg:#e2e8f0;--mu:#8b9bb4;--ac:#38bdf8;--ok:#22c55e;--bad:#ef4444;--warn:#f59e0b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:13.5px/1.45 system-ui,sans-serif}
header{padding:12px 18px;border-bottom:1px solid var(--bd);display:flex;gap:10px;align-items:center;background:var(--panel)}
h1{font-size:15px;margin:0;font-weight:700}main{padding:14px 18px;display:grid;gap:14px;grid-template-columns:360px 1fr;align-items:start}
@media(max-width:960px){main{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--bd);border-radius:10px;padding:14px}
.card h3{margin:0 0 10px;font-size:13px;color:var(--ac);text-transform:uppercase;letter-spacing:.4px}
label{display:block;margin:8px 0 4px;color:var(--mu);font-size:11.5px}
select,input,textarea{width:100%;background:#090d12;color:var(--fg);border:1px solid var(--bd);border-radius:7px;padding:7px 9px;font-size:13px}
textarea{font-family:ui-monospace,monospace;font-size:12px;resize:vertical}
button{background:var(--ac);color:#04101f;border:0;border-radius:7px;padding:8px 12px;font-weight:700;cursor:pointer;font-size:12.5px}
button.sec{background:#232d3a;color:var(--fg)}button.bad{background:var(--bad);color:#fff}
button.big{padding:12px 10px;font-size:14px;flex:1}
button:disabled{opacity:.45;cursor:default}
.btns{display:flex;gap:8px;flex-wrap:wrap}
.pill{font-size:11.5px;padding:2px 9px;border-radius:999px;background:#232d3a;color:var(--fg);font-weight:600}
.pill.ok{background:rgba(34,197,94,.18);color:var(--ok)}.pill.bad{background:rgba(239,68,68,.18);color:var(--bad)}
.row{display:flex;gap:8px;align-items:center}.row>*{flex:1}
.kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
.kpi{background:var(--panel2);border:1px solid var(--bd);border-radius:8px;padding:10px 12px}
.kpi .lbl{font-size:11px;color:var(--mu)}.kpi .val{font-size:19px;font-weight:700;font-family:ui-monospace,monospace;margin-top:2px}
.kpi .sub{font-size:11px;color:var(--mu);font-family:ui-monospace,monospace;margin-top:2px}
.bars{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-top:12px}
.bar-wrap{background:var(--panel2);border:1px solid var(--bd);border-radius:8px;padding:8px 10px}
.bar-track{height:6px;background:#1e293b;border-radius:99px;overflow:hidden;margin-top:6px}
.bar-fill{height:100%;background:var(--ac);width:50%;transition:width .15s}
pre{margin:0;white-space:pre-wrap;font-size:11.5px;max-height:260px;overflow:auto;color:#9fb0c3;background:#090d12;border:1px solid var(--bd);border-radius:8px;padding:10px;font-family:ui-monospace,monospace}
.hint{margin:8px 0 2px;color:var(--mu);font-size:11.5px;line-height:1.4}
</style></head><body>
<header>
 <h1>Автопилот X-Plane — Пилот</h1>
 <span id="pill" class="pill bad">off</span>
 <span id="actionPill" class="pill">—</span>
 <span id="phasePill" class="pill">—</span>
 <span style="flex:1"></span>
 <span id="elapsed" style="color:var(--mu);font-family:ui-monospace,monospace"></span>
</header>
<main>
 <div class="card">
  <h3>Пилот</h3>
  <div class="btns">
   <button id="btnTakeoff" class="big" onclick="press('takeoff')">Взлёт</button>
   <button id="btnFly" class="big sec" onclick="press('fly')">Лететь</button>
  </div>
  <div class="btns" style="margin-top:8px">
   <button id="btnLand" class="big" style="background:var(--ok);color:#04140a" onclick="press('land')">Посадить</button>
   <button id="btnStop" class="big bad" onclick="press('stop')">Стоп</button>
  </div>
  <div class="hint">
   Один процесс на всё: <b>Взлёт</b> (политика взлёта, после 120 м AGL — полёт по задатчикам),
   <b>Лететь</b> (ALT / IAS / HDG), <b>Посадить</b> (пилот сам идёт на точку входа в створ,
   ловит ось и глиссаду, садится), <b>Стоп</b> (снять override). Кнопка, нажатая до запуска,
   запускает процесс. Полосу пилот берёт из X-Plane (apt.dat + координаты) — курс и высоту
   вводить не нужно; поле «Полоса» — только если нужна конкретная (например USSS/26R).
  </div>
  <div class="row">
   <div><label>Высота, м MSL</label><input id="alt" type="number" step="10" value="1000"></div>
   <div><label>Скорость, м/с</label><input id="ias" type="number" step="1" value="46"></div>
  </div>
  <div class="row">
   <div><label>Курс, ° (пусто = держать)</label><input id="hdg" type="number" step="1" placeholder="авто"></div>
   <div><label>Полоса (пусто = авто)</label><input id="rwy" placeholder="USSS/26R"></div>
  </div>
  <label>Точки маршрута: «широта, долгота[, высота, скорость]» построчно</label>
  <textarea id="route" rows="3" placeholder="56.7447, 60.7412, 600, 46&#10;56.7300, 60.7000"></textarea>
  <div class="btns" style="margin-top:8px">
   <button class="sec" style="flex:1" onclick="press('route')">Лететь по точкам</button>
  </div>
  <label>Канал X-Plane</label>
  <select id="transport" onchange="$('port').value=this.value==='xpc'?49009:49000">
   <option value="xpc" selected>XPlaneConnect (xpc : 49009)</option>
   <option value="rref">Встроенный UDP RREF (49000)</option>
  </select>
  <div class="row"><div><label>Host</label><input id="host" value="127.0.0.1"></div>
   <div><label>Порт</label><input id="port" value="49009"></div></div>
  <div id="msg" style="margin-top:8px;color:var(--warn);font-size:12px"></div>
 </div>
 <div style="display:flex;flex-direction:column;gap:14px">
  <div class="card">
   <h3>Приборы и рули</h3>
   <div class="kpis">
    <div class="kpi"><div class="lbl">Высота</div><div class="val" id="kAlt">—</div><div class="sub" id="kAltSub">—</div></div>
    <div class="kpi"><div class="lbl">Скорость (IAS)</div><div class="val" id="kSpd">—</div><div class="sub" id="kSpdSub">—</div></div>
    <div class="kpi"><div class="lbl">Курс (HDG)</div><div class="val" id="kHdg">—</div><div class="sub" id="kHdgSub">—</div></div>
    <div class="kpi"><div class="lbl">Крен (Roll)</div><div class="val" id="kPhi">—</div><div class="sub" id="kTheta">тангаж —</div></div>
    <div class="kpi"><div class="lbl">Верт. скорость</div><div class="val" id="kVz">—</div><div class="sub" id="kAgl">—</div></div>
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
const NAMES = {takeoff:"Взлёт", fly:"Полёт", land:"Посадка", route:"Маршрут", stop:"Стоп"};
function fmt(v, d){ return (v===undefined||v===null||!Number.isFinite(Number(v))) ? "—" : Number(v).toFixed(d); }
function setBar(bId, vId, val, isThr){
  if(val===undefined||val===null||!Number.isFinite(Number(val))){ $(vId).textContent="—"; $(bId).style.width="0%"; return; }
  const x = Number(val);
  $(vId).textContent = (isThr ? (x*100).toFixed(0)+"%" : x.toFixed(2));
  const pct = isThr ? Math.max(0, Math.min(100, x*100)) : Math.max(0, Math.min(100, (x+1)*50));
  $(bId).style.width = pct.toFixed(0) + "%";
}
async function post(url, body){
  const r = await fetch(url, {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify(body||{})});
  const j = await r.json(); $("msg").textContent = j.ok ? "" : (j.error||"ошибка"); poll();
  return j;
}
function payload(act){
  const p = {action: act, alt: $("alt").value, ias: $("ias").value, hdg: (act==="takeoff") ? "" : $("hdg").value, rwy: $("rwy").value};
  if(act === "route") p.route = $("route").value;
  return p;
}
async function press(act){
  if(act === "stop"){ await post("api/stop", {}); return; }
  const s = await (await fetch("api/status")).json();
  if(s.running){ await post("api/action", payload(act)); return; }
  const p = payload(act);
  p.transport = $("transport").value; p.host = $("host").value; p.port = $("port").value;
  await post("api/start", p);
}
async function poll(){
  try{
    const s = await (await fetch("api/status")).json();
    $("pill").textContent = s.running ? "running" : "off";
    $("pill").className = "pill " + (s.running ? "ok" : "bad");
    $("actionPill").textContent = NAMES[s.action] || s.action || "—";
    $("elapsed").textContent = s.running ? s.elapsed + " s" : "";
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
    $("kAgl").textContent = t.agl !== undefined ? "AGL " + fmt(t.agl, 1) + " м" : "над землёй —";
    $("kThr").textContent = t.thr !== undefined ? fmt(t.thr*100, 0) + "%" : "—";
    $("kRud").textContent = "руль " + fmt(t.rud, 2);
    setBar("bAil", "vAil", t.ail, false);
    setBar("bElev", "vElev", t.elev, false);
    setBar("bRud", "vRud", t.rud, false);
    setBar("bThr", "vThr", t.thr, true);
    $("log").textContent = (s.log||[]).join("\\n");
    $("btnStop").disabled = !s.running;
  } catch(e){}
}
poll(); setInterval(poll, 1000);
</script></body></html>
"""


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
        if self.path == "/api/action":
            res = self.app.action(body)
            return self._send(HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST, res)
        if self.path == "/api/targets":
            res = self.app.set_targets(body)
            return self._send(HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST, res)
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
