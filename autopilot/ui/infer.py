"""
infer.py
========
Локальный пульт ИНФЕРЕНСА: только запуск полёта/миссии на готовых чекпойнтах.

Отделён от пульта обучения (`autopilot web`) намеренно: обучение живёт на сервере
с GPU, а инференс — на ноутбуке рядом с X-Plane. Здесь нет ни тюнинга гиперпараметров,
ни бенчмарков: выбрать чекпойнты, включить режим (симулятор / shadow / управление),
посмотреть фазу, телеметрию и лог.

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

#: Режимы запуска: подпись -> дополнительные флаги `autopilot mission`.
_MODES = {
    "sim": [],                                            # встроенный 6-DoF симулятор миссии
    "shadow": ["--xplane"],                               # читаем X-Plane, рули не трогаем
    "control": ["--xplane", "--control"],                 # активное управление X-Plane
}


def _ckpt_list(root: Path) -> Dict[str, List[str]]:
    """Чекпойнты проекта: корень + runs/*/checkpoints/best.pt (goal и ils раздельно)."""
    goal: List[str] = []
    ils: List[str] = []
    cands = sorted(root.glob("*.pt")) + sorted(root.glob("runs/*/checkpoints/best.pt"))
    for p in cands:
        rel = str(p.relative_to(root))
        (ils if "ils" in p.name.lower() or "ils" in str(p.parent).lower() else goal).append(rel)
    return {"goal": goal, "ils": ils}


class InferApp:
    """Один активный процесс миссии + хвост его лога/телеметрии."""

    def __init__(self, root: Path = PROJECT_ROOT) -> None:
        self.root = Path(root)
        self.proc: Optional[subprocess.Popen] = None
        self.mode = "sim"
        self.cmd = ""
        self.log_path = self.root / "artifacts" / "infer.log"
        self.rec_path = self.root / "artifacts" / "infer_telemetry.jsonl"
        self.started_at = 0.0
        self._lock = threading.Lock()

    # --- служебное ---------------------------------------------------------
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
        lines = self._tail(self.rec_path, 1)
        if not lines:
            return None
        try:
            return json.loads(lines[-1])
        except ValueError:
            return None

    def status(self) -> Dict[str, Any]:
        return {
            "running": self.running(),
            "mode": self.mode,
            "cmd": self.cmd,
            "elapsed": round(time.time() - self.started_at, 1) if self.running() else 0.0,
            "log": [ln.rstrip("\n") for ln in self._tail(self.log_path, 30)],
            "telemetry": self._telemetry(),
            "checkpoints": _ckpt_list(self.root),
        }

    # --- управление --------------------------------------------------------
    def start(self, body: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if self.running():
                return {"ok": False, "error": "уже запущено"}
            mode = str(body.get("mode") or "sim")
            if mode not in _MODES:
                return {"ok": False, "error": f"неизвестный режим {mode!r}"}
            goal = str(body.get("goal_checkpoint") or "").strip()
            ils = str(body.get("ils_checkpoint") or "").strip()
            if not goal:
                return {"ok": False, "error": "нужен goal-чекпойнт"}
            for name in (goal, ils):
                if name and not (self.root / name).exists():
                    return {"ok": False, "error": f"нет файла {name}"}

            cmd = [python_executable(), "-m", "autopilot", "mission",
                   "--goal-checkpoint", goal]
            if ils:
                cmd += ["--ils-checkpoint", ils]
            cmd += _MODES[mode]
            if mode != "sim":
                cmd += ["--host", str(body.get("host") or "127.0.0.1"),
                        "--port", str(int(body.get("port") or 49000))]
            for key, flag in (("dist", "--dist"), ("lat", "--lat"), ("hdg", "--hdg"),
                              ("crosswind", "--crosswind")):
                val = body.get(key)
                if val not in (None, ""):
                    cmd += [flag, str(float(val))]
            cmd += ["--record", str(self.rec_path)]

            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.rec_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "w") as log:
                log.write("# " + " ".join(cmd) + "\n")
                log.flush()
                self.proc = subprocess.Popen(cmd, cwd=str(self.root), stdout=log,
                                             stderr=subprocess.STDOUT)
            self.mode, self.cmd, self.started_at = mode, " ".join(cmd), time.time()
            return {"ok": True, "mode": mode}

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            if not self.running():
                return {"ok": True, "note": "не запущено"}
            assert self.proc is not None
            try:
                self.proc.send_signal(signal.SIGTERM)
                self.proc.wait(timeout=5.0)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            return {"ok": True}



HTML = """<!doctype html><html lang="ru"><head><meta charset="utf-8">
<title>Инференс автопилота</title><style>
:root{--bg:#0f1216;--panel:#171c22;--bd:#232b34;--fg:#dfe6ee;--mu:#8b98a7;--ac:#4ea1ff;--ok:#3fbf7f;--bad:#e25555}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif}
header{padding:14px 18px;border-bottom:1px solid var(--bd);display:flex;gap:12px;align-items:center}
h1{font-size:16px;margin:0}main{padding:16px 18px;display:grid;gap:14px;grid-template-columns:340px 1fr}
.card{background:var(--panel);border:1px solid var(--bd);border-radius:10px;padding:14px}
label{display:block;margin:8px 0 4px;color:var(--mu);font-size:12px}
select,input{width:100%;background:#0d1116;color:var(--fg);border:1px solid var(--bd);border-radius:8px;padding:7px}
button{background:var(--ac);color:#04101f;border:0;border-radius:8px;padding:9px 14px;font-weight:700;cursor:pointer}
button.sec{background:#2a333d;color:var(--fg)}button:disabled{opacity:.5;cursor:default}
.pill{font-size:12px;padding:2px 8px;border-radius:999px;background:#2a333d;color:var(--fg)}
.pill.ok{background:rgba(63,191,127,.18);color:var(--ok)}.pill.bad{background:rgba(226,85,85,.18);color:var(--bad)}
pre{margin:0;white-space:pre-wrap;font-size:12px;max-height:320px;overflow:auto;color:#b9c4d0}
table{width:100%;border-collapse:collapse;font-size:12px}td{padding:3px 6px;border-bottom:1px solid var(--bd)}
td:first-child{color:var(--mu);width:45%}.row{display:flex;gap:8px}.row>*{flex:1}
</style></head><body>
<header><h1>Инференс автопилота</h1><span id="pill" class="pill bad">off</span>
<span id="mode" class="pill">sim</span><span style="flex:1"></span>
<span id="elapsed" style="color:var(--mu)"></span></header>
<main>
 <div class="card">
  <label>Goal-чекпойнт (24)</label><select id="goal"></select>
  <label>ILS-чекпойнт (28, необязательно)</label><select id="ils"></select>
  <label>Режим</label>
  <select id="rmode"><option value="sim">Симулятор (без X-Plane)</option>
   <option value="shadow">X-Plane: shadow (только чтение)</option>
   <option value="control">X-Plane: активное управление</option></select>
  <div class="row"><div><label>X-Plane host</label><input id="host" value="127.0.0.1"></div>
   <div><label>Порт UDP</label><input id="port" value="49000"></div></div>
  <div class="row"><div><label>Удаление, м</label><input id="dist" value="3000"></div>
   <div><label>Смещение, м</label><input id="lat" value="120"></div></div>
  <div class="row"><div><label>Курс, град</label><input id="hdg" value="-15"></div>
   <div><label>Бок. ветер, м/с</label><input id="crosswind" value="4"></div></div>
  <div class="row" style="margin-top:12px"><button id="start">Старт</button>
   <button id="stop" class="sec">Стоп</button></div>
  <div id="msg" style="margin-top:10px;color:var(--mu);font-size:12px"></div>
 </div>
 <div class="card"><h3 style="margin:0 0 8px;font-size:14px">Телеметрия</h3><table id="tel"></table>
  <h3 style="margin:14px 0 8px;font-size:14px">Лог</h3><pre id="log"></pre></div>
</main><script>
const $ = id => document.getElementById(id);
const TEL = [["phase","Фаза"],["h","Высота, м"],["ias","IAS, м/с"],["vz","Vz, м/с"],
             ["phi","Крен, °"],["hdg","Курс, °"],["dist","До торца, м"],["lat","Бок. откл., м"]];
let ck = {};
function fill(sel, items, empty){ const el=$(sel); el.innerHTML = empty ? '<option value="">(PID)</option>' : "";
  (items||[]).forEach(v=>{const o=document.createElement("option");o.value=v;o.textContent=v;el.appendChild(o);}); }
async function poll(){ const s = await (await fetch("api/status")).json();
  $("pill").textContent = s.running ? "running" : "off";
  $("pill").className = "pill " + (s.running ? "ok" : "bad");
  $("mode").textContent = s.mode; $("elapsed").textContent = s.running ? s.elapsed + " s" : "";
  if(s.checkpoints){ const j = JSON.stringify(s.checkpoints); if(j !== JSON.stringify(ck)){ ck = s.checkpoints;
    fill("goal", ck.goal, false); fill("ils", ck.ils, true); } }
  const t = s.telemetry || {};
  $("tel").innerHTML = TEL.map(([k,label])=>{ let v = t[k];
    if(v === undefined || v === null) v = "—";
    else if(typeof v === "number") v = Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(2);
    return "<tr><td>"+label+"</td><td>"+v+"</td></tr>"; }).join("");
  $("log").textContent = (s.log||[]).join("\\n");
  $("start").disabled = s.running; $("stop").disabled = !s.running; }
async function post(url, body){ const r = await fetch(url, {method:"POST",
  headers:{"Content-Type":"application/json"}, body: JSON.stringify(body||{})});
  const j = await r.json(); $("msg").textContent = j.ok ? "" : (j.error||"ошибка"); poll(); }
$("start").onclick = () => post("api/start", {goal_checkpoint:$("goal").value,
  ils_checkpoint:$("ils").value, mode:$("rmode").value, host:$("host").value,
  port:$("port").value, dist:$("dist").value, lat:$("lat").value,
  hdg:$("hdg").value, crosswind:$("crosswind").value});
$("stop").onclick = () => post("api/stop");
poll(); setInterval(poll, 1000);
</script></body></html>"""


class _Handler(BaseHTTPRequestHandler):
    app: InferApp

    def log_message(self, fmt: str, *args) -> None:      # без спама в консоль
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
            return self._send(HTTPStatus.OK, self.app.start(body))
        if self.path == "/api/stop":
            return self._send(HTTPStatus.OK, self.app.stop())
        return self._send(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not found"})


def create_server(host: str = "127.0.0.1", port: int = 1489,
                  root: Path = PROJECT_ROOT) -> ThreadingHTTPServer:
    app = InferApp(root)
    handler = type("InferHandler", (_Handler,), {"app": app})
    return ThreadingHTTPServer((host, int(port)), handler)


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(prog="autopilot infer",
                                 description="Локальный пульт инференса: полёт/миссия на готовых чекпойнтах.")
    ap.add_argument("--host", default="127.0.0.1", help="по умолчанию только локально")
    ap.add_argument("--port", type=int, default=1489)
    ap.add_argument("--root", default=None, help="корень проекта (по умолчанию <project>)")
    args = ap.parse_args(argv)
    root = Path(args.root) if args.root else PROJECT_ROOT
    srv = create_server(args.host, args.port, root)
    print(f"[infer] listening on http://{args.host}:{srv.server_address[1]} (root: {root})",
          flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
