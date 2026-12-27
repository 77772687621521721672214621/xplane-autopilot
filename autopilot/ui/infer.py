"""
autopilot/ui/infer.py
=====================
Веб-пульт «Пилот» поверх единого in-process роутера (`AutopilotRouter`).

Без подпроцессов и без файлового обмена: сервер один раз загружает 3 модели и
справочник `apt.dat`, сразу подключается к X-Plane в режиме **Standby** и отдаёт
живую телеметрию браузеру по SSE (`/api/stream`, ~8 Гц).

Запуск:
    python -m autopilot infer                           # http://127.0.0.1:1489
    python -m autopilot infer --host 0.0.0.0 --port 1489
    python -m autopilot infer --xplane-host 192.168.1.50 --transport xpc --xpc-port 49009
"""

from __future__ import annotations

import argparse
import json
import signal
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

from ..bridge.router import ACTIONS, MODEL_ROLES, AutopilotRouter, parse_route_text
from ..bridge.xplane import XPC_PORT
from .infer_page import HTML
from .runctl import PROJECT_ROOT

#: Совместимость со старыми именами констант (используются в тестах).
_MODEL_ROLES = MODEL_ROLES
_ACTIONS = ACTIONS
_parse_route = parse_route_text


class _Handler(BaseHTTPRequestHandler):
    router: AutopilotRouter

    def log_message(self, fmt: str, *args) -> None:
        return

    def _send(self, code: int, payload: Any, ctype: str = "application/json") -> None:
        body = payload.encode("utf-8") if isinstance(payload, str) else json.dumps(
            payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", f"{ctype}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _stream_sse(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        try:
            while not self.router._stop_ev.is_set():
                data = self.router.snapshot_json()
                self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
                self.wfile.flush()
                time.sleep(0.25)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def do_GET(self) -> None:                            # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        if path in ("/", "/index.html"):
            return self._send(HTTPStatus.OK, HTML, "text/html")
        if path == "/api/status":
            return self._send(HTTPStatus.OK, self.router.snapshot())
        if path == "/api/stream":
            return self._stream_sse()
        if path == "/api/runways":
            qs = parse_qs(parsed.query)
            q = (qs.get("q") or [""])[0]
            return self._send(HTTPStatus.OK, self.router.search_runways(q))
        return self._send(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self) -> None:                           # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            return self._send(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "bad json"})

        path = urlparse(self.path).path
        res: Dict[str, Any]
        if path == "/api/ap":
            res = self.router.set_ap(bool(body.get("engaged")))
        elif path == "/api/action":
            res = self.router.command(body)
        elif path == "/api/targets":
            res = self.router.set_targets(body)
        elif path == "/api/runway":
            res = self.router.set_runway(str(body.get("rwy") or ""))
        elif path == "/api/route":
            res = self.router.set_route(body.get("route"))
        elif path == "/api/waypoint":
            res = self.router.add_waypoint_local(float(body.get("n", 0.0)), float(body.get("e", 0.0)))
        elif path == "/api/circuit":
            res = self.router.build_circuit_route(str(body.get("side") or "left"))
        elif path == "/api/flight":
            res = self.router.plan_flight(
                dest_ref=str(body.get("dest") or ""),
                alt_m=body.get("alt"),
                ias_ms=body.get("ias"),
                dep_ref=str(body.get("dep") or "") or None,
                start_now=bool(body.get("start", False)),
            )
        elif path == "/api/record":
            res = self.router.set_recording(bool(body.get("enabled", False)))
        elif path == "/api/connection":
            res = self.router.set_connection(
                str(body.get("transport") or "xpc"),
                str(body.get("host") or "127.0.0.1"),
                int(body.get("port") or XPC_PORT),
            )
        else:
            return self._send(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not found"})
        return self._send(HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST, res)


class InferServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, addr, handler_cls, router: AutopilotRouter) -> None:
        self.router = router
        super().__init__(addr, handler_cls)


def create_server(
    host: str = "127.0.0.1",
    port: int = 1489,
    root: Path = PROJECT_ROOT,
    xplane_host: str = "127.0.0.1",
    transport: str = "xpc",
    xplane_port: int = XPC_PORT,
    hz: int = 25,
    start_router: bool = True,
    preload_models: bool = True,
) -> InferServer:
    router = AutopilotRouter(
        root=root,
        host=xplane_host,
        transport=transport,
        port=xplane_port,
        hz=hz,
        preload_models=preload_models and not (
            any(not (Path(root) / rel).exists() for rel in MODEL_ROLES.values())
        ),
    )
    if start_router:
        router.start()
    handler = type("InferHandler", (_Handler,), {"router": router})
    return InferServer((host, int(port)), handler, router)


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(prog="autopilot infer",
                                description="Единый пульт инференса автопилота (X-Plane 11)")
    p.add_argument("--host", default="127.0.0.1", help="адрес веб-пульта (0.0.0.0 для доступа с телефона)")
    p.add_argument("--port", type=int, default=1489, help="порт веб-пульта")
    p.add_argument("--xplane-host", default="127.0.0.1", help="IP машины с X-Plane")
    p.add_argument("--transport", choices=("xpc", "rref", "auto"), default="xpc")
    p.add_argument("--xplane-port", type=int, default=XPC_PORT, help="порт X-Plane (49009 для xpc, 49000 для rref)")
    p.add_argument("--hz", type=int, default=25, help="частота цикла управления, Гц")
    a = p.parse_args(argv)

    srv = create_server(
        host=a.host,
        port=a.port,
        xplane_host=a.xplane_host,
        transport=a.transport,
        xplane_port=a.xplane_port,
        hz=a.hz,
        start_router=True,
        preload_models=True,
    )

    def _handle_sig(_sig, _frame) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _handle_sig)
    print(f"[infer] http://{a.host}:{a.port}  (X-Plane: {a.transport}://{a.xplane_host}:{a.xplane_port})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[infer] остановка, снимаю override...", flush=True)
    finally:
        srv.router.close()
        srv.server_close()
