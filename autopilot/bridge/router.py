"""
autopilot/bridge/router.py
==========================
Единый in-process роутер автопилота для X-Plane 11 (25 Гц, без подпроцессов и
файлового обмена).

Ключевые отличия от старой схемы (`Popen` + `infer_control.json` + `infer_telemetry.jsonl`):
  * Модели (`models/cruise.pt`, `models/ils_landing.pt`, `models/takeoff.pt`) и
    справочник ВПП (`apt.dat`) загружаются **один раз** и живут в памяти процесса.
  * Связь с X-Plane работает постоянно в режиме **Standby (Монитор)**: приборы,
    ближайшие ВПП, 2D-карта и статус канала видны сразу, до включения `override`.
  * Тумблер **AP MASTER (ON / OFF)** плавно берёт или отпускает управление
    (`override_joystick`) без перезапуска процесса и без утечек памяти.
  * Все буферы в памяти имеют фиксированный размер (`deque(maxlen=...)`), а запись
    телеметрии на диск включается только по кнопке (в отдельный файл на полёт).
"""

from __future__ import annotations

from collections import deque
import json
import math
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import torch

from ..check import configure_fp32_eager
from ..rl.policy import ActorCriticNet
from ..sim.dynamics import DEG
from .mission import (
    MissionConfig,
    MissionPhase,
    MissionPilot,
    _agl,
    compute_ils_geometry_scalar,
)
from ..sim.ils_env import TDZ_N_M
from .runways import (
    RunwayEnd,
    RunwayFrame,
    approach_end,
    distance_m,
    find_runway,
    gate_latlon,
    load_runways,
    nearest_runway,
    runways_near,
    search_runways,
)
from .xplane import (
    XPC_PORT,
    BridgeConfig,
    ControlSmoother,
    XPlaneClient,
    make_udp_client,
    no_telemetry_hint,
    telemetry_jump,
    throttle_action,
    transport_label,
    xplane_raw_to_si,
)

#: Каноническая тройка финальных моделей (относительно корня проекта).
MODEL_ROLES: Dict[str, str] = {
    "goal": "models/cruise.pt",
    "ils": "models/ils_landing.pt",
    "takeoff": "models/takeoff.pt",
}

#: Поддерживаемые команды роутера.
ACTIONS = ("takeoff", "fly", "land", "route", "go_around", "hold")


def parse_route_text(text: Any) -> List[List[float]]:
    """Разбирает маршрут из текста («широта, долгота[, высота, скорость]» построчно) или списка."""
    if isinstance(text, (list, tuple)):
        out: List[List[float]] = []
        for row in text:
            vals = [float(x) for x in row]
            if len(vals) < 2:
                raise ValueError(f"нужны хотя бы широта и долгота: {row!r}")
            out.append(vals[:4])
        return out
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


def _num(v: Any) -> Optional[float]:
    if v is None or v == "":
        return None
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


class AutopilotRouter:
    """Потокобезопасный in-process роутер: X-Plane <-> (Takeoff / Cruise / ILS) <-> Web UI."""

    def __init__(
        self,
        root: Path,
        host: str = "127.0.0.1",
        transport: str = "xpc",
        port: int = XPC_PORT,
        hz: int = 25,
        device: Optional[str] = None,
        client_factory: Optional[Callable[..., Tuple[XPlaneClient, str]]] = None,
        preload_models: bool = False,
    ) -> None:
        self.root = Path(root)
        self.host = str(host)
        self.transport = str(transport).lower()
        self.port = int(port)
        self.hz = max(5, int(hz))
        self.dt = 1.0 / self.hz
        self._device_req = device
        self._client_factory = client_factory or make_udp_client

        self._lock = threading.RLock()
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # --- Состояние моделей и пилота ---
        self._dev: Optional[torch.device] = None
        self._models_loaded = False
        self.pilot: Optional[MissionPilot] = None
        self.bridge_cfg = BridgeConfig(
            host=self.host,
            port=49000 if self.transport == "xpc" else self.port,
            transport=self.transport,
            xpc_port=self.port if self.transport == "xpc" else XPC_PORT,
            hz=self.hz,
            shadow=True,
            safety=True,
        )
        self.smoother = ControlSmoother(self.bridge_cfg, self.dt)

        # --- Связь с X-Plane ---
        self._client: Optional[XPlaneClient] = None
        self._channel_kind: str = self.transport
        self._reconnect_req = False
        self._last_rx_time: float = 0.0
        self._last_warn_time: float = 0.0
        self._last_h: Optional[float] = None
        self._teleport_until: float = 0.0
        self._brake: float = 0.0

        # --- Операторское состояние ---
        self.ap_engaged: bool = False
        self.engaged_at: float = 0.0
        self.action_name: str = ""
        self.targets: Dict[str, Optional[float]] = {"alt": 1000.0, "ias": 46.0, "hdg": None}
        self.route_latlon: List[List[float]] = []
        self._route_total: int = 0
        self.land_after_route: bool = True
        self.alert: str = ""
        self._last_logged_phase: str = ""

        # --- ВПП и навигация ---
        self._rwy_manual_ref: str = ""          # пусто = автовыбор из apt.dat
        self.runway: Optional[RunwayEnd] = None
        self.dest_runway: Optional[RunwayEnd] = None
        self._switch_to_dest_after_takeoff: bool = False
        self.frame: Optional[RunwayFrame] = None
        self._rwy_resolved: bool = False
        self._anchor_ne: Optional[Tuple[float, float]] = None
        self._nearby_runways: List[Dict[str, Any]] = []
        self._last_nearby_ts: float = 0.0
        self._runways_pool: Optional[List[RunwayEnd]] = None
        #: Реальная высота полосы в меше X-Plane (может отличаться от apt.dat на 10-15 м).
        self._calibrated_elev: Dict[str, float] = {}

        # --- Буферы фиксированного размера (защита от утечек памяти) ---
        self._logs: Deque[str] = deque(maxlen=120)
        self._trail: Deque[Tuple[float, float]] = deque(maxlen=240)
        self._last_trail_ts: float = 0.0
        self._last_telemetry: Optional[Dict[str, Any]] = None
        self._last_si: Optional[Dict[str, Any]] = None
        self._step_count: int = 0
        self._state_rev: int = 0
        self._cached_snap_rev: int = -1
        self._cached_snap_json: str = "{}"

        # --- Опциональная запись полёта (выключена по умолчанию) ---
        self._record_fp: Optional[Any] = None
        self._record_path: Optional[Path] = None

        if preload_models:
            self._ensure_models()

    # ------------------------------------------------------------------ логи и модели
    def _log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self._logs.append(f"[{ts}] {msg}")
        self._state_rev += 1

    def missing_models(self) -> List[str]:
        return [rel for rel in MODEL_ROLES.values() if not (self.root / rel).exists()]

    def _ensure_models(self) -> Optional[str]:
        """Загружает финальную тройку моделей ровно один раз за жизнь процесса."""
        if self._models_loaded and self.pilot is not None:
            return None
        missing = self.missing_models()
        if missing:
            return f"не хватает моделей: {', '.join(missing)}"
        configure_fp32_eager()
        self._dev = torch.device(self._device_req or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        if self._dev.type == "cpu":
            # Для маленькой MLP (256x256) на 25 Гц многопоточный OpenMP только жжёт CPU на spin-wait.
            torch.set_num_threads(1)
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
        goal_net = ActorCriticNet.from_checkpoint(str(self.root / MODEL_ROLES["goal"]), self._dev)
        ils_net = ActorCriticNet.from_checkpoint(str(self.root / MODEL_ROLES["ils"]), self._dev)
        takeoff_net = ActorCriticNet.from_checkpoint(str(self.root / MODEL_ROLES["takeoff"]), self._dev)
        self.pilot = MissionPilot(goal_net, ils_net, MissionConfig(), device=self._dev, takeoff_policy=takeoff_net)
        self._models_loaded = True
        if self.runway is not None:
            decl_deg = float((self._last_si or {}).get("decl", 0.0)) / DEG
            self.pilot.set_runway((self.runway.hdg_true_deg + decl_deg) % 360.0, self.runway.elev_m)
        elif self._last_si is not None:
            hdg_mag = (float(self._last_si["psi"]) / DEG) % 360.0
            agl = _agl(self._last_si, 0.0)
            self.pilot.set_runway(hdg_mag, float(self._last_si["h"]) - agl)
        self._log(f"модели загружены ({self._dev}): cruise, ils_landing, takeoff")
        return None

    def _get_runways_pool(self) -> List[RunwayEnd]:
        if self._runways_pool is None:
            try:
                self._runways_pool = load_runways(cache_dir=self.root / "artifacts")
            except Exception:
                self._runways_pool = []
        return self._runways_pool

    # ------------------------------------------------------------------ жизненный цикл
    def start(self) -> None:
        """Запускает фоновый 25 Гц цикл связи с X-Plane в режиме Standby."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_ev.clear()
            self._thread = threading.Thread(target=self._loop, name="autopilot-router", daemon=True)
            self._thread.start()

    def close(self) -> None:
        """Безопасно останавливает роутер, снимая override и закрывая сокет/файлы."""
        self._stop_ev.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=3.0)
        with self._lock:
            self._safe_release_controls()
            self._close_client()
            self._close_recording()

    def _close_client(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None

    def _safe_release_controls(self) -> None:
        if self._client is not None:
            try:
                self._client.set_brakes(0.0)
                self._client.set_override(False)
            except Exception:
                pass
        self._brake = 0.0
        self.ap_engaged = False

    def _connect_client(self) -> None:
        self._close_client()
        rref_port = self.port if self.transport == "rref" else 49000
        xpc_port = self.port if self.transport == "xpc" else XPC_PORT
        client, kind = self._client_factory(
            self.host, rref_port, 49005, self.transport, xpc_port
        )
        client.subscribe(self.hz)
        self._client = client
        self._channel_kind = kind
        self._last_warn_time = time.time()
        lbl = transport_label(kind, self.host, rref_port, 49005, xpc_port)
        self._log(f"канал X-Plane: {lbl} (Standby)")

    # ------------------------------------------------------------------ управление ВПП
    def _apply_runway_obj(self, rwy: RunwayEnd, decl_deg: float, src: str) -> None:
        hdg_mag = (rwy.hdg_true_deg + decl_deg) % 360.0
        elev_m = self._calibrated_elev.get(rwy.ref, rwy.elev_m)
        self.runway = rwy
        self.frame = RunwayFrame.from_runway(rwy)
        self._rwy_resolved = True
        self._trail.clear()
        if self.pilot is not None:
            self.pilot.set_runway(hdg_mag, elev_m)
        self._log(f"полоса {rwy.ref} ({rwy.airport}): курс {hdg_mag:.1f}°M, порог {elev_m:.0f}м [{src}]")

    def _resolve_runway_if_needed(self, si: Dict[str, Any], agl: float, on_ground: bool) -> None:
        if self._rwy_resolved:
            return
        lat, lon = si.get("lat"), si.get("lon")
        decl_deg = float(si.get("decl", 0.0)) / DEG
        pool = self._get_runways_pool()
        if self._rwy_manual_ref:
            found = find_runway(self._rwy_manual_ref, rwys=pool)
            if found is not None:
                self._apply_runway_obj(found, decl_deg, f"выбрана {self._rwy_manual_ref}")
                return
            self._log(f"полоса {self._rwy_manual_ref!r} не найдена — автопоиск по координатам")
            self._rwy_manual_ref = ""
        if lat is not None and lon is not None and pool:
            rwy = (nearest_runway(lat, lon, rwys=pool, radius_km=8.0) if on_ground
                   else approach_end(lat, lon, rwys=pool, gate_m=5500.0))
            if rwy is not None:
                src = "авто: на полосе" if on_ground else "авто: ближайший заход"
                self._apply_runway_obj(rwy, decl_deg, src)
                return
        # Запасной путь: привязка к самолёту
        hdg_mag = (float(si["psi"]) / DEG) % 360.0
        elev = float(si["h"]) - agl
        if self.pilot is not None:
            self.pilot.set_runway(hdg_mag, elev)
        if lat is not None and lon is not None:
            self.frame = RunwayFrame.from_anchor(lat, lon, hdg_mag - decl_deg)
        self._rwy_resolved = True
        self._log(f"привязка к самолёту: курс {hdg_mag:.1f}°M, высота {elev:.0f}м")

    def _refresh_nearby(self, lat: float, lon: float) -> None:
        now = time.time()
        if now - self._last_nearby_ts < 2.5:
            return
        self._last_nearby_ts = now
        pool = self._get_runways_pool()
        if not pool:
            return
        near = runways_near(pool, lat, lon, radius_km=80.0)[:10]
        self._nearby_runways = [
            {
                "ref": r.ref,
                "icao": r.icao,
                "designator": r.designator,
                "airport": r.airport,
                "hdg_true": round(r.hdg_true_deg, 1),
                "elev_m": round(r.elev_m, 0),
                "length_m": round(r.length_m, 0),
                "dist_km": round(d / 1000.0, 1),
            }
            for d, r in near
        ]

    # ------------------------------------------------------------------ API команд
    def set_runway(self, ref: str) -> Dict[str, Any]:
        """Меняет активную полосу на лету (пустая строка или 'AUTO' = автовыбор)."""
        with self._lock:
            clean = str(ref or "").strip().upper()
            if clean in ("", "AUTO"):
                self._rwy_manual_ref = ""
                self._rwy_resolved = False
                self.runway = None
                self.frame = None
                self._log("полоса сброшена в режим АВТО")
                return {"ok": True, "rwy": "AUTO"}
            pool = self._get_runways_pool()
            found = find_runway(clean, rwys=pool)
            if found is None:
                return {"ok": False, "error": f"полоса {clean!r} не найдена в apt.dat"}
            self._rwy_manual_ref = found.ref
            decl_deg = float((self._last_si or {}).get("decl", 0.0)) / DEG
            self._apply_runway_obj(found, decl_deg, "ручной выбор")
            return {"ok": True, "rwy": found.ref}

    def search_runways(self, query: str, limit: int = 25) -> List[Dict[str, Any]]:
        pool = self._get_runways_pool()
        lat = (self._last_si or {}).get("lat")
        lon = (self._last_si or {}).get("lon")
        q = str(query or "").strip()
        if not q and lat is not None and lon is not None:
            near = runways_near(pool, lat, lon, radius_km=250.0)[:limit]
            return [
                {
                    "ref": r.ref, "icao": r.icao, "designator": r.designator,
                    "airport": r.airport, "elev_m": round(r.elev_m, 0),
                    "length_m": round(r.length_m, 0), "dist_km": round(d / 1000.0, 1),
                }
                for d, r in near
            ]
        found = search_runways(q, rwys=pool, limit=limit)
        out: List[Dict[str, Any]] = []
        for r in found:
            d_km = round(distance_m(lat, lon, r.lat, r.lon) / 1000.0, 1) if (lat is not None and lon is not None) else None
            out.append({
                "ref": r.ref, "icao": r.icao, "designator": r.designator,
                "airport": r.airport, "elev_m": round(r.elev_m, 0),
                "length_m": round(r.length_m, 0), "dist_km": d_km,
            })
        return out

    def plan_flight(
        self,
        dest_ref: str,
        alt_m: Optional[float] = None,
        ias_ms: Optional[float] = None,
        dep_ref: Optional[str] = None,
        start_now: bool = False,
    ) -> Dict[str, Any]:
        """Строит перелёт A -> B к любой полосе мира из apt.dat (взлёт -> эшелон -> снижение -> посадка)."""
        with self._lock:
            pool = self._get_runways_pool()
            dest = find_runway(dest_ref, rwys=pool)
            if dest is None:
                return {"ok": False, "error": f"полоса назначения {dest_ref!r} не найдена"}
            if dep_ref:
                dep_res = self.set_runway(dep_ref)
                if not dep_res.get("ok"):
                    return dep_res

            si = self._last_si or {}
            if "lat" in si and "lon" in si:
                lat0, lon0 = float(si["lat"]), float(si["lon"])
            elif self.runway is not None:
                lat0, lon0 = self.runway.lat, self.runway.lon
            else:
                return {"ok": False, "error": "нет координат старта (нет телеметрии и полосы вылета)"}

            cruise_alt = float(alt_m) if alt_m is not None else float(self.targets.get("alt") or max(1000.0, dest.elev_m + 700.0))
            cruise_alt = max(cruise_alt, dest.elev_m + 350.0)
            cruise_ias = float(ias_ms) if ias_ms is not None else float(self.targets.get("ias") or 46.0)

            # Точка подхода: 7 км перед торцом полосы назначения по её оси
            app_lat, app_lon = gate_latlon(dest, 7000.0)
            total_m = distance_m(lat0, lon0, app_lat, app_lon)
            route: List[List[float]] = []

            # Промежуточные точки каждые ~35 км для точности курса на дальних перелётах
            if total_m > 35000.0:
                n_seg = max(2, int(total_m // 35000.0) + 1)
                for i in range(1, n_seg):
                    frac = i / n_seg
                    lat_i = lat0 + (app_lat - lat0) * frac
                    lon_i = lon0 + (app_lon - lon0) * frac
                    rem_m = total_m * (1.0 - frac)
                    # Плавное снижение за последние 25 км до точки подхода
                    h_i = cruise_alt if rem_m > 25000.0 else max(dest.elev_m + 350.0, dest.elev_m + 300.0 + (cruise_alt - dest.elev_m - 300.0) * (rem_m / 25000.0))
                    route.append([round(lat_i, 6), round(lon_i, 6), round(h_i, 0), round(cruise_ias, 1)])
            elif total_m > 12000.0:
                mid_lat = 0.5 * (lat0 + app_lat)
                mid_lon = 0.5 * (lon0 + app_lon)
                route.append([round(mid_lat, 6), round(mid_lon, 6), round(cruise_alt, 0), round(cruise_ias, 1)])

            # Финальная точка перед входом в створ (GATE 5.5 км)
            route.append([round(app_lat, 6), round(app_lon, 6), round(dest.elev_m + 300.0, 0), 45.0])

            self.dest_runway = dest
            self.route_latlon = route
            self.land_after_route = True
            self.targets["alt"] = round(cruise_alt, 0)
            self.targets["ias"] = round(cruise_ias, 1)
            self._state_rev += 1

            on_ground_now = bool((self._last_telemetry or {}).get("on_ground", False))
            self._switch_to_dest_after_takeoff = bool(on_ground_now and self.runway is not None and self.runway.ref != dest.ref)
            if not on_ground_now:
                self._rwy_manual_ref = dest.ref
                decl_deg = float(si.get("decl", 0.0)) / DEG
                self._apply_runway_obj(dest, decl_deg, "назначение")
            self._log(f"перелёт -> {dest.ref} ({dest.airport}), {total_m / 1000.0:.1f} км, H={cruise_alt:.0f}м")

            if start_now:
                return self.command({"action": "route", "land_after": True})
            return {"ok": True, "dest": dest.ref, "dist_km": round(total_m / 1000.0, 1), "route": list(route)}

    def _activate_dest_runway_and_route(self, si: Dict[str, Any]) -> None:
        """После завершения взлёта переключает активную ВПП на полосу назначения и перестраивает маршрут."""
        if not self._switch_to_dest_after_takeoff or self.dest_runway is None or self.pilot is None:
            return
        self._switch_to_dest_after_takeoff = False
        dest = self.dest_runway
        self._rwy_manual_ref = dest.ref
        decl_deg = float(si.get("decl", 0.0)) / DEG
        self._apply_runway_obj(dest, decl_deg, "переход на ВПП назначения")
        if self.frame is not None and self.route_latlon:
            pts: List[Tuple[float, float, float, float]] = []
            for row in self.route_latlon:
                rn, re = self.frame.to_local(row[0], row[1])
                ralt = row[2] if len(row) > 2 else float(self.targets.get("alt") or 1000.0)
                rias = row[3] if len(row) > 3 else float(self.targets.get("ias") or 46.0)
                pts.append((rn, re, float(ralt), float(rias)))
            self._route_total = len(pts)
            self.pilot.set_route(pts, land_after=self.land_after_route)

    def set_targets(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """Мгновенно обновляет задатчики ALT / IAS / HDG на лету (включая крейсерскую высоту на маршруте)."""
        with self._lock:
            for k in ("alt", "ias", "hdg"):
                if k in body:
                    self.targets[k] = _num(body[k])
            if self.pilot is not None:
                if self.action_name == "fly":
                    self.pilot.set_targets(self.targets["alt"], self.targets["ias"], self.targets["hdg"], switch=False)
                elif self.action_name == "route":
                    self.pilot.update_transit_targets(self.targets["alt"], self.targets["ias"])
            self._state_rev += 1
            return {"ok": True, "targets": dict(self.targets)}

    def set_route(self, route_data: Any) -> Dict[str, Any]:
        """Устанавливает или очищает список точек маршрута (lat, lon[, alt, ias])."""
        with self._lock:
            try:
                pts = parse_route_text(route_data)
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            self.route_latlon = pts
            return {"ok": True, "route": list(self.route_latlon)}

    def add_waypoint_local(self, n_m: float, e_m: float) -> Dict[str, Any]:
        """Добавляет точку маршрута кликом по 2D-карте (в локальных координатах ВПП)."""
        with self._lock:
            if self.frame is None:
                return {"ok": False, "error": "система координат ещё не определена (нет телеметрии X-Plane)"}
            lat, lon = self.frame.to_latlon(float(n_m), float(e_m))
            alt = self.targets.get("alt")
            ias = self.targets.get("ias") or 46.0
            row = [round(lat, 6), round(lon, 6)]
            if alt is not None:
                row.append(round(float(alt), 0))
                row.append(round(float(ias), 1))
            self.route_latlon.append(row)
            return {"ok": True, "route": list(self.route_latlon)}

    def build_circuit_route(self, side: str = "left") -> Dict[str, Any]:
        """Строит готовый круг над активной ВПП (4 точки + авт. посадка после маршрута)."""
        with self._lock:
            if self.frame is None:
                return {"ok": False, "error": "нет активной ВПП — дождитесь телеметрии X-Plane"}
            sgn = -1.0 if str(side).lower() != "right" else 1.0
            elev = self.runway.elev_m if self.runway is not None else (
                float(self.pilot.cfg.rwy_elev_m) if self.pilot is not None else 0.0
            )
            alt_pat = round(elev + 300.0, 0)      # ~1000 ft AGL — стандартный круг C172
            ias_pat = 45.0
            local_pts = [
                (2600.0, sgn * 2200.0),           # 1. Crosswind
                (0.0, sgn * 2600.0),              # 2. Downwind (траверз торца)
                (-5600.0, sgn * 2600.0),          # 3. Base (третий разворот)
                (-6500.0, 0.0),                   # 4. Вход на прямую перед GATE
            ]
            out: List[List[float]] = []
            for rn, re in local_pts:
                lat, lon = self.frame.to_latlon(rn, re)
                out.append([round(lat, 6), round(lon, 6), alt_pat, ias_pat])
            self.route_latlon = out
            self.land_after_route = True
            self.targets["alt"] = alt_pat
            self.targets["ias"] = ias_pat
            self._log(f"построен круг ({'левый' if sgn < 0 else 'правый'}): 4 точки, H={alt_pat:.0f}м + автопосадка")
            return {"ok": True, "route": list(self.route_latlon), "land_after": True}

    def set_ap(self, engaged: bool) -> Dict[str, Any]:
        """Тумблер AP MASTER (ON / OFF): включает или снимает override без перезапуска."""
        with self._lock:
            if not engaged:
                self._safe_release_controls()
                self._log("AP MASTER OFF — управление возвращено пилоту (Standby)")
                return {"ok": True, "ap_engaged": False}
            err = self._ensure_models()
            if err:
                return {"ok": False, "error": err}
            if self._last_si is not None:
                self.smoother.reset(*self._last_si["ctrl"])
            if self._client is not None:
                try:
                    self._client.set_override(True)
                except OSError as exc:
                    return {"ok": False, "error": f"ошибка отправки override: {exc}"}
            self.ap_engaged = True
            self.engaged_at = time.time()
            self.alert = ""
            if not self.action_name:
                self.action_name = "fly"
                if self.pilot is not None:
                    self.pilot.set_targets(self.targets["alt"], self.targets["ias"], self.targets["hdg"], switch=True)
            self._log(f"AP MASTER ON (режим: {self.action_name})")
            return {"ok": True, "ap_engaged": True, "action": self.action_name}

    def command(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """Выполняет команду пилота (takeoff / fly / land / route / go_around / hold) и включает AP."""
        with self._lock:
            act = str(body.get("action") or "").strip().lower()
            if act not in ACTIONS:
                return {"ok": False, "error": f"неизвестная команда {act!r}"}
            err = self._ensure_models()
            if err:
                return {"ok": False, "error": err}
            assert self.pilot is not None

            for k in ("alt", "ias", "hdg"):
                if k in body:
                    self.targets[k] = _num(body[k])
            if "rwy" in body and str(body.get("rwy") or "").strip():
                r_res = self.set_runway(str(body["rwy"]))
                if not r_res.get("ok"):
                    return r_res
            if "route" in body:
                try:
                    self.route_latlon = parse_route_text(body["route"])
                except ValueError as exc:
                    return {"ok": False, "error": str(exc)}

            # Применяем режим к MissionPilot
            on_ground_now = bool((self._last_telemetry or {}).get("on_ground", False))
            if act == "takeoff":
                self.pilot.set_targets(self.targets["alt"], self.targets["ias"], None, switch=False)
                self.pilot.arm_takeoff()
                if self.pilot.takeoff is not None and self._last_si is not None:
                    agl_now = float((self._last_telemetry or {}).get("agl", 0.0))
                    if not self.pilot.takeoff.ready_to_engage(self._last_si, agl=agl_now):
                        herr = self.pilot.takeoff.hdg_err_deg(float(self._last_si["psi"]))
                        self._log(
                            f"взлёт ждёт выравнивания: AGL={agl_now:.1f}м, IAS={self._last_si['ias']:.1f}м/с, "
                            f"|курс−ВПП|={herr:.1f}° (нужно AGL≤2м, IAS≤8, Δкурс≤8°)"
                        )
            elif act == "fly":
                if on_ground_now and self.pilot.takeoff is not None:
                    self.pilot.set_targets(self.targets["alt"], self.targets["ias"], self.targets["hdg"], switch=False)
                    self.pilot.arm_takeoff()
                    self._log("самолёт на ВПП — сначала взлёт, затем набор по задатчикам")
                else:
                    self.pilot.set_targets(self.targets["alt"], self.targets["ias"], self.targets["hdg"], switch=True)
            elif act == "land":
                self.pilot.request_landing()
            elif act == "go_around":
                self.pilot.go_around()
            elif act == "hold":
                if self._last_si is not None:
                    locked = self.pilot.hold_current(self._last_si)
                    self.targets.update(locked)
                else:
                    self.pilot.set_targets(self.targets["alt"], self.targets["ias"], self.targets["hdg"], switch=True)
                act = "fly"
            elif act == "route":
                if not self.route_latlon:
                    return {"ok": False, "error": "маршрут пуст: кликните на карте или нажмите «Круг»"}
                if self.frame is None:
                    return {"ok": False, "error": "нет координат самолёта/ВПП — дождитесь телеметрии X-Plane"}
                if "land_after" in body:
                    self.land_after_route = bool(body["land_after"])
                pts: List[Tuple[float, float, float, float]] = []
                cur_h = float((self._last_si or {}).get("h", self.targets.get("alt") or 800.0))
                def_ias = float(self.targets.get("ias") or self.pilot.cfg.cruise_ias_ms)
                for row in self.route_latlon:
                    rn, re = self.frame.to_local(row[0], row[1])
                    ralt = row[2] if len(row) > 2 else (self.targets.get("alt") or cur_h)
                    rias = row[3] if len(row) > 3 else def_ias
                    pts.append((rn, re, float(ralt), float(rias)))
                self.pilot.set_targets(self.targets["alt"], self.targets["ias"], self.targets["hdg"], switch=False)
                self._route_total = len(pts)
                self.pilot.set_route(pts, land_after=self.land_after_route)
                if on_ground_now and self.pilot.takeoff is not None:
                    self.pilot.arm_takeoff(keep_route=True)
                    tail = " → автопосадка" if self.land_after_route else ""
                    self._log(f"самолёт на ВПП — взлёт → маршрут ({len(pts)} точек){tail}")
                else:
                    tail = " → автопосадка" if self.land_after_route else ""
                    self._log(f"маршрут ({len(pts)} точек){tail}")

            self.action_name = act
            self.alert = ""
            if not self.ap_engaged:
                res = self.set_ap(True)
                if not res.get("ok"):
                    return res
            else:
                self._log(f"режим -> {act}")
            return {"ok": True, "ap_engaged": self.ap_engaged, "action": self.action_name, "targets": dict(self.targets)}

    def set_recording(self, enabled: bool) -> Dict[str, Any]:
        with self._lock:
            if enabled and self._record_fp is None:
                flights_dir = self.root / "artifacts" / "flights"
                flights_dir.mkdir(parents=True, exist_ok=True)
                name = datetime.now().strftime("flight_%Y%m%d_%H%M%S.jsonl")
                self._record_path = flights_dir / name
                self._record_fp = open(self._record_path, "w", encoding="utf-8")
                self._log(f"запись полёта: artifacts/flights/{name}")
            elif not enabled and self._record_fp is not None:
                self._close_recording()
                self._log("запись полёта остановлена")
            return {"ok": True, "recording": self._record_fp is not None,
                    "path": str(self._record_path.name) if self._record_path else ""}

    def _close_recording(self) -> None:
        if self._record_fp is not None:
            try:
                self._record_fp.close()
            except Exception:
                pass
            self._record_fp = None

    def set_connection(self, transport: str, host: str, port: int) -> Dict[str, Any]:
        with self._lock:
            t = str(transport or "xpc").strip().lower()
            if t not in ("xpc", "rref", "auto"):
                return {"ok": False, "error": f"неизвестный канал {t!r}"}
            self.transport = t
            self.host = str(host or "127.0.0.1").strip()
            self.port = int(port or (XPC_PORT if t == "xpc" else 49000))
            self._reconnect_req = True
            self._log(f"переподключение: {self.transport}://{self.host}:{self.port}")
            return {"ok": True, "transport": self.transport, "host": self.host, "port": self.port}

    # ------------------------------------------------------------------ снимок для UI
    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            now = time.time()
            connected = self._last_rx_time > 0.0 and (now - self._last_rx_time) < 2.0
            rwy_info = None
            if self.runway is not None:
                decl_deg = float((self._last_si or {}).get("decl", 0.0)) / DEG
                rwy_info = {
                    "ref": self.runway.ref,
                    "airport": self.runway.airport,
                    "hdg_mag": round((self.runway.hdg_true_deg + decl_deg) % 360.0, 1),
                    "hdg_true": round(self.runway.hdg_true_deg, 1),
                    "elev_m": round(self.runway.elev_m, 0),
                    "length_m": round(self.runway.length_m, 0),
                    "width_m": round(self.runway.width_m, 0),
                    "auto": not bool(self._rwy_manual_ref),
                }
            dest_info = None
            if self.dest_runway is not None:
                lat_p = (self._last_si or {}).get("lat")
                lon_p = (self._last_si or {}).get("lon")
                d_km = (round(distance_m(lat_p, lon_p, self.dest_runway.lat, self.dest_runway.lon) / 1000.0, 1)
                        if (lat_p is not None and lon_p is not None) else None)
                spd_ms = max(15.0, float((self._last_si or {}).get("ias", 45.0)))
                eta_min = round((d_km * 1000.0 / spd_ms) / 60.0, 1) if d_km is not None else None
                dest_info = {
                    "ref": self.dest_runway.ref,
                    "airport": self.dest_runway.airport,
                    "elev_m": round(self.dest_runway.elev_m, 0),
                    "length_m": round(self.dest_runway.length_m, 0),
                    "dist_km": d_km,
                    "eta_min": eta_min,
                }
            wp_dist_km = None
            wp_eta_min = None
            active_leg: Optional[Dict[str, Any]] = None
            vnav_points: List[Dict[str, Any]] = []
            if self._last_telemetry is not None:
                cur_n = float(self._last_telemetry.get("n_pos", 0.0))
                cur_e = float(self._last_telemetry.get("e_pos", 0.0))
                cur_h = float(self._last_telemetry.get("h", 0.0))
                spd_ms = max(15.0, float((self._last_si or {}).get("ias", 45.0)))
                rwy_elev_v = (self.pilot.cfg.rwy_elev_m if self.pilot is not None else
                              (self.runway.elev_m if self.runway is not None else 0.0))

                if self.pilot is not None and self.pilot._transit is not None:
                    tn, te, th, _ = self.pilot._transit
                    d_m = math.hypot(tn - cur_n, te - cur_e)
                    wp_dist_km = round(d_m / 1000.0, 1)
                    wp_eta_min = round((d_m / spd_ms) / 60.0, 1)
                    if self.pilot.landing:
                        lbl = "GATE"
                    else:
                        rem = 1 + len(self.pilot.route)
                        tot = max(self._route_total, rem)
                        idx = max(1, tot - rem + 1)
                        lbl = f"WP{idx}/{tot}"
                    active_leg = {"label": lbl, "dist_km": wp_dist_km, "eta_min": wp_eta_min, "alt_m": round(th, 0)}
                elif self.pilot is not None and self.pilot.phase in (MissionPhase.ILS_APPROACH, MissionPhase.FLARE):
                    d_m = max(0.0, -cur_n)
                    active_leg = {
                        "label": self.runway.ref if self.runway else "RWY",
                        "dist_km": round(d_m / 1000.0, 2),
                        "eta_min": round((d_m / spd_ms) / 60.0, 1),
                        "alt_m": round(rwy_elev_v, 0),
                    }

                vnav_points.append({"label": "NOW", "dist_km": 0.0, "alt_m": round(cur_h, 1)})
                pn, pe, cum_m = cur_n, cur_e, 0.0
                if self.pilot is not None and self.pilot._transit is not None:
                    seq = [self.pilot._transit] + list(self.pilot.route)
                    rem_n = len(seq)
                    tot_n = max(self._route_total, rem_n)
                    for i, pt in enumerate(seq):
                        cum_m += math.hypot(pt[0] - pn, pt[1] - pe)
                        pn, pe = pt[0], pt[1]
                        lbl = "GATE" if (self.pilot.landing and i == 0) else f"WP{max(1, tot_n - rem_n + i + 1)}"
                        vnav_points.append({"label": lbl, "dist_km": round(cum_m / 1000.0, 2), "alt_m": round(pt[2], 1)})
                    if self.pilot.auto_land and not self.pilot.landing:
                        g = self.pilot._gate_target()
                        cum_m += math.hypot(g[0] - pn, g[1] - pe)
                        pn, pe = g[0], g[1]
                        vnav_points.append({"label": "GATE", "dist_km": round(cum_m / 1000.0, 2), "alt_m": round(g[2], 1)})
                    if self.pilot.landing or self.pilot.auto_land:
                        cum_m += math.hypot(0.0 - pn, 0.0 - pe)
                        vnav_points.append({"label": "RWY", "dist_km": round(cum_m / 1000.0, 2), "alt_m": round(rwy_elev_v, 1)})
                elif self.pilot is not None and (self.pilot.landing or self.pilot.phase in (MissionPhase.ILS_APPROACH, MissionPhase.FLARE)):
                    d_rwy = max(0.0, -cur_n)
                    vnav_points.append({"label": "RWY", "dist_km": round(d_rwy / 1000.0, 2), "alt_m": round(rwy_elev_v, 1)})
            # Локальные координаты маршрута для 2D-карты (если летим по маршруту — оставшиеся точки)
            route_local: List[List[float]] = []
            if self.ap_engaged and self.pilot is not None and self.pilot._transit is not None and not self.pilot.landing:
                route_local.append([round(self.pilot._transit[0], 1), round(self.pilot._transit[1], 1)])
                for p in self.pilot.route:
                    route_local.append([round(p[0], 1), round(p[1], 1)])
            elif self.frame is not None and self.route_latlon:
                for row in self.route_latlon:
                    rn, re = self.frame.to_local(row[0], row[1])
                    route_local.append([round(rn, 1), round(re, 1)])
            gate_local = None
            if self.pilot is not None:
                g = self.pilot._gate_target()
                gate_local = [round(g[0], 1), round(g[1], 1)]
            return {
                "connected": connected,
                "ap_engaged": self.ap_engaged,
                "elapsed": round(now - self.engaged_at, 1) if self.ap_engaged else 0.0,
                "action": self.action_name,
                "phase": self.pilot.phase.value if self.pilot is not None else "STANDBY",
                "landing_active": bool(self.pilot is not None and (
                    self.pilot.landing or self.pilot.phase in (
                        MissionPhase.ILS_APPROACH, MissionPhase.FLARE, MissionPhase.ROLLOUT
                    )
                )),
                "recording": self._record_fp is not None,
                "land_after_route": self.land_after_route,
                "models_ready": self._models_loaded,
                "missing_models": self.missing_models(),
                "alert": self.alert,
                "connection": {"transport": self.transport, "host": self.host, "port": self.port,
                               "channel": self._channel_kind},
                "targets": dict(self.targets),
                "active_targets": dict(self.pilot.last_targets) if self.pilot is not None else {},
                "runway": rwy_info,
                "dest_runway": dest_info,
                "wp_dist_km": wp_dist_km,
                "wp_eta_min": wp_eta_min,
                "active_leg": active_leg,
                "vnav": vnav_points,
                "nearby_runways": list(self._nearby_runways),
                "route": list(self.route_latlon),
                "route_local": route_local,
                "gate_local": gate_local,
                "trail": list(self._trail),
                "telemetry": dict(self._last_telemetry) if self._last_telemetry is not None else None,
                "log": list(self._logs)[-40:],
            }

    def snapshot_json(self) -> str:
        """Кэшированная JSON-строка снимка: не пересобирает JSON, если состояние не менялось."""
        with self._lock:
            if self._cached_snap_rev != self._state_rev:
                self._cached_snap_json = json.dumps(self.snapshot(), ensure_ascii=False, allow_nan=False)
                self._cached_snap_rev = self._state_rev
            return self._cached_snap_json

    # ------------------------------------------------------------------ основной цикл 25 Гц
    def step_once(self) -> None:
        """Один тик 25 Гц (вынесен отдельно, чтобы удобно тестировать без потоков)."""
        with self._lock:
            if self._client is None or self._reconnect_req:
                self._reconnect_req = False
                self._connect_client()
            assert self._client is not None
            raw = self._client.poll()
            if not self._client.ready():
                now = time.time()
                if now - self._last_warn_time > 20.0:
                    self._last_warn_time = now
                    self._log(no_telemetry_hint(self._channel_kind, self.port))
                return

            now = time.time()
            self._last_rx_time = now
            si = xplane_raw_to_si(raw)
            self._last_si = si

            # Телепорт / сброс в меню X-Plane: сбрасываем фильтры и даём паузу 0.5с
            if telemetry_jump(self._last_h, si["h"], self.bridge_cfg.teleport_jump_m):
                self._log(f"сброс позиции X-Plane ({self._last_h:.0f} -> {si['h']:.0f}м) — сброс фильтров")
                self._last_h = si["h"]
                self._teleport_until = now + 0.5
                self.smoother.reset(*si["ctrl"])
                self._trail.clear()
                if not self._rwy_manual_ref:
                    self._rwy_resolved = False
                if self.pilot is not None:
                    self.pilot.trim.reset()
                    self.pilot._reset_track()
                return
            self._last_h = si["h"]
            if now < self._teleport_until:
                return

            if not self.smoother.initialized:
                self.smoother.reset(*si["ctrl"])

            rwy_elev = float(self.pilot.cfg.rwy_elev_m) if self.pilot is not None else (
                self.runway.elev_m if self.runway is not None else 0.0
            )
            agl = _agl(si, rwy_elev)
            on_ground = agl <= 1.5
            self._resolve_runway_if_needed(si, agl, on_ground)
            # Если склонение пришло чуть позже первого кадра — синхронизируем магнитный курс ВПП.
            if self.runway is not None and self.pilot is not None and "decl" in si:
                want_hdg = (self.runway.hdg_true_deg + float(si["decl"]) / DEG) % 360.0
                diff = abs(((want_hdg - self.pilot.cfg.rwy_heading_deg + 180.0) % 360.0) - 180.0)
                if diff > 1.0:
                    elev_now = self._calibrated_elev.get(self.runway.ref, self.runway.elev_m)
                    self.pilot.set_runway(want_hdg, elev_now)
                    self._log(f"уточнён магнитный курс ВПП {self.runway.ref}: {want_hdg:.1f}°M")
            # Калибровка реальной высоты ВПП по мешу X-Plane, когда стоим на полосе
            # (в apt.dat высота аэродрома может отличаться от торца на 10-15 м -> битая глиссада).
            if on_ground and self.runway is not None and self.pilot is not None and "agl" in si:
                real_elev = float(si["h"]) - agl
                if abs(real_elev - float(self.pilot.cfg.rwy_elev_m)) > 1.5:
                    old_elev = float(self.pilot.cfg.rwy_elev_m)
                    self._calibrated_elev[self.runway.ref] = real_elev
                    self.pilot.set_runway(self.pilot.cfg.rwy_heading_deg, real_elev)
                    self._log(f"калибровка высоты ВПП {self.runway.ref} по X-Plane: {old_elev:.0f}м -> {real_elev:.1f}м")

            lat, lon = si.get("lat"), si.get("lon")
            if lat is not None and lon is not None:
                self._refresh_nearby(lat, lon)

            # Локальные координаты (n, e) относительно активной ВПП
            if self.frame is not None and lat is not None and lon is not None:
                n_pos, e_pos = self.frame.to_local(lat, lon)
            else:
                n_world = -float(raw.get("local_z", 0.0))
                e_world = float(raw.get("local_x", 0.0))
                if self._anchor_ne is None:
                    self._anchor_ne = (n_world, e_world)
                dn, de = n_world - self._anchor_ne[0], e_world - self._anchor_ne[1]
                rwy_rad = (self.pilot.cfg.rwy_heading_deg if self.pilot is not None else 0.0) * DEG
                n_pos = dn * math.cos(rwy_rad) + de * math.sin(rwy_rad)
                e_pos = -dn * math.sin(rwy_rad) + de * math.cos(rwy_rad)

            if now - self._last_trail_ts >= 0.5:
                self._last_trail_ts = now
                self._trail.append((round(n_pos, 1), round(e_pos, 1)))

            rwy_elev = float(self.pilot.cfg.rwy_elev_m) if self.pilot is not None else (
                self.runway.elev_m if self.runway is not None else (float(si["h"]) - agl)
            )
            dist_thr, h_gs, gs_err, loc_dot, gs_dot = compute_ils_geometry_scalar(
                n_pos, e_pos, float(si["h"]), rwy_elev
            )

            sent = list(si["ctrl"])
            phase_str = "STANDBY"
            cmd_raw = list(sent)

            if self.ap_engaged and self.pilot is not None:
                prev_phase = self.pilot.phase
                cmd_raw, phase = self.pilot.step_command(si, n_pos, e_pos, on_ground)
                if prev_phase == MissionPhase.TAKEOFF and phase != MissionPhase.TAKEOFF and self._switch_to_dest_after_takeoff:
                    self._activate_dest_runway_and_route(si)
                phase_str = phase.value
                if phase_str != self._last_logged_phase:
                    self._last_logged_phase = phase_str
                    extra = f" ({self.pilot.last_go_around_reason})" if (
                        phase == MissionPhase.GO_AROUND and self.pilot.last_go_around_reason
                    ) else ""
                    self._log(f"фаза -> {phase_str}{extra}")
                sent = list(self.smoother.update(cmd_raw[0], cmd_raw[1], cmd_raw[2], cmd_raw[3]))
                self._client.send_controls(
                    sent[0], sent[1], sent[2],
                    throttle_action(sent[3], self.bridge_cfg.throttle_idle, self.bridge_cfg.throttle_gamma),
                )
                brake_t = (0.7 if (phase in (MissionPhase.ROLLOUT, MissionPhase.LANDED) and on_ground
                                   and float(si["ias"]) < float(self.pilot.cfg.rollout_brake_below_ms)) else 0.0)
                self._brake += max(-1.5 * self.dt, min(1.5 * self.dt, brake_t - self._brake))
                self._client.set_brakes(self._brake)
            else:
                # В Standby держим smoother на текущем положении штурвала — включение будет без рывка
                self.smoother.reset(*si["ctrl"])

            # Реальные огни PAPI (стандарт ИКАО 3.0° слева направо: 2.50 / 2.83 / 3.17 / 3.50° -> ⚪⚪🔴🔴 на глиссаде)
            dist_tdz = TDZ_N_M - n_pos
            agl_rwy = max(0.0, float(si["h"]) - rwy_elev)
            papi_angle = round(math.degrees(math.atan2(agl_rwy, dist_tdz)), 2) if dist_tdz > 20.0 else None
            papi_lights = (
                ["W" if papi_angle > thr else "R" for thr in (2.50, 2.83, 3.17, 3.50)]
                if papi_angle is not None else None
            )
            rwy_w = self.runway.width_m if self.runway is not None else 45.0
            papi_pos = [round(float(TDZ_N_M), 1), round(-(0.5 * rwy_w + 15.0), 1)]

            rad2deg = 180.0 / math.pi
            self._last_telemetry = {
                "phase": phase_str,
                "h": round(float(si["h"]), 1),
                "h_ft": round(float(si["h"]) * 3.28084, 0),
                "agl": round(float(agl), 1),
                "agl_ft": round(float(agl) * 3.28084, 0),
                "ias": round(float(si["ias"]), 1),
                "ias_kt": round(float(si["ias"]) * 1.94384, 1),
                "vz": round(float(si["vz"]), 2),
                "vz_fpm": round(float(si["vz"]) * 196.8504, 0),
                "phi": round(float(si["phi"]) * rad2deg, 1),
                "theta": round(float(si["theta"]) * rad2deg, 1),
                "hdg": round((float(si["psi"]) * rad2deg) % 360.0, 1),
                "on_ground": on_ground,
                "n_pos": round(n_pos, 1),
                "e_pos": round(e_pos, 1),
                "dist_thr": round(dist_thr, 0),
                "loc_dot": round(loc_dot, 3),
                "gs_dot": round(gs_dot, 3),
                "gs_err": round(gs_err, 1),
                "papi_angle": papi_angle,
                "papi_lights": papi_lights,
                "papi_pos": papi_pos,
                "elev": round(float(sent[0]), 3),
                "ail": round(float(sent[1]), 3),
                "rud": round(float(sent[2]), 3),
                "thr": round(float(sent[3]) if self.ap_engaged else 0.5 * (float(sent[3]) + 1.0), 3),
                "brake": round(self._brake, 2),
            }
            if lat is not None and lon is not None:
                self._last_telemetry["lat"] = round(float(lat), 6)
                self._last_telemetry["lon"] = round(float(lon), 6)

            if self._record_fp is not None:
                try:
                    self._record_fp.write(json.dumps({
                        "time": now, "step": self._step_count, "ap": self.ap_engaged,
                        "phase": phase_str, "sent": sent, "cmd": list(cmd_raw),
                        "telemetry": self._last_telemetry,
                    }, allow_nan=False) + "\n")
                    if self._step_count % self.hz == 0:
                        self._record_fp.flush()
                except Exception:
                    pass
            self._step_count += 1
            self._state_rev += 1

    def _loop(self) -> None:
        while not self._stop_ev.is_set():
            t0 = time.time()
            try:
                self.step_once()
            except Exception as exc:
                with self._lock:
                    self._log(f"ошибка цикла роутера: {exc}")
                time.sleep(0.5)
            slp = self.dt - (time.time() - t0)
            if slp > 0:
                self._stop_ev.wait(slp)
