"""
autopilot/bridge/xplane.py
==========================
Минимальный UDP-мост к X-Plane 11 (чистая стандартная библиотека Python: socket + struct).

Поддерживаются два канала:
    1) штатный UDP X-Plane (`RREF`/`DREF` на порту 49000) — не требует плагинов;
    2) плагин XPlaneConnect (`GETD`/`DREF` на порту 49009) — работает даже тогда, когда встроенная
       сеть X-Plane отключена флагом `--disable_networking` (обход окна «Failed to initialize UDP
       network connectivity (RAKNET)» под Proton/Wine).

По умолчанию работает в безопасном режиме `--shadow`: только читает телеметрию, конвертирует
единицы X-Plane (узлы -> м/с, градусы -> рад, град/с -> рад/с) и собирает 24-признаковый вектор
наблюдения через единую функцию `build_goal_observation`, показывая расчётные команды без
вмешательства в управление. Режим `--control` включается явно и автоматически отпускает
`override_joystick` при остановке, таймауте или выходе углов/скорости за безопасные рамки.
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import socket
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

DEG = math.pi / 180.0
KNOTS_TO_MS = 0.514444

#: Знак элерона: в среде +1 = крен вправо, в X-Plane `sim/joystick/yoke_roll_ratio`
#: тоже +1 = вправо. Раньше здесь стоял минус, и положительная обратная связь по
#: крену давала классический PIO/«бочки». НЕ инвертировать без проверки в симуляторе.
AILERON_SIGN = 1.0
#: РВ: +1 = ручка на себя / кабрирование (совпадает с X-Plane).
ELEVATOR_SIGN = 1.0
#: РН: +1 = нос вправо (совпадает с X-Plane).
RUDDER_SIGN = 1.0


def throttle_curve(action_m11: float, idle: float = 0.06, gamma: float = 0.85) -> float:
    """Нормализованное действие газа [-1,1] -> положение рычага X-Plane [0,1].

    Нейтраль действия 0.0 даёт рычаг `idle + (1-idle)*0.5**gamma` (~0.58), а не
    0.0/0.5 с последующим «провалом тяги». Степень < 1 поднимает середину кривой,
    компенсируя нелинейность карбюраторного IO-360 и потери на привод винта.
    """
    x = max(0.0, min(1.0, 0.5 * (float(action_m11) + 1.0)))
    idle = max(0.0, min(0.5, float(idle)))
    gamma = max(0.3, min(2.0, float(gamma)))
    return idle + (1.0 - idle) * (x ** gamma)


def throttle_action(thr_01: float, idle: float = 0.06, gamma: float = 0.85) -> float:
    """Обратная функция `throttle_curve`: положение рычага [0,1] -> действие [-1,1]."""
    idle = max(0.0, min(0.5, float(idle)))
    x = ((max(0.0, min(1.0, float(thr_01))) - idle) / max(1e-6, 1.0 - idle)) ** (1.0 / max(1e-6, gamma))
    return max(-1.0, min(1.0, 2.0 * x - 1.0))

# Порядок стандартных dataref X-Plane 11 и их перевод в единицы СИ среды
DATAREFS: Tuple[Tuple[str, str], ...] = (
    ("sim/flightmodel/position/elevation", "h"),                 # м MSL
    ("sim/flightmodel/position/indicated_airspeed", "ias_kt"),   # узлы KIAS -> м/s
    ("sim/flightmodel/position/vh_ind", "vz"),                   # м/с (вверх +)
    ("sim/flightmodel/position/phi", "phi_deg"),                 # градусы -> рад
    ("sim/flightmodel/position/theta", "theta_deg"),             # градусы -> рад
    ("sim/flightmodel/position/P", "p_dps"),                     # град/с -> рад/с
    ("sim/flightmodel/position/Q", "q_dps"),                     # град/с -> рад/с
    ("sim/flightmodel/position/R", "r_dps"),                     # град/с -> рад/с
    ("sim/flightmodel/position/beta", "beta_deg"),               # градусы -> рад
    ("sim/flightmodel/position/psi", "psi_deg"),                 # истинный курс, градусы
    ("sim/flightmodel/position/mag_psi", "mag_psi_deg"),         # магнитный курс (как в кабине)
    ("sim/cockpit2/controls/yoke_pitch_ratio", "ctrl_elev"),     # [-1, 1]
    ("sim/cockpit2/controls/yoke_roll_ratio", "ctrl_ail"),       # [-1, 1]
    ("sim/cockpit2/controls/yoke_heading_ratio", "ctrl_rud"),    # [-1, 1]
    ("sim/flightmodel/engine/ENGN_thro[0]", "ctrl_thr"),         # [0, 1] -> в действии [-1, 1]
    ("sim/flightmodel/position/local_x", "local_x"),             # Восток (+), м
    ("sim/flightmodel/position/local_z", "local_z"),             # Юг (+ => North = -local_z), м
    ("sim/flightmodel/position/y_agl", "agl_m"),                 # м AGL: реальная высота над землёй
    # Координаты WGS84: по ним миссия пересчитывает себя в систему ВПП из справочника
    # `apt.dat` (ось/порог/высота берутся из X-Plane, а не вводятся руками). В XPC
    # dataref типа double приходит как float32 — на широте 56° это ±0.2 м, достаточно.
    ("sim/flightmodel/position/latitude", "lat"),                # градусы WGS84
    ("sim/flightmodel/position/longitude", "lon"),               # градусы WGS84
)


def pack_rref(dataref: str, freq_hz: int, index: int) -> bytes:
    """Формирует 413-байтный UDP-пакет RREF для подписки/отписки на dataref в X-Plane 11."""
    path_bytes = dataref.encode("ascii") + b"\x00"
    if len(path_bytes) > 400:
        raise ValueError(f"dataref path too long: {dataref!r}")
    return struct.pack("<5sii400s", b"RREF\x00", int(freq_hz), int(index), path_bytes.ljust(400, b"\x00"))


def pack_dref(dataref: str, value: float) -> bytes:
    """Формирует 509-байтный UDP-пакет DREF для записи значения dataref в X-Plane 11."""
    path_bytes = dataref.encode("ascii") + b"\x00"
    if len(path_bytes) > 500:
        raise ValueError(f"dataref path too long: {dataref!r}")
    return struct.pack("<5sf500s", b"DREF\x00", float(value), path_bytes.ljust(500, b"\x00"))


def unpack_rref_packet(packet: bytes) -> Dict[int, float]:
    """Разбирает ответ X-Plane на подписку RREF (заголовок RREF, далее пары <if по 8 байт)."""
    if len(packet) < 5 or packet[:4] != b"RREF":
        return {}
    out: Dict[int, float] = {}
    body = packet[5:]
    for off in range(0, len(body) - 7, 8):
        idx, val = struct.unpack_from("<if", body, off)
        if math.isfinite(val):
            out[idx] = val
    return out


XPC_PORT = 49009
#: XPC-плагин не понимает индексы вида `[0]`, поэтому тянем весь массив и берём первый элемент.
XPC_THROTTLE_DREF = "sim/flightmodel/engine/ENGN_thro"


def xpc_path(dataref: str) -> str:
    """Убирает индекс массива (`ENGN_thro[0]` -> `ENGN_thro`), потому что XPC ищет dataref по имени."""
    return dataref.split("[", 1)[0]


def pack_xpc_getd(paths: Sequence[str], client_id: int = 1) -> bytes:
    """Формирует GETD-запрос к плагину XPlaneConnect: `GETD` + id + count + (len, path)*."""
    if len(paths) > 255:
        raise ValueError(f"too many datarefs for one XPC request: {len(paths)}")
    out = bytearray(b"GETD")
    out.append(int(client_id) & 0xFF)
    out.append(len(paths))
    for path in paths:
        raw = path.encode("ascii")
        if len(raw) > 255:
            raise ValueError(f"dataref path too long: {path!r}")
        out.append(len(raw))
        out += raw
    return bytes(out)


def pack_xpc_dref(entries: Sequence[Tuple[str, Sequence[float]]], client_id: int = 1) -> bytes:
    """Формирует DREF-запись для XPC-плагина: `DREF` + id + (len, path, count, float32*)*."""
    out = bytearray(b"DREF")
    out.append(int(client_id) & 0xFF)
    for path, values in entries:
        raw = path.encode("ascii")
        if len(raw) > 255:
            raise ValueError(f"dataref path too long: {path!r}")
        vals = [float(v) for v in values]
        if not 1 <= len(vals) <= 255:
            raise ValueError("XPC DREF expects 1..255 values")
        out.append(len(raw))
        out += raw
        out.append(len(vals))
        out += struct.pack("<%df" % len(vals), *vals)
    return bytes(out)


def unpack_xpc_response(packet: bytes) -> List[Tuple[int, Tuple[float, ...]]]:
    """Разбирает ответ `RESP` на GETD: список (количество значений, значения) в порядке запроса."""
    if len(packet) < 6 or packet[:4] != b"RESP":
        return []
    count = packet[5]
    cur = 6
    out: List[Tuple[int, Tuple[float, ...]]] = []
    for _ in range(count):
        if cur >= len(packet):
            break
        n = packet[cur]
        cur += 1
        if cur + 4 * n > len(packet):
            break
        vals = struct.unpack_from("<%df" % n, packet, cur) if n else ()
        cur += 4 * n
        out.append((n, tuple(float(v) for v in vals)))
    return out


def xplane_raw_to_si(raw: Dict[str, float]) -> Dict[str, float]:
    """Переводит сырые значения dataref X-Plane 11 в единицы СИ и [-1, 1] для build_goal_observation."""
    def _wrap(rad: float) -> float:
        return (rad + math.pi) % (2.0 * math.pi) - math.pi

    thr_01 = max(0.0, min(1.0, float(raw.get("ctrl_thr", 0.5))))
    si = {
        "h": float(raw["h"]),
        "ias": float(raw["ias_kt"]) * KNOTS_TO_MS,
        "vz": float(raw["vz"]),
        "phi": _wrap(float(raw["phi_deg"]) * DEG),
        "theta": max(-math.pi / 2, min(math.pi / 2, float(raw["theta_deg"]) * DEG)),
        "p": float(raw["p_dps"]) * DEG,
        "q": float(raw["q_dps"]) * DEG,
        "r": float(raw["r_dps"]) * DEG,
        "beta": float(raw["beta_deg"]) * DEG,
        # Курс берём МАГНИТНЫЙ — ровно то, что показывает панель в кабине и что
        # пользователь вводит в задатчик (полоса 27 = 270°). Истинный курс отличается
        # на магнитное склонение (Челябинск ~+14.5°): на полосе 270 панель показывала
        # 285, ось ВПП не совпадала, и политика взлёта/маршрута уводила самолёт в сторону.
        "psi": _wrap(float(raw.get("mag_psi_deg", raw["psi_deg"])) * DEG),
        "ctrl": [
            max(-1.0, min(1.0, float(raw.get("ctrl_elev", 0.0)))),
            max(-1.0, min(1.0, float(raw.get("ctrl_ail", 0.0)))),
            max(-1.0, min(1.0, float(raw.get("ctrl_rud", 0.0)))),
            2.0 * thr_01 - 1.0,
        ],
    }
    if "agl_m" in raw:
        # Высота над землёй из X-Plane (`y_agl`) точнее, чем MSL минус угаданная
        # пользователем высота ВПП. В симуляторе датчика нет — ключа просто не будет.
        si["agl"] = float(raw["agl_m"])
    if "lat" in raw and "lon" in raw:
        si["lat"] = float(raw["lat"])
        si["lon"] = float(raw["lon"])
    if "mag_psi_deg" in raw and "psi_deg" in raw:
        # Магнитное склонение ровно как его понимает X-Plane: `магнитный = истинный + decl`.
        # Отсекаем мусор первого кадра (когда один из датчиков ещё 0.0 и |decl| > 45°).
        decl_rad = _wrap((float(raw["mag_psi_deg"]) - float(raw["psi_deg"])) * DEG)
        if abs(decl_rad) <= 45.0 * DEG:
            si["decl"] = decl_rad
    return si


def telemetry_jump(prev_h: Optional[float], h: float, threshold_m: float = 150.0) -> bool:
    """Ручной teleport/сброс через меню X-Plane: высота скачком больше порога."""
    return prev_h is not None and abs(float(h) - float(prev_h)) > float(threshold_m)


def limit_bank_command(si: Dict[str, float], action: Sequence[float], max_bank_deg: float,
                       recovery_gain: float = 0.35) -> Tuple[List[float], bool]:
    """Аварийный bank limiter: при |phi| > max_bank корректирует элерон против крена.

    Возвращает (команда, сработал_ли). Руль направления при этом приглушается,
    чтобы не получить кросс-контроль и скольжение.
    """
    cmd = [float(x) for x in action]
    phi = float(si.get("phi", 0.0))
    limit = abs(float(max_bank_deg)) * DEG
    if abs(phi) <= limit:
        return cmd, False
    excess = (abs(phi) - limit) / (15.0 * DEG)
    cmd[1] = max(-1.0, min(1.0, -math.copysign(min(1.0, recovery_gain + excess), phi)))
    cmd[2] *= 0.5
    return cmd, True


def check_safety_envelope(si: Dict[str, float], min_h: Optional[float] = 50.0, max_phi_deg: float = 65.0,
                          max_theta_deg: float = 50.0, min_ias: Optional[float] = 30.0) -> Optional[str]:
    """Проверяет, не вышел ли самолёт за безопасные границы; при нарушении возвращает причину.

    `min_h = None` / `min_ias = None` отключают соответствующую проверку: на земле они
    неприменимы (высота равна высоте аэродрома, IAS на стоянке ~0 и при ветре бывает
    отрицательным). Раньше конверт срабатывал сразу после «Старта» на ВПП и выключал
    override до начала разбега.
    """
    if min_h is not None and si["h"] < min_h:
        return f"low altitude {si['h']:.1f} m"
    if abs(si["phi"]) > max_phi_deg * DEG:
        return f"excessive bank {si['phi'] / DEG:.1f} deg"
    if abs(si["theta"]) > max_theta_deg * DEG:
        return f"excessive pitch {si['theta'] / DEG:.1f} deg"
    if min_ias is not None and si["ias"] < min_ias:
        return f"near stall IAS {si['ias']:.1f} m/s"
    return None


@dataclass
class BridgeConfig:
    host: str = "127.0.0.1"
    port: int = 49000
    local_port: int = 49005
    hz: int = 25
    shadow: bool = True
    target_alt_m: Optional[float] = None
    target_ias_ms: Optional[float] = None
    target_hdg_deg: Optional[float] = None
    transport: str = "auto"          # auto | rref | xpc
    xpc_port: int = XPC_PORT
    xpc_client_id: int = 1
    # Масштабы рулей: нормализованное действие среды -> доля полного хода в X-Plane.
    elev_scale: float = 1.00
    ail_scale: float = 0.85
    rud_scale: float = 0.65
    smooth_tau: float = 0.10         # low-pass рулей, с
    smooth_rate: float = 3.0         # лимит скорости перекладки, ед/с (полный ход ~0.33 с)
    throttle_tau: float = 0.55       # инерция газа/двигателя, с
    throttle_rate: float = 0.8       # лимит скорости газа, ед/с
    throttle_idle: float = 0.06      # минимальный рычаг кривой газа
    throttle_gamma: float = 0.85     # нелинейность кривой газа (середина приподнята)
    safety: bool = True              # аварийный сброс override при выходе за конверт
    precision_trim: bool = True      # интегральная доводка курса/высоты до задатчика
    teleport_jump_m: float = 150.0   # игнорировать тик после ручного перемещения в меню X-Plane
    teleport_ignore_s: float = 0.5   # пауза политики после teleport, чтобы сбросить фильтры
    max_bank_normal_deg: float = 30.0
    max_bank_maneuver_deg: float = 60.0
    maneuver_hdg_err_deg: float = 60.0
    maneuver_alt_err_m: float = 150.0
    record: Optional[str] = None     # путь JSONL для BC-датасета
    control_file: Optional[str] = None  # JSON с живыми ALT/IAS/HDG от веб-пульта


class ControlSmoother:
    """Low-pass + rate limiter для рулей и газа.

    Зачем: X-Plane получает команды по UDP с задержкой 1-3 такта и имеет собственные
    приводы. Резкая перекладка элерона в такой петле легко раскачивает самолёт
    (PIO), поэтому команда политики пропускается через фильтр первого порядка и
    ограничитель скорости. Состояние инициализируется текущим положением рулей,
    чтобы при включении `override` не было ступеньки.
    """

    def __init__(self, cfg: BridgeConfig, dt: float) -> None:
        self.cfg = cfg
        self.dt = max(1e-4, float(dt))
        self.initialized = False
        self.elev = 0.0
        self.ail = 0.0
        self.rud = 0.0
        self.thr = throttle_curve(0.0, cfg.throttle_idle, cfg.throttle_gamma)

    def reset(self, elev_cmd: float = 0.0, ail_cmd: float = 0.0, rud_cmd: float = 0.0,
              thr_m11: float = 0.0) -> None:
        self.elev = max(-1.0, min(1.0, ELEVATOR_SIGN * self.cfg.elev_scale * float(elev_cmd)))
        self.ail = max(-1.0, min(1.0, AILERON_SIGN * self.cfg.ail_scale * float(ail_cmd)))
        self.rud = max(-1.0, min(1.0, RUDDER_SIGN * self.cfg.rud_scale * float(rud_cmd)))
        self.thr = throttle_curve(thr_m11, self.cfg.throttle_idle, self.cfg.throttle_gamma)
        self.initialized = True

    @staticmethod
    def _lp_rate(prev: float, target: float, tau: float, rate_limit: float, dt: float) -> float:
        alpha = max(0.0, min(1.0, dt / max(1e-4, tau)))
        value = prev + alpha * (target - prev)
        max_step = max(0.0, rate_limit) * dt
        return max(prev - max_step, min(prev + max_step, value))

    def update(self, elev_cmd: float, ail_cmd: float, rud_cmd: float, thr_cmd_m11: float) -> Tuple[float, float, float, float]:
        """Возвращает уже отмасштабированные и сглаженные (elev, ail, rud, throttle 0..1)."""
        if not self.initialized:
            self.reset(elev_cmd, ail_cmd, rud_cmd, thr_cmd_m11)
            return self.elev, self.ail, self.rud, self.thr
        tgt_e = max(-1.0, min(1.0, ELEVATOR_SIGN * self.cfg.elev_scale * float(elev_cmd)))
        tgt_a = max(-1.0, min(1.0, AILERON_SIGN * self.cfg.ail_scale * float(ail_cmd)))
        tgt_r = max(-1.0, min(1.0, RUDDER_SIGN * self.cfg.rud_scale * float(rud_cmd)))
        tgt_t = throttle_curve(thr_cmd_m11, self.cfg.throttle_idle, self.cfg.throttle_gamma)
        self.elev = self._lp_rate(self.elev, tgt_e, self.cfg.smooth_tau, self.cfg.smooth_rate, self.dt)
        self.ail = self._lp_rate(self.ail, tgt_a, self.cfg.smooth_tau, self.cfg.smooth_rate, self.dt)
        self.rud = self._lp_rate(self.rud, tgt_r, self.cfg.smooth_tau, self.cfg.smooth_rate, self.dt)
        self.thr = self._lp_rate(self.thr, tgt_t, self.cfg.throttle_tau, self.cfg.throttle_rate, self.dt)
        return self.elev, self.ail, self.rud, self.thr


class XPlaneUDPClient:
    """Лёгкий клиент обмена RREF/DREF с X-Plane 11 по UDP."""

    def __init__(self, host: str = "127.0.0.1", port: int = 49000, local_port: int = 49005) -> None:
        self.addr = (host, int(port))
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", int(local_port)))
        self.sock.settimeout(0.05)
        self.values: Dict[str, float] = {}

    def subscribe(self, freq_hz: int = 25) -> None:
        for idx, (path, _) in enumerate(DATAREFS):
            self.sock.sendto(pack_rref(path, freq_hz, idx), self.addr)

    def unsubscribe(self) -> None:
        self.subscribe(0)

    def poll(self, max_packets: int = 16) -> Dict[str, float]:
        for _ in range(max_packets):
            try:
                pkt, _ = self.sock.recvfrom(4096)
            except socket.timeout:
                break
            decoded = unpack_rref_packet(pkt)
            for idx, val in decoded.items():
                if 0 <= idx < len(DATAREFS):
                    self.values[DATAREFS[idx][1]] = val
        return dict(self.values)

    def ready(self) -> bool:
        return all(key in self.values for _, key in DATAREFS[:10])

    def set_override(self, enabled: bool) -> None:
        self.sock.sendto(pack_dref("sim/operation/override/override_joystick", 1.0 if enabled else 0.0), self.addr)

    def send_controls(self, elev: float, ail: float, rud: float, thr_m11: float) -> None:
        """Отправляет уже сглаженные/отмасштабированные команды (thr_m11 -> кривая газа)."""
        thr_01 = throttle_curve(thr_m11)
        self.sock.sendto(pack_dref("sim/joystick/yoke_pitch_ratio",
                                   max(-1.0, min(1.0, ELEVATOR_SIGN * float(elev)))), self.addr)
        self.sock.sendto(pack_dref("sim/joystick/yoke_roll_ratio",
                                   max(-1.0, min(1.0, AILERON_SIGN * float(ail)))), self.addr)
        self.sock.sendto(pack_dref("sim/joystick/yoke_heading_ratio",
                                   max(-1.0, min(1.0, RUDDER_SIGN * float(rud)))), self.addr)
        self.sock.sendto(pack_dref("sim/flightmodel/engine/ENGN_thro[0]", thr_01), self.addr)

    def set_brakes(self, ratio: float) -> None:
        """Колёсные тормоза 0..1 (то же, что педаль тормоза): `l/r_brake_add`."""
        v = max(0.0, min(1.0, float(ratio)))
        for path in ("sim/flightmodel/controls/l_brake_add", "sim/flightmodel/controls/r_brake_add"):
            self.sock.sendto(pack_dref(path, v), self.addr)

    def close(self) -> None:
        try:
            self.set_override(False)
            self.unsubscribe()
        except OSError:
            pass
        self.sock.close()


class XPlaneConnectClient:
    """Клиент плагина XPlaneConnect (UDP 49009), не зависящий от встроенной сети X-Plane.

    Плагин сам читает/пишет dataref через XPLM, поэтому канал работает, даже если X-Plane запущен
    с `--disable_networking`. Протокол: `GETD` (чтение списка dataref) и `DREF` (запись значений).
    """

    def __init__(self, host: str = "127.0.0.1", port: int = XPC_PORT, client_id: int = 1,
                 timeout: float = 0.05) -> None:
        self.addr = (host, int(port))
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", 0))
        self.sock.settimeout(float(timeout))
        self.client_id = int(client_id) & 0xFF
        self.values: Dict[str, float] = {}
        self.paths = [xpc_path(path) for path, _ in DATAREFS]
        self._override = False

    def subscribe(self, freq_hz: int = 25) -> None:
        # У XPC нет подписки: каждый poll — это один GETD-запрос, частота задаётся циклом моста.
        self.poll()

    def unsubscribe(self) -> None:
        pass

    def _write(self, entries: Sequence[Tuple[str, Sequence[float]]]) -> None:
        self.sock.sendto(pack_xpc_dref(entries, self.client_id), self.addr)

    def poll(self, max_packets: int = 16) -> Dict[str, float]:
        # Сливаем возможные устаревшие пакеты из буфера ОС перед новым GETD-запросом,
        # чтобы не отставать от симулятора при временных лагах.
        prev_timeout = self.sock.gettimeout()
        try:
            self.sock.settimeout(0.0)
            for _ in range(max_packets):
                self.sock.recvfrom(4096)
        except (BlockingIOError, socket.timeout, OSError):
            pass
        finally:
            self.sock.settimeout(prev_timeout)

        try:
            self.sock.sendto(pack_xpc_getd(self.paths, self.client_id), self.addr)
        except OSError:
            return dict(self.values)
        for _ in range(max_packets):
            try:
                pkt, _ = self.sock.recvfrom(4096)
            except socket.timeout:
                break
            rows = unpack_xpc_response(pkt)
            if not rows:
                continue
            for (_path, key), (count, vals) in zip(DATAREFS, rows):
                if count and math.isfinite(vals[0]):
                    self.values[key] = vals[0]
            break
        return dict(self.values)

    def ready(self) -> bool:
        return all(key in self.values for _, key in DATAREFS[:10])

    def set_override(self, enabled: bool) -> None:
        self._write([("sim/operation/override/override_joystick", (1.0 if enabled else 0.0,))])
        self._override = bool(enabled)

    def send_controls(self, elev: float, ail: float, rud: float, thr_m11: float) -> None:
        thr_01 = throttle_curve(thr_m11)
        # Все четыре записи уходят одним DREF-пакетом: меньше syscall'ов и строк в XPCLog.txt.
        self._write([
            ("sim/joystick/yoke_pitch_ratio", (max(-1.0, min(1.0, ELEVATOR_SIGN * float(elev))),)),
            ("sim/joystick/yoke_roll_ratio", (max(-1.0, min(1.0, AILERON_SIGN * float(ail))),)),
            ("sim/joystick/yoke_heading_ratio", (max(-1.0, min(1.0, RUDDER_SIGN * float(rud))),)),
            (XPC_THROTTLE_DREF, (thr_01,)),
        ])

    def set_brakes(self, ratio: float) -> None:
        """Колёсные тормоза 0..1 (то же, что педаль тормоза): `l/r_brake_add`."""
        v = max(0.0, min(1.0, float(ratio)))
        self._write([("sim/flightmodel/controls/l_brake_add", (v,)),
                     ("sim/flightmodel/controls/r_brake_add", (v,))])

    def close(self) -> None:
        if self._override:
            try:
                self.set_override(False)
            except OSError:
                pass
        self.sock.close()


XPlaneClient = Union[XPlaneUDPClient, XPlaneConnectClient]


def probe_rref(host: str = "127.0.0.1", port: int = 49000, timeout: float = 0.5) -> bool:
    """Проверяет, отвечает ли штатный UDP X-Plane на подписку RREF."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", 0))
    sock.settimeout(float(timeout))
    try:
        sock.sendto(pack_rref("sim/flightmodel/position/elevation", 10, 0), (host, int(port)))
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                pkt, _ = sock.recvfrom(4096)
            except socket.timeout:
                return False
            if 0 in unpack_rref_packet(pkt):
                return True
        return False
    except OSError:
        return False
    finally:
        sock.close()


def probe_xpc(host: str = "127.0.0.1", port: int = XPC_PORT, timeout: float = 0.5) -> bool:
    """Проверяет, отвечает ли плагин XPlaneConnect на GETD."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", 0))
    sock.settimeout(float(timeout))
    try:
        sock.sendto(pack_xpc_getd(["sim/flightmodel/position/elevation"], 1), (host, int(port)))
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                pkt, _ = sock.recvfrom(4096)
            except socket.timeout:
                return False
            rows = unpack_xpc_response(pkt)
            if rows and rows[0][0]:
                return True
        return False
    except OSError:
        return False
    finally:
        sock.close()


def make_udp_client(host: str = "127.0.0.1", port: int = 49000, local_port: int = 49005,
                    transport: str = "auto", xpc_port: int = XPC_PORT,
                    xpc_client_id: int = 1) -> Tuple[XPlaneClient, str]:
    """Выбирает канал: `auto` сначала пробует штатный RREF, затем плагин XPlaneConnect."""
    kind = (transport or "auto").lower()
    if kind == "xpc":
        return XPlaneConnectClient(host, xpc_port, xpc_client_id), "xpc"
    if kind == "rref":
        return XPlaneUDPClient(host, port, local_port), "rref"
    if kind != "auto":
        raise ValueError(f"unknown transport: {transport!r}")
    if probe_rref(host, port):
        return XPlaneUDPClient(host, port, local_port), "rref"
    if probe_xpc(host, xpc_port):
        return XPlaneConnectClient(host, xpc_port, xpc_client_id), "xpc"
    # Никто не ответил — отдаём RREF: его диагностика (Log.txt / --disable_networking) понятнее.
    return XPlaneUDPClient(host, port, local_port), "rref"


def transport_label(kind: str, host: str, port: int, local_port: int, xpc_port: int) -> str:
    """Человекочитаемое описание выбранного канала для логов моста."""
    if kind == "xpc":
        return f"XPC-плагин {host}:{xpc_port} (встроенная сеть X-Plane не используется)"
    return f"RREF {host}:{port} (локальный {local_port})"


def no_telemetry_hint(kind: str, xpc_port: int = XPC_PORT) -> str:
    """Подсказка, если за несколько секунд не пришло ни одного пакета телеметрии."""
    if kind == "xpc":
        return (
            "[bridge] НЕТ ТЕЛЕМЕТРИИ: плагин XPlaneConnect не отвечает на GETD. Проверьте, что "
            f"порт {xpc_port} слушает X-Plane (ss -ulnp | grep {xpc_port}) и плагин включён в Plugin Admin."
        )
    return (
        "[bridge] НЕТ ТЕЛЕМЕТРИИ: X-Plane не отвечает на RREF. Флаг --disable_networking отключает "
        "встроенный UDP X-Plane (в Log.txt: 'Skipping networking initialization'), поэтому нужен "
        f"плагин: --transport xpc --xpc-port {xpc_port}, либо уберите --disable_networking из Launch Options."
    )


def resolve_checkpoint_path(path: Optional[str] = None) -> str:
    """Явный путь или автоопределение: stage_6_xplane.pt -> stage_5_xplane.pt -> stage_4_done.pt -> свежий best/latest."""
    if path:
        p = Path(path).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"checkpoint not found: {path}")
        return str(p)
    for name in ("stage_6_xplane.pt", "stage_5_xplane.pt", "stage_4_done.pt"):
        p = Path.cwd() / name
        if p.exists():
            return str(p)
    runs = Path.cwd() / "runs"
    if runs.exists():
        candidates = sorted(runs.glob("*/checkpoints/best.pt"), key=lambda x: x.stat().st_mtime, reverse=True)
        candidates += sorted(runs.glob("*/checkpoints/latest.pt"), key=lambda x: x.stat().st_mtime, reverse=True)
        if candidates:
            return str(candidates[0])
    raise FileNotFoundError(
        "no checkpoint found; pass --checkpoint or put stage_6_xplane.pt in the project root"
    )


def apply_live_targets(path: str, cfg: BridgeConfig) -> bool:
    """Читает JSON от веб-пульта: {"alt":..., "ias":..., "hdg":...}; None отключает ось.

    Возвращает True, если файл удалось разобрать. Ошибки не роняют мост управления.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(data, dict):
        return False
    for key, attr, conv in (("alt", "target_alt_m", float), ("ias", "target_ias_ms", float),
                            ("hdg", "target_hdg_deg", float)):
        if key in data:
            val = data[key]
            setattr(cfg, attr, None if val is None else conv(val))
    return True


def _obs_list(obs) -> List[float]:
    vals = obs.detach().cpu().tolist() if hasattr(obs, "detach") else list(obs)
    return [float(v) for v in vals]


def install_sigterm_handler() -> None:
    """SIGTERM -> KeyboardInterrupt, чтобы `finally` успел снять override в X-Plane.

    По умолчанию Python завершается по SIGTERM, не выполняя `finally`, и сим остаётся
    в override с залипшими рулями (наблюдали после `kill` моста и «Стоп» в пульте).
    """

    def _handler(signum, frame):  # noqa: ANN001, ARG001
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _handler)


def run_bridge(checkpoint: str, cfg: BridgeConfig, device: Optional[str] = None, max_steps: int = 0) -> None:
    """Основной цикл: телеметрия X-Plane -> политика -> сглаженные команды в X-Plane."""
    import torch
    from ..check import configure_fp32_eager
    from ..rl.policy import ActorCriticNet
    from ..sim.goal_env import GoalEnvConfig, build_goal_observation
    from .trim import PrecisionTrim, PrecisionTrimConfig

    configure_fp32_eager()
    install_sigterm_handler()
    checkpoint = resolve_checkpoint_path(checkpoint)
    dev = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    policy = ActorCriticNet.from_checkpoint(checkpoint, dev)
    policy.eval()
    params = sum(p.numel() for p in policy.parameters())
    print(f"[bridge] policy={checkpoint} | device={dev} | params={params:,} | obs={policy.obs_dim}", flush=True)
    client, transport = make_udp_client(cfg.host, cfg.port, cfg.local_port, cfg.transport,
                                        cfg.xpc_port, cfg.xpc_client_id)
    client.subscribe(cfg.hz)

    dt = 1.0 / max(1, cfg.hz)
    mode = "SHADOW (только чтение)" if cfg.shadow else "CONTROL (АКТИВНОЕ УПРАВЛЕНИЕ)"
    channel = transport_label(transport, cfg.host, cfg.port, cfg.local_port, cfg.xpc_port)
    safety = "safety=ON" if cfg.safety else "safety=OFF (отладка)"
    print(f"[bridge] X-Plane {channel} | режим={mode} | {cfg.hz} Гц | {safety}", flush=True)
    if cfg.record:
        Path(cfg.record).parent.mkdir(parents=True, exist_ok=True)
        print(f"[bridge] запись наблюдений/рулей: {cfg.record}", flush=True)
    print(f"[bridge] масштабы elev={cfg.elev_scale:.2f} ail={cfg.ail_scale:.2f} "
          f"rud={cfg.rud_scale:.2f} | tau={cfg.smooth_tau:.2f}s rate={cfg.smooth_rate:.1f}/s | "
          f"thr idle={cfg.throttle_idle:.2f} gamma={cfg.throttle_gamma:.2f}", flush=True)

    smoother = ControlSmoother(cfg, dt)
    trim = PrecisionTrim(PrecisionTrimConfig(dt=dt))
    record_fp = open(cfg.record, "a", encoding="utf-8") if cfg.record else None
    if not cfg.shadow:
        client.set_override(True)

    step = 0
    t_start = time.time()
    last_warn = 0.0
    last_cfg_check = 0.0
    last_bank_warn = 0.0
    last_h: Optional[float] = None
    teleport_ignore_until = 0.0
    try:
        while not max_steps or step < max_steps:
            t0 = time.time()
            raw = client.poll()
            if not client.ready():
                now = time.time()
                if now - t_start > 3.0 and now - last_warn > 30.0:
                    last_warn = now
                    print(no_telemetry_hint(transport, cfg.xpc_port), flush=True)
                time.sleep(dt)
                continue
            si = xplane_raw_to_si(raw)
            now = time.time()
            if telemetry_jump(last_h, si["h"], cfg.teleport_jump_m):
                print(f"[bridge] telemetry jump {last_h:.1f} -> {si['h']:.1f} м: "
                      f"ручной teleport/сброс X-Plane, сбрасываю фильтры и пропускаю тик", flush=True)
                last_h = si["h"]
                teleport_ignore_until = now + max(0.0, cfg.teleport_ignore_s)
                smoother.reset(*si["ctrl"])
                trim.reset()
                time.sleep(dt)
                continue
            last_h = si["h"]
            if now < teleport_ignore_until:
                time.sleep(dt)
                continue
            if not smoother.initialized:
                # Стартуем с текущего положения ручки, иначе override даст ступеньку.
                smoother.reset(*si["ctrl"])

            # Живые задатчики ALT/IAS/HDG из веб-пульта (файл читается не чаще 4 Гц).
            if cfg.control_file and now - last_cfg_check >= 0.25:
                last_cfg_check = now
                apply_live_targets(cfg.control_file, cfg)

            reason = check_safety_envelope(si) if cfg.safety else None
            if reason:
                if cfg.shadow:
                    if now - last_warn > 5.0:
                        last_warn = now
                        print(f"[bridge] вне конверта: {reason} (shadow, управление не трогаем)", flush=True)
                else:
                    print(f"[bridge] АВАРИЙНЫЙ СБРОС override: {reason}", flush=True)
                    client.set_override(False)
                    break

            h_t = si["h"] if cfg.target_alt_m is None else cfg.target_alt_m
            v_t = si["ias"] if cfg.target_ias_ms is None else cfg.target_ias_ms
            psi_t = si["psi"] if cfg.target_hdg_deg is None else (cfg.target_hdg_deg * DEG)
            m_alt = 0.0 if cfg.target_alt_m is None else 1.0
            m_spd = 0.0 if cfg.target_ias_ms is None else 1.0
            m_hdg = 0.0 if cfg.target_hdg_deg is None else 1.0

            vals = torch.tensor(
                [si["h"], si["ias"], si["vz"], si["phi"], si["theta"], si["p"], si["q"], si["r"],
                 si["beta"], si["psi"], h_t, v_t, psi_t, m_alt, m_spd, m_hdg],
                device=dev, dtype=torch.float32,
            )
            obs = build_goal_observation(
                *[vals[i] for i in range(16)],
                torch.tensor(si["ctrl"], device=dev, dtype=torch.float32),
            )
            with torch.inference_mode():
                act = policy.get_deterministic_action(obs).cpu().tolist()

            # Тот же резидуальный трим по скорости, что среда применяет в `GoalEnv.step` и
            # что есть в миссии. Без него в живом X-Plane газ не дожимается и IAS уезжает
            # вниз (замер в симуляторе: |dV| 2.5 м/с против 1.9 с тримом и рост success
            # s5 0.63->0.76, s7 0.44->0.60). Коэффициент общий — из `GoalEnvConfig`.
            trim_kp = float(GoalEnvConfig().spd_trim_kp)
            if trim_kp and cfg.target_ias_ms is not None:
                act[3] = max(-1.0, min(1.0, act[3] - trim_kp * (si["ias"] - float(cfg.target_ias_ms))))

            # Интегральный триммер точности: политика останавливается внутри допуска
            # обучения (|ΔH| 6..10 м, |Δкурс| 2..4°) — на приборе это «не доворачивает».
            # Медленная добавка к РВ/элерону убирает постоянное смещение (потолок ±0.12).
            if cfg.precision_trim and not cfg.shadow and (cfg.target_hdg_deg is not None
                                                         or cfg.target_alt_m is not None):
                hdg_err = 0.0
                if cfg.target_hdg_deg is not None:
                    hdg_err = ((float(cfg.target_hdg_deg) * DEG - si["psi"] + math.pi)
                               % (2.0 * math.pi)) - math.pi
                alt_err = 0.0 if cfg.target_alt_m is None else (float(cfg.target_alt_m) - si["h"])
                act = trim.apply(act, hdg_err, alt_err, dt)

            if cfg.shadow:
                sent = list(si["ctrl"])          # BC: что реально делал пилот
                recorded_act = list(si["ctrl"])
            else:
                if cfg.safety:
                    hdg_err = 0.0 if cfg.target_hdg_deg is None else abs(
                        (float(cfg.target_hdg_deg) * DEG - si["psi"] + math.pi) % (2.0 * math.pi) - math.pi)
                    alt_err = 0.0 if cfg.target_alt_m is None else abs(float(cfg.target_alt_m) - si["h"])
                    maneuver = (hdg_err > cfg.maneuver_hdg_err_deg * DEG
                                or alt_err > cfg.maneuver_alt_err_m)
                    bank_limit = cfg.max_bank_maneuver_deg if maneuver else cfg.max_bank_normal_deg
                    act, limited = limit_bank_command(si, act, bank_limit)
                    if limited and now - last_bank_warn > 2.0:
                        last_bank_warn = now
                        print(f"[bridge] bank limiter: phi={si['phi']/DEG:+.1f}° > {bank_limit:.0f}°, "
                              f"корректирую элерон", flush=True)
                sent = list(smoother.update(act[0], act[1], act[2], act[3]))
                thr_action = throttle_action(sent[3], cfg.throttle_idle, cfg.throttle_gamma)
                client.send_controls(sent[0], sent[1], sent[2], thr_action)
                recorded_act = [sent[0], sent[1], sent[2], thr_action]

            if record_fp is not None:
                rec = {
                    "time": time.time(), "step": step, "transport": transport,
                    "mode": "shadow" if cfg.shadow else "control",
                    "obs": _obs_list(obs),
                    "act": [round(float(x), 6) for x in recorded_act],
                    "manual": [round(float(x), 6) for x in si["ctrl"]],
                    "cmd": [round(float(x), 6) for x in act],
                    "sent": [round(float(x), 6) for x in sent],
                    "targets": {
                        "alt": cfg.target_alt_m, "ias": cfg.target_ias_ms, "hdg": cfg.target_hdg_deg,
                    },
                    "telemetry": {
                        "h": si["h"], "ias": si["ias"], "vz": si["vz"], "phi": si["phi"],
                        "theta": si["theta"], "psi": si["psi"], "p": si["p"], "q": si["q"],
                        "r": si["r"], "beta": si["beta"],
                    },
                }
                record_fp.write(json.dumps(rec, allow_nan=False) + "\n")
                record_fp.flush()

            if step % max(1, cfg.hz) == 0:
                print(
                    f"[bridge] h={si['h']:6.1f}m ias={si['ias']:4.1f}m/s phi={si['phi']/DEG:+5.1f}° "
                    f"theta={si['theta']/DEG:+4.1f}° psi={si['psi']/DEG:5.1f}° | "
                    f"cmd=[e:{act[0]:+.2f} a:{act[1]:+.2f} r:{act[2]:+.2f} t:{0.5*(act[3]+1):.2f}] "
                    f"sent=[e:{sent[0]:+.2f} a:{sent[1]:+.2f} r:{sent[2]:+.2f} t:{sent[3]:.2f}]",
                    flush=True,
                )
            step += 1
            sleep_s = dt - (time.time() - t0)
            if sleep_s > 0:
                time.sleep(sleep_s)
    except KeyboardInterrupt:
        print("\n[bridge] остановлено оператором.", flush=True)
    finally:
        if not cfg.shadow:
            try:
                client.set_override(False)      # отпускаем рули, иначе сим «залипает»
            except Exception:
                pass
        if record_fp is not None:
            record_fp.close()
        client.close()


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(prog="autopilot bridge", description="Экспериментальный UDP-мост к X-Plane 11.")
    ap.add_argument("--checkpoint", default=None,
                    help="путь к чекпоинту .pt (по умолчанию stage_6_xplane.pt -> stage_5_xplane.pt -> stage_4_done.pt -> runs/*/best.pt)")
    ap.add_argument("--host", default="127.0.0.1", help="IP-адрес X-Plane 11")
    ap.add_argument("--port", type=int, default=49000, help="UDP-порт штатной сети X-Plane (RREF, по умолчанию 49000)")
    ap.add_argument("--local-port", type=int, default=49005, help="локальный UDP-порт для приёма RREF")
    ap.add_argument("--transport", choices=("auto", "rref", "xpc"), default="auto",
                    help="канал связи: auto (RREF, затем плагин XPlaneConnect), rref (штатный UDP), "
                         "xpc (плагин; работает при --disable_networking)")
    ap.add_argument("--xpc-port", type=int, default=XPC_PORT,
                    help=f"UDP-порт плагина XPlaneConnect (по умолчанию {XPC_PORT})")
    ap.add_argument("--hz", type=int, default=25, help="частота цикла (должна совпадать с обучением: 25 Гц)")
    ap.add_argument("--control", action="store_true", help="включить передачу команд управления (иначе только чтение)")
    ap.add_argument("--alt", type=float, default=None, help="целевая высота, м (по умолчанию выключена)")
    ap.add_argument("--ias", type=float, default=None, help="целевая скорость IAS, м/с (по умолчанию выключена)")
    ap.add_argument("--hdg", type=float, default=None, help="целевой курс, град (по умолчанию выключен)")
    ap.add_argument("--record", default=None, metavar="PATH.jsonl",
                    help="писать obs/рули/цели на каждом тике (JSONL для BC-тюнинга)")
    ap.add_argument("--control-file", default=None, metavar="PATH.json",
                    help="JSON с живыми задатчиками {alt,ias,hdg} от веб-пульта")
    ap.add_argument("--elev-scale", type=float, default=1.00, help="масштаб руля высоты (по умолчанию 1.00)")
    ap.add_argument("--ail-scale", type=float, default=0.85, help="масштаб элеронов (по умолчанию 0.85)")
    ap.add_argument("--rud-scale", type=float, default=0.65, help="масштаб руля направления (по умолчанию 0.65)")
    ap.add_argument("--smooth-tau", type=float, default=0.10, help="low-pass рулей, с (0 отключает)")
    ap.add_argument("--smooth-rate", type=float, default=3.0, help="rate limiter рулей, ед/с")
    ap.add_argument("--thr-tau", type=float, default=0.55, help="low-pass газа, с")
    ap.add_argument("--thr-rate", type=float, default=0.8, help="rate limiter газа, ед/с")
    ap.add_argument("--thr-idle", type=float, default=0.06, help="нижняя точка кривой газа [0,0.5]")
    ap.add_argument("--thr-gamma", type=float, default=0.85, help="нелинейность кривой газа")
    ap.add_argument("--no-safety", action="store_true",
                    help="не сбрасывать override при выходе за конверт (только для отладки)")
    ap.add_argument("--no-trim", action="store_true",
                    help="отключить интегральную доводку курса/высоты до задатчика")
    ap.add_argument("--max-steps", type=int, default=0, help="остановиться через N тиков (0 = без лимита)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    cfg = BridgeConfig(
        host=args.host,
        port=args.port,
        local_port=args.local_port,
        hz=args.hz,
        shadow=not args.control,
        target_alt_m=args.alt,
        target_ias_ms=args.ias,
        target_hdg_deg=args.hdg,
        transport=args.transport,
        xpc_port=args.xpc_port,
        elev_scale=args.elev_scale,
        ail_scale=args.ail_scale,
        rud_scale=args.rud_scale,
        smooth_tau=args.smooth_tau,
        smooth_rate=args.smooth_rate,
        throttle_tau=args.thr_tau,
        throttle_rate=args.thr_rate,
        throttle_idle=args.thr_idle,
        throttle_gamma=args.thr_gamma,
        safety=not args.no_safety,
        precision_trim=not args.no_trim,
        record=args.record,
        control_file=args.control_file,
    )
    run_bridge(args.checkpoint, cfg, device=args.device, max_steps=args.max_steps)


if __name__ == "__main__":
    main()
