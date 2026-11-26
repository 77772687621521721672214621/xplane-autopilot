"""
autopilot/bridge/xplane.py
==========================
Минимальный UDP-мост к X-Plane 11 (чистая стандартная библиотека Python: socket + struct).

По умолчанию работает в безопасном режиме `--shadow`: только читает телеметрию через `RREF`,
конвертирует единицы X-Plane (узлы -> м/с, градусы -> рад, град/с -> рад/с) и собирает 24-признаковый
вектор наблюдения через единую функцию `build_goal_observation`, показывая расчётные команды без
вмешательства в управление. Режим `--control` включается явно и автоматически отпускает
`override_joystick` при остановке, таймауте или выходе углов/скорости за безопасные рамки.
"""

from __future__ import annotations

import argparse
import math
import socket
import struct
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

DEG = math.pi / 180.0
KNOTS_TO_MS = 0.514444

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
    ("sim/flightmodel/position/psi", "psi_deg"),                 # градусы -> рад
    ("sim/cockpit2/controls/yoke_pitch_ratio", "ctrl_elev"),     # [-1, 1]
    ("sim/cockpit2/controls/yoke_roll_ratio", "ctrl_ail"),       # [-1, 1]
    ("sim/cockpit2/controls/yoke_heading_ratio", "ctrl_rud"),    # [-1, 1]
    ("sim/flightmodel/engine/ENGN_thro[0]", "ctrl_thr"),         # [0, 1] -> в действии [-1, 1]
    ("sim/flightmodel/position/local_x", "local_x"),             # Восток (+), м
    ("sim/flightmodel/position/local_z", "local_z"),             # Юг (+ => North = -local_z), м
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


def xplane_raw_to_si(raw: Dict[str, float]) -> Dict[str, float]:
    """Переводит сырые значения dataref X-Plane 11 в единицы СИ и [-1, 1] для build_goal_observation."""
    def _wrap(rad: float) -> float:
        return (rad + math.pi) % (2.0 * math.pi) - math.pi

    thr_01 = max(0.0, min(1.0, float(raw.get("ctrl_thr", 0.5))))
    return {
        "h": float(raw["h"]),
        "ias": float(raw["ias_kt"]) * KNOTS_TO_MS,
        "vz": float(raw["vz"]),
        "phi": _wrap(float(raw["phi_deg"]) * DEG),
        "theta": max(-math.pi / 2, min(math.pi / 2, float(raw["theta_deg"]) * DEG)),
        "p": float(raw["p_dps"]) * DEG,
        "q": float(raw["q_dps"]) * DEG,
        "r": float(raw["r_dps"]) * DEG,
        "beta": float(raw["beta_deg"]) * DEG,
        "psi": _wrap(float(raw["psi_deg"]) * DEG),
        "ctrl": [
            max(-1.0, min(1.0, float(raw.get("ctrl_elev", 0.0)))),
            max(-1.0, min(1.0, float(raw.get("ctrl_ail", 0.0)))),
            max(-1.0, min(1.0, float(raw.get("ctrl_rud", 0.0)))),
            2.0 * thr_01 - 1.0,
        ],
    }


def check_safety_envelope(si: Dict[str, float], min_h: float = 50.0, max_phi_deg: float = 65.0,
                          max_theta_deg: float = 50.0, min_ias: float = 30.0) -> Optional[str]:
    """Проверяет, не вышел ли самолёт за безопасные границы; при нарушении возвращает причину."""
    if si["h"] < min_h:
        return f"low altitude {si['h']:.1f} m"
    if abs(si["phi"]) > max_phi_deg * DEG:
        return f"excessive bank {si['phi'] / DEG:.1f} deg"
    if abs(si["theta"]) > max_theta_deg * DEG:
        return f"excessive pitch {si['theta'] / DEG:.1f} deg"
    if si["ias"] < min_ias:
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
        thr_01 = max(0.0, min(1.0, 0.5 * (float(thr_m11) + 1.0)))
        self.sock.sendto(pack_dref("sim/joystick/yoke_pitch_ratio", max(-1.0, min(1.0, float(elev)))), self.addr)
        self.sock.sendto(pack_dref("sim/joystick/yoke_roll_ratio", max(-1.0, min(1.0, float(ail)))), self.addr)
        self.sock.sendto(pack_dref("sim/joystick/yoke_heading_ratio", max(-1.0, min(1.0, float(rud)))), self.addr)
        self.sock.sendto(pack_dref("sim/flightmodel/engine/ENGN_thro[0]", thr_01), self.addr)

    def close(self) -> None:
        try:
            self.set_override(False)
            self.unsubscribe()
        except OSError:
            pass
        self.sock.close()


def run_bridge(checkpoint: str, cfg: BridgeConfig, device: Optional[str] = None, max_steps: int = 0) -> None:
    """Основной цикл подключения к X-Plane 11: чтение RREF -> наблюдение -> действие политики."""
    import torch
    from ..check import configure_fp32_eager
    from ..rl.policy import ActorCriticNet
    from ..sim.goal_env import build_goal_observation

    configure_fp32_eager()
    dev = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    policy = ActorCriticNet.from_checkpoint(checkpoint, dev)
    client = XPlaneUDPClient(cfg.host, cfg.port, cfg.local_port)
    client.subscribe(cfg.hz)

    dt = 1.0 / max(1, cfg.hz)
    mode = "SHADOW (только чтение)" if cfg.shadow else "CONTROL (АКТИВНОЕ УПРАВЛЕНИЕ)"
    print(f"[bridge] X-Plane {cfg.host}:{cfg.port} | режим={mode} | {cfg.hz} Гц", flush=True)
    if not cfg.shadow:
        client.set_override(True)

    step = 0
    try:
        while not max_steps or step < max_steps:
            t0 = time.time()
            raw = client.poll()
            if not client.ready():
                time.sleep(dt)
                continue
            si = xplane_raw_to_si(raw)
            reason = check_safety_envelope(si)
            if reason and not cfg.shadow:
                print(f"[bridge] АВАРИЙНЫЙ СБРОС override: {reason}", flush=True)
                client.set_override(False)
                break

            h_t = si["h"] if cfg.target_alt_m is None else cfg.target_alt_m
            v_t = si["ias"] if cfg.target_ias_ms is None else cfg.target_ias_ms
            psi_t = si["psi"] if cfg.target_hdg_deg is None else (cfg.target_hdg_deg * DEG)
            m_alt = 0.0 if cfg.target_alt_m is None else 1.0
            m_spd = 0.0 if cfg.target_ias_ms is None else 1.0
            m_hdg = 0.0 if cfg.target_hdg_deg is None else 1.0

            obs = build_goal_observation(
                torch.tensor(si["h"], device=dev),
                torch.tensor(si["ias"], device=dev),
                torch.tensor(si["vz"], device=dev),
                torch.tensor(si["phi"], device=dev),
                torch.tensor(si["theta"], device=dev),
                torch.tensor(si["p"], device=dev),
                torch.tensor(si["q"], device=dev),
                torch.tensor(si["r"], device=dev),
                torch.tensor(si["beta"], device=dev),
                torch.tensor(si["psi"], device=dev),
                torch.tensor(h_t, device=dev),
                torch.tensor(v_t, device=dev),
                torch.tensor(psi_t, device=dev),
                torch.tensor(m_alt, device=dev),
                torch.tensor(m_spd, device=dev),
                torch.tensor(m_hdg, device=dev),
                torch.tensor(si["ctrl"], device=dev),
            )
            act = policy.get_deterministic_action(obs).cpu().tolist()
            if not cfg.shadow:
                client.send_controls(act[0], act[1], act[2], act[3])

            if step % max(1, cfg.hz) == 0:
                print(
                    f"[bridge] h={si['h']:6.1f}m ias={si['ias']:4.1f}m/s phi={si['phi']/DEG:+5.1f}° "
                    f"cmd=[e:{act[0]:+.2f} a:{act[1]:+.2f} r:{act[2]:+.2f} t:{0.5*(act[3]+1):.2f}]",
                    flush=True,
                )
            step += 1
            sleep_s = dt - (time.time() - t0)
            if sleep_s > 0:
                time.sleep(sleep_s)
    except KeyboardInterrupt:
        print("\n[bridge] остановлено оператором.", flush=True)
    finally:
        client.close()


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(prog="autopilot bridge", description="Экспериментальный UDP-мост к X-Plane 11.")
    ap.add_argument("--checkpoint", required=True, help="путь к чекпоинту .pt")
    ap.add_argument("--host", default="127.0.0.1", help="IP-адрес X-Plane 11")
    ap.add_argument("--port", type=int, default=49000, help="UDP-порт X-Plane (по умолчанию 49000)")
    ap.add_argument("--local-port", type=int, default=49005, help="локальный UDP-порт для приёма RREF")
    ap.add_argument("--hz", type=int, default=25, help="частота цикла (должна совпадать с обучением: 25 Гц)")
    ap.add_argument("--control", action="store_true", help="включить передачу команд управления (иначе только чтение)")
    ap.add_argument("--alt", type=float, default=None, help="целевая высота, м (по умолчанию выключена)")
    ap.add_argument("--ias", type=float, default=None, help="целевая скорость IAS, м/с (по умолчанию выключена)")
    ap.add_argument("--hdg", type=float, default=None, help="целевой курс, град (по умолчанию выключен)")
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
    )
    run_bridge(args.checkpoint, cfg, device=args.device)


if __name__ == "__main__":
    main()
