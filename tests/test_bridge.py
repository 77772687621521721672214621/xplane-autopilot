"""Тесты UDP-моста к X-Plane 11: пакеты RREF/DREF/XPC, СИ, сглаживание, газ и CLI."""
import json
import math
import socket
import struct
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from autopilot.bridge.xplane import (
    AILERON_SIGN,
    DATAREFS,
    KNOTS_TO_MS,
    BridgeConfig,
    ControlSmoother,
    XPlaneConnectClient,
    XPlaneUDPClient,
    apply_live_targets,
    check_safety_envelope,
    limit_bank_command,
    main as bridge_main,
    pack_dref,
    pack_rref,
    pack_xpc_dref,
    pack_xpc_getd,
    telemetry_jump,
    throttle_action,
    throttle_curve,
    unpack_rref_packet,
    unpack_xpc_response,
    xplane_raw_to_si,
)


class BridgeProtocolTests(unittest.TestCase):
    def test_pack_rref_and_dref_sizes(self):
        r = pack_rref("sim/flightmodel/position/phi", 25, 3)
        self.assertEqual(len(r), 413)
        self.assertEqual(r[:5], b"RREF\x00")
        freq, idx = struct.unpack_from("<ii", r, 5)
        self.assertEqual((freq, idx), (25, 3))

        d = pack_dref("sim/operation/override/override_joystick", 1.0)
        self.assertEqual(len(d), 509)
        self.assertEqual(d[:5], b"DREF\x00")
        val = struct.unpack_from("<f", d, 5)[0]
        self.assertAlmostEqual(val, 1.0)

    def test_unpack_rref_and_si_conversion(self):
        pkt = b"RREF," + struct.pack("<ifif", 0, 1200.0, 1, 100.0)
        parsed = unpack_rref_packet(pkt)
        self.assertEqual(parsed[0], 1200.0)
        self.assertEqual(parsed[1], 100.0)
        self.assertEqual(unpack_rref_packet(b"DATA\x00"), {})

        si = xplane_raw_to_si({
            "h": 1000.0,
            "ias_kt": 100.0,
            "vz": 2.5,
            "phi_deg": 15.0,
            "theta_deg": 5.0,
            "p_dps": 10.0,
            "q_dps": -5.0,
            "r_dps": 2.0,
            "beta_deg": 1.0,
            "psi_deg": 350.0,
            "ctrl_elev": 0.1,
            "ctrl_ail": -0.2,
            "ctrl_rud": 0.0,
            "ctrl_thr": 0.75,
        })
        self.assertAlmostEqual(si["ias"], 100.0 * KNOTS_TO_MS, places=4)
        self.assertAlmostEqual(si["phi"], math.radians(15.0), places=5)
        self.assertAlmostEqual(si["p"], math.radians(10.0), places=5)
        self.assertAlmostEqual(si["psi"], math.radians(-10.0), places=5)
        self.assertAlmostEqual(si["ctrl"][3], 0.5, places=5)

    def test_safety_envelope(self):
        ok = {"h": 1000.0, "ias": 55.0, "phi": 0.2, "theta": 0.1}
        self.assertIsNone(check_safety_envelope(ok))
        self.assertIsNotNone(check_safety_envelope({**ok, "h": 30.0}))
        self.assertIsNotNone(check_safety_envelope({**ok, "ias": 25.0}))
        self.assertIsNotNone(check_safety_envelope({**ok, "phi": 1.3}))
        # None отключает проверку (на земле высота = высота аэродрома, IAS ~0)
        self.assertIsNone(check_safety_envelope({**ok, "h": 10.0, "ias": 0.0},
                                                min_h=None, min_ias=None))
        self.assertIsNotNone(check_safety_envelope({**ok, "ias": 10.0}, min_h=None, min_ias=12.0))

    def test_magnetic_heading_and_agl_from_xplane(self):
        base = {
            "h": 100.0, "ias_kt": 60.0, "vz": 0.0, "phi_deg": 0.0, "theta_deg": 0.0,
            "p_dps": 0.0, "q_dps": 0.0, "r_dps": 0.0, "beta_deg": 0.0,
            "psi_deg": 284.5, "mag_psi_deg": 270.0,
            "ctrl_elev": 0.0, "ctrl_ail": 0.0, "ctrl_rud": 0.0, "ctrl_thr": 0.5,
        }
        si = xplane_raw_to_si(base)
        # Курс — магнитный (как на панели в кабине), а не истинный
        self.assertAlmostEqual(si["psi"], math.radians(-90.0), places=5)
        self.assertNotIn("agl", si)                     # датчика нет — ключа нет
        si = xplane_raw_to_si({**base, "agl_m": 1.2})
        self.assertAlmostEqual(si["agl"], 1.2, places=5)
        # Без mag_psi (старый транспорт) — откат на истинный курс
        legacy = {k: v for k, v in base.items() if k != "mag_psi_deg"}
        self.assertAlmostEqual(xplane_raw_to_si(legacy)["psi"],
                               math.radians(-75.5), places=5)

    def test_teleport_detection_and_bank_limiter(self):
        self.assertFalse(telemetry_jump(None, 1000.0))
        self.assertFalse(telemetry_jump(1000.0, 1100.0))
        self.assertTrue(telemetry_jump(1000.0, 1200.0))

        si = {"phi": 40.0 * math.pi / 180.0}
        cmd, limited = limit_bank_command(si, [0.1, 0.2, 0.3, 0.4], 30.0)
        self.assertTrue(limited)
        self.assertLess(cmd[1], 0.0)       # крен вправо -> элерон влево
        self.assertAlmostEqual(cmd[2], 0.15, places=6)

        si = {"phi": -40.0 * math.pi / 180.0}
        cmd, limited = limit_bank_command(si, [0.1, 0.2, 0.3, 0.4], 30.0)
        self.assertTrue(limited)
        self.assertGreater(cmd[1], 0.0)
        self.assertFalse(limit_bank_command({"phi": 0.1}, [0, 0, 0, 0], 30.0)[1])

    def test_throttle_curve_and_mapping_sign(self):
        # Нейтраль действия не проваливает газ: рычаг заметно выше 0.5
        self.assertGreater(throttle_curve(0.0), 0.5)
        self.assertAlmostEqual(throttle_curve(-1.0), 0.06, places=6)
        self.assertAlmostEqual(throttle_curve(1.0), 1.0, places=6)
        for a in (-1.0, -0.5, 0.0, 0.4, 1.0):
            self.assertAlmostEqual(throttle_action(throttle_curve(a), 0.06, 0.85), a, places=5)
        self.assertEqual(AILERON_SIGN, 1.0)

    def test_control_smoother_rate_limits_and_converges(self):
        cfg = BridgeConfig(ail_scale=1.0, smooth_tau=0.10, smooth_rate=3.0, throttle_tau=0.5, throttle_rate=0.8)
        sm = ControlSmoother(cfg, dt=0.04)
        sm.reset(0.0, 0.0, 0.0, 0.0)
        e, a, r, t0 = sm.update(0.0, 1.0, 0.0, 0.0)
        self.assertLessEqual(abs(a), 3.0 * 0.04 + 1e-6)       # rate limiter
        self.assertGreater(a, 0.0)
        for _ in range(100):
            e, a, r, t = sm.update(0.0, 1.0, 0.0, 1.0)
        self.assertAlmostEqual(a, 1.0, places=3)
        self.assertGreater(t, 0.99)
        # Инициализация из текущего положения ручки не даёт ступеньки
        sm.reset(0.2, -0.3, 0.1, -0.5)
        e, a, r, t = sm.update(0.2, -0.3, 0.1, -0.5)
        self.assertAlmostEqual(e, 0.2, places=6)
        self.assertAlmostEqual(a, -0.3, places=6)

    def test_apply_live_targets_from_json(self):
        cfg = BridgeConfig(target_alt_m=1000.0, target_ias_ms=55.0, target_hdg_deg=0.0)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "targets.json"
            p.write_text(json.dumps({"alt": 1250.0, "ias": None, "hdg": 90.0}))
            self.assertTrue(apply_live_targets(str(p), cfg))
            self.assertEqual(cfg.target_alt_m, 1250.0)
            self.assertIsNone(cfg.target_ias_ms)
            self.assertEqual(cfg.target_hdg_deg, 90.0)
        self.assertFalse(apply_live_targets(str(Path(tmp) / "missing.json"), cfg))

    def test_cli_flags_for_scales_safety_and_record(self):
        captured = {}

        def _fake_run(checkpoint, cfg, device=None, max_steps=0):
            captured.update(checkpoint=checkpoint, cfg=cfg, device=device, max_steps=max_steps)

        with patch("autopilot.bridge.xplane.run_bridge", side_effect=_fake_run):
            bridge_main(["--checkpoint", "stage_4_done.pt", "--control", "--no-safety",
                         "--ail-scale", "0.7", "--rud-scale", "0.4", "--elev-scale", "1.1",
                         "--record", "/tmp/rec.jsonl", "--max-steps", "5"])
        cfg = captured["cfg"]
        self.assertFalse(cfg.shadow)
        self.assertFalse(cfg.safety)
        self.assertEqual((cfg.elev_scale, cfg.ail_scale, cfg.rud_scale), (1.1, 0.7, 0.4))
        self.assertEqual(cfg.record, "/tmp/rec.jsonl")
        self.assertEqual(captured["max_steps"], 5)

    def test_udp_loopback_roundtrip(self):
        sim_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sim_sock.bind(("127.0.0.1", 0))
        sim_sock.settimeout(1.0)
        cli = None
        try:
            sim_port = sim_sock.getsockname()[1]
            cli = XPlaneUDPClient(host="127.0.0.1", port=sim_port, local_port=0)
            local_port = cli.sock.getsockname()[1]

            cli.subscribe(25)
            first_pkt, _ = sim_sock.recvfrom(1024)
            self.assertEqual(len(first_pkt), 413)
            # Опустошаем остальные пакеты подписки
            for _ in range(len(DATAREFS) - 1):
                sim_sock.recvfrom(1024)

            # Отправляем от лица симулятора все 10 базовых каналов
            chunks = [struct.pack("<if", i, float(i + 10)) for i in range(10)]
            sim_sock.sendto(b"RREF," + b"".join(chunks), ("127.0.0.1", local_port))
            vals = cli.poll()
            self.assertTrue(cli.ready())
            self.assertAlmostEqual(vals["h"], 10.0)

            cli.send_controls(0.1, -0.2, 0.0, 0.5)
            ctrl_pkt, _ = sim_sock.recvfrom(1024)
            self.assertEqual(len(ctrl_pkt), 509)
        finally:
            if cli is not None:
                cli.close()
            sim_sock.close()


class XPCProtocolTests(unittest.TestCase):
    def test_pack_getd_layout(self):
        pkt = pack_xpc_getd(["sim/a", "b"], client_id=7)
        self.assertEqual(pkt[:4], b"GETD")
        self.assertEqual(pkt[4], 7)
        self.assertEqual(pkt[5], 2)
        self.assertEqual(pkt[6], 5)
        self.assertEqual(pkt[7:12], b"sim/a")
        self.assertEqual(pkt[12], 1)
        self.assertEqual(pkt[13:14], b"b")
        self.assertEqual(len(pkt), 14)

    def test_pack_dref_layout(self):
        pkt = pack_xpc_dref([("dref", (1.0, 2.0))], client_id=2)
        self.assertEqual(pkt[:4], b"DREF")
        self.assertEqual(pkt[4], 2)
        self.assertEqual(pkt[5], 4)
        self.assertEqual(pkt[6:10], b"dref")
        self.assertEqual(pkt[10], 2)
        self.assertEqual(struct.unpack_from("<2f", pkt, 11), (1.0, 2.0))
        self.assertEqual(len(pkt), 19)

    def test_unpack_response(self):
        resp = b"RESP\x00" + bytes([2, 1]) + struct.pack("<f", 12.5) + bytes([0])
        self.assertEqual(unpack_xpc_response(resp), [(1, (12.5,)), (0, ())])
        self.assertEqual(unpack_xpc_response(b"DATA\x00"), [])
        # Битой длины быть не должно, но парсер обязан не падать: слишком короткий пакет -> пусто,
        # обрезанная последняя запись -> отдаём только целые записи.
        self.assertEqual(unpack_xpc_response(resp[:8]), [])
        partial = b"RESP\x00" + bytes([2, 1]) + struct.pack("<f", 1.5) + bytes([1, 0, 0])
        self.assertEqual(unpack_xpc_response(partial), [(1, (1.5,))])

    def test_xpc_client_roundtrip(self):
        sim = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sim.bind(("127.0.0.1", 0))
        sim.settimeout(2.0)
        port = sim.getsockname()[1]
        cli = XPlaneConnectClient(host="127.0.0.1", port=port, timeout=0.5)
        seen = {}

        def responder():
            # 1) GETD: отвечаем RESP со значением i+10 для каждого dataref.
            req, addr = sim.recvfrom(4096)
            self.assertEqual(req[:4], b"GETD")
            self.assertEqual(req[5], len(DATAREFS))
            resp = bytearray(b"RESP\x00")
            resp.append(len(DATAREFS))
            for i in range(len(DATAREFS)):
                resp.append(1)
                resp += struct.pack("<f", float(i + 10))
            sim.sendto(bytes(resp), addr)
            # 2) DREF: разбираем записи и запоминаем пути/значения.
            req, _ = sim.recvfrom(4096)
            seen["head"] = req[:4]
            cur, entries = 5, {}
            while cur < len(req):
                n = req[cur]
                cur += 1
                path = req[cur:cur + n].decode("ascii")
                cur += n
                cnt = req[cur]
                cur += 1
                entries[path] = struct.unpack_from("<%df" % cnt, req, cur)
                cur += 4 * cnt
            seen["entries"] = entries

        worker = threading.Thread(target=responder)
        worker.start()
        try:
            vals = cli.poll()
            self.assertTrue(cli.ready())
            self.assertAlmostEqual(vals["h"], 10.0)
            # ENGN_thro[0] читается из массива ENGN_thro -> первый элемент
            thr = float(DATAREFS.index(("sim/flightmodel/engine/ENGN_thro[0]", "ctrl_thr")) + 10)
            self.assertAlmostEqual(vals["ctrl_thr"], thr)
            cli.send_controls(0.25, -0.5, 0.0, 0.5)
            worker.join(2.0)
        finally:
            cli.close()
            sim.close()

        self.assertEqual(seen.get("head"), b"DREF")
        entries = seen.get("entries", {})
        self.assertAlmostEqual(entries["sim/joystick/yoke_pitch_ratio"][0], 0.25)
        # +1 действия = крен вправо; знак НЕ инвертируется (иначе PIO по крену).
        self.assertAlmostEqual(entries["sim/joystick/yoke_roll_ratio"][0], -0.5)
        self.assertAlmostEqual(entries["sim/flightmodel/engine/ENGN_thro"][0],
                               throttle_curve(0.5), places=5)


if __name__ == "__main__":
    unittest.main()
