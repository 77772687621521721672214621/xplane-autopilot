"""Тесты UDP-моста к X-Plane 11: форматы пакетов RREF/DREF, единицы СИ и сокетный обмен (без torch)."""
import math
import socket
import struct
import unittest

from autopilot.bridge.xplane import (
    DATAREFS,
    KNOTS_TO_MS,
    XPlaneUDPClient,
    check_safety_envelope,
    pack_dref,
    pack_rref,
    unpack_rref_packet,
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


if __name__ == "__main__":
    unittest.main()
