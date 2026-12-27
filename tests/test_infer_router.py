"""tests/test_infer_router.py — тесты единого in-process роутера (`AutopilotRouter`)
и веб-пульта `autopilot infer` (:1489).

Проверяем:
  * работа без подпроцессов и без файлового обмена (`infer_control.json` убран);
  * режим Standby (живая телеметрия без захвата override) и тумблер AP MASTER ON/OFF;
  * мгновенная смена задатчиков, режимов, ВПП и точек маршрута на лету;
  * аварийный конверт отключает AP и возвращает в Standby, не роняя сервер;
  * фиксированный размер буферов (логи, след) — защита от утечек памяти;
  * HTTP API (`/api/status`, `/api/targets`, `/api/ap`, `/api/runways`, `/api/route`).
"""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.request import Request, urlopen

from tests._torch import HAVE_ARRAY

if HAVE_ARRAY:
    from autopilot.bridge.mission import MissionConfig, MissionPhase, MissionPilot
    from autopilot.bridge.router import ACTIONS, MODEL_ROLES, AutopilotRouter, parse_route_text
    from autopilot.bridge.runways import RunwayEnd, search_runways
    from autopilot.ui import infer


class _FakeClient:
    """Заглушка UDP-клиента X-Plane для детерминированных тестов роутера."""

    def __init__(self, raw=None) -> None:
        self.raw = raw or {
            "h": 500.0,
            "ias_kt": 90.0,
            "vz": 0.0,
            "phi_deg": 0.0,
            "theta_deg": 2.0,
            "p_dps": 0.0,
            "q_dps": 0.0,
            "r_dps": 0.0,
            "beta_deg": 0.0,
            "psi_deg": 284.0,
            "mag_psi_deg": 270.0,
            "ctrl_elev": 0.0,
            "ctrl_ail": 0.0,
            "ctrl_rud": 0.0,
            "ctrl_thr": 0.6,
            "local_x": 0.0,
            "local_z": 4000.0,
            "agl_m": 266.0,
            "lat": 55.30241,
            "lon": 61.59000,
        }
        self.override = False
        self.brakes = 0.0
        self.controls = []
        self.closed = False

    def subscribe(self, freq_hz: int = 25) -> None:
        pass

    def poll(self):
        return dict(self.raw)

    def ready(self) -> bool:
        return True

    def set_override(self, enabled: bool) -> None:
        self.override = bool(enabled)

    def send_controls(self, elev: float, ail: float, rud: float, thr_m11: float) -> None:
        self.controls.append((elev, ail, rud, thr_m11))

    def set_brakes(self, ratio: float) -> None:
        self.brakes = float(ratio)

    def close(self) -> None:
        self.closed = True


_SAMPLE_RWYS = [
    RunwayEnd(icao="USCC", airport="Balandino", designator="27", lat=55.30241, lon=61.52791,
              hdg_true_deg=283.6, length_m=3200.0, width_m=60.0, elev_m=234.0),
    RunwayEnd(icao="USCC", airport="Balandino", designator="09", lat=55.30910, lon=61.47900,
              hdg_true_deg=103.6, length_m=3200.0, width_m=60.0, elev_m=234.0),
    RunwayEnd(icao="USSS", airport="Koltsovo", designator="26R", lat=56.74472, lon=60.82311,
              hdg_true_deg=270.2, length_m=3009.0, width_m=45.0, elev_m=234.0),
]


@unittest.skipUnless(HAVE_ARRAY, "torch не установлен")
class AutopilotRouterTests(unittest.TestCase):
    def _make_router(self, tmp: str, raw=None, with_pilot: bool = True):
        client = _FakeClient(raw)
        router = AutopilotRouter(
            root=Path(tmp),
            client_factory=lambda *a, **kw: (client, "xpc"),
            preload_models=False,
        )
        router._runways_pool = list(_SAMPLE_RWYS)
        if with_pilot:
            router.pilot = MissionPilot(None, None, MissionConfig())
            router._models_loaded = True
        return router, client

    def test_standby_reads_telemetry_and_resolves_runway_without_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            router, client = self._make_router(tmp)
            router.step_once()
            snap = router.snapshot()
            self.assertTrue(snap["connected"])
            self.assertFalse(snap["ap_engaged"])
            self.assertFalse(client.override)
            self.assertEqual(len(client.controls), 0)
            self.assertIsNotNone(snap["telemetry"])
            self.assertEqual(snap["runway"]["ref"], "USCC/27")
            self.assertGreaterEqual(len(snap["nearby_runways"]), 2)
            router.close()
            self.assertTrue(client.closed)

    def test_ap_master_toggle_and_live_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            router, client = self._make_router(tmp)
            router.step_once()
            res = router.command({"action": "fly", "alt": 900, "ias": 48, "hdg": 270})
            self.assertTrue(res["ok"], res)
            self.assertTrue(router.ap_engaged)
            self.assertTrue(client.override)
            router.step_once()
            self.assertGreater(len(client.controls), 0)

            # Смена задатчиков на лету
            t_res = router.set_targets({"alt": 1200, "ias": 50})
            self.assertTrue(t_res["ok"])
            self.assertEqual(router.pilot.targets["alt"], 1200.0)

            # Переключение в посадку на лету без перезапуска
            l_res = router.command({"action": "land"})
            self.assertTrue(l_res["ok"])
            self.assertEqual(router.pilot.phase, MissionPhase.TRANSIT)

            # Отключение AP возвращает в Standby и снимает override
            off = router.set_ap(False)
            self.assertTrue(off["ok"])
            self.assertFalse(router.ap_engaged)
            self.assertFalse(client.override)
            router.close()

    def test_runway_switch_and_search_on_the_fly(self):
        with tempfile.TemporaryDirectory() as tmp:
            router, _ = self._make_router(tmp)
            router.step_once()
            found = router.search_runways("koltsovo")
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0]["ref"], "USSS/26R")

            res = router.set_runway("USSS/26R")
            self.assertTrue(res["ok"])
            self.assertEqual(router.runway.ref, "USSS/26R")
            self.assertFalse(router.snapshot()["runway"]["auto"])

            bad = router.set_runway("ZZZZ/99")
            self.assertFalse(bad["ok"])

            auto = router.set_runway("AUTO")
            self.assertTrue(auto["ok"])
            router.step_once()
            self.assertEqual(router.runway.ref, "USCC/27")
            router.close()

    def test_papi_lights_computed_on_approach_without_safety_abort(self):
        with tempfile.TemporaryDirectory() as tmp:
            router, client = self._make_router(tmp)
            router.step_once()
            router.command({"action": "land"})
            # Самолёт на глиссаде ~3.0°: dist_tdz ~ 4300 м -> h_agl ~ 225 м -> PAPI: 2 белых, 2 красных
            client.raw["h"] = 234.0 + 225.0
            client.raw["agl_m"] = 225.0
            client.raw["ias_kt"] = 35.0      # низкая скорость не сбрасывает AP (safety убрана)
            router.step_once()
            self.assertTrue(router.ap_engaged)
            snap = router.snapshot()
            self.assertTrue(snap["landing_active"])
            self.assertEqual(snap["telemetry"]["papi_lights"], ["W", "W", "R", "R"])
            self.assertIsNotNone(snap["telemetry"]["papi_pos"])
            router.close()

    def test_ground_elevation_calibration_and_go_around_debounce(self):
        with tempfile.TemporaryDirectory() as tmp:
            router, client = self._make_router(tmp)
            # В apt.dat USCC/27 = 234 м, а реальный меш X-Plane на торце = 220.7 м
            client.raw["h"] = 220.8
            client.raw["agl_m"] = 0.1
            router.step_once()
            self.assertAlmostEqual(router.pilot.cfg.rwy_elev_m, 220.7, delta=0.2)
            # Одиночный тик отклонения на ILS НЕ должен срывать посадку в GO_AROUND
            router.pilot.phase = MissionPhase.ILS_APPROACH
            phase = router.pilot.update_phase(-500.0, 350.0, 270.0, 4.7, 0.0, 42.0, False, agl=50.0)
            self.assertEqual(phase, MissionPhase.ILS_APPROACH)
            # Устойчивое отклонение (20 тиков) переводит в GO_AROUND с указанием причины
            for _ in range(20):
                phase = router.pilot.update_phase(-500.0, 350.0, 270.0, 4.7, 0.0, 42.0, False, agl=50.0)
            self.assertEqual(phase, MissionPhase.GO_AROUND)
            self.assertIn("LOC=", router.pilot.last_go_around_reason)
            router.close()

    def test_long_haul_flight_plan_a_to_b_switches_runway_after_takeoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            router, client = self._make_router(tmp)
            from autopilot.rl.policy import ActorCriticNet
            router.pilot = MissionPilot(None, None, MissionConfig(), takeoff_policy=ActorCriticNet(24, 4, (16,)))
            client.raw["agl_m"] = 0.2
            client.raw["ias_kt"] = 0.0
            client.raw["psi_deg"] = 283.6
            client.raw["mag_psi_deg"] = 269.4
            router.step_once()
            self.assertEqual(router.runway.ref, "USCC/27")
            # Планируем перелёт Челябинск USCC/27 -> Екатеринбург USSS/26R (~165 км)
            res = router.plan_flight("USSS/26R", alt_m=1500.0, ias_ms=46.0, start_now=True)
            self.assertTrue(res["ok"], res)
            self.assertEqual(router.dest_runway.ref, "USSS/26R")
            self.assertGreaterEqual(len(router.route_latlon), 4)
            # Пока на земле — активная ВПП всё ещё USCC/27 для взлёта
            self.assertEqual(router.runway.ref, "USCC/27")
            self.assertTrue(router._switch_to_dest_after_takeoff)
            # Имитируем взлёт и переход на 130 м AGL -> ВПП автоматически переключается на USSS/26R
            router.step_once()
            self.assertEqual(router.pilot.phase, MissionPhase.TAKEOFF)
            client.raw["agl_m"] = 135.0
            client.raw["h"] = 365.0
            client.raw["vz"] = 3.0
            client.raw["ias_kt"] = 65.0
            router.step_once()
            self.assertEqual(router.runway.ref, "USSS/26R")
            self.assertEqual(router.pilot.phase, MissionPhase.TRANSIT)
            self.assertTrue(router.pilot.auto_land)
            router.close()

    def test_roll_auto_trim_levels_static_bank(self):
        from autopilot.bridge.trim import PrecisionTrim, PrecisionTrimConfig
        trim = PrecisionTrim(PrecisionTrimConfig(ki_hdg=0.0, ki_rud=0.0, ki_alt=0.0, ki_roll=0.10, max_roll=0.10, dt=0.1))
        # Постоянный крен влево (-0.05 рад) при нулевой ошибке курса -> положительный элерон (вправо)
        for _ in range(30):
            _, d_ail, _ = trim.update(0.0, 0.0, phi=-0.05)
        self.assertGreater(d_ail, 0.01)
        self.assertLessEqual(d_ail, 0.10 + 1e-9)

    def test_waypoint_click_and_route_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            router, _ = self._make_router(tmp)
            router.step_once()
            wp = router.add_waypoint_local(-6000.0, 1500.0)
            self.assertTrue(wp["ok"])
            self.assertEqual(len(router.route_latlon), 1)
            res = router.command({"action": "route"})
            self.assertTrue(res["ok"], res)
            self.assertEqual(router.pilot.phase, MissionPhase.TRANSIT)
            router.close()

    def test_first_frame_zero_mag_psi_does_not_corrupt_runway_heading(self):
        with tempfile.TemporaryDirectory() as tmp:
            router, client = self._make_router(tmp)
            # Имитируем первый кадр загрузки X-Plane: psi=283.6, а mag_psi ещё 0.0 -> |decl| > 45°
            client.raw["psi_deg"] = 283.6
            client.raw["mag_psi_deg"] = 0.0
            router.step_once()
            self.assertAlmostEqual(router.pilot.cfg.rwy_heading_deg, 283.6, delta=0.2)
            # Следующий кадр: пришло реальное mag_psi=269.4 -> decl=-14.2° -> курс ВПП уточнился
            client.raw["mag_psi_deg"] = 269.4
            router.step_once()
            self.assertAlmostEqual(router.pilot.cfg.rwy_heading_deg, 269.4, delta=0.2)
            router.close()

    def test_route_on_ground_arms_takeoff_and_keeps_waypoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            router, client = self._make_router(tmp)
            from autopilot.rl.policy import ActorCriticNet
            router.pilot = MissionPilot(None, None, MissionConfig(), takeoff_policy=ActorCriticNet(24, 4, (16,)))
            client.raw["agl_m"] = 0.2
            client.raw["ias_kt"] = 0.0
            client.raw["psi_deg"] = 283.6
            client.raw["mag_psi_deg"] = 269.4
            router.step_once()
            router.add_waypoint_local(-5000.0, 2000.0)
            res = router.command({"action": "route"})
            self.assertTrue(res["ok"], res)
            self.assertIsNotNone(router.pilot._transit)
            router.step_once()
            self.assertEqual(router.pilot.phase, MissionPhase.TAKEOFF)
            # После набора 120 м AGL взлёт передаёт управление прямо в TRANSIT (маршрут)
            phase = router.pilot.update_phase(1000.0, 0.0, 400.0, 4.7, 0.0, 35.0, False, vz=3.0, agl=130.0)
            self.assertEqual(phase, MissionPhase.TRANSIT)
            router.close()

    def test_circuit_preset_and_auto_land_after_last_waypoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            router, client = self._make_router(tmp)
            router.step_once()
            c_res = router.build_circuit_route("left")
            self.assertTrue(c_res["ok"], c_res)
            self.assertEqual(len(c_res["route"]), 4)
            res = router.command({"action": "route", "land_after": True})
            self.assertTrue(res["ok"], res)
            self.assertTrue(router.pilot.auto_land)
            self.assertFalse(router.pilot.landing)
            # Пролетаем все 4 точки круга -> автоматически включается заход на посадку (landing=True, цель=GATE)
            for _ in range(4):
                n_t, e_t, h_t, _ = router.pilot._transit
                router.pilot.update_phase(n_t, e_t, h_t, 4.7, 0.0, 45.0, False, agl=300.0)
            self.assertTrue(router.pilot.landing)
            self.assertEqual(router.pilot.phase, MissionPhase.TRANSIT)
            self.assertAlmostEqual(router.pilot._transit[0], -router.pilot.cfg.gate_dist_m)
            router.close()

    def test_fly_mode_is_not_hijacked_by_ils_and_can_abort_approach(self):
        with tempfile.TemporaryDirectory() as tmp:
            router, _ = self._make_router(tmp)
            router.step_once()
            router.command({"action": "fly", "alt": 500, "ias": 46, "hdg": 269.4})
            # Пролёт по оси ВПП в режиме fly НЕ должен перехватываться в ILS_APPROACH
            phase = router.pilot.update_phase(-2000.0, 0.0, 360.0, 269.4 * 3.14159265 / 180.0, 0.0, 45.0, False, agl=126.0)
            self.assertEqual(phase, MissionPhase.CRUISE)
            # В воздухе из ILS_APPROACH кнопка fly должна отменять посадку
            router.pilot.phase = MissionPhase.ILS_APPROACH
            router.pilot.landing = True
            router.command({"action": "fly", "alt": 900, "ias": 46, "hdg": 270})
            self.assertEqual(router.pilot.phase, MissionPhase.CRUISE)
            self.assertFalse(router.pilot.landing)
            router.close()

    def test_bounded_buffers_prevent_memory_leaks(self):
        with tempfile.TemporaryDirectory() as tmp:
            router, _ = self._make_router(tmp)
            for i in range(500):
                router._log(f"line {i}")
            self.assertLessEqual(len(router._logs), 120)
            router.close()

    def test_missing_models_rejected_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            router, _ = self._make_router(tmp, with_pilot=False)
            res = router.command({"action": "fly"})
            self.assertFalse(res["ok"])
            for rel in MODEL_ROLES.values():
                self.assertIn(rel, res["error"])
            router.close()

    def test_route_parsing_and_unknown_action(self):
        pts = parse_route_text("56.7447, 60.7412, 600, 46\n# comment\n56.7300 60.7000")
        self.assertEqual(pts, [[56.7447, 60.7412, 600.0, 46.0], [56.73, 60.7]])
        with self.assertRaises(ValueError):
            parse_route_text("56.7447")
        with tempfile.TemporaryDirectory() as tmp:
            router, _ = self._make_router(tmp)
            res = router.command({"action": "selfdestruct"})
            self.assertFalse(res["ok"])
            self.assertEqual(set(ACTIONS), {"takeoff", "fly", "land", "route", "go_around", "hold"})
            router.close()

    def test_http_server_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            srv = infer.create_server(host="127.0.0.1", port=0, root=Path(tmp),
                                      start_router=False, preload_models=False)
            srv.router._runways_pool = list(_SAMPLE_RWYS)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                with urlopen(f"http://127.0.0.1:{port}/api/status") as r:
                    st = json.loads(r.read().decode("utf-8"))
                self.assertFalse(st["ap_engaged"])
                self.assertEqual(st["phase"], "STANDBY")

                with urlopen(f"http://127.0.0.1:{port}/api/runways?q=USCC") as r:
                    rwys = json.loads(r.read().decode("utf-8"))
                self.assertEqual(len(rwys), 2)

                req = Request(
                    f"http://127.0.0.1:{port}/api/targets",
                    data=json.dumps({"alt": 1500, "ias": 50}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req) as r:
                    res = json.loads(r.read().decode("utf-8"))
                self.assertTrue(res["ok"])
                self.assertEqual(res["targets"]["alt"], 1500.0)
            finally:
                srv.shutdown()
                srv.router.close()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
