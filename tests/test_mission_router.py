"""tests/test_mission_router.py — «Пилот» миссии: кнопки Взлёт/Лететь/Посадить, заход из любого
места (TRANSIT -> ось/глиссада -> ILS), защита от полёта в землю и пороги конверта.

Числа взяты из живого теста 2026-12-25 (X-Plane, полоса на 220 м, `--rwy-elev 0`):
  * взлёт отработал, но на 120 м AGL IAS 29.0 м/с < min_ias 30 -> override снят;
  * вторая попытка с высотой ВПП 0 м вела самолёт к 60 м MSL (ниже земли) -> сел в поле;
  * на пробеге ILS-сеть давала руль +0.59 и крутила самолёт по кругу.
"""

from __future__ import annotations

import math
import unittest

from tests._torch import HAVE_ARRAY, torch

if HAVE_ARRAY:
    from autopilot.bridge.mission import (
        MissionConfig,
        MissionPhase,
        MissionPilot,
        _apply_control,
        safety_limits,
    )
    from autopilot.bridge.runways import RunwayEnd, RunwayFrame
    from autopilot.bridge.xplane import check_safety_envelope

RWY_HDG = 270.0
RWY_ELEV = 220.0


def _si(h: float = 250.0, ias: float = 40.0, vz: float = 0.0, phi: float = 0.0, theta: float = 0.0,
        psi: float = 0.0, r: float = 0.0, agl=None, **kw):
    base = {"h": h, "ias": ias, "vz": vz, "phi": phi, "theta": theta, "p": 0.0, "q": 0.0, "r": r,
            "beta": 0.0, "psi": math.radians(psi), "ctrl": [0.0, 0.0, 0.0, 0.0]}
    if agl is not None:
        base["agl"] = agl
    base.update(kw)
    return base


@unittest.skipUnless(HAVE_ARRAY, "torch не установлен")
class SafetyThresholdTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = MissionConfig(rwy_heading_deg=RWY_HDG, rwy_elev_m=RWY_ELEV)
        self.pilot = MissionPilot(None, None, self.cfg, device=torch.device("cpu"))

    def test_cruise_limits_are_agl_and_ias_22(self):
        self.assertEqual(safety_limits(MissionPhase.CRUISE, False, self.cfg), (30.0, 22.0))
        self.assertEqual(safety_limits(MissionPhase.TRANSIT, False, self.cfg), (30.0, 22.0))
        self.assertEqual(safety_limits(MissionPhase.TAKEOFF, False, self.cfg), (None, 12.0))
        self.assertEqual(safety_limits(MissionPhase.CRUISE, True, self.cfg), (None, None))

    def test_handoff_speed_29_no_longer_aborts_mission(self):
        # живой тест: передача от взлёта на 120 м AGL при IAS 29.0 м/с
        si = _si(h=RWY_ELEV + 120.0, ias=29.0, agl=120.0)
        self.assertIsNone(check_safety_envelope(dict(si, h=120.0), min_h=30.0, min_ias=22.0))
        # старые пороги (min_ias 30) как раз и снимали override
        self.assertIsNotNone(check_safety_envelope(dict(si, h=120.0), min_h=30.0, min_ias=30.0))

    def test_terrain_floor_blocks_descent_into_ground(self):
        # `--rwy-elev 0` при полосе на 220 м: задатчик 60 м MSL не должен проходить
        cfg = MissionConfig(rwy_heading_deg=RWY_HDG, rwy_elev_m=0.0)
        pilot = MissionPilot(None, None, cfg, device=torch.device("cpu"))
        si = _si(h=220.5, ias=50.0, agl=0.5)
        self.assertAlmostEqual(pilot._terrain_floor(si, 60.0), 220.5 - 0.5 + cfg.terrain_clearance_m)
        # в симуляторе датчика AGL нет: земля = высота ВПП (220 м)
        cfg_sim = MissionConfig(rwy_heading_deg=RWY_HDG, rwy_elev_m=RWY_ELEV)
        pilot_sim = MissionPilot(None, None, cfg_sim, device=torch.device("cpu"))
        si_sim = _si(h=RWY_ELEV + 100.0, ias=50.0)
        self.assertAlmostEqual(pilot_sim._terrain_floor(si_sim, 60.0),
                               RWY_ELEV + cfg_sim.terrain_clearance_m)
        self.assertAlmostEqual(pilot._terrain_floor(si, 900.0), 900.0)

    def test_rollout_holds_axis_without_spinning(self):
        phase_set = self.pilot.phase
        self.pilot.phase = MissionPhase.ROLLOUT
        act, phase = self.pilot.step_command(_si(h=RWY_ELEV, ias=12.0, psi=RWY_HDG, agl=0.4),
                                             n_pos=300.0, e_pos=0.0, on_ground=True)
        self.assertEqual(phase, MissionPhase.ROLLOUT)
        self.assertEqual(act[0], 0.0)
        self.assertEqual(act[1], 0.0)
        self.assertEqual(act[3], -1.0)
        self.assertLessEqual(abs(act[2]), self.cfg.rollout_rud_max + 1e-9)
        self.assertAlmostEqual(act[2], 0.0, places=6)
        # отвернуло от оси — руль возвращает, но не больше rollout_rud_max
        act2, _ = self.pilot.step_command(_si(h=RWY_ELEV, ias=12.0, psi=RWY_HDG + 40.0, agl=0.4, r=0.3),
                                          n_pos=300.0, e_pos=0.0, on_ground=True)
        self.assertAlmostEqual(act2[2], -self.cfg.rollout_rud_max, places=6)
        self.assertNotEqual(phase_set, MissionPhase.LANDED)


@unittest.skipUnless(HAVE_ARRAY, "torch не установлен")
class LandingRouterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = MissionConfig(rwy_heading_deg=RWY_HDG, rwy_elev_m=RWY_ELEV)
        self.pilot = MissionPilot(None, None, self.cfg, device=torch.device("cpu"))

    def test_request_landing_targets_gate_on_axis(self):
        self.pilot.request_landing()
        self.assertTrue(self.pilot.landing)
        self.assertEqual(self.pilot.phase, MissionPhase.TRANSIT)
        n_t, e_t, h_t, v_t = self.pilot._transit
        self.assertAlmostEqual(n_t, -self.cfg.gate_dist_m)
        self.assertAlmostEqual(e_t, 0.0)
        # высота точки входа = профиль оси (ограничен cruise_alt_m) + запас
        self.assertAlmostEqual(h_t, RWY_ELEV + self.cfg.cruise_alt_m + self.cfg.gate_above_m)
        self.assertAlmostEqual(v_t, self.cfg.cruise_ias_ms)

    def test_gate_arrival_switches_to_axis_then_captures_ils(self):
        self.pilot.request_landing()
        h_gate = self.pilot._transit[2]
        phase = self.pilot.update_phase(-5500.0, 10.0, h_gate, math.radians(RWY_HDG), 0.0, 45.0,
                                        False, agl=h_gate - RWY_ELEV)
        self.assertEqual(phase, MissionPhase.CRUISE)
        self.assertIsNone(self.pilot._transit)
        # на 2.6 км по оси (высота глиссады) — захват ILS
        h_cap = RWY_ELEV + (300.0 + 2600.0) * math.tan(math.radians(3.0))
        phase = self.pilot.update_phase(-2600.0, 5.0, h_cap, math.radians(RWY_HDG), 0.0, 42.0,
                                        False, agl=h_cap - RWY_ELEV)
        self.assertEqual(phase, MissionPhase.ILS_APPROACH)

    def test_gate_too_high_extends_outbound(self):
        self.pilot.request_landing()
        h_gate = self.pilot._transit[2]
        phase = self.pilot.update_phase(-5500.0, 0.0, h_gate + 300.0, math.radians(RWY_HDG), 0.0, 45.0,
                                        False, agl=h_gate + 300.0 - RWY_ELEV)
        self.assertEqual(phase, MissionPhase.TRANSIT)          # остаёмся в переходе
        self.assertAlmostEqual(self.pilot._transit[0], -5500.0 - self.cfg.gate_extend_m)

    def test_missed_approach_returns_to_gate(self):
        self.pilot.request_landing()
        self.pilot._transit = None
        self.pilot.phase = MissionPhase.CRUISE
        h = RWY_ELEV + 80.0
        phase = self.pilot.update_phase(400.0, 0.0, h, math.radians(RWY_HDG), 0.0, 42.0,
                                        False, agl=80.0)
        self.assertEqual(phase, MissionPhase.TRANSIT)
        self.assertAlmostEqual(self.pilot._transit[0], -self.cfg.gate_dist_m)

    def test_go_around_with_landing_returns_to_gate(self):
        self.pilot.request_landing()
        self.pilot._transit = None
        self.pilot.phase = MissionPhase.GO_AROUND
        h = RWY_ELEV + self.cfg.go_around_alt_m
        phase = self.pilot.update_phase(-300.0, 0.0, h, math.radians(RWY_HDG), 0.0, 45.0,
                                        False, agl=h - RWY_ELEV)
        self.assertEqual(phase, MissionPhase.TRANSIT)

    def test_track_point_psi_turns_towards_target(self):
        # самолёт на курсе 0, цель — точка входа позади-слева: доворот влево-назад
        psi_t = self.pilot._track_point_psi(-5000.0, 500.0, 0.0, -5500.0, 0.0)
        self.assertAlmostEqual(math.degrees(psi_t), -135.0, delta=1.0)
        # самолёт сместился — появилась оценка путевого угла, поправка ограничена track_max_deg
        psi_t2 = self.pilot._track_point_psi(-5001.0, 500.0, math.radians(-30.0), -5500.0, 0.0)
        diff = math.degrees(((psi_t2 - math.radians(-30.0) + math.pi) % (2.0 * math.pi)) - math.pi)
        self.assertGreater(abs(diff), 0.0)
        self.assertLessEqual(abs(diff), self.cfg.track_max_deg + 1e-6)


@unittest.skipUnless(HAVE_ARRAY, "torch не установлен")
class OperatorControlTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = MissionConfig(rwy_heading_deg=RWY_HDG, rwy_elev_m=RWY_ELEV)
        self.pilot = MissionPilot(None, None, self.cfg, device=torch.device("cpu"))
        self.si = _si(h=RWY_ELEV + 300.0, ias=46.0)

    def test_fly_sets_targets_and_clears_transit(self):
        self.pilot.request_landing()
        seq = _apply_control(self.pilot, {"seq": 1, "action": "fly", "alt": 900, "ias": 48, "hdg": 270},
                             None, None, self.si)
        self.assertEqual(seq, 1)
        self.assertEqual(self.pilot.phase, MissionPhase.CRUISE)
        self.assertFalse(self.pilot.landing)
        self.assertIsNone(self.pilot._transit)
        self.assertEqual(self.pilot.targets, {"alt": 900.0, "ias": 48.0, "hdg": 270.0})

    def test_same_seq_does_not_reapply_action(self):
        _apply_control(self.pilot, {"seq": 5, "action": "fly", "alt": 900, "ias": 48, "hdg": 270},
                       None, None, self.si)
        self.pilot.request_landing()            # оператор нажал «Посадить» — фаза TRANSIT
        # тот же seq (новой команды не было) — заход не сбрасывается
        _apply_control(self.pilot, {"seq": 5, "action": "fly", "alt": 700, "ias": 50, "hdg": 280},
                       5, None, self.si)
        self.assertTrue(self.pilot.landing)
        self.assertEqual(self.pilot.phase, MissionPhase.TRANSIT)

    def test_land_action_requests_landing(self):
        _apply_control(self.pilot, {"seq": 1, "action": "fly", "alt": 900, "ias": 48, "hdg": 270},
                       None, None, self.si)
        _apply_control(self.pilot, {"seq": 2, "action": "land"}, 1, None, self.si)
        self.assertTrue(self.pilot.landing)
        self.assertEqual(self.pilot.phase, MissionPhase.TRANSIT)
        self.assertIsNone(self.pilot.targets)

    def test_route_action_converts_latlon_to_runway_frame(self):
        rwy = RunwayEnd(icao="USSS", airport="Koltsovo", designator="26R", lat=56.744725,
                        lon=60.823115, hdg_true_deg=270.2, length_m=3009.0, width_m=45.0, elev_m=234.0)
        frame = RunwayFrame.from_runway(rwy)
        lat, lon = frame.to_latlon(-9000.0, 2000.0)             # точка «разворота»
        _apply_control(self.pilot, {"seq": 1, "action": "route", "alt": 700, "ias": 46, "hdg": 270,
                                    "route": [[lat, lon, 700, 46]]}, None, frame, self.si)
        self.assertEqual(self.pilot.phase, MissionPhase.TRANSIT)
        n_t, e_t, h_t, v_t = self.pilot._transit
        self.assertAlmostEqual(n_t, -9000.0, delta=1.0)
        self.assertAlmostEqual(e_t, 2000.0, delta=1.0)
        self.assertAlmostEqual(h_t, 700.0)
        self.assertAlmostEqual(v_t, 46.0)

    def test_arm_takeoff_rearms_latch(self):
        self.pilot.takeoff_engaged = True
        self.pilot.phase = MissionPhase.CRUISE
        self.pilot.request_landing()
        self.pilot.arm_takeoff()
        self.assertFalse(self.pilot.takeoff_engaged)
        self.assertEqual(self.pilot.phase, MissionPhase.CRUISE)
        self.assertFalse(self.pilot.landing)
        self.assertIsNone(self.pilot._transit)

    def test_targets_without_hdg_hold_current_heading(self):
        self.pilot.set_targets(800.0, 46.0, None, switch=True)
        self.assertEqual(self.pilot.targets, {"alt": 800.0, "ias": 46.0})
        act, phase = self.pilot.step_command(_si(h=RWY_ELEV + 400.0, ias=46.0, psi=RWY_HDG, agl=400.0),
                                             n_pos=-4000.0, e_pos=300.0, on_ground=False)
        self.assertEqual(phase, MissionPhase.CRUISE)
        self.assertEqual(len(act), 4)


if __name__ == "__main__":
    unittest.main()
