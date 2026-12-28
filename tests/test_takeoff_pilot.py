"""Тесты инференса политики взлёта: наблюдение, критерии включения/передачи, фаза миссии."""
import math
import unittest

from tests._torch import HAVE_ARRAY, torch

if HAVE_ARRAY:
    from autopilot.bridge.mission import MissionConfig, MissionPhase, MissionPilot
    from autopilot.rl.policy import ActorCriticNet
    from autopilot.rl.takeoff_pilot import (TAKEOFF_OBS_DIM, TakeoffPilot, TakeoffPilotConfig,
                                            build_takeoff_observation)


def _si(**kw):
    base = {"h": 50.0, "ias": 0.0, "vz": 0.0, "phi": 0.0, "theta": 0.0, "psi": 0.0,
            "ctrl": [0.0, 0.0, 0.0, 0.0]}
    base.update(kw)
    return base


@unittest.skipUnless(HAVE_ARRAY, "torch не установлен")
class TakeoffObservationTests(unittest.TestCase):
    def test_layout_matches_env(self):
        cfg = TakeoffPilotConfig(rwy_heading_deg=90.0, rwy_elev_m=100.0, climb_alt_m=300.0)
        si = _si(h=130.0, ias=40.0, vz=2.0, phi=0.1, theta=math.radians(7.0),
                 psi=math.radians(85.0), ctrl=[0.2, -0.1, 0.05, 0.4])
        obs = build_takeoff_observation(si, si["ctrl"], cfg)
        self.assertEqual(tuple(obs.shape), (TAKEOFF_OBS_DIM,))
        # высота — AGL относительно ВПП, цель 300 м
        self.assertAlmostEqual(float(obs[0]), (30.0 - 300.0) / 200.0, places=5)
        self.assertAlmostEqual(float(obs[2]), (40.0 - 42.0) / 10.0, places=5)
        # тангаж в среде — pitch + gamma
        gamma = math.atan2(2.0, 40.0)
        self.assertAlmostEqual(float(obs[5]), math.radians(7.0) + gamma, places=5)
        # p, q, r, beta в среде взлёта не моделируются
        self.assertEqual([float(obs[i]) for i in (6, 7, 8, 9)], [0.0, 0.0, 0.0, 0.0])
        # курс: psi 85°, ось ВПП 90° -> ошибка +5°
        self.assertAlmostEqual(float(obs[10]), math.sin(math.radians(5.0)), places=5)
        # положение приводов — как передали
        for i, want in zip((20, 21, 22, 23), (0.2, -0.1, 0.05, 0.4)):
            self.assertAlmostEqual(float(obs[i]), want, places=5)


@unittest.skipUnless(HAVE_ARRAY, "torch не установлен")
class TakeoffPilotTests(unittest.TestCase):
    def setUp(self):
        net = ActorCriticNet(obs_dim=TAKEOFF_OBS_DIM, act_dim=4, hidden=(8,))
        self.cfg = TakeoffPilotConfig(rwy_heading_deg=0.0, rwy_elev_m=50.0, handoff_agl_m=120.0)
        self.pilot = TakeoffPilot(net, self.cfg, device=torch.device("cpu"))
        self.net = net

    def test_engage_only_on_runway_centerline(self):
        self.assertTrue(self.pilot.ready_to_engage(_si()))
        self.assertFalse(self.pilot.ready_to_engage(_si(psi=math.radians(20.0))))
        self.assertFalse(self.pilot.ready_to_engage(_si(ias=12.0)))
        self.assertFalse(self.pilot.ready_to_engage(_si(h=80.0)))     # уже в воздухе

    def test_handoff_needs_altitude_climb_and_wings(self):
        air = _si(h=50.0 + 130.0, ias=40.0, vz=1.0)
        self.assertTrue(self.pilot.should_handoff(air))
        self.assertFalse(self.pilot.should_handoff({**air, "h": 50.0 + 50.0}))
        self.assertFalse(self.pilot.should_handoff({**air, "vz": -0.5}))
        self.assertFalse(self.pilot.should_handoff({**air, "phi": math.radians(20.0)}))

    def test_action_shape_and_range(self):
        act = self.pilot.action(_si())
        self.assertEqual(len(act), 4)
        self.assertTrue(all(abs(x) <= 1.0 for x in act))

    def test_agl_sensor_used_for_engage_and_handoff(self):
        # С y_agl X-Plane на земле ЦТ ~1.2 м над полосой: включаться всё равно надо
        self.assertTrue(self.pilot.ready_to_engage(_si(h=200.0, agl=1.2)))
        self.assertFalse(self.pilot.ready_to_engage(_si(h=200.0, agl=30.0)))
        # Передача маршрутной политике — по AGL датчика, а не по MSL - высота ВПП
        air = _si(h=200.0, agl=130.0, ias=40.0, vz=1.0)
        self.assertTrue(self.pilot.should_handoff(air))
        self.assertFalse(self.pilot.should_handoff({**air, "agl": 50.0}))
        # Наблюдение тоже берёт AGL датчика (высота над ВПП -> ошибка к цели 300 м)
        obs = build_takeoff_observation(_si(h=200.0, agl=30.0, ias=40.0), _si()["ctrl"], self.cfg)
        self.assertAlmostEqual(float(obs[0]), (30.0 - 300.0) / 200.0, places=5)


@unittest.skipUnless(HAVE_ARRAY, "torch не установлен")
class MissionTakeoffPhaseTests(unittest.TestCase):
    def setUp(self):
        net = ActorCriticNet(obs_dim=TAKEOFF_OBS_DIM, act_dim=4, hidden=(8,))
        cfg = MissionConfig(rwy_heading_deg=0.0, rwy_elev_m=50.0)
        self.pilot = MissionPilot(None, None, cfg, device=torch.device("cpu"), takeoff_policy=net)
        self.si = _si(h=50.0)
        self.cfg = cfg

    def test_phase_takeoff_then_cruise(self):
        phase = self.pilot.update_phase(0.0, 0.0, 50.0, 0.0, 0.0, 0.0, True, vz=0.0)
        self.assertEqual(phase, MissionPhase.TAKEOFF)
        # на разбеге пробег/посадка не включаются даже при on_ground
        phase = self.pilot.update_phase(0.0, 0.0, 50.0, 0.0, 0.0, 20.0, True, vz=0.0)
        self.assertEqual(phase, MissionPhase.TAKEOFF)
        # набор 120 м AGL с положительной vz -> передача маршрутной политике
        phase = self.pilot.update_phase(0.0, 0.0, 50.0 + 130.0, 0.0, 0.0, 40.0, False, vz=1.0)
        self.assertEqual(phase, MissionPhase.CRUISE)

    def test_step_command_uses_takeoff_action(self):
        cmd, phase = self.pilot.step_command(self.si, 0.0, 0.0, True)
        self.assertEqual(phase, MissionPhase.TAKEOFF)
        self.assertEqual(len(cmd), 4)
        self.assertTrue(all(abs(x) <= 1.0 for x in cmd))

    def test_takeoff_assist_holds_axis_and_is_bounded(self):
        self.pilot.cfg.takeoff_assist = True
        # Курс 276° при оси 270° -> руль вправо (положительный), но не больше assist_max
        out = self.pilot._assist_takeoff([0.0, 0.0, 0.0, 0.0], _si(psi=math.radians(276.0)))
        self.assertGreater(out[2], 0.0)
        self.assertLessEqual(abs(out[2]), self.pilot.cfg.assist_max + 1e-6)
        # Крен 10° -> элерон против крена
        out = self.pilot._assist_takeoff([0.0, 0.0, 0.0, 0.0], _si(phi=math.radians(10.0)))
        self.assertLess(out[1], 0.0)
        self.assertLessEqual(abs(out[1]), self.pilot.cfg.assist_max + 1e-6)

    def test_takeoff_ground_roll_eliminates_policy_rudder_bias_and_tracks_centerline(self):
        self.pilot.cfg.takeoff_assist = True
        # На земле по осевой: даже если сеть даёт +0.60 вправо (как takeoff.pt), стойка стоит ровно
        out = self.pilot._assist_takeoff([0.5, 0.23, 0.60, 0.92], _si(psi=0.0, phi=0.0), e_pos=0.0, on_ground=True)
        self.assertAlmostEqual(out[2], 0.0, places=5)
        self.assertAlmostEqual(out[1], 0.0, places=5)
        self.assertAlmostEqual(out[0], 0.5, places=5)
        self.assertAlmostEqual(out[3], 0.92, places=5)
        # Смещение вправо от осевой (e_pos = +5 м) -> подруливаем влево (rud < 0)
        out_r = self.pilot._assist_takeoff([0.5, 0.23, 0.60, 0.92], _si(psi=0.0, phi=0.0), e_pos=5.0, on_ground=True)
        self.assertLess(out_r[2], 0.0)
        # Смещение влево (e_pos = -5 м) -> подруливаем вправо (rud > 0)
        out_l = self.pilot._assist_takeoff([0.5, 0.23, 0.60, 0.92], _si(psi=0.0, phi=0.0), e_pos=-5.0, on_ground=True)
        self.assertGreater(out_l[2], 0.0)


if __name__ == "__main__":
    unittest.main()
