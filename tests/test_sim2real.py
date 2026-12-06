"""Проверка отчёта Sim-to-Real: ступенчатые отклики и коридоры X-Plane 11."""
import unittest

from tests._torch import HAVE_ARRAY

if HAVE_ARRAY:
    from autopilot.sim.sim2real import (XPLANE_REF, nominal_report, randomization_report,
                                        step_response)


@unittest.skipUnless(HAVE_ARRAY, "torch не установлен")
class Sim2RealTests(unittest.TestCase):
    def test_nominal_step_responses_within_xplane_corridor(self):
        rep = nominal_report()
        for key, (lo, hi) in XPLANE_REF.items():
            self.assertIn(key, rep)
            self.assertTrue(lo <= rep[key] <= hi, f"{key}={rep[key]:.2f} outside {lo}..{hi}")
        # Положительный элерон обязан давать положительный p (знак не перепутан).
        m = step_response("ail", 0.5, duration_s=2.0)
        self.assertGreater(m.peak_rate_dps, 0.0)
        self.assertEqual(m.extra["sign_ok"], 1.0)

    def test_randomization_exposes_xplane_sensitivity_and_latency(self):
        rnd = randomization_report(n=256, seed=3)
        for k in ("eff_a", "eff_e", "eff_r"):
            self.assertLessEqual(rnd[f"{k}_min"], 0.45)
            self.assertGreaterEqual(rnd[f"{k}_max"], 1.35)
        self.assertGreaterEqual(rnd["udp_delay_max"], 2.0)
        self.assertGreaterEqual(rnd["udp_delay_min"], 1.0)


if __name__ == "__main__":
    unittest.main()
