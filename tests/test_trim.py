"""Тесты интегрального триммера точности (bridge/trim.py)."""
import math
import unittest

from autopilot.bridge.trim import PrecisionTrim, PrecisionTrimConfig


class PrecisionTrimTests(unittest.TestCase):
    def test_zero_error_gives_zero_and_reset_clears(self):
        trim = PrecisionTrim()
        for _ in range(500):
            self.assertEqual(trim.update(0.0, 0.0), (0.0, 0.0, 0.0))
        trim.update(0.1, 10.0)
        self.assertNotEqual(trim.i_hdg, 0.0)
        trim.reset()
        self.assertEqual((trim.i_hdg, trim.i_alt, trim.i_rud), (0.0, 0.0, 0.0))

    def test_signs_follow_action_conventions(self):
        # Курс меньше цели -> надо довернуть вправо -> положительные элерон и РН
        d_elev, d_ail, d_rud = PrecisionTrim().update(math.radians(5.0), 0.0)
        self.assertGreater(d_ail, 0.0)
        self.assertGreater(d_rud, 0.0)
        self.assertEqual(d_elev, 0.0)
        # Высота ниже цели -> надо набрать -> положительный РВ (на себя)
        d_elev, d_ail, d_rud = PrecisionTrim().update(0.0, 8.0)
        self.assertGreater(d_elev, 0.0)
        self.assertEqual((d_ail, d_rud), (0.0, 0.0))
        # Ошибки обратного знака -> обратные добавки
        d_elev, d_ail, d_rud = PrecisionTrim().update(-math.radians(5.0), -8.0)
        self.assertLess(d_ail, 0.0)
        self.assertLess(d_rud, 0.0)
        self.assertLess(d_elev, 0.0)

    def test_output_is_bounded_and_apply_clamps_action(self):
        trim = PrecisionTrim(PrecisionTrimConfig(max_hdg=0.12, max_rud=0.30, max_alt=0.10))
        for _ in range(5000):
            d_elev, d_ail, d_rud = trim.update(math.radians(40.0), 200.0)
        self.assertLessEqual(abs(d_ail), 0.12 + 1e-9)
        self.assertLessEqual(abs(d_rud), 0.30 + 1e-9)
        self.assertLessEqual(abs(d_elev), 0.10 + 1e-9)
        act = trim.apply([0.95, -0.95, -0.9, 0.5], math.radians(40.0), 200.0)
        self.assertLessEqual(act[0], 1.0)
        self.assertGreaterEqual(act[1], -1.0)
        self.assertGreaterEqual(act[2], -1.0)
        self.assertEqual(act[3], 0.5)
        # Газ не трогаем; на нулевой ошибке свежий трим ничего не добавляет
        self.assertEqual(PrecisionTrim().apply([0.0, 0.0, 0.0, 0.5], 0.0, 0.0)[2], 0.0)
        self.assertEqual(PrecisionTrim().apply([0.0, 0.0, 0.0, 0.5], 0.0, 0.0)[3], 0.5)

    def test_closed_loop_removes_steady_state_offset(self):
        """Политика с постоянным смещением: без трима ошибка остаётся, с тримом -> ~0."""
        dt = 0.04

        def run(use_trim: bool, steps: int = 4000) -> float:
            trim = PrecisionTrim(PrecisionTrimConfig(dt=dt))
            psi_t = math.radians(90.0)
            psi = psi_t - math.radians(3.0)          # стартуем с ошибкой 3°
            for _ in range(steps):
                err = (psi_t - psi + math.pi) % (2.0 * math.pi) - math.pi
                # «политика»: пропорциональный контур с постоянным смещением -0.05
                ail = max(-1.0, min(1.0, 2.0 * err - 0.05))
                if use_trim:
                    _, d_ail, _ = trim.update(err, 0.0, dt)
                    ail = max(-1.0, min(1.0, ail + d_ail))
                psi += dt * 0.8 * ail                # простая модель: psi_dot ~ k * элерон
            return abs((psi_t - psi + math.pi) % (2.0 * math.pi) - math.pi)

        no_trim = run(False)
        with_trim = run(True)
        self.assertGreater(no_trim, math.radians(1.0))      # смещение остаётся
        self.assertLess(with_trim, math.radians(0.2))       # трим его убирает
        self.assertLess(with_trim, no_trim / 5.0)


    def test_band_freezes_integral_for_large_errors(self):
        """Вне зоны интеграл не копится, внутри зоны — копится (anti-windup)."""
        trim = PrecisionTrim(PrecisionTrimConfig(band_hdg=math.radians(5.0), band_alt=5.0))
        for _ in range(200):
            trim.update(math.radians(24.0), 50.0)
        self.assertEqual((trim.i_hdg, trim.i_alt), (0.0, 0.0))
        trim.update(math.radians(3.0), 2.0)
        self.assertNotEqual(trim.i_hdg, 0.0)
        self.assertNotEqual(trim.i_alt, 0.0)
        # Насыщение в зоне и удержание: после выхода ошибки за зону интеграл замирает
        for _ in range(5000):
            trim.update(math.radians(4.0), 4.0)
        cap_hdg, cap_alt = trim.i_hdg, trim.i_alt
        for _ in range(500):
            trim.update(math.radians(30.0), 100.0)
        self.assertAlmostEqual(trim.i_hdg, cap_hdg, places=6)
        self.assertAlmostEqual(trim.i_alt, cap_alt, places=6)


if __name__ == "__main__":
    unittest.main()
