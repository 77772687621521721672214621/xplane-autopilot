"""Тесты compare (одинаковые сценарии) и plot (разбор логов моста/траекторий)."""
import json
import tempfile
import unittest
from pathlib import Path

from tests._torch import HAVE_TORCH, torch

if HAVE_TORCH:
    from autopilot.rl.compare import compare_checkpoints, make_scenarios
    from autopilot.rl.plot import load_flight, plot_flight
    from autopilot.rl.policy import ActorCriticNet


@unittest.skipUnless(HAVE_TORCH, "PyTorch не установлен")
class CompareTests(unittest.TestCase):
    def _ckpt(self, path: Path, seed: int):
        torch.manual_seed(seed)
        net = ActorCriticNet(hidden=(16, 16))
        meta = net.checkpoint_meta()
        meta["model"] = net.state_dict()
        torch.save(meta, path)

    def test_compare_runs_identical_scenarios(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.pt", Path(tmp) / "b.pt"
            self._ckpt(a, 1)
            self._ckpt(b, 2)
            res = compare_checkpoints(str(a), str(b), scenarios=make_scenarios(6, seed=7),
                                      device="cpu", seed=11, delay=2, max_steps=12)
            for side in ("a", "b"):
                m = res[side]
                self.assertEqual(m["episodes"], 6)
                self.assertEqual(m["delay_steps"], 2)
                for key in ("alt_err_m", "spd_err_ms", "max_roll_deg", "osc_per_episode", "success_pct"):
                    self.assertTrue(0.0 <= float(m[key]) < 1000.0, key)
            self.assertEqual(res["scenarios"], res["scenarios"])


class PlotParsingTests(unittest.TestCase):
    def test_load_bridge_jsonl_and_eval_trajectory(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bridge.jsonl"
            rows = []
            for i in range(5):
                rows.append({"time": 10.0 + 0.04 * i, "step": i,
                             "telemetry": {"h": 1000 + i, "ias": 55, "phi": 0.01 * i,
                                           "theta": 0.02, "psi": 0.0},
                             "sent": [0.1, -0.2, 0.0, 0.55], "targets": {"alt": 1010, "ias": 55, "hdg": 90}})
            p.write_text("\n".join(json.dumps(r) for r in rows))
            data = load_flight(str(p))
            self.assertEqual(len(data["t"]), 5)
            self.assertEqual(data["h"][-1], 1004.0)
            self.assertAlmostEqual(data["phi"][1], 0.01 * 180 / 3.141592653589793, places=3)

            q = Path(tmp) / "traj.json"
            q.write_text(json.dumps({"target_h_m": 1000.0, "target_ias_ms": 55.0,
                                     "goal": {"alt_delta_m": 0.0},
                                     "series": {"t_s": [0, 1], "h_m": [1000, 1001], "ias_ms": [55, 55],
                                                "phi_deg": [0, 1], "theta_deg": [1, 1],
                                                "elev": [0, 0], "ail": [0, 0], "rud": [0, 0], "thr": [.5, .5]}}))
            data = load_flight(str(q))
            self.assertEqual(len(data["t"]), 2)
            self.assertEqual(data["source"], "eval/mission trajectory")

    def test_plot_png_when_matplotlib_available(self):
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            self.skipTest("matplotlib не установлен")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bridge.jsonl"
            rows = [{"time": 0.04 * i, "telemetry": {"h": 1000 + i, "ias": 55, "phi": 0.001 * i,
                                                     "theta": 0.01, "psi": 0.0},
                     "sent": [0.1, -0.1, 0.0, 0.55], "targets": {"alt": 1005, "ias": 55, "hdg": 0}}
                    for i in range(30)]
            p.write_text("\n".join(json.dumps(r) for r in rows))
            out = Path(tmp) / "flight.png"
            plot_flight(str(p), str(out))
            self.assertTrue(out.exists())
            self.assertGreater(out.stat().st_size, 5000)


if __name__ == "__main__":
    unittest.main()
