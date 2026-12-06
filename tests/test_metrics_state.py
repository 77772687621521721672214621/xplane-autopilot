"""Тесты агрегации метрик, правила KL early-stop, метаданных чекпоинта и чтения ленты прогона (без torch)."""
import json
import math
import tempfile
import unittest
from pathlib import Path

from autopilot.rl.config import KL_LR_MAX, KL_LR_MIN, adapt_lr_factor
from autopilot.rl.metrics import MetricAccumulator, should_stop_kl
from autopilot.rl.state import ACTION_DIST, CKPT_VERSION, CheckpointError, TrainState, check_meta
from autopilot.ui.runctl import RunManager


class MetricsTests(unittest.TestCase):
    def test_weighted_mean_over_minibatches(self):
        acc = MetricAccumulator()
        acc.add({"approx_kl": 0.10, "entropy": 2.0}, weight=100)
        acc.add({"approx_kl": 0.01, "entropy": 1.0}, weight=300)
        m = acc.mean()
        self.assertAlmostEqual(m["approx_kl"], (0.10 * 100 + 0.01 * 300) / 400)
        self.assertAlmostEqual(m["entropy"], 1.25)
        self.assertNotEqual(m["approx_kl"], 0.01)
        self.assertTrue(all(math.isfinite(v) for v in m.values()))

    def test_kl_stop_rule(self):
        self.assertFalse(should_stop_kl(0.02, 0.03))
        self.assertTrue(should_stop_kl(0.031, 0.03))
        self.assertTrue(should_stop_kl(float("nan"), 0.03))    # при NaN сразу останавливаем эпоху
        self.assertFalse(should_stop_kl(10.0, 0.0))            # target_kl = 0 выключает отсечку

    def test_epoch_mean_not_single_outlier(self):
        epoch = MetricAccumulator()
        for kl in (0.001, 0.002, 0.2, 0.001):                  # один шумный мини-батч не срывает эпоху
            epoch.add({"approx_kl": kl}, 1.0)
        self.assertFalse(should_stop_kl(epoch.mean()["approx_kl"], 0.1))


class KLLrControllerTests(unittest.TestCase):
    """KL-контроллер lr: политика не должна ни стоять на месте, ни перегреваться."""

    def test_raises_lr_when_kl_far_below_target(self):
        # Реальный случай прогонов goalpilot_s3: approx_kl 0.0001 при target 0.02.
        self.assertGreater(adapt_lr_factor(0.0001, 0.02), 1.0)
        self.assertAlmostEqual(adapt_lr_factor(0.0001, 0.02), 1.5)

    def test_lowers_lr_when_kl_over_target(self):
        self.assertLess(adapt_lr_factor(0.05, 0.02), 1.0)

    def test_keeps_lr_inside_the_band(self):
        self.assertEqual(adapt_lr_factor(0.02, 0.02), 1.0)
        self.assertEqual(adapt_lr_factor(0.025, 0.02), 1.0)
        self.assertEqual(adapt_lr_factor(0.014, 0.02), 1.0)

    def test_disabled_and_non_finite(self):
        self.assertEqual(adapt_lr_factor(1e-6, 0.0), 1.0)          # target_kl = 0 выключает контроллер
        self.assertEqual(adapt_lr_factor(float("nan"), 0.02), 1.0)

    def test_clamps_are_sane(self):
        self.assertLess(KL_LR_MIN, 3e-4)
        self.assertGreaterEqual(KL_LR_MAX, 1e-3)


class StateTests(unittest.TestCase):
    def good(self):
        return {"ckpt_version": CKPT_VERSION, "obs_dim": 24, "obs_spec_version": 2, "action_dist": ACTION_DIST}

    def test_compatible_checkpoint_passes(self):
        check_meta(self.good(), 24, 2)

    def test_incompatible_checkpoints_refused(self):
        old = {"model": {}, "policy_config": {"obs_dim": 20}}
        with self.assertRaises(CheckpointError):
            check_meta(old, 24, 2)
        for key, val in (("obs_dim", 20), ("obs_spec_version", 1), ("action_dist", "gaussian"), ("ckpt_version", 1)):
            ck = self.good(); ck[key] = val
            with self.assertRaises(CheckpointError, msg=key):
                check_meta(ck, 24, 2)

    def test_train_state_roundtrip(self):
        ts = TrainState(global_step=123, update=4, stage=3, stage_start_step=100, best_score=0.7,
                        reward_rms=[1.0, 2.0, 3.0], live_params={"lr": 1e-4, "auto_curriculum": False},
                        reward_weights={"w_alt": 1.5}, last_agent_change_update={"param:lr": 4})
        back = TrainState.from_dict(json.loads(json.dumps(ts.to_dict())))
        self.assertEqual(back, ts)

    def test_unknown_fields_ignored_for_forward_compat(self):
        self.assertEqual(TrainState.from_dict({"update": 5, "future_field": 1}).update, 5)


class DashboardFeedTests(unittest.TestCase):
    def test_dashboard_reads_aggregated_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "r"; d.mkdir()
            acc = MetricAccumulator()
            acc.add({"approx_kl": 0.10, "grad_norm": 1.0}, 100); acc.add({"approx_kl": 0.01, "grad_norm": 3.0}, 300)
            rec = {"type": "train", "step": 1, "update": 1, **acc.mean(), "optimizer_updates": 8.0,
                   "reward_terms": {"survive": 1.0}}
            (d / "metrics.jsonl").write_text(json.dumps(rec) + "\n")
            rm = RunManager(root); rm.select("r"); rm.refresh()
            got = rm.data.train[-1]
            self.assertAlmostEqual(got["approx_kl"], 0.0325)
            self.assertAlmostEqual(got["grad_norm"], 2.5)
            self.assertEqual(got["optimizer_updates"], 8.0)


if __name__ == "__main__":
    unittest.main()
