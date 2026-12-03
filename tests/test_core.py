"""Тесты ядра сборки, реестра этапов, автоконфига P100 и защиты стартового этапа."""
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from autopilot.check import has_arch_kernel
from autopilot.core import MODULES, MILESTONES, module_map, run_training
from autopilot.rl.config import LAUNCH_PRESETS, REWARD_BOUNDS, apply_preset, auto_batch_config, build_parser


class CoreRegistryTests(unittest.TestCase):
    def test_module_keys_are_unique(self):
        keys = [item.key for item in MODULES]
        self.assertEqual(len(keys), len(set(keys)))

    def test_first_milestone_is_the_only_enabled_initial_target(self):
        self.assertEqual(MILESTONES[0].key, "level_flight")
        self.assertEqual(MILESTONES[0].status, "active")
        self.assertEqual(MILESTONES[2].status, "planned")
        self.assertEqual(MILESTONES[3].status, "planned")

    def test_bridge_status_and_new_cli_flags(self):
        self.assertEqual(module_map()["xplane_bridge"].status, "experimental")
        args = build_parser().parse_args(["--action-delay", "2", "--separate-vf"])
        self.assertEqual(args.action_delay, 2)
        self.assertTrue(args.separate_vf)

    def test_core_rejects_starting_on_unvalidated_stage(self):
        with self.assertRaisesRegex(ValueError, "--start-stage 1"):
            run_training(SimpleNamespace(start_stage=2))
        with self.assertRaises(ValueError):
            run_training(SimpleNamespace(start_stage=0, allow_unvalidated_stage=True))
        with self.assertRaises(ValueError):
            # Верхняя граница проверяется без привязки к числу этапов: curriculum goal
            # вырос с 5 до 7, и «stage 6» перестал быть недопустимым (тест ловил это).
            run_training(SimpleNamespace(start_stage=99, allow_unvalidated_stage=True))

    def test_allow_unvalidated_stage_flag_and_bypass(self):
        args = build_parser().parse_args(["--start-stage", "3", "--allow-unvalidated-stage"])
        self.assertEqual(args.start_stage, 3)
        self.assertTrue(args.allow_unvalidated_stage)
        called = []

        class _FakeTrainer:
            def __init__(self, a):
                called.append(a.start_stage)

            def run(self):
                called.append("ran")

        with patch.dict(sys.modules, {"autopilot.rl.ppo": SimpleNamespace(Trainer=_FakeTrainer)}):
            run_training(args)
        self.assertEqual(called, [3, "ran"])

    def test_p100_auto_batch_and_ppo_defaults(self):
        self.assertEqual(auto_batch_config(True, 12.0), (2048, 16384))
        self.assertEqual(auto_batch_config(True, 9.9), (2048, 16384))
        self.assertEqual(auto_batch_config(True, 9.5), (2048, 16384))
        self.assertEqual(auto_batch_config(True, 8.0), (1024, 8192))
        self.assertEqual(auto_batch_config(False, 0.0), (128, 8192))
        args = build_parser().parse_args([])
        self.assertEqual((args.num_envs, args.minibatch_size), (0, 0))
        self.assertAlmostEqual(args.gamma, 0.998)
        self.assertAlmostEqual(args.gae_lambda, 0.98)
        self.assertTrue(args.adapt_lr)
        self.assertEqual(args.eval_envs, 256)
        self.assertEqual(REWARD_BOUNDS["w_vz"], (0.0, 10.0))
        self.assertEqual(REWARD_BOUNDS["w_success_bonus"], (0.0, 200.0))
        self.assertEqual((LAUNCH_PRESETS["p100_turbo"]["num_envs"], LAUNCH_PRESETS["p100_turbo"]["minibatch_size"]), (16384, 65536))

        turbo = build_parser().parse_args(["--preset", "p100_turbo", "--total-timesteps", "300000000"])
        apply_preset(turbo)
        self.assertEqual((turbo.num_envs, turbo.minibatch_size, turbo.total_timesteps), (16384, 65536, 300_000_000))

    def test_arch_kernel_matching(self):
        self.assertTrue(has_arch_kernel(["sm_50", "sm_60+PTX", "sm_75"], "sm_60", 6, 0))
        self.assertTrue(has_arch_kernel(["compute_60"], "sm_60", 6, 0))
        self.assertFalse(has_arch_kernel(["sm_75", "sm_80"], "sm_60", 6, 0))


if __name__ == "__main__":
    unittest.main()
