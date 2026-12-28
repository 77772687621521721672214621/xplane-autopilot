"""Тесты полного пайплайна с реальным PyTorch (пропускаются без установленного torch)."""
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from tests._torch import HAVE_TORCH, torch


def small_args(tmp, **kw):
    from autopilot.rl.config import build_parser
    args = build_parser().parse_args([])
    vals = dict(runs_dir=tmp, run_name="t", device="cpu", num_envs=32, num_steps=16, minibatch_size=128,
                epochs=2, eval_envs=8, eval_interval=0, save_interval=1, max_updates=1, total_timesteps=10 ** 9)
    vals.update(kw)
    for k, v in vals.items():
        setattr(args, k, v)
    return args


@unittest.skipUnless(HAVE_TORCH, "PyTorch не установлен")
class PolicyTests(unittest.TestCase):
    def setUp(self):
        from autopilot.rl.policy import ActorCriticNet
        from autopilot.sim.goal_env import GOAL_OBS_DIM
        torch.manual_seed(0)
        self.net = ActorCriticNet()
        self.obs = torch.randn(64, GOAL_OBS_DIM)

    def test_forward_shapes_and_action_range(self):
        mean, log_std, value = self.net(self.obs)
        self.assertEqual((tuple(mean.shape), tuple(log_std.shape), tuple(value.shape)), ((64, 4), (64, 4), (64,)))
        a, logp, ent, v, raw = self.net.get_action_and_value(self.obs * 50)
        self.assertEqual((tuple(a.shape), tuple(logp.shape), tuple(ent.shape), tuple(raw.shape)), ((64, 4), (64,), (64,), (64, 4)))
        self.assertTrue(bool(((a >= -1) & (a <= 1)).all()))
        det = self.net.get_deterministic_action(self.obs * 1000)
        self.assertTrue(bool(((det >= -1) & (det <= 1)).all()))
        self.assertEqual(tuple(self.net.get_deterministic_action(self.obs[0]).shape), (4,))

    def test_logprob_matches_torch_transformed_distribution(self):
        from torch.distributions import Normal, TransformedDistribution
        from torch.distributions.transforms import TanhTransform
        mean, log_std, _ = self.net(self.obs)
        raw = (mean + log_std.exp() * torch.randn_like(mean)).detach().clamp(-2.5, 2.5)
        _, ours, _, _, _ = self.net.get_action_and_value(self.obs, raw)
        ref = TransformedDistribution(Normal(mean, log_std.exp()), [TanhTransform(cache_size=0)])
        theirs = ref.log_prob(torch.tanh(raw)).sum(-1)
        self.assertTrue(torch.allclose(ours, theirs, atol=2e-3), float((ours - theirs).abs().max().detach()))

    def test_numerical_stability_at_the_boundary(self):
        from autopilot.rl.policy import log_one_minus_tanh_sq
        u = torch.tensor([-40.0, -15.0, 0.0, 15.0, 40.0])
        out = log_one_minus_tanh_sq(u)
        self.assertTrue(bool(torch.isfinite(out).all()))
        self.assertAlmostEqual(float(out[2]), 0.0, places=6)
        naive = torch.log(1 - torch.tanh(u) ** 2)
        self.assertFalse(bool(torch.isfinite(naive).all()))
        raw = torch.full((4, 4), 25.0)
        _, logp, ent, _, _ = self.net.get_action_and_value(self.obs[:4], raw)
        self.assertTrue(bool(torch.isfinite(logp).all() and torch.isfinite(ent).all()))

    def test_gradients_are_finite(self):
        _, logp, ent, v, _ = self.net.get_action_and_value(self.obs)
        (logp.mean() + ent.mean() + v.mean()).backward()
        self.assertTrue(all(bool(torch.isfinite(p.grad).all()) for p in self.net.parameters()))

    def test_deterministic_is_tanh_of_mean(self):
        mean, _, _ = self.net(self.obs)
        self.assertTrue(torch.allclose(self.net.get_deterministic_action(self.obs), torch.tanh(mean)))

    def test_entropy_estimate_matches_monte_carlo(self):
        obs = self.obs[:1].repeat(20000, 1)
        mean, log_std, _ = self.net(obs)
        u = mean + log_std.exp() * torch.randn_like(mean)
        from torch.distributions import Normal
        h_u = Normal(mean, log_std.exp()).entropy().sum(-1)
        from autopilot.rl.policy import log_one_minus_tanh_sq
        exact_mc = float((h_u + log_one_minus_tanh_sq(u).sum(-1)).mean().detach())
        _, _, ent, _, _ = self.net.get_action_and_value(obs)
        self.assertAlmostEqual(float(ent.mean().detach()), exact_mc, delta=0.05)


@unittest.skipUnless(HAVE_TORCH, "PyTorch не установлен")
class PPOUpdateTests(unittest.TestCase):
    def batch(self, B=256):
        from autopilot.rl.policy import ActorCriticNet
        torch.manual_seed(1)
        net = ActorCriticNet()
        obs = torch.randn(B, 24)
        with torch.no_grad():
            _, logp, _, value, raw = net.get_action_and_value(obs)
        ret = value + torch.randn(B)
        adv = torch.randn(B)
        return net, {"obs": obs, "raw_action": raw, "logp": logp, "adv": adv, "ret": ret, "value": value}

    def hp(self, **kw):
        d = dict(epochs=3, minibatch_size=64, clip_coef=0.2, ent_coef=0.005, vf_coef=0.5, max_grad_norm=0.5, target_kl=0.0)
        d.update(kw)
        return SimpleNamespace(**d)

    def test_metrics_aggregate_all_minibatches(self):
        from autopilot.rl.ppo_update import ppo_update
        net, b = self.batch()
        opt = torch.optim.Adam(net.parameters(), lr=3e-4)
        out = ppo_update(net, opt, b, self.hp())
        self.assertEqual(out["optimizer_updates"], 3 * (256 // 64))
        self.assertEqual(out["epochs_run"], 3)
        for k in ("pg_loss", "value_loss", "entropy", "approx_kl", "clipfrac", "grad_norm", "explained_var"):
            self.assertTrue(math.isfinite(out[k]), k)
        self.assertGreater(out["grad_norm"], 0.0)
        self.assertEqual(out["kl_early_stop"], 0.0)

    def test_kl_early_stopping_activates(self):
        from autopilot.rl.ppo_update import ppo_update
        net, b = self.batch()
        opt = torch.optim.Adam(net.parameters(), lr=1e-2)
        out = ppo_update(net, opt, b, self.hp(epochs=8, target_kl=1e-9))
        self.assertEqual(out["kl_early_stop"], 1.0)
        self.assertLess(out["epochs_run"], 8)
        self.assertEqual(out["optimizer_updates"], out["epochs_run"] * (256 // 64))

    def test_update_changes_parameters_and_keeps_them_finite(self):
        from autopilot.rl.ppo_update import ppo_update
        net, b = self.batch()
        before = [p.detach().clone() for p in net.parameters()]
        ppo_update(net, torch.optim.Adam(net.parameters(), lr=3e-4), b, self.hp())
        self.assertTrue(any(not torch.equal(x, p) for x, p in zip(before, net.parameters())))
        self.assertTrue(all(bool(torch.isfinite(p).all()) for p in net.parameters()))


@unittest.skipUnless(HAVE_TORCH, "PyTorch не установлен")
class TrainerTests(unittest.TestCase):
    def test_full_update_then_checkpoint_resume_and_control_partial_line(self):
        from autopilot.rl.ppo import Trainer
        with tempfile.TemporaryDirectory() as tmp:
            Trainer(small_args(tmp)).run()
            run = Path(tmp) / "t"
            self.assertTrue((run / "checkpoints" / "latest.pt").exists())
            recs = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]
            train = [r for r in recs if r["type"] == "train"][-1]
            for k in ("pg_loss", "value_loss", "entropy", "approx_kl", "clipfrac", "explained_var", "grad_norm",
                      "lr", "optimizer_updates", "reward_terms", "alt_err_m", "spd_err_ms", "hdg_err_deg"):
                self.assertIn(k, train)
            st = json.loads((run / "status.json").read_text())
            self.assertIn("params", st); self.assertIn("reward_weights", st); self.assertIn("last_agent_change_update", st)
            Trainer(small_args(tmp, max_updates=2, eval_interval=2, resume="auto")).run()
            ck = torch.load(run / "checkpoints" / "latest.pt", weights_only=False)
            self.assertEqual(ck["train_state"]["update"], 3)

            # Проверяем защиту от недописанной строки в control.jsonl
            t = Trainer(small_args(tmp, max_updates=1, resume="auto"))
            with open(t.control_path, "ab") as f:
                f.write(b'{"cmd": "set", "name": "lr", "value":')
            self.assertFalse(t._poll_control())
            with open(t.control_path, "ab") as f:
                f.write(b' 0.00015}\n')
            self.assertTrue(t._poll_control())
            self.assertAlmostEqual(t.args.lr, 0.00015)

    def _trainer(self, tmp):
        from autopilot.rl.ppo import Trainer
        t = Trainer(small_args(tmp))
        t.run()
        return t

    def test_rollback_restores_complete_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = self._trainer(tmp)
            t._save("snap.pt")
            snap_w = [p.detach().clone() for p in t.policy.parameters()]
            snap = (t.global_step, t.update, t.stage, t.stage_start_step, t.best_score,
                    (t.rms.mean, t.rms.var, t.rms.count), dict(t.live.params), dict(t.live.rewards))
            t.global_step += 999; t.update += 9; t.stage = 4; t.stage_start_step = 77; t.best_score = 0.123
            t.rms.mean, t.rms.var, t.rms.count = 5.0, 9.0, 123.0
            t.live.propose("param", "ent_coef", 0.02, source="ui"); t.live.propose("reward", "w_alt", 2.0, source="ui")
            t._mirror_live()
            with torch.no_grad():
                for p in t.policy.parameters():
                    p.add_(1.0)
            t._handle_command({"cmd": "load", "name": "snap.pt"})
            after = (t.global_step, t.update, t.stage, t.stage_start_step, t.best_score,
                     (t.rms.mean, t.rms.var, t.rms.count), dict(t.live.params), dict(t.live.rewards))
            self.assertEqual(after, snap)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(snap_w, t.policy.parameters())))
            self.assertEqual(t.env.cfg.w_alt, snap[7]["w_alt"])
            self.assertEqual(t.args.ent_coef, snap[6]["ent_coef"])
            self.assertEqual(t.env.stage, snap[2])
            t.args.max_updates = 1
            t.run()
            self.assertEqual(t.update, snap[1] + 1)

    def test_unsafe_live_change_leaves_trainer_config_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = self._trainer(tmp)
            before = (dict(t.live.params), dict(t.live.rewards), t.args.ent_coef, t.args.clip_coef, t.args.target_kl)
            for name, val in (("ent_coef", 0.05), ("clip_coef", 0.4), ("target_kl", 0.1)):
                t._handle_command({"cmd": "set", "name": name, "value": val, "source": "agent", "reason": "test"})
            after = (dict(t.live.params), dict(t.live.rewards), t.args.ent_coef, t.args.clip_coef, t.args.target_kl)
            self.assertEqual(before, after)
            rows = [json.loads(l) for l in (Path(tmp) / "t" / "changes.jsonl").read_text().splitlines()]
            self.assertEqual([r["accepted"] for r in rows], [False, False, False])
            self.assertEqual(rows[0]["old"], 0.005); self.assertEqual(rows[0]["proposed"], 0.05)

    def test_incompatible_checkpoints_are_refused(self):
        from autopilot.rl.policy import ActorCriticNet
        from autopilot.rl.ppo import Trainer
        from autopilot.rl.state import CheckpointError
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / "old.pt"
            torch.save({"model": {}, "policy_config": {"obs_dim": 20, "act_dim": 4, "hidden": [256, 256]}}, old)
            with self.assertRaises(CheckpointError):
                ActorCriticNet.from_checkpoint(str(old), torch.device("cpu"))
            with self.assertRaises(CheckpointError):
                Trainer(small_args(tmp, resume=str(old)))

    def test_evaluation_loads_compatible_checkpoint_and_fp32_eager(self):
        from autopilot.check import configure_fp32_eager
        from autopilot.rl.evaluate import evaluate_stages, run_goal
        from autopilot.rl.policy import ActorCriticNet
        from autopilot.sim.goal_env import GoalEnvConfig, GoalFlightEnv
        configure_fp32_eager()
        self.assertEqual(torch.get_default_dtype(), torch.float32)
        with tempfile.TemporaryDirectory() as tmp:
            self._trainer(tmp)
            net = ActorCriticNet.from_checkpoint(str(Path(tmp) / "t" / "checkpoints" / "latest.pt"), torch.device("cpu"))
            env = GoalFlightEnv(GoalEnvConfig(num_envs=8, device="cpu", max_episode_steps=50), seed=3)
            for goal in [(0, 0, 0), (60, 5, 90), (-80, -6, -120)]:
                m = run_goal(net, env, goal, perturbed=True)
                self.assertTrue(0.0 <= m["success"] <= 1.0 and 0.0 <= m["survival"] <= 1.0)
            res = evaluate_stages(net, env, [1, 2], seed=3, perturbed=True)
            self.assertEqual(set(res), {1, 2})
            self.assertTrue(all(0.0 <= res[s]["success"] <= 1.0 for s in (1, 2)))

    def test_short_training_smoke_with_evaluation(self):
        from autopilot.rl.ppo import Trainer
        with tempfile.TemporaryDirectory() as tmp:
            Trainer(small_args(tmp, max_updates=2, eval_interval=2, eval_envs=8)).run()
            self.assertTrue((Path(tmp) / "t" / "autopilot_weights.pt").exists())

    def test_trainer_reward_terms_respects_dynamic_toggle(self):
        from autopilot.rl.ppo import Trainer
        with tempfile.TemporaryDirectory() as tmp:
            t = Trainer(small_args(tmp, max_updates=1))
            t.run()
            t.env.cfg.log_reward_terms = False
            t.args.max_updates = 1
            t.run()
            t.env.cfg.log_reward_terms = True
            t.args.max_updates = 1
            t.run()
            recs = [r for r in (json.loads(l) for l in t.metrics_path.read_text().splitlines()) if r["type"] == "train"]
            self.assertTrue(bool(recs[0]["reward_terms"]))
            self.assertEqual(recs[1]["reward_terms"], {})
            self.assertTrue(bool(recs[2]["reward_terms"]))

    def test_cuda_trainer_defer_episode_info_zero_alloc_smoke(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA недоступна")
        from autopilot.rl.ppo import Trainer
        with tempfile.TemporaryDirectory() as tmp:
            t = Trainer(small_args(tmp, device="cuda:0", num_envs=64, num_steps=16, minibatch_size=256, max_updates=2, eval_interval=0))
            self.assertTrue(t.env.defer_episode_info)
            t.run()
            self.assertEqual(t.global_step, 2 * 64 * 16)
            recs = [r for r in (json.loads(l) for l in t.metrics_path.read_text().splitlines()) if r["type"] == "train"]
            self.assertEqual(len(recs), 2)
            self.assertTrue(bool(recs[-1]["reward_terms"]))

    def test_separate_vf_policy_and_simulate_trajectory(self):
        from autopilot.rl.evaluate import simulate_trajectory
        from autopilot.rl.policy import ActorCriticNet
        from autopilot.sim.goal_env import GoalEnvConfig, GoalFlightEnv
        with tempfile.TemporaryDirectory() as tmp:
            net = ActorCriticNet(separate_vf=True)
            ck_path = Path(tmp) / "sep.pt"
            meta = net.checkpoint_meta()
            meta["model"] = net.state_dict()
            torch.save(meta, ck_path)
            loaded = ActorCriticNet.from_checkpoint(str(ck_path), torch.device("cpu"))
            self.assertTrue(loaded.separate_vf)
            env = GoalFlightEnv(GoalEnvConfig(num_envs=1, device="cpu", max_episode_steps=20), seed=5)
            traj = simulate_trajectory(loaded, env, goal=(0.0, 0.0, 0.0), seed=5)
            self.assertGreater(traj["steps"], 0)
            self.assertEqual(len(traj["series"]["h_m"]), traj["steps"])


if __name__ == "__main__":
    unittest.main()
