"""Тесты 5-этапной среды посадки по ILS (геометрия LOC/GS, касание и PPO smoke-тест)."""
import tempfile
import unittest
from pathlib import Path

from autopilot.rl.config import ILS_STAGES, build_parser, stages_for_task
from tests._torch import torch


class ILSConfigTests(unittest.TestCase):
    def test_ils_stages_and_task_flag(self):
        self.assertEqual(len(ILS_STAGES), 5)
        self.assertEqual(stages_for_task("ils"), ILS_STAGES)
        args = build_parser().parse_args(["--task", "ils", "--start-stage", "1"])
        self.assertEqual(args.task, "ils")


@unittest.skipIf(torch is None, "torch is not installed in this environment")
class ILSEnvTests(unittest.TestCase):
    def test_ils_geometry_signs_and_obs_dim(self):
        from autopilot.sim.ils_env import ILS_OBS_DIM, ILSEnvConfig, ILSFlightEnv

        env = ILSFlightEnv(ILSEnvConfig(num_envs=2, device="cpu", noise_scale=0.0), seed=0)
        # Смещение вправо от оси ВПП (+50 м) и выше глиссады (+25 м)
        obs = env.reset_ils_scenario(dist_m=2000.0, lat_m=50.0, gs_off_m=25.0, hdg_deg=0.0, flare=False, seed=0)
        self.assertEqual(obs.shape, (2, ILS_OBS_DIM))
        self.assertGreater(float(obs[0, 0]), 0.0)   # LOC dot > 0 (правее оси)
        self.assertGreater(float(obs[0, 1]), 0.0)   # GS dot > 0 (выше глиссады)

        # Смещение влево и ниже глиссады
        obs2 = env.reset_ils_scenario(dist_m=2000.0, lat_m=-50.0, gs_off_m=-25.0, hdg_deg=0.0, flare=False, seed=0)
        self.assertLess(float(obs2[0, 0]), 0.0)
        self.assertLess(float(obs2[0, 1]), 0.0)

    def test_touchdown_success_vs_crash(self):
        from autopilot.sim.ils_env import ILSEnvConfig, ILSFlightEnv

        env = ILSFlightEnv(ILSEnvConfig(num_envs=2, device="cpu", noise_scale=0.0, rollout_enabled=False), seed=1)
        env.reset_ils_scenario(dist_m=100.0, lat_m=0.0, gs_off_m=0.0, flare=True, seed=1)
        # Среда 0: мягкое касание на ВПП (N=100, E=0, h=0.2, vz=-0.8)
        env.dyn.state[0, 9] = 100.0
        env.dyn.state[0, 10] = 0.0
        env.dyn.state[0, 11] = 0.2
        env.dyn.state[0, 2] = 0.8
        # Среда 1: жёсткое касание далеко сбоку от ВПП (E=80 м > 22.5 м)
        env.dyn.state[1, 9] = 100.0
        env.dyn.state[1, 10] = 80.0
        env.dyn.state[1, 11] = 0.2

        _, _, term, _, info = env.step(torch.zeros(2, 4))
        self.assertTrue(bool(term[0]) and bool(term[1]))
        ids = info["episode_ids"].tolist()
        ok_map = dict(zip(ids, info["episode_success"].tolist()))
        self.assertEqual(ok_map[0], 1.0)
        self.assertEqual(ok_map[1], 0.0)

    def test_ground_rollout_is_not_punished(self):
        """Пробег: скорость/высота не штрафуются, иначе посадка хуже аварии (замер -12/шаг)."""
        from autopilot.sim.ils_env import ILSEnvConfig, ILSFlightEnv

        env = ILSFlightEnv(ILSEnvConfig(num_envs=1, device="cpu", noise_scale=0.0), seed=1)
        env.reset_ils_scenario(dist_m=700.0, lat_m=5.0, flare=True, seed=1)
        s = env.dyn.state
        s[0, :3] = torch.tensor([30.0, 0.0, 0.0])
        s[0, 6:9] = 0.0
        s[0, 9:12] = torch.tensor([300.0, 5.0, 0.0])
        env.on_ground[:] = True
        env.flare_mode[:] = 1.0
        env.stage_id[:] = 4
        rew, _, succ = env._compute_reward(env.dyn.telemetry(), env.dyn.current_action())
        self.assertFalse(bool(succ[0]))
        self.assertGreater(float(env.reward_terms["track"][0]), -0.5)
        self.assertGreater(float(rew[0]), -1.0)      # до фикса было -12.0

    def test_flare_penalty_teaches_soft_touchdown(self):
        from autopilot.sim.ils_env import ILSEnvConfig, ILSFlightEnv

        env = ILSFlightEnv(ILSEnvConfig(num_envs=1, device="cpu", noise_scale=0.0), seed=2)
        env.reset_ils_scenario(dist_m=900.0, lat_m=0.0, flare=True, seed=2)
        s = env.dyn.state
        s[0, :3] = torch.tensor([40.0, 0.0, 3.0])    # vz = -3.0 м/с
        s[0, 6:9] = 0.0
        s[0, 9:12] = torch.tensor([-300.0, 0.0, 10.0])
        env.on_ground[:] = False
        env.flare_mode[:] = 1.0
        env.stage_id[:] = 4
        env._compute_reward(env.dyn.telemetry(), env.dyn.current_action())
        self.assertLess(float(env.reward_terms["vz_flare"][0]), -0.5)

        s[0, 2] = 0.7                                 # vz = -0.7 м/с: цель flare
        env._compute_reward(env.dyn.telemetry(), env.dyn.current_action())
        self.assertAlmostEqual(float(env.reward_terms["vz_flare"][0]), 0.0, places=6)

    def test_firm_touchdown_within_gear_limit_is_success(self):
        """-2.4 м/с — жёстко, но в пределах шасси C172 (лимит 3.0), это не авария."""
        from autopilot.sim.ils_env import ILSEnvConfig, ILSFlightEnv

        env = ILSFlightEnv(ILSEnvConfig(num_envs=1, device="cpu", noise_scale=0.0,
                                        rollout_enabled=False), seed=3)
        env.reset_ils_scenario(dist_m=100.0, lat_m=0.0, flare=True, seed=3)
        s = env.dyn.state
        s[0, :3] = torch.tensor([40.0, 0.0, 2.4])
        s[0, 6:9] = 0.0
        s[0, 9:12] = torch.tensor([300.0, 0.0, 0.2])
        _, _, term, _, info = env.step(torch.zeros(1, 4))
        self.assertTrue(bool(term[0]))
        self.assertAlmostEqual(float(info["episode_success"][0]), 1.0)

    def test_success_on_touchdown_ends_episode_without_rollout(self):
        """Посадка засчитывается по касанию: пробег в модели без руления не гейт."""
        from autopilot.sim.ils_env import ILSEnvConfig, ILSFlightEnv

        env = ILSFlightEnv(ILSEnvConfig(num_envs=1, device="cpu", noise_scale=0.0,
                                        rollout_enabled=True), seed=4)
        env.reset_ils_scenario(dist_m=100.0, lat_m=0.0, flare=True, seed=4)
        s = env.dyn.state
        s[0, :3] = torch.tensor([40.0, 0.0, 2.4])
        s[0, 6:9] = 0.0
        s[0, 9:12] = torch.tensor([280.0, 14.0, 0.2])
        _, _, term, _, info = env.step(torch.zeros(1, 4))
        self.assertTrue(bool(term[0]))
        self.assertAlmostEqual(float(info["episode_success"][0]), 1.0)

    def test_rollout_steering_braking_and_pid_benchmark(self):
        from autopilot.bridge.mission import MissionPhase, MissionPilot, simulate_mission_trajectory
        from autopilot.rl.benchmark import PIDILSPilot, run_stress_benchmark
        from autopilot.sim.ils_env import ILSEnvConfig, ILSFlightEnv

        # 1. Проверяем переход на пробег и торможение до < 5 м/с
        env = ILSFlightEnv(ILSEnvConfig(num_envs=1, device="cpu", noise_scale=0.0, rollout_enabled=True,
                                        success_on_touchdown=False), seed=2)
        env.reset_ils_scenario(dist_m=100.0, lat_m=0.0, gs_off_m=0.0, flare=True, seed=2)
        env.dyn.state[0, 9] = 300.0
        env.dyn.state[0, 10] = 0.0
        env.dyn.state[0, 11] = 0.2
        env.dyn.state[0, 2] = 0.6
        _, _, term, _, _ = env.step(torch.tensor([[0.0, 0.0, 0.0, -1.0]]))
        self.assertFalse(bool(term[0]))
        self.assertTrue(bool(env.on_ground[0]))
        self.assertTrue(bool(env.td_recorded[0]))
        done_rollout = False
        for _ in range(400):
            _, _, term, _, info = env.step(torch.tensor([[0.0, 0.0, 0.0, -1.0]]))
            if bool(term[0]):
                done_rollout = bool(info["episode_success"][0].item() > 0.5)
                break
        self.assertTrue(done_rollout)

        # 2. Проверяем диспетчер миссии (CRUISE -> ILS_APPROACH -> FLARE -> GO_AROUND)
        pilot = MissionPilot(None, None)
        si = {"h": 220.0, "ias": 42.0, "vz": -2.0, "phi": 0.0, "theta": 0.0, "p": 0.0, "q": 0.0, "r": 0.0, "beta": 0.0, "psi": 0.0, "ctrl": [0, 0, 0, 0]}
        self.assertEqual(pilot.update_phase(-6000.0, 0.0, 300.0, 0.0, 0.0, 45.0, False), MissionPhase.CRUISE)
        self.assertEqual(pilot.update_phase(-2500.0, 10.0, 175.0, 0.0, 0.0, 42.0, False), MissionPhase.ILS_APPROACH)
        self.assertEqual(pilot.update_phase(-100.0, 2.0, 15.0, 0.0, 0.0, 38.0, False), MissionPhase.FLARE)
        self.assertEqual(pilot.update_phase(400.0, 1.0, 0.0, 0.0, 0.0, 20.0, True), MissionPhase.ROLLOUT)
        self.assertEqual(pilot.update_phase(800.0, 1.0, 0.0, 0.0, 0.0, 4.0, True), MissionPhase.LANDED)

        # 3. Проверяем стресс-бенчмарк PID и симуляцию траектории миссии
        rep = run_stress_benchmark(ils_checkpoint=None, num_episodes=4, dist_m=1400.0, device="cpu", seed=3)
        self.assertEqual(rep["results"][0]["episodes"], 4)
        traj = simulate_mission_trajectory(goal_ckpt=None, ils_ckpt=None, dist_m=1200.0, lat_m=15.0, hdg_deg=0.0, crosswind_ms=0.0, perturbed=False, device="cpu")
        self.assertGreater(traj["steps"], 10)
        self.assertIn("touchdown", traj)

    def test_ils_trainer_smoke_and_checkpoint(self):
        from autopilot.rl.policy import ActorCriticNet
        from autopilot.rl.ppo import Trainer

        with tempfile.TemporaryDirectory() as tmp:
            args = build_parser().parse_args([
                "--task", "ils", "--run-name", "ils_smoke", "--runs-dir", tmp,
                "--device", "cpu", "--num-envs", "16", "--num-steps", "8",
                "--minibatch-size", "64", "--epochs", "1", "--max-updates", "1",
                "--eval-envs", "8", "--eval-interval", "1", "--save-interval", "1",
            ])
            Trainer(args).run()
            ckpt = Path(tmp) / "ils_smoke" / "checkpoints" / "latest.pt"
            self.assertTrue(ckpt.exists())
            net = ActorCriticNet.from_checkpoint(str(ckpt), device=torch.device("cpu"))
            self.assertEqual(net.obs_dim, 28)
