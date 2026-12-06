"""Smoke-тест каркаса взлёта: наблюдения, разбег и отрыв."""
import unittest

from tests._torch import HAVE_ARRAY, torch

if HAVE_ARRAY:
    from autopilot.sim.goal_env import GOAL_OBS_DIM
    from autopilot.sim.takeoff_env import TAKEOFF_STAGES, TakeoffEnvConfig, TakeoffFlightEnv


@unittest.skipUnless(HAVE_ARRAY, "torch не установлен")
class TakeoffTests(unittest.TestCase):
    def test_roll_rotation_and_observation(self):
        env = TakeoffFlightEnv(TakeoffEnvConfig(num_envs=4, stage=1, device="cpu"), seed=3)
        obs, _ = env.reset(seed=3)
        self.assertEqual(tuple(obs.shape), (4, GOAL_OBS_DIM))
        self.assertEqual(len(TAKEOFF_STAGES), 5)
        act = torch.tensor([[0.35, 0.0, 0.0, 1.0]] * 4)
        for _ in range(400):
            obs, rew, term, trunc, info = env.step(act)
        self.assertTrue(bool(torch.isfinite(obs).all()))
        self.assertGreater(int((env.phase == 1).sum()), 0)       # хотя бы отрыв
        self.assertGreater(float(env.speed.max()), 20.0)
        self.assertIn("episode_ids", info)


if __name__ == "__main__":
    unittest.main()
