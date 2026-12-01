"""Тесты BC-тюнинга: парсер JSONL из моста и supervised-дообучение чекпоинта."""
import json
import tempfile
import unittest
from pathlib import Path

from tests._torch import HAVE_TORCH, torch

if HAVE_TORCH:
    from autopilot.rl.bc import evaluate_bc, load_jsonl_dataset, train_bc
    from autopilot.rl.policy import ActorCriticNet
    from autopilot.sim.goal_env import GOAL_OBS_DIM


@unittest.skipUnless(HAVE_TORCH, "PyTorch не установлен")
class BCTests(unittest.TestCase):
    def _dataset(self, tmp: Path, n: int = 64, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        obs = torch.randn(n, GOAL_OBS_DIM, generator=g).clamp(-3, 3)
        # Учимая зависимость действий от первых наблюдений + лёгкий шум:
        # BC обязан её выучить, иначе тест проверяет только отсутствие падений.
        act = (torch.tanh(0.6 * obs[:, :4]) + 0.02 * torch.randn(n, 4, generator=g)).clamp(-1, 1)
        path = tmp / "record.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for i in range(n):
                f.write(json.dumps({"obs": obs[i].tolist(), "act": act[i].tolist(),
                                    "targets": {"alt": 1000.0, "ias": 55.0, "hdg": 0.0}}) + "\n")
            f.write("{broken json\n\n")
            f.write(json.dumps({"obs": [0.0] * 3, "act": [0.0] * 4}) + "\n")
        return path

    def _checkpoint(self, path: Path):
        net = ActorCriticNet(hidden=(16, 16))
        meta = net.checkpoint_meta()
        meta["model"] = net.state_dict()
        torch.save(meta, path)
        return net

    def test_parser_skips_bad_rows_and_clips_actions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._dataset(Path(tmp), n=20)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"obs": [0.0] * 24, "act": [5.0, -5.0, 0.2, 0.3]}) + "\n")
            obs, act, skipped = load_jsonl_dataset(str(path))
            self.assertEqual(tuple(obs.shape), (21, GOAL_OBS_DIM))
            self.assertEqual(tuple(act.shape), (21, 4))
            self.assertGreaterEqual(skipped, 2)
            self.assertEqual(float(act[-1].abs().max()), 1.0)

    def test_bc_reduces_loss_and_checkpoint_loads(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ck = tmp / "stage_4_done.pt"
            self._checkpoint(ck)
            data = self._dataset(tmp)
            out = tmp / "stage_5_xplane.pt"
            res = train_bc(str(ck), str(data), str(out), epochs=25, batch_size=16,
                           lr=2e-3, device="cpu", val_split=0.2, verbose=False)
            self.assertTrue(out.exists())
            self.assertEqual(res["samples"], 64)
            self.assertLess(res["val_loss_after"], res["val_loss_before"])
            net = ActorCriticNet.from_checkpoint(str(out), torch.device("cpu"))
            obs, act, _ = load_jsonl_dataset(str(data))
            w = torch.ones(4)
            self.assertLess(evaluate_bc(net, obs, act, w), 10.0)
            saved = torch.load(out, map_location="cpu", weights_only=False)
            self.assertEqual(saved["bc"]["samples"], 64)

    def test_cli_entrypoint_writes_checkpoint(self):
        from autopilot.rl.bc import main as bc_main
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ck = tmp / "src.pt"
            self._checkpoint(ck)
            data = self._dataset(tmp, n=24)
            out = tmp / "out.pt"
            bc_main(["--data", str(data), "--checkpoint", str(ck), "--out", str(out),
                     "--epochs", "2", "--device", "cpu"])
            self.assertTrue(out.exists())


if __name__ == "__main__":
    unittest.main()
