"""Тесты логики конфига, инкрементального чтения RunManager и форматировщиков TUI (без torch)."""
import json
import os
import tempfile
import unittest
from pathlib import Path

from autopilot.rl.config import (PARAMS, PARAM_BY_NAME, build_parser, defaults, explicit_params, parse_value,
                                 to_argv)
from autopilot.ui.runctl import RunManager, pid_alive
from autopilot.ui.tui import fmt_num, fmt_time, sparkline


class ConfigTests(unittest.TestCase):
    def test_defaults_roundtrip_through_argparse(self):
        args = build_parser().parse_args([])
        self.assertEqual(vars(args), defaults())

    def test_to_argv_roundtrip(self):
        vals = defaults()
        vals.update(lr=1e-4, auto_curriculum=False, run_name="abc", num_envs=256, start_stage=3)
        args = build_parser().parse_args(to_argv(vals))
        self.assertEqual(vars(args), vals)

    def test_parse_value(self):
        self.assertEqual(parse_value(PARAM_BY_NAME["num_envs"], "1e3"), 1000)
        self.assertEqual(parse_value(PARAM_BY_NAME["lr"], "3e-4"), 3e-4)
        self.assertTrue(parse_value(PARAM_BY_NAME["auto_curriculum"], "on"))
        with self.assertRaises(ValueError):
            parse_value(PARAM_BY_NAME["auto_curriculum"], "maybe")
        with self.assertRaises(ValueError):
            parse_value(PARAM_BY_NAME["lr"], "fast")

    def test_names_unique(self):
        names = [p.name for p in PARAMS]
        self.assertEqual(len(names), len(set(names)))

    def test_explicit_params_detects_only_passed_flags(self):
        argv = ["--lr", "5e-6", "--ent-coef=0.002", "--no-auto-curriculum", "--run-name", "x", "--lr"]
        self.assertEqual(set(explicit_params(argv)), {"lr", "ent_coef", "auto_curriculum", "run_name"})
        self.assertEqual(explicit_params([]), [])
        # Значения по умолчанию, не переданные флагами, не считаются явными
        self.assertNotIn("vf_coef", explicit_params(to_argv(defaults())))


class RunManagerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.rm = RunManager(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def _make_run(self, name="r1", state="running", pid=None):
        d = Path(self.tmp.name) / name
        d.mkdir()
        (d / "status.json").write_text(json.dumps(
            {"pid": os.getpid() if pid is None else pid, "state": state, "step": 1000, "total": 5000, "stage": 2}))
        recs = [{"type": "train", "step": 500, "ep_return": 10.0}, {"type": "event", "msg": "hi", "step": 1},
                {"type": "eval", "step": 500, "update": 1, "stage": 1, "score": 0.5, "results": {"1": {"success": 0.5}}}]
        (d / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs) + '{"type": "train", "st')
        return d

    def test_refresh_ignores_partial_line_and_is_incremental(self):
        d = self._make_run()
        self.rm.select("r1")
        self.rm.refresh()
        self.assertEqual((len(self.rm.data.train), len(self.rm.data.events), len(self.rm.data.evals)), (1, 1, 1))
        with open(d / "metrics.jsonl", "a") as f:
            f.write('ep": 1}\n')                                   # дописываем разорванную строку до конца
        self.rm.refresh()
        self.assertEqual(len(self.rm.data.train), 2)

    def test_state_detection(self):
        self._make_run("alive", "running", os.getpid())
        self._make_run("gone", "running", 2 ** 22 - 3)
        self._make_run("done", "finished", os.getpid())
        self.rm.select("alive"); self.rm.refresh(); self.assertEqual(self.rm.state(), "running")
        self.rm.select("gone"); self.rm.refresh(); self.assertEqual(self.rm.state(), "dead")
        self.rm.select("done"); self.rm.refresh(); self.assertEqual(self.rm.state(), "finished")
        states = {r.name: r.state for r in self.rm.list_runs()}
        self.assertEqual(states["gone"], "dead")

    def test_send_appends_json_lines(self):
        self._make_run()
        self.rm.select("r1")
        self.rm.send({"cmd": "pause"})
        self.rm.send({"cmd": "stage", "value": 3})
        lines = (Path(self.tmp.name) / "r1" / "control.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(l)["cmd"] for l in lines], ["pause", "stage"])

    def test_pid_alive(self):
        self.assertTrue(pid_alive(os.getpid()))
        self.assertFalse(pid_alive(0))
        self.assertFalse(pid_alive(2 ** 22 - 3))


class FormatTests(unittest.TestCase):
    def test_formatters(self):
        self.assertEqual(fmt_num(1_500_000), "1.50M")
        self.assertEqual(fmt_time(3725), "1h02m05s")
        self.assertEqual(len(sparkline(list(range(100)), 20, False)), 20)
        self.assertEqual(sparkline([], 10, True), "")


if __name__ == "__main__":
    unittest.main()
