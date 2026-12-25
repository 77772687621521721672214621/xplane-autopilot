"""tests/test_infer_router.py — «роутер» моделей пульта `autopilot infer` (:1489).

Проверяем: список моделей = ровно финальная тройка из `models/` (без мусора из `best/`,
`checkpoints/`, `runs/`), канонические модели подставляются по умолчанию и в
командной строке, режим без нужной модели отклоняется с понятной ошибкой, а курс и
высота ВПП уходят в X-Plane не только во взлёте, но и в миссии (`control`/`shadow`).
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from autopilot.ui import infer


class _FakeProc:
    """Заглушка процесса вместо реального запуска моста/миссии."""

    def __init__(self, cmd, **kw):
        self.cmd = [str(c) for c in cmd]
        self.kw = kw
        self.pid = 4242

    def poll(self):
        return None

    def send_signal(self, sig):
        return None

    def wait(self, timeout=None):
        return 0

    def kill(self):
        return None


def _touch(path: Path, data: bytes = b"stub") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


class CkptListTests(unittest.TestCase):
    def test_final_three_are_the_only_choices(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel in infer._MODEL_ROLES.values():
                _touch(root / rel)
            for junk in ("goal_best_07156.pt", "best/goal_best_07156.pt",
                         "checkpoints/c1.pt", "runs/x/checkpoints/best.pt"):
                _touch(root / junk)
            got = infer._ckpt_list(root)
            self.assertEqual(got["goal"], ["models/cruise.pt"])
            self.assertEqual(got["ils"], ["models/ils_landing.pt"])
            self.assertEqual(got["takeoff"], ["models/takeoff.pt"])
            self.assertEqual(infer._model_defaults(root), {"goal": "models/cruise.pt",
                                                           "ils": "models/ils_landing.pt",
                                                           "takeoff": "models/takeoff.pt"})

    def test_legacy_fallback_without_models_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _touch(root / "goal_best_07156.pt")
            _touch(root / "runs/ils_v7/checkpoints/best.pt")
            _touch(root / "takeoff_v2.pt")
            got = infer._ckpt_list(root)
            self.assertIn("goal_best_07156.pt", got["goal"])
            self.assertIn("runs/ils_v7/checkpoints/best.pt", got["ils"])
            self.assertIn("takeoff_v2.pt", got["takeoff"])
            self.assertEqual(infer._model_defaults(root), {"goal": "", "ils": "", "takeoff": ""})


class StartCommandTests(unittest.TestCase):
    def _app(self, tmp: str, roles=("goal", "ils", "takeoff")) -> infer.InferApp:
        root = Path(tmp)
        for role in roles:
            _touch(root / infer._MODEL_ROLES[role])
        return infer.InferApp(root)

    def test_start_launches_one_mission_process_with_control_file(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(infer.subprocess, "Popen", _FakeProc):
            app = self._app(tmp)
            res = app.start({"action": "takeoff", "alt": 1000, "ias": 46, "rwy": "usss/26r"})
            self.assertTrue(res["ok"], res)
            self.assertIn(" mission ", f" {app.cmd} ")
            self.assertIn("--xplane", app.cmd)
            self.assertIn("--control", app.cmd)
            self.assertIn("--control-file", app.cmd)
            self.assertIn("--goal-checkpoint models/cruise.pt", app.cmd)
            self.assertIn("--ils-checkpoint models/ils_landing.pt", app.cmd)
            self.assertIn("--takeoff-checkpoint models/takeoff.pt", app.cmd)
            self.assertIn("--rwy USSS/26R", app.cmd)
            self.assertNotIn("--rwy-hdg", app.cmd)      # курс/высота ВПП не вводятся руками
            self.assertNotIn("--rwy-elev", app.cmd)
            self.assertNotIn("--dist", app.cmd)
            self.assertNotIn("--crosswind", app.cmd)
            # control-файл создан и содержит первую команду
            ctrl = json.loads(app.control_path.read_text(encoding="utf-8"))
            self.assertEqual(ctrl["action"], "takeoff")
            self.assertEqual(ctrl["seq"], 1)
            self.assertIsNone(ctrl["hdg"])               # после отрыва курс — ось ВПП
            self.assertEqual(ctrl["alt"], 1000.0)

    def test_no_rwy_flag_means_auto_runway_from_xplane(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(infer.subprocess, "Popen", _FakeProc):
            app = self._app(tmp)
            res = app.start({"action": "fly", "alt": 900, "ias": 48, "hdg": 270})
            self.assertTrue(res["ok"], res)
            self.assertNotIn("--rwy ", app.cmd)
            self.assertIn("--xpc-port 49009", app.cmd)
            self.assertIn("--transport xpc", app.cmd)

    def test_sim_and_shadow_modes_are_gone(self):
        """В пульте больше нет «миссий/симулятора»: только 4 команды X-Plane-пилота."""
        self.assertEqual(set(infer._ACTIONS), {"takeoff", "fly", "land", "route"})
        self.assertFalse(hasattr(infer, "_MODES"))
        self.assertFalse(hasattr(infer, "_MODE_ROLES"))
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(infer.subprocess, "Popen", _FakeProc):
            app = self._app(tmp)
            res = app.start({"mode": "sim", "action": "sim"})
            self.assertFalse(res["ok"])
            self.assertIn("sim", res["error"])

    def test_missing_models_are_rejected_with_readable_error(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(infer.subprocess, "Popen", _FakeProc):
            app = self._app(tmp, roles=("goal",))
            res = app.start({"action": "land"})
            self.assertFalse(res["ok"])
            self.assertIn("models/ils_landing.pt", res["error"])
            self.assertIn("models/takeoff.pt", res["error"])
        with tempfile.TemporaryDirectory() as empty, \
                mock.patch.object(infer.subprocess, "Popen", _FakeProc):
            res = infer.InferApp(Path(empty)).start({"action": "fly"})
            self.assertFalse(res["ok"])
            self.assertIn("models/cruise.pt", res["error"])

    def test_status_reports_control_and_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = self._app(tmp)
            st = app.status()
            self.assertFalse(st["running"])
            self.assertEqual(st["defaults"]["goal"], "models/cruise.pt")
            self.assertEqual(st["checkpoints"]["takeoff"], ["models/takeoff.pt"])
            self.assertIn("control", st)
            self.assertEqual(st["targets"]["alt"], 1000.0)

    def test_action_command_increments_seq_and_writes_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = self._app(tmp)
            res = app.action({"action": "land"})
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["seq"], 1)
            ctrl = json.loads(app.control_path.read_text(encoding="utf-8"))
            self.assertEqual(ctrl["action"], "land")
            res2 = app.action({"action": "fly", "alt": 700, "ias": 44, "hdg": 90})
            self.assertEqual(res2["seq"], 2)
            ctrl = json.loads(app.control_path.read_text(encoding="utf-8"))
            self.assertEqual(ctrl["action"], "fly")
            self.assertEqual((ctrl["alt"], ctrl["ias"], ctrl["hdg"]), (700.0, 44.0, 90.0))

    def test_targets_update_does_not_bump_seq(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = self._app(tmp)
            app.action({"action": "fly", "alt": 700})
            res = app.set_targets({"alt": 750, "ias": 47})
            self.assertTrue(res["ok"], res)
            ctrl = json.loads(app.control_path.read_text(encoding="utf-8"))
            self.assertEqual(ctrl["seq"], 1)             # новой команды не было
            self.assertEqual((ctrl["alt"], ctrl["ias"]), (750.0, 47.0))

    def test_route_parsing_from_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = self._app(tmp)
            res = app.action({"action": "route",
                              "route": "56.7447, 60.7412, 600, 46\n# комментарий\n56.7300 60.7000"})
            self.assertTrue(res["ok"], res)
            ctrl = json.loads(app.control_path.read_text(encoding="utf-8"))
            self.assertEqual(ctrl["route"], [[56.7447, 60.7412, 600.0, 46.0], [56.73, 60.70]])
            self.assertEqual(ctrl["action"], "route")
            bad = app.action({"action": "route", "route": "56.7447"})
            self.assertFalse(bad["ok"])
            self.assertIn("широта", bad["error"])
            empty = app.action({"action": "route", "route": "  \n "})
            self.assertFalse(empty["ok"])
            self.assertIn("пуст", empty["error"])

    def test_unknown_action_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = self._app(tmp)
            res = app.action({"action": "selfdestruct"})
            self.assertFalse(res["ok"])
            self.assertIn("selfdestruct", res["error"])

