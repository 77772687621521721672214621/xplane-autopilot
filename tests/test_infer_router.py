"""tests/test_infer_router.py — «роутер» моделей пульта `autopilot infer` (:1489).

Проверяем: список моделей = ровно финальная тройка из `models/` (без мусора из `best/`,
`checkpoints/`, `runs/`), канонические модели подставляются по умолчанию и в
командной строке, режим без нужной модели отклоняется с понятной ошибкой, а курс и
высота ВПП уходят в X-Plane не только во взлёте, но и в миссии (`control`/`shadow`).
"""

from __future__ import annotations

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

    def test_default_mode_goes_to_bridge_with_cruise(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(infer.subprocess, "Popen", _FakeProc):
            app = self._app(tmp)
            res = app.start({"alt": 1000, "ias": 55, "hdg": 67})
            self.assertTrue(res["ok"], res)
            self.assertIn(" bridge ", f" {app.cmd} ")
            self.assertIn("--checkpoint models/cruise.pt", app.cmd)
            self.assertNotIn("--ils-checkpoint", app.cmd)
            self.assertIn("--control", app.cmd)

    def test_takeoff_passes_all_three_models_and_rwy_geometry(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(infer.subprocess, "Popen", _FakeProc):
            app = self._app(tmp)
            res = app.start({"mode": "takeoff", "rwy_hdg": 265, "rwy_elev": 12})
            self.assertTrue(res["ok"], res)
            self.assertIn(" mission ", f" {app.cmd} ")
            self.assertIn("--goal-checkpoint models/cruise.pt", app.cmd)
            self.assertIn("--ils-checkpoint models/ils_landing.pt", app.cmd)
            self.assertIn("--takeoff-checkpoint models/takeoff.pt", app.cmd)
            self.assertIn("--rwy-hdg 265.0", app.cmd)
            self.assertIn("--rwy-elev 12.0", app.cmd)
            self.assertIn("--xplane", app.cmd)
            self.assertIn("--control", app.cmd)
            self.assertNotIn("--dist", app.cmd)

    def test_xplane_mission_gets_rwy_axis_and_no_sim_scenario(self):
        """Регрессия: в `control`/`shadow` ось ILS и порог раньше оставались 0° / 0 м."""
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(infer.subprocess, "Popen", _FakeProc):
            app = self._app(tmp)
            res = app.start({"mode": "control", "rwy_hdg": 90, "rwy_elev": 12,
                             "dist": 4800, "lat": 220, "crosswind": 3})
            self.assertTrue(res["ok"], res)
            self.assertIn("--rwy-hdg 90.0", app.cmd)
            self.assertIn("--rwy-elev 12.0", app.cmd)
            self.assertNotIn("--dist", app.cmd)
            self.assertNotIn("--crosswind", app.cmd)
            self.assertNotIn("--takeoff-checkpoint", app.cmd)

    def test_sim_mode_uses_scenario_not_xplane(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(infer.subprocess, "Popen", _FakeProc):
            app = self._app(tmp)
            res = app.start({"mode": "sim", "dist": 4800, "lat": 220, "hdg": -25, "crosswind": 3})
            self.assertTrue(res["ok"], res)
            self.assertNotIn("--xplane", app.cmd)
            self.assertIn("--dist 4800.0", app.cmd)
            self.assertIn("--lat 220.0", app.cmd)
            self.assertIn("--hdg -25.0", app.cmd)
            self.assertIn("--crosswind 3.0", app.cmd)
            self.assertNotIn("--rwy-hdg", app.cmd)

    def test_missing_model_for_mode_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(infer.subprocess, "Popen", _FakeProc):
            app = self._app(tmp, roles=("goal",))
            res = app.start({"mode": "control"})
            self.assertFalse(res["ok"])
            self.assertIn("models/ils_landing.pt", res["error"])
            res = app.start({"mode": "takeoff"})
            self.assertFalse(res["ok"])
            self.assertIn("models/ils_landing.pt", res["error"])
            self.assertIn("models/takeoff.pt", res["error"])
            # без единой модели не запустится даже полёт по задатчикам
        with tempfile.TemporaryDirectory() as empty, \
                mock.patch.object(infer.subprocess, "Popen", _FakeProc):
            res = infer.InferApp(Path(empty)).start({"mode": "goal_control"})
            self.assertFalse(res["ok"])
            self.assertIn("models/cruise.pt", res["error"])

    def test_status_reports_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = self._app(tmp)
            st = app.status()
            self.assertFalse(st["running"])
            self.assertEqual(st["defaults"]["goal"], "models/cruise.pt")
            self.assertEqual(st["checkpoints"]["takeoff"], ["models/takeoff.pt"])


if __name__ == "__main__":
    unittest.main()
