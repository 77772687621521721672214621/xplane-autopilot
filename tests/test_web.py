"""Тесты HTTP/REST API веб-пульта, парсинга nvidia-smi и отката правок (без torch)."""
import json
import os
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from autopilot.ui.web import create_server, parse_nvidia_smi_csv


def _req(url: str, method: str = "GET", body=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        raw = resp.read().decode("utf-8")
        return resp.status, resp.headers.get("Content-Type", ""), raw


class WebControlPanelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.run_dir = self.root / "demo_run"
        (self.run_dir / "checkpoints").mkdir(parents=True)
        (self.run_dir / "checkpoints" / "latest.pt").write_bytes(b"ckpt")
        # Корневой чекпоинт и «лучшие из лучших» (best/) живут в project_root.
        (self.root / "stage_4_done.pt").write_bytes(b"root-ckpt")
        (self.root / "best").mkdir()
        (self.root / "best" / "goal_best_07156.pt").write_bytes(b"best-ckpt")
        (self.run_dir / "status.json").write_text(json.dumps({
            "pid": os.getpid(),
            "state": "running",
            "step": 65536,
            "total": 131072,
            "update": 1,
            "stage": 1,
            "sps": 50000.0,
            "time": time.time(),
            "params": {"lr": 3e-4, "ent_coef": 0.005, "clip_coef": 0.2, "target_kl": 0.03, "vf_coef": 0.5,
                       "advance_success": 0.85, "min_stage_steps": 3000000, "mix_current": 0.5,
                       "eval_interval": 25, "save_interval": 20, "auto_curriculum": True},
            "reward_weights": {"w_alt": 1.0, "w_vz": 1.2, "w_smooth": 0.15},
        }))
        (self.run_dir / "metrics.jsonl").write_text(json.dumps({
            "type": "train", "step": 65536, "update": 1, "stage": 1, "sps": 50000.0,
            "ep_return": float("nan"), "success": None, "entropy": 1.5, "approx_kl": 0.01,
            "value_loss": 0.2, "explained_var": 0.8, "reward_terms": {"survive": 0.5, "vz_pen": -0.05},
        }) + "\n")
        (self.run_dir / "train.log").write_text("[train] started\n[eval] step 65536 ok\n")
        # В начале файла оставляем пустую и битую строки, чтобы проверить согласованность индексов отката
        (self.run_dir / "changes.jsonl").write_text(
            "\n{corrupt-line\n" + json.dumps({
                "accepted": True, "kind": "reward", "name": "w_vz", "old": 1.2, "applied": 1.8, "cmd": "reward", "update": 1
            }) + "\n"
        )

        self.srv, self.hub = create_server(host="127.0.0.1", port=0, runs_dir=self.root, project_root=self.root)
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def tearDown(self):
        self.hub.stop_all()
        self.srv.shutdown()
        self.srv.server_close()
        self.tmp.cleanup()

    def test_nvidia_parser(self):
        sample_csv = "0, NVIDIA, Tesla P100-PCIE-12GB, 87, 4200, 12288, 61\n1, Tesla V100, [N/A], 0, 16384, [Not Supported]\n"
        gpus = parse_nvidia_smi_csv(sample_csv)
        self.assertEqual(len(gpus), 2)
        self.assertEqual(gpus[0]["name"], "NVIDIA, Tesla P100-PCIE-12GB")
        self.assertEqual(gpus[0]["mem_total_mb"], 12288.0)
        self.assertIsNone(gpus[1]["util_pct"])
        self.assertIsNone(gpus[1]["temp_c"])

    def test_get_endpoints_and_nan_sanitization(self):
        code, ctype, html = _req(self.base + "/")
        self.assertEqual(code, 200)
        self.assertIn("text/html", ctype)
        self.assertIn("AUTOPILOT C172", html)

        code, _, sys_raw = _req(self.base + "/api/system")
        self.assertEqual(code, 200)
        sys_data = json.loads(sys_raw)
        self.assertIn("gpu", sys_data)
        self.assertIn("w_vz", sys_data["reward_bounds"])
        self.assertEqual(sys_data["launch_presets"]["p100_turbo"]["num_envs"], 16384)

        code, _, gpu_raw = _req(self.base + "/api/gpu")
        self.assertEqual(code, 200)
        self.assertIn("gpus", json.loads(gpu_raw))

        _, _, runs_raw = _req(self.base + "/api/runs")
        runs = json.loads(runs_raw)["runs"]
        # В списке могут быть курируемые «лучшие из лучших» из best/, поэтому ищем по имени,
        # а не по позиции (порядок зависит от наличия best/*.pt в каталоге проекта).
        self.assertIn("demo_run", [r["name"] for r in runs])
        list_rm = self.hub._list_rm
        _, _, runs_raw2 = _req(self.base + "/api/runs")
        self.assertIn("demo_run", [r["name"] for r in json.loads(runs_raw2)["runs"]])
        self.assertIs(self.hub._list_rm, list_rm)

        _, _, st_raw = _req(self.base + "/api/run/demo_run/state")
        self.assertNotIn("NaN", st_raw)
        st = json.loads(st_raw)
        self.assertIn("gpu", st)
        self.assertIsNone(st["train"][0]["ep_return"])
        self.assertEqual(st["checkpoints"][0]["name"], "latest.pt")
        self.assertEqual(st["changes"][0]["index"], 2)

        _, _, log_raw = _req(self.base + "/api/run/demo_run/log?lines=1")
        self.assertEqual(json.loads(log_raw)["lines"], ["[eval] step 65536 ok"])

        _, _, fl_raw = _req(self.base + "/api/flight/status")
        fl = json.loads(fl_raw)
        self.assertTrue(fl["ok"])
        self.assertEqual(fl["checkpoints"][0]["label"], "demo_run/latest.pt")

    def test_control_endpoints(self):
        _, _, res = _req(self.base + "/api/run/demo_run/control", "POST", {"cmd": "set", "name": "lr", "value": 1e-4})
        self.assertTrue(json.loads(res)["ok"])
        _, _, res = _req(self.base + "/api/run/demo_run/control", "POST", {"cmd": "reward", "rewards": {"w_vz": 2.0, "w_smooth": 0.2}})
        self.assertTrue(json.loads(res)["ok"])
        _, _, res = _req(self.base + "/api/run/demo_run/control", "POST", {"cmd": "stage", "value": 2})
        self.assertTrue(json.loads(res)["ok"])
        _, _, res = _req(self.base + "/api/run/demo_run/control", "POST", {"cmd": "load", "name": "latest.pt"})
        self.assertTrue(json.loads(res)["ok"])
        cmds = [json.loads(l) for l in (self.run_dir / "control.jsonl").read_text().splitlines()]
        self.assertEqual([c["cmd"] for c in cmds], ["set", "reward", "reward", "stage", "load"])

        _, _, bud_res = _req(self.base + "/api/run/demo_run/control", "POST", {"cmd": "budget", "value": 1_000_000_000_000})
        self.assertTrue(json.loads(bud_res)["ok"])
        self.assertEqual(json.loads((self.run_dir / "control.jsonl").read_text().splitlines()[-1])["value"], 1_000_000_000_000)

    def test_error_paths_and_launch_guards(self):
        # Дублирующийся запуск на уже работающем прогоне -> 409
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            _req(self.base + "/api/run/launch", "POST", {"values": {"run_name": "demo_run"}})
        self.assertEqual(ctx.exception.code, 409)
        ctx.exception.close()

        # Старт с этапа 2 без allow_unvalidated_stage -> 400 ещё до запуска процесса
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            _req(self.base + "/api/run/launch", "POST", {"values": {"run_name": "new_bad_stage", "start_stage": 2}})
        self.assertEqual(ctx.exception.code, 400)
        ctx.exception.close()

        # Неизвестный прогон -> 404, выход за пределы каталога или невалидная команда -> 400
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            _req(self.base + "/api/run/missing_run/state")
        self.assertEqual(ctx.exception.code, 404)
        ctx.exception.close()

        with self.assertRaises(urllib.error.HTTPError) as ctx:
            _req(self.base + "/api/run/demo_run/control", "POST", {"cmd": "reward", "name": "w_vz", "value": 999.0})
        self.assertEqual(ctx.exception.code, 400)
        ctx.exception.close()

        with self.assertRaises(urllib.error.HTTPError) as ctx:
            _req(self.base + "/api/run/demo_run/control", "POST", {"cmd": "load", "name": "../secret.pt"})
        self.assertEqual(ctx.exception.code, 400)
        ctx.exception.close()

        with self.assertRaises(urllib.error.HTTPError) as ctx:
            _req(self.base + "/api/run/demo_run/control", "POST", {"cmd": "flight_test", "name": "latest.pt", "alt_delta": float("nan")})
        self.assertEqual(ctx.exception.code, 400)
        ctx.exception.close()

    def test_clean_tabs_and_checkpoint_listing(self):
        code, _, html = _req(self.base + "/")
        self.assertEqual(code, 200)
        # Пульт обучения больше не содержит вкладок полёта/X-Plane и бенчмарка: они
        # переехали в отдельный локальный пульт инференса (`autopilot infer --port 1489`).
        for label in ("Обучение", "Модели и загрузка", "Логи и Система"):
            self.assertIn(label, html)
        for gone in ("Полёт / X-Plane Bridge", "Тесты и Бенчмарк"):
            self.assertNotIn(gone, html)
        _, _, raw = _req(self.base + "/api/checkpoints")
        labels = [c["label"] for c in json.loads(raw)["checkpoints"]]
        self.assertEqual(labels[0], "demo_run/latest.pt")
        self.assertIn("stage_4_done.pt", labels)          # корневой чекпоинт проекта
        self.assertIn("best/goal_best_07156.pt", labels)  # «лучшие из лучших»

    def test_bridge_endpoints_with_fake_process(self):
        class _FakeProc:
            pid = 424242
            returncode = None
            def poll(self):
                return None
            def terminate(self):
                self.returncode = 0
            def wait(self, timeout=None):
                return 0

        with patch("autopilot.ui.web.subprocess.Popen", return_value=_FakeProc()) as popen:
            _, _, raw = _req(self.base + "/api/bridge/start", "POST", {
                "checkpoint": "demo_run/latest.pt", "transport": "xpc", "shadow": False,
                "no_safety": True, "ail_scale": 0.7, "port": 49000, "xpc_port": 49009,
                "alt": 1200, "ias": 55, "hdg": 90,
            })
            self.assertTrue(json.loads(raw)["ok"])
            cmd = popen.call_args[0][0]
            from autopilot.ui.runctl import python_executable
            self.assertEqual(cmd[0], python_executable())
            self.assertIn("--control", cmd)
            self.assertIn("--no-safety", cmd)
            self.assertIn("0.700", cmd)
            _, _, st_raw = _req(self.base + "/api/bridge/status")
            st = json.loads(st_raw)
            self.assertTrue(st["running"])
            self.assertEqual(st["pid"], 424242)
            _, _, tgt_raw = _req(self.base + "/api/bridge/targets", "POST", {"alt": 1100, "ias": None, "hdg": 45})
            self.assertEqual(json.loads(tgt_raw)["targets"]["alt"], 1100.0)
            control_path = Path(self.hub.bridge.control_path)
            self.assertEqual(json.loads(control_path.read_text())["hdg"], 45.0)
            _, _, stop_raw = _req(self.base + "/api/bridge/stop", "POST", {})
            self.assertTrue(json.loads(stop_raw)["ok"])
            self.assertFalse(json.loads(_req(self.base + "/api/bridge/status")[2])["running"])

            # Режим Mission+ILS запускает `autopilot mission --xplane` с записью JSONL.
            popen.reset_mock()
            _, _, raw = _req(self.base + "/api/bridge/start", "POST", {
                "mode": "mission", "checkpoint": "demo_run/latest.pt",
                "ils_checkpoint": "demo_run/latest.pt", "shadow": True,
            })
            self.assertTrue(json.loads(raw)["ok"])
            cmd = popen.call_args[0][0]
            self.assertIn("mission", cmd)
            self.assertIn("--xplane", cmd)
            self.assertIn("--ils-checkpoint", cmd)
            self.assertIn("--record", cmd)
            _req(self.base + "/api/bridge/stop", "POST", {})

        with self.assertRaises(urllib.error.HTTPError) as ctx:
            _req(self.base + "/api/bridge/start", "POST", {"checkpoint": "missing.pt"})
        self.assertEqual(ctx.exception.code, 404)
        ctx.exception.close()

    def test_quick_eval_endpoint(self):
        from unittest.mock import patch
        fake_traj = {
            "goal": {"alt_delta_m": 60.0, "spd_delta_ms": 0.0, "hdg_delta_deg": 0.0, "perturbed": False},
            "target_h_m": 1060.0, "target_ias_ms": 55.0, "target_hdg_deg": 0.0,
            "dt_s": 0.04, "steps": 4, "terminated": False, "truncated": True, "success": True,
            "final_alt_err_m": 1.0, "final_spd_err_ms": 0.2, "final_hdg_err_deg": 0.3,
            "metrics": {"alt_hold_rmse_m": 0.8, "max_roll_deg": 12.0, "overshoot_m": 2.0},
            "series": {"t_s": [0, 1, 2, 3], "h_m": [1000, 1030, 1055, 1061], "ias_ms": [55] * 4,
                       "phi_deg": [0, 5, 10, 2], "theta_deg": [1, 2, 1, 0]},
        }

        class _Proc:
            returncode = 0
            stdout = json.dumps(fake_traj)
            stderr = ""

        with patch("autopilot.ui.web.subprocess.run", return_value=_Proc()):
            _, _, raw = _req(self.base + "/api/quick_eval", "POST", {
                "checkpoint": "demo_run/latest.pt", "alt_delta": 60.0, "spd_delta": 0.0, "hdg_delta": 0.0,
            })
            self.assertTrue(json.loads(raw)["ok"])
            deadline = time.time() + 3.0
            job = None
            while time.time() < deadline:
                job = json.loads(_req(self.base + "/api/quick_eval")[2])["job"]
                if job and not job.get("running"):
                    break
                time.sleep(0.02)
            self.assertIsNotNone(job)
            self.assertTrue(job["trajectory"]["success"])
            self.assertEqual(job["trajectory"]["metrics"]["max_roll_deg"], 12.0)

    def test_flight_test_trajectory_job_endpoint(self):
        from unittest.mock import patch
        fake_traj = {
            "goal": {"alt_delta_m": 0.0, "spd_delta_ms": 0.0, "hdg_delta_deg": 0.0, "perturbed": False},
            "target_h_m": 1000.0, "target_ias_ms": 55.0, "target_hdg_deg": 0.0,
            "dt_s": 0.04, "steps": 2, "terminated": False, "truncated": True, "success": True,
            "final_alt_err_m": 1.2, "final_spd_err_ms": 0.3, "final_hdg_err_deg": 0.5,
            "series": {"t_s": [0.0, 0.04], "h_m": [1000.0, 1000.1], "ias_ms": [55.0, 55.1],
                       "vz_ms": [0.0, 0.1], "phi_deg": [0.0, 0.2], "theta_deg": [0.7, 0.8],
                       "elev": [0.0, 0.0], "ail": [0.0, 0.0], "rud": [0.0, 0.0], "thr": [0.5, 0.5]},
        }

        class _Proc:
            returncode = 0
            stdout = json.dumps(fake_traj)
            stderr = ""

        with patch("autopilot.ui.web.subprocess.run", return_value=_Proc()):
            _, _, raw = _req(self.base + "/api/run/demo_run/control", "POST", {
                "cmd": "flight_test", "name": "latest.pt", "alt_delta": 0.0, "spd_delta": 0.0, "hdg_delta": 0.0,
            })
            self.assertTrue(json.loads(raw)["ok"])
            deadline = time.time() + 3.0
            fj = None
            while time.time() < deadline:
                _, _, st_raw = _req(self.base + "/api/run/demo_run/state")
                fj = json.loads(st_raw).get("flight_job")
                if fj and not fj.get("running"):
                    break
                time.sleep(0.02)
            self.assertIsNotNone(fj)
            self.assertEqual(fj["returncode"], 0)
            self.assertTrue(fj["trajectory"]["success"])

class GpuPollerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_gpu_background_poller_moving_average_nonblocking(self):
        from unittest.mock import patch
        from autopilot.ui.web import WebHub

        samples = [
            {"available": True, "error": None, "gpus": [{"index": 0, "name": "Tesla P100", "util_pct": 10.0, "mem_used_mb": 500.0, "mem_total_mb": 12288.0, "temp_c": 40.0}]},
            {"available": True, "error": None, "gpus": [{"index": 0, "name": "Tesla P100", "util_pct": 90.0, "mem_used_mb": 500.0, "mem_total_mb": 12288.0, "temp_c": 45.0}]},
            {"available": True, "error": None, "gpus": [{"index": 0, "name": "Tesla P100", "util_pct": 80.0, "mem_used_mb": 500.0, "mem_total_mb": 12288.0, "temp_c": 46.0}]},
        ]
        idx = 0

        def _fake_smi(*_a, **_kw):
            nonlocal idx
            val = samples[min(idx, len(samples) - 1)]
            idx += 1
            return val

        # Глушим _gpu_loop ДО старта WebHub, чтобы фоновый поток не соревновался с явными вызовами _poll_gpu_once
        with patch.object(WebHub, "_gpu_loop", lambda self: None):
            hub = WebHub(runs_dir=self.root, gpu_poll_interval=60.0, gpu_smooth_window=3)
            try:
                hub._gpu_thread.join(timeout=1.0)
                with patch("autopilot.ui.web.query_nvidia_smi", side_effect=_fake_smi):
                    s1 = hub._poll_gpu_once()
                    s2 = hub._poll_gpu_once()
                    s3 = hub._poll_gpu_once()
                    self.assertEqual(s1["gpus"][0]["util_avg_pct"], 10.0)
                    self.assertEqual(s2["gpus"][0]["util_avg_pct"], 50.0)
                    self.assertEqual(s3["gpus"][0]["util_avg_pct"], 60.0)
                    before = idx
                    cached = hub.gpu_snapshot()
                    self.assertEqual(idx, before)
                    self.assertEqual(cached["gpus"][0]["util_avg_pct"], 60.0)
            finally:
                hub.stop_all()

    def test_create_server_forwards_gpu_poller_options(self):
        from unittest.mock import patch
        first_poll = threading.Event()

        def _fake_smi(*_a, **_kw):
            first_poll.set()
            return {"available": True, "error": None, "gpus": [{"index": 0, "name": "Tesla P100", "util_pct": 75.0, "mem_used_mb": 100.0, "mem_total_mb": 12288.0, "temp_c": 40.0}]}

        with patch("autopilot.ui.web.query_nvidia_smi", side_effect=_fake_smi):
            srv, hub = create_server(
                host="127.0.0.1",
                port=0,
                runs_dir=self.root,
                gpu_poll_interval=0.5,
                gpu_smooth_window=4,
            )
            try:
                self.assertEqual(hub._gpu_poll_interval, 0.5)
                self.assertEqual(hub._gpu_smooth_window, 4)
                self.assertTrue(first_poll.wait(timeout=2.0))
                snap = hub.gpu_snapshot()
                self.assertEqual(snap["gpus"][0]["util_avg_pct"], 75.0)
            finally:
                hub.stop_all()
                srv.server_close()

    def test_web_cli_parses_gpu_poller_flags(self):
        from unittest.mock import patch
        from autopilot.ui import web as web_mod

        captured = {}

        class _FakeSrv:
            server_address = ("127.0.0.1", 1488)
            def serve_forever(self):
                raise KeyboardInterrupt()
            def server_close(self):
                captured["closed"] = True

        class _FakeHub:
            runs_dir = self.root
            def stop_all(self):
                captured["stopped"] = True

        def _fake_create(**kw):
            captured.update(kw)
            return _FakeSrv(), _FakeHub()

        with patch.object(web_mod, "create_server", side_effect=_fake_create):
            web_mod.main(["--port", "1488", "--gpu-poll-interval", "2.5", "--gpu-smooth-window", "4"])
        self.assertEqual(captured["gpu_poll_interval"], 2.5)
        self.assertEqual(captured["gpu_smooth_window"], 4)
        self.assertTrue(captured.get("stopped") and captured.get("closed"))


class ForecastRewardsTests(unittest.TestCase):
    def test_over_penalized_regression_rebalances_instead_of_escalating(self):
        from autopilot.rl.forecast import forecast_rewards

        weights = {
            "w_alt": 1.0, "w_spd": 0.5, "w_hdg": 2.5, "w_progress": 8.0, "w_goal_bonus": 1.2,
            "w_beta": 10.0, "w_rud": 2.0, "w_cross": 2.5, "w_roll_rate": 3.0, "w_smooth": 1.5,
            "w_success_bonus": 120.0, "survival_bonus": 0.25,
        }
        trains = [{
            "reward_terms": {
                "survive": 0.25, "track": -3.5, "progress": 0.02, "goal_bonus": 0.16,
                "sideslip": -0.5, "rudder": -1.0, "cross": -0.5, "roll_rate": -0.68, "smooth": -0.8,
            },
            "ep_length": 135.0, "alt_err_m": 29.0, "spd_err_ms": 5.7, "hdg_err_deg": 42.0,
        } for _ in range(30)]
        evals = [
            {"score": 0.597, "results": {"1": {"success": 0.7, "survival": 1.0}}},
            {"score": 0.434, "results": {"1": {"success": 0.6, "survival": 0.9}, "5": {"success": 0.06, "survival": 0.55}}},
        ]
        changes = [{"accepted": True, "kind": "reward", "name": "w_beta", "old": 5.0, "applied": 10.0}]

        res = forecast_rewards("stage5_test", weights, trains, evals, changes)
        fc = res["forecast"]
        self.assertTrue(fc["over_penalized"])
        self.assertTrue(fc["regression_detected"])
        self.assertGreater(fc["predicted_net_step_reward"], fc["net_step_reward"])

        by_name = {s["name"]: s for s in res["suggestions"]}
        self.assertIn("survival_bonus", by_name)
        self.assertGreater(by_name["survival_bonus"]["suggested"], weights["survival_bonus"])
        for s in res["suggestions"]:
            if s["name"] != "survival_bonus":
                self.assertLess(s["suggested"], s["current"])

    def test_axis_specific_and_weight_invariant(self):
        from autopilot.rl.forecast import forecast_rewards

        weights = {
            "w_alt": 1.0, "w_spd": 0.5, "w_hdg": 2.0, "w_progress": 10.0, "w_goal_bonus": 1.0,
            "w_beta": 8.0, "w_rud": 1.0, "w_cross": 1.0, "w_roll_rate": 1.0, "w_smooth": 0.5,
            "w_success_bonus": 100.0, "survival_bonus": 0.3,
        }
        # При w_beta=8.0 взвешенный sideslip=-0.04 означает raw_beta2=0.005 — ниже порога 0.0049? (0.04/8=0.005 > 0.0049, возьмём -0.02 -> 0.0025)
        trains = [{
            "reward_terms": {
                "survive": 0.3, "track": -0.6, "progress": 0.15, "goal_bonus": 0.4,
                "sideslip": -0.02, "rudder": -0.004, "cross": -0.004, "roll_rate": -0.01, "smooth": -0.01,
            },
            "ep_length": 500.0, "alt_err_m": 25.0, "spd_err_ms": 1.5, "hdg_err_deg": 3.0,
        } for _ in range(20)]
        evals = [{"score": 0.68, "results": {
            "1": {"success": 0.72, "survival": 1.0, "alt_err_m": 22.0, "spd_err_ms": 1.4, "hdg_err_deg": 3.1},
        }}]

        res = forecast_rewards("axis_test", weights, trains, evals)
        by_name = {s["name"]: s for s in res["suggestions"]}
        self.assertIn("w_alt", by_name)
        self.assertGreater(by_name["w_alt"]["suggested"], weights["w_alt"])
        self.assertNotIn("w_spd", by_name)
        self.assertNotIn("w_hdg", by_name)
        self.assertNotIn("w_beta", by_name)

    def test_reward_suggestions_http_endpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rd = root / "demo_run"
            rd.mkdir(parents=True)
            (rd / "status.json").write_text(json.dumps({
                "state": "stopped", "step": 100, "total": 1000,
                "reward_weights": {"w_alt": 1.0, "w_spd": 0.5, "w_hdg": 2.0, "survival_bonus": 0.3},
            }), encoding="utf-8")
            (rd / "metrics.jsonl").write_text(json.dumps({
                "type": "train", "step": 100, "update": 1,
                "reward_terms": {"survive": 0.3, "track": -0.4, "progress": 0.1},
                "ep_length": 400.0, "alt_err_m": 5.0, "spd_err_ms": 1.0, "hdg_err_deg": 2.0,
            }) + "\n", encoding="utf-8")
            srv, hub = create_server(host="127.0.0.1", port=0, runs_dir=root, gpu_poll_interval=60.0)
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{srv.server_port}"
                code, _, raw = _req(base + "/api/run/demo_run/reward_suggestions")
                self.assertEqual(code, 200)
                data = json.loads(raw)
                self.assertEqual(data["run"], "demo_run")
                self.assertIn("forecast", data)
                self.assertIn("net_step_reward", data["forecast"])
            finally:
                hub.stop_all()
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
