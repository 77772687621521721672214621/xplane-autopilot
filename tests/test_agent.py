"""Тесты безопасности LLM-супервайзера, LiveParams и фонового контроллера (без torch)."""
import json
import os
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from autopilot.agent.supervisor import AgentController, AgentRunner, DEFAULT_MODEL, DEFAULT_URL, LLMClient, extract_json, run_cycle
from autopilot.agent.tools import AgentTools
from autopilot.rl.config import LIVE_PARAMS, REWARD_BOUNDS
from autopilot.rl.live import LiveParams
from autopilot.ui.runctl import RunManager

PARAMS = {"lr": 3e-4, "clip_coef": 0.2, "ent_coef": 0.005, "target_kl": 0.03, "vf_coef": 0.5,
          "advance_success": 0.85, "min_stage_steps": 3_000_000, "mix_current": 0.5,
          "eval_interval": 25, "save_interval": 20, "auto_curriculum": True}
REWARDS = {k: 1.0 for k in REWARD_BOUNDS}


def make_run(root: Path, name="r", with_values=True, status_time=None):
    d = root / name
    (d / "checkpoints").mkdir(parents=True)
    (d / "checkpoints" / "latest.pt").write_bytes(b"x")
    st = {"pid": os.getpid(), "state": "running", "step": 5_000_000, "total": 50_000_000, "stage": 2,
          "stage_start_step": 3_000_000, "update": 100, "time": status_time if status_time is not None else time.time()}
    if with_values:
        st.update(params=dict(PARAMS), reward_weights=dict(REWARDS))
    (d / "status.json").write_text(json.dumps(st))
    recs = [{"type": "train", "update": i, "stage": 2, "ep_return": 100.0, "success": 0.4, "entropy": 2.0,
             "approx_kl": 0.01, "value_loss": 1.0, "explained_var": 0.5, "lr": 3e-4} for i in range(20)]
    (d / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    return d


def commands(d: Path):
    p = d / "control.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def trainer_side(d: Path) -> LiveParams:
    """Проигрывает control.jsonl ровно так же, как это делает тренер."""
    lp = LiveParams(PARAMS, REWARDS)
    for c in commands(d):
        if c.get("cmd") in ("set", "reward"):
            lp.propose("param" if c["cmd"] == "set" else "reward", c["name"], c["value"],
                       source=c.get("source", "ui"), update=100)
    return lp


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.d = make_run(self.root)
        self.rm = RunManager(self.root)
        self.rm.select("r")
        self.now = [time.time()]
        self.tools = AgentTools(self.rm, cooldown_s=0, clock=lambda: self.now[0], authorized=True)

    def tearDown(self):
        self.tmp.cleanup()

    def assert_config_unchanged(self):
        lp = trainer_side(self.d)
        self.assertEqual(lp.params, PARAMS)
        self.assertEqual(lp.rewards, REWARDS)

    def test_large_changes_rejected_and_config_unchanged(self):
        for name, new in [("ent_coef", 0.05), ("clip_coef", 0.4), ("target_kl", 0.1)]:
            r = self.tools.call("set_param", {"name": name, "value": new}, reason="test")
            self.assertFalse(r["ok"], (name, r))
            self.assertIn("exceeds", r["error"])
        self.assertEqual(commands(self.d), [])
        self.assert_config_unchanged()

    def test_trainer_rejects_unsafe_change_even_if_control_file_is_forged(self):
        with open(self.d / "control.jsonl", "a") as f:
            for name, new in [("ent_coef", 0.05), ("clip_coef", 0.4), ("target_kl", 0.1), ("lr", float("nan"))]:
                f.write(json.dumps({"cmd": "set", "name": name, "value": new, "source": "agent"}).replace("NaN", "NaN") + "\n")
        self.assert_config_unchanged()

    def test_valid_change_applied_with_full_audit(self):
        r = self.tools.call("set_param", {"name": "ent_coef", "value": 0.01}, reason="entropy collapsing")
        self.assertTrue(r["ok"] and r["applied"], r)
        self.assertEqual((r["old"], r["proposed"], r["applied_value"]), (0.005, 0.01, 0.01))
        self.assertEqual(r["reason"], "entropy collapsing")
        cmd = commands(self.d)[0]
        self.assertEqual((cmd["cmd"], cmd["name"], cmd["source"]), ("set", "ent_coef", "agent"))
        self.assertEqual(trainer_side(self.d).params["ent_coef"], 0.01)
        logged = [json.loads(l) for l in (self.d / "agent.jsonl").read_text().splitlines()]
        self.assertTrue(any(x.get("old") == 0.005 and x.get("reason") == "entropy collapsing" for x in logged))

    def test_rejections_are_logged_too(self):
        self.tools.call("set_param", {"name": "ent_coef", "value": 0.05}, reason="x")
        last = json.loads((self.d / "agent.jsonl").read_text().splitlines()[-1])
        self.assertFalse(last["ok"]); self.assertIn("error", last)

    def test_invalid_values_and_names(self):
        bad = [("lr", float("nan")), ("lr", float("inf")), ("lr", "0.0003"), ("lr", True), ("lr", None), ("lr", [1]),
               ("gamma", 0.5), ("total_timesteps", 1), ("resume", "x"), (7, 1.0), ("ent_coef", -0.1), ("lr", 5.0),
               ("auto_curriculum", 1), ("eval_interval", 25.5)]
        for name, val in bad:
            r = self.tools.call("set_param", {"name": name, "value": val})
            self.assertFalse(r["ok"], (name, val, r))
        self.assertEqual(commands(self.d), [])
        self.assert_config_unchanged()

    def test_missing_current_values_reject(self):
        make_run(self.root, "blind", with_values=False)
        self.rm.select("blind")
        r = self.tools.call("set_param", {"name": "ent_coef", "value": 0.006})
        self.assertFalse(r["ok"]); self.assertIn("current parameter values", r["error"])
        self.assertEqual(commands(self.root / "blind"), [])

    def test_stale_status_rejected(self):
        self.now[0] += 10_000
        r = self.tools.call("set_param", {"name": "ent_coef", "value": 0.006})
        self.assertFalse(r["ok"]); self.assertIn("old", r["error"])

    def test_status_exposes_every_tunable_and_tolerates_null_stage(self):
        s = self.tools.call("get_status")["result"]
        self.assertEqual(set(s["params"]), set(LIVE_PARAMS))
        self.assertEqual(set(s["reward_weights"]), set(REWARD_BOUNDS))
        self.assertIn("vf_coef", s["params"])

        st = json.loads((self.d / "status.json").read_text())
        st["stage"] = None
        (self.d / "status.json").write_text(json.dumps(st))
        s2 = self.tools.call("get_status")["result"]
        self.assertEqual(s2["stage_name"], "Stabilization")

    def test_unsupported_operations_and_no_code_execution(self):
        for tool in ("rm_rf", "shell", "exec", "eval_python", "__class__", "set_param; ls"):
            self.assertFalse(self.tools.call(tool, {"cmd": "ls"})["ok"], tool)
        self.assertFalse(self.tools.call("stop")["ok"])
        self.assertFalse(self.tools.call("set_param", {"name": "lr", "value": 2e-4, "apply": False})["ok"])

    def test_per_update_spacing(self):
        self.assertTrue(self.tools.call("set_param", {"name": "lr", "value": 2e-4})["ok"])
        r = self.tools.call("set_param", {"name": "lr", "value": 1.5e-4})
        self.assertFalse(r["ok"]); self.assertIn("updates", r["error"])

    def test_cooldown(self):
        t = AgentTools(self.rm, cooldown_s=120, clock=lambda: self.now[0], authorized=True)
        self.assertTrue(t.call("set_param", {"name": "ent_coef", "value": 0.01})["ok"])
        self.now[0] += 10
        r = t.call("set_param", {"name": "clip_coef", "value": 0.25})
        self.assertFalse(r["ok"]); self.assertIn("cooldown", r["error"])

    def test_reward_weight_limits(self):
        self.assertFalse(self.tools.call("set_reward_weight", {"name": "w_alt", "value": 99})["ok"])
        self.assertFalse(self.tools.call("set_reward_weight", {"name": "w_alt", "value": 3.0})["ok"])
        self.assertTrue(self.tools.call("set_reward_weight", {"name": "w_alt", "value": 1.5})["ok"])
        self.assertEqual(commands(self.d)[-1]["cmd"], "reward")

    def test_rollback_only_existing_checkpoints(self):
        self.assertFalse(self.tools.call("rollback", {"name": "../../etc/passwd"})["ok"])
        self.assertFalse(self.tools.call("rollback", {"name": "best.pt"})["ok"])
        self.assertTrue(self.tools.call("rollback", {"name": "latest.pt"})["ok"])
        self.assertEqual(commands(self.d)[-1], {"cmd": "load", "name": "latest.pt"})

    def test_dry_run_is_default_and_changes_nothing(self):
        t = AgentTools(self.rm, cooldown_s=0, clock=lambda: self.now[0])
        r = t.call("set_param", {"name": "ent_coef", "value": 0.01}, apply=True)
        self.assertTrue(r["ok"] and not r["applied"] and r["mode"] == "dry-run")
        self.assertEqual(commands(self.d), [])
        self.assert_config_unchanged()
        r = self.tools.call("set_stage", {"stage": 3}, apply=False)
        self.assertTrue(r["ok"] and not r["applied"])
        self.assertEqual(commands(self.d), [])


class LiveParamsTests(unittest.TestCase):
    def test_human_edits_are_range_checked_only(self):
        lp = LiveParams(PARAMS, REWARDS)
        self.assertTrue(lp.propose("param", "ent_coef", 0.05, source="ui")["accepted"])
        self.assertFalse(lp.propose("param", "ent_coef", 0.5, source="ui")["accepted"])
        self.assertFalse(lp.propose("explode", "x", 1)["accepted"])

    def test_record_fields(self):
        lp = LiveParams(PARAMS, REWARDS)
        r = lp.propose("param", "clip_coef", 0.25, source="agent", update=7, reason="because")
        self.assertEqual((r["old"], r["proposed"], r["applied"], r["reason"], r["accepted"]), (0.2, 0.25, 0.25, "because", True))

    def test_agent_scale_from_zero_for_reward_and_param_and_cooldown(self):
        rewards = dict(REWARDS, w_vz=0.0)
        params = dict(PARAMS, ent_coef=0.0)
        lp = LiveParams(params, rewards)

        # Награда w_vz от 0: максимум 0.1 * (10 - 0) = 1.0, дальше x2.0 и пауза 5 апдейтов
        self.assertFalse(lp.propose("reward", "w_vz", 1.5, source="agent", update=10)["accepted"])
        ok1 = lp.propose("reward", "w_vz", 0.5, source="agent", update=10)
        self.assertTrue(ok1["accepted"] and ok1["applied"] == 0.5)
        self.assertFalse(lp.propose("reward", "w_vz", 0.6, source="agent", update=12)["accepted"])  # слишком рано (< 5 апдейтов)
        self.assertFalse(lp.propose("reward", "w_vz", 1.5, source="agent", update=20)["accepted"])  # > x2.0
        ok2 = lp.propose("reward", "w_vz", 1.0, source="agent", update=20)
        self.assertTrue(ok2["accepted"] and ok2["applied"] == 1.0)

        # Параметр ent_coef от 0: максимум 0.1 * (0.05 - 0) = 0.005
        self.assertFalse(lp.propose("param", "ent_coef", 0.01, source="agent", update=10)["accepted"])
        ok_ent = lp.propose("param", "ent_coef", 0.005, source="agent", update=10)
        self.assertTrue(ok_ent["accepted"] and ok_ent["applied"] == 0.005)


class ParseTests(unittest.TestCase):
    def test_extract_json(self):
        self.assertEqual(extract_json('<think>hmm</think>```json\n{"a": {"b": "x}\\"y"}}\n``` ok')["a"]["b"], 'x}"y')
        with self.assertRaises(ValueError):
            extract_json("no json here")


class FakeLLM(BaseHTTPRequestHandler):
    reply = ""

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        body = json.dumps({"choices": [{"message": {"content": FakeLLM.reply}}]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


class SupervisorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.d = make_run(self.root)
        self.rm = RunManager(self.root); self.rm.select("r")
        self.srv = HTTPServer(("127.0.0.1", 0), FakeLLM)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.llm = LLMClient(f"http://127.0.0.1:{self.srv.server_port}/v1", "fake", timeout=10)

    def tearDown(self):
        self.srv.shutdown(); self.srv.server_close(); self.tmp.cleanup()

    def test_dry_run_then_authorized_apply(self):
        FakeLLM.reply = '```json\n{"reasoning": "entropy low", "actions": [{"tool": "set_param", "args": {"name": "ent_coef", "value": 0.01}, "reason": "entropy collapse"}]}\n```'
        out = run_cycle(AgentTools(self.rm, cooldown_s=0), self.llm, apply=True)
        self.assertTrue(out["results"][0]["ok"] and not out["results"][0]["applied"])
        self.assertEqual(commands(self.d), [])
        self.assert_unchanged()
        run_cycle(AgentTools(self.rm, cooldown_s=0, authorized=True), self.llm, apply=True)
        self.assertEqual(trainer_side(self.d).params["ent_coef"], 0.01)

    def assert_unchanged(self):
        self.assertEqual(trainer_side(self.d).params, PARAMS)

    def test_garbage_and_hostile_replies_leave_config_unchanged(self):
        tools = AgentTools(self.rm, cooldown_s=0, authorized=True)
        FakeLLM.reply = "I think you should reduce learning rate."
        self.assertIn("error", run_cycle(tools, self.llm, apply=True))
        FakeLLM.reply = json.dumps({"reasoning": "x", "actions": [
            {"tool": "set_param", "args": {"name": "lr", "value": 100}},
            {"tool": "os_system", "args": {"cmd": "rm -rf /"}},
            {"tool": "set_param", "args": {"name": "ent_coef", "value": 0.05}}]})
        out = run_cycle(tools, self.llm, apply=True, max_actions=2)
        self.assertEqual([r["ok"] for r in out["results"]], [False, False])
        self.assertEqual(commands(self.d), [])
        self.assert_unchanged()

    def test_status_reward_terms_and_trend_fields(self):
        recs = []
        for i in range(15):
            recs.append({
                "type": "train", "update": i, "stage": 1, "ep_return": 10.0, "ep_length": 350.0 + i,
                "success": 0.5, "entropy": 1.8, "approx_kl": 0.01, "kl_early_stop": float(i % 2),
                "value_loss": 0.5, "explained_var": 0.7, "lr": 3e-4,
                "reward_terms": {"survive": 0.5, "vz_pen": -1.0 if i < 5 else -0.2},
            })
        recs.append({
            "type": "eval", "step": 1000, "update": 10, "stage": 1, "score": 0.8,
            "results": {"1": {"success": 0.8, "survival": 1.0, "alt_err_m": 12.5, "spd_err_ms": 1.2, "hdg_err_deg": 3.4}},
        })
        (self.d / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        tools = AgentTools(self.rm, cooldown_s=0)
        st = tools.call("get_status")["result"]
        self.assertAlmostEqual(st["reward_terms"]["survive"], 0.5)
        self.assertAlmostEqual(st["reward_terms"]["vz_pen"], -0.2)
        trend = tools.call("get_trend", {"n": 3})["result"]
        self.assertEqual(len(trend), 3)
        for row in trend:
            for k in ("ep_length", "kl_early_stop", "alt_err_m", "spd_err_ms", "hdg_err_deg"):
                self.assertIn(k, row)
        self.assertAlmostEqual(trend[-1]["alt_err_m"], 12.5)
        self.assertAlmostEqual(trend[-1]["spd_err_ms"], 1.2)
        self.assertAlmostEqual(trend[-1]["hdg_err_deg"], 3.4)

    def test_agent_controller_background_toggle_force_and_revert_with_gaps(self):
        self.assertIs(AgentRunner, AgentController)
        self.assertEqual(DEFAULT_URL, "http://127.0.0.1:11434/v1")
        self.assertEqual(DEFAULT_MODEL, "qwen2.5:7b-instruct")
        FakeLLM.reply = json.dumps({
            "reasoning": "raise ent_coef slightly",
            "actions": [{"tool": "set_param", "args": {"name": "ent_coef", "value": 0.01}, "reason": "low ent"}],
        })
        ctrl = AgentController(self.rm, interval=60.0, cooldown=0.0, apply=False, llm=self.llm)
        ctrl.start()
        try:
            deadline = time.time() + 5.0
            st = {}
            while time.time() < deadline:
                p = self.d / "agent_status.json"
                if p.exists():
                    try:
                        st = json.loads(p.read_text())
                    except json.JSONDecodeError:
                        st = {}
                    if st.get("cycle_count", 0) >= 1:
                        break
                time.sleep(0.02)
            self.assertGreaterEqual(st.get("cycle_count", 0), 1)
            self.assertEqual(st["mode"], "dry-run")
            self.assertEqual(commands(self.d), [])

            self.assertTrue(ctrl.toggle_apply())
            st = json.loads((self.d / "agent_status.json").read_text())
            self.assertEqual(st["mode"], "apply")

            ctrl.run_cycle()
            self.assertEqual(len(commands(self.d)), 1)
            self.assertEqual(commands(self.d)[0]["name"], "ent_coef")
            self.assertEqual(commands(self.d)[0]["value"], 0.01)

            self.assertFalse(ctrl.set_apply(False))
            self.assertEqual(ctrl.mode, "dry-run")
        finally:
            ctrl.stop()
        st_done = json.loads((self.d / "agent_status.json").read_text())
        self.assertFalse(st_done["running"])
        self.assertEqual(st_done["state"], "stopped")

        # Имитируем пустую и битую строки в changes.jsonl перед валидной правкой (индекс в файле = 3)
        raw_lines = [
            "",
            "{broken-json",
            json.dumps({"accepted": False, "kind": "param", "name": "ent_coef", "old": 0.005, "applied": None, "cmd": "set"}),
            json.dumps({"accepted": True, "kind": "reward", "name": "w_vz", "old": 1.2, "applied": 2.0, "cmd": "reward"}),
        ]
        (self.d / "changes.jsonl").write_text("\n".join(raw_lines) + "\n")
        with self.assertRaises(ValueError):
            ctrl.revert_change(2)
        rev = ctrl.revert_change(3, reason="undo w_vz bump")
        self.assertTrue(rev["ok"])
        self.assertEqual(rev["restored"], 1.2)
        rev_last = ctrl.revert_change(-1, reason="negative index")
        self.assertEqual(rev_last["restored"], 1.2)
        last_cmd = commands(self.d)[-1]
        self.assertEqual((last_cmd["cmd"], last_cmd["name"], last_cmd["value"], last_cmd["source"]), ("reward", "w_vz", 1.2, "ui"))

    def test_budget_tool_directive_chat_and_apply_suggestion(self):
        # ILS status uses ILS stage names & recent decisions memory
        st = json.loads((self.d / "status.json").read_text())
        st["task"] = "ils"
        st["stage"] = 4
        (self.d / "status.json").write_text(json.dumps(st))
        res_st = AgentTools(self.rm, cooldown_s=0).call("get_status")["result"]
        self.assertEqual(res_st["task"], "ils")
        self.assertEqual(res_st["stage_name"], "Flare & touchdown")

        # set_budget bounds + control command
        tools = AgentTools(self.rm, cooldown_s=0, authorized=True)
        self.assertFalse(tools.call("set_budget", {"total_timesteps": 100})["ok"])
        self.assertFalse(tools.call("set_budget", {"total_timesteps": True})["ok"])
        ok_b = tools.call("set_budget", {"total_timesteps": 1_000_000_000_000}, reason="1T steps")
        self.assertTrue(ok_b["ok"] and ok_b["applied"])
        self.assertEqual(commands(self.d)[-1]["cmd"], "budget")
        self.assertEqual(commands(self.d)[-1]["value"], 1_000_000_000_000)

        # Chat ask() + apply_suggested() in 1 click even while supervisor is dry-run
        ctrl = AgentController(self.rm, interval=60.0, cooldown=120.0, apply=False, llm=self.llm, directive="keep lr low")
        self.assertEqual(ctrl.directive, "keep lr low")
        FakeLLM.reply = json.dumps({
            "answer": "На этапе 4 всё стабильно, можно аккуратно снизить lr.",
            "suggested_actions": [{"tool": "set_param", "args": {"name": "lr", "value": 1.5e-4}, "reason": "smooth landing"}],
        })
        rep = ctrl.ask("Как дела?")
        self.assertIn("стабильно", rep["text"])
        self.assertEqual(rep["suggested_actions"][0]["tool"], "set_param")
        self.assertEqual(len(ctrl.read_chat()), 2)
        ap = ctrl.apply_suggested("set_param", {"name": "lr", "value": 1.5e-4}, reason="manual ok")
        self.assertTrue(ap["ok"] and ap["applied"])
        self.assertFalse(ctrl.apply)  # режим агента остался dry-run
        recent = AgentTools(self.rm).call("get_recent_decisions", {"n": 5})["result"]
        self.assertTrue(recent["agent_decisions"])
        ctrl.clear_chat()
        self.assertEqual(ctrl.read_chat(), [])


if __name__ == "__main__":
    unittest.main()
