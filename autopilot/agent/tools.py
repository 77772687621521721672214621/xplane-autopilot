"""
tools.py
========
Единственный интерфейс взаимодействия локальной LLM с обучением.

Каждый вызов инструмента:
* проверяет аргументы по жёстким коридорам (`PARAM_BOUNDS`, `REWARD_BOUNDS`);
* ограничивает шаг изменения (`MAX_RATIO`, `REWARD_MAX_RATIO`);
* ограничивает частоту мутаций (`cooldown_s` и пауза между правками одного параметра);
* пишет полный аудит-след в `<run>/agent.jsonl`.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..rl.config import (LIVE_PARAMS, MAX_RATIO, PARAM_BOUNDS, REWARD_BOUNDS, REWARD_MAX_RATIO, STAGES, stages_for_task)
from ..rl.live import LiveParams
from ..ui.runctl import RunManager

STATUS_MAX_AGE_S = 900.0      # не принимаем решения по устаревшему status.json старше 15 мин
MAX_BUDGET_STEPS = 10_000_000_000_000


class ToolError(Exception):
    """Исключение отклонённого вызова; сообщение передаётся обратно в лог и промпт LLM."""


def _mean(xs: List[float]) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    v = sum(xs) / len(xs)
    return round(v, 5) if isinstance(v, float) else v


class AgentTools:
    def __init__(self, rm: RunManager, allow_stop: bool = False, cooldown_s: float = 120.0,
                 clock: Callable[[], float] = time.time, authorized: bool = False) -> None:
        self.rm = rm
        self.allow_stop = allow_stop
        self.cooldown_s = cooldown_s
        self.clock = clock
        self.authorized = authorized          # явное разрешение на apply; без него любой вызов остаётся dry-run
        self._last_mutation = -1e18
        self._last_change_update: Dict[str, int] = {}

    # Каталог инструментов (подставляется в системный промпт модели)
    SPEC = {
        "get_status": "() -> task (goal|ils), run state, step, total, remaining_steps, stage, best_score, speed, CURRENT VALUES of all tunable parameters, reward weights, 10-update mean reward_terms, recent_events, last_eval",
        "get_trend": "(n:int=15) -> last n training records (return, ep_length, success, alt_err_m, spd_err_ms, hdg_err_deg, entropy, approx_kl, kl_early_stop, value_loss, explained_var, clipfrac, grad_norm)",
        "get_recent_decisions": "(n:int=6) -> last n agent decisions and accepted parameter changes (helps avoid repeating or undoing recent tweaks)",
        "list_checkpoints": "() -> names of checkpoint files you may roll back to",
        "set_param": "(name, value) -> live hyper-parameter (every call should carry a short 'reason'); allowed: " + ", ".join(
            f"{k} in [{lo:g},{hi:g}]" for k, (lo, hi) in PARAM_BOUNDS.items()) + ", auto_curriculum (bool)",
        "set_reward_weight": "(name, value) -> reward weight; allowed: " + ", ".join(
            f"{k} in [{lo:g},{hi:g}]" for k, (lo, hi) in REWARD_BOUNDS.items()),
        "set_stage": "(stage:int 1-5) -> move the curriculum",
        "set_budget": "(total_timesteps:int) -> raise/adjust training step budget [1_000_000 .. 10_000_000_000_000] live without restarting",
        "rollback": "(name) -> reload network+optimizer from a checkpoint of this run (counters are kept)",
        "pause": "() -> pause training", "resume": "() -> resume training",
        "evaluate_now": "() -> run the evaluation suites at the next update", "save_checkpoint": "() -> save latest.pt",
        "stop": "() -> graceful stop (only when the operator enabled it)",
        "no_op": "() -> do nothing this cycle (the right choice most of the time)",
    }

    READ_ONLY = {"get_status", "get_trend", "get_recent_decisions", "list_checkpoints", "no_op"}

    def call(self, tool: str, args: Optional[Dict[str, Any]] = None, apply: bool = True,
             reason: str = "") -> Dict[str, Any]:
        """Валидирует и при apply=True/authorized=True применяет вызов инструмента с записью в agent.jsonl."""
        args = dict(args or {})
        t0 = self.clock()
        apply = bool(apply and self.authorized)
        self._reason = str(reason)[:300]
        record: Dict[str, Any] = {"time": t0, "tool": tool, "args": args, "applied": False, "reason": self._reason,
                                  "mode": "apply" if apply else "dry-run"}
        try:
            fn = getattr(self, f"t_{tool}", None)
            if fn is None or tool not in self.SPEC:
                raise ToolError(f"unknown tool {tool!r}; available: {sorted(self.SPEC)}")
            if tool not in self.READ_ONLY:
                if self.rm.selected is None or not self.rm.is_running():
                    raise ToolError("no running trainer")
                wait = self.cooldown_s - (t0 - self._last_mutation)
                if apply and wait > 0:
                    raise ToolError(f"cooldown: wait {wait:.0f}s before the next change")
            result = fn(apply=apply, **args)
            if apply and tool not in self.READ_ONLY:
                self._last_mutation = t0
                record["applied"] = True
            record.update(ok=True, result=result)
        except ToolError as exc:
            record.update(ok=False, error=str(exc))
        except (TypeError, ValueError, KeyError) as exc:
            record.update(ok=False, error=f"bad arguments: {exc}")
        if isinstance(record.get("result"), dict) and "old" in record["result"]:
            record.update(old=record["result"]["old"], proposed=record["result"]["proposed"],
                          applied_value=record["result"]["applied"])
        self._audit(record)
        return record

    def _audit(self, record: Dict[str, Any]) -> None:
        d = self.rm.run_dir()
        if d is not None and d.exists():
            payload = (json.dumps(record, default=str) + "\n").encode("utf-8")
            with open(d / "agent.jsonl", "ab") as f:
                f.write(payload)

    @staticmethod
    def _read_jsonl_tail(path: Path, limit: int = 10) -> List[Dict[str, Any]]:
        if not path.exists():
            return []
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return []
        out: List[Dict[str, Any]] = []
        for line in lines[-max(1, limit * 4):]:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                out.append(rec)
        return out[-limit:]

    # Инструменты только для чтения
    def t_no_op(self, apply: bool = True) -> str:
        return "ok"

    def t_get_status(self, apply: bool = True) -> Dict[str, Any]:
        self.rm.refresh()
        d = self.rm.data
        st = d.status
        last = d.train[-10:]
        rt_keys = list(dict.fromkeys(
            k for r in last if isinstance(r.get("reward_terms"), dict) for k in r["reward_terms"]
        ))
        reward_terms = {
            k: _mean([
                r["reward_terms"][k] for r in last
                if isinstance(r.get("reward_terms"), dict) and isinstance(r["reward_terms"].get(k), (int, float))
            ])
            for k in rt_keys
        }
        task = str(st.get("task") or "goal").strip().lower() if st else "goal"
        task_stages = stages_for_task(task)
        raw_stage = st.get("stage", 1) if st else None
        stage_idx = max(1, min(len(task_stages), int(raw_stage or 1))) if st else None
        step_now = st.get("step") if st else None
        total_now = st.get("total") if st else None
        rem_steps = (
            max(0, int(total_now) - int(step_now))
            if isinstance(step_now, (int, float)) and isinstance(total_now, (int, float)) else None
        )
        out: Dict[str, Any] = {
            "task": task,
            "state": self.rm.state(), "step": step_now, "total": total_now, "remaining_steps": rem_steps,
            "stage": st.get("stage"), "best_score": st.get("best_score"),
            "stage_name": task_stages[stage_idx - 1][0] if stage_idx is not None else None,
            "steps_in_stage": ((step_now or 0) - (st.get("stage_start_step") or 0)) if st else None,
            "auto_curriculum": st.get("auto_curriculum"), "mix_current": st.get("mix_current"),
            "sps": st.get("sps"),
            "recent": {
                "ep_return": _mean([r.get("ep_return") for r in last]),
                "ep_length": _mean([r.get("ep_length") for r in last]),
                "success": _mean([r.get("success") for r in last]),
                "alt_err_m": _mean([r.get("alt_err_m") for r in last]),
                "spd_err_ms": _mean([r.get("spd_err_ms") for r in last]),
                "hdg_err_deg": _mean([r.get("hdg_err_deg") for r in last]),
                "entropy": _mean([r.get("entropy") for r in last]),
                "approx_kl": _mean([r.get("approx_kl") for r in last]),
                "value_loss": _mean([r.get("value_loss") for r in last]),
                "explained_var": _mean([r.get("explained_var") for r in last]),
                "lr": last[-1].get("lr") if last else None,
            },
            "reward_terms": reward_terms,
            "params": st.get("params"),
            "reward_weights": st.get("reward_weights"),
            "recent_events": [
                {"step": e.get("step"), "msg": e.get("msg")} for e in (d.events or [])[-8:]
            ],
            "status_age_s": round(self.clock() - float(st.get("time", 0)), 1) if st else None,
        }
        if d.evals:
            ev = d.evals[-1]
            res = ev.get("results") or {}
            out["last_eval"] = {
                "step": ev.get("step"),
                "score": ev.get("score"),
                "per_stage_success": {
                    k: round(float(v.get("success", 0.0)), 3) for k, v in res.items() if isinstance(v, dict)
                },
            }
        return out

    def _eval_errors_at(self, update: Any, stage: Any) -> Dict[str, Optional[float]]:
        """Запасной источник ошибок из ближайшего eval, если их нет в train-запих."""
        evals = self.rm.data.evals
        if not evals:
            return {}
        chosen = None
        for ev in evals:
            if update is None or ev.get("update", 0) <= update:
                chosen = ev
        if chosen is None:
            return {}
        res = chosen.get("results") or {}
        st_res = res.get(str(stage)) or res.get(str(chosen.get("stage"))) or (next(iter(res.values())) if res else None)
        if not isinstance(st_res, dict):
            return {}
        return {k: st_res.get(k) for k in ("alt_err_m", "spd_err_ms", "hdg_err_deg")}

    def t_get_trend(self, n: int = 15, apply: bool = True) -> List[Dict[str, Any]]:
        self.rm.refresh()
        n = max(1, min(40, int(n)))
        keys = (
            "update", "stage", "ep_return", "ep_length", "success",
            "alt_err_m", "spd_err_ms", "hdg_err_deg",
            "entropy", "approx_kl", "kl_early_stop", "value_loss", "explained_var",
            "pg_loss", "clipfrac", "grad_norm", "ret_std", "episodes",
        )
        rows: List[Dict[str, Any]] = []
        for r in self.rm.data.train[-n:]:
            eval_fb = self._eval_errors_at(r.get("update"), r.get("stage"))
            row: Dict[str, Any] = {}
            for k in keys:
                val = r.get(k)
                if val is None and k in eval_fb:
                    val = eval_fb[k]
                row[k] = round(val, 4) if isinstance(val, float) else val
            rows.append(row)
        return rows

    def t_get_recent_decisions(self, n: int = 6, apply: bool = True) -> Dict[str, Any]:
        """Возвращает последние решения супервайзера и принятые правки параметров для памяти между циклами."""
        d = self.rm.run_dir()
        n = max(1, min(20, int(n)))
        if d is None or not d.exists():
            return {"agent_decisions": [], "applied_changes": []}
        ag_raw = self._read_jsonl_tail(d / "agent.jsonl", limit=n * 4)
        decisions: List[Dict[str, Any]] = []
        for r in ag_raw:
            tool = r.get("tool")
            if tool in ("get_status", "get_trend", "get_recent_decisions", "list_checkpoints"):
                continue
            item: Dict[str, Any] = {
                "time": r.get("time"),
                "tool": tool,
                "mode": r.get("mode"),
                "ok": r.get("ok"),
                "applied": r.get("applied"),
            }
            if r.get("reasoning"):
                item["reasoning"] = r.get("reasoning")
            if r.get("args"):
                item["args"] = r.get("args")
            if r.get("reason"):
                item["reason"] = r.get("reason")
            if r.get("error"):
                item["error"] = r.get("error")
            decisions.append(item)
        chg_raw = self._read_jsonl_tail(d / "changes.jsonl", limit=n * 2)
        changes = [
            {
                "update": c.get("update"),
                "step": c.get("step"),
                "name": c.get("name"),
                "old": c.get("old"),
                "applied": c.get("applied"),
                "source": c.get("source"),
                "accepted": c.get("accepted"),
                "reason": c.get("reason"),
            }
            for c in chg_raw if c.get("accepted")
        ][-n:]
        return {"agent_decisions": decisions[-n:], "applied_changes": changes}

    def _checkpoints(self) -> List[str]:
        d = self.rm.run_dir()
        ck = d / "checkpoints" if d else None
        return sorted(p.name for p in ck.glob("*.pt")) if ck and ck.exists() else []

    def t_list_checkpoints(self, apply: bool = True) -> List[str]:
        return self._checkpoints()

    # Инструменты изменения параметров (валидация общая с тренером через LiveParams)
    def _live(self) -> "tuple[LiveParams, int]":
        """Строит LiveParams по актуальному status.json; устаревшие или неполные данные отклоняются."""
        self.rm.refresh()
        st = self.rm.data.status
        if not st or "params" not in st or "reward_weights" not in st:
            raise ToolError("trainer status does not report current parameter values: refusing to change anything")
        age = self.clock() - float(st.get("time", 0))
        if age > STATUS_MAX_AGE_S:
            raise ToolError(f"trainer status is {age:.0f}s old: refusing to act on stale data")
        last = {k: int(v) for k, v in self._last_change_update.items()}
        last.update({k: int(v) for k, v in (st.get("last_agent_change_update") or {}).items()})
        return LiveParams(st["params"], st["reward_weights"], last), int(st.get("update", 0))

    def _propose(self, kind: str, name: Any, value: Any, apply: bool) -> Dict[str, Any]:
        lp, update = self._live()
        rec = lp.propose(kind, name, value, source="agent", update=update, reason=self._reason)
        if not rec["accepted"]:
            raise ToolError(rec["error"])
        if apply:
            self.rm.send({"cmd": "set" if kind == "param" else "reward", "name": name, "value": rec["applied"],
                          "source": "agent", "reason": self._reason})
            self._last_change_update[f"{kind}:{name}"] = update
        return {"old": rec["old"], "proposed": rec["proposed"], "applied": rec["applied"], "dry_run": not apply}

    def t_set_param(self, name: Any, value: Any, apply: bool = True) -> Dict[str, Any]:
        return self._propose("param", name, value, apply)

    def t_set_reward_weight(self, name: Any, value: Any, apply: bool = True) -> Dict[str, Any]:
        return self._propose("reward", name, value, apply)

    def t_set_stage(self, stage: int, apply: bool = True) -> str:
        self.rm.refresh()
        task = str((self.rm.data.status or {}).get("task") or "goal")
        num_stages = len(stages_for_task(task))
        if isinstance(stage, bool) or not isinstance(stage, int) or not 1 <= stage <= num_stages:
            raise ToolError(f"stage must be an integer 1..{num_stages}")
        if apply:
            self.rm.send({"cmd": "stage", "value": stage, "source": "agent", "reason": self._reason})
        return f"stage -> {stage}" + ("" if apply else " (dry run)")

    def t_set_budget(self, total_timesteps: Any, apply: bool = True) -> Dict[str, Any]:
        if isinstance(total_timesteps, bool) or not isinstance(total_timesteps, int):
            raise ToolError("total_timesteps must be an integer")
        if not 1_000_000 <= total_timesteps <= MAX_BUDGET_STEPS:
            raise ToolError(f"total_timesteps={total_timesteps} outside [1_000_000, {MAX_BUDGET_STEPS}]")
        self.rm.refresh()
        old_total = (self.rm.data.status or {}).get("total")
        if apply:
            self.rm.send({"cmd": "budget", "value": total_timesteps, "source": "agent", "reason": self._reason})
        return {"old": old_total, "proposed": total_timesteps, "applied": total_timesteps, "dry_run": not apply}

    def t_rollback(self, name: str, apply: bool = True) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_.\-]+\.pt", str(name)) or name not in self._checkpoints():
            raise ToolError(f"unknown checkpoint {name!r}; available: {self._checkpoints()}")
        if apply:
            self.rm.send({"cmd": "load", "name": name})
        return f"rollback to {name}" + ("" if apply else " (dry run)")

    def _simple(self, cmd: str, apply: bool) -> str:
        if apply:
            self.rm.send({"cmd": cmd})
        return cmd + ("" if apply else " (dry run)")

    def t_pause(self, apply: bool = True) -> str:
        return self._simple("pause", apply)

    def t_resume(self, apply: bool = True) -> str:
        return self._simple("resume", apply)

    def t_evaluate_now(self, apply: bool = True) -> str:
        return self._simple("eval", apply)

    def t_save_checkpoint(self, apply: bool = True) -> str:
        return self._simple("save", apply)

    def t_stop(self, apply: bool = True) -> str:
        if not self.allow_stop:
            raise ToolError("stop is disabled by the operator")
        return self._simple("stop", apply)
