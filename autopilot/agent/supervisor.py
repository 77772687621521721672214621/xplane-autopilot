"""
supervisor.py
=============
Супервайзер обучения на базе локальной LLM (по умолчанию Ollama qwen2.5 / qwen3 через
OpenAI-совместимый API `http://127.0.0.1:11434/v1`).

Модель не имеет доступа к shell или файлам: она получает компактный JSON-срез метрик
(статус этапа goal/ils, тренд, reward_terms, историю прошлых решений и директиву оператора)
и возвращает ровно один JSON-объект `{"reasoning": "...", "actions": [{"tool": "...", "args": {...}}]}`.
Дополнительно поддерживает интерактивный диалог `ask()` по текущему состоянию прогона
и ручное применение предложенных правок в 1 клик.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from ..rl.live import LiveParams
from ..ui.runctl import RunManager
from .tools import AgentTools

DEFAULT_URL = "http://127.0.0.1:11434/v1"
DEFAULT_MODEL = "qwen2.5:7b-instruct"

SYSTEM_PROMPT = """You supervise a PPO training run of a Cessna 172 flight controller with a 5-stage curriculum.
Two tasks exist:
- task="goal" (24 obs dims): stabilization, altitude/speed/heading control, combined goals.
- task="ils" (28 obs dims): stabilized ILS 3° approach, LOC/GS intercept, speed bleed, flare & touchdown, crosswind + rollout braking (<5 m/s).
You act through tools only. Be conservative: PPO needs many updates to react, so in most cycles the correct answer is no_op.

Rules:
- Change at most ONE thing per cycle, then wait for at least 10 more updates to see the effect.
- Always pass numeric values as real JSON numbers (never strings like "0.005").
- Never "fix" a metric that is within normal noise. Judge trends over >= 10 records, not single values.
- Check recent_events and recent_decisions BEFORE acting: if a ROLLBACK or parameter tweak happened in the last few updates, prefer no_op and wait for at least one fresh eval after it!
- Follow operator_directive carefully if provided in the JSON payload.
- Inspect reward_terms (10-update means) and trend metrics together before changing weights or PPO hyperparameters:
  * entropy collapsing fast (e.g. < -2.2) + success flat -> moderately raise ent_coef.
  * approx_kl repeatedly > 0.05, frequent kl_early_stop == 1, or explained_var < 0 for many updates -> lower lr (or tighten clip_coef).
  * Stage 3+ forgetting earlier skills -> lower mix_current (e.g. 0.35-0.4) and lower lr gently (2e-5..5e-5).
  * vz_pen strongly negative with vertical oscillation -> moderately raise w_vz (or w_theta), or lower lr; if vz_pen dominates climbs while alt_err_m stays high -> slightly lower w_vz.
  * smooth strongly negative (control chatter / bang-bang commands) -> raise w_smooth (and/or w_rates slightly).
  * bank strongly negative (wing rock / excessive roll when not turning) -> raise w_phi or w_bank_excess.
  * ep_length consistently well below max_episode_steps (early crashes) with very negative returns -> lower terminal_penalty or move curriculum stage down with set_stage, not both.
- Reward weights change the value-function scale; use set_reward_weight rarely and with small steps.
- If success is high on the current stage but the stage does not advance -> check steps_in_stage / advance_success / min_stage_steps.
- If remaining_steps is very small and training is progressing well -> set_budget can raise total_timesteps cleanly.
- rollback only if learning clearly collapsed (eval/success dropped sharply across stages AND returns fell AND no recent rollback already happened) and a checkpoint like best.pt exists.

Reply with ONLY a JSON object, no markdown:
{"reasoning": "<=40 words", "actions": [{"tool": "<name>", "args": {...}, "reason": "<=20 words"}]}
Use {"tool": "no_op", "args": {}} when nothing should change.

Tools:
"""

CHAT_SYSTEM_PROMPT = """Ты — встроенный ИИ-ассистент и супервайзер обучения PPO автопилота Cessna 172 (режимы goal и ILS-посадки).
Ты получаешь актуальную телеметрию активного прогона, тренд последних обновлений, события, историю прошлых правок и возможную директиву оператора.
Отвечай кратко, по делу и на языке пользователя (обычно на русском), опираясь ТОЛЬКО на реальные числа из переданного контекста — не выдумывай метрики.
Если даёшь конкретную рекомендацию по изменению параметра или откату, обязательно укажи её в `suggested_actions` с валидными именами инструментов из списка (но сам ничего не меняй).

Отвечай строго одним JSON-объектом без markdown-заборов:
{"answer": "<развёрнутый, но лаконичный ответ пользователю с цифрами>", "suggested_actions": [{"tool": "<имя>", "args": {...}, "reason": "<зачем это делать>"}]}
Если менять ничего не нужно, передай `"suggested_actions": []`.

Инструменты для suggested_actions:
"""


class LLMClient:
    """Минимальный клиент для OpenAI-совместимого `/chat/completions` на стандартной библиотеке."""

    def __init__(self, base_url: str, model: str, timeout: float = 300.0, api_key: str = "none") -> None:
        self.base_url = base_url.rstrip("/")
        self.url = self.base_url + "/chat/completions"
        self.model, self.timeout, self.api_key = model, timeout, api_key

    def _post_chat(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read())

    def _resolve_fallback_model(self) -> Optional[str]:
        """При 404 (модель не скачана в Ollama) пробует подобрать установленную модель Qwen через /api/tags."""
        tags_base = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        try:
            with urllib.request.urlopen(urllib.request.Request(tags_base + "/api/tags", method="GET"), timeout=3.0) as resp:
                data = json.loads(resp.read().decode("utf-8", "replace"))
            names = [str(m["name"]) for m in (data.get("models") or []) if isinstance(m, dict) and m.get("name")]
        except Exception:
            return None
        if not names:
            return None
        for key in ("qwen2.5:7b", "qwen3:8b", "qwen2.5:7b-instruct", "qwen2.5-coder:7b"):
            for n in names:
                if n.lower() == key:
                    return n
        for n in names:
            if "qwen" in n.lower():
                return n
        return names[0]

    def chat(self, messages: List[Dict[str, str]], json_mode: bool = True,
             max_tokens: int = 600, temperature: float = 0.2) -> str:
        body: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        try:
            data = self._post_chat(body)
        except urllib.error.HTTPError as exc:
            if json_mode and exc.code in (400, 422):
                return self.chat(messages, json_mode=False, max_tokens=max_tokens, temperature=temperature)
            if exc.code == 404:
                alt = self._resolve_fallback_model()
                if alt and alt != self.model:
                    self.model = alt
                    body["model"] = alt
                    data = self._post_chat(body)
                else:
                    raise
            else:
                raise
        return data["choices"][0]["message"]["content"]


def extract_json(text: str) -> Dict[str, Any]:
    """Достаёт первый валидный JSON-объект (терпит <think>-блоки, markdown-заборы и пояснения вокруг)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in reply")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError("unterminated JSON object")


def _summarize_suggestions(actions: List[Dict[str, Any]], results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for act, res in zip(actions, results):
        if not isinstance(act, dict) or act.get("tool") == "no_op":
            continue
        out.append({
            "tool": str(act.get("tool", "")),
            "args": dict(act.get("args") or {}) if isinstance(act.get("args"), dict) else {},
            "reason": str(res.get("reason") or act.get("reason") or ""),
            "ok": bool(res.get("ok")),
            "applied": bool(res.get("applied")),
            "mode": res.get("mode"),
            "old": res.get("old"),
            "proposed": res.get("proposed"),
            "applied_value": res.get("applied_value"),
            "error": res.get("error"),
            "result": res.get("result"),
        })
    return out


def run_cycle(
    tools: AgentTools,
    llm: LLMClient,
    apply: bool,
    max_actions: int = 2,
    directive: str = "",
) -> Dict[str, Any]:
    status = tools.call("get_status")["result"]
    trend = tools.call("get_trend", {"n": 8})["result"]
    ckpts = tools.call("list_checkpoints")["result"]
    recent = tools.call("get_recent_decisions", {"n": 4})["result"]
    spec = "\n".join(f"- {k}{v}" for k, v in tools.SPEC.items())
    payload: Dict[str, Any] = {
        "status": status,
        "trend": trend,
        "checkpoints": ckpts,
        "recent_decisions": recent,
        "mode": "apply" if apply else "dry-run",
    }
    if directive and directive.strip():
        payload["operator_directive"] = directive.strip()[:800]
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT + spec},
        {"role": "user", "content": json.dumps(payload, separators=(",", ":"), default=str)},
    ]
    raw = llm.chat(messages)
    out: Dict[str, Any] = {"raw": raw, "results": [], "suggestions": []}
    decision: Optional[Dict[str, Any]] = None
    last_exc: Optional[Exception] = None
    for attempt in range(2):
        try:
            decision = extract_json(raw)
            actions = decision.get("actions", [])
            if not isinstance(actions, list):
                raise ValueError("'actions' must be a list")
            out["reasoning"] = str(decision.get("reasoning", ""))[:300]
            break
        except (ValueError, json.JSONDecodeError) as exc:
            last_exc = exc
            if attempt == 0:
                raw = llm.chat(messages + [
                    {"role": "assistant", "content": raw[:400]},
                    {"role": "user", "content": 'Reply with ONLY one valid JSON object: {"reasoning":"...","actions":[{"tool":"no_op","args":{}}]}'},
                ])
                out["raw"] = raw
    if decision is None or "reasoning" not in out:
        out["error"] = f"unparseable reply: {last_exc}"
        tools._audit({"time": time.time(), "tool": "llm_reply", "ok": False, "error": out["error"], "raw": raw[:500]})
        return out

    acted_list: List[Dict[str, Any]] = []
    for act in actions[:max_actions]:
        if not isinstance(act, dict) or "tool" not in act:
            res = {"ok": False, "error": "malformed action"}
            out["results"].append(res)
            acted_list.append({})
            continue
        acted_list.append(act)
        out["results"].append(tools.call(
            str(act["tool"]),
            act.get("args") or {},
            apply=apply,
            reason=str(act.get("reason") or out.get("reasoning", "")),
        ))
    out["suggestions"] = _summarize_suggestions(acted_list, out["results"])
    tools._audit({
        "time": time.time(),
        "tool": "llm_decision",
        "ok": True,
        "reasoning": out.get("reasoning"),
        "mode": "apply" if apply else "dry-run",
    })
    return out


class AgentController:
    """Фоновый цикл супервайзера с записью agent_status.json, переключением dry-run/apply, чатом и откатом правок."""

    def __init__(
        self,
        rm: RunManager,
        url: str = DEFAULT_URL,
        model: str = DEFAULT_MODEL,
        interval: float = 300.0,
        cooldown: float = 120.0,
        apply: bool = False,
        allow_stop: bool = False,
        api_key: str = "none",
        llm: Optional[LLMClient] = None,
        tools: Optional[AgentTools] = None,
        max_actions: int = 2,
        clock: Optional[Any] = None,
        directive: str = "",
    ) -> None:
        self.rm = rm
        self.url = url
        self.model = model
        self.interval = float(interval)
        self.cooldown = float(cooldown)
        self.max_actions = int(max_actions)
        self._now = clock if clock is not None else time.time
        self._lock = threading.RLock()
        self._cycle_lock = threading.Lock()
        self._apply = bool(apply)
        self.llm = llm if llm is not None else LLMClient(url, model, api_key=api_key)
        if tools is not None:
            self.tools = tools
            self.tools.authorized = self._apply
        else:
            self.tools = AgentTools(rm, allow_stop=allow_stop, cooldown_s=cooldown,
                                    clock=self._now, authorized=self._apply)
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._state = "idle"
        self._cycle_count = 0
        self._last_cycle_time: Optional[float] = None
        self._next_cycle_at: Optional[float] = None
        self._last_reasoning: Optional[str] = None
        self._last_results: List[Dict[str, Any]] = []
        self._last_suggestions: List[Dict[str, Any]] = []
        self._last_error: Optional[str] = None
        self._directive = str(directive or "").strip()[:800] or self._load_directive()

    @property
    def apply(self) -> bool:
        with self._lock:
            return self._apply

    @property
    def mode(self) -> str:
        return "apply" if self.apply else "dry-run"

    @property
    def directive(self) -> str:
        with self._lock:
            return self._directive

    def _directive_path(self) -> Optional[Path]:
        d = self.rm.run_dir()
        return d / "agent_directive.txt" if d is not None else None

    def _chat_path(self) -> Optional[Path]:
        d = self.rm.run_dir()
        return d / "agent_chat.jsonl" if d is not None else None

    def _load_directive(self) -> str:
        p = self._directive_path()
        if p is not None and p.exists():
            try:
                return p.read_text(encoding="utf-8", errors="replace").strip()[:800]
            except OSError:
                return ""
        return ""

    def set_directive(self, text: str) -> str:
        """Сохраняет постоянную директиву оператора для всех циклов и диалогов с Квеном."""
        clean = str(text or "").strip()[:800]
        with self._lock:
            self._directive = clean
            p = self._directive_path()
            if p is not None and p.parent.exists():
                try:
                    p.write_text(clean, encoding="utf-8")
                except OSError:
                    pass
        self._write_status()
        return clean

    def read_chat(self, limit: int = 30) -> List[Dict[str, Any]]:
        p = self._chat_path()
        if p is None or not p.exists():
            return []
        out: List[Dict[str, Any]] = []
        try:
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return []
        for line in lines[-max(1, limit * 2):]:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                out.append(rec)
        return out[-limit:]

    def _append_chat(self, rec: Dict[str, Any]) -> None:
        p = self._chat_path()
        if p is not None and p.parent.exists():
            try:
                with open(p, "ab") as f:
                    f.write((json.dumps(rec, ensure_ascii=False, default=str) + "\n").encode("utf-8"))
            except OSError:
                pass

    def clear_chat(self) -> None:
        p = self._chat_path()
        if p is not None and p.exists():
            try:
                p.unlink()
            except OSError:
                pass

    def set_apply(self, apply: bool) -> bool:
        """Переключает режим dry-run / apply на лету."""
        with self._lock:
            self._apply = bool(apply)
            self.tools.authorized = self._apply
        self._write_status()
        return self._apply

    def toggle_apply(self) -> bool:
        """Инвертирует режим dry-run / apply на лету и возвращает новое значение."""
        with self._lock:
            self._apply = not self._apply
            self.tools.authorized = self._apply
            val = self._apply
        self._write_status()
        return val

    def configure(
        self,
        url: Optional[str] = None,
        model: Optional[str] = None,
        interval: Optional[float] = None,
        cooldown: Optional[float] = None,
        apply: Optional[bool] = None,
        directive: Optional[str] = None,
    ) -> None:
        """Обновляет адрес Ollama, модель, интервалы, режим или директиву без перезапуска."""
        with self._lock:
            new_url = str(url).strip() if url is not None and str(url).strip() else self.url
            new_model = str(model).strip() if model is not None and str(model).strip() else self.model
            if new_url != self.url or new_model != self.model:
                api_key = getattr(self.llm, "api_key", "none")
                timeout = getattr(self.llm, "timeout", 300.0)
                self.url, self.model = new_url, new_model
                self.llm = LLMClient(new_url, new_model, timeout=timeout, api_key=api_key)
            if interval is not None:
                self.interval = max(1.0, float(interval))
            if cooldown is not None:
                self.cooldown = max(0.0, float(cooldown))
                self.tools.cooldown_s = self.cooldown
            if apply is not None:
                self._apply = bool(apply)
                self.tools.authorized = self._apply
            if directive is not None:
                self.set_directive(directive)
        self._write_status()

    def status_path(self) -> Optional[Path]:
        d = self.rm.run_dir()
        return d / "agent_status.json" if d is not None else None

    def is_running(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive()

    def status(self) -> Dict[str, Any]:
        with self._lock:
            now = self._now()
            rem_cd = max(0.0, self.cooldown - (now - self.tools._last_mutation))
            next_in = max(0.0, self._next_cycle_at - now) if (self._next_cycle_at and self.is_running()) else None
            return {
                "running": self.is_running(),
                "state": self._state,
                "mode": "apply" if self._apply else "dry-run",
                "apply": self._apply,
                "run": self.rm.selected,
                "url": self.url,
                "model": self.llm.model if hasattr(self.llm, "model") else self.model,
                "interval": self.interval,
                "cooldown": self.cooldown,
                "cooldown_remaining_s": round(rem_cd, 1),
                "next_cycle_at": self._next_cycle_at,
                "next_cycle_in_s": round(next_in, 1) if next_in is not None else None,
                "directive": self._directive,
                "cycle_count": self._cycle_count,
                "last_cycle_time": self._last_cycle_time,
                "last_reasoning": self._last_reasoning,
                "last_results": list(self._last_results),
                "last_suggestions": list(self._last_suggestions),
                "last_error": self._last_error,
                "updated_at": now,
            }

    def _write_status(self) -> None:
        with self._lock:
            p = self.status_path()
            if p is None or not p.parent.exists():
                return
            tmp = p.with_suffix(".json.tmp")
            payload = json.dumps(self.status(), indent=2, default=str)
            try:
                tmp.write_text(payload)
                os.replace(tmp, p)
            except OSError:
                pass

    def run_cycle(self) -> Dict[str, Any]:
        """Принудительно выполняет один цикл супервайзера (сериализован с фоновым потоком)."""
        with self._cycle_lock:
            with self._lock:
                apply_now = self._apply
                llm_now = self.llm
                max_act = self.max_actions
                directive_now = self._directive
                prev_state = self._state
                self._state = "cycling"
            self._write_status()
            try:
                out = run_cycle(self.tools, llm_now, apply=apply_now, max_actions=max_act, directive=directive_now)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                out = {"error": f"LLM server unreachable: {exc}", "results": [], "suggestions": []}
            except Exception as exc:  # noqa: BLE001
                out = {"error": f"{type(exc).__name__}: {exc}", "results": [], "suggestions": []}
            with self._lock:
                self.model = getattr(llm_now, "model", self.model)
                self._cycle_count += 1
                self._last_cycle_time = self._now()
                self._last_reasoning = out.get("reasoning")
                self._last_results = list(out.get("results", []))
                self._last_suggestions = list(out.get("suggestions", []))
                self._last_error = out.get("error")
                if self._stop_event.is_set():
                    self._state = "stopped"
                elif self.is_running():
                    self._state = "running"
                else:
                    self._state = prev_state if prev_state != "cycling" else "idle"
            self._write_status()
            return out

    def ask(self, question: str) -> Dict[str, Any]:
        """Интерактивный запрос к Qwen по текущей телеметрии (read-only + структурные рекомендации)."""
        q = str(question or "").strip()
        if not q:
            raise ValueError("empty question")
        with self._cycle_lock:
            status = self.tools.call("get_status")["result"]
            trend = self.tools.call("get_trend", {"n": 8})["result"]
            ckpts = self.tools.call("list_checkpoints")["result"]
            recent = self.tools.call("get_recent_decisions", {"n": 4})["result"]
            spec = "\n".join(f"- {k}{v}" for k, v in self.tools.SPEC.items() if k not in self.tools.READ_ONLY)
            ctx: Dict[str, Any] = {
                "status": status,
                "trend": trend,
                "checkpoints": ckpts,
                "recent_decisions": recent,
            }
            if self._directive:
                ctx["operator_directive"] = self._directive
            history = self.read_chat(limit=6)
            msgs: List[Dict[str, str]] = [
                {"role": "system", "content": CHAT_SYSTEM_PROMPT + spec},
                {"role": "user", "content": "Актуальная телеметрия прогона:\n" + json.dumps(ctx, separators=(",", ":"), ensure_ascii=False, default=str)},
                {"role": "assistant", "content": '{"answer":"Телеметрия принята, готов отвечать.","suggested_actions":[]}'},
            ]
            for h in history[-4:]:
                if h.get("role") in ("user", "assistant") and h.get("text"):
                    msgs.append({"role": str(h["role"]), "content": str(h["text"])[:600]})
            msgs.append({"role": "user", "content": q})

            t_user = self._now()
            self._append_chat({"time": t_user, "role": "user", "text": q})
            raw = self.llm.chat(msgs, json_mode=True, max_tokens=900, temperature=0.25)
            with self._lock:
                self.model = getattr(self.llm, "model", self.model)

            answer = raw
            suggestions: List[Dict[str, Any]] = []
            try:
                parsed = extract_json(raw)
                answer = str(parsed.get("answer") or parsed.get("reasoning") or raw).strip()
                raw_sugs = parsed.get("suggested_actions") or parsed.get("actions") or []
                if isinstance(raw_sugs, list):
                    for s in raw_sugs[:4]:
                        if not isinstance(s, dict) or not s.get("tool") or s.get("tool") == "no_op":
                            continue
                        tool_name = str(s["tool"])
                        if tool_name in self.tools.READ_ONLY or tool_name not in self.tools.SPEC:
                            continue
                        suggestions.append({
                            "tool": tool_name,
                            "args": dict(s.get("args") or {}) if isinstance(s.get("args"), dict) else {},
                            "reason": str(s.get("reason") or "рекомендация Qwen (чат)")[:300],
                        })
            except (ValueError, json.JSONDecodeError):
                answer = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE).strip()

            reply_rec = {
                "time": self._now(),
                "role": "assistant",
                "model": self.model,
                "text": answer,
                "suggested_actions": suggestions,
            }
            self._append_chat(reply_rec)
            self.tools._audit({
                "time": reply_rec["time"],
                "tool": "llm_chat",
                "ok": True,
                "args": {"question": q[:200]},
                "reasoning": answer[:300],
                "mode": "read-only",
            })
            self._write_status()
            return reply_rec

    def apply_suggested(self, tool: str, args: Optional[Dict[str, Any]] = None, reason: str = "") -> Dict[str, Any]:
        """Применяет одну выбранную оператором рекомендацию Qwen через полную валидацию AgentTools."""
        tool_name = str(tool or "").strip()
        if tool_name in self.tools.READ_ONLY:
            raise ValueError(f"tool {tool_name!r} has no state-changing effect")
        with self._cycle_lock:
            prev_auth = self.tools.authorized
            prev_cd = self.tools.cooldown_s
            try:
                self.tools.authorized = True
                self.tools.cooldown_s = 0.0
                res = self.tools.call(
                    tool_name,
                    args or {},
                    apply=True,
                    reason=(reason or "operator approved Qwen suggestion")[:300],
                )
            finally:
                self.tools.authorized = prev_auth
                self.tools.cooldown_s = prev_cd
        self._write_status()
        return res

    def trigger_cycle(self) -> None:
        """Будит фоновый поток, чтобы цикл выполнился немедленно."""
        self._wake_event.set()

    def _loop(self, initial_wait: bool = False) -> None:
        try:
            if initial_wait:
                with self._lock:
                    self._next_cycle_at = self._now() + max(0.05, self.interval)
                self._write_status()
                self._wake_event.wait(timeout=max(0.05, self.interval))
                self._wake_event.clear()
            while not self._stop_event.is_set():
                self.rm.refresh()
                if not self.rm.is_running():
                    with self._lock:
                        self._state = "stopped"
                        self._next_cycle_at = None
                        self._last_error = f"trainer not running (state: {self.rm.state()})"
                    self._write_status()
                    return
                with self._lock:
                    self._next_cycle_at = None
                self.run_cycle()
                if self._stop_event.is_set():
                    break
                wait_s = max(0.05, self.interval)
                with self._lock:
                    self._state = "sleeping"
                    self._next_cycle_at = self._now() + wait_s
                self._write_status()
                self._wake_event.wait(timeout=wait_s)
                self._wake_event.clear()
        finally:
            with self._lock:
                self._state = "stopped"
                self._next_cycle_at = None
            self._write_status()

    def start(self, initial_wait: bool = False) -> None:
        """Запускает фоновый поток супервайзера."""
        with self._lock:
            if self.is_running():
                return
            self._stop_event.clear()
            self._wake_event.clear()
            self._state = "running"
            self._last_error = None
            t = threading.Thread(
                target=self._loop, args=(initial_wait,), name="autopilot-agent", daemon=True
            )
            self._thread = t
        self._write_status()
        t.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Останавливает фоновый поток и дожидается его завершения."""
        self._stop_event.set()
        self._wake_event.set()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=timeout)
        with self._lock:
            self._state = "stopped"
            self._next_cycle_at = None
        self._write_status()

    def read_changes_indexed(self) -> List[Tuple[int, Dict[str, Any]]]:
        """Читает валидные записи из `<run>/changes.jsonl`, сохраняя точные номера строк файла."""
        d = self.rm.run_dir()
        if d is None:
            return []
        p = d / "changes.jsonl"
        if not p.exists():
            return []
        out: List[Tuple[int, Dict[str, Any]]] = []
        try:
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return []
        for idx, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                out.append((idx, rec))
        return out

    def read_changes(self) -> List[Dict[str, Any]]:
        """Читает все валидные записи из `<run>/changes.jsonl`."""
        return [rec for _, rec in self.read_changes_indexed()]

    def revert_change(
        self,
        change: Union[int, Dict[str, Any]] = -1,
        reason: str = "",
    ) -> Dict[str, Any]:
        """Откатывает конкретную принятую правку из `changes.jsonl` к её прошлому значению `old`."""
        if isinstance(change, int):
            indexed = self.read_changes_indexed()
            if not indexed:
                raise ValueError("changes.jsonl has no records to revert")
            if change >= 0:
                matched = [(line_idx, rec) for line_idx, rec in indexed if line_idx == change]
                if not matched:
                    raise ValueError(f"change line index {change} not found in changes.jsonl")
                idx, rec = matched[0]
            else:
                try:
                    idx, rec = indexed[change]
                except IndexError as exc:
                    raise ValueError(f"change index {change} out of range") from exc
        elif isinstance(change, dict):
            rec = change
            idx = change.get("index") if isinstance(change.get("index"), int) else None
        else:
            raise TypeError("change must be an int index or a record dict from changes.jsonl")

        if not rec.get("accepted"):
            raise ValueError("cannot revert an unaccepted change")
        kind = rec.get("kind")
        if kind is None and rec.get("cmd") in ("set", "reward"):
            kind = "param" if rec["cmd"] == "set" else "reward"
        if kind not in ("param", "reward"):
            raise ValueError(f"unsupported change kind {kind!r}")
        name = rec.get("name")
        old = rec.get("old")
        if not isinstance(name, str) or old is None:
            raise ValueError("change record is missing parameter name or old value")

        if self.rm.selected is None or not self.rm.is_running():
            raise RuntimeError("no running trainer")

        self.rm.refresh()
        st = self.rm.data.status
        params = dict(st.get("params") or {})
        rewards = dict(st.get("reward_weights") or {})
        if kind == "param":
            params.setdefault(name, rec.get("applied", old))
        else:
            rewards.setdefault(name, rec.get("applied", old))
        lp = LiveParams(params, rewards)
        check = lp.propose(kind, name, old, source="ui")
        if not check["accepted"]:
            raise ValueError(check["error"] or "invalid revert target value")

        cmd_name = "set" if kind == "param" else "reward"
        full_reason = (
            str(reason).strip()
            or f"revert change #{idx if idx is not None else '?'}: {name} -> {check['applied']}"
        )[:300]
        self.rm.send({"cmd": cmd_name, "name": name, "value": check["applied"], "source": "ui", "reason": full_reason})
        self.tools._audit({
            "time": self._now(),
            "tool": "revert_change",
            "args": {"index": idx, "kind": kind, "name": name, "old": rec.get("applied"), "restored": check["applied"]},
            "applied": True,
            "ok": True,
            "reason": full_reason,
            "mode": "apply",
        })
        self._write_status()
        return {
            "ok": True,
            "cmd": cmd_name,
            "kind": kind,
            "name": name,
            "old": rec.get("applied"),
            "restored": check["applied"],
            "index": idx,
            "reason": full_reason,
        }


AgentRunner = AgentController


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(prog="autopilot agent", description="LLM-супервайзер для текущего прогона.")
    ap.add_argument("--run", required=True, help="имя папки прогона в runs/")
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--url", default=DEFAULT_URL,
                    help="OpenAI-совместимый URL (Ollama: :11434/v1, llama.cpp: :8080/v1)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--interval", type=float, default=300.0, help="пауза между циклами (сек)")
    ap.add_argument("--cooldown", type=float, default=120.0, help="минимальная пауза между правками (сек)")
    ap.add_argument("--apply", action="store_true", help="реально отправлять команды (по умолчанию dry-run)")
    ap.add_argument("--yes", action="store_true", help="пропустить ручное подтверждение --apply")
    ap.add_argument("--allow-stop", action="store_true", help="разрешить модели останавливать обучение")
    ap.add_argument("--directive", default="", help="постоянная инструкция оператору для Квена")
    ap.add_argument("--ask", default="", help="задать разовый вопрос Квену по текущему прогону и выйти")
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args(argv)

    rm = RunManager(Path(args.runs_dir) if args.runs_dir else None)
    rm.select(args.run)
    if args.apply and not args.yes and not args.ask:
        print("--apply lets the model change the training configuration of this run (within hard bounds).")
        if input("Type APPLY to authorize: ").strip() != "APPLY":
            print("not authorized; running in dry-run mode")
            args.apply = False
    ctrl = AgentController(
        rm,
        url=args.url,
        model=args.model,
        interval=args.interval,
        cooldown=args.cooldown,
        apply=args.apply,
        allow_stop=args.allow_stop,
        directive=args.directive,
    )
    if args.ask:
        rep = ctrl.ask(args.ask)
        print(rep["text"])
        if rep.get("suggested_actions"):
            print("\nРекомендованные действия:")
            for s in rep["suggested_actions"]:
                print(f"  - {s['tool']} {s['args']} ({s['reason']})")
        return

    print(f"[agent] run={args.run} mode={ctrl.mode.upper() if ctrl.apply else 'dry-run'} "
          f"model={args.model} url={args.url}")
    while True:
        rm.refresh()
        if not rm.is_running():
            print(f"[agent] trainer not running (state: {rm.state()}); exiting")
            return
        out = ctrl.run_cycle()
        if "error" in out and not out.get("results"):
            print(f"[agent] {out['error']}")
        else:
            print(f"[agent] {time.strftime('%H:%M:%S')} {out.get('reasoning', out.get('error', ''))}")
            for r in out["results"]:
                print(f"        {r.get('tool', '?')} {r.get('args', {})} -> "
                      f"{'ok ' + str(r.get('result')) if r.get('ok') else 'REJECTED ' + str(r.get('error'))}")
        if args.once:
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
