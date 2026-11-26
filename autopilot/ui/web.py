"""
web.py
======
Локальный веб-пульт управления обучением и Ollama/Qwen-супервайзером на стандартной библиотеке Python.

Запуск:
    python -m autopilot web --host 0.0.0.0 --port 8080
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..agent.supervisor import AgentRunner, DEFAULT_MODEL, DEFAULT_URL
from ..rl.config import (
    LAUNCH_PRESETS,
    LIVE_PARAMS,
    PARAM_BOUNDS,
    PARAM_BY_NAME,
    PARAMS,
    REWARD_BOUNDS,
    ILS_STAGES,
    STAGES,
    check_bound,
    defaults,
    parse_value,
)
from .runctl import PROJECT_ROOT, RunManager

_RUN_NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")
_CKPT_NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]+\.pt$")


def _json_safe(obj: Any) -> Any:
    """Рекурсивно заменяет NaN/Inf на None для валидного RFC-8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _json_bytes(obj: Any) -> bytes:
    return json.dumps(_json_safe(obj), allow_nan=False).encode("utf-8")


def _valid_run_name(name: str) -> bool:
    return bool(name and _RUN_NAME_RE.fullmatch(name) and name not in (".", ".."))


def _ollama_tags_url(base_url: str) -> str:
    url = (base_url or DEFAULT_URL).strip().rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3]
    return url + "/api/tags"


def pick_recommended_model(models: List[str]) -> str:
    """Выбирает оптимальную доступную модель Qwen ~7B/8B из тегов Ollama."""
    if not models:
        return DEFAULT_MODEL
    low_map = {m.lower(): m for m in models}
    preferred = (
        "qwen3:8b",
        "qwen2.5:7b-instruct",
        "qwen2.5-coder:7b-instruct",
        "qwen2.5:7b",
        "qwen2.5-coder:7b",
        "qwen2.5:8b",
        "qwen3:14b",
        "qwen2.5-coder:14b-instruct",
        "qwen2.5:14b-instruct",
    )
    for key in preferred:
        if key in low_map:
            return low_map[key]
    for m in models:
        lm = m.lower()
        if "qwen" in lm and any(sz in lm for sz in ("8b", "7b", "9b")):
            return m
    for m in models:
        if "qwen" in m.lower():
            return m
    return models[0]


def parse_nvidia_smi_csv(stdout: str) -> List[Dict[str, Any]]:
    """Разбирает CSV-вывод nvidia-smi (терпит запятые в имени GPU и значения [N/A])."""
    def _num(s: str) -> Optional[float]:
        try:
            v = float(s)
            return v if math.isfinite(v) else None
        except ValueError:
            return None

    gpus: List[Dict[str, Any]] = []
    for line in stdout.splitlines():
        if line.count(",") < 5:
            continue
        left, util_s, used_s, total_s, temp_s = [p.strip() for p in line.rsplit(",", 4)]
        idx_s, name_s = [p.strip() for p in left.split(",", 1)]
        idx = _num(idx_s)
        gpus.append({
            "index": int(idx) if idx is not None else len(gpus),
            "name": name_s,
            "util_pct": _num(util_s),
            "mem_used_mb": _num(used_s),
            "mem_total_mb": _num(total_s),
            "temp_c": _num(temp_s),
        })
    return gpus


def query_nvidia_smi(timeout: float = 2.0) -> Dict[str, Any]:
    """Опрашивает nvidia-smi по загрузке, VRAM и температуре без падения при отсутствии GPU."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except FileNotFoundError:
        return {"available": False, "error": "nvidia-smi not found", "gpus": []}
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "error": str(exc), "gpus": []}

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
        return {"available": False, "error": err, "gpus": []}

    gpus = parse_nvidia_smi_csv(proc.stdout)
    return {"available": bool(gpus), "error": None if gpus else "no GPUs reported", "gpus": gpus}


def query_ollama(ollama_url: str = DEFAULT_URL, timeout: float = 1.5) -> Dict[str, Any]:
    """Запрашивает список моделей Ollama (/api/tags) или llama.cpp (/v1/models) и подбирает Qwen."""
    tags_url = _ollama_tags_url(ollama_url)
    models_raw: Any = []
    used_openai = False
    try:
        with urllib.request.urlopen(urllib.request.Request(tags_url, method="GET"), timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
        models_raw = data.get("models") if isinstance(data, dict) else []
    except Exception as exc:  # noqa: BLE001
        v1_base = (ollama_url or DEFAULT_URL).strip().rstrip("/")
        if not v1_base.endswith("/v1"):
            v1_base += "/v1"
        try:
            with urllib.request.urlopen(urllib.request.Request(v1_base + "/models", method="GET"), timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", "replace"))
            models_raw = data.get("data") if isinstance(data, dict) else []
            used_openai = True
        except Exception:
            return {
                "available": False,
                "tags_url": tags_url,
                "error": str(exc),
                "models": [],
                "recommended_model": DEFAULT_MODEL,
            }

    models: List[Dict[str, Any]] = []
    names: List[str] = []
    if isinstance(models_raw, list):
        for item in models_raw:
            key = item.get("id") if used_openai else item.get("name")
            if isinstance(item, dict) and key:
                name = str(key)
                names.append(name)
                models.append({
                    "name": name,
                    "size": item.get("size"),
                    "modified_at": item.get("modified_at") or item.get("created"),
                })
    return {
        "available": True,
        "tags_url": tags_url,
        "error": None,
        "models": models,
        "recommended_model": pick_recommended_model(names),
    }


def _param_specs_payload() -> List[Dict[str, Any]]:
    return [
        {
            "name": p.name,
            "type": p.type.__name__,
            "default": p.default,
            "help": p.help,
            "group": p.group,
            "live": p.live,
        }
        for p in PARAMS
    ]


class WebHub:
    """Потокобезопасный координатор веб-пульта: хранит RunManager и AgentRunner для каждого прогона."""

    def __init__(
        self,
        runs_dir: Optional[Path] = None,
        default_ollama_url: str = DEFAULT_URL,
        gpu_poll_interval: float = 1.0,
        gpu_smooth_window: int = 6,
    ) -> None:
        self.runs_dir = Path(runs_dir) if runs_dir else PROJECT_ROOT / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.default_ollama_url = default_ollama_url
        self._lock = threading.RLock()
        self._managers: Dict[str, RunManager] = {}
        self._list_rm = RunManager(self.runs_dir)
        self._agents: Dict[str, AgentRunner] = {}
        self._cached_rec_model: Optional[str] = None
        self._eval_jobs: Dict[str, Dict[str, Any]] = {}
        self._flight_jobs: Dict[str, Dict[str, Any]] = {}
        self._mission_job: Optional[Dict[str, Any]] = None
        self._bench_job: Optional[Dict[str, Any]] = None

        # Фоновый опрос nvidia-smi раз в gpu_poll_interval сек со скользящим средним загрузки GPU
        self._gpu_poll_interval = max(0.2, float(gpu_poll_interval))
        self._gpu_smooth_window = max(1, int(gpu_smooth_window))
        self._gpu_history: Dict[int, deque] = {}
        self._gpu_snap: Optional[Dict[str, Any]] = None
        self._gpu_stop = threading.Event()
        self._gpu_thread = threading.Thread(target=self._gpu_loop, name="gpu-poller", daemon=True)
        self._gpu_thread.start()

    def _poll_gpu_once(self) -> Dict[str, Any]:
        """Снимает телеметрию GPU через nvidia-smi и обновляет скользящее среднее util_avg_pct."""
        raw = query_nvidia_smi()
        now = time.time()
        with self._lock:
            gpus_out: List[Dict[str, Any]] = []
            for g in raw.get("gpus") or []:
                idx = int(g.get("index", len(gpus_out)))
                hist = self._gpu_history.get(idx)
                if hist is None or hist.maxlen != self._gpu_smooth_window:
                    hist = deque(maxlen=self._gpu_smooth_window)
                    self._gpu_history[idx] = hist
                util = g.get("util_pct")
                if util is not None and math.isfinite(float(util)):
                    hist.append(float(util))
                avg = round(sum(hist) / len(hist), 1) if hist else util
                gpus_out.append({**g, "util_avg_pct": avg, "samples": len(hist)})
            snap = {
                "available": bool(raw.get("available")),
                "error": raw.get("error"),
                "gpus": gpus_out,
                "updated_at": now,
            }
            self._gpu_snap = snap
            return snap

    def _gpu_loop(self) -> None:
        while not self._gpu_stop.is_set():
            try:
                self._poll_gpu_once()
            except Exception:  # noqa: BLE001
                pass
            self._gpu_stop.wait(self._gpu_poll_interval)

    def gpu_snapshot(self) -> Dict[str, Any]:
        """Мгновенно возвращает последний снимок GPU из кэша (без блокировки HTTP-запросов)."""
        with self._lock:
            snap = self._gpu_snap
        if snap is None:
            return self._poll_gpu_once()
        with self._lock:
            return {
                "available": snap["available"],
                "error": snap["error"],
                "gpus": [dict(g) for g in snap["gpus"]],
                "updated_at": snap["updated_at"],
            }

    def _manager(self, name: str) -> RunManager:
        if not _valid_run_name(name):
            raise ValueError(f"invalid run name {name!r}")
        with self._lock:
            mgr = self._managers.get(name)
            if mgr is None:
                mgr = RunManager(self.runs_dir)
                mgr.select(name)
                self._managers[name] = mgr
            return mgr

    def _agent(self, name: str) -> AgentRunner:
        if not _valid_run_name(name):
            raise ValueError(f"invalid run name {name!r}")
        with self._lock:
            runner = self._agents.get(name)
            if runner is None:
                model = self._cached_rec_model
                if not model:
                    ol = query_ollama(self.default_ollama_url, timeout=0.5)
                    model = ol["recommended_model"] if ol.get("available") else DEFAULT_MODEL
                    if ol.get("available"):
                        self._cached_rec_model = model
                ag_mgr = RunManager(self.runs_dir)
                ag_mgr.select(name)
                runner = AgentRunner(ag_mgr, url=self.default_ollama_url, model=model or DEFAULT_MODEL)
                self._agents[name] = runner
            return runner

    def stop_all(self) -> None:
        self._gpu_stop.set()
        if self._gpu_thread.is_alive():
            self._gpu_thread.join(timeout=1.5)
        with self._lock:
            agents = list(self._agents.values())
        for ag in agents:
            ag.stop(timeout=2.0)

    def system_info(self, ollama_url: Optional[str] = None) -> Dict[str, Any]:
        url = (ollama_url or self.default_ollama_url).strip() or self.default_ollama_url
        ol = query_ollama(url)
        if ol.get("available"):
            with self._lock:
                self._cached_rec_model = ol["recommended_model"]
        return {
            "gpu": self.gpu_snapshot(),
            "ollama": ol,
            "default_ollama_url": self.default_ollama_url,
            "default_model": DEFAULT_MODEL,
            "params": _param_specs_payload(),
            "param_bounds": {k: list(v) for k, v in PARAM_BOUNDS.items()},
            "reward_bounds": {k: list(v) for k, v in REWARD_BOUNDS.items()},
            "live_params": sorted(LIVE_PARAMS),
            "stages": [{"stage": i + 1, "name": n, "desc": d} for i, (n, d) in enumerate(STAGES)],
            "stages_by_task": {
                "goal": [{"stage": i + 1, "name": n, "desc": d} for i, (n, d) in enumerate(STAGES)],
                "ils": [{"stage": i + 1, "name": n, "desc": d} for i, (n, d) in enumerate(ILS_STAGES)],
            },
            "defaults": defaults(),
            "launch_presets": LAUNCH_PRESETS,
        }

    def list_runs(self) -> Dict[str, Any]:
        # Подбираем завершившиеся дочерние процессы во всех известных менеджерах, чтобы не плодить зомби
        with self._lock:
            managers = list(self._managers.values())
        for mgr in managers:
            mgr.is_running()
        runs = [
            {"name": r.name, "state": r.state, "step": r.step, "stage": r.stage, "mtime": r.mtime}
            for r in self._list_rm.list_runs()
        ]
        return {"runs": runs}

    @staticmethod
    def _read_json_file(path: Path) -> Any:
        try:
            return json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return None

    @staticmethod
    def _read_jsonl(path: Path, limit: int = 100, with_index: bool = False) -> List[Dict[str, Any]]:
        if not path.exists():
            return []
        rows: List[Dict[str, Any]] = []
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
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
                if with_index:
                    rec = {**rec, "index": idx}
                rows.append(rec)
        return rows[-limit:] if limit > 0 else rows

    def run_state(self, name: str) -> Dict[str, Any]:
        mgr = self._manager(name)
        d = mgr.run_dir()
        if d is None or not d.exists():
            raise FileNotFoundError(f"run {name!r} not found")
        with self._lock:
            mgr.refresh()
            train = list(mgr.data.train[-300:])
            evals = list(mgr.data.evals[-50:])
            events = list(mgr.data.events[-60:])
            status = dict(mgr.data.status)
            state_str = mgr.state()
            running = mgr.is_running()
            pid = mgr.pid()
            runner = self._agents.get(name)
            eval_job = dict(self._eval_jobs.get(name) or {})
            flight_job = dict(self._flight_jobs.get(name) or {})

        cfg = self._read_json_file(d / "config.json") or {}
        ckpts: List[Dict[str, Any]] = []
        ckpt_dir = d / "checkpoints"
        if ckpt_dir.exists():
            for p in sorted(ckpt_dir.glob("*.pt"), key=lambda x: x.stat().st_mtime, reverse=True):
                st = p.stat()
                ckpts.append({"name": p.name, "path": f"checkpoints/{p.name}", "size": st.st_size, "mtime": st.st_mtime})
        w_file = d / "autopilot_weights.pt"
        if w_file.exists():
            st = w_file.stat()
            ckpts.append({"name": "autopilot_weights.pt", "path": "autopilot_weights.pt", "size": st.st_size, "mtime": st.st_mtime})

        if runner is not None:
            agent_status = runner.status()
            agent_chat = runner.read_chat(limit=30)
        else:
            disk_st = self._read_json_file(d / "agent_status.json")
            dir_path = d / "agent_directive.txt"
            saved_dir = dir_path.read_text(encoding="utf-8", errors="replace").strip()[:800] if dir_path.exists() else ""
            agent_status = disk_st if isinstance(disk_st, dict) else {
                "running": False,
                "state": "idle",
                "mode": "dry-run",
                "apply": False,
                "run": name,
                "url": self.default_ollama_url,
                "model": self._cached_rec_model or DEFAULT_MODEL,
                "interval": 300.0,
                "cooldown": 120.0,
                "directive": saved_dir,
                "cycle_count": 0,
                "last_cycle_time": None,
                "last_reasoning": None,
                "last_results": [],
                "last_suggestions": [],
                "last_error": None,
            }
            if saved_dir and not agent_status.get("directive"):
                agent_status["directive"] = saved_dir
            agent_chat = self._read_jsonl(d / "agent_chat.jsonl", limit=30)

        return {
            "name": name,
            "state": state_str,
            "running": running,
            "pid": pid,
            "status": status,
            "config": cfg,
            "train": train,
            "evals": evals,
            "events": events,
            "checkpoints": ckpts,
            "agent_status": agent_status,
            "agent_chat": agent_chat,
            "agent_log": self._read_jsonl(d / "agent.jsonl", limit=80),
            "changes": self._read_jsonl(d / "changes.jsonl", limit=120, with_index=True),
            "eval_job": eval_job or None,
            "flight_job": flight_job or None,
            "gpu": self.gpu_snapshot(),
        }

    def run_log(self, name: str, lines: int = 200) -> Dict[str, Any]:
        mgr = self._manager(name)
        d = mgr.run_dir()
        if d is None or not d.exists():
            raise FileNotFoundError(f"run {name!r} not found")
        n = max(1, min(5000, int(lines)))
        return {"run": name, "lines": mgr.tail_log(n)}

    def launch_run(self, body: Dict[str, Any]) -> Dict[str, Any]:
        raw_vals = body.get("values") if isinstance(body.get("values"), dict) else body
        if not isinstance(raw_vals, dict):
            raise ValueError("launch payload must be a JSON object")
        vals = defaults()
        for k, v in raw_vals.items():
            if k not in PARAM_BY_NAME:
                continue
            p = PARAM_BY_NAME[k]
            if isinstance(v, p.type):
                vals[k] = v
            elif p.type is bool and isinstance(v, (int, float)):
                vals[k] = bool(v)
            elif isinstance(v, str):
                vals[k] = parse_value(p, v)
            elif p.type is float and isinstance(v, int):
                vals[k] = float(v)
            elif p.type is int and isinstance(v, float):
                vals[k] = int(v)
            else:
                vals[k] = parse_value(p, str(v))

        stage = int(vals.get("start_stage", 1))
        if not (1 <= stage <= len(STAGES)):
            raise ValueError(f"invalid start_stage={stage}: expected 1..{len(STAGES)}")
        if stage != 1 and not bool(vals.get("allow_unvalidated_stage", False)):
            raise ValueError("start_stage 2..5 requires allow_unvalidated_stage (--allow-unvalidated-stage)")

        name = str(vals.get("run_name") or "").strip()
        if not name:
            name = RunManager.new_run_name()
        if not _valid_run_name(name):
            raise ValueError(f"invalid run_name {name!r}")
        vals["run_name"] = name

        mgr = self._manager(name)
        with self._lock:
            if mgr.is_running():
                raise RuntimeError(f"run {name!r} is already running")
            launched_name = mgr.launch(vals)
            pid = mgr.pid()
        return {"ok": True, "run": launched_name, "pid": pid}

    def _resolve_ckpt_path(self, name: str, ckpt_name: str) -> Path:
        mgr = self._manager(name)
        d = mgr.run_dir()
        if d is None or not d.exists():
            raise FileNotFoundError(f"run {name!r} not found")
        if ckpt_name == "autopilot_weights.pt":
            ckpt_path = d / "autopilot_weights.pt"
        elif _CKPT_NAME_RE.fullmatch(ckpt_name) and ".." not in ckpt_name:
            ckpt_path = d / "checkpoints" / ckpt_name
        else:
            raise ValueError(f"bad checkpoint name {ckpt_name!r}")
        if not ckpt_path.exists():
            raise FileNotFoundError(f"checkpoint {ckpt_name!r} not found")
        return ckpt_path

    def _start_eval_job(self, name: str, ckpt_name: str) -> Dict[str, Any]:
        ckpt_path = self._resolve_ckpt_path(name, ckpt_name)

        with self._lock:
            cur = self._eval_jobs.get(name)
            if cur and cur.get("running"):
                raise RuntimeError("an evaluation job is already running for this run")
            job = {
                "running": True,
                "checkpoint": ckpt_name,
                "started_at": time.time(),
                "finished_at": None,
                "returncode": None,
                "output": "",
            }
            self._eval_jobs[name] = job

        def _worker() -> None:
            env = dict(os.environ)
            env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
            cmd = [sys.executable, "-u", "-m", "autopilot", "eval", "--checkpoint", str(ckpt_path)]
            try:
                proc = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, timeout=180)
                out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
                rc = proc.returncode
            except Exception as exc:  # noqa: BLE001
                out = f"{type(exc).__name__}: {exc}"
                rc = -1
            with self._lock:
                job["running"] = False
                job["finished_at"] = time.time()
                job["returncode"] = rc
                job["output"] = out.strip()

        threading.Thread(target=_worker, name=f"eval-{name}", daemon=True).start()
        return {"ok": True, "job": dict(job)}

    def _start_flight_test_job(self, name: str, body: Dict[str, Any]) -> Dict[str, Any]:
        """Запускает 1 замкнутый 16-с эпизод на чекпоинте для визуализации траектории в браузере."""
        ckpt_name = str(body.get("name") or "")
        ckpt_path = self._resolve_ckpt_path(name, ckpt_name)
        alt_delta = float(body.get("alt_delta", 0.0))
        spd_delta = float(body.get("spd_delta", 0.0))
        hdg_delta = float(body.get("hdg_delta", 0.0))
        perturbed = bool(body.get("perturbed", False))
        for val in (alt_delta, spd_delta, hdg_delta):
            if not math.isfinite(val):
                raise ValueError("trajectory goal deltas must be finite")

        with self._lock:
            cur = self._flight_jobs.get(name)
            if cur and cur.get("running"):
                raise RuntimeError("a flight test job is already running for this run")
            job: Dict[str, Any] = {
                "running": True,
                "checkpoint": ckpt_name,
                "started_at": time.time(),
                "finished_at": None,
                "returncode": None,
                "error": None,
                "trajectory": None,
            }
            self._flight_jobs[name] = job

        def _worker() -> None:
            env = dict(os.environ)
            env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
            cmd = [
                sys.executable, "-u", "-m", "autopilot", "eval",
                "--checkpoint", str(ckpt_path),
                "--trajectory",
                "--alt-delta", str(alt_delta),
                "--spd-delta", str(spd_delta),
                "--hdg-delta", str(hdg_delta),
            ]
            if perturbed:
                cmd.append("--perturbed")
            traj = None
            err = None
            try:
                proc = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, timeout=60)
                rc = proc.returncode
                if rc == 0:
                    traj = json.loads((proc.stdout or "").strip().splitlines()[-1])
                else:
                    err = (proc.stderr or proc.stdout or f"exit {rc}").strip()
            except Exception as exc:  # noqa: BLE001
                rc = -1
                err = f"{type(exc).__name__}: {exc}"
            with self._lock:
                job["running"] = False
                job["finished_at"] = time.time()
                job["returncode"] = rc
                job["error"] = err
                job["trajectory"] = traj

        threading.Thread(target=_worker, name=f"flight-{name}", daemon=True).start()
        return {"ok": True, "job": dict(job)}

    def _resolve_any_ckpt(self, rel_or_name: str) -> Optional[Path]:
        raw = str(rel_or_name or "").strip()
        if not raw:
            return None
        if "/" in raw:
            run_part, ckpt_part = raw.split("/", 1)
            return self._resolve_ckpt_path(run_part, ckpt_part)
        raise ValueError(f"expected '<run>/<ckpt>.pt', got {raw!r}")

    def list_all_checkpoints(self) -> List[Dict[str, str]]:
        out: List[Dict[str, str]] = []
        for r in self._list_rm.list_runs():
            cdir = self.runs_dir / r.name / "checkpoints"
            if not cdir.exists():
                continue
            for fn in ("best.pt", "latest.pt", "stage_1_done.pt", "stage_2_done.pt", "stage_3_done.pt", "stage_4_done.pt"):
                p = cdir / fn
                if p.exists():
                    out.append({"label": f"{r.name}/{fn}", "run": r.name, "name": fn})
        return out

    def flight_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "ok": True,
                "checkpoints": self.list_all_checkpoints(),
                "mission_job": dict(self._mission_job) if self._mission_job else None,
                "bench_job": dict(self._bench_job) if self._bench_job else None,
            }

    def start_mission_replay(self, body: Dict[str, Any]) -> Dict[str, Any]:
        goal_p = self._resolve_any_ckpt(body.get("goal_ckpt") or "")
        ils_p = self._resolve_any_ckpt(body.get("ils_ckpt") or "")
        dist_m = float(body.get("dist_m", 4800.0))
        lat_m = float(body.get("lat_m", 220.0))
        hdg_deg = float(body.get("hdg_deg", -25.0))
        crosswind_ms = float(body.get("crosswind_ms", 5.0))
        for v in (dist_m, lat_m, hdg_deg, crosswind_ms):
            if not math.isfinite(v):
                raise ValueError("mission parameters must be finite")

        with self._lock:
            if self._mission_job and self._mission_job.get("running"):
                raise RuntimeError("mission replay is already running")
            job: Dict[str, Any] = {"running": True, "error": None, "trajectory": None}
            self._mission_job = job

        def _worker() -> None:
            import tempfile
            env = dict(os.environ)
            env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
            traj, err = None, None
            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
                tmp_path = tf.name
            cmd = [
                sys.executable, "-u", "-m", "autopilot", "mission",
                "--dist", str(dist_m), "--lat", str(lat_m),
                "--hdg", str(hdg_deg), "--crosswind", str(crosswind_ms),
                "--json-out", tmp_path,
            ]
            if goal_p is not None:
                cmd += ["--goal-checkpoint", str(goal_p)]
            if ils_p is not None:
                cmd += ["--ils-checkpoint", str(ils_p)]
            try:
                proc = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, timeout=90)
                if proc.returncode == 0:
                    traj = json.loads(Path(tmp_path).read_text())
                else:
                    err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
            except Exception as exc:  # noqa: BLE001
                err = f"{type(exc).__name__}: {exc}"
            finally:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            with self._lock:
                job["running"] = False
                job["error"] = err
                job["trajectory"] = traj

        threading.Thread(target=_worker, name="mission-replay", daemon=True).start()
        return {"ok": True, "job": dict(job)}

    def start_benchmark_job(self, body: Dict[str, Any]) -> Dict[str, Any]:
        ils_p = self._resolve_any_ckpt(body.get("ils_ckpt") or "")
        episodes = max(10, min(2000, int(body.get("episodes", 200))))
        crosswind_ms = float(body.get("crosswind_ms", 8.0))
        wind_shear_ms = float(body.get("wind_shear_ms", 3.5))
        lat_offset_m = float(body.get("lat_offset_m", 220.0))
        for v in (crosswind_ms, wind_shear_ms, lat_offset_m):
            if not math.isfinite(v):
                raise ValueError("benchmark parameters must be finite")

        with self._lock:
            if self._bench_job and self._bench_job.get("running"):
                raise RuntimeError("benchmark is already running")
            job: Dict[str, Any] = {"running": True, "error": None, "report": None}
            self._bench_job = job

        def _worker() -> None:
            env = dict(os.environ)
            env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
            cmd = [
                sys.executable, "-u", "-m", "autopilot", "benchmark",
                "--episodes", str(episodes),
                "--crosswind", str(crosswind_ms),
                "--wind-shear", str(wind_shear_ms),
                "--lat-offset", str(lat_offset_m),
                "--json",
            ]
            if ils_p is not None:
                cmd += ["--ils-checkpoint", str(ils_p)]
            rep, err = None, None
            try:
                proc = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, timeout=180)
                if proc.returncode == 0:
                    rep = json.loads((proc.stdout or "").strip().splitlines()[-1])
                else:
                    err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
            except Exception as exc:  # noqa: BLE001
                err = f"{type(exc).__name__}: {exc}"
            with self._lock:
                job["running"] = False
                job["error"] = err
                job["report"] = rep

        threading.Thread(target=_worker, name="bench-job", daemon=True).start()
        return {"ok": True, "job": dict(job)}

    def control_run(self, name: str, body: Dict[str, Any]) -> Dict[str, Any]:
        mgr = self._manager(name)
        d = mgr.run_dir()
        if d is None or not d.exists():
            raise FileNotFoundError(f"run {name!r} not found")
        cmd = str(body.get("cmd") or "").strip()
        if not cmd:
            raise ValueError("missing 'cmd'")

        if cmd in ("pause", "resume", "save", "eval", "stop"):
            mgr.send({"cmd": cmd})
            return {"ok": True, "cmd": cmd}
        if cmd == "sigterm":
            mgr.terminate()
            return {"ok": True, "cmd": cmd}
        if cmd == "kill":
            mgr.kill()
            return {"ok": True, "cmd": cmd}
        if cmd == "stage":
            stage = int(body["value"])
            if not (1 <= stage <= len(STAGES)):
                raise ValueError("stage must be between 1 and 5")
            mgr.send({"cmd": "stage", "value": stage})
            return {"ok": True, "cmd": "stage", "value": stage}
        if cmd == "budget":
            raw_b = body.get("value", body.get("total_timesteps"))
            if isinstance(raw_b, bool) or raw_b is None:
                raise ValueError("budget value must be an integer")
            bval = int(float(raw_b))
            if not (1_000_000 <= bval <= 10_000_000_000_000):
                raise ValueError("budget out of range [1_000_000, 10_000_000_000_000]")
            mgr.send({"cmd": "budget", "value": bval, "source": "ui"})
            return {"ok": True, "cmd": "budget", "value": bval}
        if cmd == "load":
            ckpt = str(body.get("name") or "")
            if not _CKPT_NAME_RE.fullmatch(ckpt) or ".." in ckpt or not (d / "checkpoints" / ckpt).exists():
                raise ValueError(f"unknown checkpoint {ckpt!r}")
            mgr.send({"cmd": "load", "name": ckpt})
            return {"ok": True, "cmd": "load", "name": ckpt}
        if cmd == "eval_checkpoint":
            ckpt = str(body.get("name") or "")
            return self._start_eval_job(name, ckpt)
        if cmd == "flight_test":
            return self._start_flight_test_job(name, body)
        if cmd == "set":
            pname = str(body.get("name") or "")
            if pname not in LIVE_PARAMS:
                raise ValueError(f"parameter {pname!r} is not live-adjustable")
            p = PARAM_BY_NAME[pname]
            raw_val = body.get("value")
            if p.type is bool:
                val = raw_val if isinstance(raw_val, bool) else parse_value(p, str(raw_val))
            else:
                val = check_bound(pname, float(raw_val) if not isinstance(raw_val, str) else parse_value(p, raw_val), PARAM_BOUNDS)
                if p.type is int:
                    val = int(val)
            reason = str(body.get("reason") or "web ui")[:300]
            mgr.send({"cmd": "set", "name": pname, "value": val, "source": "ui", "reason": reason})
            return {"ok": True, "cmd": "set", "name": pname, "value": val}
        if cmd == "reward":
            updates = body.get("rewards")
            if isinstance(updates, dict):
                sent: Dict[str, float] = {}
                reason = str(body.get("reason") or "web ui batch")[:300]
                for rname, rval in updates.items():
                    v = check_bound(str(rname), float(rval), REWARD_BOUNDS)
                    sent[str(rname)] = v
                for rname, v in sent.items():
                    mgr.send({"cmd": "reward", "name": rname, "value": v, "source": "ui", "reason": reason})
                return {"ok": True, "cmd": "reward", "applied": sent}
            rname = str(body.get("name") or "")
            v = check_bound(rname, float(body.get("value")), REWARD_BOUNDS)
            reason = str(body.get("reason") or "web ui")[:300]
            mgr.send({"cmd": "reward", "name": rname, "value": v, "source": "ui", "reason": reason})
            return {"ok": True, "cmd": "reward", "name": rname, "value": v}
        raise ValueError(f"unsupported control command {cmd!r}")

    def agent_action(self, name: str, body: Dict[str, Any]) -> Dict[str, Any]:
        mgr = self._manager(name)
        d = mgr.run_dir()
        if d is None or not d.exists():
            raise FileNotFoundError(f"run {name!r} not found")
        runner = self._agent(name)
        action = str(body.get("action") or "").strip()

        if action == "start":
            runner.configure(
                url=body.get("url"),
                model=body.get("model"),
                interval=body.get("interval"),
                cooldown=body.get("cooldown"),
                apply=body.get("apply") if "apply" in body else None,
                directive=body.get("directive") if "directive" in body else None,
            )
            runner.start()
            return {"ok": True, "status": runner.status()}
        if action == "auto_connect":
            url = str(body.get("url") or runner.url or self.default_ollama_url).strip()
            ol = query_ollama(url)
            if ol.get("available"):
                with self._lock:
                    self._cached_rec_model = ol["recommended_model"]
            chosen_model = str(body.get("model") or "").strip() or ol["recommended_model"]
            apply_mode = bool(body.get("apply")) if "apply" in body else runner.apply
            runner.configure(
                url=url,
                model=chosen_model,
                interval=body.get("interval"),
                cooldown=body.get("cooldown"),
                apply=apply_mode,
                directive=body.get("directive") if "directive" in body else None,
            )
            runner.start(initial_wait=False)
            return {
                "ok": True,
                "ollama_ok": ol["available"],
                "ollama_error": ol.get("error"),
                "url": url,
                "model": chosen_model,
                "available_models": [m["name"] for m in ol.get("models", [])],
                "cycle": None,
                "status": runner.status(),
            }
        if action == "stop":
            runner.stop()
            return {"ok": True, "status": runner.status()}
        if action in ("mode", "set_apply"):
            if "apply" in body:
                runner.set_apply(bool(body["apply"]))
            elif "mode" in body:
                runner.set_apply(str(body["mode"]).lower() == "apply")
            else:
                runner.toggle_apply()
            return {"ok": True, "status": runner.status()}
        if action == "config":
            runner.configure(
                url=body.get("url"),
                model=body.get("model"),
                interval=body.get("interval"),
                cooldown=body.get("cooldown"),
                apply=body.get("apply") if "apply" in body else None,
                directive=body.get("directive") if "directive" in body else None,
            )
            return {"ok": True, "status": runner.status()}
        if action == "directive":
            text = runner.set_directive(str(body.get("directive") or ""))
            return {"ok": True, "directive": text, "status": runner.status()}
        if action == "chat":
            msg = str(body.get("message") or body.get("question") or "").strip()
            if not msg:
                raise ValueError("empty chat message")
            rep = runner.ask(msg)
            return {"ok": True, "reply": rep, "chat": runner.read_chat(limit=30), "status": runner.status()}
        if action == "clear_chat":
            runner.clear_chat()
            return {"ok": True, "chat": [], "status": runner.status()}
        if action == "apply_suggestion":
            tool_name = str(body.get("tool") or "").strip()
            if not tool_name:
                raise ValueError("missing 'tool'")
            res = runner.apply_suggested(tool_name, body.get("args") or {}, reason=str(body.get("reason") or ""))
            return {"ok": True, "result": res, "status": runner.status()}
        if action in ("run_cycle", "force"):
            out = runner.run_cycle()
            return {"ok": True, "cycle": out, "status": runner.status()}
        if action == "revert":
            target = body["index"] if "index" in body else body.get("change", -1)
            res = runner.revert_change(target, reason=str(body.get("reason") or ""))
            return {"ok": True, "revert": res, "status": runner.status()}
        raise ValueError(f"unsupported agent action {action!r}")


def make_handler(hub: WebHub):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_bytes(self, code: int, content_type: str, data: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, code: int, payload: Any) -> None:
            self._send_bytes(code, "application/json; charset=utf-8", _json_bytes(payload))

        def _read_json_body(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length") or "0")
            if length <= 0:
                return {}
            if length > 2_000_000:
                raise ValueError("request body too large")
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def _dispatch_error(self, exc: Exception) -> None:
            if isinstance(exc, FileNotFoundError):
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": str(exc)})
            elif isinstance(exc, RuntimeError):
                self._send_json(HTTPStatus.CONFLICT, {"ok": False, "error": str(exc)})
            elif isinstance(exc, (ValueError, KeyError, TypeError, json.JSONDecodeError)):
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
            else:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)
            try:
                if path == "/":
                    self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", HTML_PAGE.encode("utf-8"))
                    return
                if path == "/api/system":
                    ollama_url = qs.get("ollama_url", [None])[0]
                    self._send_json(HTTPStatus.OK, hub.system_info(ollama_url=ollama_url))
                    return
                if path == "/api/gpu":
                    self._send_json(HTTPStatus.OK, hub.gpu_snapshot())
                    return
                if path == "/api/runs":
                    self._send_json(HTTPStatus.OK, hub.list_runs())
                    return
                if path == "/api/flight/status":
                    self._send_json(HTTPStatus.OK, hub.flight_status())
                    return
                m_state = re.fullmatch(r"/api/run/([^/]+)/state", path)
                if m_state:
                    name = urllib.parse.unquote(m_state.group(1))
                    self._send_json(HTTPStatus.OK, hub.run_state(name))
                    return
                m_log = re.fullmatch(r"/api/run/([^/]+)/log", path)
                if m_log:
                    name = urllib.parse.unquote(m_log.group(1))
                    lines = int(qs.get("lines", ["200"])[0])
                    self._send_json(HTTPStatus.OK, hub.run_log(name, lines=lines))
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"unknown endpoint {path}"})
            except Exception as exc:  # noqa: BLE001
                self._dispatch_error(exc)

        def do_POST(self) -> None:  # noqa: N802
            path = urllib.parse.urlparse(self.path).path
            try:
                body = self._read_json_body()
                if path == "/api/run/launch":
                    self._send_json(HTTPStatus.OK, hub.launch_run(body))
                    return
                if path == "/api/flight/mission":
                    self._send_json(HTTPStatus.OK, hub.start_mission_replay(body))
                    return
                if path == "/api/flight/benchmark":
                    self._send_json(HTTPStatus.OK, hub.start_benchmark_job(body))
                    return
                m_ctrl = re.fullmatch(r"/api/run/([^/]+)/control", path)
                if m_ctrl:
                    name = urllib.parse.unquote(m_ctrl.group(1))
                    self._send_json(HTTPStatus.OK, hub.control_run(name, body))
                    return
                m_agent = re.fullmatch(r"/api/run/([^/]+)/agent", path)
                if m_agent:
                    name = urllib.parse.unquote(m_agent.group(1))
                    self._send_json(HTTPStatus.OK, hub.agent_action(name, body))
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"unknown endpoint {path}"})
            except Exception as exc:  # noqa: BLE001
                self._dispatch_error(exc)

    return Handler


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Autopilot Control Deck</title>
<style>
:root{
  --bg:#0b0f16; --panel:#121824; --panel2:#182030; --border:#273246;
  --text:#e6edf7; --muted:#8b9bb4; --acc:#38bdf8; --ok:#22c55e; --warn:#f59e0b; --bad:#ef4444;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;font-size:13px;line-height:1.45}
button,input,select{font:inherit;color:var(--text);background:var(--panel2);border:1px solid var(--border);border-radius:6px;padding:5px 9px}
button{cursor:pointer;transition:background .12s,border-color .12s}
button:hover{border-color:var(--acc);background:#1e293b}
button.primary{background:#0284c7;border-color:#0ea5e9;color:#fff;font-weight:600}
button.primary:hover{background:#0369a1}
button.ok{background:#15803d;border-color:#22c55e;color:#fff}
button.warn{background:#b45309;border-color:#f59e0b;color:#fff}
button.bad{background:#991b1b;border-color:#ef4444;color:#fff}
button.small{padding:3px 7px;font-size:11px}
button:disabled{opacity:.45;cursor:not-allowed}
.mono{font-family:var(--mono)}
.muted{color:var(--muted)}
.app{display:grid;grid-template-rows:auto auto 1fr;min-height:100vh}
.topbar{display:grid;grid-template-columns:minmax(220px,auto) 1fr auto;gap:12px;align-items:center;padding:10px 16px;background:var(--panel);border-bottom:1px solid var(--border);position:sticky;top:0;z-index:20}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.pill{display:inline-flex;align-items:center;gap:5px;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:600;border:1px solid var(--border);background:var(--panel2);font-family:var(--mono)}
.pill.running{color:var(--ok);border-color:rgba(34,197,94,.4)}
.pill.paused,.pill.starting,.pill.sleeping{color:var(--warn);border-color:rgba(245,158,11,.4)}
.pill.error,.pill.dead,.pill.crashed{color:var(--bad);border-color:rgba(239,68,68,.4)}
.pill.finished,.pill.stopped{color:var(--acc);border-color:rgba(56,189,248,.4)}
.prog-wrap{display:flex;flex-direction:column;gap:4px;min-width:260px}
.prog-bar{height:8px;background:#090d14;border:1px solid var(--border);border-radius:99px;overflow:hidden}
.prog-fill{height:100%;background:linear-gradient(90deg,#0284c7,#22c55e);width:0%;transition:width .25s}
.tabs{display:flex;gap:4px;padding:8px 16px 0;background:var(--panel);border-bottom:1px solid var(--border);overflow-x:auto}
.tab{padding:8px 14px;border-radius:8px 8px 0 0;border:1px solid transparent;border-bottom:none;background:transparent;color:var(--muted);font-weight:600}
.tab.active{background:var(--bg);color:var(--acc);border-color:var(--border)}
.main{padding:14px 16px;display:none}
.main.active{display:block}
.grid{display:grid;gap:12px}
.g2{grid-template-columns:repeat(auto-fit,minmax(360px,1fr))}
.g3{grid-template-columns:repeat(auto-fit,minmax(280px,1fr))}
.g4{grid-template-columns:repeat(auto-fit,minmax(175px,1fr))}
.card{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:12px}
.card h3{margin:0 0 10px;font-size:13px;color:var(--acc);display:flex;justify-content:space-between;align-items:center}
.kpi{background:var(--panel2);border:1px solid var(--border);border-radius:8px;padding:8px 10px}
.kpi .lbl{font-size:11px;color:var(--muted)}
.kpi .val{font-size:17px;font-weight:700;font-family:var(--mono);margin-top:2px}
svg.chart{width:100%;height:195px;display:block;background:#090d14;border:1px solid var(--border);border-radius:8px;cursor:crosshair}
svg.barchart{width:100%;height:245px;display:block;background:#090d14;border:1px solid var(--border);border-radius:8px}
.chart-tip{position:fixed;pointer-events:none;background:rgba(15,23,42,.96);border:1px solid var(--acc);border-radius:6px;padding:6px 9px;font-size:11.5px;font-family:var(--mono);color:var(--text);z-index:60;display:none;white-space:pre;box-shadow:0 6px 18px rgba(0,0,0,.45)}
table{width:100%;border-collapse:collapse;font-size:12px}
th,td{padding:6px 8px;border-bottom:1px solid var(--border);text-align:left;vertical-align:middle}
th{color:var(--muted);font-weight:600;font-size:11px;text-transform:uppercase}
.dirty{border-color:var(--warn)!important;box-shadow:0 0 0 1px rgba(245,158,11,.35)}
.logbox{background:#090d14;border:1px solid var(--border);border-radius:8px;padding:10px;font-family:var(--mono);font-size:11.5px;height:420px;overflow:auto;white-space:pre-wrap;word-break:break-word}
.feed{max-height:360px;overflow:auto;display:flex;flex-direction:column;gap:6px}
.feed-item{background:var(--panel2);border:1px solid var(--border);border-radius:6px;padding:7px 9px;font-size:12px}
.seg{display:inline-flex;border:1px solid var(--border);border-radius:6px;overflow:hidden}
.seg button{border:none;border-radius:0;background:var(--panel2);padding:5px 10px}
.seg button.active{background:#0284c7;color:#fff;font-weight:600}
.flash{position:fixed;bottom:14px;right:16px;padding:9px 14px;border-radius:8px;background:var(--panel2);border:1px solid var(--acc);color:var(--text);z-index:50;display:none;max-width:480px}
@media(max-width:980px){.topbar{grid-template-columns:1fr}}
</style>
</head>
<body>
<div class="app">
  <header class="topbar">
    <div class="row">
      <strong style="color:var(--acc);letter-spacing:.3px">AUTOPILOT C172</strong>
      <select id="runSelect" style="min-width:190px"></select>
      <span id="runState" class="pill">idle</span>
      <span id="runPid" class="pill mono">PID -</span>
      <span id="runStage" class="pill">Stage 1</span>
    </div>
    <div class="prog-wrap">
      <div class="row" style="justify-content:space-between;font-size:11.5px">
        <span id="progText" class="mono">0 / 0 (0.0%)</span>
        <span id="spsText" class="mono">0 sps</span>
        <span id="gpuText" class="mono muted">GPU: -</span>
      </div>
      <div class="prog-bar"><div id="progFill" class="prog-fill"></div></div>
    </div>
    <div class="row">
      <button class="primary" onclick="quickStart()">Start</button>
      <button id="btnPause" onclick="togglePause()">Pause</button>
      <button onclick="sendControl({cmd:'eval'})">Eval</button>
      <button class="warn" onclick="sendControl({cmd:'stop'})">Stop</button>
      <button class="bad" onclick="killRun()">Kill</button>
    </div>
  </header>

  <nav class="tabs" id="tabBar">
    <button class="tab active" data-tab="telemetry">Телеметрия и графики</button>
    <button class="tab" data-tab="ppo">PPO и Curriculum</button>
    <button class="tab" data-tab="rewards">Веса награды</button>
    <button class="tab" data-tab="agent">Qwen-супервайзер</button>
    <button class="tab" data-tab="checkpoints">Чекпоинты и Логи</button>
    <button class="tab" data-tab="flight">Посадка, Replay и Бенчмарк</button>
  </nav>

  <section id="tab-telemetry" class="main active">
    <div class="row" style="justify-content:space-between;margin-bottom:10px">
      <div class="row">
        <label class="muted" for="chartWindow">Окно графиков:</label>
        <select id="chartWindow" onchange="if(lastState) renderState(lastState)">
          <option value="after_rollback" selected>Актуальная ветка (после отката)</option>
          <option value="stage">Только текущий Stage</option>
          <option value="150">Последние 150 апдейтов</option>
          <option value="400">Последние 400 апдейтов</option>
          <option value="all">Весь файл</option>
        </select>
      </div>
      <span id="chartScopeInfo" class="mono muted" style="font-size:11.5px">-</span>
    </div>
    <div class="grid g4" id="kpiGrid" style="margin-bottom:12px"></div>
    <div class="grid g2">
      <div class="card"><h3>ep_return <span id="lbl-ret" class="mono muted">-</span></h3><svg id="chart-ret" class="chart"></svg></div>
      <div class="card"><h3>success (train) и eval score <span id="lbl-succ" class="mono muted">-</span></h3><svg id="chart-succ" class="chart"></svg></div>
      <div class="card"><h3>Ошибки: |alt| м · |hdg| ° (лев.) / |spd| м/с (прав.) <span id="lbl-err" class="mono muted">-</span></h3><svg id="chart-err" class="chart"></svg></div>
      <div class="card"><h3>entropy (лев.) и approx_kl (прав.) <span id="lbl-entkl" class="mono muted">-</span></h3><svg id="chart-entkl" class="chart"></svg></div>
      <div class="card"><h3>value_loss (лев.) и explained_var (прав.) <span id="lbl-val" class="mono muted">-</span></h3><svg id="chart-val" class="chart"></svg></div>
      <div class="card"><h3>reward_terms (последний апдейт) <span id="lbl-terms" class="mono muted">-</span></h3><svg id="chart-terms" class="barchart"></svg></div>
    </div>
  </section>

  <section id="tab-ppo" class="main">
    <div class="grid g2">
      <div class="card">
        <h3>Живые параметры PPO &amp; Curriculum (через control.jsonl)</h3>
        <div class="row" style="margin-bottom:8px">
          <span class="muted">Этап (Stage):</span>
          <div id="stageButtons" class="row"></div>
        </div>
        <div class="row" style="margin-bottom:10px">
          <span class="muted">Лимит шагов (бюджет):</span>
          <span id="curBudgetText" class="pill mono">-</span>
          <input id="liveBudgetInp" type="number" step="1000000000" value="1000000000000" style="width:140px">
          <button class="small primary" onclick="sendBudget(Number($('liveBudgetInp').value))">Set</button>
          <button class="small" onclick="sendBudget(100000000000)">100B</button>
          <button class="small ok" onclick="sendBudget(1000000000000)">1T</button>
        </div>
        <table><thead><tr><th>Параметр</th><th>Текущее</th><th>Новое значение</th></tr></thead>
        <tbody id="liveParamsBody"></tbody></table>
      </div>
      <div class="card">
        <h3>Запуск нового прогона / Resume</h3>
        <div class="row" style="margin-bottom:10px">
          <button class="primary" onclick="launchFromForm(false)">Запустить новый</button>
          <button class="ok" onclick="launchFromForm(true)">Продолжить (--resume auto)</button>
          <select id="presetSelect" onchange="if(this.value) applyLaunchPreset(this.value)">
            <option value="">Пресет P100...</option>
            <option value="p100_standard">Стандарт (2048 · 50M)</option>
            <option value="p100_fast">Быстрый P100 (8192 · 250M)</option>
            <option value="p100_turbo">Турбо 12GB (16384 / 65536 · 1T)</option>
          </select>
        </div>
        <div id="launchForm" class="grid" style="grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:8px"></div>
      </div>
    </div>
  </section>

  <section id="tab-rewards" class="main">
    <div class="card">
      <h3>Веса награды (REWARD_BOUNDS)
        <div class="row">
          <select id="rewardPresetSelect" onchange="if(this.value) applyRewardPreset(this.value)">
            <option value="">Пресет весов...</option>
            <option value="default">Стандарт</option>
            <option value="smooth">Плавное управление</option>
            <option value="altitude">Жёсткое удержание высоты</option>
            <option value="soft">Мягкие штрафы</option>
          </select>
          <button class="primary" onclick="sendRewardBatch()">Применить веса</button>
        </div>
      </h3>
      <table><thead><tr><th>Вес</th><th>Текущее</th><th>Границы</th><th>Новое значение</th></tr></thead>
      <tbody id="rewardTableBody"></tbody></table>
    </div>
  </section>

  <section id="tab-agent" class="main">
    <div class="grid g2" style="margin-bottom:12px">
      <div class="card">
        <h3>Управление Qwen-супервайзером (Ollama)
          <div class="row">
            <span id="agentModelBadge" class="pill mono">-</span>
            <span id="agentStatePill" class="pill">idle</span>
          </div>
        </h3>
        <div class="row" style="margin-bottom:10px">
          <button class="primary" onclick="agentAutoConnect()">⚡ Подключить Qwen и запустить</button>
          <button class="ok" onclick="agentForceCycle()">🔍 Диагностика сейчас</button>
          <button class="small" onclick="refreshSystem()">🔄 Модели Ollama</button>
          <span id="agentTimers" class="mono muted" style="font-size:11.5px">-</span>
        </div>
        <div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:8px;margin-bottom:10px">
          <label>Ollama URL<br><input id="agUrl" style="width:100%" value="http://127.0.0.1:11434/v1"></label>
          <label>Модель Ollama<br><select id="agModelSelect" style="width:100%"></select></label>
          <label>Ручное имя модели<br><input id="agModelCustom" style="width:100%" placeholder="если нет в списке"></label>
          <label>Интервал (сек)<br><input id="agInterval" type="number" style="width:100%" value="300"></label>
          <label>Cooldown (сек)<br><input id="agCooldown" type="number" style="width:100%" value="120"></label>
          <div>Режим работы<br>
            <div class="seg" id="agModeSeg">
              <button data-mode="off" onclick="setAgentMode('off')">Off</button>
              <button data-mode="dry" onclick="setAgentMode('dry')">Dry-Run</button>
              <button data-mode="apply" onclick="setAgentMode('apply')">Auto-Apply</button>
            </div>
          </div>
        </div>
        <div class="kpi" style="margin-bottom:10px">
          <div class="row" style="justify-content:space-between;margin-bottom:4px">
            <span class="lbl">Постоянная директива для Qwen (учитывается в каждом цикле и чате)</span>
            <div class="row">
              <button class="small" onclick="applyDirectivePreset('stage3')">Стабильный S3</button>
              <button class="small" onclick="applyDirectivePreset('ils')">Фокус на ILS</button>
              <button class="small" onclick="applyDirectivePreset('watch')">Только наблюдать</button>
            </div>
          </div>
          <textarea id="agDirective" rows="2" style="width:100%;background:var(--panel);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:6px;font-size:12px" placeholder="Например: удерживай lr <= 5e-5 на Stage 3, при падении eval ниже 0.65 предлагай откат на best.pt"></textarea>
        </div>
        <div class="row">
          <button class="primary" onclick="saveAgentConfig()">Сохранить настройки и директиву</button>
          <span id="ollamaInfo" class="muted mono"></span>
        </div>
        <div id="agentSummary" class="kpi" style="margin-top:10px">
          <div class="lbl">Последнее рассуждение / рекомендации (1 клик)</div>
          <div id="agentReason" class="mono" style="margin-top:4px;font-size:12px">-</div>
          <div id="agentSuggestions" class="feed" style="margin-top:8px;max-height:170px"></div>
        </div>
      </div>

      <div class="card">
        <h3>Диалог с Qwen по текущему прогону
          <button class="small" onclick="clearAgentChat()">Очистить чат</button>
        </h3>
        <div class="row" style="margin-bottom:8px">
          <button class="small" onclick="askQwenQuick('Дай краткий разбор: как сейчас идёт обучение, что с eval и энтропией?')">Разбор сейчас</button>
          <button class="small" onclick="askQwenQuick('Почему оценка eval на текущем этапе так себя ведёт и какие параметры стоит подкрутить?')">Что подкрутить?</button>
          <button class="small" onclick="askQwenQuick('Нужен ли сейчас откат на best.pt или продолжаем?')">Нужен ли откат?</button>
          <button class="small" onclick="askQwenQuick('Готовы ли мы переходить к обучению ILS-посадки или лучше дожать этап?')">Пора ли на ILS?</button>
        </div>
        <div id="agChatFeed" class="feed" style="height:260px;margin-bottom:8px"></div>
        <div class="row">
          <input id="agChatInput" style="flex:1;min-width:200px" placeholder="Спроси Qwen про метрики, lr, reward_terms, откат или ILS..." onkeydown="if(event.key==='Enter') sendAgentChat()">
          <button id="agChatBtn" class="primary" onclick="sendAgentChat()">Спросить Qwen</button>
        </div>
      </div>
    </div>

    <div class="grid g2">
      <div class="card">
        <h3>Лента changes.jsonl (с откатом конкретных правок)</h3>
        <div id="changesFeed" class="feed"></div>
      </div>
      <div class="card">
        <h3>Аудит-лог agent.jsonl
          <label class="muted" style="font-size:11px;font-weight:400"><input id="agHideReadOnly" type="checkbox" checked onchange="if(lastState) renderState(lastState)"> скрывать чтения</label>
        </h3>
        <div id="agentFeed" class="feed"></div>
      </div>
    </div>
  </section>

  <section id="tab-checkpoints" class="main">
    <div class="grid g2">
      <div class="card">
        <h3>Чекпоинты (checkpoints/*.pt)</h3>
        <div class="row" style="margin-bottom:8px;font-size:12px">
          <span class="muted">Цель полётного теста:</span>
          <label>ΔH м <input id="ftAlt" type="number" step="any" value="0" style="width:66px"></label>
          <label>ΔV м/с <input id="ftSpd" type="number" step="any" value="0" style="width:66px"></label>
          <label>ΔКурс ° <input id="ftHdg" type="number" step="any" value="0" style="width:66px"></label>
          <label><input id="ftPert" type="checkbox"> Возмущение</label>
        </div>
        <table><thead><tr><th>Файл</th><th>Размер</th><th>Изменён</th><th>Действия</th></tr></thead>
        <tbody id="ckptBody"></tbody></table>
        <div id="evalJobBox" class="kpi" style="margin-top:10px;display:none">
          <div class="lbl" id="evalJobTitle">Eval</div>
          <pre id="evalJobOut" class="mono" style="margin:6px 0 0;white-space:pre-wrap;font-size:11.5px"></pre>
        </div>
        <div id="flightJobBox" class="kpi" style="margin-top:10px;display:none">
          <div class="lbl" id="flightJobTitle">Полётный тест (траектория)</div>
          <div id="flightJobMeta" class="mono" style="margin:4px 0 8px;font-size:11.5px"></div>
          <div class="grid" style="gap:8px">
            <svg id="traj-altspd" class="chart"></svg>
            <svg id="traj-att" class="chart"></svg>
            <svg id="traj-ctrl" class="chart"></svg>
          </div>
        </div>
      </div>
      <div class="card">
        <h3>Живой train.log
          <div class="row">
            <input id="logFilter" placeholder="Фильтр (напр. [eval], error)..." style="width:180px">
            <select id="logLines"><option>100</option><option selected>200</option><option>500</option><option>1000</option></select>
            <label style="font-size:11.5px"><input id="logFollow" type="checkbox" checked> Auto-scroll</label>
          </div>
        </h3>
        <div id="logBox" class="logbox"></div>
      </div>
    </div>
  </section>

  <section id="tab-flight" class="main">
    <div class="grid g2" style="margin-bottom:12px">
      <div class="card">
        <h3>Симуляция полной миссии (Маршрут → Захват ILS → Посадка → Пробег)</h3>
        <div class="row" style="margin-bottom:8px">
          <label>Goal-модель <select id="rpGoalCkpt"><option value="">(нет)</option></select></label>
          <label>ILS-модель <select id="rpIlsCkpt"><option value="">(резервный PID)</option></select></label>
        </div>
        <div class="row" style="margin-bottom:10px">
          <label>Дист. м <input id="rpDist" type="number" value="4800" style="width:78px"></label>
          <label>Смещ. м <input id="rpLat" type="number" value="220" style="width:70px"></label>
          <label>Курс ° <input id="rpHdg" type="number" value="-25" style="width:64px"></label>
          <label>Бок. ветер м/с <input id="rpWind" type="number" step="0.5" value="5" style="width:66px"></label>
          <button class="primary" onclick="runMissionReplay()">▶ Запустить Replay</button>
        </div>
        <div id="rpSummary" class="kpi" style="margin-bottom:8px"><div class="lbl">Статус миссии</div><div class="val mono" style="font-size:13px">Нажмите «▶ Запустить Replay»</div></div>
        <div id="rpPlayerRow" class="row" style="display:none">
          <button class="small ok" id="rpPlayBtn" onclick="toggleReplayPlay()">▶ / ⏸</button>
          <input id="rpScrub" type="range" min="0" max="0" value="0" style="flex:1" oninput="setReplayIdx(Number(this.value))">
          <span id="rpFrameInfo" class="mono muted" style="font-size:11.5px">-</span>
        </div>
      </div>

      <div class="card">
        <h3>Стресс-бенчмарк для защиты: PPO против классического PID</h3>
        <div class="row" style="margin-bottom:10px">
          <label>ILS-чекпоинт <select id="bmIlsCkpt"><option value="">(только PID)</option></select></label>
          <label>Эпизоды <input id="bmEpisodes" type="number" value="200" min="10" max="2000" style="width:72px"></label>
          <label>Ветер м/с <input id="bmWind" type="number" step="0.5" value="8" style="width:62px"></label>
          <label>Сдвиг м/с <input id="bmShear" type="number" step="0.5" value="3.5" style="width:62px"></label>
          <label>±Смещ. м <input id="bmLat" type="number" value="220" style="width:66px"></label>
          <button class="warn" onclick="runStressBench()">Запустить бенчмарк</button>
        </div>
        <div id="bmStatus" class="muted mono" style="margin-bottom:6px">Готово к запуску</div>
        <table>
          <thead><tr><th>Пилот</th><th>Успех %</th><th>Выжив. %</th><th>|Δоси| м</th><th>|vz| кас.</th><th>|ΔTDZ| м</th><th>Расход рулей</th></tr></thead>
          <tbody id="bmBody"><tr><td colspan="7" class="muted">Нет результатов</td></tr></tbody>
        </table>
      </div>
    </div>

    <div class="grid g2">
      <div class="card"><h3>Вид сверху на створ ВПП (LOC · полоса 1900×45 м) <span id="lbl-rwy-top" class="mono muted">-</span></h3><svg id="rwy-top" class="chart"></svg></div>
      <div class="card"><h3>Профиль снижения (глиссада 3° · GS) <span id="lbl-rwy-gs" class="mono muted">-</span></h3><svg id="rwy-gs" class="chart"></svg></div>
      <div class="card"><h3>Отклонение рулей (elev · ail · rud · thr) <span id="lbl-rp-ctrl" class="mono muted">-</span></h3><svg id="rp-ctrl" class="chart"></svg></div>
      <div class="card"><h3>Скорость IAS, вертикальная vz и крен <span id="lbl-rp-spd" class="mono muted">-</span></h3><svg id="rp-spd" class="chart"></svg></div>
    </div>
  </section>
</div>
<div id="flash" class="flash"></div>
<div id="chartTip" class="chart-tip"></div>

<script>
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let sysInfo = null, currentRun = null, lastState = null, activeTab = "telemetry";

function flash(msg, isErr=false){
  const el = $("flash");
  el.textContent = msg;
  el.style.borderColor = isErr ? "var(--bad)" : "var(--acc)";
  el.style.display = "block";
  clearTimeout(flash._t);
  flash._t = setTimeout(()=>{ el.style.display = "none"; }, 4200);
}

async function api(url, opts){
  const res = await fetch(url, opts);
  const data = await res.json();
  if(!res.ok || data.ok === false) throw new Error(data.error || ("HTTP " + res.status));
  return data;
}

function fmtNum(x){
  if(x === null || x === undefined || !isFinite(x)) return "-";
  const a = Math.abs(x);
  if(a >= 1e12) return (x/1e12).toFixed(2)+"T";
  if(a >= 1e9) return (x/1e9).toFixed(2)+"B";
  if(a >= 1e6) return (x/1e6).toFixed(2)+"M";
  if(a >= 1e3) return (x/1e3).toFixed(1)+"k";
  return Math.abs(x) < 10 && x !== Math.round(x) ? x.toFixed(3) : String(Math.round(x));
}

function fmtBytes(b){
  if(b >= 1e6) return (b/1e6).toFixed(2)+" MB";
  if(b >= 1e3) return (b/1e3).toFixed(1)+" KB";
  return b + " B";
}

document.querySelectorAll(".tab").forEach(btn=>{
  btn.addEventListener("click", ()=>{
    activeTab = btn.dataset.tab;
    document.querySelectorAll(".tab").forEach(b=>b.classList.toggle("active", b === btn));
    document.querySelectorAll(".main").forEach(m=>m.classList.toggle("active", m.id === "tab-" + activeTab));
    if(activeTab === "checkpoints") pollLog();
  });
});

$("runSelect").addEventListener("change", ()=>{
  currentRun = $("runSelect").value || null;
  lastState = null;
  pollLog._lines = [];
  $("logBox").textContent = "";
  document.querySelectorAll("#rewardTableBody input.dirty").forEach(i => i.classList.remove("dirty"));
  poll();
});
$("logFilter").addEventListener("input", ()=>{ if(pollLog._lines) renderLog(pollLog._lines); });
$("logLines").addEventListener("change", ()=>pollLog());

function renderStageButtons(task){
  const byTask = sysInfo?.stages_by_task || {};
  const list = byTask[task || "goal"] || sysInfo?.stages || [];
  $("stageButtons").innerHTML = list.map(s =>
    `<button class="small" title="${esc(s.desc)}" onclick="sendControl({cmd:'stage',value:${s.stage}})">${s.stage}: ${esc(s.name)}</button>`
  ).join("");
}

function buildStaticUI(){
  renderStageButtons("goal");

  const liveRows = (sysInfo.params || []).filter(p => p.live).map(p => {
    const isBool = p.type === "bool";
    const inp = isBool
      ? `<select id="lp-${p.name}" data-name="${p.name}"><option value="true">on</option><option value="false">off</option></select>`
      : `<input id="lp-${p.name}" data-name="${p.name}" type="number" step="any" style="width:120px">`;
    return `<tr><td class="mono" title="${esc(p.help)}">${esc(p.name)}</td><td id="cur-lp-${p.name}" class="mono">-</td>
      <td>${inp} <button class="small primary" onclick="applyLiveInput('${p.name}','${p.type}')">Set</button></td></tr>`;
  }).join("");
  $("liveParamsBody").innerHTML = liveRows;

  $("launchForm").innerHTML = (sysInfo.params || []).map(p => {
    if(p.name === "task"){
      return `<label class="kpi"><span class="lbl">${esc(p.name)} (${esc(p.group)})</span><br>
        <select id="lf-task" style="width:100%;margin-top:3px" title="${esc(p.help)}">
          <option value="goal" ${p.default === "goal" ? "selected" : ""}>goal (курс/высота/скорость)</option>
          <option value="ils" ${p.default === "ils" ? "selected" : ""}>ils (посадка по ILS, 5 этапов)</option>
        </select></label>`;
    }
    if(p.type === "bool"){
      return `<label class="kpi"><span class="lbl">${esc(p.name)} (${esc(p.group)})</span><br>
        <input id="lf-${p.name}" type="checkbox" ${p.default ? "checked" : ""}> <span class="muted">${esc(p.help)}</span></label>`;
    }
    return `<label class="kpi"><span class="lbl">${esc(p.name)} (${esc(p.group)})</span><br>
      <input id="lf-${p.name}" value="${esc(p.default)}" style="width:100%;margin-top:3px" title="${esc(p.help)}"></label>`;
  }).join("");

  $("rewardTableBody").innerHTML = Object.entries(sysInfo.reward_bounds || {}).map(([k, [lo, hi]]) =>
    `<tr><td class="mono">${esc(k)}</td><td id="cur-rw-${k}" class="mono">-</td>
     <td class="mono muted">[${lo}, ${hi}]</td>
     <td><input id="rw-${k}" data-rw="${k}" type="number" step="any" min="${lo}" max="${hi}" style="width:120px"
          oninput="this.classList.add('dirty')"></td></tr>`
  ).join("");
}

function setOllamaModels(models, recommended, available, errMsg){
  const sel = $("agModelSelect");
  const prev = sel.value;
  const fallback = recommended || sysInfo?.default_model || "qwen2.5:7b-instruct";
  const opts = models && models.length ? models.slice() : [fallback];
  if(recommended && !opts.includes(recommended)) opts.unshift(recommended);
  sel.innerHTML = opts.map(m => `<option value="${esc(m)}">${esc(m)}${m === recommended ? " (рек.)" : ""}</option>`).join("");
  if(prev && opts.includes(prev)) sel.value = prev;
  else if(recommended && opts.includes(recommended)) sel.value = recommended;
  $("ollamaInfo").textContent = available ? `Ollama OK (${(models||[]).length} мод.)` : `Ollama недоступна (${errMsg || ""})`;
}

function renderGpu(gpu){
  const gpus = gpu?.gpus || [];
  if(gpus.length){
    const g = gpus[0];
    const avg = g.util_avg_pct ?? g.util_pct;
    const cur = g.util_pct;
    let utilStr = "-";
    if(avg !== null && avg !== undefined){
      utilStr = (cur !== null && cur !== undefined && Math.round(avg) !== Math.round(cur))
        ? `${Math.round(avg)}% (тек. ${Math.round(cur)}%)`
        : `${Math.round(avg)}%`;
    }
    $("gpuText").textContent = `GPU ${g.name}: ${utilStr} · ${g.mem_used_mb ?? "-"}/${g.mem_total_mb ?? "-"} MiB · ${g.temp_c ?? "-"}°C`;
  } else {
    $("gpuText").textContent = "GPU: недоступно (" + (gpu?.error || "no nvidia-smi") + ")";
  }
}

function updateSystemUI(sys){
  sysInfo = sys;
  renderGpu(sys.gpu);
  const ol = sys.ollama || {};
  const models = (ol.models || []).map(m => m.name);
  setOllamaModels(models, ol.recommended_model || sys.default_model, ol.available, ol.error);
}

async function refreshSystem(){
  try{
    const url = $("agUrl").value.trim();
    const sys = await api("/api/system" + (url ? "?ollama_url=" + encodeURIComponent(url) : ""));
    const first = !sysInfo;
    updateSystemUI(sys);
    if(first) buildStaticUI();
  }catch(e){ flash("System check: " + e.message, true); }
}

async function refreshRuns(){
  const data = await api("/api/runs");
  const runs = data.runs || [];
  const sel = $("runSelect");
  const wanted = currentRun || (runs[0] && runs[0].name) || "";
  sel.innerHTML = runs.length
    ? runs.map(r => `<option value="${esc(r.name)}">${esc(r.name)} [${esc(r.state)} · s${r.stage} · ${fmtNum(r.step)}]</option>`).join("")
    : `<option value="">(нет прогонов)</option>`;
  if(wanted && runs.some(r => r.name === wanted)){
    sel.value = wanted;
    currentRun = wanted;
  } else {
    currentRun = sel.value || null;
  }
}

function fmtStepShort(n){
  if(n === null || n === undefined || !isFinite(n)) return "";
  if(n >= 1e12) return (n/1e12).toFixed(2) + "T";
  if(n >= 1e9) return (n/1e9).toFixed(2) + "B";
  if(n >= 1e6) return (n/1e6).toFixed(1) + "M";
  if(n >= 1e3) return (n/1e3).toFixed(0) + "k";
  return String(Math.round(n));
}

function lastValid(arr, key){
  for(let i = arr.length - 1; i >= 0; i--){
    const v = arr[i]?.[key];
    if(v !== null && v !== undefined && isFinite(v)){
      return {val: v, row: arr[i], ago: arr.length - 1 - i};
    }
  }
  return null;
}

function sliceTelemetry(st){
  const trAll = st.train || [], evAll = st.evals || [], evsEvents = st.events || [];
  const mode = $("chartWindow") ? $("chartWindow").value : "after_rollback";
  let tr = trAll, evs = evAll, label = `${trAll.length} апд.`;

  if(mode === "after_rollback"){
    let cutIdx = 0;
    for(let i = 1; i < trAll.length; i++){
      if((trAll[i].update ?? 0) <= (trAll[i-1].update ?? 0)) cutIdx = i;
    }
    let rbTime = cutIdx > 0 ? (trAll[cutIdx].time || 0) - 0.5 : 0;
    for(let i = evsEvents.length - 1; i >= 0; i--){
      if(String(evsEvents[i].msg || "").startsWith("ROLLBACK")){
        rbTime = Math.max(rbTime, evsEvents[i].time || 0);
        break;
      }
    }
    if(cutIdx > 0 || rbTime > 0){
      tr = rbTime > 0 ? trAll.filter(r => (r.time || 0) >= rbTime) : trAll.slice(cutIdx);
      evs = rbTime > 0 ? evAll.filter(e => (e.time || 0) >= rbTime) : evAll;
      label = `после отката · ${tr.length} апд.`;
    }
  } else if(mode === "stage"){
    const curStage = (trAll[trAll.length - 1]?.stage) ?? st.status?.stage;
    let cutIdx = 0;
    for(let i = trAll.length - 1; i >= 0; i--){
      if(trAll[i].stage !== curStage){ cutIdx = i + 1; break; }
    }
    tr = trAll.slice(cutIdx);
    const minT = tr.length ? (tr[0].time || 0) : 0;
    evs = evAll.filter(e => (e.time || 0) >= minT);
    label = `Stage ${curStage ?? "?"} · ${tr.length} апд.`;
  } else if(mode === "150" || mode === "400"){
    const n = Number(mode);
    tr = trAll.slice(-n);
    const minT = tr.length ? (tr[0].time || 0) : 0;
    evs = evAll.filter(e => (e.time || 0) >= minT);
    label = `последние ${tr.length} из ${trAll.length} апд.`;
  }
  return {tr, evs, label};
}

const chartRegistry = {};

function hideChartTip(svgId){
  const tip = $("chartTip");
  if(tip) tip.style.display = "none";
  if(svgId){
    const hl = $(svgId + "-hl");
    if(hl) hl.style.display = "none";
  }
}

function attachChartHover(svgId){
  const svg = $(svgId);
  if(!svg || svg.dataset.hoverBound) return;
  svg.dataset.hoverBound = "1";
  svg.addEventListener("mousemove", ev => {
    const st = chartRegistry[svgId];
    if(!st || !st.n) return;
    const rect = svg.getBoundingClientRect();
    const xSvg = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * st.W;
    const t = Math.max(0, Math.min(1, (xSvg - st.pad.l) / Math.max(1, st.iw)));
    const idx = Math.max(0, Math.min(st.n - 1, Math.round(t * Math.max(1, st.n - 1))));
    const cx = st.sx(idx);
    const hl = $(svgId + "-hl");
    if(hl){ hl.setAttribute("x1", cx.toFixed(1)); hl.setAttribute("x2", cx.toFixed(1)); hl.style.display = "block"; }
    const m = (st.meta && st.meta[idx]) || {};
    const head = m.update !== undefined ? `upd ${m.update}${m.step ? " · " + fmtStepShort(m.step) : ""}${m.stage ? " · S" + m.stage : ""}` : `#${idx+1}`;
    const lines = [head];
    st.series.forEach(s => {
      let val = s.data[idx], note = "";
      if(val === null || val === undefined || !isFinite(val)){
        for(let off = 1; off <= 20; off++){
          if(idx - off >= 0 && isFinite(s.data[idx - off]) && s.data[idx - off] !== null){
            val = s.data[idx - off];
            const mu = st.meta?.[idx - off]?.update;
            note = mu !== undefined ? ` (посл. u${mu})` : " (посл.)";
            break;
          }
        }
      }
      const txt = (val !== null && val !== undefined && isFinite(val))
        ? val.toFixed(Math.abs(val) >= 10 ? 1 : (Math.abs(val) < 0.1 ? 4 : 3)) + note : "-";
      lines.push(`${s.label}: ${txt}`);
    });
    const tip = $("chartTip");
    if(tip){
      tip.textContent = lines.join("\n");
      tip.style.display = "block";
      tip.style.left = Math.min(window.innerWidth - 230, ev.clientX + 14) + "px";
      tip.style.top = Math.max(8, ev.clientY - 14) + "px";
    }
  });
  svg.addEventListener("mouseleave", () => hideChartTip(svgId));
}

function drawLineChart(svgId, series, opts={}){
  const svg = $(svgId);
  const hasRight = series.some(s => s.axis === 2 && s.data.some(v => v !== null && v !== undefined && isFinite(v)));
  const W = 520, H = 195, pad = {l:46, r:hasRight ? 48 : 14, t:18, b:24};
  const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;

  const valsOf = list => {
    const arr = [];
    list.forEach(s => s.data.forEach(v => { if(v !== null && v !== undefined && isFinite(v)) arr.push(v); }));
    return arr;
  };
  const leftSeries = hasRight ? series.filter(s => s.axis !== 2) : series;
  const rightSeries = hasRight ? series.filter(s => s.axis === 2) : [];
  const leftVals = valsOf(leftSeries);
  const rightVals = valsOf(rightSeries);
  if(!leftVals.length && !rightVals.length){
    chartRegistry[svgId] = null;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.innerHTML = `<text x="${W/2}" y="${H/2}" fill="#64748b" font-size="12" text-anchor="middle">нет данных</text>`;
    return;
  }

  const makeScale = (vals, customMin, customMax) => {
    if(!vals.length) return {ymin:0, ymax:1, sy:()=>pad.t + ih/2};
    let ymin = customMin !== undefined ? customMin : Math.min(...vals);
    let ymax = customMax !== undefined ? customMax : Math.max(...vals);
    if(ymin === ymax){ ymin -= 1; ymax += 1; }
    const ypad = (ymax - ymin) * 0.08;
    if(customMin === undefined) ymin -= ypad;
    if(customMax === undefined) ymax += ypad;
    return {ymin, ymax, sy: v => pad.t + ih - ((v - ymin) / (ymax - ymin)) * ih};
  };
  const s1 = makeScale(leftVals.length ? leftVals : rightVals, opts.ymin, opts.ymax);
  const s2 = makeScale(rightVals, opts.ymin2, opts.ymax2);
  const xLen = Math.max(1, ...series.map(s => s.data.length));
  const xMax = Math.max(1, xLen - 1);
  const sx = i => xLen > 1 ? pad.l + (i / xMax) * iw : pad.l + iw * 0.5;
  const fmtTick = v => v.toFixed(Math.abs(v)>=10 ? 1 : (Math.abs(v)<0.1 ? 4 : 3));

  let grid = "";
  for(let k=0; k<=3; k++){
    const v = s1.ymin + (s1.ymax - s1.ymin) * (k / 3);
    const y = s1.sy(v).toFixed(1);
    grid += `<line x1="${pad.l}" y1="${y}" x2="${W-pad.r}" y2="${y}" stroke="#1e293b" stroke-width="1"/>`;
    grid += `<text x="${pad.l-5}" y="${Number(y)+3}" fill="#64748b" font-size="10" text-anchor="end">${fmtTick(v)}</text>`;
    if(hasRight && rightVals.length){
      const v2 = s2.ymin + (s2.ymax - s2.ymin) * (k / 3);
      grid += `<text x="${W-pad.r+5}" y="${Number(y)+3}" fill="${rightSeries[0].color}" font-size="10" text-anchor="start">${fmtTick(v2)}</text>`;
    }
  }
  if(opts.refLine && opts.refLine.value >= s1.ymin && opts.refLine.value <= s1.ymax){
    const ry = s1.sy(opts.refLine.value).toFixed(1);
    grid += `<line x1="${pad.l}" y1="${ry}" x2="${W-pad.r}" y2="${ry}" stroke="${opts.refLine.color || '#94a3b8'}" stroke-dasharray="4,3" stroke-width="1" opacity="0.7"/>`;
    if(opts.refLine.label){
      grid += `<text x="${W-pad.r-3}" y="${Number(ry)-3}" fill="${opts.refLine.color || '#94a3b8'}" font-size="9.5" text-anchor="end">${esc(opts.refLine.label)}</text>`;
    }
  }

  const meta = opts.meta || [];
  let xAxis = "";
  if(meta.length > 1){
    for(let i = 1; i < meta.length; i++){
      if(meta[i]?.stage && meta[i-1]?.stage && meta[i].stage !== meta[i-1].stage){
        const vx = sx(i).toFixed(1);
        xAxis += `<line x1="${vx}" y1="${pad.t}" x2="${vx}" y2="${pad.t+ih}" stroke="#475569" stroke-dasharray="3,3" stroke-width="1"/>`;
        xAxis += `<text x="${Number(vx)+3}" y="${pad.t+10}" fill="#94a3b8" font-size="9.5">S${esc(meta[i].stage)}</text>`;
      }
    }
    const ticks = xLen <= 4 ? [...Array(xLen).keys()] : [0, Math.round(xMax/3), Math.round(2*xMax/3), xMax];
    ticks.forEach((idx, ti) => {
      const m = meta[idx];
      if(!m || m.update === undefined) return;
      const anchor = ti === 0 ? "start" : (ti === ticks.length - 1 ? "end" : "middle");
      const lbl = `u${m.update}${m.step ? " (" + fmtStepShort(m.step) + ")" : ""}`;
      xAxis += `<text x="${sx(idx).toFixed(1)}" y="${H-6}" fill="#64748b" font-size="9.5" text-anchor="${anchor}">${esc(lbl)}</text>`;
    });
  }

  let paths = "";
  const connectAll = opts.connectNulls !== false;
  series.forEach(s => {
    const syFn = s.axis === 2 ? s2.sy : s1.sy;
    let d = "", lastValidIdx = -1, validPts = [];
    s.data.forEach((v, i) => {
      if(v === null || v === undefined || !isFinite(v)) return;
      const cx = sx(i).toFixed(1), cy = syFn(v).toFixed(1);
      validPts.push({cx, cy});
      const cont = lastValidIdx >= 0 && (connectAll || (i - lastValidIdx) <= 12);
      d += (cont ? "L" : "M") + cx + "," + cy + " ";
      lastValidIdx = i;
    });
    if(d && validPts.length > 1){
      const dash = s.dash ? ` stroke-dasharray="${s.dash}"` : "";
      paths += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width || 1.9}"${dash}/>`;
    }
    if(validPts.length === 1 || opts.showMarkers || (validPts.length > 1 && validPts.length <= 45)){
      const r = validPts.length === 1 ? "3.2" : (s.markerR || "2.3");
      validPts.forEach(pt => { paths += `<circle cx="${pt.cx}" cy="${pt.cy}" r="${r}" fill="${s.color}"/>`; });
    }
  });
  let legend = "";
  if(series.length > 1){
    const step = Math.min(135, iw / series.length);
    legend = series.map((s, i) => `<text x="${pad.l + 4 + i*step}" y="12" fill="${s.color}" font-size="10.5">${esc(s.label)}</text>`).join("");
  }
  const hoverLine = `<line id="${svgId}-hl" x1="0" y1="${pad.t}" x2="0" y2="${pad.t+ih}" stroke="#64748b" stroke-dasharray="2,2" stroke-width="1" style="display:none"/>`;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.innerHTML = grid + xAxis + paths + hoverLine + legend;
  chartRegistry[svgId] = {W, H, pad, iw, ih, n: xLen, sx, series, meta};
  attachChartHover(svgId);
}

function drawTermsBars(terms){
  const svg = $("chart-terms");
  const W = 520, H = 245, pad = {l:116, r:52, t:10, b:12};
  const entries = Object.entries(terms || {});
  if(!entries.length){
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.innerHTML = `<text x="${W/2}" y="${H/2}" fill="#64748b" font-size="12" text-anchor="middle">нет данных reward_terms</text>`;
    return;
  }
  const maxAbs = Math.max(0.1, ...entries.map(([,v]) => Math.abs(v || 0)));
  const zeroX = pad.l + (W - pad.l - pad.r) * 0.5;
  const halfW = (W - pad.l - pad.r) * 0.48;
  const rowH = (H - pad.t - pad.b) / entries.length;
  let body = `<line x1="${zeroX}" y1="${pad.t}" x2="${zeroX}" y2="${H-pad.b}" stroke="#334155"/>`;
  entries.forEach(([k, v], i) => {
    const val = Number(v || 0);
    const y = pad.t + i * rowH + 2;
    const bh = Math.max(8, rowH - 5);
    const bw = Math.abs(val) / maxAbs * halfW;
    const x = val >= 0 ? zeroX : zeroX - bw;
    const col = val >= 0 ? "#22c55e" : (Math.abs(val) > 0.35 ? "#ef4444" : "#f59e0b");
    body += `<text x="${pad.l-6}" y="${y + bh*0.75}" fill="#cbd5e1" font-size="10.5" text-anchor="end">${esc(k)}</text>`;
    body += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(1,bw).toFixed(1)}" height="${bh.toFixed(1)}" fill="${col}" rx="2"/>`;
    body += `<text x="${(val>=0?zeroX+bw+4:zeroX-bw-4).toFixed(1)}" y="${y+bh*0.75}" fill="#94a3b8" font-size="10" text-anchor="${val>=0?'start':'end'}">${val.toFixed(3)}</text>`;
  });
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.innerHTML = body;
}

function renderState(st){
  lastState = st;
  if(st.gpu) renderGpu(st.gpu);
  const s = st.status || {};
  const pill = $("runState");
  pill.textContent = st.state;
  pill.className = "pill " + st.state;
  const bp = $("btnPause");
  if(bp) bp.textContent = st.state === "paused" ? "Resume" : "Pause";
  $("runPid").textContent = "PID " + (st.pid || "-");
  const curTask = s.task || st.config?.task || "goal";
  const curStage = s.stage ?? st.config?.start_stage ?? 1;
  $("runStage").textContent = (curTask === "ils" ? "ILS · Stage " : "Stage ") + curStage;
  renderStageButtons(curTask);

  const step = Number(s.step || 0), total = Number(s.total || st.config?.total_timesteps || 0);
  const pct = total > 0 ? Math.min(100, (step / total) * 100) : 0;
  $("progText").textContent = `${fmtNum(step)} / ${fmtNum(total)} (${pct.toFixed(1)}%)`;
  $("progFill").style.width = pct.toFixed(1) + "%";
  $("spsText").textContent = `${fmtNum(s.sps || 0)} sps`;
  const bEl = $("curBudgetText");
  if(bEl) bEl.textContent = total ? fmtNum(total) : "-";

  const scoped = sliceTelemetry(st);
  const tr = scoped.tr, evs = scoped.evs;
  const scopeEl = $("chartScopeInfo");
  if(scopeEl) scopeEl.textContent = scoped.label + (evs.length ? ` · ${evs.length} eval` : "");

  const lastT = tr[tr.length - 1] || {};
  const lastE = evs[evs.length - 1] || (st.evals || [])[(st.evals || []).length - 1] || {};
  const lvRet = lastValid(tr, "ep_return");
  const lvSucc = lastValid(tr, "success");
  const lvLen = lastValid(tr, "ep_length");
  const evalRow = (lastE.results && (lastE.results[String(curStage)] || Object.values(lastE.results)[0])) || {};
  const altNow = evalRow.alt_err_m ?? lastValid(tr, "alt_err_m")?.val;
  const spdNow = evalRow.spd_err_ms ?? lastValid(tr, "spd_err_ms")?.val;
  const hdgNow = evalRow.hdg_err_deg ?? lastValid(tr, "hdg_err_deg")?.val;

  const kpis = [
    ["ep_return", lvRet ? lvRet.val.toFixed(1) : "-"],
    ["success (train)", lvSucc ? (lvSucc.val*100).toFixed(1)+"%" : "-"],
    ["ep_length", lvLen ? lvLen.val.toFixed(0) : "-"],
    ["eval score", lastE.score !== undefined && lastE.score !== null ? lastE.score.toFixed(3) : "-"],
    ["|alt| m", altNow !== undefined && altNow !== null ? altNow.toFixed(1) : "-"],
    ["|spd| m/s", spdNow !== undefined && spdNow !== null ? spdNow.toFixed(2) : "-"],
    ["|hdg| deg", hdgNow !== undefined && hdgNow !== null ? hdgNow.toFixed(1) : "-"],
    ["entropy / KL", `${lastT.entropy !== undefined && lastT.entropy !== null ? lastT.entropy.toFixed(2) : "-"} / ${lastT.approx_kl !== undefined && lastT.approx_kl !== null ? lastT.approx_kl.toFixed(4) : "-"}`],
  ];
  $("kpiGrid").innerHTML = kpis.map(([l,v]) => `<div class="kpi"><div class="lbl">${esc(l)}</div><div class="val">${esc(v)}</div></div>`).join("");

  const meta = tr.map(r => ({update: r.update, step: r.step, stage: r.stage}));
  drawLineChart("chart-ret", [{label:"ep_return", color:"#38bdf8", data: tr.map(r=>r.ep_return)}], {meta});
  $("lbl-ret").textContent = lvRet ? `${lvRet.val.toFixed(1)}${lvRet.ago ? " · u" + lvRet.row.update : ""}` : "-";

  const evalAligned = tr.map(()=>null);
  evs.forEach(e => {
    let idx = tr.findIndex(r => (r.update === e.update) && ((r.time || 0) >= (e.time || 0) - 10));
    if(idx < 0) idx = tr.findIndex(r => (r.time || 0) >= (e.time || 0));
    if(idx < 0 && tr.length) idx = tr.length - 1;
    if(idx >= 0) evalAligned[idx] = e.score;
  });
  const advGoal = Number(s.params?.advance_success ?? 0.85);
  drawLineChart("chart-succ", [
    {label:"train ok", color:"#22c55e", data: tr.map(r=>r.success)},
    {label:"eval score", color:"#f59e0b", data: evalAligned, markerR:"3.2"},
  ], {ymin:0, ymax:1, meta, refLine:{value:advGoal, label:`цель ${advGoal.toFixed(2)}`, color:"#94a3b8"}});
  const trSuccStr = lvSucc ? (lvSucc.val*100).toFixed(1)+"%" : "-";
  const evSuccStr = (lastE.score !== undefined && lastE.score !== null) ? (lastE.score*100).toFixed(1)+"%" : "-";
  $("lbl-succ").textContent = `train ${trSuccStr} · eval ${evSuccStr}`;

  const useEvalErr = evs.length > 0;
  let altS, spdS, hdgS, errMeta = meta;
  if(useEvalErr){
    altS = tr.map(()=>null); spdS = tr.map(()=>null); hdgS = tr.map(()=>null);
    evs.forEach(e => {
      let idx = tr.findIndex(r => (r.update === e.update) && ((r.time || 0) >= (e.time || 0) - 10));
      if(idx < 0) idx = tr.findIndex(r => (r.time || 0) >= (e.time || 0));
      if(idx < 0 && tr.length) idx = tr.length - 1;
      const row = e.results?.[String(e.stage)] || Object.values(e.results||{})[0] || {};
      if(idx >= 0){ altS[idx] = row.alt_err_m ?? null; spdS[idx] = row.spd_err_ms ?? null; hdgS[idx] = row.hdg_err_deg ?? null; }
    });
    if(!tr.length){
      errMeta = evs.map(e => ({update:e.update, step:e.step, stage:e.stage}));
      altS = evs.map(e => (e.results?.[String(e.stage)] || Object.values(e.results||{})[0])?.alt_err_m ?? null);
      spdS = evs.map(e => (e.results?.[String(e.stage)] || Object.values(e.results||{})[0])?.spd_err_ms ?? null);
      hdgS = evs.map(e => (e.results?.[String(e.stage)] || Object.values(e.results||{})[0])?.hdg_err_deg ?? null);
    }
  } else {
    altS = tr.map(r => r.alt_err_m ?? null);
    spdS = tr.map(r => r.spd_err_ms ?? null);
    hdgS = tr.map(r => r.hdg_err_deg ?? null);
  }
  drawLineChart("chart-err", [
    {label:"|alt| м", color:"#38bdf8", data: altS},
    {label:"|hdg| °", color:"#a855f7", data: hdgS},
    {label:"|spd| м/с", color:"#f59e0b", axis:2, data: spdS, markerR:"2.8"},
  ], {meta: errMeta});
  $("lbl-err").textContent = `${useEvalErr ? "eval" : "train"} · ${kpis[4][1]}м · ${kpis[5][1]}м/с · ${kpis[6][1]}°`;
  drawLineChart("chart-entkl", [
    {label:"entropy", color:"#22c55e", data: tr.map(r=>r.entropy)},
    {label:"approx_kl", color:"#ef4444", axis:2, data: tr.map(r=>r.approx_kl)},
  ], {meta});
  $("lbl-entkl").textContent = kpis[7][1];
  drawLineChart("chart-val", [
    {label:"value_loss", color:"#f59e0b", data: tr.map(r=>r.value_loss)},
    {label:"explained_var", color:"#38bdf8", axis:2, data: tr.map(r=>r.explained_var)},
  ], {meta});
  $("lbl-val").textContent = `${lastT.value_loss !== undefined && lastT.value_loss !== null ? lastT.value_loss.toFixed(3) : "-"} · EV ${lastT.explained_var !== undefined && lastT.explained_var !== null ? lastT.explained_var.toFixed(2) : "-"}`;
  drawTermsBars(lastT.reward_terms || {});
  $("lbl-terms").textContent = lastT.update ? "upd " + lastT.update : "-";

  const lp = s.params || {};
  Object.entries(lp).forEach(([k, v]) => {
    const curEl = $("cur-lp-" + k);
    if(curEl) curEl.textContent = typeof v === "boolean" ? (v ? "on" : "off") : String(v);
    const inp = $("lp-" + k);
    if(inp && document.activeElement !== inp) inp.value = String(v);
  });

  const rw = s.reward_weights || {};
  Object.entries(rw).forEach(([k, v]) => {
    const curEl = $("cur-rw-" + k);
    if(curEl) curEl.textContent = Number(v).toFixed(3);
    const inp = $("rw-" + k);
    if(inp && !inp.classList.contains("dirty") && document.activeElement !== inp) inp.value = String(v);
  });

  const ag = st.agent_status || {};
  const apill = $("agentStatePill");
  apill.textContent = `${ag.state || "idle"} (${ag.mode || "dry-run"} · #${ag.cycle_count || 0})`;
  apill.className = "pill " + (ag.running ? "running" : (ag.state || "idle"));
  const mbadge = $("agentModelBadge");
  if(mbadge) mbadge.textContent = ag.model || "-";
  const tEl = $("agentTimers");
  if(tEl){
    const parts = [];
    if(ag.next_cycle_in_s !== null && ag.next_cycle_in_s !== undefined) parts.push(`след. цикл через ${Math.round(ag.next_cycle_in_s)}с`);
    if(ag.cooldown_remaining_s > 0) parts.push(`cooldown ${Math.round(ag.cooldown_remaining_s)}с`);
    tEl.textContent = parts.join(" · ") || (ag.running ? "готов к циклу" : "супервайзер остановлен");
  }
  const dirEl = $("agDirective");
  if(dirEl && document.activeElement !== dirEl && !dirEl.dataset.dirty && typeof ag.directive === "string"){
    dirEl.value = ag.directive;
  }
  const modeKey = !ag.running ? "off" : (ag.apply ? "apply" : "dry");
  document.querySelectorAll("#agModeSeg button").forEach(b => b.classList.toggle("active", b.dataset.mode === modeKey));
  $("agentReason").textContent = (ag.last_error ? "ERROR: " + ag.last_error + " | " : "") + (ag.last_reasoning || "нет циклов");

  const sugBox = $("agentSuggestions");
  if(sugBox){
    const sugs = ag.last_suggestions || [];
    sugBox.innerHTML = sugs.map((sg, i) => {
      const badge = sg.applied ? `<span class="pill running">APPLIED</span>` : (sg.ok ? `<span class="pill paused">DRY-RUN</span>` : `<span class="pill error">REJECT</span>`);
      const canApply = !sg.applied && sg.tool && sg.tool !== "no_op";
      return `<div class="feed-item"><div class="row" style="justify-content:space-between">
        <span>${badge} <strong>${esc(sg.tool)}</strong> <span class="mono">${esc(JSON.stringify(sg.args || {}))}</span></span>
        ${canApply ? `<button class="small ok" onclick="applySuggestionFromUI(${i}, 'cycle')">✅ Применить вручную</button>` : ""}
      </div><div class="muted" style="margin-top:3px">${esc(sg.error || sg.reason || "")}</div></div>`;
    }).join("") || `<div class="muted">Нет предложенных правок (последний цикл: no_op или ещё не запускался)</div>`;
  }

  renderAgentChat(st.agent_chat || []);

  $("changesFeed").innerHTML = (st.changes || []).slice().reverse().map(c => {
    const badge = c.accepted ? `<span class="pill running">OK</span>` : `<span class="pill error">REJECT</span>`;
    const btn = c.accepted && c.old !== null && c.old !== undefined
      ? `<button class="small warn" onclick="revertChange(${Number(c.index)})">Откатить → ${esc(c.old)}</button>` : "";
    return `<div class="feed-item"><div class="row" style="justify-content:space-between">
      <span>${badge} <strong class="mono">${esc(c.name)}</strong>: <span class="mono">${esc(c.old)} → ${esc(c.applied ?? c.proposed)}</span> (${esc(c.source)})</span>
      ${btn}</div><div class="muted" style="margin-top:3px">upd ${esc(c.update)} · ${esc(c.reason || c.error || "")}</div></div>`;
  }).join("") || `<div class="muted">Пока нет записей в changes.jsonl</div>`;

  const hideRo = Boolean($("agHideReadOnly")?.checked);
  const agRows = (st.agent_log || []).filter(a => !hideRo || !["get_status","get_trend","list_checkpoints","get_recent_decisions"].includes(a.tool));
  $("agentFeed").innerHTML = agRows.slice().reverse().map(a =>
    `<div class="feed-item"><span class="mono muted">${new Date((a.time||0)*1000).toLocaleTimeString()}</span>
      <strong>${esc(a.tool)}</strong> <span class="mono">${esc(JSON.stringify(a.args || {}))}</span>
      → <span class="${a.ok ? '' : 'bad'}">${esc(a.reasoning || a.error || a.result || "")}</span></div>`
  ).join("") || `<div class="muted">Пока нет записей в agent.jsonl</div>`;

  $("ckptBody").innerHTML = (st.checkpoints || []).map(c => {
    const isMain = c.path.startsWith("checkpoints/");
    return `<tr><td class="mono">${esc(c.name)}</td><td class="mono">${fmtBytes(c.size)}</td>
      <td class="mono muted">${new Date(c.mtime*1000).toLocaleString()}</td>
      <td class="row">
        ${isMain ? `<button class="small warn" onclick="rollbackCkpt('${esc(c.name)}')">Rollback</button>` : ""}
        <button class="small primary" onclick="evalCkpt('${esc(c.name)}')">Eval</button>
        <button class="small ok" onclick="flightTestCkpt('${esc(c.name)}')">Траектория</button>
      </td></tr>`;
  }).join("") || `<tr><td colspan="4" class="muted">Чекпоинтов пока нет</td></tr>`;

  if(st.eval_job){
    $("evalJobBox").style.display = "block";
    $("evalJobTitle").textContent = `Eval ${st.eval_job.checkpoint} — ${st.eval_job.running ? "выполняется..." : "код " + st.eval_job.returncode}`;
    $("evalJobOut").textContent = st.eval_job.output || "...";
  } else {
    $("evalJobBox").style.display = "none";
  }

  if(st.flight_job){
    const fj = st.flight_job;
    $("flightJobBox").style.display = "block";
    $("flightJobTitle").textContent = `Траектория ${fj.checkpoint} — ${fj.running ? "прогон..." : (fj.error ? "ошибка" : "готово")}`;
    if(fj.error){
      $("flightJobMeta").textContent = fj.error;
    } else if(fj.trajectory && fj.trajectory.series){
      const tj = fj.trajectory, sr = tj.series;
      const outcome = tj.success ? "SUCCESS" : (tj.terminated ? "CRASH" : "TIMEOUT");
      $("flightJobMeta").textContent = `${outcome} · ${tj.steps} шагов · |ΔH|=${tj.final_alt_err_m}м · |ΔV|=${tj.final_spd_err_ms}м/с · |ΔКурс|=${tj.final_hdg_err_deg}°`;
      drawLineChart("traj-altspd", [
        {label:`H м (цель ${tj.target_h_m})`, color:"#38bdf8", data: sr.h_m || []},
        {label:`IAS м/с (цель ${tj.target_ias_ms})`, color:"#f59e0b", axis:2, data: sr.ias_ms || []},
      ]);
      drawLineChart("traj-att", [
        {label:"phi °", color:"#22c55e", data: sr.phi_deg || []},
        {label:"theta °", color:"#a855f7", data: sr.theta_deg || []},
        {label:"vz м/с", color:"#38bdf8", axis:2, data: sr.vz_ms || []},
      ]);
      drawLineChart("traj-ctrl", [
        {label:"elev", color:"#38bdf8", data: sr.elev || []},
        {label:"ail", color:"#22c55e", data: sr.ail || []},
        {label:"rud", color:"#a855f7", data: sr.rud || []},
        {label:"thr", color:"#f59e0b", data: sr.thr || []},
      ], {ymin:-1.05, ymax:1.05});
    } else {
      $("flightJobMeta").textContent = "выполняется...";
    }
  } else {
    $("flightJobBox").style.display = "none";
  }
}

async function poll(){
  try{
    await refreshRuns();
    if(currentRun){
      const st = await api(`/api/run/${encodeURIComponent(currentRun)}/state`);
      renderState(st);
      if(activeTab === "checkpoints") await pollLog();
    } else {
      const gpu = await api("/api/gpu");
      renderGpu(gpu);
    }
  }catch(e){ /* временные ошибки опроса пропускаем */ }
}

async function pollLog(){
  if(!currentRun) return;
  try{
    const lines = $("logLines").value || 200;
    const data = await api(`/api/run/${encodeURIComponent(currentRun)}/log?lines=${lines}`);
    pollLog._lines = data.lines || [];
    renderLog(pollLog._lines);
  }catch(e){}
}

function renderLog(lines){
  const q = $("logFilter").value.trim().toLowerCase();
  const shown = q ? lines.filter(l => l.toLowerCase().includes(q)) : lines;
  const box = $("logBox");
  box.textContent = shown.join("\n");
  if($("logFollow").checked) box.scrollTop = box.scrollHeight;
}

async function sendControl(payload){
  if(!currentRun){ flash("Сначала выберите или запустите прогон", true); return; }
  try{
    await api(`/api/run/${encodeURIComponent(currentRun)}/control`, {
      method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload)
    });
    flash("Команда отправлена: " + payload.cmd);
    poll();
  }catch(e){ flash(e.message, true); }
}

function quickStart(){ launchFromForm(Boolean(currentRun && lastState && lastState.checkpoints?.length && !lastState.running)); }
function togglePause(){ sendControl({cmd: lastState?.state === "paused" ? "resume" : "pause"}); }
function killRun(){ if(confirm("Отправить SIGKILL процессу обучения? Несохранённый прогресс пропадёт.")) sendControl({cmd:"kill"}); }
function rollbackCkpt(name){ if(confirm("Откатить веса и состояние обучения к " + name + "?")) sendControl({cmd:"load", name}); }
function evalCkpt(name){ sendControl({cmd:"eval_checkpoint", name}); }
function flightTestCkpt(name){
  sendControl({
    cmd:"flight_test",
    name,
    alt_delta: Number($("ftAlt").value || 0),
    spd_delta: Number($("ftSpd").value || 0),
    hdg_delta: Number($("ftHdg").value || 0),
    perturbed: Boolean($("ftPert").checked),
  });
}

function sendLiveParam(name, value){ sendControl({cmd:"set", name, value}); }
function applyLiveInput(name, type){
  const el = $("lp-" + name);
  const val = type === "bool" ? el.value === "true" : Number(el.value);
  sendLiveParam(name, val);
}

const REWARD_PRESETS = {
  default: {
    w_alt:1.0, w_spd:0.5, w_hdg:1.0, w_progress:5.0, w_goal_bonus:0.5,
    w_phi:1.0, w_theta:2.0, w_bank_excess:10.0, w_pitch_excess:10.0, w_beta:3.0,
    w_rates:0.25, w_rate_excess:2.0, w_smooth:0.15, w_vz:1.2, survival_bonus:0.5, terminal_penalty:20.0
  },
  smooth: {w_smooth:0.35, w_rates:0.5, w_vz:1.6, w_phi:1.5},
  altitude: {w_alt:2.0, w_vz:2.4, w_theta:2.5, w_progress:6.0},
  soft: {terminal_penalty:10.0, w_bank_excess:5.0, w_pitch_excess:5.0, survival_bonus:1.0},
};
function applyRewardPreset(key){
  const p = REWARD_PRESETS[key] || {};
  Object.entries(p).forEach(([k, v]) => {
    const inp = $("rw-" + k);
    if(inp){ inp.value = String(v); inp.classList.add("dirty"); }
  });
  flash("Пресет подставлен в форму — нажмите «Применить веса»");
}
async function sendRewardBatch(){
  if(!currentRun){ flash("Нет выбранного прогона", true); return; }
  const rewards = {};
  document.querySelectorAll("#rewardTableBody input.dirty").forEach(inp => {
    rewards[inp.dataset.rw] = Number(inp.value);
  });
  if(!Object.keys(rewards).length){ flash("Нет изменённых весов", true); return; }
  try{
    await api(`/api/run/${encodeURIComponent(currentRun)}/control`, {
      method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({cmd:"reward", rewards})
    });
    document.querySelectorAll("#rewardTableBody input.dirty").forEach(i => i.classList.remove("dirty"));
    flash("Отправлены веса: " + Object.keys(rewards).join(", "));
    poll();
  }catch(e){ flash(e.message, true); }
}

function applyLaunchPreset(key){
  const p = (sysInfo?.launch_presets || {})[key];
  if(!p){ flash("Пресет не найден: " + key, true); return; }
  const pre = $("lf-preset");
  if(pre) pre.value = key;
  Object.entries(p).forEach(([k, v]) => {
    const el = $("lf-" + k);
    if(!el) return;
    if(el.type === "checkbox") el.checked = Boolean(v);
    else el.value = String(v);
  });
  flash(`Пресет ${key} подставлен в форму (envs=${p.num_envs}, mb=${p.minibatch_size}, total=${fmtNum(p.total_timesteps)})`);
}

async function launchFromForm(resume){
  const values = {};
  (sysInfo.params || []).forEach(p => {
    const el = $("lf-" + p.name);
    if(!el) return;
    values[p.name] = p.type === "bool" ? el.checked : el.value;
  });
  if(resume && currentRun){ values.run_name = currentRun; values.resume = "auto"; }
  try{
    const res = await api("/api/run/launch", {
      method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({values})
    });
    currentRun = res.run;
    flash(`Запущен прогон ${res.run} (PID ${res.pid})`);
    poll();
  }catch(e){ flash(e.message, true); }
}

function sendBudget(val){
  if(!val || !isFinite(val) || val < 1000000){ flash("Укажите бюджет >= 1,000,000", true); return; }
  sendControl({cmd:"budget", value:Math.round(val)});
}

const DIRECTIVE_PRESETS = {
  stage3: "Фокус на Stage 3–5: держи lr <= 5e-5, mix_current 0.35..0.45, при коллапсе eval ниже 0.65 предлагай rollback на best.pt.",
  ils: "Режим ILS-посадки: следи за вертикальной скоростью касания td_vz и мягкостью рулей; при сильной раскачке поднимай w_smooth.",
  watch: "Режим только мониторинга: никаких изменений без явного провала eval или KL > 0.05; при норме всегда возвращай no_op.",
};
function applyDirectivePreset(key){
  const el = $("agDirective");
  if(!el) return;
  el.value = DIRECTIVE_PRESETS[key] || "";
  el.dataset.dirty = "1";
}

function agentModelVal(){
  return $("agModelCustom").value.trim() || $("agModelSelect").value;
}
async function agentAutoConnect(){
  if(!currentRun){ flash("Сначала выберите прогон", true); return; }
  try{
    const res = await api(`/api/run/${encodeURIComponent(currentRun)}/agent`, {
      method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify({
        action:"auto_connect",
        url:$("agUrl").value.trim(),
        model:$("agModelCustom").value.trim() || undefined,
        interval:Number($("agInterval").value),
        cooldown:Number($("agCooldown").value),
        directive:$("agDirective")?.value || "",
      })
    });
    if($("agDirective")) delete $("agDirective").dataset.dirty;
    setOllamaModels(res.available_models, res.model, res.ollama_ok, res.ollama_error);
    $("agModelSelect").value = res.model;
    flash(res.ollama_ok ? `Qwen подключён: ${res.model}` : `Агент запущен (${res.model}), но Ollama недоступна`, !res.ollama_ok);
    poll();
  }catch(e){ flash(e.message, true); }
}
async function setAgentMode(mode){
  if(!currentRun) return;
  try{
    if(mode === "off"){
      await api(`/api/run/${encodeURIComponent(currentRun)}/agent`, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({action:"stop"})});
    } else {
      await api(`/api/run/${encodeURIComponent(currentRun)}/agent`, {
        method:"POST", headers:{"Content-Type":"application/json"},
        body:JSON.stringify({
          action:"start",
          apply: mode==="apply",
          url:$("agUrl").value.trim(),
          model:agentModelVal(),
          interval:Number($("agInterval").value),
          cooldown:Number($("agCooldown").value),
          directive:$("agDirective")?.value || "",
        })
      });
    }
    poll();
  }catch(e){ flash(e.message, true); }
}
async function saveAgentConfig(){
  if(!currentRun) return;
  try{
    await api(`/api/run/${encodeURIComponent(currentRun)}/agent`, {
      method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify({
        action:"config",
        url:$("agUrl").value.trim(),
        model:agentModelVal(),
        interval:Number($("agInterval").value),
        cooldown:Number($("agCooldown").value),
        directive:$("agDirective")?.value || "",
      })
    });
    if($("agDirective")) delete $("agDirective").dataset.dirty;
    flash("Настройки и директива Qwen сохранены");
    poll();
  }catch(e){ flash(e.message, true); }
}
async function agentForceCycle(){
  if(!currentRun) return;
  try{
    await api(`/api/run/${encodeURIComponent(currentRun)}/agent`, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({action:"run_cycle"})});
    flash("Цикл супервайзера выполнен");
    poll();
  }catch(e){ flash(e.message, true); }
}
async function revertChange(index){
  if(!currentRun) return;
  try{
    const res = await api(`/api/run/${encodeURIComponent(currentRun)}/agent`, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({action:"revert", index})});
    flash(`Откат: ${res.revert.name} -> ${res.revert.restored}`);
    poll();
  }catch(e){ flash(e.message, true); }
}

let lastChatItems = [];
function renderAgentChat(items){
  lastChatItems = items || [];
  const box = $("agChatFeed");
  if(!box) return;
  const html = lastChatItems.map((m, mi) => {
    const isU = m.role === "user";
    const sugs = (!isU && Array.isArray(m.suggested_actions) && m.suggested_actions.length)
      ? `<div class="row" style="margin-top:6px">` + m.suggested_actions.map((s, si) =>
          `<button class="small ok" onclick="applySuggestionFromUI(${si}, 'chat', ${mi})">✅ ${esc(s.tool)}: ${esc(JSON.stringify(s.args||{}))}</button>`
        ).join("") + `</div>` : "";
    return `<div class="feed-item" style="border-left:3px solid ${isU ? 'var(--acc)' : 'var(--ok)'}">
      <div class="row" style="justify-content:space-between;font-size:11px">
        <strong>${isU ? "Вы" : "Qwen (" + esc(m.model || "") + ")"}</strong>
        <span class="mono muted">${new Date((m.time||0)*1000).toLocaleTimeString()}</span>
      </div>
      <div style="margin-top:4px;white-space:pre-wrap">${esc(m.text || "")}</div>${sugs}
    </div>`;
  }).join("");
  box.innerHTML = html || `<div class="muted">Задайте вопрос Qwen — он видит актуальные метрики, eval, чекпоинты и события этого прогона.</div>`;
  box.scrollTop = box.scrollHeight;
}
function askQwenQuick(q){
  const inp = $("agChatInput");
  if(inp){ inp.value = q; sendAgentChat(); }
}
async function sendAgentChat(){
  if(!currentRun){ flash("Сначала выберите прогон", true); return; }
  const inp = $("agChatInput"), btn = $("agChatBtn");
  const msg = (inp?.value || "").trim();
  if(!msg) return;
  if(btn) btn.disabled = true;
  try{
    await api(`/api/run/${encodeURIComponent(currentRun)}/agent`, {
      method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify({action:"config", url:$("agUrl").value.trim(), model:agentModelVal()})
    });
    const res = await api(`/api/run/${encodeURIComponent(currentRun)}/agent`, {
      method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify({action:"chat", message:msg})
    });
    inp.value = "";
    renderAgentChat(res.chat || []);
    poll();
  }catch(e){ flash("Qwen чат: " + e.message, true); }
  finally{ if(btn) btn.disabled = false; }
}
async function clearAgentChat(){
  if(!currentRun) return;
  try{
    await api(`/api/run/${encodeURIComponent(currentRun)}/agent`, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({action:"clear_chat"})});
    renderAgentChat([]);
    flash("История чата с Qwen очищена");
  }catch(e){ flash(e.message, true); }
}
async function applySuggestionFromUI(idx, sourceKind, msgIdx){
  if(!currentRun) return;
  let sg = null;
  if(sourceKind === "chat") sg = lastChatItems[msgIdx]?.suggested_actions?.[idx];
  else sg = lastState?.agent_status?.last_suggestions?.[idx];
  if(!sg) return;
  try{
    const res = await api(`/api/run/${encodeURIComponent(currentRun)}/agent`, {
      method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify({action:"apply_suggestion", tool:sg.tool, args:sg.args || {}, reason:sg.reason || ""})
    });
    if(res.result?.ok) flash(`Применено (${sg.tool}): ${JSON.stringify(res.result.applied_value ?? res.result.result)}`);
    else flash(`Отклонено: ${res.result?.error || "ошибка"}`, true);
    poll();
  }catch(e){ flash(e.message, true); }
}

let lastReplayTraj = null, replayIdx = 0, replayTimer = null;
const PHASE_COLORS = {CRUISE:"#38bdf8", ILS_APPROACH:"#f59e0b", FLARE:"#22c55e", ROLLOUT:"#e2e8f0", LANDED:"#22c55e", GO_AROUND:"#ef4444"};

function drawRunwayProjections(tj, curIdx){
  const sr = tj.series || {};
  const nArr = sr.n_m || [], eArr = sr.e_m || [], hArr = sr.h_m || [], hGsArr = sr.h_gs_m || [], phArr = sr.phase || [];
  if(!nArr.length) return;
  const idx = Math.max(0, Math.min(nArr.length - 1, curIdx));

  // 1. Вид сверху на створ ВПП (LOC)
  const svgT = $("rwy-top");
  const W = 520, H = 195, pad = {l:42, r:14, t:16, b:22};
  const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;
  const nMin = Math.min(-300, ...nArr), nMax = Math.max(1950, ...nArr);
  const eMaxAbs = Math.max(80, ...eArr.map(v => Math.abs(v)));
  const sxN = n => pad.l + ((n - nMin) / Math.max(1, nMax - nMin)) * iw;
  const syE = e => pad.t + ih * 0.5 - (e / eMaxAbs) * (ih * 0.45);
  let bodyT = `<line x1="${pad.l}" y1="${syE(0).toFixed(1)}" x2="${W-pad.r}" y2="${syE(0).toFixed(1)}" stroke="#334155" stroke-dasharray="4,3"/>`;
  const rwyX = sxN(0), rwyW = Math.max(12, sxN(1900) - rwyX), rwyY1 = syE(22.5), rwyY2 = syE(-22.5);
  bodyT += `<rect x="${rwyX.toFixed(1)}" y="${rwyY1.toFixed(1)}" width="${rwyW.toFixed(1)}" height="${Math.max(4, rwyY2 - rwyY1).toFixed(1)}" fill="#1e293b" stroke="#94a3b8" stroke-width="1"/>`;
  bodyT += `<line x1="${sxN(300).toFixed(1)}" y1="${rwyY1.toFixed(1)}" x2="${sxN(300).toFixed(1)}" y2="${rwyY2.toFixed(1)}" stroke="#22c55e" stroke-width="1.5"/>`;
  for(let i = 1; i < nArr.length; i++){
    const col = PHASE_COLORS[phArr[i]] || "#38bdf8";
    bodyT += `<line x1="${sxN(nArr[i-1]).toFixed(1)}" y1="${syE(eArr[i-1]).toFixed(1)}" x2="${sxN(nArr[i]).toFixed(1)}" y2="${syE(eArr[i]).toFixed(1)}" stroke="${col}" stroke-width="2"/>`;
  }
  bodyT += `<circle cx="${sxN(nArr[idx]).toFixed(1)}" cy="${syE(eArr[idx]).toFixed(1)}" r="4.5" fill="#fff" stroke="#0ea5e9" stroke-width="2"/>`;
  bodyT += `<text x="${pad.l}" y="${H-6}" fill="#64748b" font-size="9.5">${Math.round(nMin)}м</text><text x="${W-pad.r}" y="${H-6}" fill="#64748b" font-size="9.5" text-anchor="end">+${Math.round(nMax)}м</text>`;
  svgT.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svgT.innerHTML = bodyT;

  // 2. Профиль глиссады (GS 3 deg)
  const svgG = $("rwy-gs");
  const hMax = Math.max(80, ...hArr, ...hGsArr);
  const syH = h => pad.t + ih - (Math.max(0, h) / hMax) * ih;
  let bodyG = `<line x1="${pad.l}" y1="${syH(0).toFixed(1)}" x2="${W-pad.r}" y2="${syH(0).toFixed(1)}" stroke="#475569"/>`;
  let dGs = "", dH = "";
  for(let i = 0; i < nArr.length; i++){
    const cmd = i === 0 ? "M" : "L";
    dGs += cmd + sxN(nArr[i]).toFixed(1) + "," + syH(hGsArr[i] || 0).toFixed(1) + " ";
    dH += cmd + sxN(nArr[i]).toFixed(1) + "," + syH(hArr[i]).toFixed(1) + " ";
  }
  bodyG += `<path d="${dGs}" fill="none" stroke="#f59e0b" stroke-dasharray="5,3" stroke-width="1.4"/>`;
  bodyG += `<path d="${dH}" fill="none" stroke="#38bdf8" stroke-width="2"/>`;
  bodyG += `<circle cx="${sxN(nArr[idx]).toFixed(1)}" cy="${syH(hArr[idx]).toFixed(1)}" r="4.5" fill="#fff" stroke="#22c55e" stroke-width="2"/>`;
  bodyG += `<text x="${pad.l-4}" y="${pad.t+8}" fill="#64748b" font-size="9.5" text-anchor="end">${Math.round(hMax)}м</text>`;
  svgG.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svgG.innerHTML = bodyG;
}

function setReplayIdx(idx){
  if(!lastReplayTraj || !lastReplayTraj.series) return;
  const sr = lastReplayTraj.series;
  const n = (sr.t_s || []).length;
  if(!n) return;
  replayIdx = Math.max(0, Math.min(n - 1, idx));
  $("rpScrub").max = String(n - 1);
  $("rpScrub").value = String(replayIdx);
  $("rpFrameInfo").textContent = `t=${sr.t_s[replayIdx]}с · ${sr.phase[replayIdx]} · H=${sr.h_m[replayIdx]}м · V=${sr.ias_ms[replayIdx]}м/с · vz=${sr.vz_ms[replayIdx]} · LOC=${sr.loc_dot[replayIdx]} · GS=${sr.gs_dot[replayIdx]}`;
  drawRunwayProjections(lastReplayTraj, replayIdx);
}

function toggleReplayPlay(){
  if(replayTimer){ clearInterval(replayTimer); replayTimer = null; return; }
  replayTimer = setInterval(()=>{
    if(!lastReplayTraj) return;
    const n = (lastReplayTraj.series?.t_s || []).length;
    if(replayIdx >= n - 1) replayIdx = 0;
    else replayIdx += 2;
    setReplayIdx(replayIdx);
  }, 50);
}

function fillCkptSelect(selId, ckpts, keepVal, includeDefaultOpt){
  const el = $(selId);
  if(!el) return;
  const prev = el.value || keepVal || "";
  el.innerHTML = includeDefaultOpt + ckpts.map(c => `<option value="${esc(c.label)}">${esc(c.label)}</option>`).join("");
  if(prev && ckpts.some(c => c.label === prev)) el.value = prev;
}

async function refreshFlightTab(){
  try{
    const st = await api("/api/flight/status");
    const ckpts = st.checkpoints || [];
    fillCkptSelect("rpGoalCkpt", ckpts, "", `<option value="">(нет goal)</option>`);
    fillCkptSelect("rpIlsCkpt", ckpts, "", `<option value="">(резервный PID)</option>`);
    fillCkptSelect("bmIlsCkpt", ckpts, "", `<option value="">(только PID)</option>`);
    if(!$("rpGoalCkpt").value && ckpts.length) $("rpGoalCkpt").value = ckpts[0].label;

    const mj = st.mission_job;
    if(mj){
      if(mj.running){
        $("rpSummary").innerHTML = `<div class="lbl">Статус миссии</div><div class="val mono" style="font-size:13px">Идёт симуляция миссии...</div>`;
      } else if(mj.error){
        $("rpSummary").innerHTML = `<div class="lbl">Ошибка миссии</div><div class="val mono" style="font-size:12px;color:var(--bad)">${esc(mj.error)}</div>`;
      } else if(mj.trajectory && mj.trajectory !== lastReplayTraj){
        lastReplayTraj = mj.trajectory;
        const tj = mj.trajectory, td = tj.touchdown || {}, sr = tj.series || {};
        const tag = tj.success ? "SUCCESS" : (tj.terminated ? "FAIL" : "TIMEOUT");
        $("rpSummary").innerHTML = `<div class="lbl">${esc(tj.mode)} · ${tag} · финиш: ${esc(tj.final_phase)}</div>
          <div class="val mono" style="font-size:12.5px">касание: vz=${td.vz_ms ?? "-"}м/с · |Δоси|=${td.lat_err_m ?? "-"}м · ΔTDZ=${td.dist_err_m ?? "-"}м · уходы=${tj.go_arounds} · фин.V=${tj.final_ias_ms}м/с</div>`;
        $("rpPlayerRow").style.display = "flex";
        setReplayIdx((sr.t_s || []).length - 1);
        drawLineChart("rp-ctrl", [
          {label:"elev", color:"#38bdf8", data:sr.elev || []},
          {label:"ail", color:"#22c55e", data:sr.ail || []},
          {label:"rud", color:"#a855f7", data:sr.rud || []},
          {label:"thr", color:"#f59e0b", data:sr.thr || []},
        ], {ymin:-1.05, ymax:1.05});
        drawLineChart("rp-spd", [
          {label:"IAS м/с", color:"#38bdf8", data:sr.ias_ms || []},
          {label:"vz м/с", color:"#22c55e", axis:2, data:sr.vz_ms || []},
          {label:"phi °", color:"#a855f7", axis:2, data:sr.phi_deg || []},
        ]);
      }
    }

    const bj = st.bench_job;
    if(bj){
      if(bj.running){
        $("bmStatus").textContent = "Выполняется стресс-бенчмарк...";
      } else if(bj.error){
        $("bmStatus").textContent = "Ошибка: " + bj.error;
      } else if(bj.report){
        const c = bj.report.conditions || {};
        $("bmStatus").textContent = `Готово: ${c.episodes} эп., ветер ${c.crosswind_ms} м/с + сдвиг ${c.wind_shear_ms} м/с, ±${c.lat_offset_m} м (${c.device})`;
        $("bmBody").innerHTML = (bj.report.results || []).map(r =>
          `<tr><td><strong>${esc(r.pilot)}</strong></td><td class="mono">${r.success_pct}%</td><td class="mono">${r.survival_pct}%</td>
           <td class="mono">${r.mae_td_lat_m ?? "-"}</td><td class="mono">${r.mae_td_vz_ms ?? "-"}</td>
           <td class="mono">${r.mae_td_dist_m ?? "-"}</td><td class="mono">${r.mean_ctrl_effort}</td></tr>`
        ).join("");
      }
    }
  }catch(e){}
}

async function runMissionReplay(){
  try{
    await api("/api/flight/mission", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({
      goal_ckpt:$("rpGoalCkpt").value, ils_ckpt:$("rpIlsCkpt").value,
      dist_m:Number($("rpDist").value), lat_m:Number($("rpLat").value),
      hdg_deg:Number($("rpHdg").value), crosswind_ms:Number($("rpWind").value),
    })});
    flash("Запущена симуляция миссии...");
    setTimeout(refreshFlightTab, 800);
  }catch(e){ flash(e.message, true); }
}

async function runStressBench(){
  try{
    await api("/api/flight/benchmark", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({
      ils_ckpt:$("bmIlsCkpt").value, episodes:Number($("bmEpisodes").value),
      crosswind_ms:Number($("bmWind").value), wind_shear_ms:Number($("bmShear").value), lat_offset_m:Number($("bmLat").value),
    })});
    flash("Запущен стресс-бенчмарк PPO vs PID...");
    setTimeout(refreshFlightTab, 800);
  }catch(e){ flash(e.message, true); }
}

const origPoll = poll;
poll = async function(){
  await origPoll();
  if(activeTab === "flight") await refreshFlightTab();
};

(async ()=>{
  await refreshSystem();
  await poll();
  await refreshFlightTab();
  setInterval(poll, 1500);
})();
</script>
</body>
</html>
"""


def create_server(
    host: str = "0.0.0.0",
    port: int = 8080,
    runs_dir: Optional[Path] = None,
    ollama_url: str = DEFAULT_URL,
    gpu_poll_interval: float = 1.0,
    gpu_smooth_window: int = 6,
) -> Tuple[ThreadingHTTPServer, WebHub]:
    hub = WebHub(
        runs_dir=runs_dir,
        default_ollama_url=ollama_url,
        gpu_poll_interval=gpu_poll_interval,
        gpu_smooth_window=gpu_smooth_window,
    )
    srv = ThreadingHTTPServer((host, int(port)), make_handler(hub))
    srv.daemon_threads = True
    return srv, hub


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(prog="autopilot web", description="Локальный веб-пульт управления обучением.")
    ap.add_argument("--host", default="0.0.0.0", help="IP для прослушивания (по умолчанию: 0.0.0.0)")
    ap.add_argument("--port", type=int, default=8080, help="Порт HTTP-сервера (по умолчанию: 8080)")
    ap.add_argument("--runs-dir", default=None, help="Каталог прогонов (по умолчанию: <project>/runs)")
    ap.add_argument("--ollama-url", default=DEFAULT_URL, help="Базовый OpenAI-совместимый URL Ollama")
    ap.add_argument("--gpu-poll-interval", type=float, default=1.0, help="Интервал фонового опроса nvidia-smi в сек (по умолчанию: 1.0)")
    ap.add_argument("--gpu-smooth-window", type=int, default=6, help="Окно скользящего среднего загрузки GPU (по умолчанию: 6)")
    args = ap.parse_args(argv)

    srv, hub = create_server(
        host=args.host,
        port=args.port,
        runs_dir=Path(args.runs_dir) if args.runs_dir else None,
        ollama_url=args.ollama_url,
        gpu_poll_interval=args.gpu_poll_interval,
        gpu_smooth_window=args.gpu_smooth_window,
    )
    print(f"[web] listening on http://{args.host}:{srv.server_address[1]} (runs: {hub.runs_dir})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[web] shutting down...", flush=True)
    finally:
        hub.stop_all()
        srv.server_close()


if __name__ == "__main__":
    main()
