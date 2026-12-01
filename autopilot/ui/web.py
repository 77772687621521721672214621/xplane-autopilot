"""
web.py
======
Локальный веб-пульт управления обучением на стандартной библиотеке Python.

Запуск:
    python -m autopilot web --host 0.0.0.0 --port 8080
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import math
import os
import re
import subprocess
import threading
import time
import urllib.parse
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..rl.config import (
    LAUNCH_PRESETS,
    LIVE_PARAMS,
    PARAM_BOUNDS,
    PARAM_BY_NAME,
    PARAMS,
    REWARD_BOUNDS,
    ILS_STAGES,
    STAGES,
    TAKEOFF_STAGES,
    check_bound,
    defaults,
    parse_value,
    stages_for_task,
)
from .runctl import PROJECT_ROOT, RunManager, python_executable
from .web_page import HTML_PAGE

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


class BridgeRunner:
    """Фоновый процесс `python -m autopilot bridge` с записью телеметрии в JSONL.

    UI не парсит stdout: мост пишет каждый тик строку с obs/рулями/телеметрией,
    из хвоста этого файла берётся живая телеметрия. Задатчики ALT/IAS/HDG
    обновляются через control-file без перезапуска процесса.
    """

    def __init__(self, runs_dir: Path, project_root: Path = PROJECT_ROOT) -> None:
        self.runs_dir = Path(runs_dir)
        self.project_root = Path(project_root)
        self.out_dir = self.runs_dir / "_bridge"
        self._lock = threading.RLock()
        self.proc: Optional[subprocess.Popen] = None
        self.log_path: Optional[Path] = None
        self.record_path: Optional[Path] = None
        self.control_path: Optional[Path] = None
        self.started_at: Optional[float] = None
        self.command: List[str] = []
        self.error: Optional[str] = None
        self._log_fp = None

    def _running(self) -> bool:
        with self._lock:
            if self.proc is None:
                return False
            if self.proc.poll() is not None:
                if self._log_fp is not None:
                    try:
                        self._log_fp.close()
                    except OSError:
                        pass
                    self._log_fp = None
                return False
            return True

    @staticmethod
    def _tail_jsonl(path: Optional[Path], limit: int = 400) -> List[Dict[str, Any]]:
        if path is None or not path.exists():
            return []
        try:
            with open(path, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - 262144))
                text = f.read().decode("utf-8", "replace")
        except OSError:
            return []
        rows: List[Dict[str, Any]] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                rows.append(rec)
        return rows[-limit:]

    def _tail_log(self, lines: int = 120) -> List[str]:
        path = self.log_path
        if path is None or not path.exists():
            return []
        try:
            with open(path, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - 131072))
                return f.read().decode("utf-8", "replace").splitlines()[-lines:]
        except OSError:
            return []

    def status(self) -> Dict[str, Any]:
        running = self._running()
        rows = self._tail_jsonl(self.record_path, limit=300)
        now = time.time()
        last = rows[-1] if rows else None
        fresh = bool(last and now - float(last.get("time", 0.0)) < 3.0)
        return {
            "running": running,
            "connected": bool(running and fresh),
            "pid": self.proc.pid if self.proc is not None else None,
            "started_at": self.started_at,
            "error": self.error,
            "command": list(self.command),
            "record_path": str(self.record_path) if self.record_path else None,
            "log_path": str(self.log_path) if self.log_path else None,
            "telemetry": last,
            "recent": rows[-240:],
            "log": self._tail_log(120),
        }

    @staticmethod
    def _num(body: Dict[str, Any], key: str, default: Optional[float], lo: float, hi: float) -> Optional[float]:
        raw = body.get(key, default)
        if raw is None or raw == "":
            return None
        val = float(raw)
        if not math.isfinite(val) or not (lo <= val <= hi):
            raise ValueError(f"{key} must be finite in [{lo}, {hi}]")
        return val

    def start(self, body: Dict[str, Any], resolve_ckpt) -> Dict[str, Any]:
        with self._lock:
            if self._running():
                raise RuntimeError("X-Plane bridge is already running")
            checkpoint = str(body.get("checkpoint") or "").strip()
            if not checkpoint:
                raise ValueError("checkpoint is required")
            ckpt = resolve_ckpt(checkpoint)
            if ckpt is None or not Path(ckpt).exists():
                raise FileNotFoundError(f"checkpoint {checkpoint!r} not found")

            transport = str(body.get("transport") or "auto").lower()
            if transport not in ("auto", "rref", "xpc"):
                raise ValueError("transport must be auto|rref|xpc")
            port = int(body.get("port", 49000))
            xpc_port = int(body.get("xpc_port", 49009))
            for name, p in (("port", port), ("xpc_port", xpc_port)):
                if not (1 <= p <= 65535):
                    raise ValueError(f"{name} out of range")
            mode = str(body.get("mode") or "goal").lower()
            if mode not in ("goal", "mission"):
                raise ValueError("mode must be goal|mission")
            ils_raw = str(body.get("ils_checkpoint") or "").strip()
            ils_ckpt = resolve_ckpt(ils_raw) if (mode == "mission" and ils_raw) else None
            shadow = bool(body.get("shadow", True))
            safety = not bool(body.get("no_safety", False))
            elev_scale = self._num(body, "elev_scale", 1.00, 0.1, 2.0)
            ail_scale = self._num(body, "ail_scale", 0.85, 0.1, 2.0)
            rud_scale = self._num(body, "rud_scale", 0.65, 0.1, 2.0)
            alt = self._num(body, "alt", None, 0.0, 12000.0)
            ias = self._num(body, "ias", None, 40.0, 68.0)
            hdg = self._num(body, "hdg", None, -360.0, 360.0)

            self.out_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            self.record_path = self.out_dir / f"record_{stamp}.jsonl"
            self.control_path = self.out_dir / f"targets_{stamp}.json"
            self.log_path = self.out_dir / f"bridge_{stamp}.log"
            self.control_path.write_text(json.dumps({"alt": alt, "ias": ias, "hdg": hdg}), encoding="utf-8")

            if mode == "mission":
                cmd = [python_executable(), "-u", "-m", "autopilot", "mission", "--xplane",
                       "--goal-checkpoint", str(ckpt), "--transport", transport,
                       "--port", str(port), "--xpc-port", str(xpc_port), "--hz", "25",
                       "--record", str(self.record_path),
                       "--elev-scale", f"{elev_scale:.3f}", "--ail-scale", f"{ail_scale:.3f}",
                       "--rud-scale", f"{rud_scale:.3f}"]
                if ils_ckpt is not None:
                    cmd += ["--ils-checkpoint", str(ils_ckpt)]
            else:
                cmd = [python_executable(), "-u", "-m", "autopilot", "bridge",
                       "--checkpoint", str(ckpt), "--transport", transport,
                       "--port", str(port), "--xpc-port", str(xpc_port), "--hz", "25",
                       "--record", str(self.record_path), "--control-file", str(self.control_path),
                       "--elev-scale", f"{elev_scale:.3f}", "--ail-scale", f"{ail_scale:.3f}",
                       "--rud-scale", f"{rud_scale:.3f}"]
                if alt is not None:
                    cmd += ["--alt", f"{alt:.1f}"]
                if ias is not None:
                    cmd += ["--ias", f"{ias:.2f}"]
                if hdg is not None:
                    cmd += ["--hdg", f"{hdg:.1f}"]
            if not shadow:
                cmd.append("--control")
            if not safety:
                cmd.append("--no-safety")

            env = dict(os.environ)
            env["PYTHONPATH"] = str(self.project_root) + os.pathsep + env.get("PYTHONPATH", "")
            self._log_fp = open(self.log_path, "ab")
            try:
                self.proc = subprocess.Popen(cmd, cwd=self.project_root, env=env,
                                             stdout=self._log_fp, stderr=subprocess.STDOUT,
                                             stdin=subprocess.DEVNULL, start_new_session=True)
            except Exception:
                self._log_fp.close()
                self._log_fp = None
                raise
            self.command = cmd
            self.started_at = time.time()
            self.error = None
            return {"ok": True, "status": self.status()}

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            proc = self.proc
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                except OSError:
                    pass
            if self._log_fp is not None:
                try:
                    self._log_fp.close()
                except OSError:
                    pass
                self._log_fp = None
            self.proc = None
        return {"ok": True, "status": self.status()}

    def set_targets(self, body: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if self.control_path is None:
                raise RuntimeError("bridge is not running")
            alt = self._num(body, "alt", None, 0.0, 12000.0)
            ias = self._num(body, "ias", None, 40.0, 68.0)
            hdg = self._num(body, "hdg", None, -360.0, 360.0)
            tmp = self.control_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"alt": alt, "ias": ias, "hdg": hdg}), encoding="utf-8")
            os.replace(tmp, self.control_path)
            return {"ok": True, "targets": {"alt": alt, "ias": ias, "hdg": hdg}}


class WebHub:
    """Потокобезопасный координатор веб-пульта: RunManager и фоновые eval/бенч-задачи."""

    def __init__(
        self,
        runs_dir: Optional[Path] = None,
        gpu_poll_interval: float = 1.0,
        gpu_smooth_window: int = 6,
        train_enabled: bool = True,
    ) -> None:
        self.train_enabled = bool(train_enabled)
        self.runs_dir = Path(runs_dir) if runs_dir else PROJECT_ROOT / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._managers: Dict[str, RunManager] = {}
        self._list_rm = RunManager(self.runs_dir)
        self._eval_jobs: Dict[str, Dict[str, Any]] = {}
        self._flight_jobs: Dict[str, Dict[str, Any]] = {}
        self._mission_job: Optional[Dict[str, Any]] = None
        self._bench_job: Optional[Dict[str, Any]] = None
        self._quick_job: Optional[Dict[str, Any]] = None
        self.bridge = BridgeRunner(self.runs_dir)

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

    def stop_all(self) -> None:
        self._gpu_stop.set()
        if self._gpu_thread.is_alive():
            self._gpu_thread.join(timeout=1.5)
        try:
            self.bridge.stop()
        except Exception:  # noqa: BLE001
            pass

    def system_info(self) -> Dict[str, Any]:
        torch_info: Dict[str, Any] = {"installed": False, "version": None, "cuda": False, "device": None}
        try:
            if importlib.util.find_spec("torch") is not None:
                torch_info["installed"] = True
                try:
                    torch_info["version"] = importlib.metadata.version("torch")
                except importlib.metadata.PackageNotFoundError:
                    pass
                import torch as _torch  # локальный импорт: веб-пульт не тянет torch при старте
                torch_info["cuda"] = bool(_torch.cuda.is_available())
                torch_info["device"] = (_torch.cuda.get_device_name(0) if torch_info["cuda"] else "cpu")
        except Exception as exc:  # noqa: BLE001
            torch_info["error"] = f"{type(exc).__name__}: {exc}"
        return {
            "gpu": self.gpu_snapshot(),
            "torch": torch_info,
            "bridge": self.bridge.status(),
            "train_enabled": self.train_enabled,
            "params": _param_specs_payload(),
            "param_bounds": {k: list(v) for k, v in PARAM_BOUNDS.items()},
            "reward_bounds": {k: list(v) for k, v in REWARD_BOUNDS.items()},
            "live_params": sorted(LIVE_PARAMS),
            "stages": [{"stage": i + 1, "name": n, "desc": d} for i, (n, d) in enumerate(STAGES)],
            "stages_by_task": {
                "goal": [{"stage": i + 1, "name": n, "desc": d} for i, (n, d) in enumerate(STAGES)],
                "ils": [{"stage": i + 1, "name": n, "desc": d} for i, (n, d) in enumerate(ILS_STAGES)],
                "takeoff": [{"stage": i + 1, "name": n, "desc": d} for i, (n, d) in enumerate(TAKEOFF_STAGES)],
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
            train = list(mgr.data.train[-400:])
            evals = list(mgr.data.evals[-50:])
            events = list(mgr.data.events[-60:])
            status = dict(mgr.data.status)
            state_str = mgr.state()
            running = mgr.is_running()
            pid = mgr.pid()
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

    def reward_suggestions(self, name: str) -> Dict[str, Any]:
        """Эвристический прогноз весов наград по последним reward_terms и eval-скором.

        Не меняет ничего сам: возвращает список рекомендуемых правок в пределах REWARD_BOUNDS.
        UI показывает их одной кнопкой, а применяет уже через /control cmd=reward.
        """
        mgr = self._manager(name)
        d = mgr.run_dir()
        if d is None or not d.exists():
            raise FileNotFoundError(f"run {name!r} not found")
        with self._lock:
            mgr.refresh()
        status = dict(mgr.data.status)
        current = {k: float(v) for k, v in (status.get("reward_weights") or {}).items() if k in REWARD_BOUNDS}
        if not current:
            cfg = self._read_json_file(d / "config.json") or {}
            current = {k: float(v) for k, v in cfg.items() if k in REWARD_BOUNDS and isinstance(v, (int, float))}

        trains = [r for r in mgr.data.train if isinstance(r.get("reward_terms"), dict)][-60:]
        evals = [r for r in mgr.data.evals][-5:]
        terms: Dict[str, List[float]] = {}
        for r in trains:
            for k, v in r["reward_terms"].items():
                if isinstance(v, (int, float)) and math.isfinite(float(v)):
                    terms.setdefault(k, []).append(float(v))
        means = {k: sum(v) / len(v) for k, v in terms.items() if v}

        suggestions: List[Dict[str, Any]] = []

        def add(w: str, suggested: float, reason: str) -> None:
            bounds = REWARD_BOUNDS.get(w)
            if not bounds:
                return
            lo, hi = bounds
            cur = float(current.get(w, 0.0))
            s = float(min(hi, max(lo, suggested)))
            if abs(s - cur) > 1e-9:
                suggestions.append({"name": w, "current": round(cur, 4), "suggested": round(s, 4),
                                    "reason": reason, "bounds": [lo, hi]})

        track = means.get("track")
        if track is not None and track < -0.5:
            add("w_alt", current.get("w_alt", 1.0) * 1.5, f"track={track:.2f}: сильнее наказывать ошибку высоты")
            add("w_spd", current.get("w_spd", 0.5) * 1.5, f"track={track:.2f}: сильнее наказывать ошибку скорости")
            add("w_hdg", current.get("w_hdg", 2.0) * 1.5, f"track={track:.2f}: сильнее наказывать ошибку курса")

        for w, key in (("w_beta", "sideslip"), ("w_rud", "rudder"), ("w_cross", "cross"),
                       ("w_roll_rate", "roll_rate"), ("w_smooth", "smooth")):
            v = means.get(key)
            if v is not None and v < -0.03:
                add(w, current.get(w, 0.0) * 1.6, f"{key}={v:.3f}: штраф растёт, усилить вес")

        if evals:
            last_score = float(evals[-1].get("score", 0.0) or 0.0)
            if last_score < 0.6:
                add("w_success_bonus", current.get("w_success_bonus", 100.0) * 1.4,
                    f"eval score={last_score:.2f}: платить больше за успешный финал эпизода")
                add("w_progress", current.get("w_progress", 10.0) * 1.3,
                    f"eval score={last_score:.2f}: усилить прогресс-сигнал")
                surv = current.get("survival_bonus", 0.3)
                if surv > 0.05:
                    add("survival_bonus", surv * 0.7, f"eval score={last_score:.2f}: меньше платить за простое выживание")
        return {
            "run": name,
            "means": {k: round(v, 4) for k, v in sorted(means.items())},
            "last_eval_score": round(float(evals[-1].get("score", 0.0) or 0.0), 4) if evals else None,
            "suggestions": suggestions[:12],
        }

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

        task = str(vals.get("task") or "goal").strip().lower()
        n_stages = len(stages_for_task(task))
        stage = int(vals.get("start_stage", 1))
        if not (1 <= stage <= n_stages):
            raise ValueError(f"invalid start_stage={stage}: expected 1..{n_stages} for task {task!r}")
        if stage != 1 and not bool(vals.get("allow_unvalidated_stage", False)):
            raise ValueError(f"start_stage 2..{n_stages} requires allow_unvalidated_stage (--allow-unvalidated-stage)")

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
            cmd = [python_executable(), "-u", "-m", "autopilot", "eval", "--checkpoint", str(ckpt_path)]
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
                python_executable(), "-u", "-m", "autopilot", "eval",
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
        # Корневой чекпоинт проекта: stage_4_done.pt / stage_5_xplane.pt /
        # stage_6_xplane.pt (версия весов, а не этап curriculum).
        if not _CKPT_NAME_RE.fullmatch(raw) or ".." in raw:
            raise ValueError(f"bad checkpoint name {raw!r}")
        path = (PROJECT_ROOT / raw).resolve()
        if path.parent != PROJECT_ROOT.resolve():
            raise ValueError(f"checkpoint outside project root: {raw!r}")
        if not path.exists():
            raise FileNotFoundError(f"checkpoint {raw!r} not found")
        return path

    def list_all_checkpoints(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []

        def _add(p: Path, run: str) -> None:
            item: Dict[str, Any] = {"label": f"{run}/{p.name}" if run else p.name,
                                    "run": run, "name": p.name}
            try:
                st = p.stat()
                item.update(size=st.st_size, mtime=st.st_mtime)
            except OSError:
                pass
            out.append(item)

        for r in self._list_rm.list_runs():
            cdir = self.runs_dir / r.name / "checkpoints"
            if not cdir.exists():
                continue
            for p in sorted(cdir.glob("*.pt"), key=lambda x: x.stat().st_mtime, reverse=True):
                _add(p, r.name)
        # Корневые чекпоинты добавляем в конце: тесты/UI ожидают прогоны первыми.
        for p in sorted(PROJECT_ROOT.glob("*.pt"), key=lambda x: x.stat().st_mtime, reverse=True):
            _add(p, "")
        return out

    def resolve_download(self, rel_or_name: str) -> Path:
        """Возвращает путь к чекпоинту для скачивания (безопасная проверка пути)."""
        p = self._resolve_any_ckpt(rel_or_name)
        if not p.is_file():
            raise FileNotFoundError(f"checkpoint {rel_or_name!r} not found")
        return p

    def bridge_status(self) -> Dict[str, Any]:
        return self.bridge.status()

    def bridge_start(self, body: Dict[str, Any]) -> Dict[str, Any]:
        return self.bridge.start(body, self._resolve_any_ckpt)

    def bridge_targets(self, body: Dict[str, Any]) -> Dict[str, Any]:
        return self.bridge.set_targets(body)

    def bridge_stop(self) -> Dict[str, Any]:
        return self.bridge.stop()

    def quick_eval(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """Быстрый прогон одного эпизода (траектория + метрики) без привязки к каталогу прогона."""
        ckpt = self._resolve_any_ckpt(str(body.get("checkpoint") or ""))
        if ckpt is None:
            raise ValueError("checkpoint is required")
        alt = float(body.get("alt_delta", 0.0))
        spd = float(body.get("spd_delta", 0.0))
        hdg = float(body.get("hdg_delta", 0.0))
        for v in (alt, spd, hdg):
            if not math.isfinite(v):
                raise ValueError("goal deltas must be finite")
        perturbed = bool(body.get("perturbed", False))
        with self._lock:
            if self._quick_job and self._quick_job.get("running"):
                raise RuntimeError("a quick eval is already running")
            job: Dict[str, Any] = {"running": True, "checkpoint": str(ckpt), "started_at": time.time(),
                                   "finished_at": None, "returncode": None, "error": None, "trajectory": None}
            self._quick_job = job

        def _worker() -> None:
            env = dict(os.environ)
            env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
            cmd = [python_executable(), "-u", "-m", "autopilot", "eval", "--checkpoint", str(ckpt),
                   "--trajectory", "--alt-delta", str(alt), "--spd-delta", str(spd), "--hdg-delta", str(hdg)]
            if perturbed:
                cmd.append("--perturbed")
            traj, err, rc = None, None, -1
            try:
                proc = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, timeout=90)
                rc = proc.returncode
                if rc == 0:
                    traj = json.loads((proc.stdout or "").strip().splitlines()[-1])
                else:
                    err = (proc.stderr or proc.stdout or f"exit {rc}").strip()
            except Exception as exc:  # noqa: BLE001
                err = f"{type(exc).__name__}: {exc}"
            with self._lock:
                job.update(running=False, finished_at=time.time(), returncode=rc, error=err, trajectory=traj)

        threading.Thread(target=_worker, name="quick-eval", daemon=True).start()
        return {"ok": True, "job": dict(job)}

    def quick_eval_status(self) -> Dict[str, Any]:
        with self._lock:
            return {"job": dict(self._quick_job) if self._quick_job else None}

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
                python_executable(), "-u", "-m", "autopilot", "mission",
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
                python_executable(), "-u", "-m", "autopilot", "benchmark",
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
            cfg = self._read_json_file(d / "config.json") or {}
            task = str(cfg.get("task") or "goal").strip().lower()
            n_stages = len(stages_for_task(task))
            stage = int(body["value"])
            if not (1 <= stage <= n_stages):
                raise ValueError(f"stage must be between 1 and {n_stages} for task {task!r}")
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
                    page = HTML_PAGE
                    if not hub.train_enabled:
                        for tab in ("train", "eval"):
                            page = page.replace(f'data-tab="{tab}"',
                                                f'data-tab="{tab}" style="display:none"')
                    self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", page.encode("utf-8"))
                    return
                if path == "/api/system":
                    self._send_json(HTTPStatus.OK, hub.system_info())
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
                if path == "/api/checkpoints":
                    self._send_json(HTTPStatus.OK, {"checkpoints": hub.list_all_checkpoints()})
                    return
                if path == "/api/download":
                    ck = str(qs.get("checkpoint", [""])[0]).strip()
                    if not ck:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "checkpoint is required"})
                        return
                    p = hub.resolve_download(ck)
                    data = p.read_bytes()
                    fname = p.name.replace('"', "_")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(data)
                    return
                if path == "/api/bridge/status":
                    self._send_json(HTTPStatus.OK, hub.bridge_status())
                    return
                if path == "/api/quick_eval":
                    self._send_json(HTTPStatus.OK, hub.quick_eval_status())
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
                m_rewards = re.fullmatch(r"/api/run/([^/]+)/reward_suggestions", path)
                if m_rewards:
                    name = urllib.parse.unquote(m_rewards.group(1))
                    self._send_json(HTTPStatus.OK, hub.reward_suggestions(name))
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
                if path == "/api/bridge/start":
                    self._send_json(HTTPStatus.OK, hub.bridge_start(body))
                    return
                if path == "/api/bridge/stop":
                    self._send_json(HTTPStatus.OK, hub.bridge_stop())
                    return
                if path == "/api/bridge/targets":
                    self._send_json(HTTPStatus.OK, hub.bridge_targets(body))
                    return
                if path == "/api/quick_eval":
                    self._send_json(HTTPStatus.OK, hub.quick_eval(body))
                    return
                m_ctrl = re.fullmatch(r"/api/run/([^/]+)/control", path)
                if m_ctrl:
                    name = urllib.parse.unquote(m_ctrl.group(1))
                    self._send_json(HTTPStatus.OK, hub.control_run(name, body))
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"unknown endpoint {path}"})
            except Exception as exc:  # noqa: BLE001
                self._dispatch_error(exc)

    return Handler



def create_server(
    host: str = "0.0.0.0",
    port: int = 8080,
    runs_dir: Optional[Path] = None,
    gpu_poll_interval: float = 1.0,
    gpu_smooth_window: int = 6,
    train_enabled: bool = True,
) -> Tuple[ThreadingHTTPServer, WebHub]:
    hub = WebHub(
        runs_dir=runs_dir,
        gpu_poll_interval=gpu_poll_interval,
        gpu_smooth_window=gpu_smooth_window,
        train_enabled=train_enabled,
    )
    srv = ThreadingHTTPServer((host, int(port)), make_handler(hub))
    srv.daemon_threads = True
    return srv, hub


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(prog="autopilot web", description="Локальный веб-пульт управления обучением.")
    ap.add_argument("--host", default="0.0.0.0", help="IP для прослушивания (по умолчанию: 0.0.0.0)")
    ap.add_argument("--port", type=int, default=8080, help="Порт HTTP-сервера (по умолчанию: 8080)")
    ap.add_argument("--runs-dir", default=None, help="Каталог прогонов (по умолчанию: <project>/runs)")
    ap.add_argument("--gpu-poll-interval", type=float, default=1.0, help="Интервал фонового опроса nvidia-smi в сек (по умолчанию: 1.0)")
    ap.add_argument("--gpu-smooth-window", type=int, default=6, help="Окно скользящего среднего загрузки GPU (по умолчанию: 6)")
    ap.add_argument("--no-train", action="store_true",
                    help="режим локального пульта: скрыть обучение/eval, оставить мост и системный статус")
    args = ap.parse_args(argv)

    srv, hub = create_server(
        host=args.host,
        port=args.port,
        runs_dir=Path(args.runs_dir) if args.runs_dir else None,
        gpu_poll_interval=args.gpu_poll_interval,
        gpu_smooth_window=args.gpu_smooth_window,
        train_enabled=not args.no_train,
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
