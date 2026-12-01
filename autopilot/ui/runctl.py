"""
runctl.py
=========
Потокобезопасное управление процессом обучения без зависимостей от curses и torch:

* запуск тренера как независимого дочернего процесса (продолжает работать при закрытии UI);
* проверка живости процесса через status.json / trainer.pid и /proc;
* атомарная дозапись команд в `control.jsonl`;
* инкрементальное чтение `metrics.jsonl`, `status.json` и хвоста `train.log`.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..rl.config import to_argv

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def python_executable() -> str:
    """Интерпретатор для дочерних процессов (мост/eval/train).

    Веб-пульт не требует torch и может быть запущен системным `python`, а мост,
    eval и обучение — требуют. Поэтому дочерние процессы всегда запускаем
    интерпретатором проекта (`.venv/bin/python`), а не тем, чем стартовал web.
    Переопределение: `AUTOPILOT_PYTHON=/path/to/python`.
    """
    explicit = os.environ.get("AUTOPILOT_PYTHON", "").strip()
    if explicit:
        p = Path(explicit).expanduser()
        if p.exists() and os.access(p, os.X_OK):
            return str(p)
    for rel in (".venv/bin/python", "venv/bin/python"):
        p = PROJECT_ROOT / rel
        if p.exists() and os.access(p, os.X_OK):
            return str(p)
    return sys.executable


def pid_alive(pid: int) -> bool:
    """True, если процесс с данным PID существует и не является зомби."""
    if pid <= 0:
        return False
    try:
        with open(f"/proc/{pid}/stat") as f:
            state = f.read().rsplit(")", 1)[1].split()[0]
        return state != "Z"
    except FileNotFoundError:
        return False
    except (OSError, IndexError):
        pass
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


@dataclass
class RunSummary:
    name: str
    state: str = "new"
    step: int = 0
    stage: int = 1
    mtime: float = 0.0


@dataclass
class RunData:
    """Кэшированное содержимое файлов выбранного прогона."""
    train: List[Dict[str, Any]] = field(default_factory=list)
    evals: List[Dict[str, Any]] = field(default_factory=list)
    events: List[Dict[str, Any]] = field(default_factory=list)
    status: Dict[str, Any] = field(default_factory=dict)
    offset: int = 0


class RunManager:
    def __init__(self, runs_dir: Optional[Path] = None) -> None:
        self.runs_dir = Path(runs_dir) if runs_dir else PROJECT_ROOT / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.selected: Optional[str] = None
        self.proc: Optional[subprocess.Popen] = None
        self.data = RunData()
        self._log_cache: List[str] = []

    # Поиск и выбор прогона
    def run_dir(self, name: Optional[str] = None) -> Optional[Path]:
        with self._lock:
            target = name or self.selected
        return self.runs_dir / target if target else None

    def list_runs(self) -> List[RunSummary]:
        out: List[RunSummary] = []
        for d in self.runs_dir.iterdir():
            if not d.is_dir():
                continue
            s = RunSummary(name=d.name, mtime=d.stat().st_mtime)
            st = self._read_json(d / "status.json")
            if st:
                s.state, s.step, s.stage = st.get("state", "?"), int(st.get("step", 0)), int(st.get("stage", 1))
                if s.state in ("running", "paused") and not pid_alive(int(st.get("pid", 0))):
                    s.state = "dead"
            out.append(s)
        out.sort(key=lambda r: r.mtime, reverse=True)
        return out

    def select(self, name: Optional[str]) -> None:
        with self._lock:
            self.selected = name
            self.data = RunData()
            self._log_cache = []

    @staticmethod
    def new_run_name() -> str:
        return datetime.now().strftime("goalpilot_%Y%m%d_%H%M%S")

    # Управление процессом обучения
    def pid(self) -> int:
        with self._lock:
            d = self.run_dir()
            if d is None:
                return 0
            st = self._read_json(d / "status.json")
            pid = int(st.get("pid", 0)) if st else 0
            if st and st.get("state") in ("finished", "stopped", "error"):
                return 0
            if not pid:
                try:
                    pid = int((d / "trainer.pid").read_text().strip())
                except (OSError, ValueError):
                    pid = 0
            return pid

    def is_running(self) -> bool:
        with self._lock:
            if self.proc is not None and self.proc.poll() is not None:
                self.proc = None  # подбираем завершившийся дочерний процесс
            return pid_alive(self.pid())

    def launch(self, values: Dict[str, Any]) -> str:
        """Запускает процесс обучения в отдельной сессии; бросает RuntimeError, если уже запущен."""
        with self._lock:
            if self.is_running():
                raise RuntimeError("a trainer is already running for this run")
            values = dict(values)
            name = values.get("run_name") or self.selected or self.new_run_name()
            values["run_name"] = name
            values["runs_dir"] = str(self.runs_dir)
            run_dir = self.runs_dir / name
            run_dir.mkdir(parents=True, exist_ok=True)

            argv = [python_executable(), "-u", "-m", "autopilot", "train"] + to_argv(values)
            env = dict(os.environ)
            env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
            # Закрываем файловый дескриптор лога в родителе сразу после fork, чтобы не утекали FD
            with open(run_dir / "train.log", "ab") as log:
                log.write(f"\n$ {' '.join(argv)}\n".encode())
                log.flush()
                self.proc = subprocess.Popen(
                    argv, cwd=PROJECT_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL, start_new_session=True,
                )
            (run_dir / "trainer.pid").write_text(str(self.proc.pid))
            # Убираем старый status.json, чтобы UI сразу видел "starting" вместо прошлого статуса
            try:
                (run_dir / "status.json").unlink()
            except FileNotFoundError:
                pass
            self.select(name)
            return name

    def send(self, cmd: Dict[str, Any]) -> None:
        with self._lock:
            d = self.run_dir()
            if d is None:
                raise RuntimeError("no run selected")
            payload = (json.dumps(cmd) + "\n").encode("utf-8")
            with open(d / "control.jsonl", "ab") as f:
                f.write(payload)

    def terminate(self) -> None:
        """Мягкая остановка через SIGTERM: тренер доигрывает апдейт и сохраняет latest.pt."""
        pid = self.pid()
        if pid_alive(pid):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass

    def kill(self) -> None:
        """Жёсткий SIGKILL: мгновенная остановка без сохранения текущего апдейта."""
        pid = self.pid()
        if pid_alive(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass

    # Чтение телеметрии и логов
    @staticmethod
    def _read_json(path: Path) -> Optional[Dict[str, Any]]:
        try:
            return json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return None

    def refresh(self) -> None:
        with self._lock:
            d = self.run_dir()
            if d is None or not d.exists():
                return
            st = self._read_json(d / "status.json")
            if st is not None:
                self.data.status = st
            mp = d / "metrics.jsonl"
            try:
                size = mp.stat().st_size
            except FileNotFoundError:
                return
            if size < self.data.offset:  # файл был перезаписан заново
                self.data = RunData(status=self.data.status)
            if size == self.data.offset:
                return
            with open(mp, "rb") as f:
                f.seek(self.data.offset)
                chunk = f.read()
            # Читаем только законченные строки, оставляя недописанный хвост на следующий тик
            last_nl = chunk.rfind(b"\n")
            if last_nl < 0:
                return
            self.data.offset += last_nl + 1
            for line in chunk[:last_nl].decode("utf-8", "replace").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict):
                    continue
                kind = rec.get("type")
                if kind == "train":
                    self.data.train.append(rec)
                    if len(self.data.train) > 5000:
                        del self.data.train[:1000]
                elif kind == "eval":
                    self.data.evals.append(rec)
                elif kind == "event":
                    self.data.events.append(rec)

    def state(self) -> str:
        """Текущее состояние выбранного прогона."""
        with self._lock:
            if self.selected is None:
                return "no run"
            st = self.data.status.get("state")
            if self.is_running():
                return st if st in ("running", "paused") else "starting"
            if st in ("finished", "stopped", "error"):
                return st
            if st in ("running", "paused"):
                return "dead"
            d = self.run_dir()
            if st is None and d is not None and (d / "trainer.pid").exists():
                return "crashed"
            return "idle"

    def tail_log(self, n: int = 200) -> List[str]:
        d = self.run_dir()
        if d is None:
            return []
        try:
            with open(d / "train.log", "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - 65536))
                text = f.read().decode("utf-8", "replace")
        except FileNotFoundError:
            return []
        return text.splitlines()[-n:]
