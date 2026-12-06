"""
ppo.py
======
GPU-нативный цикл обучения PPO для целевого автопилота (рассчитан на Tesla P100 sm_60 и слабый CPU).

* Все среды, буферы rollout, расчёт GAE и оптимизация живут на одном GPU без лишних копирований на CPU.
* Корректное разделение `terminated` и `truncated`: при таймауте эпизода добавляется бутстрап
  gamma * V(final_observation), при аварии цепочка ценности обрывается.
* Нормализация наград по скользящему СКО дисконтированного возврата.
* Авто-переход между этапами curriculum после успешной оценки; смешанный повтор прошлых этапов.
* Каталог прогона `runs/<name>/`:
    command.txt  config.json  train.log  metrics.jsonl  status.json
    control.jsonl  changes.jsonl  autopilot_weights.pt  checkpoints/{latest,best,stage_*_done}.pt
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import shlex
import signal
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from ..check import configure_fp32_eager, has_arch_kernel
from ..sim.goal_env import GOAL_OBS_DIM, NUM_STAGES, OBS_SPEC_VERSION, REWARD_VERSION, GoalEnvConfig, GoalFlightEnv
from ..sim.ils_env import ILS_NUM_STAGES, ILS_OBS_DIM, ILS_OBS_SPEC_VERSION, ILSEnvConfig, ILSFlightEnv
from ..sim.takeoff_env import (TAKEOFF_NUM_STAGES, TakeoffEnvConfig, TakeoffFlightEnv,
                               evaluate_takeoff)
from .config import (ADVANCE_CEIL_FRAC, ILS_STAGE_CEILING, KL_LR_MAX, KL_LR_MIN, LIVE_PARAMS, REWARD_BOUNDS,
                     STAGE_CEILING, adapt_lr_factor, advance_threshold, apply_preset,
                     auto_batch_config)
from .evaluate import evaluate_stages
from .live import LiveParams
from .policy import ActorCriticNet
from .ppo_update import ppo_update
from .state import ACTION_DIST, CKPT_VERSION, CheckpointError, TrainState, check_meta

# Сколько раз за этап разрешено авто-восстановление из best.pt. Дальше откаты бессмысленны:
# прогон должен продолжать обучение (best.pt остаётся на диске как эталон качества).
MAX_RECOVERIES_PER_STAGE = 3
# Порог «деградации» и «застоя» для авто-восстановления. Прежний порог 0.12 по среднему score
# не срабатывал при падении s5 с 0.29 до 0.07 (среднее падало всего на 0.044), и прогон
# тихо жёг 8 млрд шагов. Теперь: падение на 0.05 ИЛИ отсутствие нового best 100 эвалов.
COLLAPSE_DROP = 0.05
STALE_EVALS = 100
#: Минимальный best_score, при котором имеет смысл откат к best.pt и рост anchor_kl.
#: При старте с нуля best_score≈0: откат возвращает нулевую политику, а усиленный
#: KL-штраф к ней блокирует обучение (наблюдалось: anchor_kl 0.58 при coef 0.05).
MIN_RECOVERY_SCORE = 0.10
#: log_std (sigma≈0.6) при входе на новый этап curriculum: без исследования манёвр
#: (например, перехват LOC на этапе 2) не будет найден, а mc-энтропия при tanh-насыщении
#: сама по себе только уменьшает sigma.
EXPLORE_LOG_STD = -0.5


def check_cuda_arch(device: torch.device) -> None:
    """Проверяет поддержку GPU (включая sm_60 для P100) и включает строгий eager float32 без torch.compile/bfloat16."""
    configure_fp32_eager()
    if device.type != "cuda":
        return
    major, minor = torch.cuda.get_device_capability(device)
    arch = f"sm_{major}{minor}"
    arches = list(torch.cuda.get_arch_list())
    if not has_arch_kernel(arches, arch, major, minor) or (major, minor) < (6, 0):
        raise RuntimeError(
            f"This PyTorch build ({torch.__version__}) has no supported kernels for your GPU ({arch}); "
            f"it ships {arches}.  For Pascal (P100, sm_60) install the last wheel that includes it:\n"
            "  pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126"
        )
    if arch == "sm_60" and not has_arch_kernel(arches, "sm_60", 6, 0):
        raise RuntimeError("Tesla P100 requires sm_60 kernels in the PyTorch build.")


class RunningMeanStd:
    """Онлайн-оценка среднего и дисперсии по батчам (алгоритм Уэлфорда для батчей)."""

    def __init__(self) -> None:
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4

    def update(self, x: torch.Tensor) -> None:
        x = x.reshape(-1).float()
        bm, bv, bc = x.mean().item(), x.var(unbiased=False).item(), float(x.numel())
        delta, tot = bm - self.mean, self.count + bc
        m2 = self.var * self.count + bv * bc + delta * delta * self.count * bc / tot
        self.mean += delta * bc / tot
        self.var, self.count = m2 / tot, tot


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


class Trainer:
    def __init__(self, args) -> None:
        apply_preset(args)
        self.args = args
        # Гиперпараметры, заданные флагами CLI: при resume они важнее значений из чекпоинта
        self.explicit_params = set(getattr(args, "explicit_params", None) or ())
        self.device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        check_cuda_arch(self.device)
        on_gpu = self.device.type == "cuda"
        vram_gib = (torch.cuda.get_device_properties(self.device).total_memory / (2 ** 30)) if on_gpu else 0.0
        auto_envs, auto_mb = auto_batch_config(on_gpu, vram_gib)
        self.num_envs = args.num_envs or auto_envs
        if not getattr(args, "minibatch_size", 0):
            batch_cap = max(1, int(getattr(args, "num_steps", 64)) * int(self.num_envs))
            args.minibatch_size = min(auto_mb, batch_cap)

        name = args.run_name or datetime.now().strftime("goalpilot_%Y%m%d_%H%M%S")
        self.run_name = name
        self.run_dir = Path(args.runs_dir) / name
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.status_path = self.run_dir / "status.json"
        self.control_path = self.run_dir / "control.jsonl"
        self.control_path.touch(exist_ok=True)
        self._control_offset = self.control_path.stat().st_size

        torch.manual_seed(args.seed)
        self.task = str(getattr(args, "task", "goal") or "goal").strip().lower()
        if self.task not in ("goal", "ils", "takeoff"):
            raise ValueError(f"unknown task {self.task!r}; expected 'goal', 'ils' or 'takeoff'")
        is_ils = self.task == "ils"
        self.obs_dim = ILS_OBS_DIM if is_ils else GOAL_OBS_DIM
        self.obs_spec_version = ILS_OBS_SPEC_VERSION if is_ils else OBS_SPEC_VERSION
        self.num_stages = ILS_NUM_STAGES if is_ils else (TAKEOFF_NUM_STAGES if self.task == "takeoff" else NUM_STAGES)

        hidden = tuple(int(h) for h in str(args.hidden).split(",") if h.strip())
        sep_vf = bool(getattr(args, "separate_vf", False))
        self.policy = ActorCriticNet(obs_dim=self.obs_dim, hidden=hidden, separate_vf=sep_vf).to(self.device)
        # eps=1e-8: у актора градиенты на 1-2 порядка меньше, чем у критика, и с eps=1e-5
        # Adam гасил именно их (политика «не училась», а ствол уезжал за критиком).
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=args.lr, eps=1e-8)
        self.rms = RunningMeanStd()

        self.global_step = 0
        self.update = 0
        self.stage = max(1, min(self.num_stages, int(args.start_stage)))
        self.stage_start_step = 0
        self.best_score = -1.0
        self.last_eval: Dict[str, Any] = {}

        delay_steps = max(0, int(getattr(args, "action_delay", 0)))
        if is_ils:
            self.env = ILSFlightEnv(
                ILSEnvConfig(num_envs=self.num_envs, device=str(self.device), stage=self.stage,
                             mix_current=args.mix_current, noise_scale=args.noise_scale,
                             action_delay_steps=delay_steps),
                seed=args.seed,
            )
            self.eval_env = ILSFlightEnv(
                ILSEnvConfig(num_envs=args.eval_envs, device=str(self.device), noise_scale=args.noise_scale),
                seed=args.seed + 1,
            )
        elif self.task == "takeoff":
            self.env = TakeoffFlightEnv(
                TakeoffEnvConfig(num_envs=self.num_envs, device=str(self.device), stage=self.stage,
                                 mix_current=args.mix_current),
                seed=args.seed,
            )
            self.eval_env = TakeoffFlightEnv(
                TakeoffEnvConfig(num_envs=args.eval_envs, device=str(self.device)), seed=args.seed + 1,
            )
        else:
            self.env = GoalFlightEnv(
                GoalEnvConfig(num_envs=self.num_envs, device=str(self.device), stage=self.stage,
                              mix_current=args.mix_current, noise_scale=args.noise_scale,
                              action_delay_steps=delay_steps, gamma=float(args.gamma)),
                seed=args.seed,
            )
            self.eval_env = GoalFlightEnv(
                GoalEnvConfig(num_envs=args.eval_envs, device=str(self.device), noise_scale=args.noise_scale,
                              gamma=float(args.gamma),
                              eval_action_delay=int(getattr(args, "eval_delay", 0) or 0)),
                seed=args.seed + 1,
            )
        self.env.defer_episode_info = bool(on_gpu and self.task != "takeoff")
        # Тренер хранит и валидирует все параметры, доступные для живого редактирования.
        # Веса награды берём только те, что реально есть у среды: у ILS-среды свой набор.
        rewards = {k: getattr(self.env.cfg, k) for k in REWARD_BOUNDS if hasattr(self.env.cfg, k)}
        self.live = LiveParams({k: getattr(args, k) for k in LIVE_PARAMS}, rewards)
        self.need_env_reset = False
        self.anchor_policy: Optional[ActorCriticNet] = None
        self._collapse_streak = 0
        self._evals_since_best = 0
        self._recovery_count = 0
        self._recovery_disabled = False
        self._need_baseline_eval = False

        self._resume_if_requested()
        if self.best_score > 0.0:
            self._refresh_anchor()
            if not (self.ckpt_dir / "best.pt").exists():
                self._save("best.pt", weights_only_copy=True)

        self.state = "running"
        self.stop_requested = False
        self.paused = False
        self.save_requested = False
        self.eval_requested = False
        self.sps = 0.0
        # Разложение времени апдейта: sps выше считает только rollout+update и не видит,
        # сколько реально стоит eval. Эти поля пишутся в metrics.jsonl и status.json.
        self.rollout_ms = 0.0
        self.update_ms = 0.0
        self.eval_ms = 0.0
        self.wall_sps = 0.0
        self.t_start = time.time()

        cmd = shlex.join([sys.executable, "-m", "autopilot"] + sys.argv[1:])
        with open(self.run_dir / "command.txt", "a") as f:
            f.write(f"# {datetime.now().isoformat(timespec='seconds')}\n{cmd}\n")
        cfg = {k: v for k, v in vars(args).items() if k != "explicit_params"}
        (self.run_dir / "config.json").write_text(json.dumps(cfg, indent=2, default=str))

    # Сохранение и загрузка состояния обучения
    def _resume_if_requested(self) -> None:
        a = self.args
        if not a.resume:
            return
        path = self.ckpt_dir / "latest.pt" if a.resume == "auto" else Path(a.resume)
        if not path.exists():
            if a.resume == "auto":
                print(f"[resume] no latest.pt in {self.ckpt_dir}; starting fresh")
                return
            raise FileNotFoundError(path)
        ck = torch.load(path, map_location=self.device, weights_only=False)
        foreign = path.resolve().parent.parent != self.run_dir.resolve()
        self._restore(ck, restore_rng=True)
        if foreign:
            stale = self.best_score
            self.best_score = -1.0
            self._need_baseline_eval = True
            print(f"[resume] {path} is from another run: inherited best_score={stale:.3f} is not comparable "
                  f"with this evaluator, re-baselining with a fresh eval", flush=True)
        if self.global_step >= int(a.total_timesteps):
            old_total = int(a.total_timesteps)
            a.total_timesteps = self.global_step + 50_000_000
            print(f"[resume] total_timesteps={old_total:,} is below the resumed step {self.global_step:,}; "
                  f"extended to {a.total_timesteps:,} (use --max-updates to bound the session)", flush=True)
        print(f"[resume] loaded {path} (step {self.global_step:,}, stage {self.stage})", flush=True)

    def _train_state(self) -> TrainState:
        return TrainState(
            global_step=self.global_step, update=self.update, stage=self.stage,
            stage_start_step=self.stage_start_step, best_score=self.best_score,
            reward_rms=[self.rms.mean, self.rms.var, self.rms.count],
            live_params=dict(self.live.params), reward_weights=dict(self.live.rewards),
            last_agent_change_update=dict(self.live.last_agent_change_update),
            reward_version=REWARD_VERSION)

    def _rng_state(self) -> Dict[str, Any]:
        st: Dict[str, Any] = {"torch": torch.get_rng_state(), "env": self.env.dyn.gen.get_state(),
                              "eval_env": self.eval_env.dyn.gen.get_state()}
        if torch.cuda.is_available():
            st["cuda"] = torch.cuda.get_rng_state_all()
        return st

    def _checkpoint_dict(self) -> Dict[str, Any]:
        ck = self.policy.checkpoint_meta(self.obs_spec_version)
        ck.update(model=self.policy.state_dict(), optimizer=self.optimizer.state_dict(),
                  train_state=self._train_state().to_dict(), rng=self._rng_state(), args=vars(self.args))
        return ck

    def _mirror_live(self) -> None:
        """Синхронизирует подтверждённые live-значения в args и конфигурацию среды."""
        for k, v in self.live.params.items():
            setattr(self.args, k, v)
        for k, v in self.live.rewards.items():
            setattr(self.env.cfg, k, v)
        self.env.set_curriculum(self.stage, self.args.mix_current)

    def _restore(self, ck: Dict[str, Any], restore_rng: bool) -> None:
        """Восстанавливает согласованное состояние обучения целиком; несовместимый чекпоинт отвергается заранее."""
        check_meta(ck, self.obs_dim, self.obs_spec_version)
        ts = TrainState.from_dict(ck["train_state"])
        model = ck["model"]
        # Архитектуру берём из policy_config, а НЕ из наличия ключей `critic_backbone.*`:
        # у shared-trunk модели `self.critic_backbone = self.backbone`, поэтому state_dict()
        # содержит 4 алиаса `critic_backbone.*` на те же тензоры. Проверка по ключам не отличает
        # shared от separate_vf, из-за чего миграция не срабатывала и optimizer.load_state_dict
        # падал на размере группы (в чекпойнте 9 параметров, в separate_vf их 13).
        ck_sep_vf = bool(ck.get("policy_config", {}).get("separate_vf", False))
        self_sep_vf = bool(getattr(self.policy, "separate_vf", False))
        self.policy.load_state_dict(model)
        if ck_sep_vf == self_sep_vf:
            self.optimizer.load_state_dict(ck["optimizer"])
        else:
            # Смена архитектуры: моменты Adam относятся к другому набору тензоров и не
            # переносятся. Веса, счётчики шагов и нормировка наград при этом сохраняются.
            print(f"[resume] architecture changed (separate_vf {ck_sep_vf} -> {self_sep_vf}): "
                  f"optimizer state reset, weights/counters kept", flush=True)
        self.global_step, self.update, self.stage = ts.global_step, ts.update, ts.stage
        # Fine-tuning с явным --start-stage (например, stage_4_done -> stage_5_xplane)
        # должен стартовать с указанного этапа, а не молча откатываться к этапу чекпоинта.
        if "start_stage" in self.explicit_params:
            target = max(1, min(self.num_stages, int(self.args.start_stage)))
            if target != self.stage:
                print(f"[resume] curriculum stage overridden by --start-stage: {self.stage} -> {target}", flush=True)
                self.stage = target
                self.stage_start_step = ts.global_step
                self.args.stage_start_step = ts.global_step
        self.stage_start_step, self.best_score = ts.stage_start_step, ts.best_score
        self.rms.mean, self.rms.var, self.rms.count = ts.reward_rms
        # Явно заданные CLI-гиперпараметры не перетираются значениями из чекпоинта
        restored = {k: v for k, v in ts.live_params.items() if k not in self.explicit_params}
        same_reward = int(getattr(ts, "reward_version", 0)) == int(REWARD_VERSION)
        rewards = ({**self.live.rewards, **{k: v for k, v in ts.reward_weights.items() if k in self.live.rewards}}
                   if same_reward else dict(self.live.rewards))
        self.live = LiveParams({**self.live.params, **restored}, rewards, ts.last_agent_change_update)
        if not same_reward:
            # Чекпоинт писался с другой функцией награды: его веса возврата не восстанавливаем
            # (они относятся к другой шкале), но и не обнуляем нормировщик. Замер: при
            # обнулении (mean 0, var 1) возврат нового прогона (-2000 из-за нового штрафа)
            # на первом же апдейте давал преимущества в ~2000 раз больше прежних, и политика
            # разваливалась за 20 млн шагов (eval s1: 1.00 -> 0.00). Старая нормировка
            # (mean ~-200) отличается от новой в разы, а не в тысячи раз, — этого достаточно,
            # дальше RMS адаптируется сам.
            self.rms.var = max(float(self.rms.var), 1.0)
            print(f"[resume] reward function changed (reward_version {getattr(ts, 'reward_version', 0)} -> "
                  f"{REWARD_VERSION}): keeping current reward weights and return normalizer", flush=True)
        self._mirror_live()
        if restore_rng and "rng" in ck:
            r = ck["rng"]
            torch.set_rng_state(r["torch"].cpu())
            self.env.dyn.gen.set_state(r["env"].cpu())
            self.eval_env.dyn.gen.set_state(r["eval_env"].cpu())
            if "cuda" in r and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([x.cpu() for x in r["cuda"]])
        self.need_env_reset = True

    def _save(self, name: str, weights_only_copy: bool = False) -> None:
        path = self.ckpt_dir / name
        tmp = path.with_suffix(".tmp")
        torch.save(self._checkpoint_dict(), tmp)
        os.replace(tmp, path)
        if weights_only_copy:
            w = self.run_dir / "autopilot_weights.pt"
            tmp = w.with_suffix(".tmp")
            meta = self.policy.checkpoint_meta(self.obs_spec_version)
            meta.update(model=self.policy.state_dict(), stage=self.stage, global_step=self.global_step)
            torch.save(meta, tmp)
            os.replace(tmp, w)

    def _log(self, record: Dict[str, Any]) -> None:
        record.setdefault("time", time.time())
        payload = (json.dumps(record) + "\n").encode("utf-8")
        with open(self.metrics_path, "ab") as f:
            f.write(payload)

    def _event(self, msg: str) -> None:
        print(f"[event] {msg}", flush=True)
        self._log({"type": "event", "msg": msg, "step": self.global_step})

    def _write_status(self, state: Optional[str] = None) -> None:
        if state:
            self.state = state
        s = {
            "pid": os.getpid(), "state": self.state, "run_name": self.run_name, "task": self.task,
            "device": str(self.device), "num_envs": self.num_envs,
            "step": self.global_step, "total": self.args.total_timesteps, "update": self.update,
            "stage": self.stage, "stage_start_step": self.stage_start_step,
            "auto_curriculum": bool(self.args.auto_curriculum), "mix_current": self.args.mix_current,
            "sps": self.sps, "elapsed": time.time() - self.t_start, "time": time.time(),
            "rollout_ms": self.rollout_ms, "update_ms": self.update_ms,
            "eval_ms": self.eval_ms, "wall_sps": self.wall_sps,
            "best_score": self.best_score,
            **self.live.snapshot(),
            "last_agent_change_update": dict(self.live.last_agent_change_update),
            "ckpt_version": CKPT_VERSION, "obs_dim": int(self.obs_dim), "action_dist": ACTION_DIST,
        }
        _atomic_write(self.status_path, json.dumps(s))

    # Чтение и применение живых команд из control.jsonl
    def _poll_control(self) -> bool:
        """Считывает только завершённые строки из control.jsonl, не теряя недописанный хвост."""
        try:
            size = self.control_path.stat().st_size
        except FileNotFoundError:
            return False
        if size < self._control_offset:
            self._control_offset = 0
        if size == self._control_offset:
            return False
        with open(self.control_path, "rb") as f:
            f.seek(self._control_offset)
            data = f.read()
        last_nl = data.rfind(b"\n")
        if last_nl < 0:
            return False
        self._control_offset += last_nl + 1
        acted = False
        for line in data[:last_nl].decode("utf-8", "replace").splitlines():
            if not line.strip():
                continue
            try:
                self._handle_command(json.loads(line))
                acted = True
            except (json.JSONDecodeError, ValueError, KeyError, TypeError, OSError, RuntimeError, CheckpointError) as exc:
                self._event(f"bad control command {line!r}: {exc}")
        return acted

    def _handle_command(self, c: Dict[str, Any]) -> None:
        cmd = c.get("cmd")
        if cmd == "pause":
            self.paused = True
            self._event("paused")
        elif cmd == "resume":
            self.paused = False
            self._event("resumed")
        elif cmd == "stop":
            self.stop_requested = True
            self._event("stop requested")
        elif cmd == "save":
            self.save_requested = True
        elif cmd == "eval":
            self.eval_requested = True
        elif cmd == "stage":
            self._set_stage(int(c["value"]), "manual")
        elif cmd == "budget":
            new_tot = max(1_000_000, min(10_000_000_000_000, int(c["value"])))
            old_tot = self.args.total_timesteps
            self.args.total_timesteps = new_tot
            self._event(f"budget total_timesteps: {old_tot:,} -> {new_tot:,}")
        elif cmd in ("set", "reward"):
            kind = "param" if cmd == "set" else "reward"
            rec = self.live.propose(kind, c.get("name"), c.get("value"), source=str(c.get("source", "ui")),
                                    update=self.update, reason=c.get("reason", ""))
            rec.update(time=time.time(), step=self.global_step, cmd=cmd)
            payload = (json.dumps(rec, default=str) + "\n").encode("utf-8")
            with open(self.run_dir / "changes.jsonl", "ab") as f:
                f.write(payload)
            if rec["accepted"]:
                self._mirror_live()
                self._event(f"{kind} {rec['name']}: {rec['old']} -> {rec['applied']} ({rec['source']})"
                            + ("; reward scale shifts, expect a transient" if kind == "reward" else ""))
            else:
                self._event(f"REJECTED {kind} {rec['name']} = {rec['proposed']!r}: {rec['error']}")
        elif cmd == "load":
            self._load_checkpoint_weights(str(c["name"]))

    def _refresh_anchor(self) -> None:
        """Обновляет замороженный якорь политики для KL-регуляризации против забывания этапов."""
        if float(getattr(self.args, "anchor_kl_coef", 0.0) or 0.0) <= 0.0:
            self.anchor_policy = None
            return
        if self.anchor_policy is None:
            anc = copy.deepcopy(self.policy).to(self.device)
            anc.eval()
            for p in anc.parameters():
                p.requires_grad_(False)
            self.anchor_policy = anc
        else:
            self.anchor_policy.load_state_dict(self.policy.state_dict())

    def _load_checkpoint_weights(self, name: str, keep_progress: bool = False) -> None:
        """Откат прогона к указанному чекпоинту (кроме ГПСЧ).

        keep_progress=True — «мягкий» откат для авто-восстановления: веса, оптимизатор и
        нормировка наград возвращаются к чекпоинту, а счётчики шагов, этап curriculum и
        подобранные на лету гиперпараметры сохраняются. Иначе прогон бесконечно переигрывает
        один и тот же отрезок: шаг откатывается, lr/anchor сбрасываются к значениям чекпоинта.
        """
        if not re.fullmatch(r"[A-Za-z0-9_.\-]+\.pt", name) or ".." in name:
            raise ValueError(f"bad checkpoint name {name!r}")
        path = self.ckpt_dir / name
        if not path.exists():
            raise FileNotFoundError(path)
        ck = torch.load(path, map_location=self.device, weights_only=False)
        if keep_progress:
            ck_stage = int(ck.get("train_state", {}).get("stage", self.stage))
            if ck_stage != self.stage:
                self._event(f"skip rollback to {name}: it belongs to stage {ck_stage}, current stage {self.stage}")
                return
            keep = (self.global_step, self.update, self.stage, self.stage_start_step,
                    dict(self.live.params), dict(self.live.rewards), dict(self.live.last_agent_change_update))
        self._restore(ck, restore_rng=False)
        if keep_progress:
            self.global_step, self.update, self.stage, self.stage_start_step = keep[:4]
            self.live = LiveParams(keep[4], keep[5], keep[6])
            self._mirror_live()
        self._refresh_anchor()
        self._collapse_streak = 0
        self._event(f"ROLLBACK to {name}: step {self.global_step:,}, stage {self.stage}"
                    + ("" if keep_progress else " (full state restored)"))

    def _set_stage(self, stage: int, why: str) -> None:
        stage = max(1, min(self.num_stages, stage))
        if stage == self.stage:
            return
        old_stage = self.stage
        self.stage = stage
        self.stage_start_step = self.global_step
        self.best_score = -1.0
        self._recovery_count = 0
        self._recovery_disabled = False
        self._collapse_streak = 0
        self._evals_since_best = 0
        # best.pt прошлого этапа несравним с оценкой нового набора этапов: убираем его из
        # авто-восстановления, но оставляем на диске как эталон завершённого этапа.
        prev_best = self.ckpt_dir / "best.pt"
        if prev_best.exists():
            archived = self.ckpt_dir / f"best_stage{old_stage}.pt"
            try:
                os.replace(prev_best, archived)
                self._event(f"archived best.pt -> {archived.name} (stage {old_stage} done)")
            except OSError:
                pass
        self.env.set_curriculum(stage, self.args.mix_current)
        # Новый этап — новый манёвр. Сбрасываем log_std, иначе застекленевшая политика
        # (sigma≈0.2) не попробует крен/перехват, и этап не обучится.
        try:
            self.policy.log_std.data.fill_(EXPLORE_LOG_STD)
        except AttributeError:
            pass
        self._event(f"curriculum stage -> {stage} ({why}); log_std reset to {EXPLORE_LOG_STD}")

    def _wait_while_paused(self) -> None:
        self._write_status("paused")
        while self.paused and not self.stop_requested:
            time.sleep(0.3)
            if self._poll_control():
                if self.eval_requested:
                    self.eval_requested = False
                    self._evaluate()
                if self.save_requested:
                    self.save_requested = False
                    self._save("latest.pt")
                self._write_status("paused" if self.paused else "running")
        if not self.stop_requested:
            self._write_status("running")

    # Оценка и автопереход по этапам
    def _advance_threshold(self, stage: int) -> float:
        """Порог автоперехода: `advance_success`, но не выше измеренного потолка этапа.

        Абсолютный порог 0.5 на этапах 6-7 физически недостижим: замер
        (`scripts/diag_stage_gap.py`) дал потолок s6 = 0.31 при прежних рычагах, и
        curriculum простоял на нём 520M шагов без тренда, потому что условие перехода
        не могло выполниться ни при какой политике. Поэтому порог ограничивается
        `ADVANCE_CEIL_FRAC * STAGE_CEILING[stage-1]`.
        """
        base = float(getattr(self.args, "advance_success", 0.5) or 0.5)
        return advance_threshold(int(stage), base, self.task)

    def _evaluate(self) -> None:
        stages = list(range(1, self.stage + 1))
        t_eval0 = time.time()
        if self.task == "takeoff":
            res = evaluate_takeoff(self.policy, self.eval_env, stages=stages, seed=self.args.seed + 10_000)
        else:
            res = evaluate_stages(self.policy, self.eval_env, stages, seed=self.args.seed + 10_000)
        # Стоимость оценки: при прежнем последовательном прогоне 13 сценариев она
        # занимала ~52 с против ~10 с обучения на те же 20 апдейтов.
        self.eval_ms = (time.time() - t_eval0) * 1e3
        score = sum(res[s]["success"] for s in stages) / len(stages)
        self.last_eval = {"stage": self.stage, "score": score, "results": res}
        self._log({"type": "eval", "step": self.global_step, "update": self.update,
                   "stage": self.stage, "score": score, "eval_ms": self.eval_ms,
                   "results": {str(k): v for k, v in res.items()}})
        line = " ".join(f"s{s}:{res[s]['success']:.2f}" for s in stages)
        print(f"[eval] step {self.global_step:,} score {score:.3f} | {line}", flush=True)
        if score > self.best_score:
            self.best_score = score
            self._collapse_streak = 0
            self._evals_since_best = 0
            self._recovery_count = 0
            self._recovery_disabled = False
            self._save("best.pt", weights_only_copy=True)
            self._refresh_anchor()
        else:
            self._evals_since_best += 1
            # Плато: не даём KL-якорю застыть на первом чекпойнте. Иначе при старте
            # с нуля (best_score=0 не улучшается) anchor_kl растёт, и штраф к устаревшим
            # весам подавляет апдейты сильнее pg_loss.
            if score >= self.best_score - 1e-9 and score >= MIN_RECOVERY_SCORE:
                self._refresh_anchor()
            collapsed = self.best_score >= 0.50 and score < self.best_score - COLLAPSE_DROP
            self._collapse_streak = (self._collapse_streak + 1) if collapsed else 0
            stale = self._evals_since_best >= STALE_EVALS
            recovery_allowed = self.best_score >= MIN_RECOVERY_SCORE
            if recovery_allowed and (self._collapse_streak >= 4 or stale) and (self.ckpt_dir / "best.pt").exists():
                if self._recovery_disabled or self._recovery_count >= MAX_RECOVERIES_PER_STAGE:
                    if not self._recovery_disabled:
                        self._recovery_disabled = True
                        self._event(f"auto-recovery exhausted for stage {self.stage} "
                                    f"(after {self._recovery_count} rollbacks): training continues as is")
                    self._collapse_streak = 0
                    self._evals_since_best = 0
                else:
                    why = (f"{self._evals_since_best} evals without a new best" if stale
                           else f"{self._collapse_streak} collapsed evals")
                    prev_lr = float(self.live.params.get("lr", self.args.lr))
                    self._load_checkpoint_weights("best.pt", keep_progress=True)
                    self._recovery_count += 1
                    self._collapse_streak = 0
                    self._evals_since_best = 0
                    new_lr = max(1e-6, prev_lr * 0.7)
                    rec = self.live.propose("param", "lr", new_lr, source="ui", update=self.update,
                                            reason=f"auto-recovery after {why}")
                    if rec["accepted"]:
                        self._mirror_live()
                    cur_anchor = float(getattr(self.args, "anchor_kl_coef", 0.0) or 0.0)
                    if cur_anchor > 0.0:
                        self.args.anchor_kl_coef = min(0.5, cur_anchor * 1.5)
                    self._event(
                        f"AUTO-RECOVERY #{self._recovery_count} ({why}) from eval {score:.3f} -> "
                        f"restored best.pt ({self.best_score:.3f}), lr={self.args.lr:g}, "
                        f"anchor_kl={float(getattr(self.args, 'anchor_kl_coef', 0.0) or 0.0):g}, "
                        f"step kept at {self.global_step:,}"
                    )

        a = self.args
        advance_at = self._advance_threshold(self.stage)
        if (a.auto_curriculum and self.stage < self.num_stages
                and self.global_step - self.stage_start_step >= a.min_stage_steps
                and res[self.stage]["success"] >= advance_at):
            self._save(f"stage_{self.stage}_done.pt")
            self._set_stage(self.stage + 1,
                            f"success {res[self.stage]['success']:.3f} (порог {advance_at:.3f})")
        elif a.auto_curriculum and self.stage < self.num_stages and \
                res[self.stage]["success"] >= advance_at - 0.05:
            # Логируем только «почти перешли», иначе событие повторялось бы каждый eval.
            ceil_table = ILS_STAGE_CEILING if self.task == "ils" else STAGE_CEILING
            ceil = ceil_table[min(self.stage, len(ceil_table)) - 1]
            self._event(f"stage {self.stage}: success {res[self.stage]['success']:.3f} близок к "
                        f"порогу {advance_at:.3f} (потолок {ceil:.2f} x {ADVANCE_CEIL_FRAC:.2f}), "
                        f"не хватает {advance_at - res[self.stage]['success']:.3f}")

    # Основной цикл обучения
    def run(self) -> None:
        a = self.args
        T, N = a.num_steps, self.num_envs
        batch = T * N
        dev = self.device

        def _on_signal(signum, _frame):
            self.stop_requested = True

        signal.signal(signal.SIGTERM, _on_signal)
        signal.signal(signal.SIGINT, _on_signal)

        print(f"[train] run={self.run_name} device={dev} envs={N} batch={batch:,} "
              f"minibatch={min(a.minibatch_size, batch)} stage={self.stage} total={a.total_timesteps:,}", flush=True)
        self._event(f"run started on {dev}, {N} envs, stage {self.stage}")

        # Свежий чекпоинт из другого прогона: измеряем реальный стартовый score этим же
        # оценщиком, чтобы best_score/best.pt и порог авто-восстановления были достоверными.
        if self._need_baseline_eval:
            self._need_baseline_eval = False
            self._event("baseline eval of resumed weights (best_score re-baselined for the current evaluator)")
            self._evaluate()

        # Zero-allocation буферы rollout/GAE (выделяются один раз в VRAM до начала цикла обучения)
        obs_buf = torch.zeros(T, N, self.env.obs_dim, device=dev)
        raw_buf = torch.zeros(T, N, self.env.act_dim, device=dev)
        logp_buf = torch.zeros(T, N, device=dev)
        val_buf = torch.zeros(T, N, device=dev)
        rew_buf = torch.zeros(T, N, device=dev)
        ret_buf = torch.zeros(T, N, device=dev)
        done_buf = torch.zeros(T, N, device=dev)
        nonterm_buf = torch.zeros(T, N, device=dev)
        bonus_buf = torch.zeros(T, N, device=dev)
        rew_n_buf = torch.zeros(T, N, device=dev)
        adv_buf = torch.zeros(T, N, device=dev)
        returns_buf = torch.zeros(T, N, device=dev)
        last_gae = torch.zeros(N, device=dev)
        tmp_gae = torch.zeros(N, device=dev)
        tmp_nt = torch.zeros(N, device=dev)

        defer_ep = bool(getattr(self.env, "defer_episode_info", False))
        if defer_ep:
            final_obs_buf = torch.zeros(T, N, self.env.obs_dim, device=dev)
            ep_done_mask = torch.zeros(T, N, device=dev, dtype=torch.bool)
            ep_trunc_mask = torch.zeros(T, N, device=dev, dtype=torch.bool)
            ep_ret_buf = torch.zeros(T, N, device=dev)
            ep_len_buf = torch.zeros(T, N, device=dev, dtype=torch.long)
            ep_ok_buf = torch.zeros(T, N, device=dev)
            ep_stage_buf = torch.zeros(T, N, device=dev, dtype=torch.long)
            ep_alt_buf = torch.zeros(T, N, device=dev)
            ep_spd_buf = torch.zeros(T, N, device=dev)
            ep_hdg_buf = torch.zeros(T, N, device=dev)

        obs, _ = self.env.reset(seed=a.seed + self.update)
        ret_acc = torch.zeros(N, device=dev)
        session_updates = 0
        # Для wall-clock sps: он учитывает и eval, и сохранения, а self.sps — только rollout+update.
        steps_session_start = self.global_step
        t_session_start = time.time()
        error: Optional[BaseException] = None
        term_keys: Tuple[str, ...] = ()
        term_sums: Optional[torch.Tensor] = None
        term_step_buf: Optional[torch.Tensor] = None

        try:
            while self.global_step < a.total_timesteps and not self.stop_requested:
                self._poll_control()
                if self.paused:
                    self._wait_while_paused()
                if self.stop_requested:
                    break
                if self.need_env_reset:                      # после rollback / resume старый rollout-хвост сбрасываем
                    obs, _ = self.env.reset()
                    ret_acc.zero_()
                    self.need_env_reset = False

                lr_now = a.lr * max(0.0, 1.0 - self.global_step / a.total_timesteps) if a.anneal_lr else a.lr
                for g in self.optimizer.param_groups:
                    g["lr"] = lr_now

                t0 = time.time()
                ep_ret: List[torch.Tensor] = []
                ep_len: List[torch.Tensor] = []
                ep_ok: List[torch.Tensor] = []
                ep_stage: List[torch.Tensor] = []
                ep_alt_err: List[torch.Tensor] = []
                ep_spd_err: List[torch.Tensor] = []
                ep_hdg_err: List[torch.Tensor] = []
                bonus_buf.zero_()
                term_steps = 0
                if term_sums is not None:
                    term_sums.zero_()

                # Сбор rollout целиком на GPU (без переаллокаций и синхронизаций CPU↔GPU на шагах T)
                self.policy.eval()
                with torch.inference_mode():
                    for t in range(T):
                        obs_buf[t].copy_(obs)
                        action, logp, _, value, raw = self.policy.get_action_and_value(obs)
                        raw_buf[t].copy_(raw)
                        logp_buf[t].copy_(logp)
                        val_buf[t].copy_(value)

                        obs, rew, term, trunc, info = self.env.step(action)
                        done_bool = info["done"] if "done" in info else (term | trunc)
                        rew_buf[t].copy_(rew)
                        done_buf[t].copy_(done_bool)
                        ret_acc.mul_(a.gamma).add_(rew)
                        ret_buf[t].copy_(ret_acc)
                        ret_acc.masked_fill_(done_bool, 0.0)

                        rt = info.get("reward_terms")
                        if rt:
                            rt_keys = tuple(rt.keys())
                            if term_sums is None or rt_keys != term_keys:
                                term_keys = rt_keys
                                with torch.inference_mode(False):
                                    term_sums = torch.zeros(len(term_keys), device=dev, dtype=torch.float32)
                                    term_step_buf = torch.empty(len(term_keys), device=dev, dtype=torch.float32)
                            torch.stack([rt[k] for k in term_keys], out=term_step_buf)
                            term_sums.add_(term_step_buf)
                            term_steps += 1

                        if defer_ep and "episode_buffers" in info:
                            b_ret, b_len, b_ok, b_stg, b_alt, b_spd, b_hdg = info["episode_buffers"]
                            final_obs_buf[t].copy_(info["final_observation"])
                            ep_done_mask[t].copy_(done_bool)
                            ep_trunc_mask[t].copy_(info["time_limit"])
                            ep_ret_buf[t].copy_(b_ret)
                            ep_len_buf[t].copy_(b_len)
                            ep_ok_buf[t].copy_(b_ok)
                            ep_stage_buf[t].copy_(b_stg)
                            ep_alt_buf[t].copy_(b_alt)
                            ep_spd_buf[t].copy_(b_spd)
                            ep_hdg_buf[t].copy_(b_hdg)
                        else:
                            ep_ids = info["episode_ids"]
                            if ep_ids.numel():
                                # Бутстрапим ценность только по реально завершившимся (truncated) средам, не по всему N
                                ep_trunc = info["time_limit"][ep_ids].float()
                                bonus_buf[t, ep_ids] = a.gamma * self.policy.get_value(info["final_observation"][ep_ids]) * ep_trunc
                                ep_ret.append(info["episode_return"])
                                ep_len.append(info["episode_length"].float())
                                ep_ok.append(info["episode_success"])
                                ep_stage.append(info["episode_stage"])
                                ep_alt_err.append(info["episode_alt_err"])
                                ep_spd_err.append(info["episode_spd_err"])
                                ep_hdg_err.append(info["episode_hdg_err_deg"])

                    if defer_ep and bool(ep_trunc_mask.any()):
                        t_flat = ep_trunc_mask.reshape(-1)
                        v_trunc = self.policy.get_value(final_obs_buf.reshape(-1, self.env.obs_dim)[t_flat])
                        bonus_buf.reshape(-1)[t_flat] = a.gamma * v_trunc

                    reward_terms = (
                        dict(zip(term_keys, (term_sums / term_steps).cpu().tolist()))
                        if term_sums is not None and term_steps > 0 else {}
                    )

                    self.rms.update(ret_buf)
                    std = math.sqrt(self.rms.var + 1e-8)
                    # Критик предсказывает уже нормированную ценность, поэтому бутстрап добавляем после деления на std
                    torch.div(rew_buf, std, out=rew_n_buf)
                    rew_n_buf.clamp_(-10.0, 10.0).add_(bonus_buf)
                    torch.sub(1.0, done_buf, out=nonterm_buf)

                    next_value = self.policy.get_value(obs)
                    last_gae.zero_()
                    g_lam = float(a.gamma) * float(a.gae_lambda)
                    for t in reversed(range(T)):
                        nxt = next_value if t == T - 1 else val_buf[t + 1]
                        nt = nonterm_buf[t]
                        torch.mul(nxt, nt, out=tmp_gae)
                        tmp_gae.mul_(a.gamma).add_(rew_n_buf[t]).sub_(val_buf[t])
                        torch.mul(nt, g_lam, out=tmp_nt)
                        last_gae.mul_(tmp_nt).add_(tmp_gae)
                        adv_buf[t].copy_(last_gae)
                    torch.add(adv_buf, val_buf, out=returns_buf)

                t_rollout = time.time()
                self.global_step += batch
                self.update += 1
                session_updates += 1

                # Шаг оптимизации PPO
                stats = ppo_update(
                    self.policy, self.optimizer,
                    {"obs": obs_buf.reshape(-1, self.env.obs_dim), "raw_action": raw_buf.reshape(-1, self.env.act_dim),
                     "logp": logp_buf.reshape(-1), "adv": adv_buf.reshape(-1), "ret": returns_buf.reshape(-1),
                     "value": val_buf.reshape(-1)}, a, anchor_policy=self.anchor_policy, stage=self.stage)

                # KL-контроллер: держит фактический размер шага политики у target_kl.
                # Без него lr легко уезжает в «замороженный» режим (KL в 200 раз ниже цели),
                # а оператор тюнит lr наугад по одному прогону.
                if bool(getattr(a, "adapt_lr", False)) and float(a.target_kl) > 0.0:
                    cur_kl = float(stats.get("approx_kl", 0.0))
                    factor = adapt_lr_factor(cur_kl, float(a.target_kl))
                    if factor != 1.0:
                        new_lr = min(KL_LR_MAX, max(KL_LR_MIN, float(a.lr) * factor))
                        rec_lr = self.live.propose("param", "lr", new_lr, source="kl-controller", update=self.update,
                                                   reason=f"approx_kl={cur_kl:.4f} vs target {float(a.target_kl):g}")
                        if rec_lr["accepted"]:
                            self._mirror_live()
                            if self.update % 5 == 0:      # не засоряем ленту: lr двигается почти каждый апдейт
                                self._event(f"kl-controller lr {rec_lr['old']:.2e} -> {new_lr:.2e} "
                                            f"(approx_kl {cur_kl:.4f}, target {float(a.target_kl):g})")

                t_update = time.time()

                dt = time.time() - t0
                self.sps = batch / max(dt, 1e-9)
                self.rollout_ms = (t_rollout - t0) * 1e3
                self.update_ms = (t_update - t_rollout) * 1e3
                steps_since_start = self.global_step - steps_session_start
                wall = time.time() - t_session_start
                self.wall_sps = steps_since_start / max(wall, 1e-9)

                # Запись агрегированных метрик в metrics.jsonl и консоль
                rec: Dict[str, Any] = {
                    "type": "train", "step": self.global_step, "update": self.update, "stage": self.stage,
                    "sps": self.sps, "lr": lr_now, "lr_base": float(a.lr), "ret_std": std, **stats,
                    "rollout_ms": self.rollout_ms, "update_ms": self.update_ms,
                    "eval_ms": self.eval_ms, "wall_sps": self.wall_sps,
                    "reward_terms": reward_terms,
                    "ep_return": None, "ep_length": None, "success": None,
                    "alt_err_m": None, "spd_err_ms": None, "hdg_err_deg": None,
                    "success_by_stage": {}, "episodes": 0,
                }
                if defer_ep:
                    if bool(ep_done_mask.any()):
                        d_flat = ep_done_mask.reshape(-1)
                        er = ep_ret_buf.reshape(-1)[d_flat]
                        el = ep_len_buf.reshape(-1)[d_flat].float()
                        eo = ep_ok_buf.reshape(-1)[d_flat]
                        es = ep_stage_buf.reshape(-1)[d_flat]
                        e_alt = ep_alt_buf.reshape(-1)[d_flat]
                        e_spd = ep_spd_buf.reshape(-1)[d_flat]
                        e_hdg = ep_hdg_buf.reshape(-1)[d_flat]
                        rec.update(ep_return=er.mean().item(), ep_length=el.mean().item(),
                                   success=eo.mean().item(), episodes=int(er.numel()),
                                   alt_err_m=e_alt.mean().item(), spd_err_ms=e_spd.mean().item(),
                                   hdg_err_deg=e_hdg.mean().item())
                        for s_ in torch.unique(es).tolist():
                            rec["success_by_stage"][str(int(s_))] = eo[es == s_].mean().item()
                elif ep_ret:
                    er, el = torch.cat(ep_ret), torch.cat(ep_len)
                    eo, es = torch.cat(ep_ok), torch.cat(ep_stage)
                    e_alt, e_spd, e_hdg = torch.cat(ep_alt_err), torch.cat(ep_spd_err), torch.cat(ep_hdg_err)
                    rec.update(ep_return=er.mean().item(), ep_length=el.mean().item(),
                               success=eo.mean().item(), episodes=int(er.numel()),
                               alt_err_m=e_alt.mean().item(), spd_err_ms=e_spd.mean().item(),
                               hdg_err_deg=e_hdg.mean().item())
                    for s_ in torch.unique(es).tolist():
                        rec["success_by_stage"][str(int(s_))] = eo[es == s_].mean().item()
                self._log(rec)
                nan = float("nan")
                akl_txt = f" | akl {rec['anchor_kl']:.4f}" if "anchor_kl" in rec else ""
                print(f"[{self.update:5d}] step {self.global_step:>12,} | {self.sps:9,.0f} sps | stage {self.stage} | "
                      f"ret {rec['ep_return'] if rec['ep_return'] is not None else nan:9.1f} | "
                      f"ok {rec['success'] if rec['success'] is not None else nan:.2f} | v {rec['value_loss']:.3f} | "
                      f"ent {rec['entropy']:.2f} | kl {rec['approx_kl']:.4f} | lr {rec['lr_base']:.2e} | "
                      f"gn {rec['grad_norm']:.2f} | "
                      f"opt {int(rec['optimizer_updates'])}{' KL-STOP' if rec['kl_early_stop'] else ''}{akl_txt} | "
                      f"r {self.rollout_ms:.0f}ms u {self.update_ms:.0f}ms",
                      flush=True)

                if self.eval_requested or (a.eval_interval > 0 and self.update % a.eval_interval == 0):
                    self.eval_requested = False
                    self._evaluate()
                if self.save_requested or (a.save_interval > 0 and self.update % a.save_interval == 0):
                    self.save_requested = False
                    self._save("latest.pt")
                self._write_status()

                if a.max_updates and session_updates >= a.max_updates:
                    break
        except BaseException as exc:  # noqa: BLE001 - логируем ошибку и всё равно пробуем сохранить latest.pt
            error = exc
            self._event(f"training error: {type(exc).__name__}: {exc}")

        try:
            self._save("latest.pt")
        finally:
            final = "error" if error is not None else ("stopped" if self.stop_requested else "finished")
            self._write_status(final)
            self._event(f"run {final} at step {self.global_step:,}")
        if error is not None:
            raise error
