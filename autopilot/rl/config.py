"""
config.py
=========
Единый реестр всех параметров обучения.

Используется тренером PPO (флаги CLI), TUI, веб-пультом и тестами.
Специально не импортирует torch, чтобы UI и тесты стартовали мгновенно и без GPU.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

# Названия и описания этапов curriculum (дублируют таблицу STAGE_TABLE из goal_env.py).
STAGES = (
    ("Stabilization", "Удержание трима: цели по высоте, скорости и курсу совпадают со стартом."),
    ("Vertical control", "Удержание высоты, набор и снижение (до +-80 м)."),
    ("Speed control", "Удержание и изменение приборной скорости (до +-8 м/с)."),
    ("Heading control", "Удержание курса и координированные развороты (до +-90 град)."),
    ("Combined goals", "Случайные комбинации высоты (+-120 м), скорости и курса с маскированием осей."),
)

# 5 этапов curriculum для посадки по ILS (autopilot/sim/ils_env.py)
ILS_STAGES = (
    ("Final approach", "Стабилизированный заход по курсовому (LOC) и глиссаде (GS 3°) без ветра."),
    ("Offset intercept", "Захват курсового и глиссадного лучей при боковом смещении и отклонении курса."),
    ("Glideslope & speed", "Снижение по глиссаде 3° с гашением скорости и умеренным ветром."),
    ("Flare & touchdown", "Выравнивание (flare), мягкое касание ВПП и пробег с торможением до <5 м/с."),
    ("Full ILS + crosswind", "Полный заход с боковым смещением, ветром 8 м/с, касанием и пробегом."),
)


def stages_for_task(task: str = "goal") -> Tuple[Tuple[str, str], ...]:
    """Возвращает 5 этапов curriculum для выбранной задачи (goal или ils)."""
    return ILS_STAGES if str(task or "goal").strip().lower() == "ils" else STAGES


@dataclass(frozen=True)
class Param:
    name: str
    type: type
    default: Any
    help: str
    group: str
    live: bool = False   # можно ли менять на лету во время обучения


PARAMS: List[Param] = [
    # Прогон и пути
    Param("task", str, "goal", "Режим задачи (goal | ils)", "Run"),
    Param("run_name", str, "", "Имя папки прогона (пусто = авто по времени)", "Run"),
    Param("runs_dir", str, "runs", "Корневая папка для всех прогонов", "Run"),
    Param("resume", str, "", "Путь к чекпоинту или 'auto' = latest.pt текущего прогона", "Run"),
    Param("seed", int, 1, "Начальное зерно ГПСЧ", "Run"),
    Param("device", str, "", "cuda:0 / cpu (пусто = автовыбор)", "Run"),
    # Бюджет обучения
    Param("total_timesteps", int, 50_000_000, "Суммарный лимит шагов среды", "Budget"),
    Param("max_updates", int, 0, "Остановиться после N апдейтов PPO за сессию (0 = без лимита)", "Budget"),
    # Гиперпараметры PPO
    Param("preset", str, "", "Пресет масштабирования GPU (пусто | p100_standard | p100_fast | p100_turbo)", "PPO"),
    Param("num_envs", int, 0, "Число сред (0 = авто: 2048 на GPU >=9.5 GiB, 1024 на GPU, 128 на CPU)", "PPO"),
    Param("num_steps", int, 64, "Длина rollout на одну среду за апдейт", "PPO"),
    Param("epochs", int, 4, "Количество эпох PPO на один rollout", "PPO"),
    Param("minibatch_size", int, 0, "Размер мини-батча (0 = авто: 16384 на GPU >=9.5 GiB, 8192 иначе)", "PPO"),
    Param("lr", float, 3e-4, "Скорость обучения (learning rate)", "PPO", True),
    Param("anneal_lr", bool, False, "Линейно затухать lr до 0 к концу total_timesteps", "PPO"),
    Param("gamma", float, 0.995, "Фактор дисконтирования", "PPO"),
    Param("gae_lambda", float, 0.97, "Параметр сглаживания GAE", "PPO"),
    Param("clip_coef", float, 0.2, "Порог клиппинга суррогата PPO", "PPO", True),
    Param("ent_coef", float, 0.005, "Вес бонуса энтропии", "PPO", True),
    Param("vf_coef", float, 0.5, "Вес функции потерь критика", "PPO", True),
    Param("max_grad_norm", float, 0.5, "Ограничение нормы градиента", "PPO"),
    Param("target_kl", float, 0.03, "Порог KL для ранней остановки эпох (0 = выкл)", "PPO", True),
    Param("anchor_kl_coef", float, 0.02, "Штраф KL к лучшему чекпоинту против деградации (0 = выкл)", "PPO"),
    Param("hidden", str, "256,256", "Размеры скрытых слоёв нейросети", "PPO"),
    Param("separate_vf", bool, False, "Раздельные MLP-сети для актора и критика", "PPO"),
    # Поэтапное обучение (curriculum)
    Param("start_stage", int, 1, "Стартовый этап обучения (1-5)", "Curriculum"),
    Param("allow_unvalidated_stage", bool, False, "Разрешить старт с этапов 2-5 без предварительной валидации", "Curriculum"),
    Param("auto_curriculum", bool, True, "Автоматически переходить на следующий этап после успешного eval", "Curriculum", True),
    Param("advance_success", float, 0.85, "Порог success на этапе для автоперехода", "Curriculum", True),
    Param("min_stage_steps", int, 3_000_000, "Минимум шагов среды на этапе до перехода", "Curriculum", True),
    Param("mix_current", float, 0.5, "Доля эпизодов текущего этапа (остальное — повтор прошлых)", "Curriculum", True),
    Param("noise_scale", float, 1.0, "Множитель шума датчиков", "Curriculum"),
    Param("action_delay", int, 0, "Макс. задержка команд в шагах (0 = выкл, 1-2 для X-Plane UDP)", "Curriculum"),
    # Оценка и чекпоинты
    Param("eval_interval", int, 25, "Запускать оценку каждые N апдейтов", "Eval", True),
    Param("eval_envs", int, 128, "Количество сред при оценке", "Eval"),
    Param("save_interval", int, 20, "Сохранять latest.pt каждые N апдейтов", "Eval", True),
]

PARAM_BY_NAME: Dict[str, Param] = {p.name: p for p in PARAMS}
LIVE_PARAMS = {p.name for p in PARAMS if p.live}


def defaults() -> Dict[str, Any]:
    return {p.name: p.default for p in PARAMS}


# Готовые пресеты под Tesla P100 12GB (без нагрузки на CPU за счёт CUDAGraph + батчирования)
LAUNCH_PRESETS: Dict[str, Dict[str, Any]] = {
    "p100_standard": {"num_envs": 2048, "minibatch_size": 16384, "total_timesteps": 50_000_000, "eval_interval": 25, "save_interval": 20},
    "p100_fast": {"num_envs": 8192, "minibatch_size": 32768, "total_timesteps": 250_000_000, "eval_interval": 15, "save_interval": 15},
    "p100_turbo": {"num_envs": 16384, "minibatch_size": 65536, "total_timesteps": 1_000_000_000_000, "eval_interval": 10, "save_interval": 10},
}


def apply_preset(args: Any) -> None:
    """Применяет значения пресета только к полям, оставленным в значении по умолчанию."""
    name = str(getattr(args, "preset", "") or "").strip()
    if not name:
        return
    if name not in LAUNCH_PRESETS:
        raise ValueError(f"unknown preset {name!r}; expected one of {sorted(LAUNCH_PRESETS)}")
    for k, v in LAUNCH_PRESETS[name].items():
        if getattr(args, k, None) == PARAM_BY_NAME[k].default:
            setattr(args, k, v)


def auto_batch_config(is_cuda: bool, vram_gib: float = 0.0) -> Tuple[int, int]:
    """Подбирает (num_envs, minibatch_size) под устройство и объём видеопамяти."""
    if is_cuda and vram_gib >= 9.5:
        return 2048, 16384
    if is_cuda:
        return 1024, 8192
    return 128, 8192


def parse_value(param: Param, text: str) -> Any:
    """Преобразует строковый ввод пользователя к типу параметра."""
    text = text.strip()
    if param.type is bool:
        low = text.lower()
        if low in ("1", "true", "yes", "y", "on"):
            return True
        if low in ("0", "false", "no", "n", "off"):
            return False
        raise ValueError("expected on/off")
    if param.type is int:
        return int(float(text))
    if param.type is float:
        return float(text)
    return text


def build_parser(add_help: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="autopilot train", add_help=add_help,
                                     description="Обучение целевого автопилота методом PPO.")
    for p in PARAMS:
        flag = "--" + p.name.replace("_", "-")
        if p.type is bool:
            parser.add_argument(flag, dest=p.name, action=argparse.BooleanOptionalAction,
                                default=p.default, help=f"{p.help} (по умолчанию: {p.default})")
        else:
            parser.add_argument(flag, dest=p.name, type=p.type, default=p.default,
                                help=f"{p.help} (по умолчанию: {p.default!r})")
    return parser


def to_argv(values: Dict[str, Any]) -> List[str]:
    """Собирает CLI-флаги для всех значений, отличающихся от дефолтных."""
    argv: List[str] = []
    for p in PARAMS:
        v = values.get(p.name, p.default)
        if v == p.default:
            continue
        flag = "--" + p.name.replace("_", "-")
        if p.type is bool:
            argv.append(flag if v else "--no-" + p.name.replace("_", "-"))
        else:
            argv += [flag, str(v)]
    return argv


# Жёсткие границы для параметров, которые можно менять на лету
PARAM_BOUNDS = {
    "lr": (1e-6, 1e-3), "clip_coef": (0.05, 0.4), "ent_coef": (0.0, 0.05), "target_kl": (0.0, 0.1),
    "vf_coef": (0.1, 2.0),
    "advance_success": (0.5, 0.99), "min_stage_steps": (0, 50_000_000), "mix_current": (0.2, 1.0),
    "eval_interval": (1, 500), "save_interval": (1, 500),
}

# Безопасные границы для весов функции награды
REWARD_BOUNDS = {
    "w_alt": (0.0, 5.0), "w_spd": (0.0, 3.0), "w_hdg": (0.0, 5.0), "w_progress": (0.0, 20.0), "w_goal_bonus": (0.0, 3.0),
    "w_phi": (0.0, 5.0), "w_theta": (0.0, 10.0), "w_bank_excess": (0.0, 20.0), "w_pitch_excess": (0.0, 20.0),
    "w_beta": (0.0, 10.0), "w_rates": (0.0, 2.0), "w_rate_excess": (0.0, 10.0), "w_smooth": (0.0, 1.0),
    "w_vz": (0.0, 10.0), "survival_bonus": (0.0, 3.0), "terminal_penalty": (0.0, 200.0),
}


def check_bound(name: str, value, table=PARAM_BOUNDS) -> float:
    """Проверяет, что параметр есть в таблице и лежит в допустимом коридоре."""
    if name not in table:
        raise ValueError(f"{name!r} is not adjustable")
    lo, hi = table[name]
    v = float(value)
    if not (lo <= v <= hi):
        raise ValueError(f"{name}={v} outside allowed range [{lo}, {hi}]")
    return v


# Максимальный шаг изменения за один цикл агента (человеку достаточно попадания в диапазон)
MAX_RATIO = {
    "lr": 3.0, "ent_coef": 3.0, "clip_coef": 1.5, "target_kl": 2.0, "vf_coef": 2.0, "advance_success": 1.2,
    "mix_current": 1.5, "min_stage_steps": 3.0, "eval_interval": 3.0, "save_interval": 3.0,
}
REWARD_MAX_RATIO = 2.0
MIN_UPDATES_BETWEEN_AGENT_CHANGES = 5      # минимум PPO-апдейтов между правками одного параметра агентом
