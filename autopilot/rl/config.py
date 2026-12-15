"""
config.py
=========
Единый реестр всех параметров обучения.

Используется тренером PPO (флаги CLI), TUI, веб-пультом и тестами.
Специально не импортирует torch, чтобы UI и тесты стартовали мгновенно и без GPU.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

# Названия и описания этапов curriculum (дублируют таблицу STAGE_TABLE из goal_env.py).
STAGES = (
    ("Stabilization", "Удержание трима: цели по высоте, скорости и курсу совпадают со стартом."),
    ("Vertical control", "Удержание высоты, набор и снижение (до +-80 м)."),
    ("Speed control", "Удержание и изменение приборной скорости (до +-8 м/с)."),
    ("Heading control", "Удержание курса и координированные развороты (до +-90 град)."),
    ("Combined goals", "Случайные комбинации высоты (+-120 м), скорости и курса с маскированием осей."),
    ("X-Plane transfer", "Широкие цели (+-280 м / +-14 м/с), сильнее DR, задержка и турбулентность."),
    ("Full envelope", "Полный лётный конверт: максимальные цели (+-350 м / +-16 м/с) и разнообразие осей."),
)

# 5 этапов curriculum для посадки по ILS (autopilot/sim/ils_env.py)
ILS_STAGES = (
    ("Final approach", "Стабилизированный заход по курсовому (LOC) и глиссаде (GS 3°) без ветра."),
    ("Offset intercept", "Захват курсового и глиссадного лучей при боковом смещении и отклонении курса."),
    ("Glideslope & speed", "Снижение по глиссаде 3° с гашением скорости и умеренным ветром."),
    ("Flare & touchdown", "Выравнивание (flare) и мягкое касание в TDZ; пробег с торможением — бонус."),
    ("Full ILS + crosswind", "Полный заход с боковым смещением, ветром 8 м/с, касанием и пробегом."),
)


# 5 этапов взлёта (autopilot/sim/takeoff_env.py). Дублируются здесь, чтобы UI/конфиг
# не импортировали torch; сами названия этапов — единый контракт для отчётов.
TAKEOFF_STAGES = (
    ("Lineup, roll & liftoff", "Разбег по осевой, подъём передней стойки на Vr, отрыв, набор 20 м."),
    ("Rotation", "Подъём передней стойки на Vr, отрыв при достижении скорости."),
    ("Initial climb", "Набор 50 м над ВПП, уборка крена, стабилизация IAS."),
    ("Climb to pattern", "Набор высоты круга 300 м без просадки скорости."),
    ("Crosswind takeoff", "Боковой ветер, компенсация сноса и координация рулей."),
)

# Посадка уже реализована как 5-этапная ILS-среда; псевдоним для отчётности/UI.
LANDING_STAGES = ILS_STAGES


def stages_for_task(task: str = "goal") -> Tuple[Tuple[str, str], ...]:
    """Возвращает 5 этапов curriculum для goal / ils / takeoff / landing."""
    name = str(task or "goal").strip().lower()
    if name in ("ils", "landing"):
        return ILS_STAGES
    if name in ("takeoff", "to"):
        return TAKEOFF_STAGES
    return STAGES


#: Измеренный потолок `success` по этапам goal-curriculum (лучшая политика на eval-наборе
#: этапа, seed 1234). Нужен, чтобы порог автоперехода не оказался выше физически
#: достижимого: абсолютные 0.5 на этапах 6-7 недостижимы — замер при прежних рычагах дал
#: потолок s6 = 0.31 при пороге 0.5, из-за чего curriculum стоял 520M шагов без тренда.
#: Пересчитывать после изменения GOAL_SUITES / stage_*_mult / весов награды:
#:   python scripts/diag_stage_gap.py --checkpoint <best.pt> --stages 5 6 7
#: Замер 03.12 (чекпойнт p6_smooth_0607 + резидуальный трим по скорости):
#: s5 0.688, s6 0.618, s7 0.495 (`autopilot eval --stages 5 6 7 --num-envs 192`).
STAGE_CEILING: Tuple[float, ...] = (0.70, 0.65, 0.65, 0.65, 0.69, 0.62, 0.50)
#: Доля от измеренного потолка, при которой этап считается пройденным.
ADVANCE_CEIL_FRAC: float = 0.90

#: Потолок success по этапам ILS (предварительный, до перезамера после фикса бюджета
#: эпизода `ILSEnvConfig.max_episode_steps`). Раньше для задачи `ils` порог авто-перехода
#: был жёстко `advance_success=0.5`, недостижимый на этапах 2-5 из-за обрезки эпизода
#: (64 с против 62-100 с на заход), поэтому curriculum навсегда стоял на этапе 2.
#: Перезамерить после исправления и обновить таблицу:
#:   python -m autopilot eval --checkpoint <ils_best.pt> --stages 1 2 3 4 5
ILS_STAGE_CEILING: Tuple[float, ...] = (0.48, 0.45, 0.45, 0.40, 0.40)


def advance_threshold(stage: int, base: float, task: str = "goal") -> float:
    """Порог автоперехода по этапу: `base` (advance_success), но не выше потолка этапа.

    Абсолютный 0.5 на этапах 6-7 физически недостижим (измеренный потолок s6 = 0.31 при
    прежних рычагах), поэтому требовать его — значит навсегда остановить curriculum.
    """
    table = ILS_STAGE_CEILING if task in ("ils", "landing") else STAGE_CEILING
    if task not in ("goal", "ils", "landing") or not table:
        return float(base)
    idx = max(0, min(int(stage), len(table))) - 1
    return min(float(base), ADVANCE_CEIL_FRAC * float(table[idx]))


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
    Param("task", str, "goal", "Режим задачи (goal | ils | takeoff)", "Run"),
    Param("run_name", str, "", "Имя папки прогона (пусто = авто по времени)", "Run"),
    Param("runs_dir", str, "runs", "Корневая папка для всех прогонов", "Run"),
    Param("resume", str, "", "Путь к чекпоинту или 'auto' = latest.pt текущего прогона", "Run"),
    Param("seed", int, 1, "Начальное зерно ГПСЧ", "Run"),
    Param("device", str, "", "cuda:0 / cpu (пусто = автовыбор)", "Run"),
    # Бюджет обучения
    Param("total_timesteps", int, 50_000_000, "Суммарный лимит шагов среды", "Budget"),
    Param("max_updates", int, 0, "Остановиться после N апдейтов PPO за сессию (0 = без лимита)", "Budget"),
    # Гиперпараметры PPO
    Param("preset", str, "", "Пресет масштабирования GPU (пусто | p100_standard | p100_fast | p100_speed | p100_turbo | p100_extreme)", "PPO"),
    Param("num_envs", int, 0, "Число сред (0 = авто: 2048 на GPU >=9.5 GiB, 1024 на GPU, 128 на CPU)", "PPO"),
    Param("num_steps", int, 64, "Длина rollout на одну среду за апдейт", "PPO"),
    Param("epochs", int, 4, "Количество эпох PPO на один rollout", "PPO"),
    Param("minibatch_size", int, 0, "Размер мини-батча (0 = авто: 16384 на GPU >=9.5 GiB, 8192 иначе)", "PPO"),
    Param("lr", float, 3e-4, "Скорость обучения (learning rate)", "PPO", True),
    Param("anneal_lr", bool, False, "Линейно затухать lr до 0 к концу total_timesteps", "PPO"),
    Param("gamma", float, 0.998, "Фактор дисконтирования (0.998 ≈ горизонт 20 с при 25 Гц)", "PPO"),
    Param("gae_lambda", float, 0.98, "Параметр сглаживания GAE", "PPO"),
    Param("clip_coef", float, 0.2, "Порог клиппинга суррогата PPO", "PPO", True),
    Param("ent_coef", float, 0.005, "Вес бонуса энтропии", "PPO", True),
    Param("entropy_mode", str, "mc", "Оценка энтропии: mc (Монте-Карло с tanh-поправкой, устойчивая) | analytic (sum log_std, быстрее на ~1%%, но sigma растёт без ограничения)", "PPO"),
    Param("vf_coef", float, 0.5, "Вес функции потерь критика", "PPO", True),
    Param("max_grad_norm", float, 0.5, "Ограничение нормы градиента", "PPO"),
    Param("target_kl", float, 0.03, "Порог KL для ранней остановки эпох (0 = выкл)", "PPO", True),
    Param("adapt_lr", bool, True, "KL-контроллер: сам подстраивать lr, чтобы approx_kl держался у target_kl", "PPO", True),
    Param("anchor_kl_coef", float, 0.05, "Штраф KL к лучшему чекпоинту против деградации (0 = выкл)", "PPO"),
    Param("ppo_autocast", bool, False, "fp16-autocast для matmul в PPO-апдейте (на P100 ~1.3x, экспериментально)", "PPO"),
    Param("hidden", str, "256,256", "Размеры скрытых слоёв нейросети", "PPO"),
    Param("separate_vf", bool, False, "Раздельные MLP-сети для актора и критика", "PPO"),
    # Поэтапное обучение (curriculum)
    Param("start_stage", int, 1, "Стартовый этап обучения (1-7 для goal, 1-5 для ils/takeoff)", "Curriculum"),
    Param("allow_unvalidated_stage", bool, False, "Разрешить старт с этапов 2+ без предварительной валидации", "Curriculum"),
    Param("auto_curriculum", bool, True, "Автоматически переходить на следующий этап после успешного eval", "Curriculum", True),
    Param("advance_success", float, 0.5, "Порог success на этапе для автоперехода", "Curriculum", True),
    Param("min_stage_steps", int, 3_000_000, "Минимум шагов среды на этапе до перехода", "Curriculum", True),
    Param("mix_current", float, 0.5, "Доля эпизодов текущего этапа (остальное — повтор прошлых)", "Curriculum", True),
    Param("noise_scale", float, 1.0, "Множитель шума датчиков", "Curriculum"),
    Param("action_delay", int, 3, "Макс. задержка команд в шагах (1-3 имитирует UDP/приводы X-Plane, 0 = выкл)", "Curriculum"),
    # Оценка и чекпоинты
    Param("eval_interval", int, 25, "Запускать оценку каждые N апдейтов", "Eval", True),
    Param("eval_envs", int, 256, "Количество сред при оценке (меньше шума в автопереходе этапов)", "Eval"),
    Param("eval_delay", int, 0, "Задержка команд на eval-сценариях в тактах (0 = без задержки, 2 = как канал UDP X-Plane)", "Eval"),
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
    # Максимальная загрузка P100: 32k сред, короткий rollout 32 шага. На 12 ГБ
    # помещается с запасом; следующие прогоны не должны упираться в 16 SM.
    "p100_extreme": {"num_envs": 32768, "num_steps": 32, "minibatch_size": 65536, "total_timesteps": 13_000_000_000, "eval_interval": 10, "save_interval": 10},
    # Рабочий пресет для Tesla P100 12GB (замеры scripts/bench_speed.py на hp-server):
    #   p100_standard (2k сред) -> ~250k sps, p100_speed (32k) -> ~573k sps.
    # 32k сред почти не удорожают шаг среды (он launch-bound: 4.43 мс при 2k против
    # 5.50 мс при 32k), поэтому пропускная способность растёт почти линейно.
    # eval_interval выше: оценка на 5 этапах стоит несколько секунд, и при коротких
    # апдейтах редкая оценка экономит больше времени, чем даёт более частая.
    "p100_speed": {"num_envs": 32768, "num_steps": 32, "minibatch_size": 65536, "total_timesteps": 13_000_000_000, "eval_interval": 40, "save_interval": 20},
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


def explicit_params(argv: List[str]) -> List[str]:
    """Имена параметров, которые пользователь передал явно в командной строке.

    Нужны тренеру: при `--resume` значения из чекпоинта не должны молча затирать
    гиперпараметры, которые оператор указал флагами (иначе `--lr`, `--ent-coef`,
    `--mix-current` и т.п. игнорируются, и прогон повторяет старое поведение).
    """
    out: List[str] = []
    for p in PARAMS:
        flag = "--" + p.name.replace("_", "-")
        noflag = "--no-" + p.name.replace("_", "-")
        for token in argv:
            if token in (flag, noflag) or token.startswith(flag + "="):
                out.append(p.name)
                break
    return out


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
    "advance_success": (0.2, 0.99), "min_stage_steps": (0, 50_000_000), "mix_current": (0.2, 1.0),
    "eval_interval": (1, 500), "save_interval": (1, 500),
}

# Безопасные границы для весов функции награды
REWARD_BOUNDS = {
    "w_alt": (0.0, 5.0), "w_spd": (0.0, 3.0), "w_hdg": (0.0, 8.0), "w_progress": (0.0, 20.0), "w_goal_bonus": (0.0, 3.0),
    "w_phi": (0.0, 5.0), "w_theta": (0.0, 10.0), "w_bank_excess": (0.0, 200.0), "w_pitch_excess": (0.0, 20.0),
    "w_beta": (0.0, 10.0), "w_rates": (0.0, 2.0), "w_rate_excess": (0.0, 10.0),
    "w_roll_rate": (0.0, 3.0), "w_smooth": (0.0, 1.5),
    "w_rud": (0.0, 3.0), "w_cross": (0.0, 3.0), "w_hdg_overshoot": (0.0, 2.0),
    "w_precision": (0.0, 3.0), "w_thrust_excess": (0.0, 2.0),
    "w_vz": (0.0, 10.0), "w_hold": (0.0, 2.0), "w_thrust_hold": (0.0, 2.0),
    "w_success_bonus": (0.0, 200.0), "survival_bonus": (0.0, 3.0), "terminal_penalty": (0.0, 200.0),
}


# KL-контроллер скорости обучения (стандартный приём PPO). Наблюдаемая проблема прогонов:
# при lr=4e-6 и 32 шагах Adam на батч 4.2M фактический approx_kl был 0.0001 против
# target_kl=0.02 — политика стояла на месте, а target_kl служил только декорацией.
# Контроллер сам находит максимальный безопасный шаг: пока KL ниже цели, lr растёт,
# при перегреве — падает, всё в геометрической прогрессии с шагом x1.5.
# Потолок СТАВИТЬ БОЛЬШЕ 1e-3 НЕЛЬЗЯ — измерено: при cap=3e-3 контроллер уходит на 2..3e-3,
# approx_kl прыгает до 0.03..0.045 (цель 0.01), срабатывает ранняя остановка эпох (16 из 64
# шагов оптимизатора), anchor_kl растёт до 0.22, а eval- score колеблется 0.53..0.59 против
# стабильных 0.61..0.62 при 1e-3 (прогон p4_lrheadroom_0607). То есть «недобор» размера шага
# (kl 0.0022 при target 0.01) — защитный: система на пределе устойчивости. Для ускорения
# обучения крутить надо `--epochs`/батч, а не lr.
KL_LR_STEP = 1.5
KL_LR_MIN, KL_LR_MAX = 1e-6, 1e-3


def adapt_lr_factor(approx_kl: float, target_kl: float, step: float = KL_LR_STEP) -> float:
    """Множитель lr по замеренному за апдейт KL (1.0 = оставить как есть)."""
    if target_kl <= 0.0 or not math.isfinite(approx_kl):
        return 1.0
    if approx_kl > 1.5 * target_kl:
        return 1.0 / step
    if approx_kl < target_kl / 1.5:
        return step
    return 1.0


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
