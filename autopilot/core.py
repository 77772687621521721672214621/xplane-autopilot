"""Корень сборки проекта и дорожная карта этапов обучения.

Файл намеренно минимальный: здесь зафиксированы границы модулей, этапы развития
и единая точка запуска обучения. По умолчанию старт разрешён только с этапа 1
(удержание горизонтального полёта); этапы 2-5 доступны только с флагом
--allow-unvalidated-stage.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

PROJECT_NAME = "Cessna 172 Simulation Autopilot"
PROJECT_VERSION = "0.2.0"


@dataclass(frozen=True)
class ModuleSpec:
    key: str
    import_path: str
    responsibility: str
    status: str


MODULES: Tuple[ModuleSpec, ...] = (
    ModuleSpec("core", "autopilot.core", "Точка сборки, реестр модулей и этапов", "active"),
    ModuleSpec("physics", "autopilot.sim.dynamics", "Векторизованная 6-DoF динамика самолёта на GPU", "active"),
    ModuleSpec("environment", "autopilot.sim.goal_env", "RL-среда: эпизоды, наблюдения, награда и терминальные условия", "active"),
    ModuleSpec("ils_environment", "autopilot.sim.ils_env", "5-этапная RL-среда захода на посадку и касания ВПП по ILS", "active"),
    ModuleSpec("policy", "autopilot.rl.policy", "Нейросеть Actor-Critic и распределение действий", "active"),
    ModuleSpec("trainer", "autopilot.rl.ppo", "Оптимизация PPO, сбор rollout и чекпоинты", "active"),
    ModuleSpec("curriculum", "autopilot.rl.config", "Параметры обучения и поэтапная сложность", "active"),
    ModuleSpec("evaluation", "autopilot.rl.evaluate", "Детерминированная оценка на отложенных целях", "active"),
    ModuleSpec("telemetry", "autopilot.rl.metrics", "Метрики, состояние прогона и история обучения", "active"),
    ModuleSpec("safety", "autopilot.sim.goal_env", "Ограничения режима полёта и аварийные завершения эпизода", "basic"),
    ModuleSpec("visualization", "autopilot.ui.tui", "Консольный TUI-монитор и управление прогоном", "active"),
    ModuleSpec("web_ui", "autopilot.ui.web", "Локальный веб-пульт управления", "active"),
    ModuleSpec("llm_supervisor", "autopilot.agent.supervisor", "Опциональный супервайзер на локальной LLM (Ollama/Qwen)", "optional"),
    ModuleSpec("xplane_bridge", "autopilot.bridge.xplane", "UDP-адаптер телеметрии и управления для X-Plane 11", "experimental"),
)


@dataclass(frozen=True)
class Milestone:
    number: int
    key: str
    title: str
    status: str
    objective: str
    gate: str


MILESTONES: Tuple[Milestone, ...] = (
    Milestone(1, "level_flight", "Стабилизация горизонтального полёта", "active",
              "Удерживать высоту, приборную скорость, курс и устойчивый тангаж/крен после возмущений в воздухе.",
              "Пройти фиксированный набор оценочных сценариев до перехода к манёврам."),
    Milestone(2, "basic_maneuvers", "Набор, снижение, изменение скорости и развороты", "partially_supported",
              "Отработка управляемых манёвров и возврата в устойчивый режим по отдельным осям и в комбинации.",
              "Пройти отложенные сценарии по каждой оси и комбинированным целям."),
    Milestone(3, "takeoff", "Взлёт в симуляторе", "planned",
              "Добавить модель шасси, контакта с ВПП, руления и раскрутки двигателя.",
              "Повторяемый взлёт при случайных параметрах ветра и загрузки."),
    Milestone(4, "landing", "Заход на посадку и посадка в симуляторе", "planned",
              "5-этапная ILS-среда с курсовым/глиссадным лучом (LOC/GS 3°), выравниванием и касанием ВПП.",
              "Успешные заходы и мягкие касания при боковом смещении и ветре."),
    Milestone(5, "mission", "Полный автономный полёт в симуляторе", "planned",
              "Связать взлёт, маршрут, снижение, заход и посадку без участия пилота.",
              "Прохождение полных миссий с независимыми сидами и контролем ограничений."),
    Milestone(6, "xplane_transfer", "Перенос и валидация в X-Plane 11", "future",
              "Реализовать отдельный адаптер и сверить расхождения динамики sim-to-sim.",
              "Вне текущего релиза; результаты упрощённой симуляции не переносятся вслепую на реальный самолёт."),
)


def module_map() -> Dict[str, ModuleSpec]:
    """Возвращает карту модулей по их ключу."""
    return {item.key: item for item in MODULES}


def run_training(args: Any, allow_unvalidated_stage: bool = False) -> None:
    """Проверяет допустимость стартового этапа и запускает PPO Trainer."""
    stage = int(getattr(args, "start_stage", 1))
    if not (1 <= stage <= 5):
        raise ValueError(f"Invalid start_stage={stage}: expected 1..5.")
    allowed = bool(allow_unvalidated_stage or getattr(args, "allow_unvalidated_stage", False))
    if stage != 1 and not allowed:
        raise ValueError(
            "This release is configured to start at milestone 1. "
            "Use --start-stage 1 (or pass --allow-unvalidated-stage); "
            "later curriculum milestones require separate validation."
        )
    from .rl.ppo import Trainer

    Trainer(args).run()
