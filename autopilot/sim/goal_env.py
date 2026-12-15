"""
goal_env.py
===========
Целевая (goal-conditioned) векторизованная RL-среда с curriculum-обучением поверх `BatchedFlightDynamics`.

Цели (сэмплируются для каждой среды на эпизод):
    целевая высота h_t [м MSL], приборная скорость v_t [м/с], курс psi_t [рад]
    и маска 0/1 по каждой оси (выключенные цели игнорируются).

Наблюдение (24 признака, единая функция `build_goal_observation` для сима и моста):
    0  грубая ошибка высоты   clip((h - h_t)/200, +-2) * m_alt
    1  точная ошибка высоты   clip((h - h_t)/20,  +-1) * m_alt
    2  ошибка скорости        clip((ias - v_t)/10, +-3) * m_spd
    3  вертикальная скорость  clip(vz/10, +-2)
    4  крен phi (рад)         clip(+-pi)
    5  тангаж theta (рад)     clip(+-pi/2)
    6..8 угловые скорости p, q, r clip(+-2)
    9  скольжение beta (рад)
    10 sin(ошибки курса) * m_hdg
    11 cos(ошибки курса) * m_hdg
    12 ошибка курса / pi * m_hdg
    13 (h - 1500)/1000        абсолютная высота (контекст плотности/тяги)
    14 (ias - 55)/20          абсолютная скорость
    15 (h_t - 1500)/1000 * m_alt
    16 (v_t - 55)/20     * m_spd
    17..19 флаги активных целей m_alt, m_spd, m_hdg
    20..23 фактическое положение приводов (с учётом лага), в [-1, 1]

Действие: [elevator, aileron, rudder, throttle] в [-1, 1].
Curriculum (этапы 1..7) задаётся таблицей `STAGE_TABLE` со смешанным повтором прошлых этапов.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch

from .dynamics import (A_AIL, A_RUD, A_THR, G, I_PHI, I_PSI, I_THETA, I_U, I_V, I_W,
                       BatchedFlightDynamics, AircraftParams, DynamicsConfig, DEG)
from .flight_env import _VectorEnvBase, spaces, batch_space

GOAL_OBS_DIM: int = 24
OBS_SPEC_VERSION: int = 2          # повышать при любом изменении формата наблюдений (проверяется при загрузке .pt)
ACT_DIM: int = 4
# Этапы 6-7 — «перенос в X-Plane»: цели шире, больше неактивных осей, сильнее
# турбулентность/задержка/DR. Формат наблюдений при этом не меняется, поэтому
# старые чекпоинты (stage_4/5/6_xplane.pt) остаются совместимыми.
NUM_STAGES: int = 7
# Версия функции награды: повышать при изменении слагаемых/их масштаба. Чекпоинт с другой
# версией не восстанавливает свои веса награды (иначе новый баланс молча откатывается).
# 7: успех = удержание допуска (`success_hold_steps`), а не попадание в единственный шаг;
#    усилены наказания за скольжение и кросс-контроль (w_beta / w_rud / w_cross).
# 8: убрана глобальная tanh-сатурация суммы штрафов (она глушила градиент всех shaping-членов
#    до 0.3% номинала), добавлен плотный положительный член `prox` (близость к цели),
#    прогресс ограничен, терминальный штраф согласован с полом пошаговой награды
#    (жить всегда выгоднее, чем разбиться), «лёгкие» эпизоды микса платят меньше.
# 9: награда за шаг положительна по построению (survival_bonus > neg_cap), prox формы Коши
#    (тяжёлый хвост — тянет и с 60-70 м), штрафы масштабируются `neg_scale`, чтобы их сумма
#    не упиралась в пол и градиент координации (руль/скольжение/кросс-контроль) не умирал.
# 10: приоритет оси скорости (w_spd 0.5 -> 0.8) и её масштаб ошибки в `_bounded_errors`
#    сужен 10 -> 5 м/с (сделаны полями `err_alt_m/err_spd_ms/err_hdg_rad`): замер
#    `scripts/diag_stage_gap.py` показал, что скорость — единственная ось, которая
#    систематически живёт вне коридора (|dV| 3.1 м/с при допуске 2.4 против 0.43 допуска
#    по высоте), а градиент `track` в рабочей зоне был почти нулевым.
# 11: ILS-этап 2 больше не «умирает на крене»: `w_bank_excess` 10 -> 100 и
#    `bank_turn_extra_deg` 20 -> 30 (см. `ILSEnvConfig`). Диагностика
#    `scripts/diag_ils_s2.py` на `runs/ils_v7_from_v1/checkpoints/best.pt` показала, что
#    единственная причина терминации на s2 — крен 60.5 град при `max_roll_deg=60`,
#    то есть политика выбирала летальный крен, потому что штраф за него был меньше
#    штрафа за боковое смещение 124 м.
# 12: баланс крена выставлен замером: `w_bank_excess` 100/50 -> 20 и `max_roll_deg` 60 -> 75.
#    Слишком сильный штраф делал выгодным «лететь с крыльями ровно» (s1 разваливался за
#    ~20 млн шагов: hdg 35 град на прямом заходе), а жёсткий предел 60 град не оставлял
#    запаса для исследования перехвата LOC.
# 14 (ILS): в награде появились `w_vz_flare` (выравнивание до -0.7 м/с ниже 20 м) и
#    `w_hdg_align` (выравнивание по оси ВПП в ближней зоне), а на пробеге скорость и высота
#    больше не штрафуются. Замер `best.pt` на s4: касание vz=-2.41 при лимите 2.2 и
#    штраф скорости на пробеге давал -12/шаг, из-за чего успешная посадка стоила
#    ~-600..-2000 против -20 за аварию (s4 = 0.00 на 2.7 млрд шагов).
# ВАЖНО: версия оставлена 13 намеренно. Прогон ils_s2_fix_h обучался с version 13 и
# своими живыми весами (survival 1.5, terminal 60, w_phi 0.6, w_bank 8); смена версии
# сбросила бы их на дефолты и вместе с новыми штрафами сместила бы возврат на ~2000,
# что ломает политику за десятки миллионов шагов (проверено: eval s1 1.00 -> 0.00).
# Новые слагаемые добавляются с умеренными весами; нормировщик возврата совместим.
REWARD_VERSION: int = 13
SENSOR_KEYS = ("h", "ias", "vz", "phi", "theta", "p", "q", "r", "beta", "psi")

# Размеры блоков предвыделенных случайных чисел для CUDAGraph (см. _g_unif).
ENV_UNIF_ROWS: int = 22
DYN_UNIF_ROWS: int = 30

# Колонки: alt_delta_max [м], spd_delta_max [м/с], hdg_delta_max [град],
#          p_change (вероятность сдвига цели), p_inactive (вероятность отключения оси)
# Потолки этапов 5-7 ограничены ЭНЕРГЕТИКОЙ и ВРЕМЕНЕМ C172, а не «на глаз»: за 38.4 с при
# IAS >= 45 м/с набор идёт 2.3..4.4 м/с, разворот на 45 град — 10 град/с, поэтому
# «+60 м и +5 м/с одновременно» требуют ~52 с из 32.6 доступных (замер: python scripts/audit_goals.py).
# Прежние максимумы (120/130/150 м + 8..10 м/с) означали, что клип срезал БОЛЬШИНСТВО сэмплов
# до одинакового потолка, то есть этапы 5/6/7 фактически не отличались, а s5 упирался в `|ΔV|`
# 5..7 м/с при допуске 3 (наблюдалось на всех прогонах: success застревал на 0.37).
# Каждая сэмплированная цель дополнительно проходит через `_clip_goal_energy`, поэтому
# невыполнимых эпизодов в сэмплере нет; здесь максимумы держим около реального потолка,
# чтобы не копить вероятность на срезе.
STAGE_TABLE = (
    (0.0, 0.0, 0.0, 0.0, 0.0),        # 1 стабилизация горизонтального полёта
    (80.0, 0.0, 0.0, 0.9, 0.0),       # 2 управление высотой (набор/снижение)
    (0.0, 8.0, 0.0, 0.9, 0.0),        # 3 управление скоростью
    (0.0, 0.0, 180.0, 0.9, 0.0),      # 4 управление курсом (развороты до ±180°)
    (45.0, 2.5, 90.0, 0.6, 0.15),     # 5 комбинированные манёвры (ALT 600..2500, IAS 45..65)
    (50.0, 3.0, 120.0, 0.7, 0.18),    # 6 X-Plane transfer: чуть шире s5, больше доля прошлых этапов
    (55.0, 3.5, 130.0, 0.7, 0.20),    # 7 полный конверт: шире s5, но без разрушения скилла s5
)


def wrap_pi(x: torch.Tensor) -> torch.Tensor:
    return torch.remainder(x + math.pi, 2.0 * math.pi) - math.pi


def build_goal_observation(
    h, ias, vz, phi, theta, p, q, r, beta, psi,
    h_t, v_t, psi_t, m_alt, m_spd, m_hdg, ctrl,
) -> torch.Tensor:
    """Единая нормализация наблюдений из телеметрии (единицы СИ, радианы)."""
    pi = math.pi
    alt_err = h - h_t
    spd_err = ias - v_t
    hdg_err = wrap_pi(psi_t - psi)
    return torch.stack(
        [
            (alt_err / 200.0).clamp(-2.0, 2.0) * m_alt,
            (alt_err / 20.0).clamp(-1.0, 1.0) * m_alt,
            (spd_err / 10.0).clamp(-3.0, 3.0) * m_spd,
            (vz / 10.0).clamp(-2.0, 2.0),
            phi.clamp(-pi, pi),
            theta.clamp(-pi / 2, pi / 2),
            p.clamp(-2.0, 2.0),
            q.clamp(-2.0, 2.0),
            r.clamp(-2.0, 2.0),
            beta,
            torch.sin(hdg_err) * m_hdg,
            torch.cos(hdg_err) * m_hdg,
            hdg_err / pi * m_hdg,
            (h - 1500.0) / 1000.0,
            (ias - 55.0) / 20.0,
            (h_t - 1500.0) / 1000.0 * m_alt,
            (v_t - 55.0) / 20.0 * m_spd,
            m_alt,
            m_spd,
            m_hdg,
            ctrl[..., 0].clamp(-1.0, 1.0),
            ctrl[..., 1].clamp(-1.0, 1.0),
            ctrl[..., 2].clamp(-1.0, 1.0),
            ctrl[..., 3].clamp(-1.0, 1.0),
        ],
        dim=-1,
    )


@dataclass
class GoalEnvConfig:
    num_envs: int = 1024
    device: Optional[str] = None
    decimation: int = 2                 # шагов физики на шаг политики (dt=0.02 -> 25 Гц)
    max_episode_steps: int = 960        # 38.4 с при 25 Гц (кратно num_steps=64; хватает для набора +80..120 м на C172)
    stage: int = 1
    mix_current: float = 0.5            # вероятность текущего этапа при сбросе (остальное — повтор 1..current)

    # Допустимые диапазоны старта и целей внутри лётного конверта C172SP
    start_alt_range: Tuple[float, float] = (600.0, 2500.0)
    start_ias_range: Tuple[float, float] = (45.0, 65.0)
    alt_limits: Tuple[float, float] = (600.0, 2500.0)
    spd_limits: Tuple[float, float] = (45.0, 65.0)
    # 20% эпизодов стартуют из сложного пространственного положения:
    # крен ±60°, тангаж ±25° (только stage >= 3 и только при perturbed reset).
    hard_spawn_fraction: float = 0.20
    hard_spawn_bank_deg: float = 48.0
    hard_spawn_pitch_deg: float = 25.0

    # Шум датчиков, смещение нуля (bias) на эпизод и задержка команд для Sim-to-Real к X-Plane
    noise_scale: float = 1.0
    bias_fraction: float = 0.3
    # Инерция канала X-Plane: UDP-пакет приходит через 1-3 такта (40-60 мс при 25 Гц),
    # плюс собственные приводы самолёта. На каждом эпизоде задержка сэмплируется
    # в [action_delay_min, action_delay_steps], чтобы политика не настраивалась
    # на одну фиксированную фазу управляющего сигнала.
    action_delay_steps: int = 3
    action_delay_min: int = 1
    # Задержка команд на СЦЕНАРНЫХ (eval) сбросах. Раньше eval всегда шёл с нулевой
    # задержкой (`_reset_idx` обнулял `_act_delay`), поэтому все числа s1..s7 были
    # систематически оптимистичны к X-Plane и слепы ровно к тому PIO, который порождает
    # задержка UDP. 0 = прежнее поведение (сравнимость с прошлыми замерами), 1..N —
    # честный замер в условиях канала X-Plane.
    eval_action_delay: int = 0
    # --- Резидуальный трим по скорости (часть автопилота, а не сети) ---
    # У политики нет интегратора ошибки IAS в наблюдениях, а канал газа медленный
    # (tau_throttle 0.5 с), поэтому она оставляет систематический запас по скорости:
    # |dV| = 2.5 м/с при коридоре 2.4-3.0 (замер `scripts/probe_speed_loop.py`).
    # Одна пропорциональная добавка к газу снимает это: замер на 40 средах/сценарий —
    # s5 0.63->0.76, s6 0.58->0.74, s7 0.44->0.60, |dV| 2.5->1.9 м/с.
    # Трим применяется в `step()` ДО буфера задержки, то есть физически это часть
    # автопилота; мост в X-Plane обязан применять ту же поправку.
    spd_trim_kp: float = 0.15            # на 1 м/с ошибки IAS; 0 = выключить
    beta_trim_k: float = 0.0             # демпфер скольжения по рулю направления

    # Допуски успеха на конце эпизода (Stage 1: 20 м / 3 м/с / 8 град)
    tol_alt: float = 20.0
    tol_spd: float = 3.0
    tol_hdg_deg: float = 8.0
    # Успех = удержание допуска, а не попадание в него в единственный (960-й) шаг:
    # счётчик подряд идущих шагов внутри допуска должен дойти до этого порога.
    # 32 шага = 1.28 с — отсекает «пролёт через допуск» и поощряет стабилизацию,
    # но не требует идеального висения 2.5 с в турбулентности.
    success_hold_steps: int = 32
    # Потолок энергии на один сэмплированный манёвр, кДж (0 = отключить бюджет вообще).
    # Само значение — грубый предохранитель; реальную выполнимость считает `_clip_goal_energy`
    # по мощности и по времени (см. `goal_time_budget` и `ps_a*`).
    goal_energy_cap_kj: float = 1150.0
    # --- Бюджет выполнимости манёвра (см. `_clip_goal_energy`) ---
    # Доля эпизода, отведённая на сам манёвр; остальное — на стабилизацию в допуске
    # (нужно 32 шага удержания = 1.28 с плюс переходный процесс).
    goal_time_budget: float = 0.85
    goal_descent_rate: float = 6.0       # м/с, консервативная скорость управляемого снижения
    goal_turn_bank_deg: float = 45.0     # крен, с которым считается время разворота
    goal_turn_energy_kj: float = 100.0   # добавка индуктивного сопротивления на 90 град разворота
    # Избыточная мощность C172 на полном газу, кВт: квадратичная аппроксимация замера
    # `scripts/audit_goals.py` на 1000 м (47.6 кВт при IAS 45, 24.6 при 55, -10.3 при 65).
    ps_a0: float = 24.6
    ps_a1: float = -2.895                # кВт на 1 м/с
    ps_a2: float = -0.0595               # кВт на (1 м/с)^2
    ps_sigma_ref: float = 0.9075         # sigma(1000 м) — опорная плотность аппроксимации

    # --- Сложность по этапам: чем дальше, тем жёстче точность и сильнее возмущения ---
    # Этапы 5/6/7 физически не могут отличаться РАЗМЕРОМ манёвра (его ограничивает бюджет
    # мощности и времени C172, см. `_goal_budget`), поэтому «перенос в X-Plane» задаётся
    # допусками успеха и уровнем возмущений — ровно то, что заявлено в README.
    # Индексируется номером этапа (1..NUM_STAGES); длина должна совпадать с NUM_STAGES.
    # Допуски: множитель к tol_alt / tol_spd / tol_hdg (0.80 = в 1.25 раза точнее).
    # Раньше s6 сразу шёл на 0.80/1.30/1.25 — замер (`scripts/diag_stage_gap.py`) показал,
    # что такой пакет стоит -0.269 success (0.578 -> 0.309), то есть при пороге перехода
    # 0.5 этап 6 становился непроходимым навсегда. Теперь шаг лестницы вдвое мягче, а
    # бывший уровень s6 стал уровнем s7.
    stage_tol_mult: Tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 0.90, 0.80)
    # Domain randomization (масса/аэродинамика/эффективность рулей/тяга/инерция приводов)
    # и одновременно амплитуда порывов (gust_sigma умножается на тот же dr_scale).
    stage_dr_mult: Tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.15, 1.30)
    # Шум датчиков и смещение нуля (bias) на эпизод.
    stage_noise_mult: Tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.15, 1.25)

    # Терминальные ограничения
    crash_altitude: float = 50.0
    max_roll_deg: float = 65.0
    max_pitch_deg: float = 50.0
    stall_airspeed: float = 30.0
    overspeed_airspeed: float = 100.0

    # Режим сброса: "trimmed", "perturbed" или "mixed"
    reset_mode: str = "mixed"
    perturbed_fraction: float = 0.7
    stage1_trim_prob: float = 0.5       # доля триммированных стартов на Stage 1 в "mixed" (остальные с амплитудой 0.35)

    # Веса функции награды (каждый компонент пишется в reward_terms).
    # Баланс заточен под Sim-to-Real к X-Plane: курс и точность важнее «просто лететь»,
    # душится раскачка по крену/скольжению/резкие рули, успех доминирует над выживанием.
    w_alt: float = 1.0
    # Скорость — самая слабая ось в замере (`scripts/diag_stage_gap.py` на s6): средняя
    # |dV| = 3.1 м/с при коридоре 2.4 (|err|/tol 1.29), тогда как высота живёт на 0.43
    # допуска, а на s3 (чистая скорость без манёвра) тот же контур держит 0.61 допуска.
    # То есть ломается не контур, а приоритет: вес 0.5 (вдвое ниже высоты) не мотивировал
    # дотягивать скорость в комбинированном манёвре. Поднят до 0.8.
    w_spd: float = 0.8
    w_hdg: float = 2.5                 # курс — главный навык, который нельзя забывать
    # Масштабы ошибок в `_bounded_errors` (pseudo-Huber) — от них зависят и штраф `track`,
    # и потенциал `progress`. По скорости 10 м/с было слишком мягко: при коридоре
    # 2.4-3.0 м/с градиент в рабочей зоне почти нулевой (ошибка 0.3 == аргумент 0.03).
    err_alt_m: float = 50.0
    err_spd_ms: float = 5.0
    err_hdg_rad: float = 0.5
    # Координированный разворот: не даём политике подменять крен рулём и
    # компенсировать его противоположным элероном (rudder-heavy cross-control).
    # Замер stage_7_xplane: |руль| 0.43..0.57 > |элерон| 0.31..0.36, кросс-контроль в
    # 60..71% шагов, из-за чего 50..77% эпизодов s5/s7 кончались потерей управления.
    # Поэтому веса подняты до 2.0/2.5/10.0 (было 0.8/0.9/5.0).
    w_rud: float = 2.0
    w_cross: float = 2.5
    w_hdg_overshoot: float = 0.5       # штраф за перескок цели по курсу
    w_precision: float = 1.6           # жёсткое удержание рулей/крена/скольжения у цели
    w_thrust_excess: float = 0.25      # не «тапка в пол», когда скорость уже выше цели
    # Прогресс — потенциальный shaping r += w * (Φ(s) - γΦ(s')), поэтому оптимальную политику
    # он не меняет, но при весе 8.0 он в одиночку перебивал все штрафы за координацию и толкал
    # «довернуть любой ценой» (в замере: |rud| 0.74, β 14 град, PITO-раскачка). Снижен до 3.0.
    w_progress: float = 3.0
    # Плотный положительный сигнал «близость к цели»: > 0 при ЛЮБОЙ ошибке, максимум 1.0 при
    # точном попадании. Без него за пределами допуска (20 м / 3 м/с / 8 град) в награде не было
    # ни одного положительного члена, и агент в 40 м / 8 м/с / 40 град от цели получал только
    # штрафы — учиться «подходить к цели» было не на чем.
    w_prox: float = 1.0
    prox_alt_m: float = 60.0            # масштаб ошибки высоты для prox
    prox_spd_ms: float = 8.0            # масштаб ошибки скорости для prox
    prox_hdg_deg: float = 20.0          # масштаб ошибки курса для prox
    # Доля награды за удержание на эпизодах прошлых этапов (replay в миксе).
    # ИЗМЕРЕНО: снижение до 0.5 бьёт ровно по навыку «сидеть в допуске», который и меряют
    # s1..s4 — за 180 апдейтов они просели (s1 0.67->0.50, s2 0.61->0.49), а s5 не вырос.
    # Поэтому 1.0: лёгкие эпизоды разбавляются через `mix_current`, а не через награду.
    past_stage_reward: float = 1.0
    w_goal_bonus: float = 1.2
    w_phi: float = 2.5
    w_theta: float = 2.0
    bank_free_deg: float = 10.0         # свободный крен без заданного разворота
    bank_turn_extra_deg: float = 40.0   # до ±50° при большой ошибке курса
    pitch_free_deg: float = 6.0
    pitch_climb_extra_deg: float = 20.0
    w_bank_excess: float = 10.0
    w_pitch_excess: float = 10.0
    w_beta: float = 10.0                # скольжение: в замере достигало 19..23 град (линейная аэродинамика это позволяла)
    w_rates: float = 1.5
    w_rate_excess: float = 2.0
    # Отдельный штраф за высокую угловую скорость крена: именно p^2 раскачивает
    # самолёт в PIO/«бочку» при задержке UDP. Поднят до 3.0, чтобы быстрый доворот
    # курса элеронами «до упора» был резко невыгоден — плавный крен 15-20° вместо бочки.
    w_roll_rate: float = 3.0
    # Штраф за резкую перекладку рулей |a_t - a_{t-1}|^2 (все четыре канала).
    w_smooth: float = 1.5
    w_vz: float = 1.5                   # штраф за вертикальную скорость / отклонение от vz_target
    w_speed_band: float = 0.5           # удерживает скорость в разумном коридоре при отключённой цели по IAS
    # Поощрение точного удержания высоты/скорости и работы газом без «провала тяги»:
    # если скорость ниже цели, а газ прикрыт, агент теряет награду и получает штраф.
    w_hold: float = 0.60
    w_thrust_hold: float = 0.55
    thrust_floor: float = 0.25          # ниже этого газа при дефиците скорости — штраф
    # «Премия за жизнь» и пол штрафов СВЯЗАНЫ: survival_bonus > neg_cap означает, что награда
    # за шаг ВСЕГДА положительна (+0.2 в худшем случае). Тогда разбиться невыгодно при любом
    # терминальном штрафе — большой штраф не нужен, и нет всплеска ценности, который
    # перекашивал политику в «просто выжить» (замер: terminal 4500 -> s1 0.67..0.34).
    # На прогонах stage4_to_5* шаг стоил -1.2..-3.2 при аварии -80, поэтому агент предпочитал
    # обрывать эпизод, и ep_length падал 600 -> 280 шагов.
    survival_bonus: float = 2.2
    neg_cap: float = 2.0
    # Общий масштаб штрафов. Без него типичная сумма (-3..-5) упирается в пол, и все штрафы
    # (руль, скольжение, кросс-контроль, темпы) становятся константой: замер дал |rud| 0.74,
    # beta 10 град при любых весах. 0.3 заводит сумму в линейную зону пола.
    # ВНИМАНИЕ: reward_terms логируются БЕЗ масштаба (для диагностики), поэтому вклад члена
    # в награду = logged * neg_scale.
    neg_scale: float = 0.3
    terminal_penalty: float = 80.0
    # Потолки отдельных штрафов (per-term clamp). До потолка градиент члена 1:1 — именно
    # этого не хватало: глобальная 1.8*tanh(neg/3.6) при типичной сумме -12 давала 0.3% веса.
    # Числа ≈ 1.4x типичного значения в замере stage_7_xplane.
    cap_track: float = 5.0
    cap_bank: float = 2.5
    cap_pitch: float = 1.0
    cap_rates: float = 1.6
    cap_roll_rate: float = 1.0
    cap_beta: float = 1.0
    cap_smooth: float = 1.0
    cap_speed_band: float = 0.4
    cap_vz: float = 2.5
    cap_thrust: float = 0.6
    cap_rud: float = 1.5
    cap_cross: float = 1.0
    cap_hdg_overshoot: float = 0.5
    cap_precision: float = 1.5
    cap_thrust_excess: float = 0.5
    # Терминальный бонус за успех. Без него баланс был перекошен: авария стоила -20, а
    # попадание в допуски в конце эпизода — 0 сверх пошагового w_goal_bonus, т.е. рисковать
    # ради завершения манёвра агенту было невыгодно (win на эпизод дешевле, чем crash).
    w_success_bonus: float = 300.0
    gamma: float = 0.998                # дисконт для потенциального shaping прогресса (синхронизируется с PPO)
    log_reward_terms: bool = True
    use_cuda_graph: bool = True


REWARD_TERM_KEYS = (
    "survive", "track", "progress", "goal_bonus", "prox", "bank", "pitch",
    "rates", "roll_rate", "sideslip", "smooth", "speed_band", "vz_pen",
    "hold", "thrust", "rudder", "cross", "hdg_overshoot", "precision",
    "thrust_excess",
    # Диагностика (нулевой вклад в награду): без неё не видно, что политика держит руль
    # в упоре и летит со скольжением 14 град — ни один лог этого не показывал.
    "abs_beta", "abs_p", "cross_ctrl",
    "vz_flare", "hdg_align",
    "success", "terminal_penalty",
)


# СКО шума датчиков (h м, ias м/с, vz м/с, phi, theta, p, q, r, beta, psi)
NOISE_STD = (1.0, 0.6, 0.2, 0.005, 0.005, 0.01, 0.01, 0.01, 0.005, 0.005)


def _pseudo_huber(e: torch.Tensor) -> torch.Tensor:
    """~e^2 около нуля и ~2|e| на больших ошибках: ограниченный градиент и масштаб."""
    return 2.0 * (torch.sqrt(1.0 + e * e) - 1.0)


def _cap(term: torch.Tensor, limit: float) -> torch.Tensor:
    """Ограничивает штраф снизу `-limit`: до потолка градиент 1:1 (shaping реально работает).

    За потолком член не растёт — защита от шага в -10..-12, из-за которого агент предпочитал
    обрывать эпизод. В отличие от глобального `tanh` потолок не масштабирует остальные члены:
    `1.8*tanh(neg/3.6)` при типичной сумме -12 давала всем штрафам 0.3% веса (|rud| 0.74,
    beta 14 град, PIO — именно так и выглядела политика на прогонах stage4_to_5*).
    """
    return term.clamp_min(-float(limit))

def _as_vec(value: Any, n: int, dev: torch.device, scale: float = 1.0) -> torch.Tensor:
    """Скаляр или вектор [n] -> вектор [n] (для пакетной оценки разных целей сразу)."""
    if isinstance(value, torch.Tensor):
        v = value.to(device=dev, dtype=torch.float32).reshape(-1)
        if v.numel() == 1:
            v = v.expand(n)
        if v.numel() != n:
            raise ValueError(f"expected scalar or {n} values, got {v.numel()}")
        return v * scale
    return torch.full((n,), float(value) * scale, device=dev, dtype=torch.float32)


def _inactive_matrix(active: Any, n: int, dev: torch.device) -> torch.Tensor:
    """Флаги «ось выключена» [n, 3]: кортеж bool (одно на все среды) или тензор [n, 3]."""
    if isinstance(active, torch.Tensor):
        m = active.to(device=dev, dtype=torch.bool).reshape(-1, 3)
        if m.shape[0] == 1:
            m = m.expand(n, 3)
        if m.shape[0] != n:
            raise ValueError(f"expected 3 flags or {n}x3, got {tuple(m.shape)}")
        return m.clone()
    return torch.tensor([not a for a in active], device=dev, dtype=torch.bool).expand(n, 3).clone()


class GoalFlightEnv(_VectorEnvBase):
    """Векторизованная целевая полётная среда (все буферы на `self.device`)."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        cfg: Optional[GoalEnvConfig] = None,
        dyn_cfg: Optional[DynamicsConfig] = None,
        aircraft: Optional[AircraftParams] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else GoalEnvConfig()
        self.device = torch.device(self.cfg.device) if self.cfg.device else torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        self.num_envs = n = self.cfg.num_envs
        dev, f32 = self.device, torch.float32

        if dyn_cfg is None:  # высоты и скорости старта задаёт сама среда
            dyn_cfg = DynamicsConfig(init_alt_jitter_m=0.0, init_ias_jitter_ms=0.0)
        self.dyn = BatchedFlightDynamics(n, dev, cfg=dyn_cfg, aircraft=aircraft, seed=seed)
        self.dt = self.dyn.dt * self.cfg.decimation

        self.obs_dim, self.act_dim = GOAL_OBS_DIM, ACT_DIM
        if spaces is not None:
            self.single_observation_space = spaces.Box(-np.inf, np.inf, shape=(GOAL_OBS_DIM,), dtype=np.float32)
            self.single_action_space = spaces.Box(-1.0, 1.0, shape=(ACT_DIM,), dtype=np.float32)
            if batch_space is not None:
                self.observation_space = batch_space(self.single_observation_space, n)
                self.action_space = batch_space(self.single_action_space, n)
            else:  # pragma: no cover
                self.observation_space = self.single_observation_space
                self.action_space = self.single_action_space
        self.is_vector_env = True
        self.closed = False
        self.render_mode = None

        self.stage = int(self.cfg.stage)
        self.reward_terms: Dict[str, torch.Tensor] = {}
        self.mix_current = float(self.cfg.mix_current)
        self.stage_tab = torch.tensor(STAGE_TABLE, device=dev, dtype=f32)
        self._stage_t = torch.tensor(self.stage, device=dev, dtype=torch.long)
        self._mix_t = torch.tensor(self.mix_current, device=dev, dtype=f32)
        self._synced_stage = self.stage
        self._synced_mix = self.mix_current
        self.defer_episode_info = False

        self.h_t = torch.zeros(n, device=dev, dtype=f32)
        self.v_t = torch.zeros(n, device=dev, dtype=f32)
        self.psi_t = torch.zeros(n, device=dev, dtype=f32)
        self.m_alt = torch.ones(n, device=dev, dtype=f32)
        self.m_spd = torch.ones(n, device=dev, dtype=f32)
        self.m_hdg = torch.ones(n, device=dev, dtype=f32)
        self.stage_id = torch.ones(n, device=dev, dtype=torch.long)
        self.step_count = torch.zeros(n, device=dev, dtype=torch.long)
        self.ep_return = torch.zeros(n, device=dev, dtype=f32)
        self.prev_action = torch.zeros(n, ACT_DIM, device=dev, dtype=f32)
        self.prev_err = torch.zeros(n, 3, device=dev, dtype=f32)
        self._prev_hdg_err = torch.zeros(n, device=dev, dtype=f32)
        self.noise_std = torch.tensor(NOISE_STD, device=dev, dtype=f32)
        self.bias = torch.zeros(n, len(NOISE_STD), device=dev, dtype=f32)
        # Счётчик подряд идущих шагов внутри допуска: успех = удержание, а не попадание
        # в единственный шаг эпизода (см. `success_hold_steps` и `_track_hold`).
        self._ok_streak = torch.zeros(n, device=dev, dtype=torch.long)

        # Сложность по этапам: таблицы индексируются номером этапа (0 — сценарный/eval-сброс
        # без этапа, поэтому по индексу 0 всегда 1.0). Валидируем длину сразу: молчаливое
        # расхождение с NUM_STAGES сделало бы этапы снова одинаковыми.
        for _name, _tab in (("stage_tol_mult", cfg.stage_tol_mult),
                            ("stage_dr_mult", cfg.stage_dr_mult),
                            ("stage_noise_mult", cfg.stage_noise_mult)):
            if len(_tab) != NUM_STAGES:
                raise ValueError(f"{_name} must have NUM_STAGES={NUM_STAGES} entries, got {len(_tab)}")

        def _stage_tab(values: Tuple[float, ...]) -> torch.Tensor:
            return torch.tensor([1.0] + [float(v) for v in values], device=dev, dtype=f32)

        self._tol_tab = _stage_tab(cfg.stage_tol_mult)
        self._dr_tab = _stage_tab(cfg.stage_dr_mult)
        self._noise_tab = _stage_tab(cfg.stage_noise_mult)
        self._tol_scale = torch.ones(n, device=dev, dtype=f32)
        self._noise_mult = torch.ones(n, device=dev, dtype=f32)

        # Закэшированные буферы на GPU, чтобы не аллоцировать их на каждом шаге
        self._track_w_vals = (self.cfg.w_alt, self.cfg.w_spd, self.cfg.w_hdg)
        self._track_w = torch.tensor(self._track_w_vals, device=dev, dtype=f32)
        self._empty_f = torch.empty(0, device=dev, dtype=f32)
        self._empty_l = torch.empty(0, device=dev, dtype=torch.long)
        self._zero_long_n = torch.zeros(n, device=dev, dtype=torch.long)
        self._zero_float_n = torch.zeros(n, device=dev, dtype=f32)

        # Предвыделенные выходные буферы эпизодов (используются в CUDAGraph и zero-alloc rollout)
        self._ep_final_obs = torch.empty(n, GOAL_OBS_DIM, device=dev, dtype=f32)
        self._ep_obs = torch.empty(n, GOAL_OBS_DIM, device=dev, dtype=f32)
        self._ep_rew = torch.empty(n, device=dev, dtype=f32)
        self._ep_term = torch.empty(n, device=dev, dtype=torch.bool)
        self._ep_trunc = torch.empty(n, device=dev, dtype=torch.bool)
        self._ep_done = torch.empty(n, device=dev, dtype=torch.bool)
        self._ep_ret = torch.empty(n, device=dev, dtype=f32)
        self._ep_len = torch.empty(n, device=dev, dtype=torch.long)
        self._ep_ok = torch.empty(n, device=dev, dtype=f32)
        self._ep_stage = torch.empty(n, device=dev, dtype=torch.long)
        self._ep_alt = torch.empty(n, device=dev, dtype=f32)
        self._ep_spd = torch.empty(n, device=dev, dtype=f32)
        self._ep_hdg = torch.empty(n, device=dev, dtype=f32)
        self._ep_term_means = torch.zeros(len(REWARD_TERM_KEYS), device=dev, dtype=f32)

        # Кольцевой буфер задержки команд (0..action_delay_steps) для переноса на X-Plane UDP
        self._delay_max = max(0, int(self.cfg.action_delay_steps))
        self._hist_ptr = 0
        if self._delay_max > 0:
            self._act_hist = torch.zeros(n, self._delay_max + 1, ACT_DIM, device=dev, dtype=f32)
            self._act_delay = torch.zeros(n, device=dev, dtype=torch.long)
            self._env_ar = torch.arange(n, device=dev, dtype=torch.long)

        self._use_cuda_graph = (dev.type == "cuda") and bool(self.cfg.use_cuda_graph)
        self._cuda_graph: Optional[torch.cuda.CUDAGraph] = None
        self._captured_sig: Optional[Tuple[Any, ...]] = None
        if self._use_cuda_graph:
            dec = max(1, int(self.cfg.decimation))
            self._g_act = torch.zeros(n, ACT_DIM, device=dev, dtype=f32)
            self._g_act_exec = torch.zeros(n, ACT_DIM, device=dev, dtype=f32)
            self._g_unif = torch.empty(ENV_UNIF_ROWS + DYN_UNIF_ROWS, n, device=dev, dtype=f32)
            self._g_norm = torch.empty(dec * 3 + 33, n, device=dev, dtype=f32)
            self._ensure_cuda_graph(preserve_state=False)

        self._reset_idx(torch.arange(n, device=dev))

    # API curriculum и ручного задания целей
    def set_curriculum(self, stage: int, mix_current: Optional[float] = None) -> None:
        """Вступает в силу для новых эпизодов после этого вызова."""
        self.stage = int(min(max(stage, 1), NUM_STAGES))
        self._stage_t.fill_(self.stage)
        self._synced_stage = self.stage
        if mix_current is not None:
            self.mix_current = float(mix_current)
            self._mix_t.fill_(self.mix_current)
            self._synced_mix = self.mix_current

    @torch.no_grad()
    def set_goals(
        self,
        altitude_m: Optional[float] = None,
        airspeed_ms: Optional[float] = None,
        heading_deg: Optional[float] = None,
        env_ids: Optional[torch.Tensor] = None,
    ) -> None:
        """Задаёт абсолютные цели (курс в градусах); None отключает ось."""
        ids = env_ids if env_ids is not None else torch.arange(self.num_envs, device=self.device)
        tel = self.dyn.telemetry()
        c = self.cfg
        if altitude_m is None:
            self.m_alt[ids], self.h_t[ids] = 0.0, tel["h"][ids]
        else:
            self.m_alt[ids], self.h_t[ids] = 1.0, float(min(max(altitude_m, c.alt_limits[0]), c.alt_limits[1]))
        if airspeed_ms is None:
            self.m_spd[ids], self.v_t[ids] = 0.0, tel["ias"][ids]
        else:
            self.m_spd[ids], self.v_t[ids] = 1.0, float(min(max(airspeed_ms, c.spd_limits[0]), c.spd_limits[1]))
        if heading_deg is None:
            self.m_hdg[ids], self.psi_t[ids] = 0.0, tel["psi"][ids]
        else:
            self.m_hdg[ids] = 1.0
            self.psi_t[ids] = wrap_pi(torch.tensor(heading_deg * DEG, device=self.device))

    @torch.no_grad()
    def reset_with_deltas(
        self,
        alt_delta: Union[float, torch.Tensor],
        spd_delta: Union[float, torch.Tensor],
        hdg_delta_deg: Union[float, torch.Tensor],
        active: Union[Tuple[bool, bool, bool], torch.Tensor] = (True, True, True),
        seed: Optional[int] = None,
        perturbed: bool = False,
        stage: Optional[Union[int, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Сброс всех сред с фиксированным смещением цели относительно старта (для eval).

        Смещения могут быть векторами [num_envs] — тогда разные среды получают разные
        цели, и вся батарея сценариев прогоняется одним векторным проходом.

        `stage` — номер этапа curriculum для этих сценариев: от него зависят допуски успеха,
        уровень шума датчиков и domain randomization (этапы 6-7 строже). Может быть скаляром
        или вектором [num_envs].
        """
        if seed is not None:
            self.dyn.seed(seed)
        ids = torch.arange(self.num_envs, device=self.device)
        self._reset_idx(ids, fixed=(alt_delta, spd_delta, hdg_delta_deg, active),
                        perturbed=perturbed, stage=stage)
        return self._compute_observation(self.dyn.telemetry())

    # Стандартный интерфейс VectorEnv
    @torch.no_grad()
    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        if seed is not None:
            self.dyn.seed(seed)
        self.reward_terms = {}
        self._reset_idx(torch.arange(self.num_envs, device=self.device))
        return self._compute_observation(self.dyn.telemetry()), {}

    def _sync_curriculum_tensors(self) -> None:
        if self.stage != self._synced_stage:
            self._stage_t.fill_(self.stage)
            self._synced_stage = self.stage
        if self.mix_current != self._synced_mix:
            self._mix_t.fill_(self.mix_current)
            self._synced_mix = self.mix_current

    def _graph_sig(self) -> Tuple[Any, ...]:
        c, dc = self.cfg, self.dyn.cfg
        return (
            c.decimation, c.max_episode_steps, c.start_alt_range, c.start_ias_range,
            c.alt_limits, c.spd_limits, c.hard_spawn_fraction, c.hard_spawn_bank_deg,
            c.hard_spawn_pitch_deg, c.noise_scale, c.bias_fraction,
            c.action_delay_steps, c.action_delay_min,
            c.tol_alt, c.tol_spd, c.tol_hdg_deg, c.success_hold_steps, c.goal_energy_cap_kj,
            tuple(c.stage_tol_mult), tuple(c.stage_dr_mult), tuple(c.stage_noise_mult),
            c.goal_time_budget, c.goal_descent_rate, c.goal_turn_bank_deg, c.goal_turn_energy_kj,
            c.ps_a0, c.ps_a1, c.ps_a2, c.ps_sigma_ref,
            c.crash_altitude, c.max_roll_deg,
            c.max_pitch_deg, c.stall_airspeed, c.overspeed_airspeed, c.reset_mode,
            c.perturbed_fraction, c.stage1_trim_prob,
            c.w_alt, c.w_spd, c.w_hdg, c.w_progress, c.w_goal_bonus,
            c.err_alt_m, c.err_spd_ms, c.err_hdg_rad,
            c.w_prox, c.prox_alt_m, c.prox_spd_ms, c.prox_hdg_deg, c.past_stage_reward,
            c.neg_cap, c.neg_scale, c.cap_track, c.cap_bank, c.cap_pitch, c.cap_rates, c.cap_roll_rate,
            c.cap_beta, c.cap_smooth, c.cap_speed_band, c.cap_vz, c.cap_thrust, c.cap_rud,
            c.cap_cross, c.cap_hdg_overshoot, c.cap_precision, c.cap_thrust_excess,
            c.w_rud, c.w_cross, c.w_hdg_overshoot, c.w_precision, c.w_thrust_excess,
            c.w_phi, c.w_theta, c.bank_free_deg, c.bank_turn_extra_deg,
            c.pitch_free_deg, c.pitch_climb_extra_deg, c.w_bank_excess, c.w_pitch_excess,
            c.w_beta, c.w_rates, c.w_rate_excess, c.w_roll_rate, c.w_smooth, c.w_vz, c.w_speed_band,
            c.w_hold, c.w_thrust_hold, c.thrust_floor,
            c.survival_bonus, c.terminal_penalty, c.w_success_bonus, c.gamma, c.log_reward_terms,
            self.dyn.dr_scale, dc.gust_tau_s, dc.max_body_speed, dc.max_body_rate,
        )

    def _step_graph_body(self) -> None:
        """Единый цикл шага среды + безветвящегося сброса по маске `done` (захватывается в CUDAGraph)."""
        c = self.cfg
        dec = max(1, int(c.decimation))
        n = self.num_envs
        nw = self._g_norm[:dec * 3].view(dec, 3, n).permute(0, 2, 1)
        no_pre = self._g_norm[dec * 3:dec * 3 + 10].t()
        n_turb = self._g_norm[dec * 3 + 10:dec * 3 + 13].t()
        no_post = self._g_norm[dec * 3 + 13:dec * 3 + 23].t()
        n_bias = self._g_norm[dec * 3 + 23:dec * 3 + 33].t()

        terminated: Optional[torch.Tensor] = None
        tel = None
        for sub in range(dec):
            self.dyn.step_with_noise(self._g_act_exec, nw[sub])
            tel = self.dyn.telemetry()
            term_step = self._check_termination(tel)
            terminated = term_step if terminated is None else (terminated | term_step)
        assert terminated is not None and tel is not None
        self.step_count.add_(1)

        reward = self._compute_reward(tel, self._g_act)
        truncated = (self.step_count >= c.max_episode_steps) & ~terminated
        alt_err = tel["h"] - self.h_t
        spd_err = tel["ias"] - self.v_t
        hdg_err = wrap_pi(self.psi_t - tel["psi"])
        within = self._within_tol(alt_err, spd_err, hdg_err)
        # Успех = удержание допуска (success_hold_steps), а не попадание в него на 960-м шаге
        ok = self._track_hold(within) & truncated
        # Симметрия терминальных исходов: успех (все допуски удержаны) = +w_success_bonus,
        # авария = -terminal_penalty. Раньше успех не оплачивался вообще.
        success_bonus = c.w_success_bonus * ok.to(torch.float32)
        term_pen = -c.terminal_penalty * terminated.to(torch.float32)
        reward = reward + success_bonus + term_pen
        self.ep_return.add_(reward)
        self.prev_action.copy_(self._g_act)

        if c.log_reward_terms and self.reward_terms:
            self.reward_terms["success"] = success_bonus
            zero = torch.zeros_like(term_pen)
            self._ep_term_means.copy_(
                torch.stack([self.reward_terms.get(k, zero) for k in REWARD_TERM_KEYS[:-1]] + [term_pen]).mean(dim=-1)
            )
            self.reward_terms["terminal_penalty"] = term_pen

        obs_pre = self._compute_observation(tel, noise=no_pre)
        done = terminated | truncated
        self._ep_final_obs.copy_(obs_pre)
        self._ep_rew.copy_(reward)
        self._ep_term.copy_(terminated)
        self._ep_trunc.copy_(truncated)
        self._ep_done.copy_(done)

        self._ep_ret.copy_(self.ep_return)
        self._ep_len.copy_(self.step_count)
        self._ep_ok.copy_(ok.to(torch.float32))
        self._ep_stage.copy_(self.stage_id)
        self._ep_alt.copy_(alt_err.abs())
        self._ep_spd.copy_(spd_err.abs())
        self._ep_hdg.copy_(hdg_err.abs() / DEG)

        # Безветвящийся in-place сброс по маске `done` (ноль CPU-ветвлений и ноль повторного шума у живых сред)
        self._reset_masked(done, self._g_unif[:ENV_UNIF_ROWS], self._g_unif[ENV_UNIF_ROWS:], n_turb, n_bias)
        obs_post = self._compute_observation(self.dyn.telemetry(), noise=no_post)
        self._ep_obs.copy_(torch.where(done.unsqueeze(-1), obs_post, obs_pre))

    @torch.no_grad()
    def _ensure_cuda_graph(self, preserve_state: bool = True) -> None:
        sig = self._graph_sig()
        if self._cuda_graph is not None and sig == self._captured_sig:
            return
        # При перехвате графа сохраняем и возвращаем состояние текущих сред, чтобы прогрев не исказил эпизод
        saved = None
        if preserve_state:
            saved = {
                "state": self.dyn.state.clone(), "act": self.dyn.act.clone(), "tau": self.dyn.tau.clone(),
                "wm": self.dyn.wind_mean.clone(), "wt": self.dyn.wind_turb.clone(),
                "gs": self.dyn.gust_sigma.clone(), "div": self.dyn.diverged.clone(),
                "prm": {k: v.clone() for k, v in self.dyn.prm.items()},
                "h_t": self.h_t.clone(), "v_t": self.v_t.clone(), "psi_t": self.psi_t.clone(),
                "m_alt": self.m_alt.clone(), "m_spd": self.m_spd.clone(), "m_hdg": self.m_hdg.clone(),
                "stage_id": self.stage_id.clone(), "step_count": self.step_count.clone(),
                "ep_return": self.ep_return.clone(), "prev_action": self.prev_action.clone(),
                "prev_err": self.prev_err.clone(), "prev_hdg_err": self._prev_hdg_err.clone(),
                "bias": self.bias.clone(), "ok_streak": self._ok_streak.clone(),
            }
            if self._delay_max > 0:
                saved["act_hist"] = self._act_hist.clone()
                saved["act_delay"] = self._act_delay.clone()

        # Обновляем кэш весов _track_w до захвата графа, чтобы не переаллоцировать внутри захвата
        w_vals = (self.cfg.w_alt, self.cfg.w_spd, self.cfg.w_hdg)
        self._track_w_vals = w_vals
        self._track_w = torch.tensor(w_vals, device=self.device, dtype=torch.float32)

        self._g_unif.zero_()
        self._g_norm.zero_()
        cap_stream = torch.cuda.Stream(device=self.device)
        cap_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(cap_stream):
            for _ in range(3):
                self._step_graph_body()
        torch.cuda.current_stream(self.device).wait_stream(cap_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._step_graph_body()
        self._cuda_graph = graph
        self._captured_sig = sig

        if saved is not None:
            self.dyn.state.copy_(saved["state"]); self.dyn.act.copy_(saved["act"]); self.dyn.tau.copy_(saved["tau"])
            self.dyn.wind_mean.copy_(saved["wm"]); self.dyn.wind_turb.copy_(saved["wt"])
            self.dyn.gust_sigma.copy_(saved["gs"]); self.dyn.diverged.copy_(saved["div"])
            for k, v in saved["prm"].items():
                self.dyn.prm[k].copy_(v)
            self.h_t.copy_(saved["h_t"]); self.v_t.copy_(saved["v_t"]); self.psi_t.copy_(saved["psi_t"])
            self.m_alt.copy_(saved["m_alt"]); self.m_spd.copy_(saved["m_spd"]); self.m_hdg.copy_(saved["m_hdg"])
            self.stage_id.copy_(saved["stage_id"]); self.step_count.copy_(saved["step_count"])
            self.ep_return.copy_(saved["ep_return"]); self.prev_action.copy_(saved["prev_action"])
            self.prev_err.copy_(saved["prev_err"]); self._prev_hdg_err.copy_(saved["prev_hdg_err"])
            self.bias.copy_(saved["bias"])
            if self._delay_max > 0:
                self._act_hist.copy_(saved["act_hist"])
                self._act_delay.copy_(saved["act_delay"])

    @torch.no_grad()
    def step(self, actions):
        a = torch.as_tensor(actions, dtype=torch.float32, device=self.device).clamp(-1.0, 1.0)
        c = self.cfg
        # Резидуальный трим по скорости: применяется ДО буфера задержки (физически это
        # часть автопилота, а не сети). Клонируем, потому что `as_tensor` возвращает тот же
        # тензор, а `a` уходит в историю задержки.
        if c.spd_trim_kp or c.beta_trim_k:
            tel = self.dyn.telemetry()
            a = a.clone()
            if c.spd_trim_kp:
                d_v = (tel["ias"] - self.v_t) * self.m_spd
                a[:, A_THR] = (a[:, A_THR] - c.spd_trim_kp * d_v).clamp(-1.0, 1.0)
            if c.beta_trim_k:
                a[:, A_RUD] = (a[:, A_RUD] - c.beta_trim_k * tel["beta"]).clamp(-1.0, 1.0)
        if self._delay_max > 0:
            slots = self._delay_max + 1
            self._hist_ptr = (self._hist_ptr + 1) % slots
            self._act_hist[:, self._hist_ptr, :] = a
            read_idx = (self._hist_ptr - self._act_delay) % slots
            a_exec = self._act_hist[self._env_ar, read_idx]
        else:
            a_exec = a

        if self._use_cuda_graph:
            self._sync_curriculum_tensors()
            self._ensure_cuda_graph(preserve_state=True)
            assert self._cuda_graph is not None
            self._g_act.copy_(a)
            self._g_act_exec.copy_(a_exec)
            self._g_unif.uniform_(generator=self.dyn.gen)
            self._g_norm.normal_(generator=self.dyn.gen)
            self._cuda_graph.replay()

            # В deferred-режиме PPO сразу копирует эти буферы в rollout и не
            # вызывает следующий env.step до копирования. Возвращаем их без
            # clone: на каждом шаге экономим 6 аллокаций/копий на GPU.
            if self.defer_episode_info:
                obs, reward = self._ep_obs, self._ep_rew
                terminated, truncated = self._ep_term, self._ep_trunc
                final_obs, done = self._ep_final_obs, self._ep_done
            else:
                obs = self._ep_obs.clone()
                reward = self._ep_rew.clone()
                terminated = self._ep_term.clone()
                truncated = self._ep_trunc.clone()
                final_obs = self._ep_final_obs.clone()
                done = self._ep_done.clone()
            rt_dict = (
                dict(zip(REWARD_TERM_KEYS, self._ep_term_means.clone().unbind(0)))
                if c.log_reward_terms else {}
            )
            info: Dict[str, Any] = {
                "final_observation": final_obs,
                "done": done,
                "time_limit": truncated,
                "reward_terms": rt_dict,
            }
            if self.defer_episode_info:
                info["episode_buffers"] = (
                    self._ep_ret, self._ep_len, self._ep_ok, self._ep_stage,
                    self._ep_alt, self._ep_spd, self._ep_hdg,
                )
            elif bool(done.any()):
                ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
                info["episode_ids"] = ids
                info["episode_return"] = self._ep_ret[ids].clone()
                info["episode_length"] = self._ep_len[ids].clone()
                info["episode_success"] = self._ep_ok[ids].clone()
                info["episode_stage"] = self._ep_stage[ids].clone()
                info["episode_alt_err"] = self._ep_alt[ids].clone()
                info["episode_spd_err"] = self._ep_spd[ids].clone()
                info["episode_hdg_err_deg"] = self._ep_hdg[ids].clone()
            else:
                info["episode_ids"] = self._empty_l
                for k in ("episode_return", "episode_success", "episode_alt_err", "episode_spd_err", "episode_hdg_err_deg"):
                    info[k] = self._empty_f
                info["episode_length"] = self._empty_l
                info["episode_stage"] = self._empty_l
            return obs, reward, terminated, truncated, info

        terminated: Optional[torch.Tensor] = None
        tel = None
        for _ in range(max(1, c.decimation)):
            self.dyn.step(a_exec)
            tel = self.dyn.telemetry()
            term_step = self._check_termination(tel)
            terminated = term_step if terminated is None else (terminated | term_step)
        assert terminated is not None and tel is not None
        self.step_count += 1

        reward = self._compute_reward(tel, a)
        truncated = (self.step_count >= c.max_episode_steps) & ~terminated
        alt_err_all = tel["h"] - self.h_t
        spd_err_all = tel["ias"] - self.v_t
        hdg_err_all = wrap_pi(self.psi_t - tel["psi"])
        ok_all = self._track_hold(self._within_tol(alt_err_all, spd_err_all, hdg_err_all)) & truncated
        success_bonus = c.w_success_bonus * ok_all.to(torch.float32)
        term_pen = -c.terminal_penalty * terminated.to(torch.float32)
        reward = reward + success_bonus + term_pen
        if c.log_reward_terms and self.reward_terms:
            self.reward_terms["success"] = success_bonus
            self.reward_terms["terminal_penalty"] = term_pen
        self.ep_return += reward
        self.prev_action.copy_(a)

        obs = self._compute_observation(tel)
        done = terminated | truncated
        info: Dict[str, Any] = {
            "final_observation": obs,
            "done": done,
            "time_limit": truncated,
            "reward_terms": {k: v.mean() for k, v in self.reward_terms.items()} if self.reward_terms else {},
        }

        if bool(done.any()):
            ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
            ok = ok_all[ids]
            info["episode_ids"] = ids
            info["episode_return"] = self.ep_return[ids].clone()
            info["episode_length"] = self.step_count[ids].clone()
            info["episode_success"] = ok.to(torch.float32)
            info["episode_stage"] = self.stage_id[ids].clone()
            info["episode_alt_err"] = alt_err_all[ids].abs()
            info["episode_spd_err"] = spd_err_all[ids].abs()
            info["episode_hdg_err_deg"] = hdg_err_all[ids].abs() / DEG
            self._reset_idx(ids)
            obs = obs.clone()
            obs[ids] = self._compute_observation(self.dyn.telemetry(ids), ids=ids)
        else:
            info["episode_ids"] = self._empty_l
            for k in ("episode_return", "episode_success", "episode_alt_err", "episode_spd_err", "episode_hdg_err_deg"):
                info[k] = self._empty_f
            info["episode_length"] = self._empty_l
            info["episode_stage"] = self._empty_l

        return obs, reward, terminated, truncated, info

    def close(self, **kwargs) -> None:
        self.closed = True

    # Внутренние расчёты наблюдений, наград и сброса
    def _compute_observation(
        self,
        tel: Dict[str, torch.Tensor],
        ids: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        raw = torch.stack([tel[k] for k in SENSOR_KEYS], dim=-1)
        bias = self.bias if ids is None else self.bias[ids]
        eps = self.dyn.randn(raw.shape) if noise is None else noise
        mult = self._noise_mult if ids is None else self._noise_mult[ids]
        noisy = raw + eps * (self.noise_std * self.cfg.noise_scale * mult.unsqueeze(-1)) + bias
        h, ias, vz, phi, theta, p, q, r, beta, psi = noisy.unbind(-1)
        if ids is None:
            h_t, v_t, psi_t = self.h_t, self.v_t, self.psi_t
            m_alt, m_spd, m_hdg = self.m_alt, self.m_spd, self.m_hdg
            ctrl = self.dyn.current_action()
        else:
            h_t, v_t, psi_t = self.h_t[ids], self.v_t[ids], self.psi_t[ids]
            m_alt, m_spd, m_hdg = self.m_alt[ids], self.m_spd[ids], self.m_hdg[ids]
            ctrl = self.dyn.current_action(ids)
        return build_goal_observation(
            h, ias, vz, phi, theta, p, q, r, beta, psi,
            h_t, v_t, psi_t, m_alt, m_spd, m_hdg, ctrl,
        )

    def _bounded_errors(self, h, ias, psi, ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Тензор [N, 3] pseudo-Huber от нормированных ошибок высоты, скорости и курса."""
        if ids is None:
            h_t, v_t, psi_t = self.h_t, self.v_t, self.psi_t
            m_alt, m_spd, m_hdg = self.m_alt, self.m_spd, self.m_hdg
        else:
            h_t, v_t, psi_t = self.h_t[ids], self.v_t[ids], self.psi_t[ids]
            m_alt, m_spd, m_hdg = self.m_alt[ids], self.m_spd[ids], self.m_hdg[ids]
        c = self.cfg
        return torch.stack(
            [
                _pseudo_huber((h - h_t) / c.err_alt_m) * m_alt,
                _pseudo_huber((ias - v_t) / c.err_spd_ms) * m_spd,
                _pseudo_huber(wrap_pi(psi_t - psi) / c.err_hdg_rad) * m_hdg,
            ],
            dim=-1,
        )

    def _within_tol(self, alt_err: torch.Tensor, spd_err: torch.Tensor,
                    hdg_err: torch.Tensor) -> torch.Tensor:
        """Bool [n]: все активные оси внутри допуска успеха.

        Допуск зависит от этапа (`_tol_scale`): на этапах 6-7 он жёстче (0.8 / 0.65), поэтому
        «тот же манёвр, но точнее» — реально новый навык, а не копия stage 5. Только тензорные
        операции: функция вызывается внутри CUDA-графа.
        """
        c = self.cfg
        tol = self._tol_scale
        return (
            ((alt_err.abs() < c.tol_alt * tol) | (self.m_alt < 0.5))
            & ((spd_err.abs() < c.tol_spd * tol) | (self.m_spd < 0.5))
            & ((hdg_err.abs() < c.tol_hdg_deg * DEG * tol) | (self.m_hdg < 0.5))
        )

    def _track_hold(self, within: torch.Tensor) -> torch.Tensor:
        """Копит счётчик удержания допуска; возвращает «допуск удержан `success_hold_steps` шагов».

        Успех раньше требовал попадания в допуск именно на шаге усечения (960-й): агент
        «пролетал» через коридор и формально проваливал эпизод, а провал на 1 шаг и на
        100 шагов оплачивался одинаково. Теперь успех — это стабильное удержание, что
        заодно бьёт по PIO (болтанка вокруг цели счётчик обнуляет).
        Только in-place операции: функция вызывается внутри CUDA-графа.
        """
        k = max(1, int(self.cfg.success_hold_steps))
        self._ok_streak.add_(1).mul_(within.to(self._ok_streak.dtype)).clamp_(max=k)
        return self._ok_streak >= k

    def _goal_budget(self, d_alt: torch.Tensor, d_spd: torch.Tensor, d_hdg: torch.Tensor,
                     h0: torch.Tensor, v0: torch.Tensor, mass: torch.Tensor):
        """Возвращает `(t_need, t_avail, e_need, e_avail)` для манёвра (СИ).

        Единая точка правды о выполнимости: её используют `_clip_goal_energy` и
        `scripts/audit_goals.py`, поэтому аудит не может «разойтись» с тренировкой.
        """
        c = self.cfg
        t_avail = float(c.max_episode_steps) * float(self.dt) * float(c.goal_time_budget)
        sigma = self.dyn.sigma_from_alt(h0).clamp_min(1e-3)
        sqrt_s = sigma.sqrt()
        v_tas = v0 / sqrt_s
        v_tas_new = (v0 + d_spd) / sqrt_s
        # Избыточная мощность на текущей и на целевой скорости; для энергобюджета берём среднее
        # (мощность падает по мере разгона), для скороподъёмности — текущую скорость.
        ps = (c.ps_a0 + c.ps_a1 * (v0 - 55.0) + c.ps_a2 * (v0 - 55.0) ** 2) * 1000.0 * (sigma / c.ps_sigma_ref)
        v_ref = (v0 + d_spd).clamp(30.0, 65.0)
        ps_t = (c.ps_a0 + c.ps_a1 * (v_ref - 55.0) + c.ps_a2 * (v_ref - 55.0) ** 2) * 1000.0 * (sigma / c.ps_sigma_ref)
        ps = ps.clamp_min(0.0)                                        # Вт, на v0
        ps_t = ps_t.clamp_min(0.0)                                    # Вт, на целевой скорости
        ps_mean = 0.5 * (ps + ps_t)
        roc = ps / (mass * G).clamp_min(1.0)                          # м/с
        omega = (G * math.tan(float(c.goal_turn_bank_deg) * DEG)) / v_tas.clamp_min(1.0)  # рад/с
        d_ke = 0.5 * mass * (v_tas_new * v_tas_new - v_tas * v_tas)   # Дж, может быть < 0
        t_alt = torch.where(d_alt > 0.0, d_alt / roc.clamp_min(0.05),
                            (-d_alt) / float(c.goal_descent_rate))
        # Разгон считаем по энергии: ΔKE / Ps_mean. Через ΔV/a было бы неверно — ускорение
        # падает по мере роста скорости, и интеграл даёт заметно меньшее время.
        t_spd = d_ke.clamp_min(0.0) / ps_mean.clamp_min(1.0)
        t_turn = d_hdg.abs() / omega.clamp_min(1e-3)
        t_need = (t_alt + t_spd + t_turn).clamp_min(1e-3)
        e_turn = float(c.goal_turn_energy_kj) * 1000.0 * (d_hdg.abs() / (0.5 * math.pi))
        e_need = mass * G * d_alt + d_ke + e_turn
        return t_need, t_avail, e_need, ps_mean * t_avail

    def _clip_goal_energy(self, d_alt: torch.Tensor, d_spd: torch.Tensor, d_hdg: torch.Tensor,
                          h0: torch.Tensor, v0: torch.Tensor, mass: torch.Tensor):
        """Пропорционально уменьшает (Δh, Δv, Δψ), если манёвр не по силам за эпизод.

        Два независимых ограничения, берётся более строгое:
          * энергия:  m·g·Δh + ½m·(ΔV_tas²) + E_turn(Δψ)  ≤  Ps(V)·T_avail
          * время:    t_climb + t_accel + t_turn          ≤  T_avail

        `Ps(V)` — избыточная мощность C172 на полном газу (квадратичная аппроксимация замера
        `scripts/audit_goals.py`, масштабируется по плотности). Раньше бюджет считался как
        «1150 кДж» без разворота и без проверки времени, поэтому цели вида «+60 м и +5 м/с
        за 38 с на 55…65 м/с» ставились как выполнимые, хотя ROC(60 м/с) = 0.8 м/с, то есть
        один только набор занимает 75 с. Замер: на каждом прогоне s5 упирался в `|ΔV|`
        5…7 м/с при допуске 3, а `--advance-success 0.8` был недостижим арифметически.

        Масштабируются все три дельты сразу, чтобы форма манёвра сохранилась.
        """
        if float(self.cfg.goal_energy_cap_kj) <= 0.0:
            return d_alt, d_spd, d_hdg
        t_need, t_avail, e_need, e_avail = self._goal_budget(d_alt, d_spd, d_hdg, h0, v0, mass)
        scale = torch.minimum(torch.ones_like(t_need),
                              torch.minimum(t_avail / t_need, e_avail / e_need.clamp_min(1.0)))
        return d_alt * scale, d_spd * scale, d_hdg * scale

    def _compute_reward(self, tel: Dict[str, torch.Tensor], action: torch.Tensor) -> torch.Tensor:
        """Вычисляет награду с учётом активных манёвров (при развороте/наборе не душим крен/тангаж до порога)."""
        c = self.cfg
        alt_err = tel["h"] - self.h_t
        spd_err = tel["ias"] - self.v_t
        hdg_err = wrap_pi(self.psi_t - tel["psi"])
        phi, theta, beta = tel["phi"], tel["theta"], tel["beta"]
        p, q, r = tel["p"], tel["q"], tel["r"]
        d_act = action - self.prev_action
        thr01 = (0.5 * (action[:, 3] + 1.0)).clamp(0.0, 1.0)

        cur_err = self._bounded_errors(tel["h"], tel["ias"], tel["psi"])
        w_vals = (c.w_alt, c.w_spd, c.w_hdg)
        if w_vals != self._track_w_vals:
            self._track_w_vals = w_vals
            self._track_w = torch.tensor(w_vals, device=self.device, dtype=torch.float32)
        track = -(cur_err * self._track_w).sum(dim=-1)
        # Потенциальное shaping: r += w_progress * (Φ(s) - γΦ(s')). Без γ член не сходится
        # к ограниченному итогу на длинном эпизоде и «фармится» колебаниями ошибки.
        progress = (c.w_progress * (self.prev_err - c.gamma * cur_err).sum(dim=-1)).clamp(0.0, 1.0)
        self.prev_err.copy_(cur_err)
        within = self._within_tol(alt_err, spd_err, hdg_err).to(torch.float32)
        # Эпизоды прошлых этапов (replay в миксе) платят за «сидение в допуске» меньше: иначе
        # лёгкие эпизоды батча стабильно платят goal_bonus/hold и перебивают текущий этап,
        # и политика скатывается в «лететь ровно» (наблюдалось: s1..s4 держатся, s5 падает).
        # stage_id == 0 — сценарный/eval-сброс, он считается «текущим».
        stage_w = torch.where((self.stage_id > 0) & (self.stage_id < self._stage_t),
                              c.past_stage_reward, 1.0)
        goal_bonus = c.w_goal_bonus * within * stage_w
        # Плотная близость к цели: положительна при ЛЮБОЙ ошибке, максимум w_prox в нуле.
        # Форма Коши 1/(1+(e/s)^2), а не гауссиана: у неё «тяжёлый хвост», поэтому градиент
        # «подойти к цели» жив и в 60..70 м от неё (там, где политика реально летает).
        prox = c.w_prox * (
            self.m_alt / (1.0 + (alt_err / c.prox_alt_m) ** 2)
            + self.m_spd / (1.0 + (spd_err / c.prox_spd_ms) ** 2)
            + self.m_hdg / (1.0 + (hdg_err / (c.prox_hdg_deg * DEG)) ** 2)
        ) / (self.m_alt + self.m_spd + self.m_hdg).clamp_min(1.0)

        # Энергичный крен разрешаем только при реально большой ошибке курса;
        # у цели (ошибка < 15°) остаётся узкий коридор и штраф за тряску.
        turn_need = self.m_hdg * (hdg_err.abs() / (60.0 * DEG)).clamp(0.0, 1.0)
        climb_need = self.m_alt * (alt_err.abs() / 100.0).clamp(0.0, 1.0)
        # При выключенной оси высоты (m_alt == 0) отключаем и целевую vz, и штраф vz_pen (pitch всё равно ограничен)
        vz_target = (-alt_err / 20.0).clamp(-4.5, 3.0) * self.m_alt
        vz_pen = -c.w_vz * ((tel["vz"] - vz_target) / 5.0) ** 2 * self.m_alt
        phi_lim = (c.bank_free_deg + c.bank_turn_extra_deg * turn_need) * DEG
        th_lim = (c.pitch_free_deg + c.pitch_climb_extra_deg * climb_need) * DEG
        bank = -(c.w_phi * phi * phi * (1.0 - turn_need) + c.w_bank_excess * (phi.abs() - phi_lim).clamp_min(0.0) ** 2)
        pitch = -(c.w_theta * theta * theta * (1.0 - climb_need) + c.w_pitch_excess * (theta.abs() - th_lim).clamp_min(0.0) ** 2)
        rates = -(c.w_rates * (p * p + q * q + r * r)
                  + c.w_rate_excess * ((p.abs() - 0.6).clamp_min(0.0) ** 2 + (q.abs() - 0.4).clamp_min(0.0) ** 2
                                       + (r.abs() - 0.3).clamp_min(0.0) ** 2))
        # Явный штраф за раскачку по крену: PIO в X-Plane начинается именно с p².
        roll_rate = -c.w_roll_rate * p * p
        sideslip = -c.w_beta * beta * beta
        smooth = -c.w_smooth * (d_act * d_act).sum(dim=-1)
        # Отдельно душим руль направления и кросс-контроль (элерон против руля):
        # именно эта стратегия в X-Plane даёт скольжение и вялый/раскаченный разворот.
        rudder = -c.w_rud * action[:, A_RUD] ** 2
        cross = -c.w_cross * (-action[:, A_AIL] * action[:, A_RUD]).clamp_min(0.0)
        hdg_overshoot = -c.w_hdg_overshoot * (-self._prev_hdg_err * hdg_err).clamp_min(0.0) * self.m_hdg
        near = (
            ((alt_err.abs() < 30.0) | (self.m_alt < 0.5))
            & ((spd_err.abs() < 2.0) | (self.m_spd < 0.5))
            & ((hdg_err.abs() < 15.0 * DEG) | (self.m_hdg < 0.5))
        ).to(torch.float32)
        precision = -c.w_precision * near * (
            (d_act * d_act).sum(dim=-1) + action[:, A_RUD] ** 2 + beta * beta + 0.1 * phi * phi
        )
        band = ((tel["ias"] - 55.0).abs() - 12.0).clamp_min(0.0) / 10.0
        speed_band = -c.w_speed_band * band * band * (1.0 - self.m_spd)
        # Точное удержание: гауссовы бонусы за малые ошибки высоты (15 м) и скорости (2 м/с).
        hold = c.w_hold * 0.5 * (
            torch.exp(-(alt_err / 15.0) ** 2) * self.m_alt
            + torch.exp(-(spd_err / 2.0) ** 2) * self.m_spd
        ) * stage_w
        # Газ без провала тяги: при дефиците скорости открытый газ поощряется,
        # прикрытый ниже thrust_floor — штрафуется. На избытке скорости член равен нулю.
        speed_deficit = ((self.v_t - tel["ias"]) / 5.0).clamp(0.0, 1.0) * self.m_spd
        thrust = c.w_thrust_hold * (
            thr01 * speed_deficit - speed_deficit * (c.thrust_floor - thr01).clamp_min(0.0) ** 2
        )
        speed_surplus = ((tel["ias"] - self.v_t) / 5.0).clamp(0.0, 1.0) * self.m_spd
        thrust_excess = -c.w_thrust_excess * thr01 * speed_surplus
        survive = torch.full_like(track, c.survival_bonus)

        pos_part = survive + prox + progress + goal_bonus + hold + thrust.clamp_min(0.0)
        # Per-term clamp + общий пол. Градиент каждого штрафа 1:1 вплоть до своего потолка
        # (shaping снова работает), а пол `neg_cap` держит дисконтированную цену «просто жить»
        # neg_cap/(1-gamma) заведомо ниже terminal_penalty: жить всегда выгоднее, чем разбиться.
        neg_part = (
            _cap(track, c.cap_track) + _cap(bank, c.cap_bank) + _cap(pitch, c.cap_pitch)
            + _cap(rates, c.cap_rates) + _cap(roll_rate, c.cap_roll_rate)
            + _cap(sideslip, c.cap_beta) + _cap(smooth, c.cap_smooth)
            + _cap(speed_band, c.cap_speed_band) + _cap(vz_pen, c.cap_vz)
            + _cap(thrust.clamp_max(0.0), c.cap_thrust)
            + _cap(rudder, c.cap_rud) + _cap(cross, c.cap_cross)
            + _cap(hdg_overshoot, c.cap_hdg_overshoot) + _cap(precision, c.cap_precision)
            + _cap(thrust_excess, c.cap_thrust_excess)
        ).clamp_min(-c.neg_cap / c.neg_scale) * c.neg_scale
        total = pos_part + neg_part
        if c.log_reward_terms:
            self.reward_terms = {
                "survive": survive, "track": track, "progress": progress, "goal_bonus": goal_bonus,
                "prox": prox, "bank": bank, "pitch": pitch, "rates": rates, "roll_rate": roll_rate,
                "sideslip": sideslip, "smooth": smooth, "speed_band": speed_band, "vz_pen": vz_pen,
                "hold": hold, "thrust": thrust, "rudder": rudder, "cross": cross,
                "hdg_overshoot": hdg_overshoot, "precision": precision, "thrust_excess": thrust_excess,
                # Диагностика: |beta|, |p| и величина кросс-контроля (нулевой вклад в награду).
                "abs_beta": beta.abs(), "abs_p": p.abs(),
                "cross_ctrl": (-action[:, A_AIL] * action[:, A_RUD]).clamp_min(0.0),
            }
        else:
            self.reward_terms = {}
        self._prev_hdg_err.copy_(hdg_err)
        return total

    def _check_termination(self, tel: Dict[str, torch.Tensor]) -> torch.Tensor:
        c = self.cfg
        return (
            (tel["h"] < c.crash_altitude)
            | (tel["phi"].abs() > c.max_roll_deg * DEG)
            | (tel["theta"].abs() > c.max_pitch_deg * DEG)
            | (tel["ias"] < c.stall_airspeed)
            | (tel["ias"] > c.overspeed_airspeed)
            | tel["diverged"]
        )

    def _sample_stages(self, n: int) -> torch.Tensor:
        cur = self.stage
        if cur <= 1:
            return torch.ones(n, device=self.device, dtype=torch.long)
        earlier = (self.dyn.uniform((n,), 0.0, 1.0) * cur).floor().long().clamp(max=cur - 1) + 1
        use_cur = self.dyn.uniform((n,), 0.0, 1.0) < self.mix_current
        return torch.where(use_cur, torch.full_like(earlier, cur), earlier)

    def _sample_delta(self, max_abs: torch.Tensor, p_change: torch.Tensor) -> torch.Tensor:
        n = max_abs.shape[0]
        change = self.dyn.uniform((n,), 0.0, 1.0) < p_change
        mag = self.dyn.uniform((n,), 0.2, 1.0) * max_abs
        sign = torch.where(self.dyn.uniform((n,), 0.0, 1.0) < 0.5, -1.0, 1.0)
        return torch.where(change, sign * mag, torch.zeros_like(mag))

    def _rotate_velocity(self, u, v, w, phi_old, theta_old, psi, phi_new, theta_new):
        """Переводит вектор скорости в новую ориентацию, сохраняя инерциальную скорость.

        Нельзя просто менять phi/theta, оставляя u/v/w: при крене 60° это даёт
        нефизичный vz ~ -50 м/с и забивает reward-сигнал.
        """
        so, co = torch.sin(phi_old), torch.cos(phi_old)
        st, ct = torch.sin(theta_old), torch.cos(theta_old)
        sp, cp = torch.sin(psi), torch.cos(psi)
        north = ct * cp * u + (so * st * cp - co * sp) * v + (co * st * cp + so * sp) * w
        east = ct * sp * u + (so * st * sp + co * cp) * v + (co * st * sp - so * cp) * w
        down = -st * u + so * ct * v + co * ct * w
        trig_new = self.dyn._trig(phi_new, theta_new, psi)
        return self.dyn._ned_to_body(torch.stack([north, east, down], dim=-1), trig_new)

    @torch.no_grad()
    def _apply_hard_spawn_mask(self, mask: torch.Tensor, bank: torch.Tensor, pitch: torch.Tensor) -> None:
        """Накладывает сложное начальное положение на выбранные среды (CUDAGraph-safe)."""
        s = self.dyn.state
        phi_old, theta_old = s[:, I_PHI], s[:, I_THETA]
        phi = torch.where(mask, (phi_old + bank).clamp(-60.0 * DEG, 60.0 * DEG), phi_old)
        theta = torch.where(mask, (theta_old + pitch).clamp(-45.0 * DEG, 45.0 * DEG), theta_old)
        bu, bv, bw = self._rotate_velocity(s[:, I_U], s[:, I_V], s[:, I_W],
                                           phi_old, theta_old, s[:, I_PSI], phi, theta)
        s[:, I_PHI].copy_(phi)
        s[:, I_THETA].copy_(theta)
        s[:, I_U].copy_(torch.where(mask, bu, s[:, I_U]))
        s[:, I_V].copy_(torch.where(mask, bv, s[:, I_V]))
        s[:, I_W].copy_(torch.where(mask, bw, s[:, I_W]))

    @torch.no_grad()
    def _apply_hard_spawn_ids(self, ids: torch.Tensor, mask: torch.Tensor,
                              bank: torch.Tensor, pitch: torch.Tensor) -> None:
        """То же для sparse-reset без CUDAGraph."""
        phi_old = self.dyn.state[ids, I_PHI]
        theta_old = self.dyn.state[ids, I_THETA]
        phi = torch.where(mask, (phi_old + bank).clamp(-60.0 * DEG, 60.0 * DEG), phi_old)
        theta = torch.where(mask, (theta_old + pitch).clamp(-45.0 * DEG, 45.0 * DEG), theta_old)
        bu, bv, bw = self._rotate_velocity(
            self.dyn.state[ids, I_U], self.dyn.state[ids, I_V], self.dyn.state[ids, I_W],
            phi_old, theta_old, self.dyn.state[ids, I_PSI], phi, theta)
        self.dyn.state[ids, I_PHI] = phi
        self.dyn.state[ids, I_THETA] = theta
        self.dyn.state[ids, I_U] = torch.where(mask, bu, self.dyn.state[ids, I_U])
        self.dyn.state[ids, I_V] = torch.where(mask, bv, self.dyn.state[ids, I_V])
        self.dyn.state[ids, I_W] = torch.where(mask, bw, self.dyn.state[ids, I_W])

    @torch.no_grad()
    def _reset_masked(
        self,
        mask: torch.Tensor,
        env_unif_19: torch.Tensor,
        dyn_unif_28: torch.Tensor,
        turb_noise: torch.Tensor,
        bias_noise: torch.Tensor,
    ) -> None:
        """Безветвящийся in-place сброс по маске `mask` [N] (совместим с CUDAGraph)."""
        c, dyn = self.cfg, self.dyn
        cur_f = self._stage_t.to(torch.float32)
        earlier = torch.minimum((env_unif_19[0] * cur_f).floor().long() + 1, self._stage_t)
        use_cur = env_unif_19[1] < self._mix_t
        stage = torch.where(
            self._stage_t <= 1,
            torch.ones_like(earlier),
            torch.where(use_cur, self._stage_t.expand_as(earlier), earlier),
        )
        tab = self.stage_tab[stage - 1]

        def sdelta(ui: int, max_abs: torch.Tensor, p_chg: torch.Tensor) -> torch.Tensor:
            chg = env_unif_19[ui] < p_chg
            mag = (0.2 + 0.8 * env_unif_19[ui + 1]) * max_abs
            sgn = torch.where(env_unif_19[ui + 2] < 0.5, -1.0, 1.0)
            return torch.where(chg, sgn * mag, torch.zeros_like(mag))

        d_alt = sdelta(2, tab[:, 0], tab[:, 3])
        d_spd = sdelta(5, tab[:, 1], tab[:, 3])
        d_hdg = sdelta(8, tab[:, 2], tab[:, 3]) * DEG
        inact = env_unif_19[11:14].t() < tab[:, 4:5]
        none_act = inact.all(dim=-1)
        inact0 = inact[:, 0] & ~none_act
        inact1, inact2 = inact[:, 1], inact[:, 2]

        h_start = c.start_alt_range[0] + (c.start_alt_range[1] - c.start_alt_range[0]) * env_unif_19[14]
        v_start = c.start_ias_range[0] + (c.start_ias_range[1] - c.start_ias_range[0]) * env_unif_19[15]
        if c.reset_mode == "trimmed":
            pert = self._zero_float_n
        elif c.reset_mode == "perturbed":
            pert = torch.ones_like(self._zero_float_n)
        else:
            pert_gen = (env_unif_19[16] < c.perturbed_fraction).to(torch.float32)
            s1_pert = (env_unif_19[17] >= c.stage1_trim_prob).to(torch.float32) * 0.35
            pert = torch.where(stage == 1, s1_pert, pert_gen)

        # Этап задаёт и уровень возмущений: DR/порывы масштабируются `_dr_tab[stage]`
        # (этапы 6-7 — «перенос в X-Plane»), поэтому сброс получает per-env dr_scale.
        dr_env = self._dr_tab[stage] * float(dyn.dr_scale)
        dyn.reset_masked(mask, h_center=h_start, ias_center=v_start, perturbed=pert,
                         unif_28=dyn_unif_28, turb_noise=turb_noise, dr_scale=dr_env)
        hard = ((env_unif_19[19] < c.hard_spawn_fraction) & (stage >= 3) & (pert > 0)) if c.hard_spawn_fraction > 0 else mask & False
        bank_hard = (env_unif_19[20] * 2.0 - 1.0) * c.hard_spawn_bank_deg * DEG
        pitch_hard = (env_unif_19[21] * 2.0 - 1.0) * c.hard_spawn_pitch_deg * DEG
        self._apply_hard_spawn_mask(hard, bank_hard, pitch_hard)
        tel = dyn.telemetry()
        h0, v0, psi0 = tel["h"], tel["ias"], tel["psi"]

        # Цель не должна требовать больше энергии/времени, чем самолёт успевает за эпизод
        d_alt, d_spd, d_hdg = self._clip_goal_energy(d_alt, d_spd, d_hdg, h0, v0,
                                                     dyn.ac.mass * dyn.prm["mass"])

        h_t_new = torch.where(inact0, h0, (h0 + d_alt).clamp(c.alt_limits[0], c.alt_limits[1]))
        v_t_new = torch.where(inact1, v0, (v0 + d_spd).clamp(c.spd_limits[0], c.spd_limits[1]))
        psi_t_new = torch.where(inact2, psi0, wrap_pi(psi0 + d_hdg))

        self.h_t.copy_(torch.where(mask, h_t_new, self.h_t))
        self.v_t.copy_(torch.where(mask, v_t_new, self.v_t))
        self.psi_t.copy_(torch.where(mask, psi_t_new, self.psi_t))
        self.m_alt.copy_(torch.where(mask, (~inact0).to(torch.float32), self.m_alt))
        self.m_spd.copy_(torch.where(mask, (~inact1).to(torch.float32), self.m_spd))
        self.m_hdg.copy_(torch.where(mask, (~inact2).to(torch.float32), self.m_hdg))
        self.stage_id.copy_(torch.where(mask, stage, self.stage_id))
        # Допуски успеха и уровень шума датчиков зависят от этапа (этапы 6-7 — точнее и шумнее).
        self._tol_scale.copy_(torch.where(mask, self._tol_tab[stage], self._tol_scale))
        self._noise_mult.copy_(torch.where(mask, self._noise_tab[stage], self._noise_mult))

        act_new = dyn.current_action()
        mask_2d = mask.unsqueeze(-1)
        self.prev_action.copy_(torch.where(mask_2d, act_new, self.prev_action))
        if self._delay_max > 0:
            hist_new = act_new.unsqueeze(1).expand(-1, self._delay_max + 1, -1)
            self._act_hist.copy_(torch.where(mask[:, None, None], hist_new, self._act_hist))
            delay_lo = max(0, min(int(c.action_delay_min), self._delay_max))
            delay_new = (delay_lo + env_unif_19[18] * float(self._delay_max - delay_lo + 1)).floor().long().clamp(max=self._delay_max)
            self._act_delay.copy_(torch.where(mask, delay_new, self._act_delay))
        err_new = self._bounded_errors(h0, v0, psi0)
        self.prev_err.copy_(torch.where(mask_2d, err_new, self.prev_err))
        self._prev_hdg_err.copy_(torch.where(mask, wrap_pi(self.psi_t - psi0), self._prev_hdg_err))
        self.step_count.copy_(torch.where(mask, self._zero_long_n, self.step_count))
        self._ok_streak.mul_((~mask).to(self._ok_streak.dtype))
        self.ep_return.copy_(torch.where(mask, self._zero_float_n, self.ep_return))
        bias_new = bias_noise * (c.bias_fraction * c.noise_scale) * self.noise_std * self._noise_mult.unsqueeze(-1)
        self.bias.copy_(torch.where(mask_2d, bias_new, self.bias))

    @torch.no_grad()
    def _reset_idx(self, ids: torch.Tensor, fixed=None, perturbed: Optional[bool] = None,
                   stage: Optional[Union[int, torch.Tensor]] = None) -> None:
        n = int(ids.numel())
        if n == 0:
            return
        self._sync_curriculum_tensors()
        c, dyn, dev = self.cfg, self.dyn, self.device

        if fixed is None:
            stage = self._sample_stages(n)
            tab = self.stage_tab[stage - 1]
            d_alt = self._sample_delta(tab[:, 0], tab[:, 3])
            d_spd = self._sample_delta(tab[:, 1], tab[:, 3])
            d_hdg = self._sample_delta(tab[:, 2], tab[:, 3]) * DEG
            inactive = dyn.uniform((n, 3), 0.0, 1.0) < tab[:, 4:5]
            none_active = inactive.all(dim=-1)
            inactive[:, 0] = inactive[:, 0] & ~none_active      # всегда оставляем хотя бы одну активную цель
            self.stage_id[ids] = stage
        else:
            alt_d, spd_d, hdg_d, active = fixed
            # Значения могут быть векторами [n]: так пакетная оценка задаёт разным блокам
            # сред разные сценарии и прогоняет их все за один векторный проход.
            d_alt = _as_vec(alt_d, n, dev)
            d_spd = _as_vec(spd_d, n, dev)
            d_hdg = _as_vec(hdg_d, n, dev, scale=DEG)
            inactive = _inactive_matrix(active, n, dev)
            # Номер этапа передаётся из eval: от него зависят допуски успеха, шум и DR,
            # то есть этапы 6-7 меряются по-настоящему строже, а не тем же набором, что s5.
            self.stage_id[ids] = 0 if stage is None else torch.as_tensor(stage, device=dev).expand(n).long()
        self._tol_scale[ids] = self._tol_tab[self.stage_id[ids]]
        self._noise_mult[ids] = self._noise_tab[self.stage_id[ids]]

        h_start = dyn.uniform((n,), c.start_alt_range[0], c.start_alt_range[1])
        v_start = dyn.uniform((n,), c.start_ias_range[0], c.start_ias_range[1])
        if perturbed is not None:
            pert = torch.full((n,), float(perturbed), device=dev)
        elif c.reset_mode == "trimmed":
            pert = torch.zeros(n, device=dev)
        elif c.reset_mode == "perturbed":
            pert = torch.ones(n, device=dev)
        else:
            pert = (dyn.uniform((n,), 0.0, 1.0) < c.perturbed_fraction).to(torch.float32)
            # Для Stage 1: с вероятностью stage1_trim_prob точный трим (0.0), иначе мягкое возмущение 0.35 (без CPU-sync)
            is_stage1 = self.stage_id[ids] == 1
            s1_trim = dyn.uniform((n,), 0.0, 1.0) < c.stage1_trim_prob
            s1_pert = (~s1_trim).to(torch.float32) * 0.35
            pert = torch.where(is_stage1, s1_pert, pert)

        dyn.reset(ids, h_center=h_start, ias_center=v_start, perturbed=pert,
                  dr_scale=self._dr_tab[self.stage_id[ids]] * float(dyn.dr_scale))
        if c.hard_spawn_fraction > 0:
            hard = (dyn.uniform((n,), 0.0, 1.0) < c.hard_spawn_fraction) & (self.stage_id[ids] >= 3) & (pert > 0)
            bank_hard = dyn.uniform((n,), -1.0, 1.0) * c.hard_spawn_bank_deg * DEG
            pitch_hard = dyn.uniform((n,), -1.0, 1.0) * c.hard_spawn_pitch_deg * DEG
            self._apply_hard_spawn_ids(ids, hard, bank_hard, pitch_hard)
        tel = dyn.telemetry(ids)
        h0, v0, psi0 = tel["h"], tel["ias"], tel["psi"]

        if fixed is None:
            # Сэмплированные цели ограничиваем бюджетом; сценарные (eval) — нет:
            # они зафиксированы в GOAL_SUITES и проверяются `scripts/audit_goals.py`.
            d_alt, d_spd, d_hdg = self._clip_goal_energy(d_alt, d_spd, d_hdg, h0, v0,
                                                         dyn.ac.mass * dyn.prm["mass"][ids])

        h_t = (h0 + d_alt).clamp(c.alt_limits[0], c.alt_limits[1])
        v_t = (v0 + d_spd).clamp(c.spd_limits[0], c.spd_limits[1])
        psi_t = wrap_pi(psi0 + d_hdg)
        self.h_t[ids] = torch.where(inactive[:, 0], h0, h_t)
        self.v_t[ids] = torch.where(inactive[:, 1], v0, v_t)
        self.psi_t[ids] = torch.where(inactive[:, 2], psi0, psi_t)
        self.m_alt[ids] = (~inactive[:, 0]).to(torch.float32)
        self.m_spd[ids] = (~inactive[:, 1]).to(torch.float32)
        self.m_hdg[ids] = (~inactive[:, 2]).to(torch.float32)

        self.prev_action[ids] = dyn.current_action(ids)
        if self._delay_max > 0:
            self._act_hist[ids] = self.prev_action[ids].unsqueeze(1).expand(-1, self._delay_max + 1, -1)
            if fixed is not None and not perturbed:
                # Сценарный (eval) сброс: по умолчанию 0 — как в прошлых замерах, но
                # `eval_action_delay` позволяет мерить политику в условиях задержки UDP.
                self._act_delay[ids] = min(max(0, int(c.eval_action_delay)), self._delay_max)
            else:
                delay_lo = max(0, min(int(c.action_delay_min), self._delay_max))
                self._act_delay[ids] = (
                    delay_lo + dyn.uniform((n,), 0.0, float(self._delay_max - delay_lo + 1)).floor().long()
                ).clamp(max=self._delay_max)
        self.prev_err[ids] = self._bounded_errors(h0, v0, psi0, ids=ids)
        self._prev_hdg_err[ids] = wrap_pi(self.psi_t[ids] - psi0)
        self.step_count[ids] = 0
        self._ok_streak[ids] = 0
        self.ep_return[ids] = 0.0
        self.bias[ids] = (dyn.randn((n, len(NOISE_STD))) * (c.bias_fraction * c.noise_scale)
                          * self.noise_std * self._noise_mult[ids].unsqueeze(-1))
