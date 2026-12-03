"""
dynamics.py
===========
Векторизованная 6-DoF динамика твёрдого тела (Cessna 172SP-подобная модель) на чистом PyTorch.

* Все величины — тензоры torch с ведущей размерностью `num_envs`, поэтому тысячи
  самолётов интегрируются параллельно на GPU.
* Уравнения движения над плоской Землёй в связанной системе координат, углы Эйлера,
  интегратор RK4 с шагом dt = 0.02 с (50 Гц).
* Апериодический лаг приводов первого порядка: u_eff(t) = u_eff(t-dt) + (u_cmd - u_eff(t-dt)) * dt / tau.
* Аэродинамика: подъёмная сила, сопротивление, боковая сила и моменты крена/тангажа/рыскания
  от alpha, beta, угловых скоростей и отклонений рулей, включая обратное рыскание элеронов
  (Cn_delta_a < 0) и простую модель сваливания.
* Domain randomization параметров самолёта, начальных условий, ветра и турбулентности (процесс ОУ).

Точки расширения для будущих этапов (взлёт / заход / посадка):
* В векторе состояния уже есть координаты north / east и курс psi — геометрию
  курсового/глиссадного луча (ILS) можно считать прямо в среде без правки этого файла.
* `reset()` принимает центры по высоте и скорости для каждой среды; модель контакта с ВПП
  можно добавить, переопределив `_derivs()` в наследнике.

Соглашения по осям и управлению:
Оси самолёта: x вперёд, y вправо, z вниз. Мировая СК NED; `h` — высота MSL (вверх +).
Нормализованное управление:
    elevator  +1 = кабрирование (руль высоты вверх)
    aileron   +1 = крен вправо
    rudder    +1 = нос вправо
    throttle   в [0, 1]
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

# Константы и раскладка векторов состояния / приводов
DEG: float = math.pi / 180.0
G: float = 9.80665          # м/с^2
RHO0: float = 1.225         # кг/м^3, плотность воздуха у земли по ISA
PI: float = math.pi

# Раскладка вектора состояния: [N, 12]
I_U, I_V, I_W = 0, 1, 2            # скорость в связанной СК относительно земли (м/с)
I_P, I_Q, I_R = 3, 4, 5            # угловые скорости (рад/с)
I_PHI, I_THETA, I_PSI = 6, 7, 8    # углы Эйлера (рад)
I_N, I_E, I_H = 9, 10, 11          # север (м), восток (м), высота MSL (м)
STATE_DIM: int = 12

# Раскладка вектора приводов: [N, 4]
A_ELEV, A_AIL, A_RUD, A_THR = 0, 1, 2, 3


@dataclass
class AircraftParams:
    """Номинальные параметры Cessna 172S Skyhawk SP (авионика G1000 — это приборы,
    аэродинамический планер тот же C172S). При переносе в X-Plane 11 под конкретную
    модель Cessna 172SP G1000 допуски компенсируются domain randomization рулей/тяги
    и масштабами --elev-scale/--ail-scale/--rud-scale в мосте.

    Сверка с Cessna 172S (POH):
      * MTOW 1157 кг, типичная полётная масса с пилотом и ~50% топливом ~1040 кг —
        здесь 1100 кг (ближе к верхней границе загрузки; DR рандомизирует +-10%);
      * площадь крыла 16.17 м^2 (174 кв.фут), размах 10.97 м (36 фут), САХ 1.49 м;
      * Lycoming IO-360-L2A 180 л.с. = 134 кВт, фикс. шаг винта;
      * Vs ~47-53 KIAS -> stall_airspeed в среде стоит 30 м/с (~58 KIAS) как запас;
      * углы рулей: elev +28/-23°, ail +20/-15°, rud +-16° (средние значения здесь).
    """

    # Масса, моменты инерции и геометрия крыла
    mass: float = 1100.0          # кг
    Ixx: float = 1350.0           # кг*м^2
    Iyy: float = 1920.0
    Izz: float = 2800.0
    S: float = 16.17              # площадь крыла, м^2
    b: float = 10.97              # размах крыла, м
    c: float = 1.494              # САХ, м

    # Подъёмная сила
    CL0: float = 0.307
    CLa: float = 4.41             # на рад
    CLde: float = 0.43            # на рад
    CLq: float = 3.9
    alpha_stall: float = 0.28     # рад (~16 град)

    # Лобовое сопротивление
    CD0: float = 0.031
    k_induced: float = 0.057      # 1 / (pi * e * AR)
    CDb2: float = 0.20            # индукция от скольжения beta^2
    CD_stall: float = 1.5         # прирост сопротивления за радиан превышения угла сваливания

    # Боковая сила
    CYb: float = -0.31
    CYdr: float = -0.187          # правый РН (+) -> отрицательная боковая сила
    CYp: float = -0.037
    CYr: float = 0.21

    # Момент крена
    Clb: float = -0.089
    Clp: float = -0.47
    Clr: float = 0.096
    Clda: float = 0.178           # правый элерон (+) -> крен вправо
    Cldr: float = -0.0147

    # Момент тангажа
    Cm0: float = 0.04
    Cma: float = -0.89
    Cmq: float = -12.4
    Cmde: float = 1.28            # РВ вверх (+) -> кабрирование

    # Момент рыскания
    Cnb: float = 0.065
    Cnp: float = -0.03
    Cnr: float = -0.099
    Cnda: float = -0.053          # обратное рыскание: правый элерон -> нос влево
    Cndr: float = 0.0657          # правый РН (+) -> нос вправо

    # Максимальные отклонения рулей (рад)
    max_elev: float = 25.0 * DEG
    max_ail: float = 17.5 * DEG       # +20 / -15 град у реального самолёта -> среднее 17.5
    max_rud: float = 16.0 * DEG

    # Силовая установка (винт фикс. шага + 180 л.с. Lycoming IO-360)
    P_max: float = 134_000.0      # Вт
    prop_eff: float = 0.80
    # КПД винта падает с ростом скорости (advance ratio). Без этого модель
    # давала одинаковую тягу на 10 и 60 м/с и слишком легко разгонялась.
    prop_eff_lapse: float = 0.10  # относительные потери при V_prop_ref
    V_prop_ref: float = 80.0      # м/с, опорная скорость для lapse
    T_static_max: float = 2800.0  # Н
    V_thrust_floor: float = 10.0  # м/с, чтобы тяга не улетала в бесконечность на малых скоростях


@dataclass
class DynamicsConfig:
    """Настройки интегратора, приводов, сброса и domain randomization."""

    dt: float = 0.02                     # 50 Гц
    tau_surfaces: float = 0.15           # с, постоянная времени рулевых поверхностей
    tau_throttle: float = 0.50           # с, инерционность двигателя и винта

    # Диапазоны начальных возмущений (тангаж +-5, крен +-10)
    init_pitch_deg: float = 5.0
    init_roll_deg: float = 10.0
    init_rate_rad_s: float = 0.05
    init_alt_jitter_m: float = 60.0
    init_ias_jitter_ms: float = 5.0
    random_heading: bool = True

    # Domain randomization (относительные доли, домножаются на `dr_scale`).
    # Для Sim-to-Real важнее не «косметический» разброс +-15%, а широкий диапазон
    # эффективности рулей: в X-Plane 11 та же нормализованная команда даёт заметно
    # больший момент, чем в номинальной модели. Поэтому aileron/elevator/rudder
    # сэмплируются независимо в [dr_surface_effect_min, dr_surface_effect_max]
    # (0.4..1.4), а демпфирование p/q/r и тяга получают собственный коридор.
    dr_scale: float = 1.0
    dr_mass: float = 0.10
    dr_cl_alpha: float = 0.10
    dr_cd0: float = 0.15
    dr_cm0_offset: float = 0.015         # аддитивный сдвиг Cm0
    dr_cm_alpha: float = 0.15
    dr_surface_effect_min: float = 0.40  # множитель эффективности элеронов/РВ/РН
    dr_surface_effect_max: float = 1.40
    dr_cn_beta: float = 0.15
    dr_adverse_yaw: float = 0.25
    dr_rate_damping: float = 0.35        # Clp/Cmq/Cnr: 0.65..1.35
    dr_tau: float = 0.35                 # инерция приводов (лаг первого порядка)
    dr_thrust: float = 0.20              # тяга двигателя: 0.8..1.2

    # Ветер и турбулентность
    wind_mean_max_ms: float = 4.0
    gust_sigma_max_ms: float = 1.5
    gust_tau_s: float = 1.0

    # Численные ограничители против расходимости
    v_air_min: float = 5.0               # м/с, порог при обезразмеривании угловых скоростей
    max_body_speed: float = 250.0
    max_body_rate: float = 30.0


class BatchedFlightDynamics:
    """Батчевый 6-DoF симулятор полёта; все тензоры живут целиком на `device`."""

    def __init__(
        self,
        num_envs: int,
        device: Optional[torch.device] = None,
        cfg: Optional[DynamicsConfig] = None,
        aircraft: Optional[AircraftParams] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.num_envs = int(num_envs)
        self.device = device if device is not None else torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        self.cfg = cfg if cfg is not None else DynamicsConfig()
        self.ac = aircraft if aircraft is not None else AircraftParams()
        self.dt = self.cfg.dt
        self.dr_scale = self.cfg.dr_scale

        self.gen = torch.Generator(device=self.device)
        self.seed(seed if seed is not None else 0)

        n, dev = self.num_envs, self.device
        f32 = torch.float32
        self.state = torch.zeros(n, STATE_DIM, device=dev, dtype=f32)
        self.act = torch.zeros(n, 4, device=dev, dtype=f32)       # фактические (отложенные лагом) положения рулей
        self.tau = torch.full((n, 4), self.cfg.tau_surfaces, device=dev, dtype=f32)
        self.tau[:, A_THR] = self.cfg.tau_throttle
        self.wind_mean = torch.zeros(n, 3, device=dev, dtype=f32)  # NED, м/с
        self.wind_turb = torch.zeros(n, 3, device=dev, dtype=f32)
        self.gust_sigma = torch.zeros(n, 1, device=dev, dtype=f32)
        self.diverged = torch.zeros(n, device=dev, dtype=torch.bool)

        # Множители параметров для каждой среды (domain randomization) в едином буфере [N, 14]
        _prm_keys = (
            "mass", "cla", "cd0", "cma", "eff_e", "eff_a", "eff_r",
            "cnb", "cnda", "clp", "thrust", "cm0_off", "cmq", "cnr",
        )
        self.prm_tensor = torch.ones(n, len(_prm_keys), device=dev, dtype=f32)
        self.prm_tensor[:, 11].zero_()
        self.prm: Dict[str, torch.Tensor] = {k: self.prm_tensor[:, i] for i, k in enumerate(_prm_keys)}
        self._env_all = torch.arange(n, device=dev, dtype=torch.long)

        self._cuda_ext = None
        if dev.type == "cuda" and self.ac == AircraftParams():
            from .cuda_ext import get_cuda_dynamics_ext
            self._cuda_ext = get_cuda_dynamics_ext()

        self.reset()

    # Вспомогательные обёртки над генератором случайных чисел на GPU
    def seed(self, seed: int) -> None:
        self.gen.manual_seed(int(seed))

    def uniform(self, shape, lo, hi) -> torch.Tensor:
        r = torch.rand(shape, generator=self.gen, device=self.device, dtype=torch.float32)
        return lo + (hi - lo) * r

    def randn(self, shape) -> torch.Tensor:
        return torch.randn(shape, generator=self.gen, device=self.device, dtype=torch.float32)

    # Атмосфера и аналитический расчёт трима
    @staticmethod
    def sigma_from_alt(h: torch.Tensor) -> torch.Tensor:
        """Относительная плотность воздуха rho / rho0 в тропосфере (ISA)."""
        return (1.0 - 2.25577e-5 * h.clamp(0.0, 11000.0)).pow(4.25588)

    def _power_lapse(self, sigma: torch.Tensor) -> torch.Tensor:
        return (1.1324 * sigma - 0.1324).clamp(0.1, 1.0)

    def _thrust_available(
        self,
        tas: torch.Tensor,
        sigma: torch.Tensor,
        prm: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Располагаемая тяга винта с учётом плотности и падения КПД по скорости.

        Единая формула для трима и правых частей: если менять её только в одном
        месте, трим перестаёт быть балансом и появляется ложный «горб» тяги.
        """
        a = self.ac
        advance_ratio = (tas / max(a.V_prop_ref, 1e-3)).clamp(0.0, 1.5)
        eta = (a.prop_eff * (1.0 - a.prop_eff_lapse * advance_ratio * advance_ratio)).clamp_min(0.55 * a.prop_eff)
        t_avail = (
            eta * a.P_max * self._power_lapse(sigma) / tas.clamp_min(a.V_thrust_floor)
        ).clamp(max=a.T_static_max)
        return t_avail * prm["thrust"]

    def trim_for_params(self, ias: torch.Tensor, h: torch.Tensor, prm: Dict[str, torch.Tensor]):
        """
        Расчёт трима горизонтального полёта (gamma = 0, theta = alpha, нулевой крен, без ветра)
        для конкретных рандомизированных параметров `prm`.
        Решает баланс сил по Z, балансировку момента тангажа (Cm = 0) и потребную тягу по X.
        Возвращает (alpha_rad, elevator_norm в [-1,1], throttle в [0,1]).
        """
        a = self.ac
        sigma = self.sigma_from_alt(h)
        tas = ias / sigma.sqrt()
        qS = 0.5 * RHO0 * ias * ias * a.S              # скоростной напор * S через IAS
        W = a.mass * prm["mass"] * G
        cla, cma = a.CLa * prm["cla"], a.Cma * prm["cma"]
        cm0 = a.Cm0 + prm["cm0_off"]
        ratio = a.CLde / a.Cmde
        cl = W / qS
        for _ in range(3):                              # метод неподвижной точки: Cx зависит от Cy, Cy от alpha
            alpha = (cl - a.CL0 + ratio * cm0) / (cla - ratio * cma)
            drag = qS * (a.CD0 * prm["cd0"] + a.k_induced * cl * cl)
            cl = (W - drag * torch.tan(alpha)) / qS     # баланс по Z: L cos(a) + D sin(a) = W cos(a)
        lift = qS * cl
        de = -(cm0 + cma * alpha) / a.Cmde              # отклонение РВ для Cm = 0 (рад)
        elev = (de / (a.max_elev * prm["eff_e"])).clamp(-1.0, 1.0)
        thrust = drag * torch.cos(alpha) - lift * torch.sin(alpha) + W * torch.sin(alpha)   # баланс по X
        t_avail = self._thrust_available(tas, sigma, prm)
        thr = (thrust / t_avail.clamp_min(1e-6)).clamp(0.0, 1.0)
        return alpha, elev, thr

    def trim(self, ias: torch.Tensor, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Трим для номинального самолёта (все множители = 1, сдвиги = 0)."""
        nominal = {k: torch.ones_like(ias) for k in self.prm}
        nominal["cm0_off"] = torch.zeros_like(ias)
        return self.trim_for_params(ias, h, nominal)

    def current_action(self, env_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Переводит текущее положение приводов (с газом в [0, 1]) обратно в пространство действий [-1, 1]."""
        act = self.act if env_ids is None else self.act[env_ids]
        return torch.stack(
            [act[:, A_ELEV], act[:, A_AIL], act[:, A_RUD], 2.0 * act[:, A_THR] - 1.0],
            dim=-1,
        )

    def _compute_reset_state(
        self,
        n: int,
        h_center,
        ias_center,
        perturbed,
        unif_28: Optional[torch.Tensor] = None,
        turb_noise: Optional[torch.Tensor] = None,
        dr_scale=None,
    ):
        """Вычисляет новые рандомизированные параметры, трим и состояние полёта (единый путь для sparse/masked reset).

        `dr_scale` может быть скаляром или тензором [n] — среда задаёт масштаб рандомизации
        по эпизодам (этап curriculum), чтобы поздние этапы были жёстче по DR и порывам.
        """
        c, dev = self.cfg, self.device
        dr = self.dr_scale if dr_scale is None else dr_scale
        u_idx = 0

        def next_u(lo: float, hi: float) -> torch.Tensor:
            nonlocal u_idx
            if unif_28 is None:
                return self.uniform((n,), lo, hi)
            row = unif_28[u_idx]
            u_idx += 1
            return lo + (hi - lo) * row

        def scale(frac: float) -> torch.Tensor:
            return 1.0 + next_u(-frac * dr, frac * dr)

        def spread(lo: float, hi: float) -> torch.Tensor:
            """U(lo, hi) при dr_scale=1, ровно 1.0 при dr_scale=0 (номинальный самолёт)."""
            return 1.0 + dr * (next_u(lo, hi) - 1.0)

        prm_new = {
            "mass": scale(c.dr_mass),
            "cla": scale(c.dr_cl_alpha),
            "cd0": scale(c.dr_cd0),
            "cma": scale(c.dr_cm_alpha),
            # Рули рандомизируются независимо: X-Plane может дать и «вялый», и
            # «перекомпенсированный» самолёт; политика не должна полагаться на
            # одну калибровку эффективности.
            "eff_e": spread(c.dr_surface_effect_min, c.dr_surface_effect_max),
            "eff_a": spread(c.dr_surface_effect_min, c.dr_surface_effect_max),
            "eff_r": spread(c.dr_surface_effect_min, c.dr_surface_effect_max),
            "cnb": scale(c.dr_cn_beta),
            "cnda": scale(c.dr_adverse_yaw),
            "clp": scale(c.dr_rate_damping),
            "cmq": scale(c.dr_rate_damping),
            "cnr": scale(c.dr_rate_damping),
            "thrust": scale(c.dr_thrust),
            "cm0_off": next_u(-c.dr_cm0_offset * dr, c.dr_cm0_offset * dr),
        }

        tau_scale = scale(c.dr_tau)
        tau_new = torch.empty(n, 4, device=dev, dtype=torch.float32)
        tau_new[:, 0:3] = (c.tau_surfaces * tau_scale).unsqueeze(-1)
        tau_new[:, A_THR] = c.tau_throttle * tau_scale

        # Начальный режим полёта
        pm = torch.as_tensor(perturbed, dtype=torch.float32, device=dev).expand(n)
        h_c = torch.as_tensor(h_center, dtype=torch.float32, device=dev).expand(n)
        v_c = torch.as_tensor(ias_center, dtype=torch.float32, device=dev).expand(n)
        h0 = h_c + next_u(-c.init_alt_jitter_m, c.init_alt_jitter_m)
        ias0 = v_c + next_u(-c.init_ias_jitter_ms, c.init_ias_jitter_ms)

        sigma0 = self.sigma_from_alt(h0)
        tas0 = ias0 / sigma0.sqrt()
        alpha_t, elev_t, thr_t = self.trim_for_params(ias0, h0, prm_new)

        phi0 = pm * next_u(-c.init_roll_deg * DEG, c.init_roll_deg * DEG)
        theta0 = alpha_t + pm * next_u(-c.init_pitch_deg * DEG, c.init_pitch_deg * DEG)
        if c.random_heading:
            psi0 = next_u(-PI, PI)
        else:
            psi0 = torch.zeros(n, device=dev, dtype=torch.float32)
        r_hi = c.init_rate_rad_s
        rates0 = pm.unsqueeze(-1) * torch.stack(
            [next_u(-r_hi, r_hi), next_u(-r_hi, r_hi), next_u(-r_hi, r_hi)], dim=-1
        )

        # Ветер и начальная турбулентность
        wind_speed = next_u(0.0, c.wind_mean_max_ms * dr)
        wind_dir = next_u(-PI, PI)
        wind_mean_new = torch.stack(
            [wind_speed * torch.cos(wind_dir), wind_speed * torch.sin(wind_dir), torch.zeros_like(wind_speed)],
            dim=-1,
        )
        gust_sigma_new = next_u(0.0, c.gust_sigma_max_ms * dr).unsqueeze(-1)
        raw_turb = self.randn((n, 3)) if turb_noise is None else turb_noise
        wind_turb_new = raw_turb * gust_sigma_new * pm.unsqueeze(-1)
        wind_turb_new[:, 2] = wind_turb_new[:, 2] * 0.5

        # Путевая скорость в связанной СК с учётом ветра
        trig = self._trig(phi0, theta0, psi0)
        wbx, wby, wbz = self._ned_to_body(wind_mean_new + wind_turb_new, trig)
        u0 = tas0 * torch.cos(alpha_t) + wbx
        v0 = wby
        w0 = tas0 * torch.sin(alpha_t) + wbz

        s_new = torch.zeros(n, STATE_DIM, device=dev, dtype=torch.float32)
        s_new[:, I_U], s_new[:, I_V], s_new[:, I_W] = u0, v0, w0
        s_new[:, I_P], s_new[:, I_Q], s_new[:, I_R] = rates0[:, 0], rates0[:, 1], rates0[:, 2]
        s_new[:, I_PHI], s_new[:, I_THETA], s_new[:, I_PSI] = phi0, theta0, psi0
        s_new[:, I_H] = h0

        # Приводы выставляются в трим (или чуть сдвинуты при возмущении)
        act_new = torch.empty(n, 4, device=dev, dtype=torch.float32)
        act_new[:, A_ELEV] = (elev_t + pm * next_u(-0.03, 0.03)).clamp(-1.0, 1.0)
        act_new[:, A_AIL] = pm * next_u(-0.02, 0.02)
        act_new[:, A_RUD] = pm * next_u(-0.02, 0.02)
        act_new[:, A_THR] = (thr_t + pm * next_u(-0.03, 0.03)).clamp(0.0, 1.0)
        return prm_new, tau_new, wind_mean_new, wind_turb_new, gust_sigma_new, s_new, act_new

    # Сброс выбранных сред с рандомизацией параметров
    @torch.no_grad()
    def reset(
        self,
        env_ids: Optional[torch.Tensor] = None,
        h_center=1000.0,
        ias_center=55.0,
        perturbed=True,
        dr_scale=None,
    ) -> None:
        """
        Переинициализация выбранных сред.

        Два режима (`perturbed`: bool или тензор [len(env_ids)] в диапазоне 0..1):
          * trimmed   (0): точный горизонтальный баланс под рандомизированные параметры конкретной среды
                           (theta = alpha_trim, крылья в горизонт, нулевые скорости вращения и порывы);
          * perturbed (>0): то же плюс случайные отклонения углов, угловых скоростей и рулей с амплитудой `pm`.
        """
        if env_ids is None:
            env_ids = self._env_all
        n = int(env_ids.numel())
        if n == 0:
            return
        prm_new, tau_new, wm_new, wt_new, gs_new, s_new, act_new = self._compute_reset_state(
            n, h_center, ias_center, perturbed, dr_scale=dr_scale
        )
        for k, v in prm_new.items():
            self.prm[k][env_ids] = v
        self.tau[env_ids] = tau_new
        self.wind_mean[env_ids] = wm_new
        self.wind_turb[env_ids] = wt_new
        self.gust_sigma[env_ids] = gs_new
        self.state[env_ids] = s_new
        self.act[env_ids] = act_new
        self.diverged[env_ids] = False

    @torch.no_grad()
    def reset_masked(
        self,
        mask: torch.Tensor,
        h_center,
        ias_center,
        perturbed,
        unif_28: torch.Tensor,
        turb_noise: torch.Tensor,
        dr_scale=None,
    ) -> None:
        """Безветвящийся in-place сброс по маске `mask` [N] (совместим с CUDAGraph).

        `dr_scale` — скаляр или тензор [N]: масштаб рандомизации/порывов на этот сброс.
        """
        prm_new, tau_new, wm_new, wt_new, gs_new, s_new, act_new = self._compute_reset_state(
            self.num_envs, h_center, ias_center, perturbed, unif_28=unif_28,
            turb_noise=turb_noise, dr_scale=dr_scale
        )
        m1 = mask.unsqueeze(-1)
        for k, v in prm_new.items():
            self.prm[k].copy_(torch.where(mask, v, self.prm[k]))
        self.tau.copy_(torch.where(m1, tau_new, self.tau))
        self.wind_mean.copy_(torch.where(m1, wm_new, self.wind_mean))
        self.wind_turb.copy_(torch.where(m1, wt_new, self.wind_turb))
        self.gust_sigma.copy_(torch.where(m1, gs_new, self.gust_sigma))
        self.state.copy_(torch.where(m1, s_new, self.state))
        self.act.copy_(torch.where(m1, act_new, self.act))
        self.diverged.copy_(self.diverged & ~mask)

    # Кинематические вспомогательные функции
    @staticmethod
    def _trig(phi: torch.Tensor, theta: torch.Tensor, psi: torch.Tensor):
        return (
            torch.sin(phi), torch.cos(phi),
            torch.sin(theta), torch.cos(theta),
            torch.sin(psi), torch.cos(psi),
        )

    @staticmethod
    def _ned_to_body(vec: torch.Tensor, trig) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sphi, cphi, sth, cth, sps, cps = trig
        n, e, d = vec.unbind(-1)
        bx = cth * cps * n + cth * sps * e - sth * d
        by = (sphi * sth * cps - cphi * sps) * n + (sphi * sth * sps + cphi * cps) * e + sphi * cth * d
        bz = (cphi * sth * cps + sphi * sps) * n + (cphi * sth * sps - sphi * cps) * e + cphi * cth * d
        return bx, by, bz

    def _air_data(self, s: torch.Tensor, wind: torch.Tensor, trig) -> Dict[str, torch.Tensor]:
        u, v, w = s[:, I_U], s[:, I_V], s[:, I_W]
        wbx, wby, wbz = self._ned_to_body(wind, trig)
        ua, va, wa = u - wbx, v - wby, w - wbz
        Va = torch.sqrt(ua * ua + va * va + wa * wa).clamp_min(self.cfg.v_air_min)
        alpha = torch.atan2(wa, ua).clamp(-1.0, 1.0)
        beta = torch.asin((va / Va).clamp(-1.0, 1.0)).clamp(-0.8, 0.8)
        sigma = self.sigma_from_alt(s[:, I_H])
        return {"Va": Va, "alpha": alpha, "beta": beta, "sigma": sigma, "rho": RHO0 * sigma}

    # Правые части уравнений движения (6-DoF)
    def _derivs(self, s: torch.Tensor, ctrl: torch.Tensor, wind: torch.Tensor) -> torch.Tensor:
        ac, prm = self.ac, self.prm
        u, v, w = s[:, I_U], s[:, I_V], s[:, I_W]
        p, q, r = s[:, I_P], s[:, I_Q], s[:, I_R]
        phi, theta, psi = s[:, I_PHI], s[:, I_THETA], s[:, I_PSI]

        trig = self._trig(phi, theta, psi)
        sphi, cphi, sth, cth, sps, cps = trig
        air = self._air_data(s, wind, trig)
        Va, alpha, beta, sigma, rho = air["Va"], air["alpha"], air["beta"], air["sigma"], air["rho"]

        # Отклонения рулей (рад) с учётом рандомизированной эффективности
        de = ctrl[:, A_ELEV] * ac.max_elev * prm["eff_e"]
        da = ctrl[:, A_AIL] * ac.max_ail * prm["eff_a"]
        dr = ctrl[:, A_RUD] * ac.max_rud * prm["eff_r"]
        thr = ctrl[:, A_THR]

        # Безразмерные угловые скорости
        k2v = 1.0 / (2.0 * Va)
        phat, qhat, rhat = p * ac.b * k2v, q * ac.c * k2v, r * ac.b * k2v

        # Подъёмная сила со сваливанием: после alpha_stall эффективный угол падает
        abs_a = alpha.abs()
        excess = (abs_a - ac.alpha_stall).clamp_min(0.0)
        a_eff = torch.sign(alpha) * (abs_a.clamp(max=ac.alpha_stall) - 0.6 * excess).clamp_min(0.0)

        CL = ac.CL0 + ac.CLa * prm["cla"] * a_eff + ac.CLde * de + ac.CLq * qhat
        CD = (
            ac.CD0 * prm["cd0"]
            + ac.k_induced * CL * CL
            + ac.CDb2 * beta * beta
            + ac.CD_stall * excess
        )
        CY = ac.CYb * beta + ac.CYdr * dr + ac.CYp * phat + ac.CYr * rhat
        Cl = ac.Clb * beta + ac.Clp * prm["clp"] * phat + ac.Clr * rhat + ac.Clda * da + ac.Cldr * dr
        Cm = (
            ac.Cm0 + prm["cm0_off"] + ac.Cma * prm["cma"] * alpha
            + ac.Cmq * prm["cmq"] * qhat + ac.Cmde * de
        )
        Cn = (
            ac.Cnb * prm["cnb"] * beta + ac.Cnp * phat + ac.Cnr * prm["cnr"] * rhat
            + ac.Cnda * prm["cnda"] * da + ac.Cndr * dr
        )

        qbar = 0.5 * rho * Va * Va
        qS = qbar * ac.S
        Lift, Drag, Side = qS * CL, qS * CD, qS * CY

        # Тяга: на крейсере ограничена мощностью, у земли/на малой скорости — статическим упором
        T = thr * self._thrust_available(Va, sigma, prm)

        # Перевод подъёмной силы и сопротивления из скоростной СК в связанную
        ca, sa = torch.cos(alpha), torch.sin(alpha)
        Fx = -Drag * ca + Lift * sa + T
        Fy = Side
        Fz = -Drag * sa - Lift * ca

        mass = ac.mass * prm["mass"]
        Ixx, Iyy, Izz = ac.Ixx * prm["mass"], ac.Iyy * prm["mass"], ac.Izz * prm["mass"]

        Lm = qS * ac.b * Cl
        Mm = qS * ac.c * Cm
        Nm = qS * ac.b * Cn

        # Ускорения центра масс в связанной СК
        u_dot = r * v - q * w - G * sth + Fx / mass
        v_dot = p * w - r * u + G * cth * sphi + Fy / mass
        w_dot = q * u - p * v + G * cth * cphi + Fz / mass

        # Угловые ускорения (диагональный тензор инерции)
        p_dot = (Lm - (Izz - Iyy) * q * r) / Ixx
        q_dot = (Mm - (Ixx - Izz) * p * r) / Iyy
        r_dot = (Nm - (Iyy - Ixx) * p * q) / Izz

        # Кинематика углов Эйлера (с защитой cos(theta) около вертикали)
        cth_safe = cth.clamp_min(1e-3)
        phi_dot = p + (sth / cth_safe) * (q * sphi + r * cphi)
        theta_dot = q * cphi - r * sphi
        psi_dot = (q * sphi + r * cphi) / cth_safe

        # Навигационные скорости в NED
        Vn = u * cth * cps + v * (sphi * sth * cps - cphi * sps) + w * (cphi * sth * cps + sphi * sps)
        Ve = u * cth * sps + v * (sphi * sth * sps + cphi * cps) + w * (cphi * sth * sps - sphi * cps)
        Vd = -u * sth + v * sphi * cth + w * cphi * cth

        return torch.stack(
            [u_dot, v_dot, w_dot, p_dot, q_dot, r_dot, phi_dot, theta_dot, psi_dot, Vn, Ve, -Vd],
            dim=-1,
        )

    # Шаг интегрирования (in-place обновление буферов для сохранения адресов в CUDAGraph)
    def _update_wind(self, noise: Optional[torch.Tensor] = None) -> None:
        """Турбулентность как процесс Орнштейна–Уленбека с индивидуальной интенсивностью."""
        c = self.cfg
        a = self.dt / c.gust_tau_s
        if noise is None:
            noise = self.randn((self.num_envs, 3))
        turb_in = noise * (self.gust_sigma * math.sqrt(2.0 * a))
        turb_in[:, 2] = turb_in[:, 2] * 0.5
        self.wind_turb.mul_(1.0 - a).add_(turb_in)

    @torch.no_grad()
    def step_with_noise(self, action: torch.Tensor, wind_noise: torch.Tensor) -> None:
        """Шаг физики с предвыделенным шумом ветра и in-place обновлением состояния (для CUDAGraph)."""
        if self._cuda_ext is not None and self.state.is_cuda:
            c = self.cfg
            self._cuda_ext.rk4_step_cuda(
                self.state, self.act, self.tau,
                self.wind_mean, self.wind_turb, self.gust_sigma,
                self.prm_tensor, action.contiguous(), wind_noise.contiguous(), self.diverged,
                float(self.dt), float(c.gust_tau_s), float(c.v_air_min),
                float(c.max_body_speed), float(c.max_body_rate),
            )
            return

        a = action.clamp(-1.0, 1.0)
        target = torch.stack(
            [a[:, A_ELEV], a[:, A_AIL], a[:, A_RUD], 0.5 * (a[:, A_THR] + 1.0)], dim=-1
        )
        k = (self.dt / self.tau).clamp(max=1.0)
        self.act.add_((target - self.act) * k)

        self._update_wind(wind_noise)
        wind = self.wind_mean + self.wind_turb
        ctrl = self.act
        dt = self.dt
        s = self.state

        k1 = self._derivs(s, ctrl, wind)
        k2 = self._derivs(s + 0.5 * dt * k1, ctrl, wind)
        k3 = self._derivs(s + 0.5 * dt * k2, ctrl, wind)
        k4 = self._derivs(s + dt * k3, ctrl, wind)
        s = s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        # Защита от NaN и нефизического разгона интегрирования
        c = self.cfg
        bad = ~torch.isfinite(s).all(dim=-1)
        s = torch.nan_to_num(s, nan=0.0, posinf=1e4, neginf=-1e4)
        bad = bad | (s[:, 0:3].abs() > c.max_body_speed).any(dim=-1) | (s[:, 3:6].abs() > c.max_body_rate).any(dim=-1)
        s[:, 0:3] = s[:, 0:3].clamp(-c.max_body_speed, c.max_body_speed)
        s[:, 3:6] = s[:, 3:6].clamp(-c.max_body_rate, c.max_body_rate)
        s[:, I_PHI] = torch.remainder(s[:, I_PHI] + PI, 2.0 * PI) - PI
        s[:, I_PSI] = torch.remainder(s[:, I_PSI] + PI, 2.0 * PI) - PI
        s[:, I_THETA] = s[:, I_THETA].clamp(-PI / 2 + 0.01, PI / 2 - 0.01)
        self.state.copy_(s)
        self.diverged.copy_(bad)

    @torch.no_grad()
    def step(self, action: torch.Tensor) -> None:
        """Продвигает все самолёты на шаг dt; `action` — [N, 4] в [-1, 1]."""
        self.step_with_noise(action, self.randn((self.num_envs, 3)))

    # Телеметрия (эквивалент датчиков / dataref в X-Plane)
    @torch.no_grad()
    def telemetry(self, env_ids: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        s = self.state if env_ids is None else self.state[env_ids]
        wind = (self.wind_mean + self.wind_turb) if env_ids is None else (
            self.wind_mean[env_ids] + self.wind_turb[env_ids]
        )
        div = self.diverged if env_ids is None else self.diverged[env_ids]
        phi, theta, psi = s[:, I_PHI], s[:, I_THETA], s[:, I_PSI]
        trig = self._trig(phi, theta, psi)
        sphi, cphi, sth, cth, _, _ = trig
        air = self._air_data(s, wind, trig)
        u, v, w = s[:, I_U], s[:, I_V], s[:, I_W]
        vz = u * sth - v * sphi * cth - w * cphi * cth          # вертикальная скорость относительно земли, вверх +
        ias = air["Va"] * air["sigma"].sqrt()
        return {
            "h": s[:, I_H],
            "north": s[:, I_N],
            "east": s[:, I_E],
            "ias": ias,
            "tas": air["Va"],
            "vz": vz,
            "phi": phi,
            "theta": theta,
            "psi": psi,
            "p": s[:, I_P],
            "q": s[:, I_Q],
            "r": s[:, I_R],
            "alpha": air["alpha"],
            "beta": air["beta"],
            "diverged": div,
        }


# Быстрая самопроверка физики: `python -m autopilot.sim.dynamics`
if __name__ == "__main__":
    import time

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    N = 2048
    dyn = BatchedFlightDynamics(N, dev, seed=1)
    dyn.dr_scale = 0.0                                    # номинальный самолёт и штиль для проверки трима
    dyn.reset(h_center=1000.0, ias_center=55.0)
    tel0 = dyn.telemetry()
    trim_a = dyn.current_action()
    print(f"device={dev}  trim action (env 0) = {trim_a[0].tolist()}")

    t0 = time.time()
    for _ in range(250):                                  # 5 с с зажатыми рулями трима
        dyn.step(trim_a)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    tel = dyn.telemetry()
    print(f"5 s open-loop: mean |phi|={tel['phi'].abs().mean().item() / DEG:.2f} deg, "
          f"mean IAS={tel['ias'].mean().item():.1f} m/s, "
          f"mean dh={(tel['h'] - tel0['h']).abs().mean().item():.1f} m, "
          f"diverged={int(tel['diverged'].sum())}")
    print(f"{250 * N / (time.time() - t0):,.0f} aircraft-steps/s")
    if dev.type == "cuda":
        print(f"peak VRAM: {torch.cuda.max_memory_allocated() / 1e6:.1f} MB")
