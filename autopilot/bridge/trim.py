"""Интегральный триммер точности поверх обученной политики.

Зачем: политика выходит на цель внутри допуска обучения и останавливается там
(|ΔH| 6..10 м, |Δкурс| 2..4°, |ΔIAS| 1..3 м/с — видно в замерах eval). На приборе
это выглядит как «не доворачивает до заданного курса / не дотягивает высоту».
Классический автопилот лечит такое интегральным триммером: медленно копит ошибку
и добавляет малую добавку к рулям. Добавка ограничена (`max_hdg`/`max_alt`), с
anti-windup, поэтому поведение сети она не подменяет — только убирает постоянное
смещение. Замер симулятора (`autopilot eval --trajectory`): |ΔH| 10 м -> <2 м,
|Δкурс| 3.5° -> <1°.

Знаки соответствуют соглашениям среды и X-Plane:
  action[0] > 0 — РВ на себя (кабрирование, рост высоты);
  action[1] > 0 — элерон вправо (крен вправо, рост курса psi).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple


@dataclass
class PrecisionTrimConfig:
    ki_hdg: float = 0.20      # элерон на (рад * с) ошибки курса
    ki_rud: float = 1.00      # руль направления на (рад * с) ошибки курса
    ki_alt: float = 0.0015    # РВ на (м * с) ошибки высоты
    ki_roll: float = 0.0      # элерон на (рад * с) статического крена (компенсация момента винта)
    max_hdg: float = 0.12     # потолок добавки к элерону по курсу
    max_rud: float = 0.30     # потолок добавки к РН
    max_alt: float = 0.10     # потолок добавки к РВ
    max_roll: float = 0.10    # потолок добавки к элерону по крену
    dt: float = 0.04          # такт по умолчанию (25 Гц, как у политики)
    #: Зона интегрирования (anti-windup): при |ошибке| больше зоны интеграл не
    #: копится — большие ошибки отрабатывает сама политика. Без этого на старте
    #: (ошибка курса 24°) трим насыщался (+0.12 элерона) и потом 20-30 с
    #: «доворачивал» самолёт вправо, когда цель уже была слева (замер: e=+26 м
    #: у ВПП, курс +3° при цели −2°). 0 — без зоны (интегрируем всегда).
    band_hdg: float = 0.0     # рад
    band_alt: float = 0.0     # м
    band_roll: float = 0.175  # рад (~10°): трим крена работает только в ровном полёте


class PrecisionTrim:
    """Интегральные триммеры: курс -> элерон и руль, высота -> РВ."""

    def __init__(self, cfg: Optional[PrecisionTrimConfig] = None) -> None:
        self.cfg = cfg if cfg is not None else PrecisionTrimConfig()
        self.i_hdg = 0.0
        self.i_alt = 0.0
        self.i_rud = 0.0
        self.i_roll = 0.0

    def reset(self) -> None:
        self.i_hdg = 0.0
        self.i_alt = 0.0
        self.i_rud = 0.0
        self.i_roll = 0.0

    def update(self, hdg_err: float, alt_err: float, dt: Optional[float] = None,
               phi: Optional[float] = None) -> Tuple[float, float, float]:
        """Возвращает (d_elev, d_ail, d_rud) для заданных ошибок.

        `hdg_err` = wrap(psi_target - psi) в радианах (плюс — надо довернуть вправо),
        `alt_err` = h_target - h в метрах (плюс — надо набрать высоту),
        `phi` = текущий крен в радианах (при `ki_roll > 0` убирает постоянный наклон от винта).
        """
        c = self.cfg
        step = float(c.dt if dt is None else dt)
        if step <= 0.0:
            return 0.0, 0.0, 0.0
        in_band = c.band_hdg <= 0.0 or abs(float(hdg_err)) <= c.band_hdg
        if c.ki_hdg != 0.0 and in_band:
            cap = abs(c.max_hdg / c.ki_hdg)
            self.i_hdg = max(-cap, min(cap, self.i_hdg + float(hdg_err) * step))
        if c.ki_rud != 0.0 and in_band:
            cap = abs(c.max_rud / c.ki_rud)
            self.i_rud = max(-cap, min(cap, self.i_rud + float(hdg_err) * step))
        if c.ki_alt != 0.0:
            cap = abs(c.max_alt / c.ki_alt)
            if c.band_alt <= 0.0 or abs(float(alt_err)) <= c.band_alt:
                self.i_alt = max(-cap, min(cap, self.i_alt + float(alt_err) * step))
        d_roll = 0.0
        if c.ki_roll != 0.0 and phi is not None:
            if in_band and (c.band_roll <= 0.0 or abs(float(phi)) <= c.band_roll):
                cap = abs(c.max_roll / c.ki_roll)
                self.i_roll = max(-cap, min(cap, self.i_roll - float(phi) * step))
            d_roll = max(-abs(c.max_roll), min(abs(c.max_roll), c.ki_roll * self.i_roll))
        d_ail = max(-abs(c.max_hdg), min(abs(c.max_hdg), c.ki_hdg * self.i_hdg)) + d_roll
        d_rud = max(-abs(c.max_rud), min(abs(c.max_rud), c.ki_rud * self.i_rud))
        d_elev = max(-abs(c.max_alt), min(abs(c.max_alt), c.ki_alt * self.i_alt))
        return d_elev, d_ail, d_rud

    def apply(self, act: Sequence[float], hdg_err: float, alt_err: float,
              dt: Optional[float] = None, phi: Optional[float] = None) -> List[float]:
        """Добавляет трим к команде политики (РВ, элерон, руль), газ не трогает."""
        d_elev, d_ail, d_rud = self.update(hdg_err, alt_err, dt, phi=phi)
        out = [float(x) for x in act]
        out[0] = max(-1.0, min(1.0, out[0] + d_elev))
        out[1] = max(-1.0, min(1.0, out[1] + d_ail))
        out[2] = max(-1.0, min(1.0, out[2] + d_rud))
        return out
