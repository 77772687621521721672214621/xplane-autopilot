"""
live.py
=======
Единственный источник правды для параметров, изменяемых на лету во время обучения.
Без зависимости от torch, поэтому тестируется и работает без GPU. UI и LLM-супервайзер
только предлагают изменения; окончательную проверку всегда делает тренер.

Правила `LiveParams.propose()`:
  * для любого источника проверяется имя, тип, конечность числа (без NaN/Inf) и коридор границ;
  * при source == "agent" дополнительно ограничивается кратность одного шага
    (MAX_RATIO / REWARD_MAX_RATIO; при cur == 0 допускается первый шаг вверх в [0, 0.1 * (hi - lo)])
    и пауза не менее MIN_UPDATES_BETWEEN_AGENT_CHANGES апдейтов по каждому параметру.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

from .config import (LIVE_PARAMS, MAX_RATIO, MIN_UPDATES_BETWEEN_AGENT_CHANGES, PARAM_BOUNDS, PARAM_BY_NAME,
                     REWARD_BOUNDS, REWARD_MAX_RATIO)


class LiveParams:
    def __init__(self, params: Dict[str, Any], rewards: Dict[str, float],
                 last_agent_change_update: Optional[Dict[str, int]] = None) -> None:
        self.params = dict(params)
        self.rewards = dict(rewards)
        self.last_agent_change_update: Dict[str, int] = dict(last_agent_change_update or {})

    def snapshot(self) -> Dict[str, Any]:
        return {"params": dict(self.params), "reward_weights": dict(self.rewards)}

    def propose(self, kind: str, name: Any, value: Any, source: str = "ui", update: int = 0,
                reason: str = "") -> Dict[str, Any]:
        rec: Dict[str, Any] = {"accepted": False, "error": None, "kind": kind, "name": name, "old": None,
                               "proposed": value, "applied": None, "source": source, "reason": str(reason)[:300],
                               "update": update}
        try:
            new = self._validate(kind, name, value, source, update)
            store = self.params if kind == "param" else self.rewards
            rec["old"] = store[name]
            store[name] = new
            rec.update(accepted=True, applied=new)
            if source == "agent":
                self.last_agent_change_update[f"{kind}:{name}"] = int(update)
        except ValueError as exc:
            rec["error"] = str(exc)
            if isinstance(name, str):
                store = self.params if kind == "param" else self.rewards
                rec["old"] = store.get(name)
        return rec

    def _validate(self, kind: str, name: Any, value: Any, source: str, update: int) -> Any:
        if kind not in ("param", "reward"):
            raise ValueError(f"unsupported operation {kind!r}")
        if not isinstance(name, str):
            raise ValueError("parameter name must be a string")
        if kind == "param":
            if name not in LIVE_PARAMS:
                raise ValueError(f"unknown or not live-adjustable parameter {name!r}")
            store, bounds, ratio_tbl = self.params, PARAM_BOUNDS, MAX_RATIO
            ptype = PARAM_BY_NAME[name].type
        else:
            if name not in REWARD_BOUNDS:
                raise ValueError(f"unknown reward weight {name!r}")
            store, bounds, ptype = self.rewards, REWARD_BOUNDS, float
            ratio_tbl = {name: REWARD_MAX_RATIO}
        if name not in store or store[name] is None:
            raise ValueError(f"current value of {name!r} is unknown: refusing to change it blind")
        cur = store[name]

        if ptype is bool:
            if not isinstance(value, bool):
                raise ValueError(f"{name} needs a boolean")
            return value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name}: value must be a number, got {type(value).__name__}")
        v = float(value)
        if not math.isfinite(v):
            raise ValueError(f"{name}: value must be finite")
        lo, hi = bounds[name]
        if not (lo <= v <= hi):
            raise ValueError(f"{name}={v:g} outside permitted range [{lo:g}, {hi:g}]")
        if ptype is int:
            if v != int(v):
                raise ValueError(f"{name} must be an integer")
            v = int(v)

        if source == "agent":
            ratio = ratio_tbl.get(name)
            if ratio is not None and v != cur:
                if cur == 0:
                    max_from_zero = 0.1 * (hi - lo)
                    if not (0.0 <= v <= max_from_zero + 1e-12):
                        raise ValueError(
                            f"{name}: change 0 -> {v:g} exceeds initial step limit [0, {max_from_zero:g}]"
                        )
                elif not (cur / ratio - 1e-12 <= v <= cur * ratio + 1e-12):
                    raise ValueError(f"{name}: change {cur:g} -> {v:g} exceeds the x{ratio:g} per-proposal limit")
            last = self.last_agent_change_update.get(f"{kind}:{name}")
            if last is not None and update - last < MIN_UPDATES_BETWEEN_AGENT_CHANGES:
                raise ValueError(f"{name}: changed {update - last} updates ago; wait "
                                 f"{MIN_UPDATES_BETWEEN_AGENT_CHANGES} updates between agent changes")
        return v
