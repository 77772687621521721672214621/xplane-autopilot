"""Количественная диагностика и прогноз весов функции награды по метрикам прогона."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from .config import REWARD_BOUNDS

RAD2DEG = 180.0 / math.pi

_POS_KEYS = ("survive", "progress", "goal_bonus", "hold", "thrust")
_NEG_KEYS = (
    "track", "bank", "pitch", "rates", "roll_rate", "sideslip", "smooth",
    "speed_band", "vz_pen", "rudder", "cross", "hdg_overshoot", "precision", "thrust_excess",
)

# Отображение reward_term -> (имя веса, минимальный физический порог для усиления, мягкий порог для ослабления)
_PATHOLOGY_SPECS: Tuple[Tuple[str, str, float, float, str], ...] = (
    ("sideslip", "w_beta", 0.0049, 0.0007, "RMS скольжения β"),
    ("rudder", "w_rud", 0.0625, 0.0064, "RMS отклонения руля"),
    ("cross", "w_cross", 0.04, 0.008, "кросс-контроль элерон×руль"),
    ("roll_rate", "w_roll_rate", 0.1225, 0.015, "RMS угловой скорости крена p"),
    ("smooth", "w_smooth", 0.15, 0.02, "резкость управляющих воздействий"),
)

_TERM_TO_WEIGHT = {
    "sideslip": "w_beta",
    "rudder": "w_rud",
    "cross": "w_cross",
    "roll_rate": "w_roll_rate",
    "smooth": "w_smooth",
    "vz_pen": "w_vz",
    "bank": "w_phi",
    "pitch": "w_theta",
    "rates": "w_rates",
    "precision": "w_precision",
    "thrust_excess": "w_thrust_excess",
    "hdg_overshoot": "w_hdg_overshoot",
}

_HEAVY_PENALTY_LABELS = {
    "sideslip": "скольжение β",
    "rudder": "штраф руля",
    "cross": "кросс-контроль",
    "roll_rate": "угловая скорость крена",
    "smooth": "сглаживание управления",
    "vz_pen": "вертикальная скорость vz",
    "bank": "штраф крена",
    "rates": "демпфирование угловых скоростей",
    "precision": "точность у цели",
}


def _safe_float(val: Any) -> Optional[float]:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        if math.isfinite(f):
            return f
    return None


def _mean(vals: List[float]) -> Optional[float]:
    return sum(vals) / len(vals) if vals else None


def _linear_slope(vals: List[float]) -> Optional[float]:
    n = len(vals)
    if n < 2:
        return None
    mx = (n - 1) * 0.5
    my = sum(vals) / n
    num = sum((i - mx) * (y - my) for i, y in enumerate(vals))
    den = sum((i - mx) ** 2 for i in range(n))
    return num / den if den > 1e-12 else 0.0


def _half_delta(vals: List[float]) -> Optional[float]:
    if len(vals) < 6:
        return None
    mid = len(vals) // 2
    return (sum(vals[mid:]) / (len(vals) - mid)) - (sum(vals[:mid]) / mid)


def _eval_stage_stats(eval_rec: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not eval_rec or not isinstance(eval_rec.get("results"), dict):
        return {"min_survival": None, "mean_survival": None, "alt_err_m": None,
                "spd_err_ms": None, "hdg_err_deg": None, "bottleneck_stages": []}
    survivals, alts, spds, hdgs, bottlenecks = [], [], [], [], []
    for k, res in sorted(eval_rec["results"].items(), key=lambda kv: str(kv[0])):
        if not isinstance(res, dict):
            continue
        sv = _safe_float(res.get("survival"))
        sc = _safe_float(res.get("success"))
        al = _safe_float(res.get("alt_err_m"))
        sp = _safe_float(res.get("spd_err_ms"))
        hd = _safe_float(res.get("hdg_err_deg"))
        if sv is not None:
            survivals.append(sv)
        if al is not None:
            alts.append(al)
        if sp is not None:
            spds.append(sp)
        if hd is not None:
            hdgs.append(hd)
        if sc is not None and sc < 0.4:
            bottlenecks.append(str(k))
    return {
        "min_survival": min(survivals) if survivals else None,
        "mean_survival": _mean(survivals),
        "alt_err_m": _mean(alts),
        "spd_err_ms": _mean(spds),
        "hdg_err_deg": _mean(hdgs),
        "bottleneck_stages": bottlenecks,
    }


def forecast_rewards(
    run_name: str,
    current_weights: Dict[str, float],
    train_records: List[Dict[str, Any]],
    eval_records: List[Dict[str, Any]],
    changes: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Строит физически нормированную диагностику и прогноз правок весов наград."""
    current = {k: float(v) for k, v in current_weights.items() if k in REWARD_BOUNDS}
    window = [r for r in train_records if isinstance(r.get("reward_terms"), dict)][-60:]

    terms: Dict[str, List[float]] = {}
    ep_lens: List[float] = []
    train_alt: List[float] = []
    train_spd: List[float] = []
    train_hdg: List[float] = []
    for r in window:
        for k, v in r["reward_terms"].items():
            fv = _safe_float(v)
            if fv is not None:
                terms.setdefault(k, []).append(fv)
        for src, dst in (("ep_length", ep_lens), ("alt_err_m", train_alt),
                         ("spd_err_ms", train_spd), ("hdg_err_deg", train_hdg)):
            fv = _safe_float(r.get(src))
            if fv is not None:
                dst.append(fv)

    means = {k: sum(v) / len(v) for k, v in terms.items() if v}

    # Де-взвешенные (физические) величины: raw = |term| / weight
    raw_terms: Dict[str, float] = {}
    for term_k, w_k in _TERM_TO_WEIGHT.items():
        if term_k in means:
            w_val = max(float(current.get(w_k, 0.0)), 1e-6)
            raw_terms[term_k] = max(0.0, -means[term_k] / w_val)

    goal_frac = (means["goal_bonus"] / max(current.get("w_goal_bonus", 1.0), 1e-6)) if "goal_bonus" in means else None
    hold_frac = (means["hold"] / max(current.get("w_hold", 0.5), 1e-6)) if "hold" in means else None

    pos_step = sum(max(0.0, means[k]) for k in _POS_KEYS if k in means)
    neg_step = sum(min(0.0, means[k]) for k in _NEG_KEYS if k in means)
    net_step = sum(means[k] for k in (*_POS_KEYS, *_NEG_KEYS) if k in means)

    ep_len_mean = _mean(ep_lens)
    ep_len_delta = _half_delta(ep_lens)

    eval_scores = [_safe_float(e.get("score")) for e in eval_records]
    eval_scores_clean = [s for s in eval_scores if s is not None]
    last_eval = eval_records[-1] if eval_records else None
    last_score = eval_scores_clean[-1] if eval_scores_clean else None
    best_score = max(eval_scores_clean) if eval_scores_clean else None
    eval_slope = _linear_slope(eval_scores_clean[-6:])
    regression = (best_score - last_score) if (best_score is not None and last_score is not None) else 0.0
    regression_detected = regression > 0.04

    ev_stats = _eval_stage_stats(last_eval)
    min_surv = ev_stats["min_survival"]
    alt_err = ev_stats["alt_err_m"] if ev_stats["alt_err_m"] is not None else _mean(train_alt)
    spd_err = ev_stats["spd_err_ms"] if ev_stats["spd_err_ms"] is not None else _mean(train_spd)
    hdg_err = ev_stats["hdg_err_deg"] if ev_stats["hdg_err_deg"] is not None else _mean(train_hdg)

    recent_penalty_hike = False
    if changes:
        for ch in changes[-15:]:
            if (ch.get("accepted") and ch.get("kind") == "reward"
                    and isinstance(ch.get("old"), (int, float))
                    and isinstance(ch.get("applied"), (int, float))
                    and float(ch["applied"]) > float(ch["old"])
                    and str(ch.get("name")) not in ("survival_bonus", "w_success_bonus", "w_progress", "w_hold")):
                recent_penalty_hike = True
                break

    suggestions: List[Dict[str, Any]] = []
    seen: set[str] = set()

    def add(w: str, target: float, reason: str, max_up: float = 1.4, min_down: float = 0.7) -> None:
        if w in seen or w not in REWARD_BOUNDS:
            return
        lo, hi = REWARD_BOUNDS[w]
        cur = float(current.get(w, 0.0))
        if cur > 1e-6:
            target = min(cur * max_up, max(cur * min_down, target))
        s = float(min(hi, max(lo, target)))
        if abs(s - cur) <= max(1e-6, 0.03 * max(abs(cur), 1.0)):
            return
        seen.add(w)
        suggestions.append({
            "name": w,
            "current": round(cur, 4),
            "suggested": round(s, 4),
            "reason": reason,
            "bounds": [lo, hi],
        })

    # Режим перегруза штрафов: шаг отрицательный, эпизоды короткие или выживаемость просела
    over_penalized = (
        (net_step < -1.5)
        or (ep_len_mean is not None and ep_len_mean < 220.0)
        or (min_surv is not None and min_surv < 0.80)
    )

    if over_penalized:
        surv = current.get("survival_bonus", 0.3)
        if surv < 1.5:
            add("survival_bonus", max(surv * 1.35, 0.35),
                f"net_reward={net_step:.2f}/шаг"
                + (f", ep_len={ep_len_mean:.0f}" if ep_len_mean is not None else "")
                + (f", min_surv={min_surv:.2f}" if min_surv is not None else "")
                + ": поднять бонус выживания против раннего обрыва эпизода",
                max_up=1.5)

        # Ослабляем самые тяжёлые штрафы, которые давят net_step_reward вниз
        heavy_candidates: List[Tuple[float, str, str]] = []
        for term_k, label in _HEAVY_PENALTY_LABELS.items():
            w_k = _TERM_TO_WEIGHT.get(term_k)
            if not w_k or term_k not in means or w_k not in current:
                continue
            cur_w = current[w_k]
            lo_b, _ = REWARD_BOUNDS[w_k]
            if means[term_k] < -0.35 and cur_w > max(lo_b + 0.1, 0.25):
                heavy_candidates.append((means[term_k], w_k, f"{label} даёт {means[term_k]:.2f}/шаг при весе {cur_w:.2f} — разгрузить"))
        for _, w_k, reason in sorted(heavy_candidates)[:4]:
            add(w_k, current[w_k] * 0.8, reason, min_down=0.72)

        # Если track заметно давит в отрицательном бюджете, аккуратно разгружаем пропорционально
        if means.get("track", 0.0) < -1.5:
            for w_k in ("w_alt", "w_spd", "w_hdg"):
                cur_w = current.get(w_k, 0.0)
                if cur_w > 0.45:
                    add(w_k, cur_w * 0.82,
                        f"track={means['track']:.2f}/шаг перегружает суммарный штраф — мягко снизить",
                        min_down=0.75)

    else:
        # Выживаемость и баланс в норме: точечно настраиваем оси трекинга по реальным физическим ошибкам
        alt_delta = _half_delta(train_alt)
        spd_delta = _half_delta(train_spd)
        hdg_delta = _half_delta(train_hdg)

        if alt_err is not None and alt_err > 12.0 and (alt_delta is None or alt_delta > -2.0):
            cur_w = current.get("w_alt", 1.0)
            factor = min(1.35, 1.0 + 0.15 * (alt_err - 10.0) / 20.0)
            add("w_alt", max(cur_w * factor, 0.5),
                f"ошибка высоты {alt_err:.1f} м (> 12 м): усилить удержание высоты")

        if spd_err is not None and spd_err > 3.5 and (spd_delta is None or spd_delta > -0.5):
            cur_w = current.get("w_spd", 0.5)
            factor = min(1.35, 1.0 + 0.15 * (spd_err - 3.0) / 4.0)
            add("w_spd", max(cur_w * factor, 0.3),
                f"ошибка скорости {spd_err:.2f} м/с (> 3.5 м/с): усилить контроль скорости")

        if hdg_err is not None and hdg_err > 7.0 and (hdg_delta is None or hdg_delta > -1.0):
            cur_w = current.get("w_hdg", 2.0)
            factor = min(1.35, 1.0 + 0.15 * (hdg_err - 6.0) / 15.0)
            add("w_hdg", max(cur_w * factor, 0.8),
                f"ошибка курса {hdg_err:.1f}° (> 7°): усилить наведение по курсу")

        # Контроль патологий только по де-взвешенному физическому сигналу
        if not (regression_detected and recent_penalty_hike):
            for term_k, w_k, hi_th, lo_th, label in _PATHOLOGY_SPECS:
                raw_v = raw_terms.get(term_k)
                if raw_v is None:
                    continue
                cur_w = current.get(w_k, 0.0)
                _, hi_b = REWARD_BOUNDS[w_k]
                if raw_v > hi_th and cur_w < 0.9 * hi_b:
                    ratio = min(1.35, 1.0 + 0.2 * min(2.0, (raw_v - hi_th) / max(hi_th, 1e-6)))
                    add(w_k, max(cur_w * ratio, 0.2),
                        f"{label} выше порога (raw={raw_v:.4f} > {hi_th:.4f}): усилить демпфирование")
                elif raw_v < lo_th and cur_w > 0.6 * hi_b:
                    add(w_k, cur_w * 0.82,
                        f"{label} в норме (raw={raw_v:.4f} < {lo_th:.4f}) при высоком весе {cur_w:.2f}: слегка ослабить")

        if last_score is not None and last_score < 0.65:
            if goal_frac is not None and goal_frac < 0.25:
                add("w_progress", current.get("w_progress", 10.0) * 1.2,
                    f"eval={last_score:.3f}, в допуске {goal_frac * 100:.1f}% шагов: усилить сигнал приближения")
                add("w_success_bonus", current.get("w_success_bonus", 100.0) * 1.2,
                    f"eval={last_score:.3f}: повысить награду за завершение цели")

    # Арифметический прогноз нового net_step_reward при неизменной физике
    delta_net = 0.0
    for s in suggestions:
        w_name = s["name"]
        dw = s["suggested"] - s["current"]
        if w_name == "survival_bonus":
            delta_net += dw
        elif w_name in ("w_alt", "w_spd", "w_hdg"):
            w_sum = max(current.get("w_alt", 0.0) + current.get("w_spd", 0.0) + current.get("w_hdg", 0.0), 1e-6)
            if "track" in means:
                delta_net += dw * (means["track"] / w_sum)
        elif w_name == "w_progress" and "progress" in means and current.get("w_progress", 0.0) > 1e-6:
            delta_net += dw * (means["progress"] / current["w_progress"])
        else:
            for tk, wk in _TERM_TO_WEIGHT.items():
                if wk == w_name and tk in raw_terms:
                    delta_net += -dw * raw_terms[tk]
                    break

    predicted_net_step = net_step + delta_net

    if len(window) >= 30 and len(eval_scores_clean) >= 3:
        confidence = "high"
    elif len(window) >= 10:
        confidence = "medium"
    else:
        confidence = "low"

    summary_parts: List[str] = []
    if regression_detected and best_score is not None and last_score is not None:
        summary_parts.append(
            f"Регрессия eval {best_score:.3f} → {last_score:.3f} (−{regression:.3f}); "
            + ("после недавнего усиления штрафов политика просела — откатитесь к best.pt или разгрузите веса."
               if recent_penalty_hike else "проверьте best.pt и снизьте lr/штрафы.")
        )
    elif eval_slope is not None and last_score is not None:
        trend_word = "растёт" if eval_slope > 0.005 else ("падает" if eval_slope < -0.005 else "на плато")
        summary_parts.append(f"Eval {last_score:.3f} ({trend_word}, Δ/eval {eval_slope:+.3f}).")

    summary_parts.append(
        f"Баланс шага: +{pos_step:.2f} / {neg_step:.2f} = {net_step:+.2f}"
        + (f" → прогноз {predicted_net_step:+.2f}" if suggestions else "")
        + "."
    )
    if ev_stats["bottleneck_stages"]:
        summary_parts.append("Слабые этапы: s" + ", s".join(ev_stats["bottleneck_stages"]) + ".")

    physical = {
        "rms_beta_deg": round(math.sqrt(raw_terms["sideslip"]) * RAD2DEG, 2) if "sideslip" in raw_terms else None,
        "rms_rud": round(math.sqrt(raw_terms["rudder"]), 3) if "rudder" in raw_terms else None,
        "rms_roll_rate_rad_s": round(math.sqrt(raw_terms["roll_rate"]), 3) if "roll_rate" in raw_terms else None,
        "raw_cross": round(raw_terms["cross"], 4) if "cross" in raw_terms else None,
        "raw_smooth": round(raw_terms["smooth"], 4) if "smooth" in raw_terms else None,
        "goal_frac": round(goal_frac, 4) if goal_frac is not None else None,
        "hold_frac": round(hold_frac, 4) if hold_frac is not None else None,
        "alt_err_m": round(alt_err, 2) if alt_err is not None else None,
        "spd_err_ms": round(spd_err, 2) if spd_err is not None else None,
        "hdg_err_deg": round(hdg_err, 2) if hdg_err is not None else None,
        "ep_length": round(ep_len_mean, 1) if ep_len_mean is not None else None,
        "ep_length_delta": round(ep_len_delta, 1) if ep_len_delta is not None else None,
    }

    return {
        "run": run_name,
        "means": {k: round(v, 4) for k, v in sorted(means.items())},
        "last_eval_score": round(last_score, 4) if last_score is not None else None,
        "suggestions": suggestions[:12],
        "forecast": {
            "confidence": confidence,
            "summary": " ".join(summary_parts),
            "net_step_reward": round(net_step, 4),
            "predicted_net_step_reward": round(predicted_net_step, 4),
            "pos_step_reward": round(pos_step, 4),
            "neg_step_reward": round(neg_step, 4),
            "eval_best_score": round(best_score, 4) if best_score is not None else None,
            "eval_last_score": round(last_score, 4) if last_score is not None else None,
            "eval_trend_per_eval": round(eval_slope, 4) if eval_slope is not None else None,
            "regression_detected": regression_detected,
            "min_survival": round(min_surv, 4) if min_surv is not None else None,
            "bottleneck_stages": ev_stats["bottleneck_stages"],
            "over_penalized": over_penalized,
            "physical": physical,
        },
    }
