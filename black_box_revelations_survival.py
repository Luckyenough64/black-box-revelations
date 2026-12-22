"""Survival-пайплайны Black Box Revelations.

Модуль отделяет Kaplan-Meier и Cox Proportional Hazards от основного файла и
содержит диагностики для постановок time-to-event.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd

from black_box_revelations_common import (
    CAUSAL_HEURISTIC_THRESHOLDS,
    _column_semantic_text,
    _dedupe,
    _round_float,
)
from black_box_revelations_table_ops import (
    safe_nunique as _safe_nunique,
    safe_unique_values as _safe_unique_values,
)


def _build_survival_pipeline(
    df: pd.DataFrame,
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> dict[str, Any] | None:
    duration = _find_duration_column(profile)
    event = _find_event_column(profile)
    if not duration and not event:
        return None
    if duration and not event and duration.lower().startswith("ttm"):
        return None
    if not duration or not event:
        return None
    if not _duration_event_pair_plausible(duration, event):
        return None

    selected_columns = _dedupe([duration, event, *roles["control_candidates"][:4]])
    work = df[selected_columns].dropna().copy()
    if len(work) < 30:
        return _stopped_survival_pipeline(duration, event, "мало строк после удаления пропусков")
    if _safe_nunique(work[event], dropna=True) != 2:
        return _stopped_survival_pipeline(duration, event, "event должен быть бинарным")
    work[duration] = work[duration].astype(float)
    if (work[duration] <= 0).mean() > 0.05:
        return _stopped_survival_pipeline(duration, event, "duration должен быть положительным почти во всех строках")

    event_values = sorted(_safe_unique_values(work[event], dropna=True), key=lambda item: str(item))
    event_value = event_values[-1]
    work["_event"] = (work[event] == event_value).astype(int)
    event_count = int(work["_event"].sum())
    if event_count < 10:
        return _stopped_survival_pipeline(duration, event, "слишком мало событий для KM/Cox")

    km_rows = _kaplan_meier_rows(work[duration], work["_event"])
    covariates = [
        name
        for name in roles["control_candidates"][:4]
        if name not in {duration, event} and name in profile["numeric_columns"]
    ]
    return {
        "id": "survival",
        "title": "Исследование: Kaplan-Meier",
        "method": "Kaplan-Meier",
        "calculation_scope": "kaplan_meier_curve",
        "status": "ready",
        "score": 92,
        "score_reasons": [
            f"Найдены duration={duration!r} и event={event!r}.",
            f"Событий: {event_count}.",
            "Рассчитана Kaplan-Meier кривая; Cox при наличии факторов строится отдельным пайплайном.",
        ],
        "question": f"Как меняется вероятность не наступления события {event!r} по мере роста {duration!r}?",
        "sample_size": int(len(work)),
        "metrics": {
            "duration": duration,
            "event": event,
            "events": event_count,
            "censored": int(len(work) - event_count),
            "cox_fitted": False,
            "cox_candidate_covariates": covariates,
        },
        "uncertainty": {
            "available": True,
            "method": "95% интервалы Гринвуда для кривой Kaplan-Meier",
            "confidence_level": 0.95,
        },
        "practical_significance": "Смотрите на абсолютную вероятность не встретить событие к предметно важному сроку и на ширину интервала.",
        "result_table": km_rows,
        "chart": [{"label": str(row["time"]), "value": row["survival"] * 100} for row in km_rows[:8]],
        "code": "\n".join(
            [
                "from lifelines import KaplanMeierFitter, CoxPHFitter",
                f"work = df[[{duration!r}, {event!r}]].dropna().copy()",
                f"kmf = KaplanMeierFitter().fit(work[{duration!r}], event_observed=work[{event!r}])",
                "kmf.survival_function_.head()",
                "# Для Cox добавь covariates и проверь proportional hazards.",
            ]
        ),
        "how_to_read": [
            "Survival показывает вероятность дожить до времени без события.",
            "KM хорошо подходит для первичного описания time-to-event.",
            "Cox рассчитывается отдельно и отвечает на другой вопрос: как факторы связаны с интенсивностью события.",
        ],
        "cautions": [
            "Duration должен измеряться от понятного старта до события или цензуры.",
            "Event должен означать одно и то же событие во всех строках.",
            "Для Cox нужно отдельно проверить proportional hazards.",
        ],
    }


def _build_cox_pipeline(
    df: pd.DataFrame,
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> dict[str, Any] | None:
    """Строит Cox PH-модель и проверяет приближённую proportional hazards диагностику."""
    duration = _find_duration_column(profile)
    event = _find_event_column(profile)
    if not duration or not event:
        return None
    if not _duration_event_pair_plausible(duration, event):
        return None
    covariates = _dedupe([
        name
        for name in [*roles["treatment_candidates"][:1], *roles["control_candidates"][:6]]
        if name not in {duration, event}
        and name in profile["numeric_columns"]
        and not _column_is_constant(profile, name)
    ])[:4]
    if not covariates:
        return None
    work = df[[duration, event, *covariates]].dropna().copy()
    work[duration] = pd.to_numeric(work[duration], errors="coerce")
    work = work.dropna(subset=[duration])
    if len(work) < 30:
        return _stopped_cox_pipeline(duration, event, covariates, "недостаточно строк для Cox-модели")
    if bool((work[duration] <= 0).any()):
        return _stopped_cox_pipeline(
            duration,
            event,
            covariates,
            "duration должна быть строго положительной для каждой строки",
        )
    event_values = sorted(_safe_unique_values(work[event], dropna=True), key=lambda item: str(item))
    if len(event_values) != 2:
        return _stopped_cox_pipeline(duration, event, covariates, "event должен быть бинарным")
    work["_event"] = (work[event] == event_values[-1]).astype(int)
    events = int(work["_event"].sum())
    events_per_parameter = events / len(covariates)
    event_ratio = {
        "events": events,
        "parameters": len(covariates),
        "events_per_parameter": _round_float(events_per_parameter),
        "threshold": 10,
        "decision": "failed" if events_per_parameter < 10 else "ok",
    }
    if events_per_parameter < 10:
        stopped = _stopped_cox_pipeline(duration, event, covariates, "слишком мало событий на параметр")
        stopped["metrics"]["events_per_parameter"] = event_ratio
        return stopped

    x_frame = work[covariates].astype(float)
    means = x_frame.mean()
    stds = x_frame.std(ddof=0).replace(0, 1.0)
    x = ((x_frame - means) / stds).to_numpy(dtype=float)
    durations = work[duration].to_numpy(dtype=float)
    statuses = work["_event"].to_numpy(dtype=int)
    ties = _cox_ties_diagnostic(durations, statuses)
    fit = _fit_cox_partial_likelihood(durations, statuses, x)
    ph = _cox_ph_diagnostic(durations, statuses, fit.get("schoenfeld_residuals"), covariates, x)
    unstable = (
        not fit["converged"]
        or not np.isfinite(fit["beta"]).all()
        or not np.isfinite(fit["std_errors"]).all()
        or ties["decision"] == "failed"
        or ph["decision"] in {"failed", "insufficient"}
    )
    rows = []
    if not unstable:
        for name, beta, std_error in zip(covariates, fit["beta"], fit["std_errors"]):
            rows.append(
                {
                    "covariate": name,
                    "hazard_ratio": _round_float(math.exp(float(beta))),
                    "ci_low": _round_float(math.exp(float(beta - 1.96 * std_error))),
                    "ci_high": _round_float(math.exp(float(beta + 1.96 * std_error))),
                    "p_value": _round_float(math.erfc(abs(float(beta / std_error)) / math.sqrt(2)) if std_error > 0 else 1.0),
                    "scale": "на одно стандартное отклонение",
                }
            )
    return {
        "id": "cox",
        "title": "Исследование: Cox Proportional Hazards",
        "method": "Cox Proportional Hazards",
        "calculation_scope": "cox_ph_standardized_covariates",
        "status": "stopped" if unstable else "ready",
        "score": 88 if not unstable else 20,
        "score_reasons": [
            f"Событий: {events}; факторов: {len(covariates)}.",
            f"Событий на параметр: {_round_float(events_per_parameter)}.",
            f"Диагностика совпадающих времён: {ties['decision']}.",
            f"PH-диагностика: {ph['decision']}.",
        ],
        "question": f"Как факторы {covariates} связаны с интенсивностью события {event!r} во времени?",
        "sample_size": int(len(work)),
        "metrics": {
            "fit": {
                "backend": "NumPy partial likelihood, Breslow ties",
                "converged": fit["converged"],
                "iterations": fit["iterations"],
                "decision": "failed" if not fit["converged"] else "ok",
            },
            "events_per_parameter": event_ratio,
            "ties": ties,
            "proportional_hazards": ph,
            "coefficients_interpretable": not unstable,
        },
        "uncertainty": {
            "available": not unstable,
            "method": "95% Wald-интервалы hazard ratio Cox PH",
            "confidence_level": 0.95 if not unstable else None,
        },
        "result_table": rows if not unstable else [{"decision": "остановить", "reason": "Cox не прошёл сходимость, диагностику совпадающих времён или proportional hazards."}],
        "chart": [{"label": row["covariate"], "value": row["hazard_ratio"]} for row in rows],
        "code": "\n".join(
            [
                "from statsmodels.duration.hazard_regression import PHReg",
                f"work = df[[{duration!r}, {event!r}, *{covariates!r}]].dropna().copy()",
                f"model = PHReg(work[{duration!r}], work[{covariates!r}], status=work[{event!r}]).fit()",
                "# Проверьте proportional hazards по остаткам Шёнфельда.",
            ]
        ),
        "how_to_read": [
            "Hazard ratio выше 1 связан с большей мгновенной интенсивностью события; ниже 1 — с меньшей.",
            "Коэффициенты стандартизированы и относятся к изменению фактора на одно стандартное отклонение.",
            "Cox описывает условную ассоциацию интенсивностей и не доказывает причинный эффект.",
        ],
        "cautions": [
            "Нарушение proportional hazards требует stratified или time-varying модели.",
            "Старт наблюдения, событие и цензура должны иметь единый предметный смысл.",
            "При малом числе событий коэффициенты и интервалы нестабильны.",
            "При большом числе совпадающих времён Breslow-аппроксимация может заметно смещать hazard ratio; используйте Efron или специализированную библиотеку.",
        ],
    }


def _cox_ties_diagnostic(durations: np.ndarray, statuses: np.ndarray) -> dict[str, Any]:
    """Оценивает, достаточно ли безопасна Breslow-аппроксимация совпадающих времён."""
    event_durations = durations[statuses == 1]
    if event_durations.size == 0:
        return {"calculated": False, "decision": "insufficient", "approximation": "Breslow"}
    _, counts = np.unique(event_durations, return_counts=True)
    tied_events = int(counts[counts > 1].sum())
    total_events = int(event_durations.size)
    max_tied_events = int(counts.max())
    tied_event_share = tied_events / total_events
    max_tied_event_share = max_tied_events / total_events
    if max_tied_event_share >= CAUSAL_HEURISTIC_THRESHOLDS["cox_ties_failure_max_share"]:
        decision = "failed"
    elif tied_event_share >= CAUSAL_HEURISTIC_THRESHOLDS["cox_ties_warning_share"]:
        decision = "warning"
    else:
        decision = "ok"
    return {
        "calculated": True,
        "approximation": "Breslow",
        "events": total_events,
        "unique_event_times": int(len(counts)),
        "tied_events": tied_events,
        "tied_event_share": _round_float(tied_event_share),
        "max_tied_events_at_one_time": max_tied_events,
        "max_tied_event_share": _round_float(max_tied_event_share),
        "warning_share_threshold": CAUSAL_HEURISTIC_THRESHOLDS["cox_ties_warning_share"],
        "failure_max_share_threshold": CAUSAL_HEURISTIC_THRESHOLDS["cox_ties_failure_max_share"],
        "decision": decision,
    }


def _fit_cox_partial_likelihood(
    durations: np.ndarray,
    statuses: np.ndarray,
    x: np.ndarray,
) -> dict[str, Any]:
    """Оценивает Cox PH через частичное правдоподобие с Breslow ties."""
    beta = np.zeros(x.shape[1], dtype=float)
    # При совпадениях времени берём конец блока, включая цензуру в тот же момент.
    order = np.argsort(-durations, kind="stable")
    times = durations[order]
    z = x[order]
    events = np.flatnonzero(statuses[order] == 1)
    ends = np.searchsorted(-times, -times[events], side="right") - 1
    converged = False

    def moments(coefficients):
        weights = np.exp(np.clip(z @ coefficients, -30, 30))
        mass = np.cumsum(weights)[ends]
        means = np.empty((len(events), z.shape[1]))
        for j in range(z.shape[1]):
            means[:, j] = np.cumsum(weights * z[:, j])[ends] / mass
        return weights, mass, means

    for iteration in range(1, 61):
        weights, mass, means = moments(beta)
        gradient = (z[events] - means).sum(axis=0)
        information = np.empty((len(beta), len(beta)))
        for j in range(len(beta)):
            for k in range(j + 1):
                second = np.cumsum(weights * z[:, j] * z[:, k])[ends] / mass
                information[j, k] = information[k, j] = (second - means[:, j] * means[:, k]).sum()
        step = np.linalg.pinv(information) @ gradient
        beta += step
        if np.max(np.abs(step)) < 1e-7:
            converged = True
            break
    std_errors = np.sqrt(np.maximum(np.diag(np.linalg.pinv(information)), 0.0))
    _, _, means = moments(beta)
    ascending = np.argsort(times[events], kind="stable")
    residual_rows = np.column_stack((times[events], z[events] - means))[ascending]
    return {
        "beta": beta,
        "std_errors": std_errors,
        "converged": converged,
        "iterations": iteration,
        "schoenfeld_residuals": residual_rows,
    }


def _cox_ph_diagnostic(
    durations: np.ndarray,
    statuses: np.ndarray,
    residual_rows: np.ndarray | list[tuple[float, np.ndarray]] | None,
    covariates: list[str],
    x: np.ndarray | None = None,
) -> dict[str, Any]:
    """Ищет временной тренд остатков Шёнфельда как приближённый PH-тест."""
    if bool((durations <= 0).any()):
        return {
            "calculated": False,
            "decision": "failed",
            "reason": "PH-диагностика требует строго положительного времени до события или цензуры.",
            "rows": [],
        }
    if residual_rows is None or not len(residual_rows) or int(statuses.sum()) < 20:
        return {"calculated": False, "decision": "insufficient", "rows": []}
    if isinstance(residual_rows, np.ndarray):
        times = np.log(residual_rows[:, 0])
        residuals = residual_rows[:, 1:]
    else:
        times = np.log(np.array([row[0] for row in residual_rows], dtype=float))
        residuals = np.vstack([row[1] for row in residual_rows])
    rows = []
    failed = False
    for index, name in enumerate(covariates):
        values = residuals[:, index]
        correlation = 0.0 if float(values.std()) == 0 else float(np.corrcoef(times, values)[0, 1])
        correlation = 0.0 if not np.isfinite(correlation) else correlation
        decision = "failed" if abs(correlation) >= 0.3 else "warning" if abs(correlation) >= 0.2 else "ok"
        failed = failed or decision == "failed"
        rows.append({"covariate": name, "time_residual_correlation": _round_float(correlation), "decision": decision})
    event_time_separation = _cox_event_time_separation_diagnostic(durations, statuses, x, covariates)
    failed = failed or event_time_separation["decision"] == "failed"
    return {
        "calculated": True,
        "max_abs_time_residual_correlation": _round_float(max(abs(float(row["time_residual_correlation"])) for row in rows)),
        "threshold": 0.3,
        "decision": "failed" if failed else "ok",
        "rows": rows,
        "event_time_separation": event_time_separation,
    }


def _cox_event_time_separation_diagnostic(
    durations: np.ndarray,
    statuses: np.ndarray,
    x: np.ndarray | None,
    covariates: list[str],
) -> dict[str, Any]:
    """Ловит грубое разделение event-times по ковариате как PH safety-stop."""
    if x is None or x.size == 0:
        return {"calculated": False, "decision": "insufficient", "rows": []}
    event_mask = statuses == 1
    event_times = durations[event_mask]
    if event_times.size < 20:
        return {"calculated": False, "decision": "insufficient", "rows": []}
    log_times = np.log(event_times.astype(float))
    event_x = x[event_mask]
    rows: list[dict[str, Any]] = []
    failed = False
    for index, name in enumerate(covariates):
        values = event_x[:, index]
        if float(values.std()) == 0:
            correlation = 0.0
        else:
            correlation = float(np.corrcoef(log_times, values)[0, 1])
        correlation = 0.0 if not np.isfinite(correlation) else correlation
        decision = "failed" if abs(correlation) >= 0.75 else "warning" if abs(correlation) >= 0.6 else "ok"
        failed = failed or decision == "failed"
        rows.append(
            {
                "covariate": name,
                "event_time_covariate_correlation": _round_float(correlation),
                "decision": decision,
            }
        )
    return {
        "calculated": True,
        "max_abs_event_time_covariate_correlation": _round_float(
            max(abs(float(row["event_time_covariate_correlation"])) for row in rows)
        ),
        "threshold": 0.75,
        "decision": "failed" if failed else "ok",
        "rows": rows,
    }


def _stopped_cox_pipeline(
    duration: str | None,
    event: str | None,
    covariates: list[str],
    reason: str,
) -> dict[str, Any]:
    """Возвращает безопасную остановку Cox без коэффициентов."""
    return {
        "id": "cox",
        "title": "Навигатор остановил Cox Proportional Hazards",
        "method": "Cox Proportional Hazards",
        "status": "stopped",
        "score": 20,
        "score_reasons": [reason],
        "question": "Можно ли безопасно интерпретировать Cox PH-модель?",
        "sample_size": 0,
        "metrics": {
            "duration": duration,
            "event": event,
            "covariates": covariates,
            "coefficients_interpretable": False,
        },
        "result_table": [{"decision": "остановить", "reason": reason}],
        "chart": [],
        "code": "# Cox остановлен: проверьте события, ковариаты и proportional hazards.",
        "how_to_read": ["Это методологическая остановка, а не содержательный результат."],
        "cautions": ["Не интерпретировать hazard ratio остановленной модели."],
    }


def _find_duration_column(profile: dict[str, Any]) -> str | None:
    explicit = (profile.get("context_hints") or {}).get("duration")
    if explicit and explicit in profile["numeric_columns"]:
        return str(explicit)
    candidates = []
    cards = {card["name"]: card for card in profile["column_cards"]}
    for name in profile["numeric_columns"]:
        text = _column_semantic_text(cards[name])
        if re.search(r"(duration|tenure|survival|time_to|days_to|hours_to|ttm|lifetime)", text):
            candidates.append(name)
    return candidates[0] if candidates else None


def _duration_event_pair_plausible(duration: str, event: str) -> bool:
    """Отсекает неоднозначный стаж, если событие не похоже на уход или отказ."""
    if "tenure" not in duration.lower():
        return True
    return bool(re.search(r"(churn|death|fail|failure|exit|leave|attrition)", event, re.I))


def _column_is_constant(profile: dict[str, Any], name: str) -> bool:
    """Проверяет константность колонки по детерминированному профилю."""
    return any(
        card["name"] == name and bool(card.get("is_constant"))
        for card in profile["column_cards"]
    )


def _find_event_column(profile: dict[str, Any]) -> str | None:
    explicit = (profile.get("context_hints") or {}).get("event")
    if explicit and explicit in profile["binary_columns"]:
        return str(explicit)
    cards = {card["name"]: card for card in profile["column_cards"]}
    for name in profile["binary_columns"]:
        text = _column_semantic_text(cards[name])
        if re.search(r"(event|churn|death|fail|failure|converted|conversion|resolved|closed)", text):
            return name
    return None


def _stopped_survival_pipeline(duration: str | None, event: str | None, reason: str) -> dict[str, Any]:
    return {
        "id": "survival-stopped",
        "title": "Навигатор остановил survival-анализ",
        "method": "Kaplan-Meier",
        "status": "stopped",
        "score": 20,
        "score_reasons": [reason, "Для KM/Cox нужны duration и бинарный event."],
        "question": "Можно ли честно поставить time-to-event анализ?",
        "sample_size": 0,
        "metrics": {"duration": duration, "event": event},
        "result_table": [{"check": "survival preflight", "decision": "остановить", "reason": reason}],
        "chart": [],
        "code": "# Survival-анализ остановлен: проверь duration/event поля.",
        "how_to_read": ["Это preflight-остановка."],
        "cautions": ["Не использовать KM/Cox без duration и event."],
    }


def _kaplan_meier_rows(duration: pd.Series, event: pd.Series) -> list[dict[str, Any]]:
    data = pd.DataFrame({"duration": duration.astype(float), "event": event.astype(int)})
    table = data.groupby("duration", sort=True)["event"].agg(["size", "sum"])
    table["risk"] = table["size"].iloc[::-1].cumsum().iloc[::-1]
    survival = 1.0
    greenwood_sum = 0.0
    rows: list[dict[str, Any]] = []
    for time, row in table.loc[table["sum"] > 0].head(12).iterrows():
        at_risk = int(row["risk"])
        events = int(row["sum"])
        if at_risk <= 0:
            continue
        survival *= 1 - events / at_risk
        if at_risk > events:
            greenwood_sum += events / (at_risk * (at_risk - events))
        ci_low, ci_high = _greenwood_log_log_interval(survival, greenwood_sum)
        rows.append(
            {
                "time": _round_float(time),
                "at_risk": at_risk,
                "events": events,
                "survival": _round_float(survival),
                "ci_low": _round_float(ci_low),
                "ci_high": _round_float(ci_high),
            }
        )
    return rows


def _greenwood_log_log_interval(survival: float, greenwood_sum: float) -> tuple[float, float]:
    if survival <= 0:
        return 0.0, 0.0
    if survival >= 1 or greenwood_sum <= 0:
        return survival, survival
    log_survival = math.log(survival)
    standard_error = math.sqrt(greenwood_sum) / abs(log_survival)
    center = math.log(-log_survival)
    lower = math.exp(-math.exp(center + 1.96 * standard_error))
    upper = math.exp(-math.exp(center - 1.96 * standard_error))
    return max(0.0, min(survival, lower)), min(1.0, max(survival, upper))


