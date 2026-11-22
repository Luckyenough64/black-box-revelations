"""Причинные design-пайплайны Black Box Revelations.

Здесь живут компактные MVP-реализации IV, RD, ITS и Synthetic Control, а также
эвристики поиска их специальных колонок. Модуль не импортирует монолит и может
тестироваться отдельно.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype

from black_box_revelations_causal_common import (
    _numeric_controls,
    _stopped_causal_pipeline,
)
from black_box_revelations_common import (
    CAUSAL_HEURISTIC_THRESHOLDS,
    _column_unique_count,
    _column_semantic_text,
    _first,
    _round_float,
)
from black_box_revelations_regression import _fit_ols_specification
from black_box_revelations_stats import student_t_cdf, student_t_ppf
from black_box_revelations_table_ops import (
    safe_nunique as _safe_nunique,
    safe_unique_values as _safe_unique_values,
)


def _find_instrument_candidate_with_source(
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> tuple[str | None, str]:
    """Возвращает кандидат инструмента и происхождение этого решения."""
    explicit = (profile.get("context_hints") or {}).get("instrument")
    if explicit:
        return str(explicit), "research_context"
    excluded = set(roles["outcome_candidates"][:3] + roles["treatment_candidates"][:1])
    for card in profile["column_cards"]:
        name = str(card["name"])
        text = _column_semantic_text(card)
        if name in excluded:
            continue
        if re.search(r"(unit|_id$|^id$)", text):
            continue
        if re.search(r"(instrument|iv_|assignment|eligibility|eligible|lottery|random|encouragement|distance)", text):
            return name, "name_heuristic"
    return None, "not_found"


def _find_instrument_candidate(profile: dict[str, Any], roles: dict[str, list[str]]) -> str | None:
    """Сохраняет прежний внутренний интерфейс поиска инструмента."""
    return _find_instrument_candidate_with_source(profile, roles)[0]


def _find_running_variable_candidate(profile: dict[str, Any], roles: dict[str, list[str]]) -> str | None:
    explicit = (profile.get("context_hints") or {}).get("running_variable")
    if explicit and explicit in profile["numeric_columns"]:
        return str(explicit)
    excluded = set(roles["outcome_candidates"][:1] + roles["treatment_candidates"][:1])
    for name in profile["numeric_columns"]:
        text = name.lower()
        if name in excluded:
            continue
        if _column_unique_count(profile, name) < 10:
            continue
        if re.search(r"(running|score|rank|rating|eligibility)", text):
            return name
    return None


def _find_intervention_candidate(profile: dict[str, Any]) -> str | None:
    explicit = (profile.get("context_hints") or {}).get("intervention")
    if explicit:
        return str(explicit)
    for card in profile["column_cards"]:
        name = str(card["name"])
        if re.search(r"(intervention|launch|release|rollout|policy|campaign|experiment_start|event_date|after_|post_)", _column_semantic_text(card), re.I):
            return name
    return None


def _build_iv_pipeline(
    df: pd.DataFrame,
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> dict[str, Any] | None:
    """Оценивает компактный 2SLS и останавливает слабый инструмент."""
    outcome = _first(roles["outcome_candidates"])
    treatment = _first(roles["treatment_candidates"])
    instrument, instrument_source = _find_instrument_candidate_with_source(profile, roles)
    if not outcome or not treatment or not instrument:
        return None
    if not all(name in profile["numeric_columns"] for name in [outcome, treatment, instrument]):
        return None
    controls = _numeric_controls(profile, roles, {outcome, treatment, instrument}, limit=4)
    work = df[[outcome, treatment, instrument, *controls]].dropna().copy()
    question = f"Каков локальный эффект {treatment!r} на {outcome!r}, вызванный изменением {instrument!r}?"
    if (
        len(work) < CAUSAL_HEURISTIC_THRESHOLDS["iv_min_rows"]
        or _safe_nunique(work[instrument], dropna=True) < 2
        or _safe_nunique(work[treatment], dropna=True) < 2
    ):
        return _stopped_causal_pipeline(
            "Instrumental Variables", "iv-2sls", question,
            "Для 2SLS недостаточно строк или вариации инструмента и воздействия.",
            {"rows_used": len(work), "outcome": outcome, "treatment": treatment, "instrument": instrument},
        )
    first_design = np.column_stack(
        [np.ones(len(work)), work[[instrument, *controls]].astype(float).to_numpy()]
    )
    first_names = ["const", instrument, *controls]
    first = _fit_ols_specification(
        work[treatment].astype(float).to_numpy(), first_design, first_names, clusters=None
    )
    if not first:
        return _stopped_causal_pipeline(
            "Instrumental Variables", "iv-2sls", question, "Первый этап 2SLS численно неустойчив.",
            {"rows_used": len(work), "outcome": outcome, "treatment": treatment, "instrument": instrument},
        )
    first_row = first["coefficient_map"][instrument]
    first_t = 0.0 if not first_row["std_error"] else float(first_row["coef"]) / float(first_row["std_error"])
    first_f = first_t ** 2
    strength_tier = _iv_strength_tier(first_f)
    predicted_treatment = first["fitted"]
    second_design = np.column_stack(
        [np.ones(len(work)), predicted_treatment, work[controls].astype(float).to_numpy()]
    )
    second = _fit_ols_specification(
        work[outcome].astype(float).to_numpy(),
        second_design,
        ["const", "predicted_treatment", *controls],
        clusters=None,
    )
    weak = first_f < CAUSAL_HEURISTIC_THRESHOLDS["iv_min_first_stage_f"] or second is None
    metrics = {
        "outcome": outcome,
        "treatment": treatment,
        "instrument": instrument,
        "instrument_source": instrument_source,
        "controls": controls,
        "rows_used": len(work),
        "first_stage": {
            "coefficient": first_row["coef"],
            "f_statistic": _round_float(first_f),
            "strength_tier": strength_tier,
            "warning_threshold": CAUSAL_HEURISTIC_THRESHOLDS["iv_warning_first_stage_f"],
            "strong_threshold": CAUSAL_HEURISTIC_THRESHOLDS["iv_strong_first_stage_f"],
            "decision": "failed" if first_f < CAUSAL_HEURISTIC_THRESHOLDS["iv_min_first_stage_f"] else "ok",
        },
        "external_assumptions_not_tested": ["ограничение исключения", "независимость инструмента", "монотонность"],
    }
    if weak:
        return _stopped_causal_pipeline(
            "Instrumental Variables", "iv-2sls", question,
            f"Инструмент слабый или второй этап неустойчив: F первого этапа = {_round_float(first_f)}; ориентир MVP — не ниже {CAUSAL_HEURISTIC_THRESHOLDS['iv_min_first_stage_f']:g}.",
            metrics,
        )
    actual_design = np.column_stack(
        [np.ones(len(work)), work[treatment].astype(float).to_numpy(), work[controls].astype(float).to_numpy()]
    )
    robust_effect = _fit_2sls_hc0_effect(
        work[outcome].astype(float).to_numpy(),
        actual_design,
        second_design,
    )
    effect = robust_effect or second["coefficient_map"]["predicted_treatment"]
    metrics["second_stage"] = effect
    explicit_instrument = instrument_source == "research_context"
    strength_points = {"weak": 5, "moderate": 15, "strong": 25}.get(strength_tier, 0)
    iv_score = min(95, 45 + strength_points + (15 if explicit_instrument else 0))
    public_effect = dict(effect)
    public_effect.update(
        {
            "interpretable": True,
            "uncertainty_interpretable": explicit_instrument and robust_effect is not None,
            "note": (
                "Для явно заданного инструмента опубликована гетероскедастически устойчивая HC0-инференция 2SLS."
                if explicit_instrument and robust_effect is not None
                else "Точечная 2SLS-оценка оставлена разведочной; интервал скрыт до явного подтверждения инструмента."
            ),
        }
    )
    if not explicit_instrument or robust_effect is None:
        for field in ("std_error", "ci_low", "ci_high", "p_value"):
            public_effect[field] = None
    return {
        "id": "iv-2sls",
        "title": "Исследование: инструментальные переменные, компактный 2SLS",
        "method": "Instrumental Variables",
        "claim_type": "causal candidate",
        "calculation_scope": "compact_2sls",
        "effect_estimated": True,
        "estimand": "LATE для наблюдений, чьё воздействие меняется из-за инструмента",
        "status": "ready" if instrument_source == "research_context" else "draft",
        "score": iv_score,
        "score_reasons": [
            f"F первого этапа: {_round_float(first_f)} ({strength_tier}).",
            f"Источник инструмента: {instrument_source}.",
            f"Использовано строк: {len(work)}.",
        ],
        "question": question,
        "sample_size": len(work),
        "metrics": metrics,
        "result_table": [
            {
                "term": "predicted_treatment",
                "term_label": "LATE, 2SLS",
                "metric": "LATE, 2SLS",
                **public_effect,
            }
        ],
        "uncertainty": {
            "available": explicit_instrument and robust_effect is not None,
            "method": (
                "2SLS HC0 sandwich с нормальной аппроксимацией"
                if explicit_instrument and robust_effect is not None
                else "не публикуется без явно подтверждённого инструмента"
            ),
            "confidence_level": 0.95 if explicit_instrument and robust_effect is not None else None,
        },
        "chart": [{"label": "F первого этапа", "value": _round_float(first_f)}, {"label": "|LATE|", "value": abs(float(effect["coef"]))}],
        "code": "# 2SLS: сначала объясните воздействие инструментом, затем объясните цель предсказанным воздействием.",
        "how_to_read": ["Сначала проверьте силу первого этапа; затем читайте оценку как LATE, а не как ATE для всех."],
        "cautions": [
            "HC0-интервал не является слабоустойчивой Anderson-Rubin инференцией; при сомнительной силе инструмента причинная интерпретация запрещена.",
            "Сильный первый этап не доказывает ограничение исключения.",
            "F=10 — только минимальный исторический ориентир; по современным стандартам такой инструмент следует считать слабым или требующим осторожной инференции.",
            "Инструмент и предпосылки должны быть обоснованы предметно.",
            *(
                ["Колонка инструмента найдена по названию. До явного подтверждения через research_context результат остаётся разведочным."]
                if instrument_source != "research_context"
                else []
            ),
        ],
    }


def _fit_2sls_hc0_effect(
    outcome: np.ndarray,
    actual_design: np.ndarray,
    instrumented_design: np.ndarray,
) -> dict[str, Any] | None:
    """Строит HC0 sandwich-инференцию для коэффициента воздействия в 2SLS."""
    try:
        beta = np.linalg.lstsq(instrumented_design, outcome, rcond=None)[0]
        residuals = outcome - actual_design @ beta
        bread = np.linalg.pinv(instrumented_design.T @ instrumented_design)
        scores = instrumented_design * residuals[:, None]
        covariance = bread @ (scores.T @ scores) @ bread
        std_error = float(np.sqrt(max(float(covariance[1, 1]), 0.0)))
    except (np.linalg.LinAlgError, ValueError, IndexError):
        return None
    coefficient = float(beta[1])
    statistic = 0.0 if std_error == 0 else coefficient / std_error
    return {
        "coef": _round_float(coefficient),
        "std_error": _round_float(std_error),
        "p_value": _round_float(math.erfc(abs(statistic) / math.sqrt(2))),
        "ci_low": _round_float(coefficient - 1.96 * std_error),
        "ci_high": _round_float(coefficient + 1.96 * std_error),
    }


def _iv_strength_tier(first_f: float) -> str:
    """Даёт осторожную градацию силы первого этапа IV."""
    if first_f < CAUSAL_HEURISTIC_THRESHOLDS["iv_min_first_stage_f"]:
        return "failed"
    if first_f < CAUSAL_HEURISTIC_THRESHOLDS["iv_warning_first_stage_f"]:
        return "weak"
    if first_f < CAUSAL_HEURISTIC_THRESHOLDS["iv_strong_first_stage_f"]:
        return "moderate"
    return "strong"


def _find_rd_cutoff(df: pd.DataFrame, profile: dict[str, Any], running: str) -> float | None:
    """Ищет только явно заданный константный порог назначения."""
    context_cutoff = (profile.get("context_hints") or {}).get("rd_cutoff")
    if context_cutoff is not None:
        try:
            cutoff = float(context_cutoff)
        except (TypeError, ValueError):
            return None
        return cutoff if math.isfinite(cutoff) else None
    for name in profile["numeric_columns"]:
        if name == running or not re.search(r"(cutoff|threshold|порог)", name, re.I):
            continue
        values = _safe_unique_values(df[name], dropna=True)
        if len(values) == 1:
            return float(values[0])
    return None


def _fit_rd_window(work: pd.DataFrame, running: str, outcome: str, cutoff: float, bandwidth: float) -> dict[str, Any] | None:
    local = work[(work[running] - cutoff).abs() <= bandwidth].copy()
    local["_centered"] = local[running].astype(float) - cutoff
    local["_above"] = (local["_centered"] >= 0).astype(float)
    local["_interaction"] = local["_centered"] * local["_above"]
    below = int((local["_above"] == 0).sum())
    above = int((local["_above"] == 1).sum())
    if min(below, above) < CAUSAL_HEURISTIC_THRESHOLDS["rd_min_rows_per_side"]:
        return None
    design = np.column_stack(
        [np.ones(len(local)), local[["_above", "_centered", "_interaction"]].to_numpy(dtype=float)]
    )
    fit = _fit_ols_specification(
        local[outcome].astype(float).to_numpy(),
        design,
        ["const", "rd_jump", "running_left", "slope_change"],
        clusters=None,
    )
    if not fit:
        return None
    return {
        "bandwidth": _round_float(bandwidth),
        "below": below,
        "above": above,
        "effect": fit["coefficient_map"]["rd_jump"],
    }


def _two_sided_binomial_p_value(successes: int, trials: int) -> float:
    """Считает точный двусторонний p-value для баланса около порога."""
    if trials <= 0:
        return 1.0
    tail = min(successes, trials - successes)
    probability = sum(math.comb(trials, index) for index in range(tail + 1)) / (2 ** trials)
    return min(1.0, 2 * probability)


def _build_rd_pipeline(
    df: pd.DataFrame,
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> dict[str, Any] | None:
    """Оценивает локальный скачок у явно обнаруженного порога."""
    outcome = _first(roles["outcome_candidates"])
    running = _find_running_variable_candidate(profile, roles)
    if (
        not outcome
        or not running
        or outcome == running
        or outcome not in profile["numeric_columns"]
    ):
        return None
    cutoff = _find_rd_cutoff(df, profile, running)
    cutoff_source = (
        "research_context"
        if (profile.get("context_hints") or {}).get("rd_cutoff") is not None
        else "explicit_threshold_column"
    )
    if cutoff is None:
        question = f"Есть ли локальный скачок {outcome!r} около заранее заданного порога {running!r}?"
        return _stopped_causal_pipeline(
            "Regression Discontinuity",
            "rd-local-linear",
            question,
            "Не найден явно заданный порог или подтверждённое правило назначения воздействия.",
            {
                "outcome": outcome,
                "running_variable": running,
                "cutoff": None,
                "cutoff_source": "missing_explicit_assignment_rule",
            },
        )
    work = df[[outcome, running]].dropna().copy()
    question = f"Есть ли локальный скачок {outcome!r} около порога {running!r} = {cutoff:g}?"
    distances = (work[running].astype(float) - cutoff).abs()
    running_scale = float(work[running].astype(float).std(ddof=1))
    base_bandwidth = 1.84 * running_scale * (len(work) ** (-1 / 5))
    if not np.isfinite(base_bandwidth) or base_bandwidth <= 0:
        base_bandwidth = float(distances.quantile(0.5))
    windows = [
        item for item in (
            _fit_rd_window(work, running, outcome, cutoff, base_bandwidth * factor)
            for factor in (0.5, 1.0, 1.5)
        ) if item
    ]
    metrics = {
        "outcome": outcome,
        "running_variable": running,
        "cutoff": cutoff,
        "cutoff_source": cutoff_source,
        "rows_used": len(work),
        "bandwidth_rule": "1.84 * SD(running) * n^(-1/5), затем чувствительность 0.5x/1x/1.5x",
        "bandwidth_sensitivity": windows,
    }
    if len(windows) < 2:
        return _stopped_causal_pipeline(
            "Regression Discontinuity", "rd-local-linear", question,
            "Недостаточно наблюдений по обе стороны порога как минимум в двух локальных окнах.", metrics,
        )
    effects = [float(item["effect"]["coef"]) for item in windows]
    sign_stable = all(value == 0 for value in effects) or all(value >= 0 for value in effects) or all(value <= 0 for value in effects)
    relative_range = (max(effects) - min(effects)) / max(abs(float(np.median(effects))), 1e-9)
    primary = min(windows, key=lambda item: abs(float(item["bandwidth"]) - base_bandwidth))
    count_ratio = min(primary["below"], primary["above"]) / max(primary["below"], primary["above"])
    local_count = primary["below"] + primary["above"]
    density_p_value = _two_sided_binomial_p_value(primary["above"], local_count)
    stopped = (
        not sign_stable
        or relative_range > CAUSAL_HEURISTIC_THRESHOLDS["rd_max_relative_effect_range"]
        or count_ratio < CAUSAL_HEURISTIC_THRESHOLDS["rd_min_local_count_ratio"]
    )
    metrics["diagnostics"] = {
        "sign_stable": sign_stable,
        "relative_effect_range": _round_float(relative_range),
        "local_count_ratio": _round_float(count_ratio),
        "density_balance": {
            "test": "точный биномиальный тест числа наблюдений по сторонам порога",
            "p_value": _round_float(density_p_value),
            "decision": "warning" if density_p_value < 0.05 else "ok",
            "note": "Это компактная проверка баланса количества наблюдений, а не полноценный тест плотности Маккрери.",
        },
        "assignment_discontinuity": {
            "calculated": False,
            "decision": "not_available",
            "reason": "В текущей постановке нет отдельно подтверждённой колонки фактического назначения воздействия.",
        },
        "decision": "failed" if stopped else "ok",
    }
    if stopped:
        return _stopped_causal_pipeline(
            "Regression Discontinuity", "rd-local-linear", question,
            "Локальный скачок нестабилен между окнами или наблюдения слишком несимметричны около порога.", metrics,
        )
    effect = primary["effect"]
    rd_score = int(
        round(
            max(
                40,
                min(
                    92,
                    72
                    + 12 * count_ratio
                    - 15 * min(relative_range, 1.0)
                    - (5 if density_p_value < 0.05 else 0),
                ),
            )
        )
    )
    return {
        "id": "rd-local-linear",
        "title": "Исследование: локальная регрессия около порога",
        "method": "Regression Discontinuity",
        "claim_type": "causal candidate",
        "calculation_scope": "local_linear_rd",
        "effect_estimated": True,
        "estimand": "локальный эффект в точке порога",
        "status": "ready",
        "score": rd_score,
        "score_reasons": ["Скачок устойчив по направлению в нескольких локальных окнах.", f"Порог: {cutoff:g}."],
        "question": question,
        "sample_size": primary["below"] + primary["above"],
        "metrics": metrics,
        "result_table": [
            {
                "term": "rd_jump",
                "term_label": "локальный скачок",
                "metric": "локальный скачок",
                **effect,
            }
        ],
        "uncertainty": {"available": True, "method": "HC3, нормальная аппроксимация", "confidence_level": 0.95},
        "chart": [{"label": f"окно {item['bandwidth']}", "value": abs(float(item["effect"]["coef"]))} for item in windows],
        "code": "# RD: локальная линейная регрессия слева и справа от заранее заданного порога.",
        "how_to_read": ["Сравните знак и размер скачка между окнами; результат относится к объектам около порога."],
        "cautions": [
            "Нужно предметно исключить манипуляцию пороговой переменной.",
            "Порог должен быть задан правилом до наблюдения результата.",
            "Баланс числа наблюдений по сторонам порога не заменяет полноценную проверку непрерывности плотности и ковариат.",
            "Без отдельной колонки фактического назначения нельзя отличить sharp RD от fuzzy RD и проверить скачок вероятности воздействия.",
            "Используется компактное правило ширины окна и равномерные веса; для строгого анализа сверяйте результат с rdrobust.",
        ],
    }


def _intervention_cutoff(df: pd.DataFrame, intervention: str, time_col: str) -> pd.Timestamp | None:
    """Извлекает дату вмешательства из даты события или бинарного признака после события."""
    event = df[intervention]
    if is_datetime64_any_dtype(event):
        values = pd.to_datetime(event, errors="coerce").dropna()
        return None if values.empty else pd.Timestamp(values.min())
    numeric = pd.to_numeric(event, errors="coerce")
    times = pd.to_datetime(df[time_col], errors="coerce")
    values = times[numeric.fillna(0) > 0].dropna()
    return None if values.empty else pd.Timestamp(values.min())


def _fit_hac_specification(
    y: np.ndarray,
    design: np.ndarray,
    names: list[str],
    *,
    max_lag: int,
) -> dict[str, Any] | None:
    """Оценивает линейную модель с ковариацией Newey-West."""
    try:
        beta = np.linalg.lstsq(design, y, rcond=None)[0]
        fitted = design @ beta
        residuals = y - fitted
        bread = np.linalg.pinv(design.T @ design)
        scores = design * residuals[:, None]
        meat = scores.T @ scores
        usable_lag = min(max(int(max_lag), 0), max(len(y) - 1, 0))
        for lag in range(1, usable_lag + 1):
            weight = 1 - lag / (usable_lag + 1)
            cross = scores[lag:].T @ scores[:-lag]
            meat += weight * (cross + cross.T)
        covariance = bread @ meat @ bread
        degrees_of_freedom = max(len(y) - design.shape[1], 1)
        small_sample_correction = (
            len(y)
            / degrees_of_freedom
            * (1 + 2 * usable_lag / max(len(y), 1))
        )
        covariance *= small_sample_correction
        std_errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    except np.linalg.LinAlgError:
        return None
    rows: list[dict[str, Any]] = []
    coefficient_map: dict[str, dict[str, Any]] = {}
    critical_value = student_t_ppf(0.975, degrees_of_freedom)
    for name, coef, std_error in zip(names, beta, std_errors):
        statistic = 0.0 if std_error == 0 else float(coef / std_error)
        row = {
            "term": name,
            "coef": _round_float(coef),
            "std_error": _round_float(std_error),
            "p_value": _round_float(2 * (1 - student_t_cdf(abs(statistic), degrees_of_freedom))),
            "ci_low": _round_float(coef - critical_value * std_error),
            "ci_high": _round_float(coef + critical_value * std_error),
        }
        rows.append(row)
        coefficient_map[name] = row
    return {
        "rows": rows,
        "coefficient_map": coefficient_map,
        "residuals": residuals,
        "fitted": fitted,
        "max_lag": usable_lag,
        "small_sample_correction": _round_float(small_sample_correction),
    }


def _build_its_pipeline(
    df: pd.DataFrame,
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> dict[str, Any] | None:
    """Оценивает изменение уровня и наклона временного ряда после вмешательства."""
    outcome = _first(roles["outcome_candidates"])
    time_col = _first(roles["time_candidates"])
    intervention = _find_intervention_candidate(profile)
    if not outcome or not time_col or not intervention or outcome not in profile["numeric_columns"]:
        return None
    cutoff = _intervention_cutoff(df, intervention, time_col)
    if cutoff is None:
        return None
    work = df[[time_col, outcome]].dropna().copy()
    work[time_col] = pd.to_datetime(work[time_col], errors="coerce")
    series = (
        work.dropna()
        .groupby(time_col, as_index=False)[outcome]
        .mean()
        .sort_values(time_col)
        .reset_index(drop=True)
    )
    elapsed_days = (series[time_col] - series[time_col].min()).dt.total_seconds() / 86400
    positive_steps = elapsed_days.diff().dropna()
    positive_steps = positive_steps[positive_steps > 0]
    median_step_days = float(positive_steps.median()) if not positive_steps.empty else 1.0
    series["_t"] = elapsed_days.astype(float)
    series["_post"] = (series[time_col] >= cutoff).astype(float)
    cutoff_elapsed = float((cutoff - series[time_col].min()).total_seconds() / 86400)
    series["_after"] = np.maximum(series["_t"] - cutoff_elapsed, 0) * series["_post"]
    pre_n = int((series["_post"] == 0).sum())
    post_n = int((series["_post"] == 1).sum())
    question = f"Изменились ли уровень и тренд {outcome!r} после {intervention!r}?"
    irregular_spacing = bool(
        not positive_steps.empty
        and float(positive_steps.max() - positive_steps.min()) > max(median_step_days * 0.05, 1e-9)
    )
    metrics = {
        "outcome": outcome,
        "time": time_col,
        "intervention": intervention,
        "cutoff": str(cutoff.date()),
        "rows_used": len(series),
        "pre_points": pre_n,
        "post_points": post_n,
        "time_axis": {
            "kind": "elapsed_time",
            "unit": "days",
            "median_step_days": _round_float(median_step_days),
            "irregular_spacing": irregular_spacing,
        },
    }
    if min(pre_n, post_n) < CAUSAL_HEURISTIC_THRESHOLDS["its_min_points_per_period"]:
        return _stopped_causal_pipeline(
            "Interrupted Time Series", "its-segmented", question,
            f"Для ITS нужно не менее {CAUSAL_HEURISTIC_THRESHOLDS['its_min_points_per_period']} временных точек до и после вмешательства.", metrics,
        )
    design = np.column_stack([np.ones(len(series)), series[["_t", "_post", "_after"]].to_numpy(dtype=float)])
    max_lag = max(1, int(np.floor(4 * (len(series) / 100) ** (2 / 9))))
    fit = _fit_hac_specification(
        series[outcome].to_numpy(dtype=float),
        design,
        ["const", "pre_trend", "level_change", "trend_change"],
        max_lag=max_lag,
    )
    if not fit:
        return _stopped_causal_pipeline("Interrupted Time Series", "its-segmented", question, "Сегментированная регрессия численно неустойчива.", metrics)
    residuals = np.asarray(fit["residuals"], dtype=float)
    autocorrelation = float(np.corrcoef(residuals[:-1], residuals[1:])[0, 1]) if len(residuals) > 2 and residuals.std() > 0 else 0.0
    metrics["diagnostics"] = {
        "lag1_residual_autocorrelation": _round_float(autocorrelation),
        "decision": "warning" if abs(autocorrelation) >= CAUSAL_HEURISTIC_THRESHOLDS["its_autocorrelation_warning"] else "ok",
    }
    high_autocorrelation = abs(autocorrelation) >= CAUSAL_HEURISTIC_THRESHOLDS["its_autocorrelation_warning"]
    its_score = int(
        round(
            max(
                35,
                min(
                    90,
                    70
                    + min(pre_n, post_n, 20) * 0.6
                    - min(abs(autocorrelation), 1.0) * 20
                    - (5 if irregular_spacing else 0),
                ),
            )
        )
    )
    labels = {"level_change": "изменение уровня", "trend_change": "изменение тренда"}
    rows = []
    for term in ("level_change", "trend_change"):
        row = dict(fit["coefficient_map"][term])
        row["term_label"] = labels[term]
        row["metric"] = labels[term]
        if high_autocorrelation:
            for field in ("std_error", "p_value", "ci_low", "ci_high"):
                row[field] = None
        rows.append(row)
    return {
        "id": "its-segmented",
        "title": "Исследование: прерванный временной ряд",
        "method": "Interrupted Time Series",
        "claim_type": "causal candidate",
        "calculation_scope": "segmented_regression",
        "effect_estimated": True,
        "estimand": "изменение уровня и наклона ряда после вмешательства",
        "status": "ready" if not high_autocorrelation else "draft",
        "score": its_score,
        "score_reasons": [f"Точек до/после: {pre_n}/{post_n}.", f"Лаговая корреляция остатков: {_round_float(autocorrelation)}."],
        "question": question,
        "sample_size": len(series),
        "metrics": metrics,
        "result_table": rows,
        "uncertainty": {
            "available": not high_autocorrelation,
            "method": (
                f"Newey-West HAC, максимальный лаг {fit['max_lag']}"
                if not high_autocorrelation
                else "не публикуется: высокая остаточная автокорреляция требует более строгой временной спецификации"
            ),
            "confidence_level": 0.95 if not high_autocorrelation else None,
        },
        "chart": [{"label": "изменение уровня", "value": abs(float(rows[0]["coef"]))}, {"label": "изменение тренда", "value": abs(float(rows[1]["coef"]))}],
        "code": "# ITS: y ~ время + после_вмешательства + время_после_вмешательства.",
        "how_to_read": ["Изменение уровня — мгновенный сдвиг; изменение тренда — новая скорость изменения."],
        "cautions": [
            "Совпавшие по времени события могут объяснять скачок.",
            "HAC учитывает часть серийной зависимости, но не исправляет неверную сезонность, форму тренда или смену состава наблюдений.",
            *( ["Временные интервалы нерегулярны; коэффициент тренда измеряется на календарный день."] if irregular_spacing else [] ),
        ],
    }


def _project_to_simplex(values: np.ndarray) -> np.ndarray:
    """Проецирует вектор на симплекс неотрицательных весов с суммой один."""
    vector = np.asarray(values, dtype=float)
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError("Для проекции на симплекс нужен непустой одномерный вектор.")
    ordered = np.sort(vector)[::-1]
    cumulative = np.cumsum(ordered)
    candidates = ordered - (cumulative - 1) / np.arange(1, vector.size + 1) > 0
    if not np.any(candidates):
        return np.repeat(1 / vector.size, vector.size)
    rho = int(np.flatnonzero(candidates)[-1])
    threshold = (cumulative[rho] - 1) / (rho + 1)
    projected = np.maximum(vector - threshold, 0)
    return projected / projected.sum()


def _synthetic_weights(donors_pre: np.ndarray, treated_pre: np.ndarray) -> np.ndarray:
    """Подбирает донорские веса ускоренным проецируемым градиентным спуском."""
    weights = np.repeat(1 / donors_pre.shape[1], donors_pre.shape[1])
    momentum = weights.copy()
    acceleration = 1.0
    scale = float(np.linalg.norm(donors_pre, ord=2) ** 2) or 1.0
    learning_rate = 1.0 / scale
    for _ in range(10000):
        gradient = donors_pre.T @ (donors_pre @ momentum - treated_pre)
        updated = _project_to_simplex(momentum - learning_rate * gradient)
        if float(np.max(np.abs(updated - weights))) < 1e-9:
            weights = updated
            break
        next_acceleration = (1 + math.sqrt(1 + 4 * acceleration ** 2)) / 2
        momentum = updated + ((acceleration - 1) / next_acceleration) * (updated - weights)
        weights = updated
        acceleration = next_acceleration
    return weights


def _synthetic_treated_entities(
    work: pd.DataFrame,
    entity: str,
    intervention: str,
) -> list[Any]:
    """Находит обработанную сущность для даты события или бинарного флага."""
    values = work[intervention]
    if is_datetime64_any_dtype(values):
        mask = pd.to_datetime(values, errors="coerce").notna()
    else:
        numeric = pd.to_numeric(values, errors="coerce")
        mask = numeric.fillna(0) > 0
    return _safe_unique_values(work.loc[mask, entity], dropna=True)


def _synthetic_placebo_in_space(
    panel: pd.DataFrame,
    treated_entity: Any,
    donors: list[Any],
    pre_mask: np.ndarray,
    post_mask: np.ndarray,
    treated_pre_rmspe: float,
    treated_ratio: float,
) -> dict[str, Any]:
    """Сравнивает post/pre RMSPE обработанной сущности с placebo-доноров."""
    placebo_ratios: list[float] = []
    excluded_poor_prefit = 0
    for placebo_entity in donors:
        placebo_donors = [name for name in panel.columns if name not in {treated_entity, placebo_entity}]
        if len(placebo_donors) < 2:
            continue
        placebo_all = panel[placebo_entity].to_numpy(dtype=float)
        donor_values = panel[placebo_donors].to_numpy(dtype=float)
        weights = _synthetic_weights(donor_values[pre_mask], placebo_all[pre_mask])
        gaps = placebo_all - donor_values @ weights
        pre_rmspe = float(np.sqrt(np.mean(gaps[pre_mask] ** 2)))
        post_rmspe = float(np.sqrt(np.mean(gaps[post_mask] ** 2)))
        if pre_rmspe > max(5 * treated_pre_rmspe, 1e-12):
            excluded_poor_prefit += 1
            continue
        if pre_rmspe > 1e-12 and np.isfinite(pre_rmspe) and np.isfinite(post_rmspe):
            placebo_ratios.append(post_rmspe / pre_rmspe)
    if not placebo_ratios:
        return {
            "calculated": False,
            "reason": "Недостаточно пригодных placebo-доноров.",
            "treated_post_pre_rmspe_ratio": _round_float(treated_ratio),
            "excluded_poor_prefit": excluded_poor_prefit,
            "p_value": None,
        }
    exceedances = sum(value >= treated_ratio for value in placebo_ratios)
    p_value = (1 + exceedances) / (1 + len(placebo_ratios))
    return {
        "calculated": True,
        "treated_post_pre_rmspe_ratio": _round_float(treated_ratio),
        "placebo_count": len(placebo_ratios),
        "excluded_poor_prefit": excluded_poor_prefit,
        "prefit_filter_multiplier": 5.0,
        "placebo_ratios": [_round_float(value) for value in placebo_ratios],
        "p_value": _round_float(p_value),
        "interpretation": "Доля placebo-сущностей с не меньшим отношением post/pre RMSPE.",
    }


def _build_synthetic_control_pipeline(
    df: pd.DataFrame,
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> dict[str, Any] | None:
    """Строит компактный синтетический контроль и проверяет качество до вмешательства."""
    outcome = _first(roles["outcome_candidates"])
    time_col = _first(roles["time_candidates"])
    entity = _first(roles["panel_entity_candidates"])
    intervention = _find_intervention_candidate(profile)
    if not all([outcome, time_col, entity, intervention]) or outcome not in profile["numeric_columns"]:
        return None
    work = df[[entity, time_col, intervention, outcome]].dropna(subset=[entity, time_col, outcome]).copy()
    work[time_col] = pd.to_datetime(work[time_col], errors="coerce")
    work = work.dropna(subset=[time_col])
    treated_entities = _synthetic_treated_entities(work, entity, intervention)
    if len(treated_entities) != 1:
        return None
    treated_entity = treated_entities[0]
    cutoff = _intervention_cutoff(work, intervention, time_col)
    if cutoff is None:
        return None
    raw_panel = work.pivot_table(index=time_col, columns=entity, values=outcome, aggfunc="mean").sort_index()
    if treated_entity not in raw_panel.columns:
        return None
    treated_timeline = raw_panel.index[raw_panel[treated_entity].notna()]
    panel = raw_panel.loc[treated_timeline].copy()
    donor_candidates = [name for name in panel.columns if name != treated_entity]
    donors = [name for name in donor_candidates if panel[name].notna().all()]
    excluded_donors = [name for name in donor_candidates if name not in donors]
    panel = panel[[treated_entity, *donors]]
    question = f"Как изменилась {outcome!r} у {treated_entity!r} относительно синтетического контроля?"
    pre_mask = np.asarray(pd.to_datetime(panel.index) < cutoff, dtype=bool)
    post_mask = ~pre_mask
    metrics = {
        "outcome": outcome,
        "entity": entity,
        "treated_entity": treated_entity,
        "cutoff": str(cutoff.date()),
        "donors": len(donors),
        "donor_candidates": len(donor_candidates),
        "excluded_donors_missing_data": [str(name) for name in excluded_donors],
        "rows_used": len(panel),
        "pre_points": int(pre_mask.sum()),
        "post_points": int(post_mask.sum()),
    }
    if (
        len(donors) < CAUSAL_HEURISTIC_THRESHOLDS["synthetic_min_donors"]
        or int(pre_mask.sum()) < CAUSAL_HEURISTIC_THRESHOLDS["synthetic_min_pre_points"]
        or int(post_mask.sum()) < CAUSAL_HEURISTIC_THRESHOLDS["synthetic_min_post_points"]
    ):
        return _stopped_causal_pipeline(
            "Synthetic Control",
            "synthetic-control",
            question,
            "Недостаточно доноров или временных точек до/после вмешательства для Synthetic Control.",
            metrics,
        )
    donors_all = panel[donors].to_numpy(dtype=float)
    treated_all = panel[treated_entity].to_numpy(dtype=float)
    weights = _synthetic_weights(donors_all[pre_mask], treated_all[pre_mask])
    synthetic = donors_all @ weights
    pre_rmspe = float(np.sqrt(np.mean((treated_all[pre_mask] - synthetic[pre_mask]) ** 2)))
    pre_scale = float(np.std(treated_all[pre_mask])) or 1.0
    normalized_rmspe = pre_rmspe / pre_scale
    gaps = treated_all - synthetic
    post_rmspe = float(np.sqrt(np.mean(gaps[post_mask] ** 2)))
    treated_ratio = post_rmspe / max(pre_rmspe, 1e-12)
    placebo = _synthetic_placebo_in_space(
        panel,
        treated_entity,
        donors,
        pre_mask,
        post_mask,
        pre_rmspe,
        treated_ratio,
    )
    effect = {
        "estimate": _round_float(float(np.mean(gaps[post_mask]))),
        "ci_low": None,
        "ci_high": None,
        "p_value": placebo.get("p_value"),
    }
    metrics["pre_fit"] = {
        "rmspe": _round_float(pre_rmspe),
        "normalized_rmspe": _round_float(normalized_rmspe),
        "decision": "failed" if normalized_rmspe > CAUSAL_HEURISTIC_THRESHOLDS["synthetic_max_normalized_rmspe"] else "ok",
    }
    metrics["weights"] = [{"donor": str(name), "weight": _round_float(weight)} for name, weight in zip(donors, weights) if weight >= 0.01]
    metrics["placebo_in_space"] = placebo
    if normalized_rmspe > CAUSAL_HEURISTIC_THRESHOLDS["synthetic_max_normalized_rmspe"]:
        return _stopped_causal_pipeline("Synthetic Control", "synthetic-control", question, "Синтетический контроль плохо воспроизводит ряд до вмешательства.", metrics)
    synthetic_score = int(
        round(
            max(
                40,
                min(
                    92,
                    88
                    - 18 * min(normalized_rmspe, 1.0)
                    + min(len(donors), 10)
                    + (4 if placebo["calculated"] else -8),
                ),
            )
        )
    )
    return {
        "id": "synthetic-control",
        "title": "Исследование: синтетический контроль",
        "method": "Synthetic Control",
        "claim_type": "causal candidate",
        "calculation_scope": "nonnegative_weight_synthetic_control",
        "effect_estimated": True,
        "estimand": "средний разрыв после вмешательства для обработанной сущности",
        "status": "ready" if placebo["calculated"] else "draft",
        "score": synthetic_score,
        "score_reasons": [
            f"Нормированный RMSPE до вмешательства: {_round_float(normalized_rmspe)}.",
            f"Доноров: {len(donors)}.",
            f"Placebo-сущностей: {placebo.get('placebo_count', 0)}.",
        ],
        "question": question,
        "sample_size": len(panel),
        "metrics": metrics,
        "result_table": [
            {
                "term": "average_post_gap",
                "term_label": "средний разрыв после вмешательства",
                "metric": "средний разрыв после вмешательства",
                **effect,
            }
        ],
        "uncertainty": {
            "available": bool(placebo["calculated"]),
            "method": "placebo-in-space по отношению post/pre RMSPE",
            "confidence_level": None,
        },
        "chart": [{"label": str(item["donor"]), "value": float(item["weight"])} for item in metrics["weights"]],
        "code": "# Synthetic Control: подберите неотрицательные веса доноров по периоду до вмешательства.",
        "how_to_read": ["Сначала оцените качество воспроизведения до вмешательства, затем разрыв после него."],
        "cautions": [
            "Placebo p-value дискретен и зависит от числа пригодных доноров.",
            "Placebo-сущности с pre-period RMSPE выше пятикратного RMSPE treated-сущности исключаются и учитываются в аудите.",
            "Доноры не должны испытывать то же вмешательство.",
            "Доноры с пропусками на временной шкале обработанной сущности исключаются и перечисляются в аудите.",
        ],
    }
