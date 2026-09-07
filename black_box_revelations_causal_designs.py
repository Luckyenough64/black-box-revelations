"""Причинные design-пайплайны Black Box Revelations.

Здесь живут компактные MVP-реализации IV, RD, ITS и Synthetic Control, а также
эвристики поиска их специальных колонок. Модуль не импортирует монолит и может
тестироваться отдельно.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype

from black_box_revelations_causal_common import (
    _mean_effect_interval,
    _numeric_controls,
    _stopped_causal_pipeline,
)
from black_box_revelations_common import (
    CAUSAL_HEURISTIC_THRESHOLDS,
    _column_semantic_text,
    _first,
    _round_float,
)
from black_box_revelations_regression import _fit_ols_specification
from black_box_revelations_table_ops import (
    safe_nunique as _safe_nunique,
    safe_unique_values as _safe_unique_values,
)


def _find_instrument_candidate(profile: dict[str, Any], roles: dict[str, list[str]]) -> str | None:
    explicit = (profile.get("context_hints") or {}).get("instrument")
    if explicit:
        return str(explicit)
    excluded = set(roles["outcome_candidates"][:3] + roles["treatment_candidates"][:1])
    for card in profile["column_cards"]:
        name = str(card["name"])
        text = _column_semantic_text(card)
        if name in excluded:
            continue
        if re.search(r"(unit|_id$|^id$)", text):
            continue
        if re.search(r"(instrument|iv_|assignment|eligibility|eligible|lottery|random|encouragement|distance)", text):
            return name
    return None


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


def _column_unique_count(profile: dict[str, Any], name: str | None) -> int:
    if not name:
        return 0
    for card in profile["column_cards"]:
        if card["name"] == name:
            return int(card.get("unique", 0))
    return 0


def _build_iv_pipeline(
    df: pd.DataFrame,
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> dict[str, Any] | None:
    """Оценивает компактный 2SLS и останавливает слабый инструмент."""
    outcome = _first(roles["outcome_candidates"])
    treatment = _first(roles["treatment_candidates"])
    instrument = _find_instrument_candidate(profile, roles)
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
        ["const", "предсказанное воздействие", *controls],
        clusters=None,
    )
    weak = first_f < CAUSAL_HEURISTIC_THRESHOLDS["iv_min_first_stage_f"] or second is None
    metrics = {
        "outcome": outcome,
        "treatment": treatment,
        "instrument": instrument,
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
    effect = second["coefficient_map"]["предсказанное воздействие"]
    metrics["second_stage"] = effect
    public_effect = {
        "coef": effect.get("coef"),
        "std_error": None,
        "ci_low": None,
        "ci_high": None,
        "p_value": None,
        "interpretable": True,
        "uncertainty_interpretable": False,
        "note": (
            "Точечная 2SLS-оценка рассчитана, но p-value и доверительный интервал не публикуются: "
            "MVP не строит корректную IV-ковариационную матрицу."
        ),
    }
    return {
        "id": "iv-2sls",
        "title": "Исследование: инструментальные переменные, компактный 2SLS",
        "method": "Instrumental Variables",
        "claim_type": "causal candidate",
        "calculation_scope": "compact_2sls",
        "effect_estimated": True,
        "estimand": "LATE для наблюдений, чьё воздействие меняется из-за инструмента",
        "status": "ready",
        "score": 88,
        "score_reasons": [f"F первого этапа: {_round_float(first_f)} ({strength_tier}).", f"Использовано строк: {len(work)}."],
        "question": question,
        "sample_size": len(work),
        "metrics": metrics,
        "result_table": [{"metric": "LATE, 2SLS", **public_effect}],
        "uncertainty": {
            "available": False,
            "method": "не публикуется в MVP: нужна корректная IV-инференция",
            "confidence_level": 0.95,
        },
        "chart": [{"label": "F первого этапа", "value": _round_float(first_f)}, {"label": "|LATE|", "value": abs(float(effect["coef"]))}],
        "code": "# 2SLS: сначала объясните воздействие инструментом, затем объясните цель предсказанным воздействием.",
        "how_to_read": ["Сначала проверьте силу первого этапа; затем читайте оценку как LATE, а не как ATE для всех."],
        "cautions": [
            "Текущий MVP публикует точечную IV-оценку без p-value и доверительного интервала.",
            "Сильный первый этап не доказывает ограничение исключения.",
            "F=10 — только минимальный исторический ориентир; по современным стандартам такой инструмент следует считать слабым или требующим осторожной инференции.",
            "Инструмент и предпосылки должны быть обоснованы предметно.",
        ],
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
        ["const", "скачок у порога", "наклон слева", "изменение наклона справа"],
        clusters=None,
    )
    if not fit:
        return None
    return {
        "bandwidth": _round_float(bandwidth),
        "below": below,
        "above": above,
        "effect": fit["coefficient_map"]["скачок у порога"],
    }


def _build_rd_pipeline(
    df: pd.DataFrame,
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> dict[str, Any] | None:
    """Оценивает локальный скачок у явно обнаруженного порога."""
    outcome = _first(roles["outcome_candidates"])
    running = _find_running_variable_candidate(profile, roles)
    if not outcome or not running or outcome not in profile["numeric_columns"]:
        return None
    cutoff = _find_rd_cutoff(df, profile, running)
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
        "cutoff_source": "explicit_threshold_column",
        "rows_used": len(work),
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
    stopped = (
        not sign_stable
        or relative_range > CAUSAL_HEURISTIC_THRESHOLDS["rd_max_relative_effect_range"]
        or count_ratio < CAUSAL_HEURISTIC_THRESHOLDS["rd_min_local_count_ratio"]
    )
    metrics["diagnostics"] = {
        "sign_stable": sign_stable,
        "relative_effect_range": _round_float(relative_range),
        "local_count_ratio": _round_float(count_ratio),
        "decision": "failed" if stopped else "ok",
    }
    if stopped:
        return _stopped_causal_pipeline(
            "Regression Discontinuity", "rd-local-linear", question,
            "Локальный скачок нестабилен между окнами или наблюдения слишком несимметричны около порога.", metrics,
        )
    effect = primary["effect"]
    return {
        "id": "rd-local-linear",
        "title": "Исследование: локальная регрессия около порога",
        "method": "Regression Discontinuity",
        "claim_type": "causal candidate",
        "calculation_scope": "local_linear_rd",
        "effect_estimated": True,
        "estimand": "локальный эффект в точке порога",
        "status": "ready",
        "score": 86,
        "score_reasons": ["Скачок устойчив по направлению в нескольких локальных окнах.", f"Порог: {cutoff:g}."],
        "question": question,
        "sample_size": primary["below"] + primary["above"],
        "metrics": metrics,
        "result_table": [{"metric": "локальный скачок", **effect}],
        "uncertainty": {"available": True, "method": "HC3, нормальная аппроксимация", "confidence_level": 0.95},
        "chart": [{"label": f"окно {item['bandwidth']}", "value": abs(float(item["effect"]["coef"]))} for item in windows],
        "code": "# RD: локальная линейная регрессия слева и справа от заранее заданного порога.",
        "how_to_read": ["Сравните знак и размер скачка между окнами; результат относится к объектам около порога."],
        "cautions": ["Нужно предметно исключить манипуляцию пороговой переменной.", "Порог должен быть задан правилом до наблюдения результата."],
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
    series = work.dropna().groupby(time_col, as_index=False)[outcome].mean().sort_values(time_col)
    series["_t"] = np.arange(len(series), dtype=float)
    series["_post"] = (series[time_col] >= cutoff).astype(float)
    first_post = int(series.index[series["_post"] == 1][0]) if int(series["_post"].sum()) else len(series)
    series["_after"] = np.maximum(series["_t"] - first_post, 0) * series["_post"]
    pre_n = int((series["_post"] == 0).sum())
    post_n = int((series["_post"] == 1).sum())
    question = f"Изменились ли уровень и тренд {outcome!r} после {intervention!r}?"
    metrics = {"outcome": outcome, "time": time_col, "intervention": intervention, "cutoff": str(cutoff.date()), "rows_used": len(series), "pre_points": pre_n, "post_points": post_n}
    if min(pre_n, post_n) < CAUSAL_HEURISTIC_THRESHOLDS["its_min_points_per_period"]:
        return _stopped_causal_pipeline(
            "Interrupted Time Series", "its-segmented", question,
            f"Для ITS нужно не менее {CAUSAL_HEURISTIC_THRESHOLDS['its_min_points_per_period']} временных точек до и после вмешательства.", metrics,
        )
    design = np.column_stack([np.ones(len(series)), series[["_t", "_post", "_after"]].to_numpy(dtype=float)])
    fit = _fit_ols_specification(series[outcome].to_numpy(dtype=float), design, ["const", "довоенный тренд", "изменение уровня", "изменение тренда"], clusters=None)
    if not fit:
        return _stopped_causal_pipeline("Interrupted Time Series", "its-segmented", question, "Сегментированная регрессия численно неустойчива.", metrics)
    residuals = np.asarray(fit["residuals"], dtype=float)
    autocorrelation = float(np.corrcoef(residuals[:-1], residuals[1:])[0, 1]) if len(residuals) > 2 and residuals.std() > 0 else 0.0
    metrics["diagnostics"] = {
        "lag1_residual_autocorrelation": _round_float(autocorrelation),
        "decision": "warning" if abs(autocorrelation) >= CAUSAL_HEURISTIC_THRESHOLDS["its_autocorrelation_warning"] else "ok",
    }
    rows = [fit["coefficient_map"]["изменение уровня"], fit["coefficient_map"]["изменение тренда"]]
    return {
        "id": "its-segmented",
        "title": "Исследование: прерванный временной ряд",
        "method": "Interrupted Time Series",
        "claim_type": "causal candidate",
        "calculation_scope": "segmented_regression",
        "effect_estimated": True,
        "estimand": "изменение уровня и наклона ряда после вмешательства",
        "status": "ready",
        "score": 82 if abs(autocorrelation) < CAUSAL_HEURISTIC_THRESHOLDS["its_autocorrelation_warning"] else 68,
        "score_reasons": [f"Точек до/после: {pre_n}/{post_n}.", f"Лаговая корреляция остатков: {_round_float(autocorrelation)}."],
        "question": question,
        "sample_size": len(series),
        "metrics": metrics,
        "result_table": rows,
        "uncertainty": {"available": True, "method": "HC3; при автокорреляции нужен HAC/временной бутстрэп", "confidence_level": 0.95},
        "chart": [{"label": "изменение уровня", "value": abs(float(rows[0]["coef"]))}, {"label": "изменение тренда", "value": abs(float(rows[1]["coef"]))}],
        "code": "# ITS: y ~ время + после_вмешательства + время_после_вмешательства.",
        "how_to_read": ["Изменение уровня — мгновенный сдвиг; изменение тренда — новая скорость изменения."],
        "cautions": ["Совпавшие по времени события могут объяснять скачок.", "При автокорреляции обычные интервалы могут быть слишком узкими."],
    }


def _synthetic_weights(donors_pre: np.ndarray, treated_pre: np.ndarray) -> np.ndarray:
    """Приближённо подбирает неотрицательные веса доноров с суммой один."""
    weights = np.repeat(1 / donors_pre.shape[1], donors_pre.shape[1])
    scale = float(np.linalg.norm(donors_pre, ord=2) ** 2) or 1.0
    learning_rate = 0.5 / scale
    for _ in range(2000):
        gradient = donors_pre.T @ (donors_pre @ weights - treated_pre)
        updated = np.maximum(weights - learning_rate * gradient, 0)
        total = float(updated.sum())
        updated = updated / total if total > 0 else np.repeat(1 / len(updated), len(updated))
        if float(np.max(np.abs(updated - weights))) < 1e-9:
            break
        weights = updated
    return weights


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
    treated_entities = _safe_unique_values(work.loc[work[intervention].notna(), entity], dropna=True)
    if len(treated_entities) != 1:
        return None
    treated_entity = treated_entities[0]
    cutoff = _intervention_cutoff(work, intervention, time_col)
    if cutoff is None:
        return None
    panel = work.pivot_table(index=time_col, columns=entity, values=outcome, aggfunc="mean").sort_index().dropna(axis=0)
    donors = [name for name in panel.columns if name != treated_entity]
    question = f"Как изменилась {outcome!r} у {treated_entity!r} относительно синтетического контроля?"
    pre_mask = pd.to_datetime(panel.index) < cutoff
    post_mask = ~pre_mask
    metrics = {"outcome": outcome, "entity": entity, "treated_entity": treated_entity, "cutoff": str(cutoff.date()), "donors": len(donors), "rows_used": len(panel), "pre_points": int(pre_mask.sum()), "post_points": int(post_mask.sum())}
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
    effect = _mean_effect_interval(gaps[post_mask])
    metrics["pre_fit"] = {
        "rmspe": _round_float(pre_rmspe),
        "normalized_rmspe": _round_float(normalized_rmspe),
        "decision": "failed" if normalized_rmspe > CAUSAL_HEURISTIC_THRESHOLDS["synthetic_max_normalized_rmspe"] else "ok",
    }
    metrics["weights"] = [{"donor": str(name), "weight": _round_float(weight)} for name, weight in zip(donors, weights) if weight >= 0.01]
    if normalized_rmspe > CAUSAL_HEURISTIC_THRESHOLDS["synthetic_max_normalized_rmspe"]:
        return _stopped_causal_pipeline("Synthetic Control", "synthetic-control", question, "Синтетический контроль плохо воспроизводит ряд до вмешательства.", metrics)
    return {
        "id": "synthetic-control",
        "title": "Исследование: синтетический контроль",
        "method": "Synthetic Control",
        "claim_type": "causal candidate",
        "calculation_scope": "nonnegative_weight_synthetic_control",
        "effect_estimated": True,
        "estimand": "средний разрыв после вмешательства для обработанной сущности",
        "status": "ready",
        "score": 86,
        "score_reasons": [f"Нормированный RMSPE до вмешательства: {_round_float(normalized_rmspe)}.", f"Доноров: {len(donors)}."],
        "question": question,
        "sample_size": len(panel),
        "metrics": metrics,
        "result_table": [{"metric": "средний разрыв после вмешательства", **effect}],
        "uncertainty": {"available": True, "method": "описательный интервал временных разрывов; нужны placebo-тесты", "confidence_level": 0.95},
        "chart": [{"label": str(item["donor"]), "value": float(item["weight"])} for item in metrics["weights"]],
        "code": "# Synthetic Control: подберите неотрицательные веса доноров по периоду до вмешательства.",
        "how_to_read": ["Сначала оцените качество воспроизведения до вмешательства, затем разрыв после него."],
        "cautions": ["Интервал по временным разрывам не заменяет placebo-in-space.", "Доноры не должны испытывать то же вмешательство."],
    }
