"""A/B evaluator и диагностики эксперимента для Black Box Revelations.

Модуль отвечает за A/B-пайплайн, SRM, CUPED, MDE, sequential audit, protocol
audit, guardrails и strict-candidate certification. Общий publication governance
остаётся в отдельном governance-слое.
"""

from __future__ import annotations

import math
import re
from statistics import NormalDist
from typing import Any, Mapping

import pandas as pd

from black_box_revelations_common import (
    _first,
    _has_randomization_design,
    _randomization_design_evidence,
    _round_float,
)
from black_box_revelations_stats import (
    holm_adjustment as _holm_adjustment,
    student_t_ppf as _student_t_ppf,
    two_group_difference as _two_group_difference,
)
from black_box_revelations_table_ops import (
    format_compact_value as _format_compact_value,
    hashable_series as _hashable_series,
    has_nested_values as _has_nested_values,
    safe_drop_duplicates as _safe_drop_duplicates,
    safe_nunique as _safe_nunique,
    safe_unique_values as _safe_unique_values,
    safe_value_counts as _safe_value_counts,
)

def _sample_ratio_mismatch_check(
    left_n: int,
    right_n: int,
    *,
    expected_right_share: float | None = None,
    source: str = "explicit",
) -> dict[str, Any]:
    """Проверяет отклонение размеров групп от планового распределения."""
    if expected_right_share is None or source == "unknown":
        source = "unknown"
        return {"source": source, "decision": "unknown", "calculated": False,
                "p_value": None, "reason": "Нет плановой доли второй группы. SRM не проверен."}
    total = left_n + right_n
    if total <= 0:
        return {"calculated": False, "decision": "insufficient", "p_value": None}
    if not 0 < expected_right_share < 1:
        raise ValueError("Плановая доля должна быть строго между 0 и 1.")
    expected_left = total * (1 - expected_right_share)
    expected_right = total * expected_right_share
    chi_square = ((left_n - expected_left) ** 2 / expected_left) + ((right_n - expected_right) ** 2 / expected_right)
    p_value = math.erfc(math.sqrt(chi_square / 2))
    return {
        "calculated": True,
        "expected_allocation": f"{(1 - expected_right_share) * 100:.1f}/{expected_right_share * 100:.1f}",
        "source": source,
        "chi_square": _round_float(chi_square),
        "p_value": p_value,
        "decision": "failed" if p_value < 0.01 else "ok",
    }


def _ab_assignment_group_sizes(
    work: pd.DataFrame,
    *,
    unit_column: str | None,
    treatment: str,
    left_value: Any,
    right_value: Any,
    contaminated_units: int,
) -> tuple[int, int]:
    """Считает SRM на назначенных юнитах до фильтрации по доступности результата."""
    if unit_column and not contaminated_units:
        assignments = _safe_drop_duplicates(work[[unit_column, treatment]], subset=[unit_column])
    else:
        assignments = work[[treatment]]
    return (
        int((assignments[treatment] == left_value).sum()),
        int((assignments[treatment] == right_value).sum()),
    )


def _ab_outcome_missingness(
    work: pd.DataFrame,
    outcome: str,
    treatment: str,
) -> dict[str, Any]:
    """Проверяет, различается ли отсутствие результата между группами."""
    rows = []
    group_work = work[[outcome, treatment]].copy()
    group_column = treatment
    if _has_nested_values(group_work[treatment]):
        group_column = "__bbr_treatment_group"
        group_work[group_column] = _hashable_series(group_work[treatment])
    for value, group in group_work.groupby(group_column, dropna=False, observed=True):
        rows.append(
            {
                "group": _format_compact_value(value),
                "rows": int(len(group)),
                "missing_rate": _round_float(float(group[outcome].isna().mean())),
            }
        )
    rates = [float(row["missing_rate"]) for row in rows]
    gap = max(rates) - min(rates) if rates else 0.0
    decision = "failed" if gap > 0.05 else "warning" if gap > 0.02 else "ok"
    return {
        "calculated": bool(rows),
        "groups": rows,
        "max_gap": _round_float(gap),
        "warning_threshold": 0.02,
        "failure_threshold": 0.05,
        "decision": decision,
    }


def _ab_minimum_detectable_effect(
    left: pd.Series,
    right: pd.Series,
    *,
    alpha: float = 0.05,
    target_power: float = 0.8,
) -> dict[str, Any]:
    """Оценивает MDE разницы средних для текущих размеров групп."""
    if len(left) < 2 or len(right) < 2:
        return {"calculated": False, "reason": "Недостаточно наблюдений для MDE."}
    degrees_of_freedom = min(len(left), len(right)) - 1
    alpha_critical = (
        _student_t_ppf(1 - alpha / 2, degrees_of_freedom)
        if degrees_of_freedom < 100 else NormalDist().inv_cdf(1 - alpha / 2)
    )
    power_critical = (
        _student_t_ppf(target_power, degrees_of_freedom)
        if degrees_of_freedom < 100 else NormalDist().inv_cdf(target_power)
    )
    standard_error = math.sqrt(
        float(left.var(ddof=1)) / len(left) + float(right.var(ddof=1)) / len(right)
    )
    absolute_effect = (alpha_critical + power_critical) * standard_error
    baseline = abs(float(left.mean()))
    return {
        "calculated": True,
        "alpha": alpha,
        "target_power": target_power,
        "absolute_effect": _round_float(absolute_effect),
        "relative_effect": _round_float(absolute_effect / baseline) if baseline > 0 else None,
        "method": "оценка наблюдаемой чувствительности текущей выборки; для малых групп используется t-квантиль",
        "degrees_of_freedom": int(degrees_of_freedom),
        "variance_source": "наблюдаемая дисперсия текущего результата; для preregistered MDE лучше передавать pre-period variance",
        "caution": "Это чувствительность текущего дизайна, а не post-hoc вероятность истинности эффекта и не замена pre-experiment power analysis.",
    }


def _build_ab_experiment_contract(context: Mapping[str, Any]) -> dict[str, Any]:
    """Фиксирует заранее объявленные параметры эксперимента отдельно от найденных данных."""
    mode = str(context.get("analysis_mode") or "exploratory")
    required = {
        "primary_metric": context.get("outcome"),
        "treatment": context.get("treatment"),
        "primary_method": context.get("primary_method"),
        "primary_estimator": context.get("primary_estimator"),
        "randomization_unit": context.get("randomization_unit"),
        "planned_treatment_share": context.get("planned_treatment_share"),
    }
    missing = [name for name, value in required.items() if value in (None, "")]
    return {
        **required,
        "analysis_mode": mode,
        "secondary_metrics": list(context.get("secondary_metrics") or []),
        "guardrail_metrics": list(context.get("guardrail_metrics") or []),
        "alpha": float(context.get("alpha", 0.05)),
        "target_power": float(context.get("target_power", 0.8)),
        "decision": "accepted" if mode == "confirmatory" and not missing else "guided_exploratory",
        "missing_fields": missing,
    }


def _build_ab_sequential_audit(
    context: Mapping[str, Any],
    *,
    current_p_value: float | None = None,
) -> dict[str, Any]:
    """Проверяет, совместим ли объявленный режим просмотров с обычным p-value."""
    looks = int(context.get("analysis_looks", 1))
    method = str(context.get("sequential_method") or "fixed_horizon")
    alpha = float(context.get("alpha", 0.05))
    observed_fractions = [float(value) for value in context.get("observed_information_fractions") or []]
    observed_p_values = [float(value) for value in context.get("observed_p_values") or []]
    schedule = []
    z_alpha = NormalDist().inv_cdf(1 - alpha / 2)
    previous_alpha = 0.0
    for look in range(1, looks + 1):
        information_fraction = (
            observed_fractions[look - 1]
            if look <= len(observed_fractions)
            else look / looks
        )
        if method == "obrien_fleming":
            cumulative_alpha = 2 * (1 - NormalDist().cdf(z_alpha / math.sqrt(information_fraction)))
        elif method == "pocock":
            cumulative_alpha = alpha * math.log(1 + (math.e - 1) * information_fraction)
        else:
            cumulative_alpha = alpha if look == looks else 0.0
        incremental_alpha = max(0.0, cumulative_alpha - previous_alpha)
        nominal_boundary = incremental_alpha
        row = (
            {
                "look": look,
                "information_fraction": _round_float(information_fraction),
                "cumulative_alpha": _round_float(cumulative_alpha),
                "incremental_alpha": _round_float(incremental_alpha),
                "nominal_p_boundary": _round_float(nominal_boundary),
            }
        )
        if look <= len(observed_p_values):
            row["observed_p_value"] = _round_float(observed_p_values[look - 1])
            row["boundary_crossed"] = observed_p_values[look - 1] <= nominal_boundary
        schedule.append(row)
        previous_alpha = cumulative_alpha
    history_complete = len(observed_p_values) == looks if looks > 1 else True
    history_matches_current_result = (
        True
        if not observed_p_values or current_p_value is None
        else abs(observed_p_values[-1] - current_p_value) <= max(0.0001, abs(current_p_value) * 0.1)
    )
    if looks == 1:
        decision = "ok"
        reason = "Запланирован один финальный анализ."
    elif method == "fixed_horizon":
        decision = "failed"
        reason = "Повторные просмотры заявлены без sequential-коррекции."
    elif not history_complete and context.get("analysis_mode") == "confirmatory":
        decision = "failed"
        reason = "Для подтверждающего sequential-анализа отсутствует полная история фактических просмотров."
    elif not history_matches_current_result:
        decision = "failed"
        reason = "Последний p-value истории просмотров не совпадает с текущим результатом."
    elif not history_complete:
        decision = "warning"
        reason = "План расходования alpha описан, но фактическая история просмотров неполна."
    else:
        decision = "ok"
        reason = "Фактическая история просмотров проверена по консервативным alpha-spending границам."
    return {
        "analysis_looks": looks,
        "method": method,
        "alpha": alpha,
        "decision": decision,
        "reason": reason,
        "alpha_spending_schedule": schedule,
        "history_complete": history_complete,
        "history_matches_current_result": history_matches_current_result,
        "effect_boundary_crossed": any(bool(row.get("boundary_crossed")) for row in schedule),
        "exact_boundary_available": history_complete,
        "boundary_method": "консервативные непересекающиеся incremental-alpha границы",
    }


def _build_ab_protocol_audit(df: pd.DataFrame, context: Mapping[str, Any]) -> dict[str, Any]:
    """Аудирует измеримость exposure и явные допущения экспериментального протокола."""
    exposure_column = context.get("exposure_column")
    exposure = {"column": exposure_column, "calculated": False, "exposed_share": None}
    if exposure_column and exposure_column in df.columns:
        values = pd.to_numeric(df[exposure_column], errors="coerce")
        exposure = {
            "column": exposure_column,
            "calculated": True,
            "exposed_share": _round_float(float((values > 0).mean())),
            "missing_share": _round_float(float(values.isna().mean())),
        }
    exclusion_rule = context.get("exclusion_rule")
    interference = str(context.get("interference_assumption") or "unknown")
    missing = []
    if not exposure_column:
        missing.append("exposure_column")
    if not exclusion_rule:
        missing.append("exclusion_rule")
    if interference == "unknown":
        missing.append("interference_assumption")
    decision = "ok" if not missing else "insufficient"
    return {
        "decision": decision,
        "exposure": exposure,
        "exclusion_rule": exclusion_rule,
        "interference_assumption": interference,
        "missing_fields": missing,
        "caution": "Контракт фиксирует протокол, но не доказывает отсутствие скрытой интерференции или исключений.",
    }


def _build_ab_guardrail_audit(
    df: pd.DataFrame,
    *,
    treatment: str,
    control_value: Any,
    variant_value: Any,
    guardrail_metrics: list[str],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Сравнивает заранее названные защитные метрики между основной парой групп."""
    comparisons = []
    for metric in guardrail_metrics:
        if metric not in df.columns:
            continue
        frame = df[[treatment, metric]].dropna()
        if frame.empty:
            continue
        numeric = pd.to_numeric(frame[metric], errors="coerce")
        if numeric.notna().mean() >= 0.95:
            left = numeric.loc[frame[treatment] == control_value].dropna()
            right = numeric.loc[frame[treatment] == variant_value].dropna()
            if len(left) < 5 or len(right) < 5:
                continue
            result = _two_group_difference(left, right, alpha=alpha)
            comparisons.append(
                {
                    "metric": metric,
                    "comparison": f"{variant_value} vs {control_value}",
                    "kind": "numeric_or_binary",
                    "difference": _round_float(result["difference"]),
                    "ci_low": _round_float(result["ci_low"]),
                    "ci_high": _round_float(result["ci_high"]),
                    "p_value": _round_float(result["p_value"]),
                }
            )
            continue
        categories = _safe_value_counts(frame[metric].astype(str)).head(10).index.tolist()
        category_rows = []
        for category in categories:
            left = (frame.loc[frame[treatment] == control_value, metric].astype(str) == category).astype(int)
            right = (frame.loc[frame[treatment] == variant_value, metric].astype(str) == category).astype(int)
            if len(left) < 5 or len(right) < 5:
                continue
            result = _two_group_difference(left, right, alpha=alpha)
            category_rows.append(
                {
                    "category": category,
                    "difference": _round_float(result["difference"]),
                    "p_value": _round_float(result["p_value"]),
                }
            )
        if not category_rows:
            continue
        category_adjusted = _holm_adjustment([float(row["p_value"]) for row in category_rows])
        for row, adjusted_p in zip(category_rows, category_adjusted):
            row["p_value_adjusted_holm"] = adjusted_p
        comparisons.append(
            {
                "metric": metric,
                "comparison": f"{variant_value} vs {control_value}",
                "kind": "categorical_distribution",
                "difference": max(abs(float(row["difference"])) for row in category_rows),
                "p_value": min(float(row["p_value"]) for row in category_rows),
                "categories": category_rows,
            }
        )
    adjusted = _holm_adjustment([float(row["p_value"]) for row in comparisons])
    for row, adjusted_p in zip(comparisons, adjusted):
        row["p_value_adjusted_holm"] = adjusted_p
    return {
        "calculated": bool(comparisons),
        "comparisons": comparisons,
        "decision": (
            "warning"
            if any(float(row["p_value_adjusted_holm"]) < 0.05 for row in comparisons)
            else "ok"
            if comparisons
            else "insufficient"
        ),
        "caution": "Без заранее заданного допустимого направления отличие защитной метрики является предупреждением, а не автоматической остановкой.",
    }


def _build_ab_certification(
    *,
    unit_audit: dict[str, Any],
    srm: dict[str, Any] | None,
    balance: dict[str, Any],
    outcome_missingness: dict[str, Any],
    mde: dict[str, Any],
    allocation_source: str,
    left_n: int,
    right_n: int,
    experiment_contract: dict[str, Any],
    sequential_testing: dict[str, Any],
    protocol_audit: dict[str, Any],
) -> dict[str, Any]:
    """Формирует строгий паспорт готовности A/B-анализа."""
    gates = [
        {
            "code": "explicit_randomization_unit",
            "status": "passed" if unit_audit.get("column") else "failed",
            "evidence": unit_audit.get("column"),
        },
        {
            "code": "clean_assignment",
            "status": "passed" if unit_audit.get("decision") == "ok" else "failed",
            "evidence": unit_audit.get("contaminated_units"),
        },
        {
            "code": "planned_allocation",
            "status": "passed" if allocation_source != "unknown" else "warning",
            "evidence": allocation_source,
        },
        {
            "code": "sample_ratio_mismatch",
            "status": (
                "passed"
                if srm and srm.get("decision") == "ok"
                else "failed"
                if srm and srm.get("decision") == "failed"
                else "warning"
            ),
            "evidence": srm.get("p_value") if srm else None,
        },
        {
            "code": "outcome_attrition",
            "status": "failed" if outcome_missingness.get("decision") == "failed" else outcome_missingness.get("decision", "warning"),
            "evidence": outcome_missingness.get("max_gap"),
        },
        {
            "code": "baseline_balance",
            "status": balance.get("decision", "insufficient"),
            "evidence": balance.get("max_abs_standardized_difference"),
        },
        {
            "code": "minimum_group_size",
            "status": "passed" if min(left_n, right_n) >= 50 else "warning",
            "evidence": min(left_n, right_n),
        },
        {
            "code": "mde_available",
            "status": "passed" if mde.get("calculated") else "failed",
            "evidence": mde.get("absolute_effect"),
        },
        {
            "code": "experiment_contract",
            "status": (
                "warning"
                if experiment_contract.get("analysis_mode") == "confirmatory"
                and experiment_contract.get("decision") != "accepted"
                else "passed"
                if experiment_contract.get("analysis_mode") == "confirmatory"
                else "not_applicable"
            ),
            "evidence": experiment_contract.get("missing_fields"),
        },
        {
            "code": "sequential_testing",
            "status": (
                "failed"
                if sequential_testing.get("decision") == "failed"
                else "warning"
                if sequential_testing.get("decision") == "warning"
                else "passed"
            ),
            "evidence": sequential_testing.get("method"),
        },
        {
            "code": "experiment_protocol",
            "status": (
                "passed"
                if protocol_audit.get("decision") == "ok"
                else "warning"
                if experiment_contract.get("analysis_mode") == "confirmatory"
                else "not_applicable"
            ),
            "evidence": protocol_audit.get("missing_fields"),
        },
    ]
    failed = [gate["code"] for gate in gates if gate["status"] == "failed"]
    warnings = [gate["code"] for gate in gates if gate["status"] in {"warning", "insufficient"}]
    decision = "failed" if failed else "insufficient" if warnings else "candidate"
    return {
        "decision": decision,
        "support_level": "strict_candidate" if decision == "candidate" else "mvp_estimator",
        "gates": gates,
        "failed_gates": failed,
        "warning_gates": warnings,
        "mde": mde,
        "external_assumptions": [
            "Отсутствует интерференция между единицами рандомизации.",
            "Назначение группы действительно случайно и исполнено без скрытых исключений.",
            "Результат измерен после назначения и одинаковым способом для обеих групп.",
            "Не было незапланированных повторных просмотров результата без sequential-коррекции.",
        ],
        "certification_note": (
            "Статус strict_candidate подтверждает реализованные диагностики, но не заменяет "
            "экспериментальный протокол и предметный аудит."
        ),
    }


def _find_randomization_unit(profile: dict[str, Any], treatment: str) -> str | None:
    """Ищет явную единицу назначения экспериментальной группы."""
    explicit = (profile.get("context_hints") or {}).get("randomization_unit")
    if explicit:
        return str(explicit)
    preferred = re.compile(r"(randomization|assignment|experiment)_unit|unit_(id|key)|рандом", re.I)
    candidates = [
        str(card["name"])
        for card in profile["column_cards"]
        if str(card["name"]) != treatment and preferred.search(str(card["name"]))
    ]
    return _first(candidates)


def _find_ab_baseline_columns(
    profile: dict[str, Any],
    outcome: str,
    treatment: str,
    unit_column: str | None,
) -> list[str]:
    """Ищет числовые признаки, которые по названию похожи на измеренные до эксперимента."""
    pattern = re.compile(r"(pre|prior|previous|before|baseline|до_|предыдущ)", re.I)
    excluded = {outcome, treatment, unit_column}
    return [
        name
        for name in profile["numeric_columns"]
        if name not in excluded and pattern.search(str(name))
    ][:8]


def _find_planned_allocation(
    df: pd.DataFrame,
    context: Mapping[str, Any] | None = None,
) -> tuple[float | None, str]:
    """Ищет явную постоянную плановую долю правой экспериментальной группы."""
    explicit = (context or {}).get("planned_treatment_share")
    if explicit is not None:
        return float(explicit), "research_context.planned_treatment_share"
    pattern = re.compile(r"(expected|planned|target).*(share|allocation|ratio)", re.I)
    for raw_name in df.columns:
        name = str(raw_name)
        if not pattern.search(name):
            continue
        values = pd.to_numeric(df[raw_name], errors="coerce").dropna().unique()
        if len(values) != 1:
            continue
        value = float(values[0])
        if 0 < value < 1:
            if re.search(r"(control|left)", name, re.I):
                value = 1 - value
            return value, name
    return None, "unknown"


def _audit_randomization_unit(
    work: pd.DataFrame,
    unit_column: str | None,
    treatment: str,
) -> dict[str, Any]:
    """Проверяет независимость и загрязнение единиц рандомизации."""
    if not unit_column:
        return {
            "column": None,
            "raw_rows": int(len(work)),
            "analysis_units": int(len(work)),
            "aggregated": False,
            "contaminated_units": 0,
            "decision": "warning",
        }
    treatment_counts = work.groupby(unit_column, dropna=False)[treatment].agg(
        lambda series: _safe_nunique(series, dropna=True)
    )
    contaminated = int((treatment_counts > 1).sum())
    units = _safe_nunique(work[unit_column], dropna=True)
    return {
        "column": unit_column,
        "raw_rows": int(len(work)),
        "analysis_units": units,
        "aggregated": units < len(work),
        "contaminated_units": contaminated,
        "decision": "failed" if contaminated else "ok",
    }


def _aggregate_ab_to_randomization_unit(
    work: pd.DataFrame,
    *,
    unit_column: str | None,
    treatment: str,
    outcome: str,
    baseline_columns: list[str],
    contaminated_units: int,
) -> pd.DataFrame:
    """Агрегирует строки до единицы рандомизации, если это безопасно."""
    if not unit_column or contaminated_units:
        return work[[treatment, outcome, *baseline_columns]].copy()
    aggregations = {outcome: "mean", **{name: "mean" for name in baseline_columns}}
    return work.groupby([unit_column, treatment], as_index=False, observed=True).agg(aggregations)



def _ab_baseline_balance(
    work: pd.DataFrame,
    treatment: str,
    left_value: Any,
    right_value: Any,
    baseline_columns: list[str],
) -> dict[str, Any]:
    """Оценивает баланс числовых признаков до эксперимента через SMD."""
    features = []
    for name in baseline_columns:
        left = pd.to_numeric(work.loc[work[treatment] == left_value, name], errors="coerce").dropna()
        right = pd.to_numeric(work.loc[work[treatment] == right_value, name], errors="coerce").dropna()
        if len(left) < 5 or len(right) < 5:
            continue
        pooled_std = math.sqrt(max((float(left.var(ddof=1)) + float(right.var(ddof=1))) / 2, 0.0))
        smd = 0.0 if pooled_std == 0 else (float(right.mean()) - float(left.mean())) / pooled_std
        features.append({"column": name, "standardized_difference": _round_float(smd)})
    max_abs = max((abs(float(item["standardized_difference"])) for item in features), default=None)
    return {
        "calculated": bool(features),
        "features": features,
        "max_abs_standardized_difference": _round_float(max_abs),
        "decision": (
            "failed"
            if max_abs is not None and max_abs > 0.25
            else "warning"
            if max_abs is not None and max_abs > 0.1
            else "ok"
            if features
            else "insufficient"
        ),
        "threshold": 0.1,
        "failure_threshold": 0.25,
    }


def _ab_cuped_adjustment(
    work: pd.DataFrame,
    outcome: str,
    treatment: str,
    left_value: Any,
    right_value: Any,
    baseline_columns: list[str],
    *,
    predeclared_baseline: str | None = None,
    cuped_mode: str = "auto",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Считает CUPED-коррекцию с явным разделением строгого и exploratory выбора baseline."""
    if cuped_mode == "crossfit":
        return {
            "calculated": False,
            "baseline_column": None,
            "selection_policy": "crossfit_requested_not_implemented",
            "interval_coverage_reliable": False,
            "publication_status": "not_available",
            "reason": "Cross-fit/CUPAC CUPED пока не реализован; навигатор не имитирует строгий интервал.",
        }
    if cuped_mode == "predeclared" and not predeclared_baseline:
        return {
            "calculated": False,
            "baseline_column": None,
            "selection_policy": "predeclared_missing_baseline",
            "interval_coverage_reliable": False,
            "publication_status": "not_available",
            "reason": "Для predeclared CUPED нужно заранее указать cuped_baseline в research_context.",
        }
    candidate_columns = (
        [predeclared_baseline]
        if predeclared_baseline
        else baseline_columns
    )
    candidates: list[dict[str, Any]] = []
    for baseline in candidate_columns:
        if not baseline or baseline not in baseline_columns:
            continue
        sample = work[[outcome, treatment, baseline]].dropna().copy()
        if len(sample) < 20:
            continue
        x = pd.to_numeric(sample[baseline], errors="coerce")
        y = pd.to_numeric(sample[outcome], errors="coerce")
        variance = float(x.var(ddof=1))
        if not math.isfinite(variance) or variance <= 0:
            continue
        theta = float(x.cov(y) / variance)
        if not math.isfinite(theta):
            continue
        adjusted = y - theta * (x - float(x.mean()))
        left = adjusted.loc[sample[treatment] == left_value]
        right = adjusted.loc[sample[treatment] == right_value]
        if len(left) < 5 or len(right) < 5:
            continue
        comparison = _two_group_difference(left, right, alpha=alpha)
        raw_variance = float(y.var(ddof=1))
        adjusted_variance = float(adjusted.var(ddof=1))
        reduction = 0.0 if raw_variance <= 0 else 1 - adjusted_variance / raw_variance
        candidates.append({
            "calculated": True,
            "baseline_column": baseline,
            "theta": _round_float(theta),
            "adjusted_difference": _round_float(comparison["difference"]),
            "ci_low": _round_float(comparison["ci_low"]),
            "ci_high": _round_float(comparison["ci_high"]),
            "p_value": _round_float(comparison["p_value"]),
            "variance_reduction": _round_float(reduction),
            "raw_variance": _round_float(raw_variance),
            "adjusted_variance": _round_float(adjusted_variance),
            "rows_used": int(len(sample)),
        })
    candidate_summary = sorted(
        [
            {
                "baseline_column": candidate["baseline_column"],
                "variance_reduction": candidate["variance_reduction"],
                "theta": candidate["theta"],
            }
            for candidate in candidates
        ],
        key=lambda item: float(item["variance_reduction"] or 0.0),
        reverse=True,
    )
    if predeclared_baseline:
        if candidates:
            selected = dict(candidates[0])
            selected["selection_policy"] = "predeclared_research_context"
            selected["interval_coverage_reliable"] = True
            selected["publication_status"] = "publishable"
            selected["coverage_note"] = "Baseline задан до расчёта через research_context; интервал не выбран по максимуму in-sample variance reduction."
            selected["candidate_baselines"] = candidate_summary
            return selected
        return {
            "calculated": False,
            "baseline_column": predeclared_baseline,
            "selection_policy": "predeclared_research_context",
            "interval_coverage_reliable": False,
            "publication_status": "not_available",
            "reason": "Заранее заданный CUPED baseline не удалось использовать: мало строк, нечисловой или константный признак.",
            "candidate_baselines": candidate_summary,
        }
    useful = [
        candidate for candidate in candidates
        if float(candidate["variance_reduction"] or 0.0) > 0.01
    ]
    if useful:
        best = dict(max(useful, key=lambda item: float(item["variance_reduction"] or 0.0)))
        best["selection_policy"] = "auto_in_sample_max_variance_reduction"
        best["interval_coverage_reliable"] = False
        best["publication_status"] = "exploratory_diagnostic_only"
        best["coverage_note"] = "Baseline выбран автоматически на тех же данных по максимуму снижения дисперсии; доверительный интервал CUPED нельзя считать строгим coverage-интервалом."
        best["candidate_baselines"] = candidate_summary
        return best
    if candidates:
        return {
            "calculated": False,
            "baseline_column": None,
            "selection_policy": "auto_in_sample_max_variance_reduction",
            "interval_coverage_reliable": False,
            "publication_status": "not_available",
            "reason": "Ни один baseline-признак не дал заметного снижения дисперсии CUPED.",
            "candidate_baselines": candidate_summary,
        }
    return {
        "calculated": False,
        "baseline_column": None,
        "selection_policy": "auto_in_sample_max_variance_reduction",
        "interval_coverage_reliable": False,
        "publication_status": "not_available",
        "reason": "Не найден пригодный числовой признак до эксперимента.",
    }


def _score_group_comparison(left_n: int, right_n: int) -> float:
    total = left_n + right_n
    minority_share = min(left_n, right_n) / total if total else 0
    score = 35.0
    if total >= 100:
        score += 20
    if minority_share >= 0.2:
        score += 20
    elif minority_share >= 0.05:
        score += 10
    return max(0.0, min(100.0, score))


def _practical_effect_label(effect: float) -> str:
    if effect < 0.1:
        return "почти незаметный размер различия"
    if effect < 0.2:
        return "небольшой размер различия"
    if effect < 0.5:
        return "умеренный размер различия"
    if effect < 0.8:
        return "заметный размер различия"
    return "крупный размер различия"



def build_group_comparison_pipeline(
    df: pd.DataFrame,
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> dict[str, Any] | None:
    """Строит сравнение групп и расширенный A/B-аудит, если найден эксперимент."""
    outcome = _first(roles["outcome_candidates"])
    treatment = _first(roles["treatment_candidates"])
    if not outcome or not treatment:
        return None

    context = profile.get("context_hints") or {}
    alpha = float(context.get("alpha", 0.05))
    randomized = _has_randomization_design(profile)
    randomization_evidence = _randomization_design_evidence(profile)
    unit_column = _find_randomization_unit(profile, treatment) if randomized else None
    baseline_columns = _find_ab_baseline_columns(profile, outcome, treatment, unit_column)
    predeclared_cuped_baseline = context.get("cuped_baseline")
    if predeclared_cuped_baseline and predeclared_cuped_baseline not in baseline_columns:
        baseline_columns = [str(predeclared_cuped_baseline), *baseline_columns]
    exposure_column = context.get("exposure_column")
    selected_columns = list(dict.fromkeys([outcome, treatment, unit_column, exposure_column, *baseline_columns]))
    raw_work = df[[name for name in selected_columns if name]].dropna(subset=[treatment]).copy()
    if _has_nested_values(raw_work[treatment].dropna()):
        return None
    numeric_outcome = pd.to_numeric(raw_work[outcome], errors="coerce")
    if int(numeric_outcome.notna().sum()) < 20:
        return None
    raw_work[outcome] = numeric_outcome
    outcome_missingness = _ab_outcome_missingness(raw_work, outcome, treatment)
    unit_audit = _audit_randomization_unit(raw_work, unit_column, treatment)
    work = raw_work.dropna(subset=[outcome]).copy()
    if len(work) < 20 or _safe_nunique(work[treatment], dropna=True) < 2:
        return None

    values = sorted(_safe_unique_values(work[treatment], dropna=True), key=lambda item: str(item))
    control_hint = context.get("control_group")
    left_value = next((value for value in values if str(value) == str(control_hint)), values[0])
    right_values = [value for value in values if value != left_value]
    right_value = right_values[0]
    analysis = _aggregate_ab_to_randomization_unit(
        work,
        unit_column=unit_column,
        treatment=treatment,
        outcome=outcome,
        baseline_columns=baseline_columns,
        contaminated_units=unit_audit["contaminated_units"],
    )
    left = analysis.loc[analysis[treatment] == left_value, outcome].astype(float)
    right = analysis.loc[analysis[treatment] == right_value, outcome].astype(float)
    if len(left) < 5 or len(right) < 5:
        return None

    comparison = _two_group_difference(left, right, alpha=alpha)
    pairwise_comparisons = []
    for variant in right_values:
        variant_values = analysis.loc[analysis[treatment] == variant, outcome].astype(float)
        if len(variant_values) < 5:
            continue
        pairwise = _two_group_difference(left, variant_values, alpha=alpha)
        pairwise_comparisons.append(
            {
                "control_group": str(left_value),
                "variant_group": str(variant),
                "difference": _round_float(pairwise["difference"]),
                "ci_low": _round_float(pairwise["ci_low"]),
                "ci_high": _round_float(pairwise["ci_high"]),
                "p_value": pairwise["p_value"],
                "inference_method": pairwise["inference_method"],
            }
        )
    adjusted_pairwise = _holm_adjustment([float(row["p_value"]) for row in pairwise_comparisons])
    for row, adjusted_p in zip(pairwise_comparisons, adjusted_pairwise):
        row["p_value_adjusted_holm"] = adjusted_p
    left_mean = comparison["left_mean"]
    right_mean = comparison["right_mean"]
    difference = comparison["difference"]
    standardized_effect = comparison["standardized_effect"]
    practical_label = _practical_effect_label(abs(standardized_effect))
    expected_right_share, allocation_source = _find_planned_allocation(df, context)
    srm = (
        _sample_ratio_mismatch_check(
            *_ab_assignment_group_sizes(
                raw_work,
                unit_column=unit_column,
                treatment=treatment,
                left_value=left_value,
                right_value=right_value,
                contaminated_units=unit_audit["contaminated_units"],
            ),
            expected_right_share=expected_right_share,
            source=allocation_source,
        )
        if randomized and len(values) == 2
        else None
    )
    balance = _ab_baseline_balance(analysis, treatment, left_value, right_value, baseline_columns)
    cuped = _ab_cuped_adjustment(
        analysis,
        outcome,
        treatment,
        left_value,
        right_value,
        baseline_columns,
        predeclared_baseline=str(predeclared_cuped_baseline) if predeclared_cuped_baseline else None,
        cuped_mode=str(context.get("cuped_mode") or "auto"),
        alpha=alpha,
    )
    mde = _ab_minimum_detectable_effect(
        left,
        right,
        alpha=float(context.get("alpha", 0.05)),
        target_power=float(context.get("target_power", 0.8)),
    )
    experiment_contract = _build_ab_experiment_contract(context)
    sequential_testing = _build_ab_sequential_audit(
        context,
        current_p_value=float(comparison["p_value"]),
    )
    protocol_audit = _build_ab_protocol_audit(df, context)
    guardrail_audit = _build_ab_guardrail_audit(
        df,
        treatment=treatment,
        control_value=left_value,
        variant_value=right_value,
        guardrail_metrics=list(context.get("guardrail_metrics") or []),
        alpha=alpha,
    )
    certification = _build_ab_certification(
        unit_audit=unit_audit,
        srm=srm,
        balance=balance,
        outcome_missingness=outcome_missingness,
        mde=mde,
        allocation_source=allocation_source,
        left_n=len(left),
        right_n=len(right),
        experiment_contract=experiment_contract,
        sequential_testing=sequential_testing,
        protocol_audit=protocol_audit,
    )
    stop_reasons = []
    if randomized and unit_audit["decision"] == "failed":
        stop_reasons.append("Единица рандомизации попала в несколько групп.")
    if randomized and srm and srm["decision"] == "failed":
        stop_reasons.append("SRM: фактическое распределение групп не совпадает с плановым.")
    if randomized and outcome_missingness["decision"] == "failed":
        stop_reasons.append("Найдены дифференциальные пропуски результата между группами.")
    if randomized and balance["decision"] == "failed":
        stop_reasons.append("Сильный дисбаланс факторов до эксперимента ставит рандомизацию под сомнение.")
    if randomized and sequential_testing["decision"] == "failed":
        stop_reasons.append(str(sequential_testing["reason"]))
    calculation_stopped = bool(stop_reasons)
    diagnostic_warning = bool(
        randomized
        and (
            balance["decision"] in {"warning", "insufficient"}
            or (
                not randomization_evidence["confirmed"]
                and not randomization_evidence["structurally_recognized"]
            )
        )
    )

    code = "\n".join(
        [
            f"work = df[[{outcome!r}, {treatment!r}{', ' + repr(unit_column) if unit_column else ''}]].dropna().copy()",
            f"grouped = work.groupby({treatment!r})[{outcome!r}].agg(['count', 'mean', 'std'])",
            "# CUPED: скорректируйте целевую метрику по признаку, измеренному до эксперимента.",
            f"# baseline = {cuped.get('baseline_column')!r}; theta = {cuped.get('theta')!r}",
            f"# selection_policy = {cuped.get('selection_policy')!r}; interval_coverage_reliable = {cuped.get('interval_coverage_reliable')!r}",
            "grouped",
        ]
    )

    result_table = [
        {"group": str(left_value), "n": int(len(left)), "mean": _round_float(left_mean), "std": _round_float(left.std(ddof=1))},
        {"group": str(right_value), "n": int(len(right)), "mean": _round_float(right_mean), "std": _round_float(right.std(ddof=1))},
        {
            "group": "разница",
            "n": int(len(analysis)),
            "mean": _round_float(difference),
        },
    ]
    if cuped["calculated"] and cuped.get("interval_coverage_reliable"):
        result_table.append(
            {
                "group": "CUPED-разница",
                "n": int(len(analysis)),
                "mean": cuped["adjusted_difference"],
            }
        )

    return {
        "id": "ab-test" if randomized else "group-comparison",
        "title": "Исследование: A/B-сравнение" if randomized else "Исследование 2: сравнение двух групп",
        "method": "A/B Test" if randomized else "Group comparison",
        "claim_type": "causal candidate" if randomized else "descriptive",
        "status": "stopped" if calculation_stopped else "draft" if diagnostic_warning else "ready",
        "score": max(
            0.0,
            min(
                100.0,
                _score_group_comparison(len(left), len(right))
                + (10 if randomized else 0)
                - (20 if diagnostic_warning else 0)
                - (40 if balance["decision"] == "failed" else 0),
            ),
        ),
        "score_reasons": [
            *stop_reasons,
            f"Размеры групп на уровне анализа: {len(left)} и {len(right)}.",
            (
                "Рандомизация явно описана в research_context."
                if randomization_evidence["confirmed"]
                else "Найдены структурные поля эксперимента; случайное назначение всё равно нужно подтвердить."
                if randomization_evidence["structurally_recognized"]
                else "Название поля похоже на экспериментальное, но не доказывает случайное назначение."
            )
            if randomized
            else "Это полезный первый разрез, но не причинная оценка.",
            f"Баланс до эксперимента: {balance['decision']}.",
            f"CUPED: {cuped.get('selection_policy')}; строгий interval coverage: {bool(cuped.get('interval_coverage_reliable'))}.",
        ],
        "blocking_reasons": stop_reasons,
        "question": f"Отличается ли средний {outcome!r} между группами по {treatment!r}?",
        "sample_size": int(len(analysis)),
        "metrics": {
            "left_group": str(left_value),
            "right_group": str(right_value),
            "variant_count": len(values),
            "pairwise_comparisons": pairwise_comparisons,
            "difference": _round_float(difference),
            "ci_low": _round_float(comparison["ci_low"]),
            "ci_high": _round_float(comparison["ci_high"]),
            "standardized_effect": _round_float(standardized_effect),
            "relative_difference": _round_float(comparison["relative_difference"]),
            "p_value": comparison["p_value"],
            "inference_method": comparison["inference_method"],
            "randomization_unit": unit_audit,
            "row_flow": {
                "Исходных строк": len(df),
                "Без группы": len(df) - len(raw_work),
                "Без числового результата среди оставшихся": len(raw_work) - len(work),
                "Строк перед агрегацией": len(work),
                "Без ключа при агрегации": (int(work[unit_column].isna().sum())
                                          if unit_column and not unit_audit["contaminated_units"] else 0),
                "Единиц после подготовки": len(analysis),
                "Единиц в первой паре": len(left) + len(right),
            },
            "outcome_missingness": outcome_missingness,
            "baseline_balance": balance,
            "cuped": cuped,
            "mde": mde,
            "experiment_contract": experiment_contract,
            "randomization_design": randomization_evidence,
            "sequential_testing": sequential_testing,
            "protocol_audit": protocol_audit,
            "guardrail_audit": guardrail_audit,
            "certification": certification,
            **({"srm": srm} if srm else {}),
        },
        "uncertainty": {
            "available": True,
            "method": (
                f"{_round_float((1 - alpha) * 100)}% интервал на уровне единицы рандомизации: "
                f"{comparison['inference_method']}"
            ),
            "confidence_level": _round_float(1 - alpha),
        },
        "practical_significance": f"Стандартизированная разница: {_round_float(standardized_effect)} ({practical_label}). Предметный порог значимости должен задать пользователь.",
        "result_table": result_table,
        "chart": [
            {"label": str(left_value), "value": left_mean},
            {"label": str(right_value), "value": right_mean},
        ],
        "code": code,
        "how_to_read": [
            "Сначала проверьте единицу рандомизации и отсутствие попадания одного юнита в обе группы.",
            "SRM сравнивает фактические размеры групп с найденным плановым распределением.",
            "Баланс до эксперимента и CUPED используют только признаки, измеренные до назначения группы.",
            "CUPED-интервал можно читать как строгий только если baseline был задан заранее, а не выбран автоматически по этим же данным.",
        ],
        "cautions": [
            "Без плановой доли SRM не проверяется. Укажите planned_treatment_share для второй группы."
            if randomized
            else "Разница групп не равна эффекту, если группы изначально отличались.",
            "Автоматически найденные baseline-поля необходимо предметно подтвердить как измеренные до эксперимента; auto-CUPED является диагностикой, а не строгой публикационной поправкой.",
            "CUPED повышает точность, но не исправляет нарушение рандомизации.",
        ],
    }

