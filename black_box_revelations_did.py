"""DiD/TWFE family pipelines для Black Box Revelations.

Модуль держит расчёт простой DiD-диагностики отдельно от монолита. TWFE пока остаётся
навигационным методом в registry/safety matrix, а здесь живёт вычисляемая DiD-ветка.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from black_box_revelations_common import (
    CAUSAL_HEURISTIC_THRESHOLDS,
    _first,
    _round_float,
)
from black_box_revelations_stats import two_group_difference as _two_group_difference
from black_box_revelations_table_ops import (
    has_nested_values as _has_nested_values,
    safe_nunique as _safe_nunique,
    safe_unique_values as _safe_unique_values,
)


def _build_did_pipeline(
    df: pd.DataFrame,
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> dict[str, Any] | None:
    """Строит простую DiD-оценку и набор preflight-диагностик."""
    outcome = _first(roles["outcome_candidates"])
    treatment = _first(roles["treatment_candidates"])
    time_col = _first(roles["time_candidates"])
    entity = _first(roles["panel_entity_candidates"])
    if not all([outcome, treatment, time_col, entity]):
        return None
    if outcome not in profile["numeric_columns"]:
        return None

    cards = {card["name"]: card for card in profile.get("column_cards", [])}
    if len(work_columns := {entity, time_col, treatment, outcome}) != 4 or any(
        cards.get(name, {}).get("is_constant") for name in work_columns
    ):
        return _stopped_did_pipeline(outcome, treatment, time_col, entity,
                                     "Для DiD нужны разные поля, вариация результата, две группы и периоды до и после.")

    work = df[[entity, time_col, treatment, outcome]].dropna().copy()
    if _has_nested_values(work[treatment].dropna()):
        return _stopped_did_pipeline(
            outcome,
            treatment,
            time_col,
            entity,
            "колонка воздействия содержит списки или массивы; сначала нормализуйте её в атомарный признак",
        )
    if len(work) < 40 or _safe_nunique(work[treatment], dropna=True) != 2:
        return _stopped_did_pipeline(
            outcome,
            treatment,
            time_col,
            entity,
            "нет достаточной treated/control структуры",
        )

    work[time_col] = pd.to_datetime(work[time_col], errors="coerce")
    work = work.dropna(subset=[time_col])
    if work.empty:
        return _stopped_did_pipeline(
            outcome,
            treatment,
            time_col,
            entity,
            "временная колонка не разобралась как дата",
        )

    treated_values = sorted(_safe_unique_values(work[treatment], dropna=True), key=lambda item: str(item))
    treated_value = treated_values[-1]
    raw_treatment = (work[treatment] == treated_value).astype(int)
    explicit_intervention = (profile.get("context_hints") or {}).get("intervention")
    intervention_date = _did_intervention_date(df, explicit_intervention, time_col)
    entity_treatment_variation = raw_treatment.groupby(work[entity]).nunique(dropna=True)
    static_group = bool((entity_treatment_variation <= 1).all())
    if static_group and intervention_date is not None:
        treated_entities = set(work.loc[raw_treatment == 1, entity])
        first_treated = pd.Series(
            {entity_value: intervention_date for entity_value in treated_entities},
            dtype="datetime64[ns]",
        )
        work["_treated"] = (
            work[entity].isin(treated_entities) & (work[time_col] >= intervention_date)
        ).astype(int)
        treatment_encoding = "static_group_with_explicit_intervention"
    else:
        work["_treated"] = raw_treatment
        first_treated = work.loc[work["_treated"] == 1].groupby(entity)[time_col].min()
        treated_entities = set(first_treated.index)
        treatment_encoding = "time_varying_adoption"
    if not treated_entities:
        return _stopped_did_pipeline(
            outcome,
            treatment,
            time_col,
            entity,
            "нет объектов с воздействием",
        )

    global_start = pd.Timestamp(intervention_date or first_treated.min())
    work["_group"] = np.where(work[entity].isin(treated_entities), "treated", "control")
    work["_post"] = np.where(work[time_col] >= global_start, "post", "pre")
    cell = work.groupby(["_group", "_post"], observed=True)[outcome].agg(["count", "mean"]).reset_index()
    lookup = {(row["_group"], row["_post"]): row for _, row in cell.iterrows()}
    required = [("treated", "pre"), ("treated", "post"), ("control", "pre"), ("control", "post")]
    missing = [key for key in required if key not in lookup or int(lookup[key]["count"]) < 5]
    if missing:
        return _stopped_did_pipeline(
            outcome,
            treatment,
            time_col,
            entity,
            "нет достаточно наблюдений в pre/post x treated/control ячейках",
        )

    adoption = _did_adoption_audit(work, entity, time_col, "_treated")
    treated_delta = float(lookup[("treated", "post")]["mean"] - lookup[("treated", "pre")]["mean"])
    control_delta = float(lookup[("control", "post")]["mean"] - lookup[("control", "pre")]["mean"])
    did_estimate = treated_delta - control_delta
    pre_gap = float(lookup[("treated", "pre")]["mean"] - lookup[("control", "pre")]["mean"])
    pretrend = _did_pretrend_diagnostic(work, time_col, outcome, global_start)
    reference_scale = _did_reference_scale(work, time_col, outcome, global_start)
    event_study = _did_event_study_diagnostic(
        work, entity, time_col, outcome, first_treated, reference_scale=reference_scale
    )
    placebo = _did_placebo_diagnostic(
        work, time_col, outcome, global_start, reference_scale=reference_scale
    )
    cluster_uncertainty = _did_cluster_uncertainty(work, entity, outcome)
    published_estimate = (
        float(cluster_uncertainty["estimate"])
        if cluster_uncertainty.get("calculated")
        else did_estimate
    )
    failed_diagnostics = [
        name
        for name, diagnostic in (
            ("pre-trend", pretrend),
            ("placebo-дата", placebo),
        )
        if diagnostic.get("decision") == "warning"
    ]
    supporting_warnings = (
        ["event-study до события"]
        if event_study.get("decision") == "warning"
        else []
    )
    incomplete_diagnostics = [
        name
        for name, diagnostic in (("pre-trend", pretrend),)
        if diagnostic.get("decision") == "insufficient"
    ]
    supporting_incomplete = [
        name
        for name, diagnostic in (
            ("event-study до события", event_study),
            ("placebo-дата", placebo),
        )
        if diagnostic.get("decision") == "insufficient"
    ]
    blocking_reasons = []
    if adoption["reversals"] > 0:
        blocking_reasons.append("Найдены обратные переключения воздействия после его начала.")
    if failed_diagnostics:
        blocking_reasons.append(
            "Не пройдены проверки параллельной динамики: " + ", ".join(failed_diagnostics) + "."
        )
    calculation_stopped = bool(blocking_reasons)
    diagnostic_only = bool(adoption["staggered"] or incomplete_diagnostics)
    pipeline_status = "stopped" if calculation_stopped else "draft" if diagnostic_only else "ready"

    rows = [
        {
            "group": group,
            "period": period,
            "n": int(lookup[(group, period)]["count"]),
            "mean": _round_float(lookup[(group, period)]["mean"]),
        }
        for group, period in required
    ]
    rows.append({"group": "DiD", "period": "row_weighted_diagnostic", "n": int(len(work)), "mean": _round_float(did_estimate)})
    if cluster_uncertainty.get("calculated") and not diagnostic_only:
        rows.append(
            {
                "group": "DiD",
                "period": "unit_level_estimate",
                "n": int(cluster_uncertainty["clusters"]),
                "mean": _round_float(published_estimate),
                "ci_low": cluster_uncertainty.get("ci_low"),
                "ci_high": cluster_uncertainty.get("ci_high"),
                "p_value": cluster_uncertainty.get("p_value"),
            }
        )

    return {
        "id": "did",
        "title": "Исследование: Difference in Differences",
        "method": "Difference in Differences",
        "status": pipeline_status,
        "calculation_scope": "diagnostic_staggered_did" if adoption["staggered"] else "simple_did_with_diagnostics",
        "effect_estimated": not calculation_stopped and not diagnostic_only,
        "score": max(
            0.0,
            _score_did_pipeline(work, treated_entities, pre_gap)
            - 35 * len(failed_diagnostics)
            - 10 * len(supporting_warnings)
            - 10 * len(incomplete_diagnostics),
        ),
        "score_reasons": [
            "Найдены объект, время, группа воздействия и числовая целевая метрика.",
            "Есть treated/control и pre/post ячейки.",
            "Это черновая DiD-оценка; для вывода нужна проверка динамики до события.",
            *blocking_reasons,
            *(
                ["Поддерживающая event-study диагностика требует ручной проверки."]
                if supporting_warnings
                else []
            ),
            *(
                ["Не все проверки динамики до события доступны: " + ", ".join(incomplete_diagnostics) + "."]
                if incomplete_diagnostics
                else []
            ),
            *(
                ["Недоступны поддерживающие проверки: " + ", ".join(supporting_incomplete) + "."]
                if supporting_incomplete
                else []
            ),
        ],
        "blocking_reasons": blocking_reasons,
        "question": f"Изменился ли {outcome!r} после {treatment!r} сильнее у treated-объектов, чем в контрольной группе?",
        "sample_size": int(len(work)),
        "metrics": {
            "event_date": str(global_start.date()),
            "treatment_encoding": treatment_encoding,
            "did_estimate": _round_float(published_estimate),
            "row_weighted_did_estimate": _round_float(did_estimate),
            "published_estimand": (
                "unit_level_change_difference"
                if cluster_uncertainty.get("calculated")
                else "row_weighted_cell_difference"
            ),
            "pre_gap": _round_float(pre_gap),
            "adoption": adoption,
            "pretrend": pretrend,
            "event_study": event_study,
            "placebo": placebo,
            "cluster_uncertainty": cluster_uncertainty,
            "diagnostic_gate": {
                "decision": "failed" if calculation_stopped else "warning" if diagnostic_only else "ok",
                "failed_checks": failed_diagnostics,
                "supporting_warnings": supporting_warnings,
                "incomplete_checks": incomplete_diagnostics,
                "supporting_incomplete": supporting_incomplete,
            },
        },
        "uncertainty": {
            "available": bool(cluster_uncertainty["calculated"] and not diagnostic_only),
            "method": (
                "не публикуется для staggered adoption без когортного оценивателя"
                if diagnostic_only
                else "Интервал по изменениям на уровне объектов"
            ),
            "confidence_level": 0.95,
        },
        "result_table": rows,
        "chart": [
            {"label": "treated delta", "value": treated_delta},
            {"label": "control delta", "value": control_delta},
            {"label": "DiD", "value": published_estimate},
        ],
        "code": "\n".join(
            [
                f"work = df[[{entity!r}, {time_col!r}, {treatment!r}, {outcome!r}]].dropna().copy()",
                f"work[{time_col!r}] = pd.to_datetime(work[{time_col!r}])",
                f"event_date = pd.Timestamp({str(global_start.date())!r})",
                f"treated_entities = set(work.loc[work[{treatment!r}] == {treated_value!r}, {entity!r}])",
                f"work['_group'] = np.where(work[{entity!r}].isin(treated_entities), 'treated', 'control')",
                f"work['_post'] = np.where(work[{time_col!r}] >= event_date, 'post', 'pre')",
                f"unit_changes = work.groupby([{entity!r}, '_group', '_post'])[{outcome!r}].mean().unstack('_post').dropna()",
                "unit_changes['_delta'] = unit_changes['post'] - unit_changes['pre']",
                "unit_level_change_difference = unit_changes.groupby('_group')['_delta'].mean().diff().iloc[-1]",
            ]
        ),
        "how_to_read": [
            "DiD сравнивает изменение treated-группы с изменением контрольной группы.",
            "Оценка имеет смысл только если до события группы двигались примерно параллельно.",
            "Дата события здесь выбрана автоматически как первая дата появления воздействия.",
            "Если есть интервал, он относится к изменению на уровне объектов, а не к строковой разнице средних.",
            "Event-study показывает описательную динамику относительно момента подключения.",
        ],
        "cautions": [
            "Автоматическая дата события может быть неверной для бизнес-кейса.",
            "Численная проверка pre-trend является диагностикой, а не доказательством parallel trends.",
            "Если состав групп меняется со временем, DiD может быть смещён.",
            (
                "При нескольких когортах подключения простая общая DiD-оценка не является финальной; нужна современная когортная оценка."
                if adoption["staggered"]
                else "Placebo-оценка внутри pre-периода должна быть близка к нулю."
            ),
            (
                "Обратное переключение воздействия нарушает текущий контракт DiD."
                if calculation_stopped
                else "Интервал по изменениям объектов учитывает кластеризацию грубее полноценной панельной регрессии."
            ),
        ],
    }


def _did_intervention_date(
    df: pd.DataFrame,
    intervention: str | None,
    time_col: str,
) -> pd.Timestamp | None:
    """Извлекает явно указанную дату или начало бинарного intervention-флага."""
    if not intervention or intervention not in df.columns:
        return None
    values = df[intervention]
    if pd.api.types.is_datetime64_any_dtype(values):
        parsed = pd.to_datetime(values, errors="coerce").dropna()
        return None if parsed.empty else pd.Timestamp(parsed.min())
    numeric = pd.to_numeric(values, errors="coerce")
    times = pd.to_datetime(df[time_col], errors="coerce")
    active_times = times[numeric.fillna(0) > 0].dropna()
    return None if active_times.empty else pd.Timestamp(active_times.min())


def _did_reference_scale(
    work: pd.DataFrame,
    time_col: str,
    outcome: str,
    event_date: pd.Timestamp,
) -> float:
    """Возвращает масштаб outcome до вмешательства для инвариантных диагностик."""
    pre = pd.to_numeric(work.loc[work[time_col] < event_date, outcome], errors="coerce").dropna()
    scale = float(pre.std(ddof=1)) if len(pre) > 1 else 0.0
    return scale if np.isfinite(scale) and scale > 0 else 1.0


def _stopped_did_pipeline(
    outcome: str | None,
    treatment: str | None,
    time_col: str | None,
    entity: str | None,
    reason: str,
) -> dict[str, Any]:
    """Возвращает остановленную DiD-ветку с причиной preflight-остановки."""
    return {
        "id": "did-stopped",
        "title": "Навигатор остановил DiD",
        "method": "Difference in Differences",
        "status": "stopped",
        "score": 20,
        "score_reasons": [
            reason,
            "Для DiD нужны outcome, воздействие, время, объект и pre/post структура.",
        ],
        "question": "Можно ли честно поставить Difference in Differences?",
        "sample_size": 0,
        "metrics": {"outcome": outcome, "treatment": treatment, "time": time_col, "entity": entity},
        "result_table": [{"check": "DiD preflight", "decision": "остановить", "reason": reason}],
        "chart": [],
        "code": "# DiD остановлен: сначала восстанови treated/control и pre/post структуру.",
        "how_to_read": ["Это preflight-остановка, а не ошибка кода."],
        "cautions": ["Не запускать DiD без pre-period и контрольной группы."],
    }


def _score_did_pipeline(work: pd.DataFrame, treated_entities: set[Any], pre_gap: float) -> float:
    """Даёт грубый навигационный score DiD-кандидата."""
    score = 75.0
    if len(work) >= 100:
        score += 10
    if len(treated_entities) >= 5:
        score += 10
    if abs(pre_gap) > 0:
        score -= min(15, abs(pre_gap) / (abs(pre_gap) + 1) * 10)
    return max(0.0, min(100.0, score))


def _did_pretrend_diagnostic(
    work: pd.DataFrame,
    time_col: str,
    outcome: str,
    event_date: pd.Timestamp,
) -> dict[str, Any]:
    """Сравнивает линейные pre-trend наклоны treated/control как диагностический сигнал."""
    pre = work.loc[work[time_col] < event_date, ["_group", time_col, outcome]].copy()
    aggregated = pre.groupby(["_group", time_col], observed=True)[outcome].mean().reset_index()
    slopes: dict[str, float] = {}
    for group in ("treated", "control"):
        values = aggregated.loc[aggregated["_group"] == group].sort_values(time_col)
        if _safe_nunique(values[time_col], dropna=True) < 3:
            return {
                "calculated": False,
                "decision": "insufficient",
                "reason": "Для сравнения динамики до события нужно минимум три временные точки в каждой группе.",
            }
        x = (values[time_col] - values[time_col].min()).dt.total_seconds().to_numpy() / 86400
        slopes[group] = float(np.polyfit(x, values[outcome].astype(float).to_numpy(), 1)[0])
    difference = slopes["treated"] - slopes["control"]
    scale = max(abs(slopes["treated"]), abs(slopes["control"]), 1e-9)
    relative_gap = abs(difference) / scale
    pre_span_days = max(
        float((aggregated[time_col].max() - aggregated[time_col].min()).total_seconds() / 86400),
        1.0,
    )
    numeric_outcome = aggregated[outcome].astype(float)
    within_group = numeric_outcome - aggregated.groupby("_group", observed=True)[outcome].transform("mean")
    outcome_scale = float(within_group.std(ddof=1))
    if abs(difference) <= 1e-12:
        standardized_gap = 0.0
    elif not math.isfinite(outcome_scale) or outcome_scale <= 0:
        standardized_gap = math.inf
    else:
        standardized_gap = abs(difference) * pre_span_days / outcome_scale
    return {
        "calculated": True,
        "decision": "ok" if standardized_gap <= 0.25 else "warning",
        "treated_slope": _round_float(slopes["treated"]),
        "control_slope": _round_float(slopes["control"]),
        "slope_difference": _round_float(difference),
        "relative_slope_gap": _round_float(relative_gap),
        "pre_period_span_days": _round_float(pre_span_days),
        "pre_outcome_std": _round_float(outcome_scale),
        "scale_method": "pooled_within_group_std",
        "standardized_slope_gap": _round_float(standardized_gap),
        "threshold": 0.25,
        "reason": (
            "Расхождение линейных трендов мало относительно вариации результата до события."
            if standardized_gap <= 0.25
            else "Расхождение линейных трендов заметно относительно вариации результата до события."
        ),
    }


def _did_adoption_audit(
    work: pd.DataFrame,
    entity: str,
    time_col: str,
    treatment_col: str,
) -> dict[str, Any]:
    """Проверяет когорты подключения и обратные переключения воздействия."""
    ordered = work[[entity, time_col, treatment_col]].sort_values(time_col)
    treatment = ordered[treatment_col].astype(int)
    units = ordered[entity]
    previous = treatment.groupby(units, observed=True, sort=False).shift()
    reversals = int(units[(previous == 1) & (treatment < previous)].nunique())
    first_dates = ordered.loc[treatment == 1].groupby(entity, observed=True, sort=False)[time_col].min()
    cohorts = int(first_dates.nunique())
    total_entities = int(units.nunique())
    treated_entities = len(first_dates)
    return {
        "calculated": True,
        "cohorts": cohorts,
        "staggered": cohorts > 1,
        "treated_entities": treated_entities,
        "never_treated_entities": total_entities - treated_entities,
        "reversals": reversals,
        "decision": "failed" if reversals else "warning" if cohorts > 1 else "ok",
    }


def _did_event_study_diagnostic(
    work: pd.DataFrame,
    entity: str,
    time_col: str,
    outcome: str,
    first_treated: pd.Series,
    *,
    reference_scale: float = 1.0,
) -> dict[str, Any]:
    """Строит описательную event-study динамику относительно первого воздействия."""
    dates = sorted(_safe_unique_values(work[time_col], dropna=True))
    date_index = {pd.Timestamp(value): index for index, value in enumerate(dates)}
    control_means = (
        work.loc[work["_group"] == "control"]
        .groupby(time_col, observed=True)[outcome]
        .mean()
        .to_dict()
    )
    adoption = first_treated.rename("_adoption_date").rename_axis(entity).reset_index()
    treated_rows = work.loc[work[entity].isin(first_treated.index), [entity, time_col, outcome]].merge(
        adoption, on=entity, how="inner", validate="many_to_one"
    )
    treated_rows["_control_mean"] = treated_rows[time_col].map(control_means)
    treated_rows["_date_index"] = treated_rows[time_col].map(date_index)
    treated_rows["_adoption_index"] = treated_rows["_adoption_date"].map(date_index)
    treated_rows = treated_rows.dropna(subset=["_control_mean", "_date_index", "_adoption_index"])
    if treated_rows.empty:
        return {"calculated": False, "decision": "insufficient", "rows": []}
    frame = pd.DataFrame(
        {
            "relative_period": (
                treated_rows["_date_index"].astype(int) - treated_rows["_adoption_index"].astype(int)
            ),
            "gap": treated_rows[outcome].astype(float) - treated_rows["_control_mean"].astype(float),
        }
    )
    reference = frame.loc[frame["relative_period"] == -1, "gap"]
    reference_gap = float(reference.mean()) if not reference.empty else 0.0
    aggregated = (
        frame.groupby("relative_period", observed=True)["gap"]
        .agg(["count", "mean"])
        .reset_index()
        .sort_values("relative_period")
    )
    result_rows = [
        {
            "relative_period": int(row["relative_period"]),
            "n": int(row["count"]),
            "effect_vs_period_minus_1": _round_float(float(row["mean"]) - reference_gap),
        }
        for _, row in aggregated.iterrows()
    ]
    pre_effects = [
        abs(float(item["effect_vs_period_minus_1"]))
        for item in result_rows
        if item["relative_period"] < -1
    ]
    max_abs_pre_effect = max(pre_effects, default=0.0)
    standardized_pre_effect = max_abs_pre_effect / max(reference_scale, 1e-12)
    return {
        "calculated": True,
        "reference_period": -1,
        "rows": result_rows,
        "max_abs_pre_effect": _round_float(max_abs_pre_effect),
        "reference_scale": _round_float(reference_scale),
        "max_abs_pre_effect_standardized": _round_float(standardized_pre_effect),
        "decision": "ok" if standardized_pre_effect < 0.25 else "warning",
    }


def _did_placebo_diagnostic(
    work: pd.DataFrame,
    time_col: str,
    outcome: str,
    event_date: pd.Timestamp,
    *,
    reference_scale: float = 1.0,
) -> dict[str, Any]:
    """Считает placebo-DiD на искусственной дате внутри pre-периода."""
    pre_dates = sorted(_safe_unique_values(work.loc[work[time_col] < event_date, time_col], dropna=True))
    if len(pre_dates) < 4:
        return {"calculated": False, "decision": "insufficient", "reason": "Нужно минимум четыре даты до события."}
    cutoff = pd.Timestamp(pre_dates[len(pre_dates) // 2])
    placebo = work.loc[work[time_col] < event_date, ["_group", time_col, outcome]].copy()
    placebo["_placebo_post"] = np.where(placebo[time_col] >= cutoff, "post", "pre")
    means = placebo.groupby(["_group", "_placebo_post"], observed=True)[outcome].mean().to_dict()
    required = [("treated", "pre"), ("treated", "post"), ("control", "pre"), ("control", "post")]
    if any(key not in means for key in required):
        return {"calculated": False, "decision": "insufficient", "reason": "Не хватает placebo-ячеек."}
    estimate = float((means[("treated", "post")] - means[("treated", "pre")]) - (means[("control", "post")] - means[("control", "pre")]))
    standardized_estimate = abs(estimate) / max(reference_scale, 1e-12)
    return {
        "calculated": True,
        "placebo_date": str(cutoff.date()),
        "estimate": _round_float(estimate),
        "reference_scale": _round_float(reference_scale),
        "standardized_estimate": _round_float(standardized_estimate),
        "decision": "ok" if standardized_estimate < 0.25 else "warning",
    }


def _did_cluster_uncertainty(
    work: pd.DataFrame,
    entity: str,
    outcome: str,
) -> dict[str, Any]:
    """Оценивает интервал по изменениям, агрегированным на уровне объектов."""
    total_entities = _safe_nunique(work[entity], dropna=True)
    changes = (
        work.groupby([entity, "_group", "_post"], observed=True)[outcome]
        .mean()
        .unstack("_post")
        .dropna(subset=["pre", "post"])
    )
    if len(changes) < 10:
        return {
            "calculated": False,
            "decision": "insufficient",
            "clusters": int(len(changes)),
            "eligible_entities": int(total_entities),
            "dropped_incomplete_entities": int(total_entities - len(changes)),
        }
    changes["_delta"] = changes["post"] - changes["pre"]
    treated = changes.loc[changes.index.get_level_values("_group") == "treated", "_delta"]
    control = changes.loc[changes.index.get_level_values("_group") == "control", "_delta"]
    if len(treated) < 10 or len(control) < 10:
        return {
            "calculated": False,
            "decision": "insufficient",
            "clusters": int(len(changes)),
            "treated_clusters": int(len(treated)),
            "control_clusters": int(len(control)),
            "eligible_entities": int(total_entities),
            "dropped_incomplete_entities": int(total_entities - len(changes)),
        }
    comparison = _two_group_difference(control, treated)
    return {
        "calculated": True,
        "clusters": int(len(changes)),
        "treated_clusters": int(len(treated)),
        "control_clusters": int(len(control)),
        "eligible_entities": int(total_entities),
        "dropped_incomplete_entities": int(total_entities - len(changes)),
        "estimate": _round_float(comparison["difference"]),
        "ci_low": _round_float(comparison["ci_low"]),
        "ci_high": _round_float(comparison["ci_high"]),
        "p_value": _round_float(comparison["p_value"]),
        "decision": "ok",
    }
