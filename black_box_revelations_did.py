"""DiD/TWFE family pipelines для Black Box Revelations.

Модуль держит расчёт простой DiD-диагностики отдельно от монолита. TWFE пока остаётся
навигационным методом в registry/safety matrix, а здесь живёт вычисляемая DiD-ветка.
"""

from __future__ import annotations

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
    work["_treated"] = (work[treatment] == treated_value).astype(int)
    first_treated = work.loc[work["_treated"] == 1].groupby(entity)[time_col].min()
    treated_entities = set(first_treated.index)
    if not treated_entities:
        return _stopped_did_pipeline(
            outcome,
            treatment,
            time_col,
            entity,
            "нет объектов с воздействием",
        )

    global_start = first_treated.min()
    work["_group"] = np.where(work[entity].isin(treated_entities), "treated", "control")
    work["_post"] = np.where(work[time_col] >= global_start, "post", "pre")
    adoption = _did_adoption_audit(work, entity, time_col, "_treated")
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

    treated_delta = float(lookup[("treated", "post")]["mean"] - lookup[("treated", "pre")]["mean"])
    control_delta = float(lookup[("control", "post")]["mean"] - lookup[("control", "pre")]["mean"])
    did_estimate = treated_delta - control_delta
    pre_gap = float(lookup[("treated", "pre")]["mean"] - lookup[("control", "pre")]["mean"])
    pretrend = _did_pretrend_diagnostic(work, time_col, outcome, global_start)
    event_study = _did_event_study_diagnostic(work, entity, time_col, outcome, first_treated)
    placebo = _did_placebo_diagnostic(work, time_col, outcome, global_start)
    cluster_uncertainty = _did_cluster_uncertainty(work, entity, outcome)
    published_estimate = (
        float(cluster_uncertainty["estimate"])
        if cluster_uncertainty.get("calculated")
        else did_estimate
    )
    calculation_stopped = adoption["reversals"] > 0

    rows = [
        {
            "group": group,
            "period": period,
            "n": int(lookup[(group, period)]["count"]),
            "mean": _round_float(lookup[(group, period)]["mean"]),
        }
        for group, period in required
    ]
    rows.append({"group": "DiD", "period": "row_weighted_estimate", "n": int(len(work)), "mean": _round_float(did_estimate)})
    if cluster_uncertainty.get("calculated"):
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
        "status": "stopped" if calculation_stopped else "ready",
        "calculation_scope": "diagnostic_staggered_did" if adoption["staggered"] else "simple_did_with_diagnostics",
        "score": _score_did_pipeline(work, treated_entities, pre_gap),
        "score_reasons": [
            "Найдены объект, время, группа воздействия и числовая целевая метрика.",
            "Есть treated/control и pre/post ячейки.",
            "Это черновая DiD-оценка; для вывода нужна проверка динамики до события.",
        ],
        "question": f"Изменился ли {outcome!r} после {treatment!r} сильнее у treated-объектов, чем в контрольной группе?",
        "sample_size": int(len(work)),
        "metrics": {
            "event_date": str(global_start.date()),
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
        },
        "uncertainty": {
            "available": bool(cluster_uncertainty["calculated"]),
            "method": "Интервал по изменениям на уровне объектов",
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
                f"work['_group'] = np.where(work[{treatment!r}] == {treated_value!r}, 'treated', 'control')",
                f"work['_post'] = np.where(work[{time_col!r}] >= event_date, 'post', 'pre')",
                f"work.groupby(['_group', '_post'])[{outcome!r}].agg(['count', 'mean'])",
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
    return {
        "calculated": True,
        "decision": "ok" if relative_gap <= 0.25 else "warning",
        "treated_slope": _round_float(slopes["treated"]),
        "control_slope": _round_float(slopes["control"]),
        "slope_difference": _round_float(difference),
        "relative_slope_gap": _round_float(relative_gap),
        "reason": (
            "Линейные наклоны до события похожи."
            if relative_gap <= 0.25
            else "Линейные наклоны до события заметно различаются."
        ),
    }


def _did_adoption_audit(
    work: pd.DataFrame,
    entity: str,
    time_col: str,
    treatment_col: str,
) -> dict[str, Any]:
    """Проверяет когорты подключения и обратные переключения воздействия."""
    first_dates = []
    reversals = 0
    for _, values in work.sort_values(time_col).groupby(entity):
        treatment = values[treatment_col].astype(int)
        treated = values.loc[treatment == 1, time_col]
        if not treated.empty:
            first_dates.append(treated.min())
        if bool(((treatment.diff() < 0) & (treatment.shift(1) == 1)).any()):
            reversals += 1
    cohorts = len(set(first_dates))
    total_entities = _safe_nunique(work[entity], dropna=True)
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
    rows = []
    for entity_value, adoption_date in first_treated.items():
        adoption_index = date_index.get(pd.Timestamp(adoption_date))
        if adoption_index is None:
            continue
        values = work.loc[work[entity] == entity_value, [time_col, outcome]]
        for _, row in values.iterrows():
            control_mean = control_means.get(row[time_col])
            if control_mean is None:
                continue
            rows.append(
                {
                    "relative_period": int(date_index[pd.Timestamp(row[time_col])] - adoption_index),
                    "gap": float(row[outcome]) - float(control_mean),
                }
            )
    if not rows:
        return {"calculated": False, "decision": "insufficient", "rows": []}
    frame = pd.DataFrame(rows)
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
    return {
        "calculated": True,
        "reference_period": -1,
        "rows": result_rows,
        "max_abs_pre_effect": _round_float(max(pre_effects, default=0.0)),
        "decision": "ok" if max(pre_effects, default=0.0) < 1 else "warning",
    }


def _did_placebo_diagnostic(
    work: pd.DataFrame,
    time_col: str,
    outcome: str,
    event_date: pd.Timestamp,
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
    return {
        "calculated": True,
        "placebo_date": str(cutoff.date()),
        "estimate": _round_float(estimate),
        "decision": "ok" if abs(estimate) < 1 else "warning",
    }


def _did_cluster_uncertainty(
    work: pd.DataFrame,
    entity: str,
    outcome: str,
) -> dict[str, Any]:
    """Оценивает интервал по изменениям, агрегированным на уровне объектов."""
    changes = (
        work.groupby([entity, "_group", "_post"], observed=True)[outcome]
        .mean()
        .unstack("_post")
        .dropna(subset=["pre", "post"])
    )
    if len(changes) < 10:
        return {"calculated": False, "decision": "insufficient", "clusters": int(len(changes))}
    changes["_delta"] = changes["post"] - changes["pre"]
    treated = changes.loc[changes.index.get_level_values("_group") == "treated", "_delta"]
    control = changes.loc[changes.index.get_level_values("_group") == "control", "_delta"]
    if len(treated) < 3 or len(control) < 3:
        return {"calculated": False, "decision": "insufficient", "clusters": int(len(changes))}
    comparison = _two_group_difference(control, treated)
    return {
        "calculated": True,
        "clusters": int(len(changes)),
        "treated_clusters": int(len(treated)),
        "control_clusters": int(len(control)),
        "estimate": _round_float(comparison["difference"]),
        "ci_low": _round_float(comparison["ci_low"]),
        "ci_high": _round_float(comparison["ci_high"]),
        "p_value": _round_float(comparison["p_value"]),
        "decision": "ok",
    }
