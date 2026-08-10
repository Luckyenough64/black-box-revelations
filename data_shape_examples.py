"""Публичные шаблоны датафреймов для исследовательских методов."""

from __future__ import annotations

import copy
from typing import Any

import pandas as pd


DATA_SHAPE_EXAMPLES: dict[str, dict[str, Any]] = {
    "ab_test": {
        "method_family": "A/B Test",
        "grain": "Одна строка = единица рандомизации или итоговая метрика этой единицы.",
        "columns": [
            {"name": "user_id", "type": "string", "meaning": "единица рандомизации"},
            {"name": "experiment_group", "type": "category", "meaning": "случайно назначенная группа"},
            {"name": "conversion", "type": "binary", "meaning": "целевая метрика 0/1"},
            {"name": "pre_activity", "type": "numeric", "meaning": "baseline-метрика до эксперимента"},
            {"name": "expected_treatment_share", "type": "numeric", "meaning": "плановая доля группы воздействия"},
        ],
        "example_rows": [
            {"user_id": "u1", "experiment_group": "control", "conversion": 0, "pre_activity": 3, "expected_treatment_share": 0.5},
            {"user_id": "u2", "experiment_group": "treatment", "conversion": 1, "pre_activity": 4, "expected_treatment_share": 0.5},
            {"user_id": "u3", "experiment_group": "control", "conversion": 1, "pre_activity": 6, "expected_treatment_share": 0.5},
            {"user_id": "u4", "experiment_group": "treatment", "conversion": 1, "pre_activity": 5, "expected_treatment_share": 0.5},
        ],
        "what_to_confirm": [
            "Группа назначалась случайно, а не возникла из поведения пользователя.",
            "Один user_id попадает только в одну группу.",
            "pre_activity измерена до старта эксперимента.",
        ],
        "research_context_hint": {
            "analysis_mode": "confirmatory",
            "primary_method": "A/B Test",
            "primary_estimator": "unadjusted_difference",
            "outcome": "conversion",
            "treatment": "experiment_group",
            "randomization_unit": "user_id",
            "planned_treatment_share": 0.5,
        },
    },
    "difference_in_differences": {
        "method_family": "Difference in Differences",
        "grain": "Одна строка = объект в конкретный период до или после события.",
        "columns": [
            {"name": "unit_id", "type": "string", "meaning": "объект панели"},
            {"name": "period", "type": "datetime", "meaning": "период наблюдения"},
            {"name": "treated_unit", "type": "binary", "meaning": "объект относится к группе воздействия"},
            {"name": "post_period", "type": "binary", "meaning": "период после события"},
            {"name": "target_metric", "type": "numeric", "meaning": "целевая метрика"},
        ],
        "example_rows": [
            {"unit_id": "s1", "period": "2026-01-01", "treated_unit": 1, "post_period": 0, "target_metric": 100.0},
            {"unit_id": "s1", "period": "2026-02-01", "treated_unit": 1, "post_period": 1, "target_metric": 116.0},
            {"unit_id": "s2", "period": "2026-01-01", "treated_unit": 0, "post_period": 0, "target_metric": 98.0},
            {"unit_id": "s2", "period": "2026-02-01", "treated_unit": 0, "post_period": 1, "target_metric": 101.0},
        ],
        "what_to_confirm": [
            "Есть несколько периодов до события.",
            "Группа сравнения не затронута событием.",
            "До события динамика групп выглядит сопоставимо.",
        ],
        "research_context_hint": {
            "primary_method": "Difference in Differences",
            "outcome": "target_metric",
            "treatment": "treated_unit",
            "time": "period",
            "entity": "unit_id",
            "intervention": "2026-02-01",
        },
    },
    "survival_km_cox": {
        "method_family": "Kaplan-Meier / Cox",
        "grain": "Одна строка = объект, за которым наблюдали до события или конца окна.",
        "columns": [
            {"name": "entity_id", "type": "string", "meaning": "наблюдаемый объект"},
            {"name": "duration_days", "type": "numeric", "meaning": "время наблюдения"},
            {"name": "event_observed", "type": "binary", "meaning": "1 = событие произошло, 0 = цензура"},
            {"name": "group", "type": "category", "meaning": "группа сравнения"},
            {"name": "baseline_score", "type": "numeric", "meaning": "фактор до события"},
        ],
        "example_rows": [
            {"entity_id": "u1", "duration_days": 12, "event_observed": 1, "group": "new_flow", "baseline_score": 7},
            {"entity_id": "u2", "duration_days": 20, "event_observed": 0, "group": "old_flow", "baseline_score": 5},
            {"entity_id": "u3", "duration_days": 9, "event_observed": 1, "group": "new_flow", "baseline_score": 6},
            {"entity_id": "u4", "duration_days": 30, "event_observed": 0, "group": "old_flow", "baseline_score": 4},
        ],
        "what_to_confirm": [
            "duration_days считается от одного и того же старта.",
            "event_observed отличает событие от правой цензуры.",
            "baseline_score измерен до события.",
        ],
        "research_context_hint": {
            "primary_method": "Kaplan-Meier",
            "duration": "duration_days",
            "event": "event_observed",
            "treatment": "group",
        },
    },
    "propensity_matching": {
        "method_family": "Propensity Score Matching / IPTW / Doubly Robust",
        "grain": "Одна строка = объект; факторы сравнения измерены до воздействия.",
        "columns": [
            {"name": "user_id", "type": "string", "meaning": "объект сравнения"},
            {"name": "treated", "type": "binary", "meaning": "получил воздействие"},
            {"name": "outcome_30d", "type": "numeric", "meaning": "целевая метрика после воздействия"},
            {"name": "age", "type": "numeric", "meaning": "фактор до воздействия"},
            {"name": "prior_activity", "type": "numeric", "meaning": "фактор до воздействия"},
        ],
        "example_rows": [
            {"user_id": "u1", "treated": 1, "outcome_30d": 12.0, "age": 29, "prior_activity": 8},
            {"user_id": "u2", "treated": 0, "outcome_30d": 9.0, "age": 31, "prior_activity": 7},
            {"user_id": "u3", "treated": 1, "outcome_30d": 14.0, "age": 42, "prior_activity": 11},
            {"user_id": "u4", "treated": 0, "outcome_30d": 10.0, "age": 39, "prior_activity": 10},
        ],
        "what_to_confirm": [
            "Нет важных ненаблюдаемых причин попадания в воздействие.",
            "Есть похожие объекты в treated и control группах.",
            "age и prior_activity измерены до воздействия.",
        ],
        "research_context_hint": {
            "primary_method": "Propensity Score Matching",
            "outcome": "outcome_30d",
            "treatment": "treated",
            "entity": "user_id",
        },
    },
    "instrumental_variables": {
        "method_family": "Instrumental Variables",
        "grain": "Одна строка = объект с результатом, воздействием и внешним правилом назначения.",
        "columns": [
            {"name": "user_id", "type": "string", "meaning": "объект"},
            {"name": "assignment_lottery", "type": "binary", "meaning": "внешний instrument-кандидат"},
            {"name": "received_treatment", "type": "binary", "meaning": "фактическое воздействие"},
            {"name": "target_metric", "type": "numeric", "meaning": "целевая метрика"},
            {"name": "baseline_score", "type": "numeric", "meaning": "контроль до воздействия"},
        ],
        "example_rows": [
            {"user_id": "u1", "assignment_lottery": 1, "received_treatment": 1, "target_metric": 22.0, "baseline_score": 5},
            {"user_id": "u2", "assignment_lottery": 0, "received_treatment": 0, "target_metric": 16.0, "baseline_score": 4},
            {"user_id": "u3", "assignment_lottery": 1, "received_treatment": 0, "target_metric": 17.0, "baseline_score": 7},
            {"user_id": "u4", "assignment_lottery": 0, "received_treatment": 1, "target_metric": 19.0, "baseline_score": 6},
        ],
        "what_to_confirm": [
            "assignment_lottery действительно меняет шанс получить воздействие.",
            "assignment_lottery не влияет на target_metric напрямую, кроме пути через received_treatment.",
            "Правило назначения задано извне, а не выбрано после просмотра результата.",
        ],
        "research_context_hint": {
            "primary_method": "Instrumental Variables",
            "outcome": "target_metric",
            "treatment": "received_treatment",
            "instrument": "assignment_lottery",
        },
    },
    "regression_discontinuity": {
        "method_family": "Regression Discontinuity",
        "grain": "Одна строка = объект рядом с заранее заданным порогом.",
        "columns": [
            {"name": "applicant_id", "type": "string", "meaning": "объект около порога"},
            {"name": "eligibility_score", "type": "numeric", "meaning": "running variable"},
            {"name": "cutoff_value", "type": "numeric", "meaning": "заранее заданный порог"},
            {"name": "above_cutoff", "type": "binary", "meaning": "попал выше порога"},
            {"name": "target_metric", "type": "numeric", "meaning": "целевая метрика"},
        ],
        "example_rows": [
            {"applicant_id": "a1", "eligibility_score": -2.0, "cutoff_value": 0.0, "above_cutoff": 0, "target_metric": 48.0},
            {"applicant_id": "a2", "eligibility_score": -0.5, "cutoff_value": 0.0, "above_cutoff": 0, "target_metric": 49.0},
            {"applicant_id": "a3", "eligibility_score": 0.5, "cutoff_value": 0.0, "above_cutoff": 1, "target_metric": 55.0},
            {"applicant_id": "a4", "eligibility_score": 2.0, "cutoff_value": 0.0, "above_cutoff": 1, "target_metric": 56.0},
        ],
        "what_to_confirm": [
            "cutoff_value был задан до анализа.",
            "Объекты не могли манипулировать eligibility_score около порога.",
            "Есть наблюдения достаточно близко по обе стороны cutoff.",
        ],
        "research_context_hint": {
            "primary_method": "Regression Discontinuity",
            "outcome": "target_metric",
            "running_variable": "eligibility_score",
            "treatment": "above_cutoff",
        },
    },
    "synthetic_control": {
        "method_family": "Synthetic Control",
        "grain": "Одна строка = объект-донор или затронутый объект в конкретный период.",
        "columns": [
            {"name": "unit_id", "type": "string", "meaning": "объект панели"},
            {"name": "period", "type": "datetime", "meaning": "период наблюдения"},
            {"name": "treated_unit", "type": "binary", "meaning": "затронутый объект"},
            {"name": "post_period", "type": "binary", "meaning": "после события"},
            {"name": "target_metric", "type": "numeric", "meaning": "целевая метрика"},
        ],
        "example_rows": [
            {"unit_id": "region_a", "period": "2026-01-01", "treated_unit": 1, "post_period": 0, "target_metric": 100.0},
            {"unit_id": "region_a", "period": "2026-02-01", "treated_unit": 1, "post_period": 1, "target_metric": 116.0},
            {"unit_id": "region_b", "period": "2026-01-01", "treated_unit": 0, "post_period": 0, "target_metric": 98.0},
            {"unit_id": "region_b", "period": "2026-02-01", "treated_unit": 0, "post_period": 1, "target_metric": 100.0},
            {"unit_id": "region_c", "period": "2026-01-01", "treated_unit": 0, "post_period": 0, "target_metric": 101.0},
            {"unit_id": "region_c", "period": "2026-02-01", "treated_unit": 0, "post_period": 1, "target_metric": 103.0},
        ],
        "what_to_confirm": [
            "Есть один или несколько затронутых объектов и несколько незатронутых доноров.",
            "Доноры не испытали то же событие.",
            "До события траекторию treated_unit можно приблизить смесью доноров.",
        ],
        "research_context_hint": {
            "primary_method": "Synthetic Control",
            "outcome": "target_metric",
            "treatment": "treated_unit",
            "time": "period",
            "entity": "unit_id",
            "intervention": "2026-02-01",
        },
    },
}


def available_data_shape_examples() -> list[str]:
    """Возвращает имена публичных шаблонов датафреймов."""
    return sorted(DATA_SHAPE_EXAMPLES)


def data_shape_example(name: str) -> dict[str, Any]:
    """Возвращает копию описания шаблона датафрейма."""
    if name not in DATA_SHAPE_EXAMPLES:
        available = ", ".join(available_data_shape_examples())
        raise KeyError(f"Неизвестный шаблон датафрейма: {name}. Доступно: {available}")
    return copy.deepcopy(DATA_SHAPE_EXAMPLES[name])


def make_example_dataframe(name: str) -> pd.DataFrame:
    """Создаёт маленький pandas DataFrame для выбранного шаблона."""
    example = data_shape_example(name)
    columns = [column["name"] for column in example["columns"]]
    return pd.DataFrame(example["example_rows"], columns=columns)
