"""Boundary-тесты слоя планирования исследовательского маршрута."""

from __future__ import annotations

from black_box_revelations_planning import (
    build_next_steps,
    build_pre_modeling_checklist,
    prioritize_methods,
)


def _roles() -> dict[str, list]:
    return {
        "outcome_candidates": ["conversion"],
        "treatment_candidates": ["experiment_group"],
        "time_candidates": ["event_dt"],
        "entity_candidates": ["user_id"],
        "panel_entity_candidates": ["user_id"],
        "control_candidates": ["age"],
        "role_conflicts": [],
    }


def _profile(rows: int = 120) -> dict:
    return {
        "rows": rows,
        "columns": 5,
        "numeric_columns": ["conversion", "age"],
        "time_columns": ["event_dt"],
        "categorical_columns": ["experiment_group"],
        "binary_columns": ["conversion", "experiment_group"],
        "column_cards": [],
        "warnings": [],
    }


def test_prioritize_methods_uses_safety_matrix_and_pipeline_availability() -> None:
    methods = [
        {"method": "Descriptive EDA", "status": "possible"},
        {"method": "Logistic Regression", "status": "possible"},
        {"method": "Instrumental Variables", "status": "blocked"},
    ]
    safety = [
        {"method": "Descriptive EDA", "decision": "ready", "why": "всегда полезно"},
        {"method": "Logistic Regression", "decision": "draft", "why": "есть бинарная цель"},
        {"method": "Instrumental Variables", "decision": "blocked", "why": "нет инструмента"},
    ]

    priority = prioritize_methods(
        methods,
        _roles(),
        _profile(),
        safety,
        available_pipeline_methods=set(),
    )

    assert [item["method"] for item in priority["start_here"]] == ["Descriptive EDA"]
    assert priority["too_early"][0]["method"] == "Instrumental Variables"
    assert "нет инструмента" in priority["too_early"][0]["reason"]


def test_prioritize_methods_keeps_available_regression_baseline() -> None:
    methods = [
        {"method": "Descriptive EDA", "status": "possible"},
        {"method": "Logistic Regression", "status": "possible"},
    ]
    safety = [
        {"method": "Descriptive EDA", "decision": "ready", "why": "всегда полезно"},
        {"method": "Logistic Regression", "decision": "draft", "why": "есть бинарная цель"},
    ]

    priority = prioritize_methods(
        methods,
        _roles(),
        _profile(),
        safety,
        available_pipeline_methods={"Logistic Regression"},
    )

    assert "Logistic Regression" in [item["method"] for item in priority["start_here"]]


def test_pre_modeling_checklist_reflects_design_hints() -> None:
    checklist = build_pre_modeling_checklist(
        _profile(rows=50),
        _roles(),
        associations=[{"columns": ["age", "conversion"]}],
    )
    titles = [item["title"] for item in checklist]

    assert "Единица наблюдения" in titles
    assert "Баланс групп сравнения" in titles
    assert "Временная структура" in titles
    assert "Сильные ассоциации" in titles
    assert "Размер выборки" in titles


def test_build_next_steps_mentions_baseline_and_candidate_methods() -> None:
    steps = build_next_steps(
        {
            "start_here": [{"method": "Descriptive EDA"}, {"method": "Logistic Regression"}],
            "after_checks": [{"method": "A/B Test"}],
            "too_early": [],
        },
        [{"title": "Единица наблюдения", "body": "Проверить grain."}],
    )

    assert any("Descriptive EDA, Logistic Regression" in step for step in steps)
    assert any("A/B Test" in step for step in steps)
