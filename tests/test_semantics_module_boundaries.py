"""Boundary-тесты слоя исследовательской маршрутизации."""

from __future__ import annotations

from black_box_revelations_semantics import (
    annotate_pipelines_with_specification,
    build_pipeline_specification,
    build_research_specifications,
    mark_featured_pipelines,
    roles_for_specification,
)


def _profile() -> dict:
    return {
        "rows": 120,
        "columns": 5,
        "numeric_columns": ["conversion", "revenue", "age"],
        "time_columns": ["event_dt"],
        "categorical_columns": ["experiment_group"],
        "binary_columns": ["experiment_group"],
        "id_like_columns": ["user_id"],
        "warnings": [],
        "column_cards": [
            {"name": "conversion", "kind": "binary", "missing_rate": 0.0, "is_constant": False, "is_near_constant": False},
            {"name": "revenue", "kind": "numeric", "missing_rate": 0.0, "is_constant": False, "is_near_constant": False},
            {"name": "experiment_group", "kind": "binary", "missing_rate": 0.0, "is_constant": False, "is_near_constant": False},
            {"name": "age", "kind": "numeric", "missing_rate": 0.0, "is_constant": False, "is_near_constant": False},
            {"name": "event_dt", "kind": "time", "missing_rate": 0.0, "is_constant": False, "is_near_constant": False},
            {"name": "user_id", "kind": "id", "missing_rate": 0.0, "is_constant": False, "is_near_constant": False},
        ],
    }


def _roles() -> dict[str, list]:
    return {
        "outcome_candidates": ["conversion", "revenue"],
        "treatment_candidates": ["experiment_group"],
        "time_candidates": ["event_dt"],
        "entity_candidates": ["user_id"],
        "panel_entity_candidates": ["user_id"],
        "control_candidates": ["age"],
        "instrument_candidates": [],
        "running_variable_candidates": [],
        "role_conflicts": [],
    }


def test_build_research_specifications_selects_diversified_outcomes() -> None:
    specifications = build_research_specifications(_profile(), _roles())

    selected = [item for item in specifications if item["selected_for_calculation"]]

    assert specifications[0]["status"] == "primary_for_automatic_calculations"
    assert len(selected) >= 2
    assert {item["outcome"] for item in selected} >= {"conversion", "revenue"}


def test_roles_for_specification_promotes_selected_columns() -> None:
    roles = roles_for_specification(
        _roles(),
        {"outcome": "revenue", "treatment": "experiment_group"},
    )

    assert roles["outcome_candidates"][0] == "revenue"
    assert roles["treatment_candidates"][0] == "experiment_group"


def test_annotate_pipelines_adds_specification_and_governance_contract() -> None:
    pipeline = {
        "id": "ols",
        "method": "OLS",
        "status": "draft",
        "score": 80,
        "claim_type": "associational",
        "metrics": {"outcome": "revenue", "treatment": "experiment_group"},
        "result_table": [],
        "interpretation": {
            "computed_result": "Пайплайн подготовлен для проверки маршрутизации.",
            "allowed_conclusions": ["Можно читать постановку пайплайна."],
            "forbidden_conclusions": ["Нельзя делать причинный вывод."],
            "next_decision_steps": ["Проверить методологические диагностики."],
        },
    }
    specification = {
        "specification_id": "spec-2",
        "rank": 2,
        "outcome": "revenue",
        "treatment": "experiment_group",
        "score": 77,
    }

    annotated = annotate_pipelines_with_specification([pipeline], specification, primary=False)[0]

    assert annotated["id"] == "ols--spec-2"
    assert annotated["specification_id"] == "spec-2"
    assert annotated["research_specification"]["primary"] is False
    assert annotated["governance_contract"]["method"] == "OLS"


def test_mark_featured_pipelines_prefers_design_and_keeps_stopped_explanation() -> None:
    specifications = [
        {"specification_id": "spec-1", "selected_for_calculation": True},
        {"specification_id": "spec-2", "selected_for_calculation": True},
    ]
    pipelines = [
        {"id": "ols", "method": "OLS", "status": "ready", "score": 95, "specification_id": "spec-1"},
        {"id": "did", "method": "Difference in Differences", "status": "draft", "score": 80, "specification_id": "spec-1"},
        {
            "id": "iv-stopped",
            "method": "Instrumental Variables",
            "status": "stopped",
            "score": 30,
            "specification_id": "spec-2",
            "blocking_reasons": ["слабый первый этап"],
            "blocking_reason_codes": ["weak_first_stage"],
        },
    ]

    featured = mark_featured_pipelines(pipelines, specifications, limit=2)
    featured_by_id = {item["id"]: item for item in featured}

    assert featured_by_id["did"]["featured_rank"] == 1
    assert featured_by_id["iv-stopped"]["featured_in_html"] is True


def test_build_pipeline_specification_falls_back_to_roles() -> None:
    specification = build_pipeline_specification(
        {"method": "OLS", "status": "stopped", "score_reasons": ["нет вариации"]},
        _roles(),
    )

    assert specification["outcome"] == "conversion"
    assert specification["preflight_passed"] is False
    assert specification["blocking_reasons"] == ["нет вариации"]
