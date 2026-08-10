"""Boundary-тесты safety/preflight слоя методов."""

from __future__ import annotations

from black_box_revelations_safety import (
    _apply_pipeline_decisions_to_safety,
    _apply_safety_to_methods,
    _build_method_safety_matrix,
    _pipeline_blocking_messages,
)


def _card(name: str, kind: str, unique: int = 10) -> dict:
    return {
        "name": name,
        "kind": kind,
        "unique": unique,
        "missing_rate": 0.0,
        "is_constant": False,
        "is_near_constant": False,
        "is_unique_identifier": False,
        "is_repeated_entity": kind == "id",
        "measurement_stage": "pre",
    }


def _profile() -> dict:
    return {
        "rows": 160,
        "columns": 6,
        "numeric_columns": ["conversion", "age", "distance_to_cutoff"],
        "time_columns": ["event_dt"],
        "categorical_columns": ["experiment_group"],
        "binary_columns": ["conversion", "experiment_group"],
        "id_like_columns": ["user_id"],
        "warnings": [],
        "column_cards": [
            _card("conversion", "binary", unique=2),
            _card("experiment_group", "binary", unique=2),
            _card("age", "numeric"),
            _card("event_dt", "time", unique=160),
            _card("user_id", "id", unique=80),
            _card("distance_to_cutoff", "numeric"),
        ],
    }


def _profile_without_design_candidates() -> dict:
    profile = _profile()
    profile["numeric_columns"] = ["conversion", "age"]
    profile["column_cards"] = [
        card for card in profile["column_cards"] if card["name"] != "distance_to_cutoff"
    ]
    return profile


def _roles() -> dict[str, list]:
    return {
        "outcome_candidates": ["conversion"],
        "treatment_candidates": ["experiment_group"],
        "time_candidates": ["event_dt"],
        "entity_candidates": ["user_id"],
        "panel_entity_candidates": ["user_id"],
        "control_candidates": ["age"],
        "instrument_candidates": [],
        "running_variable_candidates": ["distance_to_cutoff"],
        "role_conflicts": [],
    }


def test_safety_matrix_marks_core_methods_conservatively() -> None:
    matrix = _build_method_safety_matrix(_profile(), _roles())
    by_method = {item["method"]: item for item in matrix}

    assert by_method["Descriptive EDA"]["decision"] == "ready"
    assert by_method["Logistic Regression"]["decision"] == "draft"
    assert by_method["OLS"]["decision"] == "blocked"
    assert by_method["Instrumental Variables"]["decision"] == "draft"
    assert by_method["Regression Discontinuity"]["decision"] == "blocked"


def test_safety_matrix_explains_what_dataframe_is_needed_for_every_method() -> None:
    matrix = _build_method_safety_matrix(_profile(), _roles())

    for item in matrix:
        data_needed = item.get("data_needed")
        assert data_needed, item["method"]
        assert data_needed["minimum_structure"], item["method"]
        assert data_needed["next_dataframe_steps"], item["method"]
        assert data_needed["example_columns"], item["method"]
        assert isinstance(data_needed["current_columns_found"], list), item["method"]


def test_blocked_iv_data_needed_points_to_external_assignment_rule() -> None:
    roles = _roles()
    roles["running_variable_candidates"] = []
    matrix = _build_method_safety_matrix(_profile_without_design_candidates(), roles)
    iv = {item["method"]: item for item in matrix}["Instrumental Variables"]

    assert iv["decision"] == "blocked"
    assert any("внешнее правило назначения" in step for step in iv["data_needed"]["next_dataframe_steps"])
    assert "инструмент" in " ".join(iv["data_needed"]["minimum_structure"]).lower()


def test_safety_matrix_blocks_iv_without_instrument_candidate() -> None:
    roles = _roles()
    roles["running_variable_candidates"] = []
    matrix = _build_method_safety_matrix(_profile_without_design_candidates(), roles)
    by_method = {item["method"]: item for item in matrix}

    assert by_method["Instrumental Variables"]["decision"] == "blocked"


def test_pipeline_blocking_messages_prefers_explicit_row_reason() -> None:
    pipeline = {
        "status": "stopped",
        "blocking_reasons": ["fallback reason"],
        "result_table": [
            {"decision": "остановить", "reason": "главная причина"},
        ],
    }

    assert _pipeline_blocking_messages(pipeline) == ["главная причина"]


def test_apply_pipeline_decisions_blocks_matching_safety_item() -> None:
    matrix = [
        {"method": "OLS", "decision": "draft", "why": "можно пробовать"},
        {"method": "Difference in Differences", "decision": "draft", "why": "есть панель"},
        {"method": "TWFE", "decision": "draft", "why": "есть панель"},
    ]
    pipelines = [
        {
            "method": "Difference in Differences",
            "status": "stopped",
            "blocking_reasons": ["нет pre-period"],
            "result_table": [],
        }
    ]

    updated = _apply_pipeline_decisions_to_safety(matrix, pipelines)
    by_method = {item["method"]: item for item in updated}

    assert by_method["OLS"]["decision"] == "draft"
    assert by_method["Difference in Differences"]["decision"] == "blocked"
    assert by_method["TWFE"]["decision"] == "blocked"
    assert by_method["TWFE"]["blocking_reasons"] == ["нет pre-period"]


def test_apply_safety_to_methods_sets_public_status() -> None:
    methods = [{"method": "OLS"}, {"method": "Instrumental Variables"}]
    matrix = [
        {"method": "OLS", "decision": "draft", "why": "ассоциативная модель"},
        {"method": "Instrumental Variables", "decision": "blocked", "why": "нет инструмента"},
    ]

    updated = _apply_safety_to_methods(methods, matrix)
    by_method = {item["method"]: item for item in updated}

    assert by_method["OLS"]["status"] == "possible"
    assert by_method["Instrumental Variables"]["status"] == "blocked"
    assert by_method["Instrumental Variables"]["reason"] == "нет инструмента"
