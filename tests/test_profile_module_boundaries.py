import numpy as np
import pandas as pd

import black_box_revelations as bbr
import black_box_revelations_profile as profile


def test_profile_builder_is_exported_from_profile_module():
    assert bbr._build_profile is profile._build_profile
    assert bbr._looks_like_id is profile._looks_like_id
    assert bbr._guess_measurement_stage is profile._guess_measurement_stage


def test_profile_module_builds_core_column_cards():
    frame = pd.DataFrame(
        {
            "user_id": ["u1", "u2", "u3"],
            "created_dt": ["2026-01-01", "2026-01-02", "2026-01-03"],
            "conversion": [0, 1, 0],
            "almost_constant": [1, 1, 1],
        }
    )

    result = profile._build_profile(
        frame,
        {"conversion": "результат после воздействия"},
    )
    cards = {card["name"]: card for card in result["column_cards"]}

    assert result["rows"] == 3
    assert cards["user_id"]["kind"] == "id"
    assert cards["created_dt"]["kind"] == "time"
    assert cards["conversion"]["kind"] == "binary"
    assert cards["conversion"]["measurement_stage"] == "post"
    assert cards["almost_constant"]["is_constant"] is True


def test_profile_handles_list_like_values_inside_cells():
    frame = pd.DataFrame(
        {
            "Sku": [679973052, 1172696103, 389925823, 525568754],
            "SellerSourceKey": [143212, 1199467, 107581, 85675],
            "CreatedAt": pd.to_datetime(
                ["2024-01-17", "2024-01-27", "2024-01-16", "2024-02-04"]
            ),
            "Availability": [0, 0, 0, 2],
            "PreviousAvailability": [1, 2, 2, 1],
            "ReasonSourceKey": [[109], np.array([15, 109]), [15, 109], [14, 15]],
            "PreviousReasonSourceKey": [None, np.array([15]), [15], None],
        }
    )

    result = profile._build_profile(frame)
    cards = {card["name"]: card for card in result["column_cards"]}

    assert cards["ReasonSourceKey"]["unique"] == 3
    assert cards["Sku"]["kind"] == "id"
    assert cards["SellerSourceKey"]["kind"] == "id"
    assert cards["Availability"]["is_status_code"] is True
    assert cards["ReasonSourceKey"]["has_nested_values"] is True
    assert cards["ReasonSourceKey"]["top_values"][0]["value"] in {
        "[15, 109]",
        "[109]",
        "[14, 15]",
    }
    assert cards["PreviousReasonSourceKey"]["unique"] == 1
    warnings_text = " ".join(result["warnings"])
    assert "ReasonSourceKey" in warnings_text
    assert "PreviousReasonSourceKey" in warnings_text
    assert "has_<code>" in warnings_text
    assert "статусные коды" in warnings_text
    assert profile._safe_duplicate_count(frame) == 0


def test_inferred_roles_exclude_columns_with_nested_cells():
    frame = pd.DataFrame(
        {
            "outcome_score": np.arange(80, dtype=float),
            "treatment_flag": [[0], [1]] * 40,
            "control_payload": [{"x": index} for index in range(80)],
            "safe_control": np.linspace(0.0, 1.0, 80),
        }
    )

    roles = bbr._infer_roles(profile._build_profile(frame))

    assert "treatment_flag" not in roles["treatment_candidates"]
    assert "control_payload" not in roles["control_candidates"]


def test_profile_marks_service_flags_as_derived_risks():
    frame = pd.DataFrame(
        {
            "data_quality_flag": [True, False, True, False],
            "low_speed_coverage_flag": [False, False, True, True],
            "outcome": [1.0, 2.0, 3.0, 4.0],
        }
    )

    result = profile._build_profile(frame)
    cards = {card["name"]: card for card in result["column_cards"]}

    assert cards["data_quality_flag"]["is_service_flag"] is True
    assert cards["low_speed_coverage_flag"]["is_service_flag"] is True
    assert "служебные или производные флаги" in " ".join(result["warnings"])
