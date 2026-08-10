import pandas as pd
import numpy as np

import black_box_revelations as bbr
import black_box_revelations_ab as ab


def test_ab_specific_helpers_live_in_ab_module_with_monolith_aliases():
    assert bbr._build_ab_sequential_audit is ab._build_ab_sequential_audit
    assert bbr._ab_cuped_adjustment is ab._ab_cuped_adjustment
    assert bbr._sample_ratio_mismatch_check is ab._sample_ratio_mismatch_check
    assert bbr._score_group_comparison is ab._score_group_comparison


def test_ab_module_helpers_work_without_runtime_configuration():
    srm = ab._sample_ratio_mismatch_check(
        50,
        50,
        expected_right_share=0.5,
        source="test",
    )
    assert srm["calculated"] is True
    assert srm["decision"] == "ok"

    mde = ab._ab_minimum_detectable_effect(
        pd.Series([1.0, 2.0, 3.0, 4.0, 5.0]),
        pd.Series([1.5, 2.5, 3.5, 4.5, 5.5]),
    )
    assert mde["calculated"] is True
    assert mde["absolute_effect"] is not None


def test_group_comparison_skips_text_outcome_without_crashing():
    df = pd.DataFrame(
        {
            "experiment_group": ["control", "variant"] * 20,
            "event_description": [
                "Было событие call_operator" if index % 3 == 0 else "Не было события"
                for index in range(40)
            ],
        }
    )
    profile = {
        "column_cards": [{"name": "experiment_group"}, {"name": "event_description"}],
        "numeric_columns": [],
        "context_hints": {},
    }
    roles = {
        "outcome_candidates": ["event_description"],
        "treatment_candidates": ["experiment_group"],
    }

    assert ab.build_group_comparison_pipeline(df, profile, roles) is None


def test_group_comparison_skips_nested_treatment_without_crashing():
    df = pd.DataFrame(
        {
            "ReasonSourceKey": [
                np.array([109, 15]) if index % 2 == 0 else [15]
                for index in range(40)
            ],
            "Availability": [float(index % 3) for index in range(40)],
        }
    )
    profile = {
        "column_cards": [{"name": "ReasonSourceKey"}, {"name": "Availability"}],
        "numeric_columns": ["Availability"],
        "context_hints": {},
    }
    roles = {
        "outcome_candidates": ["Availability"],
        "treatment_candidates": ["ReasonSourceKey"],
    }

    assert ab.build_group_comparison_pipeline(df, profile, roles) is None


def test_ab_missingness_handles_nested_group_labels():
    df = pd.DataFrame(
        {
            "ReasonSourceKey": [np.array([109]), [15], np.array([109]), [15]],
            "Availability": [1.0, None, 2.0, 3.0],
        }
    )

    audit = ab._ab_outcome_missingness(df, "Availability", "ReasonSourceKey")

    assert audit["calculated"] is True
    assert len(audit["groups"]) == 2
