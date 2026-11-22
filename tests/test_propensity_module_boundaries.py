import pandas as pd
import numpy as np
import pytest

import black_box_revelations as bbr
import black_box_revelations_propensity as propensity


def test_propensity_builders_are_exported_from_propensity_module():
    assert bbr._build_propensity_pipeline is propensity._build_propensity_pipeline
    assert bbr._build_psm_pipeline is propensity._build_psm_pipeline
    assert bbr._build_iptw_pipeline is propensity._build_iptw_pipeline
    assert bbr._build_doubly_robust_pipeline is propensity._build_doubly_robust_pipeline
    assert bbr._build_dml_pipeline is propensity._build_dml_pipeline
    assert bbr._fit_linear_predictions is propensity._fit_linear_predictions


def test_hajek_weighted_mean_variance_uses_squared_normalized_weights():
    values = np.array([0.0, 1.0, 3.0])
    weights = np.array([1.0, 2.0, 4.0])

    mean, estimator_variance = propensity._hajek_weighted_mean_variance(values, weights)
    expected_mean = float(np.sum(weights * values) / np.sum(weights))
    expected_variance = float(
        np.sum((weights ** 2) * ((values - expected_mean) ** 2)) / (np.sum(weights) ** 2)
    )

    assert mean == pytest.approx(expected_mean)
    assert estimator_variance == pytest.approx(expected_variance)


def test_propensity_module_prepares_overlap_and_balance():
    frame = pd.DataFrame(
        {
            "outcome": [10.0 + index % 5 for index in range(80)],
            "treatment": [0, 1] * 40,
            "x1": [index % 7 for index in range(80)],
            "x2": [index % 11 for index in range(80)],
        }
    )
    profile = {"numeric_columns": ["outcome", "treatment", "x1", "x2"], "column_cards": []}
    roles = {
        "outcome_candidates": ["outcome"],
        "treatment_candidates": ["treatment"],
        "control_candidates": ["x1", "x2"],
    }

    prepared = propensity._prepare_propensity_analysis(frame, profile, roles)

    assert prepared is not None
    assert prepared["outcome"] == "outcome"
    assert prepared["treatment"] == "treatment"
    assert prepared["propensity_model"]["features"] == ["x1", "x2"]
    assert prepared["overlap"]["calculated"] is True
    assert prepared["balance_before"]["calculated"] is True


def test_propensity_preflight_skips_nested_treatment_values():
    frame = pd.DataFrame(
        {
            "outcome": [float(index % 5) for index in range(80)],
            "treatment": [[109], np.array([15, 109]), [109], np.array([15, 109])] * 20,
            "x1": [index % 7 for index in range(80)],
            "x2": [index % 11 for index in range(80)],
        }
    )
    profile = {"numeric_columns": ["outcome", "x1", "x2"], "column_cards": []}
    roles = {
        "outcome_candidates": ["outcome"],
        "treatment_candidates": ["treatment"],
        "control_candidates": ["x1", "x2"],
    }

    stopped = propensity._build_propensity_pipeline(frame, profile, roles)
    prepared = propensity._prepare_propensity_analysis(frame, profile, roles)

    assert stopped is not None
    assert stopped["status"] == "stopped"
    assert prepared is None
