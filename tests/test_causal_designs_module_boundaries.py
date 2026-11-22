import numpy as np
import pandas as pd

import black_box_revelations as bbr
import black_box_revelations_causal_common as causal_common
import black_box_revelations_causal_designs as causal_designs
import black_box_revelations_did as did_designs


def test_causal_common_helpers_are_exported_from_causal_common_module():
    assert bbr._stopped_causal_pipeline is causal_common._stopped_causal_pipeline
    assert bbr._numeric_controls is causal_common._numeric_controls
    assert bbr._mean_effect_interval is causal_common._mean_effect_interval


def test_causal_design_builders_are_exported_from_causal_designs_module():
    assert bbr._build_iv_pipeline is causal_designs._build_iv_pipeline
    assert bbr._build_rd_pipeline is causal_designs._build_rd_pipeline
    assert bbr._build_its_pipeline is causal_designs._build_its_pipeline
    assert bbr._build_synthetic_control_pipeline is causal_designs._build_synthetic_control_pipeline
    assert bbr._fit_rd_window is causal_designs._fit_rd_window
    assert bbr._synthetic_weights is causal_designs._synthetic_weights


def test_did_family_is_exported_from_did_module():
    assert bbr._build_did_pipeline is did_designs._build_did_pipeline
    assert bbr._stopped_did_pipeline is did_designs._stopped_did_pipeline
    assert bbr._did_pretrend_diagnostic is did_designs._did_pretrend_diagnostic
    assert bbr._did_adoption_audit is did_designs._did_adoption_audit


def test_causal_common_mean_effect_interval_matches_basic_average():
    values = np.array([1.0, 2.0, 3.0])

    result = causal_common._mean_effect_interval(values)

    assert result["estimate"] == 2.0
    assert result["ci_low"] < result["estimate"] < result["ci_high"]


def test_causal_design_rd_window_estimates_known_jump():
    running = np.linspace(-2.0, 2.0, 81)
    outcome = 3.0 + 0.4 * running + 1.25 * (running >= 0)
    frame = pd.DataFrame({"running": running, "outcome": outcome})

    result = causal_designs._fit_rd_window(frame, "running", "outcome", 0.0, 2.0)

    assert result is not None
    assert abs(float(result["effect"]["coef"]) - 1.25) < 1e-8


def test_simplex_projection_is_nonnegative_and_sums_to_one():
    projected = causal_designs._project_to_simplex(np.array([1.7, -0.4, 0.2]))

    assert np.all(projected >= 0)
    assert abs(float(projected.sum()) - 1.0) < 1e-12
