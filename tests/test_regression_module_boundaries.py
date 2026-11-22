import numpy as np
import pandas as pd
import pytest

import black_box_revelations as bbr
import black_box_revelations_common as common
import black_box_revelations_regression as regression


def test_regression_builders_are_exported_from_regression_module():
    assert bbr._build_ols_pipeline is regression._build_ols_pipeline
    assert bbr._build_logistic_pipeline is regression._build_logistic_pipeline
    assert bbr._build_poisson_pipeline is regression._build_poisson_pipeline
    assert bbr._build_ols_design is regression._build_ols_design


def test_regression_module_uses_common_helpers_without_runtime_configuration():
    assert not hasattr(regression, "configure_regression_runtime")
    assert bbr._safe_lstsq is common._safe_lstsq
    assert bbr._cluster_warning is common._cluster_warning
    assert bbr._build_outcome_model is common._build_outcome_model
    assert regression._safe_lstsq is common._safe_lstsq
    assert regression._build_outcome_model is common._build_outcome_model


def test_regression_module_allows_direct_ols_design_call():
    work = pd.DataFrame(
        {
            "outcome": [1.0, 2.0, 3.0, 4.0],
            "group": ["a", "b", "a", "b"],
            "control": [10.0, 11.0, 9.0, 12.0],
        }
    )

    design, names, main_terms, reference = regression._build_ols_design(
        work,
        "group",
        ["control"],
    )

    assert design.shape == (4, 3)
    assert names == ["const", "group[T.b]", "control"]
    assert main_terms == ["group[T.b]"]
    assert reference == "a"


def test_ols_design_rejects_main_factor_with_one_observed_level():
    work = pd.DataFrame({"group": ["a", "a", "a"], "control": [1.0, 2.0, 3.0]})

    with pytest.raises(ValueError, match="минимум два уровня"):
        regression._build_ols_design(work, "group", ["control"])


def test_inference_row_policy_keeps_small_dataframe_full():
    work = pd.DataFrame(
        {
            "outcome": [0, 1, 0, 1],
            "x": [10.0, 11.0, 12.0, 13.0],
        }
    )

    sampled, sampling = common._apply_inference_row_policy(work, max_rows=10, stratify_by="outcome")

    assert len(sampled) == len(work)
    assert sampling["used"] is False
    assert sampling["decision"] == "full_dataset"
    assert sampling["source_rows"] == 4
    assert sampling["analysis_rows"] == 4
    assert sampling["retained_share"] == 1.0
    assert sampling["random_state"] is None


def test_inference_row_policy_stratifies_large_binary_outcome():
    work = pd.DataFrame(
        {
            "outcome": [0] * 80 + [1] * 20,
            "x": range(100),
        }
    )

    sampled, sampling = common._apply_inference_row_policy(work, max_rows=20, stratify_by="outcome")

    assert len(sampled) == 20
    assert sampling["used"] is True
    assert sampling["decision"] == "sampled"
    assert sampling["policy"] == "deterministic_capped_sample_for_large_inference"
    assert sampling["kind"] == "stratified_by_outcome"
    assert sampling["source_rows"] == 100
    assert sampling["analysis_rows"] == 20
    assert sampling["random_state"] == common.INFERENCE_SAMPLE_RANDOM_STATE
    assert sampling["stratify_by"] == "outcome"
    assert sampled["outcome"].value_counts().to_dict() == {0: 16, 1: 4}


def test_coefficient_subsample_stability_flags_sign_flip():
    fits = [
        {"seed": 1, "sample_rows": 100, "coefficient_map": {"x": {"coef": 0.4}}},
        {"seed": 2, "sample_rows": 100, "coefficient_map": {"x": {"coef": -0.3}}},
        {"seed": 3, "sample_rows": 100, "coefficient_map": {"x": {"coef": 0.5}}},
        {"seed": 4, "sample_rows": 100, "coefficient_map": {"x": {"coef": -0.4}}},
    ]

    result = regression._coefficient_subsample_stability(fits, ["x"], effect_name="odds_ratio")

    assert result["calculated"] is True
    assert result["decision"] == "unstable"
    assert result["rows"][0]["decision"] == "unstable"
    assert result["rows"][0]["sign_agreement_share"] == 0.5


def test_entity_holdout_validation_uses_writable_unit_copy():
    entity_values = np.array([f"user_{index % 20}" for index in range(80)], dtype=object)
    entity_values.setflags(write=False)
    work = pd.DataFrame(
        {
            "entity": entity_values,
            "x": np.linspace(-2.0, 2.0, 80),
        }
    )
    design = np.column_stack([np.ones(len(work)), work["x"].to_numpy(dtype=float)])
    names = ["const", "x"]
    logistic_y = (work["x"].to_numpy(dtype=float) > 0).astype(float)
    poisson_y = np.maximum(0, np.round(2 + work["x"].to_numpy(dtype=float))).astype(float)

    logistic = regression._logistic_holdout_validation(
        work,
        logistic_y,
        design,
        names,
        entity="entity",
    )
    poisson = regression._poisson_holdout_validation(
        work,
        poisson_y,
        design,
        names,
        offset=np.zeros(len(work), dtype=float),
        entity="entity",
    )

    assert logistic["split"] == "по сущности 'entity'"
    assert poisson["split"] == "по сущности 'entity'"
