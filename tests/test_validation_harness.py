import json
from pathlib import Path
from tempfile import TemporaryDirectory

from validation_harness import (
    REPORT_PIPELINE_EXPECTATIONS,
    SUPPORTED_VALIDATION_METHODS,
    run_report_validation_harness,
    run_validation_harness,
    write_report_validation_report,
    write_validation_report,
)


def test_validation_harness_has_common_machine_readable_contract():
    report = run_validation_harness(
        methods=("A/B Test", "OLS"),
        replications=100,
        seed=20260615,
    )

    assert report["decision"] == "passed"
    assert report["contract_version"] == "1.0"
    assert set(report["methods"]) == {"A/B Test", "OLS"}
    for result in report["methods"].values():
        assert result["decision"] == "passed"
        assert result["estimand"]
        assert result["scenarios"]
        assert result["blocking_checks"]
        assert result["reference_checks"]
        assert result["assumption_stress_tests"]
        assert result["certification_level"] in {
            "validated_on_synthetic",
            "internal_reference_checked",
            "adversarial_checked",
            "external_reference_checked",
        }
        for scenario in result["scenarios"].values():
            assert {
                "true_effect",
                "mean_estimate",
                "bias",
                "rejection_rate",
                "interval_coverage",
            } <= set(scenario)


def test_first_validation_wave_covers_ab_ols_did_and_cox():
    report = run_validation_harness(replications=100, seed=20260615)

    assert set(report["methods"]) == set(SUPPORTED_VALIDATION_METHODS)
    assert report["methods"]["Difference in Differences"]["blocking_checks"]["reversal"]["passed"]
    assert report["methods"]["Cox Proportional Hazards"]["blocking_checks"]["non_proportional_hazards"]["passed"]
    assert report["methods"]["OLS"]["scenarios"]["effect"]["bias_passed"]


def test_second_validation_wave_covers_remaining_core_methods():
    second_wave = (
        "Logistic Regression",
        "Poisson Regression",
        "Propensity Score Matching",
        "IPTW",
        "Instrumental Variables",
        "Regression Discontinuity",
        "Interrupted Time Series",
        "Synthetic Control",
        "Double Machine Learning",
        "Doubly Robust Estimator",
    )
    report = run_validation_harness(methods=second_wave, replications=100, seed=20260615)

    assert report["decision"] == "passed"
    assert set(report["methods"]) == set(second_wave)
    assert report["methods"]["Logistic Regression"]["blocking_checks"]["subsample_stability_contract"]["passed"]
    assert report["methods"]["Poisson Regression"]["blocking_checks"]["subsample_stability_contract"]["passed"]
    assert report["methods"]["Instrumental Variables"]["blocking_checks"]["weak_instrument"]["passed"]
    assert report["methods"]["Regression Discontinuity"]["blocking_checks"]["one_sided_window"]["passed"]
    assert report["methods"]["Doubly Robust Estimator"]["blocking_checks"]["poor_overlap"]["passed"]
    synthetic = report["methods"]["Synthetic Control"]["scenarios"]["null"]
    assert synthetic["coverage_applicable"] is False
    assert synthetic["raw_interval_coverage"] < 0.8


def test_validation_harness_exposes_reference_and_stress_layers():
    report = run_validation_harness(
        methods=("OLS", "Instrumental Variables", "Synthetic Control"),
        replications=100,
        seed=20260615,
    )

    ols = report["methods"]["OLS"]
    assert ols["reference_checks"]["closed_form_lstsq"]["passed"]
    assert ols["reference_checks"]["closed_form_lstsq"]["reference_type"] == "internal_reference"

    iv = report["methods"]["Instrumental Variables"]
    assert iv["assumption_stress_tests"]["exclusion_violation"]["status"] == "known_gap"
    assert iv["assumption_stress_tests"]["exclusion_violation"]["passed"]

    synthetic = report["methods"]["Synthetic Control"]
    assert synthetic["reference_checks"]["placebo_inference"]["status"] == "missing"
    assert synthetic["certification_level"] == "adversarial_checked"


def test_validation_harness_report_is_reproducible_and_serializable():
    with TemporaryDirectory() as temporary_directory:
        path = write_validation_report(
            Path(temporary_directory) / "validation.json",
            methods=("OLS",),
            replications=100,
            seed=7,
        )
        report = json.loads(path.read_text(encoding="utf-8"))

    assert report["seed"] == 7
    assert set(report["methods"]) == {"OLS"}
    assert report["decision"] in {"passed", "failed"}


def test_validation_harness_rejects_unknown_method():
    try:
        run_validation_harness(methods=("Magic Regression",), replications=100)
    except ValueError as error:
        assert "Magic Regression" in str(error)
    else:
        raise AssertionError("Неизвестный адаптер validation harness должен отклоняться")

def test_report_validation_harness_20_has_product_level_contract():
    report = run_report_validation_harness()

    assert report["decision"] == "passed"
    assert report["contract_version"] == "2.0"
    assert report["harness_type"] == "report_contract"
    assert report["summary"]["total"] == len(REPORT_PIPELINE_EXPECTATIONS) + 1
    assert {
        "ab",
        "did",
        "survival",
        "propensity",
        "dml",
        "regression",
        "causal_designs",
        "data_quality",
    } <= set(report["families"])
    for family in report["families"].values():
        assert family["decision"] == "passed"
        assert family["scenarios"]


def test_report_validation_harness_checks_adversarial_blocking_codes():
    report = run_report_validation_harness()
    scenarios = {
        result["expectation"]["scenario"]: result
        for family in report["families"].values()
        for result in family["scenarios"]
        if "expectation" in result and result["expectation"]["source"] == "adversarial"
    }

    assert scenarios["weak_iv"]["pipeline"]["blocking_reason_codes"] == ["weak_instrument"]
    assert "insufficient_sample" in scenarios["one_sided_rd"]["pipeline"]["blocking_reason_codes"]
    assert "poor_overlap" in scenarios["poor_overlap_dr"]["pipeline"]["blocking_reason_codes"]
    assert "sample_ratio_mismatch" in scenarios["ab_srm_failure"]["pipeline"]["blocking_reason_codes"]
    assert "differential_attrition" in scenarios["ab_differential_attrition"]["pipeline"]["blocking_reason_codes"]
    assert all(item["pipeline"]["publication_status"] == "hidden" for item in scenarios.values())


def test_report_validation_harness_covers_nested_table_cells():
    report = run_report_validation_harness()
    data_quality = report["families"]["data_quality"]["scenarios"][0]

    assert data_quality["scenario"] == "nested_sku_like"
    assert data_quality["passed"]
    assert any("ReasonSourceKey" in warning for warning in data_quality["warnings"])


def test_report_validation_harness_report_is_serializable():
    with TemporaryDirectory() as temporary_directory:
        path = write_report_validation_report(Path(temporary_directory) / "report_validation.json")
        report = json.loads(path.read_text(encoding="utf-8"))

    assert report["contract_version"] == "2.0"
    assert report["decision"] == "passed"
