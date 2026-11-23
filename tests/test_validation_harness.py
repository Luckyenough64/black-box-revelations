import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import validation_harness as harness

from validation_harness import (
    REPORT_PIPELINE_EXPECTATIONS,
    SUPPORTED_VALIDATION_METHODS,
    _attach_benchmark_layers,
    _build_report_validation_coverage_matrix,
    _method_decision,
    _scenario_summary,
    build_report_validation_markdown,
    run_report_validation_harness,
    run_validation_harness,
    write_report_validation_markdown,
    write_report_validation_report,
    write_validation_report,
)


@pytest.fixture(scope="module")
def report_validation_harness_report():
    """Один раз строит тяжёлый Report Validation Harness 2.0 для тестового модуля."""
    return run_report_validation_harness()


def test_validation_harness_has_common_machine_readable_contract():
    report = run_validation_harness(
        methods=("A/B Test", "OLS"),
        replications=100,
        seed=20260615,
    )

    assert report["decision"] == "passed"
    assert report["contract_version"] == "1.1"
    assert set(report["methods"]) == {"A/B Test", "OLS"}
    for result in report["methods"].values():
        assert result["decision"] == "passed"
        assert result["estimand"]
        assert result["scenarios"]
        assert result["blocking_checks"]
        assert result["reference_checks"]
        assert result["assumption_stress_tests"]
        assert result["smoke_decision"] == "passed"
        assert result["reference_decision"] == "passed"
        assert result["calibration_decision"] == "mvp_regression_gate_passed"
        assert result["statistically_certified"] is False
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


def test_interpretation_contract_allows_empty_optional_lists():
    pipeline = {
        "interpretation": {
            "computed_result": "Посчитана описательная сводка.",
            "allowed_conclusions": ["Можно описывать наблюдаемый профиль."],
            "forbidden_conclusions": [],
            "next_decision_steps": [],
        }
    }

    assert harness._check_interpretation_contract(pipeline) == []


def test_iv_monte_carlo_uses_production_2sls_estimator(monkeypatch):
    calls = []
    original = harness._fit_2sls_hc0_effect

    def tracked(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(harness, "_fit_2sls_hc0_effect", tracked)
    harness._simulate_iv_case(np.random.default_rng(7), 3, 1.0)

    assert len(calls) == 3


def test_its_monte_carlo_uses_production_hac_estimator(monkeypatch):
    calls = []
    original = harness._fit_hac_specification

    def tracked(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(harness, "_fit_hac_specification", tracked)
    harness._simulate_its_case(np.random.default_rng(7), 3, 2.0)

    assert len(calls) == 3


def test_scenario_summary_tracks_bias_coverage_and_type_i_error_contract():
    summary = _scenario_summary(
        estimates=[0.0, 0.01, -0.01, 0.02],
        p_values=[0.50, 0.20, 0.90, 0.40],
        intervals=[(-0.1, 0.1), (-0.2, 0.2), (-0.3, 0.3), (-0.4, 0.4)],
        true_effect=0.0,
        bias_tolerance=0.05,
    )

    assert summary["replications"] == 4
    assert summary["bias_passed"] is True
    assert summary["coverage_passed"] is True
    assert summary["type_i_error_passed"] is True
    assert summary["rejection_rate"] == 0.0
    assert summary["interval_coverage"] == 1.0


def test_method_decision_fails_when_any_scenario_or_blocking_check_fails():
    good_scenario = {
        "bias_passed": True,
        "coverage_passed": True,
        "type_i_error_passed": None,
        "power_passed": True,
    }
    failed_scenario = dict(good_scenario, coverage_passed=False)

    assert _method_decision({"effect": good_scenario}, {"gate": {"passed": True}}) == "passed"
    assert _method_decision({"effect": failed_scenario}, {"gate": {"passed": True}}) == "failed"
    assert _method_decision({"effect": good_scenario}, {"gate": {"passed": False}}) == "failed"


def test_benchmark_layer_failure_propagates_to_method_decision(monkeypatch):
    import validation_harness as harness

    monkeypatch.setattr(
        harness,
        "_reference_checks_for",
        lambda method, result: {
            "reference": {
                "passed": False,
                "status": "failed",
                "reference_type": "internal_reference",
            }
        },
    )
    monkeypatch.setattr(harness, "_assumption_stress_tests_for", lambda method: {})

    result = _attach_benchmark_layers("OLS", {"decision": "passed"})

    assert result["decision"] == "failed"
    assert result["benchmark_decision"] == "failed"
    assert result["certification_level"] == "failed_benchmark_gate"


def test_report_coverage_matrix_counts_ideal_adversarial_and_blocking_codes():
    matrix = _build_report_validation_coverage_matrix(
        [
            {
                "passed": True,
                "expectation": {
                    "method": "A/B Test",
                    "source": "ideal",
                    "scenario": "ideal_ab",
                    "pipeline_id": "ab-test",
                    "expected_blocking_codes": [],
                },
                "pipeline": {"publication_status": "published", "id": "ab-test"},
            },
            {
                "passed": False,
                "expectation": {
                    "method": "A/B Test",
                    "source": "adversarial",
                    "scenario": "ab_srm_failure",
                    "pipeline_id": "ab-test",
                    "expected_blocking_codes": ["sample_ratio_mismatch"],
                },
                "pipeline": {"publication_status": "hidden", "id": "ab-test"},
            },
        ]
    )

    row = matrix["A/B Test"]
    assert row["ideal"] == {"total": 1, "passed": 1, "failed": 0}
    assert row["adversarial"] == {"total": 1, "passed": 0, "failed": 1}
    assert row["blocking_codes_checked"] == ["sample_ratio_mismatch"]
    assert row["publication_statuses_seen"] == ["hidden", "published"]
    assert row["decision"] == "failed"


def test_first_validation_wave_covers_ab_ols_did_and_cox():
    report = run_validation_harness(replications=100, seed=20260615)

    assert set(report["methods"]) == set(SUPPORTED_VALIDATION_METHODS)
    assert report["methods"]["Difference in Differences"]["blocking_checks"]["reversal"]["passed"]
    assert report["methods"]["Difference in Differences"]["blocking_checks"]["pretrend_calibration"]["passed"]
    assert report["methods"]["A/B Test"]["blocking_checks"]["categorical_guardrail_family"]["passed"]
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
    assert synthetic["reference_checks"]["placebo_inference"]["status"] == "passed"
    assert synthetic["reference_checks"]["placebo_inference"]["placebo_in_space"] is True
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

def test_report_validation_harness_20_has_product_level_contract(report_validation_harness_report):
    report = report_validation_harness_report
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


def test_report_validation_harness_exposes_method_coverage_matrix(report_validation_harness_report):
    report = report_validation_harness_report
    matrix = report["coverage_matrix"]

    assert matrix["A/B Test"]["ideal"] == {"total": 1, "passed": 1, "failed": 0}
    assert matrix["A/B Test"]["adversarial"] == {"total": 3, "passed": 3, "failed": 0}
    assert sorted(matrix["A/B Test"]["blocking_codes_checked"]) == [
        "diagnostic_failure",
        "differential_attrition",
        "sample_ratio_mismatch",
    ]
    assert matrix["Difference in Differences"]["adversarial"] == {
        "total": 1,
        "passed": 1,
        "failed": 0,
    }
    assert matrix["Difference in Differences"]["blocking_codes_checked"] == [
        "diagnostic_failure"
    ]
    assert matrix["Instrumental Variables"]["blocking_codes_checked"] == ["weak_instrument"]
    assert matrix["Doubly Robust Estimator"]["blocking_codes_checked"] == ["poor_overlap"]
    assert report["summary"]["ideal_expectations"] > 0
    assert report["summary"]["adversarial_expectations"] > 0
    assert "A/B Test" in report["summary"]["methods_with_adversarial_expectations"]
    assert "weak_instrument" in report["summary"]["blocking_codes_checked"]


def test_report_validation_harness_checks_adversarial_blocking_codes(report_validation_harness_report):
    report = report_validation_harness_report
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
    assert "diagnostic_failure" in scenarios["ab_baseline_imbalance"]["pipeline"]["blocking_reason_codes"]
    assert "diagnostic_failure" in scenarios["did_pretrend_violation"]["pipeline"]["blocking_reason_codes"]
    assert all(item["pipeline"]["publication_status"] == "hidden" for item in scenarios.values())


def test_report_validation_harness_covers_nested_table_cells(report_validation_harness_report):
    report = report_validation_harness_report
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


def test_report_validation_harness_markdown_summary_is_serializable(report_validation_harness_report):
    report = report_validation_harness_report
    markdown = build_report_validation_markdown(report)

    assert "# Report Validation Harness 2.0" in markdown
    assert "| Method | Ideal | Adversarial | Blocking codes checked | Decision |" in markdown
    assert "A/B Test" in markdown
    assert "sample_ratio_mismatch" in markdown
    assert "No failed scenarios" in markdown


def test_report_validation_harness_writes_markdown_summary():
    with TemporaryDirectory() as temporary_directory:
        path = write_report_validation_markdown(Path(temporary_directory) / "report_validation.md")
        text = path.read_text(encoding="utf-8")

    assert "Report Validation Harness 2.0" in text
    assert "Method Coverage Matrix" in text
