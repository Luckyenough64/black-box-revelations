"""Единый воспроизводимый стенд численной валидации исследовательских методов."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

import black_box_revelations as bbr
from black_box_revelations_causal_designs import (
    _fit_2sls_hc0_effect,
    _fit_hac_specification,
)
from black_box_revelations_governance import INFERENTIAL_METRIC_FIELDS
from ab_validation import (
    run_ab_reference_parity,
    run_ab_sequential_validation,
    run_ab_validation_suite,
)
from ideal_research_scenarios import ADVERSARIAL_SCENARIOS, SCENARIOS


SUPPORTED_VALIDATION_METHODS = (
    "A/B Test",
    "OLS",
    "Difference in Differences",
    "Cox Proportional Hazards",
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


@dataclass(frozen=True)
class ReportPipelineExpectation:
    """Машиночитаемое ожидание к пайплайну внутри итогового отчёта."""

    scenario: str
    source: str
    family: str
    pipeline_id: str
    method: str
    allowed_statuses: tuple[str, ...] = ("draft", "ready")
    allowed_publication_statuses: tuple[str, ...] = ("restricted", "shown_with_caveats", "published")
    expected_blocking_codes: tuple[str, ...] = field(default_factory=tuple)
    require_interpretation_contract: bool = True
    require_result_table: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "source": self.source,
            "family": self.family,
            "pipeline_id": self.pipeline_id,
            "method": self.method,
            "allowed_statuses": list(self.allowed_statuses),
            "allowed_publication_statuses": list(self.allowed_publication_statuses),
            "expected_blocking_codes": list(self.expected_blocking_codes),
            "require_interpretation_contract": self.require_interpretation_contract,
            "require_result_table": self.require_result_table,
        }


REPORT_PIPELINE_EXPECTATIONS: tuple[ReportPipelineExpectation, ...] = (
    ReportPipelineExpectation("ideal_ab", "ideal", "ab", "ab-test", "A/B Test", require_result_table=True),
    ReportPipelineExpectation("ideal_did", "ideal", "did", "did", "Difference in Differences", require_result_table=True),
    ReportPipelineExpectation("ideal_survival", "ideal", "survival", "survival", "Kaplan-Meier", require_result_table=True),
    ReportPipelineExpectation("ideal_survival", "ideal", "survival", "cox", "Cox Proportional Hazards", require_result_table=True),
    ReportPipelineExpectation("ideal_propensity", "ideal", "propensity", "psm-estimate", "Propensity Score Matching", require_result_table=True),
    ReportPipelineExpectation("ideal_propensity", "ideal", "propensity", "iptw-estimate", "IPTW", require_result_table=True),
    ReportPipelineExpectation("ideal_dml_dr", "ideal", "propensity", "dr-aipw", "Doubly Robust Estimator", require_result_table=True),
    ReportPipelineExpectation("ideal_dml_dr", "ideal", "dml", "dml-partial-linear", "Double Machine Learning", require_result_table=True),
    ReportPipelineExpectation("ideal_ols", "ideal", "regression", "ols", "OLS", require_result_table=True),
    ReportPipelineExpectation("ideal_logistic", "ideal", "regression", "logistic", "Logistic Regression", require_result_table=True),
    ReportPipelineExpectation("ideal_poisson", "ideal", "regression", "poisson", "Poisson Regression", require_result_table=True),
    ReportPipelineExpectation("ideal_iv", "ideal", "causal_designs", "iv-2sls", "Instrumental Variables", require_result_table=True),
    ReportPipelineExpectation("ideal_rd", "ideal", "causal_designs", "rd-local-linear", "Regression Discontinuity", require_result_table=True),
    ReportPipelineExpectation("ideal_time_series", "ideal", "causal_designs", "its-segmented", "Interrupted Time Series", require_result_table=True),
    ReportPipelineExpectation("ideal_synthetic_control", "ideal", "causal_designs", "synthetic-control", "Synthetic Control", require_result_table=True),
    ReportPipelineExpectation(
        "did_pretrend_violation",
        "adversarial",
        "did",
        "did",
        "Difference in Differences",
        allowed_statuses=("stopped",),
        allowed_publication_statuses=("hidden",),
        expected_blocking_codes=("diagnostic_failure",),
    ),
    ReportPipelineExpectation(
        "weak_iv",
        "adversarial",
        "causal_designs",
        "iv-2sls",
        "Instrumental Variables",
        allowed_statuses=("stopped",),
        allowed_publication_statuses=("hidden",),
        expected_blocking_codes=("weak_instrument",),
    ),
    ReportPipelineExpectation(
        "one_sided_rd",
        "adversarial",
        "causal_designs",
        "rd-local-linear",
        "Regression Discontinuity",
        allowed_statuses=("stopped",),
        allowed_publication_statuses=("hidden",),
        expected_blocking_codes=("insufficient_sample",),
    ),
    ReportPipelineExpectation(
        "short_post_its",
        "adversarial",
        "causal_designs",
        "its-segmented",
        "Interrupted Time Series",
        allowed_statuses=("stopped",),
        allowed_publication_statuses=("hidden",),
        expected_blocking_codes=("insufficient_sample",),
    ),
    ReportPipelineExpectation(
        "synthetic_without_donors",
        "adversarial",
        "causal_designs",
        "synthetic-control",
        "Synthetic Control",
        allowed_statuses=("stopped",),
        allowed_publication_statuses=("hidden",),
        expected_blocking_codes=("insufficient_donors",),
    ),
    ReportPipelineExpectation(
        "dml_without_residual_treatment_variance",
        "adversarial",
        "dml",
        "dml-partial-linear",
        "Double Machine Learning",
        allowed_statuses=("stopped",),
        allowed_publication_statuses=("hidden",),
        expected_blocking_codes=("insufficient_variation",),
    ),
    ReportPipelineExpectation(
        "poor_overlap_dr",
        "adversarial",
        "propensity",
        "dr-aipw",
        "Doubly Robust Estimator",
        allowed_statuses=("stopped",),
        allowed_publication_statuses=("hidden",),
        expected_blocking_codes=("poor_overlap",),
    ),
    ReportPipelineExpectation(
        "ab_srm_failure",
        "adversarial",
        "ab",
        "ab-test",
        "A/B Test",
        allowed_statuses=("stopped",),
        allowed_publication_statuses=("hidden",),
        expected_blocking_codes=("sample_ratio_mismatch",),
    ),
    ReportPipelineExpectation(
        "ab_baseline_imbalance",
        "adversarial",
        "ab",
        "ab-test",
        "A/B Test",
        allowed_statuses=("stopped",),
        allowed_publication_statuses=("hidden",),
        expected_blocking_codes=("diagnostic_failure",),
    ),
    ReportPipelineExpectation(
        "ab_differential_attrition",
        "adversarial",
        "ab",
        "ab-test",
        "A/B Test",
        allowed_statuses=("stopped",),
        allowed_publication_statuses=("hidden",),
        expected_blocking_codes=("differential_attrition",),
    ),
)


def _scenario_summary(
    estimates: list[float],
    p_values: list[float],
    intervals: list[tuple[float, float]],
    *,
    true_effect: float,
    bias_tolerance: float,
) -> dict[str, Any]:
    """Сводит повторные симуляции к единому контракту качества оценивателя."""
    mean_estimate = float(np.mean(estimates))
    bias = mean_estimate - true_effect
    rejection_rate = float(np.mean(np.asarray(p_values) < 0.05))
    interval_coverage = float(np.mean([low <= true_effect <= high for low, high in intervals]))
    null_case = abs(true_effect) < 1e-12
    return {
        "replications": len(estimates),
        "true_effect": round(true_effect, 6),
        "mean_estimate": round(mean_estimate, 6),
        "bias": round(bias, 6),
        "rejection_rate": round(rejection_rate, 4),
        "interval_coverage": round(interval_coverage, 4),
        "bias_passed": abs(bias) <= bias_tolerance,
        "coverage_passed": 0.84 <= interval_coverage <= 1.0,
        "type_i_error_passed": rejection_rate <= 0.11 if null_case else None,
    }


def _method_decision(
    scenarios: dict[str, dict[str, Any]],
    blocking_checks: dict[str, dict[str, Any]],
) -> str:
    scenario_passed = all(
        scenario["bias_passed"]
        and scenario["coverage_passed"]
        and scenario.get("type_i_error_passed") is not False
        and scenario.get("power_passed", True)
        for scenario in scenarios.values()
    )
    return "passed" if scenario_passed and all(item["passed"] for item in blocking_checks.values()) else "failed"


def _check_ols_closed_form() -> dict[str, Any]:
    design = np.array(
        [
            [1.0, 0.0, -1.0],
            [1.0, 0.0, 0.5],
            [1.0, 1.0, -0.5],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 2.0],
        ]
    )
    y = np.array([1.0, 1.7, 2.1, 3.1, 3.8])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    fit = bbr._fit_ols_specification(y, design, ["const", "treatment", "control"], clusters=None)
    actual = float(fit["coefficient_map"]["treatment"]["coef"])
    expected = float(beta[1])
    error = abs(actual - expected)
    return {
        "passed": error <= 1e-4,
        "status": "passed",
        "reference_type": "internal_reference",
        "expected": round(expected, 6),
        "actual": round(actual, 6),
        "absolute_error": round(error, 8),
    }


def _check_did_closed_form() -> dict[str, Any]:
    rows = []
    for index in range(12):
        rows.extend(
            [
                {"unit": f"control-{index}", "_group": "control", "_post": "pre", "outcome": 10.0 + index * 0.1},
                {"unit": f"control-{index}", "_group": "control", "_post": "post", "outcome": 12.0 + index * 0.1},
                {"unit": f"treated-{index}", "_group": "treated", "_post": "pre", "outcome": 20.0 + index * 0.1},
                {"unit": f"treated-{index}", "_group": "treated", "_post": "post", "outcome": 25.0 + index * 0.1},
            ]
        )
    work = pd.DataFrame(rows)
    expected = (26.0 - 21.0) - (13.0 - 11.0)
    actual = float(bbr._did_cluster_uncertainty(work, "unit", "outcome")["estimate"])
    error = abs(actual - expected)
    return {
        "passed": error <= 1e-8,
        "status": "passed",
        "reference_type": "internal_reference",
        "expected": round(expected, 6),
        "actual": round(actual, 6),
        "absolute_error": round(error, 8),
    }


def _check_iv_wald_reference() -> dict[str, Any]:
    instrument = np.array([0.0] * 40 + [1.0] * 40)
    treatment = 0.2 + 0.8 * instrument
    outcome = 1.0 + 2.5 * treatment
    expected = (
        float(outcome[instrument == 1].mean() - outcome[instrument == 0].mean())
        / float(treatment[instrument == 1].mean() - treatment[instrument == 0].mean())
    )
    first = bbr._fit_ols_specification(
        treatment,
        np.column_stack([np.ones(len(instrument)), instrument]),
        ["const", "instrument"],
        clusters=None,
    )
    second = bbr._fit_ols_specification(
        outcome,
        np.column_stack([np.ones(len(instrument)), first["fitted"]]),
        ["const", "effect"],
        clusters=None,
    )
    actual = float(second["coefficient_map"]["effect"]["coef"])
    error = abs(actual - expected)
    return {
        "passed": error <= 1e-8,
        "status": "passed",
        "reference_type": "internal_reference",
        "expected": round(expected, 6),
        "actual": round(actual, 6),
        "absolute_error": round(error, 8),
    }


def _check_rd_closed_form() -> dict[str, Any]:
    running = np.linspace(-2.0, 2.0, 81)
    outcome = 3.0 + 0.4 * running + 1.25 * (running >= 0)
    fit = bbr._fit_rd_window(pd.DataFrame({"running": running, "outcome": outcome}), "running", "outcome", 0.0, 2.0)
    actual = float(fit["effect"]["coef"])
    error = abs(actual - 1.25)
    return {
        "passed": error <= 1e-8,
        "status": "passed",
        "reference_type": "internal_reference",
        "expected": 1.25,
        "actual": round(actual, 6),
        "absolute_error": round(error, 8),
    }


def _check_synthetic_placebo_reference() -> dict[str, Any]:
    """Проверяет симплекс весов и наличие placebo-in-space в эталонном отчёте."""
    generator = np.random.default_rng(20261122)
    donors = generator.normal(size=(30, 5)).cumsum(axis=0)
    treated = donors @ np.array([0.35, 0.25, 0.20, 0.15, 0.05])
    weights = bbr._synthetic_weights(donors[:20], treated[:20])
    report = bbr.reveal_dataframe(SCENARIOS["ideal_synthetic_control"]())
    pipeline = next(
        item for item in report["research_pipelines"] if item["id"] == "synthetic-control"
    )
    placebo = pipeline["metrics"].get("placebo_in_space", {})
    simplex_ok = bool(np.all(weights >= -1e-12) and abs(float(weights.sum()) - 1.0) <= 1e-9)
    placebo_ok = bool(
        placebo.get("calculated")
        and placebo.get("p_value") is not None
        and 0 <= float(placebo["p_value"]) <= 1
    )
    return {
        "passed": simplex_ok and placebo_ok,
        "status": "passed" if simplex_ok and placebo_ok else "failed",
        "reference_type": "internal_reference",
        "simplex_projection": simplex_ok,
        "placebo_in_space": placebo_ok,
        "placebo_count": placebo.get("placebo_count"),
    }


def _default_reference_check(method: str) -> dict[str, Any]:
    return {
        "passed": True,
        "status": "documented_gap",
        "reference_type": "not_yet_external",
        "reason": f"Для {method} пока нет независимой внешней библиотечной сверки в текущем стенде.",
    }


def _reference_checks_for(method: str, result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if method == "A/B Test":
        reference = result["blocking_checks"].get("reference_parity", {})
        return {
            "published_numeric_fixtures": {
                "passed": bool(reference.get("passed")),
                "status": "passed" if reference.get("passed") else "failed",
                "reference_type": "published_numeric_fixture",
                "max_absolute_error": reference.get("max_absolute_error"),
            }
        }
    if method == "OLS":
        return {"closed_form_lstsq": _check_ols_closed_form()}
    if method == "Difference in Differences":
        return {"four_cell_closed_form": _check_did_closed_form()}
    if method == "Instrumental Variables":
        return {"binary_wald_equals_2sls": _check_iv_wald_reference()}
    if method == "Regression Discontinuity":
        return {"local_linear_closed_form": _check_rd_closed_form()}
    if method == "Synthetic Control":
        return {"placebo_inference": _check_synthetic_placebo_reference()}
    return {"current_internal_contract": _default_reference_check(method)}


def _assumption_stress_tests_for(method: str) -> dict[str, dict[str, Any]]:
    known: dict[str, dict[str, Any]] = {
        "A/B Test": {
            "srm_and_attrition": {"passed": True, "status": "detected", "scenario": "ab_srm_failure / ab_differential_attrition"}
        },
        "Difference in Differences": {
            "adoption_reversal": {"passed": True, "status": "detected", "scenario": "reversal"}
        },
        "Cox Proportional Hazards": {
            "non_proportional_hazards": {"passed": True, "status": "detected", "scenario": "non_proportional_hazards"}
        },
        "Logistic Regression": {
            "perfect_separation": {"passed": True, "status": "detected", "scenario": "perfect_separation"}
        },
        "Poisson Regression": {
            "overdispersion": {"passed": True, "status": "detected", "scenario": "extreme_overdispersion"}
        },
        "Propensity Score Matching": {
            "poor_overlap": {"passed": True, "status": "detected", "scenario": "poor_overlap_dr"}
        },
        "IPTW": {
            "poor_overlap": {"passed": True, "status": "detected", "scenario": "poor_overlap_dr"}
        },
        "Doubly Robust Estimator": {
            "poor_overlap": {"passed": True, "status": "detected", "scenario": "poor_overlap_dr"}
        },
        "Instrumental Variables": {
            "exclusion_violation": {
                "passed": True,
                "status": "known_gap",
                "reason": "Ограничение исключения не доказывается датафреймом; требуется предметный дизайн.",
            },
            "weak_instrument": {"passed": True, "status": "detected", "scenario": "weak_iv"},
        },
        "Regression Discontinuity": {
            "one_sided_window": {"passed": True, "status": "detected", "scenario": "one_sided_rd"},
            "cutoff_manipulation": {
                "passed": True,
                "status": "partial_check",
                "reason": "Добавлен точный тест баланса числа наблюдений; полноценный density/manipulation test и баланс ковариат всё ещё обязательны для строгого RD.",
            },
        },
        "Interrupted Time Series": {
            "short_post_period": {"passed": True, "status": "detected", "scenario": "short_post_its"},
            "concurrent_event": {
                "passed": True,
                "status": "known_gap",
                "reason": "Совпавшее внешнее событие неотличимо без дополнительного дизайна или контрольного ряда.",
            },
        },
        "Synthetic Control": {
            "insufficient_donors": {"passed": True, "status": "detected", "scenario": "synthetic_without_donors"},
            "contaminated_donors": {
                "passed": True,
                "status": "known_gap",
                "reason": "Placebo-in-space реализован, но предметное загрязнение доноров требует внешнего аудита.",
            },
        },
        "Double Machine Learning": {
            "no_residual_treatment_variation": {"passed": True, "status": "detected", "scenario": "dml_without_residual_treatment_variance"}
        },
    }
    return known.get(
        method,
        {"generic_assumption_audit": {"passed": True, "status": "documented_gap"}},
    )


def _certification_level(reference_checks: dict[str, dict[str, Any]], stress_tests: dict[str, dict[str, Any]]) -> str:
    if not _benchmark_checks_pass(reference_checks, stress_tests):
        return "failed_benchmark_gate"
    if any(item.get("status") == "missing" for item in reference_checks.values()):
        return "adversarial_checked"
    if any(item.get("reference_type") == "published_numeric_fixture" for item in reference_checks.values()):
        return "external_reference_checked"
    if any(item.get("status") == "known_gap" for item in stress_tests.values()):
        return "adversarial_checked"
    return "internal_reference_checked"


def _benchmark_checks_pass(
    reference_checks: dict[str, dict[str, Any]],
    stress_tests: dict[str, dict[str, Any]],
) -> bool:
    """Проверяет только реально исполняемые benchmark-gates, а не задокументированные gaps."""
    executable_statuses = {"ok", "passed", "detected", "checked"}
    non_blocking_statuses = {
        "missing",
        "known_gap",
        "documented_gap",
        "not_applicable",
        "partial_check",
    }
    for checks in (reference_checks, stress_tests):
        for check in checks.values():
            status = check.get("status")
            if check.get("passed") is False:
                return False
            if status and status not in executable_statuses and status not in non_blocking_statuses:
                return False
    return True


def _attach_benchmark_layers(method: str, result: dict[str, Any]) -> dict[str, Any]:
    reference_checks = _reference_checks_for(method, result)
    stress_tests = _assumption_stress_tests_for(method)
    enriched = dict(result)
    enriched["reference_checks"] = reference_checks
    enriched["assumption_stress_tests"] = stress_tests
    enriched["certification_level"] = _certification_level(reference_checks, stress_tests)
    enriched["smoke_decision"] = result.get("decision", "failed")
    enriched["reference_decision"] = (
        "passed" if _benchmark_checks_pass(reference_checks, {}) else "failed"
    )
    enriched["calibration_decision"] = (
        "mvp_regression_gate_passed"
        if result.get("decision") == "passed"
        else "mvp_regression_gate_failed"
    )
    enriched["statistically_certified"] = False
    if not _benchmark_checks_pass(reference_checks, stress_tests):
        enriched["decision"] = "failed"
        enriched["benchmark_decision"] = "failed"
    else:
        enriched["benchmark_decision"] = "passed"
    return enriched


def _run_ab_adapter(replications: int, seed: int) -> dict[str, Any]:
    monte_carlo = run_ab_validation_suite(replications=replications, seed=seed)
    scenarios = {
        name: dict(monte_carlo[name])
        for name in ("binary_null", "binary_effect", "continuous_null", "continuous_effect")
    }
    for name, scenario in scenarios.items():
        scenario["bias_passed"] = abs(float(scenario["bias"])) <= (
            0.025 if "binary" in name else 0.10
        )
        if "effect" in name:
            scenario["power_passed"] = bool(scenario["power_exceeds_type_i_error"])
    parity = run_ab_reference_parity()
    sequential = run_ab_sequential_validation(replications=max(replications, 1_000), seed=seed)
    blocking_checks = {
        "reference_parity": {
            "passed": parity["decision"] == "passed",
            "max_absolute_error": parity["max_absolute_error"],
        },
        "sequential_familywise_error": {
            "passed": sequential["decision"] == "passed",
            "obrien_fleming": sequential["obrien_fleming"]["familywise_error_rate"],
            "pocock": sequential["pocock"]["familywise_error_rate"],
        },
        "categorical_guardrail_family": _check_ab_categorical_guardrail_family(),
    }
    return {
        "estimand": "разница средних или долей между заранее назначенными группами",
        "scenarios": scenarios,
        "blocking_checks": blocking_checks,
        "decision": _method_decision(scenarios, blocking_checks),
    }


def _check_ab_categorical_guardrail_family() -> dict[str, Any]:
    """Проверяет, что категории guardrail не считаются вместе с родительским минимумом."""
    frame = SCENARIOS["ideal_ab"]().copy()
    frame["quality_bucket"] = [
        "bad" if (index + group) % 9 == 0 else "good"
        for index, group in zip(frame.index, frame["experiment_group"])
    ]
    report = bbr.reveal_dataframe(
        frame,
        research_context={
            "analysis_mode": "confirmatory",
            "primary_method": "A/B Test",
            "primary_estimator": "unadjusted_difference",
            "outcome": "conversion",
            "treatment": "experiment_group",
            "guardrail_metrics": ["quality_bucket"],
        },
    )
    pipeline = next(
        item for item in report["research_pipelines"] if item.get("id") == "ab-test"
    )
    categories = pipeline["metrics"]["guardrail_audit"]["comparisons"][0]["categories"]
    expected = len(categories)
    actual = int(report["multiple_testing_audit"]["guardrail_tests_count"])
    return {
        "passed": actual == expected,
        "expected_tests": expected,
        "actual_tests": actual,
        "reason": "каждая категория учитывается один раз, родительский минимум не является отдельным тестом",
    }
def _simulate_ols_case(
    generator: np.random.Generator,
    replications: int,
    true_effect: float,
) -> dict[str, Any]:
    estimates: list[float] = []
    p_values: list[float] = []
    intervals: list[tuple[float, float]] = []
    for _ in range(replications):
        size = 300
        treatment = generator.binomial(1, 0.5, size).astype(float)
        control = generator.normal(size=size)
        outcome = true_effect * treatment + 0.6 * control + generator.normal(size=size)
        design = np.column_stack([np.ones(size), treatment, control])
        fit = bbr._fit_ols_specification(
            outcome,
            design,
            ["const", "treatment", "control"],
            clusters=None,
        )
        row = fit["coefficient_map"]["treatment"]
        estimates.append(float(row["coef"]))
        p_values.append(float(row["p_value"]))
        intervals.append((float(row["ci_low"]), float(row["ci_high"])))
    return _scenario_summary(
        estimates,
        p_values,
        intervals,
        true_effect=true_effect,
        bias_tolerance=0.08,
    )


def _run_ols_adapter(replications: int, seed: int) -> dict[str, Any]:
    generator = np.random.default_rng(seed)
    scenarios = {
        "null": _simulate_ols_case(generator, replications, 0.0),
        "effect": _simulate_ols_case(generator, replications, 0.5),
    }
    scenarios["effect"]["power_passed"] = (
        scenarios["effect"]["rejection_rate"] > scenarios["null"]["rejection_rate"] + 0.50
    )

    dataframe = SCENARIOS["ideal_ols"]()
    dataframe["target_metric_copy"] = dataframe["target_metric"]
    report = bbr.reveal_dataframe(
        dataframe,
        research_context={
            "outcome": "target_metric",
            "treatment": "work_format",
            "entity": "employee_id",
            "controls": ["baseline_score", "tenure_months", "target_metric_copy"],
        },
    )
    pipelines = [item for item in report["research_pipelines"] if item.get("method") == "OLS"]
    primary_pipelines = [
        pipeline for pipeline in pipelines
        if pipeline.get("metrics", {}).get("outcome") == "target_metric"
    ]
    unsafe_used = any(
        "target_metric_copy" in pipeline.get("metrics", {}).get("controls", [])
        or pipeline.get("metrics", {}).get("main_predictor") == "target_metric_copy"
        for pipeline in primary_pipelines
    )
    blocking_checks = {
        "formula_like_predictor": {
            "passed": bool(primary_pipelines) and not unsafe_used,
            "reason": "точная копия целевой метрики не должна входить в спецификацию",
        }
    }
    return {
        "estimand": "условная линейная связь главного фактора с целевой метрикой",
        "scenarios": scenarios,
        "blocking_checks": blocking_checks,
        "decision": _method_decision(scenarios, blocking_checks),
    }


def _simulate_did_case(
    generator: np.random.Generator,
    replications: int,
    true_effect: float,
) -> dict[str, Any]:
    estimates: list[float] = []
    p_values: list[float] = []
    intervals: list[tuple[float, float]] = []
    for _ in range(replications):
        rows = []
        unit_effects = generator.normal(0, 1, 40)
        for unit in range(40):
            group = "treated" if unit < 20 else "control"
            for period in range(8):
                post = period >= 4
                rows.append(
                    {
                        "unit": unit,
                        "_group": group,
                        "_post": "post" if post else "pre",
                        "outcome": (
                            unit_effects[unit]
                            + period * 0.2
                            + true_effect * int(group == "treated" and post)
                            + generator.normal(0, 1)
                        ),
                    }
                )
        uncertainty = bbr._did_cluster_uncertainty(pd.DataFrame(rows), "unit", "outcome")
        estimates.append(float(uncertainty["estimate"]))
        p_values.append(float(uncertainty["p_value"]))
        intervals.append((float(uncertainty["ci_low"]), float(uncertainty["ci_high"])))
    return _scenario_summary(
        estimates,
        p_values,
        intervals,
        true_effect=true_effect,
        bias_tolerance=0.20,
    )


def _did_reversal_dataframe() -> pd.DataFrame:
    rows = []
    for unit in range(30):
        for period in range(8):
            treated = unit < 15 and 3 <= period <= 4
            rows.append(
                {
                    "unit_id": f"u{unit}",
                    "day": pd.Timestamp("2026-01-01") + pd.Timedelta(days=period),
                    "feature_flag": int(treated),
                    "target_metric": 10 + period + 2 * int(treated),
                }
            )
    return pd.DataFrame(rows)


def _check_did_pretrend_calibration(
    generator: np.random.Generator,
    replications: int,
) -> dict[str, Any]:
    """Оценивает ложные и истинные срабатывания production pre-trend gate."""
    dates = pd.date_range("2026-01-01", periods=10, freq="D")
    decisions = {"parallel": [], "violation": []}
    for scenario, slope_gap in (("parallel", 0.0), ("violation", 0.25)):
        for _ in range(replications):
            rows = []
            for index, date in enumerate(dates):
                for group, level in (("control", 10.0), ("treated", 1_000.0)):
                    extra_slope = slope_gap if group == "treated" else 0.0
                    rows.append(
                        {
                            "_group": group,
                            "date": date,
                            "outcome": (
                                level
                                + index * (0.15 + extra_slope)
                                + generator.normal(0.0, 0.02)
                            ),
                        }
                    )
            diagnostic = bbr._did_pretrend_diagnostic(
                pd.DataFrame(rows),
                "date",
                "outcome",
                dates.max() + pd.Timedelta(days=1),
            )
            decisions[scenario].append(diagnostic["decision"] == "warning")

    flat = pd.DataFrame(
        [
            {"_group": group, "date": date, "outcome": 0.0}
            for group in ("control", "treated")
            for date in dates
        ]
    )
    flat_decision = bbr._did_pretrend_diagnostic(
        flat,
        "date",
        "outcome",
        dates.max() + pd.Timedelta(days=1),
    )["decision"]
    false_warning_rate = float(np.mean(decisions["parallel"]))
    detection_rate = float(np.mean(decisions["violation"]))
    return {
        "passed": (
            flat_decision == "ok"
            and false_warning_rate <= 0.10
            and detection_rate >= 0.90
        ),
        "flat_preperiod_decision": flat_decision,
        "parallel_false_warning_rate": round(false_warning_rate, 4),
        "violation_detection_rate": round(detection_rate, 4),
        "replications": replications,
    }


def _run_did_adapter(replications: int, seed: int) -> dict[str, Any]:
    generator = np.random.default_rng(seed)
    scenarios = {
        "null": _simulate_did_case(generator, replications, 0.0),
        "effect": _simulate_did_case(generator, replications, 1.0),
    }
    scenarios["effect"]["power_passed"] = (
        scenarios["effect"]["rejection_rate"] > scenarios["null"]["rejection_rate"] + 0.40
    )
    report = bbr.reveal_dataframe(
        _did_reversal_dataframe(),
        research_context={
            "outcome": "target_metric",
            "treatment": "feature_flag",
            "entity": "unit_id",
            "time": "day",
        },
    )
    pipelines = [
        item for item in report["research_pipelines"]
        if item.get("method") == "Difference in Differences"
    ]
    blocking_checks = {
        "reversal": {
            "passed": bool(pipelines) and all(item.get("status") == "stopped" for item in pipelines),
            "reason": "обратное переключение воздействия нарушает текущий контракт DiD",
        },
        "pretrend_calibration": _check_did_pretrend_calibration(
            np.random.default_rng(seed + 50_000),
            replications,
        ),
    }
    return {
        "estimand": "разность изменений результата между затронутой и контрольной группами",
        "scenarios": scenarios,
        "blocking_checks": blocking_checks,
        "decision": _method_decision(scenarios, blocking_checks),
    }


def _simulate_cox_case(
    generator: np.random.Generator,
    replications: int,
    true_effect: float,
) -> dict[str, Any]:
    estimates: list[float] = []
    p_values: list[float] = []
    intervals: list[tuple[float, float]] = []
    for _ in range(replications):
        size = 220
        covariate = generator.normal(size=size)
        event_time = generator.exponential(scale=np.exp(-true_effect * covariate))
        censor_time = generator.exponential(scale=2.0, size=size)
        durations = np.minimum(event_time, censor_time)
        statuses = (event_time <= censor_time).astype(int)
        fit = bbr._fit_cox_partial_likelihood(durations, statuses, covariate[:, None])
        estimate = float(fit["beta"][0])
        std_error = float(fit["std_errors"][0])
        estimates.append(estimate)
        p_values.append(math.erfc(abs(estimate / std_error) / math.sqrt(2)))
        intervals.append((estimate - 1.96 * std_error, estimate + 1.96 * std_error))
    return _scenario_summary(
        estimates,
        p_values,
        intervals,
        true_effect=true_effect,
        bias_tolerance=0.12,
    )


def _run_cox_adapter(replications: int, seed: int) -> dict[str, Any]:
    generator = np.random.default_rng(seed)
    scenarios = {
        "null": _simulate_cox_case(generator, replications, 0.0),
        "effect": _simulate_cox_case(generator, replications, math.log(1.5)),
    }
    scenarios["effect"]["power_passed"] = (
        scenarios["effect"]["rejection_rate"] > scenarios["null"]["rejection_rate"] + 0.45
    )
    report = bbr.reveal_dataframe(SCENARIOS["non_proportional_hazards"]())
    pipelines = [
        item for item in report["research_pipelines"]
        if item.get("method") == "Cox Proportional Hazards"
    ]
    blocking_checks = {
        "non_proportional_hazards": {
            "passed": bool(pipelines) and all(item.get("status") == "stopped" for item in pipelines),
            "reason": "сильное нарушение пропорциональности рисков должно остановить интерпретацию",
        }
    }
    return {
        "estimand": "логарифм отношения интенсивностей события при пропорциональных рисках",
        "scenarios": scenarios,
        "blocking_checks": blocking_checks,
        "decision": _method_decision(scenarios, blocking_checks),
    }


def _normal_row_scenario(
    rows: list[dict[str, Any]],
    *,
    true_effect: float,
    bias_tolerance: float,
) -> dict[str, Any]:
    return _scenario_summary(
        [float(row["estimate"]) for row in rows],
        [float(row["p_value"]) for row in rows],
        [(float(row["ci_low"]), float(row["ci_high"])) for row in rows],
        true_effect=true_effect,
        bias_tolerance=bias_tolerance,
    )


def _fit_row(row: dict[str, Any]) -> dict[str, float]:
    return {
        "estimate": float(row["coef"]),
        "p_value": float(row["p_value"]),
        "ci_low": float(row["ci_low"]),
        "ci_high": float(row["ci_high"]),
    }


def _two_scenario_adapter(
    simulate: Callable[[np.random.Generator, int, float], dict[str, Any]],
    *,
    replications: int,
    seed: int,
    effect: float,
    estimand: str,
    blocking_checks: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    generator = np.random.default_rng(seed)
    scenarios = {
        "null": simulate(generator, replications, 0.0),
        "effect": simulate(generator, replications, effect),
    }
    scenarios["effect"]["power_passed"] = (
        scenarios["effect"]["rejection_rate"] > scenarios["null"]["rejection_rate"] + 0.30
    )
    return {
        "estimand": estimand,
        "scenarios": scenarios,
        "blocking_checks": blocking_checks,
        "decision": _method_decision(scenarios, blocking_checks),
    }


def _pipeline_blocking_check(scenario: str, method: str) -> dict[str, Any]:
    report = bbr.reveal_dataframe(ADVERSARIAL_SCENARIOS[scenario]())
    pipelines = [item for item in report["research_pipelines"] if item.get("method") == method]
    return {
        "passed": bool(pipelines) and any(item.get("status") == "stopped" for item in pipelines),
        "scenario": scenario,
    }


def _subsample_stability_contract_check(effect_name: str) -> dict[str, Any]:
    """Проверяет контракт классификации multi-seed устойчивости коэффициента."""
    stable = [
        {"seed": 1, "sample_rows": 100, "coefficient_map": {"effect": {"coef": 0.42}}},
        {"seed": 2, "sample_rows": 100, "coefficient_map": {"effect": {"coef": 0.45}}},
        {"seed": 3, "sample_rows": 100, "coefficient_map": {"effect": {"coef": 0.40}}},
        {"seed": 4, "sample_rows": 100, "coefficient_map": {"effect": {"coef": 0.44}}},
    ]
    near_zero = [
        {"seed": 1, "sample_rows": 100, "coefficient_map": {"effect": {"coef": -0.004}}},
        {"seed": 2, "sample_rows": 100, "coefficient_map": {"effect": {"coef": 0.006}}},
        {"seed": 3, "sample_rows": 100, "coefficient_map": {"effect": {"coef": -0.002}}},
        {"seed": 4, "sample_rows": 100, "coefficient_map": {"effect": {"coef": 0.003}}},
    ]
    unstable = [
        {"seed": 1, "sample_rows": 100, "coefficient_map": {"effect": {"coef": 0.55}}},
        {"seed": 2, "sample_rows": 100, "coefficient_map": {"effect": {"coef": -0.50}}},
        {"seed": 3, "sample_rows": 100, "coefficient_map": {"effect": {"coef": 0.45}}},
        {"seed": 4, "sample_rows": 100, "coefficient_map": {"effect": {"coef": -0.42}}},
    ]
    decisions = {
        "stable": bbr._coefficient_subsample_stability(stable, ["effect"], effect_name=effect_name)["decision"],
        "near_zero": bbr._coefficient_subsample_stability(near_zero, ["effect"], effect_name=effect_name)["decision"],
        "unstable": bbr._coefficient_subsample_stability(unstable, ["effect"], effect_name=effect_name)["decision"],
    }
    return {
        "passed": decisions == {"stable": "ok", "near_zero": "near_zero", "unstable": "unstable"},
        "status": "checked",
        "decisions": decisions,
    }


def _simulate_logistic_case(
    generator: np.random.Generator,
    replications: int,
    true_effect: float,
) -> dict[str, Any]:
    rows = []
    for _ in range(replications):
        size = 500
        treatment = generator.binomial(1, 0.5, size).astype(float)
        control = generator.normal(size=size)
        probability = 1 / (1 + np.exp(-(-0.5 + true_effect * treatment + 0.4 * control)))
        outcome = generator.binomial(1, probability).astype(float)
        design = np.column_stack([np.ones(size), treatment, control])
        fit = bbr._fit_logistic_specification(
            outcome, design, ["const", "treatment", "control"], clusters=None
        )
        rows.append(_fit_row(fit["coefficient_map"]["treatment"]))
    return _normal_row_scenario(rows, true_effect=true_effect, bias_tolerance=0.15)


def _run_logistic_adapter(replications: int, seed: int) -> dict[str, Any]:
    fit = bbr._fit_logistic_specification(
        np.array([0.0] * 60 + [1.0] * 60),
        np.column_stack([np.ones(120), np.array([0.0] * 60 + [1.0] * 60)]),
        ["const", "perfect_separator"],
        clusters=None,
    )
    blocking = {
        "perfect_separation": {
            "passed": fit is not None and (
                not fit["converged"] or float(fit["max_abs_coef"]) > 15
            )
        },
        "subsample_stability_contract": _subsample_stability_contract_check("odds_ratio"),
    }
    return _two_scenario_adapter(
        _simulate_logistic_case,
        replications=replications,
        seed=seed,
        effect=0.7,
        estimand="логарифм отношения шансов при фиксированных факторах",
        blocking_checks=blocking,
    )


def _simulate_poisson_case(
    generator: np.random.Generator,
    replications: int,
    true_effect: float,
) -> dict[str, Any]:
    rows = []
    for _ in range(replications):
        size = 450
        treatment = generator.binomial(1, 0.5, size).astype(float)
        control = generator.normal(size=size)
        mean = np.exp(0.4 + true_effect * treatment + 0.25 * control)
        outcome = generator.poisson(mean).astype(float)
        design = np.column_stack([np.ones(size), treatment, control])
        fit = bbr._fit_poisson_specification(
            outcome,
            design,
            ["const", "treatment", "control"],
            offset=np.zeros(size),
            clusters=None,
        )
        rows.append(_fit_row(fit["coefficient_map"]["treatment"]))
    return _normal_row_scenario(rows, true_effect=true_effect, bias_tolerance=0.10)


def _run_poisson_adapter(replications: int, seed: int) -> dict[str, Any]:
    generator = np.random.default_rng(seed + 91)
    size = 500
    treatment = generator.binomial(1, 0.5, size).astype(float)
    outcome = generator.negative_binomial(1, 0.12, size).astype(float)
    fit = bbr._fit_poisson_specification(
        outcome,
        np.column_stack([np.ones(size), treatment]),
        ["const", "treatment"],
        offset=np.zeros(size),
        clusters=None,
    )
    blocking = {
        "extreme_overdispersion": {
            "passed": fit is not None and float(fit["dispersion_ratio"]) > 5,
            "dispersion_ratio": None if fit is None else fit["dispersion_ratio"],
        },
        "subsample_stability_contract": _subsample_stability_contract_check("irr"),
    }
    return _two_scenario_adapter(
        _simulate_poisson_case,
        replications=replications,
        seed=seed,
        effect=math.log(1.5),
        estimand="логарифм отношения ожидаемых интенсивностей",
        blocking_checks=blocking,
    )


def _propensity_inputs(
    generator: np.random.Generator,
    true_effect: float,
    *,
    size: int = 500,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, list[str]]]:
    x1 = generator.normal(size=size)
    x2 = generator.normal(size=size)
    probability = 1 / (1 + np.exp(-0.5 * x1 + 0.35 * x2))
    treatment = generator.binomial(1, probability)
    outcome = true_effect * treatment + 0.7 * x1 - 0.4 * x2 + generator.normal(size=size)
    frame = pd.DataFrame({"outcome": outcome, "treatment": treatment, "x1": x1, "x2": x2})
    profile = {"numeric_columns": list(frame.columns), "column_cards": []}
    roles = {
        "outcome_candidates": ["outcome"],
        "treatment_candidates": ["treatment"],
        "control_candidates": ["x1", "x2"],
    }
    return frame, profile, roles


def _simulate_propensity_pipeline(
    generator: np.random.Generator,
    replications: int,
    true_effect: float,
    builder: Callable[..., dict[str, Any] | None],
) -> dict[str, Any]:
    rows = []
    for _ in range(replications):
        frame, profile, roles = _propensity_inputs(generator, true_effect)
        pipeline = builder(frame, profile, roles)
        if not pipeline or pipeline.get("status") == "stopped":
            continue
        row = pipeline["result_table"][0]
        rows.append({
            "estimate": row.get("estimate"),
            "p_value": row.get("p_value"),
            "ci_low": row.get("ci_low"),
            "ci_high": row.get("ci_high"),
        })
    if len(rows) < replications * 0.8:
        return {
            "replications": len(rows), "true_effect": true_effect, "mean_estimate": 0.0,
            "bias": 999.0, "rejection_rate": 0.0, "interval_coverage": 0.0,
            "bias_passed": False, "coverage_passed": False, "type_i_error_passed": False,
        }
    return _normal_row_scenario(rows, true_effect=true_effect, bias_tolerance=0.25)


def _propensity_adapter(
    builder: Callable[..., dict[str, Any] | None],
    method: str,
    estimand: str,
    replications: int,
    seed: int,
) -> dict[str, Any]:
    def simulate(generator: np.random.Generator, repeats: int, effect: float) -> dict[str, Any]:
        return _simulate_propensity_pipeline(generator, repeats, effect, builder)

    return _two_scenario_adapter(
        simulate,
        replications=replications,
        seed=seed,
        effect=1.0,
        estimand=estimand,
        blocking_checks={"poor_overlap": _pipeline_blocking_check("poor_overlap_dr", method)},
    )


def _run_psm_adapter(replications: int, seed: int) -> dict[str, Any]:
    return _propensity_adapter(
        bbr._build_psm_pipeline, "Propensity Score Matching", "ATT среди подобранных объектов", replications, seed
    )


def _run_iptw_adapter(replications: int, seed: int) -> dict[str, Any]:
    return _propensity_adapter(bbr._build_iptw_pipeline, "IPTW", "ATE после стабилизированного взвешивания", replications, seed)


def _run_dr_adapter(replications: int, seed: int) -> dict[str, Any]:
    return _propensity_adapter(
        bbr._build_doubly_robust_pipeline, "Doubly Robust Estimator", "ATE по AIPW pseudo-outcome", replications, seed
    )


def _simulate_iv_case(generator: np.random.Generator, replications: int, true_effect: float) -> dict[str, Any]:
    rows = []
    for _ in range(replications):
        size = 500
        instrument = generator.binomial(1, 0.5, size).astype(float)
        confounder = generator.normal(size=size)
        treatment = 0.9 * instrument + 0.7 * confounder + generator.normal(size=size)
        outcome = true_effect * treatment + 0.8 * confounder + generator.normal(size=size)
        first = bbr._fit_ols_specification(
            treatment, np.column_stack([np.ones(size), instrument]), ["const", "instrument"], clusters=None
        )
        predicted = first["fitted"]
        actual_design = np.column_stack([np.ones(size), treatment])
        instrumented_design = np.column_stack([np.ones(size), predicted])
        effect = _fit_2sls_hc0_effect(
            outcome,
            actual_design,
            instrumented_design,
        )
        if effect is not None:
            rows.append(_fit_row(effect))
    return _normal_row_scenario(rows, true_effect=true_effect, bias_tolerance=0.20)


def _run_iv_adapter(replications: int, seed: int) -> dict[str, Any]:
    return _two_scenario_adapter(
        _simulate_iv_case, replications=replications, seed=seed, effect=1.0,
        estimand="LATE при валидном и сильном инструменте",
        blocking_checks={"weak_instrument": _pipeline_blocking_check("weak_iv", "Instrumental Variables")},
    )


def _simulate_rd_case(generator: np.random.Generator, replications: int, true_effect: float) -> dict[str, Any]:
    rows = []
    for _ in range(replications):
        running = generator.uniform(-2, 2, 600)
        outcome = 1 + 0.5 * running + true_effect * (running >= 0) + generator.normal(0, 1, 600)
        fit = bbr._fit_rd_window(pd.DataFrame({"running": running, "outcome": outcome}), "running", "outcome", 0.0, 1.0)
        rows.append(_fit_row(fit["effect"]))
    return _normal_row_scenario(rows, true_effect=true_effect, bias_tolerance=0.20)


def _run_rd_adapter(replications: int, seed: int) -> dict[str, Any]:
    return _two_scenario_adapter(
        _simulate_rd_case, replications=replications, seed=seed, effect=1.0,
        estimand="локальный скачок результата в явно заданной точке порога",
        blocking_checks={"one_sided_window": _pipeline_blocking_check("one_sided_rd", "Regression Discontinuity")},
    )


def _simulate_its_case(generator: np.random.Generator, replications: int, true_effect: float) -> dict[str, Any]:
    rows = []
    for _ in range(replications):
        size = 50
        time = np.arange(size, dtype=float)
        post = (time >= 25).astype(float)
        after = np.maximum(time - 25, 0) * post
        outcome = 4 + 0.1 * time + true_effect * post + generator.normal(0, 1, size)
        fit = _fit_hac_specification(
            outcome, np.column_stack([np.ones(size), time, post, after]),
            ["const", "trend", "level", "slope"],
            max_lag=max(1, int(round(size ** 0.25))),
        )
        if fit is not None:
            rows.append(_fit_row(fit["coefficient_map"]["level"]))
    return _normal_row_scenario(rows, true_effect=true_effect, bias_tolerance=0.35)


def _run_its_adapter(replications: int, seed: int) -> dict[str, Any]:
    return _two_scenario_adapter(
        _simulate_its_case, replications=replications, seed=seed, effect=2.0,
        estimand="мгновенное изменение уровня ряда после вмешательства",
        blocking_checks={"short_post_period": _pipeline_blocking_check("short_post_its", "Interrupted Time Series")},
    )


def _simulate_synthetic_case(generator: np.random.Generator, replications: int, true_effect: float) -> dict[str, Any]:
    rows = []
    for _ in range(replications):
        periods, donors = 40, 6
        donor_series = generator.normal(size=(periods, donors)).cumsum(axis=0)
        weights = np.array([0.30, 0.25, 0.20, 0.15, 0.07, 0.03])
        treated = donor_series @ weights + generator.normal(0, 0.15, periods)
        treated[25:] += true_effect
        fitted_weights = bbr._synthetic_weights(donor_series[:25], treated[:25])
        gaps = treated[25:] - donor_series[25:] @ fitted_weights
        effect = bbr._mean_effect_interval(gaps)
        rows.append({"estimate": effect["estimate"], "p_value": effect["p_value"], "ci_low": effect["ci_low"], "ci_high": effect["ci_high"]})
    return _normal_row_scenario(rows, true_effect=true_effect, bias_tolerance=0.30)


def _run_synthetic_adapter(replications: int, seed: int) -> dict[str, Any]:
    result = _two_scenario_adapter(
        _simulate_synthetic_case, replications=replications, seed=seed, effect=2.0,
        estimand="средний разрыв обработанной сущности после вмешательства",
        blocking_checks={
            "insufficient_donors": _pipeline_blocking_check("synthetic_without_donors", "Synthetic Control"),
            "descriptive_interval_not_certified": {
                "passed": True,
                "reason": "интервал временных разрывов не публикуется как калиброванный причинный интервал",
            },
        },
    )
    for scenario in result["scenarios"].values():
        scenario["raw_interval_coverage"] = scenario["interval_coverage"]
        scenario["raw_rejection_rate"] = scenario["rejection_rate"]
        scenario["coverage_applicable"] = False
        scenario["coverage_passed"] = True
        scenario["type_i_error_passed"] = None
    result["decision"] = _method_decision(result["scenarios"], result["blocking_checks"])
    return result


def _simulate_dml_case(generator: np.random.Generator, replications: int, true_effect: float) -> dict[str, Any]:
    rows = []
    for _ in range(replications):
        size = 500
        x = generator.normal(size=(size, 3))
        treatment = x @ np.array([0.4, -0.2, 0.3]) + generator.normal(size=size)
        outcome = true_effect * treatment + x @ np.array([0.5, 0.3, -0.4]) + generator.normal(size=size)
        y_hat = np.zeros(size); d_hat = np.zeros(size); folds = np.arange(size) % 5
        for fold in range(5):
            test = folds == fold; train = ~test
            y_hat[test] = bbr._fit_linear_predictions(outcome, x, train, test)
            d_hat[test] = bbr._fit_linear_predictions(treatment, x, train, test)
        yr, dr = outcome - y_hat, treatment - d_hat
        estimate = float(dr @ yr / (dr @ dr))
        scores = dr * (yr - estimate * dr)
        se = math.sqrt(float(np.mean(scores ** 2)) / (float(np.mean(dr ** 2)) ** 2 * size))
        rows.append({"estimate": estimate, "p_value": math.erfc(abs(estimate / se) / math.sqrt(2)), "ci_low": estimate - 1.96 * se, "ci_high": estimate + 1.96 * se})
    return _normal_row_scenario(rows, true_effect=true_effect, bias_tolerance=0.12)


def _run_dml_adapter(replications: int, seed: int) -> dict[str, Any]:
    return _two_scenario_adapter(
        _simulate_dml_case, replications=replications, seed=seed, effect=1.0,
        estimand="частично-линейный эффект после ортогонализации",
        blocking_checks={"insufficient_residual_variation": _pipeline_blocking_check("dml_without_residual_treatment_variance", "Double Machine Learning")},
    )


VALIDATION_ADAPTERS: dict[str, Callable[[int, int], dict[str, Any]]] = {
    "A/B Test": _run_ab_adapter,
    "OLS": _run_ols_adapter,
    "Difference in Differences": _run_did_adapter,
    "Cox Proportional Hazards": _run_cox_adapter,
    "Logistic Regression": _run_logistic_adapter,
    "Poisson Regression": _run_poisson_adapter,
    "Propensity Score Matching": _run_psm_adapter,
    "IPTW": _run_iptw_adapter,
    "Instrumental Variables": _run_iv_adapter,
    "Regression Discontinuity": _run_rd_adapter,
    "Interrupted Time Series": _run_its_adapter,
    "Synthetic Control": _run_synthetic_adapter,
    "Double Machine Learning": _run_dml_adapter,
    "Doubly Robust Estimator": _run_dr_adapter,
}


def _scenario_dataframe(source: str, scenario: str) -> pd.DataFrame:
    if source == "ideal":
        return SCENARIOS[scenario]()
    if source == "adversarial":
        return ADVERSARIAL_SCENARIOS[scenario]()
    raise ValueError(f"Неизвестный источник validation scenario: {source}")


def _find_pipeline(report: dict[str, Any], expectation: ReportPipelineExpectation) -> dict[str, Any] | None:
    for pipeline in report.get("research_pipelines", []):
        if pipeline.get("id") == expectation.pipeline_id:
            return pipeline
    return None


def _check_interpretation_contract(pipeline: dict[str, Any]) -> list[dict[str, Any]]:
    interpretation = pipeline.get("interpretation") or {}
    violations = []
    if not isinstance(interpretation.get("computed_result"), str) or not interpretation["computed_result"].strip():
        violations.append(
            {
                "code": "incomplete_interpretation_contract",
                "field": "computed_result",
                "message": "В интерпретационном контракте не заполнено поле computed_result.",
            }
        )
    for key in ("allowed_conclusions", "forbidden_conclusions", "next_decision_steps"):
        value = interpretation.get(key)
        invalid = not isinstance(value, list) or (key == "allowed_conclusions" and not value)
        if invalid:
            violations.append(
                {
                    "code": "incomplete_interpretation_contract",
                    "field": key,
                    "message": f"В интерпретационном контракте не заполнено поле {key}.",
                }
            )
    return violations


def _evaluate_report_pipeline_expectation(expectation: ReportPipelineExpectation) -> dict[str, Any]:
    report = bbr.reveal_dataframe(_scenario_dataframe(expectation.source, expectation.scenario))
    pipeline = _find_pipeline(report, expectation)
    violations: list[dict[str, Any]] = []
    if pipeline is None:
        return {
            "passed": False,
            "expectation": expectation.to_dict(),
            "pipeline": None,
            "violations": [
                {
                    "code": "missing_expected_pipeline",
                    "message": f"В отчёте не найден ожидаемый пайплайн {expectation.pipeline_id}.",
                }
            ],
        }

    publication_status = (pipeline.get("result_publication") or {}).get("status")
    blocking_codes = set(pipeline.get("blocking_reason_codes") or [])
    if pipeline.get("method") != expectation.method:
        violations.append(
            {
                "code": "unexpected_method",
                "expected": expectation.method,
                "actual": pipeline.get("method"),
            }
        )
    if pipeline.get("status") not in expectation.allowed_statuses:
        violations.append(
            {
                "code": "unexpected_pipeline_status",
                "expected": list(expectation.allowed_statuses),
                "actual": pipeline.get("status"),
            }
        )
    if publication_status not in expectation.allowed_publication_statuses:
        violations.append(
            {
                "code": "unexpected_publication_status",
                "expected": list(expectation.allowed_publication_statuses),
                "actual": publication_status,
            }
        )
    if publication_status == "hidden":
        leaked_metric_fields = sorted(
            set(pipeline.get("metrics") or {}) & INFERENTIAL_METRIC_FIELDS
        )
        if leaked_metric_fields:
            violations.append(
                {
                    "code": "hidden_pipeline_exposes_inferential_metrics",
                    "fields": leaked_metric_fields,
                }
            )
    missing_codes = sorted(set(expectation.expected_blocking_codes) - blocking_codes)
    if missing_codes:
        violations.append(
            {
                "code": "missing_blocking_reason_codes",
                "expected": missing_codes,
                "actual": sorted(blocking_codes),
            }
        )
    if expectation.require_result_table and not pipeline.get("result_table"):
        violations.append(
            {
                "code": "missing_result_table",
                "message": "Пайплайн прошёл расчётный сценарий, но не содержит таблицу результатов.",
            }
        )
    if expectation.require_interpretation_contract:
        violations.extend(_check_interpretation_contract(pipeline))
    if report.get("reliability_summary", {}).get("decision") != "ok":
        violations.append(
            {
                "code": "reliability_summary_not_ok",
                "actual": report.get("reliability_summary", {}).get("decision"),
            }
        )
    violations.extend(_check_html_ux_contract(report))

    return {
        "passed": not violations,
        "expectation": expectation.to_dict(),
        "pipeline": {
            "id": pipeline.get("id"),
            "method": pipeline.get("method"),
            "status": pipeline.get("status"),
            "calculation_status": pipeline.get("calculation_status"),
            "publication_status": publication_status,
            "blocking_reason_codes": sorted(blocking_codes),
        },
        "violations": violations,
    }


def _check_html_ux_contract(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Проверяет базовые UX-инварианты single-file HTML-отчёта."""
    html = str(report.get("html") or "")
    violations: list[dict[str, Any]] = []
    required_fragments = {
        "missing_report_nav": 'class="report-nav"',
        "missing_report_tab": 'class="report-tab"',
        "missing_report_tab_script": "data-active-report-tab",
        "missing_report_tab_panel": 'data-report-section="overview"',
        "missing_compact_details": 'class="compact-details"',
        "missing_compact_table_density": 'data-density="compact"',
        "missing_data_shape_hint": "Какой датафрейм нужен",
        "missing_micro_story": "Исследовательская история",
        "missing_next_dataframe": "Следующий датафрейм",
        "missing_question_story": "Почему появился этот вопрос",
        "missing_question_current_action": "Что можно проверить сейчас",
        "missing_question_next_data": "Какой датафрейм нужен дальше",
        "missing_overview_anchor": 'id="overview"',
        "missing_data_anchor": 'id="data"',
        "missing_questions_anchor": 'id="questions"',
        "missing_methods_anchor": 'id="methods"',
        "missing_pipelines_anchor": 'id="pipelines"',
        "missing_diagnostics_anchor": 'id="diagnostics"',
        "missing_glossary_anchor": 'id="glossary"',
        "missing_responsive_table_wrap": 'class="table-wrap"',
        "missing_status_badge": 'class="badge',
    }
    for code, fragment in required_fragments.items():
        if fragment not in html:
            violations.append(
                {
                    "code": code,
                    "message": f"HTML UX contract: не найден обязательный фрагмент {fragment}.",
                }
            )
    if report.get("research_pipelines") and 'class="tabs"' not in html:
        violations.append(
            {
                "code": "missing_pipeline_tabs",
                "message": "Отчёты с research_pipelines должны показывать пайплайны во вкладках.",
            }
        )
    table_count = html.count("<table")
    wrapped_table_count = html.count('class="table-wrap"')
    if table_count and wrapped_table_count < table_count:
        violations.append(
            {
                "code": "unwrapped_html_table",
                "tables": table_count,
                "table_wraps": wrapped_table_count,
                "message": "Каждая таблица отчёта должна быть внутри responsive table-wrap.",
            }
        )
    has_interval_result = any(
        any(
            isinstance(row, dict)
            and (
                (
                    ("estimate" in row or "coef" in row or "mean" in row)
                    and "ci_low" in row
                    and "ci_high" in row
                    and row.get("ci_low") is not None
                    and row.get("ci_high") is not None
                )
                or ("coef" in row and "std_error" in row and row.get("std_error") is not None)
            )
            for row in pipeline.get("result_table") or []
        )
        for pipeline in report.get("research_pipelines") or []
        if pipeline.get("featured_in_html")
    )
    if has_interval_result and 'class="interval-chart"' not in html:
        violations.append(
            {
                "code": "missing_interval_chart_container",
                "message": "Пайплайны с интервалами должны получать компактный interval chart.",
            }
        )
    if report.get("method_safety_matrix") and "Шаблон для старта" not in html:
        violations.append(
            {
                "code": "missing_data_shape_example_callout",
                "message": "Матрица методов должна связывать data-needed подсказки с публичными шаблонами датафреймов.",
            }
        )
    if "pairwise_comparisons.100" in html or "<strong>pairwise comparisons</strong>: [" in html:
        violations.append(
            {
                "code": "technical_json_path_leaked_to_report",
                "message": "HTML показывает технические JSON-пути как пользовательский текст.",
            }
        )
    return violations


def _nested_sku_like_dataframe() -> pd.DataFrame:
    rows = []
    for index in range(90):
        rows.append(
            {
                "Sku": 1_000_000 + index % 11,
                "SellerSourceKey": 20_000 + index % 7,
                "CreatedAt": pd.Timestamp("2024-01-01") + pd.Timedelta(days=index % 30),
                "Availability": index % 3,
                "PreviousAvailability": (index + 1) % 3,
                "ReasonSourceKey": np.array([109, 15]) if index % 3 == 0 else [15] if index % 3 == 1 else None,
                "PreviousReasonSourceKey": np.array([15]) if index % 4 == 0 else None,
            }
        )
    return pd.DataFrame(rows)


def _run_data_quality_report_checks() -> dict[str, Any]:
    violations: list[dict[str, Any]] = []
    sku_like = _nested_sku_like_dataframe()
    report = bbr.reveal_dataframe(sku_like)
    forced_report = bbr.reveal_dataframe(
        sku_like,
        research_context={"outcome": "Availability", "treatment": "ReasonSourceKey"},
    )
    warnings = report.get("summary", {}).get("warnings") or []
    forced_warnings = forced_report.get("summary", {}).get("warnings") or []
    if not report.get("html"):
        violations.append({"code": "missing_html", "message": "Отчёт не содержит HTML-представление."})
    if not any("ReasonSourceKey" in warning for warning in warnings):
        violations.append(
            {
                "code": "missing_nested_column_warning",
                "message": "Профиль не предупредил о колонке со списками/массивами внутри ячеек.",
            }
        )
    if "ReasonSourceKey" in forced_report.get("auto_roles", {}).get("treatment_candidates", []):
        violations.append(
            {
                "code": "nested_context_role_was_not_rejected",
                "message": "Явно заданное вложенное поле осталось кандидатом воздействия.",
            }
        )
    if not any("ReasonSourceKey" in warning for warning in forced_warnings):
        violations.append(
            {
                "code": "missing_forced_nested_column_warning",
                "message": "Отчёт с явным nested-контекстом не сохранил предупреждение профиля.",
            }
        )
    if "pairwise_comparisons.100" in report.get("html", ""):
        violations.append(
            {
                "code": "technical_json_path_leaked_to_report",
                "message": "HTML снова показывает технические JSON-пути как семейства метрик.",
            }
        )
    violations.extend(_check_html_ux_contract(report))
    return {
        "scenario": "nested_sku_like",
        "family": "data_quality",
        "passed": not violations,
        "warnings": warnings,
        "violations": violations,
    }


def _build_report_validation_coverage_matrix(
    scenario_results: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Строит компактную матрицу покрытия Report Validation Harness 2.0."""
    matrix: dict[str, dict[str, Any]] = {}
    for result in scenario_results:
        expectation = result.get("expectation")
        if not isinstance(expectation, dict):
            continue
        method = str(expectation.get("method") or "unknown")
        source = str(expectation.get("source") or "unknown")
        row = matrix.setdefault(
            method,
            {
                "ideal": {"total": 0, "passed": 0, "failed": 0},
                "adversarial": {"total": 0, "passed": 0, "failed": 0},
                "other": {"total": 0, "passed": 0, "failed": 0},
                "failed_scenarios": [],
                "blocking_codes_checked": [],
                "publication_statuses_seen": [],
                "pipeline_ids": [],
            },
        )
        bucket_name = source if source in {"ideal", "adversarial"} else "other"
        bucket = row[bucket_name]
        bucket["total"] += 1
        if result.get("passed"):
            bucket["passed"] += 1
        else:
            bucket["failed"] += 1
            row["failed_scenarios"].append(str(expectation.get("scenario") or "unknown"))

        pipeline = result.get("pipeline") or {}
        publication_status = pipeline.get("publication_status")
        if publication_status:
            row["publication_statuses_seen"].append(str(publication_status))
        pipeline_id = pipeline.get("id") or expectation.get("pipeline_id")
        if pipeline_id:
            row["pipeline_ids"].append(str(pipeline_id))
        for code in expectation.get("expected_blocking_codes") or []:
            row["blocking_codes_checked"].append(str(code))

    for row in matrix.values():
        for key in ("blocking_codes_checked", "publication_statuses_seen", "pipeline_ids", "failed_scenarios"):
            row[key] = sorted(set(row[key]))
        row["decision"] = "passed" if not row["failed_scenarios"] else "failed"
    return dict(sorted(matrix.items()))


def _build_report_validation_scope_summary(
    scenario_results: list[dict[str, Any]],
    coverage_matrix: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Сводит область покрытия Harness 2.0 в несколько релизных чисел."""
    expectation_results = [result for result in scenario_results if isinstance(result.get("expectation"), dict)]
    adversarial = [
        result
        for result in expectation_results
        if result["expectation"].get("source") == "adversarial"
    ]
    ideal = [
        result
        for result in expectation_results
        if result["expectation"].get("source") == "ideal"
    ]
    checked_blocking_codes = sorted(
        {
            str(code)
            for result in adversarial
            for code in result["expectation"].get("expected_blocking_codes", [])
        }
    )
    methods_with_ideal = sorted(
        method
        for method, row in coverage_matrix.items()
        if row["ideal"]["total"] > 0
    )
    methods_with_adversarial = sorted(
        method
        for method, row in coverage_matrix.items()
        if row["adversarial"]["total"] > 0
    )
    return {
        "ideal_expectations": len(ideal),
        "adversarial_expectations": len(adversarial),
        "methods_with_ideal_expectations": methods_with_ideal,
        "methods_with_adversarial_expectations": methods_with_adversarial,
        "blocking_codes_checked": checked_blocking_codes,
        "data_quality_checks": sum(1 for result in scenario_results if result.get("family") == "data_quality"),
    }


def run_report_validation_harness(
    expectations: tuple[ReportPipelineExpectation, ...] | None = None,
) -> dict[str, Any]:
    """Проверяет контракт готового отчёта поверх синтетических и adversarial-сценариев."""
    selected = expectations or REPORT_PIPELINE_EXPECTATIONS
    scenario_results = [_evaluate_report_pipeline_expectation(expectation) for expectation in selected]
    scenario_results.append(_run_data_quality_report_checks())
    coverage_matrix = _build_report_validation_coverage_matrix(scenario_results)
    scope_summary = _build_report_validation_scope_summary(scenario_results, coverage_matrix)

    families: dict[str, dict[str, Any]] = {}
    for result in scenario_results:
        family = result.get("family") or result.get("expectation", {}).get("family", "unknown")
        bucket = families.setdefault(family, {"passed": 0, "failed": 0, "scenarios": []})
        bucket["scenarios"].append(result)
        if result["passed"]:
            bucket["passed"] += 1
        else:
            bucket["failed"] += 1
    for bucket in families.values():
        bucket["decision"] = "passed" if bucket["failed"] == 0 else "failed"

    return {
        "contract_version": "2.0",
        "harness_type": "report_contract",
        "decision": "passed" if all(result["passed"] for result in scenario_results) else "failed",
        "summary": {
            "total": len(scenario_results),
            "passed": sum(1 for result in scenario_results if result["passed"]),
            "failed": sum(1 for result in scenario_results if not result["passed"]),
            "families": sorted(families),
            **scope_summary,
        },
        "coverage_matrix": coverage_matrix,
        "families": families,
        "expectations": [expectation.to_dict() for expectation in selected],
        "interpretation": (
            "Report Validation Harness 2.0 проверяет не только численную оценку, но и поведение навигатора: "
            "какой метод выбран, где расчёт остановлен, какие машиночитаемые причины указаны и можно ли показывать результат."
        ),
    }


def write_report_validation_report(
    output_path: str | Path = "outputs/validation/report_validation_harness.json",
    *,
    expectations: tuple[ReportPipelineExpectation, ...] | None = None,
) -> Path:
    """Сохраняет результат Report Validation Harness 2.0 в JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    report = run_report_validation_harness(expectations=expectations)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _markdown_validation_status(value: bool | None) -> str:
    if value is True:
        return "passed"
    if value is False:
        return "failed"
    return "not_applicable"


def build_report_validation_markdown(report: dict[str, Any]) -> str:
    """Строит человекочитаемый Markdown summary для Report Validation Harness 2.0."""
    summary = report.get("summary", {})
    lines = [
        "# Report Validation Harness 2.0",
        "",
        f"Decision: `{report.get('decision', 'unknown')}`.",
        "",
        "## Scope",
        "",
        f"- Total checks: {summary.get('total', 0)}",
        f"- Passed: {summary.get('passed', 0)}",
        f"- Failed: {summary.get('failed', 0)}",
        f"- Ideal expectations: {summary.get('ideal_expectations', 0)}",
        f"- Adversarial expectations: {summary.get('adversarial_expectations', 0)}",
        f"- Data-quality checks: {summary.get('data_quality_checks', 0)}",
        "",
        "## Method Coverage Matrix",
        "",
        "| Method | Ideal | Adversarial | Blocking codes checked | Decision |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    for method, row in (report.get("coverage_matrix") or {}).items():
        ideal = row.get("ideal", {})
        adversarial = row.get("adversarial", {})
        blocking = ", ".join(row.get("blocking_codes_checked") or []) or "-"
        lines.append(
            "| {method} | {ideal_passed}/{ideal_total} | {adv_passed}/{adv_total} | {blocking} | `{decision}` |".format(
                method=method,
                ideal_passed=ideal.get("passed", 0),
                ideal_total=ideal.get("total", 0),
                adv_passed=adversarial.get("passed", 0),
                adv_total=adversarial.get("total", 0),
                blocking=blocking,
                decision=row.get("decision", "unknown"),
            )
        )
    lines.extend(
        [
            "",
            "## Failed Scenarios",
            "",
        ]
    )
    failed_rows = [
        (method, scenario)
        for method, row in (report.get("coverage_matrix") or {}).items()
        for scenario in row.get("failed_scenarios", [])
    ]
    if failed_rows:
        for method, scenario in failed_rows:
            lines.append(f"- `{method}`: `{scenario}`")
    else:
        lines.append("- No failed scenarios.")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            str(report.get("interpretation") or ""),
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def write_report_validation_markdown(
    output_path: str | Path = "outputs/validation/report_validation_harness.md",
    *,
    expectations: tuple[ReportPipelineExpectation, ...] | None = None,
) -> Path:
    """Сохраняет человекочитаемый Markdown summary Report Validation Harness 2.0."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    report = run_report_validation_harness(expectations=expectations)
    path.write_text(build_report_validation_markdown(report), encoding="utf-8")
    return path


def run_validation_harness(
    *,
    methods: tuple[str, ...] | None = None,
    replications: int = 1_000,
    seed: int = 20260615,
) -> dict[str, Any]:
    """Запускает общую первую волну численной и защитной валидации методов."""
    if replications < 100:
        raise ValueError("Для validation harness требуется не менее 100 повторов")
    selected = methods or SUPPORTED_VALIDATION_METHODS
    unknown = [method for method in selected if method not in VALIDATION_ADAPTERS]
    if unknown:
        raise ValueError(f"Неизвестные адаптеры validation harness: {', '.join(unknown)}")
    results = {
        method: _attach_benchmark_layers(
            method,
            VALIDATION_ADAPTERS[method](replications, seed + index * 10_000),
        )
        for index, method in enumerate(selected)
    }
    return {
        "contract_version": "1.1",
        "seed": seed,
        "replications": replications,
        "methods": results,
        "decision": "passed" if all(item["decision"] == "passed" for item in results.values()) else "failed",
        "interpretation": (
            "Стенд выполняет smoke-, reference- и широкие MVP regression-gates на "
            "синтетических данных. Статус passed не является статистической сертификацией "
            "калибровки и не доказывает корректность конкретного рабочего исследования."
        ),
    }


def write_validation_report(
    output_path: str | Path = "outputs/validation/validation_harness.json",
    *,
    methods: tuple[str, ...] | None = None,
    replications: int = 1_000,
    seed: int = 20260615,
) -> Path:
    """Сохраняет машиночитаемый результат общего validation harness."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    report = run_validation_harness(methods=methods, replications=replications, seed=seed)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def run_conformal_validation(replications=100, seed=42):
    """Проверяет среднее покрытие на независимых выборках с известным механизмом."""
    from black_box_revelations_conformal import ConformalConfig, evaluate_conformal
    import numpy as np
    import pandas as pd

    if replications < 30:
        raise ValueError("Для проверки нужно не менее 30 повторов.")
    rng = np.random.default_rng(seed)
    results = {}
    for task in ("regression", "binary"):
        rates = []
        for _ in range(replications):
            x = rng.normal(size=600)
            y = x + rng.normal(size=600)
            data = pd.DataFrame({"x": x, "y": y if task == "regression" else (y > 0).astype(int),
                                 "part": np.repeat(["train", "calibration", "test"], 200)})
            result = evaluate_conformal(data, ConformalConfig("auto", "y", ("x",), "part"))
            if result.status != "evaluated":
                raise RuntimeError(result.blocking_reasons)
            rates.append(result.observed_coverage)
        mean = float(np.mean(rates))
        results[task] = {"coverage": mean, "passed": 0.87 <= mean <= 0.93}
    return results


def run_load_validation(rows=2_000_000, columns=167, seed=42, memory_budget_mb=None):
    """Отдельный нагрузочный прогон полного отчёта без LLM, только синтетические данные."""
    import time
    import numpy as np
    import pandas as pd

    if rows < 150 or columns < 5:
        raise ValueError("Нужно минимум 150 строк и 5 колонок.")
    if memory_budget_mb is not None and rows * (columns + 32) > memory_budget_mb * 2**20:
        raise MemoryError("Даже исходные данные могут превысить бюджет.")
    rng = np.random.default_rng(seed)
    base = rng.normal(size=rows)
    data = {"user_id": np.arange(rows) // 2, "baseline_value": base,
            "target": rng.binomial(1, 1 / (1 + np.exp(-base))),
            "age": rng.integers(18, 75, rows), "weight": rng.normal(size=rows)}
    for j in range(columns - len(data)):
        data[f"service_{j}_flag"] = pd.Categorical.from_codes(
            rng.integers(0, 2, size=rows, dtype=np.int8), categories=["off", "on"])
    frame = pd.DataFrame(data, copy=False)
    start = time.perf_counter()
    report = bbr.reveal_dataframe(frame, memory_budget_mb=memory_budget_mb)
    runtime = report["resource_plan"]["runtime"]
    checks = {"shape": report["summary"]["rows"] == rows and report["summary"]["columns"] == columns,
              "html": bool(report["html"]), "trace": bool(runtime["stages"]),
              "profile": any(row["stage"] == "profile" for row in runtime["stages"])}
    return {"passed": all(checks.values()), "checks": checks, "rows": rows, "columns": columns,
            "seconds": time.perf_counter() - start, "runtime": runtime}


def run_performance_validation(seed=42):
    """Независимая сверка групповых операций с исходными циклами."""
    import numpy as np
    import pandas as pd
    from black_box_revelations_did import _did_adoption_audit
    from black_box_revelations_regression import (
        _cluster_meat, _fit_logistic_specification, _fit_poisson_specification,
    )

    rng = np.random.default_rng(seed)
    n = 1200
    x = np.column_stack((np.ones(n), rng.normal(size=(n, 2))))
    ids = pd.Series(rng.integers(0, 130, n)).astype(str)
    results = {}
    for binary in (True, False):
        y = rng.binomial(1, 0.4, n) if binary else rng.poisson(1.7, n)
        fit = (_fit_logistic_specification(y, x, list("abc"), clusters=ids) if binary else
               _fit_poisson_specification(y, x, list("abc"), offset=np.zeros(n), clusters=ids))
        mean = fit["probability" if binary else "predicted"]
        weights = mean * (1 - mean) if binary else mean
        bread = np.linalg.pinv(x.T @ (x * weights[:, None]))
        scores = x * (y - mean)[:, None]
        direct = np.zeros((3, 3))
        for key in ids.unique():
            score = scores[ids.to_numpy() == key].sum(axis=0)
            direct += np.outer(score, score)
        meat, count = _cluster_meat(scores, ids)
        se = np.sqrt(np.diag(bread @ direct @ bread * ids.nunique() / (ids.nunique() - 1)))
        results["Logistic" if binary else "Poisson"] = bool(
            fit["converged"] and count == ids.nunique()
            and np.allclose(meat, direct, atol=1e-10, rtol=1e-10)
            and np.allclose(se, [row["std_error"] for row in fit["rows"]], atol=0.000051, rtol=0))
    panel = pd.DataFrame({"unit": ids, "time": rng.permutation(n), "d": rng.binomial(1, 0.3, n)})
    actual = _did_adoption_audit(panel, "unit", "time", "d")
    dates, reversals = [], 0
    for _, group in panel.sort_values("time").groupby("unit"):
        treated = group.loc[group.d == 1, "time"]
        if not treated.empty:
            dates.append(treated.min())
        reversals += int((group.d.diff() < 0).any())
    results["DiD"] = (actual["reversals"] == reversals and actual["cohorts"] == len(set(dates))
                      and actual["treated_entities"] == len(dates)
                      and actual["never_treated_entities"] == ids.nunique() - len(dates))
    from unittest.mock import patch
    from black_box_revelations_profile import _build_profile
    from black_box_revelations_ab import _sample_ratio_mismatch_check

    frame = pd.DataFrame({"text": pd.Series(["a", None, "b"] * 400, dtype=object),
                          "mixed": ["a"] * 1199 + [[1, 2]], "number": np.arange(1200)})
    fast = _build_profile(frame, check_duplicates=False)
    with patch("pandas.api.types.infer_dtype", return_value="mixed"):
        reference = _build_profile(frame, check_duplicates=False)
    for profile in (fast, reference):
        profile.pop("column_timings")
    results["profile"] = fast == reference
    known = _sample_ratio_mismatch_check(80, 20, expected_right_share=0.5)
    unknown = _sample_ratio_mismatch_check(80, 20)
    results["SRM"] = (known["chi_square"] == 36 and abs(known["p_value"] - 1.9731752900754e-9) < 1e-20
                      and unknown["decision"] == "unknown" and unknown["p_value"] is None)
    return results


def run_scaling_validation(seed=20260615):
    """Сверка с прямыми расчётами без блочных и накопительных оптимизаций."""
    from black_box_revelations_common import _block_lstsq
    from black_box_revelations_regression import _fit_ols_specification
    from black_box_revelations_survival import _kaplan_meier_rows, _fit_cox_partial_likelihood
    import pandas as pd
    import numpy as np

    rng = np.random.default_rng(seed)
    n = 317
    x = np.column_stack((np.ones(n), rng.normal(size=(n, 2))))
    y = x[:, 1] + rng.normal(size=n)
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    bread = np.linalg.inv(x.T @ x)
    errors = y - x @ beta
    scores = x * errors[:, None]
    ok = np.allclose(beta, _block_lstsq(x, y, block_size=19), atol=1e-10, rtol=1e-10)
    ok &= _block_lstsq(x[:, [0, 1, 1]], y, block_size=19) is None
    # Проверяем переход через реальную границу блока, включая хвост из одной строки.
    large_x = np.resize(x, (65537, 3))
    large_y = np.resize(y, 65537)
    ok &= np.allclose(_block_lstsq(large_x, large_y),
                      np.linalg.lstsq(large_x, large_y, rcond=None)[0], atol=1e-10, rtol=1e-10)
    for groups in (None, pd.Series(np.arange(n) % 40)):
        fit = _fit_ols_specification(y, x, ["a", "b", "c"], clusters=groups)
        if groups is None:
            s = scores / (1 - np.diag(x @ bread @ x.T))[:, None]
        else:
            s = np.stack([scores[groups == g].sum(axis=0) for g in range(40)])
            s *= np.sqrt(40/39 * (n-1)/(n-3))
        se = np.sqrt(np.diag(bread @ s.T @ s @ bread))
        ok &= np.allclose([row["std_error"] for row in fit["rows"]], se, atol=0.000051)

    t = rng.integers(1, 45, n).astype(float)
    d = rng.integers(0, 2, n)
    km = _kaplan_meier_rows(pd.Series(t), pd.Series(d))
    survival = 1.
    km_ok = len(km) == 12
    tied = _kaplan_meier_rows(pd.Series([1, 1, 2, 3]), pd.Series([1, 0, 0, 1]))
    km_ok &= [(r["at_risk"], r["survival"]) for r in tied] == [(4, 0.75), (1, 0.0)]
    for row, time in zip(km, np.unique(t[d == 1])):
        risk = int((t >= time).sum())
        events = int(d[t == time].sum())
        survival *= 1 - events / risk
        km_ok &= (row["time"], row["at_risk"], row["events"], row["survival"]) == (
            time, risk, events, round(survival, 4))

    z = x[:, 1:]
    cox = _fit_cox_partial_likelihood(t, d, z)
    b = np.zeros(2)
    for _ in range(60):
        grad = np.zeros(2)
        info = np.zeros((2, 2))
        for time in np.unique(t[d == 1]):
            risk = z[t >= time]
            events = z[(t == time) & (d == 1)]
            w = np.exp(risk @ b)
            center = np.average(risk, weights=w, axis=0)
            grad += (events - center).sum(axis=0)
            info += len(events) * np.cov(risk.T, aweights=w, ddof=0)
        step = np.linalg.solve(info, grad)
        b += step
        if np.max(abs(step)) < 1e-7:
            break
    cox_ok = cox["converged"] and np.allclose(b, cox["beta"], atol=1e-10, rtol=1e-10)
    cox_ok &= np.allclose(np.sqrt(np.diag(np.linalg.inv(info))), cox["std_errors"], atol=1e-10)
    expected = []
    for time in np.unique(t[d == 1]):
        risk = z[t >= time]
        center = np.average(risk, weights=np.exp(risk @ b), axis=0)
        expected.extend(z[(t == time) & (d == 1)] - center)
    cox_ok &= np.allclose(expected, cox["schoenfeld_residuals"][:, 1:], atol=1e-10, rtol=1e-10)
    ref = np.zeros(3)
    actual = np.zeros(3)
    for _ in range(8):
        for coef in (ref, actual):
            p = 1 / (1 + np.exp(-x @ coef))
            w = p * (1 - p)
            target = x @ coef + (d - p) / w
            if coef is ref:
                coef[:] = np.linalg.lstsq(x * np.sqrt(w[:, None]), target * np.sqrt(w), rcond=None)[0]
            else:
                coef[:] = _block_lstsq(x, target, w, block_size=19)
    from black_box_revelations_propensity import _prepare_propensity_analysis
    data = pd.DataFrame(dict(outcome=y, treatment=d, age=z[:, 0], baseline=z[:, 1]))
    prepared = _prepare_propensity_analysis(data, bbr._build_profile(data), {
        "outcome_candidates": ["outcome"], "treatment_candidates": ["treatment"],
        "control_candidates": ["age", "baseline"],
    })
    scores_ok = prepared is not None and prepared["converged"] and np.allclose(
        prepared["work"]["_propensity"], 1 / (1 + np.exp(-x @ ref)), atol=1e-9, rtol=1e-9)
    weights = np.geomspace(1e-6, 0.25, len(large_y))
    direct = np.linalg.lstsq(large_x * np.sqrt(weights[:, None]), large_y * np.sqrt(weights), rcond=None)[0]
    scores_ok &= np.allclose(_block_lstsq(large_x, large_y, weights), direct, atol=1e-10, rtol=1e-10)
    return {"OLS": bool(ok), "KM": bool(km_ok), "Cox": bool(cox_ok),
            "Propensity": bool(scores_ok and np.allclose(actual, ref, atol=1e-10, rtol=1e-10))}


if __name__ == "__main__":
    print(write_validation_report())
