"""Воспроизводимый стенд статистической валидации эталонной A/B-ветки."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import black_box_revelations as bbr
from black_box_revelations_stats import (
    student_t_cdf,
    student_t_ppf,
    two_group_difference,
    wilson_interval,
)


def _case_summary(
    *,
    rejected: int,
    covered: int,
    replications: int,
    effect: float,
    null_case: bool,
    estimates: list[float],
) -> dict[str, Any]:
    rejection_rate = rejected / replications
    coverage = covered / replications
    mean_estimate = float(np.mean(estimates))
    bias = mean_estimate - effect
    type_i_error_passed = 0.015 <= rejection_rate <= 0.085 if null_case else None
    coverage_passed = 0.90 <= coverage <= 0.99
    return {
        "replications": replications,
        "true_effect": effect,
        "mean_estimate": round(mean_estimate, 6),
        "bias": round(bias, 6),
        "rejection_rate": round(rejection_rate, 4),
        "interval_coverage": round(coverage, 4),
        "type_i_error_passed": type_i_error_passed,
        "coverage_passed": coverage_passed,
    }


def _simulate_binary(
    *,
    generator: np.random.Generator,
    replications: int,
    group_size: int,
    left_rate: float,
    effect: float,
) -> dict[str, Any]:
    rejected = 0
    covered = 0
    estimates: list[float] = []
    right_rate = left_rate + effect
    for _ in range(replications):
        left = pd.Series(generator.binomial(1, left_rate, group_size))
        right = pd.Series(generator.binomial(1, right_rate, group_size))
        result = two_group_difference(left, right)
        estimates.append(float(result["difference"]))
        rejected += int(float(result["p_value"]) < 0.05)
        covered += int(float(result["ci_low"]) <= effect <= float(result["ci_high"]))
    return _case_summary(
        rejected=rejected,
        covered=covered,
        replications=replications,
        effect=effect,
        null_case=effect == 0,
        estimates=estimates,
    )


def _simulate_continuous(
    *,
    generator: np.random.Generator,
    replications: int,
    group_size: int,
    effect: float,
) -> dict[str, Any]:
    rejected = 0
    covered = 0
    estimates: list[float] = []
    for _ in range(replications):
        left = pd.Series(generator.normal(0, 1.0, group_size))
        right = pd.Series(generator.normal(effect, 1.5, group_size))
        result = two_group_difference(left, right)
        estimates.append(float(result["difference"]))
        rejected += int(float(result["p_value"]) < 0.05)
        covered += int(float(result["ci_low"]) <= effect <= float(result["ci_high"]))
    return _case_summary(
        rejected=rejected,
        covered=covered,
        replications=replications,
        effect=effect,
        null_case=effect == 0,
        estimates=estimates,
    )


def run_ab_validation_suite(
    *,
    replications: int = 2_000,
    seed: int = 20260615,
) -> dict[str, Any]:
    """Проверяет ошибку первого рода, мощность и покрытие A/B-интервалов."""
    if replications < 100:
        raise ValueError("Для Monte Carlo-валидации требуется не менее 100 повторов")
    generator = np.random.default_rng(seed)
    binary_null = _simulate_binary(
        generator=generator,
        replications=replications,
        group_size=300,
        left_rate=0.25,
        effect=0.0,
    )
    binary_effect = _simulate_binary(
        generator=generator,
        replications=replications,
        group_size=300,
        left_rate=0.25,
        effect=0.08,
    )
    continuous_null = _simulate_continuous(
        generator=generator,
        replications=replications,
        group_size=150,
        effect=0.0,
    )
    continuous_effect = _simulate_continuous(
        generator=generator,
        replications=replications,
        group_size=150,
        effect=0.35,
    )
    binary_effect["power_exceeds_type_i_error"] = (
        binary_effect["rejection_rate"] > binary_null["rejection_rate"] + 0.40
    )
    continuous_effect["power_exceeds_type_i_error"] = (
        continuous_effect["rejection_rate"] > continuous_null["rejection_rate"] + 0.40
    )
    cases = [binary_null, binary_effect, continuous_null, continuous_effect]
    decision = "passed" if all(
        case["coverage_passed"]
        and case.get("type_i_error_passed", True) is not False
        and case.get("power_exceeds_type_i_error", True)
        for case in cases
    ) else "failed"
    return {
        "decision": decision,
        "seed": seed,
        "binary_null": binary_null,
        "binary_effect": binary_effect,
        "continuous_null": continuous_null,
        "continuous_effect": continuous_effect,
        "interpretation": (
            "Стенд проверяет частотные свойства оценивателя на синтетических данных; "
            "он не доказывает корректность конкретного рабочего эксперимента."
        ),
    }


def run_ab_sequential_validation(
    *,
    replications: int = 5_000,
    seed: int = 20260615,
) -> dict[str, Any]:
    """Проверяет семейную ошибку консервативных sequential-границ при peeking."""
    if replications < 100:
        raise ValueError("Для sequential Monte Carlo требуется не менее 100 повторов")
    generator = np.random.default_rng(seed)
    results = {}
    for method in ("obrien_fleming", "pocock"):
        audit = bbr._build_ab_sequential_audit(
            {
                "analysis_mode": "confirmatory",
                "analysis_looks": 4,
                "sequential_method": method,
                "alpha": 0.05,
                "observed_information_fractions": [0.25, 0.5, 0.75, 1.0],
                "observed_p_values": [1.0, 1.0, 1.0, 1.0],
            }
        )
        boundaries = [float(row["nominal_p_boundary"]) for row in audit["alpha_spending_schedule"]]
        rejected = 0
        for _ in range(replications):
            outcomes = generator.normal(0, 1, 800)
            crossed = False
            for look, boundary in enumerate(boundaries, start=1):
                observed = outcomes[: look * 200]
                z_value = float(observed.mean()) / (float(observed.std(ddof=1)) / math.sqrt(len(observed)))
                p_value = math.erfc(abs(z_value) / math.sqrt(2))
                crossed = crossed or p_value <= boundary
            rejected += int(crossed)
        rate = rejected / replications
        results[method] = {
            "replications": replications,
            "familywise_error_rate": round(rate, 4),
            "passed": rate <= 0.07,
            "boundaries": boundaries,
        }
    return {
        "decision": "passed" if all(result["passed"] for result in results.values()) else "failed",
        "seed": seed,
        **results,
    }


def run_ab_reference_parity() -> dict[str, Any]:
    """Сверяет низкоуровневую математику с опубликованными контрольными значениями."""
    checks = [
        {
            "name": "t-квантиль 0.975 при df=10",
            "actual": student_t_ppf(0.975, 10),
            "reference": 2.2281388519649385,
        },
        {
            "name": "CDF t=2 при df=10",
            "actual": student_t_cdf(2.0, 10),
            "reference": 0.9633059826146297,
        },
        {
            "name": "нижняя граница Wilson для 50 из 100",
            "actual": wilson_interval(50, 100)[0],
            "reference": 0.4038315303659957,
        },
        {
            "name": "верхняя граница Wilson для 50 из 100",
            "actual": wilson_interval(50, 100)[1],
            "reference": 0.5961684696340044,
        },
    ]
    binary = two_group_difference(
        pd.Series([1] * 30 + [0] * 70),
        pd.Series([1] * 50 + [0] * 50),
    )
    continuous = two_group_difference(
        pd.Series([1.0, 2.0, 3.0, 4.0, 5.0]),
        pd.Series([2.0, 4.0, 6.0, 8.0, 10.0]),
    )
    checks.extend(
        [
            {
                "name": "нижняя граница Newcombe для 30/100 и 50/100",
                "actual": binary["ci_low"],
                "reference": 0.06422327745160028,
            },
            {
                "name": "верхняя граница Newcombe для 30/100 и 50/100",
                "actual": binary["ci_high"],
                "reference": 0.32576829087642145,
            },
            {
                "name": "df Уэлча для контрольного примера",
                "actual": continuous["degrees_of_freedom"],
                "reference": 5.882352941176471,
            },
            {
                "name": "p-value Уэлча для контрольного примера",
                "actual": continuous["p_value"],
                "reference": 0.10753119493062718,
            },
        ]
    )
    for check in checks:
        check["absolute_error"] = abs(float(check["actual"]) - float(check["reference"]))
    maximum = max(float(check["absolute_error"]) for check in checks)
    return {
        "decision": "passed" if maximum < 1e-6 else "failed",
        "reference": "опубликованные контрольные значения распределения Стьюдента и Wilson",
        "max_absolute_error": maximum,
        "checks": checks,
    }


def write_ab_validation_report(
    output_path: str | Path = "outputs/validation/ab_validation.json",
    *,
    replications: int = 2_000,
    seed: int = 20260615,
) -> Path:
    """Сохраняет воспроизводимый артефакт эталонной A/B-валидации."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "reference_parity": run_ab_reference_parity(),
        "monte_carlo": run_ab_validation_suite(replications=replications, seed=seed),
        "sequential_monte_carlo": run_ab_sequential_validation(
            replications=replications,
            seed=seed,
        ),
    }
    report["decision"] = (
        "passed"
        if report["reference_parity"]["decision"] == "passed"
        and report["monte_carlo"]["decision"] == "passed"
        and report["sequential_monte_carlo"]["decision"] == "passed"
        else "failed"
    )
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


if __name__ == "__main__":
    print(write_ab_validation_report())
