"""Каталог методов и публичные контракты уровня поддержки.

Этот модуль является единым источником правды для:
- фактического уровня расчетной поддержки метода;
- ссылок на внешние библиотеки и документацию;
- публичного `method_support_registry`;
- канонизации названий методов.

Он не строит исследовательские пайплайны и не решает, можно ли публиковать
конкретный результат. Эти решения остаются в method builders и governance.
"""

from __future__ import annotations

import re

from black_box_revelations_contracts import MethodSupportContract


CALCULATION_SUPPORT = {
    "Descriptive EDA": "full",
    "Correlation Screening": "full",
    "OLS": "full",
    "Logistic Regression": "full",
    "Poisson Regression": "full",
    "Confidence Intervals": "partial",
    "A/B Test": "partial",
    "Difference in Differences": "partial",
    "TWFE": "recognized_only",
    "Propensity Score Matching": "partial",
    "IPTW": "partial",
    "Doubly Robust Estimator": "partial",
    "Double Machine Learning": "partial",
    "Causal Impact": "recognized_only",
    "Interrupted Time Series": "partial",
    "Synthetic Control": "partial",
    "Instrumental Variables": "partial",
    "Regression Discontinuity": "partial",
    "Kaplan-Meier": "full",
    "Cox Proportional Hazards": "full",
}


METHOD_LIBRARY_LINKS = {
    "OLS": [
        ("statsmodels OLS", "https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLS.html"),
    ],
    "Logistic Regression": [
        ("statsmodels Logit", "https://www.statsmodels.org/stable/generated/statsmodels.discrete.discrete_model.Logit.html"),
    ],
    "Poisson Regression": [
        ("statsmodels Poisson", "https://www.statsmodels.org/stable/generated/statsmodels.discrete.discrete_model.Poisson.html"),
    ],
    "Correlation Screening": [
        ("pandas corr", "https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.corr.html"),
    ],
    "Confidence Intervals": [
        ("statsmodels", "https://www.statsmodels.org/stable/index.html"),
    ],
    "Difference in Differences": [
        ("CausalPy DiD", "https://causalpy.readthedocs.io/en/latest/api/generated/causalpy.experiments.diff_in_diff.DifferenceInDifferences.html"),
    ],
    "TWFE": [
        ("statsmodels formula", "https://www.statsmodels.org/stable/example_formulas.html"),
    ],
    "Propensity Score Matching": [
        ("DoWhy", "https://www.pywhy.org/dowhy/"),
    ],
    "IPTW": [
        ("DoWhy", "https://www.pywhy.org/dowhy/"),
    ],
    "Doubly Robust Estimator": [
        ("DoWhy", "https://www.pywhy.org/dowhy/"),
    ],
    "Double Machine Learning": [
        ("EconML DML", "https://econml.azurewebsites.net/spec/estimation/dml.html"),
    ],
    "Causal Impact": [
        ("CausalPy", "https://causalpy.readthedocs.io/en/latest/"),
    ],
    "Interrupted Time Series": [
        ("CausalPy", "https://causalpy.readthedocs.io/en/latest/"),
    ],
    "Synthetic Control": [
        ("CausalPy", "https://causalpy.readthedocs.io/en/latest/"),
    ],
    "Kaplan-Meier": [
        ("lifelines Kaplan-Meier", "https://lifelines.readthedocs.io/en/stable/Quickstart.html"),
    ],
    "Cox Proportional Hazards": [
        ("lifelines CoxPHFitter", "https://lifelines.readthedocs.io/en/latest/fitters/regression/CoxPHFitter.html"),
    ],
    "A/B Test": [
        ("statsmodels", "https://www.statsmodels.org/stable/index.html"),
    ],
}


def canonical_method_name(method: str) -> str:
    """Возвращает каноническое имя метода с учетом распространенных alias-ов."""
    text = method.lower()
    if "a/b" in text or "ab test" in text:
        return "A/B Test"
    if "logistic" in text or "логист" in text:
        return "Logistic Regression"
    if "poisson" in text:
        return "Poisson Regression"
    if "propensity" in text or "psm" in text:
        return "Propensity Score Matching"
    if "iptw" in text:
        return "IPTW"
    if "difference in differences" in text or re.search(r"\bdid\b", text):
        return "Difference in Differences"
    if "twfe" in text:
        return "TWFE"
    if "double machine learning" in text or re.search(r"\bdml\b", text):
        return "Double Machine Learning"
    if "cox" in text:
        return "Cox Proportional Hazards"
    if "kaplan" in text:
        return "Kaplan-Meier"
    if (
        "linear regression" in text
        or "линейн" in text
        or "multivariate regression" in text
        or "множественн" in text
        or text == "ols"
    ):
        return "OLS"
    return method


def method_support_contract(
    method: str,
    *,
    calculation_support_override: str | None = None,
) -> dict[str, str]:
    """Возвращает публичный контракт уровня поддержки метода."""
    calculation_support = calculation_support_override or CALCULATION_SUPPORT.get(method, "recognized_only")
    support_level = (
        "navigation_only"
        if calculation_support == "recognized_only"
        else "strict_candidate"
        if method == "A/B Test"
        else "mvp_estimator"
    )
    links = METHOD_LIBRARY_LINKS.get(method) or []
    reference_implementation = (
        links[0][1]
        if links
        else "внутренняя MVP-реализация; требуется внешняя сверка"
    )
    sampling_policy = (
        "deterministic_capped_sample_for_large_inference"
        if method in {"Logistic Regression", "Poisson Regression"}
        else "full_supported_dataset_or_method_specific_stop"
    )
    return MethodSupportContract(
        method=method,
        support_level=support_level,
        calculation_support=calculation_support,
        sampling_policy=sampling_policy,
        reference_implementation=reference_implementation,
        certification_note=(
            "Строгая сертификация пока не заявлена: результат проходит внутренние "
            "диагностики и публикационный контракт, но требует предметной проверки."
        ),
    ).to_dict()


def build_method_support_registry() -> list[dict[str, str]]:
    """Строит единый публичный реестр поддерживаемых возможностей."""
    return [method_support_contract(method) for method in CALCULATION_SUPPORT]


def methods_from_safety_matrix(matrix: list[dict[str, object]]) -> list[dict[str, str]]:
    """Строит публичный каталог методов из авторитетной safety matrix."""
    return [
        {
            "method": str(item["method"]),
            "status": "blocked" if item.get("decision") == "blocked" else "possible",
            "safety_decision": str(item.get("decision", "draft")),
            "reason": str(item.get("why", "")),
            "calculation_support": str(item.get("calculation_support", "recognized_only")),
        }
        for item in matrix
    ]


def attach_method_contracts_to_pipelines(
    pipelines: list[dict[str, object]],
    contracts: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Прикрепляет method_contract к расчетным пайплайнам по каноническому имени метода."""
    contracts_by_method = {
        canonical_method_name(str(contract["method"])): contract
        for contract in contracts
    }
    return [
        {
            **pipeline,
            "method_contract": contracts_by_method.get(
                canonical_method_name(str(pipeline.get("method", ""))),
                {},
            ),
        }
        for pipeline in pipelines
    ]


def attach_method_contracts_to_safety_matrix(
    matrix: list[dict[str, object]],
    contracts: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Прикрепляет method_contract к строкам матрицы безопасности."""
    contracts_by_method = {str(contract["method"]): contract for contract in contracts}
    return [
        {
            **item,
            "method_contract": contracts_by_method.get(str(item["method"]), {}),
        }
        for item in matrix
    ]
