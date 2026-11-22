"""Низкоуровневые статистические расчеты для Black Box Revelations.

Модуль не знает ничего о датафрейм-профиле, LLM, HTML-отчете или причинных
пайплайнах. Его задача - быть маленьким проверяемым toolkit'ом для базовой
математики, которую потом используют A/B, confidence intervals и validation
stand.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any

import pandas as pd


def _load_scipy_stats_backend() -> Any | None:
    """Пробует подключить SciPy для распределений; отсутствие SciPy не является ошибкой."""
    try:
        from scipy import stats as scipy_stats
    except Exception:
        return None
    return scipy_stats


SCIPY_STATS_BACKEND = _load_scipy_stats_backend()


def stats_backend_policy() -> dict[str, Any]:
    """Описывает, какой backend используется для квантилей и p-value."""
    return {
        "preferred_backend": "scipy.stats",
        "active_backend": "scipy.stats" if SCIPY_STATS_BACKEND is not None else "zero_dependency_fallback",
        "fallback_backend": "regularized incomplete beta + binary search",
        "policy": (
            "Если SciPy доступен, используем scipy.stats для t-CDF и t-PPF. "
            "Если SciPy не установлен, включается проверенный zero-dependency fallback."
        ),
    }


def holm_adjustment(p_values: list[float]) -> list[float]:
    """Возвращает Holm-скорректированные p-value в исходном порядке."""
    count = len(p_values)
    if not count:
        return []
    order = sorted(range(count), key=lambda index: p_values[index])
    adjusted = [1.0] * count
    running = 0.0
    for rank_index, original_index in enumerate(order):
        running = max(running, float(p_values[original_index]) * (count - rank_index))
        adjusted[original_index] = min(max(running, float(p_values[original_index])), 1.0)
    return adjusted


def two_group_difference(
    left: pd.Series,
    right: pd.Series,
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Считает разницу двух групп, доверительный интервал и p-value.

    Для бинарных 0/1-метрик используется z-тест двух долей и Newcombe-интервал
    на базе Wilson. Для непрерывных метрик используется t-тест Уэлча.
    """
    if not 0 < float(alpha) < 1:
        raise ValueError("alpha должен находиться между 0 и 1")
    confidence_level = 1.0 - float(alpha)
    left_mean = float(left.mean())
    right_mean = float(right.mean())
    difference = right_mean - left_mean
    unique = set(pd.concat([left, right]).dropna().astype(float).unique().tolist())
    if unique <= {0.0, 1.0}:
        ci_low, ci_high = newcombe_difference_interval(
            int(left.sum()),
            len(left),
            int(right.sum()),
            len(right),
            z_value=NormalDist().inv_cdf(1 - alpha / 2),
        )
        pooled = (float(left.sum()) + float(right.sum())) / (len(left) + len(right))
        se_null = math.sqrt(max(pooled * (1 - pooled) * (1 / len(left) + 1 / len(right)), 0.0))
        z_value = 0.0 if se_null == 0 else difference / se_null
        pooled_std = math.sqrt(max(pooled * (1 - pooled), 0.0))
        return {
            "left_mean": left_mean,
            "right_mean": right_mean,
            "difference": difference,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "p_value": math.erfc(abs(z_value) / math.sqrt(2)),
            "standardized_effect": 0.0 if pooled_std == 0 else difference / pooled_std,
            "relative_difference": None if left_mean == 0 else difference / abs(left_mean),
            "inference_method": "двухпропорциональный z-тест и Newcombe-интервал на основе Wilson",
            "confidence_level": confidence_level,
        }

    left_variance = float(left.var(ddof=1))
    right_variance = float(right.var(ddof=1))
    left_component = left_variance / len(left)
    right_component = right_variance / len(right)
    se = math.sqrt(left_component + right_component)
    denominator = (
        left_component**2 / max(len(left) - 1, 1)
        + right_component**2 / max(len(right) - 1, 1)
    )
    degrees_of_freedom = (
        (left_component + right_component) ** 2 / denominator
        if denominator > 0
        else float(len(left) + len(right) - 2)
    )
    t_value = 0.0 if se == 0 else difference / se
    critical_value = student_t_ppf(1 - alpha / 2, degrees_of_freedom)
    pooled_variance = (
        ((len(left) - 1) * float(left.var(ddof=1)) + (len(right) - 1) * float(right.var(ddof=1)))
        / max(len(left) + len(right) - 2, 1)
    )
    pooled_std = math.sqrt(max(pooled_variance, 0.0))
    return {
        "left_mean": left_mean,
        "right_mean": right_mean,
        "difference": difference,
        "ci_low": difference - critical_value * se,
        "ci_high": difference + critical_value * se,
        "p_value": 2 * (1 - student_t_cdf(abs(t_value), degrees_of_freedom)),
        "degrees_of_freedom": degrees_of_freedom,
        "standardized_effect": 0.0 if pooled_std == 0 else difference / pooled_std,
        "relative_difference": None if left_mean == 0 else difference / abs(left_mean),
        "inference_method": "t-тест Уэлча и t-интервал с приближением Уэлча-Саттертуэйта",
        "confidence_level": confidence_level,
    }


def wilson_interval(
    successes: int,
    total: int,
    z_value: float = 1.959963984540054,
) -> tuple[float, float]:
    """Возвращает Wilson-интервал для одной биномиальной доли."""
    if total <= 0:
        return (0.0, 1.0)
    proportion = successes / total
    denominator = 1 + z_value**2 / total
    center = (proportion + z_value**2 / (2 * total)) / denominator
    margin = (
        z_value
        * math.sqrt(proportion * (1 - proportion) / total + z_value**2 / (4 * total**2))
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def newcombe_difference_interval(
    left_successes: int,
    left_total: int,
    right_successes: int,
    right_total: int,
    *,
    z_value: float = 1.959963984540054,
) -> tuple[float, float]:
    """Возвращает Newcombe-интервал разницы независимых долей на базе Wilson."""
    left_rate = left_successes / left_total
    right_rate = right_successes / right_total
    difference = right_rate - left_rate
    left_low, left_high = wilson_interval(left_successes, left_total, z_value=z_value)
    right_low, right_high = wilson_interval(right_successes, right_total, z_value=z_value)
    lower = difference - math.sqrt((right_rate - right_low) ** 2 + (left_high - left_rate) ** 2)
    upper = difference + math.sqrt((right_high - right_rate) ** 2 + (left_rate - left_low) ** 2)
    return max(-1.0, lower), min(1.0, upper)


def _continued_fraction_beta(a: float, b: float, x: float) -> float:
    """Вычисляет устойчивую цепную дробь для неполной beta-функции."""
    maximum_iterations = 200
    epsilon = 3e-14
    minimum = 1e-300
    qab = a + b
    qap = a + 1
    qam = a - 1
    c = 1.0
    d = 1.0 - qab * x / qap
    d = minimum if abs(d) < minimum else d
    d = 1.0 / d
    result = d
    for iteration in range(1, maximum_iterations + 1):
        even = 2 * iteration
        coefficient = iteration * (b - iteration) * x / ((qam + even) * (a + even))
        d = 1.0 + coefficient * d
        d = minimum if abs(d) < minimum else d
        c = 1.0 + coefficient / c
        c = minimum if abs(c) < minimum else c
        d = 1.0 / d
        result *= d * c
        coefficient = -(a + iteration) * (qab + iteration) * x / ((a + even) * (qap + even))
        d = 1.0 + coefficient * d
        d = minimum if abs(d) < minimum else d
        c = 1.0 + coefficient / c
        c = minimum if abs(c) < minimum else c
        d = 1.0 / d
        delta = d * c
        result *= delta
        if abs(delta - 1.0) < epsilon:
            break
    return result


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """Вычисляет регуляризованную неполную beta-функцию без SciPy."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    factor = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    if x < (a + 1) / (a + b + 2):
        return factor * _continued_fraction_beta(a, b, x) / a
    return 1 - factor * _continued_fraction_beta(b, a, 1 - x) / b


def student_t_cdf(value: float, degrees_of_freedom: float) -> float:
    """Возвращает CDF распределения Стьюдента."""
    if degrees_of_freedom <= 0:
        raise ValueError("degrees_of_freedom должен быть положительным")
    if SCIPY_STATS_BACKEND is not None:
        return float(SCIPY_STATS_BACKEND.t.cdf(value, degrees_of_freedom))
    if value == 0:
        return 0.5
    beta = regularized_incomplete_beta(
        degrees_of_freedom / (degrees_of_freedom + value**2),
        degrees_of_freedom / 2,
        0.5,
    )
    return 1 - beta / 2 if value > 0 else beta / 2


def student_t_ppf(probability: float, degrees_of_freedom: float) -> float:
    """Находит квантиль распределения Стьюдента двоичным поиском."""
    if not 0 < probability < 1:
        raise ValueError("probability должна находиться между 0 и 1")
    if SCIPY_STATS_BACKEND is not None:
        return float(SCIPY_STATS_BACKEND.t.ppf(probability, degrees_of_freedom))
    if probability < 0.5:
        return -student_t_ppf(1 - probability, degrees_of_freedom)
    low, high = 0.0, 64.0
    for _ in range(100):
        midpoint = (low + high) / 2
        if student_t_cdf(midpoint, degrees_of_freedom) < probability:
            low = midpoint
        else:
            high = midpoint
    return (low + high) / 2
