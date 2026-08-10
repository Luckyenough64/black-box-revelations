"""Общие причинные helper-функции Black Box Revelations.

Модуль содержит небольшие строительные блоки, которые нужны нескольким
семействам причинных методов: единый stopped-пайплайн, выбор числовых факторов
сравнения и компактный интервал среднего эффекта.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from black_box_revelations_common import _round_float


def _stopped_causal_pipeline(
    method: str,
    pipeline_id: str,
    question: str,
    reason: str,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    """Возвращает единообразную остановку причинного расчёта без публичной оценки эффекта."""
    return {
        "id": pipeline_id,
        "title": f"Навигатор остановил расчёт: {method}",
        "method": method,
        "claim_type": "causal candidate",
        "status": "stopped",
        "score": 20,
        "score_reasons": [reason],
        "blocking_reasons": [reason],
        "question": question,
        "sample_size": int(metrics.get("rows_used", 0)),
        "metrics": metrics,
        "effect_estimated": False,
        "result_table": [{"решение": "остановить", "причина": reason}],
        "chart": [],
        "code": f"# {method}: расчёт остановлен диагностическим воротом.",
        "how_to_read": ["Остановка означает, что численный результат сейчас опасно интерпретировать."],
        "cautions": ["Исправьте причину остановки и повторите анализ; не публикуйте скрытую оценку эффекта."],
    }


def _numeric_controls(
    profile: dict[str, Any],
    roles: dict[str, list[str]],
    excluded: set[str],
    *,
    limit: int = 5,
) -> list[str]:
    """Выбирает небольшой набор числовых факторов сравнения."""
    return [
        name
        for name in roles["control_candidates"]
        if name in profile["numeric_columns"] and name not in excluded
    ][:limit]


def _mean_effect_interval(values: np.ndarray) -> dict[str, Any]:
    """Считает среднее, нормальный интервал и p-value для набора эффектов."""
    if len(values) == 0:
        return {"estimate": None, "ci_low": None, "ci_high": None, "p_value": None}
    estimate = float(values.mean())
    se = float(values.std(ddof=1) / math.sqrt(len(values))) if len(values) > 1 else 0.0
    return {
        "estimate": _round_float(estimate),
        "ci_low": _round_float(estimate - 1.96 * se),
        "ci_high": _round_float(estimate + 1.96 * se),
        "p_value": _round_float(math.erfc(abs(estimate / se) / math.sqrt(2)) if se > 0 else 1.0),
    }
