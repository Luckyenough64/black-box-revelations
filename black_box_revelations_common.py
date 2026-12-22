"""Общие численные и маршрутные помощники Black Box Revelations.

Здесь собраны небольшие функции, пороги и проверки, которые используют разные
пайплайны. Модуль не должен импортировать основной файл оркестрации.
"""

from __future__ import annotations

import math
import re
from typing import Any, Mapping

import numpy as np
import pandas as pd

from black_box_revelations_table_ops import (
    hashable_series as _hashable_series,
    has_nested_values as _has_nested_values,
    safe_nunique as _safe_nunique,
    safe_value_counts as _safe_value_counts,
)


def _column_semantic_text(card: Mapping[str, Any]) -> str:
    """Объединяет имя и пользовательское описание для семантических эвристик."""
    return f"{card.get('name', '')} {card.get('description', '')}".lower().strip()


FORMULA_LIKE_CORRELATION_THRESHOLD = 0.995
MAX_INFERENCE_ROWS = 100_000


def _randomization_design_evidence(profile: dict[str, Any]) -> dict[str, Any]:
    """Разделяет явное подтверждение рандомизации и эвристику по имени поля."""
    context = profile.get("context_hints") or {}
    primary_method = str(context.get("primary_method") or "").lower()
    explicit = bool(
        context.get("randomization_unit")
        or (
            context.get("analysis_mode") == "confirmatory"
            and primary_method in {"a/b test", "ab test", "a/b", "ab"}
        )
    )
    name_heuristic = any(
        re.search(r"(experiment|variant|ab_group|test_group)", str(card["name"]), re.I)
        for card in profile.get("column_cards", [])
    )
    has_randomization_unit = any(
        re.search(
            r"(randomization|assignment|experiment)_unit|unit_(id|key)|рандом",
            str(card["name"]),
            re.I,
        )
        for card in profile.get("column_cards", [])
    )
    has_planned_allocation = any(
        re.search(
            r"(expected|planned|target).*(share|allocation|ratio)",
            str(card["name"]),
            re.I,
        )
        for card in profile.get("column_cards", [])
    )
    structurally_recognized = bool(name_heuristic and has_randomization_unit and has_planned_allocation)
    return {
        "candidate": bool(explicit or name_heuristic),
        "confirmed": explicit,
        "structurally_recognized": structurally_recognized,
        "source": (
            "research_context"
            if explicit
            else "structural_experiment_fields"
            if structurally_recognized
            else "name_heuristic"
            if name_heuristic
            else "not_found"
        ),
        "caution": (
            None
            if explicit
            else "Структура похожа на эксперимент, но предметное подтверждение рандомизации всё ещё обязательно."
            if structurally_recognized
            else "Название колонки только предлагает A/B-кандидат и не доказывает случайное назначение."
            if name_heuristic
            else "Признаки экспериментального назначения не найдены."
        ),
    }


def _has_randomization_design(profile: dict[str, Any]) -> bool:
    """Возвращает True для явного или эвристического A/B-кандидата."""
    return bool(_randomization_design_evidence(profile)["candidate"])


def _has_confirmed_randomization_design(profile: dict[str, Any]) -> bool:
    """Возвращает True только при явном контракте рандомизации."""
    return bool(_randomization_design_evidence(profile)["confirmed"])


def _has_recognized_randomization_design(profile: dict[str, Any]) -> bool:
    """Возвращает True для явного или структурно распознанного эксперимента."""
    evidence = _randomization_design_evidence(profile)
    return bool(evidence["confirmed"] or evidence["structurally_recognized"])
INFERENCE_SAMPLE_RANDOM_STATE = 20260616
INFERENCE_STABILITY_SAMPLE_ROWS = 25_000
INFERENCE_STABILITY_RANDOM_STATES = [20260617, 20260618, 20260619, 20260620, 20260621]

CAUSAL_HEURISTIC_THRESHOLDS = {
    "iv_min_rows": 80,
    "iv_min_first_stage_f": 10.0,
    "iv_warning_first_stage_f": 30.0,
    "iv_strong_first_stage_f": 100.0,
    "cluster_min_warning": 10,
    "cluster_min_reliable": 30,
    "rd_min_rows_per_side": 20,
    "rd_max_relative_effect_range": 2.0,
    "rd_min_local_count_ratio": 0.25,
    "its_min_points_per_period": 8,
    "its_autocorrelation_warning": 0.5,
    "synthetic_min_donors": 3,
    "synthetic_min_pre_points": 15,
    "synthetic_min_post_points": 5,
    "synthetic_max_normalized_rmspe": 1.0,
    "dr_max_initial_smd": 2.0,
    "dml_min_rows": 200,
    "dml_min_residual_treatment_variance": 1e-4,
    "cox_ties_warning_share": 0.5,
    "cox_ties_failure_max_share": 0.25,
}


def _apply_inference_row_policy(
    work: pd.DataFrame,
    *,
    max_rows: int = MAX_INFERENCE_ROWS,
    random_state: int = INFERENCE_SAMPLE_RANDOM_STATE,
    stratify_by: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Применяет явную воспроизводимую политику строк для тяжёлых inference-расчётов."""
    source_rows = int(len(work))
    if source_rows <= max_rows:
        return work.copy(), {
            "used": False,
            "policy": "full_dataset_or_deterministic_capped_sample",
            "decision": "full_dataset",
            "source_rows": source_rows,
            "analysis_rows": source_rows,
            "max_rows": max_rows,
            "retained_share": _round_float(1.0),
            "random_state": None,
            "stratify_by": None,
        }

    if stratify_by and stratify_by in work.columns and _safe_nunique(work[stratify_by], dropna=False) <= 20:
        counts = _safe_value_counts(work[stratify_by], dropna=False)
        allocation = (counts / source_rows * max_rows).round().astype(int)
        allocation = allocation.clip(lower=1, upper=counts)
        while int(allocation.sum()) > max_rows:
            largest = allocation[allocation > 1].idxmax()
            allocation.loc[largest] -= 1
        while int(allocation.sum()) < max_rows:
            room = counts - allocation
            if int(room.max()) <= 0:
                break
            allocation.loc[room.idxmax()] += 1
        parts = []
        for value, n_rows in allocation.items():
            mask = work[stratify_by].isna() if pd.isna(value) else work[stratify_by] == value
            parts.append(work.loc[mask].sample(n=int(n_rows), random_state=random_state))
        sampled = pd.concat(parts, axis=0).sample(frac=1, random_state=random_state)
        sampling_kind = "stratified_by_outcome"
    else:
        sampled = work.sample(n=max_rows, random_state=random_state)
        sampling_kind = "simple_random"

    return sampled.copy(), {
        "used": True,
        "policy": "deterministic_capped_sample_for_large_inference",
        "decision": "sampled",
        "kind": sampling_kind,
        "source_rows": source_rows,
        "analysis_rows": int(len(sampled)),
        "max_rows": max_rows,
        "retained_share": _round_float(len(sampled) / max(source_rows, 1)),
        "random_state": random_state,
        "stratify_by": stratify_by if sampling_kind == "stratified_by_outcome" else None,
    }

def _build_outcome_model(
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> dict[str, Any]:
    outcome = _first(roles["outcome_candidates"])
    if not outcome:
        return {
            "column": None,
            "family": "unknown",
            "recommended_model": "Descriptive EDA",
            "reason": "Не найден надежный кандидат на целевую метрику.",
        }
    card = next(card for card in profile["column_cards"] if card["name"] == outcome)
    if card["is_constant"]:
        family = "constant"
        recommended = "Descriptive EDA"
        reason = "Целевая метрика константна, моделировать ее нельзя."
    elif card["kind"] == "binary":
        family = "binary"
        recommended = "Logistic Regression"
        reason = "Целевая метрика бинарная; нужна модель вероятности события."
    elif card["kind"] == "numeric" and _looks_like_count_outcome(outcome, card):
        family = "count"
        recommended = "Poisson / Negative Binomial"
        reason = "Целевая метрика похожа на счетчик; OLS может плохо описывать ее распределение."
    elif card["kind"] == "numeric":
        family = "continuous"
        recommended = "OLS"
        reason = "Целевая метрика числовая и имеет вариативность."
    else:
        family = "categorical"
        recommended = "Classification"
        reason = "Целевая метрика категориальная; нужна модель классификации."
    return {
        "column": outcome,
        "family": family,
        "recommended_model": recommended,
        "reason": reason,
    }


def _looks_like_count_outcome(name: str, card: dict[str, Any]) -> bool:
    text = name.lower()
    stats = card.get("stats") or {}
    minimum = stats.get("min")
    return bool(
        re.search(r"(count|cnt|number|total|tasks|sessions|actions|issues)", text)
        and minimum is not None
        and float(minimum) >= 0
    )

def _block_lstsq(design, y, weights=None, block_size=65536):
    """Сжимаем расширенную матрицу [X, y] в треугольный фактор без XᵀX."""
    n, p = design.shape
    if n < p or not p:
        return None
    factor = np.empty((0, p + 1))
    for start in range(0, n, block_size):
        sl = slice(start, start + block_size)
        block = np.column_stack((design[sl], y[sl])).astype(float, copy=False)
        if weights is not None:
            block *= np.sqrt(weights[sl])[:, None]
        if not np.isfinite(block).all():
            return None
        factor = np.linalg.qr(np.vstack((factor, block)), mode="r")
    beta, _, rank, _ = np.linalg.lstsq(factor[:, :p], factor[:, p], rcond=np.finfo(float).eps * n)
    return beta if rank == p else None


def _safe_lstsq(design: np.ndarray, y: np.ndarray) -> np.ndarray | None:
    """Решает least squares только для полноранговой конечной матрицы."""
    if design.size == 0 or not np.isfinite(design).all() or not np.isfinite(y).all():
        return None
    if np.linalg.matrix_rank(design) < design.shape[1]:
        return None
    try:
        beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    except np.linalg.LinAlgError:
        return None
    return beta


def _cluster_warning(clusters: pd.Series | None) -> dict[str, Any]:
    """Классифицирует надёжность кластерной нормальной аппроксимации."""
    if clusters is None:
        return {"decision": "not_applicable", "clusters": None, "message": None}
    count = _safe_nunique(clusters, dropna=True)
    if count < CAUSAL_HEURISTIC_THRESHOLDS["cluster_min_warning"]:
        return {
            "decision": "insufficient",
            "clusters": count,
            "message": "Кластерных групп слишком мало для кластерной нормальной аппроксимации.",
        }
    if count < CAUSAL_HEURISTIC_THRESHOLDS["cluster_min_reliable"]:
        return {
            "decision": "warning",
            "clusters": count,
            "message": "Кластерных групп слишком мало для надёжной нормальной оценки стандартных ошибок; используйте bootstrap по кластерам.",
        }
    return {"decision": "ok", "clusters": count, "message": None}

def _find_unsafe_predictors(
    df: pd.DataFrame,
    outcome: str,
    predictors: list[str],
) -> dict[str, str]:
    blocked: dict[str, str] = {}
    for predictor in predictors:
        if _is_explicit_formula_pair(outcome, predictor):
            blocked[predictor] = "похоже на компонент или вариант той же метрики"
            continue
        pair = df[[outcome, predictor]].dropna()
        if len(pair) < 30:
            continue
        if _safe_nunique(pair[predictor], dropna=True) <= 1:
            blocked[predictor] = "поле почти константное и не поможет модели"
            continue
        numeric_pair = pd.DataFrame(
            {
                outcome: pd.to_numeric(pair[outcome], errors="coerce"),
                predictor: pd.to_numeric(pair[predictor], errors="coerce"),
            }
        ).dropna()
        if len(numeric_pair) < 30:
            continue
        corr = (
            numeric_pair[outcome]
            .rank()
            .corr(numeric_pair[predictor].rank(), method="pearson")
        )
        if not pd.isna(corr) and abs(float(corr)) >= FORMULA_LIKE_CORRELATION_THRESHOLD:
            blocked[predictor] = "почти идеально связано с целевой метрикой; вероятна формула или дубликат"
    return blocked


def _find_unsafe_categorical_predictors(
    df: pd.DataFrame,
    outcome: str,
    predictors: list[str],
) -> dict[str, str]:
    """Ищет категориальные поля, почти полностью кодирующие непрерывный результат."""
    blocked: dict[str, str] = {}
    for predictor in predictors:
        if _is_explicit_formula_pair(outcome, predictor) or _looks_like_formula_component(outcome, predictor):
            blocked[predictor] = "похоже на категориальную версию той же метрики"
            continue
        pair = df[[outcome, predictor]].dropna()
        unique = _safe_nunique(pair[predictor], dropna=True)
        if len(pair) < 30 or unique <= 1 or unique > 8:
            continue
        values = pd.to_numeric(pair[outcome], errors="coerce")
        valid_mask = values.notna()
        pair = pair.loc[valid_mask].copy()
        values = values.loc[valid_mask]
        if len(pair) < 30:
            continue
        total = float(((values - values.mean()) ** 2).sum())
        if total <= 0:
            continue
        group_column = predictor
        if _has_nested_values(pair[predictor]):
            group_column = "__bbr_predictor_group"
            pair[group_column] = _hashable_series(pair[predictor])
        within = float(
            pair.assign(_outcome=values)
            .groupby(group_column, observed=False)["_outcome"]
            .apply(lambda group: ((group - group.mean()) ** 2).sum())
            .sum()
        )
        explained_share = 1 - within / total
        if explained_share >= FORMULA_LIKE_CORRELATION_THRESHOLD:
            blocked[predictor] = "категории почти полностью кодируют целевую метрику; вероятна утечка или производное поле"
    return blocked


def _looks_like_formula_component(outcome: str, predictor: str) -> bool:
    outcome_tokens = _name_tokens(outcome)
    predictor_tokens = _name_tokens(predictor)
    if not outcome_tokens or not predictor_tokens:
        return False
    if outcome_tokens[0] == predictor_tokens[0]:
        return True
    component_tokens = {
        "total",
        "sum",
        "cnt",
        "count",
        "mean",
        "median",
        "share",
        "task",
        "subtask",
        "bug",
        "story",
        "capped",
        "issue",
    }
    shared = set(outcome_tokens) & set(predictor_tokens)
    return bool(shared & component_tokens)


def _is_explicit_formula_pair(left: str, right: str) -> bool:
    left_base = left.replace("_capped", "")
    right_base = right.replace("_capped", "")
    if left_base == right_base:
        return True
    left_tokens = _name_tokens(left)
    right_tokens = _name_tokens(right)
    if not left_tokens or not right_tokens:
        return False
    shared = set(left_tokens) & set(right_tokens)
    aggregate_tokens = {"total", "sum", "mean", "median", "share", "rate"}
    component_tokens = {"task", "tasks", "subtask", "bug", "story", "issue", "count", "cnt"}
    return bool(shared & component_tokens) and bool(
        set(left_tokens + right_tokens) & aggregate_tokens
    )


def _name_tokens(name: str) -> list[str]:
    return [token for token in re.split(r"[^a-zA-Z0-9]+", name.lower()) if token]


def _stopped_ols_pipeline(
    outcome: str,
    predictors: list[str],
    blocked_predictors: dict[str, str],
) -> dict[str, Any]:
    rows = [
        {"field": name, "decision": "исключить", "reason": reason}
        for name, reason in blocked_predictors.items()
    ]
    safe_count = len([name for name in predictors if name not in blocked_predictors])
    return {
        "id": "ols-stopped",
        "title": "Навигатор остановил регрессию",
        "method": "OLS",
        "status": "stopped",
        "score": 15,
        "score_reasons": [
            "Целевая метрика, похоже, объясняется собственными компонентами.",
            f"После фильтра осталось {safe_count} безопасных объясняющих полей.",
            "Запуск такой модели дал бы красивую, но почти бессмысленную таблицу коэффициентов.",
        ],
        "blocking_reasons": [
            "Целевая метрика, похоже, объясняется собственными компонентами.",
            f"После фильтра осталось {safe_count} безопасных объясняющих полей.",
        ],
        "question": f"Можно ли честно объяснять {outcome!r} выбранными полями?",
        "sample_size": 0,
        "metrics": {
            "blocked_fields": len(blocked_predictors),
            "safe_predictors": safe_count,
        },
        "result_table": rows,
        "chart": [
            {"label": name, "value": 1}
            for name in blocked_predictors
        ],
        "code": "\n".join(
            [
                "# Навигатор остановил этот OLS-пайплайн.",
                f"outcome = {outcome!r}",
                f"blocked_predictors = {list(blocked_predictors)!r}",
                "# Сначала выбери целевую метрику, которая не считается напрямую из predictors,",
                "# или убери компоненты формулы из объясняющих полей.",
            ]
        ),
        "how_to_read": [
            "Это не ошибка выполнения, а методологический стоп-сигнал.",
            "Регрессия суммы на ее компоненты почти всегда выглядит сильной, но не отвечает на исследовательский вопрос.",
            "Следующий шаг: выбрать независимую целевую метрику или убрать компоненты формулы.",
        ],
        "cautions": [
            "Не использовать такую модель для выводов об эффективности или влиянии.",
            "Не сравнивать p-value и коэффициенты в этой постановке.",
        ],
    }


def _score_ols_pipeline(
    r_squared: float,
    rows_used: int,
    predictors: list[str],
    blocked_predictors: dict[str, str],
) -> float:
    score = 45.0
    if rows_used >= 100:
        score += 15
    if len(predictors) >= 2:
        score += 10
    if 0.02 <= r_squared <= 0.95:
        score += 15
    elif r_squared > 0.98:
        score -= 20
    score -= min(20, len(blocked_predictors) * 5)
    return max(0.0, min(100.0, score))

def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result

def _first(values: list[str]) -> str | None:
    return values[0] if values else None

def _round_float(value: Any) -> float | None:
    if pd.isna(value):
        return None
    return round(float(value), 4)


def _column_unique_count(profile: dict[str, Any], name: str | None) -> int:
    """Возвращает число уникальных значений колонки из готового профиля."""
    if not name:
        return 0
    for card in profile.get("column_cards", []):
        if card.get("name") == name:
            return int(card.get("unique", 0))
    return 0


def _llm_status_label(
    llm_status: dict[str, Any] | None,
    *,
    detailed: bool = False,
) -> str:
    """Возвращает единое описание фактического состояния LLM-слоя."""
    if not isinstance(llm_status, dict) or not llm_status.get("enabled"):
        return "не настроена"
    if not llm_status.get("preflight_ok"):
        if detailed:
            return f"preflight не прошёл ({llm_status.get('preflight_status', 'failed')})"
        return "preflight failed"
    if llm_status.get("used_for_markup"):
        return (
            "preflight ok, структурированная разметка получена"
            if detailed
            else "preflight ok, разметка получена"
        )
    if detailed:
        return (
            "preflight ok, структурированная разметка не использована "
            f"({llm_status.get('markup_status', 'unknown')})"
        )
    return "preflight ok, fallback"

