"""Propensity, weighting, doubly robust and DML pipelines Black Box Revelations.

Модуль содержит observational-adjustment family: propensity preflight, PSM, IPTW,
AIPW/DR и частично-линейный DML. Он не импортирует главный файл и не строит
полный отчёт, а возвращает готовые research pipeline.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from black_box_revelations_causal_common import (
    _mean_effect_interval,
    _numeric_controls,
    _stopped_causal_pipeline,
)
from black_box_revelations_common import (
    CAUSAL_HEURISTIC_THRESHOLDS,
    _find_unsafe_predictors,
    _first,
    _has_recognized_randomization_design,
    _round_float,
    _safe_lstsq,
    _block_lstsq,
)
from black_box_revelations_table_ops import binary_values_or_none as _binary_treatment_values_or_none


def _fit_linear_predictions(y: np.ndarray, x: np.ndarray, train: np.ndarray, test: np.ndarray) -> np.ndarray:
    """Строит простой линейный nuisance-прогноз на отдельной части данных."""
    design_train = np.column_stack([np.ones(int(train.sum())), x[train]])
    beta = _safe_lstsq(design_train, y[train])
    if beta is None:
        raise np.linalg.LinAlgError("Вырожденная матрица nuisance-модели")
    return np.column_stack([np.ones(int(test.sum())), x[test]]) @ beta


def _select_safe_numeric_controls(
    df: pd.DataFrame,
    profile: dict[str, Any],
    roles: dict[str, list[str]],
    outcome: str,
    treatment: str,
    *,
    limit: int = 8,
) -> tuple[list[str], dict[str, str]]:
    """Применяет общий leakage-гейт к факторам observational-методов."""
    candidates = _numeric_controls(
        profile,
        roles,
        {outcome, treatment},
        limit=max(limit * 2, limit),
    )
    blocked = _find_unsafe_predictors(df, outcome, candidates)
    safe = []
    for name in candidates:
        if name in blocked:
            continue
        redundant_with = None
        for selected in safe:
            pair = df[[name, selected]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(pair) < 30:
                continue
            correlation = pair[name].corr(pair[selected], method="spearman")
            if pd.notna(correlation) and abs(float(correlation)) >= 0.995:
                redundant_with = selected
                break
        if redundant_with:
            blocked[name] = f"почти дублирует фактор {redundant_with!r}"
            continue
        safe.append(name)
        if len(safe) >= limit:
            break
    return safe, blocked


def _panel_design_block_reason(
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> str | None:
    """Останавливает оценщики, которые сейчас игнорируют повторные строки объекта и время."""
    has_panel_entity = bool(roles.get("panel_entity_candidates"))
    has_time = bool(roles.get("time_candidates") or profile.get("time_columns"))
    if has_panel_entity and has_time:
        return (
            "Обнаружен панельный дизайн с повторными строками объекта и временем; "
            "текущий кросс-секционный оценщик игнорирует динамику и не должен конкурировать с DiD."
        )
    return None


def _build_doubly_robust_pipeline(
    df: pd.DataFrame,
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> dict[str, Any] | None:
    """Оценивает ATE через AIPW при приемлемом пересечении групп."""
    panel_reason = _panel_design_block_reason(profile, roles)
    if panel_reason:
        return _stopped_causal_pipeline(
            "Doubly Robust Estimator",
            "dr-aipw",
            "Можно ли оценить ATE через AIPW в текущей структуре данных?",
            panel_reason,
            {"rows_used": len(df), "panel_design_detected": True},
        )
    prepared = _prepare_propensity_analysis(df, profile, roles)
    if not prepared or _has_recognized_randomization_design(profile):
        return None
    work = prepared["work"]
    outcome = prepared["outcome"]
    treatment = prepared["treatment"]
    controls = prepared["controls"]
    question = f"Какова AIPW-оценка связи {treatment!r} с {outcome!r} при корректной модели назначения и модели целевой метрики?"
    x = work[controls].astype(float).to_numpy()
    y = work[outcome].astype(float).to_numpy()
    d = work["_treated"].to_numpy(dtype=float)
    m1 = np.full(len(work), np.nan)
    m0 = np.full(len(work), np.nan)
    for value, target in [(1, m1), (0, m0)]:
        mask = d == value
        if int(mask.sum()) < len(controls) + 10:
            return _stopped_causal_pipeline("Doubly Robust Estimator", "dr-aipw", question, "В одной из групп недостаточно наблюдений для модели целевой метрики.", {"rows_used": len(work), "outcome": outcome, "treatment": treatment})
        design = np.column_stack([np.ones(int(mask.sum())), x[mask]])
        beta = _safe_lstsq(design, y[mask])
        if beta is None:
            return _stopped_causal_pipeline(
                "Doubly Robust Estimator",
                "dr-aipw",
                question,
                "Матрица модели целевой метрики вырождена в одной из групп.",
                {"rows_used": len(work), "outcome": outcome, "treatment": treatment, "controls": controls},
            )
        target[:] = np.column_stack([np.ones(len(work)), x]) @ beta
    propensity = work["_propensity"].to_numpy(dtype=float)
    pseudo = m1 - m0 + d * (y - m1) / propensity - (1 - d) * (y - m0) / (1 - propensity)
    effect = _mean_effect_interval(pseudo)
    stopped = (
        not prepared["converged"]
        or prepared["overlap"]["decision"] == "failed"
        or _safe_propensity_balance_smd(prepared["balance_before"]) > CAUSAL_HEURISTIC_THRESHOLDS["dr_max_initial_smd"]
    )
    metrics = {
        "outcome": outcome,
        "treatment": treatment,
        "controls": controls,
        "blocked_controls": prepared.get("blocked_controls", {}),
        "rows_used": len(work),
        "propensity_model": prepared["propensity_model"],
        "overlap": prepared["overlap"],
        "balance_before": prepared["balance_before"],
    }
    if stopped:
        return _stopped_causal_pipeline("Doubly Robust Estimator", "dr-aipw", question, "AIPW остановлен из-за слабого пересечения групп или неустойчивой propensity-модели.", metrics)
    return {
        "id": "dr-aipw",
        "title": "Исследование: дважды робастная оценка AIPW",
        "method": "Doubly Robust Estimator",
        "claim_type": "causal candidate",
        "calculation_scope": "aipw_ate",
        "effect_estimated": True,
        "estimand": "ATE",
        "status": "ready",
        "score": 90,
        "score_reasons": [f"Использовано строк: {len(work)}.", f"Доля общего support: {prepared['overlap']['support_share']}."],
        "question": question,
        "sample_size": len(work),
        "metrics": metrics,
        "result_table": [{"metric": "AIPW ATE", **effect}],
        "uncertainty": {"available": True, "method": "интервал по AIPW-псевдоисходу", "confidence_level": 0.95},
        "chart": [{"label": "|ATE|", "value": abs(float(effect["estimate"]))}],
        "code": "# AIPW: объедините модель вероятности попасть в воздействие и отдельные модели целевой метрики для двух групп.",
        "how_to_read": ["Оценка устойчива к ошибке одной из двух моделей, но не к одновременной ошибке обеих."],
        "cautions": ["Дважды робастная оценка не исправляет ненаблюдаемое смешение.", "Факторы сравнения должны предшествовать воздействию."],
    }


def _build_dml_pipeline(
    df: pd.DataFrame,
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> dict[str, Any] | None:
    """Оценивает частично-линейный DML с детерминированным cross-fitting."""
    outcome = _first(roles["outcome_candidates"])
    treatment = _first(roles["treatment_candidates"])
    if not outcome or not treatment or not all(name in profile["numeric_columns"] for name in [outcome, treatment]):
        return None
    panel_reason = _panel_design_block_reason(profile, roles)
    if panel_reason:
        return _stopped_causal_pipeline(
            "Double Machine Learning",
            "dml-partial-linear",
            f"Можно ли оценить связь {treatment!r} с {outcome!r} через DML?",
            panel_reason,
            {"rows_used": len(df), "outcome": outcome, "treatment": treatment, "panel_design_detected": True},
        )
    controls, blocked_controls = _select_safe_numeric_controls(
        df,
        profile,
        roles,
        outcome,
        treatment,
        limit=8,
    )
    if len(controls) < 2:
        return _stopped_causal_pipeline(
            "Double Machine Learning",
            "dml-partial-linear",
            f"Какова ортогонализованная связь {treatment!r} с {outcome!r}?",
            "После leakage-проверки осталось меньше двух безопасных факторов сравнения.",
            {
                "rows_used": len(df),
                "outcome": outcome,
                "treatment": treatment,
                "controls": controls,
                "blocked_controls": blocked_controls,
            },
        )
    work = df[[outcome, treatment, *controls]].dropna().copy()
    question = f"Какова ортогонализованная связь {treatment!r} с {outcome!r} после учёта наблюдаемых факторов?"
    if len(work) < CAUSAL_HEURISTIC_THRESHOLDS["dml_min_rows"]:
        return _stopped_causal_pipeline(
            "Double Machine Learning",
            "dml-partial-linear",
            question,
            f"Для DML в MVP нужно не менее {CAUSAL_HEURISTIC_THRESHOLDS['dml_min_rows']} полных наблюдений.",
            {"rows_used": len(work), "outcome": outcome, "treatment": treatment, "controls": controls},
        )
    y = work[outcome].astype(float).to_numpy()
    d = work[treatment].astype(float).to_numpy()
    x_frame = work[controls].astype(float)
    x = ((x_frame - x_frame.mean()) / x_frame.std(ddof=0).replace(0, 1)).to_numpy()
    y_hat = np.zeros(len(work))
    d_hat = np.zeros(len(work))
    folds = np.arange(len(work)) % 5
    metrics = {
        "outcome": outcome,
        "treatment": treatment,
        "controls": controls,
        "blocked_controls": blocked_controls,
        "rows_used": len(work),
        "folds": 5,
        "nuisance_backend": "linear_ols",
        "dml_variant": "linear_nuisance_orthogonalized_ols",
        "future_backend_contract": {
            "status": "not_implemented",
            "allowed_future_backends": ["sklearn_ridge", "sklearn_lasso", "sklearn_random_forest"],
            "note": "Текущий MVP не обучает гибкие ML nuisance-модели.",
        },
    }
    for fold in range(5):
        test = folds == fold
        train = ~test
        try:
            y_hat[test] = _fit_linear_predictions(y, x, train, test)
            d_hat[test] = _fit_linear_predictions(d, x, train, test)
        except np.linalg.LinAlgError:
            return _stopped_causal_pipeline(
                "Double Machine Learning",
                "dml-partial-linear",
                question,
                "Матрица факторов сравнения вырождена в одной из cross-fitting частей.",
                metrics,
            )
    y_residual = y - y_hat
    d_residual = d - d_hat
    denominator = float(d_residual @ d_residual)
    residual_variance = float(np.var(d_residual))
    metrics["residual_treatment_variance"] = _round_float(residual_variance)
    if denominator < 1e-8 or residual_variance < CAUSAL_HEURISTIC_THRESHOLDS["dml_min_residual_treatment_variance"]:
        return _stopped_causal_pipeline("Double Machine Learning", "dml-partial-linear", question, "После учёта факторов сравнения у воздействия почти не осталось вариации.", metrics)
    theta = float(d_residual @ y_residual / denominator)
    scores = d_residual * (y_residual - theta * d_residual)
    se = math.sqrt(float(np.mean(scores ** 2)) / max(float(np.mean(d_residual ** 2)) ** 2 * len(work), 1e-12))
    effect = {"estimate": _round_float(theta), "std_error": _round_float(se), "ci_low": _round_float(theta - 1.96 * se), "ci_high": _round_float(theta + 1.96 * se), "p_value": _round_float(math.erfc(abs(theta / se) / math.sqrt(2)) if se > 0 else 1.0)}
    metrics["nuisance_quality"] = {"outcome_r_squared": _round_float(1 - np.sum(y_residual ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12)), "treatment_r_squared": _round_float(1 - np.sum(d_residual ** 2) / max(np.sum((d - d.mean()) ** 2), 1e-12))}
    return {
        "id": "dml-partial-linear",
        "title": "Исследование: linear-nuisance Double Machine Learning",
        "method": "Double Machine Learning",
        "claim_type": "causal candidate",
        "calculation_scope": "linear_nuisance_dml_crossfit",
        "effect_estimated": True,
        "estimand": "частично-линейный ATE при условной независимости",
        "status": "ready",
        "score": 84,
        "score_reasons": [
            "Используется linear-nuisance вариант: вспомогательные модели являются OLS, а не Random Forest/XGBoost.",
            f"Cross-fitting: 5 частей.",
            f"Остаточная вариация воздействия: {_round_float(residual_variance)}.",
        ],
        "question": question,
        "sample_size": len(work),
        "metrics": metrics,
        "result_table": [{"metric": "linear-nuisance DML effect", **effect}],
        "uncertainty": {"available": True, "method": "ортогональная score-функция с линейными nuisance-моделями; нормальная аппроксимация", "confidence_level": 0.95},
        "chart": [{"label": "|DML effect|", "value": abs(theta)}, {"label": "остаточная вариация воздействия", "value": residual_variance}],
        "code": "# Linear-nuisance DML: OLS nuisance-модели с cross-fitting, затем регрессия остатка цели на остаток воздействия.",
        "how_to_read": [
            "Это ортогонализованная линейная оценка с cross-fitting, а не полноценный ML-DML с гибкими nuisance-моделями.",
            "Cross-fitting снижает переобучение nuisance-моделей, но не создаёт причинную идентификацию.",
        ],
        "cautions": [
            "Нужна условная независимость воздействия после учёта факторов.",
            "Текущий MVP использует линейные OLS nuisance-модели; сложные нелинейности и взаимодействия он может не поймать.",
            "Для строгого ML-DML нужен отдельный backend-контракт и проверка sklearn/Ridge/Lasso/RandomForest, сейчас это не реализовано.",
        ],
    }

def _build_propensity_pipeline(
    df: pd.DataFrame,
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> dict[str, Any] | None:
    if _has_recognized_randomization_design(profile):
        return None
    outcome = _first(roles["outcome_candidates"])
    treatment = _first(roles["treatment_candidates"])
    if not outcome or not treatment:
        return None
    panel_reason = _panel_design_block_reason(profile, roles)
    if panel_reason:
        return _stopped_propensity_pipeline(outcome, treatment, panel_reason)
    controls, blocked_controls = _select_safe_numeric_controls(
        df,
        profile,
        roles,
        outcome,
        treatment,
        limit=8,
    )
    if not controls:
        return _stopped_propensity_pipeline(outcome, treatment, "нет числовых факторов сравнения")

    work = df[[treatment, *controls]].dropna().copy()
    for control_name in controls:
        work[control_name] = pd.to_numeric(work[control_name], errors="coerce").astype(float)
    work = work.dropna(subset=controls).copy()
    treatment_values = _binary_treatment_values_or_none(work[treatment])
    if len(work) < 50 or treatment_values is None:
        return _stopped_propensity_pipeline(outcome, treatment, "нужен бинарный признак воздействия и достаточно строк")

    treated_value = treatment_values[-1]
    work["_treated"] = (work[treatment] == treated_value).astype(int)
    treated = work[work["_treated"] == 1]
    control = work[work["_treated"] == 0]
    if len(treated) < 10 or len(control) < 10:
        return _stopped_propensity_pipeline(outcome, treatment, "одна из групп слишком мала")

    balance_rows = []
    weak_overlap = 0
    for control_name in controls:
        treated_mean = float(treated[control_name].mean())
        control_mean = float(control[control_name].mean())
        pooled_std = math.sqrt(
            (float(treated[control_name].var(ddof=1)) + float(control[control_name].var(ddof=1))) / 2
        )
        smd = 0.0 if pooled_std == 0 else (treated_mean - control_mean) / pooled_std
        overlap_low = max(float(treated[control_name].quantile(0.05)), float(control[control_name].quantile(0.05)))
        overlap_high = min(float(treated[control_name].quantile(0.95)), float(control[control_name].quantile(0.95)))
        has_overlap = overlap_high > overlap_low
        if not has_overlap:
            weak_overlap += 1
        balance_rows.append(
            {
                "control": control_name,
                "treated_mean": _round_float(treated_mean),
                "control_mean": _round_float(control_mean),
                "smd": _round_float(smd),
                "overlap": "ok" if has_overlap else "weak",
            }
        )

    max_smd = max(abs(float(row["smd"] or 0)) for row in balance_rows)
    status = "ready" if max_smd < 0.5 and weak_overlap == 0 else "draft"
    score = _score_propensity_pipeline(len(treated), len(control), max_smd, weak_overlap)
    return {
        "id": "propensity",
        "title": "Предварительная проверка перед PSM/IPTW",
        "method": "Propensity Score Matching",
        "calculation_scope": "propensity_preflight",
        "effect_estimated": False,
        "status": status,
        "score": score,
        "score_reasons": [
            f"Размеры групп: treated={len(treated)}, control={len(control)}.",
            f"Максимальный дисбаланс SMD: {_round_float(max_smd)}.",
            f"Факторов со слабым пересечением групп: {weak_overlap}.",
        ],
        "question": f"Достаточно ли похожи группы по {treatment!r}, чтобы пробовать PSM/IPTW для {outcome!r}?",
        "sample_size": int(len(work)),
        "metrics": {
            "treated": int(len(treated)),
            "control": int(len(control)),
            "controls": controls,
            "blocked_controls": blocked_controls,
            "max_smd": _round_float(max_smd),
            "weak_overlap": weak_overlap,
        },
        "result_table": balance_rows,
        "chart": [{"label": row["control"], "value": abs(float(row["smd"] or 0))} for row in balance_rows[:8]],
        "code": "\n".join(
            [
                f"controls = {controls!r}",
                f"work = df[[{treatment!r}, *controls]].dropna().copy()",
                f"treated = work[work[{treatment!r}] == {treated_value!r}]",
                f"control = work[work[{treatment!r}] != {treated_value!r}]",
                "# Дальше: propensity model, график overlap, баланс после matching/weighting.",
            ]
        ),
        "how_to_read": [
            "SMD около 0 означает, что группы похожи по фактору сравнения.",
            "Большой SMD до подбора или взвешивания говорит, что наивное сравнение групп опасно.",
            "Пересечение распределений показывает, есть ли похожие наблюдения в обеих группах.",
        ],
        "cautions": [
            "PSM/IPTW не чинит ненаблюдаемое смешение.",
            "Факторы сравнения должны быть измерены до воздействия.",
            "После подбора или взвешивания баланс нужно проверить заново.",
        ],
    }


def _stopped_propensity_pipeline(outcome: str | None, treatment: str | None, reason: str) -> dict[str, Any]:
    return {
        "id": "propensity-stopped",
        "title": "Навигатор остановил PSM/IPTW",
        "method": "Propensity Score Matching",
        "status": "stopped",
        "score": 20,
        "score_reasons": [reason, "Для PSM/IPTW нужны воздействие и факторы сравнения, измеренные до воздействия."],
        "question": "Можно ли честно пробовать PSM/IPTW?",
        "sample_size": 0,
        "metrics": {"outcome": outcome, "treatment": treatment},
        "result_table": [{"check": "propensity preflight", "decision": "остановить", "reason": reason}],
        "chart": [],
        "code": "# PSM/IPTW остановлен: проверь признак воздействия и факторы сравнения.",
        "how_to_read": ["Это preflight-остановка, а не ошибка кода."],
        "cautions": ["Не запускать PSM/IPTW без overlap и проверки баланса."],
    }


def _score_propensity_pipeline(treated_n: int, control_n: int, max_smd: float, weak_overlap: int) -> float:
    total = treated_n + control_n
    minority_share = min(treated_n, control_n) / total if total else 0
    score = 45.0
    if total >= 100:
        score += 15
    if minority_share >= 0.2:
        score += 15
    score -= min(25, max_smd * 20)
    score -= weak_overlap * 10
    return max(0.0, min(100.0, score))


def _prepare_propensity_analysis(
    df: pd.DataFrame,
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> dict[str, Any] | None:
    """Строит общую propensity-модель для PSM и IPTW."""
    outcome = _first(roles["outcome_candidates"])
    treatment = _first(roles["treatment_candidates"])
    if not outcome or not treatment or outcome not in profile["numeric_columns"]:
        return None
    controls, blocked_controls = _select_safe_numeric_controls(
        df,
        profile,
        roles,
        outcome,
        treatment,
        limit=8,
    )
    if not controls:
        return None
    work = df[[outcome, treatment, *controls]].dropna().copy()
    treatment_values = _binary_treatment_values_or_none(work[treatment])
    if len(work) < 50 or treatment_values is None:
        return None
    treated_value = treatment_values[-1]
    work["_treated"] = (work[treatment] == treated_value).astype(int)
    if int(work["_treated"].sum()) < 10 or int((1 - work["_treated"]).sum()) < 10:
        return None
    x = work[controls].astype(float)
    means = x.mean()
    stds = x.std(ddof=0).replace(0, 1.0)
    standardized = ((x - means) / stds).to_numpy(dtype=float)
    design = np.column_stack([np.ones(len(work)), standardized])
    y = work["_treated"].to_numpy(dtype=float)
    beta = np.zeros(design.shape[1], dtype=float)
    converged = False
    for _ in range(80):
        linear = np.clip(design @ beta, -20, 20)
        probability = 1 / (1 + np.exp(-linear))
        weights = np.maximum(probability * (1 - probability), 1e-6)
        working = linear + (y - probability) / weights
        new_beta = _block_lstsq(design, working, weights)
        if new_beta is None:
            work["_propensity"] = 0.5
            work["_logit_propensity"] = 0.0
            return {
                "outcome": outcome,
                "treatment": treatment,
                "controls": controls,
                "treated_value": treated_value,
                "work": work,
                "converged": False,
                "propensity_model": {
                    "converged": False,
                    "features": controls,
                    "decision": "failed",
                    "reason": "Матрица propensity-модели вырождена.",
                },
                "overlap": {"calculated": False, "decision": "failed", "support_share": 0.0},
                "balance_before": _propensity_balance(work, controls),
                "blocked_controls": blocked_controls,
            }
        if float(np.max(np.abs(new_beta - beta))) < 1e-7:
            beta = new_beta
            converged = True
            break
        beta = new_beta
    propensity = 1 / (1 + np.exp(-np.clip(design @ beta, -20, 20)))
    work["_propensity"] = np.clip(propensity, 1e-4, 1 - 1e-4)
    work["_logit_propensity"] = np.log(work["_propensity"] / (1 - work["_propensity"]))
    treated_scores = work.loc[work["_treated"] == 1, "_propensity"]
    control_scores = work.loc[work["_treated"] == 0, "_propensity"]
    common_low = max(float(treated_scores.quantile(0.01)), float(control_scores.quantile(0.01)))
    common_high = min(float(treated_scores.quantile(0.99)), float(control_scores.quantile(0.99)))
    in_support = work["_propensity"].between(common_low, common_high) if common_high > common_low else pd.Series(False, index=work.index)
    support_share = float(in_support.mean())
    overlap = {
        "calculated": True,
        "common_support_low": _round_float(common_low),
        "common_support_high": _round_float(common_high),
        "support_share": _round_float(support_share),
        "decision": "failed" if support_share < 0.5 else "warning" if support_share < 0.8 else "ok",
    }
    return {
        "outcome": outcome,
        "treatment": treatment,
        "controls": controls,
        "blocked_controls": blocked_controls,
        "treated_value": treated_value,
        "work": work,
        "converged": converged,
        "propensity_model": {
            "converged": converged,
            "features": controls,
            "decision": "ok" if converged else "failed",
        },
        "overlap": overlap,
        "balance_before": _propensity_balance(work, controls),
    }


def _propensity_balance(
    work: pd.DataFrame,
    controls: list[str],
    *,
    weights: pd.Series | None = None,
) -> dict[str, Any]:
    """Считает SMD между группами, при необходимости с весами."""
    rows = []
    for name in controls:
        treated = work.loc[work["_treated"] == 1, name].astype(float)
        control = work.loc[work["_treated"] == 0, name].astype(float)
        if weights is None:
            treated_mean = float(treated.mean())
            control_mean = float(control.mean())
            treated_var = float(treated.var(ddof=1))
            control_var = float(control.var(ddof=1))
        else:
            treated_weights = weights.loc[treated.index].astype(float)
            control_weights = weights.loc[control.index].astype(float)
            treated_mean, treated_var = _weighted_mean_variance(treated, treated_weights)
            control_mean, control_var = _weighted_mean_variance(control, control_weights)
        pooled_std = math.sqrt(max((treated_var + control_var) / 2, 0.0))
        smd = 0.0 if pooled_std == 0 else (treated_mean - control_mean) / pooled_std
        rows.append({"control": name, "smd": _round_float(smd)})
    if any(row["smd"] is None for row in rows):
        return {"calculated": False, "max_abs_smd": None, "decision": "warning", "rows": rows}
    max_abs = max((abs(float(row["smd"])) for row in rows), default=0.0)
    return {
        "calculated": bool(rows),
        "max_abs_smd": _round_float(max_abs),
        "decision": "warning" if max_abs > 0.1 else "ok",
        "rows": rows,
    }


def _weighted_mean_variance(values: pd.Series, weights: pd.Series) -> tuple[float, float]:
    total = float(weights.sum())
    if total <= 0:
        return float("nan"), float("nan")
    mean = float(np.average(values.to_numpy(dtype=float), weights=weights.to_numpy(dtype=float)))
    variance = float(np.average((values.to_numpy(dtype=float) - mean) ** 2, weights=weights.to_numpy(dtype=float)))
    return mean, variance


def _hajek_weighted_mean_variance(
    values: pd.Series | np.ndarray,
    weights: pd.Series | np.ndarray,
) -> tuple[float, float]:
    """Возвращает Hájek-среднее и sandwich-дисперсию оценки этого среднего."""
    value_array = np.asarray(values, dtype=float)
    weight_array = np.asarray(weights, dtype=float)
    total = float(weight_array.sum())
    if total <= 0 or len(value_array) == 0:
        return float("nan"), float("nan")
    mean = float(np.sum(weight_array * value_array) / total)
    variance = float(
        np.sum((weight_array ** 2) * ((value_array - mean) ** 2)) / (total ** 2)
    )
    return mean, variance


def _build_psm_pipeline(
    df: pd.DataFrame,
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> dict[str, Any] | None:
    """Оценивает ATT подбором ближайшего контроля без возвращения."""
    panel_reason = _panel_design_block_reason(profile, roles)
    if panel_reason:
        return _stopped_causal_pipeline(
            "Propensity Score Matching",
            "psm-estimate",
            "Можно ли оценить ATT через PSM в текущей структуре данных?",
            panel_reason,
            {"rows_used": len(df), "panel_design_detected": True},
        )
    if _has_recognized_randomization_design(profile):
        return None
    prepared = _prepare_propensity_analysis(df, profile, roles)
    if not prepared:
        return None
    work = prepared["work"]
    outcome = prepared["outcome"]
    treatment = prepared["treatment"]
    controls = prepared["controls"]
    treated = work.loc[work["_treated"] == 1].sort_values("_propensity")
    controls_pool = work.loc[work["_treated"] == 0].copy()
    caliper = max(0.2 * float(work["_logit_propensity"].std(ddof=1)), 0.01)
    available = set(controls_pool.index.tolist())
    pairs = []
    for treated_index, treated_row in treated.iterrows():
        if not available:
            break
        candidates = controls_pool.loc[list(available)]
        distances = (candidates["_logit_propensity"] - float(treated_row["_logit_propensity"])).abs()
        control_index = distances.idxmin()
        distance = float(distances.loc[control_index])
        if distance <= caliper:
            pairs.append((treated_index, control_index, distance))
            available.remove(control_index)
    matched_indexes = [index for pair in pairs for index in pair[:2]]
    matched = work.loc[matched_indexes].copy() if matched_indexes else work.iloc[0:0].copy()
    matched_share = len(pairs) / max(len(treated), 1)
    balance_after = _propensity_balance(matched, controls) if pairs else {"calculated": False, "max_abs_smd": None, "decision": "failed", "rows": []}
    overlap_failed = prepared["overlap"]["decision"] == "failed"
    stopped = (
        not prepared["converged"]
        or len(pairs) < 10
        or matched_share < 0.5
        or overlap_failed
        or _safe_propensity_balance_smd(balance_after) > 0.25
    )
    differences = np.array(
        [float(work.loc[t_idx, outcome]) - float(work.loc[c_idx, outcome]) for t_idx, c_idx, _ in pairs],
        dtype=float,
    )
    effect = _mean_effect_interval(differences)
    public_effect = (
        {"estimate": None, "ci_low": None, "ci_high": None, "p_value": None, "interpretable": False}
        if stopped
        else effect
    )
    return {
        "id": "psm-estimate",
        "title": "Исследование: оценка эффекта после PSM",
        "method": "Propensity Score Matching",
        "calculation_scope": "psm_att_nearest_neighbor",
        "effect_estimated": True,
        "estimand": "ATT",
        "status": "stopped" if stopped else "ready",
        "score": 82 if not stopped else 20,
        "score_reasons": [
            f"Подобрано пар: {len(pairs)} из {len(treated)} treated-объектов.",
            f"Доля подобранных treated-объектов: {_round_float(matched_share)}.",
            f"Максимальный SMD после подбора: {balance_after.get('max_abs_smd')}.",
        ],
        "question": f"Каков ATT воздействия {treatment!r} на {outcome!r} среди подобранных похожих объектов?",
        "sample_size": int(len(matched)),
        "metrics": {
            "effect": public_effect,
            "controls": controls,
            "blocked_controls": prepared.get("blocked_controls", {}),
            "propensity_model": prepared["propensity_model"],
            "overlap": prepared["overlap"],
            "matching": {
                "matched_pairs": len(pairs),
                "treated_total": int(len(treated)),
                "matched_share": _round_float(matched_share),
                "caliper": _round_float(caliper),
                "decision": "failed" if stopped else "ok",
            },
            "balance_before": prepared["balance_before"],
            "balance_after": balance_after,
        },
        "uncertainty": {"available": bool(pairs), "method": "95% интервал средней парной разницы", "confidence_level": 0.95},
        "result_table": (
            [{"decision": "остановить", "reason": "PSM не прошёл overlap, matching или баланс после подбора."}]
            if stopped
            else [
                {"metric": "ATT", **effect},
                {"metric": "matched pairs", "estimate": len(pairs), "ci_low": None, "ci_high": None, "p_value": None},
            ]
        ),
        "chart": [{"label": row["control"], "value": abs(float(row["smd"]))} for row in balance_after.get("rows", []) if row["smd"] is not None],
        "code": "# PSM: оцените propensity score, выполните nearest-neighbor matching внутри caliper и повторно проверьте SMD.",
        "how_to_read": ["ATT относится к подобранным treated-объектам, а не автоматически ко всей популяции.", "Баланс после подбора важнее качества propensity-модели как классификатора."],
        "cautions": ["PSM не устраняет ненаблюдаемое смешение.", "Потерянные treated-объекты меняют целевую популяцию оценки."],
    }


def _safe_propensity_balance_smd(balance: dict[str, Any]) -> float:
    """Возвращает SMD для safety-gate, не превращая честный 0.0 в ошибку."""
    value = balance.get("max_abs_smd")
    try:
        result = float(value)
    except (TypeError, ValueError):
        return 999.0
    return result if np.isfinite(result) else 999.0


def _build_iptw_pipeline(
    df: pd.DataFrame,
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> dict[str, Any] | None:
    """Оценивает ATE с помощью стабилизированных IPTW-весов."""
    panel_reason = _panel_design_block_reason(profile, roles)
    if panel_reason:
        return _stopped_causal_pipeline(
            "IPTW",
            "iptw-estimate",
            "Можно ли оценить ATE через IPTW в текущей структуре данных?",
            panel_reason,
            {"rows_used": len(df), "panel_design_detected": True},
        )
    if _has_recognized_randomization_design(profile):
        return None
    prepared = _prepare_propensity_analysis(df, profile, roles)
    if not prepared:
        return None
    work = prepared["work"]
    outcome = prepared["outcome"]
    treatment = prepared["treatment"]
    controls = prepared["controls"]
    prevalence = float(work["_treated"].mean())
    weights = pd.Series(
        np.where(
            work["_treated"] == 1,
            prevalence / work["_propensity"],
            (1 - prevalence) / (1 - work["_propensity"]),
        ),
        index=work.index,
        dtype=float,
    )
    ess = float(weights.sum() ** 2 / max(float((weights ** 2).sum()), 1e-12))
    max_weight = float(weights.max())
    balance_after = _propensity_balance(work, controls, weights=weights)
    overlap_failed = prepared["overlap"]["decision"] == "failed"
    stopped = not prepared["converged"] or overlap_failed or max_weight > 20 or ess < 0.25 * len(work) or _safe_propensity_balance_smd(balance_after) > 0.25
    treated_mask = work["_treated"] == 1
    treated_mean, treated_mean_variance = _hajek_weighted_mean_variance(
        work.loc[treated_mask, outcome].astype(float),
        weights.loc[treated_mask],
    )
    control_mean, control_mean_variance = _hajek_weighted_mean_variance(
        work.loc[~treated_mask, outcome].astype(float),
        weights.loc[~treated_mask],
    )
    estimate = treated_mean - control_mean
    se = math.sqrt(max(treated_mean_variance + control_mean_variance, 0.0))
    effect = {
        "estimate": _round_float(estimate),
        "ci_low": _round_float(estimate - 1.96 * se),
        "ci_high": _round_float(estimate + 1.96 * se),
        "p_value": _round_float(math.erfc(abs(estimate / se) / math.sqrt(2)) if se > 0 else 1.0),
    }
    public_effect = (
        {"estimate": None, "ci_low": None, "ci_high": None, "p_value": None, "interpretable": False}
        if stopped
        else effect
    )
    return {
        "id": "iptw-estimate",
        "title": "Исследование: оценка эффекта после IPTW",
        "method": "IPTW",
        "calculation_scope": "stabilized_iptw_ate",
        "effect_estimated": True,
        "estimand": "ATE",
        "status": "stopped" if stopped else "ready",
        "score": 82 if not stopped else 20,
        "score_reasons": [
            f"Эффективный размер выборки после взвешивания: {_round_float(ess)} из {len(work)}.",
            f"Максимальный вес: {_round_float(max_weight)}.",
            f"Максимальный SMD после взвешивания: {balance_after['max_abs_smd']}.",
        ],
        "question": f"Каков ATE воздействия {treatment!r} на {outcome!r} после IPTW-взвешивания?",
        "sample_size": int(len(work)),
        "metrics": {
            "effect": public_effect,
            "controls": controls,
            "blocked_controls": prepared.get("blocked_controls", {}),
            "propensity_model": prepared["propensity_model"],
            "overlap": prepared["overlap"],
            "weights": {
                "effective_sample_size": _round_float(ess),
                "treated_effective_sample_size": _round_float(
                    float(weights.loc[treated_mask].sum() ** 2)
                    / max(float((weights.loc[treated_mask] ** 2).sum()), 1e-12)
                ),
                "control_effective_sample_size": _round_float(
                    float(weights.loc[~treated_mask].sum() ** 2)
                    / max(float((weights.loc[~treated_mask] ** 2).sum()), 1e-12)
                ),
                "max_weight": _round_float(max_weight),
                "p99_weight": _round_float(float(weights.quantile(0.99))),
                "decision": "failed" if stopped else "ok",
            },
            "balance_before": prepared["balance_before"],
            "balance_after": balance_after,
        },
        "uncertainty": {
            "available": not stopped,
            "method": "95% Hájek sandwich-интервал разницы взвешенных средних",
            "confidence_level": 0.95 if not stopped else None,
            "standard_error": _round_float(se) if not stopped else None,
        },
        "result_table": (
            [{"decision": "остановить", "reason": "IPTW не прошёл overlap, проверку весов, ESS или баланс после взвешивания."}]
            if stopped
            else [{"metric": "ATE", **effect}]
        ),
        "chart": [{"label": row["control"], "value": abs(float(row["smd"]))} for row in balance_after["rows"] if row["smd"] is not None],
        "code": "# IPTW: используйте стабилизированные веса, проверьте ESS, экстремальные веса и SMD после взвешивания.",
        "how_to_read": ["ATE относится к заявленной исходной популяции при выполнении предпосылок.", "Сначала смотрите на веса, ESS и баланс, только затем на оценку эффекта."],
        "cautions": ["Hájek sandwich-интервал не устраняет неопределённость выбора propensity-модели.", "IPTW не устраняет ненаблюдаемое смешение."],
    }
