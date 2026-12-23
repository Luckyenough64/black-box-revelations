"""Регрессионные пайплайны Black Box Revelations.

Модуль держит расчёты OLS, Logistic и Poisson отдельно от основного файла.
Пайплайны можно тестировать независимо от полной сборки отчёта.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from black_box_revelations_common import (
    CAUSAL_HEURISTIC_THRESHOLDS,
    FORMULA_LIKE_CORRELATION_THRESHOLD,
    INFERENCE_STABILITY_RANDOM_STATES,
    INFERENCE_STABILITY_SAMPLE_ROWS,
    MAX_INFERENCE_ROWS,
    _block_lstsq,
    _apply_inference_row_policy,
    _build_outcome_model,
    _cluster_warning,
    _dedupe,
    _find_unsafe_categorical_predictors,
    _find_unsafe_predictors,
    _first,
    _is_explicit_formula_pair,
    _looks_like_formula_component,
    _round_float,
    _safe_lstsq,
    _score_ols_pipeline,
    _stopped_ols_pipeline,
)
from black_box_revelations_table_ops import (
    safe_drop_duplicates as _safe_drop_duplicates,
    safe_nunique as _safe_nunique,
    safe_unique_values as _safe_unique_values,
    safe_value_counts as _safe_value_counts,
)


def _build_logistic_pipeline(
    df: pd.DataFrame,
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> dict[str, Any] | None:
    """Строит компактную лестницу логистических спецификаций и проверяет вероятности."""
    outcome = _first(roles["outcome_candidates"])
    if not outcome or _build_outcome_model(profile, roles)["family"] != "binary":
        return None
    if len(df) < 50 or df[outcome].count() < 50:
        return None
    candidate_predictors = [
        name
        for name in [*roles["treatment_candidates"][:1], *roles["control_candidates"][:6]]
        if name != outcome
        and name in df.columns
        and (
            name in profile["numeric_columns"]
            or name in profile["binary_columns"]
            or name in profile["categorical_columns"]
        )
    ]
    candidate_predictors = _dedupe(candidate_predictors)[:7]
    blocked_predictors = _find_unsafe_logistic_predictors(df, outcome, candidate_predictors)
    if blocked_predictors:
        return _stopped_logistic_pipeline(outcome, blocked_predictors)
    safe_predictors = [name for name in candidate_predictors if name not in blocked_predictors]
    if not safe_predictors:
        return None
    main_predictor = safe_predictors[0]
    controls = [
        name for name in safe_predictors[1:] if name in profile["numeric_columns"]
    ][:4]
    entity = _first(roles["panel_entity_candidates"])
    selected = _dedupe([outcome, main_predictor, *controls, *([entity] if entity else [])])
    work_source = df[selected].dropna()
    if len(work_source) < 50:
        return None
    work, sampling = _apply_inference_row_policy(work_source, stratify_by=outcome)
    y_values = sorted(_safe_unique_values(work[outcome], dropna=True), key=lambda item: str(item))
    if len(y_values) != 2:
        return None
    positive_value = y_values[-1]
    y = (work[outcome] == positive_value).astype(float).to_numpy()
    try:
        crude_design, crude_names, main_terms, reference = _build_ols_design(work, main_predictor, [])
        adjusted_design, adjusted_names, _, _ = _build_ols_design(
            work, main_predictor, controls, reference=reference
        )
    except (TypeError, ValueError):
        return None
    clusters = work[entity] if entity and _safe_nunique(work[entity], dropna=True) < len(work) else None
    crude = _fit_logistic_specification(y, crude_design, crude_names, clusters=clusters)
    adjusted = _fit_logistic_specification(y, adjusted_design, adjusted_names, clusters=clusters)
    if not crude or not adjusted:
        return None
    positive_rate = float(y.mean())
    events_per_parameter = min(float(y.sum()), float(len(y) - y.sum())) / max(adjusted_design.shape[1] - 1, 1)
    validation = _logistic_holdout_validation(
        work,
        y,
        adjusted_design,
        adjusted_names,
        entity=entity if clusters is not None else None,
    )
    subsample_stability = _logistic_subsample_stability(
        work_source,
        outcome=outcome,
        positive_value=positive_value,
        main_predictor=main_predictor,
        controls=controls,
        main_terms=main_terms,
        reference=reference,
        entity=entity,
        enabled=bool(sampling.get("used")),
    )
    instability_reasons: list[str] = []
    if not adjusted["converged"]:
        instability_reasons.append("Логистическая регрессия не сошлась.")
    if adjusted["matrix_rank"] < adjusted_design.shape[1]:
        instability_reasons.append("Матрица признаков вырождена: коэффициенты нельзя устойчиво разделить.")
    if adjusted["max_std_error"] > 10 or adjusted["max_abs_coef"] > 15:
        instability_reasons.append("Коэффициенты или стандартные ошибки экстремальны; вероятны separation или редкие категории.")
    if events_per_parameter < 10:
        instability_reasons.append("Слишком мало событий одного из классов на параметр.")
    if subsample_stability["decision"] == "unstable":
        instability_reasons.append("Главный коэффициент нестабилен между независимыми подвыборками большого датафрейма.")
    status = "stopped" if instability_reasons else "ready"
    rows = []
    if not instability_reasons:
        for specification_name, fit in [("Без корректировки", crude), ("С корректировкой", adjusted)]:
            for term in main_terms:
                row = dict(fit["coefficient_map"][term])
                row["specification"] = specification_name
                row["is_primary"] = True
                rows.append(row)
    main_formula = (
        f'C(Q("{main_predictor}"), Treatment(reference={reference!r}))'
        if reference is not None else f'Q("{main_predictor}")'
    )
    controls_formula = " + ".join(f'Q("{name}")' for name in controls)
    formula = f'Q("{outcome}") ~ {main_formula}' + (f" + {controls_formula}" if controls_formula else "")
    covariance_code = (
        f".fit(cov_type='cluster', cov_kwds={{'groups': work[{entity!r}]}})"
        if clusters is not None else ".fit(cov_type='HC3')"
    )
    return {
        "id": "logistic",
        "title": "Исследование: компактная лестница Logistic Regression",
        "method": "Logistic Regression",
        "claim_type": "predictive",
        "status": status,
        "score": 15 if instability_reasons else _score_logistic_pipeline(len(work), positive_rate, validation["accuracy"], validation["baseline_accuracy"], adjusted["converged"]),
        "score_reasons": [
            *instability_reasons,
            f"Бинарная целевая метрика: {outcome!r}.",
            f"Доля положительного класса: {_round_float(positive_rate)}.",
            f"Главный исследуемый фактор: {main_predictor!r}.",
            f"Отложенный ROC-AUC: {validation.get('roc_auc', 'недостаточно данных')}; PR-AUC: {validation.get('pr_auc', 'недостаточно данных')}.",
            "Результат предиктивный/ассоциативный, а не причинный.",
        ],
        "question": f"Насколько устойчива связь {main_predictor!r} с вероятностью события {outcome!r}?",
        "sample_size": int(len(work)),
        "metrics": {
            "outcome": outcome,
            "main_predictor": main_predictor,
            "reference_group": reference,
            "controls": controls,
            "positive_rate": _round_float(positive_rate),
            "events_per_parameter": _round_float(events_per_parameter),
            "fit": {
                "converged": adjusted["converged"],
                "matrix_rank": adjusted["matrix_rank"],
                "parameters": int(adjusted_design.shape[1]),
                "max_std_error": adjusted["max_std_error"],
                "backend": adjusted["backend"],
                "uncertainty": adjusted["covariance_type"],
                "cluster_warning": adjusted["cluster_warning"],
            },
            "specification_ladder": [
                {"name": "Без корректировки", "parameters": len(crude_names), "brier_score": crude["brier_score"]},
                {"name": "С корректировкой", "parameters": len(adjusted_names), "brier_score": adjusted["brier_score"]},
            ],
            "primary_coefficient_stability": _logistic_primary_stability(crude, adjusted, main_terms),
            "subsample_stability": subsample_stability,
            "holdout_validation": validation,
            "coefficient_audit": adjusted["rows"],
            "sampling": sampling,
        },
        "predictors": [main_predictor, *controls],
        "blocking_reasons": instability_reasons,
        "uncertainty": {
            "available": not instability_reasons,
            "method": adjusted["covariance_type"] if not instability_reasons else "не интерпретируется после остановки",
            "confidence_level": 0.95 if not instability_reasons else None,
        },
        "practical_significance": "Смотрите на odds ratio вместе с исходной частотой события, калибровкой вероятностей и устойчивостью между спецификациями.",
        "result_table": rows if not instability_reasons else [{"decision": "остановить", "reason": reason} for reason in instability_reasons],
        "chart": [
            {"label": f"{row['specification']}: {row['term']}", "value": float(row["odds_ratio"])}
            for row in rows
        ],
        "code": "\n".join(
            [
                "import statsmodels.formula.api as smf",
                "from patsy.contrasts import Treatment",
                f"work = df[{selected!r}].dropna().copy()",
                f"formula = {formula!r}",
                f"model = smf.logit(formula, data=work){covariance_code}",
                "result = model.summary2().tables[1]",
                "result['odds_ratio'] = np.exp(result['Coef.'])",
            ]
        ),
        "how_to_read": [
            "Odds ratio выше 1 означает ассоциацию с большей вероятностью события; ниже 1 — с меньшей.",
            "Сначала сравните главный odds ratio без корректировки и после небольшого набора контролей.",
            "Качество вероятностей читайте по отложенным ROC-AUC, PR-AUC, Brier score и калибровочным группам.",
        ],
        "cautions": [
            "Коэффициенты и odds ratio не являются причинными эффектами.",
            "Поля, измеренные после события, создают утечку и должны быть исключены.",
            "При редком событии PR-AUC содержательнее accuracy и часто содержательнее ROC-AUC.",
            "Кластерные интервалы используют нормальную аппроксимацию; малое число кластеров требует отдельной проверки.",
            "Если использована выборка из большого датафрейма, проверьте устойчивость на другой случайной выборке.",
        ],
    }


def _cluster_meat(scores: np.ndarray, clusters: pd.Series):
    """Суммируем вклады по кластерам за один проход по каждому столбцу."""
    codes, groups = pd.factorize(clusters)
    codes += 1  # Нулевая корзина для пропущенных ключей.
    totals = np.empty((len(groups), scores.shape[1]))
    for j in range(scores.shape[1]):
        totals[:, j] = np.bincount(codes, weights=scores[:, j], minlength=len(groups) + 1)[1:]
    return totals.T @ totals, len(groups)


def _fit_logistic_specification(
    y: np.ndarray,
    design: np.ndarray,
    names: list[str],
    *,
    clusters: pd.Series | None,
) -> dict[str, Any] | None:
    """Оценивает логистическую модель и sandwich-неопределённость."""
    beta = np.zeros(design.shape[1], dtype=float)
    converged = False
    for iteration in range(1, 81):
        probability = 1 / (1 + np.exp(-np.clip(design @ beta, -30, 30)))
        weights = np.maximum(probability * (1 - probability), 1e-6)
        working = design @ beta + (y - probability) / weights
        weighted_x = design * np.sqrt(weights)[:, None]
        weighted_y = working * np.sqrt(weights)
        new_beta = _safe_lstsq(weighted_x, weighted_y)
        if new_beta is None:
            return None
        if float(np.max(np.abs(new_beta - beta))) < 1e-7:
            beta = new_beta
            converged = True
            break
        beta = new_beta
    probability = 1 / (1 + np.exp(-np.clip(design @ beta, -30, 30)))
    weights = np.maximum(probability * (1 - probability), 1e-6)
    bread = np.linalg.pinv(design.T @ (design * weights[:, None]))
    leverage = np.clip(np.sum((design @ bread) * design * weights[:, None], axis=1), 0, 0.999999)
    score_rows = design * (y - probability)[:, None]
    cluster_warning = _cluster_warning(clusters)
    if clusters is not None and _safe_nunique(clusters, dropna=True) >= CAUSAL_HEURISTIC_THRESHOLDS["cluster_min_warning"]:
        meat, count = _cluster_meat(score_rows, clusters)
        covariance = bread @ meat @ bread * (count / (count - 1))
        covariance_type = f"кластерные sandwich-интервалы по {clusters.name!r} с нормальной аппроксимацией"
        if cluster_warning["decision"] == "warning":
            covariance_type += "; мало кластеров, используйте bootstrap по кластерам"
    else:
        scaled_scores = score_rows / (1 - leverage)[:, None]
        covariance = bread @ (scaled_scores.T @ scaled_scores) @ bread
        covariance_type = "HC3-подобные sandwich-интервалы с нормальной аппроксимацией"
    std_errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    rows = []
    coefficient_map = {}
    for name, coef, std_error in zip(names, beta, std_errors):
        low = float(coef - 1.96 * std_error)
        high = float(coef + 1.96 * std_error)
        row = {
            "term": name,
            "coef": _round_float(coef),
            "std_error": _round_float(std_error),
            "p_value": _round_float(math.erfc(abs(float(coef / std_error)) / math.sqrt(2)) if std_error > 0 else 1.0),
            "ci_low": _round_float(low),
            "ci_high": _round_float(high),
            "odds_ratio": _round_float(math.exp(float(np.clip(coef, -20, 20)))),
            "odds_ratio_ci_low": _round_float(math.exp(float(np.clip(low, -20, 20)))),
            "odds_ratio_ci_high": _round_float(math.exp(float(np.clip(high, -20, 20)))),
        }
        rows.append(row)
        coefficient_map[name] = row
    return {
        "rows": rows,
        "coefficient_map": coefficient_map,
        "beta": beta,
        "probability": probability,
        "brier_score": _round_float(float(np.mean((probability - y) ** 2))),
        "converged": converged,
        "iterations": iteration,
        "matrix_rank": int(np.linalg.matrix_rank(design)),
        "max_std_error": _round_float(float(np.max(std_errors))),
        "max_abs_coef": float(np.max(np.abs(beta))),
        "backend": "NumPy IRLS",
        "covariance_type": covariance_type,
        "cluster_warning": cluster_warning,
    }


def _stopped_logistic_pipeline(
    outcome: str,
    blocked_predictors: dict[str, str],
) -> dict[str, Any]:
    """Останавливает логистику, если найден вероятный leakage или производный фактор."""
    reasons = [
        f"Поле {name!r}: {reason}."
        for name, reason in blocked_predictors.items()
    ]
    return {
        "id": "logistic",
        "title": "Навигатор остановил Logistic Regression",
        "method": "Logistic Regression",
        "claim_type": "predictive",
        "status": "stopped",
        "score": 15,
        "score_reasons": reasons,
        "blocking_reasons": reasons,
        "question": f"Можно ли честно моделировать вероятность события {outcome!r} без утечки?",
        "sample_size": 0,
        "metrics": {
            "outcome": outcome,
            "blocked_fields": len(blocked_predictors),
            "coefficients_interpretable": False,
        },
        "result_table": [
            {"field": name, "decision": "исключить", "reason": reason}
            for name, reason in blocked_predictors.items()
        ],
        "chart": [],
        "code": "# Logistic Regression остановлена: исключите производные от результата и post-outcome поля.",
        "how_to_read": ["Это методологическая остановка до оценки коэффициентов."],
        "cautions": ["Не интерпретировать odds ratio модели с утечкой."],
    }


def _find_unsafe_logistic_predictors(
    df: pd.DataFrame,
    outcome: str,
    predictors: list[str],
) -> dict[str, str]:
    """Ищет поля, почти напрямую кодирующие бинарный результат."""
    blocked: dict[str, str] = {}
    outcome_values = sorted(_safe_unique_values(df[outcome], dropna=True), key=lambda value: str(value))
    if len(outcome_values) != 2:
        return blocked
    for predictor in predictors:
        if _is_explicit_formula_pair(outcome, predictor) or _looks_like_formula_component(outcome, predictor):
            blocked[predictor] = "похоже на производную или вариант целевого события"
            continue
        pair = df[[outcome, predictor]].dropna()
        if len(pair) < 30 or _safe_nunique(pair[predictor], dropna=True) <= 1:
            continue
        if _safe_nunique(pair[predictor], dropna=True) <= 20:
            outcome_counts = pair.groupby(predictor, observed=False)[outcome].agg(lambda series: _safe_nunique(series, dropna=True))
            if not outcome_counts.empty and int(outcome_counts.max()) == 1:
                blocked[predictor] = "каждое значение поля однозначно кодирует исход; вероятны leakage или perfect separation"
                continue
        if is_numeric_dtype(pair[predictor]):
            encoded_outcome = (pair[outcome] == outcome_values[-1]).astype(float)
            correlation = encoded_outcome.rank().corr(pair[predictor].astype(float).rank(), method="pearson")
            if not pd.isna(correlation) and abs(float(correlation)) >= FORMULA_LIKE_CORRELATION_THRESHOLD:
                blocked[predictor] = "почти идеально связано с целевым событием; вероятны leakage или separation"
    return blocked


def _logistic_primary_stability(
    crude: dict[str, Any],
    adjusted: dict[str, Any],
    main_terms: list[str],
) -> dict[str, Any]:
    """Сравнивает главный odds ratio между спецификациями."""
    rows = []
    warning = False
    for term in main_terms:
        crude_coef = float(crude["coefficient_map"][term]["coef"])
        adjusted_coef = float(adjusted["coefficient_map"][term]["coef"])
        relative_change = abs(adjusted_coef - crude_coef) / max(abs(crude_coef), 1e-9)
        sign_flip = crude_coef * adjusted_coef < 0
        warning = warning or sign_flip or relative_change >= 0.5
        rows.append({
            "term": term,
            "crude_odds_ratio": crude["coefficient_map"][term]["odds_ratio"],
            "adjusted_odds_ratio": adjusted["coefficient_map"][term]["odds_ratio"],
            "relative_log_odds_change": _round_float(relative_change),
            "sign_flip": sign_flip,
        })
    return {"decision": "warning" if warning else "ok", "rows": rows}


def _coefficient_subsample_stability(
    coefficients_by_seed: list[dict[str, Any]],
    main_terms: list[str],
    *,
    effect_name: str,
) -> dict[str, Any]:
    """Сводит несколько переоценок главного коэффициента на независимых подвыборках."""
    if not coefficients_by_seed:
        return {
            "calculated": False,
            "decision": "insufficient",
            "successful_fits": 0,
            "reason": "Не удалось получить ни одной успешной переоценки на подвыборках.",
        }
    rows = []
    unstable = False
    warning = False
    near_zero = False
    for term in main_terms:
        values = [
            float(item["coefficient_map"][term]["coef"])
            for item in coefficients_by_seed
            if term in item.get("coefficient_map", {})
        ]
        if len(values) < 3:
            rows.append({
                "term": term,
                "successful_fits": len(values),
                "decision": "insufficient",
            })
            warning = True
            continue
        signs = [1 if value > 0 else -1 if value < 0 else 0 for value in values]
        dominant_sign_share = max(signs.count(-1), signs.count(0), signs.count(1)) / len(signs)
        minimum = min(values)
        maximum = max(values)
        median = float(np.median(values))
        max_abs = max(abs(minimum), abs(maximum))
        relative_range = (maximum - minimum) / max(abs(median), 0.05)
        term_decision = "ok"
        if max_abs < 0.02:
            term_decision = "near_zero"
            near_zero = True
        elif dominant_sign_share < 0.8 or relative_range > 2.0:
            term_decision = "unstable"
            unstable = True
        elif relative_range > 1.0:
            term_decision = "warning"
            warning = True
        rows.append({
            "term": term,
            "decision": term_decision,
            "successful_fits": len(values),
            "sign_agreement_share": _round_float(dominant_sign_share),
            "coef_min": _round_float(minimum),
            "coef_median": _round_float(median),
            "coef_max": _round_float(maximum),
            "coef_std": _round_float(float(np.std(values, ddof=1))),
            "relative_log_effect_range": _round_float(relative_range),
            f"{effect_name}_min": _round_float(math.exp(float(np.clip(minimum, -20, 20)))),
            f"{effect_name}_median": _round_float(math.exp(float(np.clip(median, -20, 20)))),
            f"{effect_name}_max": _round_float(math.exp(float(np.clip(maximum, -20, 20)))),
        })
    if unstable:
        decision = "unstable"
    elif warning:
        decision = "warning"
    elif near_zero:
        decision = "near_zero"
    else:
        decision = "ok"
    return {
        "calculated": True,
        "decision": decision,
        "successful_fits": len(coefficients_by_seed),
        "seeds": [int(item["seed"]) for item in coefficients_by_seed],
        "sample_rows": int(coefficients_by_seed[0]["sample_rows"]),
        "rows": rows,
    }


def _logistic_subsample_stability(
    work_source: pd.DataFrame,
    *,
    outcome: str,
    positive_value: Any,
    main_predictor: str,
    controls: list[str],
    main_terms: list[str],
    reference: Any,
    entity: str | None,
    enabled: bool,
) -> dict[str, Any]:
    """Проверяет, не зависит ли главный odds ratio от конкретной подвыборки."""
    if not enabled:
        return {"calculated": False, "decision": "not_applicable", "reason": "Основной расчёт выполнен на полном наборе пригодных строк."}
    fits = []
    for seed in INFERENCE_STABILITY_RANDOM_STATES:
        sample, sampling = _apply_inference_row_policy(
            work_source,
            max_rows=min(INFERENCE_STABILITY_SAMPLE_ROWS, MAX_INFERENCE_ROWS),
            random_state=seed,
            stratify_by=outcome,
        )
        y = (sample[outcome] == positive_value).astype(float).to_numpy()
        if len(np.unique(y)) != 2:
            continue
        try:
            design, names, _, _ = _build_ols_design(sample, main_predictor, controls, reference=reference)
        except (TypeError, ValueError):
            continue
        clusters = sample[entity] if entity and entity in sample.columns and _safe_nunique(sample[entity], dropna=True) < len(sample) else None
        fit = _fit_logistic_specification(y, design, names, clusters=clusters)
        if fit and fit["converged"]:
            fit["seed"] = seed
            fit["sample_rows"] = sampling["analysis_rows"]
            fits.append(fit)
    result = _coefficient_subsample_stability(fits, main_terms, effect_name="odds_ratio")
    result["policy"] = "multi_seed_subsample_stability_for_large_inference"
    result["target_sample_rows"] = min(INFERENCE_STABILITY_SAMPLE_ROWS, MAX_INFERENCE_ROWS)
    return result


def _logistic_holdout_validation(
    work: pd.DataFrame,
    y: np.ndarray,
    design: np.ndarray,
    names: list[str],
    *,
    entity: str | None,
) -> dict[str, Any]:
    """Проверяет вероятности на детерминированной отложенной части данных."""
    rng = np.random.default_rng(42)
    if entity:
        units = _safe_drop_duplicates(work[[entity]], subset=[entity])[entity].to_numpy(copy=True)
        rng.shuffle(units)
        test_units = set(units[:max(1, int(len(units) * 0.2))])
        test_mask = work[entity].isin(test_units).to_numpy()
        split_type = f"по сущности {entity!r}"
    else:
        order = rng.permutation(len(work))
        test_mask = np.zeros(len(work), dtype=bool)
        test_mask[order[:max(10, int(len(work) * 0.2))]] = True
        split_type = "случайный фиксированный split"
    train_mask = ~test_mask
    if min(int(test_mask.sum()), int(train_mask.sum())) < design.shape[1] + 5:
        return {"calculated": False, "decision": "insufficient", "split": split_type}
    fit = _fit_logistic_specification(y[train_mask], design[train_mask], names, clusters=None)
    if not fit or not fit["converged"]:
        return {"calculated": False, "decision": "failed", "split": split_type}
    probability = 1 / (1 + np.exp(-np.clip(design[test_mask] @ fit["beta"], -30, 30)))
    actual = y[test_mask]
    positive_rate = float(actual.mean())
    calibration_rows = []
    bins = pd.qcut(pd.Series(probability), q=min(5, len(np.unique(probability))), duplicates="drop")
    for _, indices in pd.Series(range(len(probability))).groupby(bins, observed=False):
        idx = indices.to_numpy(dtype=int)
        calibration_rows.append({
            "n": int(len(idx)),
            "mean_probability": _round_float(float(probability[idx].mean())),
            "event_rate": _round_float(float(actual[idx].mean())),
        })
    calibration_error = float(np.average(
        [abs(float(row["mean_probability"]) - float(row["event_rate"])) for row in calibration_rows],
        weights=[row["n"] for row in calibration_rows],
    )) if calibration_rows else None
    predicted = probability >= 0.5
    return {
        "calculated": True,
        "decision": "warning" if calibration_error is not None and calibration_error >= 0.1 else "ok",
        "split": split_type,
        "train_rows": int(train_mask.sum()),
        "test_rows": int(test_mask.sum()),
        "positive_rate": _round_float(positive_rate),
        "accuracy": _round_float(float((predicted == actual).mean())),
        "baseline_accuracy": _round_float(max(positive_rate, 1 - positive_rate)),
        "roc_auc": _round_float(_binary_roc_auc(actual, probability)),
        "pr_auc": _round_float(_binary_pr_auc(actual, probability)),
        "brier_score": _round_float(float(np.mean((probability - actual) ** 2))),
        "calibration_error": _round_float(calibration_error),
        "rows": calibration_rows,
    }


def _binary_roc_auc(actual: np.ndarray, probability: np.ndarray) -> float:
    """Считает ROC-AUC через ранги без внешних зависимостей."""
    positives = actual == 1
    positive_count = int(positives.sum())
    negative_count = int((~positives).sum())
    if positive_count == 0 or negative_count == 0:
        return 0.5
    ranks = pd.Series(probability).rank(method="average").to_numpy(dtype=float)
    return float((ranks[positives].sum() - positive_count * (positive_count + 1) / 2) / (positive_count * negative_count))


def _binary_pr_auc(actual: np.ndarray, probability: np.ndarray) -> float:
    """Считает average precision как площадь ступенчатой precision-recall кривой."""
    positives = int(actual.sum())
    if positives == 0:
        return 0.0
    order = np.argsort(-probability)
    sorted_actual = actual[order]
    true_positive = np.cumsum(sorted_actual)
    precision = true_positive / np.arange(1, len(actual) + 1)
    return float(precision[sorted_actual == 1].sum() / positives)


def _interpret_logistic_coefficient(name: str, coefficient: float) -> str:
    if name == "const":
        return "Базовый log-odds при нулевых значениях признаков."
    direction = "более высокой" if coefficient > 0 else "более низкой"
    return f"Поле связано с {direction} вероятностью события; это не причинный эффект."


def _score_logistic_pipeline(
    rows: int,
    positive_rate: float,
    accuracy: float,
    baseline_accuracy: float,
    converged: bool,
) -> float:
    score = 45.0
    if rows >= 200:
        score += 10
    if 0.05 <= positive_rate <= 0.95:
        score += 15
    else:
        score -= 15
    if accuracy > baseline_accuracy + 0.02:
        score += 10
    if converged:
        score += 10
    return max(0.0, min(100.0, score))


def _build_poisson_pipeline(
    df: pd.DataFrame,
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> dict[str, Any] | None:
    """Строит компактный Poisson-маршрут для количества или частоты событий."""
    outcome = _first(roles["outcome_candidates"])
    if not outcome or _build_outcome_model(profile, roles)["family"] != "count":
        return None
    candidate_predictors = _dedupe([
        name
        for name in [*roles["treatment_candidates"][:1], *roles["control_candidates"][:7]]
        if name != outcome
        and name in df.columns
        and (
            name in profile["numeric_columns"]
            or name in profile["binary_columns"]
            or name in profile["categorical_columns"]
        )
    ])[:8]
    numeric_candidates = [
        name for name in candidate_predictors
        if name in profile["numeric_columns"] and is_numeric_dtype(df[name])
    ]
    blocked = _find_unsafe_predictors(df, outcome, numeric_candidates)
    blocked.update(
        _find_unsafe_categorical_predictors(
            df,
            outcome,
            [name for name in candidate_predictors if name not in numeric_candidates],
        )
    )
    exposure = _find_poisson_exposure(profile, exclude={outcome})
    safe_predictors = [
        name for name in candidate_predictors
        if name not in blocked and name != exposure
    ]
    if not safe_predictors:
        return _stopped_poisson_pipeline(outcome, blocked or {"predictors": "не найдены безопасные факторы"})

    main_predictor = safe_predictors[0]
    controls = [
        name for name in safe_predictors[1:]
        if name in profile["numeric_columns"] and is_numeric_dtype(df[name])
    ][:4]
    entity = _first(roles["panel_entity_candidates"])
    selected = _dedupe([outcome, main_predictor, *controls, *([exposure] if exposure else []), *([entity] if entity else [])])
    work_source = df[selected].dropna()
    if len(work_source) < 50:
        return None
    work, sampling = _apply_inference_row_policy(work_source)
    y = work[outcome].astype(float).to_numpy()
    integer_share = float(np.isclose(y, np.round(y), atol=1e-8).mean())
    if (y < 0).any() or integer_share < 0.98:
        return _stopped_poisson_pipeline(outcome, {"outcome": "целевая метрика не является неотрицательным целочисленным счётчиком"})
    offset = np.zeros(len(work), dtype=float)
    if exposure:
        exposure_values = pd.to_numeric(work[exposure], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(exposure_values).all() or (exposure_values <= 0).any():
            return _stopped_poisson_pipeline(outcome, {exposure: "exposure должен быть положительным во всех используемых строках"})
        offset = np.log(exposure_values)
    try:
        crude_design, crude_names, main_terms, reference = _build_ols_design(work, main_predictor, [])
        adjusted_design, adjusted_names, _, _ = _build_ols_design(work, main_predictor, controls, reference=reference)
    except (TypeError, ValueError):
        return None
    clusters = work[entity] if entity and _safe_nunique(work[entity], dropna=True) < len(work) else None
    crude = _fit_poisson_specification(y, crude_design, crude_names, offset=offset, clusters=clusters)
    adjusted = _fit_poisson_specification(y, adjusted_design, adjusted_names, offset=offset, clusters=clusters)
    if not crude or not adjusted:
        return None
    zero_share = float((y == 0).mean())
    stop_reasons = []
    if not adjusted["converged"]:
        stop_reasons.append("Poisson-регрессия не сошлась.")
    if adjusted["dispersion_ratio"] > 5:
        stop_reasons.append("Остаточная избыточная дисперсия слишком велика для обычной Poisson-регрессии.")
    if zero_share > 0.9:
        stop_reasons.append("Более 90% значений равны нулю; нужна отдельная модель для избытка нулей.")
    validation = _poisson_holdout_validation(
        work, y, adjusted_design, adjusted_names, offset=offset, entity=entity if clusters is not None else None
    )
    subsample_stability = _poisson_subsample_stability(
        work_source,
        outcome=outcome,
        main_predictor=main_predictor,
        controls=controls,
        main_terms=main_terms,
        reference=reference,
        exposure=exposure,
        entity=entity,
        enabled=bool(sampling.get("used")),
    )
    if subsample_stability["decision"] == "unstable":
        stop_reasons.append("Главный коэффициент нестабилен между независимыми подвыборками большого датафрейма.")
    rows = []
    if not stop_reasons:
        for specification_name, fit in [("Без корректировки", crude), ("С корректировкой", adjusted)]:
            for term in main_terms:
                row = dict(fit["coefficient_map"][term])
                row["specification"] = specification_name
                row["is_primary"] = True
                rows.append(row)
    main_formula = (
        f'C(Q("{main_predictor}"), Treatment(reference={reference!r}))'
        if reference is not None else f'Q("{main_predictor}")'
    )
    controls_formula = " + ".join(f'Q("{name}")' for name in controls)
    formula = f'Q("{outcome}") ~ {main_formula}' + (f" + {controls_formula}" if controls_formula else "")
    offset_code = f", offset=np.log(work[{exposure!r}])" if exposure else ""
    covariance_code = (
        f".fit(cov_type='cluster', cov_kwds={{'groups': work[{entity!r}]}})"
        if clusters is not None else ".fit(cov_type='HC3')"
    )
    status = "stopped" if stop_reasons else "ready"
    return {
        "id": "poisson",
        "title": "Исследование: компактная лестница Poisson Regression",
        "method": "Poisson Regression",
        "claim_type": "predictive",
        "status": status,
        "score": 15 if stop_reasons else 78 if adjusted["dispersion_ratio"] <= 2 else 62,
        "score_reasons": [
            *stop_reasons,
            f"Главный исследуемый фактор: {main_predictor!r}.",
            f"Остаточная Pearson dispersion: {adjusted['dispersion_ratio']}.",
            f"Exposure: {exposure!r}." if exposure else "Exposure не найден: моделируется количество на строку.",
        ],
        "blocking_reasons": stop_reasons,
        "question": f"Насколько устойчива связь {main_predictor!r} с ожидаемой частотой {outcome!r}?",
        "sample_size": int(len(work)),
        "metrics": {
            "outcome": outcome,
            "main_predictor": main_predictor,
            "reference_group": reference,
            "controls": controls,
            "exposure": exposure,
            "coefficient_scale": "исходная единица числового признака или сравнение с референсной категорией",
            "integer_share": _round_float(integer_share),
            "zero_share": _round_float(zero_share),
            "fit": {
                "converged": adjusted["converged"],
                "dispersion_ratio": adjusted["dispersion_ratio"],
                "backend": adjusted["backend"],
                "uncertainty": adjusted["covariance_type"],
                "cluster_warning": adjusted["cluster_warning"],
            },
            "specification_ladder": [
                {"name": "Без корректировки", "dispersion_ratio": crude["dispersion_ratio"]},
                {"name": "С корректировкой", "dispersion_ratio": adjusted["dispersion_ratio"]},
            ],
            "primary_coefficient_stability": _poisson_primary_stability(crude, adjusted, main_terms),
            "subsample_stability": subsample_stability,
            "holdout_validation": validation,
            "coefficient_audit": adjusted["rows"],
            "sampling": sampling,
        },
        "predictors": [main_predictor, *controls],
        "uncertainty": {
            "available": not stop_reasons,
            "method": adjusted["covariance_type"] if not stop_reasons else "не интерпретируется после остановки",
            "confidence_level": 0.95 if not stop_reasons else None,
        },
        "practical_significance": "IRR относится к множителю ожидаемого количества или частоты; обязательно учитывайте exposure и остаточную дисперсию.",
        "result_table": rows if not stop_reasons else [{"decision": "остановить", "reason": reason} for reason in stop_reasons],
        "chart": [{"label": f"{row['specification']}: {row['term']}", "value": float(row["incidence_rate_ratio"])} for row in rows],
        "code": "\n".join([
            "import numpy as np",
            "import statsmodels.formula.api as smf",
            "from patsy.contrasts import Treatment",
            f"work = df[{selected!r}].dropna().copy()",
            f"formula = {formula!r}",
            f"model = smf.poisson(formula, data=work{offset_code}){covariance_code}",
            "result = model.summary2().tables[1]",
            "result['incidence_rate_ratio'] = np.exp(result['Coef.'])",
        ]),
        "how_to_read": [
            "IRR выше 1 означает большую ожидаемую частоту события, ниже 1 — меньшую.",
            "Сначала сравните главный IRR между короткими спецификациями.",
            "После fit проверьте Pearson dispersion и отложенную ошибку относительно baseline.",
        ],
        "cautions": [
            "IRR не является причинным эффектом.",
            "Без exposure модель сравнивает количество на строку, а не частоту на единицу времени или возможностей.",
            "При сильной overdispersion используйте Negative Binomial; при избытке нулей проверьте hurdle или zero-inflated модель.",
        ],
    }


def _fit_poisson_specification(
    y: np.ndarray,
    design: np.ndarray,
    names: list[str],
    *,
    offset: np.ndarray,
    clusters: pd.Series | None,
) -> dict[str, Any] | None:
    """Оценивает Poisson GLM с offset и sandwich-неопределённостью."""
    beta = np.zeros(design.shape[1], dtype=float)
    beta[0] = math.log(max(float(y.sum() / np.exp(offset).sum()), 1e-8))
    converged = False
    for iteration in range(1, 81):
        linear = np.clip(offset + design @ beta, -20, 20)
        mean = np.exp(linear)
        working = design @ beta + (y - mean) / np.maximum(mean, 1e-8)
        weighted_x = design * np.sqrt(mean)[:, None]
        weighted_y = working * np.sqrt(mean)
        new_beta = _safe_lstsq(weighted_x, weighted_y)
        if new_beta is None:
            return None
        if float(np.max(np.abs(new_beta - beta))) < 1e-7:
            beta = new_beta
            converged = True
            break
        beta = new_beta
    mean = np.exp(np.clip(offset + design @ beta, -20, 20))
    bread = np.linalg.pinv(design.T @ (design * mean[:, None]))
    score_rows = design * (y - mean)[:, None]
    cluster_warning = _cluster_warning(clusters)
    if clusters is not None and _safe_nunique(clusters, dropna=True) >= CAUSAL_HEURISTIC_THRESHOLDS["cluster_min_warning"]:
        meat, count = _cluster_meat(score_rows, clusters)
        covariance = bread @ meat @ bread * (count / (count - 1))
        covariance_type = f"кластерные sandwich-интервалы по {clusters.name!r} с нормальной аппроксимацией"
        if cluster_warning["decision"] == "warning":
            covariance_type += "; мало кластеров, используйте bootstrap по кластерам"
    else:
        covariance = bread @ (score_rows.T @ score_rows) @ bread
        covariance_type = "sandwich-интервалы с нормальной аппроксимацией"
    std_errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    dispersion = float(np.sum((y - mean) ** 2 / np.maximum(mean, 1e-8)) / max(len(y) - design.shape[1], 1))
    rows = []
    coefficient_map = {}
    for name, coef, std_error in zip(names, beta, std_errors):
        low = float(coef - 1.96 * std_error)
        high = float(coef + 1.96 * std_error)
        row = {
            "term": name,
            "coef": _round_float(coef),
            "std_error": _round_float(std_error),
            "p_value": _round_float(math.erfc(abs(float(coef / std_error)) / math.sqrt(2)) if std_error > 0 else 1.0),
            "ci_low": _round_float(low),
            "ci_high": _round_float(high),
            "incidence_rate_ratio": _round_float(math.exp(float(np.clip(coef, -20, 20)))),
            "incidence_rate_ratio_ci_low": _round_float(math.exp(float(np.clip(low, -20, 20)))),
            "incidence_rate_ratio_ci_high": _round_float(math.exp(float(np.clip(high, -20, 20)))),
        }
        rows.append(row)
        coefficient_map[name] = row
    return {
        "rows": rows,
        "coefficient_map": coefficient_map,
        "beta": beta,
        "predicted": mean,
        "converged": converged,
        "iterations": iteration,
        "dispersion_ratio": _round_float(dispersion),
        "backend": "NumPy Poisson IRLS",
        "covariance_type": covariance_type,
        "cluster_warning": cluster_warning,
    }


def _find_poisson_exposure(profile: dict[str, Any], *, exclude: set[str]) -> str | None:
    """Ищет положительную длительность или число возможностей для Poisson offset."""
    for name in profile["numeric_columns"]:
        if name in exclude:
            continue
        if re.search(r"(exposure|person_time|time_at_risk|days_observed|hours_observed|observation_days|opportunities)", name, re.I):
            return name
    return None


def _poisson_primary_stability(crude: dict[str, Any], adjusted: dict[str, Any], main_terms: list[str]) -> dict[str, Any]:
    rows = []
    warning = False
    for term in main_terms:
        crude_coef = float(crude["coefficient_map"][term]["coef"])
        adjusted_coef = float(adjusted["coefficient_map"][term]["coef"])
        change = abs(adjusted_coef - crude_coef) / max(abs(crude_coef), 1e-9)
        sign_flip = crude_coef * adjusted_coef < 0
        warning = warning or sign_flip or change >= 0.5
        rows.append({
            "term": term,
            "crude_irr": crude["coefficient_map"][term]["incidence_rate_ratio"],
            "adjusted_irr": adjusted["coefficient_map"][term]["incidence_rate_ratio"],
            "relative_log_rate_change": _round_float(change),
            "sign_flip": sign_flip,
        })
    return {"decision": "warning" if warning else "ok", "rows": rows}


def _poisson_subsample_stability(
    work_source: pd.DataFrame,
    *,
    outcome: str,
    main_predictor: str,
    controls: list[str],
    main_terms: list[str],
    reference: Any,
    exposure: str | None,
    entity: str | None,
    enabled: bool,
) -> dict[str, Any]:
    """Проверяет, не зависит ли главный IRR от конкретной подвыборки."""
    if not enabled:
        return {"calculated": False, "decision": "not_applicable", "reason": "Основной расчёт выполнен на полном наборе пригодных строк."}
    fits = []
    for seed in INFERENCE_STABILITY_RANDOM_STATES:
        sample, sampling = _apply_inference_row_policy(
            work_source,
            max_rows=min(INFERENCE_STABILITY_SAMPLE_ROWS, MAX_INFERENCE_ROWS),
            random_state=seed,
        )
        y = sample[outcome].astype(float).to_numpy()
        if (y < 0).any() or float(np.isclose(y, np.round(y), atol=1e-8).mean()) < 0.98:
            continue
        offset = np.zeros(len(sample), dtype=float)
        if exposure:
            exposure_values = pd.to_numeric(sample[exposure], errors="coerce").to_numpy(dtype=float)
            if not np.isfinite(exposure_values).all() or (exposure_values <= 0).any():
                continue
            offset = np.log(exposure_values)
        try:
            design, names, _, _ = _build_ols_design(sample, main_predictor, controls, reference=reference)
        except (TypeError, ValueError):
            continue
        clusters = sample[entity] if entity and entity in sample.columns and _safe_nunique(sample[entity], dropna=True) < len(sample) else None
        fit = _fit_poisson_specification(y, design, names, offset=offset, clusters=clusters)
        if fit and fit["converged"]:
            fit["seed"] = seed
            fit["sample_rows"] = sampling["analysis_rows"]
            fits.append(fit)
    result = _coefficient_subsample_stability(fits, main_terms, effect_name="irr")
    result["policy"] = "multi_seed_subsample_stability_for_large_inference"
    result["target_sample_rows"] = min(INFERENCE_STABILITY_SAMPLE_ROWS, MAX_INFERENCE_ROWS)
    return result


def _poisson_holdout_validation(
    work: pd.DataFrame,
    y: np.ndarray,
    design: np.ndarray,
    names: list[str],
    *,
    offset: np.ndarray,
    entity: str | None,
) -> dict[str, Any]:
    rng = np.random.default_rng(42)
    if entity:
        units = _safe_drop_duplicates(work[[entity]], subset=[entity])[entity].to_numpy(copy=True)
        rng.shuffle(units)
        test_units = set(units[:max(1, int(len(units) * 0.2))])
        test_mask = work[entity].isin(test_units).to_numpy()
        split = f"по сущности {entity!r}"
    else:
        order = rng.permutation(len(work))
        test_mask = np.zeros(len(work), dtype=bool)
        test_mask[order[:max(10, int(len(work) * 0.2))]] = True
        split = "случайный фиксированный split"
    train_mask = ~test_mask
    if min(int(test_mask.sum()), int(train_mask.sum())) < design.shape[1] + 5:
        return {"calculated": False, "decision": "insufficient", "split": split}
    fit = _fit_poisson_specification(y[train_mask], design[train_mask], names, offset=offset[train_mask], clusters=None)
    if not fit or not fit["converged"]:
        return {"calculated": False, "decision": "failed", "split": split}
    predicted = np.exp(np.clip(offset[test_mask] + design[test_mask] @ fit["beta"], -20, 20))
    actual = y[test_mask]
    mae = float(np.mean(np.abs(actual - predicted)))
    baseline_rate = float(y[train_mask].sum() / np.exp(offset[train_mask]).sum())
    baseline = np.exp(offset[test_mask]) * baseline_rate
    baseline_mae = float(np.mean(np.abs(actual - baseline)))
    deviance_terms = predicted.copy()
    positive = actual > 0
    deviance_terms[positive] = (
        actual[positive] * np.log(actual[positive] / np.maximum(predicted[positive], 1e-8))
        - (actual[positive] - predicted[positive])
    )
    deviance = float(2 * deviance_terms.sum())
    return {
        "calculated": True,
        "decision": "ok" if mae <= baseline_mae else "warning",
        "split": split,
        "test_rows": int(test_mask.sum()),
        "mae": _round_float(mae),
        "baseline_mae": _round_float(baseline_mae),
        "mean_poisson_deviance": _round_float(deviance / max(int(test_mask.sum()), 1)),
    }


def _stopped_poisson_pipeline(outcome: str, blocked: dict[str, str]) -> dict[str, Any]:
    reasons = [f"Поле {name!r}: {reason}." for name, reason in blocked.items()]
    return {
        "id": "poisson",
        "title": "Навигатор остановил Poisson Regression",
        "method": "Poisson Regression",
        "claim_type": "predictive",
        "status": "stopped",
        "score": 15,
        "score_reasons": reasons,
        "blocking_reasons": reasons,
        "question": f"Можно ли честно моделировать частоту {outcome!r} через Poisson?",
        "sample_size": 0,
        "metrics": {"outcome": outcome, "coefficients_interpretable": False},
        "result_table": [{"field": name, "decision": "исключить", "reason": reason} for name, reason in blocked.items()],
        "chart": [],
        "code": "# Poisson Regression остановлена: проверьте счётчик, exposure, дисперсию и утечки.",
        "how_to_read": ["Это остановка до публикации IRR."],
        "cautions": ["Не интерпретировать IRR остановленной модели."],
    }


def _build_ols_pipeline(
    df: pd.DataFrame,
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> dict[str, Any] | None:
    """Строит компактную лестницу OLS-спецификаций вокруг одного главного фактора."""
    outcome = _first(roles["outcome_candidates"])
    if not outcome or outcome not in profile["numeric_columns"]:
        return None
    outcome_family = _build_outcome_model(profile, roles)["family"]

    candidate_predictors = [
        name
        for name in [*roles["treatment_candidates"][:1], *roles["control_candidates"][:6]]
        if name != outcome
        and name in df.columns
        and (
            name in profile["numeric_columns"]
            or name in profile["binary_columns"]
            or name in profile["categorical_columns"]
        )
    ]
    candidate_predictors = _dedupe(candidate_predictors)[:7]
    numeric_candidates = [
        name for name in candidate_predictors
        if name in profile["numeric_columns"] and is_numeric_dtype(df[name])
    ]
    blocked_predictors = _find_unsafe_predictors(df, outcome, numeric_candidates)
    blocked_predictors.update(
        _find_unsafe_categorical_predictors(
            df,
            outcome,
            [name for name in candidate_predictors if name not in numeric_candidates],
        )
    )
    safe_predictors = [name for name in candidate_predictors if name not in blocked_predictors]
    if outcome_family != "continuous":
        if blocked_predictors:
            return _stopped_ols_pipeline(outcome, candidate_predictors, blocked_predictors)
        return None
    if blocked_predictors and len(safe_predictors) < 2:
        return _stopped_ols_pipeline(outcome, candidate_predictors, blocked_predictors)
    if not safe_predictors:
        return None

    main_predictor = safe_predictors[0]
    controls = [
        name
        for name in safe_predictors[1:]
        if name in profile["numeric_columns"]
    ][:4]
    entity = _first(roles["panel_entity_candidates"])
    selected = _dedupe([outcome, main_predictor, *controls, *([entity] if entity else [])])
    work = df[selected].dropna().copy()
    if len(work) <= len(controls) + 8:
        return None

    try:
        crude_design, crude_names, main_terms, reference = _build_ols_design(
            work,
            main_predictor,
            [],
        )
        adjusted_design, adjusted_names, _, _ = _build_ols_design(
            work,
            main_predictor,
            controls,
            reference=reference,
        )
    except (TypeError, ValueError):
        return None
    clusters = work[entity] if entity and _safe_nunique(work[entity], dropna=True) < len(work) else None
    y = work[outcome].astype(float).to_numpy()
    crude = _fit_ols_specification(y, crude_design, crude_names, clusters=clusters)
    adjusted = _fit_ols_specification(y, adjusted_design, adjusted_names, clusters=clusters)
    if not crude or not adjusted:
        return None

    rows = []
    for specification_name, fit in [
        ("Без корректировки", crude),
        ("С корректировкой", adjusted),
    ]:
        for term in main_terms:
            if term not in fit["coefficient_map"]:
                continue
            row = dict(fit["coefficient_map"][term])
            row["specification"] = specification_name
            row["is_primary"] = True
            rows.append(row)
    stability = _ols_primary_stability(crude, adjusted, main_terms)
    diagnostics = _ols_diagnostics(
        y,
        adjusted_design,
        adjusted,
        rows_used=len(work),
        original_rows=len(df),
    )
    calculation_stopped = bool(
        adjusted["condition_number"] >= 1_000_000
        or diagnostics["decision"] == "failed"
    )
    if calculation_stopped:
        rows = [{"decision": "остановить", "reason": "OLS не прошёл диагностику численной устойчивости или влияния выбросов."}]

    covariance_code = (
        f".fit(cov_type='cluster', cov_kwds={{'groups': work[{entity!r}]}})"
        if clusters is not None
        else ".fit(cov_type='HC3')"
    )
    main_formula = (
        f'C(Q("{main_predictor}"), Treatment(reference={reference!r}))'
        if reference is not None
        else f'Q("{main_predictor}")'
    )
    controls_formula = " + ".join(f'Q("{name}")' for name in controls)
    adjusted_formula = f'Q("{outcome}") ~ {main_formula}'
    if controls_formula:
        adjusted_formula += f" + {controls_formula}"
    code = "\n".join(
        [
            "import statsmodels.formula.api as smf",
            "from patsy.contrasts import Treatment",
            "",
            f"columns = {selected!r}",
            "work = df[columns].dropna().copy()",
            f"main = {main_predictor!r}",
            f"controls = {controls!r}",
            f"formula = {adjusted_formula!r}",
            f"model = smf.ols(formula, data=work){covariance_code}",
            "model.summary2().tables[1]",
        ]
    )

    return {
        "id": "ols",
        "title": "Исследование: компактная лестница OLS",
        "method": "OLS",
        "status": "stopped" if calculation_stopped else "ready",
        "score": 20 if calculation_stopped else _score_ols_pipeline(adjusted["r_squared"], len(work), [main_predictor, *controls], blocked_predictors),
        "score_reasons": [
            f"Использовано {len(work)} строк после удаления пропусков.",
            f"Главный исследуемый фактор: {main_predictor!r}.",
            f"Добавлено контролей: {len(controls)}; формула намеренно остаётся компактной.",
            f"Неопределённость: {adjusted['covariance_type']}.",
        ],
        "blocking_reasons": ["OLS не прошёл диагностику численной устойчивости или влияния выбросов."] if calculation_stopped else [],
        "question": f"Насколько устойчива связь {main_predictor!r} с {outcome!r} после компактной корректировки?",
        "sample_size": int(len(work)),
        "metrics": {
            "outcome": outcome,
            "main_predictor": main_predictor,
            "reference_group": reference,
            "controls": controls,
            "rows_used": int(len(work)),
            "rows_retained_share": _round_float(len(work) / max(len(df), 1)),
            "r_squared": adjusted["r_squared"],
            "predictors": len(adjusted_names) - 1,
            "uncertainty": {
                "type": adjusted["covariance_type"],
                "cluster_column": entity if clusters is not None else None,
                "clusters": _safe_nunique(clusters, dropna=True) if clusters is not None else None,
                "cluster_warning": adjusted["cluster_warning"],
            },
            "specification_ladder": [
                {"name": "Без корректировки", "r_squared": crude["r_squared"], "predictors": len(crude_names) - 1},
                {"name": "С корректировкой", "r_squared": adjusted["r_squared"], "predictors": len(adjusted_names) - 1},
            ],
            "primary_coefficient_stability": stability,
            "diagnostics": diagnostics,
            "coefficient_audit": adjusted["rows"],
        },
        "result_table": rows,
        "uncertainty": {
            "available": not calculation_stopped,
            "method": adjusted["covariance_type"] if not calculation_stopped else "не интерпретируется после остановки",
            "confidence_level": 0.95 if not calculation_stopped else None,
        },
        "practical_significance": "Сравните размер главного коэффициента с предметно значимым порогом и проверьте его устойчивость между двумя спецификациями.",
        "chart": [
            {"label": f"{row['specification']}: {row['term']}", "value": abs(float(row["coef"] or 0))}
            for row in rows
            if "coef" in row
        ],
        "code": code,
        "how_to_read": [
            "Сначала сравните главный коэффициент без корректировки и после добавления небольшого набора контролей.",
            "Сильная смена знака или размера означает чувствительность результата к спецификации.",
            f"Интервалы рассчитаны как {adjusted['covariance_type']}.",
            "Если доверительный интервал пересекает ноль, вывод лучше считать слабым.",
        ],
        "cautions": [
            "Это не доказывает причинность.",
            "Автоматический выбор контролей не доказывает, что они измерены до главного фактора и не являются медиаторами.",
            "Категориальные служебные fixed effects автоматически не добавляются, чтобы формула оставалась читаемой.",
            "Кластерные интервалы используют нормальную аппроксимацию; при малом числе кластеров нужен специализированный sensitivity-анализ.",
            "При большой доле влиятельных наблюдений сравните результат с робастной или квантильной регрессией.",
            *[
                f"Исключено поле {name!r}: {reason}"
                for name, reason in blocked_predictors.items()
            ],
        ],
    }


def _build_ols_design(
    work: pd.DataFrame,
    main_predictor: str,
    controls: list[str],
    *,
    reference: Any = None,
) -> tuple[np.ndarray, list[str], list[str], Any]:
    """Кодирует главный фактор и небольшой набор числовых контролей для OLS."""
    main = work[main_predictor]
    if _safe_nunique(main, dropna=True) < 2:
        raise ValueError("Главный фактор должен содержать минимум два уровня.")
    if is_numeric_dtype(main) and _safe_nunique(main, dropna=True) > 2:
        main_frame = pd.DataFrame({main_predictor: main.astype(float)}, index=work.index)
        main_terms = [main_predictor]
        reference = None
    elif _safe_nunique(main, dropna=True) <= 8:
        if reference is None:
            reference = _safe_value_counts(main, dropna=True).index[0]
        categories = [reference, *[value for value in sorted(_safe_unique_values(main, dropna=True), key=lambda value: str(value)) if value != reference]]
        categorical = pd.Categorical(main, categories=categories)
        main_frame = pd.get_dummies(categorical, prefix=main_predictor, prefix_sep="[T.", drop_first=True, dtype=float)
        main_frame.columns = [f"{name}]" for name in main_frame.columns]
        main_frame.index = work.index
        main_terms = main_frame.columns.tolist()
    else:
        raise ValueError("Главный категориальный фактор имеет слишком много уровней для компактного OLS.")
    control_frame = work[controls].astype(float) if controls else pd.DataFrame(index=work.index)
    frame = pd.concat([main_frame, control_frame], axis=1)
    design = np.column_stack([np.ones(len(frame)), frame.to_numpy(dtype=float)])
    return design, ["const", *frame.columns.tolist()], main_terms, reference


def _fit_ols_specification(
    y: np.ndarray,
    design: np.ndarray,
    names: list[str],
    *,
    clusters: pd.Series | None,
) -> dict[str, Any] | None:
    """Оценивает OLS с кластерными ошибками либо HC3."""
    try:
        beta = _block_lstsq(design, y)
        if beta is None:
            return None
        fitted = design @ beta
        residuals = y - fitted
        bread = np.linalg.pinv(design.T @ design)
        leverage = np.empty(len(y))
        for start in range(0, len(y), 65536):
            block = design[start:start + 65536]
            leverage[start:start + len(block)] = np.clip(np.sum((block @ bread) * block, axis=1), 0, 0.999999)
        cluster_warning = _cluster_warning(clusters)
        if clusters is not None and _safe_nunique(clusters, dropna=True) >= CAUSAL_HEURISTIC_THRESHOLDS["cluster_min_warning"]:
            codes, groups = pd.factorize(clusters)
            scores = np.zeros((len(groups) + 1, design.shape[1]))
            for j in range(design.shape[1]):
                scores[:, j] = np.bincount(codes + 1, weights=design[:, j] * residuals, minlength=len(groups) + 1)
            meat = scores[1:].T @ scores[1:]
            cluster_count = _safe_nunique(clusters, dropna=True)
            correction = (cluster_count / (cluster_count - 1)) * ((len(y) - 1) / max(len(y) - design.shape[1], 1))
            covariance = bread @ meat @ bread * correction
            covariance_type = f"кластерные ошибки по {clusters.name!r} с нормальной аппроксимацией"
            if cluster_warning["decision"] == "warning":
                covariance_type += "; мало кластеров, используйте bootstrap по кластерам"
        else:
            scaled = residuals / (1 - leverage)
            meat = np.zeros_like(bread)
            for start in range(0, len(y), 65536):
                sl = slice(start, start + 65536)
                meat += design[sl].T @ ((scaled[sl] ** 2)[:, None] * design[sl])
            covariance = bread @ meat @ bread
            covariance_type = "HC3 с нормальной аппроксимацией"
        std_errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    except np.linalg.LinAlgError:
        return None
    total = float(((y - y.mean()) @ (y - y.mean())))
    rss = float(residuals @ residuals)
    r_squared = 0.0 if total == 0 else 1 - rss / total
    rows = []
    coefficient_map = {}
    for name, coef, std_error in zip(names, beta, std_errors):
        statistic = 0.0 if std_error == 0 else float(coef / std_error)
        p_value = math.erfc(abs(statistic) / math.sqrt(2))
        row = {
            "term": name,
            "coef": _round_float(coef),
            "std_error": _round_float(std_error),
            "p_value": _round_float(p_value),
            "ci_low": _round_float(coef - 1.96 * std_error),
            "ci_high": _round_float(coef + 1.96 * std_error),
        }
        rows.append(row)
        coefficient_map[name] = row
    scaled_design = design.copy()
    if design.shape[1] > 1:
        std = scaled_design[:, 1:].std(axis=0)
        std[std == 0] = 1
        scaled_design[:, 1:] = (scaled_design[:, 1:] - scaled_design[:, 1:].mean(axis=0)) / std
    return {
        "rows": rows,
        "coefficient_map": coefficient_map,
        "r_squared": _round_float(r_squared),
        "condition_number": float(np.linalg.cond(scaled_design)),
        "covariance_type": covariance_type,
        "cluster_warning": cluster_warning,
        "residuals": residuals,
        "fitted": fitted,
        "leverage": leverage,
    }


def _ols_primary_stability(
    crude: dict[str, Any],
    adjusted: dict[str, Any],
    main_terms: list[str],
) -> dict[str, Any]:
    """Сравнивает главный коэффициент между короткими спецификациями."""
    rows = []
    warning = False
    for term in main_terms:
        crude_coef = float(crude["coefficient_map"][term]["coef"])
        adjusted_coef = float(adjusted["coefficient_map"][term]["coef"])
        denominator = max(abs(crude_coef), 1e-9)
        relative_change = abs(adjusted_coef - crude_coef) / denominator
        sign_flip = crude_coef * adjusted_coef < 0
        warning = warning or sign_flip or relative_change >= 0.5
        rows.append({
            "term": term,
            "crude_coef": _round_float(crude_coef),
            "adjusted_coef": _round_float(adjusted_coef),
            "relative_change": _round_float(relative_change),
            "sign_flip": sign_flip,
        })
    return {"decision": "warning" if warning else "ok", "rows": rows}


def _ols_diagnostics(
    y: np.ndarray,
    design: np.ndarray,
    fit: dict[str, Any],
    *,
    rows_used: int,
    original_rows: int,
) -> dict[str, Any]:
    """Публикует компактные диагностики устойчивости OLS."""
    residuals = fit["residuals"]
    raw_residual_std = float(np.std(residuals))
    near_perfect_fit = raw_residual_std <= 1e-9
    residual_std = raw_residual_std or 1.0
    leverage_threshold = 2 * design.shape[1] / max(len(y), 1)
    influential = (np.abs(residuals) > 3 * residual_std) | (fit["leverage"] > leverage_threshold)
    influential_share = float(influential.mean())
    skewness = float(np.mean(((residuals - residuals.mean()) / residual_std) ** 3))
    failed = (
        fit["condition_number"] >= 1_000_000
        or (influential_share >= 0.20 and not near_perfect_fit)
    )
    warning = (
        influential_share >= 0.05
        or abs(skewness) >= 2
        or rows_used / max(original_rows, 1) < 0.7
    )
    return {
        "condition_number_standardized": _round_float(fit["condition_number"]),
        "influential_share": _round_float(influential_share),
        "residual_std": _round_float(raw_residual_std),
        "near_perfect_fit": near_perfect_fit,
        "residual_skewness": _round_float(skewness),
        "rows_retained_share": _round_float(rows_used / max(original_rows, 1)),
        "decision": "failed" if failed else "warning" if warning else "ok",
    }





