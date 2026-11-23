"""Правила публикации результатов и машинные причины остановки."""

from __future__ import annotations

import re
from typing import Any

from black_box_revelations_contracts import GovernanceContract
from black_box_revelations_common import _dedupe


INFERENTIAL_RESULT_FIELDS = {
    "estimate",
    "effect",
    "coef",
    "coef_standardized",
    "odds_ratio",
    "incidence_rate_ratio",
    "hazard_ratio",
    "risk_ratio",
    "risk_difference",
    "att",
    "ate",
    "late",
    "ci_low",
    "ci_high",
    "p_value",
    "std_error",
    "crude_coef",
    "adjusted_coef",
    "crude_odds_ratio",
    "adjusted_odds_ratio",
    "crude_irr",
    "adjusted_irr",
    "coef_min",
    "coef_median",
    "coef_max",
    "coef_std",
    "odds_ratio_min",
    "odds_ratio_median",
    "odds_ratio_max",
    "irr_min",
    "irr_median",
    "irr_max",
}


INFERENTIAL_METRIC_FIELDS = INFERENTIAL_RESULT_FIELDS | {
    "difference",
    "standardized_effect",
    "relative_difference",
    "pairwise_comparisons",
    "cuped",
    "did_estimate",
    "row_weighted_did_estimate",
    "cluster_uncertainty",
}


BLOCKING_REASON_RULES = [
    (
        "inconsistent_sequential_history",
        "последовательный анализ эксперимента",
        r"(последний p-value истории.*не совпадает|inconsistent sequential history)",
        "Пересобрать неизменяемую историю просмотров и сверить последний результат с текущим расчётом.",
    ),
    (
        "missing_sequential_history",
        "последовательный анализ эксперимента",
        r"(отсутствует полная история.*просмотр|история просмотров неполна)",
        "Передать фактические доли информации и p-value каждого выполненного просмотра.",
    ),
    (
        "unadjusted_repeated_looks",
        "последовательный анализ эксперимента",
        r"(повторн.*просмотр.*без sequential|repeated looks|peeking)",
        "Задать допустимый последовательный дизайн, границы остановки и историю фактических просмотров.",
    ),
    (
        "sample_ratio_mismatch",
        "рандомизация эксперимента",
        r"(srm|sample ratio mismatch|планов.*распределен.*не совпад)",
        "Проверить назначение групп, фильтрацию и потери наблюдений до интерпретации эффекта.",
    ),
    (
        "differential_attrition",
        "потери результата",
        r"(дифференциальн.*пропуск|пропуск.*результат.*групп|attrition)",
        "Проверить причины отсутствия результата по группам и определить стратегию анализа потерь.",
    ),
    (
        "sampling_required",
        "масштаб расчёта",
        r"(автоматическ.*сэмплинг.*запрещ|превышает лимит.*строк|sampling required)",
        "Настроить явную стратегию масштабируемого расчёта и проверить её статистические последствия.",
    ),
    (
        "weak_instrument",
        "идентификация",
        r"(слаб.*инструмент|f первого этапа)",
        "Найти более сильный и предметно обоснованный инструмент.",
    ),
    (
        "poor_overlap",
        "сравнимость групп",
        r"(слаб.*пересеч|плох.*overlap|общ.*support|экстремальн.*вес)",
        "Пересмотреть целевую популяцию, факторы сравнения или сбор данных.",
    ),
    (
        "insufficient_covariates",
        "факторы сравнения",
        r"(нет числовых факторов сравнения|недостаточно.*фактор)",
        "Добавить факторы, измеренные до воздействия, или отказаться от корректирующего метода.",
    ),
    (
        "insufficient_sample",
        "объём данных",
        r"(мало строк|недостаточно строк|слишком мало|нужно не менее|недостаточно наблюдений|одна из групп слишком мала)",
        "Собрать больше подходящих наблюдений или упростить постановку.",
    ),
    (
        "insufficient_variation",
        "вариация данных",
        r"(недостаточно.*вариац|почти не осталось вариации|констант|одна группа)",
        "Добавить вариативные наблюдения или выбрать другую постановку.",
    ),
    (
        "separation_or_rare_categories",
        "устойчивость классификации",
        r"(separation|редкие категории|экстремальн.*коэффициент|экстремальн.*стандартн)",
        "Объединить редкие категории, упростить модель или применить регуляризацию.",
    ),
    (
        "formula_like_predictor",
        "утечка и производные метрики",
        r"(идеально связан|формула или дубликат|формульн.*компонент)",
        "Исключить производные результаты и проверить происхождение метрик.",
    ),
    (
        "invalid_outcome",
        "целевая метрика",
        r"(целевая метрика не является|event должен|duration должен|счётчик|целочислен)",
        "Исправить определение или тип целевой метрики.",
    ),
    (
        "unstable_subsample_estimate",
        "устойчивость на подвыборках",
        r"(нестабил.*подвыбор|подвыбор.*нестабил|subsample.*unstable)",
        "Проверить несколько независимых подвыборок, масштабируемый backend или полный расчёт на агрегированном уровне.",
    ),
    (
        "diagnostic_failure",
        "диагностика метода",
        r"(не пройд.*провер.*параллельн|pre-trend|placebo-дат|не прош.*диагност|proportional hazards|ph.?диагност|баланс после|сильн.*дисбаланс.*до эксперимент|smd|совпадающ.*врем|ties|breslow)",
        "Устранить провал диагностики или выбрать другой метод.",
    ),
    (
        "invalid_time_structure",
        "временная структура",
        r"(временн.*не разобра|до и после|pre.?period|post.?period|дата(?!фрейм)|обратн.*переключ)",
        "Восстановить корректную временную ось и периоды исследования.",
    ),
    (
        "missing_assignment_rule",
        "идентификация",
        r"(явн.*порог|правил.*назначен|порог.*задан)",
        "Добавить явно заданный порог и подтвердить правило назначения воздействия.",
    ),
    (
        "insufficient_donors",
        "контрфактическая группа",
        r"(донор|donor)",
        "Добавить пригодных незатронутых доноров.",
    ),
    (
        "poor_pre_fit",
        "контрфактическая модель",
        r"(плохо воспроизводит|pre.?fit|rmspe)",
        "Улучшить донорский пул или отказаться от Synthetic Control.",
    ),
    (
        "unstable_estimate",
        "устойчивость оценки",
        r"(нестабил|неустойчив|чувствител|влиятельн|condition number|разброс)",
        "Проверить альтернативные спецификации и устойчивость результата.",
    ),
    (
        "rank_deficient_design",
        "численная устойчивость",
        r"(вырожден|rank.?deficien|singular|matrix rank)",
        "Убрать дублирующие или линейно зависимые признаки, упростить спецификацию и повторить расчёт.",
    ),
    (
        "convergence_failure",
        "численная устойчивость",
        r"(не сош|сходим|численно неустойчив)",
        "Упростить модель, проверить данные и повторить расчёт.",
    ),
    (
        "leakage_or_role_conflict",
        "роли и хронология",
        r"(утеч|leakage|конфликт рол|post.?treatment|формульн|производн)",
        "Исправить роли колонок и исключить признаки из будущего или производные результаты.",
    ),
    (
        "panel_design_requires_longitudinal_estimator",
        "структура панельных данных",
        r"(панельн.*дизайн|повторн.*строк.*времен|игнорирует динамику)",
        "Использовать DiD, event-study или другой продольный оценщик либо агрегировать валидный baseline-срез.",
    ),
    (
        "unsupported_structure",
        "структура данных",
        r"(нет .*структур|не найдены|не найден|нужен бинарный|нужны .*поля|не хватает)",
        "Добавить обязательные поля и подтвердить уровень наблюдения.",
    ),
]


def _redact_inferential_payload(value: Any) -> Any:
    """Удаляет оценки и интервалы из технического следа остановленного расчёта."""
    if isinstance(value, dict):
        return {
            key: _redact_inferential_payload(nested)
            for key, nested in value.items()
            if key not in INFERENTIAL_RESULT_FIELDS
        }
    if isinstance(value, list):
        return [_redact_inferential_payload(item) for item in value]
    return value


def normalize_blocking_reason(reason: str, *, source: str) -> dict[str, str]:
    """Преобразует свободный текст причины в стабильный машинный контракт."""
    text = str(reason).strip()
    for code, category, pattern, resolution in BLOCKING_REASON_RULES:
        if re.search(pattern, text, re.I):
            return {
                "code": code,
                "category": category,
                "message": text,
                "source": source,
                "resolution": resolution,
            }
    return {
        "code": "other_blocking_reason",
        "category": "прочее",
        "message": text,
        "source": source,
        "resolution": "Проверить диагностические метрики и уточнить постановку исследования.",
    }


def build_interpretation_contract(pipeline: dict[str, Any], publication_status: str) -> dict[str, Any]:
    """Разделяет вычисленный результат, допустимый вывод и запрещённую интерпретацию."""
    claim_type = str(pipeline.get("claim_type", "descriptive"))
    method = str(pipeline.get("method", "метод"))
    calculation_status = str(pipeline.get("calculation_status", pipeline.get("status", "draft")))
    if publication_status == "hidden":
        computed = f"{method}: расчёт остановлен или его результат скрыт."
        allowed = ["Можно анализировать только причины остановки и диагностические показатели."]
    elif calculation_status == "ready":
        computed = f"{method}: технический расчёт выполнен; таблица результата и неопределённость доступны."
        if claim_type == "causal candidate":
            allowed = ["Можно сообщить численную оценку как результат выбранного дизайна при явно перечисленных предпосылках."]
        elif claim_type == "predictive":
            allowed = ["Можно обсуждать качество прогноза на проверочной выборке и условные связи признаков."]
        else:
            allowed = ["Можно описывать найденные различия, распределения и ассоциации."]
    else:
        computed = f"{method}: доступен только черновой или диагностический результат."
        allowed = ["Можно использовать результат для планирования следующей проверки, но не как финальный вывод."]

    forbidden = list(pipeline.get("do_not_claim") or [])
    if claim_type == "causal candidate" and publication_status != "published":
        forbidden = _dedupe(
            [
                *forbidden,
                "Нельзя утверждать, что рассчитанная оценка является доказанным причинным эффектом.",
            ]
        )
    blocking_details = list(pipeline.get("blocking_reason_details") or [])
    next_steps = _dedupe(
        [str(item.get("resolution")) for item in blocking_details if item.get("resolution")]
        + list(pipeline.get("cautions") or [])[:2]
    )[:4]
    return {
        "computed_result": computed,
        "allowed_conclusions": allowed,
        "forbidden_conclusions": forbidden,
        "next_decision_steps": next_steps,
    }


def enforce_result_publication_contract(pipeline: dict[str, Any]) -> dict[str, Any]:
    """Единообразно определяет, можно ли публиковать и интерпретировать результат."""
    updated = dict(pipeline)
    status = str(updated.get("status", "draft"))
    safety_decision = str(updated.get("safety_decision", status))
    calculation_status = str(updated.get("calculation_status", status))
    claim_type = str(updated.get("claim_type", "descriptive"))
    blocked = status == "stopped" or safety_decision == "blocked" or calculation_status == "stopped"
    draft = status == "draft" or safety_decision == "draft" or calculation_status == "draft"
    causal_draft = claim_type == "causal candidate" and draft

    if blocked:
        publication_status = "hidden"
        interpretation_scope = "только причины остановки и диагностики"
    elif causal_draft:
        publication_status = "restricted"
        interpretation_scope = "численная оценка при неподтверждённых причинных предпосылках"
    elif draft:
        publication_status = "shown_with_caveats"
        interpretation_scope = "черновой результат для проверки устойчивости и предпосылок"
    else:
        publication_status = "published"
        interpretation_scope = "в пределах заявленного типа вывода"

    rows = list(updated.get("result_table") or [])
    has_inferential_rows = any(INFERENTIAL_RESULT_FIELDS & set(row) for row in rows)
    raw_reasons = _dedupe(
        [
            str(reason)
            for reason in (
                list(updated.get("blocking_reasons") or [])
                or list(updated.get("score_reasons") or []) if blocked else []
            )
            if str(reason).strip()
        ]
    )
    blocking_reason_details = [
        normalize_blocking_reason(
            reason,
            source="safety_matrix" if safety_decision == "blocked" and calculation_status != "stopped" else "pipeline",
        )
        for reason in raw_reasons
    ]
    updated["blocking_reasons"] = raw_reasons
    updated["blocking_reason_details"] = blocking_reason_details
    updated["blocking_reason_codes"] = _dedupe([item["code"] for item in blocking_reason_details])
    if blocked and has_inferential_rows:
        updated["diagnostic_result_table"] = _redact_inferential_payload(rows)
        reasons = list(updated.get("blocking_reasons") or updated.get("score_reasons") or [])
        updated["result_table"] = [
            {
                "решение": "результат скрыт",
                "причина": reason,
            }
            for reason in reasons[:4]
        ] or [{"решение": "результат скрыт", "причина": "Расчёт или интерпретация остановлены навигатором."}]
    if blocked:
        if updated.get("diagnostic_result_table"):
            updated["diagnostic_result_table"] = _redact_inferential_payload(
                updated["diagnostic_result_table"]
            )
        metrics = {
            key: value
            for key, value in dict(updated.get("metrics") or {}).items()
            if key not in INFERENTIAL_METRIC_FIELDS
        }
        for key in (
            "coefficient_audit",
            "primary_coefficient_stability",
            "subsample_stability",
        ):
            if key in metrics:
                metrics[key] = _redact_inferential_payload(metrics[key])
        updated["metrics"] = metrics
        updated["chart"] = []

    updated["effect_published"] = bool(updated.get("effect_estimated")) and publication_status != "hidden"
    updated["result_interpretable"] = publication_status != "hidden"
    updated["causal_interpretation_allowed"] = claim_type == "causal candidate" and safety_decision == "ready"
    updated["result_publication"] = {
        "status": publication_status,
        "interpretation_scope": interpretation_scope,
        "inferential_fields_detected": has_inferential_rows,
        "causal_interpretation_allowed": updated["causal_interpretation_allowed"],
    }
    updated["interpretation"] = build_interpretation_contract(updated, publication_status)
    updated["governance_contract"] = GovernanceContract.from_pipeline(updated).to_dict()
    return updated
