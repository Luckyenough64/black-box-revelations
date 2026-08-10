"""Маршрутизация исследовательских постановок для Black Box Revelations.

Модуль отвечает за выбор того, какие постановки считать основными, какие оставить
альтернативами и какие пайплайны поднять в HTML как featured. Здесь нет вычисления
статистических моделей и нет LLM-вызовов.
"""

from __future__ import annotations

import re
from typing import Any

from black_box_revelations_common import (
    _build_outcome_model,
    _dedupe,
    _first,
    _name_tokens,
)
from black_box_revelations_contracts import GovernanceContract


def build_research_specifications(
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> list[dict[str, Any]]:
    """Ранжирует постановки и выбирает ограниченный набор для расчётов."""
    outcomes = roles["outcome_candidates"][:4]
    treatments = roles["treatment_candidates"][:3] or [None]
    specifications: list[dict[str, Any]] = []
    for outcome_rank, outcome in enumerate(outcomes):
        for treatment_rank, treatment in enumerate(treatments):
            if treatment and outcome == treatment:
                continue
            score, reasons, cautions = score_research_specification(
                profile,
                roles,
                outcome,
                treatment,
                outcome_rank,
                treatment_rank,
            )
            specifications.append(
                {
                    "outcome": outcome,
                    "treatment": treatment,
                    "time": _first(roles["time_candidates"]),
                    "entity": _first(roles["panel_entity_candidates"]) or _first(roles["entity_candidates"]),
                    "outcome_family": _build_outcome_model(
                        profile,
                        roles_for_specification(roles, {"outcome": outcome, "treatment": treatment}),
                    )["family"],
                    "score": score,
                    "score_reasons": reasons,
                    "cautions": cautions,
                }
            )
    return finalize_research_specifications(specifications)


def finalize_research_specifications(specifications: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Сортирует постановки и проставляет статус расчётного маршрута."""
    specifications.sort(
        key=lambda item: (
            -float(item["score"]),
            str(item["outcome"]),
            str(item.get("treatment")),
        )
    )
    selected_indexes = select_specification_indexes(specifications, limit=3)
    for index, specification in enumerate(specifications[:8], start=1):
        selected = index - 1 in selected_indexes
        specification["specification_id"] = f"spec-{index}"
        specification["rank"] = index
        specification["selected_for_calculation"] = selected
        specification["status"] = (
            "primary_for_automatic_calculations"
            if index == 1
            else "selected_alternative"
            if selected
            else "alternative_hypothesis"
        )
        specification["caution"] = (
            "Постановка выбрана для отдельного автоматического расчёта."
            if selected
            else "Постановка сохранена как гипотеза, но не выбрана в текущий лимит расчётов."
        )
    return specifications[:8]


def merge_llm_research_specifications(
    specifications: list[dict[str, Any]],
    research_questions: list[dict[str, Any]],
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> list[dict[str, Any]]:
    """Добавляет LLM-постановки, не обходя обычное ранжирование и safety-слой."""
    existing = {
        (str(item.get("outcome")), str(item.get("treatment") or ""))
        for item in specifications
    }
    for question in research_questions:
        outcome = question.get("outcome")
        if not outcome:
            continue
        treatment = question.get("treatment")
        key = (str(outcome), str(treatment or ""))
        if key in existing:
            for item in specifications:
                if (str(item.get("outcome")), str(item.get("treatment") or "")) == key:
                    item.setdefault("llm_questions", []).append(question["question"])
                    item["source"] = "heuristic_and_llm_research_question"
                    item["score"] = min(100.0, float(item.get("score", 0)) + 4.0)
                    item.setdefault("score_reasons", []).append(
                        "LLM предложила близкий исследовательский вопрос; постановка остаётся под обычными safety-проверками."
                    )
            continue
        score, reasons, cautions = score_research_specification(
            profile,
            roles,
            str(outcome),
            str(treatment) if treatment else None,
            0,
            0,
        )
        reasons.append("Постановка добавлена из LLM-сгенерированного исследовательского вопроса.")
        cautions.append("LLM предлагает только вопрос; допустимость выводов решают детерминированные проверки.")
        specifications.append(
            {
                "outcome": str(outcome),
                "treatment": str(treatment) if treatment else None,
                "time": question.get("time") or _first(roles["time_candidates"]),
                "entity": question.get("entity") or _first(roles["panel_entity_candidates"]) or _first(roles["entity_candidates"]),
                "outcome_family": _build_outcome_model(
                    profile,
                    roles_for_specification(roles, {"outcome": outcome, "treatment": treatment}),
                )["family"],
                "score": min(100.0, score + 6.0),
                "score_reasons": reasons,
                "cautions": cautions,
                "source": "llm_research_question",
                "llm_questions": [question["question"]],
                "requested_method": question.get("method"),
            }
        )
        existing.add(key)
    return finalize_research_specifications(specifications)


def score_research_specification(
    profile: dict[str, Any],
    roles: dict[str, list[str]],
    outcome: str,
    treatment: str | None,
    outcome_rank: int,
    treatment_rank: int,
) -> tuple[float, list[str], list[str]]:
    """Считает эвристический рейтинг одной исследовательской постановки."""
    cards = {str(card["name"]): card for card in profile["column_cards"]}
    outcome_card = cards[outcome]
    score = 70.0 - outcome_rank * 8
    reasons = [f"Целевая метрика занимает место {outcome_rank + 1} среди гипотез о результате."]
    cautions = ["Рейтинг является эвристикой и не заменяет предметный выбор исследовательского вопроса."]
    if re.search(r"(outcome|target|result|conversion|success|churn|revenue|profit)", outcome, re.I):
        score += 8
        reasons.append("Название целевой метрики явно похоже на бизнес-результат.")
    if outcome_card.get("is_near_constant"):
        score -= 30
        cautions.append("Целевая метрика почти константна.")
    if float(outcome_card.get("missing_rate", 0)) >= 0.5:
        score -= 20
        cautions.append("В целевой метрике много пропусков.")
    if treatment:
        treatment_card = cards.get(treatment, {})
        score += max(0, 8 - treatment_rank * 3)
        reasons.append(f"Найден кандидат на воздействие {treatment!r}.")
        if treatment_card.get("kind") == "binary":
            score += 5
            reasons.append("Воздействие бинарное и подходит для сравнения групп.")
        if looks_like_outcome_derived_treatment(outcome, treatment):
            score -= 45
            cautions.append("Воздействие похоже на производную от целевой метрики.")
        if any(item.get("column") == treatment for item in roles.get("role_conflicts", [])):
            score -= 35
            cautions.append("Для воздействия найден конфликт ролей.")
    if roles.get("time_candidates"):
        score += 3
        reasons.append("Есть временная ось.")
    if roles.get("panel_entity_candidates"):
        score += 3
        reasons.append("Есть повторяющаяся единица наблюдения.")
    return round(max(0.0, min(100.0, score)), 2), reasons, cautions


def select_specification_indexes(
    specifications: list[dict[str, Any]],
    *,
    limit: int,
) -> set[int]:
    """Выбирает диверсифицированный набор постановок для расчёта."""
    if not specifications or limit <= 0:
        return set()
    selected = [0]
    used_outcomes = {str(specifications[0]["outcome"])}
    for index, specification in enumerate(specifications[1:], start=1):
        if len(selected) >= limit:
            break
        if float(specification.get("score", 0)) < 35:
            continue
        outcome = str(specification["outcome"])
        if outcome not in used_outcomes:
            selected.append(index)
            used_outcomes.add(outcome)
    for index in range(1, len(specifications)):
        if len(selected) >= limit:
            break
        if index not in selected and float(specifications[index].get("score", 0)) >= 35:
            selected.append(index)
    return set(selected)


def roles_for_specification(
    roles: dict[str, list[str]],
    specification: dict[str, Any],
) -> dict[str, list[str]]:
    """Поднимает outcome/treatment выбранной постановки на первое место в ролях."""
    local_roles = {key: list(value) for key, value in roles.items()}
    outcome = specification.get("outcome")
    treatment = specification.get("treatment")
    if outcome:
        local_roles["outcome_candidates"] = _dedupe([str(outcome), *roles["outcome_candidates"]])
    if treatment:
        local_roles["treatment_candidates"] = _dedupe([str(treatment), *roles["treatment_candidates"]])
    return local_roles


def annotate_pipelines_with_specification(
    pipelines: list[dict[str, Any]],
    specification: dict[str, Any],
    *,
    primary: bool,
) -> list[dict[str, Any]]:
    """Привязывает research pipeline к постановке и обновляет governance contract."""
    specification_id = str(specification.get("specification_id", "spec-1"))
    annotated = []
    for pipeline in pipelines:
        updated = dict(pipeline)
        if not primary:
            updated["id"] = f"{pipeline.get('id', 'pipeline')}--{specification_id}"
            contract = dict(updated.get("method_contract") or {})
            result = dict(contract.get("result") or {})
            result["pipeline_id"] = updated["id"]
            contract["result"] = result
            updated["method_contract"] = contract
        updated["specification_id"] = specification_id
        updated["research_specification"] = {
            "rank": specification.get("rank"),
            "outcome": specification.get("outcome"),
            "treatment": specification.get("treatment"),
            "score": specification.get("score"),
            "primary": primary,
        }
        updated["featured_in_html"] = False
        updated["governance_contract"] = GovernanceContract.from_pipeline(updated).to_dict()
        annotated.append(updated)
    return annotated


def mark_featured_pipelines(
    pipelines: list[dict[str, Any]],
    specifications: list[dict[str, Any]],
    *,
    limit: int,
) -> list[dict[str, Any]]:
    """Выбирает несколько пайплайнов для подробного показа в HTML."""
    selected_spec_ids = [
        str(specification["specification_id"])
        for specification in specifications
        if specification.get("selected_for_calculation")
    ]
    has_ab_design = any(
        pipeline.get("method") == "A/B Test"
        and pipeline.get("status") in {"ready", "draft"}
        for pipeline in pipelines
    )
    featured_ids: list[str] = []
    for specification_id in selected_spec_ids:
        candidates = [
            pipeline
            for pipeline in pipelines
            if pipeline.get("specification_id") == specification_id
            and pipeline.get("status") in {"ready", "draft"}
        ]
        if candidates:
            featured_ids.append(str(sorted(candidates, key=featured_pipeline_sort_key)[0].get("id")))
        if len(featured_ids) >= limit:
            break
    for pipeline in sorted(pipelines, key=featured_pipeline_sort_key):
        if len(featured_ids) >= limit:
            break
        if has_ab_design and pipeline.get("method") == "Logistic Regression" and pipeline.get("status") == "stopped":
            continue
        pipeline_id = str(pipeline.get("id"))
        if pipeline_id not in featured_ids:
            featured_ids.append(pipeline_id)
    stopped = sorted(
        [
            pipeline
            for pipeline in pipelines
            if pipeline.get("status") == "stopped"
            and pipeline.get("blocking_reasons")
            and set(pipeline.get("blocking_reason_codes") or []) != {"missing_assignment_rule"}
            and not (has_ab_design and pipeline.get("method") == "Logistic Regression")
        ],
        key=lambda pipeline: (
            -len(pipeline.get("blocking_reasons") or []),
            -float(pipeline.get("score", 0)),
        ),
    )
    if stopped and str(stopped[0].get("id")) not in featured_ids:
        if len(featured_ids) >= limit:
            featured_ids[-1] = str(stopped[0].get("id"))
        else:
            featured_ids.append(str(stopped[0].get("id")))
    return [
        {
            **pipeline,
            "featured_in_html": str(pipeline.get("id")) in featured_ids,
            "featured_rank": featured_ids.index(str(pipeline.get("id"))) + 1
            if str(pipeline.get("id")) in featured_ids
            else None,
        }
        for pipeline in pipelines
    ]


def build_pipeline_specification(
    pipeline: dict[str, Any],
    roles: dict[str, list[str]],
) -> dict[str, Any]:
    """Строит компактное описание постановки, которую реализует пайплайн."""
    metrics = pipeline.get("metrics") or {}
    outcome = metrics.get("outcome") or _first(roles.get("outcome_candidates", []))
    exposure = metrics.get("treatment")
    if not exposure and pipeline.get("claim_type") == "causal candidate":
        exposure = _first(roles.get("treatment_candidates", []))
    predictors = list(pipeline.get("predictors") or [])
    if not predictors:
        predictors = [
            str(row["term"])
            for row in pipeline.get("result_table") or []
            if row.get("term") not in {None, "const"}
        ]
    status = str(pipeline.get("status", "draft"))
    blocking_reasons = list(pipeline.get("blocking_reasons") or [])
    if status == "stopped" and not blocking_reasons:
        blocking_reasons = list(pipeline.get("score_reasons") or [])[:3]
    return {
        "method": str(pipeline.get("method", "")),
        "claim_type": str(pipeline.get("claim_type", "descriptive")),
        "outcome": outcome,
        "exposure": exposure,
        "predictors": predictors,
        "preflight_passed": status != "stopped",
        "blocking_reasons": blocking_reasons,
    }


def pipeline_sort_key(pipeline: dict[str, Any]) -> tuple[int, float]:
    """Сортирует пайплайны по готовности и внутреннему score."""
    status_rank = {"ready": 0, "draft": 1, "stopped": 2, "manual": 3}
    return (status_rank.get(str(pipeline.get("status", "draft")), 1), -float(pipeline.get("score", 0)))


def featured_pipeline_sort_key(pipeline: dict[str, Any]) -> tuple[int, int, float]:
    """Поднимает распознанный дизайн выше общих описательных альтернатив."""
    design_priority = {
        "A/B Test": 0,
        "Difference in Differences": 0,
        "Kaplan-Meier": 0,
        "Propensity Score Matching": 0,
        "IPTW": 0,
        "Instrumental Variables": 0,
        "Regression Discontinuity": 0,
        "Interrupted Time Series": 0,
        "Synthetic Control": 0,
        "Doubly Robust Estimator": 0,
        "Double Machine Learning": 0,
        "OLS": 1,
        "Logistic Regression": 1,
        "Poisson Regression": 1,
    }
    status_rank, score_rank = pipeline_sort_key(pipeline)
    return (design_priority.get(str(pipeline.get("method")), 2), status_rank, score_rank)


def looks_like_outcome_derived_treatment(outcome: str, treatment: str) -> bool:
    """Ищет грубый признак того, что treatment является порогом от outcome."""
    treatment_text = treatment.lower()
    if not re.search(r"(low|high|threshold|bucket|segment|band|flag)", treatment_text):
        return False

    def normalize(value: str) -> set[str]:
        return {
            token.rstrip("s")
            for token in _name_tokens(value)
            if token not in {"low", "high", "threshold", "bucket", "segment", "band", "flag", "total"}
        }

    return bool(normalize(outcome) & normalize(treatment))
