"""Один файл, одна функция: короткий отчет по датафрейму и опциональная LLM-разметка."""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from statistics import NormalDist
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

import black_box_revelations_ab as _ab_module
import black_box_revelations_causal_common as _causal_common_module
import black_box_revelations_causal_designs as _causal_designs_module
import black_box_revelations_did as _did_module
import black_box_revelations_llm as _llm_module
import black_box_revelations_planning as _planning_module
import black_box_revelations_profile as _profile_module
import black_box_revelations_propensity as _propensity_module
import black_box_revelations_reporting as _reporting_module
import black_box_revelations_regression as _regression_module
import black_box_revelations_safety as _safety_module
import black_box_revelations_semantics as _semantics_module
import black_box_revelations_survival as _survival_module
from black_box_revelations_table_ops import safe_value_counts as _safe_value_counts
from black_box_revelations_common import (
    CAUSAL_HEURISTIC_THRESHOLDS,
    FORMULA_LIKE_CORRELATION_THRESHOLD,
    MAX_INFERENCE_ROWS,
    _build_outcome_model,
    _cluster_warning,
    _column_semantic_text,
    _dedupe,
    _find_unsafe_categorical_predictors,
    _find_unsafe_predictors,
    _first,
    _is_explicit_formula_pair,
    _looks_like_formula_component,
    _name_tokens,
    _round_float,
    _safe_lstsq,
    _score_ols_pipeline,
    _stopped_ols_pipeline,
)
from black_box_revelations_contracts import (
    GovernanceContract,
    ResearchContext,
    build_input_contract,
)
from black_box_revelations_governance import (
    build_interpretation_contract as _build_interpretation_contract,
    enforce_result_publication_contract as _enforce_result_publication_contract,
    normalize_blocking_reason as _normalize_blocking_reason,
)
from black_box_revelations_methods import (
    CALCULATION_SUPPORT,
    METHOD_LIBRARY_LINKS,
    attach_method_contracts_to_pipelines as _attach_method_contracts_to_pipelines,
    attach_method_contracts_to_safety_matrix as _attach_method_contracts_to_safety_matrix,
    build_method_support_registry as _build_method_support_registry,
    canonical_method_name as _canonical_method_name,
    method_support_contract as _method_support_contract,
    methods_from_safety_matrix as _methods_from_safety_matrix,
)
from black_box_revelations_pipeline_contracts import (
    ResearchPipelineContract,
    pipeline_from_dict as _pipeline_from_dict,
    pipeline_to_dict as _pipeline_to_dict,
    validate_research_pipeline as _validate_research_pipeline,
)
from black_box_revelations_stats import (
    holm_adjustment as _holm_adjustment,
    newcombe_difference_interval as _newcombe_difference_interval,
    stats_backend_policy as _stats_backend_policy,
    student_t_cdf as _student_t_cdf,
    student_t_ppf as _student_t_ppf,
    two_group_difference as _two_group_difference,
    wilson_interval as _wilson_interval,
)
from black_box_revelations_llm import LLMProvider, OpenAICompatibleProvider

__version__ = "0.2.1"


ProgressCallback = Callable[[dict[str, Any]], None]


def _build_progress_emitter(progress: bool | ProgressCallback) -> ProgressCallback:
    """Создаёт безопасный progress-emitter без сырых строк и секретов."""
    if callable(progress):
        return progress

    def emit(event: dict[str, Any]) -> None:
        if progress:
            stage = event.get("stage", "stage")
            message = event.get("message", "")
            print(f"[BBR] {stage}: {message}")

    return emit


def _emit_progress(emit: ProgressCallback, stage: str, message: str, **details: Any) -> None:
    event = {
        "stage": stage,
        "message": message,
        "timestamp_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }
    if details:
        event["details"] = details
    emit(event)


def _build_llm_status(llm_provider: LLMProvider | None) -> dict[str, Any]:
    """Возвращает стартовый статус LLM-слоя без секретов и gateway URL."""
    if llm_provider is None:
        return {
            "enabled": False,
            "provider": None,
            "model": None,
            "preflight_ok": False,
            "preflight_status": "not_configured",
            "markup_status": "not_requested",
            "used_for_markup": False,
            "message": "LLM не настроена; отчёт построен детерминированно.",
        }
    return {
        "enabled": True,
        "provider": getattr(llm_provider, "provider_name", "custom"),
        "model": getattr(llm_provider, "model", None),
        "preflight_ok": False,
        "preflight_status": "not_started",
        "markup_status": "not_requested",
        "used_for_markup": False,
        "message": "LLM provider настроен, preflight ещё не выполнялся.",
    }


def _run_llm_preflight(llm_provider: LLMProvider) -> dict[str, Any]:
    """Делает минимальную проверку связи с LLM-provider перед основным prompt."""
    provider_name = getattr(llm_provider, "provider_name", "custom")
    model_name = getattr(llm_provider, "model", None)
    try:
        preflight = getattr(llm_provider, "preflight")()
    except AttributeError:
        try:
            preflight = llm_provider.generate_json(
                'Верни строго JSON: {"ok": true, "message": "pong"}',
                schema_name="llm_preflight",
            )
        except Exception as exc:
            preflight = {"ok": False, "status": "error", "message": str(exc)}
    except Exception as exc:
        preflight = {"ok": False, "status": "error", "message": str(exc)}

    return {
        "enabled": True,
        "provider": str(preflight.get("provider") or provider_name),
        "model": preflight.get("model") or model_name,
        "preflight_ok": bool(preflight.get("ok")),
        "preflight_status": str(preflight.get("status") or ("ok" if preflight.get("ok") else "failed")),
        "markup_status": "not_requested",
        "used_for_markup": False,
        "message": str(preflight.get("message") or ""),
    }


def _llm_markup_has_structured_content(markup: dict[str, Any] | None) -> bool:
    """Отделяет полезную LLM-разметку от error/diagnostic-словаря."""
    if not isinstance(markup, dict) or markup.get("error"):
        return False
    return any(
        isinstance(markup.get(key), list) and bool(markup.get(key))
        for key in ("column_markup", "research_questions", "method_cards", "recommended_next_steps", "insights")
    )


def _finalize_llm_status(status: dict[str, Any], markup: dict[str, Any] | None) -> dict[str, Any]:
    """Фиксирует, дал ли LLM-слой структурированный вклад в отчёт."""
    finalized = dict(status)
    if not finalized.get("enabled"):
        return finalized
    finalized["used_for_markup"] = _llm_markup_has_structured_content(markup)
    if isinstance(markup, dict) and markup.get("error"):
        finalized["markup_status"] = "failed"
        finalized["message"] = str(markup.get("error"))
    elif finalized["used_for_markup"]:
        finalized["markup_status"] = "structured"
        finalized["message"] = "LLM-разметка получена и прошла санитарную проверку."
    elif finalized.get("preflight_ok"):
        finalized["markup_status"] = "empty_or_unstructured"
        finalized["message"] = "LLM ответила, но не дала пригодную структурированную разметку."
    else:
        finalized["markup_status"] = "not_requested"
    return finalized


def reveal_dataframe(
    df: pd.DataFrame,
    api_token: str | None = None,
    model: str | None = None,
    llm_gateway: str | None = None,
    llm_provider: LLMProvider | None = None,
    html_path: str | None = None,
    column_descriptions: Mapping[str, str] | None = None,
    research_context: ResearchContext | Mapping[str, Any] | None = None,
    progress: bool | ProgressCallback = False,
) -> dict[str, Any]:
    """Возвращает компактный отчет по датафрейму.

    Если переданы `api_token`, `llm_gateway` и `model`, функция дополнительно
    отправляет агрегированное описание колонок в OpenAI-compatible модель.
    Сырые строки датафрейма в модель не отправляются.
    """
    emit = _build_progress_emitter(progress)
    _emit_progress(emit, "start", "Проверяю входной датафрейм.")
    if not isinstance(df, pd.DataFrame):
        raise TypeError("reveal_dataframe ожидает pandas DataFrame")
    _validate_input_dataframe_shape(df)
    if llm_provider is not None and (api_token or llm_gateway):
        raise ValueError(
            "Передайте либо llm_provider, либо legacy-параметры api_token/llm_gateway, но не оба варианта сразу."
        )
    if (api_token or llm_gateway) and not (api_token and llm_gateway and model):
        raise ValueError(
            "Legacy LLM-вызов требует явно передать api_token, llm_gateway и model."
        )

    descriptions, normalized_context, input_contract = build_input_contract(
        columns=[str(column) for column in df.columns],
        column_descriptions=column_descriptions,
        research_context=research_context,
    )
    _emit_progress(emit, "input_contract", "Собрал input contract и пользовательские подсказки.")
    if normalized_context.primary_method and _canonical_method_name(normalized_context.primary_method) not in {
        _canonical_method_name(method) for method in CALCULATION_SUPPORT
    }:
        raise ValueError(
            f"Неизвестный primary_method: {normalized_context.primary_method!r}. "
            "Используйте название из method_support_registry."
        )
    if (
        normalized_context.analysis_mode == "confirmatory"
        and _canonical_method_name(str(normalized_context.primary_method or ""))
        == _canonical_method_name("A/B Test")
        and not normalized_context.primary_estimator
    ):
        raise ValueError(
            "confirmatory A/B research_context требует заранее задать primary_estimator."
        )
    _emit_progress(emit, "profile", "Строю профиль колонок и безопасные агрегаты.")
    profile = _build_profile(df, descriptions)
    profile["context_hints"] = normalized_context.to_dict()
    _emit_progress(emit, "roles", "Определяю роли колонок и проверяю конфликты.")
    inferred_roles = _infer_roles(profile)
    inferred_roles = _apply_research_context(inferred_roles, profile, normalized_context, input_contract)
    _emit_progress(emit, "associations", "Считаю безопасные ассоциации и первичные сигналы.")
    associations = _find_associations(df, profile)

    llm_markup = None
    resolved_llm_provider = llm_provider
    if resolved_llm_provider is None and api_token and llm_gateway:
        resolved_llm_provider = OpenAICompatibleProvider(
            api_key=api_token,
            base_url=llm_gateway,
            model=model,
        )
    llm_status = _build_llm_status(resolved_llm_provider)
    if resolved_llm_provider is not None:
        _emit_progress(emit, "llm_preflight", "Проверяю связь с LLM-provider.")
        llm_status = _run_llm_preflight(resolved_llm_provider)
        if llm_status.get("preflight_ok"):
            _emit_progress(emit, "llm_markup", "Запрашиваю LLM-разметку по агрегированному профилю.")
            llm_markup = _ask_llm_for_markup(
                profile=profile,
                roles=inferred_roles,
                associations=associations,
                llm_provider=resolved_llm_provider,
            )
            llm_markup = _sanitize_llm_markup(
                llm_markup,
                include_raw_diagnostics=normalized_context.debug_llm_raw_response,
            )
            llm_status = _finalize_llm_status(llm_status, llm_markup)
        else:
            _emit_progress(emit, "llm_fallback", "LLM preflight не прошёл; продолжаю детерминированно.")
            llm_markup = {
                "provider": llm_status.get("provider", "custom"),
                "model": llm_status.get("model"),
                "error": llm_status.get("message", "LLM preflight не прошёл."),
            }
            llm_status = _finalize_llm_status(llm_status, llm_markup)
    llm_structured = _llm_markup_has_structured_content(llm_markup)

    research_questions = _sanitize_llm_research_questions(llm_markup, profile)
    _emit_progress(emit, "research_questions", "Формирую карту исследовательских вопросов.")
    research_specifications = _build_research_specifications(profile, inferred_roles)
    research_specifications = _merge_llm_research_specifications(
        research_specifications,
        research_questions,
        profile,
        inferred_roles,
    )
    roles = _roles_for_specification(inferred_roles, research_specifications[0] if research_specifications else {})
    role_hypotheses = _build_role_hypotheses(profile, roles, normalized_context)
    grain_hypothesis = _build_grain_hypothesis(profile, roles, normalized_context)
    outcome_model = _build_outcome_model(profile, roles)
    deterministic_insights = _build_deterministic_insights(profile, roles, associations)
    method_safety_matrix = _build_method_safety_matrix(profile, roles)
    pre_modeling_checklist = _build_pre_modeling_checklist(profile, roles, associations)
    research_questions = _ensure_research_questions(
        research_questions,
        research_specifications,
        profile,
        method_safety_matrix,
        llm_status=llm_status,
    )
    research_questions = _audit_research_questions(research_questions, method_safety_matrix)

    insights = (
        llm_markup.get("insights", deterministic_insights)
        if llm_structured and isinstance(llm_markup, dict)
        else deterministic_insights
    )
    _emit_progress(emit, "pipelines", "Запускаю исследовательские пайплайны и диагностики.")
    research_pipelines = _build_research_pipelines(
        df=df,
        profile=profile,
        roles=roles,
        associations=associations,
    )
    _emit_progress(emit, "governance", "Применяю матрицу безопасности и publication contract.")
    research_pipelines, method_safety_matrix, method_contracts = _finalize_research_pipelines(
        research_pipelines,
        method_safety_matrix,
        roles,
        grain_hypothesis,
    )
    research_pipelines = _annotate_pipelines_with_specification(
        research_pipelines,
        research_specifications[0] if research_specifications else {},
        primary=True,
    )
    alternative_pipelines = _build_alternative_specification_pipelines(
        df=df,
        profile=profile,
        inferred_roles=inferred_roles,
        associations=associations,
        research_specifications=research_specifications,
        grain_hypothesis=grain_hypothesis,
    )
    research_pipelines = _mark_featured_pipelines(
        [*research_pipelines, *alternative_pipelines],
        research_specifications,
        limit=3,
    )
    research_pipelines, multiple_testing_audit = _apply_multiple_testing_audit(
        research_pipelines,
        research_specifications,
        normalized_context,
    )
    research_pipelines = _validate_research_pipeline_contracts(research_pipelines)
    method_contracts = _synchronize_method_contracts_with_pipelines(method_contracts, research_pipelines)
    method_safety_matrix = _attach_method_contracts_to_safety_matrix(method_safety_matrix, method_contracts)
    reliability_summary = _build_reliability_summary(research_pipelines)
    methods = _methods_from_safety_matrix(method_safety_matrix)
    deterministic_method_cards = _build_method_cards(profile, roles, associations, methods)
    method_priority = _prioritize_methods(
        methods,
        roles,
        profile,
        method_safety_matrix,
        available_pipeline_methods={str(pipeline["method"]) for pipeline in research_pipelines},
    )
    method_cards = (
        llm_markup.get("method_cards", deterministic_method_cards)
        if llm_structured and isinstance(llm_markup, dict)
        else deterministic_method_cards
    )
    insights = _normalize_insights(insights)
    method_cards = _filter_method_cards_by_safety(
        _filter_method_cards_by_specification(
            _enrich_method_cards(method_cards, method_priority, roles),
            roles,
        ),
        method_safety_matrix,
    )
    proposed_next_steps = (
        llm_markup.get("recommended_next_steps")
        if llm_structured and isinstance(llm_markup, dict) and llm_markup.get("recommended_next_steps")
        else _build_report_next_steps(method_priority, pre_modeling_checklist, profile)
    )
    next_steps = _filter_next_steps_by_safety(
        proposed_next_steps,
        method_safety_matrix,
        fallback=_build_report_next_steps(method_priority, pre_modeling_checklist, profile),
    )
    micro_study = _add_micro_study_specification(
        _build_micro_study(df, profile, roles, method_priority, method_safety_matrix),
        roles,
    )
    visual_overview = _build_visual_overview(profile, associations, method_priority)
    executive_summary = _build_executive_summary(
        profile=profile,
        roles=roles,
        methods=methods,
        insights=insights,
        method_priority=method_priority,
    )
    _emit_progress(emit, "report", "Собираю текстовый и HTML-отчёт.")
    build_info = {
        "library_version": __version__,
        "module_path": str(Path(__file__).resolve()),
        "generated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "feature_flags": [
            "micro_story_v1",
            "report_tabs_v1",
            "data_shape_hints_v1",
            "llm_provider_interface_v1",
        ],
    }

    report = {
        "build_info": build_info,
        "summary": {
            "rows": profile["rows"],
            "columns": profile["columns"],
            "numeric_columns": len(profile["numeric_columns"]),
            "time_columns": len(profile["time_columns"]),
            "warnings": profile["warnings"],
        },
        "columns": profile["column_cards"],
        "column_semantics": _build_column_semantics(profile, roles),
        "auto_roles": roles,
        "column_understanding": roles,
        "input_contract": input_contract,
        "role_hypotheses": role_hypotheses,
        "grain_hypothesis": grain_hypothesis,
        "research_questions": research_questions,
        "research_specifications": research_specifications,
        "multiple_testing_audit": multiple_testing_audit,
        "stats_backend": _stats_backend_policy(),
        "heuristic_rules": _heuristic_rules(),
        "outcome_model": outcome_model,
        "research_tracks": _build_research_tracks(profile, roles),
        "associations": associations,
        "methods": methods,
        "method_priority": method_priority,
        "method_safety_matrix": method_safety_matrix,
        "method_support_registry": _build_method_support_registry(),
        "method_contracts": method_contracts,
        "method_cards": method_cards,
        "insights": insights,
        "executive_summary": executive_summary,
        "pre_modeling_checklist": pre_modeling_checklist,
        "next_steps": next_steps,
        "micro_study": micro_study,
        "visual_overview": visual_overview,
        "research_pipelines": research_pipelines,
        "reliability_summary": reliability_summary,
        "llm_status": llm_status,
        "llm_markup": llm_markup,
        "text": _format_short_text(
            profile=profile,
            roles=roles,
            methods=methods,
            method_priority=method_priority,
            method_safety_matrix=method_safety_matrix,
            method_cards=method_cards,
            insights=insights,
            executive_summary=executive_summary,
            pre_modeling_checklist=pre_modeling_checklist,
            next_steps=next_steps,
            micro_study=micro_study,
            llm_status=llm_status,
        ),
    }

    report["html"] = _reporting_module.format_html_report(report)
    report = _json_safe(report)
    if html_path:
        _emit_progress(emit, "write_html", "Сохраняю HTML-отчёт.", path=str(html_path))
        Path(html_path).write_text(report["html"], encoding="utf-8")

    _emit_progress(emit, "done", "Отчёт готов.")
    return report


def _validate_input_dataframe_shape(df: pd.DataFrame) -> None:
    """Проверяет структуру входного датафрейма до запуска тяжёлых пайплайнов."""
    if isinstance(df.columns, pd.MultiIndex):
        raise ValueError(
            "reveal_dataframe пока не поддерживает MultiIndex-колонки. "
            "Передайте плоские имена колонок, например df.columns = ['_'.join(map(str, col)) for col in df.columns]."
        )
    if len(df.columns) == 0:
        raise ValueError(
            "reveal_dataframe получил датафрейм без колонок. "
            "Передайте таблицу минимум с одной метрикой или идентификатором."
        )
    if len(df) == 0:
        raise ValueError(
            "reveal_dataframe получил датафрейм без строк. "
            "Передайте непустую таблицу или сначала проверьте фильтры загрузки данных."
        )
    raw_duplicates = pd.Index(df.columns).duplicated(keep=False)
    if bool(raw_duplicates.any()):
        duplicate_names = [str(name) for name in pd.Index(df.columns)[raw_duplicates].unique().tolist()]
        raise ValueError(
            "reveal_dataframe получил повторяющиеся имена колонок: "
            f"{duplicate_names[:8]}. Переименуйте дубли до анализа, иначе pandas будет возвращать несколько колонок вместо одной."
        )
    string_columns = [str(column) for column in df.columns]
    duplicated_after_string = pd.Index(string_columns).duplicated(keep=False)
    if bool(duplicated_after_string.any()):
        duplicate_names = [
            str(name)
            for name in pd.Index(string_columns)[duplicated_after_string].unique().tolist()
        ]
        raise ValueError(
            "После приведения имён колонок к строкам появились дубли: "
            f"{duplicate_names[:8]}. Сделайте имена колонок уникальными строками до вызова reveal_dataframe."
        )


def _infer_roles(profile: dict[str, Any]) -> dict[str, list[str]]:
    cards = {card["name"]: card for card in profile["column_cards"]}

    def score_outcome(name: str) -> int:
        text = _column_semantic_text(cards[name])
        score = 0
        if cards[name]["is_constant"]:
            return -100
        if cards[name]["is_near_constant"]:
            score -= 2
        if text in {"y", "label", "target_var", "target_variable", "response"}:
            score += 6
        if re.search(r"(outcome|target|result|conversion|converted|success|churn|целевая|результат|выручк|доход|конверси)", text):
            score += 4
        if re.search(
            r"(outcome|target|result|conversion|converted|success|churn|rated|rating|revenue|profit|productivity|tasks|commits|merge|review|bug|lead_time|ttm|cycle|md_|score|metric|rate|count|cnt|sum|mean|median)",
            text,
        ):
            score += 4
        if re.search(r"(sessions|tasks|commits|merge|review|bug|productivity)", text):
            score += 2
        if re.search(r"(target|outcome|total|overall|metric)$", text):
            score += 3
        if re.search(r"(subtask|bug_cnt|story_cnt|task_cnt)$", text):
            score -= 2
        if re.search(r"(spend|cost)", text):
            score -= 2
        if cards[name]["kind"] == "numeric" and score > 0:
            score += 2
        if cards[name]["kind"] in {"id", "time"}:
            score -= 5
        if re.search(r"(guid|login|id|date|month|week|org|department|team)", text):
            score -= 2
        return score

    def score_treatment(name: str) -> int:
        text = _column_semantic_text(cards[name])
        score = 0
        if cards[name]["is_constant"]:
            return -100
        if cards[name]["is_near_constant"]:
            score -= 2
        if re.search(
            r"(treat|group|variant|experiment|feature|flag|policy|campaign|pilot|cohort|воздейств|эксперимент|назначенн.*групп|вариант)",
            text,
        ):
            score += 5
        if re.search(r"(success|churn|converted|conversion|outcome|target|result|rated|rating)", text):
            score -= 6
        if cards[name]["kind"] == "binary" and score > 0:
            score += 2
        if cards[name]["kind"] in {"id", "time"}:
            score -= 5
        return score

    outcome_candidates = _rank_candidates(profile["column_cards"], score_outcome, limit=8)
    treatment_candidates = _rank_candidates(profile["column_cards"], score_treatment, limit=5)
    entity_candidates = [
        card["name"]
        for card in profile["column_cards"]
        if card["kind"] == "id"
        or re.search(r"(идентификатор|id клиента|id пользовател|ключ клиента)", _column_semantic_text(card), re.I)
    ][:5]
    panel_entity_candidates = [
        card["name"]
        for card in profile["column_cards"]
        if card["is_repeated_entity"]
        and (
            card["kind"] == "id"
            or re.search(r"(идентификатор|id клиента|id пользовател|ключ клиента)", _column_semantic_text(card), re.I)
        )
    ][:5]
    control_candidates = [
        card["name"]
        for card in profile["column_cards"]
        if card["kind"] in {"numeric", "categorical", "binary"}
        and not card["is_constant"]
        and not card["is_near_constant"]
        and not card["is_unique_identifier"]
        and not _looks_like_assignment_unit(card["name"])
        and card.get("measurement_stage") != "post"
        and card["name"] not in set(outcome_candidates[:1] + treatment_candidates[:1])
    ][:12]

    role_conflicts = [
        {
            "column": name,
            "roles": ["outcome", "treatment"],
            "reason": "Поле одновременно похоже на результат и воздействие; причинные методы нужно блокировать до уточнения.",
        }
        for name in set(outcome_candidates) & set(treatment_candidates)
    ]
    for outcome in outcome_candidates[:3]:
        for treatment in treatment_candidates[:3]:
            if _looks_like_outcome_derived_treatment(outcome, treatment):
                role_conflicts.append(
                    {
                        "column": treatment,
                        "roles": ["treatment", "derived_from_outcome"],
                        "reason": f"Поле {treatment!r} похоже на порог или производную от {outcome!r}; причинные методы заблокированы до предметной проверки.",
                    }
                )

    return {
        "outcome_candidates": outcome_candidates,
        "treatment_candidates": treatment_candidates,
        "time_candidates": profile["time_columns"][:5],
        "entity_candidates": entity_candidates,
        "panel_entity_candidates": panel_entity_candidates,
        "control_candidates": control_candidates,
        "role_conflicts": role_conflicts,
    }


def _apply_research_context(
    roles: dict[str, list[str]],
    profile: dict[str, Any],
    context: ResearchContext,
    input_contract: dict[str, Any],
) -> dict[str, list[str]]:
    """Ставит явные роли первыми, сохраняя конфликты и диагностические проверки."""
    updated = {key: list(value) for key, value in roles.items()}
    cards = {str(card["name"]): card for card in profile["column_cards"]}
    role_mapping = {
        "outcome": "outcome_candidates",
        "treatment": "treatment_candidates",
        "time": "time_candidates",
        "entity": "entity_candidates",
    }
    for context_field, role_key in role_mapping.items():
        column = getattr(context, context_field)
        if column:
            updated[role_key] = _dedupe([str(column), *updated[role_key]])
    if context.entity:
        card = next(card for card in profile["column_cards"] if card["name"] == context.entity)
        if card["is_repeated_entity"]:
            updated["panel_entity_candidates"] = _dedupe(
                [str(context.entity), *updated["panel_entity_candidates"]]
            )
    if context.controls:
        excluded = {context.outcome, context.treatment}
        explicit_controls = [
            name
            for name in context.controls
            if name not in excluded and cards[name].get("measurement_stage") != "post"
        ]
        updated["control_candidates"] = _dedupe([*explicit_controls, *updated["control_candidates"]])
    conflicts = list(input_contract["research_context"]["conflicts"])
    for name in context.controls:
        if cards[name].get("measurement_stage") == "post":
            conflicts.append(
                {
                    "column": name,
                    "roles": ["control", "post_treatment"],
                    "reason": f"Явный control {name!r} описан как измеренный после воздействия и исключён из факторов сравнения.",
                }
            )
    updated["role_conflicts"] = [*updated["role_conflicts"], *conflicts]
    input_contract["research_context"]["conflicts"] = conflicts
    input_contract["research_context"]["applied_roles"] = {
        key: value
        for key, value in context.to_dict().items()
        if key != "grain" and value
    }
    return updated


def _looks_like_assignment_unit(name: str) -> bool:
    """Отделяет единицу назначения группы от обычных факторов модели."""
    return bool(
        re.search(
            r"(randomization|assignment|experiment)_unit|unit_(id|key)|рандом",
            str(name),
            re.I,
        )
    )



def _find_associations(
    df: pd.DataFrame,
    profile: dict[str, Any],
    *,
    limit: int = 12,
    threshold: float = 0.35,
) -> list[dict[str, Any]]:
    cards = {card["name"]: card for card in profile["column_cards"]}
    numeric_columns = [
        name
        for name in profile["numeric_columns"]
        if _is_association_metric(cards[name])
    ]

    associations: list[dict[str, Any]] = []
    for left, right in combinations(numeric_columns, 2):
        pair = df[[left, right]].dropna()
        if len(pair) < 30:
            continue
        pearson = pair[left].corr(pair[right], method="pearson")
        spearman = pair[left].rank().corr(pair[right].rank(), method="pearson")
        if pd.isna(pearson) or pd.isna(spearman):
            continue
        strength = max(abs(float(pearson)), abs(float(spearman)))
        if strength < threshold:
            continue
        associations.append(
            {
                "columns": [left, right],
                "pearson": round(float(pearson), 4),
                "spearman": round(float(spearman), 4),
                "n": int(len(pair)),
                "risk_note": _association_risk_note(left, right),
            }
        )

    associations.sort(
        key=lambda item: max(abs(item["pearson"]), abs(item["spearman"])),
        reverse=True,
    )
    return associations[:limit]


def _is_association_metric(card: dict[str, Any]) -> bool:
    """Отбирает числовые измерения, исключая ID и коды статусов из корреляций."""
    return bool(
        card.get("kind") == "numeric"
        and int(card.get("unique", 0)) > 3
        and not card.get("is_unique_identifier")
        and not card.get("is_repeated_entity")
        and not card.get("is_status_code")
    )


def _build_role_hypotheses(
    profile: dict[str, Any],
    roles: dict[str, list[str]],
    research_context: ResearchContext | None = None,
) -> dict[str, list[dict[str, Any]]]:
    cards = {str(card["name"]): card for card in profile["column_cards"]}
    explicit_roles = {
        "outcome_candidates": research_context.outcome if research_context else None,
        "treatment_candidates": research_context.treatment if research_context else None,
        "time_candidates": research_context.time if research_context else None,
        "entity_candidates": research_context.entity if research_context else None,
        "control_candidates": set(research_context.controls) if research_context else set(),
    }
    result: dict[str, list[dict[str, Any]]] = {}
    for role_key in (
        "outcome_candidates",
        "treatment_candidates",
        "time_candidates",
        "entity_candidates",
        "control_candidates",
    ):
        hypotheses = []
        for rank, name in enumerate(roles.get(role_key, [])[:8]):
            card = cards.get(str(name), {})
            explicit = explicit_roles.get(role_key)
            is_explicit = name in explicit if isinstance(explicit, set) else name == explicit
            if is_explicit:
                sources = ["research_context пользователя"]
            elif card.get("description"):
                sources = ["описание колонки пользователя", "эвристика по названию"]
            else:
                sources = ["эвристика по названию"]
            if card.get("kind") in {"numeric", "binary", "time", "id"}:
                sources.append("структура и тип данных")
            hypotheses.append(
                {
                    "column": name,
                    "confidence": 1.0 if is_explicit else round(max(0.35, min(0.85, 0.8 - rank * 0.08)), 2),
                    "confidence_kind": "user_declared_role" if is_explicit else "heuristic_rank_score",
                    "source": sources,
                    "status": "роль указана пользователем, safety-проверки обязательны" if is_explicit else "гипотеза, требует предметной проверки",
                }
            )
        result[role_key] = hypotheses
    return result


def _build_grain_hypothesis(
    profile: dict[str, Any],
    roles: dict[str, list[str]],
    research_context: ResearchContext | None = None,
) -> dict[str, Any]:
    """Описывает предполагаемый уровень строки, не выдавая его за установленный факт."""
    if research_context and research_context.grain:
        return {
            "label": research_context.grain,
            "heuristic_score": 1.0,
            "source": "research_context",
            "status": "уровень строки указан пользователем, требует проверки данных",
            "duplicate_rows_detected": any("дублирующиеся" in warning for warning in profile["warnings"]),
        }
    entity = _first(roles["panel_entity_candidates"]) or _first(roles["entity_candidates"])
    time_col = _first(roles["time_candidates"])
    if entity and time_col:
        label = f"вероятно, одна строка соответствует сочетанию {entity!r} и {time_col!r}"
        score = 0.75
    elif entity:
        label = f"вероятно, одна строка соответствует объекту {entity!r}"
        score = 0.55
    elif time_col:
        label = f"вероятно, одна строка соответствует временному наблюдению {time_col!r}"
        score = 0.45
    else:
        label = "уровень одной строки автоматически не определён"
        score = 0.2
    return {
        "label": label,
        "heuristic_score": score,
        "source": "automatic_inference",
        "status": "гипотеза, требует data contract",
        "duplicate_rows_detected": any("дублирующиеся" in warning for warning in profile["warnings"]),
    }


def _build_research_specifications(
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> list[dict[str, Any]]:
    """Ранжирует несколько постановок и выбирает диверсифицированный набор для расчёта."""
    outcomes = roles["outcome_candidates"][:4]
    treatments = roles["treatment_candidates"][:3] or [None]
    specifications: list[dict[str, Any]] = []
    for outcome_rank, outcome in enumerate(outcomes):
        for treatment_rank, treatment in enumerate(treatments):
            if treatment and outcome == treatment:
                continue
            score, reasons, cautions = _score_research_specification(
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
                        _roles_for_specification(roles, {"outcome": outcome, "treatment": treatment}),
                    )["family"],
                    "score": score,
                    "score_reasons": reasons,
                    "cautions": cautions,
                }
            )
    return _finalize_research_specifications(specifications)


def _finalize_research_specifications(specifications: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ранжирует постановки и выбирает ограниченный набор для расчётов."""
    specifications.sort(
        key=lambda item: (
            -float(item["score"]),
            str(item["outcome"]),
            str(item.get("treatment")),
        )
    )
    selected_indexes = _select_specification_indexes(specifications, limit=3)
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


def _merge_llm_research_specifications(
    specifications: list[dict[str, Any]],
    research_questions: list[dict[str, Any]],
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> list[dict[str, Any]]:
    """Добавляет LLM-предложенные постановки, но не обходит обычное ранжирование."""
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
        score, reasons, cautions = _score_research_specification(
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
                    _roles_for_specification(roles, {"outcome": outcome, "treatment": treatment}),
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
    return _finalize_research_specifications(specifications)


def _score_research_specification(
    profile: dict[str, Any],
    roles: dict[str, list[str]],
    outcome: str,
    treatment: str | None,
    outcome_rank: int,
    treatment_rank: int,
) -> tuple[float, list[str], list[str]]:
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
        if _looks_like_outcome_derived_treatment(outcome, treatment):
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


def _select_specification_indexes(
    specifications: list[dict[str, Any]],
    *,
    limit: int,
) -> set[int]:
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


def _roles_for_specification(
    roles: dict[str, list[str]],
    specification: dict[str, Any],
) -> dict[str, list[str]]:
    local_roles = {key: list(value) for key, value in roles.items()}
    outcome = specification.get("outcome")
    treatment = specification.get("treatment")
    if outcome:
        local_roles["outcome_candidates"] = _dedupe([str(outcome), *roles["outcome_candidates"]])
    if treatment:
        local_roles["treatment_candidates"] = _dedupe([str(treatment), *roles["treatment_candidates"]])
    return local_roles


def _sanitize_llm_research_questions(
    markup: dict[str, Any] | None,
    profile: dict[str, Any],
) -> list[dict[str, Any]]:
    """Нормализует LLM-вопросы в безопасный исследовательский backlog."""
    if not isinstance(markup, dict) or not isinstance(markup.get("research_questions"), list):
        return []
    known_columns = {str(card["name"]) for card in profile["column_cards"]}
    questions: list[dict[str, Any]] = []
    for index, raw in enumerate(markup.get("research_questions") or [], start=1):
        if not isinstance(raw, Mapping):
            continue
        question = _short_clean_text(raw.get("question"), limit=280)
        if not question:
            continue
        outcome = _known_column_or_none(raw.get("outcome"), known_columns)
        treatment = _known_column_or_none(raw.get("treatment"), known_columns)
        time = _known_column_or_none(raw.get("time"), known_columns)
        entity = _known_column_or_none(raw.get("entity"), known_columns)
        needed_columns = [
            column
            for column in (_known_column_or_none(item, known_columns) for item in _as_list(raw.get("needed_columns")))
            if column
        ]
        missing_data = [
            _short_clean_text(item, limit=180)
            for item in _as_list(raw.get("missing_data_needed"))
        ]
        missing_data = [item for item in missing_data if item]
        method = _short_clean_text(raw.get("method"), limit=80)
        llm_observation = _short_clean_text(
            raw.get("evidence_seen")
            or raw.get("observed_signal")
            or raw.get("why_this_question")
            or raw.get("reason"),
            limit=260,
        )
        status = "draft" if outcome else "needs_data"
        if missing_data:
            status = "needs_data"
        linked_columns = _dedupe([column for column in [outcome, treatment, time, entity, *needed_columns] if column])
        questions.append(
            {
                "id": f"rq-{index}",
                "question": question,
                "business_value": _short_clean_text(raw.get("business_value"), limit=220),
                "method": method,
                "outcome": outcome,
                "treatment": treatment,
                "time": time,
                "entity": entity,
                "needed_columns": _dedupe(needed_columns),
                "missing_data_needed": missing_data[:4],
                "status": status,
                "source": "llm_research_question",
                "llm_trace": {
                    "what_llm_saw": llm_observation or "LLM не вернула отдельное объяснение сигнала; использованы вопрос, метод и привязанные колонки.",
                    "what_llm_said": question,
                    "requested_method": method or None,
                    "linked_columns": linked_columns,
                    "missing_data_needed": missing_data[:4],
                    "privacy_boundary": "В отчёте показаны только очищенные агрегированные объяснения LLM, без сырых строк датафрейма.",
                },
                "safety_note": (
                    "Вопрос добавлен в backlog; расчёты и выводы разрешаются только после детерминированных проверок."
                ),
            }
        )
        if len(questions) >= 12:
            break
    return questions


def _audit_research_questions(
    questions: list[dict[str, Any]],
    method_safety_matrix: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Связывает исследовательские вопросы с матрицей безопасности методов."""
    safety_by_method = {
        _canonical_method_name(str(item.get("method", ""))): item
        for item in method_safety_matrix
    }
    for question in questions:
        method = str(question.get("method") or "")
        safety = safety_by_method.get(_canonical_method_name(method)) if method else None
        if not safety:
            if question.get("status") != "needs_data":
                question["status"] = "draft"
            question["method_decision"] = "not_mapped"
            question["method_gate"] = "Метод не сопоставлен с текущей матрицей; вопрос остаётся навигационным."
            question["safety_trace"] = _research_question_safety_trace(question, "not_mapped")
            question["question_trace"] = _research_question_trace(question, None)
            continue
        decision = str(safety.get("decision", "draft"))
        question["method_decision"] = decision
        question["method_gate"] = str(safety.get("why", ""))
        if decision == "ready" and question.get("status") == "draft":
            question["status"] = "ready"
        elif decision == "blocked":
            question["status"] = "blocked" if question.get("status") != "needs_data" else "needs_data"
        question["safety_trace"] = _research_question_safety_trace(question, decision)
        question["question_trace"] = _research_question_trace(question, safety)
    return questions


def _ensure_research_questions(
    questions: list[dict[str, Any]],
    research_specifications: list[dict[str, Any]],
    profile: dict[str, Any],
    method_safety_matrix: list[dict[str, Any]],
    *,
    llm_status: dict[str, Any],
) -> list[dict[str, Any]]:
    """Добавляет deterministic-вопросы, чтобы карта не была пустой без LLM."""
    existing_keys = {
        (str(item.get("outcome") or ""), str(item.get("treatment") or ""), str(item.get("method") or ""))
        for item in questions
    }
    generated: list[dict[str, Any]] = []
    for specification in research_specifications:
        if not specification.get("selected_for_calculation"):
            continue
        outcome = specification.get("outcome")
        if not outcome:
            continue
        method = _default_question_method_for_specification(specification, method_safety_matrix)
        treatment = specification.get("treatment")
        key = (str(outcome), str(treatment or ""), str(method or ""))
        if key in existing_keys:
            continue
        deterministic_llm_trace = _deterministic_question_llm_trace(llm_status, specification)
        generated.append(
            {
                "id": f"rq-auto-{len(generated) + 1}",
                "question": _deterministic_question_text(specification, method),
                "business_value": "Помогает выбрать первый проверяемый маршрут по текущей форме данных.",
                "method": method,
                "outcome": str(outcome),
                "treatment": str(treatment) if treatment else None,
                "time": specification.get("time"),
                "entity": specification.get("entity"),
                "needed_columns": _dedupe(
                    [
                        str(value)
                        for value in (
                            specification.get("outcome"),
                            specification.get("treatment"),
                            specification.get("time"),
                            specification.get("entity"),
                        )
                        if value
                    ]
                ),
                "missing_data_needed": [],
                "status": "draft",
                "source": "deterministic_research_question",
                "llm_trace": deterministic_llm_trace,
                "safety_note": (
                    "Это автоматическая исследовательская постановка; допустимость результата решает матрица безопасности."
                ),
                "specification_id": specification.get("specification_id"),
                "specification_rank": specification.get("rank"),
                "specification_score": specification.get("score"),
                "specification_reasons": list(specification.get("score_reasons") or [])[:3],
                "llm_used": bool(llm_status.get("used_for_markup")),
                "llm_status": llm_status,
            }
        )
        if len(generated) >= 3:
            break
    if not questions and not generated:
        generated.append(
            {
                "id": "rq-auto-1",
                "question": "С какой описательной проверки лучше начать, прежде чем выбирать причинный метод?",
                "business_value": "Помогает не перескакивать к сложным моделям, если структура датафрейма ещё не поддерживает строгий дизайн.",
                "method": "Descriptive EDA",
                "outcome": None,
                "treatment": None,
                "time": None,
                "entity": None,
                "needed_columns": [],
                "missing_data_needed": [
                    "Выбрать целевую метрику, единицу наблюдения и потенциальный фактор сравнения."
                ],
                "status": "needs_data",
                "source": "deterministic_data_readiness_question",
                "llm_trace": {
                    "what_llm_saw": _deterministic_no_question_seen_text(llm_status),
                    "what_llm_said": _deterministic_llm_said_text(llm_status),
                    "requested_method": None,
                    "linked_columns": [],
                    "missing_data_needed": [
                        "Выбрать целевую метрику, единицу наблюдения и потенциальный фактор сравнения."
                    ],
                    "privacy_boundary": "Вопрос сформирован локально; сырые строки датафрейма не отправлялись во внешнюю модель.",
                },
                "safety_note": "Сначала нужен data contract: что означает строка, что является результатом и что сравниваем.",
                "llm_used": bool(llm_status.get("used_for_markup")),
                "llm_status": llm_status,
            }
        )
    return [*questions, *generated]


def _deterministic_llm_said_text(llm_status: dict[str, Any]) -> str:
    if not llm_status.get("enabled"):
        return "LLM не была настроена."
    if not llm_status.get("preflight_ok"):
        return "LLM preflight не прошёл; вопрос сформирован локально."
    if llm_status.get("used_for_markup"):
        return "LLM дала структурированную разметку, но этот конкретный вопрос достроен локальным навигатором."
    return "LLM ответила, но не дала пригодный вопрос для этой постановки; вопрос сформирован локально."


def _deterministic_question_llm_trace(
    llm_status: dict[str, Any],
    specification: dict[str, Any],
) -> dict[str, Any]:
    linked_columns = _dedupe(
        [
            str(value)
            for value in (
                specification.get("outcome"),
                specification.get("treatment"),
                specification.get("time"),
                specification.get("entity"),
            )
            if value
        ]
    )
    if not llm_status.get("enabled"):
        what_was_seen = (
            "LLM не была настроена; вопрос сформирован по профилю, ролям колонок и ранжированной постановке."
        )
    elif llm_status.get("used_for_markup"):
        what_was_seen = (
            "LLM-разметка была получена, но этот вопрос сформирован локальным навигатором "
            "по профилю, ролям колонок и ранжированной постановке."
        )
    elif llm_status.get("preflight_ok"):
        what_was_seen = (
            "LLM-связь проверена, но структурированного вопроса для этой постановки не было; "
            "локальный навигатор достроил вопрос по профилю колонок."
        )
    else:
        what_was_seen = (
            "LLM была настроена, но preflight не прошёл; локальный навигатор продолжил без внешней модели."
        )
    return {
        "what_llm_saw": what_was_seen,
        "what_llm_said": _deterministic_llm_said_text(llm_status),
        "requested_method": None,
        "linked_columns": linked_columns,
        "missing_data_needed": [],
        "privacy_boundary": "Для этого вопроса использованы локальные агрегаты; сырые строки датафрейма не отправлялись во внешнюю модель.",
    }


def _deterministic_no_question_seen_text(llm_status: dict[str, Any]) -> str:
    if not llm_status.get("enabled"):
        return (
            "LLM не была настроена; навигатор не нашёл достаточно сильную автоматическую "
            "постановку outcome x treatment и предлагает начать с data readiness."
        )
    if not llm_status.get("preflight_ok"):
        return (
            "LLM была настроена, но preflight не прошёл; навигатор продолжил локально и предлагает начать с data readiness."
        )
    return (
        "LLM-связь проверена, но пригодной структурированной постановки не найдено; "
        "навигатор предлагает начать с data readiness."
    )


def _default_question_method_for_specification(
    specification: dict[str, Any],
    method_safety_matrix: list[dict[str, Any]],
) -> str:
    """Выбирает понятный стартовый метод для вопроса, не обходя safety matrix."""
    outcome_family = str(specification.get("outcome_family") or "")
    preferred = (
        "Logistic Regression"
        if outcome_family == "binary"
        else "Poisson Regression"
        if outcome_family == "count"
        else "OLS"
    )
    decisions = {str(item.get("method")): str(item.get("decision")) for item in method_safety_matrix}
    if decisions.get(preferred) != "blocked":
        return preferred
    for fallback in ("Confidence Intervals", "Descriptive EDA", "Correlation Screening"):
        if decisions.get(fallback) != "blocked":
            return fallback
    return preferred


def _deterministic_question_text(specification: dict[str, Any], method: str) -> str:
    outcome = specification.get("outcome") or "целевая метрика"
    treatment = specification.get("treatment")
    if treatment:
        return f"Как {treatment!r} связано с {outcome!r}, и можно ли это проверить методом {method}?"
    return f"Что объясняет или предсказывает {outcome!r}, и какой первый безопасный анализ можно запустить?"


def _research_question_safety_trace(question: dict[str, Any], decision: str) -> dict[str, Any]:
    """Формирует короткую трассировку того, что разрешила сказать матрица безопасности."""
    allowed_by_decision = {
        "ready": "Можно использовать как стартовую проверяемую постановку, но вывод остаётся в рамках указанного метода и его предпосылок.",
        "draft": "Идея годится для навигации, но перед интерпретацией нужны диагностики и подтверждение структуры данных.",
        "blocked": "Нельзя публиковать результат по этому вопросу как расчётный вывод; сначала нужно устранить причину остановки.",
        "not_mapped": "Метод не сопоставлен с текущей матрицей, поэтому вопрос остаётся идеей, а не расчётной рекомендацией.",
    }
    return {
        "matrix_decision": decision,
        "final_status": question.get("status"),
        "method_gate": question.get("method_gate") or question.get("safety_note"),
        "allowed_to_say": allowed_by_decision.get(decision, allowed_by_decision["draft"]),
        "forbidden_to_say": "Не трактовать LLM-вопрос как доказанный эффект, причинный вывод или готовую рекомендацию без расчётного пайплайна.",
    }


def _research_question_trace(question: dict[str, Any], safety: dict[str, Any] | None) -> dict[str, Any]:
    """Строит человекочитаемую цепочку: данные -> вопрос -> safety -> следующий датафрейм."""
    llm_trace = question.get("llm_trace") or {}
    safety_trace = question.get("safety_trace") or {}
    data_needed = safety.get("data_needed") if safety else {}
    next_dataframe_steps = [
        _short_clean_text(item, limit=180)
        for item in _as_list((data_needed or {}).get("next_dataframe_steps"))
    ]
    next_dataframe_steps = [item for item in next_dataframe_steps if item]
    missing = [
        _short_clean_text(item, limit=180)
        for item in _as_list(question.get("missing_data_needed"))
    ]
    missing = [item for item in missing if item]
    linked_columns = _dedupe(
        [
            str(value)
            for value in (
                question.get("outcome"),
                question.get("treatment"),
                question.get("time"),
                question.get("entity"),
                *(_as_list(question.get("needed_columns"))),
            )
            if value
        ]
    )
    candidate_methods = _dedupe(
        [
            str(value)
            for value in (
                question.get("method"),
                *((data_needed or {}).get("candidate_methods", []) if isinstance(data_needed, dict) else []),
            )
            if value
        ]
    )[:3]
    can_check_now = _research_question_current_action(question, safety)
    data_needed_next = missing or next_dataframe_steps or [
        "Подтвердить уровень строки, момент измерения колонок и бизнес-смысл воздействия до интерпретации результата."
    ]
    return {
        "what_was_seen": llm_trace.get("what_llm_saw")
        or "Навигатор увидел профиль колонок, роли и текущую форму датафрейма.",
        "question": question.get("question"),
        "candidate_methods": candidate_methods,
        "linked_columns": linked_columns,
        "safety_decision": {
            "method": question.get("method"),
            "decision": question.get("method_decision", "not_mapped"),
            "status": question.get("status"),
            "allowed_to_say": safety_trace.get("allowed_to_say"),
            "forbidden_to_say": safety_trace.get("forbidden_to_say"),
        },
        "what_can_be_checked_now": can_check_now,
        "what_data_is_needed_next": data_needed_next[:4],
        "data_shape_hint": {
            "minimum_structure": list((data_needed or {}).get("minimum_structure") or [])[:4],
            "example_columns": list((data_needed or {}).get("example_columns") or [])[:8],
            "current_columns_found": list((data_needed or {}).get("current_columns_found") or [])[:8],
        },
        "privacy_boundary": llm_trace.get("privacy_boundary")
        or "Trace строится из очищенного профиля и не содержит сырых строк датафрейма.",
    }


def _research_question_current_action(question: dict[str, Any], safety: dict[str, Any] | None) -> str:
    decision = str(question.get("method_decision") or (safety or {}).get("decision") or "not_mapped")
    method = str(question.get("method") or "метод")
    if question.get("status") == "needs_data":
        return "Сейчас это идея для сбора данных: не запускать как результат, пока не появятся недостающие поля или внешний дизайн."
    if decision == "ready":
        return f"Можно запустить {method} как стартовую проверку и читать результат только в рамках publication contract."
    if decision == "draft":
        return f"Можно подготовить {method}, но сначала пройти диагностики из матрицы безопасности."
    if decision == "blocked":
        return f"{method} пока не запускать как публикуемый результат; сначала собрать или подтвердить недостающую структуру данных."
    return "Можно сохранить вопрос в backlog и сопоставить его с поддерживаемым методом или более простой описательной проверкой."


def _known_column_or_none(value: Any, known_columns: set[str]) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text if text in known_columns else None


def _short_clean_text(value: Any, *, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    text = _redact_sensitive_llm_text(value)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]


def _redact_sensitive_llm_text(text: str) -> str:
    """Редактирует очевидные секреты и контакты в LLM-трассировке."""
    redacted = re.sub(
        r"(?i)(api[_-]?(?:key|token)\s*=\s*)['\"][^'\"]{12,}['\"]",
        r"\1'[REDACTED_SECRET]'",
        text,
    )
    redacted = re.sub(r"sk-[A-Za-z0-9_-]{12,}", "[REDACTED_SECRET]", redacted)
    redacted = re.sub(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "[REDACTED_EMAIL]",
        redacted,
    )
    return redacted


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _heuristic_rules() -> list[dict[str, Any]]:
    """Публикует ключевые эвристические пороги, чтобы они не выглядели законами."""
    rules = [
        {"rule": "минимум строк для базовых статистических выводов", "value": 30, "status": "эвристика MVP"},
        {"rule": "порог заметной числовой ассоциации", "value": 0.35, "status": "эвристика MVP"},
        {"rule": "порог вероятной формульной связи", "value": FORMULA_LIKE_CORRELATION_THRESHOLD, "status": "эвристика MVP"},
        {"rule": "максимум строк для Logistic/Poisson расчёта", "value": 100_000, "status": "ограничение производительности MVP"},
        {"rule": "минимум строк для DML-кандидата", "value": 200, "status": "эвристика MVP"},
        {"rule": "порог предупреждения SRM", "value": "p-value < 0.01", "status": "эвристика MVP"},
        {"rule": "порог дисбаланса baseline-признака", "value": "|SMD| > 0.1", "status": "эвристика MVP"},
        {"rule": "порог предупреждения placebo-DiD", "value": "|placebo estimate| >= 1", "status": "эвристика MVP"},
        {"rule": "порог предупреждения pre-effect event-study", "value": "max |pre-effect| >= 1", "status": "эвристика MVP"},
        {"rule": "минимальная доля общей propensity-поддержки", "value": 0.5, "status": "эвристика MVP"},
        {"rule": "порог остановки PSM/IPTW после корректировки", "value": "max |SMD| > 0.25", "status": "эвристика MVP"},
        {"rule": "порог экстремального IPTW-веса", "value": 20, "status": "эвристика MVP"},
        {"rule": "минимальный IPTW effective sample size", "value": "25% исходной выборки", "status": "эвристика MVP"},
        {"rule": "минимум событий на параметр Cox", "value": 10, "status": "эвристика MVP"},
        {"rule": "порог остановки PH-диагностики Cox", "value": "|corr(остаток Шёнфельда, log time)| >= 0.3", "status": "эвристика MVP"},
        {"rule": "порог остановки OLS по влиятельным наблюдениям", "value": "доля >= 20%", "status": "эвристика MVP"},
        {"rule": "порог остановки OLS по condition number", "value": ">= 1 000 000 после стандартизации", "status": "эвристика MVP"},
        {"rule": "минимум событий каждого класса на параметр Logistic", "value": 10, "status": "эвристика MVP"},
        {"rule": "порог предупреждения калибровки Logistic", "value": "средняя абсолютная ошибка >= 0.1", "status": "эвристика MVP"},
        {"rule": "порог остановки Poisson по Pearson dispersion", "value": "> 5", "status": "эвристика MVP"},
        {"rule": "порог остановки Poisson по доле нулей", "value": "> 90%", "status": "эвристика MVP"},
        {"rule": "минимальная доля целочисленных значений для Poisson-регрессии", "value": "98%", "status": "эвристика MVP"},
    ]
    causal_labels = {
        "iv_min_rows": "минимум строк для IV/2SLS",
        "iv_min_first_stage_f": "минимальная F-статистика первого этапа IV",
        "iv_warning_first_stage_f": "порог предупреждения о слабом IV-инструменте",
        "iv_strong_first_stage_f": "ориентир сильного IV-инструмента для простой постановки",
        "cluster_min_warning": "минимум кластеров для публикации кластерного предупреждения",
        "cluster_min_reliable": "минимум кластеров для более надёжной нормальной CRVE-аппроксимации",
        "rd_min_rows_per_side": "минимум наблюдений RD с каждой стороны порога",
        "rd_max_relative_effect_range": "максимальный относительный разброс RD-оценок между окнами",
        "rd_min_local_count_ratio": "минимальное отношение числа наблюдений по сторонам RD-порога",
        "its_min_points_per_period": "минимум временных точек ITS до и после вмешательства",
        "its_autocorrelation_warning": "порог предупреждения ITS по лаговой корреляции остатков",
        "synthetic_min_donors": "минимум доноров Synthetic Control",
        "synthetic_min_pre_points": "минимум точек Synthetic Control до вмешательства",
        "synthetic_min_post_points": "минимум точек Synthetic Control после вмешательства",
        "synthetic_max_normalized_rmspe": "максимальный нормированный pre-fit RMSPE Synthetic Control",
        "dr_max_initial_smd": "порог остановки DR по исходному SMD",
        "dml_min_rows": "минимум строк для расчёта DML",
        "dml_min_residual_treatment_variance": "минимальная остаточная вариация воздействия DML",
        "cox_ties_warning_share": "доля событий в совпадающих временах для предупреждения Cox/Breslow",
        "cox_ties_failure_max_share": "максимальная доля событий в одной временной точке для Cox/Breslow",
    }
    rules.extend(
        {
            "code": code,
            "rule": causal_labels[code],
            "value": value,
            "status": "эвристика MVP",
        }
        for code, value in CAUSAL_HEURISTIC_THRESHOLDS.items()
    )
    return rules


def _build_deterministic_insights(
    profile: dict[str, Any],
    roles: dict[str, list[str]],
    associations: list[dict[str, Any]],
) -> list[dict[str, str]]:
    insights: list[dict[str, str]] = []
    if roles["outcome_candidates"]:
        insights.append(
            {
                "title": "Найдены возможные целевые метрики",
                "body": ", ".join(roles["outcome_candidates"][:5]),
                "caution": "Это эвристика по названию и типу колонок; модель может уточнить смысл.",
                "evidence_refs": ["role_hypotheses.outcome_candidates"],
            }
        )
    if associations:
        top = associations[0]
        insights.append(
            {
                "title": "Есть сильные числовые ассоциации",
                "body": f"{top['columns'][0]} ↔ {top['columns'][1]}: pearson={top['pearson']}, spearman={top['spearman']}",
                "caution": top["risk_note"],
                "evidence_refs": ["associations[0]"],
            }
        )
    if profile["warnings"]:
        insights.append(
            {
                "title": "Ограничения данных",
                "body": "; ".join(profile["warnings"]),
                "caution": "Нужно учесть перед интерпретацией.",
                "evidence_refs": ["summary.warnings"],
            }
        )
    return insights[:5]


def _build_method_cards(
    profile: dict[str, Any],
    roles: dict[str, list[str]],
    associations: list[dict[str, Any]],
    methods: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    outcome = _first(roles["outcome_candidates"])
    treatment = _first(roles["treatment_candidates"])
    time = _first(roles["time_candidates"])
    entity = _first(roles["panel_entity_candidates"])
    controls = roles["control_candidates"][:5]
    possible_methods = {item["method"] for item in methods if item["status"] == "possible"}

    templates: dict[str, dict[str, Any]] = {
        "Logistic Regression": {
            "example": f"Смоделировать вероятность {outcome!r} через {controls} и проверить качество на отложенной выборке.",
            "why": "Подходит для бинарной целевой метрики и дает вероятности события.",
            "what_it_gives": "Коэффициенты, odds ratio, вероятности и метрики качества классификации.",
            "limitations": "Не доказывает причинность; чувствительна к утечке информации, дисбалансу классов и редким категориям.",
            "pre_checks": ["проверить баланс классов", "исключить post-outcome поля", "сделать train/validation split"],
        },
        "Poisson Regression": {
            "example": f"Смоделировать ожидаемое количество {outcome!r} через {controls} и проверить overdispersion.",
            "why": "Подходит для неотрицательных счетчиков и моделирует ожидаемую интенсивность событий.",
            "what_it_gives": "Коэффициенты, incidence rate ratio и прогноз ожидаемого количества.",
            "limitations": "Не доказывает причинность; обычный Poisson плохо работает при сильной overdispersion.",
            "pre_checks": ["проверить нулевую инфляцию", "сравнить среднее и дисперсию", "исключить компоненты outcome"],
        },
        "OLS": {
            "example": f"Смоделировать {outcome!r} через {controls} и посмотреть устойчивость ассоциаций.",
            "why": "Подходит как простая модель для первого понимания направлений связей.",
            "what_it_gives": "Коэффициенты, доверительные интервалы, остатки и первый список подозрительных факторов.",
            "limitations": "Не доказывает причинность; чувствителен к пропущенным факторам, утечке информации и мультиколлинеарности.",
            "pre_checks": ["проверить выбросы", "проверить корреляции между факторами сравнения", "убрать производные поля целевой метрики"],
        },
        "Difference in Differences": {
            "example": f"Сравнить изменение {outcome!r} во времени {time!r} между treated/control группами по {treatment!r}, с учетом entity {entity!r}.",
            "why": "Полезен, если был запуск, политика, флаг или событие, затронувшее часть сотрудников/команд.",
            "what_it_gives": "Оценку изменения после intervention относительно контрольной динамики.",
            "limitations": "Нужна правдоподобная parallel trends и явная дата intervention.",
            "pre_checks": ["найти дату intervention", "построить pre-trends", "проверить состав treated/control"],
        },
        "TWFE": {
            "example": f"Оценить {outcome!r} с fixed effects по {entity!r} и {time!r}, используя {treatment!r} как воздействие.",
            "why": "Подходит для panel-структуры employee/month или team/month.",
            "what_it_gives": "Оценку связи treatment с outcome после учета постоянных различий entity и общих временных шоков.",
            "limitations": "Может смещаться при staggered adoption и неоднородных эффектах.",
            "pre_checks": ["проверить баланс панели", "посмотреть adoption timing", "сравнить с современными DiD оценками"],
        },
        "Propensity Score Matching": {
            "example": f"Сопоставить наблюдения с {treatment!r}=1 и {treatment!r}=0 по controls {controls}, затем сравнить {outcome!r}.",
            "why": "Полезен, если воздействие не назначалось случайно, но измерены возможные смешивающие факторы.",
            "what_it_gives": "Сравнение более похожих treated/control наблюдений.",
            "limitations": "Не чинит ненаблюдаемое смешение; часто теряет часть данных.",
            "pre_checks": ["проверить пересечение распределений вероятности попадания в группы", "проверить баланс до и после сопоставления", "убрать факторы, измеренные после воздействия"],
        },
        "IPTW": {
            "example": f"Взвесить строки по вероятности попасть в {treatment!r}, затем оценить разницу в {outcome!r}.",
            "why": "Позволяет использовать больше данных, чем подбор похожих наблюдений, если группы достаточно пересекаются.",
            "what_it_gives": "Взвешенную оценку эффекта воздействия при учёте наблюдаемых смешивающих факторов.",
            "limitations": "Нестабилен при экстремальных propensity score.",
            "pre_checks": ["проверить веса", "обрезать экстремальные веса", "проверить balance после взвешивания"],
        },
        "Doubly Robust Estimator": {
            "example": f"Совместить модель outcome {outcome!r} и propensity-модель для {treatment!r} на controls {controls}.",
            "why": "Более устойчивый вариант, если одна из двух моделей специфицирована достаточно хорошо.",
            "what_it_gives": "Оценку эффекта с двойной защитой от части ошибок спецификации.",
            "limitations": "Все еще требует хороших controls и отсутствия hidden confounding.",
            "pre_checks": ["проверить пересечение групп", "сравнить с PSM/IPTW", "проверить чувствительность к набору факторов сравнения"],
        },
        "Double Machine Learning": {
            "example": f"Оценить эффект {treatment!r} на {outcome!r}, обучая nuisance-модели на controls {controls} с cross-fitting.",
            "why": "Хорош для широкого набора признаков и нелинейных связей.",
            "what_it_gives": "Ортогонализированную оценку эффекта treatment.",
            "limitations": "Требует аккуратного split/cross-fitting и легко ловит leakage.",
            "pre_checks": ["исключить post-outcome признаки", "задать folds по entity/time", "сравнить с OLS/DR"],
        },
        "Causal Impact": {
            "example": f"Построить counterfactual для {outcome!r} по времени {time!r} вокруг даты intervention.",
            "why": "Полезен для одного крупного запуска или события во временном ряду.",
            "what_it_gives": "Оценку post-period отклонения от ожидаемой траектории.",
            "limitations": "Нужны стабильный pre-period и отсутствие одновременных шоков.",
            "pre_checks": ["выбрать intervention date", "проверить сезонность", "найти контрольные временные ряды"],
        },
        "Correlation Screening": {
            "example": _association_example(associations),
            "why": "Быстро показывает пары метрик, которые движутся вместе.",
            "what_it_gives": "Список ассоциаций для последующей ручной проверки.",
            "limitations": "Это не причинность; в productivity-данных много производных метрик.",
            "pre_checks": ["разделить исходные и производные метрики", "проверить общие знаменатели", "агрегировать на правильный уровень строки"],
        },
    }

    cards: list[dict[str, Any]] = []
    for method_name in possible_methods:
        template = templates.get(method_name)
        if not template:
            continue
        cards.append(
            {
                "method": method_name,
                "status": "possible",
                **template,
            }
        )
    return cards[:6]


def _prioritize_methods(
    methods: list[dict[str, Any]],
    roles: dict[str, list[str]],
    profile: dict[str, Any],
    method_safety_matrix: list[dict[str, Any]] | None = None,
    available_pipeline_methods: set[str] | None = None,
) -> dict[str, list[dict[str, str]]]:
    safety_by_method = {
        item["method"]: item for item in (method_safety_matrix or [])
    }
    methods_by_name = {item["method"]: item for item in methods}
    possible = {
        method: methods_by_name.get(method, {"method": method})
        for method, safety in safety_by_method.items()
        if safety.get("decision") != "blocked"
    }
    if available_pipeline_methods is not None:
        for method in {"OLS", "Logistic Regression", "Poisson Regression"}:
            if method not in available_pipeline_methods:
                possible.pop(method, None)
    blocked = [
        methods_by_name.get(method, {"method": method, "reason": safety.get("why", "")})
        for method, safety in safety_by_method.items()
        if safety.get("decision") == "blocked"
    ]

    start_order = [
        "Descriptive EDA",
        "Correlation Screening",
        "Confidence Intervals",
        "Logistic Regression",
        "Poisson Regression",
        "OLS",
    ]
    after_checks_order = [
        "Difference in Differences",
        "TWFE",
        "Propensity Score Matching",
        "IPTW",
        "Doubly Robust Estimator",
        "Double Machine Learning",
        "Causal Impact",
        "Interrupted Time Series",
        "Synthetic Control",
        "A/B Test",
        "Kaplan-Meier",
        "Cox Proportional Hazards",
        "Instrumental Variables",
        "Regression Discontinuity",
    ]

    start_here = [
        _priority_item(
            method,
            "начать здесь",
            _priority_reason(method, roles, profile),
        )
        for method in start_order
        if method in possible
    ][:4]
    after_checks = [
        _priority_item(
            method,
            "после диагностик",
            _priority_reason(method, roles, profile),
        )
        for method in after_checks_order
        if method in possible
    ]
    too_early = [
        _priority_item(
            item["method"],
            "пока рано",
            str(safety_by_method.get(item["method"], {}).get("why", item["reason"])),
        )
        for item in blocked
        if item["method"]
    ]

    return {
        "start_here": start_here,
        "after_checks": after_checks,
        "too_early": too_early,
    }


def _priority_item(method: str, tier: str, reason: str) -> dict[str, str]:
    return {"method": method, "tier": tier, "reason": reason}


def _priority_reason(
    method: str,
    roles: dict[str, list[str]],
    profile: dict[str, Any],
) -> str:
    outcome = _first(roles["outcome_candidates"]) or "outcome"
    treatment = _first(roles["treatment_candidates"]) or "treatment"
    if method == "Descriptive EDA":
        return "Сначала нужно понять распределения, пропуски, выбросы и уровень строки данных."
    if method == "Correlation Screening":
        return "Полезно как быстрый поиск связей, но только для генерации гипотез."
    if method == "Confidence Intervals":
        return f"Можно оценить неопределенность вокруг {outcome!r} и базовых сравнений."
    if method == "OLS":
        return f"Хорошая первая модель для связи {outcome!r} с другими полями, без причинного вывода."
    if method == "Logistic Regression":
        return f"Целевая метрика {outcome!r} бинарная; логистическая модель оценивает вероятность события."
    if method == "Poisson Regression":
        return f"Целевая метрика {outcome!r} похожа на счетчик; Poisson моделирует ожидаемое количество событий."
    if method in {"Difference in Differences", "TWFE"}:
        return "Есть признаки панельных данных, времени и группы сравнения, но нужна дата события и проверка динамики до него."
    if method in {"Propensity Score Matching", "IPTW", "Doubly Robust Estimator"}:
        return f"Подходит для {treatment!r}, если факторы сравнения измерены заранее и группы похожи между собой."
    if method == "Double Machine Learning":
        return "Имеет смысл после проверки утечки информации и устойчивости простых моделей."
    if method in {"Causal Impact", "Interrupted Time Series"}:
        return "Нужна явная дата события и стабильный период до события."
    if method == "Synthetic Control":
        return "Нужны похожие объекты для сравнения и достаточно длинная временная история."
    if method == "A/B Test":
        return "Применимо только если группа действительно была назначена как в эксперименте."
    if method == "Kaplan-Meier":
        return "Найдены длительность наблюдения и бинарное событие; перед чтением кривой нужно проверить цензуру и единый старт наблюдения."
    if method == "Cox Proportional Hazards":
        return "Найдены duration, event и факторы сравнения; перед интерпретацией нужно проверить proportional hazards."
    if method == "Instrumental Variables":
        return "Найден явный кандидат на инструмент; предметно защитите relevance, independence и exclusion restriction."
    if method == "Regression Discontinuity":
        return "Найден running variable или порог; проверьте отсутствие манипуляций и устойчивость к ширине окна."
    return f"Найдено {profile['rows']} строк; метод требует ручной проверки предпосылок."


def _build_method_safety_matrix(
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> list[dict[str, Any]]:
    outcome = _first(roles["outcome_candidates"])
    treatment = _first(roles["treatment_candidates"])
    time_col = _first(roles["time_candidates"])
    entity = _first(roles["panel_entity_candidates"])
    controls = roles["control_candidates"][:6]
    duration = _find_duration_column(profile)
    event = _find_event_column(profile)
    instrument = _find_instrument_candidate(profile, roles)
    running_variable = _find_running_variable_candidate(profile, roles)
    intervention = _find_intervention_candidate(profile)
    has_randomization = _has_randomization_design(profile)
    entity_count = _column_unique_count(profile, entity)
    outcome_kind = _column_kind_by_name(profile, outcome)
    outcome_family = _build_outcome_model(profile, roles)["family"]

    has_outcome = bool(outcome)
    has_treatment = bool(treatment)
    has_time = bool(time_col)
    has_entity = bool(entity)
    has_controls = bool(controls)
    has_role_conflict = bool(roles["role_conflicts"])
    rows = int(profile["rows"])

    matrix = [
        _safety_item(
            method="Descriptive EDA",
            decision="ready",
            why="Описательный разбор почти всегда полезен: он не обещает причинность и помогает увидеть пропуски, выбросы и уровень строки.",
            required_columns=[],
            assumptions=["Строка данных означает одну понятную единицу наблюдения."],
            diagnostics=["профиль пропусков", "распределения", "дубли", "константные поля"],
            do_not_interpret_as=["доказательство эффекта", "прогноз", "причинный вывод"],
            what_would_change_decision=["Если непонятно, что означает одна строка, сначала нужен data contract."],
        ),
        _safety_item(
            method="Correlation Screening",
            decision="ready" if len(profile["numeric_columns"]) >= 2 else "blocked",
            why="Можно искать пары метрик, которые движутся вместе, но это только генератор гипотез.",
            required_columns=profile["numeric_columns"][:2],
            assumptions=["Числовые поля измерены на одном разумном уровне строки."],
            diagnostics=["Spearman/Pearson", "производные метрики", "общие знаменатели"],
            do_not_interpret_as=["причину", "эффект воздействия", "важность признака"],
            what_would_change_decision=["Метод блокируется, если меньше двух числовых полей."],
        ),
        _safety_item(
            method="OLS",
            decision="draft" if has_outcome and has_controls and outcome_family == "continuous" else "blocked",
            why="Регрессия полезна как черновая карта ассоциаций, но сама по себе не доказывает причинный эффект.",
            required_columns=[name for name in [outcome, *controls[:2]] if name],
            assumptions=["Нет утечки из будущего.", "Факторы не являются формульными компонентами целевой метрики."],
            diagnostics=["остатки", "мультиколлинеарность", "устойчивость коэффициентов", "опасные производные поля"],
            do_not_interpret_as=["причинный эффект", "рекомендацию к действию без дизайна исследования"],
            what_would_change_decision=["Если целевая метрика почти считается из факторов, OLS нужно останавливать."],
        ),
        _safety_item(
            method="Logistic Regression",
            decision="draft" if has_outcome and has_controls and outcome_family == "binary" else "blocked",
            why="Логистическая регрессия подходит для моделирования вероятности бинарного события, но не доказывает причинное влияние факторов.",
            required_columns=[name for name in [outcome, *controls[:3]] if name],
            assumptions=["Целевая метрика бинарная.", "Нет утечки из будущего.", "Наблюдения разбиты на train/validation корректно."],
            diagnostics=["баланс классов", "ROC-AUC и PR-AUC", "калибровка", "устойчивость коэффициентов"],
            do_not_interpret_as=["причинный эффект", "гарантию наступления события"],
            what_would_change_decision=["При сильном дисбалансе классов важнее PR-AUC, recall и калибровка, а не accuracy."],
        ),
        _safety_item(
            method="Poisson Regression",
            decision="draft" if has_outcome and has_controls and outcome_family == "count" else "blocked",
            why="Poisson-регрессия подходит для неотрицательных счетчиков, но требует проверки overdispersion.",
            required_columns=[name for name in [outcome, *controls[:3]] if name],
            assumptions=["Целевая метрика является счетчиком.", "Среднее и дисперсия не расходятся слишком сильно.", "Нет утечки из будущего."],
            diagnostics=["overdispersion", "нулевая инфляция", "остатки", "Negative Binomial как альтернатива"],
            do_not_interpret_as=["причинный эффект", "подходящую модель при сильной overdispersion без проверки"],
            what_would_change_decision=["Если дисперсия сильно выше среднего, предпочтительнее Negative Binomial."],
        ),
        _safety_item(
            method="Confidence Intervals",
            decision="ready" if has_outcome and rows >= 30 else "draft" if has_outcome else "blocked",
            why="Интервалы помогают говорить не только о среднем, но и о неопределенности оценки.",
            required_columns=[outcome] if outcome else [],
            assumptions=["Наблюдения не являются грубо задублированными.", "Единица анализа выбрана заранее."],
            diagnostics=["размер выборки", "скошенность", "выбросы", "кластеризация наблюдений"],
            do_not_interpret_as=["гарантию истины", "каузальный эффект"],
            what_would_change_decision=["Если строк мало или есть зависимость внутри пользователей/команд, нужны bootstrap или кластерные ошибки."],
        ),
        _safety_item(
            method="A/B Test",
            decision="draft" if has_outcome and has_treatment and has_randomization and not has_role_conflict else "blocked",
            why="A/B-тест можно читать причинно только если группа назначалась случайно, а не возникла из поведения пользователя.",
            required_columns=[name for name in [outcome, treatment] if name],
            assumptions=["Случайное назначение групп.", "Один юнит не попадает в несколько групп.", "Плановое распределение групп известно.", "Юниты независимы."],
            diagnostics=["единица рандомизации", "SRM против планового распределения", "баланс до эксперимента", "CUPED", "правильный уровень строки метрики"],
            do_not_interpret_as=["эксперимент, если группа не была рандомизирована"],
            what_would_change_decision=["Явные единица рандомизации, плановая доля и подтверждённые baseline-поля усиливают рекомендацию."],
        ),
        _safety_item(
            method="Difference in Differences",
            decision="draft" if has_outcome and has_treatment and has_time and has_entity and not has_role_conflict else "blocked",
            why="DiD требует treated/control и pre/post структуру; без проверки динамики до события вывод опасен.",
            required_columns=[name for name in [entity, time_col, treatment, outcome] if name],
            assumptions=["До события группы двигались примерно параллельно.", "Состав групп не менялся из-за события.", "Воздействие после подключения не выключается без отдельного дизайна."],
            diagnostics=["аудит когорт подключения", "pre-trends", "event-study", "placebo date", "объектный интервал"],
            do_not_interpret_as=["эффект запуска без проверки pre-trends"],
            what_would_change_decision=["Явная дата запуска и график динамики до события могут поднять метод из draft в ready."],
        ),
        _safety_item(
            method="TWFE",
            decision="draft" if has_outcome and has_treatment and has_time and has_entity and not has_role_conflict else "blocked",
            why="TWFE нужен для панелей, но особенно рискован при поэтапном подключении и разных эффектах по группам.",
            required_columns=[name for name in [entity, time_col, treatment, outcome] if name],
            assumptions=["Фиксированные эффекты корректно описывают стабильные различия.", "Нет плохого staggered adoption смещения."],
            diagnostics=["баланс панели", "кластерные ошибки", "event-study", "проверка по когортам подключения"],
            do_not_interpret_as=["универсальный DiD без диагностики"],
            what_would_change_decision=["При поэтапном подключении лучше добавить cohort/event-study дизайн."],
        ),
        _safety_item(
            method="Propensity Score Matching",
            decision="draft" if has_outcome and has_treatment and has_controls and rows >= 50 and not has_role_conflict else "blocked",
            why="PSM полезен только если группы можно сравнить по факторам, измеренным до воздействия.",
            required_columns=[name for name in [outcome, treatment, *controls[:2]] if name],
            assumptions=["Нет важного ненаблюдаемого смешения.", "Есть пересечение распределений групп.", "Факторы сравнения измерены до воздействия."],
            diagnostics=["SMD до и после", "пересечение вероятностей попадания в группы", "потеря наблюдений после подбора похожих объектов"],
            do_not_interpret_as=["полное решение проблемы selection bias"],
            what_would_change_decision=["Плохой overlap или большие SMD после matching должны остановить интерпретацию."],
        ),
        _safety_item(
            method="IPTW",
            decision="draft" if has_outcome and has_treatment and has_controls and rows >= 50 and not has_role_conflict else "blocked",
            why="IPTW строит псевдопопуляцию весами, поэтому особенно чувствителен к экстремальным propensity score.",
            required_columns=[name for name in [outcome, treatment, *controls[:2]] if name],
            assumptions=["Положительная вероятность попасть в любую группу для похожих наблюдений.", "Нет ненаблюдаемого смешения."],
            diagnostics=["экстремальные веса", "стабилизированные веса", "баланс после взвешивания", "обрезка экстремальных весов"],
            do_not_interpret_as=["надежный эффект без проверки весов"],
            what_would_change_decision=["Экстремальные веса или слабый overlap переводят метод в blocked."],
        ),
        _safety_item(
            method="Doubly Robust Estimator",
            decision="draft" if has_outcome and has_treatment and has_controls and rows >= 100 and not has_role_conflict else "blocked",
            why="Doubly Robust полезен после propensity/outcome моделей, но не отменяет требования к данным до воздействия.",
            required_columns=[name for name in [outcome, treatment, *controls[:3]] if name],
            assumptions=["Хотя бы одна из двух моделей хорошо задана.", "Факторы сравнения не являются post-treatment."],
            diagnostics=["качество модели вероятности попасть в воздействие", "качество модели целевой метрики", "баланс", "чувствительность к набору факторов"],
            do_not_interpret_as=["автоматически надежную каузальную оценку"],
            what_would_change_decision=["Если propensity/overlap плохие, сначала чинить дизайн, а не estimator."],
        ),
        _safety_item(
            method="Double Machine Learning",
            decision="draft" if has_outcome and has_treatment and len(controls) >= 2 and rows >= 200 and not has_role_conflict else "blocked",
            why="DML имеет смысл, когда есть много факторов и достаточно строк для перекрёстного обучения; на маленьких данных он часто создаёт иллюзию строгости.",
            required_columns=[name for name in [outcome, treatment, *controls[:3]] if name],
            assumptions=["Нет утечки информации.", "Факторы измерены до воздействия.", "Вспомогательные модели стабильны на разбиениях."],
            diagnostics=["перекрёстное обучение", "чувствительность к моделям", "проверка на более позднем периоде", "пост-фактум признаки"],
            do_not_interpret_as=["черный ящик, который сам доказал причинность"],
            what_would_change_decision=["Меньше 200 строк или мало факторов лучше оставить для простых моделей и EDA."],
        ),
        _safety_item(
            method="Causal Impact",
            decision="draft" if has_outcome and has_time and intervention and rows >= 30 else "blocked",
            why="Causal Impact требует понятной даты события и временного ряда, который можно прогнозировать по периоду до события.",
            required_columns=[name for name in [time_col, outcome] if name],
            assumptions=["Есть стабильный pre-period.", "Нет одновременных внешних шоков.", "Контрольные ряды не затронуты событием."],
            diagnostics=["регулярность временной сетки", "длина pre-period", "сезонность", "контрольные ряды"],
            do_not_interpret_as=["эффект события без явной даты события"],
            what_would_change_decision=["Явная колонка даты запуска или параметр события нужны для настоящего запуска."],
        ),
        _safety_item(
            method="Interrupted Time Series",
            decision="draft" if has_outcome and has_time and intervention and rows >= 30 else "blocked",
            why="ITS смотрит перелом тренда после события, но легко путает событие с сезонностью или внешним шоком.",
            required_columns=[name for name in [time_col, outcome] if name],
            assumptions=["Одна понятная точка вмешательства.", "До события тренд достаточно стабилен."],
            diagnostics=["pre-trend", "autocorrelation", "сезонность", "placebo cutoff"],
            do_not_interpret_as=["доказательство без контрольного ряда"],
            what_would_change_decision=["Контрольный ряд или несколько placebo cutoff сильно повышают доверие."],
        ),
        _safety_item(
            method="Synthetic Control",
            decision="draft" if has_outcome and has_time and has_entity and intervention and entity_count >= 3 else "blocked",
            why="Synthetic Control нужен, когда есть один/несколько затронутых объектов и пул похожих доноров.",
            required_columns=[name for name in [entity, time_col, outcome] if name],
            assumptions=["Доноры не затронуты событием.", "До события можно хорошо восстановить траекторию treated объекта."],
            diagnostics=["качество pre-period fit", "donor weights", "placebo по донорам", "длина истории до события"],
            do_not_interpret_as=["метод без donor pool"],
            what_would_change_decision=["Если объектов-доноров меньше трех или pre-period короткий, метод блокируется."],
        ),
        _safety_item(
            method="Instrumental Variables",
            decision="draft" if instrument and has_outcome and has_treatment else "blocked",
            why="IV нельзя выбирать автоматически без предметной защиты exclusion restriction.",
            required_columns=[name for name in [outcome, treatment, instrument] if name],
            assumptions=["Инструмент влияет на outcome только через воздействие.", "Инструмент связан с воздействием.", "Инструмент не связан с скрытыми причинами outcome."],
            diagnostics=["first stage", "слабый инструмент", "exclusion restriction как бизнес-допущение", "overidentification при нескольких инструментах"],
            do_not_interpret_as=["валидный IV только потому, что поле похоже на инструмент"],
            what_would_change_decision=["Нужен явный дизайн: лотерея, eligibility, distance, assignment rule или внешнее правило назначения."],
        ),
        _safety_item(
            method="Regression Discontinuity",
            decision="draft" if running_variable and has_outcome else "blocked",
            why="RD работает около порога; без явного running variable и cutoff его нельзя честно запускать.",
            required_columns=[name for name in [outcome, running_variable] if name],
            assumptions=["Наблюдения не манипулируют попаданием выше/ниже порога.", "Вокруг cutoff группы похожи."],
            diagnostics=["density test", "баланс ковариат около cutoff", "bandwidth sensitivity", "визуальный скачок"],
            do_not_interpret_as=["обычную регрессию по числовому скору"],
            what_would_change_decision=["Явная колонка cutoff/threshold или бизнес-правило порога нужны для draft."],
        ),
        _safety_item(
            method="Kaplan-Meier",
            decision="draft" if duration and event else "blocked",
            why="KM подходит для time-to-event, если есть длительность наблюдения и бинарный факт события.",
            required_columns=[name for name in [duration, event] if name],
            assumptions=["Duration считается от одного понятного старта.", "Censoring трактуется одинаково во всех строках."],
            diagnostics=["доля событий", "цензура", "нулевые/отрицательные duration", "разные стартовые точки"],
            do_not_interpret_as=["причинный эффект факторов на событие"],
            what_would_change_decision=["Без event или duration survival-анализ блокируется."],
        ),
        _safety_item(
            method="Cox Proportional Hazards",
            decision="draft" if duration and event and has_controls else "blocked",
            why="Cox сравнивает hazard с учетом факторов, но требует отдельной проверки proportional hazards.",
            required_columns=[name for name in [duration, event, *controls[:2]] if name],
            assumptions=["Отношение hazard примерно стабильно во времени.", "Факторы измерены до события."],
            diagnostics=["proportional hazards", "цензура", "time-varying effects", "малое число событий"],
            do_not_interpret_as=["простое изменение вероятности события в процентах"],
            what_would_change_decision=["Нарушение proportional hazards переводит задачу к stratified/time-varying моделям."],
        ),
    ]
    return matrix


def _safety_item(
    *,
    method: str,
    decision: str,
    why: str,
    required_columns: list[str],
    assumptions: list[str],
    diagnostics: list[str],
    do_not_interpret_as: list[str],
    what_would_change_decision: list[str],
) -> dict[str, Any]:
    support = _method_support_contract(method)
    return {
        "method": method,
        "decision": decision,
        "calculation_support": CALCULATION_SUPPORT.get(method, "recognized_only"),
        "support_level": support["support_level"],
        "sampling_policy": support["sampling_policy"],
        "why": why,
        "required_columns": [name for name in required_columns if name],
        "assumptions": assumptions,
        "diagnostics": diagnostics,
        "do_not_interpret_as": do_not_interpret_as,
        "what_would_change_decision": what_would_change_decision,
    }


def _apply_pipeline_decisions_to_safety(
    matrix: list[dict[str, Any]],
    pipelines: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    stopped_by_method = {
        str(pipeline.get("method")): pipeline
        for pipeline in pipelines
        if pipeline.get("status") == "stopped"
    }
    if "Difference in Differences" in stopped_by_method:
        stopped_by_method["TWFE"] = stopped_by_method["Difference in Differences"]
    result: list[dict[str, Any]] = []
    for item in matrix:
        updated = dict(item)
        pipeline = stopped_by_method.get(str(item["method"]))
        if pipeline:
            reasons = _pipeline_blocking_messages(pipeline)
            updated["decision"] = "blocked"
            updated["why"] = str(
                (reasons or [pipeline.get("question") or "Метод остановлен предварительной проверкой."])[0]
            )
            updated["blocking_reasons"] = reasons
        result.append(updated)
    return result


def _pipeline_blocking_messages(pipeline: dict[str, Any]) -> list[str]:
    """Извлекает именно причины остановки, не смешивая их с положительными score-фразами."""
    rows = pipeline.get("result_table") or []
    row_reasons = []
    for row in rows:
        decision = str(row.get("decision") or row.get("решение") or "").lower()
        reason = row.get("reason") or row.get("причина")
        if reason and any(token in decision for token in ("останов", "скрыт", "исключ", "не интерпрет")):
            row_reasons.append(str(reason))
    explicit = [str(reason) for reason in pipeline.get("blocking_reasons") or [] if str(reason).strip()]
    if row_reasons:
        return _dedupe(row_reasons)
    if explicit:
        return _dedupe(explicit)
    score_reasons = [str(reason) for reason in pipeline.get("score_reasons") or [] if str(reason).strip()]
    return score_reasons[:1]


def _apply_safety_to_methods(
    methods: list[dict[str, Any]],
    matrix: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    safety_by_method = {str(item["method"]): item for item in matrix}
    result: list[dict[str, Any]] = []
    for method in methods:
        updated = dict(method)
        safety = safety_by_method.get(str(method["method"]))
        if safety:
            updated["safety_decision"] = safety["decision"]
            updated["status"] = "blocked" if safety["decision"] == "blocked" else "possible"
            updated["reason"] = safety["why"]
        result.append(updated)
    return result



def _build_method_contracts(
    matrix: list[dict[str, Any]],
    pipelines: list[dict[str, Any]],
    roles: dict[str, list[str]],
    grain_hypothesis: dict[str, Any],
) -> list[dict[str, Any]]:
    """Собирает единый исследовательский контракт после всех расчётов и проверок."""
    pipelines_by_method = {
        _canonical_method_name(str(pipeline.get("method", ""))): pipeline
        for pipeline in pipelines
    }
    contracts = []
    for safety in matrix:
        method = str(safety["method"])
        support = _method_support_contract(method)
        pipeline = pipelines_by_method.get(_canonical_method_name(method))
        decision = str(safety.get("decision", "draft"))
        calculation_support = str(safety.get("calculation_support", "recognized_only"))
        calculation_status = (
            str(pipeline.get("calculation_status", pipeline.get("status", "draft")))
            if pipeline
            else "not_started" if calculation_support != "recognized_only" else "not_available"
        )
        result_available = bool(
            pipeline
            and decision != "blocked"
            and calculation_status not in {"stopped", "not_started", "not_available"}
            and (pipeline.get("result_publication") or {}).get("status") != "hidden"
            and pipeline.get("result_table")
        )
        gates = _build_decision_gates(
            safety=safety,
            pipeline=pipeline,
            roles=roles,
            grain_hypothesis=grain_hypothesis,
        )
        contracts.append(
            {
                "method": method,
                "question": _method_research_question(
                    method,
                    _first(roles["outcome_candidates"]) or "целевая метрика",
                    _first(roles["treatment_candidates"]) or "воздействие",
                ),
                "estimand": _method_estimand(method, roles),
                "required_grain": _required_grain_for_method(method, grain_hypothesis),
                "required_columns": list(safety.get("required_columns") or []),
                "role_hypotheses": {
                    "outcome": _first(roles["outcome_candidates"]),
                    "treatment": _first(roles["treatment_candidates"]),
                    "time": _first(roles["time_candidates"]),
                    "entity": _first(roles["panel_entity_candidates"]) or _first(roles["entity_candidates"]),
                },
                "structural_checks": [
                    gate for gate in gates if gate["code"] in {"question_defined", "required_structure"}
                ],
                "leakage_checks": [
                    gate for gate in gates if gate["code"] == "role_and_leakage_safety"
                ],
                "diagnostics": list(safety.get("diagnostics") or []),
                "external_assumptions": list(safety.get("assumptions") or []),
                "calculation_support": calculation_support,
                "support_level": support["support_level"],
                "sampling_policy": support["sampling_policy"],
                "reference_implementation": support["reference_implementation"],
                "certification_note": support["certification_note"],
                "calculation_status": calculation_status,
                "safety_decision": decision,
                "claim_type": _method_claim_type(method),
                "result": {
                    "available": result_available,
                    "pipeline_id": pipeline.get("id") if pipeline else None,
                    "rows": len(pipeline.get("result_table") or []) if pipeline else 0,
                },
                "result_publication": (
                    dict(pipeline.get("result_publication") or {})
                    if pipeline
                    else {"status": "not_available", "causal_interpretation_allowed": False}
                ),
                "interpretation": dict(pipeline.get("interpretation") or {}) if pipeline else {},
                "uncertainty": dict(pipeline.get("uncertainty") or {}) if pipeline else {"available": False},
                "practical_significance": (
                    str(pipeline.get("practical_significance", "")) if pipeline else "Не оценивается без расчётного пайплайна."
                ),
                "do_not_claim": (
                    list(pipeline.get("do_not_claim") or [])
                    if pipeline
                    else list(safety.get("do_not_interpret_as") or [])
                ),
                "what_would_change_decision": list(safety.get("what_would_change_decision") or []),
                "evidence_refs": _method_contract_evidence_refs(safety, pipeline),
                "decision_gates": gates,
                "blocking_reason_codes": (
                    list(pipeline.get("blocking_reason_codes") or [])
                    if pipeline and pipeline.get("blocking_reason_codes")
                    else [gate["code"] for gate in gates if gate["status"] == "failed"]
                ),
                "decision_gate_failure_codes": [
                    gate["code"] for gate in gates if gate["status"] == "failed"
                ],
                "pipeline_blocking_reason_codes": list(pipeline.get("blocking_reason_codes") or []) if pipeline else [],
                "blocking_reason_details": list(pipeline.get("blocking_reason_details") or []) if pipeline else [],
            }
        )
    contracted_methods = {
        _canonical_method_name(str(contract["method"]))
        for contract in contracts
    }
    for pipeline in pipelines:
        method = str(pipeline.get("method", ""))
        if _canonical_method_name(method) in contracted_methods:
            continue
        contracts.append(_pipeline_only_method_contract(pipeline, roles, grain_hypothesis))
    return contracts


def _pipeline_only_method_contract(
    pipeline: dict[str, Any],
    roles: dict[str, list[str]],
    grain_hypothesis: dict[str, Any],
) -> dict[str, Any]:
    """Создаёт контракт для расчётного пайплайна, которого нет в каталоге методов."""
    method = str(pipeline.get("method", ""))
    support = _method_support_contract(method, calculation_support_override="full")
    status = str(pipeline.get("safety_decision", pipeline.get("status", "draft")))
    safety = {
        "method": method,
        "decision": "blocked" if status == "stopped" else status,
        "calculation_support": "full",
        "why": str(pipeline.get("question", "")),
        "required_columns": [],
        "assumptions": list(pipeline.get("cautions") or []),
        "diagnostics": list(pipeline.get("how_to_read") or []),
        "do_not_interpret_as": list(pipeline.get("do_not_claim") or []),
        "what_would_change_decision": list(pipeline.get("blocking_reasons") or []),
    }
    gates = _build_decision_gates(
        safety=safety,
        pipeline=pipeline,
        roles=roles,
        grain_hypothesis=grain_hypothesis,
    )
    calculation_status = str(pipeline.get("calculation_status", pipeline.get("status", "draft")))
    return {
        "method": method,
        "question": str(pipeline.get("question", "")),
        "estimand": _method_estimand(method, roles),
        "required_grain": _required_grain_for_method(method, grain_hypothesis),
        "required_columns": [],
        "role_hypotheses": {
            "outcome": _first(roles["outcome_candidates"]),
            "treatment": _first(roles["treatment_candidates"]),
            "time": _first(roles["time_candidates"]),
            "entity": _first(roles["panel_entity_candidates"]) or _first(roles["entity_candidates"]),
        },
        "structural_checks": [gate for gate in gates if gate["code"] in {"question_defined", "required_structure"}],
        "leakage_checks": [gate for gate in gates if gate["code"] == "role_and_leakage_safety"],
        "diagnostics": list(pipeline.get("how_to_read") or []),
        "external_assumptions": list(pipeline.get("cautions") or []),
        "calculation_support": "full",
        "support_level": support["support_level"],
        "sampling_policy": support["sampling_policy"],
        "reference_implementation": support["reference_implementation"],
        "certification_note": support["certification_note"],
        "calculation_status": calculation_status,
        "safety_decision": status,
        "claim_type": str(pipeline.get("claim_type", _method_claim_type(method))),
        "result": {
            "available": (
                bool(pipeline.get("result_table"))
                and calculation_status != "stopped"
                and status not in {"blocked", "stopped"}
                and (pipeline.get("result_publication") or {}).get("status") != "hidden"
            ),
            "pipeline_id": pipeline.get("id"),
            "rows": len(pipeline.get("result_table") or []),
        },
        "result_publication": dict(pipeline.get("result_publication") or {}),
        "interpretation": dict(pipeline.get("interpretation") or {}),
        "uncertainty": dict(pipeline.get("uncertainty") or {}),
        "practical_significance": str(pipeline.get("practical_significance", "")),
        "do_not_claim": list(pipeline.get("do_not_claim") or []),
        "what_would_change_decision": list(pipeline.get("blocking_reasons") or []),
        "evidence_refs": [f"research_pipelines.{pipeline.get('id')}", "research_pipelines.metrics"],
        "decision_gates": gates,
        "blocking_reason_codes": (
            list(pipeline.get("blocking_reason_codes") or [])
            or [gate["code"] for gate in gates if gate["status"] == "failed"]
        ),
        "decision_gate_failure_codes": [gate["code"] for gate in gates if gate["status"] == "failed"],
        "pipeline_blocking_reason_codes": list(pipeline.get("blocking_reason_codes") or []),
        "blocking_reason_details": list(pipeline.get("blocking_reason_details") or []),
    }


def _build_decision_gates(
    *,
    safety: dict[str, Any],
    pipeline: dict[str, Any] | None,
    roles: dict[str, list[str]],
    grain_hypothesis: dict[str, Any],
) -> list[dict[str, Any]]:
    method = str(safety["method"])
    decision = str(safety.get("decision", "draft"))
    support = str(safety.get("calculation_support", "recognized_only"))
    required_columns = list(safety.get("required_columns") or [])
    role_conflicts = list(roles.get("role_conflicts") or [])
    calculation_status = (
        str(pipeline.get("calculation_status", pipeline.get("status", "draft")))
        if pipeline
        else "not_started" if support != "recognized_only" else "not_available"
    )
    structure_failed = decision == "blocked" and not role_conflicts
    leakage_failed = decision == "blocked" and bool(role_conflicts)
    diagnostics_passed = bool(pipeline and calculation_status == "ready" and decision == "ready")
    causal = _method_claim_type(method) == "causal candidate"
    return [
        _decision_gate("question_defined", "Вопрос определён", "passed" if safety.get("why") else "failed", ["method_safety_matrix", "role_hypotheses"], "Уточнить целевую метрику и исследовательский вопрос."),
        _decision_gate("required_structure", "Обязательная структура данных", "failed" if structure_failed else "passed", ["method_safety_matrix.required_columns", *[f"columns.{name}" for name in required_columns]], "Добавить или восстановить обязательные поля и нужный уровень наблюдения."),
        _decision_gate("role_and_leakage_safety", "Конфликты ролей и утечки", "failed" if leakage_failed else "warning" if grain_hypothesis.get("heuristic_score", 0) < 0.5 else "passed", ["auto_roles.role_conflicts", "grain_hypothesis"], "Подтвердить роли, хронологию полей и единицу наблюдения."),
        _decision_gate("calculation_available", "Расчётный движок доступен", "warning" if support == "recognized_only" else "passed", ["method_safety_matrix.calculation_support"], "Реализовать или подключить расчётный пайплайн для метода."),
        _decision_gate("calculation_completed", "Технический расчёт выполнен", "failed" if calculation_status == "stopped" else "warning" if calculation_status in {"not_started", "not_available", "draft"} else "passed", ["research_pipelines", "method_safety_matrix.calculation_support"], "Запустить поддерживаемый расчёт и устранить технические причины остановки."),
        _decision_gate("observed_diagnostics", "Наблюдаемые диагностики", "passed" if diagnostics_passed else "not_applicable" if decision == "blocked" else "warning", ["method_safety_matrix.diagnostics", "research_pipelines.metrics"], "Выполнить перечисленные диагностики и проверить устойчивость результата."),
        _decision_gate("external_assumptions", "Внешние предпосылки", "not_applicable" if decision == "blocked" else "warning" if causal or decision == "draft" else "passed", ["method_safety_matrix.assumptions", "data_contract"], "Подтвердить предпосылки предметным знанием или внешним исследовательским контрактом."),
    ]


def _decision_gate(code: str, title: str, status: str, evidence_refs: list[str], resolution: str) -> dict[str, Any]:
    return {
        "code": code,
        "title": title,
        "status": status,
        "evidence_refs": evidence_refs,
        "resolution": "" if status == "passed" else resolution,
    }


def _method_estimand(method: str, roles: dict[str, list[str]]) -> str:
    outcome = _first(roles["outcome_candidates"]) or "целевая метрика"
    treatment = _first(roles["treatment_candidates"]) or "воздействие"
    canonical = _canonical_method_name(method)
    if canonical in {"Difference in Differences", "TWFE"}:
        return f"Изменение {outcome!r} после {treatment!r} относительно контрольной динамики."
    if canonical in {"Propensity Score Matching", "IPTW", "Doubly Robust Estimator", "Double Machine Learning"}:
        return f"Средний эффект {treatment!r} на {outcome!r} при заявленных предпосылках."
    if canonical == "A/B Test":
        return f"Разница среднего {outcome!r} между случайно назначенными группами."
    if canonical in {"Kaplan-Meier", "Cox Proportional Hazards"}:
        return "Вероятность не встретить событие к моменту времени или относительная интенсивность события."
    if canonical in {"OLS", "Logistic Regression", "Poisson Regression"}:
        return f"Условная ассоциация или прогноз для {outcome!r}; не причинный эффект."
    return f"Описательная или диагностическая характеристика для {outcome!r}."


def _required_grain_for_method(method: str, grain_hypothesis: dict[str, Any]) -> str:
    canonical = _canonical_method_name(method)
    if canonical in {"Difference in Differences", "TWFE"}:
        return "Одна строка на объект и период."
    if canonical in {"Kaplan-Meier", "Cox Proportional Hazards"}:
        return "Одна строка на объект с единым стартом наблюдения, duration и event."
    if canonical in {"Causal Impact", "Interrupted Time Series", "Synthetic Control"}:
        return "Одна строка на временную точку и, при необходимости, объект."
    return str(grain_hypothesis.get("label", "Уровень строки требует уточнения."))


def _method_contract_evidence_refs(safety: dict[str, Any], pipeline: dict[str, Any] | None) -> list[str]:
    refs = ["method_safety_matrix"]
    if safety.get("required_columns"):
        refs.append("columns")
    if pipeline:
        refs.extend([f"research_pipelines.{pipeline.get('id')}", "research_pipelines.metrics"])
    return refs



def _build_reliability_summary(pipelines: list[dict[str, Any]]) -> dict[str, Any]:
    """Проверяет инварианты публикации результатов после всех расчётов и блокировок."""
    publication_counts = {
        "published": 0,
        "shown_with_caveats": 0,
        "restricted": 0,
        "hidden": 0,
        "unknown": 0,
    }
    violations = []
    for pipeline in pipelines:
        try:
            contract = _pipeline_from_dict(pipeline)
        except (TypeError, ValueError) as error:
            contract = None
        publication = contract.result_publication if contract else pipeline.get("result_publication") or {}
        publication_status = str(publication.get("status", "unknown"))
        publication_counts[publication_status if publication_status in publication_counts else "unknown"] += 1
        pipeline_id = contract.pipeline_id if contract else str(pipeline.get("id", "unknown"))
        try:
            (contract.governance if contract else None) or GovernanceContract.from_pipeline(pipeline)
        except (TypeError, ValueError) as error:
            violations.append(
                {
                    "pipeline_id": pipeline_id,
                    "code": "invalid_governance_contract",
                    "message": str(error),
                }
            )
        pipeline_status = contract.status if contract else str(pipeline.get("status", "draft"))
        safety_decision = contract.safety_decision if contract else str(pipeline.get("safety_decision", pipeline_status))
        calculation_status = contract.calculation_status if contract else str(pipeline.get("calculation_status", pipeline_status))
        claim_type = contract.claim_type if contract else str(pipeline.get("claim_type", "descriptive"))
        result_interpretable = contract.optional("result_interpretable") if contract else pipeline.get("result_interpretable")
        causal_allowed = (
            contract.optional("causal_interpretation_allowed")
            if contract
            else pipeline.get("causal_interpretation_allowed")
        )
        blocking_codes = contract.blocking_reason_codes if contract else list(pipeline.get("blocking_reason_codes") or [])
        if pipeline_status == "stopped" and publication_status != "hidden":
            violations.append({"pipeline_id": pipeline_id, "code": "stopped_result_not_hidden"})
        if (
            claim_type == "causal candidate"
            and safety_decision != "ready"
            and causal_allowed is True
        ):
            violations.append({"pipeline_id": pipeline_id, "code": "causal_draft_marked_as_causal"})
        if publication_status == "hidden" and result_interpretable is not False:
            violations.append({"pipeline_id": pipeline_id, "code": "hidden_result_marked_interpretable"})
        if (
            pipeline_status == "draft"
            or safety_decision == "draft"
            or calculation_status == "draft"
        ) and publication_status == "published":
            violations.append({"pipeline_id": pipeline_id, "code": "draft_result_marked_as_published"})
        if pipeline_status == "stopped" and not blocking_codes:
            violations.append({"pipeline_id": pipeline_id, "code": "stopped_pipeline_without_reason_code"})
        interpretation = contract.interpretation if contract else pipeline.get("interpretation")
        interpretation_valid = (
            isinstance(interpretation, dict)
            and isinstance(interpretation.get("computed_result"), str)
            and bool(interpretation.get("computed_result", "").strip())
            and isinstance(interpretation.get("allowed_conclusions"), list)
            and isinstance(interpretation.get("forbidden_conclusions"), list)
            and isinstance(interpretation.get("next_decision_steps"), list)
        )
        if not interpretation_valid:
            violations.append({"pipeline_id": pipeline_id, "code": "incomplete_interpretation_contract"})
        p_value_records: list[dict[str, Any]] = []
        payloads = (
            {
                "result_table": contract.result_rows,
                "diagnostic_result_table": contract.optional("diagnostic_result_table", []),
                "metrics": contract.metrics_dict,
            }
            if contract
            else {
                table_name: pipeline.get(table_name) or {}
                for table_name in ("result_table", "diagnostic_result_table", "metrics")
            }
        )
        for table_name, payload in payloads.items():
            _collect_nested_p_values(
                payload or {},
                p_value_records,
                {"table_name": table_name},
                path=(table_name,),
            )
        multiple_testing = contract.multiple_testing if contract else pipeline.get("multiple_testing") or {}
        if p_value_records and not multiple_testing:
            violations.append({"pipeline_id": pipeline_id, "code": "missing_multiple_testing_audit"})
        if (
            multiple_testing.get("exploratory_tests_count", 0)
            and any(
                record["container"].get("multiple_testing_family") == "exploratory_search"
                and record["container"].get("p_value_adjusted_bh") is None
                for record in p_value_records
            )
        ):
            violations.append({"pipeline_id": pipeline_id, "code": "exploratory_p_value_without_adjustment"})
    return {
        "pipelines_checked": len(pipelines),
        "publication_counts": publication_counts,
        "invariant_violations": violations,
        "decision": "failed" if violations else "ok",
    }


def _apply_safety_to_pipelines(
    pipelines: list[dict[str, Any]],
    matrix: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    safety_by_method = {
        _canonical_method_name(str(item["method"])): item
        for item in matrix
    }
    result: list[dict[str, Any]] = []
    for pipeline in pipelines:
        updated = dict(pipeline)
        calculation_status = str(updated.get("status", "draft"))
        updated["calculation_status"] = calculation_status
        safety = safety_by_method.get(_canonical_method_name(str(updated.get("method"))))
        if not safety:
            updated["safety_decision"] = calculation_status
            result.append(updated)
            continue
        decision = str(safety.get("decision", "draft"))
        updated["safety_decision"] = decision
        updated["status"] = "stopped" if decision == "blocked" else decision
        if decision == "blocked":
            updated["title"] = f"Навигатор остановил {pipeline.get('method', 'метод')}"
            updated["score"] = min(float(pipeline.get("score", 20)), 20)
            updated["score_reasons"] = [
                str(safety["why"]),
                *list(pipeline.get("score_reasons") or []),
            ][:4]
            updated["blocking_reasons"] = list(safety.get("blocking_reasons") or [str(safety["why"])])
            updated["cautions"] = [
                "Результат пайплайна нельзя использовать, пока safety-конфликт не разрешен.",
                *list(pipeline.get("cautions") or []),
            ]
        result.append(updated)
    return result


def _build_column_semantics(
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> dict[str, dict[str, Any]]:
    conflicts_by_column = {
        str(item["column"]): item for item in roles.get("role_conflicts", [])
    }
    result: dict[str, dict[str, Any]] = {}
    for card in profile["column_cards"]:
        name = str(card["name"])
        semantic_roles = []
        for role_key, role_name in (
            ("outcome_candidates", "outcome"),
            ("treatment_candidates", "treatment"),
            ("control_candidates", "control"),
            ("time_candidates", "time"),
            ("entity_candidates", "entity"),
            ("panel_entity_candidates", "panel_entity"),
        ):
            if name in roles.get(role_key, []):
                semantic_roles.append(role_name)
        result[name] = {
            "kind": card["kind"],
            "unique": card["unique"],
            "uniqueness_rate": card["uniqueness_rate"],
            "is_constant": card["is_constant"],
            "is_near_constant": card["is_near_constant"],
            "is_unique_identifier": card["is_unique_identifier"],
            "is_repeated_entity": card["is_repeated_entity"],
            "semantic_roles": semantic_roles or ["unknown"],
            "measurement_stage": card.get("measurement_stage", "unknown"),
            "conflict": conflicts_by_column.get(name),
        }
    return result


def _filter_method_cards_by_safety(
    cards: list[dict[str, Any]],
    matrix: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    blocked = {
        _canonical_method_name(str(item["method"]))
        for item in matrix
        if item.get("decision") == "blocked"
    }
    return [
        card
        for card in cards
        if _canonical_method_name(str(card.get("method"))) not in blocked
    ]


def _filter_method_cards_by_specification(
    cards: list[dict[str, Any]],
    roles: dict[str, list[str]],
) -> list[dict[str, Any]]:
    primary_outcome = _first(roles.get("outcome_candidates", []))
    candidate_outcomes = roles.get("outcome_candidates", [])
    result: list[dict[str, Any]] = []
    for card in cards:
        text = " ".join(
            str(card.get(key, ""))
            for key in ("research_question", "example", "why", "what_it_gives")
        ).lower()
        mentioned = [name for name in candidate_outcomes if name.lower() in text]
        mismatched = bool(primary_outcome and mentioned and primary_outcome not in mentioned)
        if mismatched:
            continue
        updated = dict(card)
        updated["outcome"] = primary_outcome
        updated["specification"] = {
            "method": str(updated.get("method", "")),
            "claim_type": str(updated.get("claim_type", "descriptive")),
            "outcome": primary_outcome,
            "preflight_passed": True,
            "blocking_reasons": [],
        }
        result.append(updated)
    return result


def _filter_next_steps_by_safety(
    steps: list[str],
    matrix: list[dict[str, Any]],
    *,
    fallback: list[str],
) -> list[str]:
    blocked = {
        str(item["method"]): _method_step_keywords(str(item["method"]))
        for item in matrix
        if item.get("decision") == "blocked"
    }
    filtered = [
        str(step)
        for step in steps
        if not any(
            any(keyword in str(step).lower() for keyword in keywords)
            for keywords in blocked.values()
        )
    ]
    return filtered[:5] or fallback[:5]


def _method_step_keywords(method: str) -> set[str]:
    keywords = {
        "OLS": {"ols", "линейн", "регрессионн"},
        "Propensity Score Matching": {"psm", "propensity", "матчинг"},
        "IPTW": {"iptw"},
        "Difference in Differences": {"difference in differences", "did"},
        "TWFE": {"twfe"},
        "Double Machine Learning": {"double machine learning", "dml"},
        "Kaplan-Meier": {"kaplan", "kaplan-meier"},
        "Cox Proportional Hazards": {"cox"},
    }
    return keywords.get(method, {method.lower()})



def _has_randomization_design(profile: dict[str, Any]) -> bool:
    return any(
        re.search(r"(experiment|variant|ab_group|test_group)", str(card["name"]), re.I)
        for card in profile["column_cards"]
    )


def _column_unique_count(profile: dict[str, Any], name: str | None) -> int:
    if not name:
        return 0
    for card in profile["column_cards"]:
        if card["name"] == name:
            return int(card.get("unique", 0))
    return 0


def _column_kind_by_name(profile: dict[str, Any], name: str | None) -> str | None:
    if not name:
        return None
    for card in profile["column_cards"]:
        if card["name"] == name:
            return str(card.get("kind"))
    return None


def _normalize_insights(insights: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for insight in insights[:5]:
        item = dict(insight)
        item.setdefault("claim_type", _guess_claim_type(item))
        item.setdefault("evidence_refs", [])
        item.setdefault(
            "evidence_status",
            "linked_to_computed_evidence" if item["evidence_refs"] else "hypothesis_without_direct_evidence",
        )
        normalized.append(item)
    return normalized


def _guess_claim_type(insight: dict[str, Any]) -> str:
    text = " ".join(str(insight.get(key, "")) for key in ("title", "body", "caution")).lower()
    if any(word in text for word in ("причин", "effect", "treatment", "intervention")):
        return "causal candidate"
    if any(word in text for word in ("модель", "predict", "прогноз")):
        return "predictive"
    if any(word in text for word in ("нельзя", "не найден", "недостаточно", "unsupported")):
        return "unsupported"
    return "descriptive"


def _enrich_method_cards(
    method_cards: list[dict[str, Any]],
    method_priority: dict[str, list[dict[str, str]]],
    roles: dict[str, list[str]],
) -> list[dict[str, Any]]:
    tier_by_method = {
        item["method"]: item["tier"]
        for group in method_priority.values()
        for item in group
    }
    outcome = _first(roles["outcome_candidates"]) or "outcome"
    treatment = _first(roles["treatment_candidates"]) or "treatment"
    controls = roles["control_candidates"][:5]

    enriched: list[dict[str, Any]] = []
    for card in method_cards[:6]:
        method = str(card.get("method", "Метод"))
        item = dict(card)
        item.setdefault("priority", tier_by_method.get(method, "после диагностик"))
        item["claim_type"] = _method_claim_type(method)
        item.setdefault(
            "research_question",
            _method_research_question(method, outcome, treatment),
        )
        item.setdefault("outcome", outcome)
        item.setdefault("treatment", treatment if method != "Correlation Screening" else "")
        item.setdefault("controls", controls)
        item.setdefault("diagnostics", _method_diagnostics(method))
        item["docs"] = METHOD_LIBRARY_LINKS.get(method, [])
        enriched.append(item)
    return enriched


def _method_claim_type(method: str) -> str:
    text = method.lower().replace("‑", "-").replace("–", "-")
    if any(word in text for word in ("chi-square", "time-series", "time series", "χ²", "дашборд", "cohort", "когорт", "apriori", "ассоциац", "latency", "задерж")):
        return "descriptive"
    if any(word in text for word in ("gradient boost", "xgboost", "roc-auc", "roc auc", "gini", "джини")):
        return "predictive"
    if any(
        word in text
        for word in ("kaplan-meier", "cox proportional hazards", "group comparison", "metric audit")
    ):
        return "descriptive"
    if any(word in text for word in ("cluster", "кластер", "decomposition", "декомпоз", "chi-square", "каппа", "correlation")):
        return "descriptive"
    if any(word in text for word in ("random forest", "дерево", "logistic", "логист", "poisson", "negative binomial", "cross-validation", "кросс-валидац", "classification")):
        return "predictive"
    if _canonical_method_name(method) == "OLS" or method in {"Descriptive EDA", "Confidence Intervals"}:
        return "descriptive"
    causal_methods = {
        "Difference in Differences",
        "TWFE",
        "Propensity Score Matching",
        "IPTW",
        "Doubly Robust Estimator",
        "Double Machine Learning",
        "Causal Impact",
        "Interrupted Time Series",
        "Synthetic Control",
        "Instrumental Variables",
        "Regression Discontinuity",
        "A/B Test",
    }
    return "causal candidate" if _canonical_method_name(method) in causal_methods else "descriptive"


def _method_research_question(method: str, outcome: str, treatment: str) -> str:
    if method == "Correlation Screening":
        return f"Какие метрики сильнее всего связаны с {outcome!r}, не выдавая связь за причинность?"
    if method in {"Difference in Differences", "TWFE"}:
        return f"Изменился ли {outcome!r} после воздействия {treatment!r} сильнее, чем в контрольной группе?"
    if method in {"Propensity Score Matching", "IPTW", "Doubly Robust Estimator"}:
        return f"Чем отличаются наблюдения с {treatment!r}=1 и {treatment!r}=0 при похожих controls?"
    if method == "Double Machine Learning":
        return f"Каков устойчивый эффект {treatment!r} на {outcome!r} после гибкого учета controls?"
    if method == "Causal Impact":
        return f"Отклонился ли {outcome!r} после события от ожидаемой временной траектории?"
    if method == "OLS":
        return f"Какие факторы статистически связаны с {outcome!r} в baseline-регрессии?"
    return f"Что метод {method} может сказать про {outcome!r}?"


def _method_diagnostics(method: str) -> list[str]:
    diagnostics = {
        "OLS": ["остатки и выбросы", "мультиколлинеарность", "leakage и post-outcome признаки"],
        "Correlation Screening": ["производные метрики", "общие знаменатели", "устойчивость на подвыборках"],
        "Difference in Differences": ["pre-trends", "дата intervention", "состав treated/control"],
        "TWFE": ["баланс панели", "staggered adoption", "кластерные стандартные ошибки"],
        "Propensity Score Matching": ["overlap", "standardized mean differences", "потеря наблюдений после matching"],
        "IPTW": ["экстремальные веса", "balance после взвешивания", "positivity"],
        "Doubly Robust Estimator": ["пересечение похожих объектов в группах", "качество модели целевой метрики", "качество модели вероятности попасть в воздействие"],
        "Double Machine Learning": ["cross-fitting", "leakage", "устойчивость к выбору nuisance-моделей"],
        "Causal Impact": ["стабильный pre-period", "сезонность", "одновременные шоки"],
    }
    return diagnostics.get(method, ["пропуски", "выбросы", "устойчивость результата"])


def _build_pre_modeling_checklist(
    profile: dict[str, Any],
    roles: dict[str, list[str]],
    associations: list[dict[str, Any]],
) -> list[dict[str, str]]:
    checklist = [
        {
            "title": "Единица наблюдения",
            "body": "Зафиксировать уровень строки: строка это пользователь, сотрудник-месяц, сессия или другая единица.",
        },
        {
            "title": "Пропуски и качество данных",
            "body": "Проверить колонки с высокой долей пропусков и понять, пропуск случаен или систематичен.",
        },
        {
            "title": "Производные метрики",
            "body": "Разделить исходные метрики и производные показатели, чтобы не моделировать одно и то же дважды.",
        },
        {
            "title": "Leakage",
            "body": "Убрать признаки, которые могли быть посчитаны после outcome или напрямую из outcome.",
        },
    ]
    if roles["treatment_candidates"]:
        checklist.append(
            {
                "title": "Баланс treatment/control",
                "body": "Сравнить группы до моделирования: размеры, controls, overlap и экстремальные propensity score.",
            }
        )
    if roles["time_candidates"]:
        checklist.append(
            {
                "title": "Временная структура",
                "body": "Проверить сезонность, gaps, pre-period и точную дату события или запуска.",
            }
        )
    if associations:
        checklist.append(
            {
                "title": "Сильные ассоциации",
                "body": "Проверить, не являются ли сильные корреляции следствием общего знаменателя или формулы.",
            }
        )
    if profile["rows"] < 100:
        checklist.append(
            {
                "title": "Размер выборки",
                "body": "Для причинных методов выборка мала; лучше начать с описательной статистики и сбора данных.",
            }
        )
    return checklist[:8]


def _build_report_next_steps(
    method_priority: dict[str, list[dict[str, str]]],
    pre_modeling_checklist: list[dict[str, str]],
    profile: dict[str, Any],
) -> list[str]:
    steps = [
        "Зафиксировать уровень строки и выбрать одну главную целевую метрику для первой итерации.",
        "Пройти чеклист качества данных: пропуски, выбросы, leakage, производные метрики.",
    ]
    nested_columns = _profile_columns_with(profile, lambda card: card.get("has_nested_values"))
    status_codes = _profile_columns_with(profile, lambda card: card.get("is_status_code"))
    service_flags = _profile_columns_with(profile, lambda card: card.get("is_service_flag"))
    if nested_columns:
        steps.append(
            f"Нормализовать вложенные поля {', '.join(nested_columns[:3])}: сделать has_<code>, count_<field> или primary_<field> до любых моделей."
        )
    if status_codes:
        steps.append(
            f"Подтвердить порядок кодов {', '.join(status_codes[:3])}; если шкала номинальная, анализировать как категории, а не как среднее число."
        )
    if service_flags:
        steps.append(
            f"Проверить правила расчёта служебных флагов {', '.join(service_flags[:3])}, чтобы не принять derived flag за независимое воздействие."
        )
    start_methods = [item["method"] for item in method_priority["start_here"][:2]]
    if start_methods:
        steps.append(f"Запустить baseline: {', '.join(start_methods)}.")
    after_checks = [item["method"] for item in method_priority["after_checks"][:2]]
    if after_checks:
        steps.append(f"После диагностик проверить causal-candidate методы: {', '.join(after_checks)}.")
    if pre_modeling_checklist:
        steps.append("Сохранить спорные предпосылки отдельным списком, чтобы не смешивать гипотезы и доказательства.")
    return steps[:5]


def _profile_columns_with(profile: dict[str, Any], predicate: Any) -> list[str]:
    """Возвращает имена колонок профиля по простому предикату карточки."""
    return [
        str(card["name"])
        for card in profile.get("column_cards", [])
        if predicate(card)
    ]


def _build_executive_summary(
    *,
    profile: dict[str, Any],
    roles: dict[str, list[str]],
    methods: list[dict[str, Any]],
    insights: list[dict[str, Any]],
    method_priority: dict[str, list[dict[str, str]]],
) -> list[str]:
    possible_count = sum(1 for item in methods if item["status"] == "possible")
    summary = [
        f"Данные: {profile['rows']} строк и {profile['columns']} колонок; найдено {possible_count} применимых методов-кандидатов.",
    ]
    if roles["outcome_candidates"]:
        summary.append(f"Главные кандидаты на то, что объяснять: {', '.join(roles['outcome_candidates'][:3])}.")
    if roles["treatment_candidates"]:
        summary.append(f"Поля, похожие на воздействие или группу сравнения: {', '.join(roles['treatment_candidates'][:3])}.")
    if method_priority["start_here"]:
        summary.append(
            "Начать разумнее с: "
            + ", ".join(item["method"] for item in method_priority["start_here"][:3])
            + "."
        )
    if any(insight.get("claim_type") == "causal candidate" for insight in insights):
        summary.append("Причинные гипотезы помечены как кандидаты: их нельзя читать как доказанный эффект без предпосылок.")
    elif insights:
        summary.append("Текущие инсайты в основном описательные; причинные выводы требуют отдельной идентификационной стратегии.")
    return summary[:5]


def _build_micro_study(
    df: pd.DataFrame,
    profile: dict[str, Any],
    roles: dict[str, list[str]],
    method_priority: dict[str, list[dict[str, str]]],
    method_safety_matrix: list[dict[str, Any]],
) -> dict[str, Any]:
    method_names = [item["method"] for item in method_priority["start_here"]]
    allowed_methods = {
        str(item["method"])
        for item in method_safety_matrix
        if item.get("decision") != "blocked"
    }
    method_names = [method for method in method_names if method in allowed_methods]
    outcome = _first(roles["outcome_candidates"])
    treatment = _first(roles["treatment_candidates"])
    controls = [
        name
        for name in roles["control_candidates"][:4]
        if name not in {outcome, treatment}
    ]
    if outcome:
        unsafe_controls = {
            name for name in controls if _is_explicit_formula_pair(outcome, name)
        }
        numeric_controls = [name for name in controls if name in profile["numeric_columns"]]
        unsafe_controls.update(_find_unsafe_predictors(df, outcome, numeric_controls))
        controls = [name for name in controls if name not in unsafe_controls]

    if outcome and controls and "Logistic Regression" in method_names:
        formula = f'Q("{outcome}") ~ ' + " + ".join(f'Q("{name}")' for name in controls)
        return _with_micro_study_story({
            "title": "Первое микро-исследование: логистическая регрессия",
            "method": "Logistic Regression",
            "question": f"Какие поля связаны с вероятностью события {outcome!r}?",
            "why": "Бинарную целевую метрику корректнее моделировать как вероятность события, а не через OLS.",
            "code": "\n".join(
                [
                    "import numpy as np",
                    "import statsmodels.formula.api as smf",
                    f"work = df[[{outcome!r}, *{controls!r}]].dropna().copy()",
                    f"model = smf.logit({formula!r}, data=work).fit()",
                    "result = model.summary2().tables[1]",
                    "result['odds_ratio'] = np.exp(result['Coef.'])",
                    "result",
                ]
            ),
            "read_result": [
                "Odds ratio выше 1 означает связь с большей вероятностью события, ниже 1 — с меньшей.",
                "Сравнивай модель с baseline и проверяй качество на отложенной выборке.",
                "Это ассоциативная/предиктивная модель, а не доказательство причинного эффекта.",
            ],
            "stop_if": [
                "В объясняющие признаки попали поля, рассчитанные после события.",
                "Положительный класс крайне редок, а качество оценивается только accuracy.",
                "Модель не проходит проверку калибровки или нестабильна на временном holdout.",
            ],
        }, profile, roles)

    if outcome and controls and "Poisson Regression" in method_names:
        formula = f'Q("{outcome}") ~ ' + " + ".join(f'Q("{name}")' for name in controls)
        return _with_micro_study_story({
            "title": "Первое микро-исследование: Poisson-регрессия",
            "method": "Poisson Regression",
            "question": f"Какие поля связаны с ожидаемым количеством {outcome!r}?",
            "why": "Для счетчика Poisson-регрессия обычно содержательнее OLS, но требует проверки overdispersion.",
            "code": "\n".join(
                [
                    "import numpy as np",
                    "import statsmodels.formula.api as smf",
                    f"work = df[[{outcome!r}, *{controls!r}]].dropna().copy()",
                    f"model = smf.poisson({formula!r}, data=work).fit()",
                    "result = model.summary2().tables[1]",
                    "result['incidence_rate_ratio'] = np.exp(result['Coef.'])",
                    "result",
                ]
            ),
            "read_result": [
                "Incidence rate ratio выше 1 связан с большим ожидаемым количеством событий.",
                "Сравни среднее и дисперсию целевой метрики: сильный избыток дисперсии ослабляет обычный Poisson.",
                "Это ассоциативная модель, а не причинный эффект.",
            ],
            "stop_if": [
                "В объясняющие признаки попали компоненты или производные целевой метрики.",
                "Дисперсия целевой метрики многократно превышает среднее.",
                "Большинство значений равны нулю и нужна zero-inflated модель.",
            ],
        }, profile, roles)

    if outcome and "OLS" in method_names:
        columns = [name for name in [outcome, treatment, *controls] if name]
        formula_parts = [f'Q("{name}")' for name in [treatment, *controls] if name]
        formula = f'Q("{outcome}") ~ ' + " + ".join(formula_parts or ["1"])
        code = "\n".join(
            [
                "import statsmodels.formula.api as smf",
                "",
                f"columns = {columns!r}",
                "work = df[columns].dropna().copy()",
                f"model = smf.ols({formula!r}, data=work).fit(cov_type='HC3')",
                "print(model.summary())",
                "",
                "# Более компактная таблица коэффициентов",
                "coef_table = model.summary2().tables[1]",
                "coef_table[['Coef.', 'Std.Err.', 'P>|z|', '[0.025', '0.975]']]",
            ]
        )
        return _with_micro_study_story({
            "title": "Первое микро-исследование: простая регрессия",
            "method": "OLS",
            "question": f"Какие поля заметно связаны с {outcome!r}, если смотреть на них вместе?",
            "why": "Это хороший первый черновик: он не доказывает причину, но быстро показывает, какие связи стоит проверять глубже.",
            "code": code,
            "read_result": [
                "Коэффициент показывает ожидаемое изменение целевой метрики при изменении признака на 1 единицу, если остальные поля в формуле держать постоянными.",
                "p-value помогает понять, насколько связь устойчива статистически, но не превращает связь в причинный эффект.",
                "Если знак коэффициента меняется при добавлении контролей, гипотеза хрупкая и требует отдельной проверки.",
            ],
            "stop_if": [
                "Целевая метрика почти полностью считается из одного из признаков.",
                "В формулу попали поля, рассчитанные после целевой метрики.",
                "Остатки модели выглядят сильно скошенными или держатся на нескольких выбросах.",
            ],
        }, profile, roles)

    if outcome and len(profile["numeric_columns"]) >= 2:
        code = "\n".join(
            [
                "numeric = df.select_dtypes('number')",
                "corr = numeric.corr(method='spearman').abs()",
                "pairs = corr.where(~corr.isna()).stack().reset_index()",
                "pairs.columns = ['left', 'right', 'abs_spearman']",
                "pairs = pairs[pairs['left'] < pairs['right']]",
                "pairs.sort_values('abs_spearman', ascending=False).head(20)",
            ]
        )
        return _with_micro_study_story({
            "title": "Первое микро-исследование: карта сильных связей",
            "method": "Correlation Screening",
            "question": f"Какие числовые поля двигаются вместе с {outcome!r} или друг с другом?",
            "why": "Это быстрый способ найти подозрительные пары метрик и производные показатели.",
            "code": code,
            "read_result": [
                "Высокая корреляция часто означает общий знаменатель, формулу или повтор одной и той же сущности.",
                "Сильную пару стоит открыть вручную и понять бизнес-смысл обеих колонок.",
            ],
            "stop_if": [
                "Большинство сильных связей объясняются формулами, а не поведением людей или процесса.",
                "В данных слишком много пропусков после отбора числовых колонок.",
            ],
        }, profile, roles)

    return _with_micro_study_story({
        "title": "Первое микро-исследование: описательный разбор",
        "method": "Descriptive EDA",
        "question": "Что вообще находится в данных и какие поля достаточно надежны для анализа?",
        "why": "Если целевая метрика или группа сравнения неясны, сначала нельзя честно выбирать причинный метод.",
        "code": "df.describe(include='all').T",
        "read_result": [
            "Сначала ищем пропуски, константные поля, выбросы и странные уровни категорий.",
            "После этого выбираем одну целевую метрику и одну гипотезу для проверки.",
        ],
        "stop_if": [
            "Непонятно, что означает одна строка данных.",
            "Нет поля, которое можно разумно считать целевой метрикой.",
        ],
    }, profile, roles)


def _with_micro_study_story(
    study: dict[str, Any],
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> dict[str, Any]:
    """Добавляет к микро-исследованию сюжетный слой без изменения выбранного метода."""
    method = str(study.get("method", "Descriptive EDA"))
    outcome = str(_first(roles.get("outcome_candidates", [])) or "целевая метрика")
    treatment = str(_first(roles.get("treatment_candidates", [])) or "группа/воздействие")
    time_col = str(_first(roles.get("time_candidates", [])) or "время")
    entity = str(_first(roles.get("entity_candidates", [])) or _first(roles.get("panel_entity_candidates", [])) or "объект")
    rows = int(profile.get("rows", 0))
    columns = int(profile.get("columns", 0))
    numeric_count = len(profile.get("numeric_columns", []))
    time_count = len(profile.get("time_columns", []))

    story_by_method = {
        "Logistic Regression": {
            "story_title": f"История: где чаще происходит событие {outcome!r}?",
            "observation": (
                f"В данных есть бинарная целевая метрика {outcome!r} и факторы, которые можно проверить как "
                "карту ассоциаций. Это похоже на задачу поиска условий, при которых событие случается чаще."
            ),
            "hypothesis": f"Некоторые признаки могут быть связаны с большей или меньшей вероятностью события {outcome!r}.",
            "why_it_matters": "Такой разбор помогает понять, где искать риски, точки роста или сегменты для отдельного анализа.",
            "run_now": "Построить логистическую регрессию как черновую карту вероятности события и проверить качество на отложенной выборке.",
            "interpretation": "Смотреть не только знак и p-value, но и odds ratio, калибровку, баланс классов и устойчивость на другом периоде.",
            "stop_line": "Не утверждать, что признак вызывает событие: он может быть маркером сложности, сегмента или позднего статуса.",
            "next_dataframe": f"{entity}, период/дата, {outcome}_0_1, признаки до события, сегмент, источник/канал, train_validation_period.",
        },
        "Poisson Regression": {
            "story_title": f"История: почему меняется количество {outcome!r}?",
            "observation": (
                f"Целевая метрика {outcome!r} похожа на счётчик. Это открывает вопрос не о среднем вообще, "
                "а о том, какие условия связаны с большим числом событий."
            ),
            "hypothesis": f"Ожидаемое количество {outcome!r} может отличаться между объектами или периодами после учёта базовых факторов.",
            "why_it_matters": "Счётчики часто отражают нагрузку, продуктивность, ошибки или спрос, поэтому полезно быстро найти драйверы разброса.",
            "run_now": "Проверить Poisson-регрессию, dispersion, долю нулей и при необходимости сравнить с Negative Binomial.",
            "interpretation": "Incidence rate ratio выше 1 означает связь с большим ожидаемым числом событий, но масштаб зависит от единицы признака.",
            "stop_line": "Не читать результат как причинный эффект и не доверять обычному Poisson при сильном избытке дисперсии или нулевой инфляции.",
            "next_dataframe": f"{entity}, {time_col}, {outcome}_count, exposure/длительность окна, факторы до события, сегмент.",
        },
        "OLS": {
            "story_title": f"История: что связано с {outcome!r}?",
            "observation": (
                f"В данных есть числовая целевая метрика {outcome!r} и несколько потенциальных объясняющих полей. "
                "Это хороший первый черновик для карты связей."
            ),
            "hypothesis": f"{treatment!r} и контроли могут быть связаны с изменением {outcome!r}, но это пока не причинный дизайн.",
            "why_it_matters": "Регрессия помогает отделить совсем слабые связи от кандидатов, которые стоит проверять глубже.",
            "run_now": "Построить компактную OLS-спецификацию, проверить устойчивость коэффициентов и исключить производные поля.",
            "interpretation": "Коэффициент показывает ассоциацию при фиксированных остальных полях; важны знак, интервал и устойчивость спецификации.",
            "stop_line": "Не утверждать влияние или эффект политики, если нет дизайна назначения воздействия и проверки утечки.",
            "next_dataframe": f"{entity}, {time_col}, {outcome}, {treatment}, факторы до воздействия, сегменты, источник данных.",
        },
        "Correlation Screening": {
            "story_title": "История: какие метрики подозрительно движутся вместе?",
            "observation": (
                f"В профиле есть {numeric_count} числовых полей. Это позволяет быстро найти пары, которые могут быть "
                "формулами, повтором одной сущности или настоящими кандидатами на гипотезу."
            ),
            "hypothesis": "Самые сильные связи могут указывать либо на полезную зависимость, либо на техническую производную метрику.",
            "why_it_matters": "Такой аудит защищает от красивых, но пустых выводов, когда одна метрика почти считается из другой.",
            "run_now": "Построить Spearman-карту сильных связей, открыть top-пары и вручную разметить формулы/общие знаменатели.",
            "interpretation": "Высокая корреляция — это повод задать вопрос, а не доказательство механизма.",
            "stop_line": "Не строить причинную историю по корреляции и не моделировать вместе метрику и её компоненты.",
            "next_dataframe": f"{entity}, {time_col}, исходные метрики, производные метрики отдельно, бизнес-описание формул.",
        },
        "Descriptive EDA": {
            "story_title": "История: что вообще лежит в датафрейме?",
            "observation": (
                f"Датафрейм содержит {rows} строк и {columns} колонок. Пока безопаснее начать с карты качества, "
                "ролей колонок и единицы наблюдения."
            ),
            "hypothesis": "Перед выбором метода нужно понять, какая строка является объектом анализа и какая метрика действительно целевая.",
            "why_it_matters": "Хорошая постановка часто экономит больше времени, чем ранний запуск сложной модели.",
            "run_now": "Проверить пропуски, типы колонок, константы, дубли, вложенные значения и первые кандидаты на цель/время/объект.",
            "interpretation": "Результат EDA — это карта данных и список вопросов, а не статистическое доказательство.",
            "stop_line": "Не выбирать причинный метод, пока не определены уровень строки, цель, событие/воздействие и временная логика.",
            "next_dataframe": f"{entity}, {time_col if time_count else 'period/date'}, target_metric, exposure_or_group, controls_before_metric.",
        },
    }
    story = story_by_method.get(method, story_by_method["Descriptive EDA"])
    updated = dict(study)
    updated.update(story)
    updated["story_contract"] = {
        "source": "deterministic_profile_and_method_choice",
        "claim_type": _method_claim_type(method),
        "uses_llm": False,
        "raw_rows_used": False,
    }
    return updated


def _add_micro_study_specification(
    study: dict[str, Any],
    roles: dict[str, list[str]],
) -> dict[str, Any]:
    updated = dict(study)
    method = str(updated.get("method", "Descriptive EDA"))
    updated["specification"] = {
        "method": method,
        "claim_type": _method_claim_type(method),
        "outcome": _first(roles.get("outcome_candidates", [])),
        "exposure": _first(roles.get("treatment_candidates", [])),
        "preflight_passed": True,
        "blocking_reasons": [],
    }
    return updated


def _build_research_tracks(
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> list[dict[str, Any]]:
    tracks = []
    for outcome in roles.get("outcome_candidates", [])[:3]:
        local_roles = dict(roles)
        local_roles["outcome_candidates"] = [outcome]
        model = _build_outcome_model(profile, local_roles)
        tracks.append(
            {
                "outcome": outcome,
                "family": model["family"],
                "recommended_model": model["recommended_model"],
                "status": "candidate",
                "question": f"Что объясняет или предсказывает {outcome!r}?",
            }
        )
    return tracks


def _build_visual_overview(
    profile: dict[str, Any],
    associations: list[dict[str, Any]],
    method_priority: dict[str, list[dict[str, str]]],
) -> dict[str, Any]:
    cards = profile["column_cards"]
    missing = sorted(cards, key=lambda item: item["missing_rate"], reverse=True)[:8]
    kinds = {
        "числовые": len(profile["numeric_columns"]),
        "время": len(profile["time_columns"]),
        "категории": len(profile["categorical_columns"]),
        "id": len(profile["id_like_columns"]),
        "бинарные": len(profile["binary_columns"]),
    }
    method_counts = {
        "начать": len(method_priority["start_here"]),
        "после проверок": len(method_priority["after_checks"]),
        "пока рано": len(method_priority["too_early"]),
    }
    return {
        "missing": [
            {"label": item["name"], "value": round(float(item["missing_rate"]) * 100, 2)}
            for item in missing
            if item["missing_rate"] > 0
        ],
        "kinds": [{"label": key, "value": value} for key, value in kinds.items() if value],
        "methods": [{"label": key, "value": value} for key, value in method_counts.items()],
        "associations": [
            {
                "label": " / ".join(item["columns"]),
                "value": round(max(abs(item["pearson"]), abs(item["spearman"])) * 100, 1),
            }
            for item in associations[:6]
        ],
    }


def _build_research_pipelines(
    *,
    df: pd.DataFrame,
    profile: dict[str, Any],
    roles: dict[str, list[str]],
    associations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    pipelines: list[dict[str, Any]] = []
    iv = _build_iv_pipeline(df, profile, roles)
    if iv:
        pipelines.append(iv)
    rd = _build_rd_pipeline(df, profile, roles)
    if rd:
        pipelines.append(rd)
    its = _build_its_pipeline(df, profile, roles)
    if its:
        pipelines.append(its)
    synthetic_control = _build_synthetic_control_pipeline(df, profile, roles)
    if synthetic_control:
        pipelines.append(synthetic_control)
    doubly_robust = _build_doubly_robust_pipeline(df, profile, roles)
    if doubly_robust:
        pipelines.append(doubly_robust)
    dml = _build_dml_pipeline(df, profile, roles)
    if dml:
        pipelines.append(dml)
    did = _build_did_pipeline(df, profile, roles)
    if did:
        pipelines.append(did)
    survival = _build_survival_pipeline(df, profile, roles)
    if survival:
        pipelines.append(survival)
    cox = _build_cox_pipeline(df, profile, roles)
    if cox:
        pipelines.append(cox)
    propensity = _build_propensity_pipeline(df, profile, roles)
    if propensity:
        pipelines.append(propensity)
    psm = _build_psm_pipeline(df, profile, roles)
    if psm:
        pipelines.append(psm)
    iptw = _build_iptw_pipeline(df, profile, roles)
    if iptw:
        pipelines.append(iptw)
    metric_audit = _build_metric_audit_pipeline(associations)
    if metric_audit:
        pipelines.append(metric_audit)
    logistic = _build_logistic_pipeline(df, profile, roles)
    if logistic:
        pipelines.append(logistic)
    poisson = _build_poisson_pipeline(df, profile, roles)
    if poisson:
        pipelines.append(poisson)
    ols = _build_ols_pipeline(df, profile, roles)
    if ols:
        pipelines.append(ols)
    group_comparison = _build_group_comparison_pipeline(df, profile, roles)
    if group_comparison:
        pipelines.append(group_comparison)
    segment_comparison = _build_segment_comparison_pipeline(df, profile, roles)
    if segment_comparison:
        pipelines.append(segment_comparison)
    correlation = _build_correlation_pipeline(associations)
    if correlation:
        pipelines.append(correlation)
    ordered = _select_research_pipelines(pipelines, limit=len(pipelines))
    return [
        {
            **pipeline,
            "featured_in_html": index < 3,
        }
        for index, pipeline in enumerate(ordered)
    ]


def _finalize_research_pipelines(
    pipelines: list[dict[str, Any]],
    method_safety_matrix: list[dict[str, Any]],
    roles: dict[str, list[str]],
    grain_hypothesis: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Единообразно применяет безопасность, интерпретацию и публикационные контракты."""
    finalized_matrix = _apply_pipeline_decisions_to_safety(method_safety_matrix, pipelines)
    finalized_pipelines = _apply_safety_to_pipelines(pipelines, finalized_matrix)
    finalized_pipelines = [_add_evidence_contract(pipeline, roles) for pipeline in finalized_pipelines]
    contracts = _build_method_contracts(
        finalized_matrix,
        finalized_pipelines,
        roles,
        grain_hypothesis,
    )
    finalized_matrix = _attach_method_contracts_to_safety_matrix(finalized_matrix, contracts)
    finalized_pipelines = _attach_method_contracts_to_pipelines(finalized_pipelines, contracts)
    return finalized_pipelines, finalized_matrix, contracts


def _validate_research_pipeline_contracts(pipelines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Прогоняет legacy pipeline dict через typed checkpoint без изменения публичной формы."""
    return [_validate_research_pipeline(pipeline) for pipeline in pipelines]


def _build_alternative_specification_pipelines(
    *,
    df: pd.DataFrame,
    profile: dict[str, Any],
    inferred_roles: dict[str, list[str]],
    associations: list[dict[str, Any]],
    research_specifications: list[dict[str, Any]],
    grain_hypothesis: dict[str, Any],
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    selected = [
        specification
        for specification in research_specifications
        if specification.get("selected_for_calculation")
        and specification.get("status") != "primary_for_automatic_calculations"
    ]
    for specification in selected:
        local_roles = _roles_for_specification(inferred_roles, specification)
        local_matrix = _build_method_safety_matrix(profile, local_roles)
        pipelines = _build_research_pipelines(
            df=df,
            profile=profile,
            roles=local_roles,
            associations=associations,
        )
        pipelines = [
            pipeline
            for pipeline in pipelines
            if _build_pipeline_specification(pipeline, local_roles).get("outcome") == specification.get("outcome")
        ]
        pipelines, _, _ = _finalize_research_pipelines(
            pipelines,
            local_matrix,
            local_roles,
            grain_hypothesis,
        )
        result.extend(_annotate_pipelines_with_specification(pipelines, specification, primary=False))
    return result


def _annotate_pipelines_with_specification(
    pipelines: list[dict[str, Any]],
    specification: dict[str, Any],
    *,
    primary: bool,
) -> list[dict[str, Any]]:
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


def _mark_featured_pipelines(
    pipelines: list[dict[str, Any]],
    specifications: list[dict[str, Any]],
    *,
    limit: int,
) -> list[dict[str, Any]]:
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
            featured_ids.append(str(sorted(candidates, key=_featured_pipeline_sort_key)[0].get("id")))
        if len(featured_ids) >= limit:
            break
    for pipeline in sorted(pipelines, key=_featured_pipeline_sort_key):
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
            if pipeline.get("status") == "stopped" and pipeline.get("blocking_reasons")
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


def _apply_multiple_testing_audit(
    pipelines: list[dict[str, Any]],
    specifications: list[dict[str, Any]],
    research_context: ResearchContext,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Аудирует множественный поиск и ограничивает интерпретацию выбранных результатов."""
    if research_context.analysis_mode == "confirmatory":
        analysis_mode = "confirmatory"
    elif research_context.outcome or research_context.treatment or research_context.primary_method:
        analysis_mode = "guided_exploratory"
    else:
        analysis_mode = "exploratory"

    tests: list[dict[str, Any]] = []
    updated_pipelines = [dict(pipeline) for pipeline in pipelines]
    typed_pipelines: dict[int, ResearchPipelineContract | None] = {}
    for pipeline in updated_pipelines:
        try:
            typed_pipelines[id(pipeline)] = _pipeline_from_dict(pipeline)
        except (TypeError, ValueError):
            typed_pipelines[id(pipeline)] = None

    for pipeline_index, pipeline in enumerate(updated_pipelines):
        typed = typed_pipelines[id(pipeline)]
        research_specification = (
            typed.research_specification
            if typed is not None
            else dict(pipeline.get("research_specification") or {})
        )
        pipeline_id = typed.pipeline_id if typed is not None else str(pipeline.get("id", "unknown"))
        method = typed.method if typed is not None else str(pipeline.get("method", ""))
        specification_id = (
            typed.specification_id
            if typed is not None
            else str(pipeline.get("specification_id", ""))
        )
        outcome = str(research_specification.get("outcome") or "")
        is_confirmatory_method = bool(
            analysis_mode == "confirmatory"
            and _canonical_method_name(method)
            == _canonical_method_name(str(research_context.primary_method or ""))
        )
        if is_confirmatory_method and outcome == str(research_context.outcome or ""):
            family = "confirmatory_primary"
        elif is_confirmatory_method and outcome in research_context.secondary_metrics:
            family = "confirmatory_secondary"
        elif is_confirmatory_method and outcome in research_context.guardrail_metrics:
            family = "confirmatory_guardrail"
        else:
            family = "exploratory_search"
        for table_name in ("result_table", "diagnostic_result_table"):
            if typed is not None and table_name == "result_table":
                source_rows = typed.result_rows
            elif typed is not None:
                source_rows = typed.optional("diagnostic_result_table", [])
            else:
                source_rows = pipeline.get(table_name) or []
            rows = [dict(row) for row in source_rows or []]
            pipeline[table_name] = rows
            for row_index, row in enumerate(rows):
                raw = row.get("p_value")
                try:
                    p_value = float(raw)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(p_value) or not 0 <= p_value <= 1:
                    continue
                tests.append(
                    {
                        "pipeline_index": pipeline_index,
                        "pipeline_id": pipeline_id,
                        "method": method,
                        "specification_id": specification_id,
                        "table_name": table_name,
                        "row_index": row_index,
                        "family": family,
                        "test_role": "inferential",
                        "p_value": p_value,
                        "container": row,
                    }
                )
        metrics = typed.metrics_dict if typed is not None else dict(pipeline.get("metrics") or {})
        _collect_nested_p_values(
            metrics,
            tests,
            {
                "pipeline_index": pipeline_index,
                "pipeline_id": pipeline_id,
                "method": method,
                "specification_id": specification_id,
                "table_name": "metrics",
                "family": family,
            },
            path=(),
        )
        pipeline["metrics"] = metrics

    inferential_tests = [test for test in tests if test["test_role"] == "inferential"]
    diagnostic_tests = [test for test in tests if test["test_role"] == "diagnostic"]
    exploratory_tests = [test for test in inferential_tests if test["family"] == "exploratory_search"]
    derived_metric_families = _derived_metric_families_from_tests(inferential_tests)
    confirmatory_families = {
        "confirmatory_primary",
        "confirmatory_secondary",
        "confirmatory_guardrail",
    }
    confirmatory_tests = [test for test in inferential_tests if test["family"] in confirmatory_families]
    adjusted = _benjamini_hochberg([float(test["p_value"]) for test in exploratory_tests])
    for test, adjusted_p in zip(exploratory_tests, adjusted):
        container = test["container"]
        container["p_value_adjusted_bh"] = _round_float(adjusted_p)
        container["multiple_testing_family"] = "exploratory_search"

    for test in tests:
        if test["family"] not in confirmatory_families:
            continue
        test["container"]["multiple_testing_family"] = test["family"]
    confirmatory_adjusted = _holm_adjustment(
        [float(test["p_value"]) for test in confirmatory_tests]
    )
    for test, adjusted_p in zip(confirmatory_tests, confirmatory_adjusted):
        test["container"]["p_value_adjusted_holm"] = _round_float(adjusted_p)

    for pipeline in updated_pipelines:
        typed = typed_pipelines[id(pipeline)]
        pipeline_id = typed.pipeline_id if typed is not None else str(pipeline.get("id"))
        publication = (
            typed.result_publication
            if typed is not None
            else dict(pipeline.get("result_publication") or {})
        )
        interpretation = (
            typed.interpretation
            if typed is not None
            else dict(pipeline.get("interpretation") or {})
        )
        pipeline_tests = [test for test in inferential_tests if test["pipeline_id"] == pipeline_id]
        pipeline_diagnostics = [test for test in diagnostic_tests if test["pipeline_id"] == pipeline_id]
        exploratory_count = sum(test["family"] == "exploratory_search" for test in pipeline_tests)
        primary_count = sum(test["family"] == "confirmatory_primary" for test in pipeline_tests)
        secondary_count = sum(test["family"] == "confirmatory_secondary" for test in pipeline_tests)
        guardrail_count = sum(test["family"] == "confirmatory_guardrail" for test in pipeline_tests)
        confirmatory_count = primary_count + secondary_count + guardrail_count
        pipeline["multiple_testing"] = {
            "analysis_mode": analysis_mode,
            "tests_count": len(pipeline_tests),
            "confirmatory_tests_count": confirmatory_count,
            "primary_tests_count": primary_count,
            "secondary_tests_count": secondary_count,
            "guardrail_tests_count": guardrail_count,
            "exploratory_tests_count": exploratory_count,
            "diagnostic_tests_count": len(pipeline_diagnostics),
            "correction_method": "Benjamini-Hochberg" if exploratory_count else "not_applicable",
            "cautions": [
                "Benjamini-Hochberg лучше интерпретируется при независимости или положительной зависимости проверок.",
                "Скорректированный exploratory p-value не превращает результат в заранее подтверждённую гипотезу.",
            ]
            if pipeline_tests
            else [],
        }
        if exploratory_count and publication.get("status") == "published":
            publication["status"] = "shown_with_caveats"
            publication["interpretation_scope"] = (
                "исследовательский результат с поправкой на множественный поиск"
            )
            publication["causal_interpretation_allowed"] = False
            pipeline["result_publication"] = publication
            pipeline["causal_interpretation_allowed"] = False
        if exploratory_count:
            interpretation["forbidden_conclusions"] = _dedupe(
                list(interpretation.get("forbidden_conclusions") or [])
                + [
                    "Нельзя трактовать сырой p-value как подтверждение гипотезы после автоматического перебора постановок."
                ]
            )
            interpretation["next_decision_steps"] = _dedupe(
                list(interpretation.get("next_decision_steps") or [])
                + [
                    "Проверить p-value с поправкой Benjamini-Hochberg и подтвердить результат на независимых данных."
                ]
            )
            pipeline["interpretation"] = interpretation
        pipeline["governance_contract"] = GovernanceContract.from_pipeline(pipeline).to_dict()

    raw_values = [float(test["p_value"]) for test in tests]
    adjusted_values = [
        float(test["container"]["p_value_adjusted_bh"])
        for test in exploratory_tests
    ]
    audit = {
        "analysis_mode": analysis_mode,
        "requested_analysis_mode": research_context.analysis_mode,
        "primary_method": research_context.primary_method,
        "specifications_considered": len(specifications),
        "specifications_selected": sum(bool(item.get("selected_for_calculation")) for item in specifications),
        "pipelines_evaluated": len(updated_pipelines),
        "tests_count": len(tests),
        "inferential_tests_count": len(inferential_tests),
        "diagnostic_tests_count": len(diagnostic_tests),
        "confirmatory_tests_count": sum(test["family"] in confirmatory_families for test in tests),
        "primary_tests_count": sum(test["family"] == "confirmatory_primary" for test in tests),
        "secondary_tests_count": sum(test["family"] == "confirmatory_secondary" for test in tests),
        "guardrail_tests_count": sum(test["family"] == "confirmatory_guardrail" for test in tests),
        "exploratory_tests_count": len(exploratory_tests),
        "correction_method": "Benjamini-Hochberg" if exploratory_tests else "not_applicable",
        "confirmatory_correction_method": "Holm" if confirmatory_tests else "not_applicable",
        "derived_metric_families": derived_metric_families,
        "cautions": [
            "Benjamini-Hochberg контролирует ожидаемую долю ложных находок и лучше работает при независимости или положительной зависимости тестов.",
            "Если метрики являются производными друг от друга, их p-value нельзя читать как полностью независимые проверки.",
            "Скорректированный exploratory p-value остаётся исследовательским сигналом; для подтверждения нужна заранее заданная постановка или независимая репликация.",
        ],
        "raw_min_p_value": _round_float(min(raw_values)) if raw_values else None,
        "adjusted_min_p_value": _round_float(min(adjusted_values)) if adjusted_values else None,
        "selection_warning": (
            "Автоматический поиск создаёт множественность: сырые p-value являются исследовательскими."
            if exploratory_tests
            else "Подтверждающая семья отделена от вторичных исследовательских результатов."
        ),
        "replication_required": bool(exploratory_tests),
    }
    return updated_pipelines, audit


def _synchronize_method_contracts_with_pipelines(
    contracts: list[dict[str, Any]],
    pipelines: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Обновляет публичные контракты после общего governance-аудита."""
    typed_pipelines: list[tuple[dict[str, Any], ResearchPipelineContract | None]] = []
    for pipeline in pipelines:
        try:
            typed_pipelines.append((pipeline, _pipeline_from_dict(pipeline)))
        except (TypeError, ValueError):
            typed_pipelines.append((pipeline, None))

    primary_by_method: dict[str, tuple[dict[str, Any], ResearchPipelineContract | None]] = {}
    for pipeline, typed in typed_pipelines:
        research_specification = (
            typed.optional("research_specification", {})
            if typed
            else pipeline.get("research_specification", {})
        )
        if isinstance(research_specification, dict) and research_specification.get("primary"):
            method = typed.method if typed else str(pipeline.get("method", ""))
            primary_by_method[_canonical_method_name(method)] = (pipeline, typed)

    synchronized = []
    for contract in contracts:
        updated = dict(contract)
        match = primary_by_method.get(_canonical_method_name(str(contract.get("method", ""))))
        pipeline, typed = match if match else (None, None)
        if pipeline:
            updated["result_publication"] = (
                typed.result_publication if typed else dict(pipeline.get("result_publication") or {})
            )
            updated["interpretation"] = (
                typed.interpretation if typed else dict(pipeline.get("interpretation") or {})
            )
            updated["multiple_testing"] = (
                typed.multiple_testing if typed else dict(pipeline.get("multiple_testing") or {})
            )
        synchronized.append(updated)
    for pipeline, typed in typed_pipelines:
        contract = dict(pipeline.get("method_contract") or {})
        if contract:
            contract["result_publication"] = (
                typed.result_publication if typed else dict(pipeline.get("result_publication") or {})
            )
            contract["interpretation"] = (
                typed.interpretation if typed else dict(pipeline.get("interpretation") or {})
            )
            contract["multiple_testing"] = (
                typed.multiple_testing if typed else dict(pipeline.get("multiple_testing") or {})
            )
            pipeline["method_contract"] = contract
    return synchronized


def _collect_nested_p_values(
    value: Any,
    records: list[dict[str, Any]],
    metadata: dict[str, Any],
    *,
    path: tuple[str, ...],
) -> None:
    """Находит p-value в диагностических метриках, сохраняя место для поправки."""
    if isinstance(value, dict):
        raw = value.get("p_value")
        try:
            p_value = float(raw)
        except (TypeError, ValueError):
            p_value = math.nan
        if math.isfinite(p_value) and 0 <= p_value <= 1:
            diagnostic_tokens = {
                "srm",
                "diagnostics",
                "diagnostic",
                "pretrend",
                "placebo",
                "baseline_balance",
                "balance",
                "goodness_of_fit",
            }
            test_role = "diagnostic" if diagnostic_tokens & set(path) else "inferential"
            records.append(
                {
                    **metadata,
                    "p_value": p_value,
                    "container": value,
                    "test_role": test_role,
                    "path": list(path),
                }
            )
        for key, nested in value.items():
            if isinstance(nested, (dict, list)):
                _collect_nested_p_values(nested, records, metadata, path=(*path, str(key)))
    elif isinstance(value, list):
        for index, nested in enumerate(value):
            if isinstance(nested, (dict, list)):
                _collect_nested_p_values(nested, records, metadata, path=(*path, str(index)))


def _multiple_testing_metric_label(test: dict[str, Any]) -> str:
    """Извлекает читаемое имя метрики для аудита множественного поиска."""
    container = test.get("container") or {}
    for key in ("metric", "outcome", "term", "group", "segment"):
        value = container.get(key) if isinstance(container, dict) else None
        if value is not None:
            return str(value)
    path = test.get("path")
    if path:
        if any(str(item).isdigit() for item in path):
            return ""
        return ".".join(str(item) for item in path)
    return str(test.get("specification_id") or test.get("pipeline_id") or "unknown")


def _derived_metric_family_key(label: str) -> str:
    """Грубая нормализация названия метрики для поиска производных семейств."""
    tokens = [
        token
        for token in _name_tokens(label)
        if token
        and token
        not in {
            "mean",
            "median",
            "sum",
            "total",
            "cnt",
            "count",
            "rate",
            "share",
            "ratio",
            "capped",
            "flag",
            "raw",
            "norm",
            "normalized",
            "z",
            "p",
            "value",
            "effect",
            "estimate",
        }
    ]
    if not tokens:
        return label.lower()
    return "_".join(tokens[:2])


def _derived_metric_families_from_tests(tests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Помечает группы p-value, которые выглядят как варианты одной и той же метрики."""
    groups: dict[str, set[str]] = {}
    for test in tests:
        label = _multiple_testing_metric_label(test)
        if not label or _is_technical_multiple_testing_label(label):
            continue
        key = _derived_metric_family_key(label)
        if len(key) < 3:
            continue
        groups.setdefault(key, set()).add(label)
    result = [
        {
            "family_key": key,
            "metrics": sorted(values),
            "reason": "Похожие названия метрик; возможны производные или близко связанные показатели.",
        }
        for key, values in groups.items()
        if len(values) >= 2
    ]
    return sorted(result, key=lambda item: (-len(item["metrics"]), item["family_key"]))[:10]


def _is_technical_multiple_testing_label(label: str) -> bool:
    """Отсекает технические пути вложенных структур из блока производных метрик."""
    text = str(label).strip().lower()
    if not text:
        return True
    if re.search(r"(^|\.)(result_table|metrics|pairwise_comparisons|diagnostics|chart)(\.|$)", text):
        return True
    if re.search(r"\.\d+($|\.)", text):
        return True
    return False


def _benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Возвращает монотонные BH-скорректированные p-value в исходном порядке."""
    count = len(p_values)
    if not count:
        return []
    order = sorted(range(count), key=lambda index: p_values[index])
    adjusted = [1.0] * count
    running = 1.0
    for rank_index in range(count - 1, -1, -1):
        original_index = order[rank_index]
        rank = rank_index + 1
        running = min(running, float(p_values[original_index]) * count / rank)
        adjusted[original_index] = min(max(running, float(p_values[original_index])), 1.0)
    return adjusted



def _select_research_pipelines(
    pipelines: list[dict[str, Any]],
    *,
    limit: int,
) -> list[dict[str, Any]]:
    """Выбирает полезные расчёты и самый важный остановленный сценарий."""
    if limit <= 0:
        return []
    ordered = sorted(pipelines, key=_pipeline_sort_key)
    executable = [
        pipeline for pipeline in ordered if pipeline.get("status") in {"ready", "draft"}
    ]
    stopped = sorted(
        [
            pipeline
            for pipeline in pipelines
            if pipeline.get("status") == "stopped" and pipeline.get("blocking_reasons")
        ],
        key=lambda pipeline: (
            -len(pipeline.get("blocking_reasons") or []),
            -float(pipeline.get("score", 0)),
        ),
    )
    selected = executable[:limit]
    if stopped:
        if len(selected) >= limit:
            selected[-1] = stopped[0]
        else:
            selected.append(stopped[0])
    selected_ids = {str(pipeline.get("id")) for pipeline in selected}
    for pipeline in ordered:
        if len(selected) >= limit:
            break
        if str(pipeline.get("id")) not in selected_ids:
            selected.append(pipeline)
            selected_ids.add(str(pipeline.get("id")))
    return selected


def _add_evidence_contract(
    pipeline: dict[str, Any],
    roles: dict[str, list[str]],
) -> dict[str, Any]:
    updated = dict(pipeline)
    claim_type = str(updated.get("claim_type") or _method_claim_type(str(updated.get("method", ""))))
    status = str(updated.get("status", "draft"))
    if status == "stopped":
        updated["blocking_reasons"] = _pipeline_blocking_messages(updated)
    generic_blocking_reasons = _generic_pipeline_preflight_reasons(updated)
    if generic_blocking_reasons and status != "stopped":
        status = "stopped"
        updated["status"] = "stopped"
        updated["score"] = min(float(updated.get("score", 20)), 20)
        updated["blocking_reasons"] = generic_blocking_reasons
        updated["score_reasons"] = [
            *generic_blocking_reasons,
            *list(updated.get("score_reasons") or []),
        ][:5]
    rows = updated.get("result_table") or []
    has_interval = any("ci_low" in row and "ci_high" in row for row in rows)
    uncertainty = updated.get("uncertainty")
    if not isinstance(uncertainty, dict):
        uncertainty = {
            "available": has_interval,
            "method": "95% доверительный интервал на основе нормальной аппроксимации" if has_interval else "не рассчитана",
            "confidence_level": 0.95 if has_interval else None,
        }

    if status == "stopped":
        practical_significance = "Не оценивается: навигатор остановил расчёт до получения интерпретируемого результата."
    else:
        practical_significance = str(
            updated.get("practical_significance")
            or "Оценивайте размер и предметный смысл результата отдельно от p-value."
        )

    if claim_type == "causal candidate":
        do_not_claim = ["Не называть результат причинным эффектом до проверки идентификационных предпосылок."]
    elif claim_type == "predictive":
        do_not_claim = ["Не интерпретировать коэффициенты и качество прогноза как причинный эффект."]
    else:
        do_not_claim = ["Не превращать описательную связь в причинный вывод."]
    if status == "stopped":
        do_not_claim = ["Не интерпретировать остановленный расчёт как содержательный результат."]
        coefficient_keys = {"coef", "coef_standardized", "odds_ratio", "incidence_rate_ratio"}
        if any(coefficient_keys & set(row) for row in rows):
            updated["diagnostic_result_table"] = rows
            updated["result_table"] = [
                {
                    "решение": "не интерпретировать коэффициенты",
                    "причина": reason,
                }
                for reason in (updated.get("blocking_reasons") or updated.get("score_reasons") or [])[:4]
            ]

    updated["claim_type"] = claim_type
    if status == "stopped":
        uncertainty = {
            "available": False,
            "method": "не интерпретируется: preflight остановил расчёт",
            "confidence_level": None,
        }
    updated["uncertainty"] = uncertainty
    updated["practical_significance"] = practical_significance
    updated["do_not_claim"] = list(updated.get("do_not_claim") or do_not_claim)
    if claim_type == "predictive":
        updated.setdefault(
            "next_uncertainty_step",
            "Для прогноза на новых объектах используйте отдельную калибровочную выборку и конформные интервалы или множества.",
        )
    updated["specification"] = _build_pipeline_specification(updated, roles)
    return _enforce_result_publication_contract(updated)



def _generic_pipeline_preflight_reasons(pipeline: dict[str, Any]) -> list[str]:
    metrics = pipeline.get("metrics") or {}
    reasons: list[str] = []
    if metrics.get("converged") is False:
        reasons.append("Численный алгоритм не сошёлся; результат и интервалы нельзя интерпретировать.")
    for row in pipeline.get("result_table") or []:
        low = row.get("ci_low")
        high = row.get("ci_high")
        if low is not None and high is not None and float(low) > float(high):
            reasons.append("Обнаружен некорректный доверительный интервал.")
            break
    return reasons


def _build_pipeline_specification(
    pipeline: dict[str, Any],
    roles: dict[str, list[str]],
) -> dict[str, Any]:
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


def _pipeline_sort_key(pipeline: dict[str, Any]) -> tuple[int, float]:
    status_rank = {"ready": 0, "draft": 1, "stopped": 2, "manual": 3}
    return (status_rank.get(str(pipeline.get("status", "draft")), 1), -float(pipeline.get("score", 0)))


def _featured_pipeline_sort_key(pipeline: dict[str, Any]) -> tuple[int, int, float]:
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
    status_rank, score_rank = _pipeline_sort_key(pipeline)
    return (design_priority.get(str(pipeline.get("method")), 2), status_rank, score_rank)



def _fit_glm_with_statsmodels(
    x_design: np.ndarray,
    y: np.ndarray,
    *,
    family: str,
) -> dict[str, Any] | None:
    """Использует statsmodels, если пакет доступен; иначе вызывающий код применит fallback."""
    try:
        import statsmodels.api as sm
    except ImportError:
        return None
    try:
        glm_family = sm.families.Binomial() if family == "binomial" else sm.families.Poisson()
        result = sm.GLM(y, x_design, family=glm_family).fit(maxiter=100, disp=0)
    except Exception:
        return None
    return {
        "params": np.asarray(result.params, dtype=float),
        "std_errors": np.asarray(result.bse, dtype=float),
        "fitted": np.asarray(result.fittedvalues, dtype=float),
        "converged": bool(getattr(result, "converged", True)),
        "backend": "statsmodels GLM",
    }


def _build_segment_comparison_pipeline(
    df: pd.DataFrame,
    profile: dict[str, Any],
    roles: dict[str, list[str]],
) -> dict[str, Any] | None:
    """Сравнивает целевую метрику между наиболее содержательными сегментами."""
    outcome = _first(roles["outcome_candidates"])
    if not outcome or outcome not in profile["numeric_columns"]:
        return None
    segment = next(
        (
            name
            for name in roles["control_candidates"]
            if name in profile["categorical_columns"]
            and 2 <= _column_unique_count(profile, name) <= 20
        ),
        None,
    )
    if not segment:
        return None
    work = df[[outcome, segment]].dropna().copy()
    if len(work) < 50:
        return None
    top_segments = _safe_value_counts(work[segment], dropna=True).head(8).index
    work = work[work[segment].isin(top_segments)]
    rows: list[dict[str, Any]] = []
    for value, group in work.groupby(segment, observed=True):
        values = group[outcome].astype(float)
        n = int(len(values))
        mean = float(values.mean())
        se = float(values.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
        rows.append(
            {
                "segment": str(value),
                "n": n,
                "mean": _round_float(mean),
                "ci_low": _round_float(mean - 1.96 * se),
                "ci_high": _round_float(mean + 1.96 * se),
            }
        )
    rows.sort(key=lambda row: float(row["mean"] or 0), reverse=True)
    return {
        "id": "segment-comparison",
        "title": "Исследование: сравнение сегментов",
        "method": "Segment comparison",
        "claim_type": "descriptive",
        "status": "ready",
        "score": 82,
        "score_reasons": [
            f"Найдена категориальная разбивка {segment!r}.",
            f"Для {outcome!r} рассчитаны средние и 95% интервалы по сегментам.",
            "Сравнение описательное и не выдаётся за причинный эффект.",
        ],
        "question": f"Как различается {outcome!r} между сегментами {segment!r}?",
        "sample_size": int(len(work)),
        "metrics": {"outcome": outcome, "segment": segment, "segments": len(rows)},
        "uncertainty": {
            "available": True,
            "method": "95% интервалы среднего внутри сегмента",
            "confidence_level": 0.95,
        },
        "practical_significance": "Сравнивайте абсолютные различия между сегментами и ширину интервалов, а не только их порядок.",
        "result_table": rows,
        "chart": [{"label": row["segment"], "value": float(row["mean"] or 0)} for row in rows],
        "code": "\n".join(
            [
                f"work = df[[{outcome!r}, {segment!r}]].dropna().copy()",
                f"summary = work.groupby({segment!r})[{outcome!r}].agg(['count', 'mean', 'std'])",
                "summary",
            ]
        ),
        "how_to_read": [
            "Интервалы показывают неопределённость среднего внутри каждого сегмента.",
            "Большой сегмент может доминировать в общей метрике.",
        ],
        "cautions": [
            "Различия между сегментами не являются эффектом принадлежности к сегменту.",
            "Проверьте состав сегментов и возможные смешивающие факторы.",
        ],
    }


def _build_metric_audit_pipeline(
    associations: list[dict[str, Any]],
) -> dict[str, Any] | None:
    suspicious = [
        item
        for item in associations
        if _is_suspicious_metric_pair(item)
    ][:10]
    if not suspicious:
        return None
    rows = [
        {
            "pair": " / ".join(item["columns"]),
            "strength": round(max(abs(item["pearson"]), abs(item["spearman"])), 4),
            "decision": "не использовать вместе",
            "reason": _metric_pair_reason(item),
        }
        for item in suspicious
    ]
    return {
        "id": "metric-audit",
        "title": "Исследование 1: аудит производных метрик",
        "method": "Metric audit",
        "status": "ready",
        "score": 95,
        "score_reasons": [
            "Найдены почти идеальные связи между метриками.",
            "Перед моделированием нужно убрать дубли, capped/uncapped пары и компоненты формул.",
            "Это снижает риск красивых, но бессмысленных регрессий.",
        ],
        "question": "Какие поля нельзя одновременно тащить в модель, потому что они похожи на дубли или части одной формулы?",
        "sample_size": int(max(item["n"] for item in suspicious)),
        "metrics": {
            "suspicious_pairs": len(suspicious),
            "max_strength": rows[0]["strength"],
        },
        "result_table": rows,
        "chart": [
            {"label": row["pair"], "value": row["strength"] * 100}
            for row in rows[:6]
        ],
        "code": "\n".join(
            [
                "numeric = df.select_dtypes('number')",
                "corr = numeric.corr(method='spearman').abs()",
                "pairs = corr.unstack().reset_index()",
                "pairs.columns = ['left', 'right', 'abs_spearman']",
                "pairs = pairs[pairs['left'] < pairs['right']]",
                "pairs[pairs['abs_spearman'] >= 0.98].sort_values('abs_spearman', ascending=False)",
            ]
        ),
        "how_to_read": [
            "Если связь почти 1.0, поля часто являются дублями, capped/uncapped версиями или частями одной формулы.",
            "Для модели обычно оставляют одно поле из такой группы, а не все сразу.",
            "Этот шаг лучше делать до OLS, PSM, IPTW и Double ML.",
        ],
        "cautions": [
            "Почти идеальная связь не является инсайтом о поведении, это чаще свойство расчета метрик.",
            "Если оставить такие пары в модели, коэффициенты могут стать нестабильными или бессмысленными.",
        ],
    }


def _is_suspicious_metric_pair(item: dict[str, Any]) -> bool:
    left, right = item["columns"]
    strength = max(abs(item["pearson"]), abs(item["spearman"]))
    return (
        strength >= 0.98
        or left.replace("_capped", "") == right.replace("_capped", "")
        or (_looks_like_formula_component(left, right) and strength >= 0.9)
    )


def _metric_pair_reason(item: dict[str, Any]) -> str:
    left, right = item["columns"]
    if left.replace("_capped", "") == right.replace("_capped", ""):
        return "capped/uncapped версии одной метрики"
    if _looks_like_formula_component(left, right):
        return "общий префикс или компоненты одной группы метрик"
    return "почти идеальная корреляция; вероятен дубль или формульная связь"


def _build_correlation_pipeline(
    associations: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if not associations:
        return None
    rows = [
        {
            "pair": " / ".join(item["columns"]),
            "pearson": item["pearson"],
            "spearman": item["spearman"],
            "n": item["n"],
            "comment": item["risk_note"],
        }
        for item in associations[:8]
    ]
    code = "\n".join(
        [
            "numeric = df.select_dtypes('number')",
            "corr = numeric.corr(method='spearman')",
            "corr.abs().unstack().sort_values(ascending=False).drop_duplicates().head(20)",
        ]
    )
    return {
        "id": "correlation",
        "title": "Исследование 3: сильные связи между метриками",
        "method": "Correlation Screening",
        "status": "ready",
        "score": 80,
        "score_reasons": [
            "Сильные связи уже посчитаны на числовых полях.",
            "Этот пайплайн хорошо подходит для поиска дублей и формульных метрик.",
            "Он не делает причинных выводов.",
        ],
        "question": "Какие числовые поля двигаются вместе и могут подсказать гипотезы или проблемы с формулами?",
        "sample_size": int(max(item["n"] for item in associations)),
        "metrics": {"pairs": len(rows)},
        "result_table": rows,
        "chart": [
            {"label": row["pair"], "value": round(max(abs(row["pearson"]), abs(row["spearman"])) * 100, 1)}
            for row in rows[:6]
        ],
        "code": code,
        "how_to_read": [
            "Сильная связь помогает найти гипотезу, но не является доказательством влияния.",
            "Особенно внимательно проверяем пары, похожие на производные метрики.",
        ],
        "cautions": [
            "Корреляция часто возникает из-за общей формулы или общего знаменателя.",
            "Для причинного вопроса после этого всё равно нужна отдельная стратегия проверки.",
        ],
    }


def _interpret_coefficient(name: str, coef: float, p_value: float, outcome: str) -> str:
    if name == "const":
        return "Базовый уровень модели; обычно не главный исследовательский вывод."
    direction = "выше" if coef > 0 else "ниже"
    strength = "статистически заметна" if p_value < 0.05 else "пока выглядит слабой"
    return f"Когда {name!r} растет на 1, {outcome!r} в модели становится {direction}; связь {strength}."



def _ask_llm_for_markup(
    *,
    profile: dict[str, Any],
    roles: dict[str, list[str]],
    associations: list[dict[str, Any]],
    llm_provider: LLMProvider,
) -> dict[str, Any]:
    prompt = _llm_module.build_dataframe_markup_prompt(
        profile=profile,
        roles=roles,
        associations=associations,
    )
    try:
        return llm_provider.generate_json(prompt, schema_name="dataframe_markup")
    except Exception as exc:
        return {
            "provider": getattr(llm_provider, "provider_name", "custom"),
            "error": f"LLM-вызов не удался: {exc}",
            "insights": [],
        }


def _sanitize_llm_markup(
    markup: dict[str, Any] | None,
    *,
    include_raw_diagnostics: bool = False,
) -> dict[str, Any] | None:
    """Не позволяет техническому ответу LLM притвориться исследовательским инсайтом."""
    if not isinstance(markup, dict):
        return markup
    sanitized = dict(markup)
    raw_text = sanitized.pop("raw_text", None)
    has_structured_content = any(
        isinstance(sanitized.get(key), list) and bool(sanitized.get(key))
        for key in ("column_markup", "research_questions", "method_cards", "recommended_next_steps")
    )
    if raw_text is not None and include_raw_diagnostics:
        sanitized["diagnostic_raw_text"] = str(raw_text)[:1200]
    if raw_text is not None and not has_structured_content:
        result = {
            "error": "LLM вернула невалидный JSON; использован детерминированный отчёт.",
            "diagnostic": "Сырой ответ LLM скрыт; включите debug_llm_raw_response для локальной отладки.",
        }
        if include_raw_diagnostics:
            result["diagnostic_raw_text"] = str(raw_text)[:1200]
        return result
    return sanitized


def _format_short_text(
    *,
    profile: dict[str, Any],
    roles: dict[str, list[str]],
    methods: list[dict[str, Any]],
    method_priority: dict[str, list[dict[str, str]]],
    method_safety_matrix: list[dict[str, Any]],
    method_cards: list[dict[str, Any]],
    insights: list[dict[str, Any]],
    executive_summary: list[str],
    pre_modeling_checklist: list[dict[str, str]],
    next_steps: list[str],
    micro_study: dict[str, Any],
    llm_status: dict[str, Any],
) -> str:
    possible_methods = [item["method"] for item in methods if item["status"] == "possible"][:8]
    llm_label = _llm_status_label(llm_status)
    lines = [
        "Краткий отчет Black Box Revelations",
        f"Размер: {profile['rows']} строк x {profile['columns']} колонок.",
        f"LLM-статус: {llm_label}.",
        "",
        "Главное:",
        *[f"- {item}" for item in executive_summary],
        "",
        "Как система поняла данные:",
        f"- Что можно объяснять: {roles['outcome_candidates'][:5]}",
        f"- Что похоже на воздействие / группу: {roles['treatment_candidates'][:5]}",
        f"- Время: {roles['time_candidates'][:3]}",
        f"- Единица наблюдения: {roles['entity_candidates'][:3]}",
        "",
        f"Возможные методы: {', '.join(possible_methods) if possible_methods else 'не найдены'}",
        f"Рекомендую начать: {_join_method_names(method_priority['start_here'])}",
        f"После диагностик: {_join_method_names(method_priority['after_checks'])}",
        "",
        "Матрица безопасности методов:",
    ]
    for item in method_safety_matrix[:8]:
        lines.append(f"- {item['method']}: {item['decision']} — {item['why']}")
        if item.get("do_not_interpret_as"):
            lines.append(f"  Не читать как: {', '.join(item['do_not_interpret_as'][:2])}.")

    lines.extend([
        "",
        "Как применить методы:",
    ])
    for card in method_cards[:5]:
        lines.append(f"- {card.get('method', 'Метод')}: {card.get('example', '')}")
        if card.get("research_question"):
            lines.append(f"  Вопрос: {card['research_question']}")
        if card.get("why"):
            lines.append(f"  Зачем: {card['why']}")
        if card.get("limitations"):
            lines.append(f"  Ограничения: {card['limitations']}")

    lines.extend([
        "",
        "Инсайты:",
    ])
    for insight in insights[:5]:
        claim_type = insight.get("claim_type", "descriptive")
        lines.append(f"- [{claim_type}] {insight.get('title', 'Без названия')}: {insight.get('body', '')}")
        if insight.get("caution"):
            lines.append(f"  Осторожно: {insight['caution']}")
    lines.extend(["", "Что проверить перед моделированием:"])
    for item in pre_modeling_checklist[:6]:
        lines.append(f"- {item['title']}: {item['body']}")
    lines.extend(["", "Рекомендованный план анализа:"])
    for index, step in enumerate(next_steps[:5], start=1):
        lines.append(f"{index}. {step}")
    lines.extend([
        "",
        "Исследовательская история:",
        f"- {micro_study.get('story_title', micro_study.get('title', 'начать с простого анализа'))}",
        f"  Наблюдение: {micro_study.get('observation', '')}",
        f"  Гипотеза: {micro_study.get('hypothesis', micro_study.get('question', ''))}",
        f"  Следующий датафрейм: {micro_study.get('next_dataframe', '')}",
        "",
        "Первое микро-исследование:",
        f"- {micro_study.get('title', 'начать с простого анализа')}: {micro_study.get('question', '')}",
    ])
    return "\n".join(lines)


def _llm_status_label(llm_status: dict[str, Any] | None) -> str:
    if not isinstance(llm_status, dict) or not llm_status.get("enabled"):
        return "не настроена"
    if not llm_status.get("preflight_ok"):
        return f"preflight не прошёл ({llm_status.get('preflight_status', 'failed')})"
    if llm_status.get("used_for_markup"):
        return "preflight ok, структурированная разметка получена"
    return f"preflight ok, структурированная разметка не использована ({llm_status.get('markup_status', 'unknown')})"

def _rank_candidates(cards: list[dict[str, Any]], score_fn: Any, *, limit: int) -> list[str]:
    scored = [(card["name"], score_fn(card["name"])) for card in cards]
    return [
        name
        for name, score in sorted(scored, key=lambda item: item[1], reverse=True)
        if score > 0
    ][:limit]


def _extract_json(raw_text: str) -> str:
    return _llm_module.extract_json(raw_text)



def _join_method_names(items: list[dict[str, str]]) -> str:
    names = [item["method"] for item in items[:4]]
    return ", ".join(names) if names else "нет"


def _association_example(associations: list[dict[str, Any]]) -> str:
    if not associations:
        return "Проверить числовые пары после выбора целевой метрики и уровня строки."
    top = associations[0]
    return (
        f"Начать с пары {top['columns'][0]!r} и {top['columns'][1]!r}: "
        f"pearson={top['pearson']}, spearman={top['spearman']}."
    )


def _looks_like_outcome_derived_treatment(outcome: str, treatment: str) -> bool:
    treatment_text = treatment.lower()
    if not re.search(r"(low|high|threshold|bucket|segment|band|flag)", treatment_text):
        return False
    normalize = lambda value: {
        token.rstrip("s")
        for token in _name_tokens(value)
        if token not in {"low", "high", "threshold", "bucket", "segment", "band", "flag", "total"}
    }
    return bool(normalize(outcome) & normalize(treatment))

def _association_risk_note(left: str, right: str) -> str:
    left_prefix = left.split("_")[0]
    right_prefix = right.split("_")[0]
    if left_prefix and left_prefix == right_prefix:
        return "Похоже на пару из одной группы метрик; это может быть производная связь."
    return "Это ассоциация, не причинный эффект."


def _json_safe(value: Any) -> Any:
    """Рекурсивно приводит pandas/numpy-значения к JSON-сериализуемым типам."""
    if isinstance(value, dict):
        return {str(_json_safe(key)): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        scalar = float(value)
        return None if not math.isfinite(scalar) else scalar
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return None if pd.isna(value) else value.isoformat()
    if isinstance(value, pd.Timedelta):
        return str(value)
    if pd.isna(value) if not isinstance(value, (str, bytes)) else False:
        return None
    return value

_build_profile = _profile_module._build_profile
_guess_measurement_stage = _profile_module._guess_measurement_stage
_is_near_constant = _profile_module._is_near_constant
_column_kind = _profile_module._column_kind
_looks_like_id = _profile_module._looks_like_id
_has_time_hint = _profile_module._has_time_hint

_fit_linear_predictions = _propensity_module._fit_linear_predictions
_stopped_causal_pipeline = _causal_common_module._stopped_causal_pipeline
_numeric_controls = _causal_common_module._numeric_controls
_mean_effect_interval = _causal_common_module._mean_effect_interval
_find_instrument_candidate = _causal_designs_module._find_instrument_candidate
_find_running_variable_candidate = _causal_designs_module._find_running_variable_candidate
_find_intervention_candidate = _causal_designs_module._find_intervention_candidate
_build_iv_pipeline = _causal_designs_module._build_iv_pipeline
_iv_strength_tier = _causal_designs_module._iv_strength_tier
_find_rd_cutoff = _causal_designs_module._find_rd_cutoff
_fit_rd_window = _causal_designs_module._fit_rd_window
_build_rd_pipeline = _causal_designs_module._build_rd_pipeline
_intervention_cutoff = _causal_designs_module._intervention_cutoff
_build_its_pipeline = _causal_designs_module._build_its_pipeline
_synthetic_weights = _causal_designs_module._synthetic_weights
_build_synthetic_control_pipeline = _causal_designs_module._build_synthetic_control_pipeline
_build_did_pipeline = _did_module._build_did_pipeline
_stopped_did_pipeline = _did_module._stopped_did_pipeline
_score_did_pipeline = _did_module._score_did_pipeline
_did_pretrend_diagnostic = _did_module._did_pretrend_diagnostic
_did_adoption_audit = _did_module._did_adoption_audit
_did_event_study_diagnostic = _did_module._did_event_study_diagnostic
_did_placebo_diagnostic = _did_module._did_placebo_diagnostic
_did_cluster_uncertainty = _did_module._did_cluster_uncertainty

_build_doubly_robust_pipeline = _propensity_module._build_doubly_robust_pipeline
_build_dml_pipeline = _propensity_module._build_dml_pipeline
_build_propensity_pipeline = _propensity_module._build_propensity_pipeline
_stopped_propensity_pipeline = _propensity_module._stopped_propensity_pipeline
_score_propensity_pipeline = _propensity_module._score_propensity_pipeline
_prepare_propensity_analysis = _propensity_module._prepare_propensity_analysis
_propensity_balance = _propensity_module._propensity_balance
_weighted_mean_variance = _propensity_module._weighted_mean_variance
_build_psm_pipeline = _propensity_module._build_psm_pipeline
_build_iptw_pipeline = _propensity_module._build_iptw_pipeline

_build_logistic_pipeline = _regression_module._build_logistic_pipeline
_fit_logistic_specification = _regression_module._fit_logistic_specification
_stopped_logistic_pipeline = _regression_module._stopped_logistic_pipeline
_find_unsafe_logistic_predictors = _regression_module._find_unsafe_logistic_predictors
_logistic_primary_stability = _regression_module._logistic_primary_stability
_coefficient_subsample_stability = _regression_module._coefficient_subsample_stability
_logistic_holdout_validation = _regression_module._logistic_holdout_validation
_binary_roc_auc = _regression_module._binary_roc_auc
_binary_pr_auc = _regression_module._binary_pr_auc
_score_logistic_pipeline = _regression_module._score_logistic_pipeline
_build_poisson_pipeline = _regression_module._build_poisson_pipeline
_fit_poisson_specification = _regression_module._fit_poisson_specification
_find_poisson_exposure = _regression_module._find_poisson_exposure
_poisson_primary_stability = _regression_module._poisson_primary_stability
_poisson_holdout_validation = _regression_module._poisson_holdout_validation
_stopped_poisson_pipeline = _regression_module._stopped_poisson_pipeline
_build_ols_pipeline = _regression_module._build_ols_pipeline
_build_ols_design = _regression_module._build_ols_design
_fit_ols_specification = _regression_module._fit_ols_specification
_ols_primary_stability = _regression_module._ols_primary_stability
_ols_diagnostics = _regression_module._ols_diagnostics
_build_survival_pipeline = _survival_module._build_survival_pipeline
_build_cox_pipeline = _survival_module._build_cox_pipeline
_cox_ties_diagnostic = _survival_module._cox_ties_diagnostic
_fit_cox_partial_likelihood = _survival_module._fit_cox_partial_likelihood
_cox_ph_diagnostic = _survival_module._cox_ph_diagnostic
_stopped_cox_pipeline = _survival_module._stopped_cox_pipeline
_find_duration_column = _survival_module._find_duration_column
_duration_event_pair_plausible = _survival_module._duration_event_pair_plausible
_column_is_constant = _survival_module._column_is_constant
_find_event_column = _survival_module._find_event_column
_stopped_survival_pipeline = _survival_module._stopped_survival_pipeline
_kaplan_meier_rows = _survival_module._kaplan_meier_rows
_greenwood_log_log_interval = _survival_module._greenwood_log_log_interval


_find_randomization_unit = _ab_module._find_randomization_unit
_find_ab_baseline_columns = _ab_module._find_ab_baseline_columns
_ab_outcome_missingness = _ab_module._ab_outcome_missingness
_audit_randomization_unit = _ab_module._audit_randomization_unit
_aggregate_ab_to_randomization_unit = _ab_module._aggregate_ab_to_randomization_unit
_find_planned_allocation = _ab_module._find_planned_allocation
_sample_ratio_mismatch_check = _ab_module._sample_ratio_mismatch_check
_ab_assignment_group_sizes = _ab_module._ab_assignment_group_sizes
_ab_baseline_balance = _ab_module._ab_baseline_balance
_ab_cuped_adjustment = _ab_module._ab_cuped_adjustment
_ab_minimum_detectable_effect = _ab_module._ab_minimum_detectable_effect
_build_ab_experiment_contract = _ab_module._build_ab_experiment_contract
_build_ab_sequential_audit = _ab_module._build_ab_sequential_audit
_build_ab_protocol_audit = _ab_module._build_ab_protocol_audit
_build_ab_guardrail_audit = _ab_module._build_ab_guardrail_audit
_build_ab_certification = _ab_module._build_ab_certification
_score_group_comparison = _ab_module._score_group_comparison
_practical_effect_label = _ab_module._practical_effect_label
_build_group_comparison_pipeline = _ab_module.build_group_comparison_pipeline

_build_research_specifications = _semantics_module.build_research_specifications
_finalize_research_specifications = _semantics_module.finalize_research_specifications
_merge_llm_research_specifications = _semantics_module.merge_llm_research_specifications
_score_research_specification = _semantics_module.score_research_specification
_select_specification_indexes = _semantics_module.select_specification_indexes
_roles_for_specification = _semantics_module.roles_for_specification
_annotate_pipelines_with_specification = _semantics_module.annotate_pipelines_with_specification
_mark_featured_pipelines = _semantics_module.mark_featured_pipelines
_build_pipeline_specification = _semantics_module.build_pipeline_specification
_pipeline_sort_key = _semantics_module.pipeline_sort_key
_featured_pipeline_sort_key = _semantics_module.featured_pipeline_sort_key
_looks_like_outcome_derived_treatment = _semantics_module.looks_like_outcome_derived_treatment

_prioritize_methods = _planning_module.prioritize_methods
_priority_item = _planning_module.priority_item
_priority_reason = _planning_module.priority_reason
_build_pre_modeling_checklist = _planning_module.build_pre_modeling_checklist
_build_next_steps = _planning_module.build_next_steps

_build_method_safety_matrix = _safety_module._build_method_safety_matrix
_safety_item = _safety_module._safety_item
_apply_pipeline_decisions_to_safety = _safety_module._apply_pipeline_decisions_to_safety
_pipeline_blocking_messages = _safety_module._pipeline_blocking_messages
_apply_safety_to_methods = _safety_module._apply_safety_to_methods
