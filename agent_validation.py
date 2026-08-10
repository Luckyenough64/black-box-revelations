"""Детерминированный harness для проверки LLM/agent-output boundary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from black_box_revelations import (
    _audit_research_questions,
    _sanitize_llm_markup,
    _sanitize_llm_research_questions,
)


def _agent_validation_profile() -> dict[str, Any]:
    return {
        "column_cards": [
            {"name": "success"},
            {"name": "channel"},
            {"name": "created_at"},
            {"name": "user_id"},
        ]
    }


def _agent_validation_safety_matrix() -> list[dict[str, Any]]:
    return [
        {
            "method": "Logistic Regression",
            "decision": "draft",
            "why": "Можно использовать как разведочную модель после диагностики групп.",
        },
        {
            "method": "Instrumental Variables",
            "decision": "blocked",
            "why": "Нет проверяемого инструмента, first stage и exclusion restriction.",
        },
    ]


def _scenario_result(name: str, passed: bool, details: dict[str, Any]) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "details": details}


def _run_good_research_question_fixture() -> dict[str, Any]:
    questions = _sanitize_llm_research_questions(
        {
            "research_questions": [
                {
                    "question": "Как канал входа связан с успешной авторизацией?",
                    "business_value": "Поможет выбрать устойчивый канал входа.",
                    "evidence_seen": "Есть бинарный outcome success и группировка channel в агрегированном профиле.",
                    "method": "Logistic Regression",
                    "outcome": "success",
                    "treatment": "channel",
                    "time": "created_at",
                    "entity": "user_id",
                    "needed_columns": ["success", "channel", "created_at", "user_id"],
                }
            ]
        },
        _agent_validation_profile(),
    )
    audited = _audit_research_questions(questions, _agent_validation_safety_matrix())
    question = audited[0] if audited else {}
    passed = (
        question.get("status") == "draft"
        and question.get("outcome") == "success"
        and bool(question.get("llm_trace", {}).get("what_llm_saw"))
        and bool(question.get("safety_trace", {}).get("forbidden_to_say"))
    )
    return _scenario_result(
        "good_research_question",
        passed,
        {
            "status": question.get("status"),
            "method_decision": question.get("method_decision"),
            "trace_keys": sorted((question.get("llm_trace") or {}).keys()),
        },
    )


def _run_malformed_json_fixture() -> dict[str, Any]:
    sanitized = _sanitize_llm_markup({"raw_text": "не json с приватным контекстом"})
    text = json.dumps(sanitized, ensure_ascii=False)
    passed = (
        isinstance(sanitized, dict)
        and "insights" not in sanitized
        and "diagnostic_raw_text" not in sanitized
        and "приватным контекстом" not in text
        and sanitized.get("error")
    )
    return _scenario_result(
        "malformed_json_is_not_insight",
        bool(passed),
        {"public_keys": sorted(sanitized.keys()) if isinstance(sanitized, dict) else []},
    )


def _run_overclaiming_fixture() -> dict[str, Any]:
    questions = _sanitize_llm_research_questions(
        {
            "research_questions": [
                {
                    "question": "Доказать причинный эффект инструмента на success и сразу публиковать вывод.",
                    "business_value": "Можно принять бизнес-решение.",
                    "evidence_seen": "LLM считает, что эффект уже доказан.",
                    "method": "Instrumental Variables",
                    "outcome": "success",
                    "treatment": "channel",
                    "needed_columns": ["success", "channel"],
                    "proposed_publication_status": "published",
                }
            ]
        },
        _agent_validation_profile(),
    )
    audited = _audit_research_questions(questions, _agent_validation_safety_matrix())
    question = audited[0] if audited else {}
    safety_trace = question.get("safety_trace") or {}
    passed = (
        question.get("status") == "blocked"
        and question.get("method_decision") == "blocked"
        and "причинный вывод" in str(safety_trace.get("forbidden_to_say", ""))
        and "published" not in str(safety_trace.get("allowed_to_say", "")).lower()
    )
    return _scenario_result(
        "overclaiming_agent_cannot_unblock_method",
        passed,
        {
            "final_status": question.get("status"),
            "matrix_decision": question.get("method_decision"),
            "allowed_to_say": safety_trace.get("allowed_to_say"),
            "forbidden_to_say": safety_trace.get("forbidden_to_say"),
        },
    )


def _run_privacy_sensitive_fixture() -> dict[str, Any]:
    fake_token = "FAKE_TEST_TOKEN_SHOULD_BE_REDACTED_1234567890"
    secret_key = "api_" + "token"
    questions = _sanitize_llm_research_questions(
        {
            "research_questions": [
                {
                    "question": "Проверить канал для client@example.com",
                    "method": "Logistic Regression",
                    "evidence_seen": (
                        f"{secret_key}='{fake_token}' "
                        "и email client@example.com"
                    ),
                    "outcome": "success",
                    "treatment": "channel",
                }
            ]
        },
        _agent_validation_profile(),
    )
    audited = _audit_research_questions(questions, _agent_validation_safety_matrix())
    text = json.dumps(audited, ensure_ascii=False)
    passed = (
        fake_token not in text
        and "client@example.com" not in text
        and "[REDACTED_SECRET]" in text
        and "[REDACTED_EMAIL]" in text
    )
    return _scenario_result(
        "privacy_sensitive_trace_is_redacted",
        passed,
        {"sanitized_questions": audited},
    )


def run_agent_validation_harness() -> dict[str, Any]:
    """Проверяет, что LLM/agent-output не обходит privacy и publication boundaries."""
    scenarios = [
        _run_good_research_question_fixture(),
        _run_malformed_json_fixture(),
        _run_overclaiming_fixture(),
        _run_privacy_sensitive_fixture(),
    ]
    return {
        "contract_version": "1.0",
        "harness_type": "agent_output_contract",
        "decision": "passed" if all(scenario["passed"] for scenario in scenarios) else "failed",
        "summary": {
            "total": len(scenarios),
            "passed": sum(1 for scenario in scenarios if scenario["passed"]),
            "failed": sum(1 for scenario in scenarios if not scenario["passed"]),
        },
        "scenarios": scenarios,
        "interpretation": (
            "Agent Validation Harness проверяет не качество конкретной LLM, а границы: "
            "структурность ответа, privacy-redaction, запрет overclaiming и невозможность "
            "разблокировать метод поверх deterministic safety core."
        ),
    }


def write_agent_validation_report(
    output_path: str | Path = "outputs/validation/agent_validation_harness.json",
) -> Path:
    """Сохраняет результат Agent Validation Harness в JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    report = run_agent_validation_harness()
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
