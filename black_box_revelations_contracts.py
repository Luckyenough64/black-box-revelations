"""Типизированные входные и выходные контракты Black Box Revelations."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal, Mapping


PublicationStatus = Literal["published", "shown_with_caveats", "restricted", "hidden", "not_available"]
SupportLevel = Literal["navigation_only", "mvp_estimator", "strict_candidate", "strictly_supported"]


RESEARCH_CONTEXT_COLUMN_FIELDS = (
    "outcome",
    "treatment",
    "entity",
    "randomization_unit",
    "exposure_column",
    "time",
    "instrument",
    "running_variable",
    "intervention",
    "duration",
    "event",
    "cuped_baseline",
)


@dataclass(frozen=True)
class ResearchContext:
    """Предметные подсказки пользователя, которые не отключают safety-проверки."""

    outcome: str | None = None
    treatment: str | None = None
    entity: str | None = None
    time: str | None = None
    controls: tuple[str, ...] = ()
    grain: str | None = None
    study_brief: str | None = None
    research_goal: str | None = None
    instrument: str | None = None
    running_variable: str | None = None
    rd_cutoff: float | None = None
    intervention: str | None = None
    duration: str | None = None
    event: str | None = None
    analysis_mode: Literal["exploratory", "confirmatory"] | None = None
    primary_method: str | None = None
    primary_estimator: str | None = None
    secondary_metrics: tuple[str, ...] = ()
    guardrail_metrics: tuple[str, ...] = ()
    randomization_unit: str | None = None
    planned_treatment_share: float | None = None
    control_group: str | None = None
    alpha: float = 0.05
    target_power: float = 0.8
    analysis_looks: int = 1
    sequential_method: Literal["fixed_horizon", "obrien_fleming", "pocock"] = "fixed_horizon"
    observed_information_fractions: tuple[float, ...] = ()
    observed_p_values: tuple[float, ...] = ()
    exposure_column: str | None = None
    exclusion_rule: str | None = None
    interference_assumption: Literal["unknown", "no_interference", "clustered"] = "unknown"
    cuped_baseline: str | None = None
    cuped_mode: Literal["auto", "predeclared", "crossfit"] = "auto"
    debug_llm_raw_response: bool = False

    @classmethod
    def from_value(cls, value: ResearchContext | Mapping[str, Any] | None) -> ResearchContext:
        """Нормализует dataclass или словарь в единый контракт."""
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise TypeError("research_context ожидает ResearchContext или mapping")
        unknown = sorted(set(value) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"Неизвестные поля research_context: {unknown}")
        normalized = dict(value)
        for field in ("controls", "secondary_metrics", "guardrail_metrics"):
            values = normalized.get(field, ())
            if values is None:
                values = ()
            if isinstance(values, str) or not isinstance(values, (list, tuple)):
                raise TypeError(f"research_context.{field} ожидает список или tuple имён колонок")
            normalized[field] = tuple(str(item) for item in values)
        for field in ("observed_information_fractions", "observed_p_values"):
            values = normalized.get(field, ())
            if values is None:
                values = ()
            if isinstance(values, str) or not isinstance(values, (list, tuple)):
                raise TypeError(f"research_context.{field} ожидает список или tuple чисел")
            normalized[field] = tuple(float(item) for item in values)
        context = cls(**normalized)
        if not isinstance(context.debug_llm_raw_response, bool):
            raise TypeError("research_context.debug_llm_raw_response ожидает bool")
        if not 0 < float(context.alpha) < 1:
            raise ValueError("research_context.alpha должен находиться между 0 и 1")
        if not 0 < float(context.target_power) < 1:
            raise ValueError("research_context.target_power должен находиться между 0 и 1")
        if int(context.analysis_looks) < 1:
            raise ValueError("research_context.analysis_looks должен быть положительным целым числом")
        if context.planned_treatment_share is not None and not 0 < float(context.planned_treatment_share) < 1:
            raise ValueError("research_context.planned_treatment_share должен находиться между 0 и 1")
        if context.rd_cutoff is not None and not math.isfinite(float(context.rd_cutoff)):
            raise ValueError("research_context.rd_cutoff должен быть конечным числом")
        for field in ("study_brief", "research_goal", "grain", "exclusion_rule"):
            value = getattr(context, field)
            if value is not None and not isinstance(value, str):
                raise TypeError(f"research_context.{field} ожидает строку")
        if any(not 0 < value <= 1 for value in context.observed_information_fractions):
            raise ValueError("observed_information_fractions должны находиться между 0 и 1")
        if tuple(sorted(context.observed_information_fractions)) != context.observed_information_fractions:
            raise ValueError("observed_information_fractions должны возрастать")
        if any(not 0 <= value <= 1 for value in context.observed_p_values):
            raise ValueError("observed_p_values должны находиться между 0 и 1")
        if len(context.observed_information_fractions) != len(context.observed_p_values):
            raise ValueError("История просмотров требует одинаковое число information fractions и p-values")
        if len(context.observed_p_values) > context.analysis_looks:
            raise ValueError("Фактических просмотров не может быть больше запланированных")
        if context.cuped_mode not in {"auto", "predeclared", "crossfit"}:
            raise ValueError("research_context.cuped_mode должен быть auto, predeclared или crossfit")
        if context.cuped_mode == "predeclared" and not context.cuped_baseline:
            raise ValueError("research_context.cuped_mode='predeclared' требует cuped_baseline")
        if context.analysis_mode == "confirmatory":
            missing = [
                name
                for name, value in (
                    ("outcome", context.outcome),
                    ("treatment", context.treatment),
                    ("primary_method", context.primary_method),
                )
                if not value
            ]
            if missing:
                raise ValueError(
                    "confirmatory research_context требует заранее задать: "
                    + ", ".join(missing)
                )
        return context

    def referenced_columns(self) -> list[str]:
        """Возвращает все колонки, на которые ссылается контракт."""
        values = [
            getattr(self, field)
            for field in RESEARCH_CONTEXT_COLUMN_FIELDS
            if getattr(self, field)
        ]
        return list(
            dict.fromkeys(
                [str(value) for value in values]
                + list(self.controls)
                + list(self.secondary_metrics)
                + list(self.guardrail_metrics)
            )
        )

    def to_dict(self) -> dict[str, Any]:
        """Возвращает сериализуемое представление контракта."""
        result = asdict(self)
        result["controls"] = list(self.controls)
        result["secondary_metrics"] = list(self.secondary_metrics)
        result["guardrail_metrics"] = list(self.guardrail_metrics)
        result["observed_information_fractions"] = list(self.observed_information_fractions)
        result["observed_p_values"] = list(self.observed_p_values)
        return result


def normalize_column_descriptions(
    value: Mapping[str, str] | None,
    *,
    columns: list[str],
) -> dict[str, str]:
    """Проверяет пользовательские описания и отбрасывает пустые значения."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError("column_descriptions ожидает mapping имя_колонки -> описание")
    unknown = sorted(str(name) for name in value if str(name) not in columns)
    if unknown:
        raise ValueError(f"column_descriptions содержит неизвестные колонки: {unknown}")
    descriptions = {}
    for raw_name, raw_description in value.items():
        if not isinstance(raw_description, str):
            raise TypeError(f"Описание колонки {raw_name!r} должно быть строкой")
        description = raw_description.strip()
        if description:
            descriptions[str(raw_name)] = description
    return descriptions


def build_input_contract(
    *,
    columns: list[str],
    column_descriptions: Mapping[str, str] | None,
    research_context: ResearchContext | Mapping[str, Any] | None,
) -> tuple[dict[str, str], ResearchContext, dict[str, Any]]:
    """Нормализует входные подсказки и формирует публичный аудит."""
    descriptions = normalize_column_descriptions(column_descriptions, columns=columns)
    context = ResearchContext.from_value(research_context)
    unknown_context_columns = sorted(set(context.referenced_columns()) - set(columns))
    if unknown_context_columns:
        raise ValueError(f"research_context содержит неизвестные колонки: {unknown_context_columns}")
    conflicts = []
    if context.outcome and context.treatment and context.outcome == context.treatment:
        conflicts.append(
            {
                "column": context.outcome,
                "roles": ["outcome", "treatment"],
                "reason": "Пользователь назначил одну колонку одновременно результатом и воздействием.",
            }
        )
    audit = {
        "precedence": [
            "research_context",
            "column_descriptions",
            "структура данных",
            "эвристика имени",
        ],
        "column_descriptions": descriptions,
        "research_context": {
            **context.to_dict(),
            "status": (
                "accepted_with_safety_checks"
                if context.referenced_columns() or context.grain or context.study_brief or context.research_goal
                else "not_provided"
            ),
            "conflicts": conflicts,
        },
        "safety_note": "Пользовательский контекст меняет постановку, но не отключает диагностики и блокировки.",
    }
    return descriptions, context, audit


@dataclass(frozen=True)
class PublicationContract:
    """Типизированное решение о публикации результата."""

    status: PublicationStatus
    interpretation_scope: str
    causal_interpretation_allowed: bool
    inferential_fields_detected: bool = False

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> PublicationContract:
        status = str(value.get("status", "not_available"))
        allowed = {"published", "shown_with_caveats", "restricted", "hidden", "not_available"}
        if status not in allowed:
            raise ValueError(f"Неизвестный статус публикации: {status}")
        return cls(
            status=status,  # type: ignore[arg-type]
            interpretation_scope=str(value.get("interpretation_scope", "")),
            causal_interpretation_allowed=bool(value.get("causal_interpretation_allowed", False)),
            inferential_fields_detected=bool(value.get("inferential_fields_detected", False)),
        )


@dataclass(frozen=True)
class InterpretationContract:
    """Разделяет вычисление, допустимый вывод и запрещённую интерпретацию."""

    computed_result: str
    allowed_conclusions: tuple[str, ...]
    forbidden_conclusions: tuple[str, ...]
    next_decision_steps: tuple[str, ...]

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> InterpretationContract:
        computed = value.get("computed_result")
        if not isinstance(computed, str) or not computed.strip():
            raise ValueError("interpretation.computed_result должен быть непустой строкой")
        list_fields = {}
        for key in ("allowed_conclusions", "forbidden_conclusions", "next_decision_steps"):
            items = value.get(key)
            if not isinstance(items, list) or not all(isinstance(item, str) for item in items):
                raise ValueError(f"interpretation.{key} должен быть списком строк")
            list_fields[key] = tuple(items)
        return cls(
            computed_result=computed,
            allowed_conclusions=list_fields["allowed_conclusions"],
            forbidden_conclusions=list_fields["forbidden_conclusions"],
            next_decision_steps=list_fields["next_decision_steps"],
        )


@dataclass(frozen=True)
class GovernanceContract:
    """Проверяемая граница между расчётом, безопасностью и публикацией."""

    pipeline_id: str
    method: str
    pipeline_status: str
    safety_decision: str
    calculation_status: str
    claim_type: str
    result_interpretable: bool
    blocking_reason_codes: tuple[str, ...]
    publication: PublicationContract
    interpretation: InterpretationContract

    @classmethod
    def from_pipeline(cls, pipeline: Mapping[str, Any]) -> GovernanceContract:
        publication = PublicationContract.from_dict(pipeline.get("result_publication") or {})
        interpretation = InterpretationContract.from_dict(pipeline.get("interpretation") or {})
        result_interpretable = bool(pipeline.get("result_interpretable", False))
        pipeline_status = str(pipeline.get("status", "draft"))
        safety_decision = str(pipeline.get("safety_decision", pipeline_status))
        calculation_status = str(pipeline.get("calculation_status", pipeline_status))
        if publication.status == "hidden" and result_interpretable:
            raise ValueError("hidden-результат не может быть помечен как интерпретируемый")
        if pipeline_status == "stopped" and publication.status != "hidden":
            raise ValueError("stopped-пайплайн обязан иметь publication.status = hidden")
        if publication.causal_interpretation_allowed and (
            str(pipeline.get("claim_type")) != "causal candidate" or safety_decision != "ready"
        ):
            raise ValueError("Причинная интерпретация разрешена без ready причинного решения")
        return cls(
            pipeline_id=str(pipeline.get("id", "unknown")),
            method=str(pipeline.get("method", "")),
            pipeline_status=pipeline_status,
            safety_decision=safety_decision,
            calculation_status=calculation_status,
            claim_type=str(pipeline.get("claim_type", "descriptive")),
            result_interpretable=result_interpretable,
            blocking_reason_codes=tuple(str(item) for item in pipeline.get("blocking_reason_codes") or []),
            publication=publication,
            interpretation=interpretation,
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> GovernanceContract:
        """Читает публичное сериализованное представление."""
        pipeline = {
            "id": value.get("pipeline_id"),
            "method": value.get("method"),
            "status": value.get("pipeline_status"),
            "safety_decision": value.get("safety_decision"),
            "calculation_status": value.get("calculation_status"),
            "claim_type": value.get("claim_type"),
            "result_interpretable": value.get("result_interpretable"),
            "blocking_reason_codes": value.get("blocking_reason_codes"),
            "result_publication": value.get("publication"),
            "interpretation": value.get("interpretation"),
        }
        return cls.from_pipeline(pipeline)

    def to_dict(self) -> dict[str, Any]:
        """Возвращает сериализуемый governance-контракт."""
        return {
            "pipeline_id": self.pipeline_id,
            "method": self.method,
            "pipeline_status": self.pipeline_status,
            "safety_decision": self.safety_decision,
            "calculation_status": self.calculation_status,
            "claim_type": self.claim_type,
            "result_interpretable": self.result_interpretable,
            "blocking_reason_codes": list(self.blocking_reason_codes),
            "publication": asdict(self.publication),
            "interpretation": {
                "computed_result": self.interpretation.computed_result,
                "allowed_conclusions": list(self.interpretation.allowed_conclusions),
                "forbidden_conclusions": list(self.interpretation.forbidden_conclusions),
                "next_decision_steps": list(self.interpretation.next_decision_steps),
            },
        }


@dataclass(frozen=True)
class MethodSupportContract:
    """Раскрывает реальный уровень поддержки конкретного метода."""

    method: str
    support_level: SupportLevel
    calculation_support: str
    sampling_policy: str
    reference_implementation: str
    certification_note: str

    def __post_init__(self) -> None:
        allowed = {"navigation_only", "mvp_estimator", "strict_candidate", "strictly_supported"}
        if self.support_level not in allowed:
            raise ValueError(f"Неизвестный уровень поддержки метода: {self.support_level}")

    def to_dict(self) -> dict[str, str]:
        return asdict(self)
