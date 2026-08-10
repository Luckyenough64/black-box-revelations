"""Типизированный checkpoint для research pipelines Black Box Revelations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from black_box_revelations_contracts import GovernanceContract


PIPELINE_REQUIRED_FIELDS = (
    "id",
    "title",
    "method",
    "claim_type",
    "status",
    "score",
    "question",
    "sample_size",
    "metrics",
    "result_table",
)

PIPELINE_KNOWN_FIELDS = {
    *PIPELINE_REQUIRED_FIELDS,
    "score_reasons",
    "blocking_reasons",
    "blocking_reason_details",
    "blocking_reason_codes",
    "calculation_status",
    "safety_decision",
    "result_publication",
    "interpretation",
    "governance_contract",
    "method_contract",
    "evidence_contract",
    "effect_estimated",
    "effect_published",
    "result_interpretable",
    "causal_interpretation_allowed",
    "uncertainty",
    "practical_significance",
    "chart",
    "code",
    "how_to_read",
    "cautions",
    "featured_in_html",
    "featured_rank",
    "diagnostic_result_table",
    "estimand",
    "calculation_scope",
    "specification_id",
    "research_specification",
    "pipeline_contract",
}


@dataclass(frozen=True)
class PipelineResultRow:
    """Одна строка публичной или диагностической таблицы результата."""

    values: dict[str, Any]

    @classmethod
    def from_value(cls, value: Mapping[str, Any]) -> PipelineResultRow:
        if not isinstance(value, Mapping):
            raise TypeError("pipeline.result_table должен содержать словари")
        return cls(values=dict(value))

    def to_dict(self) -> dict[str, Any]:
        return dict(self.values)


@dataclass(frozen=True)
class PipelineDiagnostic:
    """Один вложенный диагностический блок из metrics."""

    name: str
    value: Any

    @classmethod
    def from_metric(cls, name: str, value: Any) -> PipelineDiagnostic:
        return cls(name=str(name), value=value)

    def to_pair(self) -> tuple[str, Any]:
        return self.name, self.value


@dataclass(frozen=True)
class ResearchPipelineContract:
    """Мягкая типизированная оболочка вокруг legacy research pipeline dict."""

    pipeline_id: str
    title: str
    method: str
    claim_type: str
    status: str
    score: float
    question: str
    sample_size: int
    metrics: tuple[PipelineDiagnostic, ...]
    result_table: tuple[PipelineResultRow, ...]
    governance: GovernanceContract | None = None
    passthrough: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ResearchPipelineContract:
        """Валидирует pipeline и сохраняет неизвестные поля в extra."""
        missing = [field_name for field_name in PIPELINE_REQUIRED_FIELDS if field_name not in raw]
        if missing:
            raise ValueError("research pipeline не содержит обязательные поля: " + ", ".join(missing))
        metrics = raw.get("metrics")
        if not isinstance(metrics, Mapping):
            raise TypeError("pipeline.metrics должен быть словарём")
        result_table = raw.get("result_table")
        if not isinstance(result_table, list):
            raise TypeError("pipeline.result_table должен быть списком словарей")
        try:
            score = float(raw.get("score", 0.0))
        except (TypeError, ValueError) as exc:
            raise TypeError("pipeline.score должен приводиться к float") from exc
        try:
            sample_size = int(raw.get("sample_size", 0))
        except (TypeError, ValueError) as exc:
            raise TypeError("pipeline.sample_size должен приводиться к int") from exc
        governance_value = raw.get("governance_contract")
        governance = (
            GovernanceContract.from_dict(governance_value)
            if isinstance(governance_value, Mapping)
            else GovernanceContract.from_pipeline(raw)
            if "result_publication" in raw and "interpretation" in raw
            else None
        )
        return cls(
            pipeline_id=str(raw["id"]),
            title=str(raw["title"]),
            method=str(raw["method"]),
            claim_type=str(raw["claim_type"]),
            status=str(raw["status"]),
            score=score,
            question=str(raw["question"]),
            sample_size=sample_size,
            metrics=tuple(PipelineDiagnostic.from_metric(name, value) for name, value in metrics.items()),
            result_table=tuple(PipelineResultRow.from_value(row) for row in result_table),
            governance=governance,
            passthrough={
                str(key): value
                for key, value in raw.items()
                if str(key) in PIPELINE_KNOWN_FIELDS
                and str(key) not in PIPELINE_REQUIRED_FIELDS
                and str(key) not in {"governance_contract", "pipeline_contract"}
            },
            extra={str(key): value for key, value in raw.items() if str(key) not in PIPELINE_KNOWN_FIELDS},
        )

    def to_dict(self, *, include_contract: bool = True) -> dict[str, Any]:
        """Возвращает legacy-compatible словарь pipeline."""
        result: dict[str, Any] = {
            **self.extra,
            **self.passthrough,
            "id": self.pipeline_id,
            "title": self.title,
            "method": self.method,
            "claim_type": self.claim_type,
            "status": self.status,
            "score": self.score,
            "question": self.question,
            "sample_size": self.sample_size,
            "metrics": {name: value for name, value in (item.to_pair() for item in self.metrics)},
            "result_table": [row.to_dict() for row in self.result_table],
        }
        if self.governance is not None:
            result["governance_contract"] = self.governance.to_dict()
        if include_contract:
            result["pipeline_contract"] = self.to_contract_dict()
        return result

    def merge_into(self, raw: Mapping[str, Any], *, include_contract: bool = True) -> dict[str, Any]:
        """Возвращает исходный dict с валидированными ключевыми полями и typed contract."""
        typed = self.to_dict(include_contract=include_contract)
        result = dict(raw)
        for key in (
            "id",
            "title",
            "method",
            "claim_type",
            "status",
            "score",
            "question",
            "sample_size",
            "metrics",
            "result_table",
            "governance_contract",
        ):
            if key in typed:
                result[key] = typed[key]
        if include_contract:
            result["pipeline_contract"] = typed["pipeline_contract"]
        return result

    def to_contract_dict(self) -> dict[str, Any]:
        """Компактное публичное описание typed checkpoint без дублирования всего pipeline."""
        return {
            "pipeline_id": self.pipeline_id,
            "method": self.method,
            "claim_type": self.claim_type,
            "status": self.status,
            "score": self.score,
            "sample_size": self.sample_size,
            "metrics_keys": [diagnostic.name for diagnostic in self.metrics],
            "result_rows": len(self.result_table),
            "governance_validated": self.governance is not None,
            "extra_keys": sorted(self.extra),
        }

    def optional(self, name: str, default: Any = None) -> Any:
        """Возвращает optional-поле из сохранённого legacy payload."""
        if name in self.passthrough:
            return self.passthrough[name]
        if name in self.extra:
            return self.extra[name]
        return default

    @property
    def metrics_dict(self) -> dict[str, Any]:
        """Возвращает diagnostics/metrics как словарь."""
        return {name: value for name, value in (item.to_pair() for item in self.metrics)}

    @property
    def result_rows(self) -> list[dict[str, Any]]:
        """Возвращает строки result_table как список словарей."""
        return [row.to_dict() for row in self.result_table]

    @property
    def safety_decision(self) -> str:
        """Итоговое safety-решение pipeline."""
        return str(self.optional("safety_decision", self.status))

    @property
    def calculation_status(self) -> str:
        """Технический статус расчёта."""
        return str(self.optional("calculation_status", self.status))

    @property
    def result_publication(self) -> dict[str, Any]:
        """Публичный publication contract как словарь."""
        value = self.optional("result_publication", {})
        return dict(value) if isinstance(value, Mapping) else {}

    @property
    def interpretation(self) -> dict[str, Any]:
        """Interpretation contract как словарь."""
        value = self.optional("interpretation", {})
        return dict(value) if isinstance(value, Mapping) else {}

    @property
    def multiple_testing(self) -> dict[str, Any]:
        """Multiple-testing audit как словарь."""
        value = self.optional("multiple_testing", {})
        return dict(value) if isinstance(value, Mapping) else {}

    @property
    def research_specification(self) -> dict[str, Any]:
        """Постановка исследования как словарь."""
        value = self.optional("research_specification", {})
        return dict(value) if isinstance(value, Mapping) else {}

    @property
    def specification_id(self) -> str:
        """Идентификатор постановки исследования."""
        return str(self.optional("specification_id", ""))

    @property
    def blocking_reason_codes(self) -> list[str]:
        """Машиночитаемые причины остановки."""
        value = self.optional("blocking_reason_codes", [])
        return [str(item) for item in value] if isinstance(value, list) else []


def pipeline_from_dict(raw: Mapping[str, Any]) -> ResearchPipelineContract:
    """Создаёт typed checkpoint из legacy pipeline dict."""
    return ResearchPipelineContract.from_dict(raw)


def pipeline_to_dict(contract: ResearchPipelineContract) -> dict[str, Any]:
    """Возвращает legacy-compatible dict из typed checkpoint."""
    return contract.to_dict()


def validate_research_pipeline(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Валидирует pipeline и возвращает исходный словарь с `pipeline_contract`."""
    contract = ResearchPipelineContract.from_dict(raw)
    return contract.merge_into(raw)
