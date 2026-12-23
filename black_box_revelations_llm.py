"""LLM-провайдеры и prompt-контракт для Black Box Revelations."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol


SECRET_OR_INTERNAL_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_-]{12,}"),
    re.compile(r"(?i)(api[_-]?key|api[_-]?token|access[_-]?token|token|secret|password|bearer)\s*[:=]\s*['\"]?[A-Za-z0-9_.-]{12,}"),
    re.compile(
        r"\b(?=[A-Za-z0-9_-]{40,}\b)(?=[A-Za-z0-9_-]*[a-z])"
        r"(?=[A-Za-z0-9_-]*[A-Z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]+\b"
    ),
    re.compile(r"https?://[^\s\"']+", re.I),
)


def redact_public_text(value: Any) -> str:
    """Удаляет секреты и внутренние URL из сообщений, которые попадут в отчёт."""
    text = str(value)
    for pattern in SECRET_OR_INTERNAL_PATTERNS:
        text = pattern.sub("[redacted]", text)
    return text[:600]


class LLMProvider(Protocol):
    """Минимальный контракт LLM-провайдера для семантического обогащения отчёта."""

    provider_name: str

    def generate_json(self, prompt: str, *, schema_name: str) -> dict[str, Any]:
        """Возвращает JSON-совместимый словарь по готовому prompt."""


def _openai_compatible_text(client: Any, model: str, prompt: str) -> tuple[str, str]:
    """Пробует Responses API, затем совместимый Chat Completions API."""
    responses_error: Exception | None = None
    try:
        response = client.responses.create(model=model, input=prompt)
        return str(response.output_text), "responses"
    except Exception as exc:
        responses_error = exc
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )
        return str(response.choices[0].message.content), "chat.completions"
    except Exception as chat_error:
        raise RuntimeError(
            "OpenAI-compatible provider не поддержал ни Responses API, ни Chat Completions API. "
            f"Responses: {redact_public_text(responses_error)}; chat.completions: {redact_public_text(chat_error)}"
        ) from chat_error


@dataclass
class OpenAICompatibleProvider:
    """Провайдер для OpenAI SDK и совместимых gateway."""

    api_key: str
    model: str
    base_url: str | None = None
    provider_name: str = "openai_compatible"

    def preflight(self) -> dict[str, Any]:
        """Проверяет, что gateway, ключ и модель отвечают на минимальный запрос."""
        try:
            from openai import OpenAI
        except ImportError:
            return {
                "provider": self.provider_name,
                "model": self.model,
                "ok": False,
                "status": "dependency_missing",
                "message": "Не удалось импортировать openai. Проверьте ядро Jupyter и sys.executable, выполните %pip show openai и при необходимости %pip install openai. Анализ продолжен без LLM.",
            }

        try:
            client = OpenAI(api_key=self.api_key, base_url=self.base_url)
            raw_text, transport = _openai_compatible_text(
                client,
                self.model,
                'Верни строго JSON: {"ok": true, "message": "pong"}',
            )
            parsed = parse_llm_json_response(raw_text)
            ok = bool(parsed.get("ok")) or "pong" in raw_text.lower()
            return {
                "provider": self.provider_name,
                "model": self.model,
                "ok": ok,
                "status": "ok" if ok else "unexpected_response",
                "transport": transport,
                "message": "LLM preflight прошёл." if ok else "LLM ответила, но не вернула ожидаемый pong.",
            }
        except Exception as exc:
            return {
                "provider": self.provider_name,
                "model": self.model,
                "ok": False,
                "status": "error",
                "message": f"LLM preflight не прошёл: {redact_public_text(exc)}",
            }

    def generate_json(self, prompt: str, *, schema_name: str) -> dict[str, Any]:
        try:
            from openai import OpenAI
        except ImportError:
            return {
                "provider": self.provider_name,
                "error": "Пакет openai не установлен. Установи его или вызови функцию без LLM.",
                "insights": [],
            }

        try:
            client = OpenAI(api_key=self.api_key, base_url=self.base_url)
            raw_text, transport = _openai_compatible_text(client, self.model, prompt)
        except Exception as exc:
            return {
                "provider": self.provider_name,
                "error": f"LLM-вызов не удался: {redact_public_text(exc)}",
                "insights": [],
            }
        parsed = parse_llm_json_response(raw_text)
        parsed.setdefault("provider", self.provider_name)
        parsed.setdefault("model", self.model)
        parsed.setdefault("transport", transport)
        return parsed


@dataclass
class StaticLLMProvider:
    """Детерминированный provider для тестов, ноутбуков и демо без сетевого вызова."""

    payload: dict[str, Any]
    provider_name: str = "static"
    calls: list[dict[str, str]] = field(default_factory=list)

    def preflight(self) -> dict[str, Any]:
        """Тестовый provider всегда считается доступным без сетевого вызова."""
        return {
            "provider": self.provider_name,
            "ok": True,
            "status": "ok",
            "message": "StaticLLMProvider доступен.",
        }

    def generate_json(self, prompt: str, *, schema_name: str) -> dict[str, Any]:
        self.calls.append({"prompt": prompt, "schema_name": schema_name})
        result = copy.deepcopy(self.payload)
        result.setdefault("provider", self.provider_name)
        return result


def build_dataframe_markup_prompt(
    *,
    profile: dict[str, Any],
    roles: dict[str, list[str]],
    associations: list[dict[str, Any]],
) -> str:
    """Собирает prompt без сырых строк и экстремумов: только безопасные агрегаты."""
    prompt_payload = {
        "dataset": {
            "rows": profile["rows"],
            "columns": profile["columns"],
            "warnings": profile["warnings"],
        },
        "user_context": {
            key: value
            for key, value in (profile.get("context_hints") or {}).items()
            if value not in (None, "", [], ())
            and key
            in {
                "study_brief",
                "research_goal",
                "grain",
                "analysis_mode",
                "primary_method",
                "primary_estimator",
                "exclusion_rule",
                "interference_assumption",
            }
        },
        "columns": _llm_safe_column_cards(profile["column_cards"]),
        "auto_roles": roles,
        "top_associations": associations[:8],
    }
    return (
        "Ты анализируешь агрегированное описание датафрейма, а не сырые строки.\n"
        "Задача: разметить смысл колонок и дать короткий, практичный отчет.\n"
        "Данные похожи на продуктовую/операционную аналитику. Не выдавай корреляции за причинность.\n"
        "Важно: поле role=treatment означает фактор сравнения, воздействие, группу или канал; "
        "не переводи это как медицинское лечение и не называй служебный outcome-флаг воздействием без явного правила назначения.\n"
        "Верни строго JSON с ключами:\n"
        "{\n"
        '  "column_markup": [{"name": "...", "role": "entity|time|metric|outcome|treatment|control|ignore", "meaning": "..."}],\n'
        '  "research_questions": [{"question": "исследовательский вопрос простыми словами", "business_value": "что даст бизнесу", "evidence_seen": "какой агрегированный сигнал, роль колонок или диагностика навели на вопрос; не цитируй сырые строки", "method": "OLS|Logistic Regression|Poisson Regression|Kaplan-Meier|Cox PH|Difference in Differences|Interrupted Time Series|Propensity Score Matching|IPTW|DML|Doubly Robust|IV|RD|Synthetic Control|Control Chart|Anomaly Detection|Descriptive EDA", "outcome": "имя колонки или null", "treatment": "имя колонки или null", "time": "имя колонки или null", "entity": "имя колонки или null", "needed_columns": ["колонки, которые уже есть"], "missing_data_needed": ["какие данные нужно собрать или подтвердить"]}],\n'
        '  "insights": [{"title": "...", "body": "...", "caution": "..."}],\n'
        '  "method_cards": [{"method": "...", "example": "что с чем сравнить/смоделировать", "why": "зачем метод", "what_it_gives": "что получим", "limitations": "ограничения", "pre_checks": ["что проверить до старта"]}],\n'
        '  "recommended_next_steps": ["..."]\n'
        "}\n"
        "Ограничения: максимум 8 research_questions, максимум 5 insights и максимум 5 method_cards. "
        "Research_questions должны быть смелыми, но честными: если для KM/Cox нет цензурирования, для DiD нет даты вмешательства, для OLS не хватает контролей или для causal-дизайна нужна внешняя дата, запиши это в missing_data_needed. "
        "В evidence_seen объясняй только наблюдение из агрегированного профиля, названий колонок, ролей или диагностик; не раскрывай сырые строки и не пиши длинную chain-of-thought. "
        "В outcome/treatment/time/entity указывай только точные имена колонок из данных или null. "
        "В обычном русском тексте используй 'фактор сравнения' или 'воздействие', а термин treatment оставляй только как имя JSON-поля. "
        "Для method_cards выбирай только реально применимые методы из данных. "
        "Пиши коротко и конкретно по колонкам. Не возвращай markdown, только JSON.\n\n"
        f"Описание датафрейма:\n{json.dumps(prompt_payload, ensure_ascii=False)}"
    )


def _llm_safe_column_cards(column_cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Готовит профиль колонок для LLM без исходных текстовых значений ячеек."""
    safe_cards: list[dict[str, Any]] = []
    allowed_keys = {
        "name",
        "kind",
        "description",
        "missing",
        "missing_rate",
        "unique",
        "unique_rate",
        "is_binary",
        "is_constant",
        "is_near_constant",
        "is_unique_identifier",
        "is_repeated_entity",
        "is_status_code",
        "is_service_flag",
        "has_nested_values",
        "measurement_stage",
        "stats",
        "placeholder_date_rate",
    }
    for card in column_cards:
        safe = {key: value for key, value in card.items() if key in allowed_keys}
        if isinstance(safe.get("stats"), dict):
            safe["stats"] = {
                key: value
                for key, value in safe["stats"].items()
                if key not in {"min", "max"}
            }
            safe["numeric_extremes_shared"] = False
        if "top_values" in card:
            safe["top_values_redacted"] = [
                {"rank": index + 1, "count": int(item.get("count", 0))}
                for index, item in enumerate(card.get("top_values") or [])
                if isinstance(item, dict)
            ]
        safe_cards.append(safe)
    return safe_cards


def parse_llm_json_response(raw_text: str) -> dict[str, Any]:
    """Парсит JSON-ответ LLM и возвращает диагностический объект при невалидном JSON."""
    json_text = extract_json(raw_text)
    try:
        parsed = json.loads(json_text)
        if not isinstance(parsed, dict):
            return {
                "raw_text": raw_text,
                "error": "Корневой ответ LLM должен быть JSON-объектом.",
                "insights": [],
            }
        parsed["raw_text"] = raw_text
        return parsed
    except json.JSONDecodeError:
        return {
            "raw_text": raw_text,
            "insights": [
                {
                    "title": "Модель вернула не-JSON ответ",
                    "body": raw_text[:1200],
                    "caution": "Можно усилить prompt или распарсить ответ отдельно.",
                }
            ],
        }


def extract_json(raw_text: str) -> str:
    """Достаёт JSON-объект из чистого текста или markdown-fence."""
    stripped = raw_text.strip()
    if stripped.startswith("[") and stripped.endswith("]"):
        return stripped
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, re.S)
    if fenced:
        return fenced.group(1)
    start = raw_text.find("{")
    end = raw_text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return raw_text[start : end + 1]
    return raw_text
