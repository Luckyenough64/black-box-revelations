import json

from black_box_revelations_llm import (
    StaticLLMProvider,
    _openai_compatible_text,
    build_dataframe_markup_prompt,
    extract_json,
    parse_llm_json_response,
    redact_public_text,
)


def test_openai_compatible_provider_falls_back_to_chat_completions():
    class FailingResponses:
        def create(self, **kwargs):
            raise RuntimeError("responses endpoint is unavailable")

    class Message:
        content = '{"ok": true}'

    class Choice:
        message = Message()

    class Completions:
        def create(self, **kwargs):
            return type("Response", (), {"choices": [Choice()]})()

    client = type(
        "Client",
        (),
        {
            "responses": FailingResponses(),
            "chat": type("Chat", (), {"completions": Completions()})(),
        },
    )()

    text, transport = _openai_compatible_text(client, "model", "prompt")

    assert text == '{"ok": true}'
    assert transport == "chat.completions"


def test_prompt_uses_aggregated_profile_without_raw_rows():
    profile = {
        "rows": 10,
        "columns": 2,
        "warnings": [],
        "column_cards": [
            {"name": "user_id", "kind": "categorical"},
            {"name": "conversion", "kind": "binary"},
        ],
    }
    roles = {
        "outcome_candidates": ["conversion"],
        "treatment_candidates": [],
    }

    prompt = build_dataframe_markup_prompt(profile=profile, roles=roles, associations=[])

    assert "агрегированное описание датафрейма" in prompt
    assert "сырые строки" in prompt
    assert "conversion" in prompt
    assert "фактор сравнения" in prompt
    assert "не переводи это как медицинское лечение" in prompt
    assert "raw_rows" not in prompt


def test_prompt_redacts_top_values_before_llm_boundary():
    profile = {
        "rows": 10,
        "columns": 2,
        "warnings": [],
        "column_cards": [
            {
                "name": "client_text",
                "kind": "categorical",
                "top_values": [
                    {"value": "мой одноразовый пароль 123456", "count": 4},
                    {"value": "внутренний клиентский текст", "count": 2},
                ],
            },
            {"name": "conversion", "kind": "binary"},
        ],
    }
    prompt = build_dataframe_markup_prompt(
        profile=profile,
        roles={"outcome_candidates": ["conversion"], "treatment_candidates": []},
        associations=[],
    )

    assert "top_values_redacted" in prompt
    assert "count" in prompt
    assert "одноразовый пароль" not in prompt
    assert "внутренний клиентский текст" not in prompt


def test_prompt_does_not_send_numeric_minimum_or_maximum():
    profile = {
        "rows": 100,
        "columns": 1,
        "warnings": [],
        "column_cards": [
            {
                "name": "amount",
                "kind": "numeric",
                "stats": {
                    "mean": 10.0,
                    "std": 2.0,
                    "min": -987654.321,
                    "p25": 9.0,
                    "median": 10.0,
                    "p75": 11.0,
                    "max": 987654.321,
                },
            }
        ],
    }

    prompt = build_dataframe_markup_prompt(
        profile=profile,
        roles={"outcome_candidates": ["amount"], "treatment_candidates": []},
        associations=[],
    )

    assert "987654.321" not in prompt
    assert '"min"' not in prompt
    assert '"max"' not in prompt


def test_public_llm_text_redacts_tokens_and_internal_gateways():
    token = "vamcl" + "4jFINe7NXJQ7JUWvAL90KU8eiBNBeM0YUtHbMJZvIQF_t43qnaPaHtVj6nH"
    gateway = "https://llm-gateway" + "-proton.t.o3.ru/api/"
    text = redact_public_text(
        f"token={token} "
        f"base_url={gateway}"
    )

    assert "vamcl" not in text
    assert ("llm-gateway" + "-proton") not in text
    assert "[redacted]" in text


def test_public_llm_text_keeps_long_non_secret_identifier():
    identifier = "deterministic_capped_sample_for_large_inference"

    text = redact_public_text(f"column={identifier}")

    assert identifier in text
    assert "[redacted]" not in text


def test_static_provider_preflight_is_available_without_network_call():
    provider = StaticLLMProvider({"insights": []})

    preflight = provider.preflight()

    assert preflight["ok"] is True
    assert preflight["provider"] == "static"


def test_prompt_includes_user_study_brief_without_raw_rows():
    profile = {
        "rows": 10,
        "columns": 2,
        "warnings": [],
        "context_hints": {
            "study_brief": "authorization funnel dataset",
            "research_goal": "find reliability hypotheses",
            "outcome": "conversion",
        },
        "column_cards": [
            {"name": "user_id", "kind": "categorical"},
            {"name": "conversion", "kind": "binary"},
        ],
    }
    roles = {
        "outcome_candidates": ["conversion"],
        "treatment_candidates": [],
    }

    prompt = build_dataframe_markup_prompt(profile=profile, roles=roles, associations=[])

    assert "authorization funnel dataset" in prompt
    assert "find reliability hypotheses" in prompt
    assert "study_brief" in prompt
    assert "raw_rows" not in prompt


def test_static_provider_returns_copy_and_records_prompt_contract():
    provider = StaticLLMProvider({"insights": [{"title": "x"}]})

    first = provider.generate_json("prompt", schema_name="dataframe_markup")
    first["insights"].append({"title": "mutated"})
    second = provider.generate_json("prompt-2", schema_name="dataframe_markup")

    assert second["insights"] == [{"title": "x"}]
    assert second["provider"] == "static"
    assert provider.calls == [
        {"prompt": "prompt", "schema_name": "dataframe_markup"},
        {"prompt": "prompt-2", "schema_name": "dataframe_markup"},
    ]


def test_parse_llm_json_response_accepts_markdown_fence():
    payload = {"insights": [], "method_cards": []}
    raw = f"```json\n{json.dumps(payload)}\n```"

    parsed = parse_llm_json_response(raw)

    assert parsed["insights"] == []
    assert parsed["raw_text"] == raw
    assert extract_json(raw) == json.dumps(payload)


def test_parse_llm_json_response_keeps_invalid_response_as_diagnostic():
    parsed = parse_llm_json_response("не json")

    assert parsed["insights"][0]["title"] == "Модель вернула не-JSON ответ"
    assert parsed["raw_text"] == "не json"


def test_parse_llm_json_response_rejects_non_object_json_root():
    parsed = parse_llm_json_response('[{"title": "не объект верхнего уровня"}]')

    assert parsed["error"] == "Корневой ответ LLM должен быть JSON-объектом."
    assert parsed["insights"] == []
    assert "raw_text" in parsed
