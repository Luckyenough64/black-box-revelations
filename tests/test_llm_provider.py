import json

from black_box_revelations_llm import (
    StaticLLMProvider,
    build_dataframe_markup_prompt,
    extract_json,
    parse_llm_json_response,
)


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
