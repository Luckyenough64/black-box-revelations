import pandas as pd

from black_box_revelations import reveal_dataframe
from black_box_revelations_pipeline_contracts import (
    ResearchPipelineContract,
    pipeline_from_dict,
    pipeline_to_dict,
    validate_research_pipeline,
)


def _minimal_pipeline() -> dict:
    return {
        "id": "demo",
        "title": "Демо-пайплайн",
        "method": "Descriptive EDA",
        "claim_type": "descriptive",
        "status": "ready",
        "score": 42,
        "question": "Что видно в данных?",
        "sample_size": 10,
        "metrics": {"rows_used": 10, "decision": "ok"},
        "result_table": [{"metric": "mean", "estimate": 1.5}],
        "result_publication": {
            "status": "shown_with_caveats",
            "interpretation_scope": "описательная проверка",
            "inferential_fields_detected": True,
            "causal_interpretation_allowed": False,
        },
        "interpretation": {
            "computed_result": "Посчитана описательная метрика.",
            "allowed_conclusions": ["Можно описать наблюдаемую метрику."],
            "forbidden_conclusions": ["Нельзя делать причинный вывод."],
            "next_decision_steps": ["Проверить дизайн."],
        },
    }


def test_pipeline_contract_roundtrip_preserves_extra_fields():
    raw = {
        **_minimal_pipeline(),
        "score_reasons": ["typed checkpoint test"],
        "custom_debug_payload": {"source": "test"},
    }

    contract = pipeline_from_dict(raw)
    restored = validate_research_pipeline(raw)
    exported = pipeline_to_dict(contract)

    assert isinstance(contract, ResearchPipelineContract)
    assert contract.pipeline_id == "demo"
    assert contract.extra == {"custom_debug_payload": {"source": "test"}}
    assert restored["custom_debug_payload"] == {"source": "test"}
    assert restored["pipeline_contract"]["pipeline_id"] == "demo"
    assert restored["pipeline_contract"]["governance_validated"] is True
    assert exported["pipeline_contract"]["extra_keys"] == ["custom_debug_payload"]
    assert exported["score_reasons"] == ["typed checkpoint test"]


def test_pipeline_contract_rejects_missing_required_fields():
    raw = _minimal_pipeline()
    raw.pop("result_table")

    try:
        pipeline_from_dict(raw)
    except ValueError as error:
        assert "result_table" in str(error)
    else:
        raise AssertionError("pipeline без result_table должен отклоняться typed checkpoint")


def test_pipeline_contract_rejects_invalid_result_rows():
    raw = _minimal_pipeline()
    raw["result_table"] = ["not-a-row"]

    try:
        pipeline_from_dict(raw)
    except TypeError as error:
        assert "result_table" in str(error)
    else:
        raise AssertionError("result_table со строками не-словарями должен отклоняться")


def test_reveal_dataframe_attaches_pipeline_contract_to_real_pipelines():
    df = pd.DataFrame(
        {
            "experiment_group": [0, 1] * 40,
            "randomization_unit": [f"u{i}" for i in range(80)],
            "conversion": [0, 1, 0, 1, 1, 1, 0, 1] * 10,
            "expected_treatment_share": [0.5] * 80,
        }
    )

    report = reveal_dataframe(df)

    assert report["research_pipelines"]
    for pipeline in report["research_pipelines"]:
        contract = pipeline["pipeline_contract"]
        assert contract["pipeline_id"] == pipeline["id"]
        assert contract["method"] == pipeline["method"]
        assert contract["result_rows"] == len(pipeline["result_table"])
        assert contract["governance_validated"] is True
