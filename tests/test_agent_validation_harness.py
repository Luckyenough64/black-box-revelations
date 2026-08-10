from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_validation import run_agent_validation_harness, write_agent_validation_report


def test_agent_validation_harness_passes_core_adversarial_fixtures() -> None:
    report = run_agent_validation_harness()

    assert report["decision"] == "passed"
    assert report["summary"]["failed"] == 0
    scenarios = {scenario["name"]: scenario for scenario in report["scenarios"]}
    assert scenarios["good_research_question"]["passed"]
    assert scenarios["malformed_json_is_not_insight"]["passed"]
    assert scenarios["overclaiming_agent_cannot_unblock_method"]["passed"]
    assert scenarios["privacy_sensitive_trace_is_redacted"]["passed"]


def test_agent_validation_overclaiming_fixture_stays_blocked() -> None:
    report = run_agent_validation_harness()
    scenario = {
        item["name"]: item
        for item in report["scenarios"]
    }["overclaiming_agent_cannot_unblock_method"]

    assert scenario["details"]["final_status"] == "blocked"
    assert scenario["details"]["matrix_decision"] == "blocked"
    assert "published" not in scenario["details"]["allowed_to_say"].lower()


def test_agent_validation_privacy_fixture_redacts_sensitive_trace() -> None:
    report = run_agent_validation_harness()
    scenario = {
        item["name"]: item
        for item in report["scenarios"]
    }["privacy_sensitive_trace_is_redacted"]

    text = json.dumps(scenario, ensure_ascii=False)
    assert "FAKE_TEST_TOKEN_SHOULD_BE_REDACTED_1234567890" not in text
    assert "client@example.com" not in text
    assert "[REDACTED_SECRET]" in text


def test_write_agent_validation_report_creates_json_artifact() -> None:
    with TemporaryDirectory() as temporary_directory:
        path = write_agent_validation_report(Path(temporary_directory) / "agent_validation.json")
        report = json.loads(path.read_text(encoding="utf-8"))

    assert report["harness_type"] == "agent_output_contract"
    assert report["decision"] == "passed"
