from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from release_harness import (
    DEFAULT_RELEASE_REPLICATIONS,
    release_report_exit_code,
    run_release_harness,
    write_release_report,
)


def test_release_harness_checks_static_release_contract() -> None:
    report = run_release_harness()

    assert report["decision"] == "passed"
    assert report["contract_version"] == "1.0"
    assert report["harness_type"] == "release"
    assert report["summary"]["failed"] == 0
    checks = {check["name"]: check for check in report["checks"]}
    assert checks["version_matches_pyproject"]["passed"]
    assert checks["all_runtime_modules_packaged"]["passed"]
    assert checks["llm_dependency_is_optional"]["passed"]
    assert checks["readme_has_release_contract"]["passed"]
    assert checks["security_doc_contract"]["passed"]
    assert checks["license_exists"]["passed"]
    assert checks["manifest_excludes_local_artifacts"]["passed"]
    assert checks["gitignore_excludes_private_artifacts"]["passed"]


def test_release_harness_can_write_json_artifact() -> None:
    with TemporaryDirectory() as temporary_directory:
        path = write_release_report(Path(temporary_directory) / "release_harness.json")
        report = json.loads(path.read_text(encoding="utf-8"))

    assert report["decision"] == "passed"
    assert report["summary"]["total"] >= 10


def test_release_cli_exit_code_follows_saved_report_decision() -> None:
    with TemporaryDirectory() as temporary_directory:
        passed = Path(temporary_directory) / "passed.json"
        failed = Path(temporary_directory) / "failed.json"
        passed.write_text(json.dumps({"decision": "passed"}), encoding="utf-8")
        failed.write_text(json.dumps({"decision": "failed"}), encoding="utf-8")

        assert release_report_exit_code(passed) == 0
        assert release_report_exit_code(failed) == 1


def test_release_harness_can_run_agent_validation() -> None:
    report = run_release_harness(run_agent_validation=True)
    checks = {check["name"]: check for check in report["checks"]}

    assert report["decision"] == "passed"
    assert checks["agent_validation_harness"]["passed"]


def test_release_harness_uses_smoke_level_method_validation_by_default() -> None:
    report = run_release_harness(run_method_validation=True)
    checks = {check["name"]: check for check in report["checks"]}

    assert report["decision"] == "passed"
    assert checks["method_validation_harness"]["passed"]
    assert DEFAULT_RELEASE_REPLICATIONS == 100
