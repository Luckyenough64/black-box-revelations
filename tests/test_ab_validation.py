import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ab_validation import (
    run_ab_reference_parity,
    run_ab_sequential_validation,
    run_ab_validation_suite,
    write_ab_validation_report,
)


def test_ab_reference_parity_matches_independent_closed_form_fixtures():
    parity = run_ab_reference_parity()

    assert parity["decision"] == "passed"
    assert parity["max_absolute_error"] < 1e-6


def test_ab_monte_carlo_validation_controls_error_and_interval_coverage():
    validation = run_ab_validation_suite(replications=400, seed=20260615)

    assert validation["decision"] == "passed"
    assert validation["binary_null"]["type_i_error_passed"] is True
    assert validation["binary_null"]["coverage_passed"] is True
    assert validation["continuous_null"]["type_i_error_passed"] is True
    assert validation["continuous_null"]["coverage_passed"] is True
    assert validation["binary_effect"]["power_exceeds_type_i_error"] is True
    assert validation["continuous_effect"]["power_exceeds_type_i_error"] is True


def test_ab_validation_report_is_reproducible_and_machine_readable():
    with TemporaryDirectory() as temporary_directory:
        path = write_ab_validation_report(
            Path(temporary_directory) / "ab_validation.json",
            replications=100,
            seed=7,
        )
        report = json.loads(path.read_text(encoding="utf-8"))

    assert report["decision"] in {"passed", "failed"}
    assert report["reference_parity"]["decision"] == "passed"
    assert report["monte_carlo"]["seed"] == 7


def test_ab_sequential_boundaries_control_familywise_error():
    validation = run_ab_sequential_validation(replications=1_000, seed=20260615)

    assert validation["decision"] == "passed"
    assert validation["obrien_fleming"]["familywise_error_rate"] <= 0.07
    assert validation["pocock"]["familywise_error_rate"] <= 0.07
