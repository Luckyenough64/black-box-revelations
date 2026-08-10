from __future__ import annotations

from pathlib import Path

import black_box_revelations as bbr

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - ветка нужна для Python 3.10.
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[1]


def test_public_version_matches_pyproject() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert bbr.__version__ == pyproject["project"]["version"]


def test_pyproject_packages_runtime_modules() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    packaged_modules = set(pyproject["tool"]["setuptools"]["py-modules"])
    runtime_modules = {
        path.stem
        for path in ROOT.glob("black_box_revelations*.py")
        if not path.name.endswith("_test.py")
    }

    assert runtime_modules <= packaged_modules
    assert "data_shape_examples" in packaged_modules
    assert "openai" not in pyproject["project"]["dependencies"]
    assert "openai>=1.0" in pyproject["project"]["optional-dependencies"]["llm"]
    assert pyproject["project"]["license"] == "MIT"
    assert pyproject["project"]["license-files"] == ["LICENSE"]


def test_open_source_license_exists() -> None:
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")

    assert "MIT License" in license_text
    assert "Black Box Revelations" in license_text


def test_manifest_excludes_local_lab_artifacts() -> None:
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")

    assert "include LICENSE" in manifest
    assert "include AGENTIC_ARCHITECTURE.md" in manifest
    assert "include DATA_SHAPE_EXAMPLES.md" in manifest
    assert "include INDEPENDENT_REVIEW_PASS.md" in manifest
    assert "include GITHUB_PUBLICATION_NOTE_RU.md" in manifest
    assert "include CHANGELOG.md" in manifest
    assert "include CONTRIBUTING.md" in manifest
    assert "recursive-include docs/assets *.svg" in manifest
    assert "prune outputs" in manifest
    assert "prune work" in manifest
    assert "prune .agents" in manifest


def test_data_shape_examples_doc_exists_for_new_users() -> None:
    text = (ROOT / "DATA_SHAPE_EXAMPLES.md").read_text(encoding="utf-8")

    for marker in (
        "A/B Test",
        "Difference in Differences",
        "Kaplan-Meier / Cox",
        "Propensity Score Matching",
        "Instrumental Variables",
        "Regression Discontinuity",
        "Synthetic Control",
        "make_example_dataframe",
    ):
        assert marker in text


def test_gitignore_excludes_private_and_generated_artifacts() -> None:
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8")

    for pattern in (
        "outputs/",
        "work/",
        "*.html",
        "*.ipynb",
        "data/",
        ".env",
        ".agents/",
        ".claude/",
        ".codex/",
    ):
        assert pattern in ignored


def test_github_actions_ci_workflow_exists() -> None:
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

    for marker in (
        "python-version: [\"3.10\", \"3.11\", \"3.12\"]",
        "python -m pytest tests -q",
        "python -m compileall -q .",
        "python release_harness.py",
    ):
        assert marker in workflow


def test_release_docs_include_changelog_and_contributing() -> None:
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")

    assert "0.1.0" in changelog
    assert "feasibility checks" in contributing
    assert "publication contract" in contributing


def test_python_sources_do_not_have_utf8_bom() -> None:
    files = [*ROOT.glob("*.py"), *ROOT.glob("tests/*.py")]
    offenders = [str(path.relative_to(ROOT)) for path in files if path.read_bytes().startswith(b"\xef\xbb\xbf")]

    assert offenders == []


def test_public_text_files_do_not_contain_real_looking_private_token_fixture() -> None:
    public_files = [
        *ROOT.glob("*.py"),
        *ROOT.glob("*.md"),
        *ROOT.glob("*.toml"),
        *ROOT.glob("tests/*.py"),
        *ROOT.glob(".github/workflows/*.yml"),
        *ROOT.glob(".github/workflows/*.yaml"),
    ]
    text = "\n".join(path.read_text(encoding="utf-8", errors="ignore") for path in public_files)

    assert ("vamcl" + "4j") not in text
    assert ("llm-gateway" + "-proton") not in text


def test_agentic_architecture_doc_defines_runtime_boundaries() -> None:
    text = (ROOT / "AGENTIC_ARCHITECTURE.md").read_text(encoding="utf-8")

    for marker in (
        "## Принцип",
        "Research Question Agent",
        "Causal Critic Agent",
        "Report Narrator Agent",
        "publication contract",
        "не может разблокировать метод",
        "сырые строки",
        "what_the_agent_saw",
        "what_the_safety_core_allowed",
    ):
        assert marker in text


def test_independent_review_pass_doc_exists_for_release() -> None:
    text = (ROOT / "INDEPENDENT_REVIEW_PASS.md").read_text(encoding="utf-8")

    for marker in (
        "Evidence mode: `doc-and-repo`",
        "Вердикт",
        "Критических блокеров не найдено",
        "Что проверялось",
        "Остаточные риски",
        "Следующие шаги",
    ):
        assert marker in text


def test_github_publication_note_is_russian_pre_release_note() -> None:
    text = (ROOT / "GITHUB_PUBLICATION_NOTE_RU.md").read_text(encoding="utf-8")

    for marker in (
        "experimental pre-release",
        "research prototype",
        "не заменяет аналитика",
        "publication contract",
        "causal-inference",
    ):
        assert marker in text


def test_readme_has_public_github_entry_points() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    for marker in (
        "actions/workflows/ci.yml/badge.svg",
        "## TL;DR",
        "docs/assets/report-preview.svg",
        "CHANGELOG.md",
        "CONTRIBUTING.md",
    ):
        assert marker in readme
