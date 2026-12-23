from __future__ import annotations

import ast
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


def test_main_module_has_no_function_definitions_shadowed_by_late_aliases() -> None:
    tree = ast.parse((ROOT / "black_box_revelations.py").read_text(encoding="utf-8"))
    function_names = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    shadowed = {
        node.targets[0].id
        for node in tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in function_names
    }

    assert shadowed == set()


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
    assert "black_box_revelations_web" in packaged_modules
    assert "openai" not in pyproject["project"]["dependencies"]
    assert "openai>=1.0" in pyproject["project"]["optional-dependencies"]["llm"]
    assert pyproject["project"]["scripts"]["black-box-revelations-web"] == "black_box_revelations_web:main"
    packaged_docs = set(pyproject["tool"]["setuptools"]["data-files"]["black_box_revelations_docs"])
    assert packaged_docs == {
        "README.md",
        "QUICKSTART.md",
        "RESEARCH_CONTEXT.md",
        "LOCAL_WEB_UI.md",
    }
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
    assert "include RESEARCH_CONTEXT.md" in manifest
    assert "include NO_LLM_MODE.md" in manifest
    assert "include EXAMPLES.md" in manifest
    assert "include LOCAL_WEB_UI.md" in manifest
    assert "include INDEPENDENT_REVIEW_PASS.md" in manifest
    assert "GITHUB_PUBLICATION_NOTE_RU.md" not in manifest
    assert "include CHANGELOG.md" in manifest
    assert "include CONTRIBUTING.md" in manifest
    assert "include QUICKSTART.md" in manifest
    assert "include ROADMAP.md" in manifest
    assert "recursive-include docs/releases *.md" in manifest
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


def test_research_context_doc_exists_for_new_users() -> None:
    text = (ROOT / "RESEARCH_CONTEXT.md").read_text(encoding="utf-8")

    for marker in (
        "## Общие поля",
        "## A/B Test",
        "## Difference in Differences и TWFE",
        "## Kaplan-Meier и Cox",
        "## PSM, IPTW и Doubly Robust",
        "## IV",
        "## Regression Discontinuity",
        "## ITS и Synthetic Control",
        "## DML",
        "study_brief",
        "cuped_mode",
        "debug_llm_raw_response",
    ):
        assert marker in text


def test_no_llm_mode_doc_exists_for_new_users() -> None:
    text = (ROOT / "NO_LLM_MODE.md").read_text(encoding="utf-8")

    for marker in (
        "полноценный поддерживаемый режим",
        "publication contract",
        "column_descriptions",
        "research_context",
        "не может",
        "сырые строки датафрейма не отправляются",
    ):
        assert marker in text


def test_examples_doc_exists_for_new_users() -> None:
    text = (ROOT / "EXAMPLES.md").read_text(encoding="utf-8")

    for marker in (
        "Самый короткий запуск без LLM",
        "Подтверждающий A/B-сценарий",
        "column_descriptions",
        "OpenAICompatibleProvider",
        "available_data_shape_examples",
        "make_example_dataframe",
        "research_context",
        "html_path",
    ):
        assert marker in text


def test_quickstart_doc_exists_for_new_users() -> None:
    text = (ROOT / "QUICKSTART.md").read_text(encoding="utf-8")

    for marker in (
        "Самый короткий запуск без LLM",
        "Запуск с LLM",
        "локальный Web UI",
        "column_descriptions",
        "research_context",
        "Что делать, если метод заблокирован",
        "blocked",
        "DATA_SHAPE_EXAMPLES.md",
    ):
        assert marker in text


def test_roadmap_doc_exists_for_next_iterations() -> None:
    text = (ROOT / "ROADMAP.md").read_text(encoding="utf-8")

    for marker in (
        "experimental pre-release",
        "Reliability-first",
        "Reporting",
        "Validation Harness 2.0",
        "Архитектурный распил",
        "Новые методы",
        "Wiki",
    ):
        assert marker in text


def test_local_web_ui_doc_exists_for_new_users() -> None:
    text = (ROOT / "LOCAL_WEB_UI.md").read_text(encoding="utf-8")

    for marker in (
        "black-box-revelations-web",
        "python -m black_box_revelations_web",
        "загрузка CSV, XLSX/XLS или Parquet-файла",
        "openpyxl",
        "pyarrow",
        "не поддерживается пока",
        "ввод API-токенов",
        "Сырые строки",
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
    release_note = (ROOT / "docs" / "releases" / "v0.2.0.md").read_text(encoding="utf-8")
    patch_release_note = (ROOT / "docs" / "releases" / "v0.2.1.md").read_text(encoding="utf-8")
    hardening_release_note = (ROOT / "docs" / "releases" / "v0.2.2.md").read_text(encoding="utf-8")

    assert "Unreleased" in changelog
    assert "0.2.2" in changelog
    assert "0.2.1" in changelog
    assert "0.2.0" in changelog
    assert "0.1.0" in changelog
    assert "RESEARCH_CONTEXT.md" in changelog
    assert "NO_LLM_MODE.md" in changelog
    assert "EXAMPLES.md" in changelog
    assert "LOCAL_WEB_UI.md" in changelog
    assert "feasibility checks" in contributing
    assert "publication contract" in contributing
    assert "0.2.0" in release_note
    assert "pre-release" in release_note
    assert "publication contract" in release_note
    assert "release_harness.py" in release_note
    assert "0.2.1" in patch_release_note
    assert "progress=True" in patch_release_note
    assert "LLM preflight" in patch_release_note
    assert "0.2.2" in hardening_release_note
    assert "LLM-boundary" in hardening_release_note
    assert "IV" in hardening_release_note


def test_release_checklist_tracks_public_onboarding_docs() -> None:
    checklist = (ROOT / "RELEASE_CHECKLIST.md").read_text(encoding="utf-8")

    for marker in (
        "RESEARCH_CONTEXT.md",
        "NO_LLM_MODE.md",
        "EXAMPLES.md",
        "QUICKSTART.md",
        "ROADMAP.md",
        "LOCAL_WEB_UI.md",
        "DATA_SHAPE_EXAMPLES.md",
        "INDEPENDENT_REVIEW_PASS.md",
        "docs/releases/v0.2.0.md",
        "docs/releases/v0.2.1.md",
        "docs/releases/v0.2.2.md",
        "GitHub issue and PR templates",
    ):
        assert marker in checklist


def test_github_issue_and_pr_templates_exist_for_public_feedback() -> None:
    templates = {
        ".github/PULL_REQUEST_TEMPLATE.md": ("publication contract", "Приватность", "токен"),
        ".github/ISSUE_TEMPLATE/bug_report.md": ("Минимальный пример", "Приватность", "токен"),
        ".github/ISSUE_TEMPLATE/method_safety_issue.md": ("publication contract", "синтетические данные", "Приватность"),
        ".github/ISSUE_TEMPLATE/report_ux_issue.md": ("HTML-отчета", "Приватность", "сырые пользовательские данные"),
        ".github/ISSUE_TEMPLATE/config.yml": ("Документация", "README", "research_context"),
    }

    for relative_path, markers in templates.items():
        text = (ROOT / relative_path).read_text(encoding="utf-8")
        for marker in markers:
            assert marker in text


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
        "Что проверялось",
        "Остаточные риски",
        "Следующие шаги",
    ):
        assert marker in text


def test_github_publication_note_is_not_required_for_public_release() -> None:
    """Локальная публикационная заметка не является частью релизной поверхности."""
    assert not (ROOT / "GITHUB_PUBLICATION_NOTE_RU.md").exists()


def test_readme_has_public_github_entry_points() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    for marker in (
        "actions/workflows/ci.yml/badge.svg",
        "## TL;DR",
        "docs/assets/report-preview.ru.svg",
        "EXAMPLES.md",
        "QUICKSTART.md",
        "LOCAL_WEB_UI.md",
        "RESEARCH_CONTEXT.md",
        "NO_LLM_MODE.md",
        "ROADMAP.md",
        "Требования к входному датафрейму",
        "CHANGELOG.md",
        "docs/releases/v0.2.1.md",
        "docs/releases/v0.2.2.md",
        "CONTRIBUTING.md",
    ):
        assert marker in readme
def test_english_readme_manifest():
    assert "include README.en.md" in (ROOT / "MANIFEST.in").read_text(encoding="utf-8").splitlines()
    assert (ROOT / "README.en.md").is_file()
