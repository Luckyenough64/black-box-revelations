"""Релизный оркестратор для проверки упаковки, документации и validation harness."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - ветка нужна для Python 3.10.
    import tomli as tomllib

import black_box_revelations as bbr
from agent_validation import write_agent_validation_report
from validation_harness import write_report_validation_markdown, write_report_validation_report, write_validation_report


ROOT = Path(__file__).resolve().parent
DEFAULT_RELEASE_REPLICATIONS = 100
REQUIRED_DOCS = (
    "README.md",
    "AGENTIC_ARCHITECTURE.md",
    "ALGORITHM_SPECIFICATION.md",
    "DATA_FLOW.md",
    "RELIABILITY_ROADMAP.md",
    "ARCHITECTURE_ROADMAP.md",
    "SECURITY.md",
    "RELEASE_CHECKLIST.md",
    "INDEPENDENT_REVIEW_PASS.md",
    "RESEARCH_CONTEXT.md",
    "NO_LLM_MODE.md",
    "EXAMPLES.md",
    "LOCAL_WEB_UI.md",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "QUICKSTART.md",
    "ROADMAP.md",
    "docs/releases/v0.2.0.md",
    "docs/releases/v0.2.1.md",
    "docs/releases/v0.2.2.md",
    "docs/releases/v0.3.0.md",
)
REQUIRED_GITHUB_TEMPLATES = (
    ".github/PULL_REQUEST_TEMPLATE.md",
    ".github/ISSUE_TEMPLATE/bug_report.md",
    ".github/ISSUE_TEMPLATE/method_safety_issue.md",
    ".github/ISSUE_TEMPLATE/report_ux_issue.md",
    ".github/ISSUE_TEMPLATE/config.yml",
)
REQUIRED_README_MARKERS = (
    "## TL;DR",
    "## Установка",
    "## Быстрый старт",
    "EXAMPLES.md",
    "LOCAL_WEB_UI.md",
    "RESEARCH_CONTEXT.md",
    "NO_LLM_MODE.md",
    "ROADMAP.md",
    "## Требования к входному датафрейму",
    "## LLM через OpenAI-compatible gateway",
    "## Как читать результат",
    "## Тесты",
    "## Статус",
)
REQUIRED_MANIFEST_MARKERS = (
    "include LICENSE",
    "include CHANGELOG.md",
    "include CONTRIBUTING.md",
    "include QUICKSTART.md",
    "include ROADMAP.md",
    "include INDEPENDENT_REVIEW_PASS.md",
    "recursive-include docs/releases *.md",
    "include LOCAL_WEB_UI.md",
    "recursive-include docs/assets *.svg",
    "prune outputs",
    "prune work",
    "prune .agents",
)
REQUIRED_GITIGNORE_PATTERNS = (
    "outputs/",
    "work/",
    "*.html",
    "*.ipynb",
    "data/",
    ".env",
)
SECRET_PATTERNS = (
    re.compile(r"api[_-]?key\s*=\s*['\"][^'\"]{12,}['\"]", re.I),
    re.compile(r"api[_-]?token\s*=\s*['\"][^'\"]{12,}['\"]", re.I),
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"vamcl[a-z0-9_-]{20,}", re.I),
)
ALLOWED_FAKE_SECRET_MARKERS = (
    "FAKE_TEST_TOKEN_SHOULD_BE_REDACTED_1234567890",
)
PUBLIC_TEXT_SUFFIXES = {".py", ".md", ".toml", ".yml", ".yaml"}
PRIVATE_SCAN_DIRS = {
    ".agents",
    ".bbr-git",
    ".claude",
    ".codex",
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    "__pycache__",
    "build",
    "dist",
    "htmlcov",
    "outputs",
    "work",
}


@dataclass(frozen=True)
class ReleaseCheck:
    """Один машинночитаемый релизный чек."""

    name: str
    passed: bool
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "passed": self.passed, "details": self.details}


def _load_pyproject() -> dict[str, Any]:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _check_version() -> ReleaseCheck:
    pyproject = _load_pyproject()
    expected = pyproject["project"]["version"]
    actual = getattr(bbr, "__version__", None)
    return ReleaseCheck(
        "version_matches_pyproject",
        actual == expected,
        {"module_version": actual, "pyproject_version": expected},
    )


def _check_packaged_modules() -> ReleaseCheck:
    pyproject = _load_pyproject()
    packaged = set(pyproject["tool"]["setuptools"]["py-modules"])
    runtime = {
        path.stem
        for path in ROOT.glob("black_box_revelations*.py")
        if not path.name.endswith("_test.py")
    }
    missing = sorted(runtime - packaged)
    return ReleaseCheck(
        "all_runtime_modules_packaged",
        not missing,
        {"missing_modules": missing, "runtime_modules": sorted(runtime)},
    )


def _check_optional_llm_dependency() -> ReleaseCheck:
    pyproject = _load_pyproject()
    dependencies = pyproject["project"].get("dependencies", [])
    optional = pyproject["project"].get("optional-dependencies", {})
    passed = "openai" not in " ".join(dependencies).lower() and any(
        item.startswith("openai") for item in optional.get("llm", [])
    )
    return ReleaseCheck(
        "llm_dependency_is_optional",
        passed,
        {"dependencies": dependencies, "llm_extra": optional.get("llm", [])},
    )


def _check_docs_exist() -> ReleaseCheck:
    missing = [name for name in REQUIRED_DOCS if not (ROOT / name).exists()]
    return ReleaseCheck("required_docs_exist", not missing, {"missing_docs": missing})


def _check_github_templates_exist() -> ReleaseCheck:
    missing = [name for name in REQUIRED_GITHUB_TEMPLATES if not (ROOT / name).exists()]
    template_text = "\n".join(
        (ROOT / name).read_text(encoding="utf-8") for name in REQUIRED_GITHUB_TEMPLATES if (ROOT / name).exists()
    )
    required_markers = (
        "Приватность",
        "токен",
        "publication contract",
        "синтет",
    )
    missing_markers = [marker for marker in required_markers if marker not in template_text]
    return ReleaseCheck(
        "github_templates_exist",
        not missing and not missing_markers,
        {"missing_templates": missing, "missing_markers": missing_markers},
    )


def _check_readme_contract() -> ReleaseCheck:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    missing = [marker for marker in REQUIRED_README_MARKERS if marker not in readme]
    mojibake_markers = [marker for marker in ("Рґ", "Рµ", "СЃ", "вЂ") if marker in readme]
    return ReleaseCheck(
        "readme_has_release_contract",
        not missing and not mojibake_markers,
        {"missing_sections": missing, "mojibake_markers": mojibake_markers},
    )


def _check_security_doc_contract() -> ReleaseCheck:
    security = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    required = (
        "does not send raw dataframe rows",
        "API keys",
        "HTML reports",
        "OpenAI-compatible provider usage remains optional",
    )
    missing = [item for item in required if item not in security]
    return ReleaseCheck("security_doc_contract", not missing, {"missing_phrases": missing})


def _check_license_exists() -> ReleaseCheck:
    path = ROOT / "LICENSE"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    required = ("MIT License", "Black Box Revelations")
    missing = [item for item in required if item not in text]
    return ReleaseCheck(
        "license_exists",
        path.exists() and not missing,
        {"path": path.name, "missing_phrases": missing},
    )


def _check_manifest_excludes_local_artifacts() -> ReleaseCheck:
    path = ROOT / "MANIFEST.in"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    missing = [marker for marker in REQUIRED_MANIFEST_MARKERS if marker not in text]
    return ReleaseCheck(
        "manifest_excludes_local_artifacts",
        path.exists() and not missing,
        {"path": path.name, "missing_markers": missing},
    )


def _check_gitignore_excludes_private_artifacts() -> ReleaseCheck:
    path = ROOT / ".gitignore"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    missing = [pattern for pattern in REQUIRED_GITIGNORE_PATTERNS if pattern not in text]
    return ReleaseCheck(
        "gitignore_excludes_private_artifacts",
        path.exists() and not missing,
        {"path": path.name, "missing_patterns": missing},
    )


def _check_no_obvious_secrets() -> ReleaseCheck:
    scanned_files = [
        path
        for path in ROOT.rglob("*")
        if path.is_file()
        and path.suffix.lower() in PUBLIC_TEXT_SUFFIXES
        and not any(part in PRIVATE_SCAN_DIRS for part in path.relative_to(ROOT).parts)
    ]
    findings: list[dict[str, Any]] = []
    for path in scanned_files:
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pattern in SECRET_PATTERNS:
            for match in pattern.finditer(text):
                if any(marker in match.group(0) for marker in ALLOWED_FAKE_SECRET_MARKERS):
                    continue
                findings.append(
                    {
                        "file": path.name,
                        "pattern": pattern.pattern,
                        "position": match.start(),
                    }
                )
    return ReleaseCheck("no_obvious_committed_secrets", not findings, {"findings": findings})


def _run_command(name: str, command: list[str]) -> ReleaseCheck:
    completed = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    output = completed.stdout[-4000:] if completed.stdout else ""
    return ReleaseCheck(
        name,
        completed.returncode == 0,
        {"command": command, "returncode": completed.returncode, "output_tail": output},
    )


def run_release_harness(
    *,
    run_tests: bool = False,
    run_method_validation: bool = False,
    run_report_validation: bool = False,
    run_agent_validation: bool = False,
    replications: int = DEFAULT_RELEASE_REPLICATIONS,
    seed: int = 20260615,
    python_executable: str | None = None,
) -> dict[str, Any]:
    """Запускает релизные проверки и опционально тяжёлые валидационные стенды."""
    checks = [
        _check_version(),
        _check_packaged_modules(),
        _check_optional_llm_dependency(),
        _check_docs_exist(),
        _check_github_templates_exist(),
        _check_readme_contract(),
        _check_security_doc_contract(),
        _check_license_exists(),
        _check_manifest_excludes_local_artifacts(),
        _check_gitignore_excludes_private_artifacts(),
        _check_no_obvious_secrets(),
    ]

    if run_tests:
        checks.append(
            _run_command(
                "pytest",
                [python_executable or sys.executable, "-m", "pytest", "tests", "-q"],
            )
        )
    if run_method_validation:
        path = write_validation_report(replications=replications, seed=seed)
        report = json.loads(path.read_text(encoding="utf-8"))
        checks.append(
            ReleaseCheck(
                "method_validation_harness",
                report.get("decision") == "passed",
                {"path": str(path), "decision": report.get("decision")},
            )
        )
    if run_report_validation:
        path = write_report_validation_report()
        markdown_path = write_report_validation_markdown()
        report = json.loads(path.read_text(encoding="utf-8"))
        checks.append(
            ReleaseCheck(
                "report_validation_harness",
                report.get("decision") == "passed",
                {"path": str(path), "markdown_path": str(markdown_path), "decision": report.get("decision")},
            )
        )
    if run_agent_validation:
        path = write_agent_validation_report()
        report = json.loads(path.read_text(encoding="utf-8"))
        checks.append(
            ReleaseCheck(
                "agent_validation_harness",
                report.get("decision") == "passed",
                {"path": str(path), "decision": report.get("decision")},
            )
        )

    serialized_checks = [check.to_dict() for check in checks]
    return {
        "contract_version": "1.0",
        "harness_type": "release",
        "decision": "passed" if all(check["passed"] for check in serialized_checks) else "failed",
        "checks": serialized_checks,
        "summary": {
            "total": len(serialized_checks),
            "passed": sum(1 for check in serialized_checks if check["passed"]),
            "failed": sum(1 for check in serialized_checks if not check["passed"]),
        },
    }


def write_release_report(
    output_path: str | Path = "outputs/validation/release_harness.json",
    **kwargs: Any,
) -> Path:
    """Сохраняет результат release harness в JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    report = run_release_harness(**kwargs)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def release_report_exit_code(path: str | Path) -> int:
    """Возвращает shell exit code по сохранённому release-harness JSON."""
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    return 0 if report.get("decision") == "passed" else 1


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Black Box Revelations release checks.")
    parser.add_argument("--tests", action="store_true", help="Run pytest.")
    parser.add_argument("--method-validation", action="store_true", help="Run method validation harness.")
    parser.add_argument("--report-validation", action="store_true", help="Run report validation harness.")
    parser.add_argument("--agent-validation", action="store_true", help="Run LLM/agent-output validation harness.")
    parser.add_argument(
        "--replications",
        type=int,
        default=DEFAULT_RELEASE_REPLICATIONS,
        help="Monte Carlo replications for method validation. Use 1000+ for a deep run.",
    )
    parser.add_argument("--seed", type=int, default=20260615, help="Random seed.")
    parser.add_argument("--output", default="outputs/validation/release_harness.json", help="Output JSON path.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    output_path = write_release_report(
        args.output,
        run_tests=args.tests,
        run_method_validation=args.method_validation,
        run_report_validation=args.report_validation,
        run_agent_validation=args.agent_validation,
        replications=args.replications,
        seed=args.seed,
    )
    print(output_path)
    raise SystemExit(release_report_exit_code(output_path))
