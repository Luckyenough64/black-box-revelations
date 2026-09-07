# Release checklist

This checklist defines what "near-release" means for the current MVP.

## API stability

- `reveal_dataframe(df, ...)` remains the main public entry point.
- LLM access is optional and goes through `LLMProvider` or legacy OpenAI-compatible arguments.
- The function must work without the `openai` package when no LLM provider is used.
- `column_descriptions` and `research_context` remain optional.

## Methodology safety

- Every method recommendation must separate descriptive, predictive and causal claims.
- Every computed pipeline must pass through the publication contract before coefficients or effects are shown.
- Blocked methods must expose machine-readable reasons and practical next steps.
- Exploratory findings must not be presented as confirmatory evidence.

## Privacy and security

- No raw rows are sent to LLM providers.
- Default LLM payloads do not contain raw categorical or text cell values.
- Secrets are never printed, saved to reports or stored in artifacts.
- HTML rendering escapes user-controlled values.
- Generated reports are treated as sensitive local artifacts.

## Validation

- Unit tests pass.
- Boundary tests for safe table operations pass.
- Validation harness reports are regenerated after behavior changes.
- Report Validation Harness 2.0 exposes a method coverage matrix and Markdown summary for release review.
- Agent validation harness passes after LLM/prompt/report-trace changes.
- Independent review pass is refreshed after release-surface, safety or reporting changes.
- Ideal and adversarial synthetic reports are rebuilt after major methodology or reporting changes.
- `python release_harness.py --tests --method-validation --report-validation --agent-validation` passes before release with the default smoke-level Monte Carlo setting.
- Deep method validation can be run separately with `python release_harness.py --method-validation --replications 1000`.

## Packaging

- `LICENSE` exists and matches the intended public license.
- `MANIFEST.in` excludes local lab artifacts such as `outputs/`, `work/` and agent workspace files.
- `.gitignore` excludes generated reports, notebooks, private data and local environment files.
- `pyproject.toml` includes every runtime module used by the flat-module distribution.
- A wheel is installed outside the checkout; import, CLI and all four local Web UI documentation routes work.
- `openai` stays optional under the `llm` extra.
- Optional statistical backends stay documented and covered by fallback tests.
- GitHub issue and PR templates exist and remind contributors not to publish private datasets, tokens or internal gateway URLs.

## Documentation

- `README.md` explains quick start, LLM configuration and safe interpretation.
- `ROADMAP.md` explains the near-term plan and explicitly defers new methods, hosted service and wiki-as-source-of-truth work.
- `QUICKSTART.md` gives a 5-minute first-run path for no-LLM, LLM and local Web UI usage.
- `AGENTIC_ARCHITECTURE.md` explains agent roles, traces and the no-bypass rule for the publication contract.
- `ALGORITHM_SPECIFICATION.md` matches the actual method gates.
- `RESEARCH_CONTEXT.md` documents supported context fields and method-specific examples.
- `NO_LLM_MODE.md` documents deterministic local execution without LLM credentials.
- `EXAMPLES.md` gives copy-paste examples for new users.
- `LOCAL_WEB_UI.md` documents the local no-LLM CSV Web UI and its limits.
- Data-needed UX is documented: blocked methods explain what dataframe shape would unblock them.
- `DATA_SHAPE_EXAMPLES.md` and `data_shape_examples.py` expose public dataframe templates for core method families.
- `DATA_FLOW.md` matches the actual pipeline.
- `RELIABILITY_ROADMAP.md` marks remaining release blockers honestly.
- `INDEPENDENT_REVIEW_PASS.md` records the latest independent review verdict and residual risks.
- `docs/releases/v0.2.0.md` summarizes the current pre-release status, validation commands and known limits.
- `docs/releases/v0.2.1.md` records the progress-log, LLM preflight and question-trace reliability fix.
- `docs/releases/v0.2.2.md` records post-review hardening for LLM privacy, method publication safety and release gates.
