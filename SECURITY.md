# Security policy

Black Box Revelations treats input dataframes as potentially sensitive.

## Data sent to LLM providers

`reveal_dataframe` does not send raw dataframe rows to an LLM provider. The LLM prompt is built from aggregated metadata:

- row and column counts;
- column names and inferred column summaries;
- user-provided `column_descriptions` and non-empty `research_context` fields such as `study_brief`, `research_goal` and `grain`;
- missingness, cardinality, type hints and simple diagnostics;
- top aggregate associations selected by the deterministic profiler.

Even aggregated metadata may be sensitive when column names, rare categories or identifiers reveal business context. For confidential datasets, prefer a local or approved OpenAI-compatible gateway, and review the prompt contract in `black_box_revelations_llm.py`.

Raw LLM responses are treated as sensitive diagnostics. By default, `reveal_dataframe` removes `raw_text` from the public report payload and generated HTML, including valid JSON responses and invalid JSON fallback paths. To inspect the raw provider response during local debugging, set `research_context={"debug_llm_raw_response": True}` and do not share the resulting report artifact.

## Secrets

API keys are accepted only at call time through `api_token` or a custom `LLMProvider`. The library must not persist, print or include API keys in generated reports.

## HTML reports

HTML reports are generated as standalone local files. User-controlled values must be escaped before rendering. Reports can still contain sensitive column names, method diagnostics and aggregate values, so treat generated HTML files as sensitive artifacts.

## Open-source release checklist

Before publishing:

- run the full pytest suite;
- run the validation harness;
- inspect generated reports for accidental raw-row leakage;
- avoid committing private outputs, API keys, internal gateway URLs or private dataset names;
- verify that OpenAI-compatible provider usage remains optional.

## Reporting issues

For now this project is pre-release. Report security or privacy issues privately to the project maintainer before public disclosure.
