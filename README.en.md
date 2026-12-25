# Black Box Revelations

[Русский](https://github.com/Luckyenough64/black-box-revelations/blob/main/README.md) | **English**

[![PyPI](https://img.shields.io/pypi/v/black-box-revelations)](https://pypi.org/project/black-box-revelations/)
[![Downloads per month](https://img.shields.io/pypi/dm/black-box-revelations)](https://pypistats.org/packages/black-box-revelations)
[![GitHub Release](https://img.shields.io/github/v/release/Luckyenough64/black-box-revelations)](https://github.com/Luckyenough64/black-box-revelations/releases/latest)

Explore a pandas DataFrame, identify research questions and check which analyses
the data can support. The report separates descriptive patterns, predictions
and causal candidates. A regression coefficient alone does not establish causality.

![Report preview](https://raw.githubusercontent.com/Luckyenough64/black-box-revelations/main/docs/assets/report-preview.svg)

## Quick start

In diagnostics, **failed** means a check was run and failed. **Not checked**
means it was not run. An unknown status is not evidence that a check passed.

HTML defaults to Russian. Set `language="en"` for English using the same layout.
Built-in labels are localized offline. Code, data and unmatched phrases may retain
their original language. When enabled, the LLM is asked for English narratives.

Install from PyPI with Python 3.10 or later and start the local UI:

```bash
python -m pip install black-box-revelations
black-box-revelations-web
```

Open [the local UI](http://127.0.0.1:8765/) or use Python:

```python
import pandas as pd
from black_box_revelations import reveal_dataframe

df = pd.read_csv("data.csv")
report = reveal_dataframe(df, language="en", html_path="report.html", progress=True)
print(report["reliability_summary"])
```

Use one row per observation and unique column names. Explain ambiguous fields
with `column_descriptions={"user_id": "Stable account identifier"}`.
Use `research_context` for structured choices such as outcome, treatment,
entity and time. These hints do not override safety checks.

## Reading the report

Start with the inferred unit of observation and column roles. Review the
method safety matrix before interpreting results. A draft needs more checks;
a blocked method reports diagnostics rather than an interpretable effect.
Exploratory findings need independent confirmation. The HTML is in Russian.

## Optional model assistance

Install `python -m pip install "black-box-revelations[llm]"` to generate questions via an
OpenAI-compatible endpoint. Without credentials no model is required.

```python
import os

report = reveal_dataframe(df, api_token=os.environ["LLM_TOKEN"],
                          llm_gateway=os.environ["LLM_GATEWAY"],
                          model=os.environ["LLM_MODEL"])
```

Review column names, descriptions and aggregates before sharing them with
a provider. Treat generated reports as sensitive.

## Predictive uncertainty

Column descriptions can mark a “prediction target” or a feature “known before”
the prediction. With no recognized target, the training split may suggest a
single eligible binary outcome. Confirm its meaning and feature availability.

Missing optional packages produce a prediction_search hint instead of an empty
tab in default mode. Explicit configurations and auto_full retain diagnostics.
Missing entity IDs stop automatic prediction without aborting exploration.

Install `python -m pip install "black-box-revelations[conformal]"`. By default, reveal_dataframe(df)
tries one training-only task before exploration (150–500,000 rows).
For larger inputs, pass `conformal="auto_full"` to accept higher memory and
runtime costs without subsampling the prediction branch. It uses
recognized dates or IDs, otherwise assumes independent rows. Check feature
availability and split keys. See predictive_uncertainty or prediction_search.
Pass conformal=None to disable. For manual control, before exploration,
reserve separate train, calibration and test rows in a column named part.

```python
from black_box_revelations import ConformalConfig

cfg = ConformalConfig("auto", "cost", ("distance", "weight"), "part",
                      alpha=0.1, segment="region")
report = reveal_dataframe(df, conformal=cfg)
print(report["predictive_uncertainty"])
```

Use numeric predictors known at prediction time. Auto selects binary logistic
classification for training labels 0/1 and linear regression for at least ten
distinct numeric outcomes. Do not use category codes as continuous outcomes.
Use entity and time to check disjoint units and chronological order. Set
censored=True for censored durations to block unsupported estimation.

Compare test coverage with interval width or class set size. Marginal coverage
requires exchangeability and does not guarantee coverage for each segment.
Optional segment labels are printed for groups of at least 30 test rows.
The exploratory report sees all rows: never use it to tune this evaluation.

## Large tables

See the Data section for the 15 slowest columns or `report["summary"]["column_timings"]`
for all timings. Transition logs and volume-dependent counts are flagged by name,
not proven by the data. Two-group analyses expose row selection in `metrics.row_flow`.
Without a planned allocation, SRM is unknown, not failed. In Jupyter, check
`sys.executable` and `%pip show openai` in the active kernel if the SDK cannot load.

Run validation_harness.run_load_validation() separately for a synthetic
2,000,000 × 167 smoke test. Most columns are compact categories. Timing and
RSS exclude generation and are observations, not performance guarantees.

Linux cgroup v1/v2 checks compare estimated extra buffers against remaining
memory before profiling. Inspect plan_resources(df)["container"] and
report["resource_plan"]["runtime"]["stages"]. HTML stops before rendering;
the returned trace includes rendering and file output. Process RSS and cgroup
usage overlap and are sampled, not exact maxima. Neither guarantees pod safety.

The default plan includes prediction buffers for 150–500,000 rows.
Pass full_prediction=False for disabled prediction or True for explicit full prediction.

Use `from black_box_revelations import plan_resources` and inspect
`plan_resources(df, memory_budget_mb=8192)` before running. Pass the same budget
to reveal_dataframe to reject estimates above it. This is a heuristic in MiB,
not a hard memory cap. Object contents and temporary buffers can exceed it.

Above 500,000 rows, large_data="auto" selects "bounded": full column profiles,
no full-row duplicate check, primary specification only and expensive methods
deferred (see resource_plan). "full" restores normal routing, not unlimited
estimation. Correlations and exploratory logistic/Poisson fits retain their
100,000-row cap. Larger confirmatory logistic/Poisson fits are deferred.
Full prediction requires a separate conformal="auto_full" opt-in.

Bounded mode now runs eligible OLS, KM, Cox and IPTW fits, not pair matching.
Install `.[monitor]` for sampled process RSS (roughly every 50 ms) alongside
elapsed time in resource_plan → measurements. Short spikes can be missed.

## Development

```bash
python -m pip install -e ".[dev,conformal]"
python -m pytest tests -q
```

[Examples](https://github.com/Luckyenough64/black-box-revelations/blob/main/EXAMPLES.md) · [Research context](https://github.com/Luckyenough64/black-box-revelations/blob/main/RESEARCH_CONTEXT.md) ·
[Method specification](https://github.com/Luckyenough64/black-box-revelations/blob/main/ALGORITHM_SPECIFICATION.md) · [Changelog](https://github.com/Luckyenough64/black-box-revelations/blob/main/CHANGELOG.md) · [MIT](https://github.com/Luckyenough64/black-box-revelations/blob/main/LICENSE)
