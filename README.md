# AIDatasetKit

**Safe, verified analysis of tabular data: deterministic engines compute the numbers, and every result says how it was computed.**

[![CI](https://github.com/mohammed0115/AIDatasetKit/actions/workflows/ci.yml/badge.svg)](https://github.com/mohammed0115/AIDatasetKit/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/mohammed0115/AIDatasetKit/blob/main/LICENSE)
[![Python 3.11 | 3.12 | 3.13 | 3.14](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue.svg)](https://github.com/mohammed0115/AIDatasetKit/blob/main/docs/supported-environments.md)
[![Status: alpha](https://img.shields.io/badge/status-alpha%200.2.0a1-orange.svg)](https://github.com/mohammed0115/AIDatasetKit/blob/main/CHANGELOG.md)

New here? Start with the **[User Guide](https://github.com/mohammed0115/AIDatasetKit/blob/main/docs/USER_GUIDE.md)**: install, a
five-minute quick start, and a runnable recipe for every task.

AIDatasetKit loads a table, profiles it, checks its quality (missing values,
identifiers, constants, target leakage), and computes statistics, trends,
forecasts, segments, joins and model comparisons. It records what it did in a
verifiable audit artifact, and it can hand a language model a bounded,
privacy-safe summary of those results instead of your raw data.

## Why AIDatasetKit

- **Deterministic and verified.** Every number comes from an ordinary,
  tested Python engine: same input, same output. Assumptions and limitations
  travel with each result.
- **Never silently modifies your data.** It detects, explains and recommends.
  Cleaning happens only through operations you declare, and each one is
  recorded. Your DataFrame is never changed in place.
- **AI-safe context.** Builds a versioned JSON context for an LLM from results it
  has already computed: default-deny export, labels digested, identifier-like
  numbers redacted, a truth class on every section. No network calls, ever.
- **Privacy by default.** Artifacts, dashboards and contexts carry counts,
  ratios and digests, not cell values.
- **Real-world files.** CSV/TSV, JSON, JSONL, Parquet, Feather, Excel, SQLite,
  XML and YAML. Arabic and Windows encodings (`cp1256`, `cp1252`), codes with
  leading zeros kept as text, and only empty cells treated as missing.
- **Bounded by design.** Finite limits on file size, rows, columns, cells and
  field length before parsing; structured refusals; cooperative timeouts.
- **Evidence for CI.** `aidatasetkit audit` writes `audit.json`, `lineage.json`
  and `report.html` with a SHA-256 manifest, and its exit code can fail a build.

It is **not** a chatbot, AutoML, an automatic cleaner, or a compliance product.

## Install

Python 3.11 or newer, on Linux, Windows or macOS.

```bash
pip install "aidatasetkit @ git+https://github.com/mohammed0115/AIDatasetKit.git@v0.2.0a1"

# with optional extras
pip install "aidatasetkit[excel,parquet,viz] @ git+https://github.com/mohammed0115/AIDatasetKit.git@v0.2.0a1"
```

| Extra | Adds |
|---|---|
| `excel` | `.xlsx` / `.xls` reading and Excel export (openpyxl, xlrd 2.x) |
| `parquet` | `.parquet` / `.feather` / `.arrow` reading (pyarrow >= 17) |
| `viz` | chart rendering and PDF export (matplotlib) |
| `dev` | test and build tools |

## Quick start

```python
from pathlib import Path
from aidatasetkit.ingestion import load_table
from aidatasetkit.profiling import DataProfiler, DataQualityInspector
from aidatasetkit.evidence import AuditBuilder, render_report

table = load_table(Path("customers.csv"))                 # format, encoding and limits checked
profile = DataProfiler().profile(table.frame)
quality = DataQualityInspector().inspect(table.frame, profile=profile, target="churn")
artifact = AuditBuilder(dataset_name="customers.csv").build(table.frame, profile=profile, quality=quality)
print(artifact.verdict.value, [issue.code for issue in quality.issues])
Path("report.html").write_text(render_report(artifact.to_dict()), encoding="utf-8")
```

On a file where `churn_copy` duplicates the target, this prints
`blocked ['possible_id_like', 'possible_target_leakage', 'target_leakage_exact_duplicate']`.
The same audit from the command line:

```bash
aidatasetkit audit customers.csv --target churn --output ./aidk-audit
```

Exit codes: `0` below the `--fail-on` threshold (default `review`), `1` could
not run, `2` threshold met but not blocked, `3` blocked.

## Features

| Area | What you get | Import from |
|---|---|---|
| Loading | Files, DataFrames and records with explicit encodings, limits and load warnings | `aidatasetkit.ingestion` |
| Profiling and quality | Column kinds, missing and distinct counts, leakage, identifier, constant and outlier findings | `aidatasetkit.profiling` |
| Schema and relationships | Schema contracts, relationship validation, discovery, validated joins | `aidatasetkit.contracts` |
| Cleaning and transforms | Declared operations with lineage, multi-value fields, cross-dataset aggregation | `aidatasetkit.transform` |
| Statistics | Descriptive statistics, correlation, t-test, Mann-Whitney, chi-square, VIF, EDA report | `aidatasetkit.statistics` |
| Trends and forecasts | Period aggregation, period-over-period, rolling metrics, trend, seasonality, financial trend, baseline forecasts and backtests | `aidatasetkit.trends` |
| Segmentation and scoring | Categorical, binned and rule segments, segment profiles, transparent scoring | `aidatasetkit.segmentation` |
| Machine learning | Guided workflow: quality gate, model comparison, explicit selection, one final test, clustering | `aidatasetkit.AIDataFacade` |
| Charts and exports | Chart recommendations and specs, formula-safe CSV/Excel export, dashboard JSON | `aidatasetkit.visualization` |
| Evidence and AI context | Audit artifacts, atomic publication, run records, analytical context for an LLM | `aidatasetkit.evidence` |
| Command line | `aidatasetkit audit`, `aidatasetkit transform` | CLI |

## Documentation

| | |
|---|---|
| [User Guide](https://github.com/mohammed0115/AIDatasetKit/blob/main/docs/USER_GUIDE.md) | Start here: install, quick start, task recipes, errors, defaults, FAQ |
| [API guide](https://github.com/mohammed0115/AIDatasetKit/blob/main/docs/api-guide.md) | Every task mapped to its public imports, errors, limits and formats |
| [Examples](https://github.com/mohammed0115/AIDatasetKit/tree/main/examples/end_to_end/) | Ten runnable scripts, one per area |
| [Limitations](https://github.com/mohammed0115/AIDatasetKit/blob/main/docs/limitations.md) | What this release cannot do, and every data policy |
| [Supported environments](https://github.com/mohammed0115/AIDatasetKit/blob/main/docs/supported-environments.md) | Python, dependency and platform support |
| [Privacy](https://github.com/mohammed0115/AIDatasetKit/blob/main/docs/privacy.md) | What an artifact or context does and does not reveal |
| [Changelog](https://github.com/mohammed0115/AIDatasetKit/blob/main/CHANGELOG.md) | Every change, including behaviour changes |

More: [getting started with the CLI](https://github.com/mohammed0115/AIDatasetKit/blob/main/docs/getting-started.md),
[the guided workflow](https://github.com/mohammed0115/AIDatasetKit/blob/main/docs/facade.md),
[training and comparison](https://github.com/mohammed0115/AIDatasetKit/blob/main/docs/training-and-comparison.md),
[clustering](https://github.com/mohammed0115/AIDatasetKit/blob/main/docs/clustering.md), [audit artifact fields](https://github.com/mohammed0115/AIDatasetKit/blob/main/docs/audit-artifact.md),
[lineage](https://github.com/mohammed0115/AIDatasetKit/blob/main/docs/lineage.md), [safety model](https://github.com/mohammed0115/AIDatasetKit/blob/main/docs/safety-model.md),
[security policy](https://github.com/mohammed0115/AIDatasetKit/blob/main/SECURITY.md), [contributing](https://github.com/mohammed0115/AIDatasetKit/blob/main/CONTRIBUTING.md), and a
[comparative research study](https://github.com/mohammed0115/AIDatasetKit/blob/main/examples/research/README.md).

## Project status

Alpha, version `0.2.0a1` (Generation II). The first alpha, `v0.1.0a1`, covered
the audit and safety layer; Generation II adds validation, optimisation,
explanation, lifecycle, monitoring and governance, forecasting, CPU deep
learning, orchestration and interoperability, and data hygiene checks. Each
wave passed the full CI matrix and an independent review before reaching
`main`. Public interfaces may still change before `1.0`; stored artifacts carry
their own schema version (the audit artifact is currently `1.6`, the analytical
context `1.0`) so they stay readable. Feedback on what is missing or unclear is
welcome through GitHub issues.

## License

Apache License 2.0. See [LICENSE](https://github.com/mohammed0115/AIDatasetKit/blob/main/LICENSE).
