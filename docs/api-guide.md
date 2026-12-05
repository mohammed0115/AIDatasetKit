# Public API Guide

Everything here is importable from a public package; nothing requires reading
internal modules. Each area has a runnable script under
`examples/end_to_end/`, executed in CI by
`tests/integration/test_end_to_end_examples.py`.

## Install

Python 3.11–3.14 on Linux, Windows and macOS (CI matrix). The package is not on
any package index; install from a checkout:

```bash
pip install -e .                    # core: numpy, pandas, scipy, scikit-learn
pip install -e ".[excel]"           # .xlsx (openpyxl) and .xls (xlrd 2.x)
pip install -e ".[parquet]"         # .parquet / .feather / .arrow (pyarrow >= 17.0.0)
pip install -e ".[viz]"             # chart rendering and PDF export (matplotlib)
pip install -e ".[dev]"             # pytest, build, twine
```

A missing optional dependency raises `MissingDependencyError` naming the extra
to install; nothing is imported until the feature is used.

## Task map

| Task | Import | Main entry points | Returns | Example |
|---|---|---|---|---|
| Load files, frames, records | `aidatasetkit.ingestion` | `load_table`, `IngestionLimits`, `flatten_records` | `LoadedTable` (`.frame`, `.metadata`), `FlattenedRecords` | `01_ingestion.py` |
| Declare and check a schema | `aidatasetkit.contracts` | `SchemaContract`, `check_schema_contract`, `load_schema_contract` | `SchemaContractReport` | — |
| Profile and quality | `aidatasetkit.profiling` | `DataProfiler().profile`, `DataQualityInspector().inspect` (with `domain_rules=[DomainRule(...)]`), `profile_delimited_chunks` | `DatasetProfile`, `QualityReport` | `02_profiling.py` |
| Clean and transform | `aidatasetkit.transform` | `*_operation` builders, `apply_transform`, `TransformPipeline().run`, `split_multi_value`, `multi_value_frequencies` | `TransformResult`, `TransformPipelineResult`, `MultiValueSplit`, `MultiValueFrequencies` | `03_cleaning.py` |
| Statistics | `aidatasetkit.statistics` | `StatisticsEngine`, `correlation`, `ttest_independent`, `mann_whitney_u`, `categorical_association`, `multivariate_summary`, `build_eda_report` | typed result dataclasses | `04_statistics.py` |
| Trends and forecasting | `aidatasetkit.trends` | `aggregate_by_period`, `period_over_period`, `detect_trend`, `seasonality_indicators`, `compare_segments`, `financial_trend`, `forecast`, `backtest_forecast` | `TemporalResult`, `TrendResult`, `FinancialTrendResult`, `ForecastResult` | `05_trends_forecast.py` |
| Segments and scoring | `aidatasetkit.segmentation` | `assign_categorical_segments`, `assign_numeric_bins`, `assign_rule_segments`, `profile_segments`, `percentile_ranks`, `prepare_scoring_inputs`, `deterministic_score` | `SegmentAssignment`, `ScoringInputs`, `DataFrame` | — |
| Several datasets | `aidatasetkit.contracts`, `aidatasetkit.transform`, `aidatasetkit.trends` | `RelationshipContract`, `validate_relationship`, `discover_relationships`, `apply_validated_join`, `cross_dataset_aggregate`, `cross_dataset_compare` | validation reports, `CrossDatasetAggregateResult` | `06_multi_dataset.py` |
| Reports and charts | `aidatasetkit.evidence`, `aidatasetkit.visualization`, `aidatasetkit.visualization.exports`, `aidatasetkit.visualization.dashboard` | `AuditBuilder`, `render_report`, `VisualizationService`, `export_csv`/`export_excel`/`export_pdf_report`, `build_dashboard`, `export_dashboard_json` | `AuditArtifact`, `PreparedChart`, `Dashboard`, `ExportResult` | `07_reports_charts.py` |
| Machine learning | `aidatasetkit` (facade), `aidatasetkit.training`, `aidatasetkit.evaluation` | `AIDataFacade` (`load`, `check_quality`, `prepare`, `compare_models`, `select_model`, `train`, `evaluate_final`, `predict_test`, `cluster`) | `ComparisonResult`, `FinalEvaluation`, `PredictionResult` | `08_machine_learning.py` |
| AI-agent context | `aidatasetkit.evidence` | `build_analytical_context`, `result_payload`, `build_multi_dataset_context`, `validate_analytical_context` | `AnalyticalContext` (schema 1.0) | `09_ai_context.py` |
| Command line | `aidatasetkit audit`, `aidatasetkit transform` | exit code gates CI | audit run directory | `10_cli.py` |

`AIDataFacade` also delegates to most of the functions above (72 public
members); the facade and the direct calls produce identical results.

## Loading text tables

`load_table(Path("data.csv"), options=LoadOptions(...))` reads CSV/TSV under
one value policy (R6-fix; details in `docs/limitations.md`, "Values, codes and
names on load"):

| Option | Default | Effect |
|---|---|---|
| `encoding` | `"utf-8"` | utf-8, utf-8-sig, latin-1, cp1256, cp1252 (Windows-1252) |
| `detect_encoding` | `False` | BOM, utf-8, then cp1256 vs cp1252 from the bytes; refuses when undecidable |
| `delimiter` | detected | comma, semicolon, tab or pipe |
| `header` | `True` | `False` names the columns `column_1` .. `column_n` |
| `na_values` | `()` | only empty cells are missing; `("NA",)` also reads `NA` as missing |
| `text_columns` | `()` | named columns are read as text; digit codes with leading zeros are kept as text without it |

A blank header cell is named `column_<position>`. Every such decision is in
`LoadedTable.metadata.warnings`, by column name, never by cell value.
`na_values` and `text_columns` are refused for formats that are not delimited
text: those readers already keep every string they are given.

## Errors

Every library error derives from `aidatasetkit.core.exceptions.AIDatasetKitError`.

| Base | Meaning | Examples |
|---|---|---|
| `ValidationError` | the input or request is invalid | `EmptyDataError`, `NonNumericDataError` |
| `LibraryResourceLimitError` | a configured budget was exceeded, refused before the work | `RowLimitError`, `CellLimitError`, `TransformResourceLimitError`, `TrendsResourceLimitError`, `ContextResourceLimitError` |
| `IngestionError` | a source cannot be read as declared | `UnsupportedFormatError`, `EncodingError`, `MalformedInputError` |
| `SchemaError` | wrong shape or column roles | `DuplicateHeadersError` |
| `MissingDependencyError` | an optional extra is not installed | — |
| `EvidenceError` | artifact or context assembly failed | `ContextSchemaError`, `PublicationError` |

Resource-limit errors carry `limit_name` and the configured and observed values.

## Configuration

Behaviour is configured by explicit, immutable objects passed per call; there
is no global state and no configuration file:
`IngestionLimits`, `TransformLimits`, `TemporalLimits`, `DiscoveryLimits`,
`ContextLimits`, `MultiValueLimits`, `MultiValuePolicy`, `FlattenLimits`,
`MultiDatasetLimits`, `DashboardLimits`, `KitConfig`, `VisualizationConfig`.
Raising a limit widens what the caller trusts; it is not multi-tenant isolation.

## Versioned formats

| Format | Version | Where |
|---|---|---|
| Audit artifact (`audit.json`) | 1.6 | `aidatasetkit.evidence.ARTIFACT_SCHEMA_VERSION` |
| Analytical context | 1.0 | `CONTEXT_SCHEMA_VERSION` |
| Run record | 1.0 | `aidatasetkit.evidence.run_record` |
| Dashboard JSON | 1.0 | `aidatasetkit.visualization.dashboard.DASHBOARD_SCHEMA_VERSION` |

## Compatibility guidance

- Package version `0.1.0a1` is an unreleased alpha; interfaces may still move.
- Additions since the alpha are additive: no certified signature was changed.
- Stored artifacts carry their schema version; readers check it.

## Security and privacy

`SECURITY.md`, `docs/safety-model.md` and `docs/privacy.md`. In short: no
network calls, no pickle/eval of input, literal delimiters only, finite limits
on every input, artifacts and contexts omit cell values by default, dataset
text is treated as data and never as instructions. JSON structure alone does
not prevent prompt injection downstream.

AI contexts: `result_payload(result, allow_columns=(), column_roles=None,
label_policy="digest")` is default-deny. Only numeric non-identifier measures
and producer-declared periods are exported in clear; group labels are digested;
the rest is redacted, and every decision is recorded under `result_privacy`.
Key and value-pattern redaction of other payloads is best effort only. The
`relationships` truth class is derived from validation evidence on every entry
point, and a `section_kind` override the evidence does not support is refused
and recorded. Dashboard panels take `label_policy="digest"|"clear"`.

## Performance limitations

Measured, not promised: see `docs/evidence/G11_*` and
`docs/evidence/G12_W4_REPORT.md`. Each figure belongs to the machine profile
recorded in its artifact (PERF-007); figures from different machines are not
compared. Examples at 1M rows from `g12_benchmark_sizes.json` (Linux, Intel
i5-3210M x4, 7.2 GiB RAM, CPython 3.12.14, pandas 3.0.5, numpy 2.5.2): grouped
multi-value frequencies 13.3 s (peak RSS 793 MB; measured before R5-B made it
about 1.7–2.3 times faster, not re-measured at 1M), monthly `financial_trend`
1.07 s (590 MB). Chunked file profiling (`profile_delimited_chunks`) is a
memory measure for large files, not a speed-up, and its benefit depends on
size (PERF-002): on the G11 Windows machine (i7-13620H x16) it used more memory
than loading at 100k rows (187 vs 163 MB, 8.85 vs 3.28 s) and about 70% of the
peak at 1M rows (273 vs 389 MB) while taking about 20 times longer (260 vs
13.1 s). Chunked processing does not mean out-of-core; deadlines are
cooperative, not hard cancellation; there is no production SLA. Details:
`docs/limitations.md`, "Performance and residuals (R5-B)".

## Known limitations

`docs/limitations.md` is the canonical list.
