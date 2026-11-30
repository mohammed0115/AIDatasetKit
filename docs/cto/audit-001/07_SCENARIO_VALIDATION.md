# 07 — Scenario-Driven Functional Audit

Method: map journeys to public APIs; execute non-destructive probes where feasible; **do not implement missing features**.

## Scenario A — Data Analyst

| Step | Expected | Actual | Result |
|---|---|---|---|
| Import CSV/Excel | load_table / CLI | Supported (csv/xlsx/xls/…) | PASS |
| Inspect schema | profile + contracts (branch) | Profiling yes; SchemaContract on candidate | PARTIAL on main / PASS on branch |
| Profile / quality | DataProfiler, DataQualityInspector | Supported | PASS |
| Clean / aggregate | filter, groupby, aggregate | **Missing** (G3) | FAIL @ transforms |
| Visualize | VisualizationService | Most chart types; no line/timeseries | PARTIAL |
| Export report | audit HTML/JSON | Supported | PASS |

**Overall: PARTIAL** — fails at general cleaning/aggregation.

## Scenario B — Data Scientist

| Step | Actual |
|---|---|
| Import / missing / leakage | Supported via profiling/quality |
| Prepare features | PreprocessingPlanner/Builder |
| Train / evaluate / compare / predict | training + evaluation + prediction |
| CV / tune / persist | Missing |

**Overall: PARTIAL** — strong single-split sklearn path; no CV/HPO/persistence.

## Scenario C — Business Analytics

Period growth, branch compare, customer segments as **metrics**: G5 mostly MISSING; clustering exists; grouped charts PARTIAL.

**Overall: FAIL / BLOCKED** on time trends and business period math.

## Scenario D — Multi-Dataset

Joins, relationship cardinality, unmatched keys: G7-01/03 MISSING. SchemaContract is **single-table**.

**Overall: FAIL** at joins (first unsupported op).

## Scenario E — AI Integration

Audit artifact + redaction + no network: strong (G9/G10 partial completeness of sections). Masari domain logic correctly out of library.

**Overall: PARTIAL** — usable offline context; missing stats/trends/segments sections in artifact.

## Scenario F — Audit Reproducibility

Probe: two `AuditBuilder` builds with fixed `created_at` → identical `semantic_fingerprint` (**VERIFIED** this session). Golden churn verdict `blocked` (**VERIFIED**).

**Overall: PASS** for semantic audit identity; wall-clock fields excluded by design.

## Scenario G — Invalid / Hostile Data

| Attack | Behavior |
|---|---|
| Malformed CSV | Structured ingestion errors |
| Unsupported format | CLI refusal |
| Oversized | IngestionLimits |
| Duplicate headers | Refused |
| Formula injection in HTML | Escaped; spreadsheet export N/A |
| Secrets in artifact | Redaction default |

**Overall: PASS / PARTIAL** — strong for supported formats; archive/XML/YAML still absent by design.

## Commands executed (sample)

```text
pytest --collect-only  → 5032
pytest schema/migration/cli/architecture → 182 passed
perf probe n=1e3..1e6 profile+contract timings
semantic fingerprint equality check
```
