# Real-World Validation Plan — Independent Review (CTO-036 §16)

```text
REVIEWED_MANIFEST         = docs/audit/REAL_WORLD_DATASET_MANIFEST_PROPOSAL.csv (100 rows)
REAL_DATASETS_TESTED      = 0
DOWNLOADS_PERFORMED       = 0
DATASET_MANIFEST_GATE     = FAIL as an execution basis (see corrections) — PASS as a planning draft
```

## Reconciliation of the proposal

| Measure | Proposal said | Verified |
|---|---|---|
| Total cases | 100 | 100 |
| Synthetic / locally generated | 13 | 13 — never counted as real-world |
| Non-tabular or no-data refusal cases | (inside "expected refusal") | 2 (image folder, PostgreSQL URL) — scope tests, not datasets |
| **Real tabular cases** | — | **85** |
| **Unique real sources** | — | **75** — 10 cases are a second workload on the same source (Olist, Credit Card Fraud, Rossmann, Instacart, Covertype, Stack Overflow survey, LinkedIn postings, OULAD, Household Power, NYC TLC) |
| Licences verified at source | — | **0** — every licence entry is a claim to verify |
| Real cases needing authorization (Kaggle terms, large size, portal terms, PhysioNet) | — | 40 |
| Compressed inputs the library refuses by design (e.g. Higgs `.csv.gz`, SEC `.zip`) | — | must be marked expected refusal or pre-extracted by the operator; not counted as processing success |

Corrections required before execution:

1. Count datasets by unique source; record repeated sources as additional *workloads*, not additional datasets.
2. Verify each licence at the source and record the URL and retrieval date; drop any non-commercial-only licence if the validation output will be redistributed.
3. Mark every case with an **independent oracle** (below); a case without one is functional testing only, not scientific validation.
4. Record hardware and peak RSS per case; cases above the default 64 MiB / 1M-row limits run twice: default (expected refusal) and explicitly raised limits.
5. Privacy screen before profiling output is retained: Twitter airline sentiment (handles), MIMIC-IV demo, Diabetes 130 (de-identified clinical) need explicit sign-off; the rest are non-personal or aggregate.

## Proposed initial validation corpus (Stage A — small, permissive, no account needed)

All below are publicly downloadable without login, each under ~10 MB, and licensed CC BY 4.0, CC0 or bundled BSD as claimed by their publishers (to be confirmed at retrieval). Total download well under 50 MB.

| # | Dataset | Source | Business relevance | Operations | Independent oracle |
|---|---|---|---|---|---|
| A1 | Breast Cancer Wisconsin (Diagnostic) | bundled in scikit-learn (no download) / UCI 17 | medical classification | load, profile, quality, statistics, classification workflow | scipy.stats descriptive/t-test; sklearn metrics on the same split |
| A2 | Wine Quality | UCI 186 | product quality | `;` delimiter, regression, segments | pandas/numpy groupby; sklearn regression metrics |
| A3 | Bike Sharing (daily) | UCI 275 | demand time series | aggregate_by_period, detect_trend, seasonality, forecast/backtest | pandas resample sums; scipy.stats.linregress on the real time axis; hand naive-forecast MAE |
| A4 | Student Performance | UCI 320 | education outcomes | compare_segments, Mann–Whitney, categorical association | scipy.stats.mannwhitneyu; scipy.stats.contingency.association |
| A5 | Heart Disease (Cleveland) | UCI 45 | medical, `?` missing | cast, quality, missing-value semantics | pandas `isna` counts after explicit `?`→NaN |
| A6 | Air Quality (Italy) | UCI 360 | sensor series with `-200` sentinel | xlsx ingestion, hourly → daily aggregation, gaps | pandas resample with sentinel masked |
| A7 | Online Shoppers Purchasing Intention | UCI 468 | e-commerce conversion | classification, compare_segments, scoring inputs | sklearn metrics; hand percentile ranks (scipy.stats.rankdata) |
| A8 | Palmer Penguins | GitHub allisonhorst/palmerpenguins (CC0) | ecology, missing values | profile, segments, statistics | scipy/pandas descriptive statistics |
| A9 | World Bank GDP (NY.GDP.MKTP.CD) | data.worldbank.org (CC BY 4.0) | macro-finance | unpivot, period_over_period, financial-style trends | pandas pct_change with explicit zero/NaN handling |
| A10 | Chinook (SQLite) | lerocha/chinook-database (licence to verify) | sales multi-table | sqlite `table=`, validate_relationship, cross_dataset_aggregate, m:n refusal | SQL `SUM`/`GROUP BY` via Python's sqlite3 on the same file |

Controls (synthetic, reported separately, never counted as real-world): financial ledger with known margins, refusal fixtures (oversized CSV, `.csv.gz`, encrypted xlsx), PII canary table for privacy checks.

Resources: one machine, sequential execution, < 2 GB RSS expected; each case records success / failure / expected refusal / unsupported, oracle match, runtime, peak RSS, output validity.

## Authorization requested (not started)

1. Download Stage A (A2–A10, < 50 MB total; A1 needs no download).
2. Execute Stage A and record results under `docs/audit/validation/`.
Stages B–D remain subject to later authorization.
