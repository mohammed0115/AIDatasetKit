# G5 Execution Plan (CTO-014)

```text
DOCUMENT                 = G5_EXECUTION_PLAN
UPDATED                  = 2026-12-01
AUTHORITY                = CTO-014 / CTO-015
CERTIFIED_STARTING_MAIN  = 4bc67364479e050cba141c57c9d0c39a1dbd4ff0
RUNTIME_CODE_BASELINE    = 7140c599ed7ef93a53c2500be5a9cf81f24e891c
G5_W1_CI_VERIFIED_SHA    = 5c2024bb5f00a6f58111cb4806d92a0792ebada1
DENOMINATOR              = 232 (unchanged)
SEQUENCE                 = OPTION A — G3 → G5 → G7 Closure
```

## Capability mapping (authoritative matrix)

| ID | Requirement | Pre-status | Wave | Notes |
|---|---|---|---|---|
| G5-01 | Period-over-period comparison | MISSING → W2 local | **W2** | `period_over_period` / `compare_periods` |
| G5-02 | Absolute change | MISSING → W2 local | **W2** | `absolute_change` |
| G5-03 | Percentage change | MISSING → W2 local | **W2** | `percentage_change` |
| G5-04 | Rolling metrics | MISSING | W3 | Rolling ≠ calendar periods |
| G5-05 | Moving averages | MISSING | W3 | |
| G5-06 | Time aggregation (resample) | W1 LOCAL_COMPLETE + CI PASS | **W1** | `aggregate_by_period` |
| G5-07 | Trend detection | MISSING | W3 | Descriptive candidates only |
| G5-08 | Anomaly candidates in time | MISSING | W3 | Not causal claims |
| G5-09 | Seasonality indicators | MISSING | W3 | Indicators only; not forecasting |
| G5-10 | Dataset A vs B | MISSING | W4 | Numeric comparison report |
| G5-11 | Segment A vs B | PARTIAL | W4 | Reuse viz prep; add numeric |
| G5-12 | Before vs after | MISSING → W2 local | **W2** | `before_after` |
| G5-13 | Actual vs target | MISSING → W2 local | **W2** | `actual_vs_target` |
| G5-14 | Division by zero and missing periods | W1+W2 LOCAL_COMPLETE | **W1/W2** | Missing periods + zero-denom |
| G5-15 | Forecasting | MISSING | separate auth | Keep in 232; see W2 evidence |

## Wave boundary decision

CTO-014 proposed W1 foundation / W2 comparison / W3 trends / W4 integration.

Roadmap W1 bundled aggregation + absolute/relative change. **Adjusted to CTO-014:** W1 delivers temporal foundation + G5-06 only; comparison ops stay W2 so the W1 gate stays reviewable.

## G5-11 existing implementation

Visualization `grouped_box` / `grouped_bar` preparation (`test_visualization_regressions.py`). Visual only — no numeric segment comparison. Reuse in W4; do not duplicate chart prep in W1.

## Reuse contracts

- G3: `parse_dates`, `group_aggregate` / `apply_transform`, fingerprints, immutability.
- G4: not required for W1 resample path (aggregations via G3).
- Shared `apply_join`: W1 unused; **W2 uses for period/group alignment**.
- No second aggregation/join/date-parse engine.

## G5-W1 deliverables

Package `aidatasetkit.trends`:

- `PeriodSpec`, `TemporalLimits`, `TemporalResult`
- `validate_time_column`, `assign_period_labels`, `period_range_labels`
- `aggregate_by_period` (`operation_id=time_aggregate`)

Semantics: calendar periods; explicit timezone policy; missing periods `omit`|`complete` (nulls, never zeros); `closed_periods_only` for incomplete current period.

## G5-W2 deliverables

- `absolute_change`, `percentage_change`
- `period_over_period`, `compare_periods`, `before_after`, `actual_vs_target`
- `ComparisonResult` / `ChangeComputation` with validity statuses

G5-W1 remote CI sealed PASS before W2 start. Next authorized wave after W2 review: **G5-W3**.
