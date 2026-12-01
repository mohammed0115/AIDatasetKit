# G5 Execution Plan (CTO-014)

```text
DOCUMENT                 = G5_EXECUTION_PLAN
UPDATED                  = 2026-12-01
AUTHORITY                = CTO-014 … CTO-018
CERTIFIED_STARTING_MAIN  = 4bc67364479e050cba141c57c9d0c39a1dbd4ff0
RUNTIME_CODE_BASELINE    = 7140c599ed7ef93a53c2500be5a9cf81f24e891c
G5_W1_CI_VERIFIED_SHA    = 5c2024bb5f00a6f58111cb4806d92a0792ebada1
G5_W2_VERIFIED_SHA       = 6770aba76fc2566881cd5c356768c0575e9c5d22
G5_W3_VERIFIED_SHA       = 65ef5b9ef8b07f904cf98c7eba6479d8e9ea6560
G5_W3F_VERIFIED_SHA      = 1d39b579c18d5b4350374fb64ecfccf0b63c0e37
G5_W4_FUNCTIONAL_SHA     = c91ac2855a97ecaa8d36e0555318f8576cba457f
G5_W4_CI_RUN             = 46609599136 (10/10 success)
G5_CERTIFIED_CODE_SHA    = 1f3e0d7308e8a213588cbbe2e8d03a3359e82ad3
G5_MAIN_CI_RUN           = 46630332509 (10/10 success)
DENOMINATOR              = 232 (unchanged)
SEQUENCE                 = OPTION A — G3 → G5 → G7 Closure
STATUS                   = G5 FINAL CERTIFICATION PASS (CTO-019)
GLOBAL_CERTIFIED         = 151/232 = 65.09%
```

## Capability mapping (authoritative matrix)

| ID | Requirement | Pre-status | Wave | Notes |
|---|---|---|---|---|
| G5-01 | Period-over-period comparison | W2 LOCAL_COMPLETE | **W2** | `period_over_period` / `compare_periods` |
| G5-02 | Absolute change | W2 LOCAL_COMPLETE | **W2** | `absolute_change` |
| G5-03 | Percentage change | W2 LOCAL_COMPLETE | **W2** | `percentage_change` |
| G5-04 | Rolling metrics | MISSING → W3 local | **W3** | `rolling_metrics` (observation windows) |
| G5-05 | Moving averages | MISSING → W3 local | **W3** | `moving_average` |
| G5-06 | Time aggregation (resample) | W1 LOCAL_COMPLETE + CI PASS | **W1** | `aggregate_by_period` |
| G5-07 | Trend detection | MISSING → W3 local | **W3** | `detect_trend` (OLS slope; not forecast) |
| G5-08 | Anomaly candidates in time | MISSING → W3 local | **W3** | `temporal_anomaly_candidates` (no removal) |
| G5-09 | Seasonality indicators | MISSING → W3 local | **W3** | `seasonality_indicators` (explicit lag) |
| G5-10 | Dataset A vs B | MISSING → W4 local | **W4** | `compare_datasets` |
| G5-11 | Segment A vs B | PARTIAL → W4 local | **W4** | `compare_segments` (numeric) |
| G5-12 | Before vs after | W2 LOCAL_COMPLETE | **W2** | `before_after` |
| G5-13 | Actual vs target | W2 LOCAL_COMPLETE | **W2** | `actual_vs_target` |
| G5-14 | Division by zero and missing periods | W1+W2 LOCAL_COMPLETE | **W1/W2** | Missing periods + zero-denom |
| G5-15 | Forecasting | MISSING → W3F local | **G5-W3F** | `naive_forecast` / `seasonal_naive_forecast` + backtest |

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

## G5-W3 deliverables

- `rolling_metrics`, `moving_average` (observation windows; trailing = no future leakage)
- `detect_trend` (OLS slope; descriptive)
- `temporal_anomaly_candidates` (z-score flags; never removes rows)
- `seasonality_indicators` (explicit lag correlation; min cycles)

G5-15: specification only — `docs/cto/G5_W3F_FORECASTING_SPEC.md`. Next: **G5-W3F** or **G5-W4** per CTO.

## G5-W3F deliverables

- `forecast` / `naive_forecast` / `seasonal_naive_forecast`
- `backtest_forecast` (reuses forecast; MAE/RMSE; MAPE undefined at zero actuals)
- `ForecastResult` / `BacktestResult` with limitations metadata
- Evidence: `docs/evidence/G5_W3F_FORECASTING_REPORT.md`

Next authorized wave after W3F review: **G5-W4** (G5-10/11 + facade/CLI/integration).

## G5-W4 deliverables

- `compare_datasets` (G5-10), `compare_segments` (G5-11)
- Facade delegation for G5 surfaces; CLI remains Python-only for G5 analytics
- Forecasting calendar-continuity gate; audit schema 1.6 unchanged
- Evidence: `docs/evidence/G5_W4_INTEGRATION_CLOSURE_REPORT.md`

## G5 final certification (CTO-019)

- Mandatory backtest resource gate sealed on `1f3e0d7`
- Fast-forward merge to main; main CI 46630332509 **10/10**
- Promoted G5-01…G5-15 → VERIFIED_COMPLETE (15)
- Seal: `docs/evidence/G5_FINAL_CERTIFICATION_SEAL.md`
- Next: **G7-W2** after explicit CTO GO
