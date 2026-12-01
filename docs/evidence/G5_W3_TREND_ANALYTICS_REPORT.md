# G5-W3 Trend Analytics Report

```text
WAVE                         = G5-W3
BRANCH                       = g5-w3-trend-analytics
CERTIFIED_STARTING_MAIN      = 4bc67364479e050cba141c57c9d0c39a1dbd4ff0
G5_W2_VERIFIED_SHA           = 6770aba76fc2566881cd5c356768c0575e9c5d22
STARTING_BRANCH_SHA          = e991fe0d26b1214c24ae37f33ea7f85f0f69f945
POST_CI_DIFF_CLASSIFICATION  = 6770aba→e991fe0 documentation-only (W2 CI seal)
MAIN_MERGED                  = NO
CAPABILITIES_PROMOTED        = 0
G5_15_IMPLEMENTED            = NO
```

## Implemented IDs (local, uncertified)

| ID | API | Semantics |
|---|---|---|
| G5-04 | `rolling_metrics` | Observation windows; trailing default |
| G5-05 | `moving_average` | Rolling mean wrapper |
| G5-07 | `detect_trend` | OLS slope; up/down/flat/insufficient |
| G5-08 | `temporal_anomaly_candidates` | Group z-score flags; no deletion |
| G5-09 | `seasonality_indicators` | Explicit lag correlation; min cycles |

## Reuse

- G3: fingerprints; aggregation via prior W1 path in e2e
- G4: `StatisticsEngine` for anomaly mean/std
- G5: `TemporalLimits` (+ `max_window`), period aggregate/compare in scenarios

## Gates (local)

Rolling / trend / anomaly / seasonality / group isolation / future-leakage (trailing) / numeric / privacy (structured to_dict) / resource / immutability / determinism — PASS in unit suite.

## Tests

Focused + regression: **320 passed / 0 failed / 0 skipped**
(trends W1+W2+W3, transform W5, SchemaContract, statistics engine, architecture).

## Performance (local — not SLA)

```text
n=1_000     roll~0.01s  trend~0.01s  anom~0.01s
n=100_000   roll~0.04s  trend~0.03s  anom~0.16s
```

## G5-15

Spec: `docs/cto/G5_W3F_FORECASTING_SPEC.md`. Methods: naive + seasonal-naive. Mini-wave ready for CTO GO. Not implemented in W3.

## Remaining after W3

- G5-10, G5-11 (W4)
- G5-15 (W3F)
- No promotion / no main merge
