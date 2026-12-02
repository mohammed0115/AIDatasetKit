# G11 Forecast / Backtest Performance Report (W3)

```text
DOCUMENT = G11_FORECAST_PERFORMANCE_REPORT
WAVE     = G11-W3
RESIDUAL = PERF-G5-001
```

## Measurement

Bounded `backtest_forecast` cases in the unified suite (≤5k rows, capped
`max_backtest_origins` / `max_backtest_evaluations`, explicit `frequency="day"`).
Default TemporalLimits remain unchanged — defaults are not raised to improve benches.

## Optimization

No algorithm replacement. Existing naive / seasonal_naive paths preserved.
Chronology, train/test separation, horizon, MAE/RMSE/MAPE semantics unchanged.

## PERF-G5-001 disposition

**MITIGATED** with verified operating boundaries: default limits refuse
~4k-origin daily-class walk-forwards before execution (CTO-019). Large-history
wall-clock under explicitly raised limits remains a measured residual, not a
protection defect. Benchmark evidence records bounded raised-cap runs only.
