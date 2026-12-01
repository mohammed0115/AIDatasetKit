# G5-W3F Forecasting Mini-Wave Specification (CTO-016)

```text
DOCUMENT              = G5_W3F_FORECASTING_SPEC
STATUS                = IMPLEMENTED LOCALLY under CTO-017 (uncertified / not promoted)
CAPABILITY            = G5-15 Forecasting
DENOMINATOR            = remains in 232 (do not remove / do not silent OOS)
```

## Original requirement

Matrix row G5-15: **Forecasting**. Implementation note: not claimed; README states time series not supported. Audit priority P3. Roadmap historically parked forecasting outside G5 unless separately authorized — CTO-016 now approves a **limited** mini-wave in principle.

## Gap vs advanced forecasting

The register names “Forecasting” without mandating ARIMA/Prophet/DL. A **deterministic baseline forecast suite** can satisfy a minimal reading of G5-15 if acceptance criteria below are met and explicitly documented. If PO later requires probabilistic intervals or model selection, that is a **scope expansion**, not silent weakening.

## Proposed methods (no new dependencies)

1. **Naive** — forecast = last observed value at training cutoff.
2. **Seasonal naive** — forecast = value from the same seasonal lag (`seasonal_period`) when ≥ `min_cycles` complete cycles exist; else refuse with `insufficient_data`.
3. Optional only if required later: **drift** (last + average step) — not in default W3F unless CTO confirms.

Prefer NumPy/pandas only. **No** statsmodels/Prophet/tensorflow additions without justified approval.

## Acceptance criteria

| Topic | Contract |
|---|---|
| Horizon | Explicit integer `h >= 1`; emit exactly `h` future timestamps |
| Frequency | Explicit calendar frequency (reuse `PeriodSpec`) or observation step with declared semantics |
| Training history | Rows with `order_by <= train_cutoff` only |
| Future leakage | Forbidden — validation must fail tests that peek past cutoff |
| Missing periods | Explicit policy: refuse, or complete-nulls then refuse forecast if baseline missing |
| Min observations | Naive: ≥ 1 finite; Seasonal naive: `seasonal_period * min_cycles` |
| Seasonal period | **Caller-supplied**; never auto-invented |
| Outputs | `forecast_timestamp`, `forecast_value`, `method`, `status`, `train_cutoff` |
| Evaluation | Mandatory backtest helpers (below) — accuracy claims require OOS metrics |
| Intervals | **Not claimed** unless separately implemented and tested |
| Evidence | Fingerprints, parameters, warnings, limitations; no raw PII dumps |
| Resources | Reuse `TemporalLimits` (+ max_horizon) |

## Backtesting specification

- Walk-forward or fixed origin: for each origin `t` in approved set, train on history ≤ `t`, predict horizon 1..h, compare to actuals when available.
- Metrics: **MAE** required; RMSE optional; MAPE only when actual ≠ 0 (else undefined status, never fake 0%).
- Baselines: naive and seasonal-naive compared on the same folds.
- Report mean MAE per method; do not claim superiority without the numbers.

## Dependency requirements

- Existing: pandas, numpy, G5 period/aggregate utilities, G4 stats if needed for metrics.
- New packages: **none** for the proposed minimum.

## Mini-wave readiness

**READY FOR CTO GO** as G5-W3F after G5-W3 gate, provided implementation stays within this spec. Not started.
