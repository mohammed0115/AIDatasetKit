# G11 Forecast / Backtest Performance Report (W3)

```text
DOCUMENT            = G11_FORECAST_PERFORMANCE_REPORT
WAVE                = G11-W3
RESIDUAL            = PERF-G5-001 (walk-forward backtest cost grew with history length)
CAPABILITY_IDS      = G11-02 (timings), G11-21 (regression guard); G5 forecasting itself is
                      certified and was not reopened -- only regression-verified
AUTHORITY           = CTO-029, CTO-030, CTO-030-A
CODE                = aidatasetkit/trends/forecast.py (8bdd687, e4f776a)
ALGORITHMS_CHANGED  = NO (naive and seasonal_naive unchanged)
DEFAULT_LIMITS      = UNCHANGED (TemporalLimits defaults; benchmarks use them)
EQUIVALENCE         = 4,680 old-vs-new comparisons, 0 mismatches (results and errors)
```

## The residual

`backtest_forecast` walks forward over origins; at each origin it called
`forecast()` on the whole frame with `train_cutoff` = that origin. Every call
re-sorted, re-validated and re-fingerprinted the whole history and checked
calendar continuity one timestamp at a time in Python. With a fixed number of
origins the cost therefore grew linearly with the history length, with a large
Python constant: on certified main a 1k-row, ~200-origin walk-forward took
about 9 s (table below).

## The change

The series is prepared and validated **once**. When the order column is
numeric or datetime, has no missing values, and is strictly increasing and
unique (`_prefix_walk_supported`), "rows with timestamp ≤ cutoff" is exactly
positions `0..origin`. Each origin then:

1. runs the same request checks `forecast()` runs (`_check_forecast_request`);
2. trains on `values[: origin + 1]` — the prefix, never a later row — with the
   same prediction function `forecast()` uses (`_baseline_predictions`);
3. builds the forecast timestamps with the same `_future_stamps`.

The calendar-continuity check runs once, vectorised, and reports the first
gap; an origin at or after the gap raises the same `ValidationError` the
per-origin check raised. Anything else — an object/string order column,
missing or repeated stamps, a stamp the calendar cannot read — takes the
original general path (one `forecast()` per origin), so errors are raised at
the same origin with the same message.

What is gone: the repeated preparation, the per-stamp Python calendar loop per
origin, and a per-origin input fingerprint that backtesting never read.
What is unchanged: the algorithms, train/test separation (strict prefix:
no future data reaches a training slice), horizon handling, missing-target
policy, MAE/RMSE/MAPE, the result schema, default `TemporalLimits`
(`max_backtest_origins`, `max_backtest_evaluations`), and the refusal of an
oversized walk-forward before any work.

## Numerical equivalence

| Check | Scope | Result |
|---|---|---|
| `scripts/g11_forecast_equivalence.py` (certified `forecast.py` from 922cb648, blob `c8426157`, vs the candidate, blob `0a0947d0`) | 15 frame shapes × 3 lengths of 5/30/120 rows = 45 frames (day/week/month/quarter/year calendars, integer and float order columns, shuffled rows, a gap, missing targets, UTC stamps, non-midnight stamps, `YYYY-MM` strings, NaT) × naive / seasonal_naive / invalid method × horizon 1/3/8 × step 1/4 × missing_target raise/drop × min_train default/20, = 3,240 backtests, plus 1,440 `forecast()` calls at a mid cutoff | **4,680 comparisons, 0 mismatches.** Results compared exactly (`to_dict()` and the frame, dtypes included); errors compared by type and message; any warning is an error. The frames exercise success and both error paths (a naive probe over the 45 frames: 33 succeed, 9 `ValidationError`, 3 `DateParseError`). Artifact: `artifacts/g11_forecast_equivalence.txt` |
| `test_g11_forecast_performance.py::test_prefix_walk_equals_general_path` | 16 frame shapes × 3 methods × horizon 1/5 × step 1/4 × raise/drop: prefix walk vs general path in the same build | 384 tests pass; exact `assert_frame_equal(check_exact=True)` |
| `test_vectorised_calendar_check_equals_per_stamp` | 5 frequencies × 3 week anchors × 25 random series (non-midnight stamps, random gaps) | 15 tests pass |
| `test_single_forecast_unchanged_for_long_history` | single `forecast()` on 3,000 days | pass |
| Scenario M journey digest | the journey's backtest result on certified main and on the candidate | identical digests at 1k and 10k (W1 harness) |

The equivalence script was run on the final forecasting code (the file has
not changed since e4f776a), Python 3.12.16, pandas 3.0.5, numpy 2.5.2. The
unit tests also run on every CI cell (Python 3.11–3.14, pandas 2.1.4–3.0.x,
Windows/Linux/macOS).

## Regression guard (G11-21, Scenario L)

`test_per_origin_python_work_does_not_grow_with_history` counts Python
function calls (not seconds, so runner speed cannot make it flaky) for the
same 40-origin walk-forward over 500 and 2,000 days. Growth must stay below
25 %; the candidate measures about 2 %.
`test_guard_detects_the_old_per_origin_behaviour` reinstates per-origin
preparation and the per-stamp calendar check and asserts that the same metric
then exceeds 100 % — the guard is shown to fail on the defect it protects
against.

<!-- RESULTS -->

## PERF-G5-001 disposition

<!-- DISPOSITION -->
