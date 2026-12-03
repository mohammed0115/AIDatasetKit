# R2-B remediation report: time-series correctness

- **Branch:** `r2b-timeseries`, base `87b382c` (R1 candidate). Worktree `/home/mohammed/AIDatasetKit-r2b`.
- **Commits:** `5441592` (failing tests) → `c7b204f` (forecast) → `7cd79bf` (signals) → `5282564` (test fixture, floor stack) → `77f7044` (compare, rolling) → `8544b13` (types doc) → `bb6fa51` (Period columns, type-clean). An evidence commit follows.
- **Toolchain:** CPython 3.12, pandas 3.0.5, numpy 2.5.2, scipy 1.18.0 (`~/.venvs/aidk-r1`). Floor-stack spot check: pandas 2.1.4, numpy 1.26.4, scipy 1.11.4 (`~/.cache/aidk-r1c-min`, used read-only).
- **Files changed:** `aidatasetkit/trends/{forecast,signals,compare,rolling,types}.py`, new `tests/unit/test_r2b_{forecast,signals,compare,categorical_groups,period_spec}.py`. No existing test file, golden output, schema, exception class or facade signature was changed.
- **No new P0 and no new release-blocking issue was found.**

## 1. Findings: root cause and fix

| ID | Sev | Root cause | Fix (file:function) | Status |
|---|---|---|---|---|
| NEW-CAP-002 | P1 | `_training_slice` caught `TypeError` and compared `series.astype(str) <= str(cutoff)`. The leakage guard ran only when `_comparable()` was true. | `forecast.py:_coerce_cutoff` (new) converts the cutoff to the column's own type: a number for a numeric column; a `pd.Timestamp` with the same tz-awareness for a datetime column; a `Period` of the column's frequency for a period column; a `str` for text labels. Any other cutoff raises `ValidationError` ("train_cutoff … cannot be compared …"). The string fallback and `_comparable` are gone, and the leakage guard is unconditional (`_training_slice`). | Fixed |
| NUM-003 | P1 | `detect_trend` filtered to finite values, then regressed on `np.arange(len)`. Seasonality took the lag on the compacted array. | `signals.py:detect_trend`, `_time_axis_kind`, `_time_axis`, `_time_unit`, `_trend_from_values`. The slope is now taken against the real time axis: order values for a numeric column (per order unit), elapsed days for a datetime column, naive or tz-aware (per day), and ordinals for a Period column (per period). A missing value keeps its position, and so does an absent row. Any other `order_by` (text, bool) uses the row position in the sorted, unfiltered group and adds the warning `trend_time_axis_row_position`. `seasonality_indicators` drops lag pairs pairwise, as pandas `corr(shift(m))` does, and warns `irregular_order_spacing_lag_is_positional` when the spacing of a numeric, datetime or period axis is irregular. Both report `missing_observations_in_series:<k>`. | Fixed |
| NUM-005 | P1 | `period_over_period` joined with `duplicate_keys="allow"`, so duplicate (period, group) keys were cross-joined. | `compare.py:period_over_period` normalises each label to its period, then refuses duplicate (period, *groups) keys with `ValidationError`. The message says to aggregate first or to pass the missing `group_by`. | Fixed |
| NUM-008 | P1 | `sum(min_count=1)` turned a side with one missing row into a partial sum, and that partial sum was reported as a valid change. | `compare.py:_side_totals` (new) is used by `compare_periods`, by `before_after` and by grouped `actual_vs_target`. A total with any missing input is NaN, so the change is `undefined_missing_*`. The result adds the warning `partial_coverage_missing_values:<k>` and the metric `missing_value_rows`. | Fixed |
| NUM-002 | P2 | `np.allclose(values, values[0])` labelled series whose spread was below 1e-5 of their level as constant. | `signals.py:_trend_from_values`: a series is constant only when `np.ptp(values) == 0`. Flatness is left to `flat_epsilon`. | Fixed |
| NUM-004 | P2 | The backtest matched actuals by `ordered[order_by] == ts`, with `ts` a period label. | `forecast.py:backtest_forecast` with `_period_labels` (new): when a frequency is declared, actuals are matched by the period label of each stamp. This is the label `_future_stamps` emits. Two rows in one forecast period raise `ValidationError`. | Fixed |
| NUM-010 / TD-MYPY-005 | P2 | The guard used `pd.notna`, which is True for inf, and the results were never checked. | `compare.py:_compute_pair`: an inf or NaN input gives `undefined_nonfinite` with no numbers. An absolute change that overflows makes both statuses `undefined_nonfinite`. A percentage change that overflows alone makes only the percentage `undefined_nonfinite`. A missing-side result never carries inf. | Fixed; 12 mypy errors removed |
| NUM-012 | P2 | Each z-score includes the point itself, so max\|z\| = (n−1)/√n is below 3 for n ≤ 10. | `signals.py:temporal_anomaly_candidates`: when (n−1)/√n < threshold the group is `insufficient_data`. Its scores are kept. The result adds the warning `threshold_unreachable_for_group_size` and the metric `threshold_unreachable_groups`. | Fixed |
| NUM-013 | P3 | Convention: `week_anchor` is the last day of the week (`W-<DAY>`). It was undocumented. | `types.py:PeriodSpec` docstring states the convention, gives the Mon 2024-01-01 and Sun 2024-01-07 example, and says `week_anchor="SUN"` gives ISO weeks. | Fixed (documentation) |
| NUM-023 | P3 | `float(...)` accepted `"100"`, `b"100"` and `True`. | `compare.py:_as_number` (new): text, bytes and booleans raise `ValidationError`, while `numbers.Real` and `Decimal` are accepted. `_require_numeric_values` (new) applies the same rule to value columns in `period_over_period`, `compare_periods` and `actual_vs_target`. | Fixed |
| NEW-CAP-003 (R2-B sites) | P2 | `groupby(..., dropna=False)` without `observed=True` creates phantom categorical groups on pandas 2.x. | `observed=True` is now passed at `signals.py` (3 sites), `compare.py` (now via `_side_totals`, 2 calls) and `rolling.py:145`. | Fixed in R2-B files. Other owners' sites remain open (§7). |

**Applies to all signals:** a group holding ±inf is `undefined_nonfinite`. This is the new constant `signals.STATUS_UNDEFINED_NONFINITE`, the same string as in compare.py. Such a group reports `nonfinite_values_in_series:<k>` and is never `valid`. A degenerate time axis (zero variance) gives `insufficient_data` with `degenerate_time_axis_zero_variance`.

## 2. Tests added: baseline FAIL → after PASS

There are 85 new tests in 5 files. On the untouched baseline (exported `87b382c`, pandas 3.0.5), **60 fail and 25 pass**. All 85 pass after the fixes, on pandas 3.0.5 and on 2.1.4. The 25 that pass on the baseline are deliberate controls ("unchanged" fixtures: n = 11, MS and plain-daily backtests, valid numeric cutoffs, unique keys, fully observed frames). Two of them are categorical behaviour checks, which pass on pandas 3 and fail on 2.1.4.

| File | Tests | Baseline fail | Findings |
|---|---|---|---|
| test_r2b_forecast.py | 27 | 15 | NEW-CAP-002, NUM-004 (ME, W-MON, W-SUN, D@noon → 11 valid, MAE = 20/11 to 1e-12) |
| test_r2b_signals.py | 23 | 20 | NUM-003 (slope = `linregress` on real time values, rtol 1e-9; seasonality = pandas pairwise corr, rtol 1e-12), NUM-002, NUM-012, inf |
| test_r2b_compare.py | 24 | 21 | NUM-005, NUM-008, NUM-010, NUM-023 |
| test_r2b_categorical_groups.py | 7 | 3 on pandas 3; 5 on 2.1.4 | NEW-CAP-003 (AST check that every `groupby` passes `observed=True`; FutureWarning treated as an error) |
| test_r2b_period_spec.py | 4 | 1 | NUM-013 |

Evidence files:
- `R2_B/baseline_failures.out`: first run, 79 tests, 57 failed.
- `R2_B/baseline_failures_final_tests.out`: final 85 tests against the baseline, 60 failed.
- `R2_B/baseline_failures_addendum.out`: 15 failed.
- `R2_B/baseline_failures_pandas214_categorical.out`: 5 failed on 2.1.4.

One fixture changed after the first baseline run. The month-end dates are now built as `MS + MonthEnd(0)` instead of `freq="ME"`, which does not exist on pandas 2.1.4. The dates are identical.

**Regression after the fixes** (`R2_B/tests_after.out`): **1120 passed, 0 skipped, 0 failed**. The run covered:
- the 5 new files;
- every test file that imports trends: trends_w1/w2/w3/w3f/w4, g11_forecast_performance, g11_quality_gates, g11_timeout, g12_w2/w3/w4, g7_w3_cross_dataset, r1b_privacy_truth, r1c_null_group_keys, api_guide;
- integration/test_facade, test_architecture_boundaries, test_training_and_comparison and test_end_to_end_examples;
- golden_fixtures and schema_contract.

On pandas 2.1.4, the new files, trends_w1–w4 and g12_w2 give **160 passed** (`R2_B/tests_after_pandas214.out`).

**Lint and types:**
- ruff: clean (`R2_B/ruff.out`).
- mypy ratchet: **90 errors against a baseline of 102**. There are 0 new errors and 12 removed, all in `trends/compare.py` (TD-MYPY-005). The script exits 1 only because the baseline shrank, which needs `--update` by the integrator (`R2_B/mypy_ratchet.out`).

## 3. Audit probes: before → after (`R2_B/probes/*.after.out`)

Most probes were run unchanged from `docs/audit/...` with `ulimit -v 1500000` and `timeout 120`.

The `numeric_other` probes hard-code `sys.path.insert(0, ".../AIDatasetKit-review")`. They were run through `R2_B/probes/run_probe.py`, which ignores inserts of other checkouts. Each output records `aidatasetkit imported from: …/AIDatasetKit-r2b/…`.

| Probe | Before (frozen) | After |
|---|---|---|
| v03_num002 | 1e9+100k and 1e-9·k: `constant_series`, 0.0 | `valid` `up`, 100.0 and 1e-09 (= linregress); constant input stays `constant_series` |
| v04_num003 | slope 1.6, seasonality 0.5926, both `valid`, no warning | slope 1.0; seasonality 0.9999999999999999 (= pandas); warnings `missing_observations_in_series:3` and `:1`. The date-gap case gives 0.03291376749/day = linregress on days (companion probe) |
| v05_num004 | ME, W-MON, W-SUN, D@noon: 0/11 valid | all 6 layouts: 11/11 valid, MAE 1.8181818181818181 |
| v06_num005 | 12 rows from 6; +10900% `valid` | both frames raise `ValidationError` (the frozen script stops at the first one). The companion probe shows the grouped control unchanged: N +10%, S +100% |
| v09_num008 | −50.0 `valid`, no warning | `undefined_missing_comparison`, `partial_coverage_missing_values:1` (compare_periods and actual_vs_target) |
| a1 NUM-010 | (inf,5), (inf,inf), (5,inf) `valid` | all `undefined_nonfinite`, with no numbers |
| a1 NUM-012 | n = 8–10: 0 candidates, `valid` | n = 8–10: `insufficient_data` + `threshold_unreachable_for_group_size`; n = 11, 12 unchanged (1 candidate, `valid`) |
| a1 NUM-013 | undocumented | docstring printed by the probe states the convention; SUN = ISO weeks (3/5) |
| a3 NUM-023 | '100' → 10 `valid` | `ValidationError` for str and bytes |
| b1 nan/inf | detect_trend silently dropped inf | `undefined_nonfinite` |
| nc002 | '9': 20 rows, `valid`; tz-naive: 5 rows | 9, 9.0, int64(9): 9 rows, forecast 9.0. '9' → `ValidationError`. tz-aware same instant: 6 rows. tz-naive Timestamp or text → `ValidationError` (companion probe) |
| nc003 (pandas 2.1.4) | phantom W rows | R2-B functions have none (test file above). `group_aggregate` and `aggregate_by_period` still show W (not R2-B files, §7) |
| d1_positive | PV-01..27 MATCH | PV-01..27 MATCH, identical to frozen. PV-20/21/22 (forecast) MATCH |
| PV-30 (R2-B part) | MATCH | `r2b_determinism.py`: identical sha256 for trend, seasonality, anomaly, compare, PoP and backtest under PYTHONHASHSEED 0 and 12345 → MATCH |

PV-28 and PV-29 (facade train leakage) are not in R2-B modules and were not re-run. `d2_leakage_determinism.py` cannot be redirected to this worktree, because its child runs with `-I` and a fixed review path.

## 4. Compatibility changes (proposed CHANGELOG)

### Changed
- **`detect_trend`:**
  - `trend_magnitude` is now the OLS slope against the real time axis:
    - per order unit for a numeric `order_by`;
    - **per day** for a datetime `order_by`;
    - per period for a `Period` `order_by`.
  - Previously it was per observation, so magnitudes for datetime-ordered data and for numeric orders with non-unit spacing change.
  - Text order labels (for example `aggregate_by_period` output) keep a per-row slope and add the warning `trend_time_axis_row_position`.
  - New parameters `time_axis` and `time_unit`, new metrics `missing_observations` and `nonfinite_values`.
  - The assumption `ols_slope_on_observation_index` is replaced by `ols_slope_on_order_by_time_axis` or `ols_slope_on_row_position_order_by_not_temporal`, plus `missing_values_excluded_positions_kept`.
- **`detect_trend`:** a series is `constant_series` only when all its values are exactly equal. Near-constant series with a large offset or a tiny scale now get their real slope.
- **`seasonality_indicators`:** missing values keep their position and lag pairs are dropped pairwise, so strength changes when NaN is present. New warnings `missing_observations_in_series:<k>` and `irregular_order_spacing_lag_is_positional`.
- **`temporal_anomaly_candidates`:**
  - Groups whose size makes the threshold unreachable ((n−1)/√n < threshold; with the defaults, 8–10 finite values) are `insufficient_data` with `threshold_unreachable_for_group_size`.
  - A group holding ±inf is `undefined_nonfinite` with no candidates. Previously inf rows were flagged with an inf score.
- **Signals:** a group holding ±inf is `undefined_nonfinite` (new status constant `STATUS_UNDEFINED_NONFINITE` in `trends.signals`).
- **`forecast` / `naive_forecast` / `seasonal_naive_forecast`:** `train_cutoff` must have the order column's type. A text cutoff on a numeric order, a tz-naive cutoff on tz-aware stamps (or the reverse), a non-text cutoff on text labels, and a bool, None or NaN cutoff all raise `ValidationError`. There is no string fallback.
- **`backtest_forecast`:** with `frequency=` set, actuals are matched by calendar period. Month-end, weekly and intraday series now evaluate instead of returning `insufficient_valid_evaluation_points`.
- **`period_over_period`:** duplicate (period, group) keys, including labels that name the same period, raise `ValidationError` instead of being cross-joined.
- **`compare_periods` / `before_after` / grouped `actual_vs_target`:**
  - A side with a missing value in its rows is unknown: the change is `undefined_missing_*`, with the warning `partial_coverage_missing_values:<k>`.
  - New metric `missing_value_rows`, always present.
- **`percentage_change` / `absolute_change`:**
  - str, bytes and bool raise `ValidationError`.
  - inf, NaN and overflowing results are `undefined_nonfinite` with no number.
  - This also applies through `compare_segments` and `compare_datasets`, which call them.
- **Value columns:** text or bool value columns in `period_over_period`, `compare_periods` and `actual_vs_target` raise `ValidationError`. Bool columns were previously summed.
- **Categorical keys:** `observed=True` on every groupby in the trends signals, compare and rolling modules. Categorical group keys no longer produce empty phantom groups on pandas 2.x.

### Docs
- `PeriodSpec`: `week_anchor` is the last day of the week; use `SUN` for ISO weeks.

## 5. Proposed limitations (for docs/limitations.md)

- **Text order labels in `detect_trend`.** When `order_by` is neither numeric, datetime nor Period (for example `"2024-01"` period labels), the slope is per sorted row. A period that is absent from the rows cannot be seen; the result carries `trend_time_axis_row_position`. Convert labels to `Period` or datetime to make gaps count.
- **Positional lag in `seasonality_indicators`.** `seasonal_period` counts row positions; absent rows are not inserted. Irregular spacing is warned, not corrected. Complete the calendar first (for example `aggregate_by_period(missing_periods="complete")`).
- **Text in signal value columns.** `detect_trend`, `seasonality_indicators` and `temporal_anomaly_candidates` still coerce non-numeric values in the value column to missing. They are counted in `missing_observations_in_series`, not refused.
- **String cutoffs on text labels.** A `train_cutoff` on a text `order_by` is compared lexicographically, the same order the series is sorted in. Labels must sort chronologically as text (ISO `YYYY-MM…` does).

## 6. Severity reassessments

None. NEW-CAP-002 was reproduced on the baseline (`'9'` → 20 rows, `valid`) and is confirmed at P1, as proposed. The other findings were reproduced at their registered severity.

## 7. Not done, and coordination requests

- **NUM-025** is in the R2-B row of the master plan, but its source is `trends/aggregate.py`, which this task forbids me to touch. It is not addressed. Owner: the integrator, or whoever holds aggregate.py.
- **NEW-CAP-003 outside R2-B files is still open.** These sites are still open:
  - `transform/reshape.py:group_aggregate:193`, which `aggregate_by_period` reaches;
  - `segmentation/api.py:238`.

  The re-run of `nc003` on pandas 2.1.4 still shows the phantom W row from `group_aggregate` and `aggregate_by_period`. They belong to other owners.
- **No new exception classes, facade signature changes or schema changes.** Additions are optional keys inside existing `parameters`/`metrics`/`warnings` mappings and new status strings in frame columns.

## 8. New findings

1. **Process hazard (not a product defect): the audit probe `docs/audit/independent/evidence/numeric_other/d1_positive.py` overwrites `verified_positive.csv` in the frozen audit folder.** It writes PV-01..27 only and drops PV-28..30.
   - Running it, as the brief requires, modified the frozen file. I restored it with `git checkout`, so it is unchanged in this branch.
   - The regenerated copy is in `R2_B/probes/verified_positive.d1_regenerated.csv`; its PV-01..27 rows are byte-identical to the frozen file.
   - Anyone re-running d1 must restore the file afterwards.
2. **Probe portability (not a product defect).** Seven `numeric_other` probes hard-code `/home/mohammed/AIDatasetKit-review`. `d2_leakage_determinism.py` and `d3_det_child.py` cannot be redirected, because the child runs with `-I`. Without a guard, a re-run silently tests the review checkout instead of the candidate. `R2_B/probes/run_probe.py` is the workaround used here.

## 9. Capabilities (all mandatory criteria now satisfied?)

The criterion used for each capability: every basis finding in `CERTIFICATION_STATUS_REGISTER.csv` is fixed, with failing→passing independent tests and an after-probe, and every NaN/inf case is non-`valid`. All rows are still pending the integrator's full suite, 3-OS CI and the minimum-stack CI cell (§27/§28).

| Capability | Basis findings | Satisfied? | Why |
|---|---|---|---|
| G5-01 Period-over-period | NUM-005, NUM-008 (+NUM-013 doc, NEW-CAP-003) | **Yes** | Duplicates are refused, partial sides are undefined, and categorical keys are clean on 2.1.4. v06 and v09 probes pass. |
| G5-02 Absolute change | NUM-010 (+NUM-023) | **Yes** | inf, NaN and overflow give `undefined_nonfinite`; non-numbers are refused. a1, b1 and a3 probes pass. |
| G5-03 Percentage change | NUM-010 (+NUM-023) | **Yes** | Same as G5-02, plus a percentage overflow alone is undefined. |
| G5-07 Trend detection | NUM-003, NUM-002 | **Yes** | Slope = `linregress` on real time values (rtol 1e-9) for numeric, datetime (naive or tz-aware), Period, gaps and NaN; exact-constant rule; inf is undefined. The unit change for datetime order is a documented behaviour change; the text-label limitation is disclosed. |
| G5-08 Temporal anomaly candidates | NUM-012 | **Yes** | An unreachable threshold gives `insufficient_data` plus a warning, matching the scipy zscore bound; n = 11 unchanged; inf is undefined. |
| G5-09 Seasonality indicators | NUM-003 | **Yes** | Pairwise NaN handling equals pandas `corr(shift)` to 1e-12, with a missing-count warning (the audit's acceptance). The positional lag on absent rows is warned and disclosed, not corrected. |
| G5-12 Before vs after | NUM-008 | **Yes** | It goes through `compare_periods`; the partial side is undefined with a warning. |
| G5-13 Actual vs target | NUM-008 | **Yes** | The grouped partial actual or target is undefined with a warning. The ungrouped row-wise path was already correct. |
| G5-15 Forecasting | NEW-CAP-002, NUM-004 | **Yes** | Cutoff typing is strict (no leakage path is left, and the guard is unconditional); ME, weekly and intraday backtests give 11/11 and MAE = oracle; PV-20..22 still MATCH. |
