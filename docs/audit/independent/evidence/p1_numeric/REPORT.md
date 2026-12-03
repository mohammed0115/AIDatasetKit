# P1 numeric claims: independent verification (CTO-036)

Runtime: frozen 14b4003. Oracles: scipy (`chi2_contingency`, `association`, `linregress`), numpy, pandas (`corr`, plain `groupby`/`merge`), sklearn `mean_absolute_error`, hand arithmetic. Scripts `v01..v11*.py`, outputs `*.py.out`, in this folder. Callers: the package has few internal consumers (`financial_trend` -> `aggregate_by_period`; `ScoringInputs.score` -> `deterministic_score`; `before_after` -> `compare_periods`; the facade delegates 1:1). G12 "reuse" is at the capability level, not by internal call, except those two. None of NUM-001..009 is disclosed in docs/limitations.md (only DEF-G12-001/002 are).

## DEF-G12-001 deterministic_score zero-fills missing / non-numeric
- Script: v01_def_g12_001.py. Source: `aidatasetkit/segmentation/api.py:deterministic_score` lines 402-404 (`pd.to_numeric(errors="coerce").fillna(0.0)`). Capabilities: G6-12; G12-05 via `ScoringInputs.score` (scoring_inputs.py:84).
- Expected (numpy NaN-propagating a+b): `[3, NaN, NaN, NaN]`. Actual: `[3, 2, 3, 2]`; the string "x" and None both silently count as 0; no warning, no flag. With a negative weight a missing value scores 0 > a known -5, so it outranks a known row.
- Downstream: facade `deterministic_score`; `ScoringInputs.score`. The G12-05 path is guarded (prepare_scoring_inputs refuses/excludes missing and non-numeric columns), and docs/limitations.md:196-200 plus decision D-045 disclose it with a workaround.
- Verdict: CONFIRMED (defect real), but REGRADED P2 because it is disclosed, triaged and mitigated on the supported path. Not release-blocking if limitations.md stays; becomes blocking only if the bare primitive is advertised as safe.
- Smallest fix: in `deterministic_score`, raise `ValidationError` on non-numeric dtype / NaN (or add `missing="refuse"|"zero"` default refuse), and add `missing_values_treated_as_zero:<n>` metric if zero is kept.
- Acceptance: `deterministic_score(DataFrame({"a":[1,nan]}),{"a":1})` raises ValidationError (default); with explicit `missing="zero"` returns `[1,0]` and the result records count 1.

## NUM-001 Cramér's V / chi² Yates on 2x2
- Script: v02_num001.py. Source: `aidatasetkit/statistics/association.py:chi_square_independence` line 73 and `cramers_v` line 78 (`chi2_contingency(table)` default `correction=True`). Capabilities: G4-07 (G12-03 per matrix; no internal call to cramers_v was found, only the facade/stats API and benchmark).
- Expected: Cramér's V = sqrt(chi2_uncorrected/(n*min(r-1,k-1))). Perfect 2x2 [[5,0],[0,5]]: 1.0 (scipy `association(method="cramer", correction=False)`). Table [[20,10],[12,18]]: 0.267261 (chi2 4.2857). Actual: 0.8 and 0.233854 (chi2 6.4 and 3.28125). 2x3 and 4x5 tables match scipy exactly, so only dof=1 is affected.
- Mathematical error vs convention: for V it is an error. Cramér's V is defined from the Pearson statistic; scipy and standard references use no continuity correction, so a perfect association must give 1.0. For the chi² test/p-value, Yates on 2x2 is a legitimate, widely used convention (R `chisq.test` default), but it is undisclosed here (assumptions/limitations never mention it; grep for "yates" finds no code or docs hit), so that part is only a disclosure gap (P2). The p-value goes 0.0114 (corrected) vs 0.00157 (uncorrected) for the perfect table.
- Downstream: `categorical_association` (V and chi2 shared), benchmark case. Effect-size labels downstream of V are understated on every binary x binary pair.
- Verdict: CONFIRMED (V part); chi2/p part = convention-undisclosed. P1 (silent wrong effect size on the most common table shape, dependence 1.0 reads 0.8). Release-blocking: YES (one-line fix).
- Fix: `cramers_v` uses `correction=False`; in `chi_square_independence` keep Yates but add `"yates_continuity_correction_applied"` to assumptions when dof==1 (or expose `correction` param).
- Acceptance: `cramers_v(np.array([[5,0],[0,5]]))==1.0` and `==scipy association(...)` to 1e-12 on 2x2/2x3/4x5; `[[20,10],[12,18]]` -> 0.26726.

## NUM-002 detect_trend constant check via np.allclose
- Scripts: v03_num002.py, v11_extra.py. Source: `aidatasetkit/trends/signals.py:_trend_from_values` line 493. Capabilities: G5-07 (G12-02/08 by reuse).
- Expected (`linregress`): 1e9+100*k -> slope 100.0 up; 1e-9*k -> slope 1e-9 up. Actual both `constant_series`, `flat`, magnitude 0.0. Threshold probe: relative spread 1e-4 -> valid; 1e-5, 1e-6, 1e-7 -> constant_series (np.allclose rtol 1e-5 + atol 1e-8). Exactly constant input correctly stays constant (ptp 0).
- Mitigating: status is the non-`valid` label `constant_series`, not `valid`, so it is not an unflagged wrong "valid"; but the label is false and magnitude 0.0 is fabricated. Needs large offset or tiny scale (spread under 1e-5 of level), less common than NUM-003/005.
- Verdict: CONFIRMED, REGRADED P2. Release-blocking: NO.
- Fix: `if np.ptp(values) == 0:` (or `np.all(values == values[0])`), leave flatness to `flat_epsilon`.
- Acceptance: both fixtures return `up` with magnitude == linregress slope to rtol 1e-9; `np.full(10,5.0)` still `constant_series`.

## NUM-003 NaN dropped then re-indexed (trend, seasonality)
- Script: v04_num003.py. Source: `signals.py:190-191` (detect_trend filter via `values[np.isfinite(values)]` before `_trend_from_values`, which uses `np.arange(len)` at 495), and seasonality `signals.py:400-428` (lag on compacted array). Capabilities: G5-07, G5-09.
- Expected: `[0,1,2,3,nan,nan,nan,7]` slope vs true positions = 1.0 (linregress on t[mask]); actual 1.6 labelled `valid`, warnings only `historical_trend_not_a_forecast`. Seasonality `tile([10,20,30,40],4)` with one NaN: expected 1.0 (pandas `corr(shift(4))`, pairwise-complete); actual 0.5926, status valid, no warning. A second probe (8 monthly dates, rows 3-5 NaN) gives 1.9 vs true 1.0.
- Note: the method is documented as `ols_slope_on_observation_index`, so an absent row is by design on the observation index; but a NaN-valued row still occupies its position and compressing it is not described anywhere. Seasonality has no such documentation.
- Verdict: CONFIRMED. P1 (NaN is the most common data defect; result is `valid`). Release-blocking: YES unless a `missing_observations_in_series:<k>` warning is added as the minimum accepted mitigation.
- Fix: x = positions of finite values in the unfiltered sorted group (`np.flatnonzero(mask)`); seasonality pairs (y_t, y_{t+m}) dropped pairwise; add warning.
- Acceptance: trend fixture slope 1.0 to 1e-12; seasonality fixture 1.0 to 1e-12; warning present when NaN present.

## NUM-004 backtest_forecast: month-end, weekly, intraday
- Script: v05_num004.py. Source: `trends/forecast.py:backtest_forecast` line 630 (`ordered[order_by] == ts`, ts is a period-label string from `_future_stamps` lines 863-866). Capability: G5-15.
- Expected (sklearn MAE on y[1:] vs y[:-1], my 12-point series): MAE 1.81818. Actual: MS monthly and plain-daily 11/11 valid with MAE 1.81818 and RMSE/MAPE consistent; month-end (ME), weekly (W-MON, W-SUN), daily-at-12:00 all 0/11 valid, metrics None, warning `insufficient_valid_evaluation_points`.
- Reclassification: no wrong number is emitted; the feature fails closed, with a misleading reason (data is sufficient). It is a correctness/usability gap for the most common calendars, not silent corruption.
- Verdict: CONFIRMED, REGRADED P2. Release-blocking: NO (but G5-15 "VERIFIED_COMPLETE" should carry a limitation until fixed).
- Fix: match actuals by period (`ordered[order_by].dt.to_period(freq).astype(str) == ts`), refuse two rows in one period.
- Acceptance: ME, W-MON and 12:00-daily fixtures return 11 valid evaluations and MAE 1.8181818 (sklearn) to 1e-12.

## NUM-005 period_over_period cross-joins duplicate (period, group) rows
- Script: v06_num005.py. Source: `trends/compare.py:period_over_period` ~184-199 and `_align` (duplicate keys allowed). Capability: G5-01.
- Expected: one row per key; frame 1 -> Feb vs Jan once (150 vs 60 = +150% if summed) or refusal; frame 2 without group_by -> refusal (with group_by N +10%, S +100%, which the library gets right). Actual: frame 1 yields 12 output rows from 6 input rows with nine "valid" changes 33.3% to 500%; frame 2 yields +10900% and -98% valid, warning only `groups_or_periods_missing_baseline`.
- Downstream: the docstring says nothing about uniqueness; `compare_segments`/cross-dataset compare not checked. Realistic trigger: forgetting group_by (frame 2) or passing raw transactions.
- Verdict: CONFIRMED. P1 (fabricated growth rates marked valid, n^2 row blow-up). Release-blocking: YES.
- Fix: `ValidationError` when `frame.duplicated([period_column,*groups]).any()` (message: aggregate first or pass group_by).
- Acceptance: both fixtures raise ValidationError; a unique-key frame is unchanged.

## NUM-006 sum on text concatenates
- Script: v07_num006.py. Source: `transform/reshape.py` group_aggregate (`grouped[col].agg("sum")`), reached from `aggregate_by_period`. Capabilities: G3-13, G5-06 (G7-09 uses the same engine).
- Expected: refusal, or 300.0 after explicit cast (float("100")+float("200")). Actual: `'100200'` for both object and string dtype, no warning, in `group_aggregate` and `aggregate_by_period`. Refinement: `mean`, `median`, `std` on text raise a builtin `TypeError` (loud but unwrapped, not ValidationError), so only `sum` (and likely min/max lexicographic, not tested) is silent.
- Verdict: CONFIRMED (narrowed to sum). P1 (silent money-looking nonsense; input of amounts as strings is common), release-blocking: YES, though the precondition (text-typed amounts) is user-side.
- Fix: require numeric non-bool dtype for sum/mean/median/std (ValidationError before aggregation).
- Acceptance: both calls raise ValidationError; a numeric column gives 300.0.

## NUM-007 cross_dataset_aggregate double-counts dimension-side measure
- Script: v08_num007.py. Source: `transform/cross_dataset.py:cross_dataset_aggregate` ~131-149 (no check that aggregation columns come from `fact_side`). Capability: G7-09.
- Expected (plain pandas at customer grain): credit N=1000, S=500; rev N=60, S=40. Actual: credit N=3000.0 (fan-out x3), rev correct, `warnings=()`.
- Mitigating: docstring states `fact_side` holds the measures and that facts should be on `right` "to avoid double-counting left attributes"; a dimension column passed as a measure contradicts that parameter contract. The capability matrix's "grain-safe" wording is therefore over-claimed (it refuses only many-to-many). The fan-out is only guarded by documentation.
- Verdict: PARTIALLY_CONFIRMED (defect reproduced; contract is documented but unenforced). Proposed P2. Release-blocking: NO if the "grain-safe" claim is toned down, else fix.
- Fix: refuse (ValidationError) additive fns on columns that originate from the non-fact side under one_to_many/many_to_one.
- Acceptance: the fixture raises; fact-side sums unchanged (N 60, S 40).

## NUM-008 compare_periods / before_after / actual_vs_target sum around missing
- Script: v09_num008.py. Source: `trends/compare.py` ~265-293, 411-418 (`sum(min_count=1)`). Capabilities: G5-01, G5-12, G5-13.
- Expected: observed 1 of 2 rows in the comparison period; the true change is unknown, so status undefined/incomplete or a coverage warning, not -50%. Actual for both fixtures: -50.0 `valid`, `warnings=()`, with assumption `missing_never_zero_coerced` still printed. Effectively NaN counted as 0.
- Mitigating: `before_after`/`compare_periods` accept caller-supplied `comparison_incomplete`/`baseline_incomplete` flags, but the library has the information itself and `financial_trend` implements the guard.
- Verdict: CONFIRMED. P1 (a missing record reads as a 50% decline; asserted invariant contradicted). Release-blocking: YES.
- Fix: count non-null vs rows per side; any shortfall -> `undefined_incomplete_*` status or `partial_coverage:<n>` warning.
- Acceptance: both fixtures give non-`valid` percentage status or the warning; fully observed frames unchanged.

## NUM-009 null group_by keys dropped silently (aggregate_by_period, financial_trend)
- Script: v10_num009.py. Source: `trends/aggregate.py:158-165` (`missing_groups="drop"` hard-coded; handler metric not surfaced). Capabilities: G5-06, G12-06.
- Expected: conservation of totals: revenue 1200 = N 200 + null-region 1000 (pandas `groupby(dropna=False)` gives `{N:200, NaN:1000}`), or a dropped-row count plus warning. Actual: `financial_trend` and `aggregate_by_period` both output N=200 only; `incomplete_periods=()`, aggregation warnings `()`, metrics carry no dropped-group count. 1000 of revenue vanishes; the period is not flagged incomplete although the module docstring promises that.
- Verdict: CONFIRMED. P1 (financial totals). Release-blocking: YES.
- Fix: surface `dropped_missing_group_rows` and a warning; in `financial_trend` mark the period `incomplete` or refuse; optionally a `missing_groups` parameter.
- Acceptance: the fixture yields warning plus metric `dropped_missing_group_rows=1` (or a null-region row); output total + dropped total = 1200.

## New findings
- None independently severe. Minor observation (not reproduced as separate defect): NUM-006 shows `mean/median/std` on text raise a builtin `TypeError` rather than the library's `ValidationError` (v07_num006.py.out); consistent with the P2 TD-MYPY-style error-type leakage, reported here only as a note.
