# Remaining numerical and scientific checks: independent verification (CTO-036, domain numeric_other)

**Independence disclosure.** This review was carried out by Claude, the same model family as the implementer and the internal auditor. It is a second reading that re-executes the checks with its own fixtures and external oracles. It is not independent of the implementer's model family.

- **Runtime:** `aidatasetkit/` in /home/mohammed/AIDatasetKit-review at 3460fa0, which is runtime-identical to the frozen 14b4003 (the integrator checks that equivalence). Python is the review-venv: CPython 3.12 with numpy, pandas, scipy and sklearn.
- **Oracles:** scipy.stats, numpy, sklearn, plain pandas primitives (`groupby`, `merge`, `to_period`, `sum(min_count=1)`), `fractions.Fraction`, `math.fsum` and hand formulas. No expected value comes from the library.
- **How scripts ran:** each one as `$PY -I <name>.py > <name>.out 2>&1`, under `ulimit -v` (2–3 GB) and `timeout`.
- **Scope:** DEF-G12-002, DEF-G12-003, NUM-010 to NUM-029, TD-MYPY-005, the §9 topics that P1 did not settle, and the §13 positive evidence.
  - NUM-001 to NUM-009 and DEF-G12-001 are covered in ../p1_numeric/REPORT.md and were not redone. Nothing here contradicts them.
  - NEW-NUMOTHER-001 has the same root cause as NUM-009, but in a different function.

## Scripts (all in this folder)

| Script | Purpose | State after this session |
|---|---|---|
| a1_stats_trends.py | NUM-010 to NUM-015 | Re-run. The numbers are identical. The earlier .out lacked stderr; the new one also shows scipy's precision-loss warnings. |
| a2_def_g12_002.py | DEF-G12-002 on every path | The earlier run crashed at P5 (it read `.frame` on a FinancialTrendResult). Fixed to `.table`, and a rolling check and a `sum(min_count=1)` oracle were added. |
| a3_num016_029.py | NUM-016 to NUM-023 | Re-run. Identical apart from a RuntimeWarning on stderr. |
| a4_num024_029.py | NUM-024 to NUM-029 | Re-run. Identical. |
| b1_nan_inf.py | NaN/inf handling across the statistics API | Re-run. Identical. |
| b2_weighted_scoring.py | Weighted metrics, scoring, determinism | The earlier run failed with a SyntaxError (U+2212 minus sign) and misused `.table`. Both are fixed and the script was re-run. |
| c1_topics.py | Intraday, month-end, weekly and timezone handling; missing periods outside the backtest; revenue/cost/margin against Fraction; fact-table grain; DEF-G12-003; degenerate tests | New. |
| c2_new_candidates.py | NEW-NUMOTHER-001 to NEW-NUMOTHER-003 | New. |
| d1_positive.py | 27 reference checks re-executed; writes verified_positive.csv | New. |
| d2_leakage_determinism.py (with d3_det_child.py) | Preprocessing fitted on train rows only; perturbation test; byte-for-byte determinism across 2 processes | New. |

## Verdict counts

There are 23 IDs in scope. TD-MYPY-005 duplicates NUM-010 and is not counted again.

| Verdict | Count | IDs |
|---|---|---|
| CONFIRMED | 19 | |
| PARTIALLY_CONFIRMED | 2 | NUM-022, NUM-025 |
| REGRADED | 1 | NUM-013 |
| REFUTED | 0 | |
| NEEDS_MORE_EVIDENCE | 0 | |

New findings: 3. NEW-NUMOTHER-001 is P1, NEW-NUMOTHER-002 is P2 and NEW-NUMOTHER-003 is P3.

**Disclosure check.**
- docs/limitations.md (lines 196–209) discloses only DEF-G12-001, DEF-G12-002 and DEF-G12-003.
- None of NUM-010 to NUM-029 is disclosed there.
- For NUM-020 the documentation says the opposite of the behaviour: limitations.md:96 and `profiling/chunked.py:10` both claim that "sum, mean ... are exact".

---

## Findings

### DEF-G12-002: `sum` over a group with no observed values returns 0

- **Script:** a2_def_g12_002.py.
- **Source:** `transform/reshape.py:_pandas_agg:367-371` returns pandas `"sum"` without `min_count`.
  - It is reached from `group_aggregate` (`reshape.py:196`), `trends/aggregate.py:aggregate_by_period`, `pivot_operation` and `transform/cross_dataset.py:cross_dataset_aggregate:153`.
- **Expected:** NaN for the empty group. The oracle is pandas `groupby().sum(min_count=1)`, which gives `{a:1, b:NaN, c:3}`.
- **Actual:**
  - `group_aggregate` gives b = 0.0, with count 0 and mean NaN.
  - `aggregate_by_period` gives 0.0 for Jan and Mar, with `warnings=()`. Gap periods inserted by `missing_periods="complete"` read NaN, so "no rows" and "rows with no values" look different.
  - `pivot` with `sum` gives 0.0 for r1/x while an absent cell is NaN. `count` also gives 0.0 there.
  - `cross_dataset_aggregate` with a left join gives 0.0 for B (all facts NaN) and for the orphan E.
- **Verified not affected:**
  - `financial_trend` gives NaN revenue and margin with `incomplete=True`.
  - `rolling_metrics` gives a NaN sum for a window with no observed values, which equals pandas.
- **Capabilities:** G3-12, G3-13, G3-14, G5-06, G7-09.
- **Downstream impact:** any report that reads "0" as the total of a group that was never observed.
- **Verdict:** CONFIRMED. Proposed P2. Release-blocking: NO.
  - It is disclosed in limitations.md:203-206, but that text names only `group_aggregate` and `aggregate_by_period`.
  - The pivot and cross-dataset paths are undisclosed. Either widen the disclosure or fix the defect.
- **Smallest fix:** change `sum` to `lambda s: s.sum(min_count=1)` in `_pandas_agg`, or add a named `sum_strict` and make it the default.
- **Acceptance:** on all four paths, the a2 fixtures give NaN for every all-missing cell or group. Partially observed groups are unchanged.

### DEF-G12-003: `to_dict()` serialises evidence only, with no result values

- **Script:** c1_topics.py, section C8.
- **Source:** `trends/segment_compare.py:SegmentComparisonResult.to_dict:50`. The mitigation is `evidence/agent_context.py:result_payload:77`.
- **Expected:** the values a = 2.0 and b = 20.0 (numpy means).
- **Actual:** the JSON from `to_dict()` contains no `a_value` and no 2.0. `result_payload` returns `a_value=2.0` and `b_value=20.0`, which match the oracle.
- **Capabilities:** G5-11, G12-10.
- **Verdict:** CONFIRMED, and mitigated as claimed. P3. Release-blocking: NO.
  - NEW-NUMOTHER-003 describes a flaw in how the mitigation counts non-finite values.
- **Acceptance:** `result_payload(res)["results"]` equals the frame values. This already holds.

### NUM-010 (= TD-MYPY-005): infinite inputs give `valid` NaN/±inf changes

- **Scripts:** a1 (NUM-010 block) and b1.
- **Source:** `trends/compare.py:_compute_pair:486-499`. The guard uses `pd.notna`, which is True for inf.
- **Expected:** `undefined_nonfinite`, which is already in the module's own status vocabulary.
- **Actual:**
  - `(inf, 5)` gives a NaN percentage change and a −inf absolute change, both `valid`.
  - `(inf, inf)` gives NaN, `valid`.
  - `(5, inf)` gives inf, `valid`.
  - New: finite inputs can overflow. `absolute_change(1e308, -1e308)` gives −inf, `valid`.
- **Capabilities:** G5-02, G5-03, G5-14, and G5-10/11/13 through `_compute_pair`.
- **Downstream impact:** non-finite values marked `valid` break strict JSON.
- **Verdict:** CONFIRMED. P2. Release-blocking: NO.
- **Fix:** check `math.isfinite` on both inputs and on the result.
- **Acceptance:** all four calls give `undefined_nonfinite`, and no `valid` row holds a non-finite value.
- TD-MYPY-005 is the same defect, found through mypy: `duplicate_of=NUM-010`.

### NUM-011: degenerate t-test and Mann–Whitney return `status="ok"`

- **Script:** a1.
- **Source:** `statistics/comparison.py:ttest_independent:63-74` and `mann_whitney_u:104-127`.
- **Expected:** `undefined`. Mathematically the Welch t is undefined when the standard error is 0. The arithmetic itself is not wrong; the status label is.
- **Actual:** the library passes scipy's `ttest_ind` and `mannwhitneyu` results through unchanged.

  | Case | Library | Matches scipy |
  |---|---|---|
  | Two different constants | t = −inf, p = 0.0, `ok` | yes |
  | Two identical constants | t = NaN, p = NaN, `ok` | yes |
  | Mann–Whitney, all values tied | U = 4.5, p = NaN, `ok` | yes |

- **Also checked:**
  - One constant sample against a varying one gives a finite, correct Welch result that equals scipy.
  - Mann–Whitney with n = 1 per sample gives p = 1.0, which equals scipy and is the exact value.
- **Capabilities:** G4-09, G12-03.
- **Verdict:** CONFIRMED. P2. Release-blocking: NO.
- **Fix:** return `undefined` when the statistic or the p-value is not finite.
- **Acceptance:** the three degenerate fixtures return `undefined`.

### NUM-012: z-score anomaly detection cannot flag anything for n ≤ 10, yet reports `valid`

- **Script:** a1.
- **Source:** `trends/signals.py:temporal_anomaly_candidates:254-318`. The threshold is 3.0, `min_observations` is 8, and each z-score includes the point itself.
- **Expected:** the largest reachable |z| is (n−1)/√n. That is 2.4749, 2.6667 and 2.8460 for n = 8, 9 and 10, by hand and by `scipy.stats.zscore(ddof=1)`, which gives the same maximum |z|.
- **Actual:**
  - A single spike of 1000 gives 0 candidates and status `valid`.
  - The only warning is the generic `anomaly_candidate_not_automatic_error`.
  - At n = 11 the spike gives 1 candidate.
- **Capability:** G5-08.
- **Verdict:** CONFIRMED. P2. Release-blocking: NO.
- **Fix:** warn `threshold_unreachable_for_group_size` when (n−1)/√n < threshold.
- **Acceptance:** n = 8 to 10 produce the warning, and n = 11 is unchanged.

### NUM-013: the weekly default `MON` means weeks that end on Monday

- **Scripts:** a1, and c1 section C3, which also checks a year boundary.
- **Source:** `trends/types.py:PeriodSpec:116,137`, which builds `W-{anchor}`.
- **Expected:** ISO weeks (`isocalendar`). Week W01 holds Jan 1, 2 and 7 and sums to 3; W02 sums to 5.
- **Actual:** `2023-12-26/2024-01-01` sums to 1 and `2024-01-02/2024-01-08` sums to 7. Every weekly total is shifted by one day.
- **Error or convention:** this is a convention, not a mathematical error.
  - The output labels show the exact date ranges, so the result is self-describing.
  - The parameter name suggests "the week starts on Monday", and the docstring does not say otherwise.
- **Capabilities:** G5-06, G5-01, G5-15.
- **Verdict:** REGRADED from P2 to P3. Release-blocking: NO.
- **Fix:** document that `week_anchor` is the last day of the week (pandas `W-<DAY>`), or map MON to `W-SUN`.
- **Acceptance:** the docstring states the meaning, and a fixture pins Mon 2024-01-01 and Sun 2024-01-07 to the documented weeks.

### NUM-014: a constant column gets VIF = 1.0

- **Script:** a1.
- **Source:** `statistics/multivariate.py:multivariate_summary:128-130`, which sets `unexplained = 1.0 if ss_tot == 0`.
- **Expected:** VIF undefined or omitted, because R² is 0/0.
- **Actual:** `('k', 1.0)` with `limitations=()`. The non-degenerate VIFs (a and b = 2.978111665) match sklearn `LinearRegression`.
- **Capability:** G4-08.
- **Verdict:** CONFIRMED. P2. Release-blocking: NO.
- **Fix:** skip a column when `ss_tot == 0` and add a limitation.
- **Acceptance:** k has no VIF entry, and a limitation names k.

### NUM-015: z-scores and standard scaling amplify near-constant float noise

- **Script:** a1.
- **Source:** `statistics/guards.py:89` tests `ptp == 0.0`, and `transform/scaling.py:263` tests `std == 0.0`. Both are exact comparisons.
- **Fixture:** `[0.3, 0.1+0.2, 0.3, 0.1+0.2]`, whose range is 5.55e-17.

  | Implementation | Output |
  |---|---|
  | Library `StatisticsEngine.z_scores(ddof=1)` | ±1.2247 |
  | Library `fit_table_scaler` | ±1.4142 |
  | sklearn `StandardScaler` (tolerance in `_handle_zeros_in_scale`) | −5.55e-17 and 0 |
  | `scipy.stats.zscore` | NaN, with a "catastrophic cancellation" warning |

- **Capabilities:** G6-07, G6-08, G3-05, G5-08.
- **Verdict:** CONFIRMED. P2. Release-blocking: NO.
- **Fix:** use a relative tolerance, `std <= 10*eps*max(|mean|, 1)`, and route such columns to the existing constant-column policy.
- **Acceptance:** the fixture is refused by default, and non-degenerate data still equals sklearn (PV-23 and PV-24 keep holding).

### NUM-016: `weighted_metric` accepts an unknown metric, infinities, signed weights and text

- **Scripts:** a3 and b2.
- **Source:** `segmentation/api.py:weighted_metric:311-347`. The mask at :322 uses `notna`, and `metric` is never validated (:335).
- **Expected and actual:**

  | Call | Actual | Expected |
  |---|---|---|
  | `metric="median"` | `ok`, labelled `weighted_median`, value 34.333 (this is `np.mean`) | `ValidationError`; the true weighted median is 2 |
  | inf value | inf, `ok` | `undefined` |
  | inf weight | NaN, `ok` | `undefined` |
  | weights `[1, −1, 1e-4]` | −9997, `ok` (equals the ill-conditioned hand Σxw/Σw) | refusal or a flag |
  | value `"1,000"` | silently dropped, n = 1 | refusal, or a count of coerced values |

- **Verified correct:** finite cases equal `np.average`, and the exact `Fraction` mean agrees to within 2 ulp.
- **Capability:** G6-10.
- **Verdict:** CONFIRMED. P2. Release-blocking: NO.
- **Fix:** validate `metric`, mask with `isfinite`, refuse negative weights, and count coerced rows.
- **Acceptance:** each of the four fixtures is refused or flagged.

### NUM-017: `composite_metric` returns `ok` with NaN and accepts an unknown `reduce`

- **Script:** a3.
- **Source:** `segmentation/api.py:composite_metric:350-385`, including the `else` branch at :376.
- **Actual:**
  - A NaN component gives `ok` with NaN.
  - `reduce="bogus"` gives `ok` with 1.5.
  - An inf component gives `ok` with inf.
  - A NaN weight gives `ok` with NaN.
  - Strict JSON then refuses the value.
- **Capability:** G6-11.
- **Verdict:** CONFIRMED. P2. Release-blocking: NO.
- **Acceptance:** as stated in the internal audit.

### NUM-018: out-of-range values share the `<empty>` bin with missing and non-numeric values

- **Script:** a3.
- **Source:** `segmentation/api.py:assign_numeric_bins:166,178`.
- **Actual:** `[1, 5, 15, "bad", NaN]` with bins `[0, 10]` gives `<empty>: 3`. The limitation text mentions non-numeric values only.
- `pd.cut` also maps 15 to NaN, but the library merges three different causes into one label.
- **Capability:** G6-02.
- **Verdict:** CONFIRMED. P3. Release-blocking: NO.

### NUM-019: the chi² small-sample warning tests observed counts, and dropped missing categories are not reported

- **Script:** a3.
- **Source:** `statistics/association.py:129` tests `table < 5` on the observed table, and `:60` uses `crosstab(dropna=True)`.
- **Actual:**
  - `[[5,5],[5,100]]` has a smallest expected count of 0.87 (scipy `expected_freq`), yet `limitations=()`.
  - In the missing-category fixture the table sums to 18 of 20 rows, and the result has no field for n.
- **Capability:** G4-07.
- **Verdict:** CONFIRMED. P3. Release-blocking: NO.

### NUM-020: the chunked profiler calls its sum and mean "exact" but accumulates them naively

- **Script:** a3.
- **Source:** `profiling/chunked.py:687` (`running.total += number`). The "exact" claim is at `chunked.py:10` and docs/limitations.md:96.
- **Expected (`math.fsum`):** ten values of 0.1 sum to 1.0, and `[1e16, 1, −1e16]` sums to 1.0.
- **Actual:**
  - Ten values of 0.1 give 0.9999999999999999. The in-memory engine gives 1.0.
  - `[1e16, 1, −1e16]` gives 0.0.
- **Capability:** G2-04 (chunked path).
- **Verdict:** CONFIRMED; the documentation is contradicted. P3. Release-blocking: NO.
- **Fix:** use `math.fsum`-style or Neumaier accumulation, or drop the word "exact".
- **Acceptance:** both fixtures equal `fsum`.

### NUM-021: `compare_segments(weighted=True)` silently drops non-positive weights

- **Script:** a3.
- **Source:** `trends/segment_compare.py:_segment_stat:218`, which keeps only `weights > 0`.
- **Actual:**
  - a = 10 and b = 10, with `warnings=()`.
  - The `__segment_size__` row still reports 2 rows for segment a, although only 1 was used.
- **Verified correct:** positive weights equal `np.average`, and NaN pairs are dropped consistently.
- **Capabilities:** G5-11, G6-06.
- **Verdict:** CONFIRMED. P3. Release-blocking: NO.

### NUM-022: the margin ratio is positive when revenue is negative

- **Script:** a3.
- **Source:** `trends/financial.py:165-167`.
- **Actual:** revenue −100 and cost 50 give a margin of −150 and a ratio of 1.5, which is exactly margin/revenue.
- **Error or convention:** this follows a documented definition and is not a mathematical error.
  - The module docstring defines `margin_ratio = margin/revenue` (`financial.py:7`) and says negative amounts are "kept and counted".
  - `negative_revenue_rows=1` is reported, but only as a global count, with no per-period flag.
  - The risk of misreading 1.5 as a 150% margin is real.
- **Capability:** G12-06.
- **Verdict:** PARTIALLY_CONFIRMED. P3. Release-blocking: NO.
- **Fix:** add a per-period `negative_revenue` flag, or set the ratio to None when revenue ≤ 0.

### NUM-023: `percentage_change` accepts numeric strings

- **Script:** a3.
- **Source:** `trends/compare.py:_compute_pair:486-487`, which calls `float(...)`.
- **Actual:**
  - `("100","110")` gives 10.0, `valid`.
  - New: `(b"100", 110)` gives 10.0, `valid`.
  - New: `(True, False)` gives −100.0, `valid`.
- `core/arrays.py` refuses text, so the two policies are inconsistent.
- **Capabilities:** G5-02, G5-03.
- **Verdict:** CONFIRMED. P3. Release-blocking: NO.

### NUM-024: a ONE_TO_MANY contract is invalid by default on valid one-to-many data

- **Script:** a4.
- **Source:** `contracts/relationship.py:RelationshipContract:116`, where `duplicate_keys` defaults to `"error"`.
- **Actual:**
  - With the default, the result is `invalid` with `duplicate_keys_right` (count 5).
  - With `duplicate_keys="allow"` it is `verified one_to_many`.
- This is a usability problem, not a numeric one. It pushes users towards `allow`, which then relies on the cardinality check. That check works: a duplicated left key under a declared 1:m becomes `many_to_many` and `invalid`, and aggregation is refused (c1 section C7).
- **Capabilities:** G7-03, G7-09.
- **Verdict:** CONFIRMED. P3. Release-blocking: NO.

### NUM-025: completed gap periods report `count = NaN`

- **Script:** a4.
- **Source:** `trends/aggregate.py:319-324`.
- **Actual:** the inserted February row has n = NaN.
- **Why only partially confirmed:**
  - The behaviour is deliberate: the code comment says metrics "remain null (not zero)".
  - The call warns `missing_periods_completed_with_nulls:1`.
  - Against that, a count over zero rows is 0 by definition, and `financial_trend` itself patches it with `fillna(0)` (`financial.py:155`).
- **Capabilities:** G5-06, G5-14.
- **Verdict:** PARTIALLY_CONFIRMED (deliberate and flagged). P3. Release-blocking: NO.

### NUM-026: pairwise deletion with no per-pair sample size

- **Script:** a4.
- **Source:** `statistics/multivariate.py:96-106`.
- **Actual:** the x–y correlation of 1.0 comes from 4 rows (pandas `corr` gives the same 1.0), while the result reports `n_rows_used=8` and `limitations=()`.
- The internal audit accepted this as a limitation, but it is not disclosed: nothing in limitations.md mentions it.
- **Capability:** G4-08.
- **Verdict:** CONFIRMED. P3. Release-blocking: NO.

### NUM-027: the Mann–Whitney method is not recorded, and Cramér's V is uncorrected

- **Script:** a4.
- **Actual:**
  - Values match scipy: U = 4.5 with p = 0.0641 (asymptotic, with ties), and exact p = 0.1 for the small untied sample.
  - `assumptions` never names the method that was used.
  - On the 3×3 table, V = 0.39572, which equals `scipy.stats.contingency.association`. The Bergsma bias-corrected value would be 0.35845.
- Uncorrected V is the standard definition, so the second part is a convention.
- **Capabilities:** G4-09, G4-07.
- **Verdict:** CONFIRMED (limitation). P3. Release-blocking: NO.

### NUM-028: money is held as float64

- **Scripts:** a4, and c1 section C6.
- **Source:** `trends/financial.py:161-162`, which calls `astype("float64")`.
- **Actual:**
  - Revenue `[2**53, 1]` totals 9007199254740992.0. `Fraction` gives …993.
  - Cancellation: revenue 1e15 + 0.01 against cost 1e15 gives a margin of 0.0, not 0.01.
- **Realistic amounts are fine.** On 500 rows of cent values over 3 months, revenue, cost, margin and ratio match exact `Fraction` values to a largest relative error of 7.6e-16, and the grand total is exact.
- The limit is undisclosed: neither limitations.md nor the result mentions float precision.
- **Capabilities:** G12-06, G3-13.
- **Verdict:** CONFIRMED (limitation). P3. Release-blocking: NO.

### NUM-029: percentile ranks fall in (0, 100], not [0, 100]

- **Script:** a4.
- **Source:** the docstring of `segmentation/api.py:percentile_ranks:305`.
- **Actual:** the values equal `percentileofscore(kind="rank")`, and the minimum is 100/n. Only the documentation is wrong.
- **Capability:** G6-09.
- **Verdict:** CONFIRMED (documentation). P3. Release-blocking: NO.

---

## New findings

### NEW-NUMOTHER-001: `cross_dataset_aggregate` silently drops fact rows that have no matching dimension row, even under a join that keeps fact rows

- **Script:** c2_new_candidates.py, section X1.
- **Source:** `transform/cross_dataset.py:cross_dataset_aggregate`.
  - At :104 it calls `validate_relationship`, but uses only `is_valid`. The report's `right_orphan_rows=2` is discarded.
  - At :153 it calls `group_aggregate_operation` with the default `missing_groups="drop"` (`reshape.py:42`). That operation's `dropped_missing_group_rows` metric (`reshape.py:210`) is never surfaced.
- **Fixture:** customers {1:N, 2:S}. Orders have cid [1, 1, 2, 3, 3] and amounts [10, 20, 40, 500, 500].
- **Expected:** conservation of the total. The oracle, pandas `merge(how="left")` plus `groupby(dropna=False)`, gives {N: 30, S: 40, null: 1000}, a total of 1070. A refusal, or a warning that names the 2 orphan rows, would also be acceptable.
- **Actual:** {N: 30, S: 40}, a total of 70, with `warnings=()` and relationship status `verified`.
  - With the default `how="inner"`, dropping orphans is standard SQL behaviour, but it is not disclosed.
  - With `how="right"`, the caller has explicitly asked to keep the fact rows. They still vanish, because their region is null and that group is dropped. This contradicts the caller's choice.
  - Only the opt-in `require_referential_integrity=True` refuses this input.
- **Capability:** G7-09, which the capability matrix describes as "grain-safe".
- **Downstream impact:** revenue from unmatched orders disappears from cross-dataset totals.
- **Relation to NUM-009 (P1):** same root cause, a silent `missing_groups="drop"` inside a money total. One fix that surfaces the drop in `group_aggregate` would cover both.
- **Verdict:** CONFIRMED (new). Proposed P1, consistent with how P1 graded NUM-009. Release-blocking: YES.
- **Smallest fix:**
  - Surface `left_orphan_rows`, `right_orphan_rows` and `dropped_missing_group_rows` in the result metrics, with a warning when any is above 0.
  - Under `how` in {left, right, outer}, pass `missing_groups="keep"`.
- **Acceptance:**
  - With `how="right"`, the X1 fixture yields a null-region row of 1000, or a warning plus the metric.
  - With `how="inner"`, the result carries `fact_rows_unmatched=2` and a warning.
  - In every case, input total = output total + reported dropped total.

### NEW-NUMOTHER-002: `compare_segments` labels an infinite weighted mean `valid` and silently turns text into missing values

- **Script:** c2, section X2.
- **Source:** `trends/segment_compare.py:_segment_stat:213-225`.
  - `pd.to_numeric(errors="coerce")` at :213 turns text into NaN.
  - The weighted branch (:216-222) has no finite-value filter.
  - The unweighted branch drops inf silently at :225.
- **Expected:** values [1, inf] give `undefined`, or are refused as `prepare_scoring_inputs` refuses them. `"1,000"` gives 501 after an explicit cast, or is refused.
- **Actual:**
  - Weighted, values [1, inf]: `a_value` = inf, statuses `valid`/`valid`, `warnings=()`.
  - Unweighted, same values: the inf is dropped silently and the result is 1.0.
  - Value `"1,000"`: coerced to NaN, so a = 2.0, `valid`, with no warning.
- This is the NUM-016 pattern in a different public function. It is not a duplicate: it belongs to a different capability, and the internal audit did not cover it.
- **Capabilities:** G5-11, G6-06.
- **Verdict:** CONFIRMED (new). P2. Release-blocking: NO.
- **Fix:** refuse non-numeric dtypes, and filter or flag non-finite values in both branches, with counts.
- **Acceptance:** the three X2 cases are refused or flagged, with counts.

### NEW-NUMOTHER-003: `result_payload.non_finite_cells` counts inf but not NaN

- **Script:** c2, section X4.
- **Source:** `evidence/agent_context.py:result_payload:93-99`. The docstring at :82 says "Non-finite numbers become None and are counted", but only `isinf` values are counted.
- **Actual:** a NaN `a_value` becomes None while `non_finite_cells=0`. An AI context cannot tell a missing value from an absent one.
- **Capability:** G12-10, the DEF-G12-003 mitigation.
- **Verdict:** CONFIRMED (new). P3. Release-blocking: NO.
- **Fix:** count every value where `not math.isfinite`.
- **Acceptance:** the X4 payload reports `non_finite_cells=1`.

---

## §9 topics: coverage and results

### NaN and inf handling (b1, a1, a3, c2)

- **Strict and correct:**
  - `StatisticsEngine`, `correlation`/`covariance` and `fit_table_scaler` raise typed errors on NaN or inf by default.
  - With `nan_policy="omit"`, results equal `np.nanmean`/`nanvar`.
- **t-test:** drops NaN silently, but reports `n_a`. inf raises an error.
- **Non-finite values labelled valid or ok:**
  - `percentage_change` (NUM-010).
  - `weighted_metric` and `composite_metric` (NUM-016, NUM-017).
  - Weighted `compare_segments` (NEW-002).
- **inf silently dropped:** `detect_trend` (NUM-003, in the P1 report) and the unweighted `compare_segments` path.
- **Consistent with pandas:** `rolling_metrics` treats inf as missing, as pandas `rolling` does. `percentile_ranks` propagates NaN.

### Weekly, intraday and month-end data; missing periods outside the backtest (c1 sections C1–C5)

- **Intraday:** timestamps at the 23:59:59 and 00:00:00 boundaries, including leap-day Feb 29, aggregate to day and month exactly as pandas `to_period` does.
- **Month-end:** month-end dates map to the correct month and quarter.
- **Weekly:** see NUM-013. A year boundary was also checked.
- **Timezones:** timezone-aware input is refused under the default `require_naive`.
- **Gaps in period comparisons:** `period_over_period` across a gap gives `undefined_missing_baseline`; it does not compress the gap.
- **Completing periods:** `missing_periods="complete"` inserts null rows and warns.
- **Rolling windows:** `rolling_metrics` windows count observations, not calendar time. A 2-observation window spans the missing February with no warning. This is documented (`trends/rolling.py:84`); see Suspected risks.

### Revenue, cost and margin against exact Fraction (c1 section C6)

- 500 rows of cent values match `Fraction` to a relative error of 7.6e-16.
- Grand totals are exact, and row counts are conserved (500 in, 500 out).
- Precision limits: NUM-028. Negative revenue: NUM-022.

### Fact-table grain (c1 section C7, c2 section X1)

- **Refused correctly:**
  - many-to-many relationships;
  - a wrong `fact_side`;
  - a duplicated "one"-side key under a declared 1:m, which is detected as `many_to_many`.
- **Correct:** clean 1:m totals equal pandas `merge` plus `groupby`, and totals are conserved.
- **Gaps:** dimension-side measures (NUM-007, in the P1 report) and orphan facts (NEW-001).

### Weighted metrics (b2, a3)

- **Correct:**
  - The finite weighted mean equals `np.average`, and the weighted sum equals `np.dot` and `fsum`.
  - The exact `Fraction` mean agrees to within 2 ulp.
  - Zero or empty weights give `undefined`, and a length mismatch raises `ValidationError`.
- **Defects:** NUM-016, NUM-021, NEW-002.

### Deterministic scoring (b2)

- `prepare_scoring_inputs` percentile inputs equal `percentileofscore(kind="rank")`. Min-max inputs equal the hand formula, and scores equal the hand-computed weighted sums.
- Two runs give identical results, and results do not depend on row order.
- Missing values are refused, or excluded with their positions reported. inf, text and negative weights are refused.

### Degenerate tests (c1 section C9, a1, b1)

- **Correctly refused or `undefined`:**
  - a 1×k contingency table;
  - constant input to Spearman;
  - a t-test with n < 2;
  - Pearson with n = 1;
  - VIF with too few rows (reported as a limitation);
  - `detect_trend` with n = 2 (`insufficient_data`).
- **2×2 table with n = 2:** gives χ² = 0, p = 1 and V = 0 under Yates. The uncorrected χ² is 2.0 (scipy). This is the NUM-001 effect at its extreme and is not filed again.
- **Pearson with n = 2:** gives 1.0, which is mathematically exact. No p-value is exposed.

## Verified correct (§13 positive evidence): verified_positive.csv

The internal "Verified correct" table (NUMERICAL_AUDIT.md:553-604) has 48 rows. Some of them are policy or design checks, such as "Paired NaN policy" and "default Welch". I sampled across every area and re-executed each check on **new fixtures** against external oracles.

**Result: 30 of 30 MATCH.**

| Checks | Area | What was matched |
|---|---|---|
| PV-01 to PV-17 | Core statistics | Variance (ddof 0 and 1), std, percentiles, G1 skewness, G2 kurtosis, geometric mean, variance with a 1e9 offset against exact `Fraction`, Pearson, Spearman, Kendall, covariance, Welch t (against scipy and a hand Welch–Satterthwaite calculation), Student t, Mann–Whitney (with ties, and exact), VIF against sklearn |
| PV-18 | Segmentation | Percentile ranks |
| PV-19 | Weighted metrics | Weighted mean |
| PV-20 | Forecast evaluation | Backtest MAE, RMSE and MAPE against sklearn |
| PV-21 | Forecasting | Seasonal naive against the Hyndman formula |
| PV-22 | Forecasting | No leakage of future rows |
| PV-23 | Scaling | Standard, robust and min-max scaling against sklearn |
| PV-24 | Scaling | Fit on train, transform test |
| PV-25 | ML metrics | Regression MAE, MSE, RMSE and R² |
| PV-26 | ML metrics | 4-class accuracy and macro precision, recall and F1, against sklearn |
| PV-27 | Joins | 1:m join row count and group totals |
| PV-28 | Leakage | Facade `train()`: the imputer median and scaler mean equal the train-split values (train median 3.76, against 2501.2 on the full data) |
| PV-29 | Leakage (perturbation) | Setting evaluation rows to 1e7 and −1e3 leaves the split and every fitted statistic bit-identical |
| PV-30 | Determinism | train, evaluate, predict, VIF, descriptive statistics, scoring, `financial_trend` and `detect_trend` give an identical sha256 over 6,419 bytes, across 2 processes with PYTHONHASHSEED 0 and 12345 |

- **Not covered here:** join-explosion protection, SQLite injection, deserialization, compatibility and resource protection. They belong to other domains.
- **Minor inconsistency in the internal audit (not material):** the VIF for "a" is quoted as 29294043.23 at line 577 and as 29,294,043.27 at line 354.

## Suspected risks (not filed; no failing oracle)

- `rolling_metrics` windows count observations, not calendar time, and give no warning when a window spans missing periods. This is documented as an observation-count window. Probe: c1 section C5.
- The facade evaluation reports `roc_auc: null` for logistic regression (d3 output). This is probably because no probabilities were requested. It belongs to the ML domain and was not checked here.
- The t-test drops NaN silently. `n_a` and `n_b` reveal it, but no limitation text says so.
- The internal audit attributes TD-MYPY-005 to a dead `is_number` guard. Only the runtime behaviour was verified here; the mypy classification was not re-run.

## P0/P1 after this domain

There is no P0. This domain adds one P1: **NEW-NUMOTHER-001**. The P1 list from ../p1_numeric is unchanged.

Capabilities whose mandatory acceptance criterion is directly failed by a confirmed finding in this domain:

| Capability | Finding(s) |
|---|---|
| G7-09 ("grain-safe") | NEW-001; DEF-G12-002 on the left-join path |
| G3-12, G3-13, G3-14, G5-06 | DEF-G12-002 |
| G5-02, G5-03 | NUM-010 |
| G4-09 | NUM-011 |
| G5-08 | NUM-012 |
| G4-08 | NUM-014 |
| G6-10 | NUM-016 |
| G6-11 | NUM-017 |
| G5-11 | NEW-002 |
| G2-04 (the chunked "exact" claim) | NUM-020 |
