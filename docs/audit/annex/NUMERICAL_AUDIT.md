# AIDatasetKit: internal numerical and scientific correctness audit

- Scope: CTO-035 P14, AUD-04, AUD-05, AUD-15. This is an **internal self-review**, not an independent audit.
- Tree audited: `audit-frozen`, detached at `d50fee3` (runtime is identical to the certified `14b4003`). The audit was read-only and no repository file was modified.
- Runtime: `ci-venv`, with numpy 2.5.2, pandas 3.0.5, scipy 1.18.0 and scikit-learn 1.9.0.
- Probes: `agent-numeric/p01_stats.py` … `p10_blast.py`, all under `<scratch>/agent-numeric/`. Run each one with `PYTHONPATH=../audit-frozen ../ci-venv/bin/python pNN_*.py` from that directory.
- Reference values come from scipy.stats, sklearn, numpy or `fractions`/`math.fsum` (exact arithmetic), or from closed-form formulas worked out by hand. **No expected value was taken from the library under test.**
- Capability IDs are taken from `docs/cto/CAPABILITY_MATRIX.csv`.

## Summary

| Status | P0 | P1 | P2 | P3 | Total |
|---|---|---|---|---|---|
| CONFIRMED | 0 | 9 | 8 | 5 | 22 |
| SUSPECTED | 0 | 0 | 0 | 4 | 4 |
| ACCEPTED_LIMITATION | 0 | 0 | 0 | 3 | 3 |
| **Total** | 0 | 9 | 8 | 12 | 29 |

No P0 was found, meaning nothing corrupts stored data. The nine P1 findings are silent wrong numbers that are reported as `valid` / `ok`. Several of them touch money (NUM-006, NUM-007, NUM-008, NUM-009).

Across all findings, the dominant pattern is **a guard that exists but tests the wrong thing**:

- `allclose` with default tolerances is used as the "constant" test.
- `notna` is used where `isfinite` is needed.
- `observed < 5` is used where `expected < 5` is needed.
- `duplicate_keys="allow"` is used on a join that assumes a 1:1 period key.
- `skipna` sums are used while the result carries the assumption `missing_never_zero_coerced`.

---

## Blast radius of the known defects (not re-reported as new)

### DEF-G12-001: `deterministic_score` turns text and missing values into 0 (`segmentation/api.py:402`)

- **Directly affected:**
  - `segmentation.api.deterministic_score` (G6-12)
  - `AIDataFacade.deterministic_score` (`facade/facade.py:747-752`)
- **Reproduction:** `a=[10, NaN, "n/a"]`, `b=[1,1,1]`, `w={a:1,b:1}` gives `[11.0, 1.0, 1.0]`. The second and third rows should be undefined or refused, not scored 1.0 (p06).
- **Not affected:** `ScoringInputs.score` (G12-05). `prepare_scoring_inputs` refuses non-numeric dtypes, and it refuses missing values or excludes those rows before it calls `deterministic_score`. Verified with a NaN row: `missing="refuse"` raises `ValidationError`, and `missing="exclude"` reports `excluded_rows=(1,)` with scores `[100.0, 50.0]` (p10).
- **Related new findings with the same pattern:** NUM-016 and NUM-017 (`weighted_metric` and `composite_metric` pass NaN/inf through with `status="ok"`).

### DEF-G12-002: `sum` over a group with no observed values returns 0 (`transform/reshape.py:371`, `_pandas_agg` → pandas `sum` without `min_count`)

Measured paths that share the defect:

| Public function | Capability | Evidence |
|---|---|---|
| `group_aggregate_operation` + `apply_transform` / `AIDataFacade.transform` | G3-12, G3-13 | partial and all-NaN groups (p06) |
| `trends.aggregate_by_period` / facade | G5-06 | Jan with all values NaN → `s=0.0`, `mean=NaN`, `count=0` (p03). Inserted gap periods report `NaN`, so a period with no observed values and a period with no rows read differently. |
| `pivot_operation(aggfunc="sum")` | G3-14 | A cell present with only NaN values → `0.0`; an absent cell → `NaN`. Output `[{'i':'r1','x':0.0,...},{'i':'r2',...,'y':nan}]` (p06). **This path was not in the original DEF scope.** |
| `transform.cross_dataset_aggregate` (left join) | G7-09 | An orphan customer `E` gets `rev=0.0` from NaN facts (p07). Business-wise 0 revenue may be right here, but the number comes from a missing-value rule and not from a declared policy. |

Verified **not** affected:

- `financial_trend` (G12-06) uses `count` to null out the total. A period whose revenue is all NaN gives `revenue=NaN, margin=NaN, incomplete=True` (p10).
- `compare_periods`, `before_after` and `actual_vs_target` use `sum(min_count=1)`. These functions have a different problem with partial missing values (NUM-008).
- `rolling_metrics(sum)` returns NaN for a window with no observed values: `[nan, nan, nan, 4.0]` (p04).

### DEF-G12-003

Not re-measured here, because it is not numeric.

---

## Findings

### NUM-001: Cramér's V (and chi²) for a 2×2 table uses Yates-corrected chi², so it understates the association

- **Status:** CONFIRMED. **Severity:** P1.
- **Capability:** G4-07, and G12-03 through reuse.
- **Location:** `aidatasetkit/statistics/association.py:73` and `:78`. Both call `stats.chi2_contingency(table)` with the default `correction=True`, which applies Yates' correction when dof=1.
- **Reproduction (p01):**
  ```python
  df=pd.DataFrame({"r":["a"]*5+["b"]*5,"c":["x"]*5+["y"]*5})   # perfect association
  categorical_association(df,"r","c").cramers_v
  ```
- **Evidence:**
  - Perfect association gives `cramers_v = 0.8`.
  - A 30/30 table `[[20,10],[12,18]]` gives `cramers_v = 0.2339` and `chi2 = 3.28125`.
- **Expected values and their sources:**
  - Perfect association should give **1.0**: `scipy.stats.contingency.association(tab, method="cramer")`, and by definition.
  - The 30/30 table should give **0.26726**, the same scipy reference. By hand, uncorrected χ² = 4.2857 and V = sqrt(4.2857/60) = 0.26726.
  - Reported χ² = 3.28125 is the Yates value. The uncorrected Pearson χ² is 4.2857. The report does not disclose the correction anywhere (`limitations=()`).
- **Business impact:**
  - Every binary-by-binary association is understated. A perfect dependence reads as 0.8.
  - Effect-size thresholds (0.1 / 0.3 / 0.5) misclassify some cases.
  - The χ² statistic and p-value are Yates-corrected without being labelled as such.
- **Remediation:**
  - In `cramers_v`, use `chi2_contingency(table, correction=False)`.
  - Either do the same in `chi_square_independence`, or keep Yates for the p-value and record `"yates_continuity_correction_applied"` in assumptions.
- **Acceptance:** `cramers_v` equals `scipy.stats.contingency.association(method="cramer")` to 1e-12 on 2×2, 2×3 and 4×5 tables, and equals 1.0 for a perfect 2×2 table. The report states which χ² is reported.

### NUM-002: `detect_trend` classifies real trends as `constant_series` / `flat` (slope 0.0) because the constant test uses `np.allclose` with default tolerances

- **Status:** CONFIRMED. **Severity:** P1.
- **Capability:** G5-07. G12-02 and G12-08 reuse it.
- **Location:** `aidatasetkit/trends/signals.py:493`, `if np.allclose(values, values[0])`. The defaults are rtol=1e-5 and atol=1e-8.
- **Reproduction (p04):**
  ```python
  T.detect_trend(pd.DataFrame({"t":range(10),"v":1e9+100.0*np.arange(10)}),value_column="v",order_by="t")
  T.detect_trend(pd.DataFrame({"t":range(10),"v":1e-9*np.arange(10)}),value_column="v",order_by="t")
  ```
- **Evidence:** both calls return `trend_status='constant_series', trend_direction='flat', trend_magnitude=0.0`.
- **Expected values and their source** (`scipy.stats.linregress`):
  - First call: slope **100.0**, direction up.
  - Second call: slope **1e-9**, direction up.
  - Any series whose relative change is under about 1e-5 of its level is forced flat. Revenue of 1e9 rising by 100 per period is one example.
- **Business impact:** large-balance series (revenue, AUM, population counts) and small-unit series (rates, probabilities) report "no trend" with magnitude 0, which is a fabricated zero.
- **Remediation:** test constancy exactly, with `np.ptp(values) == 0`, as `statistics/guards.require_variation` already does. Leave flatness to `flat_epsilon` applied to the fitted slope.
- **Acceptance:** both fixtures above return `up`, with slope equal to `linregress` to rtol 1e-9. An exactly constant series still returns `constant_series`.

### NUM-003: `detect_trend` and `seasonality_indicators` drop missing values and then re-index, compressing time

- **Status:** CONFIRMED. **Severity:** P1.
- **Capability:** G5-07, G5-09, and G12-02 through reuse.
- **Location:**
  - `trends/signals.py:190-191`. Values are filtered with `values[np.isfinite(values)]`, then the slope is fitted against `np.arange(len(finite))` (`:495`).
  - `trends/signals.py:400-401` and `:427-428`, where the lag is applied to the compacted array.
- **Reproduction (p04):**
  ```python
  T.detect_trend(pd.DataFrame({"t":range(8),"v":[0,1,2,3,np.nan,np.nan,np.nan,7.]}),value_column="v",order_by="t")
  v=np.tile([10.,20,30,40],4); v[5]=np.nan
  T.seasonality_indicators(pd.DataFrame({"t":range(16),"v":v}),value_column="v",order_by="t",seasonal_period=4)
  ```
- **Evidence:**
  - Trend slope **1.6**.
  - In `[0,NaN×4,5]` with `min_observations=2`, the slope is **5.0**.
  - Seasonality strength is **0.593**.
- **Expected values and their sources:**
  - Slope **1.0** against the observed time positions (`linregress(t[obs], v[obs])`).
  - Seasonality strength **1.0**, from `pd.Series(v).corr(v.shift(4))`, which compares pairs of real observations 4 steps apart.
  - One missing value shifts every later lag by one position, so the series is compared against the wrong seasonal phase.
- **Business impact:**
  - Gaps inflate slopes, and the series is labelled `valid`.
  - The seasonality indicator collapses on any series with a single missing value.
  - `observation_count` is reported, but no gap warning is given.
- **Remediation:**
  - Regress on the true position: either the row index within the sorted group before filtering, or numeric `order_by`.
  - For seasonality, form pairs `(y_t, y_{t+m})` on the unfiltered positions and drop a pair only when either side is missing. Report how many pairs were used.
- **Acceptance:** both fixtures return 1.0 (to 1e-12), and a `missing_observations_in_series:<k>` warning is emitted.

### NUM-004: `backtest_forecast` finds no actuals for datetime `order_by` unless every timestamp is exactly at a period start, and reports `insufficient_valid_evaluation_points` instead of a mismatch

- **Status:** CONFIRMED. **Severity:** P1.
- **Capability:** G5-15.
- **Location:** `trends/forecast.py:630`. `ordered.loc[ordered[order_by] == ts, ...]` compares the datetime column against the *period label string* produced by `_future_stamps` (`:863-866`), for example `"2023-02"` or `"2024-01-09/2024-01-15"`.
- **Reproduction (p05):** run `backtest_forecast(method="naive", horizon=1, frequency=...)` on 12 observations in each of these layouts:
  - month-end dates (`freq="ME"`)
  - weekly dates
  - daily dates stamped at 12:00
- **Evidence:**

  | Fixture | Valid evaluations | Metrics |
  |---|---|---|
  | Month-end | **0 of 11** | `mae=None` |
  | Weekly | **0 of 11** | `mae=None` |
  | Daily at noon | **0 of 11** | `mae=None` |
  | Same data at month-start (`MS`) | 11 of 11 | `mae=1.7273` |

- **Expected value and source:** 11 valid evaluations, with MAE = 1.72727, RMSE = 1.78377 and MAPE = 10.41695%. These come from `sklearn.metrics` on `y[1:]` against `y[:-1]`, and the library matches them in the integer-index and month-start cases.
- **Business impact:**
  - Forecast evaluation is silently unavailable for the most common real layouts (month-end accounting dates, weekly data, timestamps with times).
  - A user reads "insufficient data" when the data is sufficient.
- **Remediation:** compare in period space. Build `period_of_row = ordered[order_by].dt.to_period(freq)` once, look up actuals by period, and refuse if two rows fall in one period.
- **Acceptance:** all three fixtures give 11 valid evaluations, and MAE/RMSE/MAPE equal the sklearn values to 1e-12.

### NUM-005: `period_over_period` builds a many-to-many cross product when (period, group) is not unique, and every pair is reported as a valid comparison

- **Status:** CONFIRMED. **Severity:** P1.
- **Capability:** G5-01.
- **Location:** `trends/compare.py:184-199`, together with `_align` at `:650-658` (`duplicate_keys="allow"`). The function never checks that the frame holds one row per period and group.
- **Reproduction (p03):**
  ```python
  f=pd.DataFrame({"period":["2024-01"]*3+["2024-02"]*3,"v":[10,20,30,40,50,60]})
  T.period_over_period(f,value_column="v",frequency="month")
  f=pd.DataFrame({"period":["2024-01","2024-01","2024-02","2024-02"],"region":["N","S","N","S"],"v":[100,1,110,2]})
  T.period_over_period(f,value_column="v",frequency="month")      # group_by forgotten
  ```
- **Evidence:**
  - The first call produces 12 output rows from 6 input rows. It contains nine Feb-vs-Jan "changes" ranging from 33.3% to 500%, and the only warning is `groups_or_periods_missing_baseline`.
  - The second call pairs N against S and reports **+10900%** and **−98%** as valid.
- **Expected:**
  - The first frame has one Feb-vs-Jan comparison: 150 vs 60 = +150% if aggregated, or a refusal.
  - The second has N +10%, S +100%, or a refusal.
  - Source: the definition of period-over-period over one row per key.
- **Business impact:** fabricated growth rates, plus row explosion of up to n² per period.
- **Remediation:**
  - Before the join, refuse when `frame.duplicated([period_column, *groups]).any()`. A `ValidationError` should tell the caller to aggregate with `aggregate_by_period` first or to pass `group_by`.
  - Alternatively, use `duplicate_keys="error"` in `_align`.
- **Acceptance:** both fixtures raise `ValidationError`. A frame with one row per key gives the same results as today.

### NUM-006: `group_aggregate` `sum` on a text column concatenates strings ("100"+"200" → "100200")

- **Status:** CONFIRMED. **Severity:** P1.
- **Capability:** G3-13, G5-06 (`aggregate_by_period`) and G7-09 (`cross_dataset_aggregate`).
- **Location:** `transform/reshape.py:196` (`grouped[col].agg("sum")`) and `:367-382`. Aggregation functions are never checked against the column dtype.
- **Reproduction (p06, p09):**
  ```python
  X.apply_transform(pd.DataFrame({"k":["a","a","b"],"amt":["100","200","5"]}),
      X.group_aggregate_operation(["k"],[{"column":"amt","fn":"sum","name":"s"}]))
  T.aggregate_by_period(pd.DataFrame({"t":pd.to_datetime(["2024-01-05","2024-01-06"]),"amt":["100","200"]}),
      time_column="t",frequency="month",aggregations=[{"column":"amt","fn":"sum","name":"s"}])
  ```
- **Evidence:** `{'k':'a','s':'100200'}` and `{'period':'2024-01','s':'100200'}`, both with no warning. This happens with both `str` and `object` dtype.
- **Expected:** a refusal (`ValidationError`, "sum requires a numeric column"), or 300 if the caller explicitly cast the column first. Source: the definition of arithmetic sum. Amounts read from CSV or JSON as text are a common input.
- **Business impact:** totals for amounts stored as text become nonsense strings. They look numeric in exports such as "100200", which reads as a 100,200 total.
- **Remediation:** in `group_aggregate` and `pivot`, require `is_numeric_dtype` and not bool for `sum`, `mean`, `median` and `std`. Allow `count`, `min` and `max` on any type.
- **Acceptance:** both calls raise `ValidationError`. Numeric columns are unchanged.

### NUM-007: `cross_dataset_aggregate` double counts attributes from the "one" side under one_to_many

- **Status:** CONFIRMED. **Severity:** P1.
- **Capability:** G7-09. This contradicts the "grain-safe" claim in the capability matrix.
- **Location:** `transform/cross_dataset.py:131-149`. Aggregation columns are resolved against the joined frame without checking that they come from `fact_side`. The grain check at `:113-124` only checks the `fact_side` *argument*.
- **Reproduction (p07):**
  ```python
  cust=pd.DataFrame({"cid":[1,2],"region":["N","S"],"credit_limit":[1000.,500.]})
  orders=pd.DataFrame({"cid":[1,1,1,2],"amount":[10.,20,30,40]})
  c=RelationshipContract(left_on=("cid",),right_on=("cid",),cardinality=Cardinality.ONE_TO_MANY,duplicate_keys="allow")
  X.cross_dataset_aggregate(cust,orders,c,group_by=["region"],
      aggregations=[{"column":"amount","fn":"sum","name":"rev"},{"column":"credit_limit","fn":"sum","name":"credit"}],fact_side="right")
  ```
- **Evidence:** `N: credit=3000.0` (the customer's limit counted once per order) and `S: 500.0`. `warnings=()`.
- **Expected:** N = **1000**, S = 500, because each customer's limit is counted once. Otherwise, refuse to apply additive aggregations to non-fact-side columns.
- **Business impact:** dimension-side money (limits, budgets, targets) is inflated by the fan-out factor.
- **Remediation:** record which source each joined column came from. Refuse `sum`, `mean` and `std` on columns from the non-fact side under 1:m or m:1, or require an explicit `allow_dimension_measures=True`.
- **Acceptance:** the fixture raises, or reports 1000/500 under an explicit opt-in. Fact-side sums are unchanged.

### NUM-008: `compare_periods`, `before_after` and `actual_vs_target` sum partially missing periods and report the change as `valid`

- **Status:** CONFIRMED. **Severity:** P1.
- **Capability:** G5-01, G5-12, G5-13, and G12-03/G12-06-style reuse.
- **Location:** `trends/compare.py:265-293` and `:411-418`. `sum(min_count=1)` skips NaN rows. Every result still carries the assumption `"missing_never_zero_coerced"` (`:225`, `:341`, `:443`).
- **Reproduction (p03):**
  ```python
  T.compare_periods(pd.DataFrame({"period":["2024-01","2024-01","2024-02","2024-02"],"v":[100,100,100,np.nan]}),
                    value_column="v",baseline_period="2024-01",comparison_period="2024-02")
  T.actual_vs_target(pd.DataFrame({"g":["A","A"],"actual":[100,np.nan],"target":[100,100]}),
                     actual_column="actual",target_column="target",group_by=["g"])
  ```
- **Evidence:** both return `percentage_change = -50.0`, `percentage_status='valid'`, `warnings=()`.
- **Expected:** `undefined` or `incomplete` status, or at least a coverage warning. Here a missing record is reported as a 50% drop, so the NaN is effectively counted as 0. Source: the library's own contract (`missing_never_zero_coerced`), and the policy `financial_trend` already implements by comparing `count` with `rows`.
- **Business impact:** a missing sales or actuals row reads as a decline against target.
- **Remediation:** compute the non-null count and row count per side, as `financial.py:154-162` does. If any side has missing values, set the status to `undefined_incomplete_baseline` or `undefined_incomplete_comparison`, or keep the value and add a `partial_coverage` warning plus coverage columns.
- **Acceptance:** both fixtures report a non-`valid` status or a coverage warning. Fully observed inputs are unchanged.

### NUM-009: `aggregate_by_period`, and through it `financial_trend`, silently drop rows whose `group_by` key is null, without flagging the period as incomplete

- **Status:** CONFIRMED. **Severity:** P1, because it affects financial totals.
- **Capability:** G5-06 and G12-06.
- **Location:** `trends/aggregate.py:158-165` hard-codes `missing_groups="drop"`. The handler metric `dropped_missing_group_rows` (`transform/reshape.py:186-210`) is never surfaced in `TemporalResult.metrics` or `warnings`. Nothing in `financial.py:137-174` compensates.
- **Reproduction (p07, p09):**
  ```python
  f=pd.DataFrame({"t":pd.to_datetime(["2024-01-05","2024-01-06","2024-01-07"]),"region":["N",None,"N"],
                  "rev":[100.,1000,100],"cost":[50.,50,50]})
  T.financial_trend(f,time_column="t",frequency="month",revenue_column="rev",cost_column="cost",group_by=["region"])
  ```
- **Evidence:**
  - The only row is `N: revenue 200, cost 100, margin 100, incomplete False`.
  - `incomplete_periods=()`.
  - The aggregation has `warnings=()`, and its metrics hold no dropped-row count.
  - The 1,000 revenue row has disappeared.
- **Expected:** the 1,000 row should either be kept as a null-region group or reported with `dropped_missing_group_rows=1` and a warning. The total revenue of the input is 1,200. Source: arithmetic conservation of totals, and the module docstring ("Such periods are flagged incomplete").
- **Business impact:** revenue or cost attached to an unassigned segment vanishes from financial trend reports with no trace.
- **Remediation:**
  - Pass through `missing_groups` as a parameter.
  - Add `dropped_missing_group_rows` to the metrics and a warning when it is above 0.
  - In `financial_trend`, either refuse null group keys or report them.
- **Acceptance:** the fixture yields a warning and metric `dropped_missing_group_rows=1` (or a null-region row). The conservation test (the sum over output plus dropped rows equals the input total) passes.

### NUM-010: `percentage_change` / `absolute_change` return `valid` with `nan` or `±inf` for infinite inputs

- **Status:** CONFIRMED. **Severity:** P2.
- **Capability:** G5-02, G5-03, G5-14, plus G5-10, G5-11 and G5-13 through `_compute_pair`.
- **Location:** `trends/compare.py:486-507`. The checks use `pd.notna`, which is true for `inf`. `STATUS_UNDEFINED_NONFINITE` exists but is never reached for infinities.
- **Reproduction (p03):** `T.percentage_change(float("inf"), 5.0)` and `T.percentage_change(inf, inf)`.
- **Evidence:**
  - First call: `absolute_change=-inf`, `percentage_change=nan`, both statuses `valid`.
  - Second call: `nan` and `nan`, both statuses `valid`.
- **Expected:** `undefined_nonfinite` for both. Source: the module's own status vocabulary.
- **Business impact:** NaN or inf values labelled valid reach reports and strict-JSON evidence.
- **Remediation:** replace `pd.notna` with `math.isfinite` at `:488` and `:499`.
- **Acceptance:** both calls give `undefined_nonfinite`, and no `valid` row ever holds a non-finite value (property test).

### NUM-011: `ttest_independent` and `mann_whitney_u` return `status="ok"` with `-inf` or `nan` statistics on degenerate input

- **Status:** CONFIRMED. **Severity:** P2.
- **Capability:** G4-09 and G12-03.
- **Location:** `statistics/comparison.py:63-74` and `:104-127`.
- **Reproduction (p01):** `ttest_independent([1,1,1],[2,2,2])`, `ttest_independent([1,1,1],[1,1,1])` and `mann_whitney_u([5,5,5],[5,5,5])`.
- **Evidence:**

  | Call | status | statistic | p |
  |---|---|---|---|
  | t-test, two different constants | `ok` | `-inf` | `0.0` |
  | t-test, identical constants | `ok` | `nan` | `nan` |
  | Mann–Whitney, all tied | `ok` | 4.5 | `nan` |

- **Expected:** `status="undefined"`, because the pooled or Welch standard error is 0 and the t statistic is undefined (division by zero). For all-tied Mann–Whitney the tie-corrected variance is 0. Source: the textbook t formula, and the library's own `require_variation` policy in G4. The p=0.0 for constants is not a statistical result.
- **Business impact:**
  - A "significant" p=0.0 is reported for two constant samples.
  - NaN p-values are labelled `ok`.
  - `-inf` breaks strict JSON.
- **Remediation:**
  - After calling scipy, return `undefined` if the statistic or p-value is not finite.
  - Before the t-test, refuse when both samples have `ptp == 0`.
- **Acceptance:** all three cases return `status="undefined"` and never hold a non-finite statistic.

### NUM-012: `temporal_anomaly_candidates` with default settings cannot flag any point in a group of 10 or fewer, yet reports `valid`

- **Status:** CONFIRMED. **Severity:** P2.
- **Capability:** G5-08.
- **Location:** `trends/signals.py:262` (`min_observations=8`) and `:302-318`. The z-score uses the sample mean and standard deviation including the point itself, with `threshold=3.0`.
- **Reproduction (p04):** take n-1 zeros followed by a single spike of 1000.
- **Evidence:**

  | n | Candidates | max\|z\| |
  |---|---|---|
  | 8 | 0 | 2.4749 |
  | 10 | 0 | 2.8460 |
  | 11 | 1 | 3.0151 |

  For n = 8 and 10, the status is `valid`.
- **Expected:** the maximum attainable \|z\| with ddof=1 is (n−1)/√n (Shiffler 1988). By hand that is 2.4749 for n=8 and 2.8460 for n=10, so threshold 3 is unreachable for every n ≤ 10. The library equals the bound exactly.
- **Business impact:** short series (8–10 periods, such as quarters or monthly data under a year) report "no anomalies" with `valid` status, even for a 1000× spike.
- **Remediation:**
  - Emit `threshold_unreachable_for_group_size` (or `insufficient_data`) when (n−1)/√n < threshold.
  - Alternatively, use leave-one-out or robust (median/MAD) scores.
- **Acceptance:** the n=8 and n=10 fixtures produce the warning or a non-`valid` status. The n=11 fixture is unchanged.

### NUM-013: weekly periods default to weeks *ending* Monday (Tuesday to Monday), not ISO weeks

- **Status:** CONFIRMED (behaviour). **Severity:** P2.
- **Capability:** G5-06 and G5-01. It also affects G5-15 when `frequency="week"`.
- **Location:** `trends/types.py:116` (`week_anchor="MON"`) and `:137` (`W-{anchor}`). In pandas, `W-MON` means a week that ends on Monday. The docstring (`types.py:109-112`) only says "default MON".
- **Reproduction (p03):** aggregate Mon 2024-01-01, Tue 01-02, Sun 01-07 and Mon 01-08.
- **Evidence:** `[{'period':'2023-12-26/2024-01-01','s':1},{'period':'2024-01-02/2024-01-08','s':3}]`.
- **Expected:** ISO weeks (Monday start) are `{2024-W01: Jan 1, 2 and 7}` and `{W02: Jan 8}`, which gives sums of 3 and 1. Source: `date.isocalendar()` gives weeks [1,1,1,2].
- **Business impact:** every weekly total and week-over-week change is shifted by a day relative to the calendar most analysts assume.
- **Remediation:**
  - Either map "week starting MON" to pandas `W-SUN` (weeks ending Sunday), or rename the parameter `week_end`.
  - Document the meaning explicitly, and add a fixture test tied to ISO weeks.
- **Acceptance:** with the default anchor, Mon 2024-01-01 and Sun 2024-01-07 fall in the same period.

### NUM-014: `multivariate_summary` reports VIF = 1.0 ("no collinearity") for a constant column

- **Status:** CONFIRMED. **Severity:** P2.
- **Capability:** G4-08. It is inconsistent with G2-17 `check_multicollinearity`, which excludes constant columns.
- **Location:** `statistics/multivariate.py:129`, where `unexplained = 1.0 if ss_tot == 0`. In the same matrix, row `:95` puts a diagonal of 1.0 for that column while its off-diagonal entries are `None`.
- **Reproduction (p01):** call `multivariate_summary` on a frame with a column `k` that is always 5.0.
- **Evidence:**
  - `vif` contains `('k', 1.0)`.
  - The matrix row for k is `(None, None, None, 1.0)`.
- **Expected:** VIF is undefined (R² is 0/0, and the column is collinear with the intercept), so it should be omitted with a limitation. Source: the VIF definition, plus the library's own G2-17 policy. For the non-constant columns, VIF a = 29,294,043.27 vs the sklearn LinearRegression reference 29,294,043.27, and b = 1.249222 vs 1.249222, so the formula itself is right.
- **Business impact:** a degenerate feature looks perfectly independent.
- **Remediation:** skip columns with `ss_tot == 0` and add a limitation `"VIF undefined for <col>: constant"`. Report the diagonal as `None` when every off-diagonal entry in that row is undefined.
- **Acceptance:** the fixture has no VIF entry for `k`, and the limitation names it.

### NUM-015: near-constant float noise is amplified to unit scale by z-scores and standard scaling

- **Status:** CONFIRMED. **Severity:** P2.
- **Capability:** G6-07 (`StatisticsEngine.z_scores`), G6-08/G3-05 (`scale_frame`, `fit_table_scaler`) and G5-08 (anomaly scores).
- **Location:**
  - `statistics/guards.py:89`: the constant test is `ptp == 0.0`, which is exact.
  - `transform/scaling.py:200` and `:263`: the test is `std == 0.0`, also exact.
- **Reproduction (p02, p06):** use `[0.3, 0.1+0.2, 0.3, 0.1+0.2]`, a "constant" column produced by float arithmetic.
- **Evidence:**
  - `z_scores` gives `[-1.414, 0, -1.414, 0]`.
  - `scale_frame` (standard) gives `[-1.414, 0.0, -1.414, 0.0]`.
  - The output is not even symmetric, because the mean itself rounds.
- **Expected:** values of about 0 (≤ 1e-16). Source: `sklearn.preprocessing.StandardScaler` gives `[-5.6e-17, 0, -5.6e-17, 0]` through `_handle_zeros_in_scale`, which compares the scale to 10·eps·|mean|.
- **Business impact:** representation noise becomes ±1.4σ "signal" in scores and segment rankings.
- **Remediation:** treat the scale as zero when `std <= 10*eps*max(|mean|,1)`, or when `ptp <= 4*eps*max|x|`, and apply the existing constant policy.
- **Acceptance:** the fixture is refused (default `constant="error"`), or yields zeros under `"zeros"`. Non-degenerate data still matches sklearn to 1e-12 (already true, see the verified table).

### NUM-016: `weighted_metric` accepts an unknown `metric`, infinities and sign-cancelling weights

- **Status:** CONFIRMED. **Severity:** P2.
- **Capability:** G6-10.
- **Location:** `segmentation/api.py:318-347`. The `metric` argument is never validated. The `else` branch at `:337` computes a weighted mean, and the mask at `:322` uses `notna`, which lets `inf` through.
- **Reproduction (p06):**
  - `weighted_metric([1,2,100],[1,1,1],metric="median")`
  - `weighted_metric([1,np.inf],[1,1])`
  - `weighted_metric([1,2,3],[1,-1,1e-4])`
  - `weighted_metric(["1,000","2"],[1,1])`
- **Evidence:**

  | Call | status | metric | value | Notes |
  |---|---|---|---|---|
  | `metric="median"` | `ok` | `'weighted_median'` | **34.33** | This is the mean. |
  | `inf` value | `ok` | — | `inf` | — |
  | Signed weights | `ok` | — | **−9997.0** | — |
  | Text values | `ok` | — | 2.0 | `n=1`; the `"1,000"` value was silently dropped. |

- **Expected values:**
  - `metric="median"`: a `ValidationError`. The true weighted median is 2.
  - Infinite value: `undefined`, since the assumption text says weights must be finite.
  - Signed weights: refuse negative weights, or flag them. The weighted mean is ill-conditioned when Σw ≈ 0.
- **Business impact:** mislabelled statistics, and unbounded values reported as `ok`.
- **Remediation:**
  - Validate `metric in {"mean","sum"}`.
  - Mask with `np.isfinite`.
  - Refuse negative weights unless the caller explicitly allows them.
  - Report how many values were dropped during coercion.
- **Acceptance:** each of the four fixtures is refused or flagged as stated.

### NUM-017: `composite_metric` returns `status="ok"` with `value=nan` and accepts an unknown `reduce`

- **Status:** CONFIRMED. **Severity:** P2.
- **Capability:** G6-11.
- **Location:** `segmentation/api.py:363-385`.
- **Reproduction (p06):**
  - `composite_metric({"a":np.nan,"b":2.0},{"a":1,"b":1})`
  - `composite_metric({"a":1.0,"b":2.0},{"a":1,"b":1},reduce="bogus")`
- **Evidence:** `ok nan` for the first call, and `ok 1.5` for the second (it silently computes a weighted mean).
- **Expected:**
  - A NaN component gives `undefined`. This is the same missing-value semantics as DEF-G12-001, applied to the inverse case.
  - An unknown `reduce` gives a `ValidationError`.
- **Business impact:** NaN composite scores are labelled ok, and typos silently change the formula.
- **Remediation:** check `np.isfinite` on every component and weight, and validate `reduce`.
- **Acceptance:** the two fixtures give `undefined` and `ValidationError` respectively.

### NUM-018: `assign_numeric_bins` puts out-of-range values in the same `<empty>` bin as missing and non-numeric values

- **Status:** CONFIRMED. **Severity:** P3.
- **Capability:** G6-02.
- **Location:** `segmentation/api.py:156-178`. The code at `:166` fills with `"<empty>"`, and the limitation text claims only "Rows with non-numeric values are assigned <empty>."
- **Reproduction (p06):** `assign_numeric_bins(pd.DataFrame({"x":[1,5,15,"bad",np.nan]}),"x",bins=[0,10])`.
- **Evidence:** 15, `"bad"` and NaN all become `<empty>` (3 rows).
- **Expected:** a separate `<out_of_range>` label, or a count in the limitations. Source: `pd.cut` semantics, where NaN means outside the edges.
- **Business impact:** valid high or low values are hidden among missing data.
- **Remediation:** label values that are numeric but out of range separately, and count both kinds.
- **Acceptance:** the fixture gives `{bin:2, <out_of_range>:1, <empty>:2}`.

### NUM-019: the chi-square small-sample warning tests *observed* counts instead of *expected* counts, and rows with a missing category are dropped without being reported

- **Status:** CONFIRMED. **Severity:** P3.
- **Capability:** G4-07.
- **Location:**
  - `statistics/association.py:129`, `if (table < 5).sum() > 0`, where `table` is the observed table.
  - `:62`, where `crosstab(dropna=True)` is used and the result has no `n` field.
- **Reproduction (p02, p03):**
  - Observed `[[5,5],[5,100]]`: the expected cell (0,0) is 0.87, but `limitations=()`.
  - Observed `[[90,6],[1,5]]`: the warning appears.
  - A frame with 2 of 6 rows having a missing category: the result uses 4 rows and says nothing.
- **Expected:** warn when any expected count is below 5, using the `_expected` value scipy already returns (Cochran's rule). Report `n_used` and `n_dropped_missing`.
- **Business impact:** invalid p-values are presented without a caution.
- **Remediation:** use `expected` from `chi2_contingency`, and add counts to the result.
- **Acceptance:** the first fixture warns, and the result reports `n_used=4, n_dropped=2` for the missing-value fixture.

### NUM-020: the chunked profiler labels its `sum` and `mean` as "exact" but accumulates them naively

- **Status:** CONFIRMED. **Severity:** P3.
- **Capability:** G2-04, chunked path (G1/G2 large-file profiling).
- **Location:** `profiling/chunked.py:10` claims "sum and mean are exact". The accumulation at `:687` is `running.total += number`.
- **Reproduction:** create a CSV with ten values of `0.1` and call `profile_delimited_chunks(path, chunk_rows=1)`.
- **Evidence:**
  - Ten `0.1` values give `sum=0.9999999999999999` and `mean=0.09999999999999999`.
  - The in-memory `StatisticsEngine` gives 1.0 and 0.1.
  - For `[1e16, 1, -1e16]`, both paths give 0.0.
- **Expected:** with `math.fsum`, the ten values sum to 1.0 and `[1e16, 1, -1e16]` sums to 1.0 (mean 0.3333). Source: `math.fsum`, which rounds the exact sum once.
- **Business impact:** chunked and in-memory profiles of the same file disagree, and the "exact" label overstates the guarantee.
- **Remediation:** use compensated (Neumaier) or `fsum`-style accumulation. Alternatively, drop the word "exact" for sum and mean.
- **Acceptance:** both fixtures give the `fsum` values, and chunked and in-memory profiles agree on 0.1×10.

### NUM-021: `compare_segments(weighted=True)` silently drops rows with non-positive weights

- **Status:** CONFIRMED. **Severity:** P3.
- **Capability:** G5-11, G6-06 and G12-03.
- **Location:** `trends/segment_compare.py:218`.
- **Reproduction (p09):** segment a has values (10, 100) with weights (1, −1), and segment b has values (10, 100) with weights (1, 0). The result is `a_value=10, b_value=10`, with no warning.
- **Expected:** a warning plus a count of dropped weights, or a refusal of negative weights, which is the policy that `ScoringInputs` applies.
- **Business impact:** the reported value describes a subset of the segment.
- **Remediation:** count the excluded rows and warn about them.
- **Acceptance:** the warning `nonpositive_weights_excluded:<k>` appears.

### NUM-022: `financial_trend` gives a positive margin ratio when revenue is negative

- **Status:** SUSPECTED (definition choice). **Severity:** P3.
- **Capability:** G12-06.
- **Location:** `trends/financial.py:163-167`.
- **Evidence (p07):** revenue −100 and cost 50 give `margin_ratio=1.5`, which reads as a 150% margin. The case is flagged only through `negative_revenue_rows=1`.
- **Expected:** set the ratio to undefined when revenue is ≤ 0, or add an explicit per-period flag. This is a common accounting convention.
- **Remediation:** apply `ratio.where(revenue > 0)` and list such periods.
- **Acceptance:** the fixture gives `margin_ratio=None` with a flag.

### NUM-023: `percentage_change` and `absolute_change` accept numeric strings

- **Status:** SUSPECTED. **Severity:** P3.
- **Capability:** G5-02 and G5-03.
- **Location:** `trends/compare.py:486-487` (`float(baseline)`).
- **Evidence:** `percentage_change("100","110")` gives `10.0 valid`. The G4 core (`core/arrays.py`) refuses text, which is the deliberate project policy.
- **Remediation:** reject `str` and `bytes`.
- **Acceptance:** the call raises a `ValidationError`.

### NUM-024: a `RelationshipContract` declared ONE_TO_MANY is invalid by default on valid one-to-many data

- **Status:** SUSPECTED (usability, not numeric). **Severity:** P3.
- **Capability:** G7-03 and G7-09.
- **Location:** `contracts/relationship.py:116` (`duplicate_keys="error"`) and `:542-560`.
- **Evidence (p07):** with the default contract, the result is `observed_cardinality='one_to_many'`, `status='invalid'` and violation `duplicate_keys_right` (count 3).
- **Expected:** the declared cardinality should drive the duplicate-key check on the "many" side.
- **Remediation:** derive the duplicate policy from the cardinality.
- **Acceptance:** the default ONE_TO_MANY contract is valid on the fixture.

### NUM-025: `aggregate_by_period(missing_periods="complete")` reports `count = NaN` for inserted gap periods

- **Status:** SUSPECTED. **Severity:** P3.
- **Capability:** G5-06 and G5-14.
- **Location:** `trends/aggregate.py:319-324`.
- **Evidence (p03):** the inserted Feb row is `{'s': nan, 'm': nan, 'n': nan}`. Zero rows were observed, so the count is genuinely 0. `financial_trend` already patches this with `fillna(0)` (`financial.py:155`).
- **Remediation:** fill `count`-type aggregations with 0 for inserted periods. Keep all other aggregations null.
- **Acceptance:** the inserted period has `n=0` and `s=NaN`.

### NUM-026: `multivariate_summary` uses pairwise deletion and does not report a sample size per cell

- **Status:** ACCEPTED_LIMITATION. **Severity:** P3.
- **Capability:** G4-08.
- **Location:** `statistics/multivariate.py:96-106`.
- **Evidence (p02):** a correlation of 1.0 is computed from 4 rows while `n_rows_used=8` is reported. The matrix may also not be positive semi-definite.
- **Remediation:** add a per-pair `n` matrix and a limitation stating "pairwise deletion".

### NUM-027: the Mann–Whitney p-value method (exact or asymptotic, with or without tie correction) is not recorded, and Cramér's V is the uncorrected estimator

- **Status:** ACCEPTED_LIMITATION. **Severity:** P3.
- **Capability:** G4-09 and G4-07.
- **Evidence:**
  - Values match scipy: U = 8.5, p = 0.0252797 with ties, and U = 0, p = 0.1 exact.
  - The result does not say which method scipy chose.
  - Cramér's V has no Bergsma (2013) bias correction, so it is biased upward when n is small.
- **Remediation:** record `method` in assumptions, and optionally offer `bias_correction=True`.

### NUM-028: money is held as float64, and int64 amounts above 2^53 lose precision

- **Status:** ACCEPTED_LIMITATION. **Severity:** P3.
- **Capability:** G12-06 and G3-13.
- **Location:** `trends/financial.py:161-162` (`astype("float64")`).
- **Evidence (p07):**
  - Revenue `[2**53, 1]` (int64) gives `9007199254740992.0`, while the exact total is 9007199254740993.
  - Ten values of 0.1 sum to exactly 1.0 here (pandas' summation is accurate in this case).
- **Remediation:** document this, or keep integer dtypes for integer minor-unit currency.

### NUM-029: percentile ranks fall in (0, 100] rather than [0, 100]

- **Status:** CONFIRMED (documentation only). **Severity:** P3.
- **Capability:** G6-09.
- **Location:** `segmentation/api.py:305`, whose docstring says "in [0, 100]".
- **Evidence (p06):** `[3,1,2,2]` gives `[100, 25, 62.5, 62.5]`. This equals `scipy.stats.percentileofscore(kind="rank")`, so the values are correct. The minimum is 100/n and never 0.
- **Remediation:** fix the docstring to say "(0, 100]; matches percentileofscore(kind='rank')".

---

## Verified correct (independent reference matched)

| Area | Check | Library value | Reference value (source) |
|---|---|---|---|
| G4-01 variance | ddof=1, n=57 normal sample | 7.35619971406087 | 7.35619971406087 (`np.var(ddof=1)`) |
| G4-01 variance | ddof=0 | 7.227143578726468 | 7.227143578726468 (`np.var`) |
| G4-01 std | ddof=1 | 2.71223150082379 | 2.71223150082379 (`scipy.stats.tstd`) |
| G4-01 percentiles | q = 10, 33.3, 90 | 6.73270491, 9.24316651, 14.06233193 | identical (`np.percentile`, linear) |
| G4-01 quartiles | q1/q2/q3 | 8.367223 / 10.314700 / 11.969425 | identical (`pd.Series.quantile`) |
| G4-03 skewness | G1 (bias=False) | −0.07849013425895163 | identical (`pandas.skew`, `scipy.skew(bias=False)`) |
| G4-03 kurtosis | G2 excess | −0.18932079076035935 | identical (`pandas.kurt`, `scipy.kurtosis(bias=False)`) |
| G4-01 geometric mean | positive sample | 9.908800703828698 | identical (`scipy.stats.gmean`) |
| Stability | variance of 1e9 + {0.1 … 0.5} | 0.024999994039539786 | 0.024999994039536944 (exact `Fraction` variance of the stored float64 values; relative error 1e-13) |
| Stability | float32 input 1e4 + {0.1, 0.2, 0.3} | 0.010019620259602863 | identical (float64 variance of the upcast values) |
| G4-04 Pearson | n=57 | 0.42965521864090583 | identical (`scipy.stats.pearsonr`) |
| G4-04 Spearman | n=57 | 0.31151153746435056 | identical (`scipy.stats.spearmanr`) |
| G4-04 Kendall | n=57 | 0.21052631578947373 | identical (`scipy.stats.kendalltau`) |
| G4-04 Pearson | with 1e9 offset | 0.9626907371412556 | identical (pearsonr without offset) |
| G4-05 covariance | ddof=1 | 2.626618888756575 | 2.6266188887565742 (`np.cov`) |
| G4-09 Welch t | n=12 vs 30, unequal variances | t=−0.40353, p=0.68879 | identical (`ttest_ind(equal_var=False)`; hand Welch–Satterthwaite df=38.555) |
| G4-09 Student t | equal_var=True | t=−0.27639, p=0.78367 | identical (`ttest_ind`, df=40) |
| G4-09 Default test | `equal_var=False` (Welch) by default | Welch | appropriate default |
| G4-09 Mann–Whitney | ties | U=8.5, p=0.025279736885893914 | identical (`scipy.stats.mannwhitneyu`) |
| G4-09 Mann–Whitney | small sample, exact | U=0, p=0.1 | identical (`mannwhitneyu(method="exact")`) |
| G4-08 VIF | non-degenerate columns | a=29294043.23, b=1.2492216866 | 29294043.27, 1.2492216866 (sklearn `LinearRegression` R²) |
| Paired NaN policy | `to_float_arrays` drops whole pairs | yes | design reviewed (`core/arrays.py`) |
| G5-03 % change | zero baseline | `undefined_zero_baseline`, abs = +5 | definition |
| G5-03 % change | negative baseline −100 → −50 | +50 abs, −50.0% plus warning | signed relative change 100·(c−b)/b |
| G5-01 PoP | quarter lag 1, month lag 12 (YoY), weekly SUN anchor | 2024Q2 vs Q1 = +100%; 2024-01 vs 2023-01 = 13 vs 1 = +1200%; weekly +100% | hand |
| G5-01 PoP | calendar gap | `undefined_missing_baseline` (no gap compression) | definition |
| G5-04 rolling | after 1e15 spike | std 0.0, mean 1.0, sum 2.0 | exact (pandas rolling is stable) |
| G5-04 rolling | NaN in window, min_periods=1 | sum [1,1,4,7,12], count [1,1,2,2,3] | hand |
| G5-04 rolling | window with no observed values, sum | NaN (not 0) | policy |
| G5-15 naive | cutoff=8, h=3 | [20,20,20] | y[8] (hand) |
| G5-15 seasonal naive | m=4, h=5 | [20,19,21,23,20] | y[T+h−m(⌊(h−1)/m⌋+1)] (Hyndman & Athanasopoulos) |
| G5-15 leakage | rows after the cutoff changed to 999 | forecast unchanged [20,20,20] | no future leakage |
| G5-15 backtest | integer index, h=1 | MAE 1.7272727, RMSE 1.7837652, MAPE 10.416951% | identical (sklearn MAE / root MSE / MAPE×100) |
| G5-15 backtest | h=3 | 30 valid + 3 `missing_actual` | hand (11 origins × 3 − 3 past the end) |
| G5-15 MAPE | any zero actual | `None`, `undefined`, excluded=1 | approved policy, no fake 0% |
| G5-15 MAPE | negative actuals | 15.000000000000002 | identical (sklearn MAPE×100) |
| G6-08 / G3-05 scaling | standard / robust / minmax on [1,2,3,4,100] | allclose = True | sklearn `StandardScaler` / `RobustScaler` / `MinMaxScaler` |
| G3-05 no leakage | fit on train, transform test | [9.79796, 22.04541] | identical (`StandardScaler.fit(train).transform(test)`) |
| G6-09 percentile ranks | [3,1,2,2] | [100, 25, 62.5, 62.5] | `scipy.stats.percentileofscore(kind="rank")` |
| G6-10 weighted mean | [1,2,3], w=[1,1,2] | 2.25 | `np.average` |
| G12-06 financial | revenue all NaN in a period | revenue / margin `None`, incomplete=True | policy (not 0) |
| G12-06 financial | 10 × 0.10 | 1.0 | exact |
| G12-05 scoring inputs | NaN criterion | refused, or excluded with position reported | policy (DEF-001 is not reachable through this path) |
| ML regression | MAE, MSE, RMSE, R² | 0.330553345519, 0.170860669921, 0.413352960460, 0.779929588097 | identical (sklearn; RMSE = `root_mean_squared_error`) |
| ML classification | 3-class macro accuracy / P / R / F1 | 0.766667 / 0.772222 / 0.777066 / 0.764838 | identical (sklearn, `average="macro"`) |
| Preprocessing leakage | facade `train()`: imputer median and scaler mean | median_z = −0.0757838, mean_x = 562.9375 | train-split values −0.0757838 / 562.9375 (full data: −0.0888507 / 565.435) |
| G7 join | 1:m inner join row count | 4 | `pd.merge` = 4 |
| G7 cardinality | observed one_to_many | `one_to_many` | hand |

## Probe index

All probes are under `<scratch>/agent-numeric/`.

| Probe | Findings it backs |
|---|---|
| `p01_stats.py` | descriptive statistics, correlation, tests, Cramér's V, VIF (NUM-001, 011, 014) |
| `p02_misc_stats.py` | exact variance, z-score noise, expected-cell rule, pairwise n (NUM-015, 019, 026) |
| `p03_trends.py` | % change, PoP explosion, weekly anchor, aggregation, partial sums (NUM-005, 008, 010, 013, 025) |
| `p04_signals.py` | trend, seasonality, anomaly bound, rolling (NUM-002, 003, 012) |
| `p05_forecast.py` | naive and seasonal naive, leakage, backtest, MAPE (NUM-004) |
| `p06_seg_transform.py` | segmentation, scaling, text sum, pivot (NUM-006, 015, 016, 017, 018) |
| `p07_join_fin.py` | cross-dataset double count, financial null group key, precision (NUM-007, 009, 022, 024, 028) |
| `p08_ml.py` | sklearn metric parity and preprocessing leakage |
| `p09_more.py` | text sum through G5, null group key, weighted segments, PoP variants (NUM-006, 009, 021) |
| `p10_blast.py` | DEF-G12-001/002 guards in `financial_trend` and `prepare_scoring_inputs` |

The CSV fixtures `c1.csv` and `c2.csv` are used for NUM-020.
