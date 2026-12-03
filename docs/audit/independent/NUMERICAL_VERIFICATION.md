# Numerical and Scientific Verification (CTO-036 §6, §9, §13)

```text
RUNTIME        = 14b4003 (frozen; identical tree in the review worktree)
ORACLES        = scipy (chi2_contingency, contingency.association, linregress, ttest_ind, mannwhitneyu,
                 stats moments), numpy, sklearn (metrics, scalers, VIF via LinearRegression),
                 pandas primitives (groupby/merge/resample), fractions.Fraction, math.fsum, hand arithmetic.
                 The library's own output was never used as the expected value.
EVIDENCE       = evidence/p1_numeric/ (P1 set), evidence/numeric_other/ (P2/P3, §9 topics, §13 positives)
REVIEWER       = Claude Opus 5.5; same model family as the implementer
GATE           = NUMERICAL_VERIFICATION_GATE: FAIL (8 open P1 numerical/financial defects)
```

## 1. The ten P1 numerical findings from the internal audit, plus DEF-G12-001

| ID | Verdict | Severity | Independent reproduction (expected → actual) | Convention or error? |
|---|---|---|---|---|
| DEF-G12-001 | REGRADED | P1 → **P2** | numpy NaN-propagating sum `[3,NaN,NaN,NaN]` → `[3,2,3,2]` | An error. It is disclosed (limitations.md:196-200, D-045) and guarded on G12-05, so it is not blocking. |
| NUM-001 | CONFIRMED | **P1** | For a perfect 2×2, scipy `association(correction=False)` gives V = 1.0; the library gives 0.8. `[[20,10],[12,18]]` gives 0.26726 vs 0.23385. 2×3 and 4×5 tables match exactly. | V is a **mathematical error**: V is defined from the Pearson χ². The χ² Yates correction is a legitimate convention but undisclosed (P2-level gap). |
| NUM-002 | REGRADED | P1 → **P2** | `linregress` slope 100 / 1e-9 → `constant_series`, magnitude 0.0. A spread below 1e-5 of the level is called constant. | An error, but the status is non-`valid`. |
| NUM-003 | CONFIRMED | **P1** | Slope on the real time axis 1.0 → 1.6; seasonality 1.0 → 0.593. Both reported `valid`. | An error: time is compressed. |
| NUM-004 | REGRADED | P1 → **P2** | `backtest_forecast` gives 0 of 11 valid evaluations for month-end, weekly and intraday data. | It fails closed (no wrong number is reported). |
| NUM-005 | CONFIRMED | **P1** | Duplicate (period, group) rows are cross-joined: 6 rows become 12, and the result is +10900 % `valid`. | An error. |
| NUM-006 | CONFIRMED | **P1** | `sum` on text gives "100"+"200" = "100200", with no warning. | An error. |
| NUM-007 | PARTIALLY_CONFIRMED | P1 → **P2** | A dimension-side measure is summed once per fact row: 3000 vs 1000. Only with a caller-declared grain. | An error, on a caller-misuse path. |
| NUM-008 | CONFIRMED | **P1** | Sums are taken around missing values: −50 % reported `valid`. | An error. |
| NUM-009 | CONFIRMED | **P1** | Rows with a null `group_by` are dropped. In `financial_trend`, a revenue row of 1000 vanishes with no incomplete flag. | An error: silent data loss. |

Full records, with source lines, fixes and acceptance criteria: `evidence/p1_numeric/REPORT.md`.

## 2. P2 and P3 numerical findings (`evidence/numeric_other/REPORT.md`)

**Verdicts on the 23 IDs in scope:**
- 19 CONFIRMED.
- 2 PARTIALLY_CONFIRMED:
  - NUM-022: the margin ratio follows the documented `margin/revenue` definition.
  - NUM-025: NaN counts for filled periods are deliberate and come with a warning.
- 1 REGRADED: NUM-013, from P2 to P3. A week ending on Monday is a convention, and the output labels show the date range.
- 0 refuted.
- TD-MYPY-005 = NUM-010, counted once.

**Disclosure gaps found along the way:**
- **DEF-G12-002** (an all-missing group sums to 0): confirmed on 4 paths. limitations.md discloses only 2 of them. The pivot path and `cross_dataset_aggregate` are undisclosed.
- **NUM-020:** `limitations.md` and `chunked.py` call the chunked sum and mean "exact". The naive accumulation contradicts that; checked against `math.fsum` and `Fraction`.

**New findings:**
- **NEW-NUMOTHER-001, P1.** `cross_dataset_aggregate` drops fact rows that have no matching dimension row.
  - Input revenue is 1070. The output is 70, with status `verified` and no warning, also under `how="right"`.
  - The opt-in `require_referential_integrity=True` refuses correctly. The default does not.
- **NEW-NUMOTHER-002, P2.** `compare_segments`:
  - reports a weighted mean of inf as `valid`;
  - silently converts "1,000" to missing.
- **NEW-NUMOTHER-003, P3.** `result_payload.non_finite_cells` counts inf but not NaN.
- **NEW-CAP-002, P2** (capability domain): `forecast`'s `_training_slice` falls back to comparing the cutoff as text.
  - With cutoff `"9"` on an integer order, it trains on all 20 rows, 11 of them after the cutoff, and reports `valid`.
  - A tz-naive cutoff on tz-aware dates becomes exclusive.
- **NEW-CAP-003, P2:** on the supported minimum, pandas 2.1.4, `group_aggregate` and `aggregate_by_period` emit unused categorical levels as groups with sum 0.0, because `observed=True` is missing. pandas 3 is correct.

## 3. §9 topic coverage

| Topic | Result | Finding(s) |
|---|---|---|
| Missing-value semantics | Defective on several engines: sums around NaN, zero-fill, and NaN dropped then re-indexed. | NUM-003, NUM-008, DEF-G12-001/002 |
| Invalid values, NaN and inf | inf gives `valid` NaN / ±inf changes; degenerate tests report `ok`; inf weighted means. | NUM-010, NUM-011, NUM-017, NEW-NUMOTHER-002 |
| Cramér's V and χ² correction | V is wrong on 2×2 tables. Yates on χ² is a legitimate but undisclosed convention. | NUM-001, NUM-019, NUM-027 |
| Constant / near-constant series, large offset, small scale | Called "constant" below a relative spread of 1e-5. Float noise is scaled to ±1.41. | NUM-002, NUM-015 |
| Month-end, weekly and intraday data, missing periods | The backtest fails closed on these. Week anchors are a convention. Gap filling is deliberate. | NUM-004, NUM-013, NUM-025 |
| Duplicate keys | Cross-joined in period-over-period. | NUM-005 |
| Time-aware trend | Index-based after dropping NaN. | NUM-003 |
| Group aggregation, null group keys | Null keys are dropped silently; phantom categorical groups appear on pandas 2.1.4. | NUM-009, NEW-CAP-003 |
| Financial totals; revenue / cost / margin | Matches exact `Fraction` arithmetic when inputs are complete. Breaks on null keys, orphan rows, and text columns. | NUM-009, NEW-NUMOTHER-001, NUM-006, NUM-022 |
| Dimension-side aggregation; fact-table grain | A dimension-side sum is multiplied per fact row; orphan fact rows are dropped. | NUM-007, NEW-NUMOTHER-001 |
| Deterministic scoring | Zero-fill (disclosed). Otherwise deterministic, and byte-identical across processes. | DEF-G12-001; PV-30 |
| Weighted metrics | `median` returns a weighted mean; signed weights and inf are accepted; non-positive weights are dropped silently. | NUM-016, NUM-021 |

## 4. §13 positive evidence: what works

The internal audit claimed 45 matched reference checks; its table has 48 rows, some of them policy checks. Of these, **30 were re-executed independently on new fixtures: 30 / 30 MATCH** (`evidence/numeric_other/verified_positive.csv`).

**Areas re-verified:**
- **Core statistics:** variance, standard deviation, percentiles, skewness and kurtosis, geometric mean, variance at a 1e9 offset checked against exact `Fraction`, Pearson, Spearman, Kendall, covariance, Welch and Student t, Mann–Whitney (with ties and exact), and VIF.
- **Segmentation and weighting:** percentile ranks and the weighted mean.
- **Forecasting:** backtest MAE, RMSE and MAPE; seasonal naive (Hyndman); no leakage of future rows.
- **Scaling:** standard, robust and min-max scaling; fit on train, transform test.
- **ML metrics:** regression and 4-class classification metrics against sklearn.
- **Joins:** row counts and totals for a 1:m join.
- **Preprocessing leakage:**
  - The imputer and scaler are fitted on the training split only: train median 3.76, against 2501.2 on the full data.
  - Perturbing the evaluation rows leaves every fitted statistic bit-identical.
- **Determinism:** identical sha256 across two processes run with different PYTHONHASHSEED values.

**Conclusion:**
- The core statistics, ML metrics and leakage protections are numerically correct.
- The defects sit in the **business-shaped aggregation and time-series layers**: missing values, keys, grain and degenerate inputs. Those are exactly the edge cases the certification fixtures avoided.

## 5. Gate

**NUMERICAL_VERIFICATION_GATE = FAIL.** The open, release-blocking numerical and financial P1 findings are NUM-001, NUM-003, NUM-005, NUM-006, NUM-008, NUM-009 and NEW-NUMOTHER-001. Re-run every probe in `evidence/p1_numeric/` and `evidence/numeric_other/` after the R2 remediation.
