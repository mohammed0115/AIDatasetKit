# R2-C remediation report: statistics and metrics

- **Branch:** `r2c-statistics`, based on `r1-candidate` @ 87b382c. Worktree `/home/mohammed/AIDatasetKit-r2c`.
- **Commits:** 8621c79 (statistics + scaling), 9bcab04 (chunked sum), 5cf21dc (segmentation + segment compare), plus a final commit (nullable-integer hardening in `to_numeric_strict`, evidence, this report).
- **Independence:** written by the CTO agent, the same model family as the implementer and the CTO-036 auditor. A review by a different model family or a human is still required (CTO-037 §1).
- **New P0 or release-blocking issue:** none found.

## Summary

| Finding | Sev | Result | Root cause → fix (file:function) |
|---|---|---|---|
| NUM-001 | P1 | FIXED | `chi2_contingency` default Yates correction fed into V. `statistics/association.py:cramers_v` now uses the uncorrected Pearson chi-square; perfect 2x2 = 1.0, equal to scipy `association(correction=False)` within 1e-12 on 2x2/2x3/4x5. The chi-square/p convention (Yates on dof=1, the scipy and R default) is kept as the default, is now a parameter (`chi_square_independence(..., correction=True)`, `categorical_association(..., correction=True)`), and is recorded in `assumptions` (`yates_continuity_correction_applied` or `no_continuity_correction`, plus `cramers_v_uncorrected_pearson_chi2`). Zero-marginal tables now raise `ValidationError`, not scipy `ValueError`. |
| NUM-011 | P2 | FIXED | scipy inf/NaN passed through as `ok`. `statistics/comparison.py:_finished` makes a non-finite statistic or p-value `status="undefined"` with warning `non_finite_test_result` and `None` in place of inf/NaN. `ttest_independent` also treats two effectively-constant samples as undefined. scipy `RuntimeWarning`s no longer leak (they did on baseline, even for a valid one-constant-sample Welch test). |
| NUM-014 | P2 | FIXED | `ss_tot == 0 → VIF 1.0`. `statistics/multivariate.py:multivariate_summary` skips constant (or noise-constant) columns, adds a limitation naming the column and warning `vif_undefined_constant_column:<name>`. |
| NUM-015 | P2 | FIXED | Exact `== 0` spread tests. New `statistics/guards.py:is_effectively_constant` (scikit-learn's scale-relative `_is_constant_feature` bound, on max-abs-normalised values, no absolute floor). Used by `require_variation` (z-scores, skewness, kurtosis, correlation) and `transform/scaling.py:_fit_stats` (all three methods → constant policy; `constant="zeros"` records `"constant": 1.0` and transforms to 0). |
| NUM-016 | P2 | FIXED | `segmentation/api.py:weighted_metric`: unknown `metric` → `ValidationError`; inf value/weight → `undefined` + `non_finite_input`; overflow → `undefined` + `non_finite_result`; negative weight → `ValidationError`; text → `ValidationError` (never coerced); missing pairs counted (`missing_pairs_excluded:<n>`). |
| NUM-017 | P2 | FIXED | `segmentation/api.py:composite_metric`: unknown `reduce` → `ValidationError`; NaN/inf component or weight → `undefined` + `non_finite_input`; overflow → `undefined` + `non_finite_result`; text → `ValidationError`; sums use `math.fsum`. |
| NEW-NUMOTHER-002 | P2 | FIXED | `trends/segment_compare.py:_segment_stat`: values and weights go through `to_numeric_strict` (text refused); any inf in a segment's values or weights → statistic `None` (statuses not `valid`) + warning `non_finite_values:<col>:<a\|b>=<n>`; non-finite result → `None` + `non_finite_result:<col>:<side>`. |
| DEF-G12-001 | P2 | FIXED | `segmentation/api.py:deterministic_score` gains `missing: "refuse" \| "zero" = "refuse"`. Default refuses missing; `"zero"` is explicit and records `result.attrs["missing_values_treated_as_zero"] = {col: n}`. Text, inf, non-finite weights and score overflow are always refused. `ScoringInputs.score` is unaffected (prepared inputs are complete). |
| NEW-CAP-003 (segmentation/api.py:238 only) | P2 | FIXED (this occurrence) | `profile_segments` groupby now passes `observed=True`: result identical on pandas 2.x and 3.x. Other occurrences (reshape, signals, compare, rolling) belong to R2-A/R2-B. |
| TD-MYPY-006 | P3 | FIXED | `percentile_ranks` maps `"ordinal"` → pandas `"first"` (scipy `rankdata` naming) and refuses unknown methods with `ValidationError`. mypy baseline error removed. |
| NUM-018 | P3 | FIXED | `assign_numeric_bins` labels `<missing>`, `<non_numeric>`, `<out_of_range>` separately (inf counts as out of range), each counted in limitations and warnings. |
| NEW-CAP-001 | P3 | FIXED | `assign_numeric_bins` validates bins (bool, non-increasing, duplicate, NaN or inner-inf edges, label count/uniqueness/reserved names, no finite value for integer bins) and wraps any `pd.cut` `TypeError`/`ValueError` in `ValidationError`. Integer bins span finite values only (inf no longer crashes `pd.cut`). |
| NUM-019 | P3 | FIXED | Small-sample warning now uses scipy `expected_freq` (`small_expected_counts`, limitation states the minimum). New fields `n_used`, `n_excluded_missing` and warning `rows_with_missing_category_excluded:<n>`. |
| NUM-020 | P3 | FIXED (code) + doc text proposed | `profiling/chunked.py`: `_ExactSum` (Shewchuk partials, as `math.fsum`) replaces `running.total += x`. Sum equals `math.fsum` and `Fraction`; overflow → `None`. Module docstring corrected. `docs/limitations.md:96` text proposed below (not edited). |
| NUM-021 | P3 | FIXED | Non-positive and missing weights in weighted `compare_segments` are counted (`non_positive_weights_excluded:<col>:<side>=<n>`, `missing_weights_excluded:...`). |
| NUM-029 | P3 | FIXED | `percentile_ranks` docstring now says `(0, 100]`, minimum `100/n`, equals `percentileofscore(kind="rank")`. |

## Tests

- **New:** `tests/unit/test_r2c_statistics.py` (32 tests) and `tests/unit/test_r2c_segmentation_metrics.py` (42 tests); 74 in all. Oracles: scipy (`association`, `chi2_contingency`, `expected_freq`, `ttest_ind`, `mannwhitneyu`, `zscore`, `percentileofscore`, `rankdata`), numpy (`average`, `corrcoef`), `math.fsum`, `fractions.Fraction`, `pandas.cut` and `groupby(observed=True)`, hand counts.
- **Baseline (untouched 87b382c, git archive):** 62 failed, 13 passed of 75 (74 new tests + the amended existing test). The 13 baseline passes are positive controls (for example V on 2x3/4x5 already equal to scipy; non-degenerate Welch equals scipy). `docs/evidence/remediation/R2_C/baseline_failures.out`.
- **After:** all 74 new tests pass. Targeted regression run (new tests + every existing test file for the touched modules + architecture boundaries + golden/schema/example contracts, 39 files): **1601 passed, 0 failed, 0 skipped** (`R2_C/tests_after.out`).
- **Existing test changed (required by DEF-G12-001):** `tests/unit/test_g12_w2_business_analytics.py::test_raw_deterministic_score_zero_fill_is_why_inputs_exist`. It pinned the defect (`[4, 0, 3, 5]` by silent zero-fill). It now asserts that the default raises `ValidationError`, and that the explicit `missing="zero"` still gives `[4, 0, 3, 5]` and records `{"rating": 1}`. Not weakened: it checks strictly more.
- No golden output changed.
- **Lint/types:** `ruff check aidatasetkit tests` clean (`R2_C/ruff.out`). `mypy_ratchet.py`: 101 errors vs baseline 102, no new errors; the removed one is TD-MYPY-006 (`R2_C/mypy_ratchet.out`; exit 1 only because the baseline has a stale entry; `--update` left to the integrator).

## Probes (before → after)

The frozen probes insert `/home/mohammed/AIDatasetKit-review` at `sys.path[0]`. They were run unchanged through `R2_C/probes/run_probe.py`, which imports the worktree's `aidatasetkit` first (each `.after.out` prints the loaded path). Probes `v01`, `a3`, `b2`, `c2` now stop at the first refusal, which is the intended behaviour. To show every fixture, `R2_C/probes/r2c_reprobe.py` re-runs each CTO-036 fixture in its own try/except (`r2c_reprobe.after.out`).

| Fixture | Before (CTO-036) | After |
|---|---|---|
| V [[5,0],[0,5]] / [[20,10],[12,18]] | 0.8 / 0.233854 | 1.0 / 0.2672612419124244 (= scipy, diff ≤ 1e-12) |
| chi2/p perfect 2x2 | 6.4 / 0.0114, undisclosed | 6.4 / 0.0114 + `yates_continuity_correction_applied`; `correction=False` → 10.0 / 0.001565 (= scipy) |
| [[5,5],[5,100]] warning | `limitations=()` | `small_expected_counts` (scipy min expected 0.87) |
| missing categories | 18 of 20 rows, no n | `n_used=18`, `n_excluded_missing=2` + warning |
| t const diff / const same / MWU all tied | `ok` -inf 0.0 / `ok` nan nan / `ok` p nan | `undefined` + `non_finite_test_result`, non-finite fields `None` |
| VIF constant k | `('k', 1.0)`, `limitations=()` | k omitted; limitation + `vif_undefined_constant_column:k`; a, b = 2.978111665 (= closed form 1/(1−r²)) |
| z-scores / fit_table_scaler on [0.3, 0.1+0.2, …] | ±1.2247 / ±1.4142 | `DomainError` / `ValidationError`; `constant="zeros"` → zeros |
| weighted_metric median / inf / inf weight / signed / text | ok 34.333 / ok inf / ok nan / ok −9997 / text dropped | ValidationError / undefined / undefined / ValidationError / ValidationError |
| composite NaN / bogus reduce / inf / NaN weight | ok nan / ok 1.5 / ok inf / ok nan | undefined / ValidationError / undefined / undefined; strict JSON serialises |
| bins [1,5,15,'bad',NaN] | `<empty>: 3` | `<out_of_range>`, `<non_numeric>`, `<missing>`: 1 each + counted warnings |
| percentile_ranks method="ordinal" / doc | pandas ValueError / "[0, 100]" | works (= scipy rankdata ordinal) / "(0, 100]" |
| deterministic_score [1,NaN,"x",None] | [3,2,3,2] silent | ValidationError (text); [1,NaN] → ValidationError; `missing="zero"` → [1,0] + count 1 |
| compare_segments [1, inf] weighted / unweighted / "1,000" | inf valid / 1.0 (inf dropped silently) / 2.0 valid | None + `non_finite_values:v:a=1`, statuses not valid (both) / ValidationError |
| compare_segments weights [1,−1 | 1,0] | 10/10, `warnings=()` | 10/10 + `non_positive_weights_excluded:v:a=1`, `...:b=1` |
| chunked sum 0.1×10 / [1e16,1,−1e16] | 0.9999999999999999 / 0.0 | 1.0 / 1.0 (= fsum = Fraction) |

**Positive reference checks:** `d1_positive.py` and `d2_leakage_determinism.py` were copied into `R2_C/probes/` (sys.path line pointed at the worktree; the frozen copies are untouched) and re-run: **30/30 MATCH** (`R2_C/probes/verified_positive.csv`), including PV-13..19 (t-test, MWU, VIF, percentile ranks, weighted mean), PV-23/24 (scaling vs sklearn) and PV-30 (byte determinism).

## Compatibility changes (Proposed CHANGELOG)

- `cramers_v` / `categorical_association`: Cramér's V on 2x2 tables is now the standard uncorrected value (previously understated by the Yates correction; a perfect association read 0.8, now 1.0). Larger tables unchanged.
- `chi_square_independence(table, *, correction=True)` and `categorical_association(..., *, correction=True)`: new keyword; default output unchanged. Results record the continuity-correction convention in `assumptions`.
- `CategoricalAssociationResult`: new fields `n_used`, `n_excluded_missing`, `warnings`; the small-sample limitation now tests expected counts.
- `cramers_v` / `chi_square_independence` raise `ValidationError` (not scipy `ValueError`) for a table with an empty row or column, a non-2-D, negative or non-finite table.
- `ttest_independent` / `mann_whitney_u`: degenerate inputs return `status="undefined"`, `warnings=("non_finite_test_result",)`, and `None` for non-finite values (previously `ok` with ±inf/NaN). New field `warnings`.
- `multivariate_summary`: a constant column has no VIF entry (previously 1.0); new field `warnings`.
- z-scores, skewness, kurtosis, correlation and `scale_columns` / `fit_table_scaler` / `scale_frame` treat a column whose spread is only float rounding noise as constant (refused by default). A constant column fitted with `constant="zeros"` stores `"constant": 1.0` in its stats.
- `weighted_metric`: refuses unknown `metric`, negative weights and text; inf → `undefined`; missing pairs counted; new field `warnings` on `WeightedMetricResult`.
- `composite_metric`: refuses unknown `reduce` and text; NaN/inf/overflow → `undefined`.
- `deterministic_score`: **breaking** — missing values are refused by default; pass `missing="zero"` for the old fill (count recorded in `attrs["missing_values_treated_as_zero"]`). Text and inf are always refused.
- `assign_numeric_bins`: unassigned rows are labelled `<missing>`, `<non_numeric>` or `<out_of_range>` instead of one `<empty>`; invalid bins/labels raise `ValidationError`; inf with integer bins no longer crashes. New field `warnings` on `SegmentAssignment`.
- `percentile_ranks`: `method="ordinal"` works; unknown methods raise `ValidationError`.
- `profile_segments`: unused categories of a categorical segment key are not profiled, on every pandas version.
- `compare_segments`: text value/weight columns raise `ValidationError` (previously coerced to NaN, and numeric strings were coerced to numbers); inf makes the segment statistic `None` with a warning (previously inf `valid` when weighted, silently dropped when unweighted); excluded weights are counted in warnings.
- `profile_delimited_chunks`: column `sum` is correctly rounded (equals `math.fsum`); `mean` = that sum / finite count; `None` on float64 overflow.

## Proposed limitations (integrator owns docs/limitations.md)

1. Replace the DEF-G12-001 bullet (limitations.md:234-237) with: "**`deterministic_score` refuses missing values by default.** `missing="zero"` is an explicit opt-in that counts a missing value as 0 and records the count in `result.attrs["missing_values_treated_as_zero"]`. Text and infinite values are always refused. For 0–100 scoring with a direction, use `prepare_scoring_inputs` and `ScoringInputs.score`."
2. Replace limitations.md:94-96 ("Counts, missing values, … sum, mean, distinct values and duplicate rows are exact.") with: "Counts, missing values, finite and infinite counts, minimum, maximum, distinct values and duplicate rows are exact. The sum is the correctly rounded sum of the finite values (equal to `math.fsum`) and the mean is that sum divided by the finite count; if the sum exceeds the float64 range both are reported as missing."
3. Add under statistics: "**Chi-square on a 2x2 table uses the Yates continuity correction by default** (`correction=True`, the scipy and R convention), and the result says so in `assumptions`. Cramér's V never uses it. The small-sample warning fires when any expected count is below 5."
4. Add: "**Near-constant columns are constant.** A column whose values differ only by floating-point rounding noise (scikit-learn's relative bound) is treated as constant by z-scores, moments, correlation and table scaling."
5. Add: "**Weighted metrics refuse negative weights and text.** `compare_segments(weighted=True)` excludes zero, negative and missing weights and counts them in `warnings`."

## Remaining limitations / not done

- `compare_segments` reports a non-finite segment statistic through `compare.py` statuses, which read `undefined_missing_baseline` / `undefined_missing_comparison`; the precise cause is only in `warnings`. Using `undefined_nonfinite` there belongs to `trends/compare.py` (R2-B, NUM-010).
- NUM-010 (R2-B) still affects G5-11: `absolute_change(1e308, -1e308)` of two finite segment values overflows to −inf `valid` in `compare.py:_compute_pair`.
- Not in my scope and still open: NUM-026 (multivariate pairwise n not reported, P3), NUM-027 (MWU method not recorded, P3).
- `percentile_ranks` ranks ±inf as the extreme values (well-defined ordering, no status field); unchanged.
- Floor stack (pandas 2.1.4) not available locally; only pandas 3.0.5 / numpy 2.5.2 / scipy 1.18.0 were run. APIs used are present in 2.1.4 (`observed=`, `to_numpy(na_value=)`, `pd.cut`, `expected_freq`); integrator CI must confirm.

## Severity reassessments

None. All findings were confirmed as graded. NUM-001's P1 part (V) was an error; the chi-square/p part is a legitimate convention, now explicit and recorded.

## New findings

- **NEW-R2C-001 (proposed P3, not fixed, outside the assigned findings):** `StatisticsEngine(...).sum()` on `[1e16, 1, -1e16]` returns 0.0 (true 1.0), seen in CTO-036 `a3_num016_029.out` line 29 (`engine 0.0`). Plain float summation, no exactness claim found in its docstring, so this is a precision limitation rather than a contradicted claim. Reproduce: `PYTHONPATH=<wt> python -c "import numpy as np; from aidatasetkit.statistics.engine import StatisticsEngine as E; print(E(np.array([1e16,1.0,-1e16])).sum())"`.

## mypy

Removed: `aidatasetkit/segmentation/api.py: [arg-type] Argument "method" to "rank"` (TD-MYPY-006). New: none. 101 vs baseline 102.

## Capabilities (CTO-037 §28: all mandatory criteria)

| Capability | All mandatory criteria now satisfied? | Why |
|---|---|---|
| G4-07 Categorical association | **YES** | Direct failure NUM-001 (P1) fixed and oracle-tested (V = scipy within 1e-12 on 2x2/2x3/4x5); Yates convention explicit and recorded; NUM-019 fixed. Only NUM-027 (P3 limitation, uncorrected V is the standard definition) remains. |
| G4-08 Multivariate summaries | **YES** | NUM-014 fixed; non-degenerate VIF still equals sklearn (PV-17 MATCH). NUM-026 (P3, undisclosed pairwise n) remains open; it does not invalidate the criterion. |
| G4-09 Statistical comparison tests | **YES** | NUM-011 fixed: no degenerate result is `ok`; non-degenerate results equal scipy (PV-13..16 MATCH). NUM-027 (P3) remains. |
| G5-11 Segment A vs B | **NO (on this branch alone)** | NEW-NUMOTHER-002 and NUM-021 fixed here, but NUM-010 (P2, R2-B, `compare.py:_compute_pair`) still lets an overflowing change of two finite segment values be `valid`. YES once R2-B's NUM-010 fix is merged and the integrated suite passes. |
| G6-10 Weighted metrics | **YES** | NUM-016 fixed (all four fixtures refused or flagged; finite cases equal `np.average` and Fraction; PV-19 MATCH). |
| G6-11 Composite metrics | **YES** | NUM-017 fixed: NaN/inf/unknown reduce never `ok`; strict JSON serialises; finite values equal Fraction. |

For every YES, recertification still requires the integrator's full suite, CI on all three OSes (including the pandas 2.1.4 floor job), and the different-family review (CTO-037 §1, §28).
