# R2-A: Aggregation semantics (CTO-037 continuation, R2)

- **Branch / worktree:** `r2a-aggregation`, `/home/mohammed/AIDatasetKit-r2a`, from the R1 candidate `87b382c`.
- **Toolchain:** CPython 3.12, pandas 3.0.5 (`~/.venvs/aidk-r1`). Floor-stack spot check: pandas 2.1.4 / numpy 1.26.4 (R1-C's throw-away venv `~/.cache/aidk-r1c-min`, used read-only).
- **Evidence:** `docs/evidence/remediation/R2_A/`: `baseline_failures.out`, `baseline_failures_pandas214_new_cap_003.out`, `tests_after.out`, `tests_after_pandas214.out`, `ruff.out`, `mypy_ratchet.out`, `probes/*.after.out`.
- **New P0 / new release-blocking issue:** none. One new P3 candidate (§8).

## 1. Findings fixed

| Finding | Root cause | Fix (file:function) |
|---|---|---|
| NUM-006 (P1) | The shared engine handed any column to pandas: `sum` on text concatenates (`'100'+'200'='100200'`), `mean/median/std` raise a raw `TypeError`, `sum` on bool counts. | `transform/reshape.py:_require_aggregable`, called by `group_aggregate` and `pivot`. `sum/mean/median/std` require a numeric non-bool column (timedelta, and object columns holding only numbers or `Decimal`, are accepted); otherwise `ValidationError` before aggregation. `count/min/max` unchanged. |
| DEF-G12-002 (P2) | `_pandas_agg` mapped `sum` to the pandas string `"sum"` (implicit `min_count=0`), so a group with no observed value summed to 0. | `transform/reshape.py:_pandas_agg` / `_aggregate`: `sum` uses `min_count=1` → null (unknown). `_reduction_notes` counts it: `metrics['sum_groups_without_observed_values']`, `metrics['sum_missing_values_skipped']`, warnings `sum_no_observed_values:<name>:<groups>` and `sum_skipped_missing_values:<name>:<rows>`. The observed count stays available through `count` (0 for such a group). Inherited by `group_aggregate`, `pivot`, `aggregate_by_period`, `financial_trend`, `cross_dataset_aggregate` (both surface the metric/warnings). |
| NEW-CAP-003 (P2), R2-A sites | `group_aggregate` called `groupby(..., dropna=False, sort=False)` without `observed=`; pandas 2.1.4 defaults `observed=False` → phantom groups for unused categories (sum 0.0, count 0) and a FutureWarning. | `transform/reshape.py:group_aggregate` passes `observed=True` (pivot already did). `cross_dataset.py` and `trends/aggregate.py` have no own `groupby`; they go through `group_aggregate`. |
| NUM-007 (P2) | `cross_dataset_aggregate` aggregated any joined column; a dimension-side column under 1:m is repeated once per fact row (credit 1000 summed ×3). | `transform/cross_dataset.py:_dimension_columns` + check in `cross_dataset_aggregate`: under `one_to_many`/`many_to_one`, a dimension-side column (including its suffixed name on collision) may only use `min`/`max`; other reductions raise `ValidationError` (`analytical_grain violation`). Shared same-name join keys count as fact side. 1:1 unaffected. New assumption `dimension_columns_limited_to_min_max_under_fanout`. |
| NUM-024 (P3) | `RelationshipContract.duplicate_keys` defaulted to `"error"`, so a declared 1:m was `invalid` on valid 1:m data. | `contracts/relationship.py:RelationshipContract`: new default `"auto"`, resolved in `__post_init__` to `"allow"` for 1:m / m:1 (the cardinality check still requires the "one" side to be unique) and `"error"` for 1:1 / m:m (m:m stays opt-in). The attribute and `to_dict()` hold the resolved value. Explicit values unchanged. |
| NUM-025 (P3) | `_complete_periods` left every metric of an inserted gap period null, including `count`. | `trends/aggregate.py:_complete_periods`: `count` columns are 0 (int64) for inserted periods; every other metric stays null. |
| NUM-022 (P3) | `margin_ratio = margin / revenue` was reported for negative revenue (−100, cost 50 → 1.5, reads as 150%). | `trends/financial.py:financial_trend`: ratio `None` when the period revenue is negative; new field `FinancialTrendResult.negative_revenue_periods` (+ `to_dict` key). Margin kept. |
| NUM-028 (P3, doc) | float64 summation was undisclosed. | `trends/financial.py`: module docstring and a new entry in every result's `limitations` (2**53, cancellation, use integer minor units). |
| NEW-R1C-001 (P2) | `apply_validated_join` short-circuited `EMPTY_VALID` to a 0-row frame without calling `apply_join`, ignoring `how`. | `transform/validated_join.py:apply_validated_join`: always executes `apply_join`; `empty_valid_join_result` warning added via `dataclasses.replace`. `_empty_join_frame` removed. |
| R1-C carry-over: `panel_from_financial` | Notes lacked `result.warnings`. | `visualization/dashboard.py:panel_from_financial` (only this function, assigned by the task): notes now include `result.warnings` and `negative_revenue_period:<period>` notes (group labels digested as before). |
| R1-C carry-over: `group_aggregate` `missing_groups` default | Default `"drop"` silently removed rows with a null key (only a metric). | **Decision: default `"keep"`** (totals conserved; `missing_group_key_rows` metric + `missing_group_key_rows_kept:<n>` warning). Explicit `"drop"` remains and is now reported (`dropped_missing_group_rows:<n>` warning + metric). Rationale: CTO-037 §21 forbids a default that produces misleading totals; "keep" is the same policy already used by `aggregate_by_period`, `financial_trend` and `cross_dataset_aggregate`, so the whole engine now has one default. `pivot` keeps its `"drop"` default (a null label becomes a `""` column under keep) but now warns `dropped_missing_group_rows:<n>`. |

## 2. Tests (test first; baseline FAIL → after PASS)

`tests/unit/test_r2a_aggregation.py`: 61 tests. Baseline (export of untouched 87b382c, pandas 3.0.5): **47 failed, 14 passed**. After: **61 passed** on pandas 3.0.5 and on 2.1.4. The 14 baseline passes are controls (count/min/max on text, numeric 300.0 control, fact-side sums, 1:1 dimension measure, inner/left empty joins, NEW-CAP-003 cases that pandas 3 masks). On pandas 2.1.4 the 4 NEW-CAP-003 tests fail on baseline (`baseline_failures_pandas214_new_cap_003.out`).

| Finding | Tests (oracle) |
|---|---|
| NUM-006 | text × {object, string} × {sum, mean, median, std} refused in group_aggregate; aggregate_by_period × 4; pivot × 4; bool refused; cross_dataset text measure refused; 300.0 numeric control (`float('100')+float('200')`); count/min/max on text kept; Decimal and timedelta sums (hand). |
| DEF-G12-002 | the a2 fixtures for group_aggregate (oracle `groupby.sum(min_count=1)`), aggregate_by_period, pivot (sum null, count 0), cross_dataset left join (cid and seg); metric/warning counts by hand; fully observed sum keeps int64 and no warning. |
| missing_groups | default keeps (Fraction total 1200), explicit drop reported, pivot drop reported. |
| NEW-CAP-003 | group_aggregate, aggregate_by_period, financial_trend, cross_dataset with unused categories; categorical + null key; all under `warnings.simplefilter("error")`. |
| NUM-007 | dimension measure × {sum, count, mean, median, std} refused; fact-side sums equal `merge+groupby`; max allowed; m:1 with suffixed collision; 1:1 allowed. |
| NUM-024 | 1:m and m:1 defaults verified; "one" side still enforced; explicit error kept; 1:1 still invalid; resolved value recorded; bad value refused. |
| NUM-025 / NUM-022 / NUM-028 | gap count 0 int64; ratio None + `negative_revenue_periods`; float64 limitation present. |
| panel_from_financial | warning reaches notes. |
| NEW-R1C-001 | 4 `how` × 2 empty sides vs `pd.merge` (rows, columns, keys); cross_dataset right join keeps facts; declared duplicate/null key policies enforced on the non-empty side. |

**Existing test files changed (each required by a finding):**
- `tests/unit/test_g12_w2_business_analytics.py::test_financial_trend_by_group` asserted `margin_ratio == 1.5` for revenue −10 (the NUM-022 defect). Now asserts `None` and the period in `negative_revenue_periods`.
- `tests/unit/test_r1c_null_group_keys.py::test_categorical_group_with_missing_key_is_kept`: removed R1-C's pandas<3 `skipif` (it existed only because of NEW-CAP-003). It now runs and passes on 2.1.4. This strengthens the test.

**Targeted regression run** (`tests_after.out`, pandas 3.0.5): **1852 passed, 0 failed, 0 skipped**. 36 files: the new file, architecture boundaries, facade, audit end-to-end, golden fixtures, schema contract, current-example contract, api guide, d028 scenarios, chunking equivalence, timeout, G12 W1–W4, G7 W2/W3, R1-B privacy, all four R1-C files, transform reshape/W5/operations/foundation, trends W1–W4, visualization service/regressions/renderer, G9 context, counting.
**pandas 2.1.4** (`tests_after_pandas214.out`): 12 closest files, **541 passed, 0 skipped**.
No golden output changed.

## 3. Audit probes (before → after; `probes/*.after.out`)

Run with `ulimit -v 1500000`, `timeout 120`, `PYTHONPATH=<worktree>`. Probes with a hard-coded `AIDatasetKit-review` path ran through R1-C's `run_redirected.py`. `d1_positive.py` writes its CSV beside itself, so it was run from a scratch copy (nothing under `docs/audit/` was touched).

| Probe | Before (frozen) | After |
|---|---|---|
| `p1_numeric/v07_num006` | `'100200'` (object, string), no warning; mean/median/std raw `TypeError` | first call raises `ValidationError` (probe stops; exit 1 is the expected refusal). Full sequence in `r2a_acceptance`: all 6 text calls `ValidationError`, numeric control 300.0; identical on 2.1.4. |
| `p1_numeric/v08_num007` | credit N=3000 | `ValidationError` (analytical_grain); fact-side rev N=60 S=40 = oracle (`r2a_acceptance`). |
| `p1_numeric/v10_num009` | (R1-C fixed) | unchanged: 1200 of 1200. |
| `numeric_other/a2_def_g12_002` | 0.0 in P1, P2 (×2 + complete), P3 sum (and count 0), P4 (B, E, s2) | NaN everywhere the oracle is NaN; pivot count 0 kept; P4 warnings `sum_no_observed_values:rev:2`; P5/P6 unchanged. |
| `numeric_other/a3` NUM-022 | ratio 1.5 | ratio NaN (None in `to_dict`), limitation present. |
| `numeric_other/a4` | NUM-025 n=NaN; NUM-028 no limitation | n=0; float64 limitation listed. NUM-024 lines unchanged because the probe passes `duplicate_keys` explicitly; the default is covered by tests and `r2a_acceptance` (`verified`). |
| `numeric_other/c1_topics`, `c2_new_candidates` | — | re-run; X1 unchanged from R1-C. |
| `capabilities/nc003` | pandas 2.1.4: W row (sum 0.0, n 0) + FutureWarning in 3 paths | pandas 2.1.4 and 3.0.5: N, S only, no warnings. |
| `R1_C/probes/r1c_new_empty_valid_join` | right/outer 0 rows vs pandas 2 | right/outer 2 = pandas. |
| `d1_positive` (positive guard) | 27 MATCH | 27 MATCH (`d1_verified_positive.after.csv`; PV-27 is the G7 1:m join/fact totals check). PV-28–30 come from `d2` and touch no R2-A module. |

## 4. Compatibility (proposed CHANGELOG)

- `group_aggregate_operation(missing_groups=...)` default changes from `"drop"` to `"keep"`: rows with a null group key now form a null-keyed group. Explicit `"drop"` now also emits `dropped_missing_group_rows:<n>`. The operation's evidence parameters show `"keep"`.
- `sum`, `mean`, `median`, `std` in `group_aggregate`, `pivot`, `aggregate_by_period`, `financial_trend` and `cross_dataset_aggregate` refuse text, boolean and categorical columns with `ValidationError` (was: string concatenation, raw `TypeError`, or a count of `True`).
- A `sum` over a group/cell/period with no observed value is now null instead of `0` (all paths above). New metrics `sum_groups_without_observed_values`, `sum_missing_values_skipped`; new warnings `sum_no_observed_values:<name>:<n>`, `sum_skipped_missing_values:<name>:<n>`, `non_finite_values:<name>:<n>`, `missing_group_key_rows_kept:<n>` (group_aggregate). `cross_dataset_aggregate` now repeats engine warnings.
- Categorical group keys never produce groups for unused categories, on every supported pandas (was: phantom rows on pandas < 3).
- `cross_dataset_aggregate` refuses reductions other than `min`/`max` on dimension-side columns under one-to-many / many-to-one.
- `RelationshipContract.duplicate_keys` default is `"auto"` (resolved: `"allow"` for 1:m and m:1, `"error"` otherwise). Declared 1:m / m:1 contracts on valid data now validate as `verified` by default.
- `apply_validated_join` with one empty side now returns pandas' row set for `how` (left/right/outer keep the non-empty side) and enforces the declared `duplicate_keys` / `null_keys` on the non-empty side (previously always 0 rows and no key checks).
- `aggregate_by_period(missing_periods="complete")`: `count` metrics of inserted periods are `0` (int64), not null.
- `financial_trend`: `margin_ratio` is `None` for negative-revenue periods; new `negative_revenue_periods` field and `to_dict` key; a fourth limitation (float64 precision).
- `panel_from_financial` notes include the result's warnings and `negative_revenue_period:` notes.

No schema version moved (audit 1.6, context 1.0, run-record 1.0); schema-contract and golden tests pass. No new dependency. No exception class or facade signature change.

## 5. Proposed limitations (replace the DEF-G12-002 bullet and the R1 `group_aggregate` sentence)

- Replace "`group_aggregate` keeps its documented `missing_groups` parameter; its default is reviewed in R2." with: "`group_aggregate` and `pivot` take `missing_groups`. `group_aggregate` defaults to `"keep"`; `pivot` defaults to `"drop"`. An explicit drop is counted and named in a `dropped_missing_group_rows:<n>` warning."
- Replace the DEF-G12-002 bullet with: "**Aggregations skip missing values.** A `sum` over a group with no observed value is missing, not 0, and is counted in `sum_no_observed_values:<name>:<n>`. A partly observed group sums its observed values only; the skipped values are counted in `sum_skipped_missing_values:<name>:<n>`. Use `count` for the observed count, or `financial_trend`, which reports a period total only when every row carries it."
- Add: "**Amounts are float64.** Integers above 2**53 lose units and a small difference between very large amounts can cancel (NUM-028). Use integer minor units or exact arithmetic outside the library when that matters. `Decimal` object columns are summed exactly by `group_aggregate`, but `financial_trend` converts to float64."
- Add: "**Cross-dataset aggregation** reduces dimension-side columns only with `min`/`max` under one-to-many / many-to-one; aggregate dimension measures on the dimension table."

## 6. Remaining limitations / not done

- **NEW-CAP-003 occurrences outside R2-A files:** `trends/signals.py:184,293,394`, `trends/compare.py:267,272,413`, `trends/rolling.py:145` (R2-B); `segmentation/api.py:238` (R2-C). Also, not in the audit list: `contracts/relationship.py:562-563` (`validate_relationship` key counts), `contracts/discovery.py:407-408`, `transform/cleaning.py:290`. See §8.
- `validate_relationship` still reports `projected_join_rows=0` for EMPTY_VALID whatever `how` is. That is a relationship.py change outside the NUM-024 scope.
- `pivot` keeps the `"drop"` default (now reported, not silent).
- The `non_finite_values` warning reports inf; it does not refuse. Results containing inf are not marked valid because these handlers have no status.
- Bool columns are refused for `mean` too. A proportion-of-true now needs an explicit cast. This is a deliberate no-silent-coercion choice.

## 7. Coordination requests

1. **R2-B / R2-C:** pass `observed=True` at the sites listed in §6.
2. **Owner of `contracts/relationship.py` (validation) / `discovery.py` / `cleaning.py`:** same fix, see §8.
3. **Integrator:** limitations and CHANGELOG text in §4–§5. `docs/limitations.md:202` currently says the default "is reviewed in R2"; this report decides it.

## 8. New finding (candidate) and severity reassessments

- **NEW-R2A-001 (proposed P3):** `validate_relationship` on categorical keys with unused categories, pandas 2.1.4: `matched_key_count` is 4 (oracle 2), plus 2 FutureWarnings. Status and orphan counts are correct. Repro: `probes/r2a_new_cap_003_other_sites.py` / `.after.out` (pandas 3.0.5 gives 2). Same root cause as NEW-CAP-003, at `contracts/relationship.py:562-563`, which is outside the NUM-024 scope. Not fixed here.
- **NUM-006:** P1 confirmed (reproduced before the fix); fixed. **NEW-R1C-001:** P2 confirmed; fixed. The others are as registered.

## 9. mypy / ruff

- `scripts/mypy_ratchet.py`: **102 errors in 28 files, baseline 102, 0 new** (exit 0). One transient new error (pivot `droplevel` on an `Index` typed by the new `_aggregate`) was fixed with a `cast(pd.MultiIndex, ...)`. No baseline row removed.
- `ruff check aidatasetkit tests`: all checks passed.

## 10. Capabilities: are all mandatory criteria now satisfied?

Every answer is subject to the integrator's merged full suite, the 3-OS and minimum-stack CI, and the independent review CTO-037 §1 requires.

| Capability | Findings closed here | Satisfied? |
|---|---|---|
| G3-12 Group-by | NEW-CAP-003 (group_aggregate), DEF-G12-002 | **Yes** for every open finding listed against it; no other open row. |
| G3-13 Aggregation | NUM-006, DEF-G12-002, NEW-CAP-003, NUM-028 disclosed | **Yes** for every listed finding (NUM-028 is a disclosed limitation). |
| G3-14 Pivot / reshape | DEF-G12-002 (pivot), NUM-006 for pivot | **Yes**; SEC-003 was fixed in R1-C. |
| G5-06 Time aggregation | NUM-006, DEF-G12-002, NUM-025, NEW-CAP-003 | **No**: NUM-013 (doc, R2-B) is still open against G5-06. |
| G7-01 Joins | NEW-R1C-001 | **Yes** for the listed finding. NEW-R2A-001 touches validation counts (G7-03 rather than G7-01) and is not release-relevant for G7-01. |
| G7-09 Cross-dataset aggregation | NUM-006, NUM-007, DEF-G12-002, NUM-024, NEW-R1C-001 | **Yes** for every listed finding. The "grain-safe" claim is now enforced for dimension measures. |
| G12-06 Revenue/cost/margin | NUM-022, NUM-028 (disclosed), NEW-CAP-003 (via the engine) | **Yes** for every listed finding. |

## 11. Commits (`r2a-aggregation`)

`e77c293` test(r2a) failing tests · `009523f` fix(reshape) · `9c7cb2e` fix(cross-dataset) NUM-007 · `0c95a3a` fix(contracts) NUM-024 · `8342df3` fix(validated-join) NEW-R1C-001 · `b8922a2` fix(trends) NUM-025 · `c602a12` fix(financial) NUM-022/028 + panel · test(r1c) skip removal · fix(reshape) mypy cast · docs(r2a) evidence and report.
