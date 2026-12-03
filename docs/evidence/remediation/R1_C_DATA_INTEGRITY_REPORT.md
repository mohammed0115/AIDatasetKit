# R1-C: Silent data loss and relational safety (CTO-037 §18–§23)

- **Branch / worktree:** `r1c-data-integrity`, `/home/mohammed/AIDatasetKit-r1c`, from baseline `29a0f99`.
- **Toolchain:** CPython 3.12.14, pandas 3.0.5, numpy 2.5.2 (`~/.venvs/aidk-r1`). Spot check on the declared floor: CPython 3.11.17, pandas 2.1.4, numpy 1.26.4, scipy 1.11.4 (a throw-away venv at `~/.cache/aidk-r1c-min`, outside the worktree).
- **Evidence:** `docs/evidence/remediation/R1_C/`: `baseline_failures.out`, `tests_after.out`, `ruff.out`, `mypy_ratchet.out`, `probes/*.after.out`.
- **New P0 / new release-blocking issue:** none confirmed. One new candidate defect, proposed P2 (§7).

## 1. Findings fixed

| Finding | Root cause | Fix (file:function) |
|---|---|---|
| NEW-TYPE-001 (P1) | `_check_key_dtypes` allowed bool next to numbers because both are "numeric". `_estimate_join_rows` then intersected groupby indexes (`Index([1,2]) ∩ Index([True]) = []`), while `pd.merge` matches `True == 1`. The projection was 0, the merge ran in full, and only the post-merge guard fired, with `configured_limit=None`. | `transform/join.py`: `_check_key_dtypes` + `_key_class`, `_estimate_join_rows` + `_key_count_table` + `_normalised_keys`, `_match_counts`, `apply_join` |
| SEC-003 (P1) | `pivot` projected from observed index combinations but then called `pd.pivot_table(dropna=False)`, which reindexes to the Cartesian product of all index levels. Limits were checked only on the output, and the deadline was never checked inside the handler. | `transform/reshape.py:pivot` (pivot path only) |
| NUM-009 (P1) | `aggregate_by_period` hard-coded `missing_groups="drop"` and did not surface the handler metric. `financial_trend` inherited this. | `trends/aggregate.py:aggregate_by_period`, `trends/financial.py:financial_trend` / `FinancialTrendResult` |
| NEW-NUMOTHER-001 (P1) | `cross_dataset_aggregate` used only `report.is_valid` and discarded the orphan counts. It then aggregated with the default `missing_groups="drop"`, so orphans kept by `how="right"` were dropped as a null group. The status stayed `verified`. | `transform/cross_dataset.py:cross_dataset_aggregate`, `_fact_coverage`, `_reconcile_sums` |

### 1.1 Join guard (NEW-TYPE-001)

**Key families.** `_key_class` puts each key column in one equality family: bool, numeric, text, object (mixed Python objects), datetime, datetime_tz, timedelta, or empty. A categorical takes the family of its categories.
- Paired keys must belong to the same family. Two exceptions: text may pair with object, and an all-null column pairs with anything.
- Otherwise the join is refused with `ValidationError` before any merge. This covers bool vs number, naive vs tz-aware, timedelta vs number, and text vs number.
- Because of this, the raw `ValueError` that pandas raised for datetime vs str (NEW-TYPE-002 / ARCH-002) no longer occurs.

**Projection.** The estimate is the exact `pd.merge` row count.
1. Each side is reduced to one row per distinct key, with its multiplicity.
2. Keys are first normalised the way `pd.merge` compares them: an integer key paired with a float key is compared as float64, and categoricals are compared by value.
3. The two count tables are matched with pandas' own merge, so the key equality is pandas' by construction. Examples: int64 vs uint64 stays exact, and 2^53+1 vs 2.0^53 is cast, exactly as `pd.merge` does.
4. The count-table merge is bounded by `len(left_counts) + len(right_counts)`. A non-bijective equality is refused.
5. The left/right unmatched counts in `JoinResult` now use the same table.

**Post-merge guard.** It is defence in depth only: `limit_name="projected_rows"`, `configured_limit=int(projected)`, and it fires only if `len(merged) > projected`. The old `projected * 1.01 + 1` tolerance is gone.

**Compatibility.**
- **Newly accepted** (pandas supports these): a categorical-of-int key paired with a numeric key.
- **Newly refused, with `ValidationError`:** bool vs number joins, which used to succeed or fail late; object-of-str vs int (already refused before); datetime vs str and naive vs tz-aware (these raised raw `ValueError` before).

### 1.2 Pivot (SEC-003)

**How the pivot is now built:**
1. Rows with missing keys are handled by `missing_groups` as before.
2. The output shape is projected before anything is allocated: observed index rows (`drop_duplicates`) × observed labels (`nunique(dropna=False)`).
3. Values are aggregated per observed `(index…, label)` cell with `groupby(observed=True, dropna=False, sort=False)`.
4. The result is unstacked. The code then checks that the unstacked shape equals the projection, and refuses otherwise.
5. Rows and columns are reordered to first appearance.

**Deadline.** `check_deadline()` runs after the projection, after the groupby, and after the unstack.

**Why the sorted unstack.** pandas' `Series.unstack(sort=False)` mislabels rows when an index level is categorical: on the categorical fixture, (q,2) receives the value of (p,2). The fix therefore uses the default sorted unstack and reorders afterwards; see `probes/r1c_extra_acceptance.after.out`. This is an upstream pandas defect, not a library defect.

**Compatibility.**
- Single-index pivots are unchanged: same values, order and dtypes as the legacy `pivot_table(dropna=False, sort=False)`. This is tested, and edge cases (empty input, count, min, text) were compared against the baseline export.
- Multi-index pivots no longer contain fabricated rows (cells that were all NaN).
- Unused categorical categories no longer become rows or columns.

### 1.3 Null group keys (NUM-009)

**Policy.** New explicit parameter `missing_groups` on `aggregate_by_period` and `financial_trend`. The facade passes it through via `**kwargs`, so there is no facade signature change.
- **`"keep"` (default):** rows with a null group key form their own null-keyed group, so totals are conserved. They are reported in `metrics["missing_group_key_rows"]` and in a `missing_group_key_rows_kept:<n>` warning.
- **`"refuse"`:** `ValidationError`, with counts only.

No exclusion policy is offered, which keeps the design simple. A caller who wants exclusion filters the rows explicitly, so nothing can be excluded without reconciliation.

**Other changes:**
- `parameters["missing_groups"]` is recorded.
- `FinancialTrendResult` gains `missing_group_key_rows: int = 0` and `warnings: tuple = ()`, both appended with defaults. Both appear in `to_dict()`.
- The internal G3 call now always uses `missing_groups="keep"`. The period key is never null.

**Unknown is never zero.** A null-keyed group whose amount is missing shows `revenue`/`margin` = None with `incomplete=True`, and the period is listed in `incomplete_periods` (tested).

**Consumers of the shared engine:** `aggregate_by_period` (direct and through the facade), `financial_trend` (direct and through the facade), and `cross_dataset_aggregate` (§1.4, the other G3 consumer). The dashboard panels were checked by hand: a null series is retained (§6).

### 1.4 Orphan facts (NEW-NUMOTHER-001)

**Tagging.** Fact rows are tagged before the join with a position marker, and dimension rows with a presence marker. Marker names are fresh, so they never collide with real columns. From these markers the result reports exact counts for every `how`:
- `fact_input_rows`;
- `fact_rows_aggregated`;
- `unmatched_fact_rows`, split into `unmatched_fact_rows_retained` (in the null-key group) and `unmatched_fact_rows_excluded` (dropped by the join, including null keys under `null_keys="drop"`);
- `missing_group_key_rows`.

**Double counting.** A fact position that appears twice after the join is refused as double counting (`ValidationError`).

**Policy.** New parameter `unmatched_facts`:
- **`"report"` (default):** the aggregation follows the declared `how`. Warnings: `unmatched_fact_rows:<n>`, `unmatched_fact_rows_excluded_by_join:<n>` and `unmatched_fact_rows_in_missing_key_group:<n>`.
- **`"refuse"`:** `ValidationError`, with counts only.

**Status.** New field `CrossDatasetAggregateResult.status`:
- `"fact_coverage_incomplete"` whenever any fact row is unmatched;
- otherwise the relationship status (`verified` or `empty_valid`).

`to_dict()` exposes `status`. Note that `relationship.status` is still the contract-validation verdict, which is `verified` when orphans are allowed; the result-level `status` is the one that answers "verified aggregate?".

**Reconciliation.** New field `reconciliation[name]`, for every `sum` over a numeric fact column:
- `input_known_total`, `aggregated_known_total` and `excluded_known_total`, computed with `math.fsum`;
- `input_unknown_rows`, `aggregated_unknown_rows` and `excluded_unknown_rows`.

Missing amounts are counted, never summed as zero.

**Null group keys** are kept here too (`missing_groups="keep"`). A matched fact whose dimension attribute is null is no longer dropped silently.

**Results on the 1070 → 70 fixture** (inner and left: 70 aggregated + 1000 excluded; right and outer: 30 / 40 / null 1000):

| how | aggregated rows | excluded rows | retained in null group | aggregated total | excluded total | status |
|---|---:|---:|---:|---:|---:|---|
| inner | 3 | 2 | 0 | 70 | 1000 | fact_coverage_incomplete |
| left | 3 | 2 | 0 | 70 | 1000 | fact_coverage_incomplete |
| right | 5 | 0 | 2 | 1070 | 0 | fact_coverage_incomplete |
| outer | 5 | 0 | 2 | 1070 | 0 | fact_coverage_incomplete |

`fact_side="left"` with `MANY_TO_ONE` is tested as well.

## 2. Tests (test first; baseline FAIL → after PASS)

The baseline run on the untouched 29a0f99 gave **137 failed, 261 passed** of 398 (`baseline_failures.out`). After the fixes, all **398 pass** on pandas 3.0.5.

| File | Tests | Failed on baseline | After |
|---|---:|---:|---|
| `tests/unit/test_r1c_join_guard.py` | 353 | 96 | 353 pass |
| `tests/unit/test_r1c_pivot_observed.py` | 11 | 7 | 11 pass |
| `tests/unit/test_r1c_null_group_keys.py` | 13 | 13 | 13 pass |
| `tests/unit/test_r1c_orphan_facts.py` | 21 | 21 | 21 pass |

The 261 tests that pass on the baseline are mostly controls: compatible-dtype projection matrices, and refusals that already existed. They guard against regression.

**Join tests:**
- **Oracles:** a pure-Python `Counter` product over hand-normalised keys, plus `pd.merge` on tiny frames. The two oracles are also cross-checked against each other.
- **Dtype coverage:**
  - int64, int32, uint8, Int64, float64 and Float64;
  - categorical of int;
  - object str, string, categorical, and categorical with unused categories;
  - bool and boolean;
  - datetime[ns] and datetime[s].
- **Shapes covered:** × all four `how`; composite keys with duplicates and nulls (`null_keys` drop and error); a composite key with one bool/int component; large-integer casting (2^53).
- **Refusal before the merge** is proven with a `pandas.merge` spy that raises if called. The cases covered:
  - 11 bool-mix pairs × 4 `how`;
  - the audit bypass shape;
  - 5 non-projectable pairs;
  - null-key error;
  - oversized projection.
- **Fuzz:** a re-implementation of `probe_join_guard_fuzz` asserts `guard_reached == 0`, no merge before any refusal, and projection == actual == oracle.
- **Post-merge guard:** `_estimate_join_rows` is monkeypatched to return 0, and the test checks for an int `configured_limit` with `limit_name != "max_rows"`.

**Pivot tests:**
- paired n=3, n=200 and n=1000;
- sparse observed combinations against a pure-Python oracle (6 of 16 combinations, with the cell presence count checked);
- categorical with unused categories;
- `missing_groups="keep"` with null index values;
- single-index output identical to legacy;
- oversized projection refused for `max_rows`, `max_columns` and `max_cells`, with spies on `pivot_table`, `pivot` and `unstack` that must never be called;
- the deadline is observed before allocation (the projection is slowed past a 0.05 s deadline, and the allocation spy is never called).

**NUM-009 tests:**
- the v10 fixture and a composite-key fixture (NaN/None mixes, 4 missing-key rows), both reconciled with exact `Fraction`;
- `missing_periods` omit and complete;
- the refuse policy, an invalid policy, and a categorical group;
- `financial_trend`: totals, `to_dict`, an unknown amount that is never zero, and no `group_by` unchanged;
- the facade paths for both functions.

**NEW-NUMOTHER-001 tests:**
- the 4 `how` × report policy, reconciled with exact `Fraction`;
- the null-group values for right and outer;
- refuse × 4;
- full coverage gives `verified` × 4;
- left-join dimension rows are not counted as facts;
- null fact keys;
- `fact_side="left"`;
- unknown amounts are counted and not summed;
- a duplicated fact row is refused;
- an invalid policy;
- the facade, and the `result_payload` evidence.

**Test-only adjustment after the baseline run:** the facade fixtures in the new tests now pass `target=` (the facade requires it). No assertion changed.

**Targeted regression run** (`tests_after.out`, pandas 3.0.5):
- 1261 tests: **1259 passed, 2 failed**. The set covers the new tests, the existing tests for every touched module, architecture boundaries, end-to-end examples, the facade, the benchmark harness, golden fixtures, schema contract, current-example contract, counting, the visualization renderer, the capability fingerprint migration, the dependency contract and the audit end-to-end test.
- **The 2 failures are environmental and pre-existing:** `test_current_example_contract` compares `__version__` with `0.1.0a1`, but aidatasetkit is not installed in the deps-only venv, so the version is `0.0.0+unknown`. The same 2 tests fail identically against an export of the untouched baseline.
- No golden output was changed.

**pandas 2.1.4 spot check** (the 4 new files plus reshape, cross_dataset, relationship_join, trends_w1 and business_analytics): 462 passed, 1 skipped.
- The skip is `test_categorical_group_with_missing_key_is_kept`. On pandas < 3, `group_aggregate` hits NEW-CAP-003: its `observed=False` default creates phantom groups and a FutureWarning, which is an error under the warnings gate. That finding is owned by R2.
- In one of the first runs, two `Float64` join-matrix cases failed once, and the output was not captured. Three repeat runs of the four new files and three repeat runs of the wider set were clean. See §5.

## 3. Audit probes (before → after; `probes/*.after.out`)

| Probe | Before (frozen) | After |
|---|---|---|
| `typecheck/probe_new_type_001_projection_bypass` | bool-int: 2,250,000 rows materialised (180 MB traced, 1.2 s) before the late refusal | `ValidationError` before the merge; 0.0 MB traced. The int-int control is unchanged (refused on projection). |
| `typecheck/probe_new_type_001_join_bool_int` | the legitimate 5-row join was refused as `max_rows` with `configured_limit=None` | `ValidationError` naming the bool/numeric pairing under every limit setting |
| `typecheck/probe_join_guard_fuzz` | `ok=181 guard_reached=35 other_refusals=432` (including raw `ValueError`) | `ok=172 guard_reached=0 other_refusals=476`. Every refusal is a `ValidationError`, and no raw `ValueError` remains (re-classified with a scratch script). |
| `security/t07_pivot_join` | n=3 → (9,3); n=900 → 810,000 rows; n=3000 and n=12000 → raw `MemoryError` | (3,3), (900,3), (3000,3), (12000,3), each with 0 NaN, peak RSS 183 MB. The join guard positives are unchanged, including the mixed object keys 1/1.0/True (9M projected, refused). |
| `p1_numeric/v10_num009` | output revenue 200 of 1200, no warning | 1200 of 1200, including a null-region row of 1000. Warning `missing_group_key_rows_kept:1`, `missing_group_key_rows=1`. |
| `numeric_other/c2_new_candidates` X1 | 70 of 1070, `warnings=()`, `how=right` also 70 | inner: 70 with `unmatched_fact_rows=2`, `excluded=2` and warnings; `how=right`: 1070 (null group 1000). X2–X4 are other owners' findings and are unchanged. |
| extra `r1c_extra_acceptance` | — | SEC-003 acceptance: n=15000 → (15000, 3) at peak RSS 182 MB (< 300 required). bool-int 1500×1500 refused at 0.01 MB traced. The pandas `unstack(sort=False)` mislabelling is shown. |

**How the probes were run:** `ulimit -v 1500000`, `timeout 120`, `PYTHONPATH=<worktree>`.

`c2_new_candidates.py` hard-codes `sys.path.insert(0, "/home/mohammed/AIDatasetKit-review")`. It was therefore run through a scratch wrapper (`/tmp/claude-1000/s/387349029494/scratchpad/r1c/run_redirected.py`) that ignores that single insert, so that the worktree code is what gets tested. The probe file itself was not modified, and nothing under `docs/audit/` was touched.

## 4. Compatibility

Every change is additive and keyword-only. No schema version moved: audit 1.6, context 1.0 and run-record 1.0 are unchanged, and the schema-contract and golden tests pass. No new runtime dependency. `core/exceptions.py` was not touched; the fixes reuse `ValidationError` and `TransformResourceLimitError`. No facade signature change: the new keywords flow through `**kwargs`.

**Behaviour changes:**
1. `aggregate_by_period`, `financial_trend` and `cross_dataset_aggregate` now return a null-keyed group where rows were silently dropped before.
2. `apply_join` refuses mismatched key families (bool vs number, naive vs tz-aware, and so on) with `ValidationError`. It now accepts categorical-of-int vs numeric keys.
3. Multi-index pivots return observed rows only.
4. `CrossDatasetAggregateResult` gains `status`, `reconciliation` and new metric keys. Its `to_dict()` gains `status` and `reconciliation`. `assumptions` gains `each_fact_row_aggregated_at_most_once` and `unmatched_facts_policy=<policy>`.
5. `FinancialTrendResult.to_dict()` gains `missing_group_key_rows` and `warnings`. `TemporalResult.metrics` gains `missing_group_key_rows`, and `parameters` gains `missing_groups`.
6. The post-merge join guard's `limit_name` is now `projected_rows`, not `max_rows`.

## 5. Remaining limitations

- **DEF-G12-002 (R2):** a `sum` over a group with no observed values is still 0. This includes a null-keyed group whose amounts are all missing, in `aggregate_by_period`, pivot and cross_dataset. `financial_trend` is guarded (None, `incomplete`). The reconciliation in `cross_dataset_aggregate` counts unknown amounts separately, so the totals there never treat unknown as zero.
- **NEW-CAP-003 (R2):** on pandas 2.1.4, `group_aggregate` still emits phantom categorical groups and a FutureWarning, because it does not pass `observed=`. That affects categorical group keys in `aggregate_by_period` and `cross_dataset_aggregate`. The pivot and join paths pass `observed=True` explicitly.
- **NUM-006 (R2):** pivot `sum` over text concatenates strings. Unchanged and out of scope.
- **`group_aggregate`** (G3, `reshape.py`, not the pivot path): its own default is still `missing_groups="drop"`, as an explicit parameter with the `dropped_missing_group_rows` metric. No R1-C consumer relies on it any more. Whether the public default should change is for R2 or the integrator to decide.
- **Join key families are stricter than pandas** in two places: text vs object-mixed is allowed, but object-of-numbers vs typed numbers is allowed only through inference. Object columns are classified by `infer_dtype` over their non-null values. Decimal and other exotic object types join only within the same inferred type.
- **pandas 2.1.4 coverage:** this was a local spot check of the R1-C tests and the closest module tests only, not the full minimum CI job. Two `Float64` matrix cases failed once in the first 2.1.4 run, with the output not captured, and did not reproduce in six later runs. The integrator's minimum-stack CI run should confirm this.
- **Documentation:** `docs/limitations.md` and `docs/api-guide.md` are not owned by R1-C and were not edited. They should describe `missing_groups` (trends), `unmatched_facts` and `status` (cross-dataset), the observed-only pivot, and the join key families.

## 6. Coordination requests

1. **`visualization/dashboard.py:panel_from_financial`** (not owned): the panel notes include `incomplete_periods` and `zero_revenue_periods` but not `result.warnings`, so `missing_group_key_rows_kept:<n>` does not reach dashboard notes. The null-keyed series row itself is exported. `panel_from_temporal` already includes the warnings.
2. **`transform/validated_join.py`** (not owned): the new finding in §7.
3. **The mypy baseline needs `--update` by the integrator:** one fixed row, see §9.

## 7. New finding (candidate): the EMPTY_VALID shortcut in `apply_validated_join` ignores `how`

- **Reproduction:** `probes/r1c_new_empty_valid_join.py` / `.after.out`.
- **Behaviour:** when one side is empty (with `empty_input=ALLOW`), `apply_validated_join` returns an empty frame without calling `apply_join`. With `how="right"` or `"outer"` and an empty dimension, pandas keeps the 2 fact rows; the library returns 0 rows, with only the generic `empty_valid_join_result` warning.
- **Proposed severity:** P2 (silent row loss on an explicit outer-type join). Not release-blocking for R1-C, because `cross_dataset_aggregate` now reports this case as `fact_coverage_incomplete` with `unmatched_fact_rows_excluded` equal to the fact count and a reconciled excluded total (verified by hand). Direct `apply_validated_join` callers are still affected.
- **Capabilities:** G7-01 and G7-12.
- **Owner:** `validated_join.py` / G7. Not fixed here, because R1-C does not own that file.

## 8. Severity reassessments

- **NEW-TYPE-001:** P1 confirmed by re-running the probes before the fix. Fixed.
- **SEC-003:** P1 (wrong table at default settings) confirmed by re-running the probes before the fix. Fixed.
- **NUM-009 and NEW-NUMOTHER-001:** P1 confirmed. Fixed.
- **NEW-TYPE-002** (raw `ValueError` for datetime vs str and similar pairs in `apply_join`): resolved as a side effect of the key-family check. Now a `ValidationError` before any merge, covered by `test_non_projectable_pairs_refused_typed_before_merge` and the fuzz test. Its ARCH-002 parent covers other modules and is not closed here.

## 9. mypy

- `scripts/mypy_ratchet.py` reports **111 errors in 30 files; baseline 112**, with **0 new errors**.
- The fixed row is `transform/join.py [arg-type] configured_limit "int | None"` (row n=13, NEW-TYPE-001).
- The ratchet exits 1 only because a baseline row no longer occurs. `--update` was not run, as instructed.
- `ruff check aidatasetkit tests` passes on all checks.

## 10. Capabilities touched — all mandatory criteria now satisfied?

| Capability | R1-C finding | Other open findings (owner) | All mandatory criteria satisfied? |
|---|---|---|---|
| G3-11 Joins and merges | NEW-TYPE-001 fixed; NEW-TYPE-002 resolved | — | **Yes for the findings listed against G3-11**, pending integrator re-verification and the minimum-stack CI run (§5). |
| G7-01 Joins (validated) | NEW-TYPE-001 fixed through `apply_join` | the §7 candidate (EMPTY_VALID ignores `how`) | **No**, until §7 is triaged. |
| G11-09 Timeouts / limits | the join guard is now pre-merge; the pivot observes the deadline | R-029 / PERF-004 (documented limitations) | **No**: other open items outside R1-C. |
| G3-14 Pivot / reshape | SEC-003 fixed | DEF-G12-002 (R2); NUM-006 for pivot text sums (R2) | **No**: R2 items are still open. |
| G5-06 Time aggregation | NUM-009 fixed | DEF-G12-002, NUM-006, NUM-013, NEW-CAP-003 (R2) | **No**: R2 items are still open. |
| G12-06 Revenue / cost / margin | NUM-009 fixed (reconciled, refuse policy, `to_dict`) | DEF-G12-002 (guarded here), NEW-CAP-003 (R2) | **No**: NEW-CAP-003 on pandas 2.1.4 is still open (R2). |
| G7-09 Cross-dataset aggregation | NEW-NUMOTHER-001 fixed (counted, reconciled, never verified, grain enforced) | DEF-G12-002, NUM-006, NUM-007 (R2); the §7 candidate | **No**: R2 items and §7 are still open. |

## 11. Commits (`r1c-data-integrity`)

1. `test(r1c)`: the failing regression tests (baseline evidence).
2. `fix(join)`: NEW-TYPE-001.
3. `fix(pivot)`: SEC-003.
4. `fix(trends)`: NUM-009.
5. `fix(cross-dataset)`: NEW-NUMOTHER-001.
6. `docs/test(r1c)`: the evidence, this report, and the pandas<3 skip for the NEW-CAP-003-dependent test.
