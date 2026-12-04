# R4-C: typing debt and architecture hygiene

```text
BRANCH   = r4c-candidate (cut from a156ea4 = r3-candidate after R1-R3)
FINDINGS = mypy B1/B3/B4 (outside facade/evidence/visualization/transform.lineage),
           ARCH-005, ARCH-008, ARCH-009, ARCH-010, LEG-001, NEW-R3A-002
TOOLING  = mypy 2.4.1, pandas-stubs 3.1.0.261029 (constraints/quality.txt), ruff
STACKS   = reference py3.12 / pandas 3.0.5; minimum py3.11 / pandas 2.1.4,
           numpy 1.26.4, scipy 1.11.4
EVIDENCE = docs/evidence/remediation/R4_C/
NOT PUSHED, NOT MERGED, NOT TAGGED
```

## 1. mypy (B1, B3, B4)

Whole-package mypy, `[tool.mypy]` from pyproject: **89 -> 49 errors**. Every
first-party error outside the R4-A/R4-B files is gone (40 errors in 19 files).
The 49 left are `facade/facade.py` 24, `visualization/*` 13, `evidence/*` 10,
`transform/lineage.py` 2. Raw output: `R4_C/mypy_before_a156ea4.out`,
`R4_C/mypy_after.out`, `R4_C/mypy_ratchet.out`; `scripts/mypy_baseline.txt`
regenerated with `--update` (the integrator regenerates it after merging R4-A/B).

Note: the brief's per-file counts (e.g. `trends/forecast.py` 4,
`core/counting.py` 2, `statistics/bivariate.py` 2, `benchmark/cases.py` 1) do
not match mypy at a156ea4: those files had 0 errors there. The table below is
the measured list.

| File | Before | After | Fix |
|---|---:|---:|---|
| models/regression/forest.py | 8 | 0 | `_FOREST_CAPABILITIES` is a `ModelCapabilities` instance (frozen) instead of a `dict` splatted into it |
| models/classification/forest.py | 8 | 0 | same |
| trends/signals.py | 3 | 0 | `Iterable[tuple[Hashable, pd.DataFrame]]` declared before the groupby/list branch |
| profiling/datetime.py | 3 | 0 | `Literal["s","ms","us","ns"]` unit after the existing validation; `array.view("i8")` for `asi8` (stub gap; equal on both stacks for every unit, naive and tz-aware) |
| preprocessing/types.py | 3 | 0 | class-level `_data: dict[str, Any]` beside `__slots__` |
| training/clustering.py | 2 | 0 | `ModelStrategy.validate_for(TargetProfile \| None)` (as `ModelCapabilities.validate_for`); `isinstance(estimator, Estimator)` inside the out-of-sample guard |
| training/trainer.py | 1 | 0 | `isinstance(built, Estimator)` after build, refusing with `TrainingError` (unreachable for the catalogue: supervised resolution already refuses clusterers) |
| models/factory.py | 1 | 0 | `ModelFactory.create -> Fittable` (the honest type: `dbscan`/`optics`/`agglomerative` have no `predict`); docstring says how to narrow |
| ingestion/sqlite.py | 1 | 0 | `sys.version_info >= (3, 12)` gate in `_harden` and `_set_if_available`; disclosed in `docs/limitations.md` (R4-C) |
| contracts/loader.py | 1 | 0 | non-`str` type refused before `ExpectedType(...)` with the identical message (tested against a156ea4) |
| contracts/relationship.py | 1 | 0 | `limitations: tuple[str, ...]` |
| ingestion/yaml_table.py | 1 | 0 | `records: list[Mapping[str, Any]]` |
| transform/operations.py | 1 | 0 | `filter_rows` narrows `frame[column]` to `Series`; a DataFrame (duplicate label) is refused with `ValidationError` -- unreachable through the executor, which refuses duplicate labels first |
| preprocessing/builder.py | 1 | 0 | `mappings: dict[Hashable, Mapping[Any, Any]]` |
| preprocessing/plan.py | 1 | 0 | `mapping: dict[Hashable, str]` |
| preprocessing/target.py | 1 | 0 | distinct name for the second `offenders` |
| statistics/engine.py | 1 | 0 | `int(np.max(counts))` |
| training/comparison.py | 1 | 0 | typed `scored: list[tuple[ModelOutcome, float]]` after the `None` filter |
| trends/cross_dataset_compare.py | 1 | 0 | conditional expression instead of `()` then reassignment (no import edit) |

No `# type: ignore`, no `cast`, no `Any` widening, no config change.
**B4:** `pandas-stubs==3.1.0.261029` is already pinned in
`constraints/quality.txt` (dev/CI tooling only); nothing was added to runtime
dependencies. The only stub gaps met (`DatetimeArray.asi8`, `Timedelta` unit
Literals) were resolved with stub-visible spellings, not casts.

**Import blocks touched in trends/transform** (for R4-B's ARCH-007 merge):
`trends/signals.py` line 9 (`collections.abc` gains `Hashable, Iterable`, for
typing); one new line `from aidatasetkit.trends._validation import ...` after
the last import in `trends/{rolling,forecast,compare,signals,aggregate}.py`
(ARCH-005). No `evidence.fingerprint` import line was edited.

Tests: `tests/unit/test_r4c_typing_fixes.py` (21) -- SQLite gate on 3.11 and
3.12 (the minimum stack is 3.11 and exercises the skip branch), read-only file
unchanged, forest capabilities, factory `Fittable`/`Estimator` at run time,
datetime summary per unit and tz with a numpy epoch oracle, the contract
refusal message (passes unchanged against the a156ea4 loader), `filter_rows`.

## 2. ARCH-005: duplicated helpers

- `_require_frame` x4 and `_unique_names` x4 in `trends/` were byte-identical;
  they now import `aidatasetkit/trends/_validation.py` (aliased to the old
  private names, so call sites are untouched).
- Kept apart, deliberately, and documented in the code:
  `segmentation.api._require_frame` (message without the type name),
  `transform.types._unique_names` (index in message, emptiness first, other
  wording), and the three `_jsonable` (`transform.types` containers only;
  `trends.forecast` numpy/Timestamp scalars; `trends.segment_compare` any
  `.item()`). None of the three rejects `inf`.
- The inf divergence the audit measured (`dashboard._cell`,
  `agent_context._json_cell`, `serialization.canonical`) is in
  `visualization/**` and `evidence/**`: **R4-B scope, not changed here.**
- `facade._require_frame` is R4-A scope.

Test: `tests/unit/test_r4c_arch005_helpers.py` (185) -- each old site vs the
verbatim removed implementation over 9 frame and 17 name inputs x
`allow_empty`, identity with the shared helper, hand-written expectations, and
the pinned differences of the helpers not merged.

## 3. ARCH-008: boundary test covers every package

`tests/integration/test_architecture_boundaries.py`:
- `LAYERS` equals the real packages (phantom `datasets` removed, also from its
  forbidden pair);
- every package takes part in a forbidden pair: added `ingestion->evidence`,
  `contracts->{evidence, transform, trends, profiling}`, segmentation in both
  directions, and generated `X -> {cli, facade, benchmark}` for every package;
- new `ALLOWED_DEPENDENCIES`: the exact package graph, checked both ways
  (an unlisted import fails; a listed import that no longer exists fails);
- `schemas` and `security` may import `core` at most.

Edges allowed as found (named in the test): `transform->evidence`,
`trends->evidence` (ARCH-007; **when R4-B moves the fingerprint into core,
delete `evidence` from both entries**), `evidence->{ingestion, contracts,
profiling}`, `profiling->ingestion`, `segmentation->{transform, trends}`.
Mutation check: adding `import aidatasetkit.models.base` to
`segmentation/__init__.py` fails two tests (forbidden pair, unlisted edge).

## 4. ARCH-009: groupby reductions (assessed, residual documented)

14 `.groupby` calls in 11 files. Not consolidated: they are different
reductions (size, iteration, rolling, any, aggregation) with deliberately
different `dropna`/`sort`, and the audit puts result divergence out of scope.
All pass `observed=True` (NEW-CAP-003 fixed in R2).
`tests/unit/test_r4c_groupby_policy.py` requires `observed=True` everywhere and
records each site's `(dropna, sort)`; a change is a reviewed edit there. One
site is `visualization/preparation.py` (R4-B): if R4-B changes it, update the
table.

## 5. ARCH-010: long functions

Measured as the audit did (`end_lineno - lineno + 1`): 21 functions >= 120
lines at a156ea4 (the audit's 18 grew during R1-R3). Split by pure extraction:

- `profiling/checks.py::check_multicollinearity` 126 -> 105 (`_variance_inflation`);
- `benchmark/harness.py::measure_callable` 124 -> 116 (`_record_success`).

Equivalence: `R4_C/arch010_vif_equivalence.py` loads the a156ea4 `checks.py`
and compares every finding (details, message, recommendation) on 40 synthetic
frames: IDENTICAL on both stacks (133 findings). In-suite:
`_variance_inflation` vs the verbatim old loop body, exact equality.

Ratchet: `tests/unit/test_r4c_function_length_ratchet.py` -- no unlisted
function may reach 120 lines; the 19 listed may shrink, never grow; a listed
function now under 120 must be removed from the list.

Residual (19, not refactored: high-risk, numerically central, or owned by other
sub-waves): contracts/relationship.py::validate_relationship 341,
trends/aggregate.py::aggregate_by_period 288, trends/forecast.py::backtest_forecast 274,
evidence/context_builder.py::build_analytical_context 246 (R4-B),
transform/cross_dataset.py::cross_dataset_aggregate 237,
ingestion/loader.py::_from_file 236, cli/main.py::_audit 229,
cli/main.py::build_parser 225, contracts/discovery.py::discover_relationships 179,
trends/signals.py::seasonality_indicators 166, profiling/chunked.py::_scan 164,
trends/segment_compare.py::compare_segments 161, trends/signals.py::detect_trend 156,
trends/dataset_compare.py::compare_datasets 138,
trends/signals.py::temporal_anomaly_candidates 137,
evaluation/metrics.py::evaluate_clustering 135,
contracts/validator.py::check_schema_contract 133, transform/join.py::apply_join 129,
transform/multivalue.py::split_multi_value 127.

## 6. LEG-001: text lengths over genuine strings

`DataProfiler._text_summary` measures `str` values only (StringDtype directly;
categoricals via their category values; object columns filtered by
`isinstance(value, str)`). Booleans, numbers, dates, Decimal, bytes and numeric
categories are not measured; `b""` is not an empty string; a column without
strings reports no lengths and count 0. Golden fixtures
(`examples/audit_churn/expected_audit_semantic*.json`) contain no text summary:
unchanged. Disclosed in `docs/limitations.md` (R4-C).

Test: `tests/unit/test_r4c_leg001_text_summary.py` (14) with a plain-Python
oracle (`[len(v) for v in values if isinstance(v, str)]`), including the
register's example (`[1234,'ab',None,'x']` -> max 2, mean 1.5), Arabic, emoji,
combining marks. 9 of the 14 fail on the a156ea4 implementation.

## 7. NEW-R3A-002: stray quote under delimiter detection

When the most plausible delimiter's sample is broken by quoting and every record
before the break has the same width, the refusal (still `MalformedInputError`)
says `"<file>: malformed quoting near line N under ',', the delimiter the
records split on. Check for an unclosed or stray quote character."` instead of
"between 3 and 3 fields". Ragged rows keep the width message, including ragged
rows before a stray quote. Test: `tests/unit/test_r4c_delimited_messages.py` (5).

## 7b. NEW-R4B-001 (added by the coordinator): str(label) keying

`statistics/multivariate.py::multivariate_summary` built its column list as
`str(col)` and then selected `frame.loc[:, names]`, so columns `0` and `"0"`
both resolved to `"0"` (correlation 1.0 / None instead of numpy's -0.1159 /
0.0). Fixed: columns are selected by position (`iloc`); explicit `columns=`
are resolved to the position of their real label, and a label occurring more
than once is refused with `SchemaError`; equal positions (not equal labels)
get 1.0; VIF drops the column by position. The `columns` field keeps its
text form, so a collision adds the warning `column_labels_share_text_form`.
The correlation loop moved to `_correlation_matrix` (the ARCH-010 ratchet
caught the function reaching 124 lines).

Same-pattern scan of `statistics/**` and `segmentation/**`:

| Site | Pattern | Action |
|---|---|---|
| `segmentation/api.py::assign_rule_segments` | `out[str(column)]` lookup | fixed: real label |
| `statistics/frequency.py::FrequencyTable.to_dict` | `{str(value): count}`; `1` and `"1"` merged, a count lost (`[1,"1","1",2]` -> `{"1": 1, "2": 1}`) | refused with `ValidationError` (new finding, recorded here as **NEW-R4C-001, P3**, fixed) |
| `segmentation/api.py::deterministic_score` | `zero_filled[str(column)]` in `frame.attrs` | residual, display only: two weighted columns `0`/`"0"` both with missing values report one count |
| `segmentation/api.py::assign_numeric_bins` | `str(label)` for bin labels | not a lookup; `1` and `"1"` as labels are refused as non-unique (correct) |
| `statistics/frequency.py` sort key `str(pair[0])` | ordering only | no defect |

Repro and result: `R4_C/new_r4b_001_multivariate_label_collision.py`,
`R4_C/new_r4b_001_after.out` (both stacks). Test:
`tests/unit/test_r4c_label_collisions.py` (6) with `np.corrcoef` as oracle,
green on both stacks; tests of the touched APIs (facade, r2c statistics, g9
context, api guide, r3b fuzz, frequency, d028 tracks): 251 passed on both.

## 8. Gates

- ruff `aidatasetkit tests scripts`: clean (`R4_C/ruff.out`).
- mypy ratchet: 49 = baseline 49 (from 89).
- Targeted tests of the changed modules: green on both stacks (new R4-C tests:
  reference and minimum; ingestion/CLI-ingestion: 187 passed reference,
  184 passed + 3 skipped minimum).
- Full suite: see section 9.

## 9. Full suite

- Reference (py3.12 / pandas 3.0.5), on 8eeabec: **7872 passed, 45 skipped**
  (`R4_C/pytest_full_reference.tail`). An earlier reference run caught one
  failure of the R3-B static error-contract gate (`contracts/loader.py` raised a
  bare `ValueError` internally for the non-string type check); fixed in 8eeabec
  by raising `ValidationError` directly, with the same message.
- Minimum (py3.11 / pandas 2.1.4): **7665 passed, 73 skipped**
  (`R4_C/pytest_full_minimum.tail`), run on the tree before 8eeabec; the files
  8eeabec touches (r3b error contracts, R4-C typing tests, contract tests) were
  rerun on both stacks after it: 394 passed / 2 skipped (reference),
  392 passed / 4 skipped (minimum).

## 10. New defects

NEW-R4C-001 (P3, fixed): `FrequencyTable.to_dict` merged values with one text form (section 7b). No P0/P1/P2 found. Observation (not a defect, documented): group-wise
`fill_missing` leaves rows with a missing group key unfilled (pandas
`dropna=True` default); recorded in the ARCH-009 policy table and limitations.
