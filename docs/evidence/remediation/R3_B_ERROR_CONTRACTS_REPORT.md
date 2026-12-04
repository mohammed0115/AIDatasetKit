# R3-B: public API and error contracts

The branch is `r3b-candidate`, cut from `8741f0b` (r2-candidate). It is not pushed or merged. The final SHA is in the summary at the end.

Scope:
- Findings: ARCH-002 (+NEW-TYPE-002), ARCH-006 (+P13-F02), ARCH-004 (+P13-F01), ARCH-003 and NEW-CAP-004.
- CTO-039 §9: resource and error contracts, error codes, exception chaining and `DecodedSizeLimitError`.
- One new finding: NEW-R3B-001.
- Capabilities touched: G10-14, G10-16, G12-09 and G10-05.

## Summary

| Finding | Status | Tests (new) |
|---|---|---|
| ARCH-002 / NEW-TYPE-002 (P2) | FIXED in R3-B files; 28 raise sites + 2 facade delegates PENDING_OTHER_STREAM (R3-C) | `test_r3b_error_contracts.py`, `test_r3b_public_fuzz.py` |
| ARCH-006 / P13-F02 (P3) | FIXED (exception side); evidence call sites still use the aliases (R3-C, optional) | `test_r3b_resource_limits.py` |
| ARCH-004 / P13-F01 (P3) | FIXED: `for_analytics()` added, delegates typed. Residual: `**kwargs` are forwarded and not re-declared | `test_r3b_facade.py` |
| ARCH-003 (P3) | FIXED as scoped: a declared and tested coverage set; `load` refusals are recorded | `test_r3b_facade.py` |
| NEW-CAP-004 (P3) | FIXED | `test_r3b_error_contracts.py` |
| CTO-039 §9 | done (see §6) | all of the above |
| NEW-R3B-001 (proposed P3) | FIXED | `test_r3b_error_contracts.py::test_errors_survive_a_pickle_round_trip` |

There is no new P0 and no new release blocker.

## 1. ARCH-002 / NEW-TYPE-002: builtin errors at the public boundary

**Root cause.** About 190 sites used `raise ValueError(...)` or `raise TypeError(...)` directly. Wrong argument kinds also reached pandas, numpy or scipy unchecked, so third-party `TypeError`, `KeyError`, `AttributeError`, `ValueError` and `NotImplementedError` escaped. For example: `label in frame.columns` with a list, `.items()` on a float, or `limits.max_rows` on an int. On top of that, `ValidationError` was not a `ValueError`.

**Fix.**

Converted raise sites. 163 sites were in R3-B files. 160 now raise `ValidationError`. The other 3 were bare `raise ValueError` used as internal control flow (`core/config.py` ×2, `profiling/datetime.py` ×1) and were restructured without a raise.

| file | sites | file | sites |
|---|---|---|---|
| transform/types.py | 39 | trends/rolling.py | 10 |
| transform/reshape.py | 21 | trends/compare.py | 9 |
| transform/cleaning.py | 16 | transform/join.py | 8 |
| trends/signals.py | 12 | contracts/types.py | 5 |
| trends/aggregate.py | 11 | transform/scaling.py | 4 |
| trends/forecast.py | 11 | trends/types.py | 3 |
| core/config.py | 2 (restructured) | core/timeout.py | 2 |
| transform/cross_dataset.py | 2 | trends/periods.py | 2 |
| contracts/discovery.py | 1 | ingestion/structured.py | 1 |
| profiling/context.py | 1 | profiling/datetime.py | 1 (restructured) |
| transform/chunked.py | 1 | trends/dataset_compare.py | 1 |

Argument-shape checks. The new module `aidatasetkit/core/arguments.py` provides `require_label`, `require_label_list`, `require_iterable`, `require_iterator`, `require_mapping`, `require_instance`, `require_int`, `require_real` and `is_option`. Each raises `ValidationTypeError` that names the parameter and is chained `from` the original error. They are applied as follows:
- **Option checks.** 57 `x not in OPTIONS` checks across transform, trends, segmentation, statistics, profiling and `core/arrays.py` now use `is_option`, so an unhashable value no longer raises a raw `TypeError`.
- **Column-label checks.** These use `missing_labels` and `require_label(_list)` in:
  - the trends `_require_columns` helpers: compare, forecast, rolling, signals and financial;
  - cross_dataset_compare and dataset_compare;
  - segmentation `_require_column`, plus `segment_column` and `score_column`;
  - statistics association and multivariate;
  - transform multivalue (`column`, `by`).
- **`limits` and `policy` objects.** 21 resolutions now use `require_instance`. A falsy wrong value used to fall back to the defaults silently; it is now refused.
- **Other parameters.**
  - `week_anchor` must be a `str`.
  - `lag`, `step` and `min_train` must be `int`.
  - `center` must be a `bool`.
  - `as_of` must be parseable.
  - `min_overlap_rate` must be real.
  - `mann_whitney_u(alternative)` is now checked.
  - `percentile_ranks(values)` must be coercible.
  - `composite_metric` and `deterministic_score` weights must be a mapping.
  - `flatten_records(records)` must be iterable.

**Compatibility decision.** I took the subclass approach from the plan:
- `class ValidationError(AIDatasetKitError, ValueError)`.
- `class ValidationTypeError(ValidationError, TypeError)` for wrong-kind refusals. It is used wherever a raw `TypeError` used to escape.
- The MRO resolves for every class, including `EmptyInputError(IngestionError, EmptyDataError)` and `DiscoveryResourceLimitError(LibraryResourceLimitError, ValidationError)`.
- Pickling is tested (see NEW-R3B-001).

**Existing `except` clauses in the package.** I audited all 75 handlers that catch `ValueError`/`TypeError`. Each one either catches only third-party calls, catches `AIDatasetKitError` too, or intends to catch our refusal (`contracts/loader.py` catches `SchemaContract` errors). One hazard was found and fixed: `trends/forecast.py::_coerce_cutoff` raised `_refuse_cutoff(..., "missing value")` inside `try/except (TypeError, ValueError): pass`. With the new bases a NaN cutoff would have been swallowed and accepted. The raise now sits outside the `try`. Two tests guard this:
- `test_a_missing_numeric_cutoff_is_still_refused` (behaviour).
- `test_no_library_refusal_is_raised_inside_a_try_that_swallows_value_errors` (a static AST scan of the whole package).

**Existing tests.** All `pytest.raises(ValueError)` tests still pass unchanged. Three existing tests changed, none of them weakened:
- `tests/integration/test_facade.py::test_the_public_surface_is_small` adds `"for_analytics"` to the pinned surface set. That is an intended API addition.
- `tests/unit/test_r1a_columnar_security.py` and `tests/unit/test_r1a_xlsx_security.py` compare `type(error).__name__` exactly. The expected name changed from `ResourceLimitError` to its new subclass `DecodedSizeLimitError`. `limit_name` and the memory bounds are asserted as before, and the `is-a ResourceLimitError` relation is asserted in `test_r3b_resource_limits.py`.

**Tests and oracle.**
- **AST over `aidatasetkit/`.** The oracle is the source itself. The test allows no bare `raise ValueError`/`raise TypeError` beyond the allow-lists. `PERMANENT_ALLOWLIST` is empty.
- **Fuzz** (`test_r3b_public_fuzz.py`). The oracle is `isinstance(error, AIDatasetKitError)`:
  - It covers 31 facade delegates, each with one valid call that is checked to succeed first.
  - Each argument and keyword gets 12 bad values: an opaque object, a bogus string, -1, 0, 2.5, NaN, None, `[]`, `{}`, `True`, a tuple and a dict.
  - Frame arguments get 4 bad values: an empty frame, a zero-row frame, a string and None.
  - Optional keywords of the target that the facade forwards are mutated too.
- **Before/after.**
  - On base 8741f0b: **963 raw errors** escaped (`R3_B/baseline_r3b_tests.out`). The AST test and the other new test files fail at import on base because the new names are missing.
  - On the candidate: 0 outside the pending list.
  - Frozen probe `p_arch_misc.py` (`R3_B/probes/p_arch_misc.{before,after}.out`):
    - bare raises: 191 → 28 (all in R3-C files);
    - `aggregate_by_period(frequency="M")`: `ValueError` → `ValidationError`;
    - `ValidationError` is a `ValueError`: False → True.

**PENDING_OTHER_STREAM.** These are temporary; the integrator empties them after R3-C merges, and the tests fail if an entry goes stale or a count grows.
- In `test_r3b_error_contracts.py` (bare raise counts on base):
  - `contracts/relationship.py`: ValueError 9
  - `evidence/context_builder.py`: ValueError 1
  - `evidence/context_types.py`: TypeError 2, ValueError 2
  - `evidence/types.py`: ValueError 9
  - `trends/segment_compare.py`: ValueError 5
- In `test_r3b_public_fuzz.py`, 70 raw errors remain:
  - `compare_segments` (all parameters) comes from `trends/segment_compare.py`. Fix: `require_label`/`require_label_list`/`is_option`/`require_instance(limits)` plus its 5 raises.
  - `check_dataset_schema_compatibility(left_on/right_on)` comes from `contracts/relationship.py:261-262`: `tuple(left_on)` on a non-iterable. Fix: `require_label_list`.
- `PENDING_CAUSE_OTHER_STREAM`: `ingestion/delimited.py:404` raises `FieldLengthLimitError ... from None` inside the `csv.Error` handler. It should be `from error`; the `csv.Error` message carries no cell data.

## 2. ARCH-006 / P13-F02: resource-limit attributes

**Root cause.** `ContextResourceLimitError` used `limit_value`/`actual_value` and had no `code`. The base class declared no attribute contract.

**Fix.**
- `LibraryResourceLimitError` declares class-level defaults for `code`, `limit_name`, `configured_limit` and `observed_value`. The default `code` is `"RESOURCE_LIMIT"`, and every subclass exposes all four attributes.
- `ContextResourceLimitError(message, *, limit_name, configured_limit, observed_value, limit_value, actual_value)`. The old keywords are still accepted and readable as property aliases. Passing both spellings of one value raises `ValidationTypeError`. Its code is `CONTEXT_RESOURCE_LIMIT`.
- **Evidence call sites are not edited** (R3-C owns them): `evidence/context_builder.py:284` and `evidence/agent_context.py:144,158` still pass `limit_value=`/`actual_value=`. They work through the aliases. Requested follow-up for R3-C: switch them to `configured_limit=`/`observed_value=`. This is optional.

**Behaviour change.** The new attribute names are added; the old ones remain readable.

**Tests.** `test_r3b_resource_limits.py`:
- Every `LibraryResourceLimitError` subclass found by walking the package (8 classes) exposes the four attributes, and values round-trip.
- An end-to-end refusal from `build_analytical_context(limits=ContextLimits(1024))`. The oracle is the declared budget and the unlimited context's measured size.

The probe line changed from `has code: False configured_limit: False` to `True True`.

## 3. ARCH-004 / P13-F01: facade constructor and typed delegates

**Root cause.** `AIDataFacade()` requires a target, so the analytics delegates were unusable without inventing one. 41 public delegates were typed `(**kwargs) -> Any`.

**Fix.**
- `AIDataFacade.for_analytics(*, config=None)` returns a target-free session. `load()` on it raises `WorkflowStateError` (and records it); every later modelling step already requires `load`.
- `AIDataFacade()` keeps its documented `SchemaError`, because an existing test pins this. Its message now names `for_analytics()`.
- 44 delegates, plus `run_record` and `operation_records`, now declare the target function's return type. The types are imported under `TYPE_CHECKING`, so there is no import-time cost (the facade still does not load trends, segmentation or visualization).

**Residual.** `**kwargs` are forwarded unchanged and the signatures are not re-declared, because re-declaring them would duplicate about 40 signatures that could drift. The probe now shows 2 `(**kwargs) -> Any` methods, `train` and `cluster`. These are modelling steps (mypy batch B2, R4), not delegates.

**Tests.** The oracle for each delegate is `typing.get_type_hints(target)["return"]`, compared with the facade annotation resolved against its `TYPE_CHECKING` block (42 parametrised cases, plus the four recording delegates). The analytics session's result is checked against a pandas month sum.

## 4. ARCH-003: run-record coverage

**Root cause.** Only 7 of 72 public methods recorded, which was undeclared. `load` refusals were not recorded, and a new `load` wiped the log.

**Fix.**
- `aidatasetkit.facade.RECORDED_OPERATIONS` contains `load`, `profile`, `check_quality`, `transform`, `transform_pipeline`, `join_tables` and `build_analytical_context`. This is the G10-05 certified scope; the exceptions are documented in its comment.
- `load` records every refusal with `error_message` withheld, because task-detection messages quote target labels.
- The operation log survives a new `load`. This is a behaviour change, recorded in the CHANGELOG.

**Tests.**
- The declaration equals the set of public methods whose source calls `self._record_*`. The oracle is an AST scan.
- Each declared operation appends exactly one success record and one failure record; the oracle is the record counts.
- Undeclared delegates append none.
- The log survives `load`.
- A refused `load` with secret labels appears in the run record without them (the precondition asserts the exception message does contain them).

## 5. NEW-CAP-004: star import

`core/__init__.py` imports `ClusterEstimator` and `Fittable`. The tests check that `from aidatasetkit.core import *` works and that every name in every package and module `__all__` resolves (one test per module, 120+). On base, the star import raised `AttributeError` (`R3_B/before_after_misc.out`).

## 6. CTO-039 §9 items

- **`IngestionLimits.max_decoded_bytes` (R1-A C1): declined and documented.** It would be a public dataclass change plus a CLI flag (`cli/**` is owned by R3-A) plus the `profiling/chunked._limit_pairs` map. The decoded budgets stay fixed multiples of `max_source_bytes` (see `docs/limitations.md`, "Error contracts (R3-B)").
- **`DecodedSizeLimitError` (R1-A C2): implemented** as `DecodedSizeLimitError(ResourceLimitError)`.
  - It is raised by `ingestion/decoded.decoded_limit_error` (Parquet and Feather declared/measured decoded size; `.xlsx` archive budget) and by the `.xlsx` compression-ratio refusal.
  - Its code is the family code `INGESTION_RESOURCE_LIMIT`; `limit_name` tells the two cases apart.
  - Existing `except ResourceLimitError` handlers still catch it.
  - Test: a zstd Parquet (~1 MB decoded, a few KB on disk) is refused with `type(error) is DecodedSizeLimitError`, `configured_limit == 4 * size`, and `observed > limit`.
- **Uniform resource attributes and `__cause__`.**
  - The attributes are covered in §2.
  - `MemoryError` → `memory_limit_error` is now raised `from error` (5 sites in `columnar.py`, 2 in `excel.py`). A test simulates `MemoryError` and asserts `__cause__`.
  - An AST test asserts that no `*LimitError`/`*limit_error` is raised `from None` inside a handler; the only exception is the pending `delimited.py` site.
  - Other ingestion `from None` (parser errors) are kept on purpose: third-party parser messages can quote file content. This is documented in limitations.
- **Error codes.** `AIDatasetKitError.__init_subclass__` gives every class a `code`:
  - A class that sets `code` in its body starts a family: `INTERNAL_ERROR`, `RESOURCE_LIMIT`, `TRANSFORM_/TRENDS_/CONTEXT_/INGESTION_/DISCOVERY_RESOURCE_LIMIT` and `OPERATION_TIMEOUT`. Instance assignments were moved to the class level.
  - Every other class gets `UPPER_SNAKE` of its name, via `core.exceptions.error_code_for`.
  - Test: all 70+ library error classes, with an independent snake-case implementation as the oracle.
- **No blanket swallowing.** No `except Exception: pass` was added. An AST test checks that every `raise X(...)` inside a handler is chained, which is the B904 rule.
- **Compatibility.** The dual inheritance is described in §1. `IpcFormatError` is now `(MalformedInputError, ValueError)`.

## 7. New findings

- **NEW-R3B-001 (proposed P3, FIXED).** Resource-limit errors could not be unpickled. Their constructors take required keyword-only arguments, and `BaseException.__reduce__` re-calls `cls(*args)`, so an error raised in a worker (`multiprocessing`, `concurrent.futures`) failed on the way back to the parent.
  - Repro on base: `pickle.loads(pickle.dumps(ResourceLimitError('r', limit_name='a', configured_limit=1, observed_value=2, input_kind='file')))` raises `TypeError` (`R3_B/before_after_misc.out`).
  - Fix: `AIDatasetKitError.__reduce__` rebuilds the error from `args` and `__dict__`.
- **Hazard (fixed before it shipped, not a finding on base).** This is the `_coerce_cutoff` swallow described in §1.

## 8. Gates

- **`ruff check aidatasetkit tests`:** all checks passed.
- **`scripts/mypy_ratchet.py`:** `89 errors in 26 files; baseline 89` (`R3_B/mypy_ratchet.out`). There are no new errors and no `# type: ignore` was added.
- **Targeted tests.** 128 test files import a changed package: contracts, core, facade, ingestion, profiling, segmentation, statistics, transform or trends. Because core exceptions underlie everything, that is 128 of 136 files. The full selection, plus the two CLI ingestion/contract files:
  - Reference stack (py3.12, pandas 3.0.5): 7269 passed, 44 skipped, 1 xfailed, 1 failed. The failure was `test_exceptions.py::test_every_exported_name_exists`, because `error_code_for` was listed in `exceptions.__all__`; it was fixed by removing it from `__all__`. After the fix, `test_exceptions.py` and the `test_r3b_*` files: 454 passed, 2 skipped, 1 xfailed.
  - Minimum stack (py3.11, pandas 2.1.4), same selection, final tree: 7046 passed, 70 skipped, 1 xfailed, 5 failed, 14 errors. None of these is caused by R3-B:
    - **14 errors.** The "fresh interpreter" tests (model catalogs, evidence determinism and fingerprints) start `python -c` with a clean environment, and the minimum venv has no installed `aidatasetkit`, so they fail with `ModuleNotFoundError` when pytest runs with `-P` from `~`. Run from the tree root, they pass on the candidate.
    - **4 failures** (`test_date_inference` schema 1.4, `test_provenance` library version, and 2 `test_current_example_contract` tests) fail identically on base 8741f0b. The cause is that the package metadata is not installed in that venv (`0.0.0+unknown`).
    - **1 failure** (`test_r1c_join_guard[float64-Float64-outer]`) is order-dependent. A numpy `RuntimeWarning: invalid value encountered in cast` inside pandas 2.1.4 hashing, reached from `evidence/fingerprint.py:125`, is turned into an error by the warnings gate. The file passes alone, 353/353. R3-B did not change that path.
    - The new `test_r3b_*` files pass on both stacks: 378 passed on reference and 375 on minimum (the extra skips on minimum are modules needing matplotlib).
