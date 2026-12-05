# G11 Release Engineering Report (W6)

```text
DOCUMENT          = G11_RELEASE_ENGINEERING_REPORT
WAVE              = G11-W6
IDS               = G11-09, G11-15, G11-18, G11-19, G11-20, G11-21
AUTHORITY         = CTO-029, CTO-030, CTO-030-A (integration owner: the CTO agent)
CANDIDATE         = see G11_INTEGRATION_CLOSURE_REPORT.md (EXACT_CANDIDATE_SHA)
PUBLISHING        = none. No PyPI upload, no release tag.
```

## G11-09 Timeouts — cooperative deadlines

Module: `aidatasetkit/core/timeout.py` (contract in the module docstring).

| Property | Behaviour |
|---|---|
| Kind | **Cooperative deadline.** Operations check it at safe points between units of work. |
| Not a caller-wait timeout | Nothing waits on a thread, process or Future. A caller that stops waiting on a Future has not stopped the work. |
| Not hard cancellation | No thread kill, no signal, no process termination, no monkeypatching. One native pandas/numpy call always runs to completion; the overrun is bounded by the longest step between two safe points, not by zero. |
| Unit / clock | seconds, `time.monotonic()` |
| Default | no deadline |
| Invalid values | `bool`, non-numbers, NaN, ±inf, 0, negatives → `ValueError` before any work |
| Nesting | an inner deadline can only **shorten** the effective deadline; it never extends an outer one; leaving restores the outer one (fixed in this wave: the inner previously replaced the outer) |
| Expiry | `OperationTimeoutError`, a `LibraryResourceLimitError` with `code="OPERATION_TIMEOUT"`, `limit_name="timeout_seconds"`, `configured_limit`, `observed_value` (elapsed s) |
| Partial results | none; the operation raises and does not modify its inputs |
| Cleanup | file handles and scratch directories are closed/removed when the exception unwinds (tested for the chunked file profiler; this test exposed and fixed a CSV handle that stayed open on any mid-file error) |
| Threads | `ContextVar`: a plain thread does not inherit the deadline; `contextvars.copy_context().run` does (tested) |
| Platforms | identical on Windows/Linux/macOS (no signals) |

Safe points: `apply_transform` (before/after the handler), `apply_transform_chunked`
(between chunks), `backtest_forecast` (between origins), `discover_relationships`
(between candidate pairs), `DataProfiler.profile` (between columns),
`DataQualityInspector.inspect` (between checks), `profile_delimited_chunks`
(between file chunks, in both passes). Other operations ignore the deadline.

Tests: `tests/unit/test_g11_timeout.py` (22 tests; expiry simulated with a
controlled monotonic clock, so they do not depend on runner speed; one test
measures a real 0.2 s budget on a long walk-forward), plus Cursor's
`tests/unit/test_g11_cto030_gates.py` and `tests/unit/test_g11_chunking_timeout.py`.

## G11-18 Warnings clean

* `pyproject.toml` `filterwarnings` starts with `"error"`: **every warning fails
  the test that raised it, in every CI job** (Windows/Linux minimum and reference,
  extras, macOS, Python 3.13/3.14) — not a scoped subset.
* Only documented, module-qualified exceptions remain:
  `ignore::DeprecationWarning:matplotlib.*` and
  `ignore::PendingDeprecationWarning:matplotlib.*` (upstream optional viz stack).
  No first-party module is exempt; no global `ignore`.
* The gate found two real defects in the test suite, both fixed: unread,
  unclosed subprocess pipes in `test_audit_end_to_end.py` (concurrent audits)
  and `test_publication.py` (killed writers) — `ResourceWarning`, and a pipe
  deadlock risk. The CLI test runner now also has a 600 s timeout.
* `tests/unit/test_g11_quality_gates.py` proves the gate is in force (a warning
  raises) and fails if the configuration is weakened.

## G11-19 Lint

* `ruff` (pinned 0.17.6 in `constraints/quality.txt`), **whole repository**
  (`aidatasetkit`, `tests`, `scripts`), rules `E9` + all Pyflakes (`F`):
  syntax errors, undefined names, unused imports/variables, repeated dict keys,
  shadowed definitions, f-string and `%` format errors.
* 47 findings fixed, none behaviour-changing: 40 unused imports, 5 dead
  assignments (one `KeyError` invariant check kept as a bare call), 2 repeated
  keys (`True`/`1`, `False`/`0` hash alike and mapped to the same values).
* Import order (`I001`) is enforced on G11 files only, to avoid a mass reformat
  of unrelated modules (CTO-029: "avoid unrelated mass formatting changes").

## G11-20 Type checking

* `[tool.mypy]` in `pyproject.toml`: **whole package**, imports followed
  (no `follow_imports=skip`), `platform = linux` so a Windows run and CI agree.
  Only `sklearn`, `scipy`, `openpyxl`, `xlrd`, `pyarrow` — third-party
  packages that ship no type information — are treated as `Any`. No first-party
  module is ignored. Tools pinned: mypy 2.4.1, pandas-stubs 3.1.0.261029, with
  the runtime stack from `constraints/reference.txt`.
* Starting point (CTO-029 whole-package run): 136 errors in 37 of 160 files.
* Every module G11 changed is now error-free (`benchmark/*`, `core/*`,
  `transform/chunked.py`, `profiling/chunked.py`, `profiling/profiler.py`,
  `profiling/quality.py`, `trends/forecast.py`, `contracts/discovery.py`), with
  behaviour-preserving fixes only (a `TypedDict` for the chunked scan result,
  concrete file-handle types, explicit `read_csv` defaults, a renamed variable
  that was reused as both `int` and `list`).
* **Ratchet**: `scripts/mypy_ratchet.py` runs mypy over the whole package and
  compares the result with `scripts/mypy_baseline.txt` — the committed list of
  the remaining **112 errors in 31 files** (pre-existing type debt in certified
  modules; mostly pandas/numpy stub strictness). Any new error fails CI, and so
  does a listed error that no longer occurs, so the list can only shrink.
  Demonstrated: a probe module returning `str` from an `-> int` function made
  the ratchet fail with the exact error.
* No `type: ignore` was added; G11 modules contain none (enforced by
  `test_g11_quality_gates.py`). Existing `type: ignore[code]` lines elsewhere
  (9, all error-code-specific) are unchanged.

## G11-21 Performance regression guards (Scenario L)

| Guard | Detects | Shown to fail on the regression |
|---|---|---|
| `test_counting_performance.py` (pre-existing) | counting hot path call growth | yes (79e7cc8, G0.1) |
| `test_g11_forecast_performance.py::test_per_origin_python_work_does_not_grow_with_history` | walk-forward Python work growing with history length (PERF-G5-001 shape) | yes: `test_guard_detects_the_old_per_origin_behaviour` reinstates per-origin preparation + per-stamp calendar checks and asserts the guard metric exceeds its threshold (growth > 1.0 vs limit 0.25; measured 0.02 on the candidate) |
| `test_g11_performance_guards.py` (Cursor) | normalize_text relative cost; intentional growth detector | yes (intentional growth case) |

Guards count Python function calls or use ratios to an in-process reference,
not absolute wall-clock time, so runner speed cannot make them flaky.

## G11-15 Release readiness (no publication)

`scripts/release_smoke_test.sh` (CI `package` job on Ubuntu, Windows, macOS):
build wheel + sdist; `twine check` metadata; no `.venv`/`.git`/caches in the
wheel; clean-venv install of **wheel and sdist** separately; `import`,
`aidatasetkit --version`, `audit --help`; core install does not import
matplotlib; end-to-end audit with exit code 3 and artifact schema 1.6;
`.xls` refused without the extra; `[excel]` extra install and `.xls --sheet`
audit. **Added in this wave:** the installed package must contain `py.typed`
and `schemas/analytical_context_v1.json` (read through `importlib.resources`)
and expose the G11 public surfaces (`operation_deadline`,
`apply_transform_chunked`).

Not done, by authority: no PyPI upload, no tag, no version bump (0.1.0a1).
