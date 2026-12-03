# CTO-036 — Capability audit, gap discovery and legacy branch (§12, §14, §15)

```text
DOMAIN            = capabilities (full 232-row capability audit, §14 gap discovery, LEG-001/LEG-002)
RUNTIME           = aidatasetkit/ at 14b4003eca068b72db9e91ca233bbf86af6449ec (review worktree p14-independent-review = 3460fa0)
PYTHON            = CPython 3.12.14, pandas 3.0.5, numpy 2.5.2 (review venv); pandas 2.1.4 / numpy 1.26.4 / py3.11.17
                    minimum-stack env used read-only (python -B, sys.path -> review tree, nothing installed)
RUNTIME_CHANGES   = NONE (nothing under aidatasetkit/ or tests/ edited; no commit/stash/checkout)
INDEPENDENCE      = Performed by Claude (Anthropic), the same model family as the implementer. This is a
                    separate-session review with independent oracles, NOT a review independent of the
                    implementer's model family.
```

## 1. Full test suite

Command (CI uses `python -m pytest -rfE`; pyproject `addopts = -ra --strict-markers --strict-config`, `filterwarnings = error`; no marker is deselected in CI, benchmarks live in `scripts/` and are not collected):

`timeout 3000 $PY -m pytest -q -p no:cacheprovider -rfE` (no `-x`, so the counts are complete) → `pytest_full.out`

| Collected | Passed | Failed | Skipped | Time |
|---|---|---|---|---|
| 6356 | 6309 | 4 | 43 | 929 s |

The 4 failures (`tests/unit/test_schema_contract.py::TestLoader` ×3, `::TestEdgeCases::test_unicode_column_in_contract_file`) are `OSError: [Errno 122] Disk quota exceeded` in `/tmp` caused by the shared host filling the tmpfs quota during the run. Rerun with `--basetemp` inside this folder: **5 passed** (`pytest_rerun_failed.out`). Effective result: **6313 passed, 0 genuine failures, 43 skipped**. Skip reasons were not captured (`-rfE` replaces `-ra`); see Suspected risks.

Also: `ruff check aidatasetkit tests scripts` all checks passed (`ruff_lint.out`); `gh run view` (read-only) confirms main CI 47102610448 at 14b4003 is 16/16 green, including windows, macos, py3.13, py3.14, minimum/reference/extras, lint/typecheck/warnings (`ci_runs.out`).

## 2. Capability matrix (§12) — `capability_status.csv`

`cap_check.py` → `cap_check.out/.json` (mechanical), `build_status.py` → `build_status.out` + `capability_status.csv`.

- **Denominator:** 232 = 16 G0 rows + 216 applicable rows. The 216 rows of `docs/audit/CAPABILITY_VERIFICATION.csv` match `docs/cto/CAPABILITY_MATRIX.csv` exactly (ID, tests, VERIFIED_COMPLETE). The 6 matrix rows that are not counted are G1-16, G3-18, G10-19, G10-26 and G12-15 (OUT_OF_SCOPE) and G10-21 (DEFERRED).
- **Mechanical checks.** Every implementation module path named in the register exists. Every cited test file and node id resolves at HEAD (the glob `test_financial_trend_*` resolves to 3 tests). The only names the checker could not resolve are module names, such as `json_text`, whose files exist. In 30 rows the cited tests do not name the implementation symbol; I grepped each one and every one exercises the capability through `*_operation` builders, the CLI or a check code.
- **Findings input.** I used the internal `ExistingDefects`. I also used the `reconciliation.csv` of every independent domain folder that was present at build time (p1_numeric, numeric_other, p1_privacy_cli, security, typecheck) and my own. These verdicts are provisional; rows that depend on another domain's verdict say `pending_domain_verdict`. Two mappings were refuted by p1_privacy_cli and are not used: AI-001→G9-06 and AI-002→G2-20.
- **Status rule.**
  - **FAILED:** a confirmed finding contradicts the capability's mandatory criterion on ordinary input at default settings.
  - **SUSPENSION_RECOMMENDED:** a confirmed P1 or release-blocking defect sits on a reachable path of the capability.
  - **DOCUMENTED_LIMITATION:** the defect is real and disclosed (limitations.md, risk register or decision log).
  - **VERIFIED:** otherwise. Open P2/P3 findings are listed in the note; a P2/P3 alone does not suspend a capability.

| Status | Count | Capabilities |
|---|---|---|
| VERIFIED | **200** | (all others) |
| FAILED | **4** | G4-07 (NUM-001), G9-08 (AI-002)†, G10-09 (ARCH-002 + NEW-CAP-001; P2, not release-blocking), G12-10 (AI-002)† |
| SUSPENSION_RECOMMENDED | **24** | G1-04, G1-06†, G1-07†, G1-10†, G1-11†, G1-26†, G3-11†, G3-13, G3-14†, G3-17†, G5-01, G5-06, G5-07, G5-09, G5-12, G5-13, G7-01†, G7-09†, G9-01†, G10-14†, G10-23†, G11-09†, G12-06, G12-13† |
| DOCUMENTED_LIMITATION | **3** | G6-12 (DEF-G12-001, D-045), G11-07 (R-028), G11-20 (112-error ratchet) |
| INSUFFICIENT_EVIDENCE | **1** | G0-0 (owner-machine WIP hash; documentary only, no runtime impact) |

† = depends on another domain's verdict (pending_domain_verdict).

**Directly failed acceptance criterion:**
- G4-07: Cramér's V is wrong on every 2×2 table.
- G9-08 and G12-10: "raw sensitive data excluded by default" does not hold for result payloads.
- G10-09: "single error hierarchy" is contradicted by roughly 187 builtin raises plus pandas leaks.

**Downstream consumers kept VERIFIED with a note:**
- G1-24 (same XLSX reader as SEC-001)
- G7-08 (discovery itself is correct; AI-001 lives in the context builder)
- G12-02 and G12-08 (NUM-002 regraded to P2)
- G12-03 (the scenario path compare_segments + MWU is correct; NUM-001 is not on it)
- G12-05 (guarded against DEF-G12-001)

**The 17 EVIDENCE_NOT_FILE_LINKED rows,** investigated one by one:

| ID | Result | Evidence |
|---|---|---|
| G1-26 | SUSPENSION | SEC-001/002/018, TD-MYPY-002. Linked tests: test_ingestion_limits.py, test_g10_w1_resource_safety.py |
| G2-16 | VERIFIED | test_datetime_profiling.py and test_datetime_endpoint_range.py, plus the tz probe |
| G3-16 | VERIFIED | `gap_immutability.out`: 21/21 public entry points leave the caller frame unchanged |
| G8-22, G9-03, G10-31 | VERIFIED | Golden/fingerprint tests; `gap_locale_tz.out` gives one identical payload across 6 locale/TZ variants; ARCH-011 P3 open on G9-03 |
| G9-09 | VERIFIED | No LLM/network code (G10-28/29 tests) |
| G10-22, G12-12 | VERIFIED | Node `test_it_is_a_standalone_page_with_no_external_requests` exists and passes |
| G11-06 | VERIFIED | Artifact-based; not re-measured |
| G11-12, G11-14, G11-16, G11-17 | VERIFIED | CI runs checked with gh |
| G11-19 | VERIFIED | ruff run locally |
| G11-20 | DOCUMENTED_LIMITATION | 112-error ratchet |
| G12-14 | VERIFIED | Artifact 1M figures match the seal |

**Open findings coverage.**
- The internal claim of "58 with open findings" is not exactly reproducible from the CSV. It flags 57 rows `EVIDENCE_PRESENT_WITH_OPEN_FINDINGS`, plus 2 NOT_FILE_LINKED rows with defects (G1-26, G11-20), plus 3 rows whose text names a mitigated or disclosed item (G11-07, G11-09, G12-05).
- After merging the domain mappings and my new findings, **85 of 232** capabilities carry at least one finding. Each one is listed in `open_findings` with every domain's verdict.

**Evidence weakness on a certified capability (G2-14).** The only cited test asserts `text.min_length is not None`. No test in the repository pins a min/max/mean text length (`grep -rn mean_length tests` finds nothing). I verified the behaviour independently on genuine text (`leg001_text_summary.out`); the repository evidence needs a value-pinning test.

## 3. Findings

### LEG-001 — main's text summary measures stringified non-text values
- **Original claim:** ARCHITECTURE_REVIEW LEG-001 (P3). TextSummary stringifies non-text values; `b''` counts as an empty string.
- **Reproduction:** `leg001_text_summary.py` → `.out`. The oracle is plain `len()` over `isinstance(v, str)` values. Also `probe_leg001.py` → `.out`, re-run identical.
- **Source:** `aidatasetkit/profiling/profiler.py:DataProfiler._text_summary:260-276`; `present.astype(str)` is at line 264.
- **Expected vs actual:**

  | Input | Expected (oracle) | Actual |
  |---|---|---|
  | `[1234,'ab',None,'x']` | max 2, mean 1.5 | max 4, mean 2.33 |
  | `[3.14159,'ab','x']` | max 2 | max 7 |
  | `[date(2024,1,31),'ab','x']` | max 2 | max 10 |
  | `datetime` value | not measured | 19 |
  | `Decimal('12345.50')` | not measured | 8 |
  | Python bools in an object column | no lengths | lengths 4–5 |
  | `Categorical([10000,2,2])` and int-only object columns | no lengths | measured |
  | `[b'', b'ab', b'c']` | no lengths, no empty string | `empty_string_count = 1` and an `empty_strings` **WARNING** (`check_empty_strings`, checks.py:990-1028), which changes the verdict |

  Genuine text (Arabic, emoji, combining marks) matches the oracle exactly.
- **Answers to §15:**
  - Yes: ints, floats, dates, datetimes, Decimals, bools and bytes in object/category columns are converted with `astype(str)` and counted in the length statistics.
  - Does this violate an approved capability? G2-14 and G2-15 are the affected capabilities. Their register criterion is generic ("demonstrated by the named tests"), and the requirement is "Text lengths" / "Empty strings". On the mandatory path (genuine text columns) the behaviour is correct. The defect is an undisclosed wrong result on an optional mixed-type path, so it is **not** a failed mandatory criterion. It is not disclosed in `docs/limitations.md`.
- **Verdict:** CONFIRMED. **Severity:** P3. **Release-blocking:** NO.
- **Downstream:**
  - `ColumnProfile.to_dict` and `statistics/eda_report.py:57` show the wrong lengths.
  - `check_empty_strings` raises a false WARNING for bytes.
  - The evidence artifact does **not** serialise TextSummary, so a fix needs no schema change.
- **Smallest fix (fresh on main; do not port the branch):**
  1. In `_text_summary`, take the values (categories mapped to their values for categorical dtype).
  2. Fast path: if `pd.api.types.infer_dtype(present, skipna=True) == "string"`, keep today's vectorised code. This leaves pure-text results bit-for-bit unchanged.
  3. Otherwise build `is_text = present.map(lambda v: isinstance(v, str))`. Compute `empty_string_count` over genuine `""` only. If any non-`str` value is present, return `TextSummary(min_length=None, max_length=None, mean_length=None, empty_string_count=<genuine count>)`; if no `str` value is present, return `None`.

  This keeps G2-15 empty-string detection on mixed columns without inventing lengths. A `non_text_count` field is optional: it changes `ColumnProfile.to_dict`, so it needs a CTO decision.
- **Independent acceptance tests:**
  - (a) For `[1234,'ab',None,'x']`, `[3.14,'ab']`, `[date,'ab']`, `[Decimal('1.50'),'']`, `[True,False]`, `[b'',b'ab']` and `Categorical([10000,2,2])`, no length statistic is derived from a non-`str` value. Assert that min/max/mean are `None`, or equal the `len()` oracle over the `str` values only.
  - (b) `[b'', b'ab']` produces no `empty_strings` finding. `[1, '']` still reports `empty_string_count == 1`.
  - (c) Pure text: `['', 'abc', 'de']` gives exactly (0, 3, 5/3, 1), and `['مرحبا','','أ']` gives (0, 5, 2.0, 1). This is the first test that pins length values.
  - (d) Adapt the three legacy tests: `test_object_columns_with_nontext_values_are_not_coerced`, `test_bytearray_is_not_coerced_even_though_other_profiling_rejects_it` and `test_unicode_lengths_are_python_code_points_without_normalization`.
  - (e) The full suite and the golden fixtures are unchanged.

### LEG-002 — the rest of `g2-w2-text-summary` @ 25af97e is not to be taken
- **Inspection:** read-only (`git show`, `git diff cc748fa 25af97e`). The branch is one WIP commit on base `cc748fa` and changes 18 files: 7 runtime files, plus 11 test files of which 10 are not `test_text_profiling.py`.
- **Confirmed:**
  - The legacy `ARTIFACT_SCHEMA_VERSION = "1.6"` means "text summary", which collides with main's `"1.6"` = schema_contract (`evidence/types.py:84`).
  - Legacy `empty_strings` is INFO; main's is WARNING, which D-028 certified.
  - `value_count` is redundant.
  - The other test edits only re-pin schema 1.5→1.6 and `DEFAULT_CHECKS` 12→13.
  - The legacy `_text_summary` returns `None` on any non-`str` scalar. That is the only concept worth taking (LEG-001).
- **Correction to the internal text:** it says "13 other modified test files"; the real number is 10.
- **Verdict:** CONFIRMED as a decision record (D-042 upheld). Not a defect (proposed severity NONE). No merge, no cherry-pick.

### NEW-CAP-001 — `assign_numeric_bins` leaks pandas `ValueError` (P3, not blocking)
- **Reproduction:** `nc001_numeric_bins_raw_error.py` → `.out`.
- **Source:** `segmentation/api.py:assign_numeric_bins:156-166`; `pd.cut` at lines 160/165 is unguarded.
- **Expected:** an `AIDatasetKitError` subclass (G10-09 contract).
- **Actual:** builtin `ValueError` in four cases:

  | Input | pandas message |
  |---|---|
  | 0 rows | "Cannot cut empty array" |
  | All-NaN | "Bin edges must be unique: Index([nan…])" |
  | All-text column (coerced to NaN) | "Bin edges must be unique: Index([nan…])" |
  | Labels of the wrong length | "Bin labels must be one fewer…" |

- **Affected capabilities:** G6-02, G10-09.
- **Relation to other findings:** same contract family as ARCH-002 and NEW-TYPE-002, but a different mechanism (a missing guard, not a deliberate raise). It is not one of ARCH-002's 187.
- **Fix:** before `pd.cut`, refuse `series.notna().sum() == 0` with `EmptyDataError`. Validate `len(labels)` against the number of intervals with `ValidationError`.
- **Acceptance:** each of the four inputs raises an `AIDatasetKitError` subclass that names the column. The 1-row case stays `ok`.

### NEW-CAP-002 — `forecast` falls back to lexicographic string comparison of `train_cutoff` (P2, not blocking)
- **Reproduction:** `nc002_forecast_cutoff_type.py` → `.out`.
- **Source:** `trends/forecast.py:_training_slice:737-740`. On `TypeError` it uses `series.astype(str) <= str(train_cutoff)`. The leakage guard at line 751 is skipped because `_comparable()` is False.
- **Expected (hand arithmetic):** with `order_by = 1..20` and `train_cutoff = "9"`, train on 9 rows and forecast 9.0, or refuse the incomparable cutoff.
- **Actual:**
  - `training_row_count = 20`: 11 rows after the cutoff are consumed, the forecast is 20.0, the status is `valid` and there is no warning.
  - With tz-aware stamps and a tz-naive `Timestamp("2024-03-12")`, the inclusive cutoff becomes exclusive: 5 rows instead of 6, still `valid`.
- **Justification:** this breaks the module's stated guarantee "Forecasts never consume observations after train_cutoff" (forecast.py:4). It is look-ahead leakage that the output does not reveal.
- **Affected capability:** G5-15. Status stays VERIFIED with an open P2, because the trigger needs a cutoff of a different type from `order_by` (common when cutoffs come from JSON/CLI text).
- **Fix:** coerce `train_cutoff` to the dtype of `order_by` (`pd.Timestamp` with the matching tz for datetimes, a number for numeric). Raise `ValidationError` when that fails. Remove the string fallback, and keep the leakage guard unconditional.
- **Acceptance:**
  - `"9"` on an int `order_by` raises, or is coerced to give 9 rows.
  - A tz-naive cutoff on tz-aware stamps raises, or is localised so that 6 rows are inclusive.
  - No path compares stamps as strings.
  - The existing forecast tests still pass.

### NEW-CAP-003 — categorical group keys create zero-valued phantom groups on the supported minimum stack (P2, not blocking)
- **Reproduction:** `nc003_categorical_phantom_groups.py`. Output under pandas 2.1.4 in `.out`; the pandas 3.0.5 control is in `nc003_categorical_phantom_groups_pandas3.out`. The dtype survey is in `gap_dtypes.out` and `gap_dtypes_pandas214.out`.
- **Source:** `transform/reshape.py:group_aggregate:193` calls `groupby(list(keys), dropna=False, sort=False)` without `observed=True`. The same pattern appears at:
  - `trends/signals.py:184,293,394`
  - `trends/compare.py:267,272,413`
  - `trends/rolling.py:145`
  - `segmentation/api.py:238`
- **Expected (hand arithmetic):** categories `["N","S","W"]` with rows N, N, S give groups N (sum 3, n 2) and S (sum 5, n 1) only.
- **Actual on pandas 2.1.4:** `group_aggregate` and `aggregate_by_period` also return group **W with sum 0.0 and count 0**, plus a `FutureWarning`. pandas 3.0.5 is correct. `financial_trend` is guarded: the W row is NaN with `missing_period=True`.
- **Justification:** pandas 2.1.4 is the declared floor (`constraints/minimum.txt`, `pyproject` `pandas>=2.1.4`), so the result depends on the installed version. The minimum CI job cannot catch this because no test uses categorical keys (the FutureWarning would be an error). It also contradicts ARCH-009's "paths agree today" on the minimum stack.
- **Affected capabilities:** G3-12, G3-13, G5-06, G11-13.
- **Fix:** pass `observed=True` at every `groupby`, or cast categorical keys to their values first. Add a parametrised categorical-key test that runs in the minimum CI cell.
- **Acceptance:** on pandas 2.1.4 and 3.x the output has no unused-category rows, no FutureWarning, and identical frames.

### NEW-CAP-004 — `aidatasetkit.core.__all__` lists names it does not define (P3, not blocking)
- **Reproduction:** `gap_api_consistency.py` → `.out`. The run produced `from aidatasetkit.core import *` → `AttributeError: module 'aidatasetkit.core' has no attribute 'ClusterEstimator'`.
- **Source:** `core/__init__.py:__all__:90-92`. `ClusterEstimator` and `Fittable` exist in `core/types.py` but are not imported into the package.
- **Affected capabilities:** none of the 232 (P13 public-API hygiene).
- **Fix:** import both names, and add a test that every package `__all__` name resolves.
- **Acceptance:** star-import of every subpackage succeeds.

## 4. Gap discovery (§14)

| Area | Probe | Result |
|---|---|---|
| Concurrency | `gap_concurrency.py` | 8 threads profile/inspect: 32/32 identical to the single-threaded reference. 6 processes × 5 `publish_run` while 2 readers made ~38k `read_current` calls: 30/30 runs verify by hashlib, CURRENT names a published run, 0 reader errors, no staging debris. Trends/statistics under 4 threads: 16/16 identical. CSV field-size race is SEC-006 (security domain), not re-counted. **No new defect.** |
| Unicode / Arabic | `probe_unicode_pipeline.py`, `gap_unicode_context_export.py` | Arabic headers and values survive load → profile → quality → trends → `result_payload`/context (RLM kept, deterministic) → multi-dataset context → CSV/XLSX/Markdown/dashboard. The dashboard's recorded sha256 equals hashlib of the file bytes. cp1256 is refused by default with a clear error and works when given explicitly. Defects are only in mixed-type text stats (LEG-001). |
| Locale | `gap_locale_tz.py` | LC_ALL C / C.UTF-8 / en_US / ar_SA, PYTHONUTF8 0/1, PYTHONIOENCODING=ascii: **1 identical scrubbed audit payload across 6 variants**. Static scan: every `open()` names an encoding or binary mode; no `locale` module use. |
| Timezone | `probe_timezone*.py`, `nc002` | tz-aware profiling is correct. `aggregate_by_period` offers only `require_naive`/`utc`, and `utc` buckets by UTC day (NY hourly across DST: 7/24/24/17 vs wall-clock 12/23/24/13), which is a disclosed policy (see risks). Defect: tz-naive cutoff vs tz-aware stamps (NEW-CAP-002). |
| Windows paths | static | Publication uses `os.replace` with a PermissionError retry, `x`-mode exclusive create and a fsync'd manifest. Run ids contain no `:`. Risks below (reserved device names, trailing dots, case collisions accepted by `_FILE_NAME`). |
| Temp-file races | static + concurrency probe | `profiling/chunked.py` uses `mkdtemp` + chmod 0700 and 0600 files; publication stages under a unique run id. No race found. Exports (`export_csv`/`export_excel`/markdown/dashboard) overwrite the target non-atomically (risk). |
| Degenerate data | `probe_degenerate.py` | Library errors or valid results for 0 rows, no columns, 1 row, all-NaN and header-only CSV across profile/inspect/load/statistics/trends/facade/CLI. The only raw leaks are NEW-CAP-001. |
| Dtypes | `gap_dtypes.py` (both stacks) | Int64/Float64 nullable numeric summaries match numpy. bool/boolean are classified boolean. Decimal group sum is exact (Decimal 6.60). tz-aware is OK. Mixed object `sum` raises builtin TypeError (= NUM-006/ARCH-002 class, not re-counted). Categorical keys: NEW-CAP-003. uint64 > 2^53 loses precision (risk). |
| Public API | `gap_api_consistency.py` | NEW-CAP-004. 34 facade methods delegate through `**kwargs -> Any` (ARCH-004 / P13-F01, not re-counted). Exports and dashboard are not re-exported from `visualization` (P13-F03). |
| Architecture boundary | `gap_arch_boundary.py` | No direction or forbidden-pair violation; no component-level cycle; no importlib string imports. Confirms ARCH-008: stale `datasets` layer; 6 same-layer edges allowed only because no rule names them; 13 of 42 layer-4 ordered pairs unconstrained. Confirms ARCH-007: transform and trends import evidence, contrary to the test's comment "Evidence ... is read by none of them". |
| Evidence integrity (G12) | `git diff`, artifact check | The seal claims hold. G12 is additive: 13 files, +1824/−0, and the four reused engines are untouched between df0d437 and 14b4003. ce3172f and 14b4003 have identical `aidatasetkit/`. The 1M medians and RSS in the seal equal `g12_benchmark_sizes.json`. CI 47099004100 and 47102610448 are 16/16 at 14b4003. |

## 5. Verified correct (positive evidence)

- Full suite green apart from the quota failures (6313 passed after the rerun); lint clean; main CI 16/16 at the frozen runtime.
- All 232 register rows resolve to existing code and tests. The CTO matrix and the verification CSV agree on all 216 applicable rows.
- Source immutability (G3-16) holds for 21 entry points across all layers.
- Publication is atomic under 6 concurrent writers and 2 polling readers.
- Outputs are invariant to locale, process TZ and IO encoding.
- Arabic/Unicode round-trips through every export, including the dashboard digest.
- Nullable-dtype numeric summaries are correct.
- `financial_trend` correctly guards the pandas-2.1.4 phantom group and all-missing totals.
- The G12 seal's numeric and git claims match the artifacts.
- LEG-002 decision upheld; the legacy branch inspected without checkout.

## 6. Suspected risks (not reproduced as defects)

1. `aggregate_by_period(timezone_policy="utc")` buckets aware data by **UTC** calendar day. There is no local-calendar option, and `docs/limitations.md` does not say so (only the error text and docstring do).
2. A daily tz-aware series across DST profiles as `is_regular=False` (23 h spacing). This is an exact-elapsed convention, but undisclosed.
3. No Unicode normalisation: NFC "é" and NFD "é" headers are accepted as two columns, and visually identical values count as distinct. Arabic-Indic digits (`١٢٣`) and decimal-comma numbers (`1,5`) stay text. Undisclosed locale conventions.
4. `export_csv` writes UTF-8 without a BOM, so Excel on Windows mis-decodes Arabic. pandas `to_csv` uses `os.linesep`, so the bytes differ by platform. Exports overwrite the target non-atomically (unlike `publish_run`).
5. Windows (static only): `publication._FILE_NAME` (`^[A-Za-z0-9][A-Za-z0-9._-]*$`) admits `CON`, `NUL`, `AUX.json`, trailing-dot names and case-colliding pairs. Exclusive create probably fails closed on collisions; device names are unverified without Windows.
6. `uint64` values above 2^53 are profiled as float64. The probe got min == max for distinct values (9223372036854775809 vs …817).
7. NEW-CAP-003 pattern at the other groupby sites (signals/compare/rolling/segmentation) was not probed one by one on pandas 2.1.4.
8. `g12_benchmark_sizes.json` records `git_dirty: true` and `declared_source_sha: df0d437+worktree`. The committed runtime is identical, and the dirt is probably the artifact being written, but the artifact alone cannot prove a clean tree.
9. A 1-row dataset raises `constant_column` WARNING on every column (verdict ready_with_warnings). This is a defensible but noisy convention.
10. The 43 skip reasons were not captured. They are presumably optional backends; check with `pytest -rs`.

## 7. Files (this folder)

| Kind | Files |
|---|---|
| Deliverables | `REPORT.md`, `reconciliation.csv`, `capability_status.csv` |
| Suite | `pytest_full.out`, `pytest_rerun_failed.out`, `ruff_lint.out`, `ci_runs.py/.out` |
| Matrix | `cap_check.py/.out/.json`, `build_status.py/.out` |
| Findings | `leg001_text_summary.py/.out`, `nc001_*.py/.out`, `nc002_*.py/.out`, `nc003_*.py/.out` (+ `_pandas3.out`) |
| Gap probes | `gap_*.py/.out` (dtypes also `_pandas214.out`), `probe_*.py/.out` |

Housekeeping (left in place because file deletion was not permitted):
- The earlier session's `probe_*.py.out` files are superseded by the re-run `probe_*.out`; the outputs are identical apart from temporary paths.
- `diag_disk.txt`, `_tmp/` and `_pytest_rerun_tmp/` are scratch from working around the `/tmp` quota.
