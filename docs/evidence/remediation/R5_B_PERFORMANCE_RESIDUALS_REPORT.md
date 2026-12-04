# R5-B: performance and residual P3 findings, plus the label-collision sweep

```text
BRANCH   = r5b-candidate (cut from 7fdb45f = r4-candidate after R1-R4)
FINDINGS = PERF-005, PERF-002, PERF-007, ARCH-005 (residual), NEW-R4A-001,
           NEW-R4B-002; added scope RV4-001 (P1), RV4-002 (P1), RV4-003 (P2)
           and a package-wide label-collision sweep
STACKS   = reference py3.12 / pandas 3.0.5; minimum py3.11 / pandas 2.1.4
EVIDENCE = docs/evidence/remediation/R5_B/
NOT PUSHED, NOT MERGED, NOT TAGGED; benchmarks NOT re-run (integrator)
```

## PERF-005: `multi_value_frequencies`

- **Before.** Profile at 200k rows: `split_multi_value` loop (1.4M
  `_is_missing`/`pd.isna` calls, 600k `unicodedata.normalize`), and the
  frequency step kept a `set` of row numbers per `(group, value)` and per
  group, with `_is_missing` per exploded value.
- **Change** (`aidatasetkit/transform/multivalue.py`): a per-call cache of
  `_normalise` for plain `str` pieces (`str` subclasses bypass it, so value
  types are unchanged); `_is_missing` returns `False` for `str` before
  `pd.isna`; `extend` instead of per-value appends; `_count_values` counts
  distinct rows with a last-row marker (`source_row` is non-decreasing by
  construction) instead of sets; the ungrouped `{None: 0}` denominator for an
  empty split is kept. `split_multi_value` stays within its ratchet length
  (127).
- **Oracle.** The 7fdb45f implementation, verbatim, in
  `tests/unit/test_r5b_multivalue_perf.py` (4 seeds x 60 frames x 7 policies,
  incl. `str` subclasses, lists, NaN/NA/None groups, `1`/`1.0`/`True` groups,
  limits and error paths; full output compared: `to_dict` (after the sweep,
  `to_dict` refuses groups sharing a text form such as `1`/`"1"`, which the
  old code merged; the test checks the refusal happens exactly then), table values,
  Python types and dtypes, records, split frame, `summary()`, or exception type
  and message) plus a hand-counted case. Also `probes/perf005_differential.py`:
  5600 identical cases on each stack.
- **Timing** (`R5_B/perf005_timing_medians.txt`, Linux i5-3210M x4 shared with
  other agents, medians of 10 runs; indicative):

  | stack | rows | before | after | speed-up | after / pandas oracle |
  |---|---:|---:|---:|---:|---:|
  | pandas 3.0.5 | 20k | 0.418 s | 0.245 s | 1.71x | 7.5x |
  | pandas 3.0.5 | 200k | 4.183 s | 2.493 s | 1.68x | 5.5x |
  | pandas 2.1.4 | 20k | 0.516 s | 0.199 s | 2.59x | 4.2x |
  | pandas 2.1.4 | 200k | 5.502 s | 2.398 s | 2.29x | 3.5x |

- **Residual.** Still pure Python per value; the vectorised oracle does not
  apply the policy. Disclosure updated (`docs/limitations.md` R5-B,
  `docs/api-guide.md`); the 1M figure in `g12_benchmark_sizes.json` predates
  R5-B (integrator re-measures).

## PERF-002: chunked profiling memory disclosure

The closure claim was refuted because size dependence was not stated. Now
stated in `docs/limitations.md` (R5-B) and `docs/api-guide.md`, with the
artifact numbers and machine: 100k rows chunked 8.85 s / 187 MB vs loaded
3.28 s / 163 MB (worse on both); 1M rows 273 MB vs 389 MB (~70%) but 260 s vs
13.1 s, 3-rep run timed out at 1800 s. No behaviour change.

## PERF-007: machine profile in benchmark artifacts

- **Before.** The harness already recorded environment fields, but nothing
  tied a figure to a comparable profile; the `--table` output carried no
  environment; the docs quoted G12 (Linux i5-3210M x4) and G11 (Windows
  i7-13620H x16) figures without saying which. The pandas-version part of the
  finding is not supported: both used pandas 3.0.5 / numpy 2.5.2.
- **Change** (`scripts/benchmark_suite.py`, metadata only):
  `run_parameters.machine_profile` = OS, release, machine, CPU model and count,
  total RAM, Python implementation and version, pandas and numpy versions, a
  profile `id` (stable digest) and an optional `--machine-profile` label;
  `load_average_at_start` / `_at_end`; the profile line is printed after a run
  and heads `--table` and `--compare` output. Report schema version unchanged.
- **Tests.** `tests/unit/test_r5b_benchmark_profile.py`: the G11 and G12
  artifacts get different ids, same pandas/numpy; two G11 runs on one machine
  get the same id; an old report keeps unknown fields unknown; a real 1k run
  records the profile equal to its environment and the running pandas/numpy.
- `--smoke` validation: see "Gates".

## ARCH-005 residual: non-finite policy

- **Before** (`R5_B` tests pin it): `canonical` NaN -> null, inf ->
  `SerializationError`; dashboard `_cell` NaN -> null, inf ->
  `ValidationError`; agent-context `json_cell` NaN and inf -> null, counted in
  `non_finite_cells`. Dashboard and agent-context converters were two copies.
- **Policy** (documented in `core/serialization.py`, `docs/limitations.md`):
  NaN/NA/NaT are missing -> null everywhere; an infinity is never silently
  nulled: refused unless the output declares a count of replaced cells. This
  makes the three existing behaviours one deliberate rule; no output changed.
- **Change.** Shared `core.serialization.json_scalar`; `_cell` and
  `json_cell` apply their documented infinity decision on top.
- **Tests.** `tests/unit/test_r5b_nonfinite_policy.py` (92): both converters
  vs verbatim pre-R5-B copies on 31 value classes; each site through its
  public entry with +inf, -inf, nan (Python, float32, float64).

## NEW-R4A-001: `AIDataFacade.transform(timeout_seconds=)`

Forwarded unchanged to `apply_transform` (same kind, default, annotation).
`transform` stays in `NOT_MIRRORED` (`operation` accepts any object); its
reason now says limits and timeout are forwarded. Tests
`tests/unit/test_r5b_facade_transform_timeout.py`: signature, spy forwarding
(None/30/2.5), expiry behaves as the target and is recorded `refused`
(OperationTimeoutError is a resource-limit error), invalid values refused with
the target's message.

## NEW-R4B-002: lineage keyed by `str(feature)`

- **Before** (`R5_B/new_r4b_002.out`): plan features `0` and `"0"` with
  lineage `{0: ("from_int",), "0": ("from_str",)}` gave both `("from_str",)`.
- **Change.** `AuditBuilder._lineage_evidence` refuses (`SchemaError`, the
  planner's error for the same condition) distinct plan features or lineage
  keys sharing a text form; equal labels (`np.int64(0)`/`0`) are not a
  collision; non-colliding input unchanged (a str key still serves an int
  feature). The planner already refused such frames, so the standard path is
  unchanged.
- **Tests.** `tests/unit/test_r5b_lineage_label_collision.py`: refusals,
  equal-label and `pd.NA` handling, pre-R5-B text matching kept, and a real
  pipeline with labels `0`/`1` whose lineage equals the preprocessor's own
  `lineage()` (authority).

## RV4-001..003 and the label-collision sweep

Policy: never merge distinct labels silently; in-memory by real label; JSON
mappings refuse colliding text forms (new `core.serialization.text_keyed`, on
top of ARCH-011's `text_key`).

| Site | Verdict before | Now |
|---|---|---|
| RV4-001 `AIDataFacade.statistics()` | merged (`{"0": 25}`) | keyed by real label (`{0: 2.5, "0": 25}`); int labels now `stats[0]` (API change, CHANGELOG) |
| RV4-002 `TargetProfile.to_dict` counts/ratios | merged (`{"0": 7}`) | `SerializationError` |
| RV4-002 `AuditBuilder._target_evidence` labels/counts | merged (`("0","0")`, `{"0": 7}`) | `SerializationError` |
| RV4-003 `ChartPreparer._category_counts` (bar, target bar, grouped box, grouped bar) | merged (`[4, 1]`) | `InvalidVisualizationRequest` |
| grouped bar raw `groupby` on `1`/`True` | merged | grouped by text when equality would merge; separate |
| grouped bar target classes 0/"0" | merged | `InvalidVisualizationRequest` |
| `ColumnKinds.to_dict` | merged | `SerializationError` |
| `MultiValueFrequencies.to_dict` denominators | merged | `SerializationError` |
| agent-context result tables (`result_payload`, `export_result_table`) columns 0/"0" | merged (one cell) | `SerializationError` |
| `AuditBuilder._lineage_evidence` | merged | `SchemaError` (NEW-R4B-002) |
| `FrequencyTable.to_dict` 0/"0" | refused already (R4-C) | unchanged |
| `multivariate_summary` | fixed in R4-C | unchanged |
| `TaskDetector` 0/"0" target, `group_aggregate` 0/"0" keys, `multi_value_frequencies` 0/"0" groups (memory) | separate | unchanged (tested) |
| `DatasetProfile.to_dict` column names | list, both kept (text ambiguous) | unchanged |
| `1 == True` in `TaskDetector`, `FrequencyTable`, `multi_value_frequencies(by=)`, `group_aggregate` | merged | **residual NEW-R5B-001** (xfail strict) |
| `assign_categorical_segments` (astype("string")), `deterministic_score` zero-filled attrs | merged | **residual NEW-R5B-002** (segmentation, not R5-B ownership; xfail strict) |
| `compare_datasets` 0 vs "0" columns | raw `KeyError` | **residual NEW-R5B-003** (trends; xfail strict) |
| `VisualizationService._resolve_label` | first text match | residual note (plan metadata stores target as text) |
| Not data labels (fixed metric/parameter/config keys; period text; XML attribute names, R5-A) | n/a | not a risk |

Grep used: `{str(k|key|label|name|column|value|group...):`, `astype(str)`,
`[str(...)] =`, `setdefault(str(`, `[str(c) for c in ...columns]`; probe
`R5_B/probes/label_collision_sweep.py`, outputs
`R5_B/label_collision_sweep_before_7fdb45f.out` and `..._after.out`.
Test: `tests/unit/test_r5b_label_collisions_sweep.py` (RV4 repros with numpy /
plain-Python oracles; 19 entry points, 7 strict xfails = residuals).

## New findings

- **NEW-R5B-001 (P2).** Values equal in Python (`1`/`True`, `0`/`False`) are
  one key in dict/`value_counts`/`groupby`: `TaskDetector` class counts,
  `FrequencyTable`, `multi_value_frequencies(by=)`, `group_aggregate` merge
  them silently (e.g. `[1, True, 1, True, 0]` -> `{1: 4, 0: 1}`). Repro:
  sweep test xfails. Package-wide; needs a typed-key policy decision.
- **NEW-R5B-002 (P2).** `assign_categorical_segments` merges `0` and `"0"`
  into one segment (`astype("string")`); `deterministic_score` records
  `missing_values_treated_as_zero` as `{"0": 1}` for columns `0` and `"0"`.
- **NEW-R5B-003 (P3).** `compare_datasets(left with column 0, right with
  column "0")` raises a raw `KeyError: '0'` (columns matched by text).

None is P0/release-blocking by itself; NEW-R5B-001/002 are the same silent
merge class as RV4-003 (P2).

## Golden byte-identity

`R5_B/golden_check.txt`: the R4-B golden probe regenerated in memory on both
stacks gives the same sha256 for every file as at 7fdb45f
(`expected_audit_semantic*.json`, `lineage.json` identical to the committed
bytes; `audit.json`/`report.html` differ from the committed files at base
too, environment block, as in R4-B). `examples/` and fixtures untouched;
golden, fingerprint and example tests pass on both stacks.

## Gates

- Targeted tests, both stacks (facade, audit/clustering/examples end to end,
  architecture boundaries, visualization, evidence, golden, fingerprint,
  serialization, context, dashboard, multivalue, R4/R5 tests; 49 files):
  reference 2058 passed / 3 skipped / 7 xfailed (the residuals), minimum 2031
  passed / 7 skipped / 7 xfailed, after updating the PERF-005 oracle test for
  the sweep's `to_dict` refusal (the 4 failures of that run; 9/9 pass on both
  stacks after). Earlier, the ARCH-005/NEW-R4B-002 subsets: 1162 and 971
  passed on each stack.
- R4-C function-length ratchet and groupby-policy tests pass.
- mypy: `scripts/mypy_ratchet.py` 0 errors (baseline 0);
  `mypy --python-version 3.12`: no issues in 173 files. No `# type: ignore`
  added; no `Any` widening (`statistics()` is `dict[Hashable, ...]`).
- ruff: `ruff check aidatasetkit tests scripts` clean; CI I001 list clean.
- `scripts/benchmark_suite.py --smoke` (to scratch, not committed): 70 cases,
  68 success, 2 expected refusals, 0 failed, 0 unexpected; machine profile
  `bd68f90c0bc5c456`, the same id as `g12_benchmark_sizes.json` (same
  machine); load average 1.45 at start, 3.35 at end (other agents running).
- Schema versions unchanged; `pyproject.toml`, constraints, CI, ingestion,
  `docs/audit`, `docs/cto` and `docs/evidence/artifacts` untouched.
