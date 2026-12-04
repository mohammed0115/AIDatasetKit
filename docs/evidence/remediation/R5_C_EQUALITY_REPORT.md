# R5-C: equal values and labels (NEW-R5B-001..003)

```text
BRANCH   = r5c-candidate (cut from a1c4ccb = r5-candidate with R5-A, R5-B, R6 evidence)
FINDINGS = NEW-R5B-001 (P2), NEW-R5B-002 (P2), NEW-R5B-003 (P3)
POLICY   = D-064 (acting CTO): a bool is never merged with a number; text never
           merges with a number; equal numbers of different types (1, 1.0,
           numpy.int64(1)) are one numeric value
STACKS   = reference py3.12 / pandas 3.0.5; minimum py3.11 / pandas 2.1.4
EVIDENCE = docs/evidence/remediation/R5_C/
NOT PUSHED, NOT MERGED, NOT TAGGED
```

## Approach

`True == 1` and `False == 0` in Python, so dicts, `value_counts` and `groupby`
merge them. Where a result is keyed by value in a dict, the dict cannot hold
both `1` and `True`, so separate counts are impossible without changing the
public type: those sites refuse. Where the result is a frame, separate groups
are produced.

Shared detector: `statistics.frequency.bool_number_overlap(series)` returns the
bools of an object column that a non-bool number of the same column equals
(`{True}` for `[1, True]`, empty for `[True, 2]` or `[1, 1.0]`). Non-object
columns and object columns whose `infer_dtype` is not `mixed`/`mixed-integer`
answer at once, so typed columns pay nothing. `require_no_bool_number_merge`
raises `ValidationError` with the column named.

## NEW-R5B-001 (P2): `1 == True`

| Site | Before (a1c4ccb) | After |
|---|---|---|
| `FrequencyTable([1, True, 1, True, 0])` | `{0: 1, 1: 4}` | `ValidationError` |
| `TaskDetector` classification class counts | `{1: 4, 0: 1}` | `ValidationError` (classification profile only) |
| `multi_value_frequencies(by=)` denominators | `{1: 4, 0: 1}` | `ValidationError` before splitting |
| `group_aggregate` keys | `[(1, 10.0), (0, 5.0)]` | `[(1, 4.0), (True, 6.0), (0, 5.0)]` |
| any site, `[1, 1.0, 2]` | merged | merged (D-064, documented) |
| `True` next to `2` (no equal number) | separate | separate (unchanged) |

`group_aggregate` (`transform/reshape.py`): a key column with an overlap is
replaced, for grouping only, by a Series whose bools are wrapped in a private
`_BoolKey` (equal only to another `_BoolKey` of the same truth value); after
aggregation the caller's bool object is put back. Other keys stay column labels,
so the groupby call, its `dropna=False, sort=False, observed=True` settings and
the groupby-policy table are unchanged; a key column can still be aggregated
(the frame is not modified).

## NEW-R5B-002 (P2): segmentation

- `assign_categorical_segments` labels segments by text, so two distinct
  values with one text form (`0`, `"0"`) now raise `SchemaError` instead of one
  segment `{"0": 4}`. Values are compared by kind (bool / number / text / other
  type) and text; `1` and `numpy.int64(1)` stay one segment, `1` and `True`
  stay two (they read differently). Object columns only.
- `deterministic_score`: `attrs["missing_values_treated_as_zero"]` is keyed by
  the column label as given in `weights` (`{0: 1, "0": 1}`, was `{"0": 1}`).
  API change for int labels (CHANGELOG).

## NEW-R5B-003 (P3): `compare_datasets`

Columns are still matched by text (result frame and parameters unchanged), via
a new `_match_columns`. Two distinct labels with one text form, on one side or
across the two, raise `SchemaError` (was a raw `KeyError: '0'`). A non-text
label on both sides (column `0` in both) also raised `KeyError` at a1c4ccb; it
is now compared, by reading the shared text back to the real label. Function
length kept within the R4-C ratchet (138).

## Tests and oracles

- `tests/unit/test_r5b_label_collisions_sweep.py`: the 7 strict xfails (4 for
  NEW-R5B-001, 2 for -002, 1 for -003) are now ordinary cases: refusals for the
  dict-keyed sites, segmentation 0/"0" and `compare_datasets`; the
  `(type, text)` oracle for `group_aggregate`; `{0: 1, "0": 1}` for zero-fill.
  26/26 pass on both stacks.
- `tests/unit/test_r5c_equality.py` (60 tests): per site, oracle = plain
  Python `collections.Counter` keyed by `(type is bool, value)` (D-064). Mixed
  cases (1/True, 0/False, numpy bool/int, True/1.0, True/Decimal/text) refused
  at dict sites and grouped separately by `group_aggregate` (one and two keys,
  missing key, `missing_groups="drop"`, aggregating the key column, first-
  appearance order and bool types restored); safe cases (True/2, bools only,
  ints, True/"1") equal the oracle; 1/1.0 merge documented; segmentation and
  `compare_datasets` refusals, equal-kind values kept together, typed and text
  labels unchanged.
- `tests/unit/test_r5b_multivalue_perf.py` (outside the listed ownership, see
  open questions): the pre-R5-B differential oracle merged True/1 groups; those
  cases now assert the D-064 refusal, every other case is compared in full.

## Gates

- Targeted tests (44 files: every test file using the changed entry points,
  R3-B error contracts and fuzz, R4-C function-length ratchet, groupby policy,
  label collisions, architecture boundaries, golden, fingerprint, example
  contract): reference 2479 passed / 4 skipped; minimum 2478 passed / 5
  skipped. The first reference run found 5 failures (ratchet growth of
  `compare_datasets`, the PERF-005 differential above); both fixed, then the
  runs above. A full-suite run was stopped: load average 8 with other agents.
- Golden (`R4_B/probes/golden_check.py`, `R5_C/golden_check.txt`): every sha256
  identical to a1c4ccb on both stacks; `expected_audit_semantic*.json` and
  `lineage.json` byte-identical to the committed files (`audit.json` and
  `report.html` differ from committed at base too, environment block, as in
  R4-B/R5-B).
- mypy ratchet 0 (baseline empty); `mypy --python-version 3.12` clean (173
  files); no `# type: ignore` added; ruff clean (`aidatasetkit tests scripts`
  and the probe).
- R3-B: no builtin exception raised; every refusal is a library error.
- Schema versions unchanged; ingestion, facade, evidence, visualization, CI,
  `docs/audit`, `docs/cto` untouched.

## Open questions / residuals

1. `pivot` columns (and other `groupby` sites outside the finding: join key
   counts, trends per-group passes, profiling checks) still treat `1` and
   `True` as one key: probe shows `{'1': 10.0, '0': 5.0}`. Not in scope.
2. `assign_categorical_segments`: a real value `"<missing>"` shares the
   reserved missing label and merges with missing rows (probe). Same class,
   not fixed (no behaviour change beyond the findings).
3. `test_r5b_multivalue_perf.py` was edited although not in the listed
   ownership: required, because its pre-R5-B oracle encodes the merge D-064
   forbids. Review requested.
4. Refusal vs separate counts at dict-keyed sites: chosen because
   `FrequencyTable.counts()`, `TargetProfile.class_counts` and
   `MultiValueFrequencies.denominators` are dicts keyed by value. Separate
   counts would need a new key type (API change) — CTO call.
5. Benchmarks not re-run; the detector is a no-op on non-object columns and a
   single Python pass over mixed object columns only.
