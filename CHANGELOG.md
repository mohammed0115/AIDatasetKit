# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versions before `1.0` may change public interfaces and the artifact schema; see
[API stability](#api-stability).

## Unreleased

### Generation II W12, batch C: missing capabilities (D-139..D-143)

**Added**

- `possible_numeric_with_markup` (info, review): ranges, suffixes and `-`
  placeholders in numeric text, with each pattern's share; never converted
  (13-D2, D-139).
- `aggregate_by_period(..., sum)` warns about periods under 90% of the median
  row count and repeated timestamps; `TemporalResult.details` (05-T3, D-140).
- `available_after_outcome=[...]` (inspector, `cross_validate`, facade): an
  error-level `declared_post_outcome_column`, and the columns left out of
  cross-validation with a caveat (07-S3, 08-B6, D-141).
- `HighCardinalityPolicy.FREQUENCY`: fold-safe frequency encoding (04-C2,
  D-142).
- `docs/limitations.md`: what is and is not calibrated for regression (01-F3,
  D-143).

### Generation II W12, batch B: friction (D-134..D-138)

**Added**

- `print(cross_validate(...))` shows mean +/- std per metric, the baseline,
  the strategy and the fold count (01-F1, D-134).
- `permutation_importance(frame, "model", target=...)`: fits on one held-out
  split, like `cross_validate` takes a frame (01-F2, D-135).
- `profile_segments(frame, labels)` with an aligned array or Series of
  cluster labels (10-K5, D-136).
- Input-limit refusals give the measured size, the CLI option and the
  `IngestionLimits` parameter to raise the limit (02-F5, 06-H5, 07-S5, D-137).
- Opt-in `KitConfig(reveal_category_labels=True)` / `--reveal-labels`: short
  labels of low-cardinality columns in clear text in the findings (09-Q6,
  10-K6, D-138). Default unchanged.

### Generation II W12, batch A: noise and consistency (D-127..D-133)

**Changed**

- `possible_target_leakage`: the word `target` in a column name is a name
  signal only when the target column itself is named `target` (01-L2, D-127).
- Strict ISO date inference accepts a space between date and time
  (`2002-12-31 01:00:00`) (05-T5, D-128).
- A column the strict ISO inference recognises is not reported as
  `high_cardinality` (09-Q2, D-129).
- CLI summary: a finding code on more than 20 columns is one line; the
  artifact keeps every finding (06-H4, D-130).
- `possible_outliers` gains `explained_by_target` when the pooled outliers of
  a class mixture mostly sit inside their own class's fences (03-M3, D-131).
- Fairness: groups with fewer than `min_group_positives` (default 30) actual
  positives / negatives are left out of the TPR / FPR gaps (12-R2, D-132).
- Drift severity reads the median column PSI and the share of columns over
  0.25; "collect labels" only for high severity or prediction drift (09-Q5,
  D-133). New report fields `median_psi`, `share_psi_major`.

## 0.2.0a1 — 2026-12-11 (Generation II)

Generation II waves W1–W11 (decisions D-095..D-126). Each wave is listed below;
W1–W8 are described in the user guide sections and decision log entries named
in their commits. `RELEASE_NOTES_0.2.0a1.md` summarises the release.

### Generation II W11 Gate 8 corrections (D-126)

**Changed**

- A statistical leakage signal (`deterministic_mapping`, `monotone_function`,
  `near_perfect_separation`) makes `possible_target_leakage` an *error* only
  with corroboration: a column name pointing at the target or an outcome, a
  level-for-level relabelling of a class target (any dtype), or exact bins of
  a target with three or more classes. Otherwise it is a warning. Structural
  evidence (product/ratio, date difference) and exact copies stay errors.
  This corrects D-114, under which the iris petal measurements were blocked.
- Automatic numeric-text conversion (D-112) is decided on the whole column,
  not on its first 1000 values.
- A negative sentinel code needs at least four ordinary levels and at most
  half the rows, so `-1` in `{-1, 0, 1}` or `{-1, 1}` is a level.
- `group_candidates` skips keys with missing values; `one_to_one_columns`
  needs every level seen on complete rows and two complete rows per level.

**Fixed**

- Duplicate-column digests and the one-to-one check no longer fail on
  integers beyond the float range (pandas 2.1).


### Generation II W11: findings still open after the W10 re-run (D-119..D-125)

Synthetic reproductions in `tests/unit/test_g2_w11_gaps.py`.

**Added**

- Leakage signal `date_difference`: the day difference between two dates
  (ISO text, datetime, or split over `*_year`/`*_month`/`*_day_of_month`)
  that separates the target (D-119).
- Opt-in classification metrics `average_precision` and `roc_auc_ovr`
  (`OPTIONAL_CLASSIFICATION_METRICS`, `cross_validate(metrics=...)`,
  `ModelTrainer.evaluate(extra_metrics=...)`) (D-120).
- Quality findings `possible_date_text` (D-121), `implausible_future_year`
  (D-122), `duplicate_columns`, `one_to_one_columns`, `complementary_columns`
  (D-123), `rare_category_levels`, `url_column`, `free_text_column`,
  `possible_mojibake` (D-125).

**Changed**

- `zero_values` is not reported on the declared id or on columns whose most
  common value is zero; the target is not `near_constant_column` when
  `class_imbalance` reports it; URL and free-text columns are not
  `high_cardinality` (D-124, D-125).
- Every class-weight next step recommends `select_threshold` first (D-124).
- Simulated ETS intervals are seeded with `RandomState(seed)`: no statsmodels
  FutureWarning, identical intervals (D-124).
- **Fixture change:** `examples/audit_churn` semantic fixtures (pandas 3 and
  pandas 2) gain `one_to_one_columns` and lose `zero_values` on `Churn` and
  `Churn_Copy`.

### Generation II W10: gaps found on real data (D-112..D-117)

Fixes for the findings of 13 public-data experiments (examples repository,
`FINDINGS_INDEX.md`); each finding's mechanism has a synthetic test in
`tests/unit/test_g2_w10_gaps.py`.

**Added**

- `CrossValidationResult.held_back_features`, `converted_features`,
  `validation_notes`; `TrainingResult.held_back_reasons`, `converted_features`
  (D-112). Caveats, warnings and (when half the inputs are held back) the
  summary name every column the model did not see.
- `HighCardinalityPolicy.TOP_LEVELS` (`"top_levels"`) and
  `PreprocessingConfig.top_levels` (50): one-hot of the most frequent training
  levels, the rest pooled into one infrequent column.
- Quality findings `possible_missing_value_markers`, `possible_sentinel_codes`
  and `possible_duplicates_behind_identifier`; `KitConfig.missing_value_markers`,
  `sentinel_codes`, `numeric_text_coerce_ratio`,
  `leakage_association_warning_threshold`, `leakage_derived_r2_threshold`
  (recorded in the config only when changed).
- Leakage signals `strong_association`, `near_perfect_separation`,
  `product_or_ratio_of_inputs`, `monotone_function`, `pure_minority_level`;
  `LeakageReport.deterministic_columns` and the duplicate-by-chance counts.
- `aidatasetkit audit --na-values TEXT[,TEXT...]`.
- `CalibrationReport.brier_skill_score` and `well_calibrated_ece`.
- `aggregate_by_period` warnings `partial_last_period:` / `partial_first_period:`
  and `metrics['partial_edge_periods']`.
- `validation.structure` (group candidates, date-like columns); `time_column`
  accepts ISO 8601 text.

**Changed (behaviour)**

- Text columns where 95% of the values parse as numbers are converted during
  training instead of held back (reason code `numeric_text_converted`).
- A leak that makes the target a function of the inputs is an **error**
  (`possible_target_leakage` with `certain_signals`): audits that carry one are
  now BLOCKED. A leakage finding resting on a column name only is **info**.
- `strategy="auto"` chooses group folds on a detected entity column (and does
  not use it as a feature); date columns are named when folds are shuffled.
- Imbalance in the validation advisor and `cross_validate` is judged by the
  rarest/largest class ratio (`KitConfig.imbalance_threshold`); below a 1%
  share the advice is threshold tuning before `class_weight="balanced"`.
- Calibration summaries print significant digits and the Brier skill score and
  never call a model worse than the base rate "well calibrated".
- Duplicate caveats tell probable copies from equal values expected by chance.
- The loader's missing-marker warning also names `?`, `-`, `--`, `none` and
  `غير معروف` / `لا يوجد`.
- Unavailable metrics that were not requested are no longer warned about.

### Generation II W9: interop protocols and kit records (G2-INT-01, D-110, D-111)

**Added**

- `aidatasetkit.interop`: the `DatasetReference` and `TensorBatch` protocols
  (`typing.Protocol`), checked in value by `check_dataset_reference` /
  `check_tensor_batch`, with ready-made `DatasetRef` and `ArrayBatch`.
- `interop.load_records(csv_path, schema_path=None)`: records CSV + `schema.json`
  role sidecar as the image, text and audio kits write them, validated (schema
  version major 1, closed role set, dtypes, header, cells, SHA-256 and row
  count) and returned as a `RecordsFrame`: `feature_frame()` (X),
  `target_series()` (y), `model_frame()` + `cross_validate_arguments()`
  (group-aware folds through the group column), `split_frames()` /
  `development_and_holdout()` (the predefined split), `feature_groups`
  (descriptor blocks), `reference()`. New errors: `InteropError`,
  `RecordsSchemaError`, `UnknownRoleError`, `RecordsIntegrityError`,
  `AlignmentError`.
- `interop.align_samples`, `split_by_sample` and `check_split_consistency`:
  several modalities aligned by sample id, folds drawn once over sample ids
  (group-aware), conflicting split assignments reported (Scenario F).
- `deep.flatten_batch` and `deep.batch_targets`: a `TensorBatch` as MLP rows,
  without any image library (Scenario D).
- Capabilities `interop.*` (ungated; file paths inside the run's workspace) and
  `feature_groups` on `profiling.check_leakage`; synthetic fixtures and their
  generator in `examples/kit_records/`; user guide §4.14.

**Changed (behaviour)**

- **D-111.** Weak `possible_target_leakage` findings -- a many-valued feature
  that determines a class target only through some classes, the typical
  pattern of sparse colour, texture or HOG descriptors on small data -- are
  reported as **one** `descriptor_block_association` advisory (info, with counts
  per group) when the columns are a declared descriptor block
  (`DataQualityInspector.inspect(feature_groups=...)`) or when at least
  `KitConfig.leakage_group_min_features` (new, 10) such findings make up at
  least `KitConfig.leakage_group_min_share` (new, 0.2) of the features. Strong
  signals (exact copy, correlation at the threshold, post-outcome names, a
  relabelling of the target, repeated values pinning every class, numeric
  targets) stay per column. Grouped columns are no longer held back from
  training for review. The two settings are recorded in `KitConfig.to_dict()`
  (and the config fingerprint) only when changed, so default audits keep their
  fingerprint. **Migration:** pass
  `KitConfig(leakage_group_min_features=10**6)` to keep one warning per column.

### Second downstream consumer assessment (ADK-1..16, D-074..D-089)

The "transform recipe KeyError" it reported is NEW-DOC-001, already fixed
(see Fixed below). ADK-14 (optional scipy / scikit-learn) is deferred (D-087).

**Behaviour changes**

- **ADK-1 (D-074).** `cast_columns_operation(..., normalize_digits=True)` reads
  Arabic-Indic (U+0660-0669) and Eastern Arabic-Indic (U+06F0-06F9) digits and
  the Arabic decimal (U+066B) and thousands (U+066C) separators in number and
  integer casts. Without it such values used to become missing silently; now
  `on_error='raise'` raises with a hint and `'null'` warns
  `cast_non_ascii_digits:<col>:<n>`. Every value a null-mode numeric cast turns
  into a missing value is warned as `cast_failed:<col>:<n>` (no value quoted).
  `possible_numeric_stored_as_text` counts Arabic-digit values
  (`non_ascii_digit_count`) and says how to read them.
- **ADK-2 (D-075).** `export_csv(bom=False, line_terminator="\n")` (also
  `write_neutralized_csv`): `bom=True` writes `utf-8-sig` for Excel; the line
  ending is `"\n"` on every platform or `"\r\n"`, anything else is a
  `ValidationError`. **Migration:** on Windows CSV exports (and
  `aidatasetkit transform`) used `\r\n`; pass `line_terminator="\r\n"`.
- **ADK-3 (D-076).** `parse_dates` counts and warns failures
  (`parse_dates_failed:<col>:<n>`, it was silent under `on_error='null'`),
  accepts `formats=[...]` tried in order (exactly one of `format`/`formats`),
  warns `mixed_date_formats:<col>:...`, and refuses (`raise`) or warns
  (`ambiguous_dates`, `null`) a value two formats read as different dates. A
  parse with several formats is not chunked.
- **ADK-4 (D-077).** AI analytical contexts keep column names: a serialised
  column label (`{name, label_type}`) is no longer redacted as if it were a
  person's name, and `result_privacy.column_treatment` keeps its decisions
  (they were replaced by `[redacted]` for personal-looking columns). Values are
  still withheld exactly as before; a column name shaped like an e-mail address
  or phone number is still withheld.
- **ADK-6 (D-079).** A `decimal.Decimal` column is NUMERIC everywhere (numeric
  profile and checks; no false `possible_numeric_stored_as_text`); measurements
  are float64 with a new info finding `decimal_precision_loss`; `sum`, `min`,
  `max` stay exact Decimal; canonical JSON writes an exactly representable
  Decimal as a number (NaN as null) and refuses infinities and longer values;
  result-table cells keep the exact text.
- **ADK-7 (D-080).** Phone-like values (`+` and 8-15 digits) stay text on CSV/TSV
  load (with a load note; they became int64 without the `+`), a numeric cast
  refuses them (or warns `cast_phone_like:<col>:<n>` under `'null'`), and
  `possible_numeric_stored_as_text` no longer suggests converting them.
- **ADK-8 (D-081).** New check `id_column_not_unique` (warning, review) when a
  declared `id_column` has repeated or missing identifiers; counts only.
  `DEFAULT_CHECKS` now has 17 checks (with ADK-6's `check_decimal_precision`).
- **ADK-9 (D-082).** The CLI no longer crashes printing non-Latin column names on
  a console that cannot encode them (cp1252): non-UTF-8 stdout/stderr use
  `errors="backslashreplace"`.
- **ADK-11 (D-084).** `load_table` on CSV/TSV is about 1.8x faster (CPU) on a
  200k-row file with a code column and about 2x on all-numeric files, with the
  same tables and warnings (vectorised byte gates and token count, narrower
  code re-read, length test skipped when no line can exceed it). A control
  space (`\v`, `\f`, `\x1c`-`\x1f`) before a leading zero now marks a code
  like a space does. New benchmark case `ingest_csv_codes`. Recorded run
  (`docs/evidence/remediation/ADK_11/`): `ingest_csv` at 100k rows 1.44 s →
  0.85 s median; peak traced memory 22 → 60 MiB (byte masks over the file
  snapshot, bounded by `max_source_bytes`).

**Added**

- **ADK-5 (D-078).** `aggregate_by_period(timezone="Asia/Riyadh",
  naive_timezone=None)` (also on the facade): periods follow that zone's wall
  clock; naive values are refused unless `naive_timezone` names their zone;
  DST gaps/overlaps and unknown zones raise. Warnings
  `timezone_converted:<zone>`, `timezone_naive_localized:<zone>`; `parameters`
  always records both (null by default).
- **ADK-12 (D-085).** `aidatasetkit.KitLimits`: one row/column/cell/byte budget
  accepted wherever `IngestionLimits`, `TransformLimits`, `TemporalLimits`,
  `DiscoveryLimits`, `MultiValueLimits` or `FlattenLimits` is;
  `KitLimits.for_shape(rows, columns)`; `kit.to(IngestionLimits, **overrides)`
  converts it for one layer (resolved by class name, so `core` imports no layer).
  Defaults unchanged.
- **ADK-13 (D-086).** `DomainRule` exported from `aidatasetkit` and
  `aidatasetkit.profiling`.
- **ADK-15 (D-088).** `render_report(artifact, language="ar")` writes
  `<html lang="ar" dir="rtl">` and Arabic headings (English output
  byte-identical); `export_excel(right_to_left=True)`; new
  `aidatasetkit.core.messages` catalogue (en default and fallback, small ar
  catalogue). Finding messages and data are not translated.
- **ADK-10 (D-083).** Plain `pytest` works from a source checkout
  (`pythonpath = ["."]`); test IDs are stable across processes and collection
  fails on an ID holding a memory address.

**Docs**

- **ADK-16 (D-089).** `serialized_size_bytes()` is a method (USER_GUIDE fixed,
  docstring expanded); RELEASE_NOTES_0.1.0a1 carries a dated correction: the
  lightgbm floor of 0.1.0a1 is 4.6.0, as tagged.

### Changed (behaviour)

Items from a downstream consumer's feedback (NEW-CF-001..004, D-069..D-072).

- **NEW-CF-001 (D-069).** `class_imbalance` is judged relative to balance:
  `KitConfig.imbalance_threshold` is now the smallest acceptable ratio of the
  rarest class's row count to the largest class's row count (default `0.2`:
  reported when the largest class has more than five times the rows of the
  rarest). It was an absolute share of rows, so every perfectly balanced
  target with more than five classes was reported (10 classes x 10 rows:
  "rarest class covers 10.0% of rows, below the configured 20% threshold").
  A balanced target is now never reported. Details gain
  `minority_to_majority_ratio` and `majority_ratio`; the recommendation quotes
  the largest class's share (it quoted `1 - minority share`, wrong for more
  than two classes). **Migration:** a binary target whose minority share is
  between 16.7% and 20% is no longer reported at the default; pass
  `KitConfig(imbalance_threshold=0.25)` to keep the old binary cut exactly
  (a share below 20% is a ratio below 0.25).
- **NEW-CF-002 (D-070).** An `info` finding never raises the verdict, even
  when it carries `requires_review` (rule 3 of `decide_verdict` now counts only
  `warning` and above). It is still recorded and still listed among the review
  items. Before, every `possible_outliers` finding (info) was a verdict reason,
  so a clean table came back `review_required` (in the reported case 60
  reasons on 88 columns) and `aidatasetkit audit` exited 2 under the default
  `--fail-on review`. `possible_outliers` on a column whose finite values all
  lie in `[0, 1]` (a proportion, a share, a normalised histogram bin) is
  reported with `requires_review=False` and `bounded_unit_interval: true`, its
  fences clipped to `[0, 1]` (the Tukey values are kept as `tukey_lower` and
  `tukey_upper`). **Migration:** a CI gate that relied on outliers to stop a
  build no longer stops; declare the bound with a domain rule
  (`domain_rule_violation` is a warning) if a value must not occur.

### Added

- **NEW-CF-003 (D-071).** Above 50 numeric features, where the variance
  inflation check declines (`multicollinearity_not_assessed`), a rank check
  still runs: one thin SVD of the centred, unit-length columns (O(n x p^2), at
  most 500 columns and 2,000,000 cells, evenly spaced row subset beyond that).
  A singular value below `1e-7` of the largest is reported as
  `possible_linear_dependence` (warning, review) with `rank`, `rank_deficit`,
  `condition_number` and the `dependent_columns`, so exact dependence such as
  histogram bins summing to one is no longer missed on a wide table.
  `multicollinearity_not_assessed` gains `rank_checked` and
  `rank_column_limit`. At 50 features or fewer nothing changes (the VIF check
  already reports an exact dependence).
- **NEW-CF-004 (D-072).** `AuditBuilder(reveal_numeric_dominant_values=True)`
  and `aidatasetkit audit --reveal-numeric-dominant`: with redaction still on,
  a column's most frequent value is shown in plain text when it is a finite
  number (not a boolean, not text), in the column evidence and in the
  `constant_column` and `near_constant_column` findings; everything else stays
  a digest. Off by default (unchanged). Recorded as
  `reveal_numeric_dominant_values: true` in the settings, and so in the config
  fingerprint, only when on; default runs keep their fingerprint.

### Fixed

- **NEW-DOC-001.** `aidatasetkit transform`: a recipe step that left out a
  parameter failed as `InternalError (cause: KeyError)` (for example
  `normalize_text`, `drop_missing` or `scale_columns` with only `columns`, or
  `parse_dates` without `format`). Each step is now built through its
  `*_operation()` builder: an omitted optional parameter takes the builder's
  documented default, so the output equals the Python API call; a missing
  required parameter, or a parameter the builder does not take, is a
  `ValidationError` naming the step index, the operation and the parameter
  (exit code 1, nothing written). Builder refusals are prefixed with the step
  the same way. An unknown `operation_id` is reported as before.

## 0.1.0a1 — 2026-12-05

First alpha, tagged `v0.1.0a1` on GitHub. Install from the tag (see README);
nothing has been published to PyPI or TestPyPI. Everything below is new.

### R7: audit probes re-run (r5-candidate)

- **NEW-R7-001.** `rolling_metrics` and `moving_average` refuse a value column
  holding text, bytes or booleans (`ValidationError`); they were coerced to
  numbers, and text such as `"1,000"` leaked a raw pandas `DataError`. A window
  that holds `+inf` or `-inf` gives `NaN` for mean, sum, std, min and max and the
  result warns `non_finite_values:<column>:<n>`; such values were treated as
  missing with no warning (a window `[1, inf]` reported mean 1.0 and max 1.0).
  `count` still counts every non-missing observation.
- **NEW-R7-002.** CSV loading of full-precision floats is about 2.5x faster
  again: the R6-fix code-protection byte scan no longer matches decimal
  mantissas (it forced a text re-read and a per-cell Python test of every
  numeric column), and the per-cell test runs over one list instead of the
  Arrow array. Which columns are kept as text is unchanged (verified against
  the R6-fix implementation on generated files).

### R5-C: equal values and labels (r5c-candidate)

Policy D-064: a bool is never merged with a number; text never with a number;
equal numbers of different types (`1`, `1.0`) are one value.

- **NEW-R5B-001 (P2).** `FrequencyTable`, `TaskDetector` (classification
  profile) and `multi_value_frequencies(by=)` raise `ValidationError` for an
  object column holding `True` and `1` (or `False` and `0`); they used to count
  them as one value. `group_aggregate` keeps them as separate groups.
- **NEW-R5B-002 (P2).** `assign_categorical_segments` raises `SchemaError` when
  two distinct values share a text form (`0` and `"0"`) instead of merging
  them into one segment. `deterministic_score`'s
  `attrs["missing_values_treated_as_zero"]` is keyed by the real column label
  (API change: an int column `0` is now key `0`, not `"0"`).
- **NEW-R5B-003 (P3).** `compare_datasets` raises `SchemaError` for column
  labels sharing a text form (it raised a raw `KeyError`), and compares a
  non-text label present on both sides (it raised `KeyError` too).

### R5-A: dependencies and input amplification (r5a-candidate)

- **DEP-003.** The `parquet` extra requires `pyarrow>=17.0.0` (was 14.0.1).
  Advisory feeds list pyarrow below 17 under CVE-2024-52338 / PYSEC-2024-161.
  `constraints/minimum.txt` pins 17.0.0. No code or test assumed an older
  pyarrow.
- **DEP-002.** The reserved `boosting` extra requires `lightgbm>=4.6.0` (was
  4.0.0, PYSEC-2024-231). The extra stays: `models/registry.py` maps the
  boosting import names to it, and CI installs it. xgboost 2.0.0 and catboost
  1.2 keep their floors; no advisory was reported for them.
- **Hash-locked installs.** `constraints/locks/` holds hash-pinned,
  cross-platform (`uv pip compile --universal --generate-hashes`) lock files for
  the minimum (Python 3.11) and reference (Python 3.12) stacks. CI still
  installs with `-c constraints/*.txt`; see the R5-A report for the proposed
  `--require-hashes` job.
- **NEW-R5A-001 (P1): shared-string fan-out.** One shared string referenced
  from many cells was copied per cell by pandas 3 (Arrow strings): an 8 KB
  `.xlsx` (a 1,000,000-character string referenced 1,000 times) asked for 1 GB
  and ended in a raw `ArrowMemoryError`; a 724 KB `.xls` asked for 655 MB. The
  streamed cell text of `.xlsx` and `.xls` worksheets is now measured against
  the archive budget (8 x `max_source_bytes`) and refused with
  `DecodedSizeLimitError` (`max_decoded_bytes`). Running out of memory while
  the frame is built is a `ResourceLimitError` (`memory`), not a raw error.
- **NEW-R5A-002 (P2): `.xlsx` shared string table.** openpyxl holds the whole
  table as Python strings (about 7x its XML) before any cell is read. It is now
  counted first (located through `[Content_Types].xml` as openpyxl locates it,
  any namespace prefix) and refused past `max_cells` with `CellLimitError`. A
  table declaring a DTD is refused as malformed.
- **NEW-R5A-003 (P3): `.xls` row padding.** xlrd padded every row to the widest
  one before the cell limit applied; a 5 KB file with one cell at the last row
  and column allocated about 190 MB first. xlrd now reads ragged rows and the
  reader pads with missing cells after the shape is accepted. Values are
  unchanged.
- Pinned by `tests/unit/test_r5a_excel_amplification.py` (fixtures generated
  in the test, a few KB each) and `tests/unit/test_r5a_dependency_locks.py`.

### R6-fix: ingestion defects found on real data (r6-fix)

Behaviour changes on load, each deliberate (D-063); the reference audit
evidence is byte-identical. See `docs/limitations.md`, "Values, codes and names
on load (R6-fix)", and `docs/evidence/remediation/R6_FIX_REPORT.md`.

- **NEW-R6-007 (P0): codes keep their text.** A CSV/TSV column pandas would
  read as numbers stays text when a value is a digit string with a leading
  zero (`01`, `00123`), or, in a float64 column, an integer of 16+ significant
  digits; a warning names the column. `00123`, `0123` and `123` no longer
  collapse into 123. `LoadOptions(text_columns=...)` forces text for named
  columns. The YAML reader keeps an unquoted leading-zero scalar as text.
- **NEW-R6-001 (P1): only empty cells are missing.** CSV/TSV no longer apply
  pandas' default missing-value list: `NA`, `None`, `null`, `N/A`, `NaN`, ...
  stay text, as in JSON, XML and Excel, and a warning names text columns that
  hold such markers. `LoadOptions(na_values=("NA",))` reads named markers as
  missing. **Migration:** a file that writes gaps as `NA` (e.g. Palmer
  Penguins) needs `na_values=("NA",)` to keep its numeric columns numeric.
- **NEW-R6-004 (P2): SQLite columns are typed** by the storage classes they
  hold (`int64`, nullable `Int64`, `float64`; text, blobs and mixed columns stay
  `object`). For a column whose inspected values are numbers held as objects
  (no string among them), `possible_numeric_stored_as_text` now says "stored as
  Python objects, not a numeric dtype" instead of "stored as text"; the code,
  and so preprocessing, is unchanged.
- **NEW-R6-006 (P2): Windows-1252.** `cp1252` is a supported encoding.
  `detect_encoding=True` chooses cp1256 or cp1252 from whether the non-ASCII
  bytes form Arabic words or sit inside Latin words, refuses with both
  candidates named when that is undecidable, and no longer fails a UTF-8 file
  whose probe ends inside a multi-byte character.
- **NEW-R6-002 / -003 (P3): column names.** A blank header cell in CSV, TSV,
  `.xlsx` or `.xls` is named `column_<position>` (1-based) with a warning (was
  pandas' `Unnamed: N`, a `DuplicateHeadersError` listing `()`, or
  `__column_N`). `header=False` names columns `column_1` .. `column_n` (was
  integers 0 .. n-1, which no transform accepted).
- **NEW-R6-005 (P3):** the CSV/TSV snapshot is read in 1 MiB chunks instead of
  one `read(max_source_bytes + 1)`; a `MemoryError` there is a
  `ResourceLimitError`.
- Chunked profiling (`profile_delimited_chunks`) follows the same policy, so
  its population fingerprint still equals the loaded table's.
- Tests: `tests/unit/test_r6fix_ingestion.py`; the R6 strict-`xfail` repros in
  `tests/real_world/test_r6_findings.py` now pass and guard the fixes.

### R6: real-world dataset validation, Stage A (r6-candidate-work)

- No library change. `scripts/real_world_stage_a.py` downloads 19 public files
  (UCI, Palmer Penguins, World Bank WDI, Chinook, GOV.UK spend ledgers, Qatar
  Ministry of Finance budget, INSEE geographic codes). It checks each file's
  pinned sha256, keeps the data outside the repository, and runs 19 cases.
  Each case runs in its own memory-capped subprocess and is checked against
  independent oracles: stdlib `csv`/`sqlite3`/`decimal`, openpyxl, numpy,
  scipy and scikit-learn.
- `tests/real_world/test_stage_a.py` replays the cases and skips when the
  data cache is absent, as it is in CI. `tests/real_world/test_r6_findings.py`
  holds synthetic strict-`xfail` repros of NEW-R6-001..007.
- Evidence: `docs/evidence/remediation/R6_STAGE_A_REPORT.md` and
  `R6/STAGE_A_MANIFEST.csv` (licence, sha256 and size for each source).

### R5-B: performance and residuals (r5b-candidate)

- **PERF-005.** `multi_value_frequencies` (and `split_multi_value`) normalise
  each distinct piece once per call, skip the missing-value check for text
  cells and count rows per value without a set per key. Outputs are identical
  to the previous implementation (checked against a verbatim copy on both
  stacks). Indicative: about 1.7x faster at 200k rows on pandas 3.0.5, 2.3x on
  pandas 2.1.4.
- **PERF-002, PERF-007.** `docs/limitations.md` and `docs/api-guide.md` state
  the machine profile behind each figure and that chunked file profiling
  saves memory only at large sizes (and is slower). `scripts/benchmark_suite.py`
  records `run_parameters.machine_profile` (OS, CPU, RAM, Python, pandas,
  numpy, profile `id`, optional `--machine-profile` label) and the load
  average before and after a run; `--table` and `--compare` print the
  profiles. The report schema version is unchanged.
- **ARCH-005.** One documented non-finite policy for JSON outputs: NaN/NA/NaT
  become `null`; an infinity is refused (`canonical_json`: `SerializationError`;
  dashboard: `ValidationError`) unless the output counts replaced cells
  (agent-context tables: `null` plus `non_finite_cells`). Dashboard and
  agent-context cells share the new `core.serialization.json_scalar`
  (re-exported from `evidence.serialization`). No output changed.
- **NEW-R4A-001.** `AIDataFacade.transform` accepts `timeout_seconds` and
  forwards it to `apply_transform`.
- **NEW-R4B-002.** `AuditBuilder.build` refuses (`SchemaError`) a plan or
  lineage with two distinct labels sharing a text form (`0` and `"0"`), which
  used to give both the same lineage outputs.

- **RV4-001..003 and label-collision sweep.** `AIDataFacade.statistics()` is
  keyed by the real column label (**changed**: an integer-labelled column is
  `stats[0]`, not `stats["0"]`); it used to drop one of columns `0` and `"0"`.
  `TargetProfile.to_dict`, the artifact's target evidence, `ColumnKinds.to_dict`,
  `MultiValueFrequencies.to_dict` and agent-context result tables refuse labels
  that share a text form (`SerializationError`) instead of merging them
  (new helper `core.serialization.text_keyed`). Charts refuse such category
  columns (`InvalidVisualizationRequest`); grouped bars keep `1` and `True`
  apart. Residuals NEW-R5B-001..003 in `docs/limitations.md`.

### R4-A: facade typing (r4a-candidate)

- **ARCH-004 residual.** The 39 facade delegates that forwarded `**kwargs: Any`
  now declare the target function's parameters: same names, kinds, defaults
  and types. IDEs and mypy see the real signature. Existing keyword calls
  work unchanged. Where the target accepts an argument by position (for
  example `categorical_association(frame, row, column)`), the facade now
  accepts it by position as well. Two delegates keep `**`, because their target
  declares it: `build_multi_dataset_context(**sections)` and
  `refuse_postgresql(*_args, **_kwargs)`, which always raises. Pure delegates
  that took `Any` (`validate_relationship`, `apply_validated_join`,
  `export_dashboard_json`, `profile_segments`, and others) now carry the
  target's parameter types.
- `train()` and `training` are typed `TrainingResult`, and `cluster()` and
  `clustering` are typed `ClusteringResult`. Both were `Any` before.
- **mypy batch B2.** The facade has no mypy errors now (24 before), and the
  package ratchet went from 89 to 65 errors. `_require` is generic
  (`T | None -> T`) and the refusal status is typed `OperationStatus`. The
  facade's four `# type: ignore` comments are gone, and none were added.
- Only one observable difference: invalid calls are now refused in a
  different order. A missing required argument or an unknown keyword is a
  `TypeError` raised at the facade call, before the facade's own frame
  checks. Before, a call that also passed a non-DataFrame got `SchemaError`
  first. A call that is valid, or invalid in only one way, raises the same
  exception class as before.
- Pinned by `tests/unit/test_r4a_facade_signatures.py`. Its oracle is
  `inspect.signature` and `typing.get_type_hints` on each target.

### R4-B: evidence and visualization structure (r4b-candidate)

Behaviour changes:

- **ARCH-011.** `canonical`/`canonical_json` and `build_analytical_context`
  refuse a mapping whose keys share a text form (`{1: "a", "1": "b"}`) with
  `SerializationError`; they used to keep one value and silently drop the other.
  New helper `aidatasetkit.evidence.serialization.text_key`.
- **NEW-R3A-001.** `report.html` shows control characters (C0, DEL, C1) and bidi
  embeddings/overrides/isolates from data as visible `\xNN` / `\uNNNN` text, the
  same set the CLI filters (SEC-009). The artifact JSON is unchanged.

Structure (no behaviour change):

- **ARCH-007.** The fingerprint and canonical-JSON code moved to
  `aidatasetkit.core.fingerprint` and `aidatasetkit.core.serialization`;
  `transform` and `trends` import from there and no longer load the evidence
  layer. `aidatasetkit.evidence.fingerprint` is the same module object under its
  old name, and `aidatasetkit.evidence.serialization` re-exports every public name.
- **mypy batch B5.** Zero first-party errors left in `evidence/**`,
  `visualization/**` and `transform/lineage.py` (25 fixed): `_prepare_line` and
  `_prepare_time_series` are real `ChartPreparer` methods instead of a
  monkey-patch (two `# type: ignore` removed), `IngestionEvidence` is built field
  by field, and endpoint/spacing checks narrow explicitly. The example golden
  files are byte-identical on pandas 3 and pandas 2.

### R4-C: typing debt and architecture hygiene (r4c-candidate)

Behaviour changes:

- **LEG-001.** Profile text-length statistics (`ColumnProfile.text`) measure
  genuine strings only; non-string values in a categorical column are no longer
  measured via `astype(str)`, and `b""` no longer counts as an empty string.
- **NEW-R3A-002.** A CSV with a stray quote in an unquoted field, read with
  delimiter auto-detection, is still refused with `MalformedInputError`, but
  the message now names the malformed quoting and its line (as with
  `delimiter=","`) instead of "between 3 and 3 fields".
- **NEW-R4B-001.** `multivariate_summary` addresses columns by position: on a
  frame with columns `0` and `"0"` it reported correlation 1.0 and `None` (it
  read `"0"` twice); it now matches numpy and adds the warning
  `column_labels_share_text_form`. A duplicated real label in the selection is
  refused with `SchemaError`. Same pattern fixed in `assign_rule_segments`
  (real label, not `str(label)`); `FrequencyTable.to_dict` raises
  `ValidationError` instead of silently merging values with one text form.
- **mypy B1.** The SQLite `setconfig` hardening is gated on Python 3.12+ (it
  was already skipped on 3.11, now explicitly and disclosed in
  `docs/limitations.md`). `ModelFactory.create` is annotated `Fittable`
  (was `Estimator`); `ModelStrategy.validate_for` accepts `None`. The trainer
  and `ClusteringResult.predict` refuse an estimator without `predict` with
  `TrainingError` (unreachable for the built-in catalogue).
- `transform` `filter_rows`, called directly with a label that selects two
  columns, raises `ValidationError` (through the executor duplicate labels were
  already refused earlier with `SchemaError`).

Typing and hygiene (no behaviour change):

- mypy: 40 first-party errors fixed in 19 files; baseline 89 -> 49 (the rest
  are in `facade`, `evidence`, `visualization` and `transform/lineage.py`,
  owned by R4-A/R4-B). No `# type: ignore`, no `cast`, no `Any` widening.
  pandas-stubs is already pinned in `constraints/quality.txt` (dev tooling
  only); no new pin was needed.
- **ARCH-005.** One `trends._validation` module replaces four identical
  copies of `_require_frame` and `_unique_names`; differing helpers documented.
- **ARCH-008.** The architecture boundary test covers every package: no
  phantom `datasets` layer, every package in a forbidden pair, and an exact
  package-level dependency table.
- **ARCH-009.** groupby policy pinned per site (assessed, not merged).
- **ARCH-010.** `check_multicollinearity` and `measure_callable` split
  (bit-identical results); function-length ratchet test.

### R3-A: CLI, exports and visualization API (r3a-candidate)

Behaviour changes:

- **ARCH-001.** `aidatasetkit transform` runs the recipe on `load_table(path).frame`;
  every recipe used to fail with "TransformPipeline.run requires a DataFrame".
  It accepts the ingestion limit flags of `audit`, writes output and lineage
  atomically (no partial files; an earlier pair survives a failed run), and
  refuses an output/lineage path equal to the input or recipe. The lineage JSON
  gains `output_text_policy`.
- **ARCH-002 (CLI).** A recipe that is not JSON or not UTF-8 is a
  `ConfigurationError` (was `InternalError`). A missing transform input names
  its path (was `File not found: None`). An `OSError` is reported as its own
  type and reason (was `InternalError`). The `InternalError` line now names the
  cause's type and points to `--debug`. All still exit 1.
- **SEC-009.** Every CLI line is printed through a terminal-safe filter: control
  characters and bidi overrides become visible escapes.
- **SEC-010.** `export_csv` prefixes risky text cells (and headers) with `'`;
  `export_excel` writes every text cell as a string, never a formula. Both
  take `neutralize_formulas=True` and report the policy and count in
  `ExportResult.limitations` (was empty). The `transform` output CSV follows the
  same policy; `--no-formula-neutralization` opts out. New public helpers:
  `FORMULA_PREFIXES`, `neutralize_formula_text`, `write_neutralized_csv`.
- **P13-F03.** `aidatasetkit.visualization` re-exports `build_dashboard`,
  `export_dashboard_json`, the `panel_from_*` builders, `Dashboard*`,
  `DASHBOARD_SCHEMA_VERSION`, `LABEL_POLICIES`, `ExportResult`, `export_csv`,
  `export_excel`, `export_pdf_report` and `write_markdown_report`.
- New `python -m aidatasetkit.cli` entry point (same as the console script).

### R3-C: evidence, publication and residuals (CTO-039)

Behaviour changes, exactly:

- **RV-002 / CTO-039 A (truth classes, breaking for callers that pass plain
  reports).** `verified_relationship` now requires library-issued evidence: a
  `RelationshipValidationReport` created by `validate_relationship` in this
  process (also nested in a mapping), or the unmodified payload returned by
  `relationship_payload` / `build_multi_dataset_context` (now a
  `RelationshipEvidence`, a `dict` subclass registered with a content digest).
  A complete report passed as a plain mapping, a copy, an edited payload or a
  JSON round trip used to be `verified_relationship`; it is now
  `candidate_relationship`, with an `unverified_relationship_claims` note in the
  section `limitations`. New: `contracts.relationship.is_issued_report`.
  Context schema 1.0 and the kind vocabulary are unchanged.
- **CTO-039 B (privacy).** A value withheld from one result table is replaced
  in every section of the same context. Text values with nine or more
  consecutive digits outside words, decimals, digests and timestamps are
  redacted.
- **SEC-011 (publication reader).** `read_current` refuses (`CorruptPublicationError`)
  a symlinked, FIFO or device `CURRENT`, manifest or member, a symlinked
  `runs/` or run directory, and a manifest size that is not a non-negative
  integer; it reads at most the declared size + 1 (manifest 4 MiB, pointer
  64 KiB). Previously a symlinked member was returned as verified content and
  `/dev/zero` raised `MemoryError`.
- **SEC-012 (publication writer).** `publish_run` refuses (`PublicationError`)
  a `runs/` or `.staging/` that is a symlink or not a directory, before writing
  anything; previously three files were written outside the output directory.
  SECURITY.md now states the scope and the residual race.
- **SEC-013.** Published names and run ids are matched in full: `"audit.json\n"`
  is refused.
- **RV-005 (ingestion).** CSV/TSV are read once, bounded by `max_source_bytes`,
  from a descriptor proven to be a regular file (non-blocking open), and the
  encoding probe, the validation pass and `pandas.read_csv` all use that
  snapshot; pandas no longer re-opens the path. A file swapped for a larger one
  after the size check is a `FileSizeLimitError` (it used to be read whole); a
  change during the read or before the parse finishes is `MalformedInputError`.
  Peak memory now includes the file bytes during the load.
- **NEW-R2A-002 (= RV-004).** An `EMPTY_VALID` report's `projected_join_rows`
  follows `how` (left/right/outer keep the non-empty side, after the null-key
  policy) and equals the rows `apply_validated_join` returns.
- **NEW-R3C-001.** With one side empty, null keys on the other side under
  `null_keys="error"` make the report `INVALID` (`null_keys_present`) instead of
  `EMPTY_VALID` while the join refused; under `"drop"` they are counted and
  warned about.
- **NEW-R2C-001.** `StatisticsEngine.sum` is correctly rounded (`[1e16, 1,
  -1e16]` gives `1.0`, was `0.0`); infinities and NaN keep NumPy's IEEE result,
  a total beyond float64 is `±inf`.
- **AI-004.** A context section is omitted only when it cannot fit beside the
  sections kept (it used to drop every earlier section too).
- **AI-005.** `ContextLimits` below 1024 raises `ValidationError` (was bare
  `ValueError`); the over-budget refusal states the smallest size the inputs
  allow. The 1024 floor is unchanged (see limitations).
- **SEC-014.** The offline/deserialisation scanner resolves aliases and flags
  16 of the audit's 16 fixtures (was 3); the package still scans clean.
- **DEF-G12-003.** `SegmentComparisonResult.to_dict()` adds `values_location`,
  pointing to `evidence.result_payload()` for the compared values.
- **Exceptions.** `ContextLimits`, `as_mapping`, `RelationshipContract` and
  `compare_segments` raise `ValidationError` instead of `ValueError`/`TypeError`
  (R3-B makes `ValidationError` a `ValueError`; `as_mapping` was a `TypeError`).

### R3-B: public API and error contracts (CTO-039 §9)

Branch `r3b-candidate`, cut from `r2-candidate` (8741f0b). Not merged.
Findings: ARCH-002 (+NEW-TYPE-002), ARCH-006 (+P13-F02), ARCH-004 (+P13-F01),
ARCH-003, NEW-CAP-004, NEW-R3B-001.

**Behaviour changes:**
- **Builtin errors became library errors (ARCH-002).** 160 `raise ValueError`
  sites in core, contracts, ingestion, profiling, transform and trends now
  raise `ValidationError`; 3 internal control-flow raises (`KitConfig` and
  datetime cadence checks) were restructured away. `ValidationError` now also inherits `ValueError`, so
  `except ValueError` keeps catching them; the new `ValidationTypeError`
  (a `ValidationError` and a `TypeError`) is used where a wrong *kind* of
  argument used to surface as a raw `TypeError`. Every `ValidationError`
  subclass (`EmptyDataError`, `DomainError`, `EmptyInputError`, ...) is now a
  `ValueError` too.
- **Wrong argument kinds are refused up front.** A list or dict where a column
  label belongs, a number where a list belongs, an unhashable option value, a
  `limits`/`policy` object of the wrong class, a non-bool `center`, a non-int
  `lag`/`step`/`min_train`, an unparseable `as_of`, a non-str `week_anchor`, or
  an unknown `mann_whitney_u(alternative=...)` now raise `ValidationTypeError`
  (or `ValidationError`) naming the parameter, chained to the original error.
  Before, pandas/numpy/scipy raised `TypeError`, `KeyError`, `AttributeError`
  or `ValueError`. A falsy wrong-type `limits`/`policy` (`0`, `[]`, `{}`) used
  to fall back to the defaults silently and is now refused.
- **Error codes.** Every `AIDatasetKitError` carries `code`. Resource families
  keep their codes (`INGESTION_RESOURCE_LIMIT`, `TRANSFORM_RESOURCE_LIMIT`,
  `TRENDS_RESOURCE_LIMIT`, `DISCOVERY_RESOURCE_LIMIT`, `OPERATION_TIMEOUT`,
  `INTERNAL_ERROR`); the context family gains `CONTEXT_RESOURCE_LIMIT`; every
  other class gets its name in `UPPER_SNAKE_CASE` (`SchemaError` ->
  `SCHEMA_ERROR`). `aidatasetkit.core.exceptions.error_code_for` documents the
  rule.
- **Resource-limit attributes (ARCH-006).** `ContextResourceLimitError` takes and
  exposes `configured_limit` / `observed_value` like every other resource error;
  `limit_value` / `actual_value` remain accepted keywords and read-only
  aliases. `LibraryResourceLimitError` declares `code`, `limit_name`,
  `configured_limit` and `observed_value` for all subclasses.
- **`DecodedSizeLimitError`** (R1-A request C2): a `ResourceLimitError` subclass
  raised for `max_decoded_bytes` and `max_compression_ratio` refusals of
  `.xlsx`, Parquet and Feather. `except ResourceLimitError` still catches it;
  code that compared `type(error) is ResourceLimitError` must use `isinstance`.
  The public `IngestionLimits.max_decoded_bytes` field (request C1) was not
  added; see limitations.
- **Exception chaining.** An out-of-memory refusal while decoding Parquet,
  Feather or `.xlsx` keeps the `MemoryError` as `__cause__` (was `from None`).
- **`IpcFormatError`** is now a `MalformedInputError` as well as a `ValueError`.
- **Pickling (NEW-R3B-001).** Library errors survive `pickle` (resource-limit
  errors with keyword-only constructors used to fail to unpickle, e.g. across
  `multiprocessing`).
- **Facade (ARCH-004).** `AIDataFacade.for_analytics()` builds a target-free
  session for the analytics delegates; its `load()` raises
  `WorkflowStateError`. `AIDataFacade()` without a target is still refused with
  `SchemaError` (the message now names `for_analytics`). The 44 delegates
  declare their target's return type instead of `Any`; keyword arguments are
  still forwarded as `**kwargs`.
- **Run records (ARCH-003).** `aidatasetkit.facade.RECORDED_OPERATIONS` declares
  the seven methods that record (`load`, `profile`, `check_quality`,
  `transform`, `transform_pipeline`, `join_tables`,
  `build_analytical_context`). `load` now records its refusals (message
  withheld, as it can quote target labels), and a new `load` no longer erases
  the operation log.
- **Star import (NEW-CAP-004).** `from aidatasetkit.core import *` works;
  `ClusterEstimator` and `Fittable` are importable from `aidatasetkit.core`.
- **Fixed regression hazard.** `forecast`/`backtest_forecast` raised the
  missing-cutoff refusal inside a `try` that catches `ValueError`; with the new
  bases it would have been swallowed. The refusal is now raised outside it.

### Independent review of R1 + R2: fixes (review/r1-r2-independent)

A different-family reviewer (Grok 4.7) verified 56 of 58 claimed fixes and reported
five findings, all recorded in `docs/cto/OPEN_FINDINGS_REGISTER.csv`.

- **RV-001 (privacy).** A result column inferred to be a measure now redacts
  any whole-number cell of nine or more digits, and the same value is scrubbed
  wherever the producer repeats it in its evidence (also when the table holds
  `12345678901.0` and the evidence `12345678901`). Declared measures
  (`column_roles`, `allow_columns`) are exported unchanged.
- **RV-002 (truth classes).** `derive_relationship_kind` counts a
  `relationship_validation` mapping as verified only when it has the full
  report shape, including an explicit empty `violations` list. A bare
  `status: "verified"` flag is `insufficient_evidence`.
- **RV-003 (privacy).** Text under a key containing `name` is redacted unless
  the key names a structural thing (`column_name`, `test_name`, ...).
- **RV-004** is the registered NEW-R2A-002; **RV-005** (CSV re-read window,
  refused but parsed) is open for R3.

### R2 remediation: scientific, statistical and financial correctness (CTO-038)

The candidate branch is `r2-candidate`, stacked on `r1-candidate`. It is not
merged into main or released. Numerical results change only where the old
result was wrong or the convention was undisclosed.

**Aggregation (`group_aggregate`, `pivot`, `aggregate_by_period`, `financial_trend`, `cross_dataset_aggregate`):**
- `sum`, `mean`, `median` and `std` refuse text, bool and categorical columns
  with `ValidationError`. Previously text was concatenated, a raw `TypeError`
  escaped, or `True` values were counted.
- A `sum` with no observed value is null, not 0.
  - New metrics: `sum_groups_without_observed_values`,
    `sum_missing_values_skipped`.
  - New warnings: `sum_no_observed_values:<name>:<n>`,
    `sum_skipped_missing_values:<name>:<n>`, `non_finite_values:<name>:<n>`.
- `group_aggregate(missing_groups=...)` defaults to `"keep"`, not `"drop"`. An
  explicit `"drop"` is reported as `dropped_missing_group_rows:<n>`.
- Categorical keys never produce groups for unused categories, on every
  supported pandas version. Previously pandas < 3 produced phantom rows. This
  also covers `validate_relationship` key counts, relationship discovery and
  grouped `fill_missing`.
- `cross_dataset_aggregate` refuses reductions other than `min`/`max` on
  dimension-side columns under one-to-many and many-to-one.
- `RelationshipContract.duplicate_keys` defaults to `"auto"`: `"allow"` for
  1:m and m:1, `"error"` otherwise.
- `apply_validated_join` with one empty side follows `how` and enforces key
  policies on the other side. It previously always returned 0 rows.
- `aggregate_by_period(missing_periods="complete")`: the `count` of an inserted
  period is `0`.
- `financial_trend`: `margin_ratio` is `None` for negative-revenue periods; a
  new `negative_revenue_periods` field; a float64 precision limitation.
- `panel_from_financial` notes now carry the result's warnings.

**Time series:**
- `detect_trend`:
  - The magnitude is the OLS slope against the real time axis: per order
    unit, **per day** for datetime `order_by`, per period for `Period`.
    Previously it was per observation.
  - Text order labels keep a per-row slope and carry
    `trend_time_axis_row_position`.
  - A series is `constant_series` only when every value is exactly equal.
- `seasonality_indicators` drops lag pairs that touch a missing value.
- `temporal_anomaly_candidates`:
  - Groups that can never reach the threshold are `insufficient_data`.
  - Groups holding ±inf are `undefined_nonfinite`.
- `forecast`, `naive_forecast` and `seasonal_naive_forecast`: a `train_cutoff`
  that cannot be compared in the order column's own type raises
  `ValidationError`, with no string fallback. This closes a future-data leak
  (NEW-CAP-002).
- `backtest_forecast` matches actuals by calendar period, so month-end, weekly
  and intraday series now evaluate.
- `period_over_period` refuses duplicate (period, group) keys instead of
  cross-joining them.
- `compare_periods`, `before_after` and grouped `actual_vs_target`:
  - A side with a missing value is unknown (`undefined_missing_*`, warning
    `partial_coverage_missing_values:<k>`).
  - New `missing_value_rows` metric.
- `percentage_change` and `absolute_change`:
  - str, bytes and bool are refused.
  - inf, NaN and overflow give `undefined_nonfinite`.
  - Text or bool value columns are refused across the compare functions.

**Statistics and scoring:**
- `cramers_v` and `categorical_association`: Cramér's V on a 2x2 table is the
  standard uncorrected value. A perfect association read 0.8; it now reads 1.0.
- `chi_square_independence` and `categorical_association` take a new
  `correction=True` keyword; the default output is unchanged, and the
  convention is recorded in `assumptions`.
- Invalid tables raise `ValidationError`.
- `ttest_independent` and `mann_whitney_u`: degenerate inputs give
  `status="undefined"` with `non_finite_test_result` and `None` values.
  Previously they returned `ok` with inf or NaN.
- `multivariate_summary`: a constant column has no VIF entry. Previously it
  reported 1.0.
- Columns whose spread is only float rounding noise are constant for z-scores,
  moments, correlation and table scaling.
- `weighted_metric` and `composite_metric`:
  - Unknown methods, negative weights and text are refused.
  - inf, NaN and overflow give `undefined`.
- **Breaking:** `deterministic_score` refuses missing values by default. Pass
  `missing="zero"` for the old fill; the count is recorded in `attrs`.
- `assign_numeric_bins`:
  - Separate `<missing>`, `<non_numeric>` and `<out_of_range>` labels.
  - Invalid bins are refused.
  - inf no longer crashes.
- `percentile_ranks(method="ordinal")` works.
- `compare_segments`: text value and weight columns are refused; inf gives a
  `None` statistic with a warning.
- `profile_delimited_chunks`: the column `sum` equals `math.fsum`, and the mean
  is derived from it.

No schema version moved: audit 1.6, context 1.0, run-record 1.0. No new
dependency.

### R1 remediation: security, privacy and silent data loss (CTO-037)

Fixes from the CTO-036 audit (`docs/audit/independent/`). The candidate branch
is `r1-candidate`; it is not merged into main or released.

**Behaviour changes** (all intentional; each one replaces a silent wrong
result or an unbounded allocation):

- **Excel `.xlsx`:**
  - The declared `<dimension>` is no longer trusted. Rows and columns are read
    from the cells themselves; a mismatch is a warning, never truncation.
  - Archives with duplicate members, a declared uncompressed size above
    8 × `max_source_bytes`, or a member over 1 MiB with a compression ratio
    above 100 are refused with `ResourceLimitError`.
  - Out-of-order or repeated rows and repeated cells are refused; openpyxl
    used to drop or overwrite them silently.
- **Parquet and Feather:**
  - Footer and IPC metadata are checked, then reads are bounded.
  - A decoded size above 4 × `max_source_bytes` (256 MiB by default) is
    refused, and Feather `max_rows` applies before any decompression.
  - `ArrowMemoryError` is `ResourceLimitError(limit_name="memory")`, not
    `MalformedInputError`.
- **XML and YAML:**
  - Over-limit input raises a complete `RecordLimitError`, not `TypeError`.
  - YAML no longer accepts `max_records + 1` records.
  - XML is streamed, so the limit fires on the first record past it.
- **`max_field_length`** now applies to JSON, JSONL, YAML, XML, Parquet and
  Feather.
- **CSV:**
  - The process-wide `csv.field_size_limit` is never set to a caller's limit.
  - A file whose identity changes between validation and parsing is refused.
- **AI context (`result_payload`, producer results, `build_analytical_context`):**
  - Result-table cells are **default-deny**. Only non-identifier numeric
    measures and declared period/structural columns are exported in clear;
    other cells are redacted, and group labels are digested.
  - Every decision is recorded under `result_privacy`, and
    `provenance.redaction_policy` names the policy.
  - Opt in with `allow_columns`, `column_roles` or `label_policy`.
- **Relationship truth classes:**
  - The kind of the `relationships` section is derived from the evidence:
    candidate-only gives `candidate_relationship`; empty or rejected-only gives
    `insufficient_evidence`.
  - A caller override cannot raise a section to `verified_relationship`
    without validated evidence. Unsupported overrides are refused and recorded.
- **`limitations`** must be a sequence of strings. A bare string is refused.
- **Dashboard:** series labels, frequency categories and undeclared text
  columns are digested by default. `label_policy="clear"` is an explicit opt-in.
- **Joins:**
  - Key pairs from different equality families (bool vs number, naive vs
    tz-aware datetime, timedelta vs number, text vs number) are refused with
    `ValidationError` before any merge.
  - The projected size equals the real merge length.
- **Pivot with several index columns:**
  - Only the combinations that actually occur are output; no rows are
    fabricated.
  - The shape is checked against the limits before allocation.
- **`aggregate_by_period` and `financial_trend`:**
  - A missing group key is kept as its own group (`missing_groups="keep"`,
    the default) and reported, or refused (`"refuse"`). It is never dropped.
- **`cross_dataset_aggregate`:**
  - Fact rows without a matching dimension row are counted and reconciled
    (`unmatched_facts="report"`, the default) or refused.
  - Such results carry `status="fact_coverage_incomplete"`, never `verified`.

### G2–G12 functional closure (summary)

Evidence: `docs/evidence/` (one report per wave) and the seals
`G11_FINAL_CERTIFICATION_SEAL.md`, `G12_FINAL_CERTIFICATION_SEAL.md`.
Functional certification reached 232/232 on main `14b4003`; that is not a
production-readiness claim. The package version stays `0.1.0a1`; nothing is
published or tagged.

- **Profiling (G2):** datetime and text summaries (artifact schema `1.5` → `1.6`).
- **Transforms (G3):** declared operations (select, filter, cast, derive, fill,
  normalize text, map categories, parse dates, group aggregate, pivot,
  unpivot, join, scaling) with lineage records; inputs never modified.
- **Statistics (G4):** moments, correlation, t-test, Mann–Whitney U,
  categorical association, multivariate summary, EDA report.
- **Temporal analytics (G5):** period aggregation, period-over-period,
  rolling metrics, trend, anomaly candidates, seasonality indicators,
  segment and dataset comparison, baseline forecasts and backtests.
- **Segmentation and scoring (G6):** categorical, numeric-bin and rule
  segments, profiles, percentile ranks, weighted and composite metrics.
- **Several datasets (G7):** schema and relationship contracts, discovery of
  candidate relationships, validated joins, cross-dataset aggregation and
  comparison.
- **Visualization and exports (G8):** line and time-series charts, CSV, Excel,
  Markdown and PDF exports.
- **AI-agent context (G9):** analytical context schema `1.0` with truth notes,
  redaction and a byte budget; no network, no LLM.
- **Security and evidence (G10):** run records (schema `1.0`), resource-limit
  error family, offline and safe-deserialization checks.
- **Performance and compatibility (G11):** benchmark suite, chunking,
  cooperative timeouts, macOS and Python 3.13/3.14 in CI, warnings as errors,
  ruff, mypy ratchet.
- **Business scenarios (G12):** `flatten_records`, `split_multi_value`,
  `multi_value_frequencies`, `financial_trend`, `prepare_scoring_inputs`,
  dashboard JSON `1.0` (`build_dashboard`, `export_dashboard_json`),
  `result_payload`, `build_multi_dataset_context`.
- **Developer experience (P13):** `docs/api-guide.md` and ten runnable
  examples in `examples/end_to_end/`, executed in CI.

Known open findings (P14): `deterministic_score` treats missing or
non-numeric inputs as 0, and a `sum` over an all-missing group returns 0. See
`docs/limitations.md`.

### G1-W10 legacy .xls worksheets

Evidence: `docs/evidence/G1_W10_XLS_READER_REPORT.md`. Status: PASS.

- A local `.xls` workbook loads through `load_table(..., sheet=)` and the CLI `--sheet` flag. xlrd is on the existing `excel` extra (`xlrd>=2.0.2,<3`). openpyxl still reads `.xlsx`. xlrd is not a core dependency. A core install refuses `.xls` with `MissingDependencyError` naming that extra.
- One eligible worksheet is one table. The name match is exact. One worksheet may omit `sheet=`; more than one requires it. Hidden and very-hidden worksheets stay eligible. A renamed HTML, XML, or ZIP payload is refused before it is treated as BIFF.
- Formulas are not evaluated. Only the cached result is kept. A missing cache is a missing cell. An Excel error cell is refused without the code or the formula text.
- Macros and VBA are not executed, extracted, or described. The reader ignores them. That is not a safety verdict.
- G1-05 is `SUPPORTED_AND_TESTED`. Recorded progress is G1 22/26 = 84.62% and overall 114/232 = 49.14%. Artifact schema stays `1.4`. Publication schema stays `1.0`. Package version stays `0.1.0a1`. The reader is bounded by the file-size limit and is not a streaming reader.

### G1-W9 synchronous iterables of records

Evidence: `docs/evidence/G1_W9_RECORD_ITERABLES_REPORT.md`. Status: PASS.

- `load_table` accepts a synchronous iterable of mappings as well as a list or
  tuple. The iterable is read once, at most one pull past `max_records`,
  shallow-copied, and materialized as one DataFrame with source kind
  `records`. The records limits apply: `max_records`, `max_keys_per_record`,
  `max_columns`, `max_cells`, and `max_record_chars`. A generator is closed
  on the way out. Async iterables, a bare mapping, `bytearray`, `set`,
  `frozenset`, and `range` are refused.
- `AIDataFacade.load` still requires a DataFrame. Compose them as
  `facade.load(load_table(source).frame)`.
- G1-13 is `SUPPORTED_AND_TESTED` for `load_table` ingestion. Recorded
  progress is G1 21/26 = 80.77% and overall 113/232 = 48.71%. Artifact schema
  stays `1.4`. Publication schema stays `1.0`. Package version stays `0.1.0a1`.

### G1-W8 strict ISO date text

Evidence: `docs/evidence/G1_W8_DATE_TEXT_INFERENCE_REPORT.md`. Status: PASS.

- A full audit recognizes textual columns of strict ISO dates
  (`YYYY-MM-DD`) and datetimes (`YYYY-MM-DDTHH:MM:SS`, optional fraction,
  optional `Z` or numeric `±HH:MM`). The result is `date_inference` on the
  artifact. Values are not converted. Operational detected kind, the verdict,
  and the dataset fingerprint stay unchanged. Ambiguous and localized forms
  are not recognized. Chunked profiling does not run the scan.
- Artifact schema is now `1.4`. The churn semantic fingerprint moved from
  `2a33aff5…` to `60375e40…` because the new record is present with an empty
  column list; rolling the record back restores `1.3`. Publication schema
  stays `1.0`. Package version stays `0.1.0a1`.
- G1-22 is `SUPPORTED_AND_TESTED`. Recorded progress is G1 20/26 = 76.92%
  and overall 112/232 = 48.28%.

### G1-W7 worksheet selection evidence

Evidence: `docs/evidence/G1_W7_EXCEL_SHEET_EVIDENCE_REPORT.md`. Status: PASS.

- An `.xlsx` workbook still loads through `load_table(..., sheet=)` and
  `aidatasetkit audit --sheet`. The match is the exact worksheet title. One
  eligible worksheet is selected when the name is omitted. Hidden and
  very-hidden worksheets stay eligible. Chartsheets are excluded. The selected
  title is `source_selector` with kind `sheet`, including the automatic case,
  and it participates in the config fingerprint.
- `max_field_length` applies to textual and binary cells on the selected
  worksheet, before a DataFrame is published. An unselected worksheet is not
  measured against the row, column, cell or field-length limits. The
  source-byte limit still covers the whole file.
- Artifact schema stays `1.3`. Publication schema stays `1.0`. Package version
  stays `0.1.0a1`. G1-24 is `SUPPORTED_AND_TESTED`. Recorded progress is
  G1 19/26 = 73.08% and overall 111/232 = 47.84%.

### G1-W6 read-only SQLite table

Evidence: `docs/evidence/G1_W6_SQLITE_READER_REPORT.md`. Status: PASS.

- **Local SQLite** `.sqlite` and `.sqlite3` files, through the standard-library
  `sqlite3` module. One ordinary table is loaded into a DataFrame after the
  resource checks. Exactly one eligible table is selected automatically;
  `load_table(..., table="name")` and `aidatasetkit audit --table NAME` name
  one when several exist. The file is opened with `mode=ro` and
  `PRAGMA query_only=ON`. Caller SQL, `ATTACH`, `executescript`, views, virtual
  tables, their shadow tables, and `sqlite_*` tables are refused. Ordinary
  tables are classified with `PRAGMA table_list` when SQLite provides it. If
  that classification is unavailable and the file defines a virtual table, the
  file is refused. `.db` is not a supported suffix.
  PostgreSQL, SQLAlchemy and database URLs are not supported. Chunked profiling
  stays CSV/TSV only.
- INTEGER, REAL, TEXT, BLOB and NULL are preserved as `int`, `float`, `str`,
  `bytes` and `None`. An empty table keeps its columns. A zero-byte file is
  empty input.
- **Artifact schema `1.3`.** Every artifact gains `source_selector`, `null`
  unless a relation inside the file was chosen. The selected table is part of
  the config fingerprint. Publication schema remains `1.0`. Package version
  remains `0.1.0a1`. G1-14 is `SUPPORTED_AND_TESTED`. Recorded progress is
  G1 18/26 = 69.23% and overall 110/232 = 47.41%.

### G1-W5 chunked profiling for CSV and TSV

Evidence: `docs/evidence/G1_W5_CHUNKED_PROFILING_REPORT.md`. Status: PASS.

- **Opt-in chunked profiling** of `.csv` and `.tsv` via
  `profile_delimited_chunks` and `aidatasetkit audit --chunked-profile`. The
  chunked command does not call `load_table` or `DataProfiler.profile`. The
  default audit still loads the whole table and does not call this path.
  Resource limits are unchanged and still refuse an over-limit file before a
  scratch directory is created.
- The scan covers the population in bounded memory. Counts, missing values,
  finite and infinite counts, duplicate rows, and the numeric minimum, maximum,
  sum and mean are exact online accumulators. Distinct values and row identity
  use length-prefixed keys in scratch storage. Quartiles are always a bounded
  deterministic sample (`deterministic_reservoir`), labeled
  `deterministic_approximation`, and are not a verdict input. The fingerprint
  is the population fingerprint, folded from scratch files in fixed-size
  blocks. Scratch files are private and removed on success, failure and
  interruption.
- The chunked artifact is profile-only, at stage `profiled`. Its verdict is
  blocked with the reason "Full-table audit verdict is unavailable in chunked
  profiling mode." Quality findings, task detection and preprocessing are
  recorded as unavailable. The ingestion record describes the file;
  `memory_bytes` is null because no frame was built. The config fingerprint
  covers the scan contract (chunk size, reservoir size, sampling, encoding,
  delimiter, header, resource limits, fingerprint algorithm) and not the path
  or the clock. `AuditBuilder.build_chunked` takes no `settings` argument.
  The reservoir capacity parameter is `quantile_sample_size`.
- **Artifact schema `1.2`.** The artifact gains a typed `chunked_profiling`
  record, `null` on the default path. Publication schema remains `1.0`.
  Package version remains `0.1.0a1`. G1-25 is
  `SUPPORTED_AND_TESTED`. Recorded progress is G1 17/26 = 65.38% and
  overall 109/232 = 46.98%.

### G1-W4 format expansion: Excel .xlsx

Evidence: `docs/evidence/G1_W4_XLSX_READER_REPORT.md`.

- **Excel `.xlsx`** reader through the new optional `excel` extra (openpyxl).
  A workbook is one worksheet's table: the first row is the header, and the
  row/column/cell budgets are enforced from the worksheet's declared dimensions
  before any cell is materialized. A multi-sheet workbook is refused as
  ambiguous unless the `sheet=` argument names one; a macro-enabled archive
  (`xl/vbaProject.bin`) is refused; a corrupt zip is `MalformedInputError`,
  never a bare openpyxl/zip error. Formulas read as their cached values
  (`data_only=True`); a missing openpyxl is `MissingDependencyError` naming the
  extra.
- `load_table` gains a keyword-only `sheet` argument, refused for every
  non-xlsx source. The CLI accepts `.xlsx` and `--sheet`. A header with no
  data rows is empty input, the same as every other reader; a blank data row
  is kept. Encoding, delimiter and `header=False` are refused on an Excel
  file rather than ignored.
- Artifact schema remains `1.1`, publication schema `1.0`, fingerprints
  unchanged. 6 dedicated mutations, 6 killed (`scripts/g1_w4_mutations.py`).

### G1-W3 format expansion: JSON, JSONL, Parquet, Feather

Evidence: `docs/evidence/G1_W3_FORMAT_READERS_REPORT.md`.

- **JSON and JSONL** readers in `aidatasetkit.ingestion`: a `.json` file is an
  array of flat objects, a `.jsonl`/`.ndjson` file is one object per line.
  Duplicate keys, nested values, non-standard `NaN`/`Infinity` constants and
  non-object records are refused with structured errors, never read silently.
  JSONL is checked as it streams: a limit refusal stops reading at the
  offending line. Both share the one records authority in the loader.
- **Parquet and Feather** readers through the new optional `parquet` extra
  (pyarrow, floor 14.0.1 — the CVE-2023-47248 fix). Parquet row, column and
  cell budgets are enforced from the footer before any data is materialized;
  Feather enforces columns from the IPC schema before data and rows/cells
  before the pandas conversion. Corrupt files are `MalformedInputError`;
  a missing pyarrow is `MissingDependencyError` naming the extra.
- CLI audits accept the new formats; `audit.json` records their ingestion
  metadata. Artifact schema remains `1.1`, publication schema `1.0`,
  fingerprints unchanged.
- 11 dedicated mutations on the new guards, 11 killed
  (`scripts/g1_w3_mutations.py`); the G1-W1 and G1-W2 harnesses re-run green.

### G1-W2 resource governance and large-input safety

Evidence: `docs/evidence/G1_W2_RESOURCE_GOVERNANCE_REPORT.md`.

- Added immutable `IngestionLimits` policy with finite defaults for source bytes,
  rows, columns, cells, CSV/TSV field length, records, record keys and record
  character volume.
- Enforced limits before pandas parsing or analysis for files, DataFrames and
  supported records. CSV/TSV row, shape and field checks fail during the
  existing streaming validation pass.
- Added structured resource-limit errors and matching CLI flags. Omitted CLI
  flags inherit the finite library defaults; resource refusal does not create a
  publication or replace `CURRENT`.
- Artifact schema remains `1.1`; publication schema and fingerprints remain
  unchanged. This work does not add true chunked profiling or generator support.

### G1-W1 ingestion foundation

Evidence: `docs/evidence/G1_W1_INGESTION_FOUNDATION_REPORT.md`.

- **`aidatasetkit.ingestion.load_table`** — the one table-reading authority:
  `.csv` and `.tsv` paths (`pathlib.Path`, never a bare string), pandas
  DataFrames and lists of records, returning `LoadedTable(frame, metadata)`.
  Every input is read correctly or refused with an `IngestionError`; nothing is
  read into a wrong table silently.
- **Fixed — a semicolon CSV was read as one column** (audit P0-2). Delimiters
  `,` `;` tab `|` are detected with quoting honoured; an ambiguous file is
  refused, a named delimiter the file does not use is refused, and every row's
  field count is validated — pandas pads a short row, this refuses it.
- **Explicit encodings**: utf-8, utf-8-sig (or a byte-order mark), latin-1,
  cp1256. No detection; an undecodable byte is `EncodingError`, never a raw
  `UnicodeDecodeError`.
- **CLI**: reads `.tsv` as well as `.csv`; new `--encoding` and `--delimiter`
  (`tab` for a tab). Duplicate-header detection moved into ingestion.
- **Artifact**: a new `ingestion` record in `audit.json` and an *Input* section in
  `report.html`. The semantic fingerprint moved (`0f0fd1d5…` → `00783893…`); the
  migration is recorded.
- **Artifact schema `1.1`** (G1-W1 closure). As first merged (`90ecfae`), G1-W1
  added the `ingestion` key but left `schema_version` at `1.0`, against the
  contract that a change of shape is identifiable from the version alone. It is
  now `1.1`, a minor bump because the change is additive; `lineage.json` carries
  the same version. `publication_schema_version` stays `1.0` — the run layout
  did not change — and so does the package version. The fingerprint moved again
  (`00783893…` → `3e93dd5e…`), recorded as its own migration step.
- Not yet: automatic encoding detection, input size limits, date inference,
  chunked reading, JSON, Excel, Parquet.

### G0 baseline stabilisation

Evidence for every item: `docs/evidence/G0_FINAL_CERTIFICATION_REPORT.md`.

- **Breaking — output layout.** `aidatasetkit audit` publishes each run as a
  complete set under `<output>/runs/<run_id>/` with a `manifest.json` of sizes
  and SHA-256 digests, and makes it current by atomically replacing
  `<output>/CURRENT`. Read runs with `aidatasetkit.evidence.read_current`, which
  verifies the whole set or refuses it. Nothing is written at the root of
  `--output` any more; files an older version left there are not touched.
- **Validation and final test are separate.** `AIDataFacade.evaluate()` scores
  the validation rows, which also rank a comparison;
  `status["validation_used_for_selection"]` says when they did.
  `evaluate_final()` scores the external test frame once and freezes the
  experiment: comparing, selecting and training refuse until new data is loaded.
- **Breaking — `KitConfig.cv_folds` removed.** Nothing read it; there is no
  cross-validation. The config fingerprint moved, and the migration is recorded.
- **Multicollinearity check** (twelfth default check), bounded to 50 numeric
  columns and 20,000 rows, overflow-safe, with a validated threshold.
- **Overflow.** Integers beyond float64 are counted exactly on pandas 2; means,
  medians, quantiles and standard deviations of values near 1e308 are exact
  instead of `nan`/`-inf`; a range beyond float64 is recorded as undefined.
- **Dependency floors** raised to the tested minimum: numpy 1.26.4, pandas 2.1.4,
  scipy 1.11.4, scikit-learn 1.6.1 (from an untested 1.4). SciPy 1.11 works again.
- The package description no longer claims a "signed-off" artifact.

### The guided workflow

- **`AIDataFacade`**, exported from the package root — one object walking load,
  profile, statistics, quality, prepare, compare, select, train, evaluate,
  predict. Every method delegates; the facade owns sequence and state and decides
  nothing about data. It is optional, and for identical inputs it produces
  results identical to calling the layers directly, which the suite asserts.
- The root export is **lazy** (PEP 562), so `import aidatasetkit` still pulls in
  no scikit-learn and the CLI keeps its fast path for a mistyped file name.
- `prepare()` **fits nothing**. It derives the plan for each distinct capability
  profile from the training side of the split; fitting there would move a fit
  ahead of the split and destroy evaluation.
- Data the quality checks call `BLOCKED` **cannot be trained through the facade**,
  and there is deliberately no override parameter. `aidatasetkit.training`
  remains available for anyone who has read the findings and means to proceed.
- **`aidatasetkit.prediction`** — `PredictionResult` and `predict_frame`.
  Classification predictions come back as the caller's original labels;
  probability columns are named by those labels rather than positioned.
  Regression predictions touch no encoder.

### Clustering

- **Six clusterers** — `kmeans`, `minibatch_kmeans`, `dbscan`, `optics`,
  `agglomerative` and `birch` — on the same `ModelStrategy`, the same
  `ModelCapabilities`, the same registry and the same factory as the eighteen
  supervised models. Twenty-four models still need only **five** preprocessors
  between them, and all five are now shared across task families: Gaussian naive
  Bayes was the last model sitting alone on a pipeline, and OPTICS and
  Agglomerative joined it.
- **Every one of the six requires scaling**, which is six measurements that
  happened to agree rather than a family-level assumption. On three separated
  blobs with one feature recorded in a unit `1e5` larger, DBSCAN scored an
  adjusted Rand index of **0.000** unscaled against **1.000** standardised — it
  recovered nothing at all, because `eps` is an absolute distance and nothing in
  the data says what a column was measured in.
- **`supports_out_of_sample_assignment`** — a new capability, false by default.
  `KMeans`, `MiniBatchKMeans` and `Birch` keep enough fitted state to place a row
  they never saw; `DBSCAN`, `OPTICS` and `AgglomerativeClustering` produce a
  labelling of the fitted rows and define no rule for any other row. Asking one
  of those three to assign is refused with the reason, rather than approximated
  by refitting — which would produce a different partition, not an assignment
  into this one.
- **`Estimator` was split.** It required `predict`, and three of these six do not
  have it, so a new `Fittable` (fit, get_params, set_params) sits beneath both
  `Estimator` and a new `ClusterEstimator` (fit_predict). The members required by
  `Estimator` are unchanged, so nothing that satisfied it before stops doing so.
  The overlap between `Estimator` and `ClusterEstimator` is exactly the set of
  models declaring out-of-sample assignment, and the contract tests assert the
  protocol and the declaration agree rather than trusting either alone.
- `ClusteringRunner` and `ClusteringResult` in `aidatasetkit.training`, kept apart
  from `ModelTrainer` rather than folded into it. **Its metrics are in-sample**,
  computed on the rows the model was fitted on, and the module says so at length:
  there is no target for a score to be inflated by, the metrics are internal, and
  three of the six could not score a held-out set even in principle. A high
  silhouette describes this partition; it is not evidence that it will reproduce.
- Noise is never counted as a cluster. `-1` is the algorithm declining to assign,
  so it is excluded before any metric is computed and reported separately as
  `noise_count`.
- `AIDataFacade(task="clustering")` takes **no target**, and naming one is
  refused rather than ignored. The supervised half of the object refuses with a
  message naming the reason, and `BLOCKED` data cannot be clustered either.
- **`silhouette`, `davies_bouldin` and `calinski_harabasz`, and no default
  ranking metric.** The absence is the decision. On two interleaved half-moons
  where the correct partition is known, all three preferred the **wrong** one,
  unanimously — KMeans's convex mis-split scored `+0.488` / `0.781` / `440.7`
  against DBSCAN's correct `+0.327` / `1.167` / `193.5` — because all three
  reward compact convex blobs. Nor is a good score evidence that structure
  exists: 300 rows from a single Gaussian scored a silhouette of `+0.347` at
  k=3. A clustering comparison therefore reports all three and ranks by none.
- The silhouette is **reported rather than computed** above 10,000 scored rows.
  It needs every pairwise distance: measured here, 20,000 rows took 164 seconds
  and a 3.2 GB matrix. It is not approximated by sampling, because a sampled
  silhouette is not the silhouette and would differ between two runs of identical
  data. Raise `silhouette_row_limit` to compute it in full.
- `davies_bouldin` and `calinski_harabasz` are reported unavailable on a sparse
  matrix, which scikit-learn refuses for those two and accepts for the
  silhouette. The matrix is not densified: it is sparse because a one-hot
  encoding made it wide, and materialising it could cost more than the metric.

### Changed — **breaking**

- **Artifacts built before clustering landed have a different
  `semantic_fingerprint`.** `supports_out_of_sample_assignment` is inside
  `capabilities.to_dict()`, which is inside the model evidence, which is inside
  `semantic_dict()` — so every artifact that records a model fingerprints
  differently. The field is emitted for supervised models too, where the answer
  is a trivial `false`, because a key present on some rows and absent on others
  is one every consumer has to branch on.

  The field was deliberately **not** special-cased out of the artifact builder to
  keep the old number stable. Hiding a capability from the evidence to preserve
  an identity is arranging the record to match the fingerprint, and the
  fingerprint exists to report that the record changed.

  A second field moved with it: the `known_limitations` entry describing scope no
  longer says clustering is out of scope, because six clusterers are now held to
  the same executed capability contracts as the eighteen supervised models. That
  entry is inside `semantic_dict()` too. It is the second time that sentence has
  been narrowed — S6 did it for regression — and both times for the same reason:
  an artifact travels further than any other document here, so it must not carry
  a scope statement the library has outgrown. The verdict itself is still
  verified for classification only, and that half of the sentence did not move.

  For the committed example audit the identity moved from
  `4d3139d4a04e34bd34243c80d8232475e30edbfe9daa9f660ef2038f37d95bbc` to
  `b8581966475da37125414a12afc3144d6b1468258ff3dcb3149368406b884852`. A
  regression test reconstructs the old artifact by deleting that one key and
  restoring that one sentence, and asserts the result reproduces the old
  fingerprint exactly — so the migration is proven to have carried nothing else
  with it. The artifact schema is unchanged at `1.0`. Regenerate stored artifacts
  with `examples/audit_churn/generate_artifacts.py`, or compare against the new
  value.

- **`KitConfig.random_state` must be a plain `int`.** It was annotated `int` and
  enforced nothing, so a `numpy.random.RandomState` or `Generator` could be
  stored there and handed by reference to every consumer — mutable state rather
  than a seed, advancing on every draw, so two runs configured identically would
  not agree. Splitting made that reachable through a supported public call.
  `None` and `bool` are refused too: the first means "draw from global entropy",
  and the second would silently become the seed `1`.

### Training, evaluation, and comparison

- `ModelComparator` and `ModelTrainer` — one split drawn once and shared by every
  model in a run, capability-driven preparation per model, an independent fit per
  model, and one evaluation policy. Comparing ten models is exactly ten fits;
  there is no search, no grid, and no cross-validation.
- Metrics that say why they are missing. `accuracy`, `precision`, `recall`, `f1`
  and `roc_auc` for classification; `mae`, `mse`, `rmse` and `r2` for regression.
  A metric that cannot be computed carries a status and a reason rather than a
  `NaN` or a silent omission.
- Binary metrics follow the **resolved positive label**, not encoded class 1.
  `"churn"` sorts before `"stay"`, so the event of interest is column zero, and
  `predict_proba[:, 1]` would have measured the wrong class.
- Values are reported unnegated: `mae = 4.2`, never
  `neg_mean_absolute_error = -4.2`. Every metric carries its direction.
- Ranking defaults to `f1` for classification and `rmse` for regression, with
  alphabetical tie-breaking. A model with no ranking metric is reported as
  unranked rather than placed somewhere in the order.
- R² is reported as undefined on a constant evaluation target, where
  scikit-learn returns a plausible `0.0` whether the prediction is off by 1.5 or
  by 892.5.

### Models

- **Nine classifiers and nine regressors**, on one `ModelStrategy`, one
  `ModelCapabilities`, one registry and one factory. Every capability was
  verified by running the estimator, not by reading its documentation.
  Eighteen models need only five preprocessors between them, because the cache
  key is a capability triple rather than a model name.
- Regression models and their preprocessing are verified. The **readiness
  verdict** is not: its thresholds, and the leakage checks behind it, were built
  and measured against classification targets. A regression audit says so.
- **Eight short aliases name a family rather than a model.** `dummy`,
  `baseline`, `decision_tree`, `extra_trees`, `gradient_boosting`,
  `hist_gradient_boosting`, `knn` and `random_forest` each answer for a
  classifier *and* a regressor, so resolving one without a task raises
  `AmbiguousModelAliasError`.

  Name the family — `ModelFactory.create("random_forest",
  task="classification")`, or `--model random_forest --task classification` — or
  use the canonical name, `random_forest_classifier`. Canonical names are never
  ambiguous, and neither are `logistic`, `logreg`, `gnb` or `ridge`.

  The registry refuses rather than preferring one family, because preferring one
  would be choosing arbitrarily on the user's behalf. `name in registry` still
  answers `True` for these eight: they *are* registered, and reporting a known
  model as unknown would send a caller looking for a typo.

  **If you built against a pre-release checkout** in which these aliases resolved
  to the classifier, this is the one call that changes.

- **Artifacts built against a pre-release checkout have a different
  `semantic_fingerprint`.** The `known_limitations` entry describing scope
  changed once regression was verified, and that entry is inside
  `semantic_dict()`, so identical data under identical settings now fingerprints
  differently than it did before regression landed. The artifact schema is
  unchanged at `1.0`; this note is the record of why the identity moved.

### Audit and evidence

- `AuditArtifact`: one canonical, versioned, deterministic record of what an
  analysis established — dataset identity, quality findings, preprocessing
  decisions, feature lineage, model context, environment, and known limitations.
- Artifact schema `1.0`, versioned **independently of the package** so stored
  artifacts stay readable as the library changes.
- Deterministic dataset and configuration fingerprints. Content is identified
  without being stored; the semantic fingerprint excludes the clock, the
  environment, and the file name, so two runs of the same data compare equal.
- Redaction on by default: text taken from a dataset is hashed unless its key is
  vocabulary this library defines.
- `lineage.json` — each input column and what it became, taken from the
  preprocessing layer rather than parsed back out of output names.
- `report.html` — a standalone page rendered from the same canonical mapping as
  `audit.json`, with no scripts, no network requests, and no dependencies.

### Command line

- `aidatasetkit audit` — read a `.csv` or `.tsv`, profile, check, plan, and write
  three artifacts.
- Documented exit codes for CI: `0` below threshold, `1` could not run,
  `2` threshold met, `3` blocked.
- `--fail-on never|warning|review|error`, defaulting to `review`.
- A dataset that cannot be prepared still produces a full artifact with verdict
  `blocked` and the reason recorded.
- Nothing is ever trained. `--model` supplies a capability context only.

### Analysis layers

- **Statistics** — every degenerate case that numpy or scipy answers with `NaN`
  raises instead, so a number in a report is never a silent placeholder.
- **Profiling and data quality** — per-column measurement and twelve independent
  checks covering leakage, identifiers, constants, cardinality, missingness,
  outliers, duplicates, multicollinearity, and numbers stored as text.
- **Smart visualization** — chart *recommendations* separated entirely from
  rendering; matplotlib stays optional.
- **Preprocessing** — capability-driven planning. The plan is a proposal you can
  read, with a reason for every decision, and it is never applied behind your
  back.
- **Classification catalog** — nine scikit-learn classifiers whose declared
  capabilities were each verified by running the estimator.

### API stability

Interfaces and the artifact schema may change before `1.0`. The artifact carries
`schema_version` so a future release can recognise and migrate an older file.

### License

- Apache License 2.0 (`Apache-2.0`), chosen by the repository owner and applied
  in the metadata and in `LICENSE`. See `docs/LICENSE_DECISION.md`.

### Known limitations

See `docs/limitations.md`, which is the single canonical list and travels inside
every artifact.
