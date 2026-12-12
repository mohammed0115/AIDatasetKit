# Generation II W12 — report

**Branch:** `gen2-w12`, cut from `main` at `v0.2.0a1` (`5ccbad3`).

W12 closes the findings still open after the W11 re-run of the real-data
experiments (decisions D-127..D-143). Out of scope and left open: 05-T2,
02-F4, 06-H6, 13-D6 (see the end of this report).

## Changes

### Batch C: missing capabilities (D-139..D-143)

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

### Batch B: friction (D-134..D-138)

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

### Batch A: noise and consistency (D-127..D-133)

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

## Findings

| Finding | Status | Decision | Test (`tests/unit/test_g2_w12_gaps.py::`) | Real-data evidence |
|---|---|---|---|---|
| 01-L2 | FIXED-BY-W12 | D-127 | test_the_domain_word_target_is_not_a_leak_name | Of 12 columns named with 'target', only `steps_per_target` (a real leak) is flagged |
| 05-T5 | FIXED-BY-W12 | D-128 | test_space_separated_iso_timestamps_are_inferred | PJM `Datetime` inferred as strict ISO (145,366 values) |
| 09-Q2 | FIXED-BY-W12 | D-129 | test_a_strict_iso_date_column_is_not_high_cardinality | Air quality `Date` not listed as high_cardinality |
| 06-H4 | FIXED-BY-W12 | D-130 | test_a_code_on_many_columns_is_one_summary_line | HAR CLI: 'Info: possible_outliers on 507 columns, negative_values on 561 columns' |
| 03-M3 | FIXED-BY-W12 | D-131 | test_outliers_of_a_class_mixture_are_explained_by_the_target | Crops: 6/6 outlier findings `explained_by_target`, 0 outside own-class fences |
| 12-R2 | FIXED-BY-W12 | D-132 | test_a_group_with_few_positives_is_left_out_of_the_tpr_gap | Census race: 'Amer-Indian-Eskimo' (12) and 'Other' (10) positives left out of the TPR gap |
| 09-Q5 | FIXED-BY-W12 | D-133 (+Gate 8) | test_a_few_seasonal_columns_are_a_moderate_shift_to_investigate; test_one_important_column_far_out_is_high_when_importance_is_given | 2019 H1 vs H2: `medium` (median PSI 0.122); PM2.5-weighted: `high` |
| 01-F1 | FIXED-BY-W12 | D-134 | test_a_cross_validation_result_prints_a_short_table | Santa: 5-line table, MAE 5.048 +/- 0.456 vs 50.37 |
| 01-F2 | FIXED-BY-W12 | D-135 (+Gate 8) | test_permutation_importance_takes_a_frame_and_a_model_name; test_the_frame_form_keeps_a_detected_group_on_one_side | Santa: frame form on 200 rows; HAR: group fold by `subject` (2,055 rows) |
| 10-K5 | FIXED-BY-W12 | D-136 | test_profile_segments_takes_a_frame_and_cluster_labels | Customers: 4 KMeans segments profiled from labels |
| 02-F5, 06-H5, 07-S5 | FIXED-BY-W12 | D-137 | test_a_file_size_refusal_names_the_cli_option_and_the_parameter; test_a_cell_refusal_names_max_cells | Refusals name `--max-input-bytes 160000000` / `68000000` and `--max-cells N` |
| 09-Q6, 10-K6 | FIXED-BY-W12 | D-138 | test_reveal_shows_short_low_cardinality_labels_only | Opt-in shows class 'Severe' and constants 3 / 11; digests by default |
| 13-D2 | FIXED-BY-W12 | D-139 (+Gate 8) | test_ranges_suffixes_and_placeholders_are_reported_with_shares; test_codes_and_dates_written_with_a_dash_are_not_markup | UAE cars: Weight 63% ranges, 0-100 time 28% ranges, Top speed 26% suffixes |
| 05-T3 | FIXED-BY-W12 | D-140 (+Gate 8) | test_a_sum_over_uneven_periods_is_warned_with_the_counts; test_event_data_has_no_expected_count_and_no_sum_warning | PJM monthly sum: hourly cadence detected, 30 months missing one (DST) hour, 4 doubled timestamps |
| 07-S3, 08-B6 | FIXED-BY-W12 | D-141 (+Gate 8) | test_the_audit_lists_a_declared_post_outcome_column_as_an_error; test_a_column_declared_once_is_left_out_of_every_fit; test_a_misspelt_declaration_is_refused_with_the_close_name | Hotels: `reservation_status_date` is an error and left out of CV; 'reservation_status_dat' refused |
| 04-C2 | FIXED-BY-W12 | D-142 | test_frequency_encoding_is_fitted_on_each_training_fold_only | UK cars: `model` kept, MAE 2,038.8 -> 1,544.2, R2 0.883 -> 0.940 |
| 01-F3 | FIXED-BY-W12 | D-143 | (docs) | `docs/limitations.md`: what is calibrated for regression |
| 05-T2 | OPEN | -- | -- | Out of scope: sub-daily forecasting |
| 02-F4 | OPEN | -- | -- | Out of scope: a scikit-learn behaviour |
| 06-H6, 13-D6 | OPEN | -- | -- | Out of scope: performance |

Re-run: `run.py` of experiments 01, 03, 05, 06, 09, 10, 12 and 13 (05, 09 and 13
again after Gate 8), plus `experiments/rerun_w12.py` and `rerun_w12_r2.py` in
the examples repository; Kaggle data stays outside both repositories.

## Gate 8

First pass at `df1d467`: **PASS WITH FIXES**. All six items were fixed:

| Item | Decision | Fix | Tests |
|---|---|---|---|
| Misspelt `available_after_outcome` names were ignored (HIGH) | D-141 | Refused with the close match, in the inspector and in every fitting entry point | `test_a_misspelt_declaration_is_refused_with_the_close_name` |
| The declaration was not honoured by tune, nested CV, select-then-evaluate, permutation importance, the facade (MED-HIGH) | D-141 | Dropped on every fitting path; facade delegates, `compare_models` and `train` default to the session declaration | `test_a_column_declared_once_is_left_out_of_every_fit` (10 cases), `test_the_facade_fit_steps_leave_the_session_declaration_out` |
| `permutation_importance(frame, model)` split at random (MED-HIGH) | D-135 | Last fold of the `cross_validate` plan; group/time detected; caveat when a group-like column is unused | `test_the_frame_form_keeps_a_detected_group_on_one_side`, `test_the_frame_form_evaluates_on_the_latest_rows_with_a_time_column` |
| Markup false positives (MED) | D-139 | Dates skipped; ordered ranges; one-shape dash codes refused; no `/digits` suffix; one-letter units only | `test_codes_and_dates_written_with_a_dash_are_not_markup` (7 cases), `test_footnotes_and_spaced_ranges_are_still_markup` |
| Sum-coverage warning on event data (LOW-MED) | D-140 | Only with a detected or declared cadence, per group | `test_event_data_has_no_expected_count_and_no_sum_warning`, `test_a_declared_cadence_is_used_and_recorded`, `test_groups_are_checked_one_by_one` |
| One extreme column and the 0.5 cliff in drift severity (small) | D-133 | `feature_importance=` weighting; `major_share=` parameter | `test_one_important_column_far_out_is_high_when_importance_is_given`, `test_the_share_boundary_is_a_parameter` |

Architecture note: the fitting facade delegates now read one piece of session
state, the post-outcome declaration, through `self._declared(...)`. The
delegate contract tests (`test_g2_w1_facade_delegates.py`,
`test_final_evaluation.py`, `test_facade.py`) allow exactly that read and no
other, so the test frame still cannot reach them.
