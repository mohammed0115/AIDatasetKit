# Generation II W12 — report

**Branch:** `gen2-w12`, cut from `main` at `v0.2.0a1` (`5ccbad3`).

W12 closes the findings still open after the W11 re-run of the real-data
experiments (decisions D-127..D-143). Out of scope and left open: 05-T2,
02-F4, 06-H6, 13-D6 (see the end of this report).

## Changes

###, batch C: missing capabilities (D-139..D-143)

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

###, batch B: friction (D-134..D-138)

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

###, batch A: noise and consistency (D-127..D-133)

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

<!-- FINDINGS TABLE -->
