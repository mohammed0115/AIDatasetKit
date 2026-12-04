# Independent review of AIDatasetKit remediation R1 + R2

**Reviewer:** Grok 4.7 (not a Claude model)
**Date:** 2026-12-04
**Tree:** `/home/mohammed/AIDatasetKit-r8review`, branch `review/r1-r2-independent`
**Candidate:** `b6d9eb8`
**Baseline:** `29a0f99` at `/home/mohammed/AIDatasetKit-review` (read-only)
**Stacks:** reference pandas 3.0.5 / scipy 1.18, and minimum pandas 2.1.4 / numpy 1.26.4 / scipy 1.11.4

Oracles were scipy, numpy, `math.fsum`, pandas merge/groupby, or a hand count. The repository tests were not used as the oracle. Every reproduction printed `aidatasetkit.__file__`.

## Scope

Reviewed all 58 rows of `CLAIMS_TO_VERIFY.csv`. For the release-blocking numeric and comparison defects, the original failure was reproduced on the baseline (Cramér's V 0.8, string sum `'100200'`, gapped slope 1.6, period-over-period 12 rows from 6, comparison −50 labelled valid) and the candidate was checked against an independent oracle.

Variants exercised, depending on the claim: nullable `Int64` and `Float64`, categorical (including an unobserved level), tz-aware timestamps, `Period`, `Decimal`, bool, empty / one-row / all-missing inputs, and a second entry point (`load_table`, `result_payload`, `build_analytical_context`, `apply_validated_join`).

Also inspected, without treating the reports as evidence:

- Arrow IPC bounds check on a vector whose count does not fit the buffer
- xlsx dimension lies, a central-directory uncompressed-size lie, openpyxl shared strings, and a two-sheet workbook
- default-deny context (column names, Arabic text, mixed numeric identifiers)
- `derive_relationship_kind` on empty, candidate, validated, and forged payloads
- join projection for bool/int, `Int64`, categorical, tz-naive, float/int, and a 4×4 many-to-many
- a 30×30 diagonal pivot
- register counts in `docs/cto/OPEN_FINDINGS_REGISTER.csv` and `CERTIFICATION_STATUS_REGISTER.csv`

Not covered:

- the full test suite (about 15 minutes)
- decompression bombs of hundreds of megabytes
- ZIP64, encrypted zip members, and data-descriptor members
- an exhaustive flatbuffer fuzz
- macOS and Windows (the stated CI result was not re-run)
- re-execution of every finding already left open, other than NEW-R2A-002
- the CLI path behind ARCH-001

## Verdict counts

| Verdict | Count |
|---|---|
| VERIFIED | 56 |
| PARTIAL | 2 |
| REFUTED | 0 |
| REGRESSION | 0 |
| UNVERIFIABLE | 0 |

The two partials are C004 (AI-001) and C005 (AI-002). Their original cases are fixed. A variant of each still fails. See RV-002 and RV-001.

## New findings

| Severity | Count | Ids |
|---|---|---|
| P0 | 0 | |
| P1 | 2 | RV-001, RV-002 |
| P2 | 1 | RV-003 |
| P3 | 2 | RV-004, RV-005 |

Details are in `REVIEWER_FINDINGS.csv`. Each has a script under `repro/`.

RV-001: default `result_payload` exports `12345678901` from a `revenue` column that also holds `12.5`. The numeric-code rule requires every value to have eight or more digits.

RV-002: `derive_relationship_kind` and `build_analytical_context` accept a nested `{kind: relationship_validation, status: verified}` with no `violations` key as a verified relationship. `{}` is `insufficient_evidence`, a candidate list stays `candidate_relationship`, and a real `relationship_payload` validation still returns `verified_relationship` only after `validate_relationship`. A caller override to `verified_relationship` or `observed_fact` is refused and written on the section limitations.

RV-003: the statistics section keeps the synthetic name `لينا أحمد` under the key `arabic_name`, and keeps the mean `3.5`. Named columns (`email`, `اسم`, `هاتف`, `nid`) and the dashboard group label are redacted or digested.

RV-004 confirms registered residual NEW-R2A-002: `projected_join_rows` is 0 while the empty-valid left join returns 2 rows.

RV-005: `pd.read_csv` runs on the live path after validation. A replacement is parsed, then refused with `MalformedInputError`. The swapped frame is not returned.

## Behaviour conventions (brief §3.B.6)

1. **`detect_trend` magnitude is per day for datetime orders.** Defensible and correct. A gapped numeric order gives slope 1.0 (baseline 1.6; linregress on the true positions is 1.0). Elapsed days match `scipy.stats.linregress`. An hourly series of slope 1 per hour is reported as 24 per day. `parameters.time_unit` is `day`.

2. **`group_aggregate(missing_groups=...)` defaults to `"keep"`.** Defensible. A null region holding 1000 of 1200 revenue is retained, with `missing_group_key_rows_kept`. Dropping it was the NUM-009 loss.

3. **`deterministic_score` refuses missing values by default.** Defensible. The default raises `ValidationError`. `missing="zero"` is explicit and then scores the missing component as 0.

4. **Cramér's V is uncorrected; chi-square keeps Yates on 2×2.** Defensible, and the result says which convention ran. Perfect `[[5,0],[0,5]]` is V=1.0 on pandas 3.0.5 and 2.1.4 (baseline 0.8). `[[20,10],[12,18]]` is 0.267261, matching uncorrected `chi2_contingency`. Yates chi-square matches scipy when `correction=True`. Assumptions record both facts.

5. **`is_effectively_constant` uses the scikit-learn relative bound.** Defensible. `[0.3, 0.1+0.2]` is constant and the standard scaler refuses it. `[1e-20, 2e-20]` is not constant.

**Week labels (NUM-013), extra.** `week_anchor="MON"` means the week ends on Monday (pandas `W-MON`), and the label is the exact date range. `week_anchor="SUN"` is the Monday–Sunday range. That is a sound reading of pandas, and it is written on `PeriodSpec`. The name MON is easy to read as "starts on Monday"; the docstring and the range label are what make the default safe.

## Test quality

Sampled `tests/unit/test_r2c_statistics.py` and `tests/unit/test_r2b_signals.py`. Those tests compare Cramér's V, chi-square, and trend slope to `scipy.stats` (`association`, `chi2_contingency`, `linregress`), and percentile ranks to `percentileofscore`. Tolerances in that sample are `abs=1e-12` and `rel=1e-9`.

The same agent family wrote the fixes and the tests. The oracles in the files I opened are external, which is the right shape. I did not read the whole test diff (about 4,600 added lines) and I did not run the full suite.

## Governance

`OPEN_FINDINGS_REGISTER.csv`: 85 rows, 58 `FIXED`, 27 not fixed, one release-blocking open row (`ARCH-001`, P2). That matches the R2 integration report (`P1_OPEN` 0, `RELEASE_BLOCKERS` 1).

`CERTIFICATION_STATUS_REGISTER.csv`: 31 capabilities marked `ELIGIBLE_PENDING_R7 (all linked findings fixed on 024cd3c)`. That matches the report's count of 31.

`audit_status_cto036` still shows the pre-remediation mix (190 VERIFIED, 34 FAILED, 4 SUSPENSION_RECOMMENDED). The column name is the CTO-036 audit, so those figures are the historical record.

No headline count in those two registers disagreed with the R2 integration report.

## What held

The original release-blocking numeric and ingestion cases I reproduced on the baseline are fixed on the candidate, including on the minimum stack where I re-checked Cramér's V, unobserved categorical groups, Mann–Whitney ties, and empty binning. Join projection matched pandas for the families that are allowed to merge, and bool-versus-int is refused before `pd.merge`. Parquet bytes beyond the decoded budget and a feather file over `max_rows` are refused. A forged xlsx dimension is ignored, with a warning, and both columns are kept.

REVIEW_VERDICT: ACCEPT_WITH_FINDINGS
