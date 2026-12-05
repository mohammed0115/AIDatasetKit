# Independent review — R5, R6-fix, and R7

Reviewer model: Grok 4.7
Date: 2026-12-05
Repository: AIDatasetKit-r8b
Branch: review/r5r7-independent
Candidate: b739acb
Baseline named by the brief: 2be382c (not checked out; the timing comparison was not run)
Stacks: pandas 3.0.5 (Python 3.12) and pandas 2.1.4 (Python 3.11)

## Scope

Checked the ingestion value policy, the equality policy, the two R7 defects, the triage file, the relationship digest, and the committed mypy baseline text. Did not re-run the 85 audit probes, the full test suite, or mypy. Did not modify product code.

## What holds

On both pandas stacks, leading-zero codes stay text and amount columns stay float64. Empty cells are the only missing values unless `na_values` is passed. A 16-digit integer is kept exactly when the column is int64, and kept as text when a float in the same column would round it. Chunked and full-load fingerprints match. The encoding detector names cp1252 and cp1256, and refuses a file where one word is Arabic and another would be Arabic only under the other encoding. SQLite keeps `'01'` as text.

`FrequencyTable`, `group_aggregate`, categorical segments, and `compare_datasets` follow the stated equality policy. `1`, `1.0`, and `numpy.int64(1)` are one number. `True` is not that number, except at `pivot`.

`rolling_metrics` on `[1, inf]` is NaN with warning `non_finite_values:x:1`. Text is refused. That is the opposite of the defect NEW-R7-001 described.

An issued relationship payload verifies. Changing `projected_join_rows` from 4 to 999 makes it a candidate. Copying it does too. Putting a digest string on the payload does not restore trust.

`1e5` becomes `100000.0`. The R6-fix note says scientific notation is a number whose spelling may change. That is recorded as intended.

A 200,000-row float CSV loaded in 0.72 s on the candidate, which is the same order as the claimed post-fix cost. The 600,000-row run against 2be382c was not done.

`scripts/mypy_baseline.txt` says 0 errors. That file was read, not produced by a new mypy run.

## Findings

RV8-001 (P2). `pivot` sums labels `1` and `True` into one column. Input values 10 and 3 become 13 under column `1`, on both stacks. `docs/limitations.md` already says pivot and other groupby sites outside the equality fix still do this. It is still a silent merge, so it is filed. It is not release-blocking: the other equality sites refuse or separate the pair, and the limitation tells the caller to cast the column.

RV8-002 (P3). `PROBE_TRIAGE.csv` still classifies `numeric_other/c2_new_candidates.py` as STILL_DEFECT. The same row says NEW-R7-001 was fixed in R7. The live call matches the fix. D-066's count of one still-open probe defect is therefore a stale label, not a live defect.

No P0 or P1.

## Not re-executed

The probe harness writes its outputs under `docs/evidence/`, which this review is not allowed to change, so the 85 rows were judged from the triage file plus the live checks above. The five PROBE_ENV notes describe harness memory caps, not product failures. The INTENDED_CHANGE row is the label-digest export. The 38-capability logs and the mypy ratchet were not run again.

## Counts

VERIFIED 18, PARTIAL 4, REFUTED 0. Findings: RV8-001, RV8-002. Neither is release-blocking.

REVIEW_VERDICT: ACCEPT_WITH_FINDINGS
