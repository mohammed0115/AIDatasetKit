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

`scripts/mypy_ratchet.py` reports 0 errors against a baseline of 0. `mypy --python-version 3.12` reports no issues in 174 source files. G11-20's upgrade to an empty baseline is agreed. The register already says so. A sentence in the R7 report still mentions a ratchet of 112; that sentence is stale, and the register row is the one that matches the run.

## Findings

RV8-001 (P2). `pivot` sums labels `1` and `True` into one column. Input values 10 and 3 become 13 under column `1`, on both stacks. `docs/limitations.md` already says pivot and other groupby sites outside the equality fix still do this. It is still a silent merge, so it is filed. It is not release-blocking: the other equality sites refuse or separate the pair, and the limitation tells the caller to cast the column.

RV8-002 (P3). `PROBE_TRIAGE.csv` still classifies `numeric_other/c2_new_candidates.py` as STILL_DEFECT. The same row says NEW-R7-001 was fixed in R7. The live call matches the fix. D-066's count of one still-open probe defect is therefore a stale label, not a live defect.

No P0 or P1.

## Probes, locks, and the 38

The 85 probes were re-run on a detached checkout of `b739acb`, then that checkout was removed. Exit codes were 70 rc=0 and 15 rc=1. Every row matches `PROBE_TRIAGE.csv`, including the 23 N/A, PROBE_ENV and INTENDED_CHANGE rows. Ten FIXED rows were re-read and match too. The unicode export still reports `RLM preserved: False`, which is the digest default. The xlsx and large-text probes still die on the harness memory cap after the library cases have already refused the input.

Both lock files hash every pin: 73 packages on the reference lock, 69 on the minimum lock, each with a 64-character sha256 and none missing. A sheet that declares 1,573,053 bytes from 1,704 compressed (ratio 923, limit 100) is refused with `DecodedSizeLimitError` before it is inflated. A two-cell workbook loads.

Of the 38 re-certified capabilities, 37 are agreed. G3-14 is not: its named findings re-ran cleanly, and `pivot` still merges `1` and `True` (RV8-001), so plain CERTIFIED overstates that capability. The 14 with no Stage A case are agreed as synthetic evidence, and the report already says so. Four further rows (G3-17, G5-02, G5-03, G9-02) also have no Stage A case; they are agreed on the probe evidence.

The 600,000-row timing against baseline 2be382c was left optional and was not run. A 200,000-row float CSV on the candidate loaded in 0.72 s.

## Counts

VERIFIED 23, PARTIAL 1, REFUTED 0. Re-certification: 37 AGREE, 1 DISAGREE (G3-14). Findings: RV8-001, RV8-002. Neither is release-blocking.

REVIEW_VERDICT: ACCEPT_WITH_FINDINGS
