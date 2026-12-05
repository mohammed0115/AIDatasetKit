# Claims verified — R5, R6-fix, R7

Reviewer model: Grok 4.7
Candidate: b739acb
Review package: b4f333b on review/r5r7-independent
Stacks: Python 3.12 / pandas 3.0.5 / numpy 2.5.2, and Python 3.11 / pandas 2.1.4 / numpy 1.26.4
Oracles: stdlib csv, sqlite3, hashlib via the library's own digest check against an edited payload, and plain Python counts. Repo tests were not the oracle.

| id | claim | verdict |
|---|---|---|
| C01 | Leading-zero codes `01`, `001`, `+01`, `-007`, and a space-padded `01` stay text, and a neighbouring amount column stays float64. | VERIFIED |
| C02 | `NA`, `None`, and `null` stay text; an empty cell is missing; `na_values=("NA",)` makes only `NA` missing. | VERIFIED |
| C03 | A 16-digit integer beside `1.5` stays text. The same integer in an int64 column stays the exact integer. | VERIFIED |
| C04 | A pure amount column `10.00, 1.50, 2.5, 3` stays float64. `text_columns` forces it to the original spellings. | VERIFIED |
| C05 | `1e5` becomes `100000.0`. This is the documented exclusion, not a second code being dropped. | VERIFIED |
| C06 | Arabic-Indic `٠١` and `٠٢` alone stay text. A quoted `1,000` is not parsed as 1000. | VERIFIED |
| C07 | Chunked profile fingerprint equals `dataset_fingerprint` of a full `load_table` of the same file. | VERIFIED |
| C08 | Quoted CSV fields match the stdlib csv reader. Blank header becomes `column_2`. `header=False` uses `column_N`. CRLF, a UTF-8 BOM, and TSV keep `01`. | VERIFIED |
| C09 | cp1252 and cp1256 files are named. A file with one Arabic word and one Latin word that would look Arabic under cp1256 is refused and names both encodings. | VERIFIED |
| C10 | SQLite keeps `'01'` as text, an integer column as int64, and a real column as float64. | VERIFIED |
| C11 | `FrequencyTable` refuses `True` with `1`, counts `1`, `1.0`, and `numpy.int64(1)` as one value, and keeps `0` and `"0"` apart. | VERIFIED |
| C12 | `group_aggregate` returns separate groups for `1` (sum 14) and `True` (sum 6). | VERIFIED |
| C13 | `assign_categorical_segments` refuses `0` and `"0"`. `1` and `True` stay two segments. | VERIFIED |
| C14 | `compare_datasets` refuses columns `0` and `"0"`. | VERIFIED |
| C15 | `pivot` of labels `1` and `True` still sums them into column `1`. The limitation text already says so. See RV8-001. | VERIFIED |
| C16 | `rolling_metrics` on `[1, inf]` yields NaN and `non_finite_values:x:1`. Text in the value column raises `ValidationError`. NEW-R7-001 does not reproduce. | VERIFIED |
| C17 | An issued relationship payload is `verified_relationship`. Editing `projected_join_rows` to 999 drops it to `candidate_relationship`. A plain copy is not trusted. | VERIFIED |
| C18 | `PROBE_TRIAGE.csv` has 85 rows: 61 FIXED, 17 N/A, 5 PROBE_ENV, 1 INTENDED_CHANGE, 1 STILL_DEFECT. The STILL_DEFECT label is stale. See RV8-002. | VERIFIED |
| C19 | `scripts/mypy_ratchet.py` reports 0 errors against a baseline of 0. `mypy --python-version 3.12` reports no issues in 174 source files. | VERIFIED |
| C20 | A 200,000-row two-column float CSV loads in 0.72 s on the candidate. The 600,000-row timing against baseline 2be382c was not run. | PARTIAL |
| C21 | All 85 audit probes were re-run on detached `b739acb`. Exit codes are 70 rc=0 and 15 rc=1, the same as the triage file on every row. The 23 N/A, PROBE_ENV and INTENDED_CHANGE rows, and 10 FIXED rows, were re-read. No disagreement. | VERIFIED |
| C22 | Installed floors: pyarrow 25.0.1, openpyxl 3.1.5, xlrd 2.0.2. lightgbm is not installed here. Both lock files pin every package with a 64-character sha256 (73 and 69 packages, none missing). | VERIFIED |
| C23 | A 1.5 MiB sheet that deflates to 1704 bytes (ratio 923) is refused with `DecodedSizeLimitError` before inflate. A two-cell workbook loads. | VERIFIED |
| C24 | Re-certification of the 38 suspended capabilities: 37 AGREE, 1 DISAGREE (G3-14). Table below. | VERIFIED |

Both stacks agreed on C01–C18. C19–C24 were checked on the candidate tree only.

Counts: VERIFIED 23, PARTIAL 1, REFUTED 0.

## Re-certification of the 38

AGREE means the suspended findings named on that row are closed by evidence that re-ran the same way, not that every possible use was re-derived. The 14 with no Stage A case are marked synthetic. Four more rows (G3-17, G5-02, G5-03, G9-02) also have no Stage A case in the register; they are agreed on the same basis.

| id | opinion | reason |
|---|---|---|
| G1-04 | AGREE | xlsx dimension and bomb probes match the triage exit codes, and a ratio-923 sheet was refused here. |
| G1-06 | AGREE | Synthetic only. Columnar bomb probe exit code matches. No Stage A case. |
| G1-07 | AGREE | Synthetic only. Same columnar probes as Parquet. No Stage A case. |
| G1-10 | AGREE | Synthetic only. This re-run refused a 1001-record XML with `RecordLimitError` before the harness ran out of memory. |
| G1-11 | AGREE | Synthetic only. The same re-run refused a 1001-record YAML with `RecordLimitError`. |
| G1-26 | AGREE | Size, row and column limit probes match, including the xlsx bomb and the record limits. |
| G3-11 | AGREE | Join-guard probes exited 0, matching the triage. |
| G3-12 | AGREE | Group-by probes match. Separately, `group_aggregate` kept `1` and `True` apart. |
| G3-13 | AGREE | Aggregation probes match the triage exit codes. |
| G3-14 | DISAGREE | The named findings' probes match, but `pivot` still sums `1` and `True` into one column (RV8-001). Plain CERTIFIED overstates it. |
| G3-17 | AGREE | CLI transform probe matches. No Stage A case. |
| G4-07 | AGREE | Association probes match. Stage A is cited for student performance. |
| G4-08 | AGREE | Synthetic only. Multivariate probe matches. No Stage A case. |
| G4-09 | AGREE | Comparison probe matches. Stage A is cited. |
| G5-01 | AGREE | Period-comparison probes match. |
| G5-02 | AGREE | Change probes match. No Stage A case. |
| G5-03 | AGREE | Percentage-change probes match. No Stage A case. |
| G5-06 | AGREE | Resample probes match. Stage A is cited. |
| G5-07 | AGREE | Trend probes match. |
| G5-08 | AGREE | Synthetic only. Anomaly probe matches. No Stage A case. |
| G5-09 | AGREE | Seasonality probe matches. |
| G5-11 | AGREE | Segment probes match. |
| G5-12 | AGREE | Synthetic only. One before/after probe matches. No Stage A case. |
| G5-13 | AGREE | Synthetic only. Actual-vs-target probes match. No Stage A case. |
| G5-15 | AGREE | Forecast probes match. |
| G6-10 | AGREE | Synthetic only. Weighted-metric probes match. No Stage A case. |
| G6-11 | AGREE | Synthetic only. Composite-metric probe matches. No Stage A case. |
| G7-01 | AGREE | Join probes exited 0, matching the triage. |
| G7-09 | AGREE | Cross-dataset aggregation probes match. |
| G9-01 | AGREE | Context probes match. The unicode export still drops the RLM mark under the digest default, which is the recorded intended change. |
| G9-02 | AGREE | Bounded-size probes match. No Stage A case. |
| G9-08 | AGREE | Privacy probes match. The digest default is the intended change, not a leak. |
| G10-09 | AGREE | Synthetic only. Error-hierarchy probes match. No Stage A case. |
| G10-14 | AGREE | Synthetic only. Resource-limit probes match, and the bomb above was refused. |
| G10-23 | AGREE | Synthetic only. Oversized-input probes match. No Stage A case. |
| G11-09 | AGREE | Synthetic only. Join and pivot limit probes match. Cooperative timeouts stay a disclosed limitation. |
| G12-06 | AGREE | Revenue-trend probes match. |
| G12-10 | AGREE | Context probes match, including the digest export. |

G11-20 is not one of the 38. The upgrade is agreed: the ratchet is 0, the baseline file says 0, and mypy 3.12 is clean. The register text already says that. The older sentence in the R7 report that still mentions a ratchet of 112 is stale relative to that register row.
