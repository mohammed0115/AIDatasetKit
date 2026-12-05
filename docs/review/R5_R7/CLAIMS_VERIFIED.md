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
| C19 | `scripts/mypy_baseline.txt` records 0 errors. The ratchet was not executed. | PARTIAL |
| C20 | A 200,000-row two-column float CSV loads in 0.72 s on the candidate. The 600,000-row timing against baseline 2be382c was not run. | PARTIAL |
| C21 | The 85-probe harness was not re-run. It writes under `docs/evidence/`, outside this review directory. | PARTIAL |
| C22 | The 38-capability gate logs were not re-executed. The two behaviors R7 says it fixed (rolling non-finite values, and the code re-parse gate on ordinary floats) match the probes above. Installed floors seen here: pyarrow 25.0.1, openpyxl 3.1.5, xlrd 2.0.2. lightgbm is not installed in this environment. | PARTIAL |

Both stacks agreed on C01–C18. C19–C22 were checked on the candidate tree only.

Counts: VERIFIED 18, PARTIAL 4, REFUTED 0.
