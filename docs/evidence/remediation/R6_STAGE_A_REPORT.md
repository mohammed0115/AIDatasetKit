# R6 Stage A — real-world dataset validation

```text
BRANCH            = r6-candidate-work (base 38ba15a, D-059)
AUTHORITY         = D-059 (Stage A downloads) + D-060 (accounting / Arabic / general business data)
REAL SOURCES      = 20 downloaded files from 9 publishers + the scikit-learn bundled copy of UCI 17
CASES             = 19: 13 from the plan (A1–A10b), 5 for D-060 (B1–B5), 1 synthetic control (C1)
DISK USED         = 64 MB in ~/.cache/aidk-r6-data (cap 300 MB); committed: hashes, licences, aggregates
RESULT            = 17/19 cases pass every check on both stacks; A10 and B5 fail only the checks
                    that carry NEW-R6-004 and NEW-R6-007; every refusal observed is the documented one
FINDINGS          = NEW-R6-001 P1, NEW-R6-007 P1 (P0 candidate for accounting), NEW-R6-004 P2,
                    NEW-R6-006 P2, NEW-R6-002/003/005 P3. No P0 assigned; library code not changed.
```

## Method

- `scripts/real_world_stage_a.py download` fetches each source (50 MiB cap, no login), checks the
  pinned sha256 and extracts named zip members with `zipfile`; the library never reads a `.zip`.
  World Bank and Qatar files are re-published on update (`volatile=yes` in the manifest): a new
  version is a sha256 mismatch and the case reports `unverified` instead of running.
- `run` executes each case in its own subprocess under `RLIMIT_AS` = 1536 MiB and records wall time and
  the child's `ru_maxrss`. It sets `ARROW_DEFAULT_MEMORY_POOL=system`: pyarrow's default mimalloc pool
  reserves ~1 GiB of *virtual* space on first use (VmSize 0.47 → 1.52 GB, RSS unchanged), which an
  address-space cap would turn into a spurious `MemoryError`. That is an environment property, not a
  library defect.
- Oracles never call AIDatasetKit: stdlib `csv`/`json`/`sqlite3`/`decimal`/`math.fsum`, `openpyxl`,
  numpy, scipy, scikit-learn metrics, hand counts. **Money is checked to the penny with `Decimal`**
  parsed from the source text (floats from xlsx go through `repr`), and library floats are quantized
  half-even to 0.01 before comparison. Refusals are checked by exception class.
- `tests/real_world/test_stage_a.py` replays every case through the harness and skips when the cache
  is absent (CI). Checks failing because of an open finding are listed in `KNOWN_FINDINGS`, and the
  test also fails when one of them starts passing. `tests/real_world/test_r6_findings.py` holds a
  synthetic strict-`xfail` repro of every finding.
- Results: `R6/stage_a_results_main.json`, `R6/stage_a_results_min.json` (long structures stored as
  size + digest). Sources, licences and hashes: `R6/STAGE_A_MANIFEST.csv`. Licences were verified at
  the source on 2026-12-04: UCI dataset pages (CC BY 4.0), palmerpenguins `LICENSE.md` (CC0), World
  Bank data catalog (CC BY 4.0), Chinook `LICENSE.md` (MIT), GOV.UK publication pages (OGL v3.0), Qatar
  open-data portal dataset metadata (CC BY 4.0), data.gouv.fr COG dataset (Licence Ouverte, fr-lo). A US
  Census code list was considered and dropped, because no census.gov page states its licence.

Hardware: Intel Core i5-3210M @ 2.50 GHz, 7.2 GiB RAM, shared with two other agents (times are
indicative), Linux 7.0.0. Stacks: **main** = Python 3.12.14, pandas 3.0.5, numpy 2.5.2, scipy 1.18.0,
scikit-learn 1.9.0. **min** = Python 3.11, pandas 2.1.4, numpy 1.26.4, scipy 1.11.4, scikit-learn
1.6.1, pyarrow 17.0.0.

## Cases

| Case | Licence | Bytes | Format | Capabilities | Checks pass (main / min) | Failed checks | Time s (main / min) | Peak RSS MB (main / min) |
|---|---|---|---|---|---|---|---|---|
| A1_breast_cancer | BSD-3 (sklearn) / CC BY 4.0 | — | in-memory (sklearn bundled) | profiling, statistics, ttest, classification workflow | 6/6 / 6/6 | — | 8.83 / 5.97 | 209.6 / 188.3 |
| A2_wine_quality | CC BY 4.0 | 91353 | csv ';' | delimiter detection, statistics, segments, compare_datasets, regression | 10/10 / 10/10 | — | 8.22 / 7.62 | 213.1 / 196.6 |
| A3_bike_sharing | CC BY 4.0 | 279992 | csv | parse_dates, aggregate_by_period, detect_trend, forecast, backtest, seasonality | 8/8 / 8/8 | — | 7.81 / 6.27 | 217.1 / 198.8 |
| A4_student_performance | CC BY 4.0 | 40735 | csv ';' (nested zip) | compare_segments, mann_whitney, categorical_association | 10/10 / 10/10 | — | 5.29 / 2.52 | 206.6 / 189.1 |
| A5_heart_cleveland | CC BY 4.0 | 128894 | .data (headerless csv) | refusal, header=False, '?' sentinel, replace_values, cast, quality | 6/6 / 6/6 | — | 6.08 / 2.8 | 206.6 / 187.9 |
| A6_air_quality | CC BY 4.0 | 1543989 | xlsx + csv | xlsx ingestion, -200 sentinel, daily aggregation, duplicate-header refusal | 5/5 / 5/5 | — | 13.67 / 8.19 | 233.4 / 215.7 |
| A7_online_shoppers | CC BY 4.0 | 1072219 | csv | segments, percentile ranks, CLI audit, evidence privacy | 8/8 / 8/8 | — | 10.79 / 5.89 | 229.3 / 211.1 |
| A8_palmer_penguins | CC0 1.0 | 15241 | csv ('NA' tokens) | profiling missing, statistics, visualization, segment profiles | 7/7 / 7/7 | — | 4.56 / 2.59 | 206.9 / 188.3 |
| A9_world_bank_gdp | CC BY 4.0 | 142907 | csv UTF-8 BOM + preamble | refusal, BOM, unpivot, period_over_period | 6/6 / 6/6 | — | 3.67 / 2.27 | 208.6 / 191.4 |
| A9b_world_bank_gdp_arabic | CC BY 4.0 | 139355 | csv UTF-8 BOM Arabic; derived cp1256 | Arabic text, encodings, detect_encoding | 7/7 / 7/7 | — | 1.1 / 1.1 | 117.9 / 117.1 |
| A9c_world_bank_json | CC BY 4.0 | 41801 | json | json refusal, json records, flatten_records | 7/7 / 7/7 | — | 3.24 / 2.43 | 202.9 / 184.3 |
| A10_chinook_sqlite | MIT | 1067008 | sqlite | sqlite table=, cast, derive, validate_relationship, cross_dataset_aggregate, m:n refusal, AI context privacy | 15/16 / 15/16 | SQLite REAL column Total profiled as numeric (NEW-R6-004) | 5.47 / 4.01 | 210.5 / 192.3 |
| A10b_chinook_json | MIT | 1897482 | json | json refusal, json records, null handling | 4/4 / 4/4 | — | 1.27 / 1.12 | 119.4 / 120.2 |
| B1_uk_hmt_spend | OGL v3.0 | 22226 | csv UTF-8 BOM, amounts ' 632,000 ' | accounting ledger, thousands separators, Decimal totals by account/month, duplicates | 10/10 / 10/10 | — | 3.86 / 2.42 | 207.4 / 188.3 |
| B2_uk_hmrc_spend | OGL v3.0 | 145654 | csv Windows-1252 | accounting ledger, encoding refusal, negatives (credits), split transactions, Decimal | 7/7 / 7/7 | — | 3.56 / 2.44 | 205.8 / 188.5 |
| B3_uci_online_retail | CC BY 4.0 | 23715478 | xlsx 541,909 rows | sales transactions, cancellations, duplicates, Decimal revenue by country/month | 7/7 / 7/7 | — | 173.32 / 191.55 | 602.8 / 617.7 |
| B4_qatar_budget_arabic | CC BY 4.0 | 5398 | csv ';' UTF-8 BOM Arabic headers + xlsx; derived Arabic-Indic and cp1256 | Arabic budget, pivot, reconciliation, Arabic-Indic digits, cp1256 | 10/10 / 10/10 | — | 3.23 / 2.7 | 210.8 / 194.6 |
| B5_insee_geo_codes | Licence Ouverte / Open Licence (Etalab, fr-lo) | 3572011 | csv quoted codes with leading zeros | code preservation (leading zeros) | 5/8 / 5/8 | departements REG: codes whose leading zeros are lost (NEW-R6-007); communes REG: codes whose leading zeros are lost (NEW-R6-007); communes COMPARENT: codes whose leading zeros are lost (NEW-R6-007) | 1.7 / 2.0 | 162.2 / 168.5 |
| C1_accounting_formats_control | OGL v3.0 | 7456 | SYNTHETIC csv derived from HMT amounts | (1,234.50) / £ / 1.234,50 refusal, mixed date formats | 7/7 / 7/7 | — | 2.84 / 2.24 | 202.1 / 185.9 |

On each stack, 149 value or refusal checks ran, and 4 failed. All 4 failures are the NEW-R6-004 and NEW-R6-007 checks. The oracle for each check (`oracle_how`) and its compared values are in the results JSON. Both stacks agree on every check. B3 (541,909 xlsx rows) is the only heavy case: about 3 minutes and about 600 MB peak RSS, most of it openpyxl.

Expected refusals observed, each with a clear message:
- the `.data` suffix
- the WDI CSV preamble (field counts 3–71)
- a CSV with two empty trailing headers
- a multi-table SQLite file without `table=`
- a JSON `[meta, records]` document
- nested JSON records
- a JSON object of tables
- cp1256 or Windows-1252 bytes under the default utf-8
- `cross_dataset_aggregate` on a many-to-many relationship
- `cast_columns(number)` on `" 632,000 "`, `(1,234.50)`, `£1,234.50`, `1.234,50` and Arabic-Indic digits
- `parse_dates` on mixed date formats

**No amount was ever silently mis-parsed.** Thousands separators, parentheses, currency signs,
comma decimals and Arabic-Indic digits all stay verbatim text on load, and a cast to a number refuses
them.

**Accounting reconciliation, all exact to the penny.**
- B1: HMT grand total, totals by account and by payment month, after the operator strips the
  separators.
- B2: HMRC debits, credits and net; net by expense type; transactions split across several lines (a
  credit line plus a debit line).
- B3: Online Retail net revenue of £9,747,747.93, including 9,288 cancellation lines; revenue by 38
  countries and 13 months; 5,268 exact duplicate rows.
- B4: Qatar revenue − expenditure for each year. Its residual against the publisher's own
  surplus/deficit line is 0 in every year.

**Privacy.**
- CLI audit/lineage/report/manifest and the facade run record carry no category values.
- The AI context built from the Chinook Customer audit, and from segments keyed by `Email`, contains
  none of the 59 emails and no name, phone or address.
- Control: with `redact_values=False` the emails do appear, so the scan works.

## Findings

| ID | Sev | Summary | Real-world trigger | Repro |
|---|---|---|---|---|
| NEW-R6-001 | P1 | CSV/TSV load applies pandas' default `na_values`. Literal text `NA`, `None`, `null`, `N/A`, `NaN`, `#N/A`, … becomes missing **without a warning**, and `docs/limitations.md` does not say so. The same records as JSON keep the text. ISO-2 `NA` (Namibia) silently disappears. | Penguins uses `NA` as its missing marker (correct there, by luck); no other Stage A file contains these tokens | `test_new_r6_001_*` |
| NEW-R6-007 | P1 (P0 candidate) | CSV/TSV load turns all-digit code columns into integers/floats. **Leading zeros are lost without a warning, and distinct codes collapse** (`00123`, `0123` and `123` all become 123). An account-code ledger then totals the wrong accounts while looking valid. There is no option to read a column as text. JSON and xlsx keep the text. | INSEE COG 2026: `REG` loses 5/101 codes in the départements file (Guadeloupe `01` → 1 …) and 129 in communes (where `REG` also becomes float64). Communes `COMPARENT` loses 152. `DEP` and `COM` survive only because `2A`/`2B` force text. | `test_new_r6_007_*`; B5 checks |
| NEW-R6-004 | P2 | SQLite tables are read with `dtype=object`, so INTEGER/REAL columns are profiled `categorical` and `statistics()` omits them. The audit then reports `possible_numeric_stored_as_text`, which is false: `typeof()` is `real`/`integer`. Values are intact, and an explicit `cast_columns` fixes it. | Chinook `Invoice.Total`, `InvoiceId`, `CustomerId` | `test_new_r6_004_*`; A10 check |
| NEW-R6-006 | P2 | `LoadOptions(detect_encoding=True)` labels a Windows-1252 file `cp1256` ("Detected encoding cp1256 via strict decode probe"). That turns Western letters into Arabic: `Muñoz` → `Muٌoz`, `Søren Ærø` → `Sّren ئrّ`. cp1252, the usual encoding of UK government CSVs, is not a supported encoding. Opt-in, but the status claims a detection. | HMRC Nov 2024 (only en-dashes, which cp1256 happens to share) | `test_new_r6_006_*` |
| NEW-R6-002 | P3 | Blank header cells are handled three ways. One blank CSV header gets pandas' invented `Unnamed: N` (no warning). Two blank CSV headers raise `DuplicateHeadersError`, whose message lists `()`, so the empty names are invisible. A blank xlsx header becomes `__column_N` (no warning). This contradicts the loader's own "renamed columns describe a dataset that does not exist" rule. | WDI CSV trailing comma; UCI Air Quality CSV and xlsx | `test_new_r6_002_*` (3) |
| NEW-R6-003 | P3 | `LoadOptions(header=False)` yields integer labels that every transform refuses (`must be a non-empty string`), so a headerless file cannot be named or cleaned inside the library. | UCI Cleveland `.data` | `test_new_r6_003_*` |
| NEW-R6-005 | P3 | `_read_snapshot` calls `handle.read(limit + 1)`, which pre-allocates `max_source_bytes + 1` for every file. With `max_source_bytes=2 GiB`, an 8-byte CSV raises a bare `MemoryError` under a 1.5 GiB address-space cap, on both stacks. The default 64 MiB is harmless. | Raised-limit runs planned for Stages B–D | `test_new_r6_005_*` |

Not findings (documented behaviour confirmed):
- `clean_numeric`/`cast_columns` do not parse locale or accounting formats, so the operator must
  normalise them. The refusal is clean.
- `latin-1` decodes any byte, so Windows-1252 en-dashes become U+0096 (5 cells in HMRC).
- Load does not convert date text.
- Blank xlsx rows are kept as missing cells (114 in Air Quality).

Severity note: NEW-R6-007 meets the P1 definition ("wrong result labelled valid"). For account-coded
ledgers, where codes that differ only in leading zeros merge their totals, the integrator may escalate
it to P0 ("data corruption on defaults").
