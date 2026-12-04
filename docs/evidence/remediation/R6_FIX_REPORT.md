# R6-fix — ingestion defects found on real data (NEW-R6-001..007)

```text
BRANCH   = r6-fix (from b4294a5, r5-candidate + R5-A + R6 evidence; D-063)
SCOPE    = aidatasetkit/ingestion/**, profiling (numeric-text message; chunked reader policy),
           tests, real-world harness, docs/limitations.md, docs/api-guide.md, CHANGELOG
RESULT   = all 7 findings fixed; the 9 strict-xfail repros now pass and guard the fixes;
           real-world Stage A 19/19 cases, 154/154 checks on BOTH stacks (was 4 failed);
           KNOWN_FINDINGS empty; reference golden evidence byte-identical
SCHEMAS  = unchanged (audit 1.6, context 1.0, run-record 1.0)
```

## Design decisions

### NEW-R6-007 (P0) — codes keep their text

**Rule.** After the normal pandas parse, a CSV/TSV column that pandas read as numbers
(not bool) is kept as text when one of its values is

* a digit string with a leading zero (`\s*[+-]?0\d`: `01`, `00123`, `-007`, `01.5`), or
* in a column read as float64 (it has a decimal or an empty cell), an integer of 16+
  significant digits, which float64 cannot hold exactly.

A warning names the column (never a value). Every other numeric column is untouched,
so existing results do not change. `LoadOptions(text_columns=(...))` forces text for
named columns (unknown names refused; with `header=False` the names are `column_N`).

**Why this shape.** "Round-trips text→number→text exactly" was too wide: `10.00`, `1e3`,
`1.50` are genuine numbers whose spelling, not value, changes; making amounts text would
break every ledger. The two cases above are the ones where the number loses *identity*
(distinct codes merge, or digits change). An int64 column keeps 16+ digit integers
exactly, so it stays numeric.

**Cost.** A byte regex over the snapshot (a field starting with a leading zero after a
delimiter/quote/newline, or a 16-digit run). No hit → parsed once, exactly as before.
A hit → the numeric columns only are re-read as text (`usecols`, `dtype=str`) under the
same policy and the replacement column is what pandas produces for a text column.

**Other readers.** JSON, XML, SQLite keep the stored type; `.xlsx`/`.xls` text cells stay
text (a number cell *formatted* with leading zeros is a number in the file — documented).
The restricted YAML reader parsed unquoted `0123` with `int()` → 123: fixed, an unquoted
leading-zero scalar stays text (per value). Chunked profiling applies the same rule so
its population fingerprint equals the loaded table's.

Oracle: stdlib `csv` text of every cell (B5: INSEE `REG`/`COMPARENT`/`COM`, 0 codes lost,
19 distinct REG codes source = loaded; unit tests with `csv.DictReader`).

### NEW-R6-001 (P1) — only empty cells are missing

Chosen: **only empty cells (`,,` / `""`) are missing; `na_values=` names more.**
The alternative (keep pandas' list, count and warn) still turns `NA` (Namibia) and
`None` into missing — information is lost, only announced. The chosen policy loses
nothing, matches the JSON/XML/xlsx/xls readers (which never converted strings), and is
the only one under which CSV and JSON of the same records give the same table. A text
column holding a common marker (`NA`, `N/A`, `None`, `null`, `NaN`, `#N/A`, ...) gets a
warning naming column, markers and count, and pointing at `na_values`.

Trade-off, documented as a migration note: a numeric column that writes gaps as `NA`
(Palmer Penguins) loads as text until `na_values=("NA",)` is passed; the quality check
then flags it `possible_numeric_stored_as_text`, which is the right prompt.
YAML `null`/`~` remain YAML's own null (format semantics, like JSON `null`).

### NEW-R6-004 (P2) — SQLite columns typed by storage class

`_frame` types each column from the Python classes `sqlite3` returns (= `typeof()`):
only INTEGER (+NULL) → `int64` / nullable `Int64` with NULL; INTEGER+REAL → `float64`
(→ `object` if an integer exceeds 2**53); any TEXT/BLOB, or all NULL → `object`, values
as stored. Declared types/affinity are not consulted: affinity only converts on insert,
so the stored classes are the truth and also cover untyped columns. Chinook
`Invoice.Total` is now `numeric`; sum from load equals the oracle.

The audit message: the check now says "stored as Python objects, not a numeric dtype"
when no inspected value is a string. The issue code is kept on purpose: removing it for
object-held numbers changed `numeric_text_policy="convert"` preprocessing
(`test_preprocessing_regressions` caught it), which is beyond the finding.

### NEW-R6-006 (P2) — cp1252 vs cp1256

`cp1252` added to `SUPPORTED_ENCODINGS` (nameable, CLI choice follows the constant).
`detect_encoding=True`: BOM → strict utf-8 (a character cut by the 64 KiB probe end is
no longer a failure — a latent misdetection of large UTF-8 files) → single-byte decision.
Words = runs of ASCII letters and bytes ≥ 0x80. Under cp1256 a word of only high bytes
decoding to Arabic is an Arabic word; a word mixing ASCII letters with bytes that decode
to Arabic is "Arabic inside a Latin word" (`Muًoz`). No Arabic character at all → cp1252.
One side must dominate 20:1, cp1252-undefined bytes rule cp1252 out, otherwise
`EncodingError` naming both candidates. The note in `warnings` states the evidence.
Nothing is transliterated; latin-1 is never chosen. Tested on HMRC (→ cp1252, every
non-ASCII cell equals stdlib cp1252 decode), synthetic Western cp1252, Arabic cp1256,
Arabic + Latin codes, a mixed file (refused), the A9b/B4 cp1256 twins (still cp1256).

### NEW-R6-002 / -003 (P3) — one naming rule

Blank header cell (empty / `None`) in CSV, TSV, `.xlsx`, `.xls` → `column_<position>`
(1-based) + warning listing positions; `header=False` → `column_1..n` strings. A
positional name colliding with a real header is a `DuplicateHeadersError` saying which
cell is blank; duplicate names are now quoted in the message. Naming (not refusal) was
chosen because the xlsx reader already documented naming, real files (Air Quality CSV and
xlsx, WDI) end in blank header cells, and a refusal there adds nothing. `__column_N`
(0-based, xlsx) and integer `header=False` labels are gone — behaviour change, in
CHANGELOG.

### NEW-R6-005 (P3) — bounded snapshot

`loader._read_snapshot` reads in 1 MiB chunks up to `limit + 1` (same as
`decoded.read_snapshot` already did); `MemoryError` there → `ResourceLimitError`
(`limit_name="memory"`, chained). The 8-byte-file-under-2 GiB-limit repro passes under
a 1.5 GiB `RLIMIT_AS`.

## Behaviour changes (all intended, all in CHANGELOG "R6-fix")

`NA`-style text stays text in CSV/TSV; leading-zero/long-integer code columns are text;
SQLite numeric dtypes (row 2 of an all-NULL row now `<NA>`/`NaN` in numeric columns
instead of `None`); blank-header and `header=False` names; cp1252 accepted; detection may
answer cp1252 or refuse. Existing tests updated for these: `test_ingestion.py`
(`header=False` names; cp1252 no longer an "unsupported" example → cp1250),
`test_ingestion_sqlite.py` (dtypes). Harness `scripts/real_world_stage_a.py`: A5 uses
`column_N` and renames inside the library (new check), A6 CSV now loads with
`column_16/17` (was a refusal check) and the xlsx observation became a check, A8 checks
the default keeps `NA` text with warnings and then loads with `na_values=("NA",)`, B2's
detection observation became a check against stdlib cp1252.

## Real-world results (`R6_FIX/stage_a_results_{main,min}.json`)

| Stack | Cases pass | Checks | Failed | B3 wall / RSS |
|---|---|---|---|---|
| main: py3.12.14, pandas 3.0.5 | 19/19 | 154 | 0 | 136.6 s / 596 MB |
| min: py3.11.17, pandas 2.1.4, pyarrow 17 | 19/19 | 154 | 0 | 105.7 s / 635 MB |

A10 16/16 (Total numeric; Invoice sum exact), B5 8/8 (0 codes lost in DEP, REG,
CHEFLIEU, COM, COMPARENT; dtypes `str`/`object`), B1–B4 all pass (money exact to the
penny unchanged), B2 detection = cp1252, A6 blank headers `column_16`/`column_17` in CSV
and xlsx, A8 penguins: default keeps 11+4×2 `NA` cells as text, named in warnings; with
`na_values` the missing counts equal the oracle. Check count went 149 → 154 (new checks
in A5, A6, A8, B2).

## Gates

- Targeted pytest (all ingestion/chunked/profiling/quality/preprocessing/evidence/golden/
  CLI-ingestion suites, R4-C function-length ratchet, R3-B error contracts, new
  `test_r6fix_ingestion.py`, `tests/real_world/` incl. the 19-case replay):
  main **3354 passed, 2 skipped**; min **3304 passed, 6 skipped** (optional extras).
- `scripts/mypy_ratchet.py`: 0 errors, baseline 0; `mypy --python-version 3.12`: no
  issues in 174 files; no new `# type: ignore` (library or tests).
- `ruff check aidatasetkit tests scripts` (CI scope): clean.
- `ingestion/loader.py::_from_file` shrank (delimited tail split into
  `_load_delimited`/`_parse_delimited`); `profiling/chunked.py::_scan` unchanged in length.

Golden: `test_golden_fixtures`,
`test_current_example_contract`, audit end-to-end and facade suites pass; no file under
`examples/` changed. The reference fixture has no `NA`-style token, no leading-zero field
and no blank header, so the value policy cannot touch it; the byte-scan short-circuit
means it is still parsed once.

## Open questions for the CTO

1. `na_values`/`text_columns` are CSV/TSV-only (refused elsewhere). Extending
   `na_values` to xlsx/JSON would be a new feature, not a fix.
2. Chunked profiling's ingestion warnings carry the blank-header note but not the
   code-column or marker notes (the CLI `--chunked-profile` artifact therefore does not
   list them). Cheap to add in `_infer_dtypes` if wanted.
3. The xlsx "number formatted with leading zeros" case is out of reach without reading
   number formats; documented, not fixed.
4. YAML keeps leading-zero scalars as text per value, so a key can mix `"0123"` and `123`.
5. Scope note: `aidatasetkit/profiling/chunked.py` was changed (beyond the numeric-text
   message) because it re-implements the CSV reader and must match `load_table`;
   `scripts/real_world_stage_a.py` was edited where behaviour intentionally changed.
