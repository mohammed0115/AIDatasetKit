# R1-A: Ingestion security, remediation report (CTO-037)

- Branch: `r1a-ingestion-security`, from baseline `29a0f99`. Worktree `/home/mohammed/AIDatasetKit-r1a`.
- Commits: `f8beda6` (tests first), `c7ea8aa` (xlsx, text field length, CSV identity), `e28f5a5` (Parquet/Feather), `a11e5d9` (XML/YAML), `9d235e9` (CSV global limit), `9fbc181` (Parquet dictionary pre-pass), `1c58abd` (evidence).
- Status: every R1-A finding is fixed in its owning module. **No new P0 and no new release blocker.** No schema, exception-class or facade change was made. Two coordination requests are listed in §8.

## 1. Findings: root cause, fix, location

| ID | Root cause | Fix | File:function |
|---|---|---|---|
| SEC-001 | openpyxl's read-only `iter_rows` is bounded by the sheet's own `<dimension>`. The limits were also checked against that declared extent. | `<dimension>` is never used to decide what is read. The sheet XML is streamed through openpyxl's own cell parser (`WorkSheetParser`), so shared strings, inline strings, dates and booleans still parse the same way. Rows, columns, cells and field length are enforced on each streamed row, before the next row is parsed. A disagreeing dimension is disclosed in `metadata.warnings`. A missing dimension is valid and is read. Emptiness is decided from the cells. Rows out of order or repeated, a cell repeated or reordered within a row, a cell placed in the wrong row, and coordinates beyond the ECMA-376 maxima are all refused (`MalformedInputError`). openpyxl's own loop would silently drop or overwrite them; see new finding N1. | `ingestion/excel.py`: `read_excel`, `_rows`, `_row_values`, `_check_rows`, `_check_width`, `_dimension_note` |
| SEC-002 | The archive was inflated by openpyxl, and only `max_source_bytes` (on-disk size) was checked. | The file is read once into memory (`read_snapshot`, bounded by `max_source_bytes`) and openpyxl gets that snapshot as a `BytesIO`. This also closes the check-then-reopen TOCTOU. Before openpyxl runs, the archive is checked: duplicate member names → `MalformedInputError`; the sum of declared `file_size` must be ≤ 8 × `max_source_bytes`, else `ResourceLimitError(limit_name="max_decoded_bytes")`; any member over 1 MiB with ratio > 100 → `ResourceLimitError(limit_name="max_compression_ratio")`. Declared sizes are a hard upper bound, because Python's `zipfile` stops inflating at `file_size` and verifies the CRC. A forged under-declaration therefore becomes `BadZipFile` → `MalformedInputError`, never partial data (test `test_an_under_declared_member_is_malformed_not_partial`; verified on Python 3.11 and 3.12). A long cell under the ratio cap is refused while streaming (`FieldLengthLimitError`). `MemoryError` becomes a typed `ResourceLimitError(limit_name="memory")`. | `ingestion/decoded.py` (new, shared budgets and snapshot); `ingestion/excel.py`: `_open`, `_check_archive_budget` |
| SEC-018 | Parquet: footer row and column check, then `pq.read_table` with no byte budget. Feather: `read_all()` ran before any row check. `ArrowMemoryError` was mapped to `MalformedInputError`. | Snapshot read. **Parquet:** footer shape check; row groups must sum to the footer; the sum of `total_uncompressed_size` must be ≤ 4 × `max_source_bytes`. Dictionary-encoded string and binary columns are then measured in an indices-only pre-pass (`pc.take(binary_length(dictionary), indices)`), which gives their exact decoded bytes and longest value before anything expands. After that comes a bounded `iter_batches(16384)` read with a running byte, row and field meter. Values are expanded per batch and cast back to the file's declared type, and the result is checked against the footer. **Feather:** the Arrow IPC messages are scanned with `MessageReader` (metadata plus still-compressed body) and a bounds-checked flatbuffer reader. Rows come from `RecordBatch.length`; decoded bytes come from each compressed buffer's 8-byte length prefix. Row, cell and decoded-byte limits apply **before any buffer is decompressed**. Decoding then uses the same stream bytes that were measured, and the stream's batch count must equal the footer's. `MemoryError`/`ArrowMemoryError` → `ResourceLimitError(limit_name="memory")`. | `ingestion/columnar.py`: `_parquet_frame`, `_check_footer`, `_measure_dictionary_strings`, `_Meter`, `_feather_frame`; `ingestion/arrow_ipc.py` (new): `scan_ipc_stream` |
| TD-MYPY-002 | `RecordLimitError(msg)` was called without its 4 required keyword fields, so it raised `TypeError`. | All fields are passed: `limit_name="max_records"`, `configured_limit`, `observed_value=max+1`, `input_kind="file"`. | `xml_table.py:read_xml_table`, `yaml_table.py:_parse_restricted_yaml` |
| TD-MYPY-003 | YAML counted only closed records, so `max+1` records loaded. | The count now includes the open record (`starting = len(records) + (2 if current else 1)`). | `yaml_table.py:_parse_restricted_yaml` |
| SEC-004 | `ET.parse` built the whole tree before the limit was checked. | `ET.iterparse` (same expat, same XXE and entity-amplification protections). The record limit fires on the *start* tag of row `max+1`, a depth above 3 is refused on its start tag, and each row is removed from the root after it is read. | `xml_table.py:read_xml_table` |
| SEC-006 | `_validate` set the process-global `csv.field_size_limit` to the caller's limit, and save/restore pairs interleaved across threads. | `max_field_length` is now enforced per record (`max(map(len, record))`). The global never carries a caller's limit. The first attempt leaves the global untouched. Only if csv reports a field longer than the current global is detection and validation repeated, under a module lock, with the global raised to 2^31−1; the value found is restored afterwards. | `delimited.py`: `plan_delimited`, `_detect_and_validate`, `_unbounded_field_size_limit`, `_validate`, `_shape` |
| SEC-005 (reviewed, fixed) | `max_field_length` was ignored for JSON, JSONL, YAML, XML, Parquet and Feather. | One check for record-oriented text files in the loader. For columnar files, Arrow `utf8_length` (characters) for strings and `binary_length` for binary, including dictionary/categorical values that are actually referenced. | `loader.py:_reject_long_values`; `columnar.py:_Meter` |
| SEC-007 (reviewed, fixed) | The CSV path was validated and then reopened by pandas. | `(st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns)` is captured before validation and compared after the pandas parse. A mismatch → `MalformedInputError`. `ctime` cannot be reset by the file's owner. Binary formats are covered by the single snapshot. | `loader.py:_from_file`, `_file_identity` |

Budgets live in `ingestion/decoded.py` and are derived from `max_source_bytes`:
- xlsx archive budget: 8 × `max_source_bytes` (512 MiB by default);
- columnar payload budget: 4 × `max_source_bytes` (256 MiB);
- ratio cap 100, applied to members over 1 MiB.

`max_source_bytes=None` disables them all, consistent with "None disables" elsewhere in `IngestionLimits`. Measured ratios for openpyxl-written sheets are 7–14× (constant, string, sequential and blank-column sheets of 200k rows).

## 2. Tests added: baseline FAIL → after PASS

Three new files: `tests/unit/test_r1a_xlsx_security.py` (20), `test_r1a_columnar_security.py` (23) and `test_r1a_text_limits.py` (37). That is **80 tests**.

- **On the frozen baseline 29a0f99:** 43 failed, 1 error, 36 passed (`R1_A/baseline_failures.out`).
  - The 36 baseline passes are legitimate controls: at-limit and below-limit loads, JSON/JSONL over-limit (already correct), XXE and entity expansion, round-trip and equivalence oracles.
  - The error is an unclosed file handle that baseline openpyxl leaked on a forged archive.
- **On the candidate:** 80 passed.
- **Key acceptance tests:**
  - Forged dimensions `A1:B2`, `A1:A51`, `A1:XFD1048576`, `A1`, `C5:D9` and a missing dimension all load (50, 2) with exact values. The oracle is a regex count of `<row>`/`<c>` in the raw XML.
  - With `max_rows=10`, the forged `A1:B2` file gives `RowLimitError(observed=11)`. A huge dimension does not invent a breach.
  - A ratio-1000 member is refused with `max_compression_ratio` while a `load_workbook` spy shows openpyxl is never reached.
  - The budget is exactly 8× (one byte short → refused, observed = sum of declared sizes).
  - The 64 MiB cell bomb, in a child process under `ulimit -v 1500000`, is refused with an RSS delta < 32 MB.
  - Parquet dictionary bomb: `_decode_dictionary` spy is never called. Plain pages: refused from the footer, with an `iter_batches` spy never called.
  - Feather: `max_rows=10` raises `RowLimitError(observed=400)` with `open_stream`, `read_all` and `get_batch` all spied as never called. A forged 2^40 buffer prefix is refused as declared.
  - `ArrowMemoryError` → `ResourceLimitError`, not `MalformedInputError`, for both formats.
  - Equivalence against `pq.read_table(...).to_pandas()` and `ipc.open_file(...).read_all().to_pandas()` covering index, categorical, timezone timestamps, nulls, large_string, binary, chunked batches, and none/zstd/lz4 compression.
  - XML/YAML/JSON/JSONL at `max_records ∈ {1, 2, 5}`: `max−1` and `max` load; `max+1` gives `RecordLimitError` with `code`, `limit_name`, `configured_limit`, `observed_value=max+1` and `input_kind`.
  - XML stops before trailing garbage, and a `_row_record` spy shows exactly 10 rows built at `max_records=10` on a 1000-row file.
  - CSV threads (5 threads, 3 s): oversized field accepted 0; valid field wrongly refused 0; the global is unchanged afterwards. The set of observed global values is a subset of {original, 2^31−1}, and no caller's limit ever appears.
  - CSV rewrite between validation and parse → refused.
- **Existing tests:** every test file that references `load_table`/ingestion (29 files), plus `test_datetime_profiling`, `test_g11_timeout` and `test_architecture_boundaries`: **1069 passed, 2 failed**.
  - Both failures assert `__version__ == "0.1.0a1"`. They fail identically on the baseline runtime: the reference venv does not install aidatasetkit, so the version resolves to `0.0.0+unknown`. This is an environment artefact, not a regression.
  - After the final Parquet change, a re-run of the 13 most relevant files gave 550 passed, plus the same version failure.
- No existing test was weakened, deleted or edited.
  - `test_a_chartsheet_name_is_refused` monkeypatches `excel._rows`, so the new streaming function keeps that name.
  - `test_an_over_limit_sheet_is_refused_before_its_cells_are_read` still passes. Its refusal now happens on the streamed row 3, not from the declared dimension.
- No golden output changed.

## 3. Probes before → after

Probes were re-run from a scratch copy of the probe folders so that nothing was written under `docs/audit/`. Outputs are in `R1_A/probes/*.after.out`. Every run used `ulimit -v 1500000` and `timeout 120`. One edit was made to the copy: the hard-coded `/home/mohammed/AIDatasetKit-review` in t04c, t10, t11 and t14 was pointed at this worktree.

| Probe | Before (audit) | After |
|---|---|---|
| s01 (5000 rows, dim A1:B2) | 1 row, no warning; `max_rows=100` passes | 5000 rows plus a dimension warning; `max_rows=100` → `RowLimitError` (101 > 100) |
| s01b (dim A1:A51) | (50, 1), column b dropped | (50, 2) ['a', 'b'] plus warning; oracle `<row>`=51, `<c>`=102 |
| t01 | A1:XFD1048576 → false `RowLimitError`; no dimension → false Empty; 3M rows → (1, 1) | (50, 2); (50, 2); 3M rows → `RowLimitError` (1000001 > 1000000) at 278 MB peak; 30M-char cell → ratio refusal |
| t01b (100 MiB / 400 MiB / 1.2 GiB cells) | 295 MB / 901 MB / raw `MemoryError` at 1.3 GB | `ResourceLimitError` ratio / ratio / `max_decoded_bytes`, peak RSS 120–122 MB |
| t02, t04b (XML 20 MB and 60 MB, `max_records=1000`) | 558–759 MB; 1561 MB then raw `MemoryError` | `RecordLimitError` (1001 > 1000) in 0.01 s, peak 151 MB / 224 MB (= the baseline RSS of the process); XXE and amplification still refused |
| t03b (Parquet 854 B → 300 MB; Feather; Feather `max_rows=10`) | loaded at 640 MB; `ArrowMemoryError` reported as Malformed; Feather `max_rows` after `read_all` | all `ResourceLimitError` `max_decoded_bytes`; Feather `max_rows=10` → `RowLimitError` (1500 > 10); peak 125–137 MB (109 MB after import). Meets the audit's < 200 MB |
| t03 (SEC-005 columnar) | 5M-char field loaded (Parquet, Feather) | `FieldLengthLimitError` (5000000 > 1000000); see note N3 on categorical P3/P4 |
| t04 (SEC-005 text) | JSON, JSONL, YAML and XML loaded a 5M-char field | all `FieldLengthLimitError` |
| t04c, probe_td002_td003, p_td_mypy002_* | XML/YAML → raw `TypeError`; YAML `max+1` loaded | `RecordLimitError` (`LibraryResourceLimitError`) for 3, 4 and 5 records at `max=2`; 2 loads; run_record carries no failure |
| t05 (CSV threads, 15 s) | oversized accepted 109×; valid refused 22×; global left at 10 | accepted 0 (refused 92); wrongly refused 0 (loaded 86); the global stays 131072 throughout and after |
| t06 (TOCTOU) | 20M-char field loaded | `MalformedInputError` ("changed while it was being read") |

Probe-harness notes, not product defects:
- t04c's CLI subprocess uses `python -I`, which ignores `PYTHONPATH`, so its CLI line reports `ModuleNotFoundError`.
- p_td_mypy002_records calls a `--max-records` CLI option that does not exist.

## 4. Compatibility

- **Reference stack** (Python 3.12.14, pyarrow 25.0.1, openpyxl 3.1.5, pandas 3.0.5): all results above.
- **Minimum-floor stack** (Python 3.11.17, pyarrow 14.0.1, openpyxl 3.1.0, pandas 2.1.4, numpy 1.26.4; a pre-existing read-only venv): the 80 new tests plus the columnar, excel, ingestion and limits test files give **319 passed** (`R1_A/tests_min_floor.out`).
  - Every API used was checked against the pyarrow 14 signatures: `ParquetFile(read_dictionary=)`, `iter_batches(batch_size, columns, use_threads)`, `has_dictionary_page`, `total_uncompressed_size`, `pc.utf8_length/binary_length/take`, `dictionary_decode`, `ipc.MessageReader.open_stream/read_next_message`, `Message.metadata/body`, `ipc.open_stream`, `ArrowMemoryError`.
  - openpyxl 3.1.0 has the same `WorkSheetParser` constructor and `parse()`. The source diff against 3.1.5 is cosmetic. `wb._timedelta_formats` is read with `getattr(..., set())` because 3.1.0 does not pass it.
- **Behaviour changes callers can observe:**
  1. **xlsx:** rows or columns that exist only in `<dimension>` and hold no cells are no longer fabricated. This matches openpyxl's full-mode oracle. A disagreement adds one warning.
  2. **xlsx:** out-of-order or repeated rows and cells are refused.
  3. **xlsx:** large members with a ratio over 100, or a declared total over 8 × `max_source_bytes`, are refused. A legitimate generator that omits `r=` attributes on very repetitive content could exceed the ratio cap; raising `max_source_bytes` does not lift the ratio cap, only `None` does.
  4. **Parquet/Feather:** decoded payload over 4 × `max_source_bytes` (256 MiB by default) is refused where it used to load.
  5. `max_field_length` now applies to JSON, JSONL, YAML, XML, Parquet and Feather.
  6. CSV `FieldLengthLimitError.observed_value` is now the real field length (it used to be `limit+1`).
  7. XML `RecordLimitError` can now precede detection of a later syntax error.
  8. A CSV changed during a load is refused.
  9. Feather is decoded from the file's stream section. A footer/stream batch-count mismatch is refused.
- `read_excel` (internal, not exported) now returns `(frame, selector, notes)`. `loader.py` is its only caller.
- Audit schema 1.6, context 1.0 and run-record 1.0 are untouched. Warnings are an existing list field.

## 5. Remaining limitations (documented, not hidden)

- **No hard memory ceiling.**
  - The budgets bound what files declare and what is measured between batches. The native libraries (zlib, expat, Arrow) and the pandas frame allocate on their own.
  - openpyxl reads `sharedStrings.xml` eagerly. It is bounded only by the archive budget and ratio cap (≤ 512 MiB of XML by default).
  - For a hard ceiling, run untrusted input under an OS memory limit.
- **Parquet forged footer.** A footer that under-states `total_uncompressed_size` for *plain* pages is caught by the per-batch meter only after one page or batch has been decoded.
- **CSV residual (SEC-006).**
  - Only when a field is longer than the current global (131072 by default) is the global raised to 2^31−1, under a lock, for that one pass.
  - During that window, other code in the process that uses `csv` sees the raised value. A change another library makes in that window is overwritten by the restore.
  - aidatasetkit's own concurrent loads can no longer leak or mix limits.
- **CSV identity check (SEC-007).** The check is stat-based. A same-size rewrite within the same `ctime` tick, with `mtime` restored, is theoretically undetectable on filesystems with coarse timestamps.
- **Categorical data (note N3).** A long dictionary value referenced by many rows of a categorical Parquet or Feather column loads as a pandas categorical (memory ≈ one value). Downstream code that converts it to plain strings can expand it, outside ingestion.
- **Budget knobs.** All budgets hang off `max_source_bytes`. There is no separate knob (coordination request C1).
- **`limit_name="memory"`.** Its `configured_limit` is the decoded budget in force, or 0 when disabled. `observed_value` is the decoded bytes measured before the failure (0 for xlsx).
- **Out of scope.** `.xls` (xlrd/BIFF) amplification was not probed or changed.

## 6. Severity reassessments

- **TD-MYPY-003: P3 → P2 proposed. Fixed; not release-blocking on its own.**
  - With `max_records=N`, YAML accepted N+1 records deterministically, for any input. That is a real bypass of a configured safety limit, not a cosmetic typing issue.
  - The excess is bounded to one record, so its resource impact is small; the contract violation is what matters.
  - In combination with TD-MYPY-002, N+2 records produced a raw `TypeError`. The facade records that as "failed" instead of "refused" (G10-14).
- **SEC-011: P3 confirmed (read-only reassessment, not fixed).**
  - **Threat model:** an attacker who can write inside the publication output directory, reading through a process that calls `read_current`.
  - **Confidentiality: none in practice.** The t09 probe returned the canary as "verified" only because it pre-published the canary's exact bytes and digest. An attacker who does not already know a target file's content gets a digest mismatch (`CorruptPublicationError`). The only leak is the target's byte length, through the size-mismatch message.
  - **Availability: real but local.** A member or `manifest.json` symlinked to `/dev/zero` makes the reader allocate until a raw `MemoryError` (1.27 GB in t09), or an OOM kill without an rlimit, before any digest check.
  - An attacker with write access to that directory can already corrupt or delete runs, and SEC-017 states the manifest gives integrity, not authorship.
  - Fix (owner: evidence/publication):
    - refuse a member that `lstat`/`S_ISREG` shows is not a regular file;
    - read at most the declared bytes + 1;
    - cap the size of the manifest and the pointer.
  - Would rise to P2 only if shared or multi-user output directories became a supported deployment.
- **SEC-012: P3 confirmed (read-only reassessment, not fixed).**
  - **Threat model:** a co-located user who can create entries in the output directory (for example a shared or world-writable `--output`) plants `runs/` or `.staging/` as a symlink. The victim's process then writes new directories into a location the victim can write to (t09: 3 files under `outside/`).
  - Names are fixed (`<timestamp run_id>/audit.json`, `report.html`, `manifest.json`). `staging.mkdir()` and `rename` do not overwrite existing files.
  - Content is the audit artefact, which is only partly attacker-influenced through the input data.
  - Impact: confused-deputy creation of new files (disk fill, or dropping into a directory that another tool scans). No overwrite and no code execution.
  - It does contradict SECURITY.md ("writes nothing outside the output directory"). That sentence must be corrected, or the `lstat` refusal implemented, before release. **The documentation contradiction is a release-hygiene item, not a P1.**

## 7. New findings

- **N1 (fixed here, P2 class).** Independently of `<dimension>`, openpyxl's read-only `_cells_by_row` silently skips a `<row>` whose index is not greater than the previous one, and `_get_row` silently overwrites a repeated cell coordinate. Both were silent data loss on crafted xlsx. Now refused. Reproduction: `test_rows_out_of_order_are_refused_not_dropped` and `test_a_repeated_cell_is_refused_not_overwritten`, which fail on baseline.
- **N2 (fixed here).** The baseline xlsx reader re-opened the path after its ZIP checks: a check-then-use window. It is closed by the single snapshot (`test_the_archive_is_read_from_one_snapshot`).
- **N3 (informational).** See §5 (categorical data): t03 P3/P4, a 507-byte file with 1.5 GB of "logical" content, loads as categorical at ~217 MB peak. That is not an ingestion amplification. It is noted for downstream owners.
- No new P0. No new release blocker.

## 8. Coordination requests (not implemented, per the brief)

- **C1.** An explicit `IngestionLimits.max_decoded_bytes` field, with CLI flag and `profiling/chunked._limit_pairs` entry, to decouple the decoded budgets from `max_source_bytes`. This would be a public dataclass and CLI change.
- **C2.** A dedicated `DecodedSizeLimitError(ResourceLimitError)` in `core/exceptions.py`. Today the base `ResourceLimitError` is raised with `limit_name` ∈ {`max_decoded_bytes`, `max_compression_ratio`, `memory`}, so catching by class cannot distinguish them.

## 9. mypy

- Ratchet: **104 errors, baseline 112, no new errors** (`R1_A/mypy_ratchet.out`). The ratchet exits 1 only to ask for `--update`, which is for the integrator.
- Removed: the 8 TD-MYPY-002 rows, which are the 4 missing `RecordLimitError` named arguments in each of `xml_table.py` and `yaml_table.py`.
- No ignores were added. `ruff check aidatasetkit tests`: all checks passed.

## 10. Capabilities touched

| Capability | Findings | All mandatory criteria now satisfied? |
|---|---|---|
| G1-04 (xlsx dimension preflight) | SEC-001, SEC-002 | **Yes, for the R1-A criteria.** No truncation, no false empty and no false limit; bombs refused before inflation with typed errors. The capability statement "dims preflight before cells" is now "streamed limits, dimension untrusted". The integrator should confirm that wording with the capability owner. |
| G1-06 / G1-07 (Parquet / Feather) | SEC-018, SEC-005 | **Yes.** Byte, row, column, cell and field limits apply before expansion. Typed memory errors. Pyarrow-oracle equivalence on both dependency floors. |
| G1-10 (XML) | TD-MYPY-002, SEC-004, SEC-005 | **Yes.** |
| G1-11 (YAML) | TD-MYPY-002/003, SEC-005 | **Yes.** |
| G1-26 (ingestion limits overall) | SEC-001/002/006/018 | **Yes, within R1-A.** It is subject to the integrator's full-suite run. |
| G10-14 (typed resource errors) | TD-MYPY-002, SEC-002, SEC-018 | **Yes, for ingestion.** No raw `TypeError`/`MemoryError`/`ArrowMemoryError` escapes these readers. |
| G10-23 (oversized inputs) | SEC-002, SEC-018 | **Yes.** It carries the documented "no hard memory ceiling" limitation (§5). |

Recertification is the integrator's decision (§28). It needs the merged full regression and the mandatory independent review.
