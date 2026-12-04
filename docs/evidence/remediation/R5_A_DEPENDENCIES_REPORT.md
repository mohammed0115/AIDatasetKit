# R5-A: dependencies and input-amplification safety

```text
BRANCH      = r5a-candidate (from 7fdb45f, r4-candidate after R1-R4)
SCOPE       = D-058 stream R5-A: DEP-003, DEP-002, hash-pinned constraints,
              minimum-stack transitive re-scan, xlsx sharedStrings / xls probes
REVIEWER    = not independent (same model family as the implementer); R8 confirms
MACHINE     = shared Linux host, 4 vCPU, 7 GB RAM (load average 8-13 during the
              probes, another agent running); timings are indicative only
EVIDENCE    = docs/evidence/remediation/R5_A/
```

## Summary

| Item | Decision | Change |
|---|---|---|
| DEP-003 pyarrow | Raise the floor to 17.0.0 | `parquet = ["pyarrow>=17.0.0"]`, `minimum.txt` pins 17.0.0 |
| DEP-002 lightgbm | Raise the floor to 4.6.0. Keep the extra | `lightgbm>=4.6.0`, `minimum.txt` pins 4.6.0 |
| xgboost / catboost | No change | No advisory on 2.0.0 / 1.2 in the audit scan or in this OSV re-scan |
| Hash pinning | Lock files added. CI unchanged | `constraints/locks/{minimum-py311,reference-py312}.txt` |
| Minimum transitive re-scan | Done: 69 packages for py3.11, all platforms | 2 packages flagged; see the scan section |
| xlsx/xls amplification | 3 new defects, all fixed | `ingestion/{decoded,excel,xls}.py` |

New defects:

| ID | Severity | Title | Status |
|---|---|---|---|
| NEW-R5A-001 | **P1** | Shared-string fan-out (`.xlsx`, `.xls`). One shared string is copied once per cell by pandas 3. An 8 KB `.xlsx` asks for 1 GB and fails with a raw `ArrowMemoryError`. Without an OS cap, a 154 KB file asks for 30 GB, and the process can be OOM-killed. | Fixed |
| NEW-R5A-002 | P2 | The `.xlsx` shared string table is loaded whole by openpyxl, at about 7x its XML size (6.8x measured), before any limit applies. Default limits allow about 3.5 GB and minutes of CPU. | Fixed (bounded by `max_cells`) |
| NEW-R5A-003 | P3 | `.xls`: xlrd pads every row to the widest row before the cell limit is checked. A 5.6 KB file with one far cell allocates about 190 MB first. | Fixed |
| NEW-R5A-004 | P3 / CTO note | OSV lists pyarrow 15.0.0 through 23.0.0 under CVE-2026-25087, so the new 17.0.0 floor is flagged. The advisory says the Python bindings do not expose the affected path. | Recorded; decision needed |

None of these is P0 or release-blocking. NEW-R5A-001 is in the same class as SEC-002 (P1), and is now closed.

Repro for NEW-R5A-001: `fanout_xlsx(path, 1_000_000, 1_000)` in
`tests/unit/test_r5a_excel_amplification.py` (or `R5_A/hostile.py`), then
`load_table(path)` on pandas 3 with pyarrow installed.

## 1. DEP-003: pyarrow floor raised to 17.0.0

- **Evidence.** `DEPENDENCY_ADVISORY_REPORT.md` lists PYSEC-2024-161 / CVE-2024-52338 for pyarrow below 17.0.0. Its applicability to Python was never established. D-058 asked for the conservative fix.
- **Code check.**
  - The readers (`ingestion/columnar.py`, `arrow_ipc.py`) only use APIs that are older than 14. The list is in the `grep` of `pa.` and `pq.` calls: `py_buffer`, `BufferReader`, `ParquetFile(read_dictionary=)`, `read_metadata`, `ipc.open_file`, `ipc.open_stream`, `MessageReader.open_stream`, `RecordBatch.from_arrays`, `Table.from_batches`, `types.*`, `compute`.
  - No test is gated on a pyarrow version.
- **Test.** On the minimum venv with pyarrow 17.0.0, the ingestion, columnar, parquet, feather and arrow tests are green: `R5_A/tests_both_stacks.out`.
- **Docs left to the integrator.** These files are outside R5-A ownership and still say 14.0.1: `README.md:76`, `docs/api-guide.md:16`, `docs/supported-environments.md:15,54`, `RELEASE_NOTES_0.1.0a1.md:75` (lightgbm 4.0.0). `test_dependency_contract.py` does not check them. Please update them.

## 2. DEP-002: lightgbm floor raised to 4.6.0, extra kept

Raising the floor is the smaller change. Removing the extra would mean touching code and CI outside R5-A, for no security gain:

- `aidatasetkit/models/registry.py` maps `xgboost`, `lightgbm` and `catboost` to the `boosting` extra, and a test checks that mapping against `pyproject.toml`.
- CI installs `dev,viz,boosting,parquet,excel` in the extras cells.
- README, supported-environments and the release notes all name the extra.

lightgbm 4.6.0 has wheels for cp311 on Windows, macOS and Linux. It resolves with numpy 1.26.4 and scipy 1.11.4: see the minimum lock and `lock_platform_coverage.out`.

xgboost 2.0.0 and catboost 1.2 have no advisory, in the audit scan or in the OSV re-scan below. Their floors are unchanged.

## 3. Hash-pinned constraints

- **What was produced.** `constraints/locks/minimum-py311.txt` (69 pins) and `reference-py312.txt` (73 pins). Each came from `uv pip compile pyproject.toml build.in --extra … -c constraints/… --python-version 3.X --universal --generate-hashes`, with uv 0.13.0. The exact command is in each file's header.
- **Platform coverage.**
  - `--universal` resolves once for every platform, using environment markers (colorama on Windows; secretstorage and cryptography on Linux).
  - Each pin carries the sha256 of every file PyPI publishes for that version.
  - `R5_A/lock_platform_coverage.py` checked this against the PyPI JSON digests: every file of every pin is hashed. Each pin has a hashed wheel for win_amd64, macOS arm64 and x86-64, and manylinux x86-64. That covers cp311 for the minimum lock, and cp312, cp313 and cp314 for the reference lock, which also serves the compatibility jobs. Result: 0 gaps (`lock_platform_coverage.out`).
- **Contents.** Both locks include `setuptools` and `wheel`, so the editable install can run with `--no-build-isolation`. The reference lock includes the quality tools.
- **Test.** `tests/unit/test_r5a_dependency_locks.py` checks three things:
  - every constraints pin is locked at the same version;
  - every locked requirement has a hash;
  - the build backend is locked.
- **Why CI was not switched.**
  - pip does not accept hashes in a `-c` constraints file.
  - `--require-hashes` needs every requirement hashed, including the build backend under build isolation.
  - That means a two-step install, and it was not run on Windows or macOS here.
  - The recommended CI change is below, for the integrator to apply and prove on the 16 cells.

## 4. Minimum stack: transitive re-scan

- **Method.** `R5_A/osv_scan.py` sends one OSV `querybatch` for every pin of each lock, with retries and a short timeout. It uses only the standard library: no throwaway venv was needed. The minimum stack was resolved for **py3.11**, which avoids the catboost 1.2 / py3.12 block that stopped the audit.
- **Scan time.** 2026-12-04T17:45Z.

| Lock | Packages | Flagged | Advisories |
|---|---|---|---|
| minimum-py311 | 69 | 2 | pytest 8.0.0: GHSA-6w46-j5rx-g56g / CVE-2025-71176, fixed 9.0.3 (DEP-001, dev only). pyarrow 17.0.0: GHSA-rgxp-2hwp-jwgg / CVE-2026-25087 / PYSEC-2026-113, range 15.0.0 to before 23.0.1 |
| reference-py312 | 73 | 1 | pytest 8.3.3 (DEP-001) |

**NEW-R5A-004.**
- **What the advisory says.**
  - CVE-2026-25087 is a use-after-free in Arrow C++. It only happens when reading an IPC *file* with pre-buffering enabled through `RecordBatchFileReader::PreBufferMetadata`.
  - The advisory states that this API "is not exposed in language bindings (Python …), so these bindings are not vulnerable".
  - pyarrow 14.0.1 was outside the range. So the DEP-003 raise moves the minimum floor into a range that the feeds flag but that does not apply to Python.
- **Options for the CTO.**
  - (a) Accept this with the advisory's own applicability statement. This is what is recorded now, in `SECURITY.md` and `limitations.md`.
  - (b) Raise the floor to 23.0.1. That needs a test of the minimum stack on pandas 2.1.4 and numpy 1.26.4, plus another wheel of about 40 MB. It was not done, because disk is under 2 GB.

No other transitive package of either stack is flagged. That includes certifi, requests, urllib3, cryptography, pillow, setuptools, plotly and graphviz.

## 5. xlsx sharedStrings and xls amplification

### Probes

- **Files.** All are generated by `R5_A/hostile.py`, `genxls*.py` and `gen3.py`. The xlsx files are minimal hand-written OOXML; the xls files come from xlwt.
- **Load.** Each file is loaded with `load_table(Path(...))` under default `IngestionLimits`.
- **Harness.** A child process with `RLIMIT_AS` = 1200 MiB runs the load and reports peak `ru_maxrss` (`R5_A/probe.py`, `table.sh`).
- **Columns.** Δ is the peak RSS minus the post-import baseline (about 100 MB). Raw rows are in `R5_A/probes.jsonl`. "Before" is 7fdb45f; "after" is this branch.

| File (size on disk) | Content | ref before | ref after | min before | min after |
|---|---|---|---|---|---|
| fanout_100.xlsx (8 KB) | 1 MB string × 100 refs (100 MB text) | loads, Δ194 | loads, Δ196 | loads, Δ9 | loads, Δ12 |
| fanout_300.xlsx (8 KB) | × 300 (300 MB text, within budget) | **raw ArrowMemoryError**, Δ317 | ResourceLimitError(memory), Δ317 | loads, Δ12 | loads, Δ11 |
| fanout_1k.xlsx (8 KB) | × 1,000 (1 GB) | **raw ArrowMemoryError**, Δ317 | DecodedSizeLimitError, Δ9 | loads, Δ12 | DecodedSizeLimitError, Δ10 |
| fanout_30k.xlsx (154 KB) | × 30,000 (30 GB) | **raw ArrowMemoryError**, Δ326; no cap means OOM | DecodedSizeLimitError, Δ12 | loads, Δ15 | DecodedSizeLimitError, Δ12 |
| table_2000000.xlsx (4.9 MB) | 2 M unique strings, 43 MB XML | loads, Δ288, 47 s | loads, Δ288, 61 s* | loads, Δ319, 68 s | loads, Δ320, 75 s* |
| table_6000000.xlsx (15 MB) | 6 M strings, 131 MB XML | MemoryError at cap (ResourceLimitError), Δ718, 81 s | (bounded by `max_cells`; see the tests) | – | – |
| laughs.xlsx (2 KB) | billion laughs in sharedStrings | Malformed (expat ParseError), Δ48 | Malformed ("declares a DTD"), Δ7 | Malformed, Δ49 | Malformed, Δ8 |
| far_cell.xls (5.6 KB) | header + one cell at (65535, 255) | CellLimitError, **Δ195** | CellLimitError, Δ17 | CellLimitError, Δ194 | CellLimitError, Δ18 |
| sst_fanout_20k.xls (724 KB) | 32,767-char string × 20,000 (655 MB) | **raw ArrowMemoryError**, Δ335 | DecodedSizeLimitError, Δ10 | loads, Δ10 | DecodedSizeLimitError, Δ9 |
| blanks_4000.xls (2.1 MB) | 1 M real blank cells (MULBLANK) | loads, Δ40 | loads, Δ39 | loads, Δ37 | loads, Δ39 |
| sst_table_1m.xls (8 MB) | 1 M unique SST strings | loads, Δ70 | loads, Δ70 | loads, Δ85 | loads, Δ85 |

\* The extra time is the shared-string pre-scan plus machine load: the load average was 8 to 13, and runs were sequential but shared the host with another agent. A sequential A/B on blanks_4000.xls measured 11.5/12.2 s before against 15.6/16.1 s after. That is partly the ragged-row padding, and the row build was then changed from a generator to a list (d24053b). The integrator's benchmark re-run on a quiet machine profile is the authoritative number.

table_6000000 was probed before the fix only. With the default `max_cells` (10 M), a 6 M-entry table is still accepted. The table bound limits it to what the cell budget allows, about 1.4 GB at 10 M entries, which is in `limitations.md`. It does not reduce the cost of tables under the cell limit.

### Guards added

1. **Cell-text budget** (`decoded.cell_text_budget` = archive budget = 8 × `max_source_bytes`; 512 MiB characters by default).
   - **Where:** `excel._rows` measures the text of every streamed row; `xls._materialize` does the same.
   - **Refusal:** `DecodedSizeLimitError`, `limit_name="max_decoded_bytes"`, with the budget and the observed count. `None` source limit = no budget.
   - **Rationale:** written inline, text sits inside the XML, which the archive budget already bounds. The new budget only binds when shared strings fan out.
   - **Applies on pandas 2 too,** so what is accepted does not depend on the pandas major. On pandas 2, `fanout_1k` and `fanout_30k` used to load at about Δ12 MB, as shared objects. They are now refused. This is a deliberate tightening, noted in `limitations.md`.
2. **Frame build memory.**
   - `excel._bounded_frame` wraps `MemoryError` and `ArrowMemoryError` (a `MemoryError` subclass) as `ResourceLimitError(limit_name="memory")`, for both readers.
   - Within the budget, pandas 3 can still need about twice the text (the buffer doubles), as fanout_300 shows.
3. **Shared string table pre-scan** (`excel._check_shared_strings`, before `openpyxl.load_workbook`).
   - **How the part is found:** the same way openpyxl finds it, through `Manifest.find(SHARED_STRINGS)` on `[Content_Types].xml`. Renaming the part does not escape the scan.
   - **How it is counted:** the member is inflated in 1 MiB chunks; `zipfile` stops at the declared size, which the archive budget has already accepted. Matches for `<(prefix:)?si[\s/>]` are counted with a 64-byte overlap; a tag is counted in the window where it first completes.
   - **Over the limit:** more than `max_cells` entries is a `CellLimitError`.
   - **DTD:** `<!DOCTYPE` or `<!ENTITY` makes the part `MalformedInputError`. OPC parts may not declare a DTD, and entities could hide entries from the count.
   - **Bug found and fixed:** a chunk-boundary bug in the first version of the counter was caught by the parametrized split-chunk test.
4. **xls ragged rows.**
   - `xlrd.open_workbook(..., ragged_rows=True)` stops xlrd from padding every row to the widest row before the shape check.
   - `_materialize` pads each row with `None` after the shape is accepted. That is the same value xlrd's padding produced (`XL_CELL_EMPTY` becomes `None`), so frames are unchanged. A test checks ragged rows on a hand-built sheet.

### Tests

`tests/unit/test_r5a_excel_amplification.py` has 19 tests. The fixtures are generated in the test; each file is a few KB, and the largest in-memory string is 1 MB.

- **Default limits, in a bounded child (`_bounded_child.run_bounded`):**
  - the audit-shape fan-out is refused with Δ < 64 MB and tracemalloc peak < 32 MB;
  - far_cell.xls is refused with Δ < 64 MB.
- **Budget edges:** a refusal value that is exact to the row, acceptance at the budget, no budget when `max_source_bytes=None`, and memory errors mapped to the library error.
- **Table count:** the limit and limit+1 cases, a namespace-prefixed table, a renamed part, chunk splits of 5, 7, 13 and 64 bytes, a DTD, and an ordinary openpyxl workbook that is not affected.
- **xls:** ragged padding values, and fan-out refused and accepted.

### Residual (documented in `docs/limitations.md` R5-A)

- openpyxl still holds an accepted table at about 7x its XML size.
- `.xls` is still not streamed:
  - the SST costs about 9x the file bytes;
  - real blank cells cost about 6x the file size before a cell-limit refusal.
- Entity expansion in worksheet parts relies on expat's amplification limits (expat 2.4.0 or later in every supported CPython; the probe saw expat 2.8.5 and 2.9.0).

## Gates

| Gate | Result |
|---|---|
| ruff `aidatasetkit tests scripts` | All checks passed (`R5_A/gates.out`) |
| `scripts/mypy_ratchet.py` | 0 errors, baseline 0 |
| `mypy --python-version 3.12` / `3.11` | Success, 173 files |
| Targeted tests, reference stack (py3.12, pandas 3.0.5, pyarrow 25.0.1, openpyxl 3.1.5) | 677 passed |
| Targeted tests, minimum stack (py3.11, pandas 2.1.4, **pyarrow 17.0.0**, openpyxl 3.1.0) | 676 passed, 2 skipped (viz extra absent; no SQLITE_DBCONFIG_DEFENSIVE on 3.11) |

The targeted selection is `-k "excel or xls or xlsx or ingestion or columnar or parquet or feather or arrow or r5a or dependency or limits"`. The full suite was not run here: memory is shared, and the integrator runs it on CI.

## Minimum venv change (`~/.cache/aidk-r1c-min`)

The venv held no pyarrow, openpyxl, xlrd or xlwt; it did not hold pyarrow 14.0.1 as the brief assumed. This command was run:

```
TMPDIR=~/.cache/r5a-tmp uv pip install --python ~/.cache/aidk-r1c-min/bin/python --no-cache \
  pyarrow==17.0.0 openpyxl==3.1.0 xlrd==2.0.2 xlwt==1.3.0 -c constraints/minimum.txt
```

It added et-xmlfile 2.0.0, openpyxl 3.1.0, pyarrow 17.0.0, xlrd 2.0.2 and xlwt 1.3.0, and nothing else changed. TMPDIR was moved because /tmp has a disk quota that failed the first attempt.

## Recommended CI changes (for the integrator; no CI file was touched)

1. Re-run all 16 cells. The minimum + extras cells now install pyarrow 17.0.0 and lightgbm 4.6.0, and the minimum.txt comment says they must pass again.
2. Add one hash-verified job per lock (ubuntu, windows, macos):
   ```
   python -m pip install --require-hashes --no-deps -r constraints/locks/minimum-py311.txt   # setup-python 3.11
   python -m pip install --no-deps --no-build-isolation -e .
   python -m pytest -q
   ```
   Use the reference lock on 3.12, 3.13 and 3.14. Once it is green on all three OSes, consider making it the install path of the existing cells.
3. Regenerate the locks with the header command whenever `constraints/*.txt` changes. `test_r5a_dependency_locks.py` fails if they drift.
4. Optional: a scheduled OSV scan of both locks (`R5_A/osv_scan.py`, standard library only).
5. DEP-001: raise pytest to 9.0.3 or later in both constraint sets, in a separate change, because it changes the test runner on every cell.

## Commits

See `git log 7fdb45f..r5a-candidate`. Final SHA: see the caller report.
