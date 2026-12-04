# R3-A remediation report: CLI, exports and visualization API

Branch `r3a-candidate`, cut from `8741f0b` (r2-candidate after R1, R2 and the
independent-review fixes). Not pushed, merged, tagged or published.
Scope: ARCH-001, SEC-009, SEC-010, P13-F03, ARCH-002 (CLI mapping only), plus
the CTO-039 additions. Evidence: `docs/evidence/remediation/R3_A/`.

Stacks: reference `~/.venvs/aidk-r1` (py3.12, pandas 3.0.5); minimum
`~/.cache/aidk-r1c-min` (py3.11, pandas 2.1.4, numpy 1.26.4, scipy 1.11.4; no
openpyxl, so the xlsx test skips there).

## ARCH-001 (P2, release blocker): CLI `transform` dead — FIXED

- **Root cause.** `cli/main.py:_transform` passed the `LoadedTable` returned by
  `load_table(path)` to `TransformPipeline.run`, which requires a `DataFrame`.
  Every recipe exited 1 with `ValidationError: TransformPipeline.run requires a
  DataFrame.`
- **Fix.** `TransformPipeline().run(load_table(path, limits=...).frame, ...)`.
  CTO-039 additions: `transform` takes the same ingestion limit flags as `audit`
  (`--max-rows`, `--max-cells`, ...); output CSV and lineage JSON are written to
  `mkstemp` files beside their targets and `os.replace`d only when both exist,
  staged files are always removed (no partial output; an earlier good pair
  survives a failed run); an output/lineage path equal to the input or recipe is
  refused (`ConfigurationError`). New `aidatasetkit/cli/__main__.py` so
  `python -m aidatasetkit.cli` is a real console entry point (the old
  `python -m aidatasetkit.cli.main` path prints a runpy `RuntimeWarning` because
  `cli/__init__` imports `main`).
- **Behaviour change.** The command works; lineage JSON gains
  `output_text_policy`.
- **Tests** (`tests/integration/test_r3a_cli_transform.py`, real subprocess via
  `python -m aidatasetkit.cli` plus `main()` calls). Oracle: hand-counted rows of
  a literal 5-row CSV read back with stdlib `csv`; lineage read with `json`
  (step ids, statuses, `input_row_counts`, output row/column counts).
  Workflows covered (CTO-039 item 1): valid recipe; two- and multi-operation
  recipes; filter with `--lineage-out`; invalid recipe (bad JSON, non-UTF-8,
  wrong shape, unknown op, bad filter op); missing input file (path named);
  invalid column (`drop_columns` missing, a second op referring to a dropped
  column); failed cast; resource-limit refusal (`--max-rows 2` → `RowLimitError`);
  each asserts rc, exactly one `error:` line, no traceback, no cell value from
  the input in stdout/stderr, and no output/lineage/`.partial` file left.
- **Before/after.** Frozen probe `p_cli_transform.py` (copied to a scratch dir,
  run with `R2_B/probes/run_probe.py`): before `drop_columns rc 1 ...
  ValidationError: TransformPipeline.run requires a DataFrame.`; after
  `drop_columns rc 0 stdout wrote .../o.csv`, `rename rc 0`.
  Files: `R3_A/probes/p_cli_transform.{before,after}.out`.

## ARCH-002 (P2), CLI mapping part — FIXED for the CLI (library part is R3-B)

- **Root cause.** `main()` mapped `AIDatasetKitError` and `FileNotFoundError`;
  everything else became `InternalError: An unexpected internal error occurred.`
  That included user mistakes (`json.JSONDecodeError`, `UnicodeDecodeError` from
  the recipe) and OS errors, and the transform's `FileNotFoundError(path)` set no
  `filename`, so the message read `File not found: None`.
- **Fix.** Documented mapping in `main()`'s docstring, all exit 1 (the
  documented "could not run" code; 2/3 stay policy outcomes), one stderr line:
  library error → `error: <Type>: <message>`; missing file → `error: File not
  found: <path>`; other `OSError` → `error: <OSErrorType>: <reason>: <path>`;
  anything else → `error: InternalError: ... (cause: <Type>) Re-run with --debug
  for the full traceback.` The cause's type is kept, its text is not (a builtin
  message can quote a cell value); `--debug` re-raises with the cause chained.
  Bad recipe JSON/encoding → `ConfigurationError` with line/column only.
  No `raise ValueError/TypeError` exists in `cli/**` or `visualization/**`
  (checked by grep), so no conversion was needed in owned files.
- **Tests.** Parametrised one-line mapping test; `test_arch002_os_error_names_its_type_not_internal`;
  `test_arch002_cli_unexpected_error_has_no_traceback` (patched `_transform`
  raising `RuntimeError('secret-internal-detail')`: no traceback, secret absent,
  `(cause: RuntimeError)` present; with `--debug` the traceback and secret are
  shown); missing input names its path.

## SEC-009 (P3): CLI output leaks terminal controls — FIXED

- **Root cause.** `_print_summary` (and every error print) wrote data-derived
  text (column names inside finding messages, dataset name, paths) raw; a column
  named `ESC]0;PWNED-TITLE BEL ESC[31m` retitled and recoloured the terminal.
- **Fix.** `_terminal_safe()` + `_say()`; every `print` in `cli/main.py`
  (summary, errors, usage errors from `_Parser.error`, transform `wrote` lines)
  goes through it. Escaped: all C0 (incl. tab, CR, LF — a newline cannot forge
  a summary line), DEL, all C1 (incl. 0x9b CSI), bidi embeddings/overrides/
  isolates U+202A–U+202E, U+2066–U+2069. RTL text and LRM/RLM unchanged.
- **Tests** (`tests/unit/test_r3a_cli_terminal_and_api.py`): table of hand-written
  escape expectations; real-subprocess audit with an evil column name — raw
  ESC/BEL/CSI/U+202E counted in stdout and stderr = 0, escaped name present, no
  forged line; error-line and usage-error variants.
- **Before/after.** Frozen probe `t10_cli_ctrl.py` uses `python -I`, which
  ignores `PYTHONPATH` and imports whatever tree is installed in the venv (here
  `AIDatasetKit-r1`), so it was re-run as `t10_cli_ctrl_noI.py` (only `-I`
  dropped, env inherited): before (baseline tree) `ESC bytes in stdout: 2 | BEL:
  1`; after `ESC: 0 | BEL: 0`. `report.html` still has 4 inert ESC bytes
  (HTML-escaped, not executable) — renderer is in `evidence/**`, outside R3-A;
  see NEW-R3A-001.

## SEC-010 (P2): formula injection in exports — FIXED

- **Root cause.** `export_csv`/`export_excel` and the transform output wrote text
  verbatim: openpyxl stores a `str` starting with `=` as a formula (`data_type
  'f'`), and CSV kept `=`, `+`, `@`, `-` payloads; `ExportResult.limitations`
  was empty.
- **Fix / policy** (module docstring of `visualization/exports.py`,
  `docs/limitations.md` "CLI and exports (R3-A)"). Risky text cell = a `str`
  (data or header) starting with `= + - @`, tab, CR, LF or full-width
  `＝ ＋ － ＠`, unless it is exactly a plain ASCII decimal number. CSV: leading
  apostrophe. XLSX: every text cell written as a string cell verbatim (`'f'`
  cells flipped to `'s'` in the openpyxl worksheet before save; a DataFrame never
  holds real formulas). Non-`str` values (ints, floats incl. negatives, bools,
  datetimes, `None`) untouched. Policy and count in `limitations`; opt-out
  `neutralize_formulas=False` / `--no-formula-neutralization`, itself recorded.
  The caller's frame is never modified.
- **Tests** (`tests/unit/test_r3a_exports.py`): stdlib-`csv` read-back against a
  hand-written expected column (10 risky cells counted by hand), negative ints
  and floats byte-for-byte, mixed object column, headers, categorical and
  `string` dtypes, opt-out, helper contract; openpyxl read-back: every text cell
  `data_type 's'` with the original value, no `'f'` anywhere, negatives `'n'`.
  CLI part in the integration file (header + 3 cells escaped, negatives intact,
  lineage policy count 4).
- **Before/after.** Frozen probe `t08_export_multivalue.py`: before `xlsx A2
  data_type= f`, CSV `=HYPERLINK(...)`, `+cmd|...`, `@SUM` unchanged, limitations
  `() ()`; after A2 `data_type= s` (verbatim), CSV `'=HYPERLINK`, `'+cmd`,
  `'@SUM`, limitations state the policy and count 4.

## P13-F03 (P3): visualization public API — FIXED

- **Root cause.** `visualization/__init__.py` exported only the advisor/service
  types; dashboard and export functions were reachable only via submodules.
- **Fix.** Re-exported `build_dashboard`, `export_dashboard_json`,
  `panel_from_{temporal,financial,comparison,frequencies}`, `Dashboard`,
  `DashboardLimits`, `DashboardPanel`, `DASHBOARD_SCHEMA_VERSION`,
  `LABEL_POLICIES`, `ExportResult`, `export_csv`, `export_excel`,
  `export_pdf_report`, `write_markdown_report` and the new SEC-010 helpers.
- **Tests.** Literal list of documented names → present in `__all__` and
  identical (`is`) to the home-module objects; every `__all__` name resolves,
  no duplicates, `from aidatasetkit.visualization import *` works; a child
  process confirms importing the package still loads no matplotlib.

## CTO-039 items

1. End-to-end CLI workflows via real subprocess `python -m aidatasetkit.cli`:
   done (see ARCH-001 tests). The integrator's wheel/clean-install smoke test is
   still to run.
2. Terminal control neutralisation for everything the CLI prints: done (SEC-009).
   Bounded writes: transform output staged + atomic replace, ingestion limits
   applied to transform input.
3. Error mapping keeps type (and cause type), cause available with `--debug`,
   no values leaked: done (ARCH-002).
4. Every `visualization.__all__` name resolves; documented names exported: done.

## Baseline vs candidate

New tests run against the baseline tree (`git archive 8741f0b aidatasetkit` +
only `cli/__main__.py`, so the subprocess entry resolves):
`R3_A/baseline_tests.out` — 28 failed, 1 collection error (exports module lacks
the policy API), 7 passed. The 7 baseline-passing tests are regression guards
whose behaviour was already correct (`{"ops": []}` and bad filter op recipes
fail cleanly; usage-error and target-error lines were already escaped via
`repr`; `__all__` resolved and no matplotlib import before the additions).

Candidate: see "Gates".

## New findings

- **NEW-R3A-001 (P3 proposal, not fixed — outside ownership).** `report.html`
  produced by `evidence` rendering is HTML-escaped but keeps raw control bytes
  from column names (4 ESC bytes in the t10 probe). Inert in a browser, but
  visible if the file is `cat`ed to a terminal. Repro: `t10_cli_ctrl_noI.py`.
  Fix belongs to `evidence/**` (strip or `&#x1b;`-encode C0/C1 in the renderer).
- **NEW-R3A-002 (P4/P3 proposal, not fixed — `ingestion/**`).** With delimiter
  auto-detection, a CSV with a stray quote inside an unquoted field (row
  `2,10,=HYPERLINK("a","c")` under header `id,amount,note`) is refused with
  "records with different numbers of fields under every supported delimiter
  (under ',': between 3 and 3 fields)". The refusal is right but the range
  "3 and 3" contradicts the stated reason; with `delimiter=','` the same file
  gives the accurate "malformed quoting near line 3". Diagnostic only.
- **Frozen-probe caveat.** `docs/audit/independent/evidence/security/t10_cli_ctrl.py`
  runs the child with `python -I`, so it measures the venv-installed tree, not
  the tree under test. Anyone re-running frozen probes should use the `_noI`
  variant (saved under `R3_A/probes/`).

No new P0 or release-blocking defect found.

## Gates

- `ruff check aidatasetkit tests`: All checks passed (`R3_A/ruff.out`).
- `scripts/mypy_ratchet.py`: 89 errors, baseline 89 — not grown (one transient
  new `isetitem` arg-type error was fixed before commit; baseline file
  unchanged) (`R3_A/mypy_ratchet.out`).
- New R3-A tests: 43 (20 integration, 23 unit; parametrised cases counted).
  Reference stack: all pass. Minimum stack: all pass except the xlsx test,
  which skips (no openpyxl there).
- Targeted regression run (R3-A files + CLI ingestion/audit/schema-contract,
  d028, api-guide, g10 error-contract and security gates, g12 dashboard, r1b
  privacy, packaging, chunked profiling, ingestion limits, all visualization
  tests): `R3_A/targeted_tests_both_stacks.out`. That first run found one real
  regression — `test_visualization_service.py::TestNoDuplicatedAnalysis`
  forbids `is_datetime64` in the visualization package and the first
  `_text_columns` used `is_datetime64_any_dtype`. It was rewritten to select
  object/string/categorical columns only, and the rerun
  (`R3_A/rerun_after_fix_both_stacks.out`) is green: reference 105 passed;
  minimum 103 passed, 2 skipped. Final reference run otherwise 634 passed.
- `tests/unit/test_packaging.py::test_it_is_the_alpha_we_are_releasing` fails
  on the minimum stack only, and also on the baseline tree, because that venv
  has no installed distribution metadata for the tree (`__version__ ==
  "0.0.0+unknown"`). This is environmental and not caused by R3-A.
- The full suite was not run (by instruction); the integrator runs it.

## Commits and files

- `c73892f` fix(cli)/fix(visualization): code.
- `d4995db` test(r3a): tests.
- The docs/evidence commit follows; its SHA is the branch head.

Files changed: `aidatasetkit/cli/main.py`, `aidatasetkit/cli/__main__.py` (new),
`aidatasetkit/visualization/exports.py`, `aidatasetkit/visualization/__init__.py`,
`tests/integration/test_r3a_cli_transform.py`, `tests/unit/test_r3a_exports.py`,
`tests/unit/test_r3a_cli_terminal_and_api.py`, `docs/limitations.md` (new
subsection only), `CHANGELOG.md` (new R3-A subsection only),
`docs/evidence/remediation/R3_A/**`, this report.

## For the integrator (outside R3-A ownership)

- Registers (`docs/cto/`): ARCH-001, SEC-009, SEC-010, P13-F03 → FIXED (R3-A);
  ARCH-002 → CLI part fixed, library part with R3-B. Add NEW-R3A-001/002.
- After merging R3-B: if `ValidationError` becomes a `ValueError` subclass, the
  CLI is unaffected (it catches `AIDatasetKitError` before the generic handler).
- Wheel smoke test: `python -m aidatasetkit.cli transform ...` and the
  `aidatasetkit` script both use `aidatasetkit.cli.main:main`.
