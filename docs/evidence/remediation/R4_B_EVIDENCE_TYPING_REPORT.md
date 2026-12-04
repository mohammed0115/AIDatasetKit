# R4-B: evidence and visualization structural typing (mypy B5, ARCH-007, ARCH-011, NEW-R3A-001)

Branch `r4b-candidate`, cut from `a156ea4` (r3-candidate after R1–R3, CI 16/16).
Not pushed, merged or tagged. Synthetic data only. Schema versions unchanged
(audit 1.6, context 1.0, run-record 1.0).

Evidence lives in `docs/evidence/remediation/R4_B/`:
- `mypy_scope_before.txt`: mypy output for the in-scope files at `a156ea4`.
- `golden_committed_sha256_before.txt`, `golden_before.txt`, `golden_after.txt`:
  the example golden files' hashes and an in-memory regeneration before and after.
- `probes/golden_check.py`: the regeneration check.
- `probes/arch011_arch007_newr3a001.py` with `findings_before.out` (run on
  `git archive a156ea4`) and `findings_after.out`.
- `probes/new_r4b_001_multivariate_label_collision.py` with `new_r4b_001.out`.
- `targeted_tests_*.out`: test runs before and after, both stacks.

## Status per finding

| Finding | Status proposed | Tests (oracle) |
|---|---|---|
| mypy B5 | FIXED: 25 → 0 in scope; package 89 → 64 | ratchet; `test_r4b_evidence_typing.py` `test_b5_*` (`pd.crosstab`, boolean mask, `to_dict` construction) |
| ARCH-011 (P3) | FIXED | `test_arch011_*` (count of distinct key texts) |
| ARCH-007 (P3) | FIXED for transform/trends (see residual on the old path) | `test_arch007_*` (AST import scan; `sys.modules` of a fresh interpreter) |
| NEW-R3A-001 (P3) | FIXED | `test_new_r3a_001_*` (newline count of the same page with clean names; CLI filter set) |
| ARCH-010 (P3) | NOT CHANGED in R4-B files (listed below) | — |
| NEW-R4B-001 (P2, new) | OPEN, outside R4-B ownership (statistics) | probe only |

## mypy batch B5

Errors per file (`python scripts/mypy_ratchet.py`, reference stack; the brief's
"preparation.py 11 / types.py 10" counted note lines, the baseline listed these):

| File | Before | After | Change |
|---|---:|---:|---|
| `evidence/builder.py` | 7 | 0 | `IngestionEvidence` built field by field from `LoadMetadata` (enum `.value`, same values `to_dict` writes) instead of `**to_dict()`; `_redact_detail` uses typed locals and a new `_represent` (the non-`None` half of `_dominant`) |
| `evidence/types.py` | 3 | 0 | endpoint and spacing comparisons narrow both operands (`... and maximum is not None`); the preceding both-or-neither checks make this equivalent |
| `transform/lineage.py` | 2 | 0 | separate `joined` / `transformed` locals instead of one `result` reused for two types |
| `visualization/candidates.py` | 4 | 0 | `evidence` annotated `dict[str, str \| int \| float \| bool \| None]`; the spread branch narrows `summary` (`has_spread` already implied it) |
| `visualization/preparation.py` | 8 | 0 | `_prepare_line` / `_prepare_time_series` moved into `ChartPreparer` (monkey-patch and its two `# type: ignore[method-assign]` removed); grouped box selects the value column once and masks it; grouped bar checks the groupby key is a tuple before unpacking |
| `visualization/redundancy.py` | 1 | 0 | `seen_identities` annotated with the real `ChartSpec.identity()` type |
| `visualization/service.py` | 0 (+1 `annotation-unchecked` note) | 0 | `_merge_warnings` annotated, so its body is checked |
| **package** | **89** | **64** | baseline regenerated with `--update` |

No new `# type: ignore` (two removed), no `cast`, no `Any` widening, no config change.

## Golden files: byte-identical

- Committed files unchanged (`git diff a156ea4 -- examples/` is empty).
- `probes/golden_check.py` rebuilds the example artifact in memory and compares
  bytes. Before and after are identical on both stacks (`golden_before.txt` ==
  `golden_after.txt`): `expected_audit_semantic.json` (pandas 3) and
  `expected_audit_semantic.pandas2.json` (pandas 2) and `lineage.json` match the
  committed bytes; `audit.json` and `report.html` embed the environment so they
  differ from the committed illustration both before and after, with the same
  sha256 before and after (043e42e8…, ad9c0d4b…).
- `render_report(committed audit.json)` equals the committed `report.html` byte
  for byte on both stacks after the change.
- Semantic fingerprints unchanged: 1106373f… (pandas 3), 43e4d071… (pandas 2).
- Golden/fingerprint/evidence tests green before and after (below).

## ARCH-011: colliding keys are refused

`canonical` (and so `canonical_json`) and both mapping walks of
`build_analytical_context` (`_redact_mapping`, `scrub_evidence`) now pass each key
through `text_key(key, seen, path=...)`, which raises `SerializationError` (an
`EvidenceError`) when `str(key)` was already used by another key. Before:
`{1: 'a', '1': 'b'}` became `{'1': 'b'}` in both places (`findings_before.out`).
A frame whose columns are `0` and `"0"` still audits, renders and builds a
context, and the visualization advisor still plans charts (checked by probe).

## ARCH-007: the fingerprint lives below transform/trends

- `evidence/serialization.py` → `core/serialization.py` and
  `evidence/fingerprint.py` → `core/fingerprint.py` (`git mv`; the only code
  change in them is the import of `core.serialization` and a paragraph of
  docstring).
- `aidatasetkit.evidence.fingerprint` is now a shim that registers the core module
  under its old name (`sys.modules[__name__] = core module`): the two names are
  the same module object, so `evidence.fingerprint._CHUNK_ROWS` set by the
  existing chunking test still reaches the implementation.
  `aidatasetkit.evidence.serialization` re-exports every public name.
- All 12 import statements of `aidatasetkit.evidence` in `transform/**` and
  `trends/**` at `a156ea4` (12 files; the audit counted 13 at its revision) now import
  `aidatasetkit.core.fingerprint`. Only import lines changed there, plus one
  import moved within its block in `transform/chunked.py` for the CI isort step.
- Packages loaded (fresh interpreter): `core.fingerprint` → `core` only;
  `transform` → `contracts, core, statistics, transform` (was also `evidence,
  ingestion, profiling`); `trends` likewise.
- `test_architecture_boundaries.py` passes (core is layer 0).

## NEW-R3A-001: report.html control characters

`report._e`, through which every data value reaches the page, first replaces C0
controls (tab and newline included), DEL, C1 controls and bidi
embeddings/overrides/isolates (U+202A–E, U+2066–9) with visible `\xNN` /
`\uNNNN`, then HTML-escapes. The set is the CLI's `_UNSAFE_TERMINAL` (a test keeps
them equal and checks each character renders the same as `_terminal_safe`).
Arabic text and LRM/RLM are untouched. The artifact JSON still holds the raw
name. Probe: raw ESC in the page 1 → 0.

## ARCH-010 (functions ≥ 120 lines) in R4-B files

Only one: `evidence/context_builder.py::build_analytical_context` (246 lines).
Not refactored: it is the central context assembly (redaction, budget, truth
classes) and splitting it is not low-risk within this wave. Listed for R4-C/later.

## New defect

**NEW-R4B-001 (P2, statistics, not release-blocking).** `multivariate_summary`
on a frame with columns `0` and `"0"` reports corr = 1.0 between them and `None`
against a third column; numpy gives −0.1159 and 0.0, and the same frame with
labels `a`/`b` is correct. Silent wrong numbers, but only for frames with labels
that collide as text. Repro: `probes/new_r4b_001_multivariate_label_collision.py`.
Owner: statistics (outside R4-B).

## Tests

Targeted set (`R4_B/targeted_test_files.txt`, 40 files: evidence, golden,
fingerprint, serialization, visualization, dashboard, context, report,
publication, schema/example contracts, architecture boundaries, transform,
trends, join, and the new `test_r4b_evidence_typing.py`, 33 tests).

| Run | Result |
|---|---|
| Before, `a156ea4` (git archive), reference py3.12 / pandas 3.0.5 | 1753 passed, 1 skipped, 7 failed. All 7 read docs files (`docs/privacy.md`, `docs/getting-started.md`, `RELEASE_NOTES_0.1.0a1.md`) left out of the partial export; not product failures |
| After, reference py3.12 / pandas 3.0.5 | **1795 passed, 1 skipped** |
| After, minimum py3.11 / pandas 2.1.4 | **1765 passed, 8 skipped** (extras not installed there) |
| New tests on the old code (`a156ea4`) | 19 of 33 fail: every ARCH-011, ARCH-007 and NEW-R3A-001 test. The 14 that pass are the B5 behaviour checks, which assert unchanged behaviour and must pass on both |

Gates: `ruff check aidatasetkit tests scripts` clean; CI's I001 file list clean;
`scripts/mypy_ratchet.py` passes at 64 (was 89). mypy is not installed on the
minimum stack (CI runs the ratchet on 3.12 only). The integrator runs the full suite.

Commits (on `a156ea4`), each importable on its own:
`1f6fb42` visualization B5, `f9cfe72` ARCH-011 + ARCH-007, `a586af8` evidence B5,
`90fea1a` NEW-R3A-001, `3f8c0bf` tests, `aa177da` ratchet baseline, then docs.

## Residuals

- Importing `aidatasetkit.evidence.fingerprint` still runs `evidence/__init__` and
  loads six packages; lower layers should use `aidatasetkit.core.fingerprint`. A
  lazy `evidence/__init__` would remove that and was not attempted (wider change).
- `profiling/chunked.py` keeps its own copies of `digest_of`/`label_token` (it
  avoided the evidence import); it could now import `core.fingerprint` (R4-C).
- `tests/integration/test_architecture_boundaries.py` could add
  `("transform", "evidence")` and `("trends", "evidence")` to `FORBIDDEN_PAIRS`
  (ARCH-008, R4-C). The R4-B AST test covers it meanwhile.
- `builder._lineage_evidence` keys fitted lineage by `str(feature)`; features `0`
  and `"0"` would share outputs. Not reached by any probe; noted, not changed.
- `scripts/mypy_baseline.txt` will conflict with R4-A/R4-C at merge; regenerate.
- New modules in `aidatasetkit/core/` (ownership R4-C) are additions only;
  `core/__init__.py` is unchanged.
