# Security

## Reporting

This is an unreleased alpha (`0.1.0a1`): not published to PyPI, TestPyPI or as a GitHub release, and no version is tagged, with no production users. If you find a security issue,
open an issue describing it, or contact the maintainer privately if you believe
disclosure would put someone's data at risk.

## What this software does with your data

AIDatasetKit reads a DataFrame, records, or a data file you point it at (CSV,
TSV, JSON, JSONL, YAML, XML, Parquet, Feather, Excel, SQLite), computes
statistics from it in memory, and writes artifacts to a directory you choose. It
makes **no network requests**, sends no telemetry, and writes nothing outside the
output directory: a `runs/` or `.staging/` entry, or any file of a published
run, that is a symbolic link or not a regular file is refused rather than
followed (SEC-011, SEC-012). These checks are path-based; a process that can
write into the output directory while a run is being published can race them,
so the output directory should be writable only by its owner. The output
directory itself may be a link of your choosing.

The generated `report.html` is a standalone page with inlined CSS and no scripts,
no external stylesheets, and no remote images. Opening it makes no network
requests.

## Data in artifacts

By default an audit artifact contains no raw cell values — see
[docs/privacy.md](docs/privacy.md) for exactly what it does and does not contain,
including the cases where a real value can still appear (numeric minima and
maxima, one-hot category names, target class labels).

`--include-values` deliberately puts data into the artifact. Use it only on data
you are willing to share as widely as the artifact will travel.

## Hashes

The digests in an artifact are **identifiers, not encryption**. A SHA-256 of a
value from a small or guessable domain — a boolean, a country code, a category
from a known list — can be reversed by trying candidates. Do not treat a digest
as a way of hiding a value.

## Untrusted input

The CSV parser is pandas'. A malicious CSV can exhaust memory, and column names
from an untrusted file are carried into the artifact and the HTML report. Report
output is HTML-escaped, so a column named `<script>alert(1)</script>` renders as
text rather than executing — but treat any artifact built from untrusted input as
untrusted content.

## Model files (Gen II W4)

`save_model` writes models with skops (`aidatasetkit[persistence]`), never with
pickle or joblib, and the package-wide deny-list keeps refusing pickle, joblib
and similar loaders in library code. `load_model` treats a model directory as
untrusted input:

- file names in `manifest.json` must be plain names inside the directory;
  `..`, separators, absolute paths and symbolic links are refused;
- the SHA-256 of `model.skops` is checked before anything is deserialised, and
  the bytes that were hashed are the bytes that are loaded; pass
  `expected_sha256=` with a hash kept elsewhere, because a hash stored next to
  the file only detects accidental or partial change;
- every type skops would construct must be on the library's explicit default
  list or named by the caller in `trusted=[...]`; `trusted=True` is not offered.

A model manifest contains numeric minima and maxima and category names from the
training data (see [docs/limitations.md](docs/limitations.md#model-lifecycle-gen-ii-w4)).
Load model files only from sources you trust, as you would run their code.

## Training checkpoints (Gen II W7)

The deep-learning extra (`aidatasetkit[deep]`) writes training checkpoints with
`torch.save` and reads them only with `torch.load(weights_only=True)`, PyTorch's
restricted unpickler for tensors and plain containers. The package-wide scan
still refuses every other spelling of `torch.load`. A checkpoint is refused
unless its format tag and its fingerprint (rows and parameters of the run)
match. The restricted reader has had bypasses (GHSA-53q9-r3pm-6pq6,
GHSA-63cw-57p8-fm3p), fixed before the `torch>=2.13.0` floor; treat a
checkpoint you did not write yourself as untrusted code. Fitted MLPs are saved
with `save_model` (skops, NumPy weights), never through a checkpoint.

## Dependencies and operator notes (R5-A)

- Optional extras have security floors, not only tested floors: `pyarrow>=17.0.0`
  (`parquet`; CVE-2024-52338), `lightgbm>=4.6.0` (`boosting`, reserved;
  PYSEC-2024-231) and `skops>=0.13.0` (`persistence`; GHSA-m7f4-hrc6-fwg3,
  GHSA-4v6w-xpmh-gfgp, GHSA-378x-6p4f-8jgm, GHSA-q49c-6v6g-wgq3; checked on OSV 2026-12-09), and `torch>=2.13.0` (`deep`; the newest OSV fixes are GHSA-63cw-57p8-fm3p in 2.10.0, GHSA-vgrw-7cvw-pwgx in 2.9.1 and GHSA-rrmf-rvhw-rf47 in 2.13.0; checked 2026-12-09). Advisory feeds also list pyarrow 15.0.0 through 23.0.0 under
  CVE-2026-25087; the advisory states the affected IPC pre-buffering path is
  not exposed in the Python bindings. Install a current pyarrow anyway when
  reading untrusted Parquet or Feather files.
- `constraints/locks/` holds hash-pinned locks of the minimum and reference
  stacks for `pip install --require-hashes`.
- Spreadsheet limits bound what is held, not process memory: `.xlsx` shared
  strings and `.xls` workbooks are parsed by openpyxl and xlrd in memory (see
  `docs/limitations.md`, R5-A). For untrusted spreadsheets, lower
  `max_source_bytes` or run the load under an OS memory limit.

## No compliance claims

This project holds no certification and makes no claim of compliance with any
regulatory framework.
