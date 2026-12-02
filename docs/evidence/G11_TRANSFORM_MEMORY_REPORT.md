# G11 Transform / Profiling / Memory Report (W2)

```text
DOCUMENT            = G11_TRANSFORM_MEMORY_REPORT
WAVE                = G11-W2
IDS                 = G11-04 profiling time, G11-06 memory usage, G11-07 chunking
RESIDUAL            = PERF-G3-001 (normalize_text / map_categories cost at 1M rows)
AUTHORITY           = CTO-029, CTO-030, CTO-030-A
CODE                = aidatasetkit/transform/chunked.py, aidatasetkit/profiling/chunked.py,
                      aidatasetkit/transform/cleaning.py (normalize_text)
DEFAULT_LIMITS      = UNCHANGED
```

<!-- RESULTS_HEADER -->

## G11-07 Chunking — what it is and what it is not

Two different things are called chunking in this library; the evidence keeps
them apart.

| | `apply_transform_chunked` (in-memory) | `profile_delimited_chunks` (file) |
|---|---|---|
| Input | a DataFrame already in memory | a CSV/TSV file on disk |
| Purpose | bound the *temporaries* of a row-local transform; deadline checks between chunks | profile a file **without loading it** |
| Memory | input and output are both held, as in the whole-frame path — **no reduction of the result's footprint is claimed** | bounded by the chunk size, not by the file size |
| Exactness | output identical to `apply_transform` (proved below) | statistics computed in two streaming passes |

### In-memory contract (`aidatasetkit/transform/chunked.py`)

* Only **row-local** operations are chunked: `normalize_text`, `select/drop/
  rename/reorder_columns`, `map_categories`, `drop_missing`, `fill_missing`
  with a constant, `replace_values`, `cast_columns` (except to `date`),
  `clean_numeric`, `parse_dates` (explicit format).
* Everything that looks at more than one row is **refused, not approximated**:
  sort, group/aggregate, pivot/unpivot, joins, duplicate removal, scaling fits,
  `fill_missing` mean/median/mode (a whole-column statistic) and ffill/bfill
  (carry across chunk boundaries), `cast_columns` to `date` (the parser infers
  one format from the values it sees).
* Limits are checked on the **whole** input before any chunk runs, so an
  oversized frame is refused before work starts.
* Metrics must be integer counts (summed); otherwise the whole frame is run in
  one pass. Warnings are kept once each, in order.
* If per-chunk type inference could make a chunk differ from the whole-frame
  result, the whole frame is transformed in one pass and the result says so:
  * chunks disagree on a column's dtype → `chunked_fallback:dtype:<column>`
    (pandas 3: an all-missing text chunk comes back `object`, the others
    `string`);
  * an `object` column is entirely missing in some chunks but not others, or
    chunks use different missing markers (`None`, `nan`, `pd.NA`, `NaT`) →
    `chunked_fallback:missing:<column>`. **Found and fixed in this wave
    (cb3db1a):** on pandas 2.1.4 (the minimum floor) an all-missing chunk came
    back with `nan` where the whole frame has `pd.NA`; the dtype agreed, so the
    earlier dtype check did not catch it. It failed the `normalize_text` and `map_categories` equivalence tests on the
    `minimum` CI cells only (CI run 46906636954); reproduced locally on Python
    3.11.18 / pandas 2.1.4 / numpy 1.26.4 before fixing.
* The first failing chunk raises the whole-frame exception type; no partial
  frame is returned. A deadline (`timeout_seconds`) is checked between chunks.

### Equivalence proof (tests)

`tests/unit/test_g11_chunking_equivalence.py` — **429 tests**:

* 17 chunkable operation configurations × 3 adversarial frames (nulls,
  duplicates, empty strings, Unicode, mixed types, high cardinality, an
  all-null region) × chunk sizes 1, 2, 3, 5, 7, 36, 37, 38 (one row up to more
  than the frame): frame values, dtypes, index, metrics, warnings and
  fingerprints must all be **identical** — exact comparison, no tolerance.
* every non-row-local operation is refused with a reason; invalid `chunk_rows`
  values are rejected; limits refuse before work; a failing chunk raises the
  whole-frame error; both fallback reasons are exercised directly.

Plus Cursor's `test_g11_chunking_timeout.py` (5) and
`test_g11_cto030_gates.py` gate E probes. All pass on Python 3.12 / pandas
3.0.5 and on Python 3.11 / pandas 2.1.4, and in every CI cell.

### File profiling (`aidatasetkit/profiling/chunked.py`)

Fixed in this wave: on any error in the middle of the file (including an
expired deadline) the CSV reader stayed open (`ResourceWarning`, and the file
stayed locked on Windows). Both passes now read through a `with` block, with a
deadline check between chunks; a test proves cleanup on expiry.

<!-- RESULTS -->

## PERF-G3-001 disposition

<!-- DISPOSITION -->
