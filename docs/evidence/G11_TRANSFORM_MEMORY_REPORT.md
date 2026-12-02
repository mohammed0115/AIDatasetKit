# G11 Transform / Profiling / Memory Report (W2)

```text
DOCUMENT = G11_TRANSFORM_MEMORY_REPORT
WAVE     = G11-W2
IDS      = G11-04, G11-07, G11-06 evidence
RESIDUAL = PERF-G3-001
```

## Changes

- `normalize_text` avoids per-row index list materialization for metrics; prefers
  C-backed `infer_dtype` before Python type scans (PERF-G3 follow-through).
- `apply_transform_chunked` for row-partitionable ops with documented contract
  and equivalence tests (`tests/unit/test_g11_chunking_timeout.py`).
- Peak RSS + tracemalloc recorded by the W1 harness for profile/transform cases.

## Chunking scope

Supported: normalize_text, select/drop/rename/reorder columns, map_categories,
drop/fill missing, replace_values, cast, clean_numeric, parse_dates.

Not chunkable here: sort, group_aggregate, pivot/unpivot, joins, scale fit.

## PERF-G3-001 disposition

**MITIGATED** with verified operating boundaries: relative wall-clock guard vs
pandas `Series.str` (`test_normalize_text_relative_to_pandas_str`); metrics path
no longer builds per-row index sets. Large-scale cleaning remains measured in the
benchmark suite; no invented SLA.
