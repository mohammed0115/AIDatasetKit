# G12-W1 Report — Structured Records and Multi-Value Data

```text
DIRECTIVE              = CTO-033 §9 / CTO-034 §6
WAVE                   = G12-W1
STARTING_SHA           = df0d43731989054fcbd3baa23d12fdb1caa1590d (G11 documentation seal on main)
CANDIDATE_BRANCH       = g12-functional-closure (unified G12 candidate; SHA in G12_INTEGRATION_CLOSURE_REPORT.md)
CAPABILITY_IDS         = G12-01, G12-04, G12-07
STATUS                 = IMPLEMENTED_UNCERTIFIED (no promotion before G12 merge authorization + main CI)
GATE                   = PASS (internal acceptance)
```

## Implementation summary

| Gap (matrix) | Resolution | Location |
|---|---|---|
| G12-01/07 "Needs records adapter" | `flatten_records`: nested mappings → dotted columns, one output record per input record (grain preserved); lists of scalars kept as one list cell or encoded losslessly with `list_join`; lists of mappings refused (different grain). | `aidatasetkit/ingestion/structured.py` |
| G12-04 "no multi-valued text handling" | `split_multi_value` (explode with provenance) and `multi_value_frequencies` (overall or grouped occurrences, rows, row share). | `aidatasetkit/transform/multivalue.py` |
| Facade | `flatten_records`, `split_multi_value`, `multi_value_frequencies` — pure delegates. | `aidatasetkit/facade/facade.py` |

Reused engines: `ingestion.load_table` (records source, G1-W9), `transform.parse_dates_operation`, `transform.group_aggregate_operation` (G3), `profiling.DataProfiler` (G2). No second loader, profiler or aggregation engine.

## Multi-value policy (all explicit)

| Concern | Behaviour |
|---|---|
| Tokenization | Literal delimiters only (no regex, no ReDoS surface); several delimiters allowed. |
| Explode semantics | One row per value: `source_row`, `source_index`, optional id column, `position`, `value`. |
| Missing values | `None`/`NaN`/`pd.NA` cells → `missing_rows`; present cell with no values → `rows_without_values`. |
| Empty pieces | Dropped and counted (`empty_values_dropped`) by default. |
| Duplicates | First occurrence kept per cell by default; removals counted. `dedupe_within_row=False` counts occurrences separately. |
| Unicode / Arabic | NFC by default (composed and decomposed forms merge); Arabic comma `،` usable as delimiter; Arabic text tested. |
| Case | Case-sensitive by default and disclosed as a limitation; `casefold=True` merges case variants. |
| Stable ordering | Values keep cell order; frequencies sort by group, rows desc, value — independent of input row order (tested on reversed input). |
| Non-text | Refused (`ValidationError`), never coerced. Lists/tuples of text accepted as already split. |
| Resource limits | `max_rows`, `max_values_per_cell`, `max_total_values`, `max_cell_length` → `TransformResourceLimitError` (a `LibraryResourceLimitError`). |
| Privacy | `summary()` / `to_dict()` carry counts and policy only, no values. |
| Immutability | Inputs compared before/after (`assert_frame_equal`, deep-copied records). |
| Semantics | No stemming, synonyms or NLP; "ML" ≠ "Machine Learning" (stated limitation). |

## Tests (expected values counted by hand)

| File | Tests | Covers |
|---|---|---|
| `tests/unit/test_g12_w1_multivalue.py` | 21 | exact explode + provenance, casefold, grouped frequencies, missing group, duplicates, Arabic/NFC, ordering, missing variants, `string` dtype, refusals, literal delimiter, limits, privacy |
| `tests/unit/test_g12_w1_structured_records.py` | 16 | exact flattening, opportunity pipeline (flatten → load → profile → parse dates → group aggregate → skill frequencies), list cells, profiles via facade, refusals, limits, generator input |

## Gates

| Gate | Result |
|---|---|
| Scientific correctness | PASS — counts and means checked against hand calculation (e.g. Data/open mean min-years 2.5; SQL row share 3/4). |
| Security | PASS — no regex/eval; literal split; bounded loops; lists of mappings refused. |
| Privacy | PASS — summaries value-free; undeclared fields never leave the caller. |
| Performance | PASS — bounded by limits; benchmark case `multi_value_frequencies` (see W4/G12-14). |
| Compatibility | PASS — pure Python/pandas; no new dependency; audit schema 1.6 unchanged. |
| Architecture | PASS — `test_architecture_boundaries.py` green; facade delegates only. |
| Typing | PASS — mypy ratchet 112/31 (no new errors). |

## Limitations

- Lists inside records cannot be profiled directly (unhashable); use `list_join` or split first. The profiler's explicit refusal is preserved.
- Value equality is exact after the declared normalization; no semantic matching.
- `list_join` refuses elements containing the delimiter and a list holding only `""` (would be lossy).
