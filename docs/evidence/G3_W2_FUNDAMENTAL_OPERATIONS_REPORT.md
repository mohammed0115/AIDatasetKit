# G3-W2 Fundamental Operations Report

```text
WAVE                    = G3-W2
BRANCH                  = g3-w2-fundamental-operations
STARTING_SHA            = 0d5d6b2e2c1ea5ef06eb1539c8707994b619b207 (G3-W1 tip)
G3_W1_CODE_SHA          = 0ebac48ad8d9796be6596ae3dc64a95125ee0233
CANDIDATE_SHA           = 891a828587e8632ce3e1a72d0e1b66f2adb8c507
MAIN                    = cc748fa13639c4397029661ddcbd9ad7a1413e2b
CAPABILITIES_PROMOTED   = 0 (promotion reserved for G3-W5)
MAIN_MERGED             = NO
REMOTE_PUSHED           = NO
```

## OBS-001 investigation (G3-W1 residual)

| Item | Evidence |
|---|---|
| Failing IDs | `test_relative_cost_at_100k_rows[all_distinct_floats]`, `[all_distinct_strings]` |
| Thresholds | `MAX_RATIO_TO_PANDAS=6.0`, `ABSOLUTE_CEILING_S=1.0` |
| Full-suite failure (prior) | floats: ours 1.5822s vs pandas 0.1216s, ratio 13.0; strings absolute 1.781s |
| `counting.py` blob | **identical** `cc748fa` ↔ `0ebac48` (`625b9aae…`) |
| G3 code delta vs main | transform package + Transform* exceptions only — **no counting/profiling edits** |
| Quiet-host 5-trial ratios (candidate) | ~0.9–2.2 (all pass) |
| Pytest 3× baseline `cc748fa` | 3/3 pass each |
| Pytest 3× candidate | 3/3 pass each |
| **Classification** | **CONFIRMED_ENVIRONMENTAL_FLAKE** (load/contention); also pre-existing susceptibility (same tally code on baseline) |
| Action | Documented; **no threshold weakening**; proceed to G3-W2 |

## Capability IDs in scope (implementation milestones — not promoted)

| ID | Requirement | W2 contribution |
|---|---|---|
| G3-02 | Duplicate removal | `drop_duplicates` general table op |
| G3-03 | Type conversion | `cast_columns` logical casts |
| G3-08 | Column rename | `rename_columns` |
| G3-09 | Filtering | `filter_rows` declarative predicates |
| G3-10 | Sorting | `sort_rows` |
| G3-15 | Derived columns | constrained `derive_column` arithmetic |
| (structural) | select / drop / reorder | foundation ops (no separate matrix IDs) |

Cleaning (G3-01/04/05/06/07), joins (G3-11), group/agg/pivot (G3-12..14) → later waves.

## Operations implemented

| Op | Key parameters | Notes |
|---|---|---|
| `select_columns` | `columns` (may be empty → 0 cols) | Order preserved as requested |
| `drop_columns` | `columns` | Missing → error; remaining order kept |
| `rename_columns` | `mapping` | Collision / overwrite rejected; Unicode OK |
| `reorder_columns` | `columns`, `mode=complete\|partial` | Complete = permutation |
| `filter_rows` | `predicates` AND-list | eq/ne/gt/ge/lt/le/in/not_in/is_null/is_not_null; null cmp → false |
| `sort_rows` | `columns`, `ascending`, `na_position` | stable `mergesort` |
| `cast_columns` | `casts`, `on_error=raise\|null` | text/integer/number/boolean/date |
| `drop_duplicates` | `subset`, `keep` | metrics `removed_row_count` |
| `derive_column` | name, op add/sub/mul/div, operands | no expressions; constants redacted |

## Privacy decisions

- Default evidence uses `operation_evidence()` — filter literals/values and derive constants **redacted**.
- Column names and operator ids retained (identifiers).
- No audit artifact schema change.

## Null / type semantics (summary)

- Filter comparisons: nulls do not match; use `is_null` / `is_not_null`.
- Invalid comparisons → `ValidationError` (not silent skip).
- Cast `on_error=raise` fails closed; `null` counts nullified cells in metrics.
- Indices preserved unless row filters/sorts/dedupes change membership/order.
- Duplicate column labels refused before any op.

## Public API

```python
from aidatasetkit.transform import (
    apply_transform,
    select_columns_operation, drop_columns_operation, rename_columns_operation,
    reorder_columns_operation, filter_rows_operation, sort_rows_operation,
    cast_columns_operation, drop_duplicates_operation, derive_column_operation,
)
```

No facade/CLI/artifact-schema edits.

## User scenario

Synthetic sales frame (Arabic branch labels, non-default index, dups, nulls) chained:
select → rename → filter → cast → dedupe → sort. Source unchanged. Filter literals absent from evidence JSON.

## Integration conflicts

| File | Risk |
|---|---|
| `aidatasetkit/transform/*` | G3-W1/W2 linear — low |
| `core/exceptions.py` | Shared with future merges |
| Architecture `LAYERS` | Already has `transform` from W1 |
| Facade / evidence schema / G7 contracts | **untouched** |

## G3-W3 preview (not implemented)

- IDs: G3-01, G3-04, G3-05, G3-06, G3-07 (+ residual cast/clean policies)
- Ops: missing/invalid/empty/text/category/numeric/date cleaning with explicit discard policies
- Reuse: `apply_transform`, limits, evidence redaction, cast_columns patterns
- Risk: silent discard forbidden; overlap with preprocessing imputers must stay separated
