# G7 Closure Handover (post-G5)

```text
DOCUMENT = G7_CLOSURE_HANDOVER
STATUS   = NOT STARTED — prepare only (CTO-018)
AFTER    = G5-W4 candidate ready for merge auth
```

## Remaining G7 IDs (authoritative matrix)

| ID | Status | Theme |
|---|---|---|
| G7-01 | MISSING | Joins (relationship-level beyond G3-11 foundation) |
| G7-03 | MISSING | One-to-one / one-to-many validation |
| G7-04 | PARTIAL | Schema compatibility between datasets |
| G7-08 | MISSING | Relationship discovery |
| G7-09 | MISSING | Cross-dataset aggregation |
| G7-10 | MISSING | Cross-dataset comparison |
| G7-12 | PARTIAL | Empty inputs across datasets |

Already certified (do not re-count): G7-02,05,06,07,11,13.

## Reusable components

- G7-W1 `SchemaContract` + audit schema 1.6
- G3 `apply_join` / join evidence / TransformLimits
- Multi-input `TransformPipeline` lineage
- G5 alignment/compare patterns (`compare_datasets` is descriptive A vs B, not G7-10)

## Suggested wave boundaries

1. **G7-W2** — relationship contracts on joins: cardinality 1:1/1:N (G7-03), join validation (G7-01 residual), empty multi-input policy (G7-12), schema compatibility generalisation (G7-04).
2. **G7-W3** — cross-dataset aggregation/comparison (G7-09/10) and relationship discovery (G7-08) atop sealed join contracts.

Do not start until CTO GO after G5 main certification.
