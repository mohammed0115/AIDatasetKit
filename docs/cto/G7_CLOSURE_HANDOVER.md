# G7 Closure Handover (post-G5 certification)

```text
DOCUMENT = G7_CLOSURE_HANDOVER
STATUS   = G7-W2 IMPLEMENTED (candidate; not merged/promoted)
AFTER    = G5 FINAL CERTIFICATION PASS (CTO-019)
G5_MAIN  = 1f3e0d7308e8a213588cbbe2e8d03a3359e82ad3
G7_W2_BRANCH = g7-w2-relationship-join-validation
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

## Proposed wave mappings

### G7-W2

Join / relationship / cardinality / empty-dataset contracts from the register:

- G7-01 residual join validation beyond G3 `apply_join` foundation
- G7-03 one-to-one / one-to-many cardinality validation
- G7-04 generalize schema compatibility beyond train/predict
- G7-12 empty multi-input / empty-dataset policy

### G7-W3

Remaining cross-dataset and discovery:

- G7-08 relationship discovery
- G7-09 cross-dataset aggregation
- G7-10 cross-dataset comparison

## Reuse (do not duplicate)

- G7-W1 `SchemaContract` + audit schema 1.6
- G3 `apply_join` / join evidence / `TransformLimits`
- Multi-input `TransformPipeline` lineage
- G5 `compare_datasets` / `compare_segments` patterns (descriptive; not G7-10)
- Existing resource controls and evidence/`to_dict` contracts

Do not implement until CTO GO for G7-W2.
