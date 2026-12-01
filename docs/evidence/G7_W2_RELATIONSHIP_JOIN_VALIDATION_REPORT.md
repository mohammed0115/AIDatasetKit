# G7-W2 Relationship & Safe Join Validation Report

```text
WAVE                         = G7-W2
BRANCH                       = g7-w2-relationship-join-validation
CERTIFIED_STARTING_MAIN      = eb20c8eefebce3ad6262aa73ca6ecc6d8eb6953b
CERTIFIED_RUNTIME_SHA        = 1f3e0d7308e8a213588cbbe2e8d03a3359e82ad3
DOCS_SEAL_SHA                = b9aa09ddebc8ff5edd7bc4a23afe99fff2cd63f8
G5_SHA_RECONCILIATION        = 1f3e0d7 (runtime) → b9aa09d (docs seal) → … → eb20c8e (docs-only tip)
POST_RUNTIME_DIFF            = documentation-only (verified by path)
MAIN_MERGED                  = NO
CAPABILITIES_PROMOTED        = 0
AUDIT_SCHEMA_VERSION         = 1.6 (unchanged)
DUPLICATE_JOIN_ENGINES_ADDED = 0
```

## Assigned capabilities

| ID | Original requirement | Implementation | Local status |
|---|---|---|---|
| G7-01 | Joins (relationship-level beyond G3-11) | `RelationshipContract` + `apply_validated_join` → `apply_join` | LOCAL_COMPLETE |
| G7-03 | One-to-one / one-to-many validation | Declared vs observed `Cardinality` in `validate_relationship` | LOCAL_COMPLETE |
| G7-04 | Schema compatibility between datasets | `check_dataset_schema_compatibility` (keys + optional shared columns) | LOCAL_COMPLETE |
| G7-12 | Empty inputs across datasets | `EmptyInputPolicy` empty_valid / refuse; empty join schema | LOCAL_COMPLETE |

Deferred to G7-W3: G7-08, G7-09, G7-10.

Preserved certified: G7-02,05,06,07,11,13.

## Architecture reuse

- G7-W1 `SchemaContract` unchanged (single-table).
- Sole join engine: `transform.apply_join` / `join_tables_operation`.
- `TransformLimits` projected row/col/cell guards retained.
- Facade delegates only: `validate_relationship`, `check_dataset_schema_compatibility`, `apply_validated_join`.
- No competing audit schema; evidence via `to_dict()` kinds.

## Policies

- Declared vs observed cardinality reported separately; declared never auto-trusted.
- Key dtype / timezone incompatibility refused without silent coercion.
- Many-to-many allowed only with resource protection at join.
- Empty valid inputs are not execution errors.
- Raw key values omitted from violations/evidence/errors.

## Scenarios

A–I covered in `tests/unit/test_g7_w2_relationship_join.py`.

## Performance (local — not SLA)

Environment: Windows, project `.venv`.

| n (left≈right) | validate_relationship | apply_validated_join | projected |
|---:|---:|---:|---:|
| 1,000 | 0.043s | 0.059s | 1,000 |
| 100,000 | 0.130s | 0.346s | 100,000 |

1M-row Cartesian adversarial cases deliberately not run uncontrolled; resource gates cover projected multiplication. Residuals → G11.

## Stop

AWAITING CTO review. No main merge. No promotion. No G7-W3.
