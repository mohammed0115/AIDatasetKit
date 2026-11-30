# 05 — G7-W1 SchemaContract Independent Review

```text
BRANCH        = g7-w1-schema-contract
TIP           = ec6c559
BASELINE      = cc748fa (main)
ARTIFACT      = 1.6
CERTIFICATION = CONDITIONAL — not sealed
```

## Scope verification (code)

| Requirement | Result | Evidence |
|---|---|---|
| Required / optional columns | PASS | `contracts/validator.py`, `loader.py` |
| Logical types (6) | PASS | `ExpectedType` + wrong_type paths |
| Composite keys + duplicates | PASS | `DUPLICATE_KEY`, field path `key.a+b` |
| Null handling | PASS | required + key nulls |
| Allowed values | PASS | category closed lists |
| Conditional required | PASS | including missing when-column |
| Extra column policies | PASS | allow / report / refuse |
| Stable codes | PASS | 7 `ViolationCode` values |
| Field paths | PASS | columns.*, key.*, conditional_requirements[i] |
| Affected-row counts + bounded examples | PASS | `max_example_rows` |
| Deterministic output | PASS | sorted violations; unit test |
| Empty datasets | PASS | unit test |
| Mixed types | PASS | object mismatches |
| Malformed contracts | PASS | SchemaError / ValidationError |
| Immutability | PASS | deep-copy equality test |
| No cell values | PASS | message/privacy test |
| Arabic/Unicode | **GAP** | UTF-8 file read only; **no dedicated tests** |
| Duplicate DataFrame column labels | **GAP** | underspecified vs `core.schema` refusal |
| Resource limits in contracts package | **GAP** | delegated to ingestion CLI limits; 1M stress exists |
| Audit schema 1.6 + migration | PASS | fingerprint chain step G7-W1 |
| CLI `--contract` | PASS | integration tests CSV/Excel |
| Verdict merge | PASS code / **thin tests** | `merge_verdicts` in `evidence/policy.py` |
| Preprocessing/training unchanged | PASS | no imports from contracts |
| Golden remains `blocked` | PASS | `expected_audit_semantic.json` |

## Claimed promotions

| ID | Audit doc claim | CTO mapping |
|---|---|---|
| G7-02 | SUPPORTED_AND_TESTED | **IMPLEMENTED_UNCERTIFIED** |
| G7-05 | SUPPORTED_AND_TESTED | **IMPLEMENTED_UNCERTIFIED** |
| G7-06 | SUPPORTED_AND_TESTED | **IMPLEMENTED_UNCERTIFIED** |
| G7-07 | SUPPORTED_AND_TESTED | **IMPLEMENTED_UNCERTIFIED** |
| G7-11 | SUPPORTED_AND_TESTED | **IMPLEMENTED_UNCERTIFIED** |
| G7-13 | SUPPORTED_AND_TESTED | **IMPLEMENTED_UNCERTIFIED** |

Reason: not on `main`, not pushed, no remote CI seal. Local tests this session: **182** related tests passed including full schema-contract + migration + architecture + CLI contract suites.

## Certification readiness

**NOT ready to certify as VERIFIED_COMPLETE.**

Minimum seal criteria still open:

1. Push branch with write-capable credentials.
2. CI 10/10 on Windows/Linux for tip SHA.
3. CTO/PO acceptance of residual gaps (Unicode tests, merge_verdicts unit test, duplicate column labels).
4. Only then update audit rows and merge (separate authorization).

## What was not done (honest)

- No main merge.
- No release tag.
- No remote CI observation (`gh` missing; push 403).
