# Defect Register

```text
DOCUMENT = DEFECT_REGISTER
UPDATED  = 2026-11-30
SOURCE   = CTO-001 audit + P0-D / G7-W1-CLOSE (CTO-003)
```

## Severity legend

- **P0** — critical security, data corruption, or unusable core
- **P1** — major incorrect behavior or release-blocking
- **P2** — non-blocking functional/quality
- **P3** — minor

## Software defects

| ID | Severity | Description | Modules | Status |
|---|---|---|---|---|
| DEF-001 | P2 | Broad `except Exception` alleged in SchemaContract | contracts/ | **CLOSED (N/A)** — not present in contracts; loader uses typed catches. CLI/facade/quality broad catches are out of G7-W1 scope (audit S-02). |
| DEF-002 | P2 | Incomplete Unicode / Arabic SchemaContract coverage | tests/unit/test_schema_contract.py | **RESOLVED** |
| DEF-003 | P2 | Affected-row edges under duplicate+null composite keys | contracts/validator.py | **RESOLVED** |
| DEF-004 | P3 | Approximate defect counts in CTO-001 narrative | docs/cto/audit-001/ | **CORRECTED** |
| DEF-005 | P3 | Collect-only conflated with full-run totals | audit reports | **CORRECTED** |
| DEF-006 | P2 | Duplicate DataFrame column labels underspecified in SchemaContract | contracts/validator.py | **RESOLVED** — raises `SchemaError` |

## Open software defects (G7-W1)

None.

## Observations (G3-W1 gate)

| ID | Severity | Description | Status |
|---|---|---|---|
| OBS-001 | P3 | `test_counting_performance` ratio assertions failed under full-suite host load; **passed in isolation**. `counting.py` blob identical on `cc748fa` and `0ebac48`. | **CONFIRMED_ENVIRONMENTAL_FLAKE** — closed for G3 regression purposes; do not weaken asserts |

## Certification blockers

| ID | Severity | Description | Status |
|---|---|---|---|
| CB-001 | Release-block | GitHub HTTP 403 on push for `almoheetdecrate-hash` | **OPEN** |
| CB-002 | Release-block | No remote CI green on candidate tip | **OPEN** (depends on CB-001) |
| CB-003 | Process | G7-W1 residual gaps | **CLOSED** — residuals addressed; promotion still waits on CI |

## Feature gaps

Tracked in `CAPABILITY_MATRIX.csv` as `PARTIAL` / `MISSING`. Not G7-W1 defects.
