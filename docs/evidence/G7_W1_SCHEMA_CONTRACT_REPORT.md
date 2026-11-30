# G7-W1 SchemaContract Report

```text
WAVE                         = G7-W1 / P0-D CLOSE
TARGET_CAPABILITIES          = G7-02, G7-05, G7-06, G7-07, G7-11, G7-13
IMPLEMENTATION_STATUS        = PASS (local closure deltas)
CERTIFIED_STATUS             = pending remote CI seal + PO merge auth
STARTING_SHA                 = ec6c55912952f39e84848a9711fe6a6932a4a5ee
CANDIDATE_CODE_SHA           = 71956a45ef884948d47780393378f1b28ebead29
CERTIFIED_CODE_SHA           = (empty — not on main; not CI-sealed)
EVIDENCE_SEAL_REFERENCE      = this document (local); JUnit summary recorded below
BASELINE_MAIN                = cc748fa13639c4397029661ddcbd9ad7a1413e2b
BRANCH                       = g7-w1-schema-contract
ARTIFACT_SCHEMA_BEFORE       = 1.5
ARTIFACT_SCHEMA_AFTER        = 1.6
PUBLICATION_SCHEMA           = 1.0 (unchanged)
PACKAGE_VERSION              = 0.1.0a1 (unchanged)
REMOTE_ACTIONS               = branch only; no main merge; no release tag
FINAL_GATE                   = BLOCKED_REMOTE_CI (until authorized push + CI)
```

## Authorized scope

This wave adds a caller-declared `SchemaContract` for one table. The library
checks a DataFrame against that contract and returns a structured violation
report. It does not mutate the source table, does not change preprocessing or
training paths, does not invent joins or cross-dataset comparison, and does not
print cell values except under the existing G10 redaction policy (contract
messages never embed cell values).

Owner-authorized additions beyond the original roadmap sentence for G7-W1:

- closed `allowed_values` lists for category columns
- conditional required columns (`column` required when another column is in a set)
- `extra_columns` policy: `allow` | `report` | `refuse`

## SchemaContract

### Declaration

A contract names:

1. Required and optional columns.
2. Expected type per column: `text`, `integer`, `number`, `boolean`, `date`,
   `category`.
3. A key of one or more columns: non-null and unique as a composite.
4. Optional closed allowed-value lists for category columns.
5. Optional conditional requirements.
6. Extra-column policy and `max_example_rows` (default 20).

JSON files are loaded by `load_schema_contract(path)` with clear errors for a
missing path, invalid JSON, or an invalid contract shape.

### Validation behaviour

`check_schema_contract(frame, contract)` returns a `SchemaContractReport`:

| Code | Meaning |
|---|---|
| `missing_required_column` | Required (or conditional when-column) absent |
| `missing_required_value` | Null in a required or key column |
| `wrong_type` | Dtype or per-cell type mismatch |
| `duplicate_key` | Duplicate composite key rows |
| `value_not_allowed` | Value outside a closed category list |
| `conditional_required_missing` | Dependent column blank when the when-clause matches |
| `unexpected_column` | Undeclared column under `report` or `refuse` |

Each violation carries: stable code, column, field path, affected row count,
first N example row numbers (positional, zero-based, capped by
`max_example_rows`), severity, and a message without cell values.

Duplicate DataFrame column labels raise `SchemaError` before checks (aligned
with `core.schema`).

The contract verdict uses the same ladder as the audit verdict
(`ready` / `ready_with_warnings` / `review_required` / `blocked`). Error-severity
violations block; `report` unexpected columns are warnings.

### Evidence, schema, fingerprints, CLI

- Top-level `schema_contract` in `audit.json` (null when no contract was
  supplied).
- Artifact schema advances `1.5` → `1.6` through the existing migration chain.
- When a contract runs, its declaration is recorded in config settings (path
  omitted) and participates in the config fingerprint.
- Overall artifact verdict merges quality/policy with the contract verdict via
  `merge_verdicts` (more serious wins).
- CLI: `aidatasetkit audit … --contract path.json`.
- Refused with `--chunked-profile`.
- HTML report renders the contract section without cell values.
- Preprocessing plan construction and training modules are untouched.

## P0-D closure deltas (CTO-003)

### Changed files (this closure)

- `aidatasetkit/contracts/validator.py` — refuse duplicate column labels
- `tests/unit/test_schema_contract.py` — Arabic/Unicode, duplicate labels,
  composite-key+null affected-row edges
- `tests/unit/test_evidence_artifact.py` — `merge_verdicts` unit coverage

### Defect resolution

| ID | Severity | Disposition |
|---|---|---|
| DEF-001 | P2 | **CLOSED (N/A to contracts)** — no broad `except Exception` in `contracts/`; loader uses typed catches. Broader CLI/facade catches remain out of G7-W1 scope. |
| DEF-002 | P2 | **RESOLVED** — Arabic/Unicode column + file + privacy assertions |
| DEF-003 | P2 | **RESOLVED** — composite key null exclusion + all-null usable edges |
| DEF-006 | P2 | **RESOLVED** — duplicate column labels refused (`SchemaError`) |

### Residual defects

None open that block G7-W1 local closure. Out-of-wave: CLI/facade broad `except` (audit S-02) deferred.

### Certification blockers

| ID | Status |
|---|---|
| CB-001 | **OPEN** — push HTTP 403 without owner credentials |
| CB-002 | **OPEN** — depends on CB-001 |
| CB-003 | **CLOSED** — residual findings addressed; promotion still waits on CI |

## Privacy / immutability / migration gates

| Gate | Result |
|---|---|
| Privacy | PASS — cell values absent from reports; allowed-values may appear as declared contract config |
| Immutability | PASS — deep-copy equality unit test |
| Migration 1.5→1.6 | PASS — fingerprint migration suite |
| Golden verdict | remains **blocked** (original reasons unchanged) |
| merge_verdicts | PASS — dedicated unit tests |

## Performance evidence (1,000,000 rows)

Measured locally (not a pass/fail threshold — recorded as observed):

| Field | Value |
|---|---|
| Rows × cols | 1,000,000 × 3 (`sku` text, `category` category, `price` number) |
| Injected violations | 100,000 `value_not_allowed` (every 10th row) |
| `max_example_rows` | 5 |
| Duration | **3.9145 s** |
| tracemalloc peak | **35.125 MiB** (Python allocations during check; excludes DataFrame buffer) |
| Serialized report | **786 bytes** (bounded; does not scale with affected_row_count) |
| Example rows returned | 5 |
| Environment | Windows 11 10.0.26200, AMD64, Python 3.12.16, pandas 3.0.5, numpy 2.5.2 |

Contracts package does not invent a second resource-limit configuration system;
row limits remain owned by ingestion/CLI. The 1M scenario matches the declared
default ingestion `max_rows` scale.

## Tests (P0-D local)

| Suite | Result |
|---|---|
| Collect-only | **5041** |
| JUnit outcomes | **5043** = **4991** passed + **52** skipped + **0** failed |
| Collect vs JUnit delta | **2** (same class of discrepancy as CTO-001; JUnit authoritative) |
| Net new vs prior JUnit 5034 | **+9** tests (5 schema-contract edge + 4 merge_verdicts) |
| SchemaContract unit | all passed (includes 1M resource case) |
| Golden / architecture / CLI contract / e2e / migration | passed in certification subset |
| Golden churn verdict | remains `blocked` |

## Capability promotion

Six targets remain **IMPLEMENTED_UNCERTIFIED** until remote CI seals the
candidate SHA and PO authorizes treating them as certified.

| Metric | Value |
|---|---|
| Certified main | **115/232 = 49.57%** |
| Candidate local (if sealed) | **121/232 = 52.16%** |
| Implemented uncertified | **6** (G7-02,05,06,07,11,13) |

## What was not done

- No joins / relationships (G7-W2 / G7-W3).
- No main merge, no release tag, no package version bump.
- No remote Windows/Linux CI observation (blocked on push credentials).
- No G3-W1 implementation.

## Owner push command (when authorized)

```bash
git checkout g7-w1-schema-contract
git push -u origin g7-w1-schema-contract
```

Do not force-push. Do not push to `main`. After push, confirm required CI checks
are green on the **exact** pushed tip SHA, then request certification promotion.

## Footer

Authoritative library-code SHA for this closure (validator + tests):

`71956a45ef884948d47780393378f1b28ebead29`

Subsequent evidence/docs commits do not change library behavior. Remote CI
must be green on a pushed tip that contains this code SHA.
