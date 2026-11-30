# G7-W1 SchemaContract Report

```text
WAVE                         = G7-W1
TARGET_CAPABILITIES          = G7-02, G7-05, G7-06, G7-07, G7-11, G7-13
IMPLEMENTATION_STATUS        = PASS (local); awaiting branch CI and review
CERTIFIED_STATUS             = pending reviewer / CI seal
STARTING_HEAD                = cc748fa13639c4397029661ddcbd9ad7a1413e2b
BRANCH_TIP                   = 68f717370afbcf9d5583b81022074253b52a25ef
BRANCH                       = g7-w1-schema-contract
ARTIFACT_SCHEMA_BEFORE       = 1.5
ARTIFACT_SCHEMA_AFTER        = 1.6
PUBLICATION_SCHEMA           = 1.0 (unchanged)
PACKAGE_VERSION              = 0.1.0a1 (unchanged)
REMOTE_ACTIONS               = branch commits only; no main merge; no release tag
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

## Resource, privacy, and immutability

- Source DataFrame identity (values, dtypes, columns, index, order) is unchanged
  after a check.
- Output is deterministic for identical inputs (stable violation sort key).
- No cell values appear in the report.
- A 1,000,000-row in-memory check completed locally in under one second on the
  reference environment; that size matches the declared default ingestion
  `max_rows`.

## Tests (as run locally)

Reference environment: Python 3.12, pandas 3.0.5, constraints/reference.txt.

| Suite | Result |
|---|---|
| `tests/unit/test_schema_contract.py` | 25 passed (includes 1M-row resource case) |
| Focused golden / migration / CLI / architecture / end-to-end | 302 passed |
| Full suite minus the 1M-row case (already covered above) | **4981 passed**, 52 skipped, 1 deselected |
| Golden churn verdict | remains `blocked` |

Coverage includes: every violation code; every expected type; composite keys;
conditional required (satisfied / missing / when-column absent); extra-column
policies; empty frame; NaN; mixed object types; JSON loader errors; CSV and
Excel CLI integration with exit codes; source immutability; pandas-major pin;
migration step `1.5 → 1.6`.

## Progress (recomputed from the audit table)

| Gate | Before | After |
|---|---|---|
| G7 | 0/13 = 0.00% | **6/13 = 46.15%** |
| Overall | 115/232 = 49.57% | **121/232 = 52.16%** |

Promoted to `SUPPORTED_AND_TESTED`: G7-02, G7-05, G7-06, G7-07, G7-11, G7-13.
G7 status-detail after this wave: 6 / 0 / 2 / 5.

## What was not done

- No joins, 1:1/1:N validation, or cross-dataset aggregation/comparison
  (G7-W2 / G7-W3).
- No general multi-dataset schema compatibility beyond a single-table contract
  (G7-04 remains `PARTIAL`).
- No empty-input policy across multiple datasets (G7-12 remains `PARTIAL`).
- No merge to `main`, no release tag, no package version bump.
- Branch CI on Windows and Linux is required before certification is sealed;
  this report records local PASS only until that seal exists.
- Pandas-2 golden fixture was patched for schema `1.6` / `schema_contract: null`
  on the reference host; a native pandas-2 regeneration pass remains useful
  confirmation on the minimum environment.
