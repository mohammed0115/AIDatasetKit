# G3-W1 Transform Foundation Report

```text
WAVE                         = G3-W1
BRANCH                       = g3-w1-transform-foundation
STARTING_SHA                 = cc748fa13639c4397029661ddcbd9ad7a1413e2b (certified main)
CANDIDATE_CODE_SHA           = 0ebac48ad8d9796be6596ae3dc64a95125ee0233
DEPENDENCY_ON_G7_W1          = NONE (hard dependency check PASS)
G7_BRANCH_PRESERVED          = g7-w1-schema-contract @ 71956a45… / evidence afe66d61…
MAIN_MERGED                  = NO
REMOTE_PUSHED                = NO
CAPABILITIES_PROMOTED        = none (foundation wave)
FINAL_GATE                   = CONDITIONAL PASS (local)
```

## Track A — G7-W1 residual verification (CTO-004)

| Check | Result |
|---|---|
| Allowed values vs cell privacy | Dataset cell `secret-cell` **absent** from report; declared `allowed_values` token **present** as contract metadata |
| Privacy policy | **Cell values never appear.** Declared contract fields (including `allowed_values`) are caller configuration and **may** contain sensitive tokens if the caller placed them there — do not put secrets in `allowed_values` you do not want in artifacts |
| Collect 5041 vs JUnit 5043 | JUnit authoritative: **5043 = 4991 + 52 + 0**. Collect-only **5041**. Delta **+2** is the same collection-boundary class as CTO-001 (not hidden failures) |
| 1M-row memory | tracemalloc peak **35.125 MiB** during SchemaContract check (excludes DataFrame buffer); duration 3.9145 s; report 786 B bounded |
| Evidence commit vs code SHA | `afe66d61` vs `71956a45`: **docs only** (CTO docs + evidence). No executable/`aidatasetkit/`/`tests/` code changes |
| CB-001 / CB-002 | Remain **OPEN** |

## Objective

Foundational architecture for a reusable, deterministic, auditable tabular
transformation engine. Enables G3-01…G3-15. Does not promote those IDs.
G3-16 / G3-17 remain untouched.

## Dependency check

SchemaContract / G7-W1 code is **not** required. Branch created from certified
`main` @ `cc748fa`. No cherry-pick of uncertified G7 code.

## Implemented components

| Component | Role |
|---|---|
| `TransformOperation` | Stable `operation_id` + frozen explicit parameters (no callables) |
| `TransformLimits` | max_rows / max_columns / max_cells (defaults aligned with ingestion) |
| `TransformResult` | New frame + counts + input/output dataset & schema fingerprints + warnings |
| `apply_transform` | Validate → limits → execute → fingerprint → structured result |
| `select_columns` | Sole vertical-slice operation for G3-W1 |
| `TransformError` / `TransformResourceLimitError` | Typed errors in `core.exceptions` |

## Reused components

- `dataset_fingerprint` / `schema_fingerprint` (`evidence.fingerprint`)
- `ValidationError`, `ConfigurationError`, `SchemaError`
- Duplicate-column refusal pattern (aligned with `core.schema`)
- Ingestion limit magnitudes (documented alignment, not a second framework)

## Public API

```python
from aidatasetkit.transform import (
    apply_transform,
    select_columns_operation,
    TransformLimits,
    TransformOperation,
    TransformResult,
)
```

No facade methods added (avoids conflict with unmerged G7-W1 facade/CLI work).
No audit artifact schema version bump.

## Architecture

- Package layer: `transform` = 4 (equal to `evidence`; may fingerprint)
- Forbidden: transform ↔ preprocessing/models; transform ↛ facade/cli/training/…

## Immutability contract

- Source DataFrame is never written.
- Handlers must return a **new** DataFrame object.
- Failed validation leaves the source unchanged.
- Operation parameters are frozen (`MappingProxyType`); nested mutables/callables rejected.
- Limitation: object-dtype cells that are mutable Python objects are not deep-frozen; fingerprints still reflect pandas’ value hashing rules.

## Security

- No eval / exec / expression parsing / callable parameters / network / unsafe deserialization.
- Evidence `to_dict()` excludes cell values.
- Errors cite missing column **names** (identifiers), never cell contents.

## Performance (select_columns)

Method: `tracemalloc` around `apply_transform` only.

| Rows | Duration (s) | Peak MiB | Evidence bytes | Shape in→out |
|---:|---:|---:|---:|---|
| 1,000 | 0.1167 | 0.094 | 583 | 1000×4 → 1000×3 |
| 100,000 | 0.2366 | 6.608 | 587 | 1e5×4 → 1e5×3 |
| 1,000,000 | 1.0739 | 27.216 | 589 | 1e6×4 → 1e6×3 |

Env: Windows 11 10.0.26200 AMD64, Python 3.12.16, pandas 3.0.5, numpy 2.5.2.

## Integration conflicts

| Area | Risk | Mitigation |
|---|---|---|
| `tests/.../test_architecture_boundaries.py` | Both branches edit LAYERS | Merge order: integrate one LAYERS edit carefully |
| `core/exceptions.py` / `core/__init__.py` | G3 adds Transform* errors; G7 untouched these on tip relative to main for contracts | Low conflict with G7 contracts package |
| `facade` / `evidence` schema | G7 adds schema_contract 1.6 | G3 deliberately did **not** touch facade or artifact schema |
| `docs/cto/*` | Both branches carry CTO docs | Prefer newest status merge |

## Progress

| Metric | Value |
|---|---|
| Certified main | **115/232 = 49.57%** |
| G7-W1 IU (other branch) | 6 |
| G3 capabilities promoted | **0** |

## Tests (local certification candidate)

| Suite | Result |
|---|---|
| `tests/unit/test_transform_foundation.py` | PASS |
| Architecture boundaries | PASS |
| Exceptions + preprocessing plan | PASS |
| Full suite JUnit | **5026** = 4972 passed + **2 failed** + 52 skipped |
| Failed tests | `test_counting_performance` ratio at 100k (floats/strings) under 43m suite load |
| Isolated re-run of those failures | **3 passed in 1.60s** (OBS-001 environmental) |
| Transform-related failures | **0** |

## What was not done

- G3-W2 operation catalog
- Facade/CLI wiring
- Capability promotion
- Remote push / main merge

## Footer

Authoritative library-code SHA for this wave:

`0ebac48ad8d9796be6596ae3dc64a95125ee0233`

Subsequent evidence/docs commits do not change library behavior.
