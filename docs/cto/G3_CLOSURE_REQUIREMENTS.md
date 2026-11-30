# G3 Closure Requirements (CTO-011)

```text
DOCUMENT              = G3_CLOSURE_REQUIREMENTS
BASED_ON_MAIN         = ad19cf8c95974d0f80f70b62fa006acf66488338 (121/232)
G3_W4_BRANCH          = g3-w4-aggregate-reshape
G7_W1_STATUS          = FINAL PASS / CLOSED (do not reopen without regression)
G3_W4B_REQUIRED       = NO
G3_W5_REQUIRED        = YES (single coherent closure wave preferred)
```

## G3-01 … G3-17 status map

| ID | Status | Notes |
|---|---|---|
| G3-01 | LOCAL_COMPLETE | `drop_missing` / `fill_missing` (W3) |
| G3-02 | LOCAL_COMPLETE | `drop_duplicates` (W2) |
| G3-03 | LOCAL_COMPLETE | `cast_columns` + `clean_numeric` (W2/W3) |
| G3-04 | LOCAL_COMPLETE | `parse_dates` explicit format (W3) |
| G3-05 | PARTIAL | Pipeline `NumericScaler` only; **no** general table scaling op |
| G3-06 | LOCAL_COMPLETE | `normalize_text` (W3); PERF-G3-001 residual |
| G3-07 | LOCAL_COMPLETE | `map_categories` (W3); PERF-G3-001 residual |
| G3-08 | LOCAL_COMPLETE | `rename_columns` (W2) |
| G3-09 | LOCAL_COMPLETE | `filter_rows` (W2) |
| G3-10 | LOCAL_COMPLETE | `sort_rows` (W2) |
| G3-11 | MISSING | Joins/merges deferred (G7-W3 / later) |
| G3-12 | LOCAL_COMPLETE | `group_aggregate` keys (W4) |
| G3-13 | LOCAL_COMPLETE | aggregations in `group_aggregate` (W4) |
| G3-14 | LOCAL_COMPLETE | `pivot` / `unpivot` (W4) |
| G3-15 | LOCAL_COMPLETE | `derive_column` (W2) |
| G3-16 | PREVIOUSLY_CERTIFIED | Source immutability (main) |
| G3-17 | PREVIOUSLY_CERTIFIED | Preprocessing lineage only — transform lineage still local |

**Outlier handling:** MISSING / deferred (not a matrix ID; explicit non-scope through W4).

## Integration conflicts (G3 tip vs certified main `ad19cf8`)

| Surface | Class | Strategy |
|---|---|---|
| `core/exceptions.py`, `core/__init__.py` | ADDITIVE_CODE_CONFLICT | Merge both: keep Transform* exceptions + any main additions |
| `tests/integration/test_architecture_boundaries.py` | ADDITIVE_CODE_CONFLICT | Union transform layer rules with contracts layer from G7 |
| CTO docs / capability matrix | DOCUMENTATION_CONFLICT | Rebuild from certified main; re-apply G3 local notes |
| `aidatasetkit/transform/**` | NO_CONFLICT | Main has no transform package |
| `aidatasetkit/contracts/**` / schema 1.6 | NO_CONFLICT | G3 does not touch contracts |
| Evidence modules / migration | NO_CONFLICT | Transform uses fingerprints only; no artifact schema bump required for W4 |
| Facade / CLI | NO_CONFLICT today | Wiring is G3-W5 scope |
| Evidence reports | DOCUMENTATION_CONFLICT | Carry G3_W* reports onto integration branch |

## Recommended integration method

1. After CTO auth: create `g3-integration-closure` **from** `ad19cf8` (certified main).
2. Bring G3 transform implementation via non-destructive merge/cherry of `g3-w4-aggregate-reshape` (preserves reviewed W1–W4 history where practical).
3. Resolve additive conflicts per table above.
4. Do **not** auto-rebase historical `g3-w1`/`w2`/`w3` branches.
5. CI: full Windows/Linux matrix on integration tip before promotion.

## Coordinated evidence architecture

- Keep `TransformResult` / `operation_evidence` as the transform evidence contract.
- Do **not** invent a parallel provenance schema.
- Audit artifact schema **1.6** remains; a new schema version is **not** required for W4.
- Optional W5: record transform summaries inside audit only under explicit approval (must stay compatible with `schema_contract`).

## PERF-G3-001

`normalize_text` / `map_categories` 1M row loops are honest residuals. Optimization **not** required for W4 acceptance. Assign to G3-W5 only if closure criteria demand bounded latency; never trade Unicode/privacy/correctness.

## G3-W5 required work (single closure wave)

1. Integrate onto certified main (`g3-integration-closure`).
2. Decide G3-05: implement table-level scaling **or** explicitly accept pipeline-only PARTIAL with CTO note.
3. Decide G3-11: implement safe joins **or** keep MISSING / route to G7-W3 with matrix clarity.
4. Outlier policy: implement or permanently defer with register note.
5. Facade (+ CLI if approved) exposure of transform ops.
6. Evidence/docs consistency; architecture + regression + golden gates on main CI.
7. Promote only IDs that meet acceptance after CI seal.
8. Target if all 15 residual G3 IDs certify: **136/232 = 58.62%** (conditional).

## Expected certified progress

- Official now: **121/232 = 52.16%**
- G3 certified now: **2/17** (G3-16, G3-17)
- After full G3 certification (conditional): **136/232 = 58.62%**
