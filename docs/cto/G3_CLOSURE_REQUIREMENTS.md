# G3 Closure Requirements

```text
DOCUMENT              = G3_CLOSURE_REQUIREMENTS
UPDATED               = 2026-12-01
PROGRAM               = CTO-013
STATUS                = SEALED — G3 17/17 VERIFIED_COMPLETE
BASED_ON_MAIN         = 7140c599ed7ef93a53c2500be5a9cf81f24e891c (136/232)
G7_W1_STATUS          = FINAL PASS / CLOSED
G3_W4B_REQUIRED       = NO
G3_W5_REQUIRED        = COMPLETE
G3_W6_REQUIRED        = NO
```

## G3-01 … G3-17 status map (sealed)

| ID | Status | Notes |
|---|---|---|
| G3-01 | VERIFIED_COMPLETE | drop_missing / fill_missing |
| G3-02 | VERIFIED_COMPLETE | drop_duplicates |
| G3-03 | VERIFIED_COMPLETE | cast_columns + clean_numeric |
| G3-04 | VERIFIED_COMPLETE | parse_dates explicit format |
| G3-05 | VERIFIED_COMPLETE | scale_columns + FittedTableScaler (table scaling) |
| G3-06 | VERIFIED_COMPLETE | normalize_text; PERF-G3-001 mitigated |
| G3-07 | VERIFIED_COMPLETE | map_categories; PERF-G3-001 mitigated |
| G3-08 | VERIFIED_COMPLETE | rename_columns |
| G3-09 | VERIFIED_COMPLETE | filter_rows |
| G3-10 | VERIFIED_COMPLETE | sort_rows |
| G3-11 | VERIFIED_COMPLETE | apply_join foundation for G7-W2/W3; CLI Python-only |
| G3-12 | VERIFIED_COMPLETE | group_aggregate keys |
| G3-13 | VERIFIED_COMPLETE | aggregations in group_aggregate |
| G3-14 | VERIFIED_COMPLETE | pivot / unpivot |
| G3-15 | VERIFIED_COMPLETE | derive_column |
| G3-16 | VERIFIED_COMPLETE | Source immutability (retained) |
| G3-17 | VERIFIED_COMPLETE | Preprocessing lineage retained + TransformPipeline lineage |
| G3-18 | OUT_OF_SCOPE | Reversibility not promised |

**Outlier handling:** owned by **G2** (not a G3 matrix ID).

**Evidence:** `docs/evidence/G3_FINAL_CERTIFICATION_SEAL.md`, main CI 46583835660.
