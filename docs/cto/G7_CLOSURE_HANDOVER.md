# G7 Closure Handover

```text
DOCUMENT = G7_CLOSURE_HANDOVER
STATUS   = G7-W3 IMPLEMENTED (unified candidate; not merged/promoted)
AFTER    = G5 FINAL + G7-W2 PASS + G7-W3 GO (CTO-021)
G5_MAIN  = 1f3e0d7308e8a213588cbbe2e8d03a3359e82ad3
G7_W2_VERIFIED = 84ae3c5774d225b5fe26c833fe60895a2e868d7a
G7_W3_BRANCH = g7-w3-cross-dataset-closure
```

## Capability mapping

| Wave | IDs | Status |
|---|---|---|
| Certified on main | G7-02,05,06,07,11,13 | VERIFIED_COMPLETE |
| G7-W2 candidates | G7-01,03,04,12 | LOCAL_COMPLETE (unpromoted) |
| G7-W3 candidates | G7-08,09,10 | LOCAL_COMPLETE (unpromoted) |

## Implementation map

- G7-08: `aidatasetkit.contracts.discover_relationships`
- G7-09: `aidatasetkit.transform.cross_dataset_aggregate`
- G7-10: `aidatasetkit.trends.cross_dataset_compare`

## Next after G7 main certification

Recommend remaining functional tracks (do not start yet): G1 residual, G2, G4 residual, G6, G8 (~32 IDs). Prefer sequential shared-surface freezes; parallelize only leaf packages.
