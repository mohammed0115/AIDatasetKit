# D-028 Track B Evidence

```text
TRACK = B (G4 + G6 residuals)
STATUS = LOCAL_COMPLETE
BRANCH = d028-impl
```

## Implemented IDs

| ID | Implementation | Tests |
|---|---|---|
| G4-07 | `statistics/association.py` | `test_d028_track_b.py` |
| G4-08 | `statistics/multivariate.py` | same |
| G4-09 | `statistics/comparison.py` | same |
| G4-13 | `statistics/eda_report.py` | same |
| G6-01..03,05,06,08..12 | `segmentation/api.py` | same |

## Architecture

- Package `segmentation` declared at layer 4.
- G6-06 reuses `trends.compare_segments` (no duplicate comparison engine).
- G6-08 reuses `transform.scaling.fit_table_scaler`.
