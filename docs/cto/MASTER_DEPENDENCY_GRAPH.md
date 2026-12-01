# Master Dependency Graph

```text
DOCUMENT = MASTER_DEPENDENCY_GRAPH
UPDATED  = 2026-12-01
```

## Critical path (sequential)

```text
P0 recover + G7-W1 seal
    → G3-W1 transform foundation
        → G3-W2 table ops
            → G3-W3 cleaning
                → G3-W4 aggregate/reshape
                    → G3-W5 certify
                        → G5 trends (needs transforms + time ops)
                        → G6 segmentation (needs transforms + scoring evidence)
                        → G7-W2/W3 joins (needs SchemaContract sealed + transform evidence patterns)
                            → G12 multi-dataset / analyst scenarios
                                → P14 full re-audit
                                    → P15 release certification
```

## Parallel-safe after G7-W1 seal + CTO GO

| Stream | Waves | Shared freeze required |
|---|---|---|
| A Transform | G3-W1…W5 | Evidence OperationRecord; facade surface |
| B Ingestion/Quality | G1 residual, G2 residual | SchemaContract reuse; no second validator |
| C Stats/Trends | G4 residual → G5-W1…W4 | StatsEngine API; report JSON schemas |
| D Multi-dataset | G7-W2…W4 | Join evidence schema; cardinality contracts |
| E Viz/Report | G8 residual | Consume structured results only |
| F Security/Evidence | G10 continuous + formal close | Artifact schema migrations |
| G CI/Perf/Compat | G11 | Benchmark harness; no product API churn |
| H Docs/Integration | G9 residual, G12, P13 | Public exports freeze |

## Hard dependencies

| Consumer | Depends on |
|---|---|
| G7-W2 relationships | G7-W1 SchemaContract **certified** |
| G7-W3 safe joins | G7-W2 + G3 evidence patterns |
| G5 trends | G3 aggregations + datetime policies |
| G6 scoring | G3 derived columns + explicit weights |
| G8 charts | Structured analytical results (G2/G4/G5/G6) |
| G9 AI context | G2/G4/G5/G6/G7 evidence fields |
| G12 scenarios | Relevant capability waves complete |
| P15 release | P14 232/232 or approved residual doc |

## Shared files (collision risk)

- `aidatasetkit/evidence/*` (schema version bumps)
- `aidatasetkit/facade.py` / public `__init__`
- `aidatasetkit/cli.py`
- `aidatasetkit/layers.py`
- Migration chain under `aidatasetkit/evidence/migrations/`
- Golden fixtures (change only with explicit auth)

**Rule:** freeze public contracts before parallel streams; one owner per shared file per wave.

## Status after CTO-013

- **G7-W1**: sealed / certified.
- **G3-W1…W5**: sealed / certified (17/17). Join foundation `apply_join` available.
- **G5 certified** on main `1f3e0d7` (CTO-019).
- **G7 certified** on main `b82526c` (CTO-022) — 13/13.
- **Next (authorized separately)**: residual G1/G2/G4/G6/G8 functional closure (~32 IDs).
- **Do not start** those tracks until explicit CTO GO.
