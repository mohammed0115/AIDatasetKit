# Parallel Functional Closure Plan (post-G7)

```text
DOCUMENT = PARALLEL_FUNCTIONAL_CLOSURE_PLAN
STATUS   = D-028 INTEGRATION CANDIDATE READY / AWAITING_MERGE_AUTH (CTO-023)
CANDIDATE_SHA = d207e55dd561deff4619fd0330a1f0808caa4d77
AFTER    = G7 FINAL CERTIFICATION (CTO-022)
AUTHORITY = D-028 Parallel Functional Closure GO
BRANCH   = d028-functional-closure
BASELINE = 145a1de759074ea5cffacfa66298250169657211
TARGET   = +32 residual IDs → 190/232 ≈ 81.90%
OWNERSHIP = docs/cto/D028_FILE_OWNERSHIP.md
```

## Exact remaining IDs (authoritative matrix)

| Track | IDs | Count |
|---|---|---:|
| A — Ingestion & quality | G1-10, G1-11, G1-15, G1-17; G2-08, G2-09, G2-10, G2-14, G2-15, G2-19 | 10 |
| B — Stats & segmentation | G4-07, G4-08, G4-09, G4-13; G6-01, G6-02, G6-03, G6-05, G6-06, G6-08, G6-09, G6-10, G6-11, G6-12 | 14 |
| C — Visualization | G8-02, G8-08, G8-11, G8-13, G8-15, G8-16, G8-17, G8-18 | 8 |
| **Total** | | **32** |

G1-16 remains OUT_OF_SCOPE (not counted).

## Dependency assessment

| Question | Finding |
|---|---|
| G2 depends on unfinished G1? | **No hard block** for listed residuals (profile/quality already operate on DataFrames). G1-10/11/15 are new readers; G2 residuals are profiling/quality fields. |
| G6 depends on unfinished G4? | **Partial**: G6-06 segment comparison benefits from G4 association/comparison primitives (G4-07/09). G6 grouping/binning can proceed with existing stats. |
| G8 depends on unfinished G4/G6? | **Partial**: chart types can reuse existing preparation; report/export (G8-13…18) are mostly independent leaf work. Time series (G8-08) should reuse G5 temporal results, not reimplement. |

## Parallel feasibility

**YES with freezes.** Tracks A/B/C may run concurrently on leaf packages if shared surfaces are frozen.

## Shared-file ownership (single integrator)

| Shared path | Owner rule |
|---|---|
| `aidatasetkit/facade/facade.py` | Integration owner only |
| `aidatasetkit/__init__.py` / public exports | Integration owner only |
| `aidatasetkit/core/exceptions.py` | Integration owner only |
| `tests/integration/test_architecture_boundaries.py` | Integration owner only |
| `docs/cto/CAPABILITY_MATRIX.csv` | Integration owner at seal time |
| Audit / evidence schemas | Freeze at 1.6 unless justified bump |
| CI workflows / dependency files | Integration owner only |

## Track ownership (proposed)

| Track | Packages | Tests | Evidence |
|---|---|---|---|
| A | `ingestion/`, `profiling/`, `quality` paths | `tests/unit/test_ingestion*`, `test_profiler*`, `test_quality*` | `docs/evidence/G1_*`, `G2_*` |
| B | `statistics/`, future `segmentation/` or extend transform/trends | `test_statistics*`, new `test_segmentation*` | `docs/evidence/G4_*`, `G6_*` |
| C | `visualization/` | `test_visualization*` | `docs/evidence/G8_*` |

## Recommended waves

1. **A1** — G1-17 encoding completion + G2-08/19 profile/finding contract polish  
2. **A2** — G1-10/11/15 readers (or explicit OUT_OF_SCOPE decisions) + G2-09/10/14/15 measurements  
3. **B1** — G4-07/08/09/13 statistics residuals  
4. **B2** — G6-01/02/03/05/08/09 grouping & scoring primitives  
5. **B3** — G6-06/10/11/12 comparison/composite (after B1 as needed)  
6. **C1** — G8-02/08/11 chart rendering  
7. **C2** — G8-13/15/16/17/18 exports/reports  

## Integration sequence

1. Freeze shared Facade/export allowlist.  
2. Land Track A and Track C leaf PRs (low cross-coupling).  
3. Land Track B1 before B3.  
4. Single integration branch per program seal; no competing matrix edits until seal.

Do not begin implementation until CTO GO (D-028).
