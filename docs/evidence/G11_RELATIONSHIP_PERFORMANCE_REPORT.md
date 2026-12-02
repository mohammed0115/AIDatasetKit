# G11 Relationship / Ingestion / Report Performance Report (W4)

```text
DOCUMENT = G11_RELATIONSHIP_PERFORMANCE_REPORT
WAVE     = G11-W4
IDS      = G11-03, G11-05
RESIDUAL = PERF-G7-001
```

## Coverage

- Ingestion timing: `ingest_csv_*` cases + refusal probes in the suite.
- Report/context: `audit_build_*` / `context_build_*` (bounded sizes).
- Discovery + inner joins under DiscoveryLimits / TransformLimits caps.

Shared G3 join engine preserved (`apply_join`); no alternate join architecture.

## PERF-G7-001 disposition

**MITIGATED** with verified operating boundaries: candidate/join expansion
protections and pairwise work limits refuse uncontrolled Cartesian discovery.
Bounded representative workloads are timed in the suite; large multi-dataset
runs under raised limits remain explicitly operator-owned.
