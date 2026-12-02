# G11 Execution Plan — Performance and Compatibility

```text
DOCUMENT                 = G11_EXECUTION_PLAN
STATUS                   = PREPARED / IMPLEMENTATION NOT AUTHORIZED
AUTHORITY                = CTO-028
BASELINE_AFTER_G10       = 204/232 = 87.93% (after G10 seal)
CANDIDATE_TARGET         = 220/232 = 94.83%
DENOMINATOR              = 232 (unchanged)
G11_TOTAL_IDS            = 21
G11_ALREADY_CERTIFIED    = 5 (G11-08,10,12,13,14)
G11_REMAINING            = 16
AUDIT_SCHEMA             = 1.6 (preserve)
CONTEXT_SCHEMA           = 1.0 (preserve)
RUN_RECORD_SCHEMA        = 1.0 (preserve)
IMPLEMENTATION           = NOT AUTHORIZED YET
```

## Remaining G11 IDs (authoritative register)

| ID | Requirement (matrix) | Current status | Gap |
|---|---|---|---|
| G11-01 | Benchmark suite | MISSING | No unified suite covering ingestion/profile/transform/forecast/discovery |
| G11-02 | Small/medium/large timings on record | PARTIAL | 10k/100k profiling recorded; no 1M / per-release record |
| G11-03 | Ingestion time | MISSING | No committed ingestion benchmark acceptance |
| G11-04 | Profiling time | PARTIAL | Counting hot-path guard only; no whole-frame SLA/guard |
| G11-05 | Report time | MISSING | Probe-only; not certified |
| G11-06 | Memory usage | MISSING | tracemalloc probe-only; no peak RSS contract |
| G11-07 | Chunking | MISSING | No chunked processing path for large frames |
| G11-09 | Timeouts / resource limits | MISSING | Domain limits exist; no operation timeout capability |
| G11-11 | Deterministic benchmarks | PARTIAL | `scripts/benchmark_profiling.py` exists; not CI-bound |
| G11-15 | Release readiness | PARTIAL | Smoke passes; not published; install hints |
| G11-16 | macOS | MISSING | Not in CI matrix |
| G11-17 | Python 3.13 / 3.14 | MISSING | Not in CI matrix |
| G11-18 | Warnings clean (`-Werror`) | MISSING | External warning observed; not enforced |
| G11-19 | Lint | MISSING | No tool configured |
| G11-20 | Type checking | PARTIAL | `py.typed` shipped; no CI typecheck |
| G11-21 | Performance regression guard | PARTIAL | Counting/profiling path only |

Already VERIFIED_COMPLETE (do not re-open): **G11-08, G11-10, G11-12, G11-13, G11-14**.

## Preserved performance residuals

| Residual | Origin | Nature |
|---|---|---|
| PERF-G3-001 | G3 string/category normalisation | Mitigated at certification; large-scale cleaning profiling still G11-relevant |
| PERF-G5-001 | G5 walk-forward backtest | Large-history wall-clock when limits raised |
| PERF-G7-001 | G7 discovery/join | Large multi-dataset discovery/join under raised limits |

## Existing infrastructure to reuse

- `scripts/benchmark_profiling.py` — seeded, warm-up, median, digest, tracemalloc
- `scripts/benchmark_ingestion.py` — ingestion timing entry point
- `tests/unit/test_counting_performance.py` — CI regression guard (call growth / pandas ratio)
- CI platforms Windows/Linux + dependency matrices (G11-12/13 already certified)
- Domain resource limits (ingestion/transform/trends/discovery/context) — preserve; do not weaken

## Actual bottlenecks (from prior seals / residuals)

1. Whole-frame profiling / counting path at 100k+ (partially guarded).
2. Walk-forward backtest wall-clock on large histories when limits raised (PERF-G5-001).
3. Multi-dataset discovery / join profiling under raised limits (PERF-G7-001).
4. Missing unified memory (RSS) and cold/warm methodology across domains.
5. Compatibility gaps: macOS, Python 3.13/3.14, lint, typecheck, `-Werror`.

## Required benchmark methodology (CTO-028)

Measure where relevant:

- Wall-clock execution time
- Peak process RSS (separate from Python tracemalloc)
- Python traced allocations
- Input/output dimensions and dataset cardinality
- Dependency versions, Python version, CPU/RAM environment
- Cold versus warm execution
- Median and variability over repeated runs
- Numerical correctness digests
- Resource-limit refusal behavior

Controlled workloads: **1k / 10k / 100k / 1M rows** where supported and safe.

Bounded execution only. Do **not** run uncontrolled Cartesian joins, unbounded discovery, or full-history backtests. Do **not** invent SLA thresholds — propose targets from original acceptance requirements and measured baselines. Do **not** confuse test-suite runtime with analytical operation performance.

## Recommended waves (planning domains → capability mapping)

| Wave | Domain | Primary IDs | Notes |
|---|---|---|---|
| G11-W1 | Benchmark infrastructure & baselines | G11-01, G11-02, G11-11, G11-06 (method) | Extend existing scripts; record baselines; CI-safe smoke subset |
| G11-W2 | Transformation & memory efficiency | G11-04, G11-07, PERF-G3-001 follow-through | Prefer algorithm optimization before new engines |
| G11-W3 | Forecasting / backtesting optimization | PERF-G5-001, related timing IDs | Bounded histories only; preserve numerical equivalence |
| G11-W4 | Multi-dataset / relationship scalability | PERF-G7-001, G11-03/05 where applicable | Preserve privacy, provenance, resource protection |
| G11-W5 | Platform / Python / dependency compatibility | G11-16, G11-17, G11-18 | Additive CI cells; no weakening of existing matrices |
| G11-W6 | Packaging & regression-cliff protection | G11-15, G11-19, G11-20, G11-21, G11-09 | Lint/typecheck/guards; release readiness without PyPI publish unless later authorized |

## Parallel execution feasibility

Safe parallel (after W1 baselines land):

- W2 (transform/memory) ∥ W3 (forecast) ∥ W5 (platform matrix prep) — low code overlap
- W4 depends on W1 measurement harness for fair join/discovery baselines
- W6 can start tooling config in parallel with W5; promotion waits on green CI

Not safe to parallelize: inventing SLAs before baselines; raising default resource limits to “pass” benchmarks.

## Non-goals (this preparation)

- No G11 optimization implementation in this directive
- No G12 implementation
- No PyPI publish
- No release tags
- No weakening of G10 security / privacy / resource contracts

## Stop condition

Await CTO authorization to begin G11 implementation. Target after full G11 residual closure: **220/232 = 94.83%** (16 promotions). Remaining after G11: **12** capabilities (G12 domain).
