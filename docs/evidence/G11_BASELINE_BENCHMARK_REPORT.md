# G11 Baseline Benchmark Report (W1)

```text
DOCUMENT           = G11_BASELINE_BENCHMARK_REPORT
WAVE               = G11-W1
IDS                = G11-01, G11-02, G11-11, G11-06 (methodology)
BASELINE_MAIN      = 922cb648067e7f16411f3de346523b73654d57c2
HARNESS            = aidatasetkit.benchmark + scripts/benchmark_suite.py
ARTIFACTS          = docs/evidence/artifacts/g11_benchmark_{smoke,baseline}.json
SLA_INVENTED       = NO
```

## Harness

Unified suite covering ingestion, profiling, quality, transforms, audit/context,
bounded backtest, discovery, and joins. Reuses methodology from
`scripts/benchmark_profiling.py` and `scripts/benchmark_ingestion.py` (warm-up,
median, digests, tracemalloc) and adds process RSS, cold/warm, environment
capture, and success/refused/failed classification.

## Workloads

Controlled sizes: 1k / 10k / 100k (baseline). 1M opt-in via `--include-1m`.
Forecast/discovery/join use workload-specific caps — never unbounded Cartesian
or full-history backtests.

## Machine-readable results

See JSON artifacts. Smoke: 19 success, 2 refused (expected byte-limit probes), 0 failed.
Baseline (1k/10k/100k): recorded in `g11_benchmark_baseline.json`.

## Limitations

- Local/CI measurements are not production SLAs.
- RSS is absolute process RSS; not incremental; children excluded.
- tracemalloc ≠ total memory.
- Existing probe scripts remain valid companions.
