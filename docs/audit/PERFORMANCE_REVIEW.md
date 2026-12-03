# Performance Review (AUD-06) — internal, pre-independent

```text
FROZEN_RUNTIME = 14b4003eca068b72db9e91ca233bbf86af6449ec (aidatasetkit/ identical at the audit tree d50fee3 and the P13 tip)
REVIEWER       = Claude (implementation owner) — internal self-review, NOT independent
METHOD         = re-reading committed benchmark artifacts; no new benchmark was run for this review
```

## Evidence base

| Source | What it measures | Machine | Repetitions |
|---|---|---|---|
| `docs/evidence/G11_BASELINE_BENCHMARK_REPORT.md` + `artifacts/g11_*` | ingestion, profiling, quality, transforms, statistics, segments, audit/context, visualization, forecasting/backtest, discovery/join, refusal probes; 1k–1M | Windows (G11 author) and Linux | 7/5/3/2 warm calls by size; some single-call |
| `docs/evidence/G11_CTO030_GATES_REPORT.md` | 1M large-data gate, RSS gate, Scenario M (whole journey ~0.16 s at small size) | as above | ≥3 at 100k; 1M single-call where too slow |
| `artifacts/g11_file_profile_memory_gate_b.md` | chunked file profiling vs load+profile | Linux | isolated |
| `artifacts/g12_benchmark_sizes.json` | G12 multi-value frequencies, financial trend, multi-dataset context; 1k–1M | Linux i5-3210M, 4 CPU, 7.3 GiB | 3 |

## Confirmed findings and limitations

| ID | Status | Severity (proposed) | Statement | Evidence | Acceptance criterion for closure |
|---|---|---|---|---|---|
| PERF-001 | ACCEPTED_LIMITATION | P3 | No production SLA; all numbers are single-machine measurements. | every report above declares `SLA_INVENTED = NO` | Release docs keep the disclaimer (checked by review). |
| PERF-002 | ACCEPTED_LIMITATION | P3 | Chunked *file* profiling reduces peak RSS only at large sizes (1M: 272.9 MB vs 388.9 MB loaded) and is much slower; at 100k it is worse. A 3-rep 1M attempt timed out at 1800 s. | gate B artifact | Docs state size dependence (present in limitations/guide). |
| PERF-003 | ACCEPTED_LIMITATION | P3 | In-memory transform chunking is not out-of-core (~0.21% RSS delta). | `g11_cto030_chunking_memory.json` | No out-of-core claim anywhere (grep check in P15). |
| PERF-004 | ACCEPTED_LIMITATION | P2 | Deadlines are cooperative: native pandas/NumPy work overruns until the next checkpoint. | G11 CTO030 report §timeouts; security review probes | Documented; any future hard-cancel claim needs a subprocess-based design. |
| PERF-005 | CONFIRMED | P3 | `multi_value_frequencies` is pure-Python per value: 13.3 s and +376 MB incremental RSS at 1M rows — the slowest G12 path, ~10× `financial_trend`. | g12 artifact | Either documented as the bound for that API (done in W4 report) or vectorised with an equivalence test and a benchmark showing improvement. |
| PERF-006 | ACCEPTED_LIMITATION | P3 | The multi-dataset context benchmark measures one declared-contract validation + assembly; it does not establish million-row join or open-ended discovery performance. | G12 seal §benchmark | Statement retained in seal and guide. |
| PERF-007 | SUSPECTED | P3 | Benchmarks were taken on two different machines (Windows G11, Linux G12) and pandas versions; cross-wave numbers are not comparable. | environment blocks in artifacts | P15 performance report re-runs the suite once on one declared machine for the release candidate. |
| PERF-008 | ACCEPTED_LIMITATION | P3 | Default ingestion limits (64 MiB, 1M rows, 10M cells) refuse many real "large" datasets; raising them is an explicit caller decision. | `IngestionLimits` | Real-world validation records refusals separately from successes. |

## Memory behaviour (measured, not modelled)

- Peak RSS is process-wide (interpreter + imports + input); incremental peak is the better per-operation signal.
- At 1M rows: multi-value frequencies +376 MB; financial trend +136 MB; multi-dataset context +0.2 MB (validation is vectorised; context is small).
- No evidence of unbounded growth in G12 paths: all have explicit limits and refuse before work.

## Not reviewed (for the independent reviewer)

- Statistical robustness of timings (≥10 repetitions with confidence intervals) — not available.
- Behaviour under memory pressure (swap) — not measured.
- Windows/macOS performance for G12 paths — not measured (CI only proves correctness there).
