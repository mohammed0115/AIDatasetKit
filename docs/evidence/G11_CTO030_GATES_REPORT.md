# G11 CTO-030 Targeted Gates Report

```text
DOCUMENT              = G11_CTO030_GATES_REPORT
AUTHORITY             = CTO-030
BASELINE_CANDIDATE    = a35c5c34ba291b3b9a5742eb831afc4d95c6d1dd
STARTING_MAIN         = 922cb648067e7f16411f3de346523b73654d57c2
ARTIFACTS             = docs/evidence/artifacts/g11_cto030_*.json
```

## Gate A — Large-data 1M

Executed via `scripts/g11_cto030_evidence.py` → `g11_cto030_large_1m.json`.

Cases:

- `ingest_csv_1m_default_limits` — expected refusal or success under default budgets.
- `ingest_csv_1m_raised_bytes` — controlled raised byte/cell budgets (not production defaults).
- `select_columns_1m`
- `normalize_text_chunked_1m`
- `profile_1m` (3-column subset; one repetition)

Refusal under default limits is recorded as resource-protection evidence, not as a successful processing SLA.

## Gate B — Actual RSS

Harness fields (non-null on Windows via `GetProcessMemoryInfo`):

- `rss_baseline_bytes`
- `rss_peak_bytes` (sampled current RSS peak)
- `rss_incremental_peak_bytes`
- `process_high_water_rss_bytes` (OS lifetime high-water)
- `tracemalloc_peak_bytes` (Python allocations only; not RSS)

Method documented in harness module docstring. Null is never treated as zero.
Unit tests: `tests/unit/test_g11_cto030_gates.py::test_gate_b_rss_measurement_non_null_on_windows_or_posix`.

## Gate C — Multi-repetition measurements

`g11_cto030_multirep_100k.json` — ≥3 warm repetitions for representative 100k cases and bounded 1k backtest.
Records cold, warm list, median/min/max/stdev, RSS, digests, environment SHA.

Prior single-invocation baseline (legacy `g11_benchmark_baseline.json`) retained for historical comparison only; new candidate evidence uses multi-rep artifacts.

## Gate D — Residuals

| Residual | Disposition | Evidence |
|---|---|---|
| PERF-G3-001 | MITIGATED | normalize_text metrics path; relative guard; multi-rep timings |
| PERF-G5-001 | MITIGATED | default origin/eval caps; bounded backtest multi-rep; no algorithm swap |
| PERF-G7-001 | MITIGATED | discovery/join limits preserved; Scenario M relationship path |

Profiling/quality at 100k remain dominated by whole-frame scans (measured, not SLA'd).

## Gate E — Chunking

Equivalence tests + memory comparison (`g11_cto030_chunking_memory.json`).
Scope: row-local ops only; global fill/date-infer refused.
**Not** out-of-core: input and output remain materialized; chunking bounds temporaries.

## Gate F — Timeout

Cooperative `operation_deadline` / `check_deadline` via contextvars.
Wired into `apply_transform` and `apply_transform_chunked` (between chunks / around handler).
**Limitation:** long-running native pandas/C work can exceed the deadline until the next cooperative checkpoint. Not hard cancellation. No signals.

## Gate G — Quality scope

| Check | Included | Excluded |
|---|---|---|
| Warnings `-W error` | G11 unit tests in quality job | Whole suite not under `-W error` |
| Ruff | `aidatasetkit/benchmark`, `core/timeout.py`, `transform/chunked.py`, G11 unit tests, `scripts/benchmark_suite.py` | Rest of library |
| Mypy | `aidatasetkit/core/timeout.py` via `mypy-g11.ini` (`follow_imports=skip`) | Whole-library typecheck |

CI: full Win/Linux matrices + macOS 3.12 + py3.13/3.14 + package smoke (16 jobs).

## Gate H — Scenario M

`g11_cto030_scenario_m.json` + unit journey test: load → profile → quality → transform → statistics → bounded backtest → discover/join → audit/context → run records, with wall-clock and RSS.
