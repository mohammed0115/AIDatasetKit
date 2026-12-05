# G11 CTO-030 Targeted Gates Report

```text
DOCUMENT              = G11_CTO030_GATES_REPORT
AUTHORITY             = CTO-030 / CTO-031 / CTO-031-A
MEASURED_EXECUTABLE   = 4fd2fb8f44df2eb9d8c934569dc75a6f2cf7d0d4
FORECAST_BLOB         = 0a0947d0163868a7a5002fc8229801f959c590ca (unchanged since e4f776a)
STARTING_MAIN         = 922cb648067e7f16411f3de346523b73654d57c2
ARTIFACTS             = docs/evidence/artifacts/g11_cto030_*.json
FINAL_GATE            = NOT DECLARED (awaiting unified candidate CI + CTO merge auth)
MAIN_MERGED           = NO
```

## Gate A — Large-data 1M — PASS (measured)

Artifact: `artifacts/g11_cto030_large_1m.json` (env git_sha `4fd2fb8`).

| Case | Status | median/cold s | rss_peak_bytes |
|---|---|---|---|
| ingest_csv_1m_default_limits | refused (resource protection) | 0.0002 | 394,760,192 |
| ingest_csv_1m_raised_bytes | success | 3.864 | 485,728,256 |
| select_columns_1m | success | 0.344 | 419,663,872 |
| normalize_text_chunked_1m | success | 1.953 | 570,351,616 |
| profile_1m | success | 2.489 | 516,694,016 |

Null RSS peaks: **0**. Refusal under default limits is protection evidence, not an SLA.

## Gate B — Actual RSS — PASS (measured)

Harness fields non-null on Windows (`GetProcessMemoryInfo`):

- `rss_baseline_bytes`, `rss_peak_bytes`, `rss_incremental_peak_bytes`
- `process_high_water_rss_bytes`, `tracemalloc_peak_bytes`

All CTO-030 evidence cases above report non-null `rss_peak_bytes`. Null is never treated as zero.

## Gate C — Multi-repetition before/after — PASS (measured)

- `artifacts/g11_cto030_multirep_100k.json` — 6 cases, ≥3 warm reps, digests, RSS, env SHA `4fd2fb8`.
- `artifacts/g11_backtest_before_after.json` — old (`922cb648` forecast blob `c8426157`) vs new (blob `0a0947d0`), 3 warm reps, hard timeout censorship (no invented durations):

| Workload | before median s | after median s | speedup |
|---|---|---|---|
| naive_daily_400 | 0.560 | 0.439 | 1.275 |
| seasonal_weekly_260 | 0.129 | 0.116 | 1.117 |
| naive_daily_2000 | 0.056 | 0.052 | 1.092 |

Wall-clock speedups on origin-capped workloads are modest; algorithmic non-growth is enforced by `test_per_origin_python_work_does_not_grow_with_history`.

## Gate D — Performance residuals — PASS (disposition)

| Residual | Disposition | Evidence |
|---|---|---|
| PERF-G3-001 | MITIGATED | normalize_text multi-rep + 1M chunked path |
| PERF-G5-001 | MITIGATED | prefix-walk; 4680 equiv; before/after; counted-work guard |
| PERF-G7-001 | MITIGATED | discovery/join limits; Scenario M |

## Gate E — Chunking — PASS (with honest memory note)

- Equivalence: `test_g11_chunking_equivalence.py` (row-local only; non-row-local refused).
- `artifacts/g11_cto030_chunking_memory.json`: `equivalence=True`.
- RSS delta full→chunked on the measured frame is small (232,558,592 → 232,067,072). Chunking bounds temporaries on an **already-materialized** frame; not out-of-core. Tracemalloc may be higher for chunked path depending on allocator behavior — reported honestly.

## Gate F — Timeout — PASS (with limitations)

Cooperative `operation_deadline` / `check_deadline` / `deadline_steps`; nested deadlines cannot extend outer. Tests: `test_g11_timeout.py`. Limitation: native pandas/C work can overrun until the next cooperative checkpoint. Not hard cancellation.

## Gate G — Compatibility / quality scope — PASS (scoped honesty)

Expanded under the CTO agent tip (not the old scoped-only claim):

| Check | Scope |
|---|---|
| Warnings | suite `filterwarnings=error` with few third-party module-qualified ignores; quality job + `test_g11_quality_gates.py` |
| Ruff | repo-wide E9+F (syntax/Pyflakes) |
| Mypy | whole-package with imports followed; `scripts/mypy_ratchet.py` vs `scripts/mypy_baseline.txt` (**112 errors / 31 files** existing debt; G11-touched modules carry **0** baseline debt). Ratchet fails on new or silently-fixed baseline rows. Unicode micro-sign mojibake in stub messages is normalized for stable matching — not used to hide distinct errors. |
| Platforms | CI matrices include macOS + Python 3.13/3.14 |

Do **not** claim whole-package zero-error type safety.

Warnings-gate recovery: earlier `junit_start_bb87718.xml` = 5353/0 fail; suite-wide warngate hung on CLI audit without timeout (fixed by pipe-drain commit `f33f6bd`) — full suite-wide `-W error` must be re-verified on the unified candidate CI, not declared from the incomplete local warngate.

## Gate H — Scenario M — PASS (measured)

`artifacts/g11_cto030_scenario_m.json`: load → profile → quality → transform → statistics → bounded daily backtest → discover/join → audit/context → run records. Wall ~0.16 s; RSS start/end recorded; privacy redacted.

## Stale claims corrected

- Do **not** reuse CI run for `a35c5c3` as final evidence.
- Pre-`e4f776a` forecast equivalence (`artifacts/g11_forecast_equivalence_pre_e4f776a.txt`) is preserved but **not** final certification.
- Final forecast equivalence for blob `0a0947d0`: 4680 / 0 mismatches (CTO-031-A), plus 423 forecast/backtest pytest passed.
