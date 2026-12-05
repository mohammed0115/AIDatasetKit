# G11 Baseline Benchmark Report (W1)

```text
DOCUMENT            = G11_BASELINE_BENCHMARK_REPORT
WAVE                = G11-W1
IDS                 = G11-01 benchmark suite, G11-02 small/medium/large timings,
                      G11-11 deterministic benchmarks (G11-06 memory method; numbers in W2-W4)
AUTHORITY           = CTO-029, CTO-030, CTO-030-A (integration owner: the CTO agent)
BEFORE              = 922cb648067e7f16411f3de346523b73654d57c2 (certified main), same harness
AFTER               = MEASURED_SHA below (library code of the final candidate)
ARTIFACTS           = docs/evidence/artifacts/g11_benchmark_before_922cb648.json
                      docs/evidence/artifacts/g11_benchmark_after.json
                      docs/evidence/artifacts/g11_benchmark_before_after.md (comparison)
                      docs/evidence/artifacts/g11_benchmark_after.md (every field, every case)
SLA_INVENTED        = NO. No number in this report is a service level.
```

<!-- RESULTS_HEADER -->

## The harness (G11-01)

`aidatasetkit/benchmark/` (`cases`, `harness`, `suite`, `worker`, `compare`) and
`scripts/benchmark_suite.py`. One methodology for every analytical domain:
ingestion, profiling, quality, transforms (whole and chunked), statistics,
segmentation, report/context, visualization, forecasting/backtesting,
relationships/joins, resource refusals, and the Scenario M business journey —
**38 cases**, `python scripts/benchmark_suite.py --list`.

| Aspect | Method |
|---|---|
| Sizes | 1k / 10k / 100k / 1M rows (`--include-1m`); each case declares the sizes it supports, and says why when a size is left out |
| Isolation | recorded evidence uses `--isolate`: every (case, size) runs in a fresh process (`python -m aidatasetkit.benchmark.worker`), `PYTHONHASHSEED=0` |
| Cold | first call in that fresh process (includes lazy imports and first-touch allocation inside the operation) |
| Warm | one discarded warm-up, then 7 / 5 / 3 / 2 timed calls (1k / 10k / 100k / 1M); median, min, max, stdev kept; nothing else in the timed section |
| Single call | `--single-call CASE`: one timed call only, for workloads too slow to repeat (the pre-optimisation backtests, the file-chunked profiler at 1M); labelled, and never called an improvement |
| Process memory | one more call while a thread samples the **current RSS** every 2 ms: baseline, peak, incremental peak (peak − baseline); plus the OS lifetime high-water (`GetProcessMemoryInfo` on Windows, `ru_maxrss` elsewhere), which also counts input generation, so it is an upper bound only |
| Python allocations | one more call under `tracemalloc`; kept separately, never added to or compared with RSS |
| Conditions | physical RAM available when each case starts (`ram_available_at_start_bytes`), plus the environment: CPU, cores, RAM, OS, Python, dependency versions, library version, source SHA |
| Determinism (G11-11) | fixed seeds; a digest of the cold result and of the last warm result must match. Volatile fields (timestamps, elapsed seconds, and `memory_usage_bytes` — pandas caches derived data on a string column the first time it is used, so a second profile of the same frame reports a larger footprint with identical content: 62,395 → 66,017 bytes on the 1k text column) are left out of the digest |
| Status | `success`, `refused` (a library resource limit refused it — the limit name is recorded), `unsupported` (this version cannot run it), `failed`; each case also states what it *expects*, so a refusal probe that is not refused is reported as unexpected |
| Timeout | `--worker-timeout` stops the worker **and every process it started** (`taskkill /T` on Windows, the process group elsewhere) and records `WorkerTimeout` — a censored measurement, never an invented duration. (Fixed in this wave: on Windows the venv launcher's child kept running and kept the pipes open, so the timeout neither stopped the work nor returned.) |

Comparison (`--compare BEFORE AFTER`): cases are paired by (name, rows). A
change is **improved** or **regressed** only if the two sets of warm timings do
not overlap *and* the medians differ by more than 10 %. Anything else is
`no_significant_change`. A single-call case is `single_call_only` (ratio shown,
no claim). Result digests are compared too, so a faster result that changed
its answer would show `Same output = NO`.

CI: the quality job runs `--smoke` (every case at 1k/10k, in process) on every
push and uploads the JSON report as a build artifact.

## How the evidence was produced

```text
# after (candidate)
PYTHONPATH=. python scripts/benchmark_suite.py --isolate --include-1m \
    --single-call profile_file_chunked --worker-timeout 1800 --source-sha <sha> --out after.json
# before: a checkout of 922cb648 with only aidatasetkit/benchmark/ and
# scripts/benchmark_suite.py copied in (verified: every other library file is
# identical to 922cb648), same commands; slow pre-optimisation cases in
# single-call mode
python scripts/benchmark_suite.py --compare before.json after.json --markdown cmp.md
```

The before report merges four runs on the same machine (the full suite, then
the profiling domain, the 10k/100k walk-forwards in single-call mode, and the
rewritten Scenario M journey, with the final harness); its
`run_parameters.case_sources` names the run every entry comes from.

<!-- RESULTS -->

## Limitations

* One workstation, not a dedicated benchmark host. Other sessions were using
  the machine; the RAM available at the start of each case is in the report.
* Timings and memory describe this machine and these synthetic inputs; they
  are not service levels and do not predict another environment.
* RSS is process-wide (interpreter, imports and inputs included); the
  incremental peak is the operation's share. `tracemalloc` sees only
  allocations reported to Python.
* The old ad-hoc probes (`scripts/benchmark_profiling.py`,
  `scripts/benchmark_ingestion.py`) remain valid companions; their method was
  folded into this harness.
