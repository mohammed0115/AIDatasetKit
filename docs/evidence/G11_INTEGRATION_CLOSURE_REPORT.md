# G11 Integration Closure Report

```text
DOCUMENT                 = G11_INTEGRATION_CLOSURE_REPORT
STATUS                   = CERTIFIED — merged FF to main; main CI 16/16; 16 IDs promoted
WORKING_BRANCH           = g11-performance-compatibility-closure
CERTIFIED_STARTING_MAIN  = 922cb648067e7f16411f3de346523b73654d57c2
MEASURED_EXECUTABLE_SHA  = 4fd2fb8f44df2eb9d8c934569dc75a6f2cf7d0d4
FINAL_CANDIDATE_SHA      = 0afd36d1605fed8aea75f51271f96fdcbfffcbda
UNIFIED_CI_VERIFIED_SHA  = 0afd36d1605fed8aea75f51271f96fdcbfffcbda
CANDIDATE_CI_RUN         = https://github.com/mohammed0115/AIDatasetKit/actions/runs/46922634918
CANDIDATE_CI_RESULT      = success 16/16
FORECAST_BLOB            = 0a0947d0163868a7a5002fc8229801f959c590ca
GLOBAL_CERTIFIED         = 220/232 = 94.83% (after promotion)
CANDIDATE_TARGET         = 220/232 = 94.83%
MAIN_MERGED              = YES — FF to d869408912e5a407ddaa5320d260889601722292
UNAUTHORIZED_PROMOTIONS  = 0
AUDIT_SCHEMA             = 1.6
CONTEXT_SCHEMA           = 1.0
RUN_RECORD_SCHEMA        = 1.0
FINAL_GATE               = PASS (see G11_FINAL_CERTIFICATION_SEAL.md)
G12                      = AUTHORIZED (CTO-033/034), candidate only
```

## CTO-032 Gates A–D

| Gate | Result | Evidence |
|---|---|---|
| A Benchmark source reconciliation | PASS | `artifacts/g11_benchmark_source_reconciliation.txt` — historical `git_dirty=true` was docs/scripts only; `aidatasetkit/` identical `4fd2fb8`↔`0afd36d` |
| B File-profiling memory | PASS (disclosed) | `artifacts/g11_file_profile_memory_gate_b.md` — 1M chunked RSS peak 272.9M vs loaded 388.9M; 100k no peak benefit; prior 1800s timeout recorded |
| C Typecheck debt | PASS | `artifacts/g11_typecheck_debt_gate_c.md`; R-027; TD-MYPY-001; 112 errors / 31 files |
| D Evidence seal | PASS on this report + `G11_FINAL_CERTIFICATION_SEAL.md` (final SHAs after main CI) | |

## Forecast / regressions (preserved)

| Check | Result |
|---|---|
| Equivalence | 4680 / 0 mismatches; blob `0a0947d0` |
| Forecast/backtest pytest | 423 passed |
| Focused G11 | 864 passed |
| Hung local warngate | **not** used as pass evidence |

## Promotion candidates (16)

G11-01,02,03,04,05,06,07,09,11,15,16,17,18,19,20,21

Preserve certified: G11-08,10,12,13,14

## Limitations (must remain disclosed)

- No production SLA; no universal million-row support claim.
- Cooperative timeouts are not hard cancellation.
- Whole-package mypy is **not** zero-error; ratchet accepts 112 inherited errors.
- Chunked file profiling at 1M is much slower than load+profile; memory benefit is size-dependent.
- In-memory transform chunking is not out-of-core.
