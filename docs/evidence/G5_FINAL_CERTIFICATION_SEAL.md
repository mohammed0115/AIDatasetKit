# G5 Final Certification Seal (CTO-019)

```text
WAVE                         = G5 FINAL CERTIFICATION
STARTING_MAIN_SHA            = 4bc67364479e050cba141c57c9d0c39a1dbd4ff0
MERGE_METHOD                 = fast-forward
MERGED_SOURCE                = g5-integration-closure @ 1f3e0d7308e8a213588cbbe2e8d03a3359e82ad3
MAIN_AFTER_CODE_MERGE        = 1f3e0d7308e8a213588cbbe2e8d03a3359e82ad3
PRE_MERGE_CANDIDATE_CI       = 46627847039 (success, 10/10 on 1f3e0d7)
W4_FUNCTIONAL_CI             = 46609599136 (success, 10/10 on c91ac28)
CERTIFIED_CODE_SHA           = 1f3e0d7308e8a213588cbbe2e8d03a3359e82ad3
MAIN_CI_RUN                  = 46630332509 (success, 10/10)
MAIN_CI_URL                  = https://github.com/mohammed0115/AIDatasetKit/actions/runs/46630332509
PROMOTION                    = G5-01 … G5-15 → VERIFIED_COMPLETE
PROMOTION_COUNT              = 15
G5_CERTIFIED                 = 15/15
GLOBAL                       = 151/232 = 65.09%
REMAINING                    = 81/232
DENOMINATOR                  = 232 (unchanged)
AUDIT_SCHEMA_VERSION         = 1.6
G7_UNAUTHORIZED_PROMOTIONS   = 0
RELEASE_TAGGED               = NO
PYPI_PUBLISHED               = NO
DOCS_SEAL_SHA                = b9aa09ddebc8ff5edd7bc4a23afe99fff2cd63f8
FINAL_ORIGIN_MAIN_SHA        = (tip after this record commit)
FINAL_GATE                   = PASS
```

## Pre-merge verification

| Range | Classification |
|---|---|
| `1d39b57` → `d07c780` | Documentation-only (W3F seal) |
| `c91ac28` → `91125f1` | Documentation-only (W4 seal) |
| `91125f1` → `1f3e0d7` | **Runtime** backtest resource gate (CTO-019 mandatory) — CI-verified on run 46627847039 |

Exact merge candidate `1f3e0d7` is the CI-verified tip including the mandatory backtest resource fix.

## Backtesting resource gate (CTO-019)

Hung full-history benches: n=100,000 hourly → 4,167 daily periods; horizon=7; min_train=30; default `TemporalLimits`.

- Origins ≈ 4,137 (under prior default `max_backtest_origins=10_000`) → accepted then force-stopped (Category B gap: insufficient default protection / missing projected-work gate).
- Fix: early `max_horizon` check; projected evaluations gate `origins × horizon` via `max_backtest_evaluations` (default 50,000); tightened default `max_backtest_origins` to 2,000.
- Defaults now reject the hung-bench class before the walk-forward loop.
- Residual large-history backtest wall-clock optimization → **G11** (PERF-G5-001). Not a remaining protection defect.

## CLI disposition

G5 analytics remain **Python-only** (Facade / `aidatasetkit.trends`). Transform CLI unchanged. No arbitrary expressions.

## Forecasting limitations

Naive and seasonal-naive only. No ARIMA/Prophet/DL. No automatic model selection. No prediction intervals. MAPE undefined at zero actuals.

## Main CI matrix (run 46630332509)

| Cell | Collected | Passed | Failed | Skipped |
|---|---:|---:|---:|---:|
| ubuntu reference | 5105 | 5043 | 0 | 62 |
| ubuntu reference + extras | 5239 | 5195 | 0 | 44 |
| windows reference | 5105 | 5044 | 0 | 61 |
| windows reference + extras | 5239 | 5196 | 0 | 43 |

Package build/install smoke: PASS (Win + Linux).

## Next

G7-W2 (not started). See `docs/cto/G7_CLOSURE_HANDOVER.md`.
