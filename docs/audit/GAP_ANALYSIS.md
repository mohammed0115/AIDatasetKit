# Gap Analysis (internal, pre-independent)

## 1. Capability coverage

| Measure | Value |
|---|---|
| Applicable capabilities | 232 (16 G0 + 216 matrix rows; 5 OUT_OF_SCOPE and 1 DEFERRED excluded) |
| Certified on main | 232 |
| Test files cited and present in the frozen tree | 215 capabilities |
| Evidenced by CI job, test function name or report only | 17 (`EVIDENCE_NOT_FILE_LINKED`): G1-26, G2-16, G3-16, G8-22, G9-03, G9-09, G10-22, G10-31, G11-06, G11-12, G11-14, G11-16, G11-17, G11-19, G11-20, G12-12, G12-14 |
| Capabilities carrying at least one open finding | 58 |
| Capabilities with a referenced test file that does not exist | 0 |

No approved capability is missing. The gaps are in **correctness under real data shapes**, **resource enforcement order**, **privacy of agent payloads** and **error typing**, not in feature presence.

## 2. Why the defects escaped the certified tests

| Pattern | Examples | Test-quality gap |
|---|---|---|
| Fixtures avoid missing values, infinities, duplicates and offsets | NUM-002/003/005/008/009/010, DEF-G12-001/002 | No property-based or adversarial fixtures per numerical engine |
| Self-consistency instead of reference values | NUM-001 (Yates), NUM-016 (median) | Several engines compared to their own formula, not scipy |
| Date anchors chosen to be convenient | NUM-004 (month-start only), NUM-013 | No month-end/weekly/intraday backtest fixtures |
| Limits tested on CSV only | SEC-001/002/004/005, TD-MYPY-002 | No per-format limit matrix (xlsx, xml, yaml, json) |
| CLI path untested | ARCH-001 | `transform` subcommand has no integration test |
| Privacy tested on input frames, not on result payloads | AI-002 | No PII canary test through `result_payload` / context |
| Type checker errors baselined, not triaged | TD-MYPY-002/004/005 | Ratchet stops growth but hid 11 functional errors |

## 3. Gaps against CTO-033 §17 mathematical scope

| Area | Status |
|---|---|
| Summaries, variance/std, quantiles, correlations, t-test, Mann–Whitney (non-degenerate) | matched references |
| Effect sizes / association | NUM-001 (Yates), NUM-019 |
| Missing-value semantics | multiple P1/P2 (see register) |
| Aggregation | DEF-G12-002, NUM-006, NUM-007, NUM-009 |
| Scoring / normalisation | DEF-G12-001, NUM-015, NUM-016, NUM-017, TD-MYPY-006 |
| Forecasting / backtesting | NUM-004; MAE/RMSE match sklearn where evaluated |
| Evaluation metrics, ML preprocessing, leakage | matched sklearn; train-only fit confirmed |
| Relationship cardinality / joins | join explosion refused before merge (verified); NUM-007 dimension-side sum; SEC-003 pivot blow-up |

## 4. Gaps outside the capability register (not new scope)

- No advisory scan of dependencies was possible (tool absent) — AUD-12 incomplete.
- Parquet/Feather limits not probed (pyarrow absent in the review environment) — SEC-018 suspected.
- Real-world validation not started (0 datasets).
- Independent review not started.
