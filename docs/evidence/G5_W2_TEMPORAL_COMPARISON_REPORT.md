# G5-W2 Temporal Comparison Report

```text
WAVE                         = G5-W2
BRANCH                       = g5-w2-temporal-comparison
CERTIFIED_STARTING_MAIN      = 4bc67364479e050cba141c57c9d0c39a1dbd4ff0
G5_W1_CI_VERIFIED_SHA        = 5c2024bb5f00a6f58111cb4806d92a0792ebada1
G5_W1_CI_RUN                 = 46586745997 (success, 10/10)
G5_W1_FINAL_GATE             = PASS
G5_W2_STARTING_SHA           = ae26724a3cc0c66304dd5a0e5687e4e87e70e9b9
CANDIDATE_CODE_SHA           = 6770aba76fc2566881cd5c356768c0575e9c5d22
REMOTE_CI_RUN                = 46588547531 (success, 10/10)
MAIN_MERGED                  = NO
CAPABILITIES_PROMOTED        = 0
FINAL_GATE                   = PASS
```

## G5-W1 gate closure

Remote CI on `5c2024b` completed **success** for all 10 matrix jobs (Windows/Linux × min/reference/extras + package smoke). Evidence sealed on `ae26724`.

## Implemented IDs (local, uncertified)

| ID | Status | API |
|---|---|---|
| G5-01 | LOCAL_COMPLETE | `period_over_period`, `compare_periods` |
| G5-02 | LOCAL_COMPLETE | `absolute_change` (+ table columns) |
| G5-03 | LOCAL_COMPLETE | `percentage_change` (+ table columns) |
| G5-12 | LOCAL_COMPLETE | `before_after` |
| G5-13 | LOCAL_COMPLETE | `actual_vs_target` |
| G5-14 | LOCAL_COMPLETE | zero-baseline undefined %; missing ≠ zero; incomplete fairness flag |

## Comparison policies

- Absolute: `comparison - baseline`.
- Percentage: `100 * (comparison - baseline) / baseline` when baseline ≠ 0 and finite.
- Zero baseline → `percentage_status=undefined_zero_baseline` (absolute still valid).
- Negative baseline → signed relative change + warning `negative_baseline_signed_relative_change`.
- Missing baseline/comparison → structured undefined statuses; never coerced to 0.
- Incomplete periods → `comparison_fairness=incomplete` + warning.
- Alignment via G3 `apply_join` (no second join engine).

## Reused components

- G5-W1 `PeriodSpec` / period shift labels / `aggregate_by_period` (e2e).
- G3 `apply_join` / `join_tables_operation` / `TransformLimits`.
- `dataset_fingerprint` for provenance.

## Scenario results

| Scenario | Result |
|---|---|
| A monthly decline 100k→80k | PASS (−20k, −20%) |
| B zero baseline | PASS (abs OK; % undefined) |
| C missing period | PASS (missing ≠ zero) |
| D branch groups | PASS (independent %) |
| E negative baseline | PASS (signed % + warning) |
| F incomplete month flag | PASS |
| G G3→W1→W2 e2e | PASS |

## Tests

Focused + regression: **319 passed / 0 failed / 0 skipped**
(`trends` W1+W2, transform W5/reshape, SchemaContract, statistics engine, architecture).

## Performance (local — not SLA)

```text
n=1_000     agg~0.02s  cmp~0.08s  out~852
n=100_000   agg~0.08s  cmp~0.20s  out~3200
```

## G5-15 forecasting investigation (read-only)

| Question | Finding |
|---|---|
| Original definition | Matrix: “Forecasting”; implementation note “not claimed (README: time series not supported)” |
| In 232 register? | **Yes** — remains a denominator row (`MISSING`) |
| Existing code | **None** |
| Roadmap / master plan | Forecasting **outside G5** unless separate authorization |
| Basic vs ML | A minimal deterministic naive / seasonal-naive could satisfy a narrow reading; ARIMA/Prophet/DL are out |
| Deps | No forecasting libs present; installing statsmodels/prophet **not** authorized here |
| Recommendation | **Keep G5-15 in denominator.** Do **not** implement in W2/W3 without CTO GO. Prefer either (a) dedicated authorized mini-wave for naive/seasonal-naive with explicit contracts and no new deps beyond numpy/pandas, or (b) PO decision to mark `OUT_OF_SCOPE`/`DEFERRED` without shrinking 232. **Do not declare G5 fully complete while G5-15 remains uncertified.** |

## Remaining

- G5-04,05,07,08,09 → W3
- G5-10,11 + facade/CLI → W4
- G5-15 → separate auth
- No main merge / no promotion
