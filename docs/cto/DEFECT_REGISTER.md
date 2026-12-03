# Defect Register

```text
DOCUMENT = DEFECT_REGISTER
UPDATED  = 2026-12-03
SOURCE   = CTO-001 … CTO-032 (G11 final certification)
```

## Severity legend

- **P0** — critical security, data corruption, or unusable core
- **P1** — major incorrect behavior or release-blocking
- **P2** — non-blocking functional/quality
- **P3** — minor

## Software defects

| ID | Severity | Description | Modules | Status |
|---|---|---|---|---|
| DEF-001 | P2 | Broad `except Exception` alleged in SchemaContract | contracts/ | **CLOSED (N/A)** — not present in contracts; loader uses typed catches. CLI/facade/quality broad catches are out of G7-W1 scope (audit S-02). |
| DEF-002 | P2 | Incomplete Unicode / Arabic SchemaContract coverage | tests/unit/test_schema_contract.py | **RESOLVED** |
| DEF-003 | P2 | Affected-row edges under duplicate+null composite keys | contracts/validator.py | **RESOLVED** |
| DEF-004 | P3 | Approximate defect counts in CTO-001 narrative | docs/cto/audit-001/ | **CORRECTED** |
| DEF-005 | P3 | Collect-only conflated with full-run totals | audit reports | **CORRECTED** |
| DEF-006 | P2 | Duplicate DataFrame column labels underspecified in SchemaContract | contracts/validator.py | **RESOLVED** — raises `SchemaError` |
| DEF-007 | P2 | pandas2 golden `schema_contract` key out of canonical `sort_keys` order | examples/audit_churn/expected_audit_semantic.pandas2.json | **RESOLVED** — CI-verified at `2c39c7e`; main certified `4d24109` |

## Open software defects (G7-W1)

None.

## Certification blockers

| ID | Severity | Description | Status |
|---|---|---|---|
| CB-001 | Release-block | GitHub HTTP 403 on push for `almoheetdecrate-hash` | **CLOSED** — collaborator write; branch pushed |
| CB-002 | Release-block | No remote CI green on candidate tip | **CLOSED** — branch 46443795847 on `2c39c7e`; main 46447651116 on `4d24109` |
| CB-003 | Process | G7-W1 residual gaps | **CLOSED** |

## Feature gaps

Tracked in `CAPABILITY_MATRIX.csv` as `PARTIAL` / `MISSING`. Not G7-W1 defects.

## G3 closure

No open G3 certification blockers. PERF-G3-001 **MITIGATED**. Outlier handling owned by **G2**.

## G5 closure

| ID | Severity | Description | Status |
|---|---|---|---|
| PERF-G5-001 | P3 / residual | Large-history walk-forward backtest wall-clock when limits are explicitly raised | **OPEN → G11** — defaults reject ~4k-origin daily class; not a protection defect after CTO-019 gate |

No open P0/P1/P2 G5 certification blockers. Backtest resource protection **PASS**.

## G7 closure

| ID | Severity | Description | Status |
|---|---|---|---|
| PERF-G7-001 | P3 / residual | Large multi-dataset discovery / join profiling under raised limits | **OPEN → G11** |

No open P0/P1/P2 G7 certification blockers. Discovery safety, double-counting, privacy, resource gates **PASS**.

## D-028 closure

No open P0/P1/P2 D-028 certification blockers after CTO-024. Performance residuals remain **PERF-G3-001 / PERF-G5-001 / PERF-G7-001 → G11**.

## G9 closure

No open P0/P1/P2 G9 certification blockers after CTO-026. Context size/trust-boundary residuals are library documentation limits, not defects. G10 residuals are feature/security-closure gaps, not open G9 defects.

## G10 closure

No open P0/P1/P2 G10 certification blockers after CTO-028. Runtime security gates A–E **PASS**. Performance residuals remain **PERF-G3-001 / PERF-G5-001 / PERF-G7-001 → G11**.

## G11 closure / technical debt

| ID | Severity | Description | Status |
|---|---|---|---|
| PERF-G3-001 | P3 / residual | normalize_text / profiling wall-clock at large sizes | **MITIGATED (G11)** — measured; not an SLA |
| PERF-G5-001 | P3 / residual | Large-history walk-forward backtest cost | **MITIGATED (G11)** — prefix-walk + counted-work guard + 4680 equiv |
| PERF-G7-001 | P3 / residual | Large discovery/join under raised limits | **MITIGATED (G11)** — limits preserved; Scenario M measured |
| TD-MYPY-001 | P2 / debt | Whole-package mypy: **112 errors across 31 files** inherited from certified main; recorded in `scripts/mypy_baseline.txt` | **ACCEPTED (CTO-032 Gate C)** — ratchet enforced; G11-touched modules have **0** baseline rows; no blanket first-party ignores; full classification scheduled for post-G12 independent audit. Do **not** claim zero-error type safety. |

No open P0/P1 G11 certification blockers under CTO-032 conditional acceptance of the mypy ratchet.

**G11 certified 2026-12-03** (main `d869408`, main CI 47075000034 16/16). Residuals carried forward, not concealed: TD-MYPY-001 (P14 classification), cooperative deadlines only, chunking ≠ out-of-core, measured-workload-only scale evidence, single-repetition benchmarks, no SLA (R-029).

| ID | Severity | Description | Status |
|---|---|---|---|
| CI-MACOS-001 | P3 / infra | Main CI attempt 1: `macos-latest / py3.12 compatibility` cancelled at 15 min (candidate run 8.5 min) | **CLOSED** — rerun passed; watch for recurrence |


## G12 candidate findings (pre-existing behaviour; for P14 classification)

| ID | Severity (proposed) | Affected | Description | Status |
|---|---|---|---|---|
| DEF-G12-001 | P1 (proposed) | G6-12 `segmentation.api.deterministic_score` | Coerces non-numeric values to NaN and fills NaN with 0 without disclosure; a missing criterion lowers the score silently. Reproduced in `tests/unit/test_g12_w2_business_analytics.py::test_raw_deterministic_score_zero_fill_is_why_inputs_exist`. | **OPEN — P14**; certified behaviour unchanged; G12-05 `prepare_scoring_inputs` avoids it |
| DEF-G12-002 | P2 (proposed) | G3 `group_aggregate` `sum` / G5 `aggregate_by_period` | `sum` over a group whose values are all missing returns 0 rather than null; partial groups sum observed values without a flag. | **OPEN — P14**; `financial_trend` guards (period totals `None` unless fully observed) |
| DEF-G12-003 | P3 (proposed) | G5 `compare_segments` and other results | `to_dict()` serialises evidence only (no result values), so a G9 context built from it carries no numbers. | **MITIGATED (G12-10)** — `result_payload` attaches the bounded result table; no schema change |

### CTO-035 pre-merge triage (2026-12-03)

Reproduced on pre-G12 main `df0d437`: DEF-G12-001 `[4.0, NaN, "bad"]` → `[4.0, 0.0, 0.0]`; DEF-G12-002 monthly sum of `[NaN]` → `0.0`; DEF-G12-003 `a_value` absent from `to_dict()`. Files untouched by G12. Classified as **confirmed functional defects** (not technical debt); G12 paths avoid (001), guard (002) or mitigate (003). Detail: `docs/evidence/G12_FINAL_CERTIFICATION_SEAL.md`.
