# P14 Consolidated Defect Register (internal pass)

```text
FROZEN_RUNTIME   = 14b4003eca068b72db9e91ca233bbf86af6449ec (aidatasetkit/ identical at d50fee3 and 350c9fe)
PASS             = INTERNAL SELF-REVIEW by the implementation owner (Claude) — NOT independent
MODE             = read-only discovery; no runtime change; no promotion or demotion
SEVERITY         = proposed; CTO reconciles after independent review
SOURCES          = ARCHITECTURE_REVIEW.md (ARCH/AI/LEG), SECURITY_REVIEW.md (SEC),
                   annex/NUMERICAL_AUDIT.md (NUM), TECHNICAL_DEBT_REGISTER.md (TD-MYPY),
                   PERFORMANCE_REVIEW.md (PERF), P13 report (P13-F), docs/cto/DEFECT_REGISTER.md (DEF-G12)
```

Full finding records (location, reproduction, evidence, expected/actual, impact, remediation, acceptance criterion) are in the source documents; the probe that reproduces each one is under `annex/probes/`. Duplicates found by more than one reviewer are merged under the first ID.

## Totals (unique confirmed findings)

| Severity | Confirmed | Suspected | Accepted limitations |
|---|---|---|---|
| P0 | 0 | 0 | 0 |
| P1 | 16 | 0 | 0 |
| P2 | 17 | 1 | 1 |
| P3 | 29 | 5 | 13 |

## P1 — confirmed (block release until resolved or formally accepted)

| ID | Area / capability | Statement | Verified by integrator |
|---|---|---|---|
| DEF-G12-001 | G6-12 | `deterministic_score` turns missing and non-numeric inputs into 0 silently. | yes (on `df0d437`) |
| ARCH-001 | CLI `transform` (G3-17) | Every `aidatasetkit transform` run fails: `LoadedTable` is passed where a DataFrame is required. No CLI test covers it. | **yes** — `ValidationError: TransformPipeline.run requires a DataFrame` |
| AI-001 | G9-06, G7-08, G12-13 | `build_analytical_context(relationships=<discovery report>)` labels candidate relationships `verified_relationship` by default. (`build_multi_dataset_context` sets the kind correctly.) | — |
| AI-002 (= SEC-008) | G9-08, G2-20, **G12-10** | Context redaction is exact-key only; `result_payload` rows sit under `results`, so PII columns (e-mail, national ID) pass verbatim. | **yes** — e-mail and national ID leaked |
| TD-MYPY-002 | G1-10, G1-11, G1-26 | XML/YAML over `max_records` raise builtin `TypeError` (missing constructor arguments) instead of `RecordLimitError`. | **yes** |
| NUM-001 | G4-07, G12-03 | Cramér's V / chi² on 2×2 use Yates correction silently (perfect association V = 0.9 vs 1.0). | **yes** |
| NUM-002 | G5-07, G12-02, G12-08 | `detect_trend` calls series with large offset or tiny scale "constant" (slope 0). | — |
| NUM-003 | G5-07, G5-09 | NaN dropped then re-indexed: time compressed (slope 1.6 vs 1.0; seasonality 0.593 vs 1.0). | — |
| NUM-004 | G5-15 | `backtest_forecast` 0/11 valid evaluations for month-end, weekly, intraday data. | — |
| NUM-005 | G5-01 | `period_over_period` cross-joins duplicate (period, group) rows; missing `group_by` compares regions (+10900 %). | — |
| NUM-006 | G3-13, G5-06, G7-09 | `sum` on a text column concatenates strings ("100"+"200" = "100200"). | — |
| NUM-007 | G7-09 | `cross_dataset_aggregate` sums a dimension-side column once per fact row (3000 vs 1000). | — |
| NUM-008 | G5-01, G5-12, G5-13 | `compare_periods`/`before_after`/`actual_vs_target` sum around missing values; −50 % reported `valid`. | — |
| NUM-009 | G5-06, **G12-06** | Rows with a null `group_by` key are dropped silently; in `financial_trend` a 1000 revenue row vanished without an incomplete flag or warning. | **yes** |
| SEC-001 | G1-04, G1-26 | `.xlsx` with an understated dimension block loads truncated (5000 → 1 row), bypassing row/cell limits. | — |
| SEC-002 | G1-04, G1-26 | `.xlsx` decompression bomb: 384 KB file → 845 MB RSS before the field limit fires; byte limit counts compressed size. | — |

## P2 — confirmed

DEF-G12-002 (all-missing `sum` = 0; G3-12/13/14, G5-06, G7-09) · ARCH-002 (≈187 raw `ValueError`/`TypeError` instead of library errors; G10-09) · ARCH-003 (`run_record` records 6 of ~46 facade operations; G10-04/05) · AI-003 (redaction destroys numeric lists and `*_value` keys without notice) · TD-MYPY-004 (string passed as `limitations` becomes a list of characters and over-omits sections) · TD-MYPY-005 = NUM-010 (infinite inputs give NaN/−inf percentage changes marked `valid`) · NUM-011 (degenerate t-test/Mann–Whitney return `ok` with ±inf/NaN) · NUM-012 (z-score anomaly cannot flag anything for n ≤ 10 yet reports `valid`) · NUM-013 (`week_anchor="MON"` means Tuesday–Monday weeks) · NUM-014 (constant column VIF = 1.0) · NUM-015 (float-noise column scaled to ±1.41) · NUM-016 (`weighted_metric(median)` returns a weighted mean; accepts negative weights, inf) · NUM-017 (`composite_metric` `ok` with NaN; unknown `reduce` accepted) · SEC-003 (two-index pivot cartesian blow-up not projected) · SEC-004 (XML parsed whole before record limit: 60 MB → 1.4 GB) · SEC-006 (process-wide CSV field-size limit races under concurrency) · SEC-010 (formula injection in Excel/CSV exports).

Suspected P2: SEC-018 (Parquet/Feather limits not probed — pyarrow absent in review venv).

## P3 — confirmed

DEF-G12-003 (mitigated) · ARCH-004 = P13-F01 (facade size, `**kwargs → Any`, target required) · ARCH-005 (duplicated helpers; divergent JSON cell converters) · ARCH-006 = P13-F02 (`ContextResourceLimitError` attribute names) · ARCH-007 (transform/trends depend on evidence for hashing) · ARCH-008 (boundary test declares a non-existent layer; missing pair rules) · ARCH-009 (5–6 aggregation paths agree today) · ARCH-010 (18 functions ≥ 120 lines) · ARCH-011 (`canonical()` merges `1` and `"1"` keys) · AI-004 (fixed omission order over-drops) · AI-005 (budget floor 1024 below empty-context size 1853) · AI-006 (caller may relabel truth class) · LEG-001 (main's text summary stringifies non-text values) · TD-MYPY-003 (YAML `max_records` off by one) · TD-MYPY-006 (`percentile_ranks(method="ordinal")` raises `KeyError`) · NUM-018, NUM-019, NUM-020, NUM-021, NUM-029 · SEC-005, SEC-007, SEC-009, SEC-011, SEC-012, SEC-013, SEC-014 · PERF-005 (multi-value frequencies 13.3 s at 1M) · P13-F03 (dashboard/exports not re-exported).

Suspected P3: NUM-022…025 (see numerical annex), PERF-007.

## Accepted limitations (documented, not defects)

SEC-015 / PERF-004 cooperative deadlines (P2) · SEC-016 dataset text reaches the context unfiltered (P3) · SEC-017 manifest proves integrity not authorship (P3) · ARCH-012, AI-008, LEG-002 · NUM-026…028 · PERF-001/002/003/006/008.

## Findings that touch capabilities certified in G12 (CTO decision required)

| Capability | Finding | Nature |
|---|---|---|
| G12-10 AI-ready context | AI-002 | **New G12 code** (`result_payload`) exposes PII columns under the key-based G9 redaction; the W4 test checked an e-mail in an input dataset, not inside a result table. |
| G12-06 Revenue/cost/margin | NUM-009 | **G12 path** inherits the G5 null-group drop; `financial_trend` does not count or flag those rows. |
| G12-02, G12-08 | NUM-002 | reused G5 `detect_trend` engine defect. |
| G12-03 | NUM-001 | reused G4 association engine defect (the G12-03 scenario uses `compare_segments` + Mann–Whitney, which were verified correct). |
| G12-13 | AI-001 | only via the generic builder; the G12 entry point labels kinds correctly. |

The internal reviewer did **not** change the capability register. Whether G12-10 and G12-06 should remain VERIFIED_COMPLETE pending remediation is a CTO decision.
