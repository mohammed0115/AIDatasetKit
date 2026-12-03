# G12-W2 Report — Business Analytics

```text
DIRECTIVE              = CTO-033 §10 / CTO-034 §6
WAVE                   = G12-W2
STARTING_SHA           = df0d43731989054fcbd3baa23d12fdb1caa1590d
CANDIDATE_BRANCH       = g12-functional-closure
CAPABILITY_IDS         = G12-02, G12-03, G12-05, G12-06, G12-08
STATUS                 = IMPLEMENTED_UNCERTIFIED
GATE                   = PASS (internal acceptance)
```

## Implementation summary

| ID | What was missing | Resolution |
|---|---|---|
| G12-02 History / patterns | Audit-001 predates G5. | **Reuse only**: `aggregate_by_period`, `detect_trend`, `period_over_period` (G5). Acceptance scenario added. |
| G12-03 Success vs unsuccessful | Audit-001 predates G5/G4 comparison. | **Reuse only**: `compare_segments` (descriptive, `descriptive_not_causal`) + `mann_whitney_u` (G4). |
| G12-05 Deterministic scoring inputs | Raw `deterministic_score` mixes units and counts a missing value as 0. | **New** `prepare_scoring_inputs` (`aidatasetkit/segmentation/scoring_inputs.py`): explicit direction, percentile (G6 `percentile_ranks`) or min-max scaling to 0–100, missing = refuse or exclude-and-report, weights validated and normalised, then G6 `deterministic_score`. |
| G12-06 Revenue / cost / margin | No margin definition; zero denominators; `sum` of missing = 0. | **New** `financial_trend` (`aidatasetkit/trends/financial.py`) over G5 `aggregate_by_period` (which reuses G3 group-aggregate). |
| G12-08 Content performance | Audit-001 predates G5. | **Reuse only**: weekly `aggregate_by_period` by format, `compare_segments`, W1 `multi_value_frequencies` for tags. |

Facade delegates added: `financial_trend`, `prepare_scoring_inputs`.

## Financial definitions (G12-06)

| Concern | Rule |
|---|---|
| Margin | `margin = revenue − cost`; `margin_ratio = margin / revenue`. |
| Zero denominator | Revenue 0 → `margin_ratio = None`, period listed in `zero_revenue_periods`; never `inf`. |
| Missing observations | A period total is `None` unless **every** row of the period carries the amount (pandas `sum` skips NaN and returns 0 for none — would overstate margin). Period flagged `incomplete`. |
| Missing periods | `missing_periods='complete'` inserts gaps with `None` totals and `missing_period=True`. |
| Negative values | Kept (refunds/credits) and counted (`negative_revenue_rows`, `negative_cost_rows`). |
| Currency | `currency_column` must hold one currency in scope; mixed or missing → refused; grouping by currency makes each currency its own scope; never converted. |
| Non-numeric / infinite | Refused. |
| Claim level | Historical description; not forecast, not causal (stated limitations). |

## Scoring inputs (G12-05)

Direction explicit (`higher`/`lower`); constant criterion refused under min-max; weights finite, non-negative, positive sum, normalised so the score is on 0–100; limitation text: "not probabilities of success". Percentile inputs are relative to the scored rows (stated).

## Tests — `tests/unit/test_g12_w2_business_analytics.py` (17)

Independent expected values in comments, e.g.:

- Jan revenue 150, cost 90, margin 60, ratio 0.4; Feb ratio `None` (zero revenue); Apr cost unknown (one missing) → margin `None`.
- OLS slope of wins 1,1,2,1 on 0..3 = 0.1 (Sxy 0.5 / Sxx 5).
- Mann–Whitney complete separation n=5 vs 3: U = 0, exact two-sided p = 2/C(8,3) = 2/56.
- Percentile ties 5,5,1,9 → 62.5, 62.5, 25, 100; min-max years 1..10 → 0, 33.3, 66.7, 100.
- Content: video weekly views 1000/1400/1200; video mean 1200 vs article 500; engagement rate 350/4600.

## Gates

| Gate | Result |
|---|---|
| Scientific correctness | PASS — hand-computed expectations; exact Mann–Whitney p; no causal wording. |
| Security | PASS — no expressions evaluated; declarative parameters only. |
| Privacy | PASS — `to_dict` aggregates only. |
| Performance | PASS — reuses bounded G5 engine (`TemporalLimits`); benchmark case `financial_trend`. |
| Compatibility | PASS — no schema change; no new dependency. |
| Architecture | PASS — no new aggregation/scoring engine; boundaries test green. |
| Typing | PASS — ratchet unchanged. |

## Findings recorded for P14 (pre-existing, not changed here)

- **DEF-G12-001** (G6-12 `deterministic_score`): coerces non-numeric to NaN and fills NaN with 0 silently. Demonstrated by `test_raw_deterministic_score_zero_fill_is_why_inputs_exist`. Certified behaviour preserved; G12-05 path avoids it.
- **DEF-G12-002** (G3 `group_aggregate` / G5 `aggregate_by_period`): `sum` over an all-missing group returns 0, not null. `financial_trend` guards against it; other callers are exposed.
