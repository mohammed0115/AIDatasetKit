# Generation II W11 — report

**Branch:** `gen2-w11`, fast-forwarded to `main` at `082069a` on 2026-12-11.

## Scope

W11 covered the findings still open after the W10 re-run, plus the Gate 8 review corrections.

| Decision | Change |
|---|---|
| D-119 | Leakage signal `date_difference` |
| D-120 | Opt-in metrics `average_precision`, `roc_auc_ovr` |
| D-121..D-125 | Hygiene checks: date text, implausible future year, duplicate / one-to-one / complementary columns, rare levels, URL, free text, mojibake; class-weight advice; seeded ETS |
| D-126 | Gate 8 corrections (see `CHANGELOG.md`) |

## Gates

| Gate | Result |
|---|---|
| 1–3 Scientific, architectural, mathematical | References and analytic tests in `tests/unit/test_g2_w11_gaps.py` |
| 4, 6 CI | 16/16 green at `082069a` (run 48826066288; `main` run 48829641253) |
| 5 Scientific evaluation | Experiments 01, 07, 08, 09, 11 and 13 re-run on the candidate. The real leaks are still errors (`DATE_DIED`, `reservation_status`, `AQI`, `meter_sale_price`, `procedure_area`). |
| 7 Integration | Capability fingerprint chain extended; golden fixtures regenerated on pandas 2 and 3 |
| 8 Independent review | First pass **BLOCK**, with 5 defects: statistical certainty without corroboration, head-sample coercion, ±1 labels as sentinels, NaN group keys, one-row relabelling. All 5 were fixed. Re-gate **PASS WITH FIXES**: one minor defect (a numeric relabelling of a binary target was downgraded), also fixed. |
| 9 Certification | CTO decision D-126 recorded; merged to `main` |

## Residual risks

- A perfectly separating numeric column with a neutral name is now a warning. It is still reported, needs review and appears in the CV caveats.
- Disk-backed and minimum-stack behaviour of the hygiene checks on integers beyond the float range is handled by skipping the column, not by analysing it.
