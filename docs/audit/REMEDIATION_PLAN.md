# Remediation Plan (proposal — NOT started)

Remediation begins only after CTO reconciliation of the independent review (CTO-033 §25). Each item follows: reproduce → failing regression test → root cause → smallest correct fix → targeted tests → affected analytical results → full regression → evidence update. Golden expectations are never edited to match defective output.

## Wave R1 — P1 (release blockers)

| Order | IDs | Fix outline | Acceptance criterion |
|---|---|---|---|
| 1 | AI-002/SEC-008, AI-003 | Value-aware redaction for agent payloads: redact text cells in `results` by default unless the column is declared safe; never stringify numbers; record redaction counts | PII canary test through every payload path finds nothing; numeric results unchanged |
| 2 | NUM-009 | Count and report rows dropped for null group keys in `aggregate_by_period`; `financial_trend` flags affected periods incomplete | 1000-revenue null-group fixture: row counted in `rows_missing_group`-style metric and period flagged |
| 3 | AI-001 | Derive relationships kind from payload content in the generic builder | discovery report ⇒ `candidate_relationship` |
| 4 | ARCH-001 | Pass `loaded.frame` in CLI `transform`; add CLI integration test | valid recipe exits 0 and writes output + lineage |
| 5 | TD-MYPY-002 | Construct `RecordLimitError` with all fields in XML/YAML readers | over-limit XML/YAML raise `RecordLimitError` with `limit_name="max_records"` |
| 6 | SEC-001, SEC-002 | Verify real sheet extent vs declared dimension; bound uncompressed size / cell length during xlsx read | truncated-dimension and bomb fixtures refused with structured errors; peak RSS bounded |
| 7 | DEF-G12-001 | `deterministic_score`: refuse non-numeric and missing (or require an explicit policy) — certified behaviour change needs CTO approval | `[4, NaN, "bad"]` raises or follows an explicit policy; no silent 0 |
| 8 | NUM-001 | Report uncorrected Cramér's V (match scipy) and state Yates explicitly | V matches `scipy.stats.contingency.association` |
| 9 | NUM-002, NUM-003 | Relative/absolute tolerance for constant check; regress on the real time axis instead of re-indexing | slopes match `linregress` on offset, tiny-scale and gapped fixtures |
| 10 | NUM-004 | Align backtest actuals by period, not label string | month-end/weekly/intraday fixtures produce valid evaluations matching sklearn MAE |
| 11 | NUM-005 | Refuse duplicate (period, group) keys in `period_over_period` | duplicate fixture refused with a clear message |
| 12 | NUM-006 | Refuse `sum`/`mean` on non-numeric columns | text column `sum` raises `ValidationError` |
| 13 | NUM-007 | Refuse aggregating dimension-side columns over a one-to-many fact join | credit-limit fixture refused or computed at dimension grain (1000) |
| 14 | NUM-008 | Partial-missing periods produce `None` with a status, consistent with `missing_never_zero_coerced` | −50 % fixture no longer `valid` |

## Wave R2 — P2

DEF-G12-002 (`sum` with `min_count=1` + observed counts), ARCH-002 (map built-in errors to library errors at public boundaries), ARCH-003 (run records for all facade operations), TD-MYPY-004, TD-MYPY-005/NUM-010, NUM-011…017, SEC-003, SEC-004, SEC-006, SEC-010, SEC-018 (probe with pyarrow first).

## Wave R3 — P3 and debt

Remaining P3 findings; mypy categories INCORRECT_ANNOTATION / STUB / CONTRACT / MAINTAINABILITY toward zero first-party errors without blanket ignores; ARCH-005/007/008 consolidation; LEG-001 (fresh implementation on main with the legacy branch's three adversarial tests).

## Re-certification

After R1, re-run the affected capabilities' acceptance tests on main CI and record a remediation evidence report per wave. Capabilities whose certification the CTO suspends (candidates: G12-10, G12-06) are re-promoted only after their R1 items pass.
