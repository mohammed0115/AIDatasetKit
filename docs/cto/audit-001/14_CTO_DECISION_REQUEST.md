# 14 — CTO Decision Request

## Decisions required from CTO + Product Owner

### D1 — Remote write access for G7-W1

**Ask:** Authorize a write-capable GitHub identity (repo owner) to push `g7-w1-schema-contract` and open CI.

**Why:** Local tip `ec6c559` cannot be certified without remote CI; current identity gets HTTP 403.

**Options:** (a) Owner pushes branch (b) Grant collaborator write (c) Abandon branch and recreate under owner account.

### D2 — Status language for six G7 rows

**Ask:** Until CI seal, treat G7-02/05/06/07/11/13 as **IMPLEMENTED_UNCERTIFIED**, not `SUPPORTED_AND_TESTED` in external claims.

**Why:** Audit docs on the branch already say SAT; that overstates certification.

### D3 — Accept residual G7 gaps or require follow-up wave

Gaps: Unicode tests, `merge_verdicts` unit test, duplicate column labels, contracts-native resource policy.

**Options:** (a) Accept as known limitations for seal (b) Require G7-W1.1 patch before merge.

### D4 — Next authorized development wave

Auditor recommendation: **after G7-W1 seal → G3-W1 transforms**.

Alternative if PO prioritizes Masari multi-dataset: G7-W2 joins immediately after seal (still needs G3 soon).

### D5 — Scope freeze

Confirm no expansion into CV/HPO/AutoML/deep learning until G3/G5/G7 approved path completes.

## Auditor final gate

```text
FINAL_GATE = CONDITIONAL PASS
```

Meaning: investigation complete and trustworthy; **library not production-ready**; **G7-W1 not certified**; development must wait for explicit PO authorization.

## Stop

No implementation, merge, push, or tag performed by this audit beyond creating `docs/cto/audit-001/*` reports as directed.
