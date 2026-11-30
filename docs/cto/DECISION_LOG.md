# Decision Log

```text
DOCUMENT = DECISION_LOG
UPDATED  = 2026-11-30
```

| ID | Date | Decision | Authority | Status |
|---|---|---|---|---|
| D-001 | 2026-11-29 | Certified baseline is `main` @ `cc748fa` (115/232) | CTO-001 | ACCEPTED |
| D-002 | 2026-11-29 | Capability denominator remains **232** | Approved register | ACCEPTED |
| D-003 | 2026-11-29 | G7-W1 gate = CONDITIONAL PASS pending push/CI | CTO-001 | ACCEPTED |
| D-004 | 2026-11-30 | HTTP 403 classified as **certification blocker**, not P0 software vuln | CTO-002 P0-B | ACCEPTED |
| D-005 | 2026-11-30 | Authoritative test totals = JUnit **5034** (4982 pass + 52 skip) | CTO-002 P0-B | ACCEPTED |
| D-006 | 2026-11-30 | First authorized wave after plan = **P0-D G7-W1 closure** (process), then **G3-W1** for code | CTO-002 §28 | PENDING PO/CTO GO |
| D-007 | 2026-11-30 | Parallel workstreams require explicit CTO authorization before start | Directive §21 | RULE |
| D-008 | 2026-11-30 | Optional ML (CV, HPO, boosting libs, DL, persistence) = **extension proposals**, not auto-scope | Directive §12 | RULE |
| D-009 | — | Merge `g7-w1-schema-contract` → `main` | PO + CTO | **NOT AUTHORIZED** |
| D-010 | — | Publish / tag / PyPI | PO + CTO | **NOT AUTHORIZED** |
| D-011 | — | Start G3-W1 implementation | PO + CTO | **AWAITING GO** |
| D-012 | 2026-11-30 | CTO-003 GO for P0-D / G7-W1-CLOSE | CTO | ACCEPTED |
| D-013 | 2026-11-30 | Fix G7-W1 P2 residuals (Unicode, key edges, duplicate labels); close DEF-001 as N/A to contracts | Eng + CTO-003 policy | EXECUTED |
| D-014 | 2026-11-30 | Do not promote 6 G7 IDs to VERIFIED_COMPLETE until remote CI seal | Directive §14 | RULE |
| D-015 | 2026-11-30 | Stop at BLOCKED_REMOTE_CI when push 403 persists | Directive §11 | ACTIVE |
| D-016 | 2026-11-30 | CTO-004: G7 merge NO-GO; G3-W1 CONDITIONAL GO on independent branch from main | CTO | ACCEPTED |
| D-017 | 2026-11-30 | G3-W1 has no hard dependency on G7-W1 SchemaContract | Eng verification | ACCEPTED |
| D-018 | 2026-11-30 | No G3 capability promotion in W1; no facade/artifact-schema edits on G3 branch | CTO-004 | RULE |
| D-019 | 2026-11-30 | Declared allowed_values may appear in contract metadata; cells must not | Track A privacy | DOCUMENTED |
| D-020 | 2026-11-30 | CTO-005 GO for G3-W2 after OBS-001 investigation | CTO | ACCEPTED |
| D-021 | 2026-11-30 | OBS-001 = CONFIRMED_ENVIRONMENTAL_FLAKE; no threshold change | Eng | ACCEPTED |
| D-022 | 2026-11-30 | Filter/derive literals redacted in default transform evidence | Eng | RULE |
| D-023 | 2026-11-30 | G3 capability promotion deferred to G3-W5 | Directive | RULE |
| D-024 | 2026-11-30 | CTO-006 GO for G3-W3 data cleaning | CTO | ACCEPTED |
| D-025 | 2026-11-30 | Outliers / G3-05 scaling deferred (not W3 register cleaning) | Eng | ACCEPTED |
| D-026 | 2026-11-30 | parse_dates requires explicit format; no locale numeric guessing | Eng | RULE |
