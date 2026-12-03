# Release Readiness Decision (CTO-036)

```text
RELEASE_READY         = NO
RECOMMENDATION        = NO-GO. Upholds the CTO decision in CTO-036 §1
RUNTIME_SHA           = 14b4003eca068b72db9e91ca233bbf86af6449ec
RUNTIME_CHANGES       = NONE
CTO_DECISION_REQUIRED = YES: remediation authorization, the suspension proposal, and the severity of TD-MYPY-002
REVIEWER              = Claude Opus 5.5; same model family as the implementer
```

## Why the answer is no

**16 open release-blocking defects:**
- 14 at P1.
- 2 at P2: ARCH-001 and TD-MYPY-002. Each one makes a certified, documented feature fail outright.

They fall into four groups:

| Area | Blocking findings | What a user would experience |
|---|---|---|
| Privacy | AI-002 | E-mails, phone numbers, national IDs and names placed in result tables reach the default AI context, then any LLM it is forwarded to. |
| Truth classes | AI-001 | Unvalidated candidate joins are presented to an agent as verified relationships. |
| Silent wrong numbers | NUM-001, NUM-003, NUM-005, NUM-006, NUM-008, NUM-009, NEW-NUMOTHER-001 | Revenue rows vanish, duplicate keys inflate changes to +10900 %, a perfect association reads as 0.8, a slope reads 1.6 instead of 1.0, text is "summed" by concatenation. All of these carry a `valid` / `verified` status and no warning. |
| Resource safety | SEC-001, SEC-002, SEC-003, SEC-018, NEW-TYPE-001 | Small crafted files (xlsx, Parquet, Feather), or pivot and join shapes, allocate hundreds of MB to GB before a limit applies. One forged xlsx header silently truncates the data. |
| Contracts | ARCH-001, TD-MYPY-002 | The `transform` CLI never works. XML/YAML limit refusals surface as an internal `TypeError`. |

## What is ready

- **Core statistics, ML metrics and leakage protections:** 30 of 30 independent reference re-checks matched.
- **Determinism:** byte-identical results across processes.
- **SQLite read-only access and injection protection.**
- **No unsafe deserialisation or dynamic code.**
- **XML entity protection and the restricted YAML parser.**
- **Join-explosion protection**, except bool-vs-int keys.
- **Path and publication safety, temporary storage, and the audit-artifact privacy defaults.**
- **Test suite:** 6309 passed, 43 skipped. The 4 failures came from the reviewer's `/tmp` quota and pass on re-run.
- **Main CI 16/16** on 14b4003.

## Gates

| Gate | Result |
|---|---|
| NUMERICAL_VERIFICATION_GATE | FAIL |
| SECURITY_VERIFICATION_GATE | FAIL |
| PRIVACY_GATE | FAIL |
| DEPENDENCY_ADVISORY_GATE | CONDITIONAL PASS |
| PARQUET_FEATHER_GATE | FAIL |
| TYPECHECK_DEBT_GATE | FAIL |
| DATASET_MANIFEST_GATE | FAIL as an execution basis; PASS as a planning draft |
| Real datasets actually tested | 0 |

## Conditions for a future GO

1. R1–R7 of `REMEDIATION_MASTER_PLAN.md` have exited.
2. 0 open P0/P1, and 0 release-blocking P2.
3. The 38 suspended capabilities are re-certified on the exact main SHA, with CI 16/16.
4. Stage A of the real-world validation is executed against independent oracles.
5. **An independent review by a different model family, or a human,** at least of the R1 privacy and resource work and the R2 numerical work. This review does not meet that bar.
