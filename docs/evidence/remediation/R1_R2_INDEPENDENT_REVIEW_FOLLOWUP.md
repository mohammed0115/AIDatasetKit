# R1 + R2 independent review: integrator follow-up

| Field | Value |
|---|---|
| Reviewer | Grok 4.7 (different model family), via Cursor |
| Review branch | `review/r1-r2-independent` @ `ab712a4` (pushed) |
| Candidate reviewed | `b6d9eb8` |
| REVIEW_VERDICT | ACCEPT_WITH_FINDINGS |
| Claims | 58: VERIFIED 56, PARTIAL 2 (C004 AI-001, C005 AI-002), REFUTED 0, REGRESSION 0, UNVERIFIABLE 0 |
| Fix commit | `2123295` on `r2-candidate` |

## Reproduction by the integrator

All five reviewer scripts were run unchanged on the candidate (reference and minimum stacks) and on baseline `29a0f99`:
every finding reproduced as described. RV-003 and RV-004 also exist on the baseline (pre-existing).

## Disposition (all recorded in OPEN_FINDINGS_REGISTER.csv, unfiltered)

| ID | Reviewer severity | Status | Notes |
|---|---|---|---|
| RV-001 | P1 | FIXED `2123295` | Inferred-measure cells that are whole numbers of >= 9 digits are redacted and scrubbed from evidence (int and float text forms). Declared measures unchanged. |
| RV-002 | P1 | FIXED `2123295` | Verified only with the full report shape and an explicit empty `violations`. Residual: a hand-forged complete mapping is still believed (documented in limitations.md). |
| RV-003 | P2 | FIXED `2123295` | Text under an unqualified `name` key is redacted; structural names kept. |
| RV-004 | P3 | DUPLICATE of NEW-R2A-002 | Open, R3. |
| RV-005 | P3 | OPEN, R3 | Needs validation and parse from one handle/buffer. Swapped file is still refused; no wrong table returned. |

After the fixes the reviewer repros print the expected values: RV-001 `observed_leaked False`, RV-002 `insufficient_evidence`, RV-003 name absent and mean kept.

## Gates

- `tests/unit/test_r2_review_findings.py`: written against the reviewer's oracles; passes on both stacks.
- Evidence-related tests (33 files): 1274 passed (reference), 1176 passed (minimum).
- Full suite on the fix code (reference stack): 7070 passed, 0 failed, 43 skipped.
- ruff clean; mypy 89 = baseline 89.
- Remote CI: run 47316583065 on `563067d`: **16/16 green** (Linux, Windows, macOS; py3.11–3.14; minimum and reference stacks).

## Registers after recording

Fixed 61; open 28 (P0 0, P1 0, P2 3, P3 25); release blockers: ARCH-001 only.
Certification unchanged (193/232; 38 suspended). ELIGIBLE_PENDING_R7 30 (G1-26 now PARTIAL because of RV-005), PARTIAL 6, NOT 2.

Reviewer severities are not yet CTO-approved. Status stays **AWAITING_R2_INTEGRATION_REVIEW**; R3 HOLD.

## CTO-039 reconciliation (2026-12-04)

The CTO did not accept RV-002 as fixed: a plain mapping with the complete report shape is still believed.
RV-002 is **PARTIALLY_FIXED, P1 open** and is being fixed in R3-C (trust boundary). The counts above are superseded:
FIXED 60, PARTIALLY_FIXED 1, OPEN 28, DUPLICATE 1 (RV-004, counted once as NEW-R2A-002);
not closed: P0 0, **P1 1**, P2 3, P3 25; release blocker ARCH-001; ELIGIBLE_PENDING_R7 29 (G9-01 now partial).
See D-054 and `docs/cto/governance/apply_cto039.py`.
