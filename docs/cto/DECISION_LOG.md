# Decision Log

```text
DOCUMENT = DECISION_LOG
UPDATED  = 2026-12-01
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
| D-009 | 2026-11-30 | Merge `g7-w1-schema-contract` → `main` | PO + CTO (CTO-010) | **EXECUTED** — FF to `4d24109` |
| D-010 | — | Publish / tag / PyPI | PO + CTO | **NOT AUTHORIZED** |
| D-011 | — | Start G3-W1 implementation | PO + CTO | **AWAITING GO** (local G3 preserved; not promoted) |
| D-012 | 2026-11-30 | CTO-003 GO for P0-D / G7-W1-CLOSE | CTO | ACCEPTED |
| D-013 | 2026-11-30 | Fix G7-W1 P2 residuals (Unicode, key edges, duplicate labels); close DEF-001 as N/A to contracts | Eng + CTO-003 policy | EXECUTED |
| D-014 | 2026-11-30 | Do not promote 6 G7 IDs to VERIFIED_COMPLETE until remote CI seal | Directive §14 | RULE |
| D-015 | 2026-11-30 | Stop at BLOCKED_REMOTE_CI when push 403 persists | Directive §11 | SUPERSEDED by D-016 |
| D-016 | 2026-11-30 | CTO-009: push succeeded; CI sealed on tip `2c39c7e` (run 46443795847); CB-001/002 closed; stop at merge auth | CTO-009 | SUPERSEDED by D-018 |
| D-017 | 2026-11-30 | Promote G7-02,05,06,07,11,13 → VERIFIED_COMPLETE after main merge + main CI | PO + CTO (CTO-010) | **EXECUTED** |
| D-018 | 2026-11-30 | CTO-010 final: main CI 46447651116 success on `4d24109`; certify 121/232; CI-verified executable revision = `2c39c7e` | CTO-010 | SUPERSEDED by D-020 |
| D-019 | 2026-12-01 | Merge `g3-integration-closure` → `main` | PO + CTO (CTO-013) | **EXECUTED** — FF to `7140c59` |
| D-020 | 2026-12-01 | Promote G3-01…15; retain G3-16/17; certify **136/232**; G3 17/17 | PO + CTO (CTO-013) | SUPERSEDED by D-024 |
| D-021 | 2026-12-01 | Start G5 waves (W1…W4) | PO + CTO (CTO-014…018) | **EXECUTED** |
| D-022 | — | Publish / tag / PyPI | PO + CTO | **NOT AUTHORIZED** |
| D-023 | 2026-12-01 | Merge `g5-integration-closure` → `main` after backtest resource gate | PO + CTO (CTO-019) | **EXECUTED** — FF to `1f3e0d7` |
| D-024 | 2026-12-01 | Promote G5-01…15; certify **151/232**; G5 15/15 | PO + CTO (CTO-019) | SUPERSEDED by D-028 |
| D-025 | 2026-12-01 | Start G7-W2/W3 | PO + CTO (CTO-020/021) | **EXECUTED** |
| D-026 | 2026-12-01 | Merge `g7-w3-cross-dataset-closure` → `main` | PO + CTO (CTO-022) | **EXECUTED** — FF to `b82526c` |
| D-027 | 2026-12-01 | Promote G7-01,03,04,08,09,10,12; certify **158/232**; G7 13/13 | PO + CTO (CTO-022) | SUPERSEDED by D-030 |
| D-028 | 2026-12-01 | Start G1/G2/G4/G6/G8 residual tracks (parallel leaf + integration) | PO + CTO (CTO-023) | **EXECUTED** |
| D-029 | 2026-12-01 | Merge `d028-functional-closure` → `main` after gates A–D | PO + CTO (CTO-024) | **EXECUTED** — FF to `9d3be3a` |
| D-030 | 2026-12-01 | Promote exactly 32 residual IDs; certify **190/232**; G0–G8 complete | PO + CTO (CTO-024) | SUPERSEDED by D-034 |
| D-031 | 2026-12-02 | Start G9 residual implementation (G9-01/02/11/12) | PO + CTO (CTO-025) | **EXECUTED** |
| D-032 | — | Publish / tag / PyPI | PO + CTO | **NOT AUTHORIZED** |
| D-033 | 2026-12-02 | Merge `g9-r-ai-context-closure` → `main` after resource/schema/privacy gates | PO + CTO (CTO-026) | **EXECUTED** — FF to `f9cbae9` |
| D-034 | 2026-12-02 | Promote G9-01/02/11/12; certify **194/232**; G9 12/12 | PO + CTO (CTO-026) | SUPERSEDED by D-038 |
| D-035 | 2026-12-02 | Start G10 security closure implementation (W1–W4) | PO + CTO | **EXECUTED** |
| D-036 | 2026-12-02 | Merge `g10-security-closure` → `main` after CTO-028 Gates A–E | PO + CTO (CTO-028) | **EXECUTED** — FF to `cc291d3` |
| D-037 | — | Publish / tag / PyPI | PO + CTO | **NOT AUTHORIZED** |
| D-038 | 2026-12-02 | Promote G10-04/05/10/14/16/18/23/25/28/29; certify **204/232**; G10 28/28 | PO + CTO (CTO-028) | **ACTIVE** — FINAL_GATE PASS |
| D-039 | 2026-12-02 | Start G11 performance implementation | PO + CTO (CTO-029) | **EXECUTED** |
| D-040 | 2026-12-03 | Merge G11 candidate FF to main; promote G11-01,02,03,04,05,06,07,09,11,15,16,17,18,19,20,21; certify **220/232**; G11 21/21 | PO + CTO (CTO-032-A / CTO-033 / CTO-034) | **ACTIVE** — main `d869408`; main CI 47075000034 16/16 |
| D-041 | 2026-12-03 | Implement G12 candidate waves W1–W4 (G12-01…10, 13, 14); stop at AWAITING_G12_MERGE_AUTHORIZATION | PO + CTO (CTO-033 / CTO-034) | **EXECUTED** — candidate `14b4003`, CI 47099004100 16/16 |
| D-042 | 2026-12-03 | Legacy `g2-w2-text-summary` @ `25af97e`: no PR, no merge, no rebase; keep as historical competing implementation for P14 inspection | CTO (CTO-034) | **ACTIVE** — NO-GO for merge |
| D-043 | 2026-12-03 | FF-merge G12 to main; promote G12-01…10, 13, 14; certify **232/232**; G12 14/14 | PO + CTO (CTO-035) | **ACTIVE** — main `14b4003`; main CI 47102610448 16/16 |
| D-044 | 2026-12-03 | P13 public API / DX closure, then frozen P14 audit package + internal review; stop at AWAITING_INDEPENDENT_AUDIT_REVIEW | PO + CTO (CTO-035) | **EXECUTED** — P13 `350c9fe`; audit package branch `p14-audit-package` |
| D-045 | 2026-12-03 | DEF-G12-001/002/003 triaged as pre-existing functional findings; not regressions; do not invalidate G12 acceptance; mandatory P14 inputs | CTO (CTO-035 §3) | **ACTIVE** |
| D-046 | — | Release publication / PyPI / tags; full-corpus dataset downloads | PO + CTO | **NOT AUTHORIZED** |
| D-047 | 2026-12-03 | CTO-036 second-pass review accepted with an independence limitation. **Suspend exactly 38 capabilities** (see `docs/cto/CERTIFICATION_STATUS_REGISTER.csv`; IDs from `docs/audit/independent/CERTIFICATION_SUSPENSION_PROPOSAL.md`). G0-0 → INSUFFICIENT_EVIDENCE. Provisional certification **193/232 = 83.19%** (190 certified + 3 with documented limitation). Implementation stays **232/232**. Findings: 78 open (P0 0 · P1 14 · P2 23 · P3 41), 16 release-blocking. TD-MYPY-002 = P2, release-blocking. | PO + CTO (CTO-037 §1, §3) | **ACTIVE**. Historical certifications D-024…D-043 preserved; current state in the register. |
| D-048 | 2026-12-03 | R1 remediation authorized: R1-A / R1-B / R1-C in parallel, in isolated worktrees from `29a0f99`; one integration owner; candidate branch `r1-candidate`; stop at AWAITING_R1_INTEGRATION_REVIEW. | PO + CTO (CTO-037) | **ACTIVE** |
| D-049 | 2026-12-03 | Owner direction: R2–R7 continue as stacked candidate branches, each gated by full CI; **no merge to main until owner review after R7**. R6 Stage A downloads (< 50 MB, permissive licences) authorized after each licence is verified at its source. R8 reviewer: Cursor on a non-Claude model family. PyPI / tags remain NOT AUTHORIZED. | PO (owner, 2026-12-03) | **ACTIVE** |
| D-050 | 2026-12-03 | CTO-038. **R1: CONDITIONAL PASS** (`f883240`). The macOS gate stays OPEN until both macOS jobs pass on an applicable candidate; cancelled jobs do not count. **Severities approved:** NEW-CAP-002 = P1 release-blocking; TD-MYPY-003 = P2; NEW-PRIV-002 = P2; TD-MYPY-002 stays P2 release-blocking until verified fixed. SEC-011/SEC-012 threat-model assumptions retained, fixed in their wave. **R2: GO** (three isolated streams). R3: HOLD pending R2 review. No automatic restoration; 38 stay suspended until R7. Main merge NOT AUTHORIZED; release NO-GO. | CTO (CTO-038) | **ACTIVE** |
| D-051 | 2026-12-03 | R1 macOS gate **closed**: both macOS jobs passed on `87b382c` (run 47144469390, 16/16 after a capacity rerun) and on `f883240` (run 47151096329, 16/16). | Integrator, evidence for CTO | **RECORDED**, pending CTO acceptance |
| D-052 | 2026-12-04 | Independent R1+R2 review received (Grok 4.7, non-Claude; branch `review/r1-r2-independent` @ `ab712a4`): **ACCEPT_WITH_FINDINGS**, 56 VERIFIED / 2 PARTIAL / 0 REFUTED / 0 REGRESSION. All five findings recorded unfiltered: RV-001 (P1) / RV-002 (P1) / RV-003 (P2) **fixed** on `2123295`; RV-004 = duplicate of NEW-R2A-002 (open, R3); RV-005 (P3) open for R3. Reviewer severities pending CTO approval. G1-26 drops to PARTIALLY_REPAIRED (RV-005); ELIGIBLE_PENDING_R7 30. No P0, no new release blocker. | Integrator, evidence for CTO | **SUPERSEDED in part by D-054**: RV-002 is PARTIALLY_FIXED (P1 open), not fixed; open-P1 count is 1, not 0. |
| D-053 | 2026-12-04 | Owner direction after the review follow-up ("انشر واكمل"): **R3 GO** as stacked candidate `r3-candidate` from `8741f0b`; three isolated streams R3-A (CLI/exports: ARCH-001, SEC-009, SEC-010, P13-F03), R3-B (error contracts/API: ARCH-002+NEW-TYPE-002, ARCH-003, ARCH-004, ARCH-006, NEW-CAP-004), R3-C (evidence/publication/residuals: SEC-011..014, AI-004, AI-005, DEF-G12-003, NEW-R2A-002, NEW-R2C-001, RV-005). "Publish" read as pushing the candidate branches; main merge, PyPI and tags remain NOT AUTHORIZED (D-046, D-049; ARCH-001 still open). | PO (owner, 2026-12-04) | **ACTIVE** |
| D-054 | 2026-12-04 | CTO-039. R1/R2: **ACCEPT_WITH_FINDINGS**; the different-model-family review accepted for its scope. RV-001 P1 implemented, pending independent verification; **RV-002 P1 PARTIALLY_FIXED** (truth-provenance residual, fixed in R3-C); RV-003 P2 implemented; RV-004 duplicate of NEW-R2A-002 (counted once); RV-005 P3 provisional pending threat-model check. Registers: FIXED 60, PARTIALLY_FIXED 1, OPEN 28, DUPLICATE 1; not closed P1 1 / P2 3 / P3 25; blocker ARCH-001. ELIGIBLE_PENDING_R7 29 (G9-01 → partial). CI 47318418156 on `8741f0b`: all 16 jobs individually success; runtime identical to `2123295`. **R3 AUTHORIZED**; stop at AWAITING_R3_INTEGRATION_REVIEW; main merge NOT AUTHORIZED; release NO-GO; no PyPI. | CTO (CTO-039) | **ACTIVE** |
| D-055 | 2026-12-04 | R3 integrated on `r3-candidate` (code `dc5cfc8`; first CI 47337621817 failed on Windows, NEW-R3I-003 fixed): ARCH-001 fixed (no release blocker left); RV-002 trust boundary in place; 22 findings fixed in R3 (18 planned + 4 found), 2 partially fixed (ARCH-004, AI-005); not closed: 13, all P3. Eligible pending R7: 37; certification unchanged 193/232. Stop at AWAITING_R3_INTEGRATION_REVIEW. | Integrator, evidence for CTO | **RECORDED**, pending CTO review |
| D-056 | 2026-12-04 | Owner direction after R3 CI 16/16 ("واصل لا تتوقف"): continue to **R4** as stacked candidate `r4-candidate` from `fc07dbb`, under D-049 (stacked waves, each gated by full CI; no main merge before owner review after R7). R3 stays recorded as AWAITING_R3_INTEGRATION_REVIEW for the CTO. Streams: R4-A facade (mypy B2, ARCH-004 residual), R4-B evidence/visualization structural typing (B5, ARCH-007, ARCH-011, NEW-R3A-001), R4-C remaining typing (B1, B3, B4) and architecture hygiene (ARCH-005, ARCH-008, ARCH-009, ARCH-010, LEG-001, NEW-R3A-002). Main merge, PyPI, tags: NOT AUTHORIZED. | PO (owner, 2026-12-04) | **ACTIVE** |
| D-057 | 2026-12-04 | Owner delegation ("you are CTO and developer, select best way"; "proceed any thing you see is right"): Claude acts as CTO for technical decisions. Limits kept: main merge, PyPI, tags stay with the owner (D-046/D-049); final release review (R8) stays with a non-Claude reviewer; Claude's acceptance of its own work is not independent and is marked so. Decisions: **R3 accepted** (CI 47342846985 16/16) subject to R8 independent confirmation; new-finding severities approved as registered (NEW-R3I-003 P2, others P3); RV-005 P3 confirmed (local single-user threat model); **AI-005 closed** (refusal at build with the feasible minimum is the correct contract; floor not raised); **G0-0 certified** on reproduced evidence (MATCH) → **194/232**, subject to R8 confirmation; RV-001 independent verification deferred to R8. Waves R4→R7 proceed without external stop points; each wave still gated by full suites on both stacks and CI 16/16. | PO delegation → acting CTO (Claude) | **ACTIVE** |
| D-058 | 2026-12-04 | Acting CTO (D-057): R4 accepted (CI 47375891145 16/16; mypy 0 on 3.11 and 3.12; full suites green on both stacks); acceptance not independent, R8 confirms. **R5 GO** as stacked `r5-candidate` from the R4 tip. Streams: R5-A dependencies and input-amplification safety (DEP-003 pyarrow floor >= 17; lightgbm floor >= 4.6 or extra removed; hash-pinned constraints; minimum stack transitive re-scan; xlsx sharedStrings and xls amplification probes and guards); R5-B performance and residuals (PERF-002, PERF-005, PERF-007, ARCH-005 inf divergence, NEW-R4A-001, NEW-R4B-002). Integrator re-runs benchmarks on one recorded machine profile, never in parallel with tests. Main, PyPI, tags: not authorized. | Acting CTO (Claude) | **ACTIVE** |
