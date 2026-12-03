# Independent Master Audit: CTO-036

## 0. Independence statement (read first)

**Reviewer:** Claude Opus 5.5 (Anthropic). Five parallel review agents of the same model ran one domain each, and the integrator (also Claude Opus 5.5) merged their results.

**Prior authorship:**
- The Claude model family implemented much of AIDatasetKit together with Cursor.
- It performed the internal P14 audit.
- The integrator of this review is the same model that acts as integration owner for this repository.

**Self-review vs independent review:**
- Every verdict here was re-derived from source and from fresh scripts, against external oracles: scipy, numpy, sklearn, pandas primitives, `Fraction`, and hand calculation.
- No verdict relied on the internal audit's output or on the library's own results.
- It is still **not** independent of the implementer's model family. CTO-036 §2 asks for a different model family "where available". None was available in this environment.
- The audit is therefore a **second-pass review with independent oracles**. A different-family or human review remains a condition for release (R8).

## 1. References and runtime equivalence (§3)

| Reference | SHA | `aidatasetkit/` tree |
|---|---|---|
| Frozen runtime | 14b4003eca068b72db9e91ca233bbf86af6449ec | d37e222d96f5dc8a04ee512ab66e06b933410ad7 |
| G12 seal | d50fee3ace21261b7bd8de53bff70ecf047eeb02 | d37e222… (identical) |
| P13 tip = `origin/main` | 350c9fe6844aec05d1c5011ecbf727943f2f989e | d37e222… (identical) |
| Audit package `p14-audit-package` | 3460fa03975813faeeb5f8daa3e69a86fb66a055 | d37e222… (identical) |

**RUNTIME_EQUIVALENCE = VERIFIED.**
- `pyproject.toml` and `constraints/` are also identical across all four.
- 14b4003 is an ancestor of `main`.
- 14b4003..350c9fe changes only docs, examples and tests.
- Evidence: `evidence/refs/runtime_equivalence.txt`.

**Setup:**
- Isolated worktree `~/AIDatasetKit-review`, branch `p14-independent-review`.
- Isolated venv: CPython 3.12.14, pandas 3.0.5, numpy 2.5.2, scipy, sklearn, mypy 2.4.1, and pyarrow 25.0.1, installed in that venv only.
- The owner's worktrees and `main` were not modified.

## 2. Method

| Domain | Scope (§) | Evidence |
|---|---|---|
| P1 numerical | §6: DEF-G12-001, NUM-001…009 | `evidence/p1_numeric/` |
| Numerical P2/P3 + §9 + §13 | NUM-010…029, DEF-G12-002/003; 30 positive re-checks | `evidence/numeric_other/` |
| Privacy / AI / CLI / architecture | §6, §8: AI-*, ARCH-*, TD-MYPY-002, P13-F* | `evidence/p1_privacy_cli/` |
| Security / resources | §10, §13: SEC-*, PERF-*, Parquet/Feather | `evidence/security/`, `DEPENDENCY_ADVISORY_REPORT.md` |
| Type-check debt | §11: all 112 mypy rows | `evidence/typecheck/` |
| Capabilities / gaps / legacy | §12, §14, §15; full test suite | `evidence/capabilities/` |
| Integration | merge, decisions, deliverables | `evidence/integration/build_integration.py`, `summary.out` |

**How the domains worked:**
- Every reproduction script is kept beside its output (`<name>.py` → `<name>.out`).
- Each script ran under `python -I` in the isolated venv, with `ulimit -v` and `timeout`.
- All personal data was synthetic. Nothing was downloaded.

## 3. Results

### 3.1 Findings (§6)

**The internal audit's 62 confirmed findings:**
- 53 CONFIRMED, 8 REGRADED, 1 PARTIALLY_CONFIRMED.
- **0 REFUTED.**

**The 16 internal P1 findings:**

| Outcome | Findings |
|---|---|
| Confirmed P1 (10) | AI-001, AI-002, NUM-001, NUM-003, NUM-005, NUM-006, NUM-008, NUM-009, SEC-001, SEC-002 |
| Regraded to P2 (5) | DEF-G12-001 (disclosed and guarded), NUM-002 (non-`valid` status), NUM-004 (fails closed), ARCH-001 (fails closed; still blocking), TD-MYPY-002 (fails closed; still blocking; integrator decision) |
| Partially confirmed, P2 (1) | NUM-007 (caller-declared grain) |

**Other changes:**
- Raised to P1: SEC-003 (from P2), and SEC-018 (from suspected).
- Lowered to P3: ARCH-003 and NUM-013.

**10 new confirmed findings:**
- **NEW-TYPE-001, P1:** the join guard is bypassed for bool-vs-int keys.
- **NEW-NUMOTHER-001, P1:** cross-dataset aggregation silently drops orphan fact rows (1070 → 70, `verified`).
- P2: NEW-NUMOTHER-002, NEW-CAP-002, NEW-CAP-003.
- P3: NEW-NUMOTHER-003, NEW-PRIV-001, NEW-PRIV-002, NEW-CAP-001, NEW-CAP-004.

**Open unique defects: 78. P0 0 / P1 14 / P2 23 / P3 41. Release-blocking: 16.** See `INDEPENDENT_DEFECT_REGISTER.md` and `FINDING_RECONCILIATION.csv`.

### 3.2 Capabilities (§7, §12)

All 232 were reviewed; the denominator is preserved. Every cited test file and node id exists at HEAD. The 216 applicable rows match `docs/cto/CAPABILITY_MATRIX.csv` exactly.

| Status | Count |
|---|---:|
| VERIFIED | 190 |
| FAILED (a mandatory criterion directly fails) | 34 |
| SUSPENSION_RECOMMENDED (blocking defect on a mandatory sub-path or optional path) | 4 |
| DOCUMENTED_LIMITATION | 3 |
| INSUFFICIENT_EVIDENCE | 1 (G0-0) |

- **Suspensions recommended: 38.** They include the CTO's G12-10 and G12-06, both upheld.
- **Proposed certification ceiling: 193/232**, or 194 if G0-0 is accepted on documentary evidence. See `CERTIFICATION_SUSPENSION_PROPOSAL.md` and `CAPABILITY_IMPACT_MATRIX.csv`.
- **The internal mapping was corrected in two places.** AI-001 does not affect G9-06, and AI-002 does not affect G2-20; both of those are VERIFIED.
- **The 17 capabilities without linked test files** were each resolved. Only G1-26 (suspended), G11-20 (limitation) and G0-0 are not VERIFIED.

**Test suite at 3460fa0 (runtime 14b4003):**
- 6356 collected: 6309 passed, 43 skipped, and 4 failed.
- The 4 failures were `/tmp` disk-quota errors in the reviewer's environment. They pass when re-run with a local temporary directory.
- ruff is clean.
- Main CI run 47102610448 on 14b4003: 16/16, checked read-only.

### 3.3 Domain conclusions

- **Numerical (§9, §13):**
  - The core statistics, ML metrics and leakage prevention are correct: 30/30 re-checks matched, and output is byte-deterministic.
  - The defects sit in the business-shaped aggregation and time-series layers: missing values, null or orphan keys, duplicates, grain, inf, and degenerate inputs.
  - See `NUMERICAL_VERIFICATION.md`.
- **Security (§10):**
  - Correct: SQLite access, deserialisation, XML entity handling, paths and temporary storage.
  - Failing: resource limits that apply after decompression, parsing or materialisation (xlsx, Parquet/Feather, pivot, bool-key join).
  - See `SECURITY_VERIFICATION.md`.
- **Privacy (§8):**
  - Exact-key redaction is insufficient: 17 of 24 realistic column names leak, including all Arabic ones, along with numeric and nested values.
  - Recommended controls:
    - a default-deny export allowlist as the primary control;
    - optional schema roles;
    - digest labels with a minimum group size;
    - key and pattern redaction as best-effort defence in depth.
  - PII detection is not claimed to be infallible.
  - Candidate relationships are never silently promoted by discovery, by the multi-dataset path, or by `promote_candidate_to_verified`. The generic builder mislabels them (AI-001).
- **Type-check (§11):**
  - 112 errors reproduced exactly.
  - Independent classification: 12 functional, 1 suspected functional, 34 annotation, 9 stub, 1 contract, 55 maintainability.
  - The functional rows reduce to 5 root-cause defects, not 112.
  - A path to zero errors without suppression is defined in `TYPECHECK_DEBT_RECONCILIATION.md`.
- **Gap discovery (§14):**
  - Defects confirmed: NEW-CAP-001…004.
  - Checked with no defect found: concurrency, locale and process timezone, Arabic data through every export, degenerate datasets, input-file immutability (21/21 entry points), and the integrity of the G12 evidence hashes.
  - Ten unreproduced concerns are listed under "Suspected risks" in `evidence/capabilities/REPORT.md`, for example UTC day bucketing, Unicode normalisation, and Windows reserved names.
- **Legacy branch (§15):**
  - **LEG-001 is CONFIRMED, P3.** On `main`, ints, floats, dates, Decimals, bools, bytes and numeric categories are converted with `astype(str)` and counted in text-length statistics.
    - `b''` counts as an empty string and triggers a verdict-changing warning.
    - Genuine text, Arabic included, matches an independent `len()`. The main criteria of G2-14 and G2-15 are therefore not failed.
  - **Fix:** a fresh targeted change on `main` that measures lengths only when the column is all `str`. Acceptance tests are in `evidence/capabilities/REPORT.md`.
  - `g2-w2-text-summary` @ 25af97e was inspected read-only. Nothing was merged or cherry-picked; its schema "1.6" conflicts with main's.
- **Real-world plan (§16):**
  - 100 proposed cases: 85 real tabular cases from 75 unique sources, 13 synthetic, and 2 scope tests.
  - 0 licences verified so far.
  - A Stage A corpus is proposed (small, permissive, no account).
  - **0 real datasets were tested.** See `REAL_WORLD_VALIDATION_PLAN.md`.
- **Remediation:** waves R1–R8, with file ownership, parallelism, and entry and exit gates, are in `REMEDIATION_MASTER_PLAN.md`. Nothing was started.

### 3.4 Process notes

- **Report files.** The domain agents were refused when writing `.md` files with the file-write tool.
  - Two reports (typecheck, p1_privacy_cli) were saved by the integrator from the agents' returned text, unchanged.
  - Three (numeric_other, security, capabilities) were written by the agents through a shell heredoc.
  - In all cases, the scripts and `.out` files are the agents' own.
- **Superseded outputs.** `*.py.out` files from the interrupted earlier session remain alongside the re-run `*.out` files in `evidence/capabilities/`. The re-run files are authoritative.
- **Skips not captured.** The 43 skip reasons were not recorded. Re-run with `pytest -rs` in R7.

## 4. Final report (§19)

```text
DIRECTIVE: CTO-036
REVIEWER: Claude Opus 5.5 (Anthropic): 5 domain review agents + integrator
MODEL_FAMILY: Claude (same family as the implementer and the internal P14 auditor)
PREVIOUS_CODE_AUTHORSHIP: YES. The Claude family co-implemented AIDatasetKit (with Cursor) and
  performed the internal P14 audit. The integrator is the repository's integration owner.
INDEPENDENCE_LIMITATIONS: Not independent of the implementer's model family; no other family was
  available. Mitigated by fresh reproduction scripts, external oracles only, and no reliance on
  internal verdicts. A different-family or human review is required before release (R8).
FROZEN_RUNTIME_SHA: 14b4003eca068b72db9e91ca233bbf86af6449ec
AUDIT_PACKAGE_SHA: 3460fa03975813faeeb5f8daa3e69a86fb66a055
RUNTIME_EQUIVALENCE: VERIFIED (aidatasetkit tree d37e222 identical at 14b4003, d50fee3, 350c9fe, 3460fa0)
CAPABILITIES_REVIEWED: 232/232
CAPABILITIES_VERIFIED: 190 (+3 DOCUMENTED_LIMITATION)
CAPABILITIES_FAILED: 34
CAPABILITIES_WITH_INSUFFICIENT_EVIDENCE: 1 (G0-0)
CERTIFICATION_SUSPENSIONS_RECOMMENDED: 38 (34 FAILED + 4 SUSPENSION_RECOMMENDED; includes G12-10, G12-06)
ORIGINAL_FINDINGS_CONFIRMED: 53 (+1 PARTIALLY_CONFIRMED) of 62
ORIGINAL_FINDINGS_REFUTED: 0
ORIGINAL_FINDINGS_REGRADED: 8 (7 down, 1 up [SEC-003]; plus suspected SEC-018 confirmed as P1)
NEW_CONFIRMED_FINDINGS: 10 (2 P1, 3 P2, 5 P3)
P0_OPEN: 0
P1_OPEN: 14
P2_OPEN: 23
P3_OPEN: 41
NUMERICAL_VERIFICATION_GATE: FAIL
SECURITY_VERIFICATION_GATE: FAIL
PRIVACY_GATE: FAIL
DEPENDENCY_ADVISORY_GATE: CONDITIONAL PASS
PARQUET_FEATHER_GATE: FAIL
TYPECHECK_DEBT_GATE: FAIL
DATASET_MANIFEST_GATE: FAIL as execution basis / PASS as planning draft
REAL_DATASETS_ACTUALLY_TESTED: 0
REMEDIATION_PLAN_READY: YES (R1–R8; not started)
RUNTIME_CHANGES: NONE
RELEASE_READY: NO
FINAL_GATE: AWAITING_CTO_REMEDIATION_AUTHORIZATION
CTO_DECISION_REQUIRED: YES (remediation authorization; 38-capability suspension proposal; TD-MYPY-002
  severity P1 vs P2; G0-0 ruling; assignment of a different-family / human reviewer)
```

## 5. Deliverables (§18)

| File | Status |
|---|---|
| INDEPENDENT_MASTER_AUDIT.md | this file |
| FINDING_RECONCILIATION.csv | 96 rows: 78 open, 11 limitations or records, 6 duplicates, 1 non-defect |
| INDEPENDENT_DEFECT_REGISTER.md | done |
| CAPABILITY_IMPACT_MATRIX.csv | 232 rows |
| CERTIFICATION_SUSPENSION_PROPOSAL.md | done |
| NUMERICAL_VERIFICATION.md | done |
| SECURITY_VERIFICATION.md | done (security, privacy, Parquet/Feather, positive evidence) |
| DEPENDENCY_ADVISORY_REPORT.md | done |
| TYPECHECK_DEBT_RECONCILIATION.md | done |
| REAL_WORLD_VALIDATION_PLAN.md | done |
| REMEDIATION_MASTER_PLAN.md | done |
| RELEASE_READINESS_DECISION.md | done |
