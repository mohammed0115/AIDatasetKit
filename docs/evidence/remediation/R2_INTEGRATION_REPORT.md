# R2 Integration Report (CTO-038 §6)

| | |
|---|---|
| **Status** | AWAITING_R2_INTEGRATION_REVIEW |
| **Candidate** | `r2-candidate`, stacked on `r1-candidate` @ `f883240`. Not merged into main, not tagged, not published. |
| **Integrator** | AI agent. This is a same-family self-review and is **not independent**; R8 is reserved for a different-family reviewer. |
| **R3** | Not started (CTO-038: HOLD). |

## 1. Baseline reconciliation (CTO-038 §1)

- The three R2 branches started from `87b382c`.
- The final R1 candidate is `f883240`. Between the two, the only change is `docs/evidence/remediation/R1_INTEGRATION_REPORT.md`; no runtime, test, CI or packaging file differs.
- `r2-candidate` was created **from `f883240`** and the three branches were merged on top of it. No R1 fix is missing.

| Sub-wave | Branch, tip | Merge | Runtime files |
|---|---|---|---|
| R2-A aggregation | `r2a-aggregation`, `3afc6aa`, 10 commits | `d9a5d64` | `transform/{reshape, cross_dataset, validated_join}.py`, `contracts/relationship.py` (NUM-024), `trends/{aggregate, financial}.py`, `visualization/dashboard.py` (`panel_from_financial` only, as assigned) |
| R2-B time series | `r2b-timeseries`, `0f97485`, 8 commits | `a6b7848` | `trends/{forecast, signals, compare, rolling, types}.py` |
| R2-C statistics | `r2c-statistics`, `b9d1733`, 4 commits | `6628173` | `statistics/{association, comparison, guards, moments, multivariate}.py`, `transform/scaling.py`, `segmentation/api.py`, `trends/segment_compare.py`, `profiling/chunked.py` |
| Integrator | `024cd3c` | — | `contracts/{relationship, discovery}.py`, `transform/cleaning.py` (NEW-R2A-001) |

**Merge and ownership checks:**
- All merges were clean. `tests/unit/test_g12_w2_business_analytics.py` was edited by R2-A (NUM-022) and R2-C (DEF-G12-001) in different tests, and auto-merged.
- No branch touched `docs/audit/`, `docs/cto/`, `CHANGELOG.md` or `docs/limitations.md`.
- Every runtime file is within its owner's assignment.

Changes since `f883240`:
- Runtime: 23 files, +1501 / −358.
- Tests: 11 files, +1946 / −9.

**Existing test expectations changed. All three were required by findings, and none weakens a test:**

| File | Change | Finding |
|---|---|---|
| `test_g12_w2_business_analytics.py` | The old 1.5 margin ratio on negative revenue was wrong. | NUM-022 |
| `test_g12_w2_business_analytics.py` | The zero-fill test pinned the defect. It now asserts the refusal and the explicit `missing="zero"` opt-in. | DEF-G12-001 |
| `test_r1c_null_group_keys.py` | The pandas<3 `skipif` was removed. It existed only because of NEW-CAP-003, so the test now also runs on 2.1.4. | NEW-CAP-003 |

No golden output changed.

## 2. Findings fixed in R2 (34)

Every fix has a regression test that fails on the baseline and passes on the candidate:

| Sub-wave | Tests that fail on the baseline | Evidence |
|---|---|---|
| R2-A | 47 of 61 new tests (and 4 more NEW-CAP-003 tests on pandas 2.1.4) | `R2_A/` |
| R2-B | 60 of 85 | `R2_B/` |
| R2-C | 62 of 75 collected | `R2_C/` |
| Integrator | 3 of 3 on pandas 2.1.4 | `R2_INTEGRATION/new_r2a_001_baseline.out` |

In each case the remaining baseline passes are positive controls.

| Wave | Findings |
|---|---|
| R2-A | **NUM-006 (P1, blocking)**, DEF-G12-002, NUM-007, NUM-024, NUM-025, NUM-022, NEW-R1C-001 |
| R2-B | **NEW-CAP-002 (P1, blocking)**, **NUM-003 (P1, blocking)**, **NUM-005 (P1, blocking)**, **NUM-008 (P1, blocking)**, NUM-002, NUM-004, NUM-010 (covers its duplicate TD-MYPY-005), NUM-012, NUM-013, NUM-023 |
| R2-C | **NUM-001 (P1, blocking)**, NUM-011, NUM-014, NUM-015, NUM-016, NUM-017, NEW-NUMOTHER-002, DEF-G12-001, TD-MYPY-006, NUM-018, NUM-019, NUM-020, NUM-021, NUM-029, NEW-CAP-001 |
| R2-A, R2-B, R2-C and the integrator | NEW-CAP-003: every groupby site. The AST guard `test_every_groupby_in_the_package_states_observed` now requires `observed=` everywhere. |
| Integrator | **NEW-R2A-001** (P3, new): the three sites the audit's NEW-CAP-003 list missed. On 2.1.4, `matched_key_count` was 4 instead of 2. |

NUM-026, NUM-027 and NUM-028 are ACCEPTED_LIMITATION in the CTO-036 reconciliation, not open defects. NUM-028 is now disclosed per result and in `limitations.md`.

## 3. CTO-038 §4 mandatory acceptance

The evidence comes from three sources:
- **Agent tests**: in the full suite, on pandas 3.0.5, plus the agents' 2.1.4 runs.
- **Integrator oracles**: `R2_INTEGRATION/integrator_p1_oracles.py`, written independently of the agents' tests. 11/11 PASS on pandas 3.0.5 **and** 2.1.4.
- **Audit probes**: 22 frozen probes re-run on the merged tree.

**R2-A:**

| Criterion | Status | Evidence |
|---|---|---|
| No string concatenation in numerical aggregation | MET | NUM-006 is refused with `ValidationError` (oracle; probe v07) |
| All-missing groups are not silently zero | MET | The sum is missing and counted (DEF-G12-002 oracle `{'a': nan, 'b': 4.0}`; probe a2) |
| No phantom categorical groups | MET | `observed=True` at every site, with an AST guard; nc003 on 2.1.4; NEW-R2A-001 tests on 2.1.4 |
| No silent loss of missing-group observations | MET | `group_aggregate` defaults to `keep`; an explicit `drop` is warned and counted (R1-C plus R2-A) |
| Correct empty-side join semantics | MET | NEW-R1C-001 is fixed: `apply_validated_join` follows `how`. **Residual:** the *report* field `projected_join_rows` is still 0 for EMPTY_VALID (NEW-R2A-002, P3, open). |
| Complete financial reconciliation | MET | NUM-007 grain guard, NUM-022 negative revenue, `panel_from_financial` warnings, R1 reconciliation retained |
| Equivalent semantics on minimum and reference pandas | MET locally | R2-A 61/61, R2-B 85/85, integrator 755 + 11 oracles on 2.1.4; CI `minimum` jobs in §6 |

**R2-B:**

| Criterion | Status | Evidence |
|---|---|---|
| No future-data leakage | MET | NEW-CAP-002: `'9'` on an int order is refused; `9` trains on exactly 9 rows (oracle) |
| Correct training cutoffs | MET | Compared in the column's own type; no string fallback |
| Correct timezone handling | MET | A naive cutoff on tz-aware data is refused (oracle); the same instant gives 6 rows |
| Correct elapsed-time treatment | MET | NUM-003: the slope on a gapped axis equals `linregress` (oracle: 2.0352941176470587 vs 2.0352941176470583) |
| Correct month-end and weekly backtesting | MET | NUM-004: matched by calendar period; 11/11 evaluations and the oracle MAE (R2-B tests; probe v05) |
| No duplicate-key Cartesian comparisons | MET | NUM-005 is refused (oracle; probe v06) |
| No invalid numerical result labelled valid | MET | NUM-008 (oracle: `undefined_missing_baseline`), NUM-010 `undefined_nonfinite`, inf signals `undefined_nonfinite` |
| Independent reference checks | MET | scipy `linregress`, pandas `corr(shift)`, hand counts; PV-01..27 still MATCH |

**R2-C:**

| Criterion | Status | Evidence |
|---|---|---|
| Scientifically correct Cramér's V | MET | Equals `scipy.stats.contingency.association` (uncorrected) within 1e-12 on 2x2 and 3x4 (oracle) |
| Explicit handling of degenerate tests | MET | `undefined` status with `non_finite_test_result`, never `ok` with inf or NaN |
| Correct weighted metrics | MET | NUM-016: negative weights and text refused (probe b2) |
| Explicit missing-value scoring policies | MET | DEF-G12-001: refused by default; `missing="zero"` opt-in is recorded (probe v01) |
| Correct composite metrics | MET | NUM-017 |
| No silent numerical coercion | MET | `to_numeric_strict`; text is refused (probe c2) |

**Audit probes on the merged tree** (`R2_INTEGRATION/probes/`):
- The probes were run from a scratch copy, because `d1_positive.py` rewrites `verified_positive.csv` beside itself.
- Each probe ran through R2-B's `run_probe.py`, which stops the probes' hard-coded review checkout from shadowing the candidate. The probe output shows the import from `/home/mohammed/AIDatasetKit-r1/aidatasetkit`.
- Results: 15 exited with rc 0. The other 7 exited with rc 1, which is the **intended typed refusal**: v01, v06, v07, v08, a3, b2 and c2 each end in `ValidationError` with the expected message.
- `docs/audit/` is unchanged (`git status`: 0 entries).

## 4. Gates

| Gate | Result | Evidence |
|---|---|---|
| Full regression (merge `6628173`, before the NEW-R2A-001 fix; Linux, py3.12, pandas 3.0.5) | **7067 passed, 0 failed, 43 skipped** in 828 s. R1 had 6845; R2 adds 222. | `R2_INTEGRATION/pytest_full.out` |
| R1 regression tests re-run on the merged tree | 530 passed | `r1_regression_rerun.out` |
| NEW-R2A-001 related tests (13 files) | 755 passed on pandas 3.0.5 **and** 2.1.4 | `new_r2a_001_after.out` |
| ruff | clean | `ruff.out` |
| mypy ratchet | 89 against a baseline of 102: 13 fixed, **0 new**. Baseline updated, now 89/89, rc 0. | `mypy_ratchet_{before,after}_update.out` |
| Architecture, golden, schema and doc tests | pass, inside the full run | — |
| Schemas | audit 1.6, context 1.0 and run-record 1.0 unchanged | agent reports and schema tests |
| New dependencies | none | — |
| Remote CI | `a1c8130`: 12/16 (2 R2-C tests failed on the minimum stack), fixed in `b6d9eb8`: **16/16** | §4a |

The 43 skips are the same pre-existing, platform- or capability-conditional set as in R1:

| Count | Test file | Reason |
|---|---|---|
| 22 | `test_model_contracts.py` | "model does not claim both" |
| 13 | `test_model_contracts.py` | "model accepts sparse" |
| 4 | `test_model_contracts.py` | "no native NaN" |
| 2 | `test_regression_targets.py` | "no signal to recover, or the documented backend cliff" |
| 1 | `test_publication.py` | "Windows file-sharing semantics" |
| 1 | `test_isolated_env.py` | "Windows-only requirement" |

**Note on the full run:** the 5-line NEW-R2A-001 fix (`observed=True` at 5 groupby sites) landed after it. Instead of re-running all 7067 tests locally, I ran all 13 test files that import those modules on both pandas stacks, and remote CI covers the whole suite on the final SHA.

## 4a. Minimum-stack CI failure on `a1c8130` and its fix

**What failed:** CI run 47188587969 failed the same 2 tests in all 4 minimum-stack jobs:
- `test_num011_degenerate_tests_are_undefined[mann_whitney_u]`
- `test_num018_infinity_with_integer_bins_is_out_of_range_not_a_crash`

R2-C had only pandas 3.0.5 and scipy 1.18 available locally. Both failures reproduce exactly on the floor versions (pandas 2.1.4, numpy 1.26.4, scipy 1.11.4).

**Fixes in `b6d9eb8`:**

| Function | Root cause | Fix |
|---|---|---|
| `mann_whitney_u` (NUM-011) | With every pooled value tied, scipy 1.11 returns `p=1.0` while newer scipy returns NaN. The R2-C fix detected degeneracy only through the NaN, so the floor stack still said `ok`. | Degeneracy is judged from the data (all pooled values equal), consistent with the t-test guard. |
| `assign_numeric_bins` (NUM-018) | pandas 2.1 cannot `pd.cut` a float Series holding NaN with integer bins (`TypeError` in nanops). | Only the finite values are cut, then re-aligned; the intervals are identical on both stacks. |

**After the fix:** 414 affected tests pass on both stacks, ruff is clean, mypy is 89/89, and CI is 16/16.

**Lesson recorded for R3 and later waves:** every sub-wave must run its new tests on the floor stack (`~/.cache/aidk-r1c-min`) before hand-back.

## 5. New findings (never concealed)

| ID | Severity | Status | Summary |
|---|---|---|---|
| NEW-R2A-001 | P3 | FIXED (integrator) | Three groupby sites with no `observed=`, missed by the audit. |
| NEW-R2A-002 | P3 | OPEN, R3 | `validate_relationship` reports `projected_join_rows=0` for EMPTY_VALID whatever `how` is. The join itself is correct. |
| NEW-R2C-001 | P3 | OPEN, R3 | `StatisticsEngine.sum([1e16, 1, -1e16])` returns 0.0; the correctly rounded value is 1.0. |

**Audit tooling note (not a product defect):**
- The frozen `numeric_other/d1_positive.py` rewrites `verified_positive.csv` in place and drops PV-28..30. R2-B restored it with git.
- Several probes hard-code the review checkout on `sys.path`.
- Re-runs must use a copy and `run_probe.py`, as this integration did.

**Observation already covered by ARCH-002:**
- `period_over_period(frequency="M")` raises a bare `ValueError` instead of `ValidationError`.
- The CTO-036 reconciliation lists this exact case under ARCH-002, so it is not a new finding.

No new P0, no new P1, no new release-blocking issue.

## 6. CTO-038 report fields

| Field | Value |
|---|---|
| R1_MACOS_GATE | **PASSED.** Both macOS jobs passed on `87b382c` (run 47144469390, 16/16 after runner-capacity reruns) and on `f883240` (run 47151096329, 16/16). Recorded as D-051, pending CTO acceptance. |
| R2_A_STATUS | COMPLETE: 7 findings fixed, plus its NEW-CAP-003 sites. |
| R2_B_STATUS | COMPLETE: 10 findings fixed (4 P1), plus its NEW-CAP-003 sites. |
| R2_C_STATUS | COMPLETE: 15 findings fixed (1 P1), plus its NEW-CAP-003 site. |
| TOTAL_FINDINGS_FIXED | **58** over R1 + R2. R1: 24. R2: 34 (33 register findings plus NEW-R2A-001). |
| TOTAL_FINDINGS_OPEN | **27** |
| P0_OPEN | 0 |
| P1_OPEN | **0** |
| P2_OPEN | 3: ARCH-001, ARCH-002, SEC-010 |
| P3_OPEN | 24 |
| RELEASE_BLOCKERS | **1 open: ARCH-001 (P2, CLI `--transform` path, R3).** Of the 7 that were open after R1, 6 are fixed in R2: NEW-CAP-002, NUM-001, NUM-003, NUM-005, NUM-006 and NUM-008. NEW-CAP-002 is counted once. TD-MYPY-002 is FIXED (R1, verified on CI on all three OSes). |
| TYPECHECK_DEBT | 112 (CTO-036) → 102 (R1) → **89** (R2). 0 new errors in either wave. |
| RECERTIFICATION_ELIGIBLE_IDS | see below |
| FULL_REGRESSION_RESULTS | 7067 passed / 0 failed / 43 skipped |
| CANDIDATE_SHA | `b6d9eb8f15931d03fb4ad2559b32de09cff3b17d` (code-final). This report is committed on top as a docs-only change. |
| CI_URL | https://github.com/mohammed0115/AIDatasetKit/actions/runs/47288108747 |
| CI_RESULTS | **16/16 passed** on `b6d9eb8`: ubuntu ×6, windows ×6, macOS ×2 (build/smoke, py3.12), ubuntu build/smoke, lint/typecheck/warnings/benchmark-smoke. That includes all 4 minimum-stack jobs (pandas 2.1.4, numpy 1.26.4, scipy 1.11.4). The previous run on `a1c8130` (47188587969) was 12/16; see §4a. |
| FINAL_GATE | **PASS for R2 integration review.** All CTO-038 §4 criteria are MET, with evidence. P0 and P1 open: 0. One release blocker remains (ARCH-001, R3). Certification is unchanged pending R7. Release: NO-GO, because of R3–R8 and the independent review. |

**RECERTIFICATION_ELIGIBLE_IDS:** 31, all ELIGIBLE_PENDING_R7. Every finding linked to them is fixed, and none is restored before R7:

G1-04, G1-06, G1-07, G1-10, G1-11, G1-26, G3-11, G3-12, G3-13, G3-14, G4-07, G4-08, G4-09, G5-01, G5-02, G5-03, G5-06, G5-07, G5-08, G5-09, G5-12, G5-13, G5-15, G6-10, G6-11, G7-09, G9-01, G9-08, G10-23, G11-09, G12-06.

**Partially repaired (5):**

| Capability | Open findings |
|---|---|
| G5-11 | DEF-G12-003 (P3) |
| G7-01 | NEW-R2A-002 (P3) |
| G9-02 | AI-004, AI-005 (P3) |
| G10-14 | ARCH-006 (P3) |
| G12-10 | DEF-G12-003 (P3) |

**Not eligible (2):**

| Capability | Open findings |
|---|---|
| G3-17 | ARCH-001, the last release blocker |
| G10-09 | ARCH-002 |

**Method change from R1, flagged for the CTO:**
- The R2 register script is stricter. A capability is eligible only if **no open finding of any severity** names it in `affected_capabilities`, not only the findings in its suspension basis.
- As a result, G9-02, G10-14 and G12-10 moved from eligible (R1) to partially repaired because of P3 findings that were already open.
- R7 should decide whether those P3s are mandatory criteria. Until then the conservative reading stands.

**Certification is unchanged:** 190 certified, 3 certified with a documented limitation, 38 suspended, 1 insufficient evidence. That is 193/232. G0-0 is still pending CTO acceptance of the G0-0 evidence.

## 7. Documentation

- `CHANGELOG.md` has an R2 section covering every behaviour change.
  - The breaking change is `deterministic_score`, which now refuses missing values by default.
  - Changed numbers: Cramér's V on 2x2 tables, and the trend magnitude per day for datetime orders.
- `docs/limitations.md` has a new "Numerical conventions and policies (R2)" section.
  - The fixed DEF-G12-001/002 defect bullets are removed.
  - The NUM-020 chunked-sum wording is corrected.
  - The `missing_groups` default sentence is updated.
- `docs/cto/DECISION_LOG.md`: D-050 records CTO-038, and D-051 records the R1 macOS gate evidence.

## 8. Remaining work, by wave

| Item | Wave |
|---|---|
| ARCH-001: the last release blocker | R3 |
| ARCH-002, SEC-010 | R3 |
| NEW-R2A-002, NEW-R2C-001 | R3 |
| SEC-011, SEC-012 (keep the threat-model assumptions) | their wave |
| C1/C2 decoded-size API; privacy module split | R3 |
| Remaining mypy debt: 89 | R4 |
| pyarrow floor ≥ 17 | R5 |
| Stage A datasets (licences verified) | R6 |
| Recertification of the 38 | R7 |
| Independent different-family review | R8 |

## 9. Stop

**AWAITING_R2_INTEGRATION_REVIEW.**
- R3 has not begun.
- Main is untouched (`350c9fe`). Nothing published, nothing tagged. RUYA and AIImageKit were not touched.
