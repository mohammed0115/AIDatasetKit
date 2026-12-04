# R3 integration report (CTO-039 §15)

Integrator: Claude (one integration owner). Streams: R3-A (CLI/exports), R3-B (error contracts/API), R3-C (evidence, publication, residuals), each in an isolated worktree from `8741f0b`, merged `--no-ff` into `r3-candidate`.
Stream reports: `R3_A_CLI_EXPORTS_REPORT.md`, `R3_B_ERROR_CONTRACTS_REPORT.md`, `R3_C_EVIDENCE_RESIDUALS_REPORT.md`. Integrator evidence: `R3_INTEGRATION/`.

| Field | Value |
|---|---|
| R3_STATUS | **AWAITING_R3_INTEGRATION_REVIEW** (implementation complete; R4 not started; main untouched; nothing published) |
| STARTING_SHA | `8741f0b021357b574ba9983cd9b4aec31f8984fb` (verified R2 tip, CI 47318418156: all 16 jobs success; runtime identical to `2123295`). Docs-only commits `3b18a89`..`34b3a32` (D-053, D-054, G0-0) carried forward. |
| CANDIDATE_SHA | Code: `f475254141097e8db1fd8037e8f1128932b89fdb`. Report and registers: the commit that adds this file (see CANDIDATE_CI_URL). |
| ARCH_001_STATUS | **FIXED** (R3-A). `transform` runs on `load_table(path).frame`; atomic output + lineage; same limit flags as `audit`. Verified by the integrator through the **installed console script** of a wheel built from `f475254` in a clean venv (`R3_INTEGRATION/clean_install_smoke.out`): valid 2-step recipe rc 0 with lineage `['drop_columns','rename_columns']`; missing file, invalid JSON recipe, invalid column, row-limit refusal each rc 1, one `error:` line, no partial output; baseline rc 1 "requires a DataFrame". |
| RV_001_VERIFICATION | **Independently re-verified by the integrator** (`R3_INTEGRATION/integrator_privacy_checks.py`, 18/18 on pandas 3.0.5 and 2.1.4; reviewer repro: `observed_leaked False` on both stacks). The check found one more path: an identifier quoted inside free text in `result_payload` evidence was kept. **Fixed** (`2c1142a`, bounded token-boundary replacement; test `tests/unit/test_r3_integration_privacy.py`). Documented limit: integers shorter than nine digits in an inferred measure stay clear; default-deny by column remains the primary protection, the long-number rule is defence in depth. Independent (non-Claude) verification still pending per CTO-039 §3. |
| RV_002_TRUST_BOUNDARY_GATE | **PASS** (R3-C, CTO-039 §5). Only a `RelationshipValidationReport` created by `validate_relationship` in this process, or the unmodified `RelationshipEvidence` returned by `relationship_payload` / `build_multi_dataset_context`, yields `verified_relationship`. Integrator check: report object → verified; complete forged `to_dict()` → candidate_relationship; JSON round trip → candidate_relationship; reviewer repro → insufficient_evidence (both stacks). In-process trust model; no cryptographic authenticity claimed (limitations.md). |
| RV_003_VERIFICATION | **PASS**: names under `arabic_name`, `display_name`, `patron_name`, `name` withheld, means kept; `column_name`/`metric_name`/`test_name` kept; group labels digested (integrator checks + reviewer repro, both stacks). |
| RV_004_STATUS | **FIXED** as NEW-R2A-002 (counted once; RV-004 = DUPLICATE). Reviewer repro: `observed_projected 2` = pandas.merge rows, both stacks. |
| RV_005_STATUS | **FIXED** (R3-C): validation and parse read one bounded snapshot (`max_source_bytes+1`) from a regular-file descriptor. The reviewer's script no longer applies mechanically (it assumes pandas gets a path); integrator's adapted variant (`R3_INTEGRATION/reviewer_repros/rv005_adapted_snapshot.py`): baseline **returned** the swapped 80-char field; candidate parses only the validated bytes and refuses the changed file, both stacks. Severity: on baseline limits were bypassed for the parse (+148 MB for a 50 MB swap); now +5 MB. Proposed P3 kept; P2 if untrusted multi-tenant ingestion is in scope (CTO). |
| PUBLIC_API_GATE | **PASS**: `from aidatasetkit.core import *` works (also from the clean install); every `__all__` name in every module resolves; `visualization` exports 34 public names without importing matplotlib; `AIDataFacade.for_analytics()`; `RECORDED_OPERATIONS` declared and AST-checked. Residual ARCH-004 (kwargs forwarding, train/cluster typed Any, module size) → R4. |
| CLI_GATE | **PASS**: real-subprocess workflow tests (`tests/integration/test_r3a_cli_transform.py`) + installed-script smoke above; control characters escaped in all CLI output (ESC in a column name: 0 raw ESC bytes printed). |
| ERROR_CONTRACT_GATE | **PASS**: `ValidationError` is also `ValueError`, `ValidationTypeError` also `TypeError` (backward compatible, MRO/pickling tested); 163 bare raise sites converted; AST guard with **empty** pending lists; facade fuzz 0 raw errors (integrator closed 49 leaks hidden by the temporary pending list: NEW-R3I-001); every exception carries a `code`; resource errors carry limit name, configured limit, observed value and keep `__cause__`; `DecodedSizeLimitError` added as a `ResourceLimitError`; `IngestionLimits.max_decoded_bytes` declined and documented; raises inside handlers are chained (AST test). |
| SECURITY_GATE | **PASS**: SEC-009 (terminal output), SEC-010 (formula prefixes in CSV/xlsx, numbers untouched), SEC-011/012/013 (publication: no symlink following, regular files only, bounded reads, FIFO cannot hang, refusal before any write outside `output`; documented residual: path checks can race a concurrent writer inside `output`), SEC-014 (offline tripwire 16/16 fixtures). |
| PRIVACY_GATE | **PASS** with documented limits (see RV_001). |
| FIXED_FINDINGS | 82 total. In R3: ARCH-001, ARCH-002, ARCH-003, ARCH-006, NEW-CAP-004, P13-F03, SEC-009, SEC-010, SEC-011, SEC-012, SEC-013, SEC-014, AI-004, DEF-G12-003, NEW-R2A-002, NEW-R2C-001, RV-005, RV-002 (18) + new NEW-R3B-001, NEW-R3C-001, NEW-R3I-001, NEW-R3I-002 (4). |
| PARTIALLY_FIXED_FINDINGS | 2: ARCH-004 (P3, residual → R4), AI-005 (P3, 1024–1500-byte budgets still accepted then always refused; floor not raised because tests and `benchmark/cases.py` rely on it → CTO decision). |
| OPEN_FINDINGS | 11, all P3: ARCH-005, ARCH-007, ARCH-008, ARCH-009, ARCH-010, ARCH-011, LEG-001, PERF-005, PERF-007 (R4/R5) + new NEW-R3A-001 (raw ESC in report.html), NEW-R3A-002 (misleading stray-quote message). DUPLICATE (not counted): RV-004. |
| P0_OPEN | 0 |
| P1_OPEN | 0 (RV-002 fixed; RV-001 implemented, independent verification pending) |
| P2_OPEN | 0 |
| P3_OPEN | 13 (11 open + 2 partially fixed) |
| RELEASE_BLOCKERS | **0** (ARCH-001 fixed). Release remains NO-GO by decision until R4–R8. |
| MYPY_BASELINE | 89 (unchanged) |
| NEW_MYPY_ERRORS | 0; no `type: ignore` added |
| G0_0_EVIDENCE | `G0_0/G0_0_EVIDENCE.md`: criterion "WIP diff hash reproduced byte for byte" (G0 seal row G0-0); reference `G0_PRE_EXECUTION_REPORT.md` sha256 `e190292e…41461`, 8 files +216/−7; reproduction from git objects 2026-12-04: **MATCH**, same 8 files. Recommendation: accept (194/232). **Not restored**; register keeps INSUFFICIENT_EVIDENCE pending CTO ruling. |
| RECERTIFICATION_ELIGIBLE | 37 of 38 suspended capabilities ELIGIBLE_PENDING_R7; G9-02 PARTIALLY_REPAIRED (AI-005); 0 not eligible. Certification unchanged: 190 certified + 3 with limitation = **193/232**; 38 suspended; G0-0 insufficient evidence. No automatic restoration. |
| FULL_REGRESSION_RESULTS | Reference (py3.12, pandas 3.0.5, scipy 1.18), code `2c1142a`+test fix: **7622 passed, 0 failed, 45 skipped**; after the final fingerprint fix `f475254` the 1938 fingerprint/golden/evidence tests were re-run: all passed. Minimum (py3.11, pandas 2.1.4, numpy 1.26.4, scipy 1.11.4) on `f475254`: **7416 passed, 0 failed, 73 skipped**. Includes R1/R2 regressions and `tests/integration/test_architecture_boundaries.py`. ruff clean. Reviewer repros RV-001..RV-005 re-run on both stacks (`R3_INTEGRATION/reviewer_repros/`). Wheel + sdist built; clean-venv install + smoke PASS. |
| CANDIDATE_CI_URL | (filled after the run) |
| CANDIDATE_CI_GATE | (filled after the run) |
| FINAL_GATE | (filled after the run) |

## Integration fixes (integrator)

1. **NEW-R3I-001**: R3-B's temporary pending lists hid 49 raw errors from `compare_segments` and `check_dataset_schema_compatibility`; argument kinds now refused with `ValidationTypeError`; pending lists emptied; csv field-limit refusal keeps its cause (`4d54818`).
2. **Privacy**: identifiers quoted inside evidence text scrubbed (`2c1142a`).
3. **NEW-R3I-002** (pre-existing on `8741f0b`): an intermittent minimum-stack failure in `test_r1c_join_guard` (pandas 2.1.4 `hash_pandas_object` emitting numpy `invalid value encountered in cast` under strict warnings); suppressed only around that call, hash unchanged (`f475254`); `tests/unit/test_r1*.py` 3/3 runs green (were 2–5 failures per run on both `8741f0b` and the candidate).

## Behaviour changes
See CHANGELOG subsections R3-A, R3-B, R3-C and limitations.md. Notable: `ValidationError`/`ValidationTypeError` dual inheritance; `relationship_payload` returns `RelationshipEvidence` (a `dict` subclass); plain mappings claiming a verified relationship become `candidate_relationship`; CSV/TSV peak memory includes the file bytes (≤ `max_source_bytes`); exported text cells starting with formula characters are prefixed with `'` in CSV (opt-out flag); a falsy wrong-type `limits`/`policy` is refused instead of silently defaulted; a new `load` no longer wipes the facade operation log; `StatisticsEngine.sum` is correctly rounded (about 50x slower than numpy.sum).

## For the CTO
- Approve severities of the new findings (all proposed P3) and RV-005 (P3 vs P2).
- Decide AI-005's floor and G0-0.
- RV-001 still needs independent (non-Claude) verification.
