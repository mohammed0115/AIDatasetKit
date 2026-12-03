# Remediation Master Plan (CTO-036 §17)

```text
STATUS      = PLAN ONLY. No remediation was started under CTO-036.
              Starting R1 requires CTO remediation authorization.
INPUT       = INDEPENDENT_DEFECT_REGISTER.md (78 open unique defects: 14 P1 / 23 P2 / 41 P3; 16 release-blocking)
              CERTIFICATION_SUSPENSION_PROPOSAL.md (38 capabilities proposed for suspension)
PRINCIPLES  = P0/P1 first; one finding, one regression test from its independent acceptance criteria;
              no unrelated refactoring; FF-only integration, one integration owner at a time;
              main CI 16/16 on the exact SHA before any merge; evidence golden files stay byte-identical
              unless a finding requires a change, which is then recorded
```

## Common gates (every wave)

**Entry:**
- CTO authorization for the wave.
- The branch is cut from the current `main` SHA, which must be recorded.
- The previous wave's exit gate is met. Waves marked parallel are the exception.

**Exit:**
1. For every finding in the wave:
   - its independent acceptance criteria are encoded as tests, and they fail on 14b4003 and pass on the fix;
   - its probe in `docs/audit/independent/evidence/` is re-run on the fix SHA, and the output shows the corrected behaviour.
2. Full suite green; ruff clean; the mypy ratchet does not grow (its baseline only shrinks).
3. Main CI 16/16 on the exact candidate SHA: Linux, Windows and macOS × Python 3.11–3.14 × the minimum and reference stacks.
4. `docs/limitations.md` and the affected capability evidence are updated.
5. No change to a capability's public behaviour beyond what the finding requires. Any compatibility change goes in the CHANGELOG under "Behaviour changes".

## Shared-file ownership (avoid parallel edits to the same file)

| File | Findings | Owner wave |
|---|---|---|
| `evidence/context_builder.py`, `evidence/agent_context.py` | AI-001, AI-002 (+ SEC-008), AI-003, AI-006, TD-MYPY-004, AI-004, AI-005, NEW-PRIV-001, NEW-NUMOTHER-003 | **R1-B** (only R1-B touches them; their P3s follow in R3) |
| `ingestion/excel.py`, `ingestion/loader.py` | SEC-001, SEC-002 | R1-A |
| `ingestion/columnar.py` | SEC-018, SEC-005 (columnar part) | R1-A |
| `ingestion/xml_table.py`, `ingestion/yaml_table.py` | TD-MYPY-002, TD-MYPY-003, SEC-004, SEC-005 | R1-A |
| `ingestion/delimited.py` | SEC-006, SEC-007 | R1-A |
| `transform/join.py` | NEW-TYPE-001, NEW-TYPE-002 | R1-C |
| `transform/reshape.py` | SEC-003, NUM-006, DEF-G12-002, NEW-CAP-003 | R1-C (SEC-003), then R2-A |
| `transform/cross_dataset.py` | NEW-NUMOTHER-001, NUM-007, DEF-G12-002, NUM-024 | R1-C (orphan rows), then R2-A |
| `trends/aggregate.py` | NUM-009 | R1-C |
| `trends/compare.py` | NUM-005, NUM-008, NUM-010, NUM-023 | R2-B |
| `trends/signals.py`, `trends/rolling.py` | NUM-002, NUM-003, NUM-012, NEW-CAP-003 (rolling) | R2-B |
| `trends/forecast.py` | NUM-004, NEW-CAP-002 | R2-B |
| `trends/segment_compare.py` | NEW-NUMOTHER-002, NUM-021 | R2-C |
| `statistics/association.py`, `comparison.py`, `multivariate.py`, `guards.py`; `transform/scaling.py` | NUM-001, NUM-011, NUM-014, NUM-015, NUM-019 | R2-C |
| `segmentation/api.py` | DEF-G12-001, NUM-016, NUM-017, TD-MYPY-006, NUM-018, NUM-029, NEW-CAP-001 | R2-C |
| `cli/main.py` | ARCH-001, ARCH-002 (CLI mapping), SEC-009, SEC-010 (CLI part) | R3 |
| `visualization/exports.py`, `visualization/dashboard.py`, `visualization/__init__.py` | SEC-010, NEW-PRIV-002, P13-F03 | R1-B (NEW-PRIV-002 policy) / R3 |
| `core/exceptions.py`, `core/__init__.py` | ARCH-006, NEW-CAP-004 | R3 |
| `facade.py` | ARCH-003, ARCH-004, mypy B2 | R3 / R4 |

## R1: Security, privacy and silent data loss (P1 first)

R1 has three sub-waves. They own disjoint files, so they can run **in parallel**.

| Sub-wave | Findings | Capabilities to re-certify | Key acceptance tests |
|---|---|---|---|
| **R1-A** Ingestion resource limits | SEC-001, SEC-002, SEC-018, TD-MYPY-002, TD-MYPY-003, SEC-004, SEC-006 | G1-04, G1-06, G1-07, G1-10, G1-11, G1-26, G10-14, G10-23 | A forged dimension is refused or fully read (row and column counts equal the openpyxl full scan). An xlsx bomb gives a `ResourceLimitError` before 2× the byte budget in RSS. An 854 B Parquet file at 300 MB decoded is refused under a decoded-byte budget, and Feather `max_rows` is honoured before the full read. XML/YAML give `RecordLimitError(configured_limit=2)`; `max` loads and `max+1` is refused. Concurrent CSV loads leave `csv.field_size_limit` unchanged. |
| **R1-B** Privacy and truth classes | AI-002 (+SEC-008), AI-001, AI-006, AI-003, TD-MYPY-004, NEW-PRIV-002 (policy or claim correction) | G12-10, G9-08, G9-01, G9-02 | `p_priv_matrix.py` A1–A5, B and C1–C3: every canary is absent from `to_json()` on all 3 entry points. `allow_columns` is default-deny and recorded in the payload. `p_ai001_entrypoints.py`: all 7 generic paths give `candidate_relationship` or `insufficient_evidence`, and a caller override cannot force verified. `limitations` cannot be a str. |
| **R1-C** Silent data loss and join / pivot guards | NEW-TYPE-001, SEC-003, NUM-009, NEW-NUMOTHER-001 | G3-11, G7-01, G11-09, G3-14, G5-06, G12-06, G7-09 | bool-vs-int keys are refused before `pd.merge`, or the estimate equals the actual row count; the fuzz shows `guard_reached=0`. A two-index pivot uses observed combinations only, or is refused by a projected limit, with no fabricated rows. A null group key is counted and flagged (`dropped_null_group_rows`, status not `valid`). Orphan fact rows are counted, and the total reconciles to the input (1070) or a warning or refusal is raised. |

**Dependencies:** none between the sub-waves.

**Compatibility risks:**
- Stricter refusals on files that previously loaded (truncated) data.
- The AI-context payload shape changes: new redaction fields, and redacted label cells.
- Some joins that used to succeed are now refused.
- Grouped results gain a null-group row or flag.

**Exit:** the common exit gate, and every R1 probe rerun clean.

## R2: Scientific, statistical and financial correctness

**Entry:** R1-C has merged, because R2-A shares `reshape.py` and `cross_dataset.py` with it.

| Sub-wave | Findings | Capabilities | Parallel? |
|---|---|---|---|
| **R2-A** Aggregation semantics | NUM-006, DEF-G12-002, NUM-007, NEW-CAP-003, NUM-024, NUM-028 (doc) | G3-12, G3-13, G5-06, G7-09 | After R1-C |
| **R2-B** Time series | NUM-003, NUM-005, NUM-008, NUM-010 (+TD-MYPY-005), NUM-002, NUM-004, NUM-012, NEW-CAP-002, NUM-013 (doc), NUM-023, NUM-025 | G5-01, G5-02, G5-03, G5-07, G5-08, G5-09, G5-12, G5-13, G5-15 | Yes, with R2-C |
| **R2-C** Statistics and metrics | NUM-001, NUM-011, NUM-014, NUM-015, NUM-016, NUM-017, NEW-NUMOTHER-002, DEF-G12-001, TD-MYPY-006, NUM-018–021, NUM-029 | G4-07, G4-08, G4-09, G5-11, G6-10, G6-11 | Yes, with R2-B |

**Acceptance:**
- Each fix reproduces the independent oracle in `evidence/p1_numeric/` and `evidence/numeric_other/`, for example:
  - `cramers_v([[5,0],[0,5]]) == 1.0`, equal to scipy within 1e-12;
  - trend slope on the real time axis equals `linregress` within rtol 1e-9;
  - inf inputs never come back `valid`.
- The 30 positive checks in `verified_positive.csv` must still MATCH. That is the regression guard for what already works.

**Compatibility risks:**
- Numerical results change on 2×2 tables and on series with gaps.
- Statuses move from `valid` to `insufficient` or `incomplete`.
- Document every change in the CHANGELOG.

## R3: CLI, public API and error contracts

**Entry:** R1 and R2 have merged. R3 touches the files R1 and R2 used for error raising.

**Findings:**
- ARCH-001, ARCH-002 (+NEW-TYPE-002), ARCH-006 (+P13-F02), ARCH-004 (+P13-F01), ARCH-003, P13-F03, NEW-CAP-001, NEW-CAP-004.
- SEC-009, SEC-010, SEC-011, SEC-012, SEC-013.
- AI-004, AI-005, NEW-PRIV-001.

**Capabilities:** G3-17, G10-09, G10-14 (attribute names), G10-16, G12-09.

**Acceptance:**
- A CLI `transform` integration test returns rc 0 with lineage.
- A test asserts that no builtin `ValueError` or `TypeError` escapes the public API, using an AST check plus a fuzz over facade parameters.
- Exports neutralise formula prefixes.
- `from aidatasetkit.core import *` works.

**Compatibility risk:** exception types change from `ValueError` to `ValidationError`. Callers catching `ValueError` break, so either keep `ValidationError` a subclass of `ValueError` or document the change.

## R4: Type safety, maintainability and architecture

**Entry:** R3 has merged.

**Content:**
- mypy batches B1–B5 (`TYPECHECK_DEBT_RECONCILIATION.md`); B0 was absorbed into R1–R3.
- The SQLite hardening gap on 3.11: add a version gate and disclose it.
- ARCH-005, ARCH-007, ARCH-008 (boundary test completeness), ARCH-009, ARCH-010, ARCH-011.

**Exit:** mypy reports 0 first-party errors, `warn_unused_ignores` is on, CI is gated on an empty baseline for 3.11 and 3.12, and the architecture boundary test covers every package.

**Parallel:** B3 and B4 (annotation and stub rows) can run alongside R3, as they are low-risk files.

## R5: Performance, resources and compatibility

**Entry:** R1 has merged, because limits change the resource profile.

**Findings:**
- PERF-005, PERF-002, PERF-007.
- The minimum-stack issues: NEW-CAP-003 regression on pandas 2.1.4; raise the pyarrow floor to ≥ 17 (DEP-003); raise or remove the lightgbm floor.
- Hash-pinning of constraints.
- Not yet probed: xlsx `sharedStrings` and xls amplification.

**Exit:** benchmarks re-run on one recorded machine profile (not in parallel with the test suite), and the minimum stack is re-scanned with its transitive dependencies resolved.

## R6: Real-world dataset validation

**Entry:**
- R1 and R2 have merged.
- CTO authorization to download (Stage A: under 50 MB, permissive licences, no account).

**Content:**
- Run Stage A of `REAL_WORLD_VALIDATION_PLAN.md`: 75 unique real sources were identified, and Stage A starts small.
- Licences must be verified at the source.
- Each case needs an independent oracle, plus hardware and peak RSS recorded.

**Exit:** every Stage A case gives a correct result or an expected refusal, checked against its oracle. A failure becomes a new finding, triaged before R7.

## R7: Full regression and capability re-certification

**Entry:** R1–R6 have exited.

**Content:**
- Re-run every probe under `docs/audit/independent/evidence/`.
- Re-certify the 38 suspended capabilities against their matrix criteria.
- Re-seal on the exact main SHA after CI 16/16.

**Exit:** 232/232 certified, or a CTO-accepted list of documented limitations.

## R8: Final release certification

**Entry:** R7 has exited.

**Content:** an **independent review by a reviewer of a different model family, or a human**, of R1 and R2 at minimum. The release-readiness report, the CHANGELOG and the release notes are completed.

**Exit:** the CTO's GO decision, then PyPI publication and tags under separate authorization.

## Order and parallelism

```
R1-A ─┐
R1-B ─┼─► R2-A ─┐
R1-C ─┘  R2-B ──┼─► R3 ─► R4 (B1–B2, B5) ─┐
         R2-C ──┘   └── R4 (B3–B4) ‖ R3   ├─► R6 ─► R7 ─► R8
R1 ─► R5 ─────────────────────────────────┘
```
