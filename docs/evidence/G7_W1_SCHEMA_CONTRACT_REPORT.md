# G7-W1 SchemaContract Report

```text
WAVE                         = G7-W1 / CTO-010 FINAL CERTIFICATION
TARGET_CAPABILITIES          = G7-02, G7-05, G7-06, G7-07, G7-11, G7-13
IMPLEMENTATION_STATUS        = PASS
CERTIFIED_STATUS             = VERIFIED_COMPLETE on main
PREVIOUS_MAIN_SHA            = cc748fa13639c4397029661ddcbd9ad7a1413e2b
ORIGINAL_CODE_SHA            = 71956a45ef884948d47780393378f1b28ebead29
CI_VERIFIED_SHA              = 2c39c7ec4df46a53b1e405a2fa22af871550fdbb
EVIDENCE_ONLY_SUCCESSOR      = 4d24109d45dd2da443f4176a5bea7cd00b38fd80
INTEGRATED_MAIN_SHA          = 4d24109d45dd2da443f4176a5bea7cd00b38fd80
BRANCH                       = g7-w1-schema-contract (merged)
ARTIFACT_SCHEMA              = 1.6
PUBLICATION_SCHEMA           = 1.0 (unchanged)
PACKAGE_VERSION              = 0.1.0a1 (unchanged)
BRANCH_CI_RUN                = 46443795847 (success on CI_VERIFIED_SHA)
MAIN_CI_RUN                  = 46447651116 (success on INTEGRATED_MAIN_SHA)
MERGE_METHOD                 = fast-forward
RELEASE_TAGGED               = NO
PYPI_PUBLISHED               = NO
FINAL_GATE                   = PASS
```

## Authorized scope

Caller-declared `SchemaContract` for one table: structured violation report,
no source mutation, no preprocessing/training path changes, no joins, cell
values absent from contract messages (G10 redaction).

Owner-authorized extras: closed `allowed_values`, conditional required columns,
`extra_columns` `allow` | `report` | `refuse`.

## DEF-007 (Golden pandas2 key order)

| Field | Value |
|---|---|
| Status | **RESOLVED** at `2c39c7e` |
| Root cause | `schema_contract: null` inserted before `decisions` in pandas2 golden instead of canonical `sort_keys` position (after `plan_fingerprint`) |
| Fix | Re-serialize fixture via `canonical_json` / sorted keys; semantics unchanged (`null`, schema 1.6) |
| Weakening | **None** — key order only; values identical |
| Pandas majors | Branch CI minimum (3.11/pandas2) + reference (3.12/pandas3) both green on `2c39c7e` |
| CI-verified revision | **`2c39c7e`** (includes code `71956a45` + DEF-007; not `71956a45` alone) |

## Certification blockers

| ID | Status |
|---|---|
| CB-001 | **CLOSED** |
| CB-002 | **CLOSED** |
| CB-003 | **CLOSED** |

## Remote CI

### Branch tip (executable + DEF-007)

| Field | Value |
|---|---|
| SHA | `2c39c7ec4df46a53b1e405a2fa22af871550fdbb` |
| Run | [46443795847](https://github.com/mohammed0115/AIDatasetKit/actions/runs/46443795847) |
| Result | **10/10 success** |

### Evidence-only successor / integrated main

| Field | Value |
|---|---|
| SHA | `4d24109d45dd2da443f4176a5bea7cd00b38fd80` |
| Diff vs CI tip | docs/cto + evidence only (no `aidatasetkit/`, `tests/`, `constraints/`, workflows) |
| Main run | [46447651116](https://github.com/mohammed0115/AIDatasetKit/actions/runs/46447651116) |
| Result | **10/10 success** (Win+Linux × min/ref × extras + package) |

## Capability promotion (CTO-010)

| ID | Status |
|---|---|
| G7-02 | **VERIFIED_COMPLETE** |
| G7-05 | **VERIFIED_COMPLETE** |
| G7-06 | **VERIFIED_COMPLETE** |
| G7-07 | **VERIFIED_COMPLETE** |
| G7-11 | **VERIFIED_COMPLETE** |
| G7-13 | **VERIFIED_COMPLETE** |

| Metric | Value |
|---|---|
| Certified | **121/232 = 52.16%** |
| G7 | **6/13 = 46.15%** |
| Remaining | **111/232** |
| G7-W1 uncertified | **0** |

## G3 preservation

G3-W1/W2/W3 worktrees and branches untouched. Not merged. Not promoted.
Future integration base: `4d24109`. Overlap risks: CTO docs, architecture
boundary tests; G3 also edits `core/exceptions.py` / `core/__init__.py` which
G7 did not change on main — rebase still required before G3 merge.

## Temporary files (excluded)

Untracked local scratch (`_tmp_audit_*.*`, `docs/cto/_junit_g7w1_close.xml`)
was inspected and **not** committed. Certification evidence lives in this
report and CTO registers.

## What was not done

- No G7-W2 / joins.
- No G3 merge.
- No release tag / PyPI.
