# G12 Final Certification Seal

```text
DOCUMENT                     = G12_FINAL_CERTIFICATION_SEAL
AUTHORITY                    = CTO-035
WAVE                         = G12 FINAL CERTIFICATION
STARTING_MAIN_SHA            = df0d43731989054fcbd3baa23d12fdb1caa1590d (G11 seal)
MEASURED_EXECUTABLE_SHA      = ce3172fe3f96051dd9dc1a7a2b80ba5d8ff3ddbe (benchmarks; aidatasetkit/ identical to certified)
CANDIDATE_SHA                = 14b4003eca068b72db9e91ca233bbf86af6449ec
CANDIDATE_CI                 = https://github.com/mohammed0115/AIDatasetKit/actions/runs/47099004100 (16/16)
MERGE_METHOD                 = fast-forward (non-force push df0d437..14b4003)
CERTIFIED_RUNTIME_SHA        = 14b4003eca068b72db9e91ca233bbf86af6449ec
MAIN_CI                      = https://github.com/mohammed0115/AIDatasetKit/actions/runs/47102610448 (16/16, single attempt)
DOCS_SEAL_SHA                = this commit (docs-only child of 14b4003)
FINAL_ORIGIN_MAIN_SHA        = this commit; sealed-main CI recorded in the CTO-035 checkpoint report
AUDIT_SCHEMA                 = 1.6 (unchanged)
CONTEXT_SCHEMA               = 1.0 (unchanged)
RUN_RECORD_SCHEMA            = 1.0 (unchanged)
DASHBOARD_JSON               = 1.0 (separate artifact format)
PROMOTION                    = G12-01,02,03,04,05,06,07,08,09,10,13,14
PROMOTION_COUNT              = 12
PRESERVED                    = G12-11, G12-12 VERIFIED_COMPLETE; G12-15 OUT_OF_SCOPE
G12_FINAL_STATUS             = 14/14 applicable VERIFIED_COMPLETE
GLOBAL                       = 232/232 = 100% functional certification
FINAL_GATE                   = PASS
PRODUCTION_READY             = NOT CLAIMED (P14 audit, real-world validation, remediation, P15 pending)
PYPI / TAGS                  = NOT AUTHORIZED / none
```

## Pre-merge defect triage (CTO-035 §3)

Reproduced on the pre-G12 main `df0d437` in a detached worktree (G12 never touched `segmentation/api.py`, `transform/reshape.py`, `trends/aggregate.py`, `trends/segment_compare.py`; `git diff df0d437 14b4003 -- <files>` is empty):

| ID | Reproduction on `df0d437` | Origin | G12 exposure | Effect on G12 acceptance |
|---|---|---|---|---|
| DEF-G12-001 | `deterministic_score({"r": [4.0, NaN, "bad"]}, {"r": 1})` → `[4.0, 0.0, 0.0]` | d028 `d207e55` (G6-12) | G12-05 path refuses/excludes missing and refuses non-numeric **before** scoring, so the zero-fill branch is never reached | none — avoided; disclosed |
| DEF-G12-002 | monthly `sum` of `[5.0]`, `[NaN]` → `[5.0, 0.0]` | G3-W4 `a1a4a80` | G12-06 `financial_trend` sets period totals to `None` unless fully observed; G12-02/08 scenarios use complete data; other callers remain exposed | none for certified G12 paths — guarded; disclosed |
| DEF-G12-003 | `compare_segments(...).to_dict()` contains no `a_value` | G5 | G12-10 `result_payload` attaches the result table | mitigated |
| TD-MYPY-001 | 112 errors / 31 files | inherited | G12 modules add 0 rows | none |

All three are confirmed **functional** findings, not harmless debt; they remain mandatory P14 and remediation inputs. Certified behaviour was not changed.

## Benchmark limitations (preserved, CTO-035 §7)

Isolated runs, 3 repetitions, one Linux machine (i5-3210M, 4 CPUs, 7.3 GiB):

| Case | 1M rows | Peak RSS |
|---|---|---|
| multi-value frequencies (grouped) | 13.3 s | 793 MB |
| financial trend (monthly) | 1.07 s | 590 MB |
| multi-dataset context | 0.177 s | 237 MB |

The multi-dataset case measures validation of one declared relationship plus context assembly. It does **not** establish million-row join performance or unrestricted relationship-discovery performance. No universal performance claim, no SLA, no out-of-core claim.

## What 232/232 means

Every applicable capability in the approved register has implementation, tests and evidence verified on main CI. It does not mean zero defects, production readiness, independent audit, or real-world validation — those are P14, the validation programme, remediation and P15.
