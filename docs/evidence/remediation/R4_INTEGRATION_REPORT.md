# R4 Integration Report: type safety and maintainability

| Field | Value |
|---|---|
| R4_STATUS | COMPLETE |
| BRANCH | `r4-candidate` (stacked on r3-candidate `a156ea4`) |
| CODE_SHA | `4a54a02` (gates); docs to `76f643b` and this report |
| CI | run 47375891145: **16/16 success** (first attempt) |
| AUTHORITY | D-056 (owner: continue), D-057 (AI agent acting CTO; acceptance not independent, R8 confirms) |
| MAIN / PYPI / TAGS | not touched |

## Streams
| Stream | Branch tip | Scope | Report |
|---|---|---|---|
| R4-A | `4fc5380` | facade mypy B2 24→0; explicit delegate signatures (ARCH-004) | `R4_A_FACADE_TYPING_REPORT.md` |
| R4-B | `90bcc5f` | evidence/visualization/lineage B5 25→0; ARCH-007, ARCH-011, NEW-R3A-001 | `R4_B_EVIDENCE_TYPING_REPORT.md` |
| R4-C | `43a44d4` | remaining B1/B3/B4 40→0; ARCH-005/008/009/010, LEG-001, NEW-R3A-002, NEW-R4B-001 | `R4_C_TYPING_HYGIENE_REPORT.md` |

## Integration changes
- `scripts/mypy_baseline.txt` regenerated after each merge: 65 → 40 → **0**.
- `warn_unused_ignores = true` in `[tool.mypy]`.
- CI quality job: ratchet must pass **and** the baseline must hold no entries; second mypy run with `--python-version 3.12`.
- Two errors visible only on the 3.12 target fixed (`sqlite.py` setconfig takes bool; `task_detector.py` Optional narrowed with InternalError) — NEW-R4I-002.
- R4-B introduced a bare `TypeError`; the R3-B AST guard caught it at merge; now `InternalError` — NEW-R4I-001.
- Boundary graph: `transform`/`trends` → `evidence` removed now that ARCH-007 landed (forbidden by the exact-graph test).

## Gates
| Gate | Result |
|---|---|
| mypy (3.11 target, ratchet) | 0 errors, baseline empty |
| mypy (3.12 target) | 0 errors |
| ruff (aidatasetkit, tests, scripts) | clean |
| Full suite, reference (py3.12, pandas 3.0.5) | 8001 passed, 45 skipped — `R4_INTEGRATION/pytest_full_reference.out` |
| Full suite, minimum (py3.11, pandas 2.1.4) | 7794 passed, 73 skipped — `R4_INTEGRATION/pytest_full_minimum.out` |
| Golden evidence | byte-identical (R4-B evidence; examples/ unchanged) |
| Architecture boundary test | every package covered; exact package graph |
| Remote CI | 16/16 |

`mypy-g11.ini` (historical G11 config, `follow_imports=skip`) still reports 20 "need type annotation" notes caused by skipping numpy imports; it is not a CI gate and is superseded by `[tool.mypy]`. Recorded here, not hidden.

## Registers (`docs/cto/governance/update_after_r4.py`, asserted)
FIXED 95, PARTIALLY_FIXED 3, OPEN 5, DUPLICATE 1. Not closed 8, **all P3**, no release blockers:
ARCH-005 (inf divergence → R5), ARCH-009 (consolidation → R6), ARCH-010 (19 long functions → R6), NEW-R4A-001 (R5), NEW-R4B-002 (R5), NEW-R4I-003 (facade size → R6), PERF-005, PERF-007 (R5).
New findings this wave: NEW-R4A-001, NEW-R4B-001 (P2, fixed), NEW-R4B-002, NEW-R4C-001 (fixed), NEW-R4I-001..003.
Certification unchanged at 194/232; 38/38 suspended capabilities ELIGIBLE_PENDING_R7.

## Exit criteria (master plan §R4)
| Criterion | Met |
|---|---|
| mypy 0 | yes (both targets) |
| boundary test covers every package | yes |
| golden evidence byte-identical | yes |

FINAL_GATE: **PASS** — next: R5 (performance and residuals).
