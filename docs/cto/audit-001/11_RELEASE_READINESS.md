# 11 — Packaging and Release Readiness

## Metadata (`pyproject.toml`)

| Item | Value | Class |
|---|---|---|
| Name | aidatasetkit | VERIFIED |
| Version | 0.1.0a1 | VERIFIED |
| Requires-Python | >=3.11 | VERIFIED |
| Classifiers | 3.11, 3.12; Alpha | VERIFIED |
| License | Apache-2.0 | VERIFIED |
| Entry point | `aidatasetkit = aidatasetkit.cli.main:main` | VERIFIED |
| Core deps | numpy, pandas, scipy, scikit-learn | VERIFIED |
| Optional | boosting, viz, parquet, excel, dev | VERIFIED |
| Typed | `py.typed` | VERIFIED |

## Environments

| Env | Status |
|---|---|
| Windows + Linux CI matrix | Defined; historical PASS on main waves |
| macOS | Not in matrix (G11-16 MISSING) |
| Python 3.13/3.14 | Not in matrix |
| Constraints files | `constraints/minimum.txt`, `reference.txt` | VERIFIED |

## Dist readiness ladder

| Stage | Ready? | Why |
|---|---|---|
| Internal development | **YES** | Editable install + large suite |
| Alpha publish (TestPyPI/PyPI) | **NO** | Explicitly unreleased; no tags; install hints caution |
| Beta | **NO** | G3/G5/G7 multi-dataset gaps; G7-W1 unmerged |
| Stable 1.0 | **NO** | Gate completion far from 100%; no typecheck/lint gates |

## Smoke / build

`scripts/release_smoke_test.sh` exists and is wired in CI `package` job. **Not re-executed** in this audit session (**NOT_VERIFIED** this session). Historical wave reports claim PASS.

## Docs / examples

README, CONTRIBUTING, audit-artifact docs, examples/audit_churn present. Changelog as formal file: weak/partial (**PARTIAL**).

## Recommendation

Remain **internal alpha**. Do not publish. Seal G7-W1 via CI before treating candidate progress as certified.
