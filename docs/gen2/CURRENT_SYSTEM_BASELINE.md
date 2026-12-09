# AIDatasetKit — Current System Baseline (Generation I → Generation II)

Status: **DRAFT — Phase A0 (Discovery), day 1.** Read-only analysis; no source change.
Measured on: 2026-12-09, worktree from `origin/main` @ `5964a94` (PR #1 and #2 merged 2026-12-09).
Source of truth for certification: `docs/cto/CERTIFICATION_STATUS_REGISTER.csv`.
This file records facts only. Judgements and gaps live in `SCIENTIFIC_GAP_ANALYSIS.md` (pending).

## 1. Release state

| Item | Value | Evidence |
|---|---|---|
| `main` | `5964a94` (fast-forward of PR #1 + #2, 2026-12-09) | `git rev-parse origin/main` |
| CI on `main` | success (run 47505223232, 2026-12-05) | `gh run list --branch main` |
| Last tag | `v0.1.0a1` on `c6a4c4f` (alpha, not on PyPI) | `CHANGELOG.md` |
| Open PRs | none (#1 and #2 merged 2026-12-09 by owner decision, CI green on the exact head SHA) | `gh pr list` |
| Independent review | R8 by a reviewer from a different model family: ACCEPT_WITH_FINDINGS; RV8-001/002 fixed | `docs/evidence/remediation/` |

## 2. Certified capability baseline (Generation I scope)

`CERTIFICATION_STATUS_REGISTER.csv` on `main`: **232 rows**.

| Field | Count |
|---|---|
| `implementation_status = IMPLEMENTED` | 232 |
| `current_certification = CERTIFIED` | 230 |
| `current_certification = CERTIFIED_WITH_DOCUMENTED_LIMITATION` | 2 |
| Audit status at CTO-036 (before remediation): VERIFIED / FAILED / SUSPENSION_RECOMMENDED / DOCUMENTED_LIMITATION / INSUFFICIENT_EVIDENCE | 190 / 34 / 4 / 3 / 1 |

Caveats that must travel with the number 232:
1. Recertification after remediation (R7, D-066) was accepted by the implementing agent acting as CTO. The register text says so: "self-acceptance, not independent". The R8 independent review (different model family) sampled and accepted it with findings; it did not re-derive every row.
2. 232 counts **Generation I functional capabilities**, not scientific coverage. `docs/cto/CAPABILITY_MATRIX.csv` has 222 rows (+16 G0 = 232 with overlap rules in the register).
3. "Certified" ≠ production-proven: Stage A real-data cases cover a subset only.

**Baseline decision proposed:** adopt the 232 as the Generation I baseline *as registered*, with caveats 1–3 carried into every Gen II coverage figure. Requires CTO acceptance (CTO-GEN2-D01).

## 3. Package and dependencies

Required runtime dependencies (`pyproject.toml`): `numpy>=1.26.4`, `pandas>=2.1.4`, `scipy>=1.11.4`, `scikit-learn>=1.6.1`.
Extras: `boosting` (reserved, unused), `viz`, `parquet`, `excel`, `dev`, `quality`, `all`.

Import footprint (measured, `python -X importtime -c "import aidatasetkit"`, venv `aidk-r1`):
- ~1.5 s cumulative; pandas is loaded; **scikit-learn, SciPy, matplotlib are not imported** at package import.
- So isolation is achieved at import time, **not at install time**: a data-only user must still install scikit-learn and SciPy.

## 4. Module map (as built)

| Package | Lines | Role today | Candidate Gen II engine |
|---|---:|---|---|
| `ingestion` | 10,114 | CSV/TSV, Excel (xlsx/xls), JSON, XML, SQLite, Parquet/Feather/Arrow IPC with bomb/size guards | E02 Data Engineering |
| `transform` | 10,130 | cleaning, joins, reshape, multivalue, recipes, chunked execution, lineage | E02 |
| `contracts` | 4,866 | dataset contracts, discovery, relationships, validation | E02/E03, shared contracts |
| `profiling` | 7,456 | profiler, quality checks, date inference, task detection, chunked profiling | E03 Data Quality, E05 EDA |
| `statistics` | 4,794 | moments, frequency, association, bivariate, multivariate, comparison, guards, EDA report | E04 Statistics, E05 EDA |
| `trends` | 10,082 | aggregation, periods, rolling, compare, signals, financial, **forecast (naive + seasonal-naive only)** | E09 Forecasting (partial) |
| `preprocessing` | 6,426 | feature detection, preprocessing plan, fitted transformers, target handling | E06 Feature Engineering |
| `models` | 4,567 | registry + capabilities; classification (dummy, logistic, NB, kNN, tree, forest, boosting), regression (dummy, linear, kNN, tree, forest, boosting), clustering (centroid, density, hierarchical) | E07 Classical ML |
| `training` | 3,786 | split (stratified classification holdout), trainer, comparison, clustering | E07/E10 |
| `evaluation` | 2,244 | classification/regression/clustering metrics with availability rules | E10 Evaluation |
| `prediction` | 610 | predictor over a fitted in-memory model | E14 Lifecycle (inference only) |
| `segmentation` | 1,904 | segment scoring | E05/E07 |
| `visualization` | 9,106 | chart advisor, candidates, dashboards, exports | E05 (presentation) |
| `evidence` | 12,082 | evidence builder, reports, agent context, schema | E18 Evidence |
| `benchmark` | 5,362 | harness, suites, workers | E18 / Gate evidence |
| `security` | 542 | offline guard (denies network and unsafe deserialisation calls) | E17 Governance |
| `core` | 6,636 | config, exceptions, fingerprint, provenance, resource limits, arrays | Layer 01 shared |
| `facade` | 5,276 | facade + state | Layer 10 public interface |
| `cli` | 2,036 | CLI | Layer 10 |

Tests: 172 test files, ~3,886 test functions (`tests/unit`, `tests/integration`).

## 5. Verified absences (searched in `aidatasetkit/`, 2026-12-09)

| Capability | Result of search |
|---|---|
| k-fold / stratified / group / time-series cross-validation | none (`KFold`, `cross_val*`, `TimeSeriesSplit` absent) |
| Hyperparameter search (grid, random, Bayesian) | none |
| Permutation importance, PDP/ICE, SHAP/LIME | none (only native `feature_importances_` used to rate interpretability) |
| Probability calibration | none |
| Model persistence / loading / registry | none; `pickle`/`joblib` appear only in the offline guard's deny-list |
| Deep learning backend | none |
| Forecasting beyond naive / seasonal-naive | none (by explicit authorisation in `trends/forecast.py`) |
| Target leakage | **PARTIAL — exists**: leakage signals (correlation threshold, exact-duplicate target leak, leakage review) in profiling/evidence; scope to be mapped |
| Data/model drift monitoring | none as a capability ("drift" appears only in comments) |
| Fairness / bias assessment | none |

These are search results, not a gap analysis. Each will be classified in `SCIENTIFIC_CAPABILITY_MATRIX.csv` (VERIFIED / PARTIAL / MISSING / OUT_OF_SCOPE …).

## 6. Not yet verified (open for A0)

- AIImageKit repository real state (README-only on 2026-12-04; MVP-A on a local branch since): blocker for interoperability boundaries until reviewed.
- Whether the 34 capabilities that FAILED at CTO-036 carry residual limitations not visible in the register summary.
- Exact scope and tests of the existing leakage signals.
