# AIDatasetKit Generation II — Execution Plan, Scenarios and Certification Protocol

Status: APPROVED for execution (D-090). Owner priority 2026-12-09: **library first, complete, then WazLink**; ready for use by early January 2027.
Capabilities: `SCIENTIFIC_CAPABILITY_MATRIX.csv` (54 rows, prefix `G2-`). Architecture: `GEN2_ARCHITECTURE.md`.

## 1. Waves

Waves run **one at a time** (7 GB RAM: never two test suites or a suite and a benchmark together). Each wave sits on its own branch stacked on the previous one (`gen2-w1`, `gen2-w2`, …). The integration branch is `gen2-candidate`. `main` moves only after the owner's go and after full CI on the exact SHA.

| Wave | Scope (matrix IDs) | Target date | Exit criterion |
|---|---|---|---|
| W0 | A0 discovery documents (this set) | 2026-12-09 | documents committed |
| W1 | Validation engine: G2-VAL-01..05, 07..09, G2-GUI-01 helper, G2-GUI-02 (validation advisor), G2-ISO-01 | 12-11 | Scenario B steps 1–5 pass; CI green |
| W2 | Optimisation: G2-OPT-01..06, nested CV G2-VAL-06 | 12-13 | search never touches the holdout (test); CI green |
| W3 | Explain, calibration, threshold, imbalance, subgroup: G2-EXP-*, G2-CAL-*, G2-IMB-01, G2-EVA-01 | 12-16 | Scenario B complete except persistence |
| W4 | Lifecycle: G2-LIF-* | 12-18 | Scenario B end to end incl. save/load; tamper tests |
| W5 | Monitoring and governance: G2-MON-*, G2-GOV-* | 12-20 | Scenario J passes |
| W6 | Forecasting: G2-FOR-* | 12-23 | Scenario C passes |
| W7 | Deep learning (tabular MLP, CPU): G2-DL-01..04 | 12-27 | Scenario I passes; MLP inside CV unchanged |
| W8 | Capability registry, orchestration, tool schemas, CLI: G2-CAP-01, G2-ORC-*, GUI-02 complete | 12-30 | Scenario G passes |
| W9 | Interop protocols G2-INT-01; docs; user guide chapters | 12-31 | Scenario D/F protocol tests with fakes |
| W10 | Certification: full suite on both stacks, independent review (different model family), fixes, tag `v0.2.0a1` (owner) | 2027-01-03 | Gate 8 ACCEPT; owner tags |

Dates are targets, not promises. If a wave slips, later waves move; no gate is skipped to hold a date.

## 2. Per-wave definition of done

1. Every algorithm call goes to scikit-learn / SciPy / statsmodels / PyTorch / Optuna / SHAP / skops; any exception is recorded in `DECISION_LOG.md`.
2. Unit, scientific-correctness (reference values or analytic answers), contract, failure and no-mutation tests.
3. `ruff`, `mypy` (ratchet stays at 0 new errors), the import-time test (`import aidatasetkit` loads no optional backend), and the layer-rule test.
4. The floor stack (`pandas 2.1.4`, `scipy 1.11.4`, `scikit-learn 1.6.1`) and the current stack.
5. Guidance block present on every new result type.
6. Docs: a user-guide section with a runnable example, and `docs/limitations.md` updated.
7. Matrix rows updated to `IMPLEMENTED_NOT_CERTIFIED` with evidence paths. They are **never** set to `CERTIFIED` by the implementer.

## 3. Scenarios that drive acceptance

| ID | Scenario | Waves | Pass condition |
|---|---|---|---|
| A | Excel → clean → analyse, no ML backend imported | existing + W1 check | importtime shows no scikit-learn/SciPy import on that path |
| B | Customer churn: validate data → leakage check → stratified CV → baseline → compare → tune (nested) → explain → calibrate → final holdout → save → load → batch predict | W1–W4 | one script end to end, with a guidance block at every step and identical predictions after reload |
| C | Monthly sales forecast: temporal validation, baselines, ETS/ARIMA, intervals, backtest | W6 | random split refused; MASE reported versus seasonal-naive |
| D | Image classification through protocols (fake image dataset) | W9 | `DatasetReference` + `TensorBatch` consumed by `deep` without importing an image library |
| E | Text classification | — | out of scope for Gen II (no AITextKit); documented |
| F | Multimodal alignment by sample id | W9 | split consistency across modalities by sample id (protocol test) |
| G | Agent: discover capabilities → plan → validate → approve → execute → report | W8 | gated step refused without approval; plan JSON reproducible |
| H | Evaluate an external model (any object with `predict`) | W1/W3 | `cross_validate` and `explain` accept a user estimator without retraining inside the library |
| I | Weak machine, no GPU | W7 | deep training respects epoch/time budgets on CPU; device reported |
| J | Production monitoring | W5 | drift report from reference vs current frames; no automatic retraining path exists |

## 4. Certification protocol (gates)

| Gate | Check | Who |
|---|---|---|
| 1 Scientific validity | reference cited (`SCIENTIFIC_REFERENCES_REGISTER.md`), assumptions written | implementer |
| 2 Architectural validity | owner package, layer rule, no duplication | implementer + architecture test |
| 3 Mathematical correctness | reference values / analytic answers / properties within stated tolerance | tests |
| 4 Implementation correctness | unit, contract, failure, determinism | tests + CI |
| 5 Scientific evaluation | scenario passes on representative data; leakage prevention shown | scenario scripts |
| 6 Engineering quality | resource budgets, no input mutation, typed errors, floor stack | tests + CI |
| 7 Integration | facade/CLI/orchestration paths, optional extra missing → clear error | integration tests |
| 8 Independent review | a reviewer from a different model family re-runs tests and reads code and evidence | an external reviewer from another model family |
| 9 Certification | Gates 1–8 closed, CTO decision recorded | acting CTO, with owner informed |

States used in the matrix: `MISSING → IMPLEMENTED_NOT_CERTIFIED → CERTIFIED | CERTIFIED_WITH_LIMITATIONS`, plus `PARTIAL`, `OUT_OF_SCOPE`, `EXTERNAL_INTEGRATION_ONLY`.

Coverage is reported only against the 54-row Gen II scope, as two separate numbers: *implemented* and *certified*. It is never reported as a percentage of "machine learning".

## 5. Risks specific to execution

| Risk | Mitigation |
|---|---|
| 7 GB RAM; torch install size | W7 uses the CPU wheel in a separate venv; deep tests carry a marker and run in their own CI job |
| Optional backends drift between versions | floors after advisory check; contract tests per adapter |
| Speed pressure lowers quality | definition of done is non-negotiable; scope can shrink per wave, gates cannot |
| Self-review mistaken for independence | Gate 8 only by a reviewer from a different model family |
