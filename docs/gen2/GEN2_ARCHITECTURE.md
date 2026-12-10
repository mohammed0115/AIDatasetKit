# AIDatasetKit Generation II — Target Architecture

Status: **APPROVED for execution by the acting CTO (D-090, 2026-12-09)** on the owner's instruction to execute the whole plan, library first. Independent review (Gate 8) of every wave stays with a reviewer from a different model family.
Baseline: `docs/gen2/CURRENT_SYSTEM_BASELINE.md` (`main` @ `5964a94`).
This one document replaces the separate vision, target-architecture, engine-responsibility, dependency-graph, shared-contracts, isolation, backend/adapter, optional-dependency, AIImageKit-interop, resource/security, compatibility and migration documents asked for in the Gen II brief (D-091): one source of truth per topic instead of twelve overlapping files.

---

## 1. What Generation II is

One installable library, `aidatasetkit`, with **specialised engines** behind **shared contracts**. Engines are Python sub-packages, not separate distributions. Heavy scientific backends are **optional extras**; an engine whose backend is missing stays importable and listed, and fails only when used, with `MissingDependencyError` naming the extra.

Value added over the backends (NumPy, SciPy, scikit-learn, statsmodels, PyTorch, Optuna, SHAP, skops):
- choosing the scientifically valid path;
- refusing invalid ones (leakage, test-set reuse, random splits on time series);
- evidence and provenance for every result;
- a uniform contract across engines.

Algorithms are **not** re-implemented unless no suitable backend exists.

### 1.1 Product principle (owner, 2026-12-09): a guide over scikit-learn, not a replacement

AIDatasetKit does **not** compete with scikit-learn or re-implement it. It **uses** scikit-learn (and the other backends) for every algorithm, and adds what they do not give a non-expert:

1. **Guidance before the run:** which method fits this data and task, and why (for example "your rows are ordered in time → forward-chaining validation, not shuffled k-fold").
2. **Guard-rails during the run:** invalid paths are refused with a reason and a fix, not a stack trace.
3. **Plain-language results after the run:** every result carries `summary` (what the number means), `caveats` (assumptions, limits) and `next_steps` (what to do now), alongside the raw numbers and the evidence.

Rule for every wave: **if scikit-learn has it, we call it.** New code is limited to orchestration, validation of preconditions, guidance text and evidence. Any exception, where an algorithm is written here, needs a recorded reason in `DECISION_LOG.md`.

The same rule makes the library a readable portfolio: thin, well-tested layers whose added value is visible, not a re-implementation hidden behind a new name.

## 2. Engine map: existing packages and new packages

"Existing" means a Generation I package that keeps its public API. "New" means a Generation II package.

| # | Engine | Package(s) | State | Backend |
|---|---|---|---|---|
| E01 | Scientific foundation | `core` (arrays, fingerprint, resource, config) | existing | NumPy |
| E02 | Data engineering | `ingestion`, `transform`, `contracts` | existing | pandas |
| E03 | Data quality and validation | `profiling` (quality, checks), `contracts.validator` | existing | pandas |
| E04 | Statistical intelligence | `statistics` | existing; extended (bootstrap CI) | SciPy |
| E05 | Exploratory analysis | `statistics.eda_report`, `profiling`, `visualization`, `segmentation` | existing | pandas, matplotlib (extra) |
| E06 | Feature engineering | `preprocessing` | existing | scikit-learn |
| E07 | Classical ML | `models`, `training` | existing; extended (class weights) | scikit-learn |
| E08 | Deep learning | **`deep`** | new | PyTorch (extra `deep`), CPU first |
| E09 | Time series and forecasting | `trends` (Gen I baselines) + **`forecasting`** (as built, D-103; planned as `trends.models`/`trends.backtest`) | extended + new | statsmodels (extra `forecasting`) |
| E10 | Evaluation and validation | `evaluation` + **`validation`** + **`diagnostics`** (calibration, thresholds, subgroups; W3, D-098) | extended + new | scikit-learn |
| E11 | Optimisation and experimentation | **`optimization`** | new | scikit-learn search; Optuna (extra `optimization`) |
| E12 | Explainability | **`explain`** | new | scikit-learn inspection; SHAP (extra `explain`) |
| E13 | Learning strategy | `training` (imbalance, cost) + **`validation`** policies | extended | — (coordination only) |
| E14 | Model lifecycle | **`lifecycle`** + `prediction` (W4, D-100) | new + existing | skops (extra `persistence`) |
| E15 | Monitoring | **`monitoring`** | new | SciPy |
| E16 | Generative / multimodal | **`interop`** (contracts only) | new, contracts only | — |
| E17 | Governance, privacy, security | `security`, privacy/redaction in `evidence` + **`governance`** | extended + new | — |
| E18 | Evidence and certification | `evidence`, `benchmark` | existing; extended | — |
| E19 | Orchestration and tooling | `facade`, `cli` + **`capabilities`**, **`orchestration`** | extended + new | — |

**No new engine is created where a package already owns the responsibility.** E13 needs no new package. E16 is limited to contracts until a real multimodal workload exists. Reinforcement learning is **out of scope** for Generation II (§9).

## 3. Layering and allowed dependencies

```
L10 public:        facade, cli, orchestration, capabilities
L09 cross-cutting: evidence, governance, security          (callable from any layer below L10)
L07 lifecycle:     lifecycle, monitoring, prediction
L06 optimisation:  optimization, explain
L05 validation:    validation, evaluation, diagnostics
L04 learning:      models, training, deep, trends.models
L03 analysis:      statistics, profiling, segmentation, visualization, trends
L02 data:          ingestion, transform, contracts, preprocessing
L01 foundation:    core
```

Rules (checked by an architecture test, extending the existing import-boundary tests):
1. A package imports only from its own layer or lower layers, plus L09 cross-cutting packages.
2. `core` imports nothing from `aidatasetkit`.
3. `deep` and `trends.models` never import their backend at module import time. The backend is loaded inside the function that needs it (lazy import, as `models` already does for optional backends).
4. `validation` uses `training` and `evaluation` through their public functions. It never reaches into private helpers.
5. `orchestration` composes engines through their public APIs only and owns **no algorithm**.
6. No engine mutates a caller's DataFrame. Every engine returns new objects; the existing tests that compare input frames before and after are extended to the new engines.

**As built in W6 (D-103):** forecasting (E09) is a new layer-5 package `forecasting`, not `trends.models`/`trends.backtest`: `trends` (L03/layer 4 in the test) may not import `evidence` or carry an optional backend, and its Gen I API stays as it was. `forecasting` imports core, evidence, statistics and trends (the Gen I naive/seasonal-naive baselines); nothing below the facade imports it and it imports no other Gen II engine. statsmodels is loaded only when a model is fitted.

**As built in W7 (D-105):** deep learning (E08) is the package `deep` at layer 3 of the architecture test, beside `models` (the L04 learning group above): `models` registers the two MLP strategies and may not import upwards, so the estimators live where it can reach them. `deep` imports `core` only; only `models` imports it, and every Gen II engine uses the MLP through the scikit-learn estimator contract, never through an import of `deep`. To give its `TrainingHistory` a guidance block without importing `evidence` (layer 4), `Guidance` and `build_guidance` moved to `core.guidance`; `evidence.guidance` re-exports the same objects. The registry gained `opt_in` registrations (resolved by name, left out of default listings and "every model" comparisons). PyTorch is imported only inside `fit`/prediction.

**As built in W9 (D-110):** interop (E16) is the package `interop` at layer 1 of the architecture test (the L02 data layer), importing `core` only. `deep` imports it to consume a `TensorBatch` (so `deep` now imports `core` and `interop`, amending D-105), and the capability registry imports it; no other package does. The records loader reads the CSV with the standard `csv` module and the schema's dtypes rather than through `ingestion`.

**As built in W5 (D-102):** `monitoring` and `governance` sit at the Gen II engine layer of the architecture test (layer 5, below the facade), not at L09: governance reads fitted models and the held-out guard from `training`, and both read `lifecycle` (loaded models, signatures, the card field type). Nothing below the facade imports either, and they do not import each other. `DriftReport` carries, per column, the test, statistic, raw and adjusted p-value, PSI and level, plus every threshold with its kind (statistical, rule of thumb, guard) and source.

## 4. Shared contracts

Reused, not duplicated:
- `core.types` (`TaskType`, `Fittable`, `Estimator`, `TargetProfile`).
- `core.exceptions` (typed errors, `MissingDependencyError`).
- `core.fingerprint` (dataset identity).
- `core.provenance`.
- `core.resource` (limits).
- `evidence` (evidence items and reports).

Every result type already follows the same shape: a frozen dataclass with a `to_dict()` that is JSON-safe. New engines follow that shape, and every Gen II result also carries a `guidance` block (`summary`, `caveats`, `next_steps`), built by one small shared helper in `evidence`, not re-invented per engine. They do **not** introduce a universal `Result` god-object. The common envelope is a protocol:

```python
class ResultRecord(Protocol):
    def to_dict(self) -> dict[str, Any]: ...      # JSON-safe, versioned by "schema"
```

New contracts, each owned by exactly one package:

| Contract | Owner | Purpose |
|---|---|---|
| `SplitPlan` / `FoldAssignment` | `validation` | which rows train and evaluate in each fold; the strategy and why |
| `CrossValidationResult` | `validation` | per-fold metrics, mean ± std, CI, fold fingerprints |
| `SearchSpace`, `SearchBudget`, `SearchResult` | `optimization` | typed hyper-parameter space, limits (trials, seconds), all trials including failures |
| `Explanation` | `explain` | method, scope (global/local), values, assumptions, stability |
| `ModelArtifact`, `ModelManifest`, `ModelSignature` | `lifecycle` | what was saved, how to verify it, input/output schema |
| `DriftReport` | `monitoring` | per-feature test, statistic, threshold, decision |
| `Capability` | `capabilities` | id, engine, operations, required extra, availability now, certification state |
| `Plan`, `PlanStep`, `Approval` | `orchestration` | inspectable workflow before execution |

## 5. Isolation

| Kind | Rule |
|---|---|
| Responsibility | Each package's docstring states what it does **and what it does not do**. Reviewers reject changes that cross it. |
| Dependencies | Optional backends are extras, imported lazily. A missing backend raises `MissingDependencyError("pip install 'aidatasetkit[<extra>]'")`. There is no silent fallback that changes the science, and the library never auto-installs. |
| Install-time | Today `scikit-learn` and `scipy` are mandatory (Gen I contract). Making them optional would break `pip install aidatasetkit` for every model user. **Decision D-092:** keep them mandatory in 0.x and keep import-time isolation (already true: neither is imported by `import aidatasetkit`). Revisit at 1.0 with a deprecation cycle. |
| State | No module-level mutable state beyond the existing caches with explicit owners. Evaluation never mutates a model. Fitting never mutates input data. |
| Resources | `core.resource` limits apply to new engines. Search and deep training take explicit budgets (trials, seconds, epochs, memory) and stop with a documented reason. |
| Failure | Typed errors and structured partial results, following the existing `ComparisonResult.partial` pattern. A failure is never reported as success. |
| Tests | Each new package has its own unit tests, scientific-correctness tests against independent references (scikit-learn/SciPy/statsmodels values or analytical answers), contract tests, and failure tests. Integration tests are separate. |
| Security | Untrusted artifacts are never loaded by default (§7). The existing `security.offline` deny-list keeps banning `pickle`/`joblib` loads in library code. |

## 6. Optional extras (D-093)

Existing extras are kept unchanged (`boosting`, `viz`, `parquet`, `excel`, `dev`, `quality`, `all`). New extras:

| Extra | Pulls | Licence | Used by |
|---|---|---|---|
| `optimization` | `optuna` | MIT | `optimization` (Bayesian / TPE search) |
| `explain` | `shap` | MIT | `explain` (SHAP adapter only; permutation/PDP need nothing extra) |
| `persistence` | `skops` | MIT | `lifecycle` (safe save/load) |
| `forecasting` | `statsmodels` | BSD-3 | `forecasting` (ETS, ARIMA family; D-103/D-104) |
| `deep` | `torch>=2.13.0` (CPU wheel; D-106) | BSD-3 | `deep` |
| `all` | extended to include the new extras except `deep` (size) | — | — |

Versions get floors only after a security-advisory check, which is the same rule as for the existing extras.

## 7. Model lifecycle and safe persistence

- **Format:** a directory (D-100: no archive layer of our own, so no extraction step) holding:
  - `model.skops`: the estimator, saved with skops. It refuses unknown types on load unless the caller passes an explicit trusted list.
  - `manifest.json`:
    - schema version and library version;
    - backend versions;
    - model name and parameters;
    - task;
    - dataset fingerprint;
    - preprocessing plan fingerprint;
    - feature names and dtypes (the signature);
    - target encoding;
    - evaluation summary;
    - limitations;
    - the SHA-256 of every file.
- **Load:** verify hashes, then signature compatibility, then backend version compatibility (warn on minor, refuse on major), then the skops trusted-type check. Any failure is refused with a typed error. There is **no** `pickle` path.
- `prediction` gains `predict_batch` over a loaded artifact, with schema validation of incoming frames (missing columns refused; extra columns ignored and reported).
- **As built in W4 (D-100):** `predict_batch` lives in `lifecycle` and calls `prediction.predict_frame` per chunk, so `prediction` stays free of signatures; the signature is checked on every inference frame rather than at load (there is no frame at load); the manifest hashes `model.skops` only (the manifest cannot hash itself and `MODEL_CARD.md` is derived from it); it records the preprocessing plan fingerprint and the training row count, but no dataset fingerprint, because a fitted `TrainingResult` does not carry one; limitations live in the guidance block and `docs/limitations.md`, not in each manifest.

## 8. AIImageKit and text interoperability

- AIDatasetKit has **no dependency** on AIImageKit, and AIImageKit none on AIDatasetKit.
- `interop` defines protocols only: `DatasetReference` (id, version, fingerprint, modality, sample-id column), `SampleAlignment`, and `TensorBatch` (shape, dtype, `__array__`). A library that satisfies them can be consumed without import-time coupling.
- **Blocker, recorded:** the final boundaries need the real AIImageKit repository reviewed. Until then only the protocols are built; there are no adapters.
- AITextKit does not exist and is not created in Generation II.
- **As built in W9 (D-110, D-111):** the image, text and audio kits were reviewed read-only. They share one file contract: `records.csv` plus a `schema.json` sidecar giving each column a role (`id`, `path`, `target`, `group`, `split`, `feature`, `qa`, `meta`). `interop.load_records` reads it (typed refusals, fingerprint check) and maps the roles to X, y, groups and the predefined split; no kit is imported and there is still no adapter. Feature families in the sidecar are passed to the leakage pre-check as descriptor blocks, whose weak per-feature signals are reported as one grouped advisory. The text kit now exists outside this library; text-specific checks stay out of scope (Scenario E).

## 9. Scope boundaries for Generation II

Not built (designed or documented only):
- reinforcement learning (different contracts: environment, policy, reward);
- foundation-model training and fine-tuning;
- generative models;
- distributed training;
- GPU-specific paths beyond device selection;
- Kubernetes or MLflow replacements (adapters later, if needed);
- REST/MCP servers (the CLI and JSON tool schemas are the integration surface).

Built but minimal:
- deep learning is limited to tabular MLPs (classification and regression) on CPU, with the full training runtime (loop, early stopping, checkpoints, seeds, budgets). CNN, RNN and Transformer families are not built in Generation II.

## 10. Backward compatibility and migration

- No public name is removed or renamed. New behaviour sits behind new functions or new optional parameters with Gen I defaults.
- Facade: new methods delegate to engines (`cross_validate`, `tune`, `explain`, `save_model`, `load_model`, `drift`). The facade keeps no logic of its own, which prevents a god-class. A guard test asserts that each new facade method is a thin delegate.
- The 232 Gen I capabilities keep their IDs and certification states. Generation II capabilities use the prefix `G2-` in `docs/gen2/SCIENTIFIC_CAPABILITY_MATRIX.csv`, and the Gen I register is never edited to show unproven progress.
- Version: Gen II lands as `0.2.0a*` tags (owner-only), with PyPI still not authorised.
