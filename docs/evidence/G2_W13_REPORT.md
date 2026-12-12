# Generation II W13 — report

**Branch:** `gen2-w13`, cut from `main` at `4422801`. Decisions D-144..D-157.

W13 adds the 13 missing algorithms (`TASK_AIDK_W13`), closes the four
findings deferred from W12 (05-T2, 02-F4, 06-H6, 13-D6), and runs four new
real-data experiments (14-17 in the examples repository).

## Algorithms: module, test, and reference evidence

Every supervised model runs inside `cross_validate` (preprocessing fitted per
fold). Each one is opt-in (D-144), so default comparisons keep their models and
scores. Artifacts are not byte-identical: the capability record gains
`native_categorical: false` (D-146), a chained fingerprint migration.

| # | Algorithm | Module | Test | Reference-match evidence |
|---|---|---|---|---|
| 1 | SVC / linear SVC / SVR | `models/_svm.py`, `models/{classification,regression}/svm.py` | `tests/unit/test_g2_w13_supervised.py::TestSklearnReference`, `TestSVMGuards` | fold scores equal plain `CalibratedClassifierCV(SVC/LinearSVC)` and `SVR` pipelines on the same folds (atol 1e-9); 50k-row guard |
| 2 | ElasticNet, Lasso, elastic-net logistic (saga) | `models/regression/sparse_linear.py`, `models/classification/logistic_elastic.py`, `explain/selection.py` | `TestSklearnReference`, `TestSelectedFeatures` | equal to scikit-learn `ElasticNet`/`Lasso`/`LogisticRegression(saga)` fold by fold |
| 3 | XGBoost | `models/_boosting.py`, `models/*/external_boosting.py` | `TestXGBoost` | equal to `xgboost.XGBClassifier/XGBRegressor(hist)` on the same folds; inner-split early stopping; categories only when declared |
| 4 | LightGBM | same | `TestLightGBM` | equal to `lightgbm.LGBM*(deterministic)` on the same folds |
| 5 | CatBoost | same | `TestCatBoost`, `TestNativeCategoricalPlan` | equal to `catboost.CatBoost*` (seed 42); categorical columns passed natively; no files written |
| 6 | Gaussian mixture (BIC) | `models/clustering/mixture.py` | `tests/unit/test_g2_w13_unsupervised.py::TestGaussianMixture` | labels and probabilities equal `GaussianMixture(3, n_init=3)`; BIC picks 3 on 3 blobs; edge-of-range note |
| 7 | PCA | `decomposition/api.py`, `preprocessing/decomposition.py` | `TestPCA`, `TestDecompositionInsideCrossValidation` | ratios equal `PCA(svd_solver="full")`; CV equals an imputer-scaler-PCA-LR pipeline per fold |
| 8 | ICA | same | `TestICA`, CV test | embedding equals `FastICA(unit-variance)`; CV equals the pipeline per fold |
| 9 | t-SNE | `decomposition/api.py` | `TestTSNE` | deterministic with a seed; `transform` refused; refused as a preprocessing step |
| 10 | UMAP | same | `TestUMAP` | deterministic; `transform`; per-fold step; missing package names `aidatasetkit[embedding]` |
| 11 | Isolation Forest | `anomaly/detect.py` | `tests/unit/test_g2_w13_anomaly.py::TestIsolationForest`, `TestFacadeOptIn` | scores equal `-IsolationForest.score_samples`, flags equal its `predict`; opt-in finding |
| 12 | Torch autoencoder | `deep/autoencoder.py`, `deep/runtime.py` | `TestAutoencoder` | no upstream equivalent: determinism, checkpoint/resume equality, AUROC on planted anomalies 1.000 vs 0.958 for Isolation Forest |
| 13 | Lasso | see 2 | see 2 | see 2 |

A missing backend raises `MissingDependencyError` with the install command
(`pip install aidatasetkit[boosting]`, `[embedding]`, `[deep]`), which is
tested with a monkeypatched import.

## Deferred W12 findings

- **05-T2 (D-154).** `frequency="hour"` and `"minute"`; periods 24, 60 and 168
  by `seasonal_period`; a 600,000-observation limit for sub-daily series, with
  resampling and chunked-aggregation advice.
- **02-F4 (D-155).** Tuning advice when a booster trails a linear model by
  more than 0.1 ROC-AUC. After experiment 16 it also covers xgboost, lightgbm
  and catboost.
- **06-H6 (D-152).**
  - The sentinel check skips non-text columns. On 10k x 561 the plan time fell
    from 127 s to a few seconds, and the ratio with a fast model went from 31x
    to 9x.
  - With logistic regression on HAR (experiment 17) the ratio is 1.31x
    (116 s against 88.7 s).
  - `cross_validate(n_jobs=)` gives identical folds; each worker keeps the
    parent's BLAS thread count.
  - **Not met for fast models.** The remaining time is per-fold profiling,
    quality checks and the leakage scan. Removing them would break the
    training-rows-only contract.
- **13-D6 (D-153).** One-hot encoding of more than 500 levels is held back
  (`onehot_explosion`) with advice to use frequency encoding.

## Benchmark

`scripts/g2_w13_benchmark.py`. Each cell runs in its own process and the
memory figure is that process's peak RSS. The machine has 4 cores and 7 GB.
The software stack is Python 3.12, scikit-learn 1.9, xgboost 3.4.1,
lightgbm 4.7, catboost 1.2.10, umap-learn 0.6 and torch.

- Supervised cells are 5-fold `cross_validate` runs.
- The datasets are scikit-learn's breast-cancer, diabetes and digits, plus
  synthetic 3,000-row blobs and a 5,000-row planted-anomaly set.
- "Time" excludes the library import.

| Algorithm | Data | Score | Time (s) | Peak RSS (MB) |
|---|---|---|---:|---:|
| logistic_regression | breast_cancer | f1 0.979 +/- 0.014 | 3.13 | 208 |
| svc | breast_cancer | f1 0.976 +/- 0.012 | 3.11 | 212 |
| linear_svc | breast_cancer | f1 0.969 +/- 0.020 | 2.84 | 212 |
| elastic_net_logistic_classifier | breast_cancer | f1 0.979 +/- 0.014 | 4.11 | 211 |
| hist_gradient_boosting | breast_cancer | f1 0.974 +/- 0.011 | 4.27 | 212 |
| xgboost | breast_cancer | f1 0.975 +/- 0.010 | 3.48 | 227 |
| lightgbm | breast_cancer | f1 0.974 +/- 0.011 | 3.99 | 221 |
| catboost | breast_cancer | f1 0.972 +/- 0.013 | 9.16 | 243 |
| linear_regression | diabetes | r2 0.478 +/- 0.095 | 1.76 | 210 |
| svr | diabetes | r2 0.149 +/- 0.040 | 1.82 | 211 |
| elastic_net | diabetes | r2 0.457 +/- 0.084 | 1.43 | 211 |
| lasso | diabetes | r2 0.480 +/- 0.092 | 1.35 | 213 |
| hist_gradient_boosting | diabetes | r2 0.408 +/- 0.086 | 2.3 | 214 |
| xgboost | diabetes | r2 0.341 +/- 0.106 | 2.36 | 230 |
| lightgbm | diabetes | r2 0.401 +/- 0.084 | 1.53 | 220 |
| catboost | diabetes | r2 0.467 +/- 0.079 | 2.07 | 239 |
| kmeans k=3 | blobs | ARI 1.000, k=3 | 0.71 | 273 |
| gaussian_mixture (BIC) | blobs | ARI 1.000, k=3 | 2.0 | 274 |
| pca | digits | 95% at 40 of 64 components | 0.22 | 201 |
| ica (10) | digits | silhouette of digit labels -0.155 | 1.49 | 227 |
| tsne | digits | silhouette of digit labels 0.485 | 8.48 | 227 |
| umap | digits | silhouette of digit labels 0.562 | 20.66 | 442 |
| logistic + pca 95% in CV | digits | accuracy 0.968 +/- 0.005 | 6.91 | 222 |
| isolation_forest | planted | AUROC 0.930 | 0.68 | 201 |
| autoencoder | planted | AUROC 0.997 | 19.27 | 448 |

Reading: on small clean tables every classifier is within 0.01 F1. SVR with
its defaults underfits an unscaled regression target (r2 0.15; see experiment
15). ICA is not a visualisation method (negative silhouette), and UMAP gives
the best 2-D separation at the highest memory cost.

## Experiments 14-17

These experiments live in `AIDatasetKitExamples/experiments/1[4-7]-*`. The
data stays local and is never committed.

- **14, USDA state production.**
  - Thousands separators (`"400,000"`) were invisible to the quality checks:
    **fixed** by D-156.
  - The USDA codes `(D)` and `(NA)` and the totals mixed into the `Period`
    column are open.
  - The join reported no unmatched keys.
  - ETS beats seasonal-naive only for Wisconsin milk; the guidance prefers
    the baselines elsewhere.
- **15, Superstore.**
  - CatBoost has the best R² (0.788 ± 0.078) and random forest the best MAE.
  - The cross-fold duplicate warning fired correctly.
  - The Gaussian mixture picked the top of its BIC range: **fixed** with
    `selection_note_`.
  - Isolation Forest flags the large and loss-making orders.
- **16, credit-card fraud.**
  - Isolation Forest without labels reached ROC-AUC 0.946 and AP 0.14. The
    autoencoder reached 0.915 and AP 0.075.
  - Among supervised models, CatBoost and XGBoost lead (AP 0.83, F1 0.84).
  - At their defaults, HGB scored 0.64 and LightGBM **0.45**. The advice now
    covers both, and following it restores HGB to 0.963.
- **17, HAR.**
  - PCA needs 104 of 561 components for 95% of the variance. UMAP and t-SNE
    separate the activities; 2-D PCA does not.
  - Linear SVC (0.960) beats the boosters.
  - `n_jobs` gave different digits in two folds: **fixed** (thread counts
    kept).
  - The kit takes 1.31x the time of bare scikit-learn.

## Gates

- Local:
  - full suite on `.venv` (pandas 3) and the extras environment;
  - W13 tests on the minimum stack (Python 3.11, NumPy 1.26, scikit-learn
    1.6.1, xgboost 2.0, lightgbm 4.6, umap-learn 0.5.8);
  - ruff clean; mypy ratchet at 0.
- CI: 16 cells. The `embedding` extra is in every "+ extras" cell; umap-learn
  is pinned in both constraint sets and both hash locks.
- Registers kept in step:
  - the capability fingerprint CHAIN (native_categorical step);
  - the facade public surface and delegate tables (`detect_anomalies`);
  - the capability catalogue and matrix rows G2-ALG-01..03;
  - the lifecycle trusted types (the SVM wrappers; boosting models load only
    with `trusted=`);
  - the architecture graph (anomaly, decomposition);
  - the registry count (39) and the shared aliases (16).
- No new `groupby` call, so the groupby register is unchanged.

## Gate 8 fixes (D-157)

Gate 8 at e674e20: PASS WITH FIXES, with no leakage found. Each fix has a test
in `test_g2_w13_supervised.py::TestGate8BoostingEdges` or
`test_g2_w13_anomaly.py::TestGate8Anomaly`.

- **D1.** Singleton classes are kept out of the early-stopping split, and the
  boosting probabilities are re-indexed to `classes_`. All three boosters are
  tested over 5 seeds.
- **D2.** The facade's `detect_anomalies` leaves out the target, id and
  post-outcome columns.
- **D3.** Infinities are read as missing values and listed in `fit_params`.
- **N1.** The anomaly scan no longer overwrites the cached quality report.
- **N2.** The D-144 wording is corrected; see the paragraph above.
- **N3.** NumPy contamination values are accepted; XGBoost codes are fixed at
  fit; the guards are documented as evaluated on the fitted rows.

## Left open

- 06-H6: the 1.3x ratio is not met for fast models (by design, see above).
- USDA suppression codes are not counted as missing markers. The profiler
  calls a single-series `Year` column id-like.
- `detect_anomalies` scores numeric codes, such as postal codes, unless the
  caller passes `columns=`.
- SVR and the calibrated SVMs are slow or underfit at their defaults; they
  are documented, not tuned.
- No threshold advice after a class-weighted run (16-U5).
