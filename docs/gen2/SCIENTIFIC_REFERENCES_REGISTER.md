# Scientific References Register — Generation II

Rule: a capability cites a reference here before it is implemented (Gate 1). Each entry records what it is used for and its **verification state**:
- `KNOWN`: a standard text whose bibliographic data is reproduced from long-established knowledge; the link or edition is not yet checked online.
- `VERIFIED`: checked at the source (URL and date recorded).

No DOI, page number or benchmark figure is written unless it was verified. Entries are upgraded to `VERIFIED` during the wave that relies on them.

| ID | Reference | Used for | State |
|---|---|---|---|
| REF-01 | Hastie, Tibshirani, Friedman — *The Elements of Statistical Learning*, 2nd ed. | CV and its biases (wrong vs right way to do CV with selection), bootstrap, model assessment | KNOWN |
| REF-02 | James, Witten, Hastie, Tibshirani — *An Introduction to Statistical Learning* (2nd ed.) | k-fold vs LOOCV trade-offs, bias–variance, resampling | KNOWN |
| REF-03 | Varma & Simon (2006), "Bias in error estimation when using cross-validation for model selection", *BMC Bioinformatics* | nested cross-validation | KNOWN |
| REF-04 | Cawley & Talbot (2010), "On over-fitting in model selection and subsequent selection bias in performance evaluation", *JMLR* | test-set protection, nested CV | KNOWN |
| REF-05 | Efron & Tibshirani — *An Introduction to the Bootstrap* | bootstrap confidence intervals | KNOWN |
| REF-06 | Bergstra & Bengio (2012), "Random Search for Hyper-Parameter Optimization", *JMLR* | random search | KNOWN |
| REF-07 | Akiba et al. (2019), "Optuna: A Next-generation Hyperparameter Optimization Framework", KDD | TPE/Bayesian search via Optuna | KNOWN |
| REF-08 | Breiman (2001), "Random Forests", *Machine Learning*; Fisher, Rudin, Dominici (2019), "All Models are Wrong, but Many are Useful", *JMLR* | permutation importance and its caveats | KNOWN |
| REF-09 | Friedman (2001), "Greedy Function Approximation: A Gradient Boosting Machine", *Annals of Statistics*; Goldstein et al. (2015) ICE plots | partial dependence, ICE | KNOWN |
| REF-10 | Lundberg & Lee (2017), "A Unified Approach to Interpreting Model Predictions", NeurIPS | SHAP | KNOWN |
| REF-11 | Niculescu-Mizil & Caruana (2005), "Predicting Good Probabilities with Supervised Learning", ICML; Guo et al. (2017), "On Calibration of Modern Neural Networks", ICML | calibration, ECE | KNOWN |
| REF-12 | Elkan (2001), "The Foundations of Cost-Sensitive Learning", IJCAI | cost-sensitive thresholds, class weights | KNOWN |
| REF-13 | Hyndman & Athanasopoulos — *Forecasting: Principles and Practice* (3rd ed., online) | ETS, ARIMA, time-series CV, MASE, prediction intervals | KNOWN |
| REF-14 | Hyndman & Koehler (2006), "Another look at measures of forecast accuracy", *IJF* | MASE | KNOWN |
| REF-15 | Goodfellow, Bengio, Courville — *Deep Learning* (MIT Press, 2016) | MLP, backpropagation, regularisation, early stopping | KNOWN |
| REF-16 | Rabanser, Günnemann, Lipton (2019), "Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift", NeurIPS | drift detection (KS, chi-square) | KNOWN |
| REF-17 | Hardt, Price, Srebro (2016), "Equality of Opportunity in Supervised Learning", NeurIPS | equal-opportunity difference | KNOWN |
| REF-18 | Mitchell et al. (2019), "Model Cards for Model Reporting", FAT*; Gebru et al. (2021), "Datasheets for Datasets", CACM | model cards, data cards | KNOWN |
| REF-19 | Kaufman et al. (2012), "Leakage in Data Mining: Formulation, Detection, and Avoidance", ACM TKDD | leakage taxonomy | KNOWN |
| REF-20 | NIST AI 100-1 (2023), *AI Risk Management Framework 1.0* | governance framing | KNOWN |
| REF-21 | scikit-learn user guide: Cross-validation, Model selection, Inspection, Probability calibration | API semantics of the backend | KNOWN (versioned docs to cite per wave) |
| REF-22 | statsmodels docs: `tsa.holtwinters`, `tsa.statespace.SARIMAX`, `ETSModel`, `tsa.arima.model.ARIMA` | forecasting backend (W6 uses `ETSModel` and `ARIMA`, D-103) | KNOWN |
| REF-23 | PyTorch docs: `torch.nn`, `torch.optim` (`AdamW`, `lr_scheduler.ReduceLROnPlateau`), `torch.nn.utils.clip_grad_norm_`, `torch.load(weights_only=True)`, reproducibility notes | deep backend (W7 uses exactly these, D-105) | KNOWN |
| REF-24 | skops docs: `skops.io` secure persistence | safe model persistence | KNOWN |
| REF-25 | Siddiqi, *Credit Risk Scorecards* (Wiley, 2006) | Population Stability Index (PSI) and its conventional 0.1/0.25 bands | KNOWN — bands are a convention, not a statistical test; documented as such |
| REF-26 | Benjamini & Hochberg (1995), "Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing", *JRSS B* | multiple-testing adjustment of per-column drift p-values (`scipy.stats.false_discovery_control`) | KNOWN |
| REF-27 | Cochran (1954), "Some Methods for Strengthening the Common chi-square Tests", *Biometrics* | expected-count-under-5 warning for chi-square drift tests | KNOWN — rule of thumb |
| REF-28 | US EEOC et al. (1978), *Uniform Guidelines on Employee Selection Procedures* (the "four-fifths rule") | selection-rate ratio remark in fairness guidance | KNOWN — a legal rule of thumb, not a statistical test |
| REF-29 | Tashman (2000), "Out-of-sample tests of forecasting accuracy: an analysis and review", *International Journal of Forecasting* | rolling-origin evaluation, expanding vs sliding windows (G2-FOR-03) | KNOWN |
| REF-30 | Makridakis & Hibon (2000), "The M3-Competition: results, conclusions and implications", *International Journal of Forecasting* | sMAPE in the competition form used here (G2-FOR-04) | KNOWN — sMAPE has several definitions; the one used is stated in `forecasting.metrics` |
| REF-31 | Grinsztajn, Oyallon, Varoquaux (2022), "Why do tree-based models still outperform deep learning on typical tabular data?", NeurIPS Datasets and Benchmarks; Shwartz-Ziv & Armon (2022), "Tabular data: Deep learning is not all you need", *Information Fusion* | the standing advice to compare an MLP with gradient-boosted trees (G2-DL-01..04 guidance) | KNOWN |
| REF-32 | Loshchilov & Hutter (2019), "Decoupled Weight Decay Regularization", ICLR; Prechelt (1998), "Early Stopping -- But When?", in *Neural Networks: Tricks of the Trade* | AdamW default optimiser; early stopping on a validation split with patience (G2-DL-02) | KNOWN |
| REF-33 | Fan & Lv (2008), "Sure independence screening for ultrahigh dimensional feature space", *JRSS B* | with many features and few rows, the largest spurious marginal association with the target grows with the number of features: why many weak per-descriptor leakage signals are expected by chance and are grouped, not reported one by one (W9, D-111) | KNOWN |
| REF-34 | Kapoor & Narayanan (2023), "Leakage and the reproducibility crisis in machine-learning-based science", *Patterns* | leakage taxonomy (features unavailable at prediction time, duplicates across splits, non-independence between train and test); leakage is shown by the evaluation design, not by one feature's association -- the grouped advisory points to group-aware validation (W9, D-111) | KNOWN |
| REF-35 | Dalal & Triggs (2005), "Histograms of Oriented Gradients for Human Detection", CVPR; Haralick, Shanmugam, Dinstein (1973), "Textural Features for Image Classification", *IEEE Trans. SMC* | dense descriptor families (HOG cells, texture statistics, colour histograms) are blocks of many correlated, individually weak features by construction (W9, D-111) | KNOWN |
| REF-36 | Roberts et al. (2017), "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure", *Ecography* | group-aware (blocked) cross-validation for non-independent samples; folds drawn once over sample ids and groups and shared by every modality (G2-INT-01, Scenario F) | KNOWN |
| REF-37 | Yurdakul & Naranjo (2020), "Statistical properties of the population stability index", *Journal of Risk Model Validation* 14(4); with Siddiqi (2006, REF-25) | the PSI bands < 0.10 / 0.10-0.25 / > 0.25 read on the *median* column PSI and the share of columns over 0.25 for the drift report severity, not on the largest single PSI (09-Q5, D-133) | KNOWN -- the bands are a convention calibrated per column; applying them to the median is this library's rule, documented as such |
