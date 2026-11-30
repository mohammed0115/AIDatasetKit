# 06 — Machine Learning Capability Audit

## Summary

AIDatasetKit provides a **real sklearn orchestration layer** (24 registered models), capability-driven preprocessing, single-split train/compare/evaluate, clustering runner, and prediction with label inversion. It is **not** AutoML: no CV orchestration, no HPO, no model persistence of estimators, no SHAP/LIME API.

**Class:** VERIFIED from `models/`, `training/`, `evaluation/`, `prediction/`, `facade/` docstrings and registry.

## Registered models (24)

| Family | Count | Backend |
|---|---:|---|
| Classification | 9 | sklearn |
| Regression | 9 | sklearn |
| Clustering | 6 | sklearn |
| Optional xgboost/lightgbm/catboost | 0 registered | extras exist as install hints only |

## Topic matrix

| Topic | Status | Notes |
|---|---|---|
| Classification / regression / clustering | Native orchestration + sklearn | COMPLETE for catalog |
| Feature engineering | Preprocessing plan (impute/scale/encode) | Pipeline matrix, not general ETL |
| Feature selection | Limited (held-back features / leakage) | Not a selector library |
| Model comparison | `ModelComparator` one shared split | Implemented |
| Cross-validation | Missing | Documented absence |
| Evaluation metrics | clf/reg/cluster metrics | Implemented |
| Hyperparameter tuning | Missing | Explicit |
| Model persistence | Missing (metadata `to_dict` only) | Explicit |
| Explainability | Capability metadata / importances level | No explain API |
| Feature importance | Via tree/forest sklearn attributes when used | Not a first-class audit section |
| Reproducibility | Seeds in split/compare paths; audit fingerprints | Partial/strong for audit |
| Training evidence | Results + lineage via preprocessor | Not full G10 uniform op log |
| External ML backends | Optional extras not registered as strategies | Missing |

## Scope classification

| Item | Approved original scope? |
|---|---|
| Sklearn catalog + preprocessing + audit of readiness | Yes |
| CV / HPO / AutoML | Future / explicitly out of facade |
| Deep learning | Architecture overview “still planned”, not shipped |

## Interaction with G7-W1

Schema contracts do **not** gate training. Orthogonal code paths — intentional.
