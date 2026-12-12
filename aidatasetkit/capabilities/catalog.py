"""The capability registry: one entry per public engine function (G2-CAP-01).

Each entry below is a *declaration*: the function object itself, its output
schema id, and only what the code cannot say -- how a table or an earlier
result is supplied, which arguments stay at their defaults and why, the extra,
the gate, the scientific preconditions and an example. Names, defaults,
required arguments, JSON types and descriptions are read from the function
(:mod:`aidatasetkit.capabilities.introspect`), so the registry cannot drift
from the code: a required argument that is neither typed nor declared stops the
registry from building, and a test fails when a public engine function has no
entry here.

What it does not do: run anything, or import an optional backend. Optuna,
SHAP, skops, statsmodels and PyTorch are imported by the engines only when a
function that needs them runs.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from aidatasetkit import deep, diagnostics, explain, forecasting, governance, interop
from aidatasetkit import lifecycle, monitoring, optimization, validation
import aidatasetkit.capabilities.steps as steps
from aidatasetkit.capabilities.introspect import param_specs, summary_line
from aidatasetkit.capabilities.types import Capability, DataUsage, ParamKind

__all__ = ["CapabilityDeclarationError", "ENGINE_MODULES", "build_capabilities"]

K, U = ParamKind, DataUsage

#: Packages whose every public function must have an entry, plus the plan-step
#: adapters of :mod:`aidatasetkit.capabilities.steps`.
ENGINE_MODULES: dict[str, Any] = {
    "validation": validation,
    "optimization": optimization,
    "explain": explain,
    "diagnostics": diagnostics,
    "lifecycle": lifecycle,
    "monitoring": monitoring,
    "governance": governance,
    "forecasting": forecasting,
    "deep": deep,
    "interop": interop,
    "steps": steps,
}

#: Reasons for arguments a plan never sets (they stay at the function default).
_CONFIG = "a library configuration object; plans run with the defaults"
_PREP = "a preprocessing configuration object; plans run with the defaults"
_CANCEL = "a cancel callback is code, not data"
_WEIGHTS = "class weights keyed by original labels; set them through the Python API"
_TRUSTED = ("widening the skops trust list is a security decision for a person; plans "
            "load with the default list only")
_INGEST = "ingestion options for file inputs; plans pass tables, not paths"
_LIMITS = "a resource budget object (KitLimits); plans read with the default budgets"
_IN_MEMORY = ("takes Python objects handed over in memory (a TensorBatch, a "
              "DatasetReference); use the Python API")

_LONG_SEARCH = "long, expensive work: one full cross-validation per trial"
_HOLDOUT = "reads the final holdout"

_TRAINING_HIDDEN = {"config": _CONFIG, "preprocessing_config": _PREP}
_SEARCH_HIDDEN = {**_TRAINING_HIDDEN, "cancel": _CANCEL}


class CapabilityDeclarationError(RuntimeError):
    """A declaration disagrees with its function (a defect, found at build time)."""


@dataclass(frozen=True)
class _Decl:
    id: str
    function: Callable[..., Any]
    output: str
    kinds: Mapping[str, tuple[str, str | None]] = field(default_factory=dict)
    hidden: Mapping[str, str] = field(default_factory=dict)
    extra: str | None = None
    param_extras: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    gate: str = ""
    preconditions: tuple[str, ...] = ()
    example: Mapping[str, Any] = field(default_factory=dict)
    trains: bool = False
    selects: bool = False
    checks_leakage: bool = False
    not_plannable: str = ""
    matrix: tuple[str, ...] = ()


def _data(name: str = "data") -> dict[str, str]:
    return {"$data": name}


def _step(name: str) -> dict[str, str]:
    return {"$step": name}


_FIT_FRAME = {"frame": (K.DATA, U.FIT), "model": (K.MODEL_NAME, None)}
_HELD_OUT = {"result": (K.STEP, None), "frame": (K.DATA, U.EVALUATE)}
_NO_HOLDOUT = "never the final holdout before model selection is finished"


def _validation_decls() -> list[_Decl]:
    return [
        _Decl(
            "validation.cross_validate", validation.cross_validate,
            validation.CROSS_VALIDATION_SCHEMA, kinds=_FIT_FRAME,
            hidden={**_TRAINING_HIDDEN, "class_weight": _WEIGHTS}, trains=True,
            preconditions=(
                "a leakage pre-check on the same rows comes first",
                "rows ordered in time: strategy 'time_series' with time_column",
                "related rows (same customer, patient): group_column",
                f"development rows only, {_NO_HOLDOUT}",
            ),
            example={"frame": _data("development"), "target": "churned",
                     "model": "logistic_regression", "strategy": "stratified"},
            matrix=("G2-VAL-01", "G2-VAL-02", "G2-VAL-03", "G2-VAL-04", "G2-VAL-05",
                    "G2-VAL-07", "G2-VAL-08", "G2-VAL-09"),
        ),
        _Decl(
            "validation.plan_validation", validation.plan_validation,
            "unversioned:SplitPlan", kinds={"frame": (K.DATA, U.DESCRIBE)},
            hidden={"config": _CONFIG},
            preconditions=("the same arguments as the cross_validate it previews",),
            example={"frame": _data("development"), "target": "churned"},
            matrix=("G2-VAL-01",),
        ),
        _Decl(
            "validation.tuning_advice", validation.tuning_advice,
            "unversioned:tuple[str]", kinds={"results": (K.STEPS, None)},
            preconditions=("cross-validations with roc_auc among their metrics",),
            example={"results": [_step("cv_linear"), _step("cv_boosting")]},
            matrix=("G2-ALG-01",),
        ),
        _Decl(
            "validation.recommend_validation", validation.recommend_validation,
            validation.RECOMMENDATION_SCHEMA, kinds={"frame": (K.DATA, U.DESCRIBE)},
            hidden={"config": _CONFIG},
            preconditions=("pass time_column / group_column when they exist, or the "
                           "advice cannot see them",),
            example={"frame": _data("development"), "target": "churned"},
            matrix=("G2-GUI-02",),
        ),
    ]


def _optimization_decls() -> list[_Decl]:
    search_kinds = {
        "frame": (K.DATA, U.SELECT), "model": (K.MODEL_NAME, None),
        "space": (K.SEARCH_SPACE, None), "budget": (K.BUDGET, None),
    }
    search_pre = (
        "a leakage pre-check on the same rows comes first",
        f"development rows only, {_NO_HOLDOUT}",
        "a budget (max_trials and/or max_seconds) bounds the run",
    )
    bayesian = {"method": {"bayesian": "optimization"}}
    return [
        _Decl(
            "optimization.default_space", optimization.default_space,
            "unversioned:SearchSpace", example={"model": "random_forest_classifier"},
            matrix=("G2-OPT-01",),
        ),
        _Decl(
            "optimization.tune", optimization.tune, optimization.SEARCH_SCHEMA,
            kinds=search_kinds, hidden=_SEARCH_HIDDEN, param_extras=bayesian,
            gate=_LONG_SEARCH, trains=True, selects=True, preconditions=search_pre,
            example={"frame": _data("development"), "target": "churned",
                     "model": "logistic_regression", "space": {"C": [0.1, 1.0, 10.0]},
                     "budget": {"max_trials": 3}},
            matrix=("G2-OPT-01", "G2-OPT-02", "G2-OPT-03", "G2-OPT-04", "G2-OPT-06"),
        ),
        _Decl(
            "optimization.nested_cross_validate", optimization.nested_cross_validate,
            optimization.NESTED_CROSS_VALIDATION_SCHEMA,
            kinds={**search_kinds, "frame": (K.DATA, U.SELECT)}, hidden=_SEARCH_HIDDEN,
            param_extras=bayesian, gate="long, expensive work: a full search per outer fold",
            trains=True, selects=True, preconditions=search_pre,
            example={"frame": _data("development"), "target": "churned",
                     "model": "logistic_regression", "space": {"C": [0.1, 1.0]}},
            matrix=("G2-VAL-06",),
        ),
        _Decl(
            "optimization.select_then_evaluate", optimization.select_then_evaluate,
            optimization.HOLDOUT_SELECTION_SCHEMA,
            kinds={"dev_frame": (K.DATA, U.SELECT),
                   "holdout_frame": (K.DATA, U.FINAL_EVALUATION),
                   "model": (K.MODEL_NAME, None), "space": (K.SEARCH_SPACE, None),
                   "budget": (K.BUDGET, None)},
            hidden=_SEARCH_HIDDEN, param_extras=bayesian,
            gate=f"{_HOLDOUT} once, after a search ({_LONG_SEARCH})",
            trains=True, selects=True,
            preconditions=("a leakage pre-check on the development rows comes first",
                           "the holdout is read by no other step"),
            example={"dev_frame": _data("development"), "holdout_frame": _data("holdout"),
                     "target": "churned", "model": "logistic_regression",
                     "space": {"C": [0.1, 1.0]}},
            matrix=("G2-OPT-05",),
        ),
    ]


def _explain_decls() -> list[_Decl]:
    held_out = ("held-out rows (validation or test), never the training rows",)
    return [
        _Decl(
            "explain.explanation_stability", explain.explanation_stability,
            explain.STABILITY_SCHEMA, kinds=_FIT_FRAME,
            hidden={**_TRAINING_HIDDEN, "class_weight": _WEIGHTS}, trains=True,
            preconditions=("a leakage pre-check on the same rows comes first",
                           f"development rows only, {_NO_HOLDOUT}"),
            example={"frame": _data("development"), "target": "churned",
                     "model": "logistic_regression"},
            matrix=("G2-EXP-05",),
        ),
        _Decl(
            "explain.native_importance", explain.native_importance,
            explain.EXPLANATION_SCHEMA, kinds={"result": (K.STEP, None)},
            preconditions=("a fitted tree or linear model",),
            example={"result": _step("fit")}, matrix=("G2-EXP-03",),
        ),
        _Decl(
            "explain.partial_dependence", explain.partial_dependence,
            explain.PARTIAL_DEPENDENCE_SCHEMA, kinds=_HELD_OUT, preconditions=held_out,
            example={"result": _step("fit"), "frame": _data("validation"),
                     "feature": "tenure_months"},
            matrix=("G2-EXP-02",),
        ),
        _Decl(
            "explain.permutation_importance", explain.permutation_importance,
            explain.EXPLANATION_SCHEMA, kinds=_HELD_OUT, preconditions=held_out,
            example={"result": _step("fit"), "frame": _data("validation"),
                     "target": "churned"},
            matrix=("G2-EXP-01",),
        ),
        _Decl(
            "explain.selected_features", explain.selected_features,
            "unversioned:FeatureSelection", kinds={"result": (K.STEP, None)},
            preconditions=("a fitted model with coefficients (lasso, elastic net)",),
            example={"result": _step("fit")}, matrix=("G2-ALG-01",),
        ),
        _Decl(
            "explain.shap_values", explain.shap_values, explain.SHAP_SCHEMA,
            kinds={**_HELD_OUT, "background": (K.DATA, U.DESCRIBE)}, extra="explain",
            preconditions=(*held_out, "background rows from the training data"),
            example={"result": _step("fit"), "frame": _data("validation")},
            matrix=("G2-EXP-04",),
        ),
    ]


def _diagnostics_decls() -> list[_Decl]:
    arrays = {"y_true": (K.ARRAY, None), "y_prob": (K.ARRAY, None)}
    return [
        _Decl(
            "diagnostics.apply_threshold", diagnostics.apply_threshold,
            diagnostics.THRESHOLD_EVALUATION_SCHEMA,
            kinds={**_HELD_OUT, "selection": (K.STEP, None)},
            preconditions=("rows other than those that chose the threshold",),
            example={"selection": _step("threshold"), "result": _step("fit"),
                     "frame": _data("holdout"), "target": "churned"},
            matrix=("G2-CAL-03",),
        ),
        _Decl(
            "diagnostics.calibrate_probabilities", diagnostics.calibrate_probabilities,
            diagnostics.CALIBRATED_MODEL_SCHEMA,
            kinds={"train_frame": (K.DATA, U.FIT), "model": (K.MODEL_NAME, None)},
            hidden={**_TRAINING_HIDDEN, "class_weight": _WEIGHTS}, trains=True,
            preconditions=("a binary classifier", "a leakage pre-check on the same rows "
                           "comes first", f"development rows only, {_NO_HOLDOUT}"),
            example={"train_frame": _data("development"), "target": "churned",
                     "model": "logistic_regression"},
            matrix=("G2-CAL-02",),
        ),
        _Decl(
            "diagnostics.calibration_from_scores", diagnostics.calibration_from_scores,
            diagnostics.CALIBRATION_SCHEMA, kinds=arrays,
            preconditions=("scores of rows the model was not trained on",),
            example={"y_true": [0, 1, 1, 0], "y_prob": [0.2, 0.7, 0.9, 0.4], "n_bins": 2},
            matrix=("G2-CAL-01",),
        ),
        _Decl(
            "diagnostics.calibration_report", diagnostics.calibration_report,
            diagnostics.CALIBRATION_SCHEMA, kinds=_HELD_OUT,
            preconditions=("a binary classifier with probabilities", "held-out rows"),
            example={"result": _step("fit"), "frame": _data("validation"),
                     "target": "churned"},
            matrix=("G2-CAL-01",),
        ),
        _Decl(
            "diagnostics.evaluate_subgroups", diagnostics.evaluate_subgroups,
            diagnostics.SUBGROUP_SCHEMA, kinds=_HELD_OUT,
            preconditions=("held-out rows", "a grouping column present in those rows"),
            example={"result": _step("fit"), "frame": _data("validation"),
                     "target": "churned", "by": "plan"},
            matrix=("G2-EVA-01",),
        ),
        _Decl(
            "diagnostics.select_threshold", diagnostics.select_threshold,
            diagnostics.THRESHOLD_SELECTION_SCHEMA,
            kinds={"result": (K.STEP, None), "frame": (K.DATA, U.SELECT)}, selects=True,
            preconditions=("validation rows, never the final holdout (choosing a "
                           "threshold is a selection)",),
            example={"result": _step("fit"), "frame": _data("validation"),
                     "target": "churned",
                     "costs": {"false_positive": 1.0, "false_negative": 5.0}},
            matrix=("G2-CAL-03",),
        ),
        _Decl(
            "diagnostics.threshold_from_scores", diagnostics.threshold_from_scores,
            "value:[threshold, confusion, rows, tie]",
            kinds={"y_true": (K.ARRAY, None), "scores": (K.ARRAY, None)},
            preconditions=("validation scores, never the final holdout",),
            example={"y_true": [0, 1, 1, 0], "scores": [0.2, 0.7, 0.9, 0.4]},
            matrix=("G2-CAL-03",),
        ),
    ]


def _lifecycle_decls() -> list[_Decl]:
    return [
        _Decl(
            "lifecycle.check_frame", lifecycle.check_frame,
            "value:[frame, signature_report]",
            kinds={"signature": (K.STEP, None), "frame": (K.DATA, U.DESCRIBE)},
            example={"signature": _step("signature"), "frame": _data("new_rows")},
            matrix=("G2-LIF-03",),
        ),
        _Decl(
            "lifecycle.load_model", lifecycle.load_model, lifecycle.LOADED_MODEL_SCHEMA,
            kinds={"path": (K.PATH, None)}, hidden={"trusted": _TRUSTED},
            extra="persistence", gate="loads a model from files on disk",
            preconditions=("a directory written by lifecycle.save_model",),
            example={"path": "models/churn"}, matrix=("G2-LIF-02",),
        ),
        _Decl(
            "lifecycle.manifest_value", lifecycle.manifest_value, "value:any",
            kinds={"manifest": (K.STEP, None)},
            example={"manifest": _step("load"), "key": "model/name"},
            matrix=("G2-LIF-05",),
        ),
        _Decl(
            "lifecycle.model_card", lifecycle.model_card, lifecycle.MODEL_CARD_SCHEMA,
            kinds={"source": (K.STEP, None)}, example={"source": _step("load")},
            matrix=("G2-LIF-05",),
        ),
        _Decl(
            "lifecycle.predict_batch", lifecycle.predict_batch,
            lifecycle.BATCH_PREDICTION_SCHEMA,
            kinds={"model": (K.STEP, None), "rows": (K.DATA, U.SCORE)},
            hidden={"options": _INGEST, "limits": _INGEST},
            preconditions=("rows with the model's input columns",),
            example={"model": _step("load"), "rows": _data("new_rows")},
            matrix=("G2-LIF-04",),
        ),
        _Decl(
            "lifecycle.read_manifest", lifecycle.read_manifest, lifecycle.MANIFEST_SCHEMA,
            kinds={"path": (K.PATH, None)}, gate="reads files from disk",
            example={"path": "models/churn"}, matrix=("G2-LIF-02",),
        ),
        _Decl(
            "lifecycle.save_model", lifecycle.save_model, lifecycle.SAVED_MODEL_SCHEMA,
            kinds={"model": (K.STEP, None), "path": (K.PATH, None),
                   "evidence": (K.STEPS, None)},
            extra="persistence", gate="writes model files to disk",
            preconditions=("a fitted model chosen without reading the final holdout",),
            example={"model": _step("fit"), "path": "models/churn"},
            matrix=("G2-LIF-01",),
        ),
        _Decl(
            "lifecycle.signature_from_training", lifecycle.signature_from_training,
            lifecycle.SIGNATURE_SCHEMA, kinds={"training": (K.STEP, None)},
            example={"training": _step("fit")}, matrix=("G2-LIF-03",),
        ),
    ]


def _monitoring_decls() -> list[_Decl]:
    reference = "a reference: training-time rows or a loaded model's saved input profile"
    return [
        _Decl(
            "monitoring.check_performance", monitoring.check_performance,
            monitoring.PERFORMANCE_CHECK_SCHEMA,
            kinds={"model": (K.STEP, None), "frame": (K.DATA, U.CURRENT),
                   "baseline": (K.VALUE_OR_STEP, None)},
            preconditions=("newly labelled rows", "a baseline: a number, an evidence "
                           "step, or a loaded model whose manifest holds one"),
            example={"model": _step("load"), "frame": _data("current"),
                     "target": "churned", "baseline": 0.7},
            matrix=("G2-MON-02",),
        ),
        _Decl(
            "monitoring.detect_drift", monitoring.detect_drift,
            monitoring.DRIFT_REPORT_SCHEMA,
            kinds={"reference": (K.DATA_OR_STEP, U.REFERENCE),
                   "current": (K.DATA, U.CURRENT), "prediction": (K.STEP, None),
                   "performance": (K.STEP, None)},
            preconditions=(reference, "never retrains; recommendations only"),
            example={"reference": _data("reference"), "current": _data("current")},
            matrix=("G2-MON-01", "G2-MON-03"),
        ),
        _Decl(
            "monitoring.population_stability_index",
            monitoring.population_stability_index, "value:float",
            example={"reference": [10, 20, 30], "current": [12, 18, 30]},
            matrix=("G2-MON-01",),
        ),
        _Decl(
            "monitoring.prediction_drift", monitoring.prediction_drift,
            monitoring.PREDICTION_DRIFT_SCHEMA,
            kinds={"model": (K.STEP, None), "reference": (K.DATA, U.REFERENCE),
                   "current": (K.DATA, U.CURRENT)},
            preconditions=(reference,),
            example={"model": _step("load"), "reference": _data("reference"),
                     "current": _data("current")},
            matrix=("G2-MON-02",),
        ),
        _Decl(
            "monitoring.quantile_bin_counts", monitoring.quantile_bin_counts,
            "value:[reference_counts, current_counts]",
            kinds={"reference": (K.ARRAY, None), "current": (K.ARRAY, None)},
            example={"reference": [1.0, 2.0, 3.0, 4.0], "current": [2.0, 3.0, 5.0, 6.0],
                     "bins": 2},
            matrix=("G2-MON-01",),
        ),
    ]


def _governance_decls() -> list[_Decl]:
    return [
        _Decl(
            "governance.data_card", governance.data_card, governance.DATA_CARD_SCHEMA,
            kinds={"data": (K.DATA, U.DESCRIBE)},
            hidden={"load_metadata": _INGEST, "config": _CONFIG},
            preconditions=("values stay redacted unless a person decides otherwise",),
            example={"data": _data("development"), "name": "customers"},
            matrix=("G2-GOV-02",),
        ),
        _Decl(
            "governance.fairness_from_predictions", governance.fairness_from_predictions,
            governance.FAIRNESS_SCHEMA,
            kinds={"y_true": (K.ARRAY, None), "y_pred": (K.ARRAY, None),
                   "sensitive_values": (K.ARRAY, None)},
            preconditions=("an explicitly named sensitive attribute",),
            example={"y_true": [1, 0, 1, 0], "y_pred": [1, 0, 0, 0],
                     "sensitive_values": ["a", "a", "b", "b"], "positive_label": 1,
                     "sensitive": "region", "min_group_rows": 1},
            matrix=("G2-GOV-01",),
        ),
        _Decl(
            "governance.fairness_report", governance.fairness_report,
            governance.FAIRNESS_SCHEMA,
            kinds={"model": (K.STEP, None), "frame": (K.DATA, U.EVALUATE)},
            preconditions=("an explicitly named sensitive column", "held-out rows"),
            example={"model": _step("fit"), "frame": _data("validation"),
                     "target": "churned", "sensitive": "region"},
            matrix=("G2-GOV-01",),
        ),
    ]


def _forecasting_decls() -> list[_Decl]:
    series = {"frame": (K.DATA, U.SERIES), "model": (K.FORECAST_MODEL, None)}
    ordered = ("a table declared with its time column (rows ordered in time)",
               "regular timestamps without gaps or repeats")
    arrays = {"actual": (K.ARRAY, None), "predicted": (K.ARRAY, None)}
    return [
        _Decl(
            "forecasting.fit_forecast", forecasting.fit_forecast,
            forecasting.FORECAST_SCHEMA, kinds=series, extra="forecasting",
            preconditions=ordered,
            example={"frame": _data("sales"), "value_column": "units",
                     "time_column": "month", "model": {"kind": "ets", "trend": "add"},
                     "horizon": 6},
            matrix=("G2-FOR-01", "G2-FOR-02", "G2-FOR-05"),
        ),
        _Decl(
            "forecasting.forecast_metrics", forecasting.forecast_metrics,
            forecasting.METRICS_SCHEMA,
            example={"actual": [10.0, 12.0], "predicted": [11.0, 12.5],
                     "training": [8.0, 9.0, 10.0]},
            matrix=("G2-FOR-04",),
        ),
        _Decl(
            "forecasting.mase", forecasting.mase, "value:float",
            kinds={**arrays, "training": (K.ARRAY, None)},
            example={"actual": [10.0, 12.0], "predicted": [11.0, 12.5],
                     "training": [8.0, 9.0, 10.0]},
            matrix=("G2-FOR-04",),
        ),
        _Decl(
            "forecasting.minimum_history", forecasting.minimum_history, "value:int",
            kinds={"spec": (K.FORECAST_MODEL, None)},
            example={"spec": {"kind": "arima", "order": [1, 0, 0]}, "seasonal_period": None},
            matrix=("G2-FOR-03",),
        ),
        _Decl(
            "forecasting.naive_scale", forecasting.naive_scale, "value:float",
            kinds={"training": (K.ARRAY, None)}, example={"training": [8.0, 9.0, 11.0]},
            matrix=("G2-FOR-04",),
        ),
        _Decl(
            "forecasting.plan_origins", forecasting.plan_origins,
            "value:[[train_start, position], ...]",
            example={"length": 36, "horizon": 3, "step": 3, "min_train_size": 24,
                     "window": "expanding"},
            matrix=("G2-FOR-03",),
        ),
        _Decl(
            "forecasting.prepare_series", forecasting.prepare_series,
            "unversioned:PreparedSeries", kinds={"frame": (K.DATA, U.SERIES)},
            preconditions=ordered,
            example={"frame": _data("sales"), "value_column": "units",
                     "time_column": "month"},
            matrix=("G2-FOR-03",),
        ),
        _Decl(
            "forecasting.rolling_backtest", forecasting.rolling_backtest,
            forecasting.BACKTEST_SCHEMA, kinds=series, extra="forecasting",
            preconditions=(*ordered, "enough history for every origin"),
            example={"frame": _data("sales"), "value_column": "units",
                     "time_column": "month", "model": {"kind": "ets"}, "horizon": 3},
            matrix=("G2-FOR-03", "G2-FOR-04", "G2-FOR-05"),
        ),
        _Decl(
            "forecasting.smape", forecasting.smape, "value:[smape, both_zero_pairs]",
            kinds=arrays, example={"actual": [10.0, 12.0], "predicted": [11.0, 12.5]},
            matrix=("G2-FOR-04",),
        ),
    ]


def _deep_and_step_decls() -> list[_Decl]:
    return [
        _Decl(
            "deep.estimate_megabytes", deep.estimate_megabytes, "value:float",
            kinds={"settings": (K.MLP_SETTINGS, None)},
            example={"settings": {}, "rows": 10000, "n_inputs": 20, "n_outputs": 2},
            matrix=("G2-DL-02",),
        ),
        _Decl(
            "deep.flatten_batch", deep.flatten_batch, "value:ndarray",
            not_plannable=_IN_MEMORY, matrix=("G2-INT-01",),
        ),
        _Decl(
            "deep.batch_targets", deep.batch_targets, "value:ndarray",
            not_plannable=_IN_MEMORY, matrix=("G2-INT-01",),
        ),
        _Decl(
            "deep.require_torch", deep.require_torch, "value:module",
            not_plannable=("returns the PyTorch module itself; ask the registry whether "
                           "the 'deep' extra is available instead"),
            extra="deep", matrix=("G2-DL-01",),
        ),
        _Decl(
            "profiling.check_leakage", steps.check_leakage, steps.LEAKAGE_CHECK_SCHEMA,
            kinds={"frame": (K.DATA, U.DESCRIBE)}, checks_leakage=True,
            preconditions=("the rows a later step trains on, with the same target",),
            example={"frame": _data("development"), "target": "churned"},
            matrix=("G2-ORC-02",),
        ),
        _Decl(
            "training.fit_model", steps.fit_model, steps.FITTED_MODEL_SCHEMA,
            kinds=_FIT_FRAME, trains=True,
            preconditions=("a leakage pre-check on the same rows comes first",
                           f"training rows only, {_NO_HOLDOUT}"),
            example={"frame": _data("development"), "target": "churned",
                     "model": "logistic_regression"},
            matrix=("G2-ORC-01",),
        ),
    ]


def _interop_decls() -> list[_Decl]:
    records = ("a records CSV and its schema.json written by a producer library (image, "
               "text or audio kit), inside the workspace",)
    return [
        _Decl(
            "interop.load_records", interop.load_records, interop.RECORDS_FRAME_SCHEMA,
            kinds={"csv_path": (K.PATH, None), "schema_path": (K.PATH, None)},
            hidden={"limits": _LIMITS}, preconditions=records,
            example={"csv_path": "records/records.csv"}, matrix=("G2-INT-01",),
        ),
        _Decl(
            "interop.read_records_schema", interop.read_records_schema,
            interop.RECORDS_SCHEMA_SCHEMA, kinds={"path": (K.PATH, None)},
            preconditions=records, example={"path": "records/schema.json"},
            matrix=("G2-INT-01",),
        ),
        _Decl(
            "interop.align_samples", interop.align_samples,
            interop.SAMPLE_ALIGNMENT_SCHEMA,
            preconditions=("every modality uses the same sample id for one sample",),
            example={"sources": {"image": ["s1", "s2", "s3"], "text": ["s3", "s1"]}},
            matrix=("G2-INT-01",),
        ),
        _Decl(
            "interop.split_by_sample", interop.split_by_sample,
            interop.ALIGNED_FOLDS_SCHEMA, kinds={"alignment": (K.STEP, None)},
            preconditions=("groups for near-duplicate samples, when they exist",),
            example={"alignment": _step("align"), "groups": {"s1": "g1", "s3": "g2"},
                     "n_splits": 2},
            matrix=("G2-INT-01",),
        ),
        _Decl(
            "interop.check_split_consistency", interop.check_split_consistency,
            interop.SPLIT_CONSISTENCY_SCHEMA,
            example={"assignments": {"image": {"s1": "train", "s2": "test"},
                                     "text": {"s1": "train", "s2": "train"}},
                     "groups": {"s1": "g1", "s2": "g2"}},
            matrix=("G2-INT-01",),
        ),
        _Decl(
            "interop.check_sample_ids", interop.check_sample_ids, "value:[sample_id, ...]",
            example={"ids": ["s1", "s2"]}, matrix=("G2-INT-01",),
        ),
        _Decl(
            "interop.check_dataset_reference", interop.check_dataset_reference,
            "value:null", not_plannable=_IN_MEMORY, matrix=("G2-INT-01",),
        ),
        _Decl(
            "interop.check_tensor_batch", interop.check_tensor_batch, "value:ndarray",
            not_plannable=_IN_MEMORY, matrix=("G2-INT-01",),
        ),
    ]


def _declarations() -> list[_Decl]:
    return [
        *_validation_decls(), *_optimization_decls(), *_explain_decls(),
        *_diagnostics_decls(), *_lifecycle_decls(), *_monitoring_decls(),
        *_governance_decls(), *_forecasting_decls(), *_deep_and_step_decls(),
        *_interop_decls(),
    ]


def _build(decl: _Decl) -> Capability:
    params, problems = param_specs(decl.function, kinds=decl.kinds, hidden=decl.hidden)
    if problems:
        raise CapabilityDeclarationError(f"{decl.id}: " + "; ".join(problems))
    engine = decl.id.split(".", 1)[0]
    return Capability(
        id=decl.id,
        engine=engine,
        function=f"{decl.function.__module__}.{decl.function.__qualname__}",
        summary=summary_line(decl.function),
        params=params,
        hidden=dict(decl.hidden),
        output_schema=decl.output,
        extra=decl.extra,
        param_extras={k: dict(v) for k, v in decl.param_extras.items()},
        gated=bool(decl.gate),
        gate_reason=decl.gate,
        preconditions=decl.preconditions,
        example=dict(decl.example),
        trains=decl.trains,
        selects_model=decl.selects,
        checks_leakage=decl.checks_leakage,
        plannable=not decl.not_plannable,
        not_plannable_reason=decl.not_plannable,
        matrix_ids=decl.matrix,
        call=decl.function,
    )


@lru_cache(maxsize=1)
def build_capabilities() -> tuple[Capability, ...]:
    """Every capability, sorted by id. Built once per process from the code."""
    built = [_build(decl) for decl in _declarations()]
    ids = [capability.id for capability in built]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise CapabilityDeclarationError(f"duplicate capability ids: {duplicates}")
    return tuple(sorted(built, key=lambda capability: capability.id))
