"""AIDatasetKit: from a raw tabular frame to a model-ready dataset.

The library is a toolkit, not an AutoML system. It profiles, measures, warns,
prepares, and ranks; it never edits data or picks a model on the analyst's
behalf.

Phase 1 is under construction. The public surface grows one layer at a time and
this module re-exports only what is implemented and tested.
"""

from importlib.metadata import PackageNotFoundError, version
from logging import NullHandler, getLogger

from aidatasetkit.core import (
    AIDatasetKitError,
    Backend,
    ColumnKind,
    ColumnKinds,
    Estimator,
    Interpretability,
    KitConfig,
    KitLimits,
    PreprocessingProfile,
    ProbabilisticEstimator,
    RunMetadata,
    Severity,
    TargetProfile,
    TaskType,
    detect_column_kinds,
    to_float_array,
)

try:
    __version__ = version("aidatasetkit")
except PackageNotFoundError:  # pragma: no cover - source checkout without install
    __version__ = "0.0.0+unknown"

# A library configures no handlers; the application decides where logs go.
getLogger(__name__).addHandler(NullHandler())


#: Names resolved lazily from :mod:`aidatasetkit.validation` (Gen II, W1).
_LAZY_VALIDATION: frozenset[str] = frozenset(
    {"CrossValidationResult", "ValidationRecommendation", "cross_validate", "recommend_validation"}
)


#: Names resolved lazily from :mod:`aidatasetkit.optimization` (Gen II, W2).
_LAZY_OPTIMIZATION: frozenset[str] = frozenset(
    {
        "Budget",
        "HoldoutSelectionResult",
        "NestedCrossValidationResult",
        "SearchResult",
        "SearchSpace",
        "nested_cross_validate",
        "select_then_evaluate",
        "tune",
    }
)


#: Names resolved lazily from :mod:`aidatasetkit.explain` (Gen II, W3).
_LAZY_EXPLAIN: frozenset[str] = frozenset(
    {
        "Explanation",
        "ExplanationStability",
        "PartialDependence",
        "ShapExplanation",
        "explanation_stability",
        "native_importance",
        "partial_dependence",
        "permutation_importance",
        "shap_values",
    }
)


#: Names resolved lazily from :mod:`aidatasetkit.diagnostics` (Gen II, W3).
_LAZY_DIAGNOSTICS: frozenset[str] = frozenset(
    {
        "CalibratedModel",
        "CalibrationReport",
        "CostMatrix",
        "SubgroupEvaluation",
        "ThresholdEvaluation",
        "ThresholdSelection",
        "apply_threshold",
        "calibrate_probabilities",
        "calibration_report",
        "evaluate_subgroups",
        "select_threshold",
    }
)


#: Names resolved lazily from :mod:`aidatasetkit.lifecycle` (Gen II, W4).
_LAZY_LIFECYCLE: frozenset[str] = frozenset(
    {
        "BatchPrediction",
        "LoadedModel",
        "ModelCard",
        "ModelManifest",
        "ModelSignature",
        "SavedModel",
        "load_model",
        "model_card",
        "predict_batch",
        "save_model",
    }
)


#: Names resolved lazily from :mod:`aidatasetkit.monitoring` (Gen II, W5).
_LAZY_MONITORING: frozenset[str] = frozenset(
    {
        "DriftReport",
        "FeatureDrift",
        "PerformanceCheck",
        "PredictionDrift",
        "check_performance",
        "detect_drift",
        "prediction_drift",
    }
)


#: Names resolved lazily from :mod:`aidatasetkit.governance` (Gen II, W5).
_LAZY_GOVERNANCE: frozenset[str] = frozenset(
    {"DataCard", "FairnessReport", "data_card", "fairness_from_predictions", "fairness_report"}
)


#: Names resolved lazily from :mod:`aidatasetkit.forecasting` (Gen II, W6).
_LAZY_FORECASTING: frozenset[str] = frozenset(
    {
        "ARIMA",
        "BacktestReport",
        "ETS",
        "ForecastMetrics",
        "ModelForecast",
        "fit_forecast",
        "forecast_metrics",
        "rolling_backtest",
    }
)


#: Names resolved lazily from :mod:`aidatasetkit.deep` (Gen II, W7).
_LAZY_DEEP: frozenset[str] = frozenset(
    {"TorchMLPClassifier", "TorchMLPRegressor", "TrainingHistory"}
)



#: Names resolved lazily from :mod:`aidatasetkit.capabilities` and
#: :mod:`aidatasetkit.orchestration` (Gen II, W8).
_LAZY_CAPABILITIES: frozenset[str] = frozenset({"Capability", "list_capabilities"})
_LAZY_ORCHESTRATION: frozenset[str] = frozenset(
    {
        "Approval",
        "Plan",
        "PlanStep",
        "RunReport",
        "approve",
        "build_plan",
        "execute",
        "validate_plan",
    }
)

def __getattr__(name: str):
    """Resolve the high-level entry point on first use, not on import.

    ``from aidatasetkit import AIDataFacade`` has to work -- an API nobody can
    find is not an API. But the facade reaches the training layer and therefore
    scikit-learn, which costs several seconds, and importing it eagerly would
    make ``import aidatasetkit`` pay that price for every caller including the
    ones that only wanted a type. The CLI in particular keeps its file checks
    ahead of any heavy import so that a mistyped path costs milliseconds; an
    eager facade here would quietly undo that.

    PEP 562 lets the name be discoverable and the cost be deferred to whoever
    actually asks for it.
    """
    if name == "AIDataFacade":
        from aidatasetkit.facade import AIDataFacade

        return AIDataFacade
    if name == "DomainRule":
        from aidatasetkit.profiling.context import DomainRule

        return DomainRule
    if name in _LAZY_VALIDATION:
        # Gen II validation engine: reaches scikit-learn and SciPy, so it is
        # resolved on first use for the same reason as the facade.
        import importlib

        return getattr(importlib.import_module("aidatasetkit.validation"), name)
    if name in _LAZY_OPTIMIZATION:
        # Gen II optimisation engine: same reason; Optuna is never imported here.
        import importlib

        return getattr(importlib.import_module("aidatasetkit.optimization"), name)
    if name in _LAZY_EXPLAIN:
        # Gen II explainability engine: same reason; shap is imported only by
        # shap_values, never here.
        import importlib

        return getattr(importlib.import_module("aidatasetkit.explain"), name)
    if name in _LAZY_DIAGNOSTICS:
        # Gen II diagnostics (calibration, thresholds, subgroups): same reason.
        import importlib

        return getattr(importlib.import_module("aidatasetkit.diagnostics"), name)
    if name in _LAZY_LIFECYCLE:
        # Gen II model lifecycle: same reason; skops is imported only inside
        # save_model / load_model, never here.
        import importlib

        return getattr(importlib.import_module("aidatasetkit.lifecycle"), name)
    if name in _LAZY_MONITORING or name in _LAZY_GOVERNANCE:
        # Gen II monitoring and governance: they reach SciPy and scikit-learn,
        # so they are resolved on first use for the same reason.
        import importlib

        engine = "monitoring" if name in _LAZY_MONITORING else "governance"
        return getattr(importlib.import_module(f"aidatasetkit.{engine}"), name)
    if name in _LAZY_FORECASTING:
        # Gen II forecasting: same reason; statsmodels is imported only when a
        # model is fitted, never here.
        import importlib

        return getattr(importlib.import_module("aidatasetkit.forecasting"), name)
    if name in _LAZY_DEEP:
        # Gen II deep learning: the estimators reach scikit-learn; PyTorch is
        # imported only when a network is trained or used, never here.
        import importlib

        return getattr(importlib.import_module("aidatasetkit.deep"), name)
    if name in _LAZY_CAPABILITIES or name in _LAZY_ORCHESTRATION:
        # Gen II capability registry and plans: they describe and call every
        # engine, so they are resolved on first use; no optional backend is
        # imported by listing capabilities or validating a plan.
        import importlib

        package = "capabilities" if name in _LAZY_CAPABILITIES else "orchestration"
        return getattr(importlib.import_module(f"aidatasetkit.{package}"), name)
    if name == "Guidance":
        from aidatasetkit.evidence.guidance import Guidance

        return Guidance
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Add the lazily-resolved names to the module's real directory.

    A union, not a replacement. Returning ``__all__`` alone hid every submodule
    and every module dunder, so ``dir(aidatasetkit)`` stopped showing ``core``,
    ``training`` and the rest -- names the documentation tells people to import.
    """
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "AIDataFacade",
    "AIDatasetKitError",
    "ARIMA",
    "Approval",
    "Backend",
    "BacktestReport",
    "BatchPrediction",
    "Budget",
    "CalibratedModel",
    "CalibrationReport",
    "Capability",
    "ColumnKind",
    "ColumnKinds",
    "CostMatrix",
    "CrossValidationResult",
    "DataCard",
    "DomainRule",
    "DriftReport",
    "ETS",
    "Estimator",
    "Explanation",
    "ExplanationStability",
    "FairnessReport",
    "FeatureDrift",
    "ForecastMetrics",
    "Guidance",
    "HoldoutSelectionResult",
    "Interpretability",
    "KitConfig",
    "KitLimits",
    "LoadedModel",
    "ModelCard",
    "ModelForecast",
    "ModelManifest",
    "ModelSignature",
    "NestedCrossValidationResult",
    "PartialDependence",
    "PerformanceCheck",
    "Plan",
    "PlanStep",
    "PredictionDrift",
    "PreprocessingProfile",
    "ProbabilisticEstimator",
    "RunMetadata",
    "RunReport",
    "SavedModel",
    "SearchResult",
    "SearchSpace",
    "Severity",
    "ShapExplanation",
    "SubgroupEvaluation",
    "TargetProfile",
    "TaskType",
    "ThresholdEvaluation",
    "ThresholdSelection",
    "TorchMLPClassifier",
    "TorchMLPRegressor",
    "TrainingHistory",
    "ValidationRecommendation",
    "__version__",
    "apply_threshold",
    "approve",
    "build_plan",
    "calibrate_probabilities",
    "calibration_report",
    "check_performance",
    "cross_validate",
    "data_card",
    "detect_column_kinds",
    "detect_drift",
    "evaluate_subgroups",
    "execute",
    "explanation_stability",
    "fairness_from_predictions",
    "fairness_report",
    "fit_forecast",
    "forecast_metrics",
    "list_capabilities",
    "load_model",
    "model_card",
    "native_importance",
    "nested_cross_validate",
    "partial_dependence",
    "permutation_importance",
    "predict_batch",
    "prediction_drift",
    "recommend_validation",
    "rolling_backtest",
    "save_model",
    "select_then_evaluate",
    "select_threshold",
    "shap_values",
    "to_float_array",
    "tune",
    "validate_plan",
]
