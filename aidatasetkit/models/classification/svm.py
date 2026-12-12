"""Support vector classifiers (Gen II W13, D-145).

``svc_classifier`` (alias ``svc``) is a kernel SVM; ``linear_svc_classifier``
(alias ``linear_svc``) is the linear one for wide data and many rows. Both give
probabilities through ``CalibratedClassifierCV`` on an inner split of the
training rows, never ``SVC(probability=True)``; see
:mod:`aidatasetkit.models._svm`. ``svc`` refuses more than 50,000 training rows
and names ``linear_svc``.

Both are registered ``opt_in=True`` (D-144): resolved by name, never added to a
default "compare every model" run, so no existing comparison changes.

Capabilities (tests/unit/test_g2_w13_supervised.py): probabilities; scaling
required (an RBF kernel and a hinge penalty are distances and norms); a scipy
sparse matrix is accepted; ``NaN`` is refused; any number of classes.
"""

from __future__ import annotations

from typing import Any, ClassVar

from aidatasetkit.core.types import Backend, Estimator, Interpretability, TaskType
from aidatasetkit.models._svm import SVM_ROW_LIMIT, CalibratedLinearSVC, CalibratedSVC
from aidatasetkit.models.base import ModelStrategy
from aidatasetkit.models.capabilities import ModelCapabilities
from aidatasetkit.models.registry import register_model

__all__ = ["LinearSVCStrategy", "SVCStrategy"]

_CAPABILITIES = ModelCapabilities(
    task_type=TaskType.CLASSIFICATION,
    backend=Backend.SKLEARN,
    supports_predict_proba=True,
    requires_scaling=True,
    supports_sparse_input=True,
    supports_multiclass=True,
    handles_missing_values=False,
    interpretability_level=Interpretability.LOW,
    is_baseline=False,
)


@register_model(aliases=("svc", "svm"), opt_in=True)
class SVCStrategy(ModelStrategy):
    """RBF-kernel SVM with calibrated probabilities and a 50k-row guard."""

    name: ClassVar[str] = "svc_classifier"
    capabilities: ClassVar[ModelCapabilities] = _CAPABILITIES

    def default_params(self) -> dict[str, Any]:
        """scikit-learn's ``SVC`` defaults restated, three-fold sigmoid calibration."""
        return {
            "C": 1.0, "kernel": "rbf", "gamma": "scale", "calibration_cv": 3,
            "calibration_method": "sigmoid", "max_rows": SVM_ROW_LIMIT,
            "random_state": self.config.random_state,
        }

    def build(self, **params: Any) -> Estimator:
        """Construct a new, unfitted :class:`~aidatasetkit.models._svm.CalibratedSVC`."""
        return self._construct(CalibratedSVC, self.resolve_params(**params), self.name)


@register_model(aliases=("linear_svc",), opt_in=True)
class LinearSVCStrategy(ModelStrategy):
    """Linear SVM (liblinear) with calibrated probabilities; no row guard."""

    name: ClassVar[str] = "linear_svc_classifier"
    capabilities: ClassVar[ModelCapabilities] = _CAPABILITIES

    def default_params(self) -> dict[str, Any]:
        """``C=1``, a 5,000-iteration budget, three-fold sigmoid calibration."""
        return {
            "C": 1.0, "max_iter": 5000, "calibration_cv": 3,
            "calibration_method": "sigmoid", "random_state": self.config.random_state,
        }

    def build(self, **params: Any) -> Estimator:
        """Construct a new, unfitted :class:`~aidatasetkit.models._svm.CalibratedLinearSVC`."""
        return self._construct(CalibratedLinearSVC, self.resolve_params(**params), self.name)
