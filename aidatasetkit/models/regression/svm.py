"""Support vector regression (Gen II W13, D-145).

``svr_regressor`` (alias ``svr``): epsilon-insensitive kernel regression, with
the 50,000-row guard of :mod:`aidatasetkit.models._svm`. Registered
``opt_in=True`` (D-144). Scaling required; sparse input accepted; ``NaN``
refused (tests/unit/test_g2_w13_supervised.py).
"""

from __future__ import annotations

from typing import Any, ClassVar

from aidatasetkit.core.types import Backend, Estimator, Interpretability, TaskType
from aidatasetkit.models._svm import SVM_ROW_LIMIT, GuardedSVR
from aidatasetkit.models.base import ModelStrategy
from aidatasetkit.models.capabilities import ModelCapabilities
from aidatasetkit.models.registry import register_model

__all__ = ["SVRStrategy"]


@register_model(aliases=("svr", "svm"), opt_in=True)
class SVRStrategy(ModelStrategy):
    """RBF-kernel support vector regression with a 50k-row guard."""

    name: ClassVar[str] = "svr_regressor"

    capabilities: ClassVar[ModelCapabilities] = ModelCapabilities(
        task_type=TaskType.REGRESSION,
        backend=Backend.SKLEARN,
        supports_predict_proba=False,
        requires_scaling=True,
        supports_sparse_input=True,
        supports_multiclass=False,
        handles_missing_values=False,
        interpretability_level=Interpretability.LOW,
        is_baseline=False,
    )

    def default_params(self) -> dict[str, Any]:
        """scikit-learn's ``SVR`` defaults restated, plus the row limit."""
        return {"C": 1.0, "kernel": "rbf", "gamma": "scale", "epsilon": 0.1,
                "max_rows": SVM_ROW_LIMIT}

    def build(self, **params: Any) -> Estimator:
        """Construct a new, unfitted :class:`~aidatasetkit.models._svm.GuardedSVR`."""
        return self._construct(GuardedSVR, self.resolve_params(**params), self.name)
