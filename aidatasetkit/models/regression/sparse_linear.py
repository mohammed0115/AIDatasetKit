"""Penalised least squares that can zero coefficients (Gen II W13, D-147).

``elastic_net_regressor`` (alias ``elastic_net``) mixes an L1 and an L2 penalty;
``lasso_regressor`` (alias ``lasso``) is the pure L1 case. The L1 part sets
coefficients exactly to zero, so the fitted model *selects* features:
:func:`aidatasetkit.explain.selected_features` lists the ones left non-zero.

Both are ``opt_in=True`` (D-144). Scaling is required for the same reason as
Ridge -- the penalty reads the unit a feature was recorded in -- and both accept
a sparse matrix and refuse ``NaN`` (tests/unit/test_g2_w13_supervised.py).
``alpha=1.0`` restates the scikit-learn default; it is a strength on the
standardised features, not a tuned value. ``optimize()`` searches it.
"""

from __future__ import annotations

from typing import Any, ClassVar

from sklearn.linear_model import ElasticNet, Lasso

from aidatasetkit.core.types import Backend, Estimator, Interpretability, TaskType
from aidatasetkit.models.base import ModelStrategy
from aidatasetkit.models.capabilities import ModelCapabilities
from aidatasetkit.models.registry import register_model

__all__ = ["ElasticNetStrategy", "LassoStrategy"]

_CAPABILITIES = ModelCapabilities(
    task_type=TaskType.REGRESSION,
    backend=Backend.SKLEARN,
    supports_predict_proba=False,
    requires_scaling=True,
    supports_sparse_input=True,
    supports_multiclass=False,
    handles_missing_values=False,
    interpretability_level=Interpretability.HIGH,
    is_baseline=False,
)


@register_model(aliases=("elastic_net", "elasticnet"), opt_in=True)
class ElasticNetStrategy(ModelStrategy):
    """L1 + L2 penalised least squares (coordinate descent)."""

    name: ClassVar[str] = "elastic_net_regressor"
    capabilities: ClassVar[ModelCapabilities] = _CAPABILITIES

    def default_params(self) -> dict[str, Any]:
        """scikit-learn defaults restated, with a 10,000-iteration budget."""
        return {"alpha": 1.0, "l1_ratio": 0.5, "max_iter": 10_000,
                "random_state": self.config.random_state}

    def build(self, **params: Any) -> Estimator:
        """Construct a new, unfitted :class:`~sklearn.linear_model.ElasticNet`."""
        return self._construct(ElasticNet, self.resolve_params(**params), self.name)


@register_model(aliases=("lasso",), opt_in=True)
class LassoStrategy(ModelStrategy):
    """L1 penalised least squares (coordinate descent)."""

    name: ClassVar[str] = "lasso_regressor"
    capabilities: ClassVar[ModelCapabilities] = _CAPABILITIES

    def default_params(self) -> dict[str, Any]:
        """scikit-learn defaults restated, with a 10,000-iteration budget."""
        return {"alpha": 1.0, "max_iter": 10_000, "random_state": self.config.random_state}

    def build(self, **params: Any) -> Estimator:
        """Construct a new, unfitted :class:`~sklearn.linear_model.Lasso`."""
        return self._construct(Lasso, self.resolve_params(**params), self.name)
