"""The tabular MLP regressor over PyTorch (Gen II W7, G2-DL-01, D-105).

Registered as ``mlp_torch_regressor`` (alias ``mlp_torch``) with
``requires_package="torch"`` and ``opt_in=True``: without the ``deep`` extra it
stays resolvable and ``create`` raises ``MissingDependencyError`` naming
``pip install aidatasetkit[deep]``; with it, it is trained only when named.

Capabilities, verified by fitting (tests/unit/test_g2_w7_estimators.py):
features must be scaled, dense (sparse refused with ``TypeError``) and
complete (``NaN`` refused with ``ValueError``); nothing readable in the
fitted weights.
"""

from __future__ import annotations

from typing import Any, ClassVar

from aidatasetkit.core.types import Backend, Estimator, Interpretability, TaskType
from aidatasetkit.deep.estimator import TorchMLPRegressor
from aidatasetkit.models.base import ModelStrategy
from aidatasetkit.models.capabilities import ModelCapabilities
from aidatasetkit.models.registry import register_model

__all__ = ["TorchMLPRegressorStrategy"]


@register_model(aliases=("mlp_torch",), requires_package="torch", opt_in=True)
class TorchMLPRegressorStrategy(ModelStrategy):
    """A multi-layer perceptron regressor trained with PyTorch on the CPU."""

    name: ClassVar[str] = "mlp_torch_regressor"

    capabilities: ClassVar[ModelCapabilities] = ModelCapabilities(
        task_type=TaskType.REGRESSION,
        backend=Backend.PYTORCH,
        supports_predict_proba=False,
        requires_scaling=True,
        supports_sparse_input=False,
        supports_multiclass=False,
        handles_missing_values=False,
        interpretability_level=Interpretability.LOW,
        is_baseline=False,
    )

    def default_params(self) -> dict[str, Any]:
        """The estimator's tabular defaults, seeded from the configuration."""
        return {"random_state": self.config.random_state}

    def build(self, **params: Any) -> Estimator:
        """Construct a new, unfitted :class:`~aidatasetkit.deep.TorchMLPRegressor`."""
        return self._construct(TorchMLPRegressor, self.resolve_params(**params), self.name)
