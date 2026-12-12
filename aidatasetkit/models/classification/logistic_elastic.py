"""Logistic regression with an elastic-net penalty (Gen II W13, D-147).

``elastic_net_logistic_classifier`` (aliases ``logistic_elastic_net``,
``elastic_net``): ``LogisticRegression(solver="saga", l1_ratio=0.5)``. The L1
part zeroes coefficients, so :func:`aidatasetkit.explain.selected_features`
reports the features the fit kept.

scikit-learn 1.8 deprecated ``penalty``: there the mix is stated by
``l1_ratio`` alone, while 1.6 and 1.7 need ``penalty="elasticnet"`` or they
ignore ``l1_ratio`` with a warning. :func:`elastic_net_penalty` returns
whichever the installed version needs, so the model is the same on both stacks.

``opt_in=True`` (D-144). saga is a stochastic solver over the rows and needs
scaled features (declared), accepts a sparse matrix and refuses ``NaN``.
"""

from __future__ import annotations

import inspect
from typing import Any, ClassVar

from sklearn.linear_model import LogisticRegression

from aidatasetkit.core.types import Backend, Estimator, Interpretability, TaskType
from aidatasetkit.models.base import ModelStrategy
from aidatasetkit.models.capabilities import ModelCapabilities
from aidatasetkit.models.registry import register_model

__all__ = ["ElasticNetLogisticStrategy", "elastic_net_penalty"]


def elastic_net_penalty() -> dict[str, Any]:
    """``{"penalty": "elasticnet"}`` where the installed scikit-learn needs it, else ``{}``."""
    default = inspect.signature(LogisticRegression).parameters["penalty"].default
    return {} if default == "deprecated" else {"penalty": "elasticnet"}


@register_model(aliases=("logistic_elastic_net", "elastic_net"), opt_in=True)
class ElasticNetLogisticStrategy(ModelStrategy):
    """Logistic regression, saga solver, L1/L2 mix ``l1_ratio=0.5``."""

    name: ClassVar[str] = "elastic_net_logistic_classifier"

    capabilities: ClassVar[ModelCapabilities] = ModelCapabilities(
        task_type=TaskType.CLASSIFICATION,
        backend=Backend.SKLEARN,
        supports_predict_proba=True,
        requires_scaling=True,
        supports_sparse_input=True,
        supports_multiclass=True,
        handles_missing_values=False,
        interpretability_level=Interpretability.HIGH,
        is_baseline=False,
    )

    def default_params(self) -> dict[str, Any]:
        """saga, ``l1_ratio=0.5``, ``C=1``, a 5,000-iteration budget."""
        return {
            **elastic_net_penalty(), "solver": "saga", "l1_ratio": 0.5, "C": 1.0,
            "max_iter": 5000, "random_state": self.config.random_state,
        }

    def build(self, **params: Any) -> Estimator:
        """Construct a new, unfitted :class:`~sklearn.linear_model.LogisticRegression`."""
        return self._construct(LogisticRegression, self.resolve_params(**params), self.name)
