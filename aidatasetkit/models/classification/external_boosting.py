"""XGBoost, LightGBM and CatBoost classifiers (Gen II W13, D-146; extra ``boosting``).

Each is registered with ``requires_package`` and ``opt_in=True`` (D-144): listed in
the catalog whether or not installed, never part of a default comparison, and
asking for one without its package raises ``MissingDependencyError`` naming
``pip install aidatasetkit[boosting]``. The adapters, and the rules they keep
(early stopping on an inner split of the training rows only, native categories
only when declared, CatBoost writing no files), are in
:mod:`aidatasetkit.models._boosting`.

Capabilities (tests/unit/test_g2_w13_supervised.py): ``NaN`` consumed natively
(all three learn a direction for missing values), no scaling needed, a dense
matrix (the adapter densifies, so ``supports_sparse_input=False`` keeps the
pipeline from building a sparse one only to have it expanded), importances
readable. CatBoost alone declares ``native_categorical``: its categorical
columns reach it as integer codes and it is told which they are.
"""

from __future__ import annotations

from typing import Any, ClassVar

from aidatasetkit.core.types import Backend, Estimator, Interpretability, TaskType
from aidatasetkit.models._boosting import (
    CatBoostClassifierAdapter,
    LightGBMClassifierAdapter,
    XGBoostClassifierAdapter,
)
from aidatasetkit.models.base import ModelStrategy
from aidatasetkit.models.capabilities import ModelCapabilities
from aidatasetkit.models.registry import register_model

__all__ = [
    "CatBoostClassifierStrategy",
    "LightGBMClassifierStrategy",
    "XGBoostClassifierStrategy",
]


def _capabilities(backend: Backend, native_categorical: bool = False) -> ModelCapabilities:
    return ModelCapabilities(
        task_type=TaskType.CLASSIFICATION,
        backend=backend,
        supports_predict_proba=True,
        requires_scaling=False,
        supports_sparse_input=False,
        supports_multiclass=True,
        handles_missing_values=True,
        interpretability_level=Interpretability.MEDIUM,
        is_baseline=False,
        native_categorical=native_categorical,
    )


class _Booster(ModelStrategy):
    adapter: ClassVar[type]

    def default_params(self) -> dict[str, Any]:
        """100 trees, learning rate 0.1, no early stopping, one thread, seeded."""
        return {
            "n_estimators": 100, "learning_rate": 0.1, "early_stopping_rounds": None,
            "validation_fraction": 0.1, "n_jobs": 1,
            "random_state": self.config.random_state,
        }

    def build(self, **params: Any) -> Estimator:
        """Construct a new, unfitted adapter."""
        return self._construct(self.adapter, self.resolve_params(**params), self.name)


@register_model(aliases=("xgboost", "xgb"), requires_package="xgboost", opt_in=True)
class XGBoostClassifierStrategy(_Booster):
    """``xgboost.XGBClassifier`` (hist)."""

    name: ClassVar[str] = "xgboost_classifier"
    capabilities: ClassVar[ModelCapabilities] = _capabilities(Backend.XGBOOST)
    adapter: ClassVar[type] = XGBoostClassifierAdapter


@register_model(aliases=("lightgbm", "lgbm"), requires_package="lightgbm", opt_in=True)
class LightGBMClassifierStrategy(_Booster):
    """``lightgbm.LGBMClassifier`` (deterministic)."""

    name: ClassVar[str] = "lightgbm_classifier"
    capabilities: ClassVar[ModelCapabilities] = _capabilities(Backend.LIGHTGBM)
    adapter: ClassVar[type] = LightGBMClassifierAdapter


@register_model(aliases=("catboost",), requires_package="catboost", opt_in=True)
class CatBoostClassifierStrategy(_Booster):
    """``catboost.CatBoostClassifier``, categorical columns passed natively."""

    name: ClassVar[str] = "catboost_classifier"
    capabilities: ClassVar[ModelCapabilities] = _capabilities(
        Backend.CATBOOST, native_categorical=True
    )
    adapter: ClassVar[type] = CatBoostClassifierAdapter
