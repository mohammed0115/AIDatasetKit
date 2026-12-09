"""Accepting a caller's own estimator object (Scenario H).

``cross_validate(model=...)`` takes a registry name or any object with
``fit``, ``predict``, ``get_params`` and ``set_params``. A caller's object is
wrapped in a one-entry, private :class:`~aidatasetkit.models.ModelRegistry`, so
it runs through exactly the same ``ModelTrainer.train`` / ``evaluate`` path as
a built-in model: the library's preprocessing is still planned and fitted
inside each training fold, and the target is still encoded there.

Each fold receives ``sklearn.base.clone(estimator)``; the caller's object is
never fitted or modified.

Because the library did not build the object, it cannot know its needs. The
declared capabilities are the conservative ones: features are imputed, scaled
and one-hot encoded densely (``requires_scaling=True``,
``handles_missing_values=False``, ``supports_sparse_input=False``);
probabilities are used only if the object has ``predict_proba``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from aidatasetkit.core.exceptions import IncompatibleModelError, ValidationTypeError
from aidatasetkit.core.types import (
    Backend,
    Estimator,
    Interpretability,
    TargetProfile,
    TaskType,
)
from aidatasetkit.models import ModelCapabilities, ModelRegistry, ModelStrategy

__all__ = ["ResolvedModel", "resolve_model"]


@dataclass(frozen=True, slots=True)
class ResolvedModel:
    """The name to train under, and the registry that knows it."""

    name: str
    registry: ModelRegistry | None
    external: bool


def resolve_model(model: Any, target: TargetProfile) -> ResolvedModel:
    """Return how to train ``model``: a registry name, or a wrapped object.

    Raises:
        ValidationTypeError: If ``model`` is neither a string nor an estimator.
        IncompatibleModelError: If the object declares itself a classifier for
            a regression target, or a regressor for a classification target.
    """
    if isinstance(model, str):
        return ResolvedModel(model, None, external=False)
    if isinstance(model, type) or not isinstance(model, Estimator):
        raise ValidationTypeError(
            f"model must be a registered model name or an estimator object with "
            f"fit, predict, get_params and set_params; got {model!r}. Pass an "
            "instance (LogisticRegression()), not a class."
        )
    _require_matching_task(model, target.task_type)
    registry = ModelRegistry()
    registry.register(_strategy_type(model, target))
    name = f"external_{type(model).__name__}"
    return ResolvedModel(name, registry, external=True)


def _require_matching_task(model: Any, task_type: TaskType) -> None:
    from sklearn.base import is_classifier, is_regressor

    if task_type is TaskType.REGRESSION and is_classifier(model):
        raise IncompatibleModelError(
            f"{type(model).__name__} is a classifier and the target is a continuous "
            "quantity. Pass a regressor, or check the target column."
        )
    if task_type is TaskType.CLASSIFICATION and is_regressor(model):
        raise IncompatibleModelError(
            f"{type(model).__name__} is a regressor and the target holds classes. "
            "Pass a classifier, or check the target column."
        )


def _strategy_type(estimator: Any, target: TargetProfile) -> type[ModelStrategy]:
    classification = target.task_type is TaskType.CLASSIFICATION
    capabilities = ModelCapabilities(
        task_type=target.task_type,
        backend=Backend.EXTERNAL,
        supports_predict_proba=classification and hasattr(estimator, "predict_proba"),
        requires_scaling=True,
        supports_sparse_input=False,
        supports_multiclass=classification,
        handles_missing_values=False,
        interpretability_level=Interpretability.LOW,
    )

    def build(self: ModelStrategy, **params: Any) -> Any:
        from sklearn.base import clone

        fresh = clone(estimator)
        if params:
            fresh.set_params(**params)
        return fresh

    namespace = {
        "name": f"external_{type(estimator).__name__}",
        "capabilities": capabilities,
        "build": build,
        "__module__": __name__,
        "__doc__": "A caller-supplied estimator, cloned for every fold.",
    }
    return type("ExternalEstimatorStrategy", (ModelStrategy,), namespace)
