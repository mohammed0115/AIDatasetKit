"""Class weights and cost-sensitive fitting, where the model supports it (G2-IMB-01).

A guide over scikit-learn, not a re-implementation. The two mechanisms are the
library's own:

* an estimator that takes a ``class_weight`` parameter (``LogisticRegression``,
  the forests, ``HistGradientBoostingClassifier``, ...) receives it directly,
  with the caller's labels translated to the encoded classes it is fitted on;
* an estimator whose ``fit`` accepts ``sample_weight`` (checked with
  ``sklearn.utils.validation.has_fit_parameter``) receives one weight per row
  from ``sklearn.utils.class_weight.compute_sample_weight``.

A model that has neither (``KNeighborsClassifier``, a pipeline whose ``fit``
hides its parameters, ...) is **refused** with the reason, rather than fitted
unweighted while the record claims otherwise.

Support is read from the built estimator, not from a declared flag: the
estimator's own parameters and ``fit`` signature are the facts, and reading
them cannot drift from the installed library.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from aidatasetkit.core.exceptions import IncompatibleModelError, TrainingError
from aidatasetkit.core.types import TaskType, jsonable

__all__ = ["ClassWeighting", "ClassWeightSpec", "plan_class_weighting"]

#: ``"balanced"`` (weights inversely proportional to class frequency, as
#: scikit-learn defines it) or a mapping from the caller's class label to a
#: positive weight; classes left out weigh 1.
ClassWeightSpec = str | Mapping[Any, float]


@dataclass(frozen=True, slots=True)
class ClassWeighting:
    """How the classes were weighted in one fit.

    Attributes:
        mechanism: ``"class_weight"`` (the estimator's own parameter) or
            ``"sample_weight"`` (one weight per row passed to ``fit``).
        requested: ``"balanced"`` or the caller's mapping, as given.
        weights: The weight each class received, by the caller's label.
    """

    mechanism: str
    requested: Any
    weights: dict[Any, float]

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        requested = (
            self.requested
            if isinstance(self.requested, str)
            else {str(k): float(v) for k, v in dict(self.requested).items()}
        )
        return {
            "mechanism": self.mechanism,
            "requested": requested,
            "weights": {str(jsonable(k)): float(v) for k, v in self.weights.items()},
        }


@dataclass(frozen=True, slots=True)
class WeightPlan:
    """What to hand the estimator: a parameter, row weights, or nothing."""

    record: ClassWeighting
    estimator_params: dict[str, Any]
    sample_weight: np.ndarray | None


def plan_class_weighting(
    spec: ClassWeightSpec,
    *,
    estimator: Any,
    model_name: str,
    task_type: TaskType,
    y_encoded: np.ndarray,
    encoding: Any,
    model_params: Mapping[str, Any] | None,
) -> WeightPlan:
    """Decide how ``estimator`` receives ``spec``, or refuse.

    Raises:
        TrainingError: For a regression target, a malformed spec, an unknown
            class, a non-positive weight, or ``class_weight`` passed twice.
        IncompatibleModelError: If the model accepts neither ``class_weight``
            nor ``sample_weight``.
    """
    from sklearn.utils.class_weight import compute_sample_weight
    from sklearn.utils.validation import has_fit_parameter

    if task_type is not TaskType.CLASSIFICATION:
        raise TrainingError(
            "class_weight applies to classification only; a regression target has "
            "no classes to weigh. Use a robust loss or reweight rows deliberately."
        )
    if model_params and "class_weight" in model_params:
        raise TrainingError(
            "class_weight was given both as an argument and inside model_params; "
            "pass it once, as class_weight=."
        )
    encoded_spec = _encoded_spec(spec, encoding)
    per_row = compute_sample_weight(encoded_spec, y_encoded)
    weights = _weights_by_label(per_row, y_encoded, encoding, encoded_spec)
    if "class_weight" in estimator.get_params(deep=False):
        record = ClassWeighting("class_weight", _requested(spec), weights)
        return WeightPlan(record, {"class_weight": encoded_spec}, None)
    if has_fit_parameter(estimator, "sample_weight"):
        record = ClassWeighting("sample_weight", _requested(spec), weights)
        return WeightPlan(record, {}, np.asarray(per_row, dtype="float64"))
    raise IncompatibleModelError(
        f"{model_name!r} accepts neither a class_weight parameter nor sample_weight "
        "in fit, so class weights cannot be applied to it. Choose a model that "
        "does (logistic_regression, random_forest, hist_gradient_boosting, ...), or "
        "leave class_weight unset and read recall and f1 rather than accuracy."
    )


def _encoded_spec(spec: ClassWeightSpec, encoding: Any) -> str | dict[int, float]:
    if isinstance(spec, str):
        if spec != "balanced":
            raise TrainingError(
                f"class_weight={spec!r}: use 'balanced' or a mapping from class label "
                "to a positive weight."
            )
        return "balanced"
    if not isinstance(spec, Mapping) or not spec:
        raise TrainingError(
            f"class_weight={spec!r}: use 'balanced' or a non-empty mapping from class "
            "label to a positive weight."
        )
    mapping = encoding.encoding.mapping
    unknown = [label for label in spec if label not in mapping]
    if unknown:
        raise TrainingError(
            f"class_weight names {unknown!r}, which are not classes of the training "
            f"rows {list(encoding.encoding.classes)!r}."
        )
    encoded: dict[int, float] = {}
    for label, weight in spec.items():
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not math.isfinite(weight)
            or weight <= 0
        ):
            raise TrainingError(
                f"class_weight[{label!r}]={weight!r}: a weight must be a finite number > 0."
            )
        encoded[int(mapping[label])] = float(weight)
    for code in encoding.encoding.inverse:
        encoded.setdefault(int(code), 1.0)
    return encoded


def _weights_by_label(
    per_row: np.ndarray, y_encoded: np.ndarray, encoding: Any, spec: str | dict[int, float]
) -> dict[Any, float]:
    inverse = encoding.encoding.inverse
    result: dict[Any, float] = {}
    for code in sorted(int(c) for c in inverse):
        present = y_encoded == code
        if isinstance(spec, dict):
            result[inverse[code]] = float(spec[code])
        elif present.any():
            result[inverse[code]] = float(per_row[present][0])
    return result


def _requested(spec: ClassWeightSpec) -> Any:
    return spec if isinstance(spec, str) else dict(spec)
