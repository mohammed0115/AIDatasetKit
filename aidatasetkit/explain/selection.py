"""Which features an L1-penalised model kept (Gen II W13, D-147).

Lasso, elastic net and the elastic-net logistic regression set coefficients to
exactly zero. :func:`selected_features` reads the fitted coefficients and lists
the transformed features whose coefficient is non-zero (for a multi-class
logistic model: non-zero for at least one class), largest absolute value first.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from aidatasetkit.core.exceptions import ExplanationError

__all__ = ["FeatureSelection", "selected_features"]


@dataclass(frozen=True, slots=True)
class FeatureSelection:
    """The features a penalised linear model kept and dropped."""

    model_name: str
    selected: tuple[str, ...]
    dropped: tuple[str, ...]
    coefficients: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """A JSON-serialisable mapping."""
        return {
            "model_name": self.model_name,
            "selected": list(self.selected),
            "dropped": list(self.dropped),
            "selected_count": len(self.selected),
            "feature_count": len(self.selected) + len(self.dropped),
            "coefficients": dict(self.coefficients),
        }


def selected_features(result: Any, *, tolerance: float = 0.0) -> FeatureSelection:
    """List the transformed features with a non-zero coefficient.

    Args:
        result: A :class:`~aidatasetkit.training.TrainingResult` (or anything
            with ``estimator``, ``feature_names`` and ``model_name``) whose
            estimator exposes ``coef_``.
        tolerance: A coefficient whose absolute value is at most this counts
            as zero. Default 0: exactly zero, which is what the L1 solvers produce.

    Raises:
        ExplanationError: If the estimator has no ``coef_``.
    """
    estimator = getattr(result, "estimator", None)
    coef = getattr(estimator, "coef_", None)
    if coef is None:
        raise ExplanationError(
            f"{getattr(result, 'model_name', 'This model')!r} exposes no coefficients, so "
            "there is no selection to read. Use lasso_regressor, elastic_net_regressor "
            "or elastic_net_logistic_classifier."
        )
    values = np.atleast_2d(np.asarray(coef, dtype="float64"))
    strength = np.abs(values).max(axis=0)
    names = [str(name) for name in getattr(result, "feature_names", ())]
    if len(names) != strength.shape[0]:
        names = [f"x{i}" for i in range(strength.shape[0])]
    order = sorted(range(len(names)), key=lambda i: (-strength[i], names[i]))
    kept = tuple(names[i] for i in order if strength[i] > tolerance)
    dropped = tuple(names[i] for i in order if strength[i] <= tolerance)
    signed = values[0] if values.shape[0] == 1 else strength
    return FeatureSelection(
        model_name=str(getattr(result, "model_name", "")),
        selected=kept,
        dropped=dropped,
        coefficients={names[i]: float(signed[i]) for i in order if strength[i] > tolerance},
    )
