"""The fitted model behind whatever the caller passed (read, never refitted)."""

from __future__ import annotations

from typing import Any

from aidatasetkit.core.exceptions import MonitoringError
from aidatasetkit.training import TrainingResult

__all__ = ["fitted_training", "positive_code"]


def fitted_training(model: Any) -> TrainingResult:
    """The :class:`~aidatasetkit.training.TrainingResult` of a fitted, calibrated or loaded model.

    Raises:
        MonitoringError: For anything else (an unfitted estimator, a name).
    """
    if isinstance(model, TrainingResult):
        return model
    training = getattr(model, "training", None)
    if isinstance(training, TrainingResult):
        return training
    raise MonitoringError(
        f"Expected a fitted model from this library (TrainingResult, CalibratedModel or "
        f"LoadedModel); got {type(model).__name__}. Monitoring reads a fitted model and "
        "never fits one."
    )


def positive_code(training: TrainingResult) -> int:
    """The encoded positive class of a binary classifier (the class encoded 1 if unresolved)."""
    encoding = training.target_encoding.encoding
    code = encoding.positive_label_encoded if encoding.positive_label_resolved else None
    return 1 if code is None else int(code)
