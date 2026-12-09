"""The positive-class probability of a fitted binary classifier on some rows.

Shared by calibration and threshold selection. It refuses what those
diagnostics cannot read: a regression target, more than two classes, a model
without ``predict_proba``, rows without the target.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.exceptions import DiagnosticsError
from aidatasetkit.core.types import TaskType
from aidatasetkit.training import TrainingResult

__all__ = ["PositiveScores", "positive_scores"]


@dataclass(frozen=True, slots=True)
class PositiveScores:
    """Truth as 0/1 and the predicted probability of the positive class."""

    truth: np.ndarray
    scores: np.ndarray
    positive_label: Any


def positive_scores(
    result: TrainingResult, frame: pd.DataFrame, *, target: str, purpose: str
) -> PositiveScores:
    """Score ``frame`` with ``result``; positive = the resolved positive label.

    When no positive label was resolved, the class encoded 1 is used.

    Raises:
        DiagnosticsError: For a non-binary task, no probabilities, an empty
            frame or a missing target.
    """
    if result.task_type is not TaskType.CLASSIFICATION:
        raise DiagnosticsError(f"{purpose} needs a classifier; this model predicts a quantity.")
    encoding = result.target_encoding.encoding
    if len(encoding.classes) != 2:
        raise DiagnosticsError(
            f"{purpose} is defined here for two classes; the target has "
            f"{len(encoding.classes)}. Evaluate one class against the rest deliberately."
        )
    if not result.supports_predict_proba or not hasattr(result.estimator, "predict_proba"):
        raise DiagnosticsError(
            f"{result.model_name!r} gives no class probabilities, so {purpose} cannot be "
            "computed. Choose a model with predict_proba, or calibrate one first."
        )
    if not isinstance(frame, pd.DataFrame) or not len(frame):
        raise DiagnosticsError(f"{purpose} needs rows; the frame is empty.")
    if target not in frame.columns:
        raise DiagnosticsError(
            f"The target {target!r} is not a column of the frame; {purpose} compares "
            "predictions with the answers."
        )
    code = encoding.positive_label_encoded
    code = 1 if code is None else int(code)
    probabilities = result.predict_proba(frame.drop(columns=[target]))
    assert probabilities is not None  # checked above
    truth = (np.asarray(result.target_encoding.transform(frame[target])) == code).astype(int)
    return PositiveScores(
        truth=truth,
        scores=np.asarray(probabilities[:, code], dtype="float64"),
        positive_label=encoding.inverse[code],
    )
