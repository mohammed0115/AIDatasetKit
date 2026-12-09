"""A fitted model seen by scikit-learn's inspection tools in original columns.

``sklearn.inspection.permutation_importance`` and ``partial_dependence`` take
an estimator and a frame. A :class:`~aidatasetkit.training.TrainingResult` is
two fitted objects -- the preprocessor and the estimator -- so the inspection
tools would otherwise see only transformed columns (``city_Riyadh``, scaled
numbers). :class:`FrameModel` joins them: it is a scikit-learn estimator whose
``predict`` *applies* the fitted preprocessor and then the fitted estimator.

It is never fitted. :meth:`FrameModel.fit` raises, so no inspection tool can
retrain the model on the rows being explained.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.exceptions import ExplanationError
from aidatasetkit.core.types import TaskType
from aidatasetkit.explain.types import Level

__all__ = ["coerce_level", "dense", "frame_model", "model_columns", "split_frame"]


def _base_classes() -> tuple[type, type, type, Any]:
    from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
    from sklearn.utils.metaestimators import available_if

    return BaseEstimator, ClassifierMixin, RegressorMixin, available_if


def frame_model(result: Any) -> Any:
    """A scikit-learn estimator over original columns for ``result``. Never fitted."""
    base, classifier, regressor, available_if = _base_classes()

    def _has(method: str) -> Any:
        return lambda self: hasattr(self.result.estimator, method)

    class FrameModel(base):  # type: ignore[valid-type,misc]
        """Preprocessor + estimator, both already fitted."""

        def __init__(self, result: Any = None) -> None:
            self.result = result

        def __sklearn_is_fitted__(self) -> bool:
            return True

        def fit(self, X: Any, y: Any = None) -> Any:
            raise ExplanationError(
                "An explanation never refits the model; the fitted model is "
                "inspected as it is."
            )

        def predict(self, X: pd.DataFrame) -> np.ndarray:
            return np.asarray(self.result.estimator.predict(self.result.preprocessor.transform(X)))

        @available_if(_has("predict_proba"))
        def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
            matrix = self.result.preprocessor.transform(X)
            return np.asarray(self.result.estimator.predict_proba(matrix))

        @available_if(_has("decision_function"))
        def decision_function(self, X: pd.DataFrame) -> np.ndarray:
            matrix = self.result.preprocessor.transform(X)
            return np.asarray(self.result.estimator.decision_function(matrix))

    if result.task_type is TaskType.CLASSIFICATION:

        class FrameClassifier(classifier, FrameModel):  # type: ignore[valid-type,misc]
            @property
            def classes_(self) -> np.ndarray:
                return np.asarray(self.result.estimator.classes_)

        return FrameClassifier(result)

    class FrameRegressor(regressor, FrameModel):  # type: ignore[valid-type,misc]
        pass

    return FrameRegressor(result)


def model_columns(result: Any) -> list[Any]:
    """The original columns the model was given (the plan's included features)."""
    return list(result.preprocessor.plan.included_features)


def split_frame(
    result: Any, frame: pd.DataFrame, target: str | None, *, need_target: bool
) -> tuple[pd.DataFrame, np.ndarray | None]:
    """The model's columns of ``frame`` and the encoded target (if asked).

    Raises:
        ExplanationError: If the frame is empty, the target is needed but absent,
            or a model column is missing.
    """
    if not isinstance(frame, pd.DataFrame):
        raise ExplanationError(f"A pandas DataFrame is required, got {type(frame).__name__}.")
    if not len(frame):
        raise ExplanationError("The frame has no rows; there is nothing to explain.")
    if need_target and (target is None or target not in frame.columns):
        raise ExplanationError(
            f"The target {target!r} is not a column of the frame; this explanation "
            "scores the model, so the held-out rows must carry the answer."
        )
    columns = model_columns(result)
    missing = [str(c) for c in columns if c not in frame.columns]
    if missing:
        raise ExplanationError(f"The frame lacks column(s) {missing} that the model was fitted on.")
    y = None
    if need_target and target is not None:
        truth = frame[target]
        if result.task_type is TaskType.CLASSIFICATION:
            y = np.asarray(result.target_encoding.transform(truth))
        else:
            y = np.asarray(truth, dtype="float64")
    return frame.loc[:, columns], y


def dense(matrix: Any) -> np.ndarray:
    """A dense float array of a (possibly sparse) transformed matrix."""
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype="float64")


def coerce_level(level: Level | str) -> Level:
    """``"original"`` or ``"transformed"``, or a refusal naming both."""
    try:
        return Level(str(level).strip().lower())
    except ValueError:
        raise ExplanationError(
            f"level={level!r}: use 'original' (columns of your frame) or 'transformed' "
            "(columns the estimator received)."
        ) from None
