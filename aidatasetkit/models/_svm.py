"""Support vector machines behind a row guard and a calibrated probability (W13, D-145).

Three estimators, each a thin scikit-learn-compatible adapter around the
scikit-learn class it names:

``CalibratedSVC``
    ``SVC`` (RBF kernel by default) wrapped in ``CalibratedClassifierCV``.
    Probabilities come from that calibration on an inner cross-validation of
    the training rows (``calibration_cv`` folds, sigmoid), **not** from
    ``SVC(probability=True)``: the latter runs its own hidden five-fold Platt
    fit whose probabilities can disagree with ``predict``. With calibration,
    ``predict`` is the arg-max of ``predict_proba``, so the two never disagree.
``CalibratedLinearSVC``
    ``LinearSVC`` (liblinear, linear in the row count) under the same
    calibration. The choice for wide data and for more than 50,000 rows.
``GuardedSVR``
    ``SVR``, epsilon-insensitive regression.

A kernel SVM costs between quadratic and cubic time in the number of rows, so
``CalibratedSVC`` and ``GuardedSVR`` refuse a fit above ``max_rows`` (50,000 by
default) with a :class:`~aidatasetkit.core.exceptions.TrainingError` naming
``linear_svc`` (classification) or a subsample. Raising ``max_rows`` is allowed:
the guard is advice about time, not about correctness.

Scaling is the pipeline's job: all three declare ``requires_scaling=True`` and
the preprocessing plan standardises every numeric column inside each fold.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from aidatasetkit.core.exceptions import TrainingError

__all__ = ["CalibratedLinearSVC", "CalibratedSVC", "GuardedSVR", "SVM_ROW_LIMIT"]

#: Default row limit of the kernel SVMs.
SVM_ROW_LIMIT = 50_000


def _require_rows(X: Any, max_rows: int | None, name: str, advice: str) -> None:
    rows = int(X.shape[0])
    if max_rows is not None and rows > int(max_rows):
        raise TrainingError(
            f"{name} refuses {rows} training rows: a kernel SVM needs between "
            f"quadratic and cubic time in the row count, and the limit is {max_rows}. "
            f"{advice} Or pass max_rows=... to accept the cost."
        )


class _CalibratedBase(ClassifierMixin, BaseEstimator):
    """Fit a calibrated inner classifier; expose ``classes_`` and probabilities."""

    def _inner(self) -> Any:  # pragma: no cover - abstract
        raise NotImplementedError

    def _guard(self, X: Any) -> None:
        return None

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        """Fit the calibrated classifier on ``X``/``y``."""
        from sklearn.calibration import CalibratedClassifierCV

        self._guard(X)
        calibrated = CalibratedClassifierCV(
            self._inner(), cv=self.calibration_cv, method=self.calibration_method
        )
        if sample_weight is None:
            calibrated.fit(X, y)
        else:
            calibrated.fit(X, y, sample_weight=sample_weight)
        self.calibrated_ = calibrated
        self.classes_ = calibrated.classes_
        self.n_features_in_ = int(X.shape[1])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Calibrated class probabilities, one column per class in ``classes_``."""
        return np.asarray(self.calibrated_.predict_proba(X))

    def predict(self, X: Any) -> np.ndarray:
        """The class with the highest calibrated probability."""
        return np.asarray(self.calibrated_.predict(X))


class CalibratedSVC(_CalibratedBase):
    """Kernel SVM classifier with calibrated probabilities and a row guard.

    Args:
        C, kernel, gamma, degree, class_weight: Passed to ``sklearn.svm.SVC``.
        calibration_cv: Inner folds of ``CalibratedClassifierCV``. Default 3.
        calibration_method: ``"sigmoid"`` (Platt, default) or ``"isotonic"``.
        max_rows: Refuse a fit with more training rows. Default 50,000.
        random_state: Passed to ``SVC`` (used only by its tie-breaking).
    """

    def __init__(
        self, C: float = 1.0, kernel: str = "rbf", gamma: Any = "scale", degree: int = 3,
        class_weight: Any = None, calibration_cv: int = 3,
        calibration_method: str = "sigmoid", max_rows: int | None = SVM_ROW_LIMIT,
        random_state: int | None = 0,
    ) -> None:
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.class_weight = class_weight
        self.calibration_cv = calibration_cv
        self.calibration_method = calibration_method
        self.max_rows = max_rows
        self.random_state = random_state

    def _guard(self, X: Any) -> None:
        _require_rows(
            X, self.max_rows, "svc",
            "Use model='linear_svc' (linear time), or subsample the rows.",
        )

    def _inner(self) -> Any:
        from sklearn.svm import SVC

        return SVC(
            C=self.C, kernel=self.kernel, gamma=self.gamma, degree=self.degree,
            class_weight=self.class_weight, random_state=self.random_state,
        )


class CalibratedLinearSVC(_CalibratedBase):
    """Linear SVM classifier (liblinear) with calibrated probabilities.

    Args:
        C, class_weight, max_iter: Passed to ``sklearn.svm.LinearSVC``.
        calibration_cv, calibration_method: As for :class:`CalibratedSVC`.
        random_state: Passed to ``LinearSVC`` (coordinate order of the dual).
    """

    def __init__(
        self, C: float = 1.0, class_weight: Any = None, max_iter: int = 5000,
        calibration_cv: int = 3, calibration_method: str = "sigmoid",
        random_state: int | None = 0,
    ) -> None:
        self.C = C
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.calibration_cv = calibration_cv
        self.calibration_method = calibration_method
        self.random_state = random_state

    def _inner(self) -> Any:
        from sklearn.svm import LinearSVC

        return LinearSVC(
            C=self.C, class_weight=self.class_weight, max_iter=self.max_iter,
            dual="auto", random_state=self.random_state,
        )


class GuardedSVR(RegressorMixin, BaseEstimator):
    """Kernel support vector regression with a row guard.

    Args:
        C, kernel, gamma, degree, epsilon: Passed to ``sklearn.svm.SVR``.
        max_rows: Refuse a fit with more training rows. Default 50,000.
    """

    def __init__(
        self, C: float = 1.0, kernel: str = "rbf", gamma: Any = "scale", degree: int = 3,
        epsilon: float = 0.1, max_rows: int | None = SVM_ROW_LIMIT,
    ) -> None:
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.epsilon = epsilon
        self.max_rows = max_rows

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        """Fit ``SVR`` on ``X``/``y``."""
        from sklearn.svm import SVR

        _require_rows(
            X, self.max_rows, "svr",
            "Subsample the rows, or use a linear model (ridge, elastic_net) or "
            "hist_gradient_boosting.",
        )
        model = SVR(
            C=self.C, kernel=self.kernel, gamma=self.gamma, degree=self.degree,
            epsilon=self.epsilon,
        )
        model.fit(X, y, sample_weight=sample_weight)
        self.svr_ = model
        self.n_features_in_ = int(X.shape[1])
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Predicted values."""
        return np.asarray(self.svr_.predict(X), dtype="float64")
