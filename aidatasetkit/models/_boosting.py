"""XGBoost, LightGBM and CatBoost behind one adapter (Gen II W13, D-146).

Each backend's own scikit-learn estimator does the learning; the adapter adds
the three rules the library needs and nothing else:

**Early stopping sees only training rows.** With ``early_stopping_rounds`` set,
``fit`` holds out ``validation_fraction`` of the rows it was given (stratified
by class when every class has two rows) and passes *those* as the backend's
evaluation set. Under ``cross_validate`` the rows given to ``fit`` are the
training fold, so the fold's test rows never steer the number of trees. Without
``early_stopping_rounds`` (the default) every training row is used and no
evaluation set exists.

**Native categorical support only when declared.** ``categorical_feature_indices``
names matrix columns holding integer category codes. Empty by default, so a
model sees the one-hot columns preprocessing built. CatBoost declares
``native_categorical`` and the trainer fills the indices from the fitted
preprocessor; for XGBoost and LightGBM the caller declares them.

**No files, one thread, a seed.** CatBoost writes training logs unless told
not to: ``allow_writing_files=False`` and ``train_dir`` in a temporary
directory removed after ``fit``. ``n_jobs=1`` by default keeps results
independent of the core count; LightGBM additionally runs ``deterministic=True``.

The import of each backend is lazy, inside ``fit``: the registry lists the
model whether or not its package is installed, and asking for it without the
package raises :class:`~aidatasetkit.core.exceptions.MissingDependencyError`
naming ``pip install aidatasetkit[boosting]``.
"""

from __future__ import annotations

import inspect
import tempfile
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, ClassVar

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

__all__ = [
    "CatBoostClassifierAdapter",
    "CatBoostRegressorAdapter",
    "LightGBMClassifierAdapter",
    "LightGBMRegressorAdapter",
    "XGBoostClassifierAdapter",
    "XGBoostRegressorAdapter",
]


#: Warnings the floor versions of the backends raise about themselves, never
#: about the caller's data: xgboost 2.0 calls pandas' deprecated ``is_sparse``
#: (pandas 2.1), and lightgbm 4.6 under scikit-learn 1.6 reports feature names
#: it set itself when predicting from the array it was fitted on.
_BACKEND_NOISE = (
    (DeprecationWarning, r"is_sparse is deprecated"),
    (DeprecationWarning, r"is_categorical_dtype is deprecated"),
    (UserWarning, r"X does not have valid feature names"),
)


@contextmanager
def _quiet_backend() -> Iterator[None]:
    with warnings.catch_warnings():
        for category, message in _BACKEND_NOISE:
            warnings.filterwarnings("ignore", message=message, category=category)
        yield


def _dense(X: Any) -> np.ndarray:
    if hasattr(X, "toarray"):
        X = X.toarray()
    return np.asarray(X, dtype="float64")


class _BoostingAdapter(BaseEstimator):
    """Shared fit/predict; subclasses name the backend and build its estimator."""

    _classification: ClassVar[bool] = False

    def __init__(
        self, n_estimators: int = 100, learning_rate: float = 0.1,
        max_depth: int | None = None, early_stopping_rounds: int | None = None,
        validation_fraction: float = 0.1, categorical_feature_indices: tuple[int, ...] = (),
        n_jobs: int = 1, random_state: int | None = 0, params: dict[str, Any] | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.early_stopping_rounds = early_stopping_rounds
        self.validation_fraction = validation_fraction
        self.categorical_feature_indices = categorical_feature_indices
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.params = params

    # --- backend hooks ------------------------------------------------ #

    def _make(self) -> Any:  # pragma: no cover - abstract
        raise NotImplementedError

    def _frame(self, X: np.ndarray) -> Any:
        """The matrix in the form the backend takes (a frame when categories are coded)."""
        return X

    def _learn_categories(self, X: np.ndarray) -> None:
        """Remember the category codes of the fitted rows (XGBoost only)."""

    def _fit_backend(
        self, model: Any, X: Any, y: np.ndarray, weight: Any, X_val: Any, y_val: Any
    ) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    # --- shared ------------------------------------------------------- #

    def _split(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """Inner train / validation positions for early stopping (training rows only).

        A class with fewer than 2 rows keeps every row in the inner-train part:
        held out, the backend would never see it, and XGBoost/LightGBM would
        return fewer probability columns than classes while CatBoost refuses
        (Gate 8 W13, D1). Stratified on the other classes when each has 2+ rows.
        """
        positions = np.arange(y.shape[0])
        if not self.early_stopping_rounds:
            return positions, None
        from sklearn.model_selection import train_test_split

        pool, kept, stratify = positions, positions[:0], None
        if self._classification:
            labels, counts = np.unique(y, return_counts=True)
            rare = np.isin(y, labels[counts < 2])
            pool, kept = positions[~rare], positions[rare]
            if pool.size < 2:
                return positions, None
            stratify = y[pool]
        try:
            train, held = train_test_split(
                pool, test_size=self.validation_fraction, random_state=self.random_state,
                shuffle=True, stratify=stratify,
            )
        except ValueError:  # too few held-out rows to hold every class: unstratified
            train, held = train_test_split(
                pool, test_size=self.validation_fraction, random_state=self.random_state,
                shuffle=True,
            )
        return np.sort(np.concatenate([train, kept])), np.sort(held)

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        """Fit on ``X``/``y``; early stopping (if set) on an inner split of these rows."""
        matrix = _dense(X)
        target = np.asarray(y)
        if self._classification:
            self.classes_, target = np.unique(target, return_inverse=True)
        else:
            target = target.astype("float64")
        self._learn_categories(matrix)
        train, held = self._split(target)
        weight = None if sample_weight is None else np.asarray(sample_weight)[train]
        model = self._make()
        x_val = None if held is None else self._frame(matrix[held])
        y_val = None if held is None else target[held]
        with _quiet_backend():
            self._fit_backend(
                model, self._frame(matrix[train]), target[train], weight, x_val, y_val
            )
        self.model_ = model
        self.n_features_in_ = int(matrix.shape[1])
        self.inner_validation_rows_ = 0 if held is None else int(held.shape[0])
        self.best_iteration_ = _best_iteration(model)
        return self

    @property
    def feature_importances_(self) -> np.ndarray:
        """The backend's importance per matrix column."""
        return np.asarray(self.model_.feature_importances_, dtype="float64")

    def _raw_predict(self, X: Any) -> np.ndarray:
        with _quiet_backend():
            return np.asarray(self.model_.predict(self._frame(_dense(X))))

    def predict(self, X: Any) -> np.ndarray:
        """Predicted classes (labels as given to ``fit``) or values."""
        raw = self._raw_predict(X)
        if self._classification:
            return np.asarray(self.classes_)[raw.astype(int).ravel()]
        return raw.astype("float64").ravel()


class _ClassifierAdapter(ClassifierMixin, _BoostingAdapter):
    _classification: ClassVar[bool] = True

    def predict_proba(self, X: Any) -> np.ndarray:
        """Class probabilities, one column per class in ``classes_``."""
        with _quiet_backend():
            raw = np.asarray(
                self.model_.predict_proba(self._frame(_dense(X))), dtype="float64"
            )
        # Always one column per class in ``classes_``, in that order, even if
        # the backend saw fewer classes (a class it never saw gets 0).
        seen = np.asarray(getattr(self.model_, "classes_", np.arange(raw.shape[1])))
        if raw.shape[1] == len(self.classes_) and np.array_equal(
            seen.astype(int), np.arange(len(self.classes_))
        ):
            return raw
        out = np.zeros((raw.shape[0], len(self.classes_)), dtype="float64")
        out[:, seen.astype(int)] = raw
        return out


class _RegressorAdapter(RegressorMixin, _BoostingAdapter):
    _classification: ClassVar[bool] = False


def _best_iteration(model: Any) -> int | None:
    for attribute in ("best_iteration", "best_iteration_"):
        try:
            value = getattr(model, attribute)
        except Exception:  # noqa: BLE001 - backends raise when no early stopping ran
            continue
        if value is not None and not callable(value):
            return int(value)
    getter = getattr(model, "get_best_iteration", None)
    if callable(getter):
        value = getter()
        return None if value is None else int(value)
    return None


# ---------------------------------------------------------------------- #
# XGBoost
# ---------------------------------------------------------------------- #


class _XGBoostMixin:
    def _make(self: Any) -> Any:
        import xgboost

        kind = xgboost.XGBClassifier if self._classification else xgboost.XGBRegressor
        options: dict[str, Any] = {
            "n_estimators": self.n_estimators, "learning_rate": self.learning_rate,
            "n_jobs": self.n_jobs, "random_state": self.random_state, "tree_method": "hist",
        }
        if self.max_depth is not None:
            options["max_depth"] = self.max_depth
        if self.early_stopping_rounds:
            options["early_stopping_rounds"] = self.early_stopping_rounds
        if self.categorical_feature_indices:
            options["enable_categorical"] = True
        options.update(self.params or {})
        return kind(**options)

    def _frame(self: Any, X: np.ndarray) -> Any:
        if not self.categorical_feature_indices:
            return X
        import pandas as pd

        frame = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
        for index in self.categorical_feature_indices:
            column = f"f{index}"
            # The categories are the codes of the fitted rows, fixed: a subset
            # keeps the same coding, and an unseen code or -1 (unknown) is
            # missing instead of an error (Gate 8 W13, N3b).
            values = frame[column].to_numpy(dtype="float64")
            known = np.isin(values, self.category_codes_[index])
            as_int = pd.array(np.where(known, values, 0).astype("int64"), dtype="Int64")
            as_int[~known] = pd.NA
            frame[column] = pd.Categorical(as_int, categories=self.category_codes_[index])
        return frame

    def _learn_categories(self: Any, X: np.ndarray) -> None:
        codes = {}
        for index in self.categorical_feature_indices:
            values = X[:, index]
            values = values[np.isfinite(values) & (values >= 0)]
            codes[index] = np.unique(values).astype("int64")
        self.category_codes_ = codes

    def _fit_backend(self: Any, model: Any, X: Any, y: Any, weight: Any, X_val: Any,
                     y_val: Any) -> None:
        extra: dict[str, Any] = {"verbose": False}
        if X_val is not None:
            extra["eval_set"] = [(X_val, y_val)]
        model.fit(X, y, sample_weight=weight, **extra)


class XGBoostClassifierAdapter(_XGBoostMixin, _ClassifierAdapter):
    """``xgboost.XGBClassifier`` (hist) under the adapter's rules."""


class XGBoostRegressorAdapter(_XGBoostMixin, _RegressorAdapter):
    """``xgboost.XGBRegressor`` (hist) under the adapter's rules."""


# ---------------------------------------------------------------------- #
# LightGBM
# ---------------------------------------------------------------------- #


class _LightGBMMixin:
    def _make(self: Any) -> Any:
        import lightgbm

        kind = lightgbm.LGBMClassifier if self._classification else lightgbm.LGBMRegressor
        options: dict[str, Any] = {
            "n_estimators": self.n_estimators, "learning_rate": self.learning_rate,
            "n_jobs": self.n_jobs, "random_state": self.random_state,
            "deterministic": True, "verbose": -1,
        }
        if self.max_depth is not None:
            options["max_depth"] = self.max_depth
        options.update(self.params or {})
        return kind(**options)

    def _fit_backend(self: Any, model: Any, X: Any, y: Any, weight: Any, X_val: Any,
                     y_val: Any) -> None:
        import lightgbm

        extra: dict[str, Any] = {}
        if self.categorical_feature_indices:
            extra["categorical_feature"] = list(self.categorical_feature_indices)
        if X_val is not None:
            if "eval_X" in inspect.signature(model.fit).parameters:
                # LightGBM 4.7 deprecated eval_set in favour of these two.
                extra["eval_X"], extra["eval_y"] = (X_val,), (y_val,)
            else:
                extra["eval_set"] = [(X_val, y_val)]
            extra["callbacks"] = [
                lightgbm.early_stopping(self.early_stopping_rounds, verbose=False)
            ]
        model.fit(X, y, sample_weight=weight, **extra)


class LightGBMClassifierAdapter(_LightGBMMixin, _ClassifierAdapter):
    """``lightgbm.LGBMClassifier`` (deterministic) under the adapter's rules."""


class LightGBMRegressorAdapter(_LightGBMMixin, _RegressorAdapter):
    """``lightgbm.LGBMRegressor`` (deterministic) under the adapter's rules."""


# ---------------------------------------------------------------------- #
# CatBoost
# ---------------------------------------------------------------------- #


class _CatBoostMixin:
    def _make(self: Any) -> Any:
        import catboost

        kind = catboost.CatBoostClassifier if self._classification else catboost.CatBoostRegressor
        options: dict[str, Any] = {
            "iterations": self.n_estimators, "learning_rate": self.learning_rate,
            "thread_count": self.n_jobs, "random_seed": self.random_state,
            "verbose": False, "allow_writing_files": False,
        }
        if self.max_depth is not None:
            options["depth"] = self.max_depth
        options.update(self.params or {})
        return kind(**options)

    def _frame(self: Any, X: np.ndarray) -> Any:
        if not self.categorical_feature_indices:
            return X
        import pandas as pd

        frame = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
        for index in self.categorical_feature_indices:
            column = f"f{index}"
            frame[column] = frame[column].astype("int64")
        return frame

    def _fit_backend(self: Any, model: Any, X: Any, y: Any, weight: Any, X_val: Any,
                     y_val: Any) -> None:
        extra: dict[str, Any] = {}
        if self.categorical_feature_indices:
            extra["cat_features"] = list(self.categorical_feature_indices)
        if X_val is not None:
            extra["eval_set"] = (X_val, y_val)
            extra["early_stopping_rounds"] = self.early_stopping_rounds
        with tempfile.TemporaryDirectory(prefix="aidk-catboost-") as scratch:
            model.set_params(train_dir=scratch)
            model.fit(X, y, sample_weight=weight, **extra)


class CatBoostClassifierAdapter(_CatBoostMixin, _ClassifierAdapter):
    """``catboost.CatBoostClassifier`` (no files written) under the adapter's rules."""


class CatBoostRegressorAdapter(_CatBoostMixin, _RegressorAdapter):
    """``catboost.CatBoostRegressor`` (no files written) under the adapter's rules."""
