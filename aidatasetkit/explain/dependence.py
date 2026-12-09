"""Partial dependence and ICE curves for one original column (G2-EXP-02).

The computation is ``sklearn.inspection.partial_dependence`` (``method="brute"``)
over the fitted preprocessor and estimator together, so the feature is varied
in the caller's units (years, riyals, a category) rather than as a scaled or
one-hot column. This module adds the held-out-rows guard, the choice of class
for a classifier (the positive label, not whichever class sorted second), the
method's assumption, and the plain-language reading.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.exceptions import ExplanationError
from aidatasetkit.core.types import TaskType
from aidatasetkit.evidence.guidance import build_guidance
from aidatasetkit.explain.adapter import frame_model, model_columns, split_frame
from aidatasetkit.explain.types import PartialDependence
from aidatasetkit.explain.wording import ASSOCIATION, PARTIAL_DEPENDENCE_INDEPENDENCE
from aidatasetkit.training import TrainingResult, overlap_caveat, require_held_out

__all__ = ["partial_dependence"]


def partial_dependence(
    result: TrainingResult,
    frame: pd.DataFrame,
    *,
    feature: str,
    ice: bool = True,
    grid_resolution: int = 20,
    percentiles: tuple[float, float] = (0.05, 0.95),
    target_class: Any = None,
    max_ice_rows: int = 100,
    random_state: int = 42,
) -> PartialDependence:
    """The model's average response as one column moves over a grid, plus per-row curves.

    Args:
        result: A fitted model.
        frame: Held-out rows (the target column may be present; it is ignored).
        feature: One original column the model was fitted on.
        ice: Also return individual (ICE) curves.
        grid_resolution: Grid points for a numeric column (fewer if the column
            has fewer distinct values).
        percentiles: The numeric grid spans these percentiles of the column.
        target_class: For a classifier, the class whose probability is shown.
            Default: the positive label when one was resolved, else the class
            encoded 1 (binary) or refused (multiclass).
        max_ice_rows: ICE curves kept (a seeded sample of rows); the average
            always uses every row.
        random_state: Seed of that sample.

    Returns:
        A :class:`~aidatasetkit.explain.types.PartialDependence`.

    Raises:
        HeldOutRowsError: If every row of ``frame`` is a training row.
        ExplanationError: For an unknown feature, a column with no values, or a
            classifier whose class cannot be chosen.
    """
    from sklearn.inspection import partial_dependence as sklearn_partial_dependence

    if feature not in model_columns(result):
        raise ExplanationError(
            f"{feature!r} is not one of the columns the model was fitted on "
            f"({[str(c) for c in model_columns(result)]})."
        )
    seen = require_held_out(result, frame, purpose="partial dependence")
    X, _ = split_frame(result, frame, None, need_target=False)
    missing = int(X[feature].isna().sum())
    X = X.loc[X[feature].notna()]
    if not len(X):
        raise ExplanationError(f"{feature!r} has no values on these rows; there is no grid.")
    categorical = not pd.api.types.is_numeric_dtype(X[feature]) or pd.api.types.is_bool_dtype(
        X[feature]
    )
    if not categorical and pd.api.types.is_integer_dtype(X[feature]):
        # scikit-learn refuses integer columns (the grid would be rounded); a
        # float copy of the column holds the same values.
        X = X.assign(**{feature: X[feature].astype("float64")})
    model = frame_model(result)
    response, index, label, output = _response(result, model, target_class)
    bunch = sklearn_partial_dependence(
        model, X, [feature], kind="both" if ice else "average",
        grid_resolution=grid_resolution, percentiles=percentiles,
        categorical_features=[feature] if categorical else None,
        method="brute", response_method=response,
    )
    grid = _grid(bunch)
    average = _pick(np.asarray(bunch["average"]), index, result, label, response)
    individual = None
    if ice:
        curves = _pick(np.asarray(bunch["individual"]), index, result, label, response)
        individual = _sample(curves, max_ice_rows, random_state)
    return _result(result, feature, categorical, grid, average, individual, output, label,
                   len(X), seen, missing)


def _response(result: TrainingResult, model: Any, target_class: Any) -> tuple[str, int, Any, str]:
    """(response_method, class code, class label, output wording)."""
    if result.task_type is TaskType.REGRESSION:
        if target_class is not None:
            raise ExplanationError("target_class applies to classifiers only.")
        return "auto", 0, None, "prediction"
    encoding = result.target_encoding.encoding
    if target_class is None:
        if encoding.positive_label_resolved and encoding.positive_label_encoded is not None:
            target_class = encoding.positive_label
        elif len(encoding.classes) == 2:
            target_class = encoding.inverse[1]
        else:
            raise ExplanationError(
                f"The target has {len(encoding.classes)} classes; pass target_class= "
                f"(one of {list(encoding.classes)!r}) to choose whose probability to show."
            )
    if target_class not in encoding.mapping:
        raise ExplanationError(
            f"target_class={target_class!r} is not a class of the training rows "
            f"({list(encoding.classes)!r})."
        )
    code = int(encoding.mapping[target_class])
    if hasattr(model, "predict_proba"):
        return "predict_proba", code, target_class, f"probability of {target_class!r}"
    return "decision_function", code, target_class, f"decision score for {target_class!r}"


def _pick(values: np.ndarray, code: int, result: TrainingResult, label: Any, response: str) -> np.ndarray:
    """The output for one class; scikit-learn gives binary classifiers class 1 only."""
    if result.task_type is TaskType.REGRESSION or values.shape[0] > 1:
        return values[code if values.shape[0] > 1 else 0]
    if code == 1:
        return values[0]
    return 1.0 - values[0] if response == "predict_proba" else -values[0]


def _grid(bunch: Any) -> tuple[Any, ...]:
    key = "grid_values" if "grid_values" in bunch else "values"
    values = np.asarray(bunch[key][0])
    return tuple(v.item() if hasattr(v, "item") else v for v in values)


def _sample(curves: np.ndarray, limit: int, seed: int) -> np.ndarray:
    if len(curves) <= limit:
        return curves
    rows = np.sort(np.random.default_rng(seed).choice(len(curves), size=limit, replace=False))
    return curves[rows]


def _result(
    result: TrainingResult,
    feature: str,
    categorical: bool,
    grid: tuple[Any, ...],
    average: np.ndarray,
    individual: np.ndarray | None,
    output: str,
    label: Any,
    n_rows: int,
    seen: int | None,
    missing: int,
) -> PartialDependence:
    assumptions = (PARTIAL_DEPENDENCE_INDEPENDENCE, ASSOCIATION)
    low, high = float(np.min(average)), float(np.max(average))
    if categorical:
        best = grid[int(np.argmax(average))]
        summary = (
            f"Across the values of {feature!r}, {result.model_name}'s average {output} "
            f"ranges from {low:.3g} to {high:.3g}; it is highest for {best!r}."
        )
    else:
        summary = (
            f"As {feature!r} goes from {grid[0]:.4g} to {grid[-1]:.4g}, "
            f"{result.model_name}'s average {output} goes from {average[0]:.3g} to "
            f"{average[-1]:.3g} ({_shape(average)})."
        )
    caveats = (
        *assumptions,
        _heterogeneity(average, None if categorical else individual),
        overlap_caveat(seen, n_rows + missing, purpose="partial dependence"),
        (
            f"{missing} row(s) with no value for {feature!r} were left out of the average."
            if missing else None
        ),
    )
    guidance = build_guidance(
        summary,
        caveats,
        (
            "Read the curve only inside the grid: outside the data the model is "
            "extrapolating.",
            "Pair it with permutation_importance: a flat curve with a high importance "
            "points to an interaction the average hides.",
        ),
    )
    return PartialDependence(
        feature=str(feature),
        categorical=categorical,
        grid=grid,
        average=tuple(float(v) for v in average),
        individual=None if individual is None else tuple(
            tuple(float(v) for v in curve) for curve in individual
        ),
        output=output,
        target_class=label,
        model_name=result.model_name,
        n_rows=n_rows,
        rows_also_in_training=seen,
        assumptions=assumptions,
        guidance=guidance,
    )


def _shape(average: np.ndarray) -> str:
    steps = np.diff(average)
    if len(steps) == 0 or np.allclose(steps, 0.0):
        return "flat"
    if np.all(steps >= 0):
        return "never decreasing"
    if np.all(steps <= 0):
        return "never increasing"
    return "rising and falling"


def _heterogeneity(average: np.ndarray, individual: np.ndarray | None) -> str | None:
    """Fires when per-row changes differ much more than the average change."""
    if individual is None or len(individual) < 2 or individual.shape[1] < 2:
        return None
    change = individual[:, -1] - individual[:, 0]
    spread = float(np.std(change))
    if spread <= max(0.5 * abs(float(average[-1] - average[0])), 1e-12):
        return None
    return (
        "The ICE curves disagree: rows change by different amounts (std of the "
        f"change {spread:.3g}), so the feature interacts with others and the average "
        "curve is not how every row responds."
    )
