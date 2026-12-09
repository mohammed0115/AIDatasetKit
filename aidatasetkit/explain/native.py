"""Native importance read from the fitted model (G2-EXP-03).

Two kinds, both read from the fitted estimator, never computed here:

* ``coef_`` of a linear model (method ``coefficients``);
* ``feature_importances_`` of a tree model or a boosting library (method
  ``impurity``, as the backend defines it).

Preprocessing can expand one column into several (``city`` into
``city_Riyadh``, ``city_Jeddah``). At the ``original`` level each column's
value is the **sum of the absolute values** of the columns it produced, using
the preprocessor's own lineage; at the ``transformed`` level the estimator's
columns are reported as they are. Each result names its method and carries
the caveat that comes with it: these values describe the fitted model on its
training rows and are not causal.

A model with neither attribute (k-nearest neighbours, a dummy, a caller's
pipeline) is refused, with permutation importance as the alternative.
"""

from __future__ import annotations

import numpy as np

from aidatasetkit.core.exceptions import ExplanationError
from aidatasetkit.explain.adapter import coerce_level
from aidatasetkit.explain.permutation import sources_for
from aidatasetkit.explain.types import Explanation, ExplanationMethod, FeatureImportance, Level
from aidatasetkit.explain.wording import (
    ASSOCIATION,
    COEFFICIENT_SCALE_SCALED,
    COEFFICIENT_SCALE_UNSCALED,
    CORRELATED,
    IMPURITY_BIAS,
    importance_guidance,
    ranked,
)
from aidatasetkit.training import TrainingResult

__all__ = ["native_importance"]


def native_importance(result: TrainingResult, *, level: Level | str = Level.ORIGINAL) -> Explanation:
    """The fitted model's own importance, mapped back to the original columns.

    Args:
        result: A fitted model.
        level: ``"original"`` (sum of absolute values over each column's
            transformed columns) or ``"transformed"`` (as the estimator holds it).

    Returns:
        An :class:`~aidatasetkit.explain.types.Explanation` with method
        ``coefficients`` or ``impurity``.

    Raises:
        ExplanationError: If the model has neither ``coef_`` nor
            ``feature_importances_``.
    """
    chosen = coerce_level(level)
    estimator = result.estimator
    names = [str(n) for n in result.feature_names]
    if hasattr(estimator, "coef_"):
        method = ExplanationMethod.COEFFICIENTS
        signed = _signed_coefficients(result, np.asarray(estimator.coef_, dtype="float64"))
        magnitude = np.abs(signed) if signed.ndim == 1 else np.mean(np.abs(signed), axis=0)
        signed_row = signed if signed.ndim == 1 else None
    elif hasattr(estimator, "feature_importances_"):
        method = ExplanationMethod.IMPURITY
        magnitude = np.asarray(estimator.feature_importances_, dtype="float64")
        signed_row = None
    elif hasattr(estimator, "calibrated_classifiers_"):
        raise ExplanationError(
            f"This {result.model_name!r} is a calibrated ensemble of several fitted copies, "
            "with no single set of native importances. Read them from the uncalibrated "
            "model (CalibratedModel.uncalibrated), or use permutation_importance."
        )
    else:
        raise ExplanationError(
            f"{result.model_name!r} exposes neither coef_ nor feature_importances_, so "
            "it has no native importance. Use permutation_importance on held-out rows, "
            "which works for any model."
        )
    if magnitude.shape != (len(names),):
        raise ExplanationError(
            f"{result.model_name!r} holds {magnitude.size} importance values for "
            f"{len(names)} transformed columns; they cannot be matched to names."
        )
    importances = _importances(result, chosen, names, magnitude, signed_row)
    return _explanation(result, chosen, method, importances)


def _signed_coefficients(result: TrainingResult, coef: np.ndarray) -> np.ndarray:
    """Coefficients oriented so that positive pushes towards the positive class."""
    if coef.ndim == 2 and coef.shape[0] == 1:
        coef = coef[0]
        encoding = result.target_encoding
        positive = None if encoding is None else encoding.encoding.positive_label_encoded
        if positive == 0:
            coef = -coef
    return coef


def _importances(
    result: TrainingResult,
    level: Level,
    names: list[str],
    magnitude: np.ndarray,
    signed: np.ndarray | None,
) -> tuple[FeatureImportance, ...]:
    sources = sources_for(result, level)
    if level is Level.TRANSFORMED:
        keys, values = names, magnitude
        signs: list[float | None] = (
            [float(v) for v in signed] if signed is not None else [None] * len(names)
        )
    else:
        position = {name: i for i, name in enumerate(names)}
        keys = list(sources)
        values = np.asarray(
            [sum(magnitude[position[n]] for n in sources[k] if n in position) for k in keys]
        )
        signs = [
            float(signed[position[sources[k][0]]])
            if signed is not None and len(sources[k]) == 1 and sources[k][0] in position
            else None
            for k in keys
        ]
    ranks = ranked([float(v) for v in values])
    items = [
        FeatureImportance(
            feature=key, importance=float(values[i]), rank=ranks[i],
            sources=sources.get(key, ()), signed_value=signs[i],
        )
        for i, key in enumerate(keys)
    ]
    return tuple(sorted(items, key=lambda item: (item.rank, keys.index(item.feature))))


def _explanation(
    result: TrainingResult,
    level: Level,
    method: ExplanationMethod,
    importances: tuple[FeatureImportance, ...],
) -> Explanation:
    assumptions: tuple[str, ...]
    if method is ExplanationMethod.COEFFICIENTS:
        scaled = result.preprocessing_profile.requires_scaling
        assumptions = (
            COEFFICIENT_SCALE_SCALED if scaled else COEFFICIENT_SCALE_UNSCALED,
            ASSOCIATION,
            CORRELATED,
        )
        unit = (
            "absolute coefficient sizes"
            + (" summed over each column's encoded columns" if level is Level.ORIGINAL else "")
            + " (signed_value keeps the direction where one column maps to one coefficient)"
        )
        phrase = "the fitted coefficients"
    else:
        assumptions = (IMPURITY_BIAS, ASSOCIATION, CORRELATED)
        unit = "the model's feature_importances_ as its backend defines them" + (
            ", summed over each column's encoded columns" if level is Level.ORIGINAL else ""
        )
        phrase = "the fitted model's feature_importances_ (training rows)"
    guidance = importance_guidance(
        method_phrase=phrase,
        model_name=result.model_name,
        top=[(i.feature, i.importance) for i in importances if i.importance > 0],
        unit=unit,
        caveats=assumptions,
        extra_steps=(
            "Compare with permutation_importance on held-out rows: it measures what "
            "the model needs to score well on new data, not what it learned to use.",
        ),
    )
    return Explanation(
        method=method,
        scope="global",
        level=level,
        model_name=result.model_name,
        task_type=result.task_type,
        unit=unit,
        n_rows=0,
        computed_on="fitted model (training rows)",
        importances=importances,
        assumptions=assumptions,
        guidance=guidance,
        rows_also_in_training=0,
    )
