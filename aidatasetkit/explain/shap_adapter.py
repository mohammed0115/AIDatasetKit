"""SHAP values through the optional ``shap`` package (G2-EXP-04, extra ``explain``).

An adapter, not an implementation: ``shap.Explainer`` computes every value.
``shap`` is imported inside :func:`shap_values` only, so ``import aidatasetkit``
and every other explanation work without it; when it is missing the call raises
:class:`~aidatasetkit.core.exceptions.MissingDependencyError` naming
``pip install aidatasetkit[explain]``.

The explained output is a plain function of the transformed matrix -- the
prediction (regression) or the probability of one class (classification) --
masked with ``shap.maskers.Independent`` over background rows. With at most
:data:`EXACT_MAX_FEATURES` transformed columns the ``exact`` explainer runs,
otherwise ``permutation``; both satisfy local accuracy, so
``base_value + sum(values) == output`` for every row, and the result records
the largest deviation. At the original level the transformed columns' values
are summed back to their source column, which keeps that sum unchanged.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.exceptions import ExplanationError, MissingDependencyError
from aidatasetkit.core.types import TaskType
from aidatasetkit.evidence.guidance import build_guidance
from aidatasetkit.explain.adapter import coerce_level, dense, split_frame
from aidatasetkit.explain.permutation import build_importances, sources_for
from aidatasetkit.explain.types import Level, ShapExplanation
from aidatasetkit.explain.wording import ASSOCIATION, CORRELATED, SHAP_INDEPENDENT_MASKER
from aidatasetkit.training import TrainingResult, overlap_caveat, require_held_out

__all__ = ["EXACT_MAX_FEATURES", "INSTALL_HINT", "shap_values"]

#: Up to this many transformed columns the exact explainer is affordable
#: (2**10 coalitions per row); above it the permutation explainer runs.
EXACT_MAX_FEATURES = 10

INSTALL_HINT = "pip install aidatasetkit[explain]"


def _import_shap() -> Any:
    try:
        import shap
    except ImportError as error:
        raise MissingDependencyError(
            "SHAP values need the optional 'shap' package, which is not installed. "
            f"Install it with: {INSTALL_HINT}. Permutation importance and partial "
            "dependence need nothing extra."
        ) from error
    return shap


def shap_values(
    result: TrainingResult,
    frame: pd.DataFrame,
    *,
    background: pd.DataFrame | None = None,
    level: Level | str = Level.ORIGINAL,
    target_class: Any = None,
    max_rows: int = 200,
    background_rows: int = 50,
    random_state: int = 42,
) -> ShapExplanation:
    """Per-row SHAP contributions on held-out rows.

    Args:
        result: A fitted model.
        frame: Held-out rows to explain (at most ``max_rows``; the target
            column may be present and is ignored).
        background: Rows that define "feature absent" (for example a sample
            of training rows). Default: ``frame`` itself.
        level: ``"original"`` (encoded columns summed back) or ``"transformed"``.
        target_class: For a classifier, whose probability is explained.
            Default: the positive label, else the class encoded 1 (binary).
        max_rows: Refuse larger frames rather than run for a long time.
        background_rows: Background rows kept (seeded sample).
        random_state: Seed of the sample and of the permutation explainer.

    Returns:
        A :class:`~aidatasetkit.explain.types.ShapExplanation`.

    Raises:
        MissingDependencyError: If ``shap`` is not installed.
        HeldOutRowsError: If every row of ``frame`` is a training row.
        ExplanationError: For too many rows, or a class that cannot be chosen.
    """
    shap = _import_shap()
    chosen = coerce_level(level)
    seen = require_held_out(result, frame, purpose="SHAP values")
    X, _ = split_frame(result, frame, None, need_target=False)
    if len(X) > max_rows:
        raise ExplanationError(
            f"{len(X)} rows to explain, above max_rows={max_rows}. SHAP explains each "
            "row separately; pass a sample of rows, or raise max_rows knowingly."
        )
    matrix = dense(result.preprocessor.transform(X))
    source = X if background is None else split_frame(result, background, None, need_target=False)[0]
    reference = _sample(dense(result.preprocessor.transform(source)), background_rows, random_state)
    function, output, label = _output(result, target_class)
    algorithm = "exact" if matrix.shape[1] <= EXACT_MAX_FEATURES else "permutation"
    explainer = shap.Explainer(
        function, shap.maskers.Independent(reference, max_samples=len(reference)),
        algorithm=algorithm, seed=random_state,
    )
    call: dict[str, Any] = {"silent": True}
    if algorithm == "permutation":
        call["max_evals"] = max(500, 2 * matrix.shape[1] + 1)
    explained = explainer(matrix, **call)
    values = np.asarray(explained.values, dtype="float64")
    base = float(np.mean(np.asarray(explained.base_values, dtype="float64")))
    outputs = np.asarray(function(matrix), dtype="float64")
    error = float(np.max(np.abs(np.asarray(explained.base_values) + values.sum(axis=1) - outputs)))
    names, values = _at_level(result, chosen, values)
    return _result(
        result, chosen, names, values, base, outputs, output, label, error, algorithm,
        len(reference), str(getattr(shap, "__version__", "unknown")), seen,
    )


def _sample(matrix: np.ndarray, limit: int, seed: int) -> np.ndarray:
    if len(matrix) <= limit:
        return matrix
    rows = np.sort(np.random.default_rng(seed).choice(len(matrix), size=limit, replace=False))
    return matrix[rows]


def _output(result: TrainingResult, target_class: Any) -> tuple[Any, str, Any]:
    estimator = result.estimator
    if result.task_type is TaskType.REGRESSION:
        if target_class is not None:
            raise ExplanationError("target_class applies to classifiers only.")
        return (lambda m: np.asarray(estimator.predict(m), dtype="float64")), "prediction", None
    if not hasattr(estimator, "predict_proba"):
        raise ExplanationError(
            f"{result.model_name!r} has no predict_proba; SHAP values of a class "
            "probability cannot be computed. Use permutation_importance instead."
        )
    encoding = result.target_encoding.encoding
    if target_class is None:
        if encoding.positive_label_resolved and encoding.positive_label_encoded is not None:
            target_class = encoding.positive_label
        elif len(encoding.classes) == 2:
            target_class = encoding.inverse[1]
        else:
            raise ExplanationError(
                f"The target has {len(encoding.classes)} classes; pass target_class= "
                f"(one of {list(encoding.classes)!r})."
            )
    if target_class not in encoding.mapping:
        raise ExplanationError(
            f"target_class={target_class!r} is not a class of the training rows "
            f"({list(encoding.classes)!r})."
        )
    code = int(encoding.mapping[target_class])

    def probability(m: np.ndarray) -> np.ndarray:
        return np.asarray(estimator.predict_proba(m), dtype="float64")[:, code]

    return probability, f"probability of {target_class!r}", target_class


def _at_level(
    result: TrainingResult, level: Level, values: np.ndarray
) -> tuple[list[str], np.ndarray]:
    names = [str(n) for n in result.feature_names]
    if level is Level.TRANSFORMED:
        return names, values
    position = {name: i for i, name in enumerate(names)}
    sources = sources_for(result, Level.ORIGINAL)
    keys = list(sources)
    summed = np.column_stack(
        [values[:, [position[n] for n in sources[k] if n in position]].sum(axis=1) for k in keys]
    )
    return keys, summed


def _result(
    result: TrainingResult,
    level: Level,
    names: list[str],
    values: np.ndarray,
    base: float,
    outputs: np.ndarray,
    output: str,
    label: Any,
    error: float,
    algorithm: str,
    background_rows: int,
    version: str,
    seen: int | None,
) -> ShapExplanation:
    mean_abs = np.mean(np.abs(values), axis=0)
    importances = build_importances(names, mean_abs, None, sources_for(result, level))
    assumptions = (SHAP_INDEPENDENT_MASKER, ASSOCIATION, CORRELATED)
    top = ", ".join(f"{i.feature} ({i.importance:.3g})" for i in importances[:3])
    summary = (
        f"SHAP ({algorithm}, shap {version}) split each of {len(values)} rows' {output} "
        f"into feature contributions around a base value of {base:.3g}; on average the "
        f"largest contributions come from {top}. Base plus contributions equals each "
        f"row's output within {error:.2g}."
    )
    guidance = build_guidance(
        summary,
        (*assumptions, overlap_caveat(seen, len(values), purpose="SHAP values")),
        (
            "Explain a single decision with its row of values; compare features "
            "globally with permutation_importance on held-out rows.",
            "Pass background= a sample of training rows to measure contributions "
            "against the population the model learned from.",
        ),
    )
    return ShapExplanation(
        features=tuple(names),
        level=level,
        values=tuple(tuple(float(v) for v in row) for row in values),
        base_value=base,
        outputs=tuple(float(v) for v in outputs),
        output=output,
        target_class=label,
        additivity_error=error,
        algorithm=algorithm,
        background_rows=background_rows,
        shap_version=version,
        global_importance=importances,
        model_name=result.model_name,
        rows_also_in_training=seen,
        assumptions=assumptions,
        guidance=guidance,
    )
