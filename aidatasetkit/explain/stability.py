"""Does the importance ranking hold across folds and seeds? (G2-EXP-05)

One explanation from one split can rank features by accident. This module
draws the folds with the validation engine's :func:`plan_validation` (so every
strategy and refusal of W1 applies), fits the model on each fold's training
rows through ``ModelTrainer.train``, explains it on that fold's **evaluation
rows** (permutation importance) or reads its native importance, and compares
the rankings pairwise with ``scipy.stats.spearmanr``.

To vary seeds as well as rows, use ``strategy="repeated"``: every repeat
reshuffles the folds with its own recorded seed, and the permutation seed of
each run is ``random_state + run index``.

A mean pairwise rank correlation below ``threshold`` (default
:data:`UNSTABLE_BELOW`) marks the ranking unstable. That threshold is a stated
rule of thumb, not a test.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.config import KitConfig
from aidatasetkit.core.exceptions import ExplanationError
from aidatasetkit.core.types import TaskType
from aidatasetkit.evidence.guidance import build_guidance
from aidatasetkit.explain.adapter import coerce_level
from aidatasetkit.explain.native import native_importance
from aidatasetkit.explain.permutation import permutation_importance
from aidatasetkit.explain.types import (
    Explanation,
    ExplanationMethod,
    ExplanationStability,
    FeatureStability,
    Level,
)
from aidatasetkit.explain.wording import ranked
from aidatasetkit.preprocessing import BlueprintCache, PreprocessingConfig
from aidatasetkit.profiling.task_detector import UNRESOLVED
from aidatasetkit.training import ClassWeightSpec, ModelTrainer
from aidatasetkit.validation import Strategy, plan_validation
from aidatasetkit.validation.external import resolve_model
from aidatasetkit.validation.runner import resolve_target_profile

__all__ = ["UNSTABLE_BELOW", "explanation_stability"]

#: Mean pairwise Spearman correlation below which a ranking is called unstable.
#: 0.7 is the usual "strong" boundary for a rank correlation; a prompt to look,
#: not a significance test.
UNSTABLE_BELOW = 0.7


def explanation_stability(
    frame: pd.DataFrame,
    *,
    target: str,
    model: Any,
    method: ExplanationMethod | str = ExplanationMethod.PERMUTATION,
    level: Level | str = Level.ORIGINAL,
    strategy: Strategy | str = "auto",
    n_splits: int | None = None,
    n_repeats: int | None = None,
    group_column: str | None = None,
    time_column: str | None = None,
    task: TaskType | str | None = None,
    positive_label: Any = UNRESOLVED,
    model_params: dict[str, Any] | None = None,
    class_weight: ClassWeightSpec | None = None,
    scoring: str | Callable[..., float] | None = None,
    permutation_repeats: int = 5,
    threshold: float = UNSTABLE_BELOW,
    config: KitConfig | None = None,
    preprocessing_config: PreprocessingConfig | None = None,
) -> ExplanationStability:
    """Explain the model once per fold, on that fold's held-out rows, and compare rankings.

    Args:
        frame: Features, target, and any group or time column. Read, never modified.
        target: The label column.
        model: A registered model name or an estimator object (as for
            ``cross_validate``).
        method: ``"permutation"`` (on each fold's evaluation rows) or
            ``"native"`` (coefficients / feature_importances_ of each fold's model).
        level: ``"original"`` or ``"transformed"`` columns.
        strategy, n_splits, n_repeats, group_column, time_column, task,
            positive_label, config: As for ``cross_validate``; the folds come from
            ``plan_validation`` with the same refusals.
        model_params: Estimator parameters.
        class_weight: As for ``ModelTrainer.train``.
        scoring: Scorer for permutation importance (see
            :func:`~aidatasetkit.explain.permutation_importance`).
        permutation_repeats: Shuffles per column per fold.
        threshold: Mean rank correlation below which the ranking is unstable.
        preprocessing_config: Preparation strategies.

    Returns:
        An :class:`~aidatasetkit.explain.types.ExplanationStability`.

    Raises:
        CrossValidationError: If the strategy is invalid for this data.
        ExplanationError: For an unknown method, a threshold outside [-1, 1],
            or fewer than two features to rank.
    """
    chosen_method = _method(method)
    chosen_level = coerce_level(level)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not -1 <= threshold <= 1:
        raise ExplanationError(f"threshold={threshold!r}: a rank correlation lies in [-1, 1].")
    settings = config if config is not None else KitConfig()
    plan = plan_validation(
        frame, target=target, strategy=strategy, n_splits=n_splits, n_repeats=n_repeats,
        group_column=group_column, time_column=time_column, task=task,
        positive_label=positive_label, config=settings,
    )
    profile = resolve_target_profile(frame, target, task, positive_label, settings)
    resolved = resolve_model(model, profile)
    roles = [c for c in (group_column, time_column) if c is not None]
    model_frame = frame.drop(columns=roles) if roles else frame
    trainer = ModelTrainer(
        config=settings,
        preprocessing_config=preprocessing_config or PreprocessingConfig(),
        cache=BlueprintCache(), registry=resolved.registry,
    )
    runs: list[Explanation] = []
    for run, fold in enumerate(plan.folds):
        fitted = trainer.train(
            fold.take(model_frame), target=target, model=resolved.name, target_profile=profile,
            model_params=model_params, class_weight=class_weight,
        )
        if chosen_method is ExplanationMethod.PERMUTATION:
            runs.append(permutation_importance(
                fitted, fold.take(model_frame, evaluation=True), target=target, scoring=scoring,
                n_repeats=permutation_repeats, random_state=int(settings.random_state) + run,
                level=chosen_level,
            ))
        else:
            runs.append(native_importance(fitted, level=chosen_level))
    return _compare(
        runs, chosen_method, chosen_level, float(threshold),
        tuple(f.fingerprint for f in plan.folds), plan.strategy.value,
    )


def _method(method: ExplanationMethod | str) -> ExplanationMethod:
    text = str(method).strip().lower()
    if text == ExplanationMethod.PERMUTATION.value:
        return ExplanationMethod.PERMUTATION
    if text in ("native", ExplanationMethod.COEFFICIENTS.value, ExplanationMethod.IMPURITY.value):
        return ExplanationMethod.COEFFICIENTS
    raise ExplanationError(
        f"method={method!r}: use 'permutation' (held-out rows of each fold) or 'native' "
        "(the fitted model's coefficients or feature_importances_)."
    )


def _matrix(runs: list[Explanation]) -> tuple[list[str], np.ndarray]:
    """Runs x features; a feature absent from a run (an unseen category) counts 0."""
    names: list[str] = []
    for explanation in runs:
        names.extend(f for f in explanation.features if f not in names)
    rows = []
    for explanation in runs:
        values = {item.feature: item.importance for item in explanation.importances}
        rows.append([values.get(name, 0.0) for name in names])
    return names, np.asarray(rows, dtype="float64")


def rank_correlations(matrix: np.ndarray) -> list[list[float | None]]:
    """Pairwise ``scipy.stats.spearmanr`` between rows; ``None`` where undefined."""
    from scipy.stats import spearmanr

    count = len(matrix)
    table: list[list[float | None]] = [[None] * count for _ in range(count)]
    for i in range(count):
        for j in range(count):
            with warnings.catch_warnings():
                # A run whose importances are all equal has no ranking: SciPy warns
                # and returns NaN, which is reported as None ("undefined").
                warnings.simplefilter("ignore")
                rho = float(spearmanr(matrix[i], matrix[j])[0])
            table[i][j] = None if np.isnan(rho) else rho
    return table


def _compare(
    runs: list[Explanation],
    method: ExplanationMethod,
    level: Level,
    threshold: float,
    fingerprints: tuple[str, ...],
    strategy: str,
) -> ExplanationStability:
    names, matrix = _matrix(runs)
    if len(names) < 2:
        raise ExplanationError(
            "Fewer than two features: there is no ranking whose stability could be measured."
        )
    table = rank_correlations(matrix)
    pairs = [table[i][j] for i in range(len(runs)) for j in range(i + 1, len(runs))]
    defined = [p for p in pairs if p is not None]
    undefined = len(defined) < len(pairs)
    mean = None if not defined else float(np.mean(defined))
    low = None if not defined else float(np.min(defined))
    unstable = undefined or mean is None or mean < threshold
    per_feature = _per_feature(names, matrix)
    return ExplanationStability(
        method=runs[0].method,
        level=level,
        model_name=runs[0].model_name,
        n_runs=len(runs),
        features=tuple(names),
        rank_correlations=tuple(tuple(row) for row in table),
        mean_rank_correlation=mean,
        min_rank_correlation=low,
        threshold=threshold,
        unstable=unstable,
        per_feature=per_feature,
        runs=tuple(runs),
        fold_fingerprints=fingerprints,
        guidance=_guidance(runs, names, mean, low, threshold, unstable, undefined, per_feature),
        strategy=strategy,
    )


def _per_feature(names: list[str], matrix: np.ndarray) -> tuple[FeatureStability, ...]:
    ranks = np.asarray([ranked(list(row)) for row in matrix])
    items = [
        FeatureStability(
            feature=name,
            mean_importance=float(np.mean(matrix[:, j])),
            std_importance=float(np.std(matrix[:, j], ddof=1)) if len(matrix) > 1 else 0.0,
            best_rank=int(np.min(ranks[:, j])),
            worst_rank=int(np.max(ranks[:, j])),
        )
        for j, name in enumerate(names)
    ]
    return tuple(sorted(items, key=lambda item: -item.mean_importance))


def _guidance(
    runs: list[Explanation],
    names: list[str],
    mean: float | None,
    low: float | None,
    threshold: float,
    unstable: bool,
    undefined: bool,
    per_feature: tuple[FeatureStability, ...],
) -> Any:
    model = runs[0].model_name
    if mean is None:
        summary = (
            f"Across {len(runs)} folds the importance of {model} could not be ranked: "
            "the importances were all equal in every run."
        )
    else:
        summary = (
            f"Across {len(runs)} folds, the importance ranking of {model} agrees with a "
            f"mean Spearman correlation of {mean:.2f} (lowest pair {low:.2f}); "
            + ("below" if unstable else "at or above")
            + f" the {threshold:.2f} line, so it is "
            + ("unstable." if unstable else "stable.")
        )
    movers = [f.feature for f in per_feature if f.worst_rank - f.best_rank >= 2]
    caveats = (
        (
            "The ranking changes between folds: small differences in importance are "
            "noise here. Read only features that rank high in every fold."
            if unstable else None
        ),
        (
            "In at least one fold every importance was equal (often all zero), so that "
            "fold has no ranking; it counts as unstable."
            if undefined else None
        ),
        (
            f"Feature(s) {movers[:5]} move two or more places between folds."
            if movers else None
        ),
        (
            "Only two features: any two rankings correlate at +1 or -1, so the "
            "correlation says little; compare the per-feature spread instead."
            if len(names) == 2 else None
        ),
        "Folds share training rows, so the runs are not independent; agreement "
        "between them is an optimistic measure of stability.",
    )
    steps = (
        (
            "Use more data, fewer features, or merge strongly correlated features, "
            "then measure again."
            if unstable else
            "Report the features that rank high in every fold, with their spread."
        ),
        "Use strategy='repeated' to vary the fold seed as well as the rows.",
    )
    return build_guidance(summary, caveats, steps)
