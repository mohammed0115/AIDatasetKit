"""Result records of the explainability engine (the ``Explanation`` contract).

Every record is a frozen dataclass whose ``to_dict()`` is JSON-safe, states its
``schema``, carries no row of data and no fitted object, and holds a guidance
block (summary, caveats, next steps). The assumptions of the method travel
with the numbers, because an importance without its method's limits reads as a
cause, and it is not one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import pandas as pd

from aidatasetkit.core.types import TaskType, jsonable
from aidatasetkit.evidence.guidance import Guidance

__all__ = [
    "EXPLANATION_SCHEMA",
    "PARTIAL_DEPENDENCE_SCHEMA",
    "SHAP_SCHEMA",
    "STABILITY_SCHEMA",
    "Explanation",
    "ExplanationMethod",
    "ExplanationStability",
    "FeatureImportance",
    "FeatureStability",
    "Level",
    "PartialDependence",
    "ShapExplanation",
]

EXPLANATION_SCHEMA = "aidatasetkit.explain.explanation/1"
PARTIAL_DEPENDENCE_SCHEMA = "aidatasetkit.explain.partial_dependence/1"
SHAP_SCHEMA = "aidatasetkit.explain.shap/1"
STABILITY_SCHEMA = "aidatasetkit.explain.stability/1"


class ExplanationMethod(StrEnum):
    """How an importance was obtained, each backed by a library function."""

    PERMUTATION = "permutation"  # sklearn.inspection.permutation_importance
    COEFFICIENTS = "coefficients"  # fitted coef_ of a linear model
    IMPURITY = "impurity"  # fitted feature_importances_ of a tree ensemble
    SHAP = "shap"  # shap.Explainer (extra "explain")


class Level(StrEnum):
    """Which columns an importance is reported for."""

    #: The columns of the caller's frame (``city``), before preprocessing.
    ORIGINAL = "original"
    #: The columns the estimator received (``city_Riyadh``, scaled numbers).
    TRANSFORMED = "transformed"


@dataclass(frozen=True, slots=True)
class FeatureImportance:
    """One feature's importance.

    Attributes:
        feature: The column name (original or transformed, see the level).
        importance: The value; its unit depends on the method (see
            :attr:`Explanation.unit`).
        std: Spread over the permutation repeats, when there are repeats.
        rank: 1 for the most important; ties share the lower rank.
        sources: For a transformed column, the original column it came from;
            for an original column, the transformed columns it produced.
        signed_value: For a coefficient, its signed value (positive pushes
            towards the positive class or a larger prediction); ``None``
            otherwise. ``importance`` is then its absolute size.
    """

    feature: str
    importance: float
    std: float | None = None
    rank: int = 0
    sources: tuple[str, ...] = ()
    signed_value: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {
            "feature": self.feature,
            "importance": float(self.importance),
            "std": None if self.std is None else float(self.std),
            "rank": int(self.rank),
            "sources": list(self.sources),
            "signed_value": None if self.signed_value is None else float(self.signed_value),
        }


@dataclass(frozen=True, slots=True)
class Explanation:
    """A global feature importance, with its method, scope and assumptions.

    Attributes:
        method: How the values were obtained.
        scope: ``"global"`` (one value per feature for the whole frame).
        level: Original or transformed columns.
        model_name: The model explained.
        task_type: Its task.
        unit: What one unit of importance means, in words.
        n_rows: Rows the values were computed on (0 for a value read from the
            fitted model alone).
        computed_on: ``"evaluation rows"`` or ``"fitted model (training rows)"``.
        importances: One entry per feature, most important first.
        assumptions: The method's limits, always present.
        rows_also_in_training: Rows of the frame that equal a training row
            (``None`` if unknown, 0 for a fitted-model value).
        scoring: The scikit-learn scorer, for permutation importance.
        n_repeats: Permutation repeats, for permutation importance.
        random_state: The seed of the permutations.
        guidance: Summary, caveats and next steps.
    """

    method: ExplanationMethod
    scope: str
    level: Level
    model_name: str
    task_type: TaskType
    unit: str
    n_rows: int
    computed_on: str
    importances: tuple[FeatureImportance, ...]
    assumptions: tuple[str, ...]
    guidance: Guidance
    rows_also_in_training: int | None = None
    scoring: str | None = None
    n_repeats: int | None = None
    random_state: int | None = None

    @property
    def features(self) -> tuple[str, ...]:
        """Feature names, most important first."""
        return tuple(item.feature for item in self.importances)

    def importance_of(self, feature: str) -> float:
        """The importance of one feature.

        Raises:
            KeyError: If the feature is not in this explanation.
        """
        for item in self.importances:
            if item.feature == feature:
                return item.importance
        raise KeyError(feature)

    def to_frame(self) -> pd.DataFrame:
        """One row per feature: feature, importance, std, rank."""
        return pd.DataFrame(
            [
                {"feature": i.feature, "importance": i.importance, "std": i.std, "rank": i.rank}
                for i in self.importances
            ]
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key."""
        return {
            "schema": EXPLANATION_SCHEMA,
            "method": self.method.value,
            "scope": self.scope,
            "level": self.level.value,
            "model_name": self.model_name,
            "task_type": self.task_type.value,
            "unit": self.unit,
            "n_rows": self.n_rows,
            "computed_on": self.computed_on,
            "rows_also_in_training": self.rows_also_in_training,
            "scoring": self.scoring,
            "n_repeats": self.n_repeats,
            "random_state": self.random_state,
            "importances": [item.to_dict() for item in self.importances],
            "assumptions": list(self.assumptions),
            "guidance": self.guidance.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class PartialDependence:
    """Average (PD) and per-row (ICE) response of the model to one feature.

    Attributes:
        feature: The original column varied.
        categorical: Whether the grid is a set of categories.
        grid: The values the feature was set to.
        average: The model's mean output at each grid value (PD).
        individual: One curve per row (ICE), or ``None`` when not asked.
        output: What the output is: the prediction for regression, the
            probability of ``target_class`` for classification.
        target_class: The class whose probability is shown (classification).
        model_name: The model explained.
        n_rows: Rows averaged over.
        rows_also_in_training: Rows of the frame that equal a training row.
        assumptions: The method's limits.
        guidance: Summary, caveats and next steps.
    """

    feature: str
    categorical: bool
    grid: tuple[Any, ...]
    average: tuple[float, ...]
    individual: tuple[tuple[float, ...], ...] | None
    output: str
    target_class: Any
    model_name: str
    n_rows: int
    rows_also_in_training: int | None
    assumptions: tuple[str, ...]
    guidance: Guidance

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key; ICE curves included when present."""
        return {
            "schema": PARTIAL_DEPENDENCE_SCHEMA,
            "feature": self.feature,
            "categorical": self.categorical,
            "grid": [jsonable(v) for v in self.grid],
            "average": [float(v) for v in self.average],
            "individual": (
                None
                if self.individual is None
                else [[float(v) for v in curve] for curve in self.individual]
            ),
            "output": self.output,
            "target_class": jsonable(self.target_class),
            "model_name": self.model_name,
            "n_rows": self.n_rows,
            "rows_also_in_training": self.rows_also_in_training,
            "assumptions": list(self.assumptions),
            "guidance": self.guidance.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class ShapExplanation:
    """Local SHAP values from the ``shap`` package (extra ``explain``).

    ``values[i][j]`` is feature ``j``'s contribution to row ``i``'s output,
    relative to ``base_value``; ``base_value + sum(values[i]) == outputs[i]``
    within ``additivity_error``.

    Attributes:
        features: Column names, in the order of each row of ``values``.
        level: Original (transformed columns summed back) or transformed.
        values: One row of contributions per explained row.
        base_value: The expected output over the background rows.
        outputs: The model output being explained, per row.
        output: What the output is (prediction, or probability of a class).
        target_class: The class whose probability is explained.
        additivity_error: Largest ``|base + sum - output|`` over the rows.
        algorithm: The shap explainer that ran.
        background_rows: Rows used as the background distribution.
        shap_version: The installed shap version.
        global_importance: Mean absolute SHAP value per feature, most first.
        model_name: The model explained.
        rows_also_in_training: Rows that equal a training row.
        assumptions: The method's limits.
        guidance: Summary, caveats and next steps.
    """

    features: tuple[str, ...]
    level: Level
    values: tuple[tuple[float, ...], ...]
    base_value: float
    outputs: tuple[float, ...]
    output: str
    target_class: Any
    additivity_error: float
    algorithm: str
    background_rows: int
    shap_version: str
    global_importance: tuple[FeatureImportance, ...]
    model_name: str
    rows_also_in_training: int | None
    assumptions: tuple[str, ...]
    guidance: Guidance

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key (values included; no rows of data)."""
        return {
            "schema": SHAP_SCHEMA,
            "features": list(self.features),
            "level": self.level.value,
            "values": [[float(v) for v in row] for row in self.values],
            "base_value": float(self.base_value),
            "outputs": [float(v) for v in self.outputs],
            "output": self.output,
            "target_class": jsonable(self.target_class),
            "additivity_error": float(self.additivity_error),
            "algorithm": self.algorithm,
            "background_rows": self.background_rows,
            "shap_version": self.shap_version,
            "global_importance": [item.to_dict() for item in self.global_importance],
            "model_name": self.model_name,
            "rows_also_in_training": self.rows_also_in_training,
            "assumptions": list(self.assumptions),
            "guidance": self.guidance.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class FeatureStability:
    """How one feature's importance moved across runs."""

    feature: str
    mean_importance: float
    std_importance: float
    best_rank: int
    worst_rank: int

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {
            "feature": self.feature,
            "mean_importance": float(self.mean_importance),
            "std_importance": float(self.std_importance),
            "best_rank": int(self.best_rank),
            "worst_rank": int(self.worst_rank),
        }


@dataclass(frozen=True, slots=True)
class ExplanationStability:
    """Whether the importance ranking holds across folds (and seeds).

    Attributes:
        method: The importance method used in every run.
        level: Original or transformed columns.
        model_name: The model explained.
        n_runs: Runs compared (one per fold).
        features: Feature order of ``rank_correlations`` rows/columns' runs.
        rank_correlations: Spearman correlation of importances between every
            pair of runs (``scipy.stats.spearmanr``); ``None`` where undefined
            (a run whose importances are all equal).
        mean_rank_correlation: Mean over distinct pairs (``None`` if undefined).
        min_rank_correlation: Lowest pair.
        threshold: The mean correlation below which the ranking is unstable.
        unstable: Whether it is (also ``True`` when the correlation is
            undefined).
        per_feature: Mean, spread and rank range per feature, most important first.
        runs: The explanation of each run, on that fold's evaluation rows.
        fold_fingerprints: Identity of each run's fold (from the validation engine).
        guidance: Summary, caveats and next steps.
    """

    method: ExplanationMethod
    level: Level
    model_name: str
    n_runs: int
    features: tuple[str, ...]
    rank_correlations: tuple[tuple[float | None, ...], ...]
    mean_rank_correlation: float | None
    min_rank_correlation: float | None
    threshold: float
    unstable: bool
    per_feature: tuple[FeatureStability, ...]
    runs: tuple[Explanation, ...]
    fold_fingerprints: tuple[str, ...]
    guidance: Guidance
    strategy: str = field(default="")

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with a ``schema`` key."""
        return {
            "schema": STABILITY_SCHEMA,
            "method": self.method.value,
            "level": self.level.value,
            "model_name": self.model_name,
            "strategy": self.strategy,
            "n_runs": self.n_runs,
            "features": list(self.features),
            "rank_correlations": [
                [None if v is None else float(v) for v in row] for row in self.rank_correlations
            ],
            "mean_rank_correlation": self.mean_rank_correlation,
            "min_rank_correlation": self.min_rank_correlation,
            "threshold": self.threshold,
            "unstable": self.unstable,
            "per_feature": [item.to_dict() for item in self.per_feature],
            "runs": [run.to_dict() for run in self.runs],
            "fold_fingerprints": list(self.fold_fingerprints),
            "guidance": self.guidance.to_dict(),
        }
