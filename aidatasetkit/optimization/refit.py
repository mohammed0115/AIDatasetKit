"""Fitting the chosen configuration on one set of rows and scoring it on another.

Used after a search: on all development rows then the holdout
(:func:`~aidatasetkit.optimization.select_then_evaluate`), and on each outer
training fold then its outer test fold
(:func:`~aidatasetkit.optimization.nested_cross_validate`).

It is the training layer's public path and nothing else --
``ModelTrainer.establish`` / ``train`` on the fitting rows, ``evaluate`` on the
scoring rows -- the same path the facade's ``evaluate_final`` uses. So the
preprocessor and target encoder are fitted on the fitting rows only and merely
*applied* to the scoring rows. The task's baseline model is scored the same way.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from aidatasetkit.core.config import KitConfig
from aidatasetkit.core.types import TargetProfile
from aidatasetkit.evaluation import EvaluationReport
from aidatasetkit.preprocessing import BlueprintCache, PreprocessingConfig
from aidatasetkit.training import ModelTrainer, TrainingResult
from aidatasetkit.validation.external import ResolvedModel
from aidatasetkit.validation.runner import baseline_for

__all__ = ["Refit", "fit_and_score", "without_roles"]


@dataclass(frozen=True, slots=True)
class Refit:
    """The model fitted on one side, and both it and the baseline scored on the other."""

    training: TrainingResult
    metrics: dict[str, float | None]
    baseline_model: str
    baseline_metrics: dict[str, float | None]


def without_roles(frame: pd.DataFrame, columns: Sequence[str | None]) -> pd.DataFrame:
    """``frame`` without its group and time columns, which choose rows, never features."""
    drop = [column for column in columns if column is not None]
    return frame.drop(columns=drop) if drop else frame


def fit_and_score(
    fitting: pd.DataFrame,
    scoring: pd.DataFrame,
    *,
    target: str,
    profile: TargetProfile,
    resolved: ResolvedModel,
    model_params: dict[str, Any],
    config: KitConfig,
    preprocessing: PreprocessingConfig | None,
) -> Refit:
    """Fit on ``fitting``, score on ``scoring``; neither frame is modified."""
    prepared = preprocessing if preprocessing is not None else PreprocessingConfig()
    cache = BlueprintCache()
    trainer = ModelTrainer(
        config=config, preprocessing_config=prepared, cache=cache, registry=resolved.registry
    )
    established = trainer.establish(fitting, target)
    fitted = trainer.train(
        fitting, target=target, model=resolved.name, target_profile=profile,
        model_params=model_params, established=established,
    )
    report = trainer.evaluate(fitted, scoring, target=target)
    baseline_name = baseline_for(profile.task_type)
    baseline_trainer = ModelTrainer(config=config, preprocessing_config=prepared, cache=cache)
    baseline = baseline_trainer.train(
        fitting, target=target, model=baseline_name, target_profile=profile,
        established=established,
    )
    baseline_report = baseline_trainer.evaluate(baseline, scoring, target=target)
    return Refit(
        training=fitted,
        metrics=_values(report),
        baseline_model=baseline_name,
        baseline_metrics=_values(baseline_report),
    )


def _values(report: EvaluationReport) -> dict[str, float | None]:
    return {metric.name: metric.value if metric.is_available else None for metric in report}
