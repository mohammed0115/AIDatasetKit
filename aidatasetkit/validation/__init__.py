"""Validation: an honest estimate of how a model does on rows it has not seen.

Generation II engine E10 (layer L05). A guide over scikit-learn's
``model_selection``, not a replacement for it.

What it does:

* chooses, or checks, a validation strategy for the data -- k-fold, stratified,
  group, time-series (forward-chaining) or repeated -- and **refuses** an
  invalid one (shuffled folds on rows ordered in time, stratifying a
  continuous target, groups split across folds, more folds than the data can
  fill) with the reason and the fix;
* draws the folds with scikit-learn's own splitters (``KFold``,
  ``StratifiedKFold``, ``GroupKFold``, ``TimeSeriesSplit``);
* fits and scores each fold through the training layer's public path
  (``ModelTrainer.establish`` / ``train`` / ``evaluate``), so preprocessing and
  target encoding are fitted on the training rows of the fold only;
* scores the task's baseline model on the same folds, summarises each metric
  (mean, std, and a ``scipy.stats.bootstrap`` interval of the mean), counts
  exact duplicate rows across fold boundaries, and words the result as a
  guidance block (summary, caveats, next steps);
* recommends a strategy from facts about the data (:func:`recommend_validation`);
* shows the folds without fitting anything (:func:`plan_validation`).

What it does not do:

* implement a splitter, a metric, a resampling scheme or a model;
* search hyperparameters or select a model (that is :mod:`aidatasetkit.optimization`,
  which calls this package and is never called by it);
* fix data: duplicates and leakage are reported, never removed;
* persist anything.

Nothing below the facade may import this package (architecture test).
"""

from aidatasetkit.validation.advisor import recommend_validation
from aidatasetkit.validation.runner import cross_validate, plan_validation, tuning_advice
from aidatasetkit.validation.types import (
    CROSS_VALIDATION_SCHEMA,
    RECOMMENDATION_SCHEMA,
    CrossValidationResult,
    FoldAssignment,
    FoldOutcome,
    LeakageReport,
    MetricSummary,
    SplitPlan,
    Strategy,
    ValidationRecommendation,
)

__all__ = [
    "CROSS_VALIDATION_SCHEMA",
    "RECOMMENDATION_SCHEMA",
    "CrossValidationResult",
    "FoldAssignment",
    "FoldOutcome",
    "LeakageReport",
    "MetricSummary",
    "SplitPlan",
    "Strategy",
    "ValidationRecommendation",
    "cross_validate",
    "plan_validation",
    "recommend_validation",
    "tuning_advice",
]
