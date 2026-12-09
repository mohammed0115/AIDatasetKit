"""Optimisation: hyper-parameter search with an honest estimate of the result.

Generation II engine E11 (layer L06 in the architecture document; numbered
with validation in the import-boundary test). A guide over scikit-learn's
``model_selection`` search tools and Optuna, not a replacement for them.

What it does:

* holds a typed search space (:class:`IntRange`, :class:`FloatRange` with an
  optional log scale, :class:`Categorical`), checked against the parameters the
  model really accepts before any trial runs, with small documented default
  spaces for the registered models;
* searches it with ``sklearn.model_selection.ParameterGrid`` (grid),
  ``ParameterSampler`` (random, seeded) or Optuna's ``TPESampler`` (Bayesian,
  seeded; optional extra ``optimization``) -- see :func:`tune`;
* scores every configuration with the validation engine's ``cross_validate``,
  so preprocessing is fitted inside every fold and every trial sees the same
  folds;
* enforces trial and time budgets and a cancel signal between trials, records
  failed trials instead of stopping, reports why the search stopped and the
  trade-off set over score, fit time and model size;
* gives an honest estimate of a tuned model: :func:`nested_cross_validate`
  (selection inside each outer training fold) or :func:`select_then_evaluate`
  (selection on development rows, one evaluation on a holdout the search never
  receives);
* words every result as a guidance block (summary, caveats, next steps).

What it does not do:

* implement a sampler, a splitter, a metric or a model;
* look at a holdout during a search -- no function here takes one, except
  :func:`select_then_evaluate`, which reads it once, after the search;
* stop a trial half-way (budgets are checked between trials);
* persist a study or a model.

Nothing below the facade may import this package, and ``validation`` must not
import it (architecture test).
"""

from aidatasetkit.optimization.defaults import DEFAULT_SPACES, default_space
from aidatasetkit.optimization.holdout import select_then_evaluate
from aidatasetkit.optimization.nested import nested_cross_validate
from aidatasetkit.optimization.space import (
    Categorical,
    FloatRange,
    IntRange,
    SearchSpace,
)
from aidatasetkit.optimization.tune import tune
from aidatasetkit.optimization.types import (
    HOLDOUT_SELECTION_SCHEMA,
    NESTED_CROSS_VALIDATION_SCHEMA,
    SEARCH_SCHEMA,
    Budget,
    HoldoutSelectionResult,
    Method,
    NestedCrossValidationResult,
    NestedFold,
    ParameterStability,
    SearchResult,
    StopReason,
    TrialRecord,
    TrialStatus,
)

__all__ = [
    "DEFAULT_SPACES",
    "HOLDOUT_SELECTION_SCHEMA",
    "NESTED_CROSS_VALIDATION_SCHEMA",
    "SEARCH_SCHEMA",
    "Budget",
    "Categorical",
    "FloatRange",
    "HoldoutSelectionResult",
    "IntRange",
    "Method",
    "NestedCrossValidationResult",
    "NestedFold",
    "ParameterStability",
    "SearchResult",
    "SearchSpace",
    "StopReason",
    "TrialRecord",
    "TrialStatus",
    "default_space",
    "nested_cross_validate",
    "select_then_evaluate",
    "tune",
]
