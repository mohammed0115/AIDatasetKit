"""Explainability: what a fitted model relies on, read on rows it has not seen.

Generation II engine E12 (layer L06 in the architecture document; numbered
with validation and optimisation in the import-boundary test). A guide over
``sklearn.inspection`` and the optional ``shap`` package, not a replacement.

What it does:

* permutation importance (``sklearn.inspection.permutation_importance``) on
  **held-out rows only** -- a frame made of training rows is refused -- per
  original column or per transformed column (:func:`permutation_importance`);
* partial dependence and ICE curves (``sklearn.inspection.partial_dependence``)
  in the caller's units, for the positive class of a classifier
  (:func:`partial_dependence`);
* the fitted model's own ``coef_`` / ``feature_importances_``, mapped back to
  the original columns through the preprocessor's lineage
  (:func:`native_importance`);
* SHAP values through ``shap.Explainer`` with an additivity check, when the
  extra ``explain`` is installed (:func:`shap_values`);
* the stability of the ranking across folds and seeds, by Spearman rank
  correlation (``scipy.stats.spearmanr``), with unstable rankings flagged
  (:func:`explanation_stability`);
* every result carries its method, scope, assumptions ("importance is
  association, not causation"; correlated features split importance) and a
  guidance block.

What it does not do:

* compute an importance, a dependence curve or a SHAP value itself;
* refit the model it explains (the inspection adapter refuses ``fit``);
* claim causes: no result here says what would happen if a feature changed;
* import ``shap`` unless :func:`shap_values` is called.

Nothing below the facade may import this package, and neither ``validation``
nor ``optimization`` may import it (architecture test).
"""

from aidatasetkit.explain.dependence import partial_dependence
from aidatasetkit.explain.native import native_importance
from aidatasetkit.explain.permutation import DEFAULT_SCORING, permutation_importance
from aidatasetkit.explain.selection import FeatureSelection, selected_features
from aidatasetkit.explain.shap_adapter import EXACT_MAX_FEATURES, shap_values
from aidatasetkit.explain.stability import UNSTABLE_BELOW, explanation_stability
from aidatasetkit.explain.types import (
    EXPLANATION_SCHEMA,
    PARTIAL_DEPENDENCE_SCHEMA,
    SHAP_SCHEMA,
    STABILITY_SCHEMA,
    Explanation,
    ExplanationMethod,
    ExplanationStability,
    FeatureImportance,
    FeatureStability,
    Level,
    PartialDependence,
    ShapExplanation,
)

__all__ = [
    "DEFAULT_SCORING",
    "EXACT_MAX_FEATURES",
    "EXPLANATION_SCHEMA",
    "PARTIAL_DEPENDENCE_SCHEMA",
    "SHAP_SCHEMA",
    "STABILITY_SCHEMA",
    "UNSTABLE_BELOW",
    "Explanation",
    "ExplanationMethod",
    "ExplanationStability",
    "FeatureImportance",
    "FeatureSelection",
    "FeatureStability",
    "Level",
    "PartialDependence",
    "ShapExplanation",
    "explanation_stability",
    "native_importance",
    "partial_dependence",
    "permutation_importance",
    "selected_features",
    "shap_values",
]
