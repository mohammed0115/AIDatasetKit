"""The method caveats and guidance sentences of the explainability engine.

Each explanation method has limits that a reader of the numbers needs next to
them. They are worded once here so every result states them the same way.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from aidatasetkit.evidence.guidance import Guidance, build_guidance

__all__ = [
    "ASSOCIATION",
    "CORRELATED",
    "COEFFICIENT_SCALE_SCALED",
    "COEFFICIENT_SCALE_UNSCALED",
    "IMPURITY_BIAS",
    "PARTIAL_DEPENDENCE_INDEPENDENCE",
    "PERMUTATION_HELD_OUT",
    "SHAP_INDEPENDENT_MASKER",
    "importance_guidance",
    "ranked",
]

ASSOCIATION = (
    "Importance is association, not causation: it says how much the model relies "
    "on a feature, not what would happen to the outcome if the feature changed."
)
CORRELATED = (
    "Correlated features split importance: when two columns carry the same "
    "information, each can look unimportant because the model can use the other. "
    "Check correlations before dropping a feature with low importance."
)
PERMUTATION_HELD_OUT = (
    "Permutation importance is measured on held-out rows: the drop in score when "
    "one column's values are shuffled. Shuffling can create rows that never occur "
    "together (for example a child with a mortgage) when features are correlated."
)
COEFFICIENT_SCALE_SCALED = (
    "Coefficients were fitted on standardised features, so their sizes are "
    "comparable to each other; a one-hot column's coefficient is relative to the "
    "categories left at zero."
)
COEFFICIENT_SCALE_UNSCALED = (
    "Coefficients were fitted on unscaled features: their sizes depend on each "
    "column's unit and are not comparable across features. Use permutation "
    "importance to compare features."
)
IMPURITY_BIAS = (
    "Impurity-based importance (feature_importances_) is computed on the training "
    "rows and is biased towards continuous and high-cardinality features; it can "
    "rank a random identifier highly. Confirm with permutation importance on "
    "held-out rows."
)
PARTIAL_DEPENDENCE_INDEPENDENCE = (
    "Partial dependence sets one feature to each grid value for every row while "
    "keeping the others as they are; with correlated features this averages over "
    "rows that cannot exist. Look at the ICE curves: if they cross or fan out, "
    "the average hides interactions."
)
SHAP_INDEPENDENT_MASKER = (
    "SHAP values here use an independent masker over the background rows: a "
    "feature is 'removed' by drawing it from the background without regard to the "
    "other features, which has the same limit as permutation with correlated "
    "features. One-hot columns are masked one by one and summed back to their "
    "original column."
)


def ranked(values: Sequence[float]) -> list[int]:
    """Competition ranks, 1 for the largest; ties share the lower rank."""
    order = sorted(range(len(values)), key=lambda i: -values[i])
    ranks = [0] * len(values)
    for position, index in enumerate(order):
        if position and values[index] == values[order[position - 1]]:
            ranks[index] = ranks[order[position - 1]]
        else:
            ranks[index] = position + 1
    return ranks


def importance_guidance(
    *,
    method_phrase: str,
    model_name: str,
    top: Sequence[tuple[str, float]],
    unit: str,
    caveats: Sequence[str | None],
    non_positive: Sequence[str] = (),
    extra_steps: Sequence[str | None] = (),
) -> Guidance:
    """Summary naming the top features, the method caveats, and next steps."""
    if top:
        named = ", ".join(f"{name} ({value:.3g})" for name, value in top[:3])
        summary = (
            f"By {method_phrase}, {model_name} relies most on {named}; the values are "
            f"{unit}."
        )
    else:
        summary = f"By {method_phrase}, no feature of {model_name} could be ranked."
    steps: list[Any] = list(extra_steps)
    if non_positive:
        steps.append(
            f"{len(non_positive)} feature(s) did not help on these rows "
            f"(importance <= 0: {list(non_positive)[:5]}); a removal experiment under "
            "cross-validation tells whether they can be dropped."
        )
    steps.append(
        "Check that the ranking is stable across folds with explanation_stability "
        "before acting on it."
    )
    return build_guidance(summary, caveats, steps)
