"""Default search spaces for the registered models.

Small on purpose: each space names the one to three parameters that most often
change a model's behaviour, over ranges that are ordinary starting points in
the scikit-learn documentation and the usual textbooks. A default grid has at
most 16 configurations, so ``tune(frame, target=..., model=...)`` with no
space finishes in minutes on a laptop for a few thousand rows.

They are **starting points, not tuned answers**: nothing here looked at data.
When the best value lands on the edge of a range, the result's guidance says
so and suggests widening it.

Models with nothing worth tuning (``linear_regression``, the dummy baselines)
have no default; :func:`default_space` refuses them with a clear reason, and a
caller can still pass ``space=`` explicitly.

Every space here is checked against the model's own ``get_params()`` by the
test suite, so a renamed scikit-learn parameter fails a test, not a user run.
"""

from __future__ import annotations

from aidatasetkit.core.exceptions import SearchSpaceError
from aidatasetkit.optimization.space import Categorical, FloatRange, IntRange, SearchSpace

__all__ = ["DEFAULT_SPACES", "default_space"]

_TREE = SearchSpace({
    # Depth limits variance; None lets the tree grow until leaves are pure.
    "max_depth": Categorical((2, 4, 8, None)),
    # Larger leaves smooth the prediction.
    "min_samples_leaf": Categorical((1, 5, 20)),
})

_FOREST = SearchSpace({
    "max_depth": Categorical((None, 8)),
    "min_samples_leaf": Categorical((1, 5)),
    # The share of features each split may consider: the main bias/variance knob.
    "max_features": Categorical(("sqrt", 1.0)),
})

_BOOSTING = SearchSpace({
    "learning_rate": FloatRange(0.01, 0.3, log=True, grid_points=4),
    "max_depth": IntRange(2, 4),
})

_HIST_BOOSTING = SearchSpace({
    "learning_rate": FloatRange(0.01, 0.3, log=True, grid_points=4),
    "max_leaf_nodes": Categorical((15, 31, 63)),
})

_KNN = SearchSpace({
    "n_neighbors": IntRange(3, 31, step=4),
    "weights": Categorical(("uniform", "distance")),
})

_MLP = SearchSpace({
    # Width and depth of the network (Gen II W7); tabular data rarely needs more.
    "hidden_units": Categorical((32, 64)),
    "n_layers": Categorical((1, 2)),
    # AdamW's step size: the parameter that most often decides whether it trains.
    "learning_rate": FloatRange(1e-3, 1e-2, log=True, grid_points=3),
})

#: Canonical model name -> its default search space.
DEFAULT_SPACES: dict[str, SearchSpace] = {
    # Inverse regularisation strength, over five orders of magnitude.
    "logistic_regression": SearchSpace({"C": FloatRange(1e-3, 1e2, log=True, grid_points=6)}),
    "ridge_regression": SearchSpace({"alpha": FloatRange(1e-3, 1e3, log=True, grid_points=7)}),
    "gaussian_nb": SearchSpace({"var_smoothing": FloatRange(1e-12, 1e-6, log=True, grid_points=4)}),
    "decision_tree_classifier": _TREE,
    "decision_tree_regressor": _TREE,
    "random_forest_classifier": _FOREST,
    "random_forest_regressor": _FOREST,
    "extra_trees_classifier": _FOREST,
    "extra_trees_regressor": _FOREST,
    "gradient_boosting_classifier": _BOOSTING,
    "gradient_boosting_regressor": _BOOSTING,
    "hist_gradient_boosting_classifier": _HIST_BOOSTING,
    "hist_gradient_boosting_regressor": _HIST_BOOSTING,
    "knn_classifier": _KNN,
    "knn_regressor": _KNN,
    "mlp_torch_classifier": _MLP,
    "mlp_torch_regressor": _MLP,
}

_NOTHING_TO_TUNE = {
    "linear_regression": "ordinary least squares has no hyper-parameter that changes the fit",
    "dummy_classifier": "it is the baseline every result is compared with",
    "dummy_regressor": "it is the baseline every result is compared with",
}


def default_space(model: str) -> SearchSpace:
    """The default space of the canonical model name ``model``.

    Raises:
        SearchSpaceError: If the model has no default space; the message says
            why and asks for ``space=``.
    """
    if model in DEFAULT_SPACES:
        return DEFAULT_SPACES[model]
    reason = _NOTHING_TO_TUNE.get(model, "no default space is defined for it")
    raise SearchSpaceError(
        f"{model!r} has no default search space: {reason}. Pass space= explicitly, "
        "for example space={'param': [value1, value2]}."
    )
