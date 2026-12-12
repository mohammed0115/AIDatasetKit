"""Gaussian mixture clustering with BIC model selection (Gen II W13, D-148).

``gaussian_mixture_clustering`` (alias ``gaussian_mixture``, ``gmm``) fits
scikit-learn's ``GaussianMixture``: soft assignments (``predict_proba``, one
probability per component) and hard labels (the most probable component).

**How many components.** With ``n_components=None`` (the default) the adapter
fits every count in ``n_components_range`` (2 to 8) and keeps the one with the
lowest Bayesian information criterion on the rows it was given. Every BIC value
is kept in ``bic_`` so the choice can be read, not trusted. BIC is a penalised
likelihood, not a statement that clusters exist: on data with no structure it
still picks *some* count. Pass ``n_components`` to fix it.

Registered ``opt_in=True`` (D-144). Capabilities, verified by fitting
(tests/unit/test_g2_w13_unsupervised.py): scaling required (full covariance is
scale-equivariant in exact arithmetic, but the ``reg_covar`` floor and the
k-means initialisation are not); dense only (a sparse matrix is refused);
``NaN`` refused; a fitted model assigns unseen rows.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin

from aidatasetkit.core.types import Backend, Fittable, Interpretability, TaskType
from aidatasetkit.models.base import ModelStrategy
from aidatasetkit.models.capabilities import ModelCapabilities
from aidatasetkit.models.registry import register_model

__all__ = ["BICGaussianMixture", "GaussianMixtureStrategy"]


class BICGaussianMixture(ClusterMixin, BaseEstimator):
    """``GaussianMixture`` whose component count is chosen by BIC when not given.

    Args:
        n_components: Fixed number of components, or ``None`` to choose by BIC.
        n_components_range: ``(low, high)``, both inclusive, searched when
            ``n_components`` is ``None``. Default ``(2, 8)``.
        covariance_type: Passed to ``GaussianMixture``. Default ``"full"``.
        n_init: Initialisations per count. Default 3.
        max_iter: EM iterations. Default 200.
        random_state: Seed of the initialisation.
    """

    def __init__(
        self, n_components: int | None = None, n_components_range: tuple[int, int] = (2, 8),
        covariance_type: str = "full", n_init: int = 3, max_iter: int = 200,
        random_state: int | None = 0,
    ) -> None:
        self.n_components = n_components
        self.n_components_range = n_components_range
        self.covariance_type = covariance_type
        self.n_init = n_init
        self.max_iter = max_iter
        self.random_state = random_state

    def _mixture(self, count: int) -> Any:
        from sklearn.mixture import GaussianMixture

        return GaussianMixture(
            n_components=count, covariance_type=self.covariance_type, n_init=self.n_init,
            max_iter=self.max_iter, random_state=self.random_state,
        )

    def fit(self, X: Any, y: Any = None) -> Any:
        """Fit, choosing the component count by BIC unless it was given."""
        matrix = np.asarray(X, dtype="float64") if not hasattr(X, "toarray") else X
        if self.n_components is not None:
            counts = [int(self.n_components)]
        else:
            low, high = (int(v) for v in self.n_components_range)
            counts = [c for c in range(max(1, low), high + 1) if c <= matrix.shape[0]]
        bic: dict[int, float] = {}
        best: Any = None
        for count in counts:
            model = self._mixture(count).fit(matrix)
            bic[count] = float(model.bic(matrix))
            if best is None or bic[count] < bic[best.n_components]:
                best = model
        self.mixture_ = best
        self.bic_ = bic
        self.n_components_ = int(best.n_components)
        # A choice on the largest count searched says the search was too
        # narrow, not that this count is right (W13 experiment 15, D-148).
        self.selection_note_ = (
            f"BIC chose {self.n_components_} components, the largest count searched; "
            "the data may favour more (often a heavy tail rather than more groups). "
            "Widen n_components_range or fix n_components."
            if len(counts) > 1 and self.n_components_ == max(counts) else None
        )
        self.labels_ = np.asarray(best.predict(matrix), dtype="int64")
        self.n_features_in_ = int(matrix.shape[1])
        return self

    def predict(self, X: Any) -> np.ndarray:
        """The most probable component of each row."""
        return np.asarray(self.mixture_.predict(X), dtype="int64")

    def predict_proba(self, X: Any) -> np.ndarray:
        """The probability of each component, one column per component."""
        return np.asarray(self.mixture_.predict_proba(X))


@register_model(aliases=("gaussian_mixture", "gmm"), opt_in=True)
class GaussianMixtureStrategy(ModelStrategy):
    """Gaussian mixture, soft assignments, BIC over 2-8 components by default."""

    name: ClassVar[str] = "gaussian_mixture_clustering"

    capabilities: ClassVar[ModelCapabilities] = ModelCapabilities(
        task_type=TaskType.CLUSTERING,
        backend=Backend.SKLEARN,
        supports_predict_proba=False,
        supports_multiclass=False,
        requires_scaling=True,
        supports_sparse_input=False,
        handles_missing_values=False,
        supports_out_of_sample_assignment=True,
        interpretability_level=Interpretability.MEDIUM,
        is_baseline=False,
    )

    def default_params(self) -> dict[str, Any]:
        """BIC over 2-8 full-covariance components, three initialisations each."""
        return {
            "n_components": None, "n_components_range": (2, 8),
            "covariance_type": "full", "n_init": 3,
            "random_state": self.config.random_state,
        }

    def build(self, **params: Any) -> Fittable:
        """Construct a new, unfitted :class:`BICGaussianMixture`."""
        return self._construct(BICGaussianMixture, self.resolve_params(**params), self.name)
