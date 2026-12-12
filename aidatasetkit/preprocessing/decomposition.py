"""The reducers behind ``PreprocessingConfig(decomposition=...)`` (Gen II W13, D-149).

A decomposition step runs *after* the column transformer, on the matrix the
model would otherwise receive, and is fitted with it -- on the training rows
only, inside each fold under ``cross_validate``. Three are offered:

``"pca"``
    ``sklearn.decomposition.PCA`` (full SVD). ``n_components`` an integer, or a
    fraction in (0, 1) meaning "enough components for this share of the
    variance"; ``None`` means 0.95.
``"ica"``
    ``sklearn.decomposition.FastICA`` with unit-variance whitening.
    ``n_components`` must be an integer.
``"umap"``
    ``umap.UMAP`` (extra ``embedding``), opt-in: UMAP has a ``transform`` for new
    rows, so it can be fitted per fold. ``n_components`` must be an integer.

t-SNE is deliberately absent: it has no ``transform`` for unseen rows, so it can
only ever describe the rows it was fitted on and could not be applied to a test
fold. It lives in :func:`aidatasetkit.decomposition.tsne_embedding`, for
visualisation only.

A sparse matrix is made dense first: PCA, ICA and UMAP here work on dense input.
"""

from __future__ import annotations

import importlib
import inspect
import warnings
from typing import Any

from aidatasetkit.core.exceptions import ConfigurationError, MissingDependencyError

__all__ = ["DECOMPOSITIONS", "EMBEDDING_INSTALL", "make_reducer", "require_umap"]

#: The methods ``PreprocessingConfig(decomposition=...)`` accepts.
DECOMPOSITIONS = ("pca", "ica", "umap")

EMBEDDING_INSTALL = "pip install aidatasetkit[embedding]"


def require_umap() -> Any:
    """Return the ``umap`` module, or raise naming the extra that provides it."""
    try:
        with warnings.catch_warnings():
            # umap-learn warns at import that its optional TensorFlow-based
            # ParametricUMAP is unavailable; nothing here uses it.
            warnings.filterwarnings("ignore", category=ImportWarning, module="umap")
            warnings.filterwarnings("ignore", message=".*Tensorflow.*", category=ImportWarning)
            return importlib.import_module("umap")
    except ImportError as error:
        raise MissingDependencyError(
            "UMAP needs the 'umap-learn' package, which is not installed. Install it "
            f"with: {EMBEDDING_INSTALL}"
        ) from error


def check_decomposition(method: Any, n_components: Any) -> None:
    """Validate a ``(decomposition, n_components)`` pair from the configuration."""
    if method is None:
        if n_components is not None:
            raise ConfigurationError(
                "n_components was given without a decomposition; set "
                f"decomposition to one of {list(DECOMPOSITIONS)}."
            )
        return
    if method not in DECOMPOSITIONS:
        raise ConfigurationError(
            f"decomposition must be one of {list(DECOMPOSITIONS)} or None, got {method!r}. "
            "t-SNE is not offered as a preprocessing step: it cannot transform rows it "
            "was not fitted on (use aidatasetkit.decomposition.tsne_embedding to look "
            "at data)."
        )
    if n_components is None:
        if method != "pca":
            raise ConfigurationError(
                f"decomposition={method!r} needs n_components (a whole number)."
            )
        return
    if isinstance(n_components, bool) or not isinstance(n_components, (int, float)):
        raise ConfigurationError(f"n_components must be a number, got {n_components!r}.")
    if isinstance(n_components, float) and not float(n_components).is_integer():
        if method != "pca" or not 0.0 < n_components < 1.0:
            raise ConfigurationError(
                "A fractional n_components (a share of the variance, in (0, 1)) is "
                f"meaningful only for PCA; got {n_components!r} for {method!r}."
            )
        return
    if int(n_components) < 1:
        raise ConfigurationError(f"n_components must be at least 1, got {n_components!r}.")


def make_reducer(method: str, n_components: Any, seed: int) -> Any:
    """A new, unfitted reducer for ``method``."""
    if method == "pca":
        from sklearn.decomposition import PCA

        count = 0.95 if n_components is None else n_components
        if isinstance(count, float) and count.is_integer():
            count = int(count)
        return PCA(n_components=count, svd_solver="full", random_state=seed)
    if method == "ica":
        from sklearn.decomposition import FastICA

        return FastICA(
            n_components=int(n_components), whiten="unit-variance", max_iter=1000,
            tol=1e-3, random_state=seed,
        )
    if method == "umap":
        umap = require_umap()
        options: dict[str, Any] = {
            "n_components": int(n_components), "random_state": seed, "n_jobs": 1,
        }
        if "compatibility_layout" in inspect.signature(umap.UMAP).parameters:
            # 0.6 warns unless the layout pipeline is chosen; keep the 0.5 one,
            # so the floor and the reference stack run the same algorithm.
            options["compatibility_layout"] = True
        return umap.UMAP(**options)
    raise ConfigurationError(f"Unknown decomposition {method!r}.")  # pragma: no cover
