"""PCA, ICA, t-SNE and UMAP over the numeric columns of a frame (Gen II W13, D-149)."""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.core.numeric_matrix import numeric_matrix
from aidatasetkit.decomposition.types import DecompositionResult
from aidatasetkit.preprocessing.decomposition import make_reducer, require_umap

__all__ = ["ica", "pca", "plot_embedding", "tsne_embedding", "umap_embedding"]

#: t-SNE refuses more rows than this unless told otherwise: its memory grows
#: with the row count and the picture stops being readable long before.
TSNE_ROW_LIMIT = 20_000


def _params(**values: Any) -> dict[str, Any]:
    return {key: value for key, value in values.items()}


def pca(
    frame: pd.DataFrame, *, n_components: int | float | None = None,
    columns: Sequence[Hashable] | None = None, scale: bool = True, random_state: int = 42,
) -> DecompositionResult:
    """Principal components, with the explained-variance curve.

    Args:
        frame: Rows to analyse; only numeric columns are used.
        n_components: Components kept; ``None`` keeps all of them, so the curve
            is complete. A fraction in (0, 1) keeps enough for that share.
        columns: Restrict to these numeric columns.
        scale: Standardise first (default ``True``).
        random_state: Seed (inert for the full SVD; recorded).

    Returns:
        A :class:`DecompositionResult` whose ``n_components_90`` /
        ``n_components_95`` say how many components reach 90% / 95%.
    """
    prep, values, skipped = numeric_matrix(frame, columns, scale)
    from sklearn.decomposition import PCA

    model = PCA(n_components=n_components, svd_solver="full", random_state=random_state)
    embedding = model.fit_transform(values)
    return DecompositionResult(
        method="pca", feature_names=tuple(str(c) for c in prep.columns),
        components=np.asarray(model.components_),
        explained_variance=np.asarray(model.explained_variance_),
        explained_variance_ratio=np.asarray(model.explained_variance_ratio_),
        embedding=np.asarray(embedding), row_index=tuple(frame.index),
        fit_params=_params(n_components=n_components, scale=scale, random_state=random_state,
                           skipped_columns=skipped,
                           non_finite_columns=list(prep.non_finite_columns)),
        model=model, preparation=prep,
    )


def ica(
    frame: pd.DataFrame, *, n_components: int, columns: Sequence[Hashable] | None = None,
    scale: bool = True, random_state: int = 42,
) -> DecompositionResult:
    """Independent components (FastICA, unit-variance whitening).

    ICA separates sources only when they are non-Gaussian; on Gaussian-looking
    data it may not converge (scikit-learn then warns), and its components have
    no order and no explained variance.
    """
    prep, values, skipped = numeric_matrix(frame, columns, scale)
    model = make_reducer("ica", n_components, random_state)
    embedding = model.fit_transform(values)
    return DecompositionResult(
        method="ica", feature_names=tuple(str(c) for c in prep.columns),
        components=np.asarray(model.components_), explained_variance=None,
        explained_variance_ratio=None, embedding=np.asarray(embedding),
        row_index=tuple(frame.index),
        fit_params=_params(n_components=n_components, scale=scale, random_state=random_state,
                           n_iter=int(model.n_iter_), skipped_columns=skipped,
                           non_finite_columns=list(prep.non_finite_columns)),
        model=model, preparation=prep,
    )


def tsne_embedding(
    frame: pd.DataFrame, *, perplexity: float = 30.0, columns: Sequence[Hashable] | None = None,
    scale: bool = True, random_state: int = 42, max_rows: int = TSNE_ROW_LIMIT,
) -> DecompositionResult:
    """A 2-D t-SNE layout of the rows given -- for looking only.

    No ``transform``: see the package docstring for why this is never a model
    feature. ``perplexity`` is capped below the row count.

    Raises:
        ValidationError: Above ``max_rows`` rows (pass a sample, or raise it).
    """
    if len(frame) > max_rows:
        raise ValidationError(
            f"t-SNE refuses {len(frame)} rows (limit {max_rows}): its memory grows with "
            "the row count and a picture of that many points is unreadable. Pass "
            "frame.sample(n=..., random_state=...) or raise max_rows."
        )
    prep, values, skipped = numeric_matrix(frame, columns, scale)
    from sklearn.manifold import TSNE

    used = float(min(perplexity, max(1.0, (values.shape[0] - 1) / 3.0)))
    model = TSNE(n_components=2, perplexity=used, init="pca", random_state=random_state)
    embedding = model.fit_transform(values)
    return DecompositionResult(
        method="tsne", feature_names=tuple(str(c) for c in prep.columns), components=None,
        explained_variance=None, explained_variance_ratio=None,
        embedding=np.asarray(embedding), row_index=tuple(frame.index),
        fit_params=_params(perplexity=used, scale=scale, random_state=random_state,
                           kl_divergence=float(model.kl_divergence_), skipped_columns=skipped,
                           non_finite_columns=list(prep.non_finite_columns)),
        transformable=False, model=None, preparation=prep,
    )


def umap_embedding(
    frame: pd.DataFrame, *, n_components: int = 2, n_neighbors: int = 15,
    min_dist: float = 0.1, columns: Sequence[Hashable] | None = None, scale: bool = True,
    random_state: int = 42,
) -> DecompositionResult:
    """A UMAP embedding (extra ``embedding``); ``transform`` places new rows.

    Raises:
        MissingDependencyError: Without ``umap-learn``, naming
            ``pip install aidatasetkit[embedding]``.
    """
    require_umap()
    prep, values, skipped = numeric_matrix(frame, columns, scale)
    model = make_reducer("umap", n_components, random_state)
    model.set_params(n_neighbors=int(min(n_neighbors, values.shape[0] - 1)), min_dist=min_dist)
    embedding = model.fit_transform(values)
    return DecompositionResult(
        method="umap", feature_names=tuple(str(c) for c in prep.columns), components=None,
        explained_variance=None, explained_variance_ratio=None,
        embedding=np.asarray(embedding), row_index=tuple(frame.index),
        fit_params=_params(n_components=n_components, n_neighbors=n_neighbors,
                           min_dist=min_dist, scale=scale, random_state=random_state,
                           skipped_columns=skipped,
                           non_finite_columns=list(prep.non_finite_columns)),
        model=model, preparation=prep,
    )


def plot_embedding(
    result: DecompositionResult, *, labels: Sequence[Any] | pd.Series | None = None,
    path: str | None = None, title: str | None = None,
) -> Any:
    """Draw the first two embedding columns as a scatter (extra ``viz``).

    Args:
        result: A decomposition or embedding with at least two components.
        labels: Optional label per row (cluster, class, anomaly flag), used as
            the scatter's colour when the renderer supports it.
        path: Save the figure here as well as returning it.
        title: Chart title; defaults to the method name.

    Returns:
        The renderer's figure.
    """
    from aidatasetkit.visualization import VisualizationService
    from aidatasetkit.visualization.types import ChartSpec, ChartType, VisualizationReason

    if result.n_components < 2:
        raise ValidationError("A scatter needs at least two embedding columns.")
    frame = result.embedding_frame().iloc[:, :2].reset_index(drop=True)
    target = None
    if labels is not None:
        values = list(labels)
        if len(values) != len(frame):
            raise ValidationError("labels must have one value per embedded row.")
        frame["label"] = [str(v) for v in values]
        target = "label"
    x, y = frame.columns[0], frame.columns[1]
    spec = ChartSpec(
        chart_type=ChartType.SCATTER, columns=(x, y),
        title=title or f"{result.method.upper()} embedding",
        reason=VisualizationReason(
            code="embedding_scatter",
            message=f"The first two {result.method} components of each row.",
        ),
        target=target,
    )
    service = VisualizationService()
    figure = service.render(frame, spec)
    if path is not None:
        figure.savefig(path, dpi=120, bbox_inches="tight")
    return figure
