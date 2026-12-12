"""The common result of every decomposition and embedding (Gen II W13, D-149)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["DecompositionResult"]


@dataclass(frozen=True, slots=True, eq=False)
class DecompositionResult:
    """One fitted decomposition or embedding.

    Attributes:
        method: ``"pca"``, ``"ica"``, ``"tsne"`` or ``"umap"``.
        feature_names: The prepared input columns, in matrix order.
        components: ``(n_components, n_features)`` loadings (PCA, ICA's
            unmixing matrix); ``None`` for t-SNE and UMAP, which have none.
        explained_variance: Variance per component (PCA only, else ``None``).
        explained_variance_ratio: Share of the total variance per component
            (PCA only, else ``None``).
        embedding: ``(n_rows, n_components)`` coordinates of the rows given.
        row_index: The frame's index of those rows, for joining back.
        fit_params: The parameters used, the seed, and the skipped columns.
        transformable: Whether ``transform`` can place a new row (not t-SNE).
        model: The fitted estimator (PCA/ICA/UMAP), or ``None``.
    """

    method: str
    feature_names: tuple[str, ...]
    components: np.ndarray | None
    explained_variance: np.ndarray | None
    explained_variance_ratio: np.ndarray | None
    embedding: np.ndarray
    row_index: tuple[Any, ...]
    fit_params: dict[str, Any] = field(default_factory=dict)
    transformable: bool = True
    model: Any = None
    preparation: Any = None  # the NumericPreparation used, for transform()

    @property
    def n_components(self) -> int:
        """How many components (embedding columns) there are."""
        return int(self.embedding.shape[1])

    @property
    def cumulative_variance(self) -> np.ndarray | None:
        """The explained-variance curve: cumulative share per component (PCA)."""
        if self.explained_variance_ratio is None:
            return None
        return np.cumsum(self.explained_variance_ratio)

    def components_for(self, share: float) -> int | None:
        """The fewest components explaining at least ``share`` of the variance (PCA)."""
        curve = self.cumulative_variance
        if curve is None:
            return None
        reached = np.flatnonzero(curve >= share - 1e-12)
        return int(reached[0]) + 1 if reached.size else None

    @property
    def n_components_90(self) -> int | None:
        """Components needed for 90% of the variance (PCA)."""
        return self.components_for(0.90)

    @property
    def n_components_95(self) -> int | None:
        """Components needed for 95% of the variance (PCA)."""
        return self.components_for(0.95)

    def embedding_frame(self) -> pd.DataFrame:
        """The embedding as a frame, one column per component, on the row index."""
        columns = [f"{self.method}_{i}" for i in range(self.n_components)]
        return pd.DataFrame(self.embedding, columns=columns, index=list(self.row_index))

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        """Place new rows with the fitted model (prepared as at fit time).

        Raises:
            ValidationError: For t-SNE, which cannot place a row it was not
                fitted on.
        """
        from aidatasetkit.core.exceptions import ValidationError

        if not self.transformable or self.model is None:
            raise ValidationError(
                f"{self.method} has no transform for new rows: its layout exists only "
                "for the rows it was fitted on. Use PCA or UMAP to embed new data."
            )
        return np.asarray(self.model.transform(self.preparation.apply(frame)))

    def to_dict(self) -> dict[str, Any]:
        """A JSON-serialisable summary (the embedding itself is left out)."""
        from aidatasetkit.core.types import jsonable

        def listed(values: np.ndarray | None) -> list[Any] | None:
            return None if values is None else np.asarray(values).tolist()

        return {
            "method": self.method,
            "n_rows": int(self.embedding.shape[0]),
            "n_components": self.n_components,
            "feature_names": list(self.feature_names),
            "components": listed(self.components),
            "explained_variance": listed(self.explained_variance),
            "explained_variance_ratio": listed(self.explained_variance_ratio),
            "cumulative_variance": listed(self.cumulative_variance),
            "n_components_90": self.n_components_90,
            "n_components_95": self.n_components_95,
            "transformable": self.transformable,
            "fit_params": {str(k): jsonable(v) for k, v in self.fit_params.items()},
        }
