"""Decomposition and embedding: PCA, ICA, t-SNE and UMAP (Gen II W13, D-149).

Analysis tools that look at the numeric columns of a frame and return one
:class:`DecompositionResult` -- ``components``, ``explained_variance``,
``embedding`` and ``fit_params`` -- whatever the method:

=====================  ===========================================  ============
Function               What it is for                               New rows
=====================  ===========================================  ============
:func:`pca`            variance curve, components for 90% / 95%     ``transform``
:func:`ica`            statistically independent sources            ``transform``
:func:`tsne_embedding` a 2-D picture only                           none
:func:`umap_embedding` a 2-D picture; extra ``embedding``           ``transform``
=====================  ===========================================  ============

Each prepares its input the same way: the numeric columns (or the ``columns``
named), gaps filled with the column median, then standardised -- so a column
recorded in thousands does not own the first component. Non-numeric columns are
left out and listed in ``fit_params["skipped_columns"]``.

**t-SNE is for looking, never for features.** It optimises a layout of the rows
it was given and has no ``transform``: a new row has no place in the picture
without re-running the whole optimisation, which moves every other point. A
model trained on t-SNE coordinates could therefore not be applied to a test
fold or to tomorrow's data. That is why it is not a preprocessing step; PCA, ICA
and UMAP are, through ``PreprocessingConfig(decomposition=...)``, fitted per fold.

:func:`plot_embedding` draws a 2-D embedding as a scatter through the
visualisation layer (extra ``viz``).
"""

from aidatasetkit.decomposition.api import (
    ica,
    pca,
    plot_embedding,
    tsne_embedding,
    umap_embedding,
)
from aidatasetkit.decomposition.types import DecompositionResult

__all__ = [
    "DecompositionResult",
    "ica",
    "pca",
    "plot_embedding",
    "tsne_embedding",
    "umap_embedding",
]
