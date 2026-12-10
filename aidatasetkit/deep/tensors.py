"""A ``TensorBatch`` as MLP input (Gen II, W9, Scenario D).

The MLP of this package takes a 2-D float matrix. Another library -- an image
kit, for instance -- hands over samples as a :class:`~aidatasetkit.interop.TensorBatch`
(``shape``, ``dtype``, ``sample_ids``, ``__array__``) together with a
:class:`~aidatasetkit.interop.DatasetReference`. :func:`flatten_batch` checks
both against the protocols and returns ``(samples, prod(dims))`` float32 rows;
:func:`batch_targets` puts labels in the batch's sample order.

No image, audio or text library is imported here or anywhere on this path: the
batch is read with ``numpy.asarray``. Flattening keeps every value and loses
the spatial layout, which is what a tabular MLP can use (convolutional models
are out of scope for Gen II, D-094).

What it does not do: decode, resize, normalise or augment samples.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from aidatasetkit.core.exceptions import InteropError
from aidatasetkit.interop.protocols import check_dataset_reference, check_tensor_batch

__all__ = ["batch_targets", "flatten_batch"]


def flatten_batch(batch: Any, *, reference: Any = None) -> np.ndarray:
    """``(samples, features)`` float32 rows of a ``TensorBatch``, ready for an MLP.

    Args:
        batch: Any object satisfying :class:`aidatasetkit.interop.TensorBatch`.
        reference: Optional :class:`aidatasetkit.interop.DatasetReference` of
            the dataset the batch comes from; checked in value when given.

    Returns:
        A new C-contiguous float32 array; the batch is not modified.

    Raises:
        InteropError: The batch or the reference does not satisfy its
            protocol, the batch is not numeric, or it holds a non-finite value.
    """
    if reference is not None:
        check_dataset_reference(reference)
    values = check_tensor_batch(batch)
    if not (np.issubdtype(values.dtype, np.number) or values.dtype == np.bool_):
        raise InteropError(f"A TensorBatch for the MLP must be numeric; got {values.dtype}.")
    if np.issubdtype(values.dtype, np.complexfloating):
        raise InteropError("Complex values cannot be MLP inputs.")
    rows = values.shape[0]
    flat = np.array(values.reshape(rows, -1) if values.ndim > 1 else values.reshape(rows, 1),
                    dtype=np.float32, order="C", copy=True)
    if flat.shape[1] == 0:
        raise InteropError("The batch has no values per sample.")
    if not np.isfinite(flat).all():
        raise InteropError("The batch holds NaN or infinite values (after conversion to "
                           "float32); clean them before training.")
    return flat


def batch_targets(batch: Any, labels: Mapping[str, Any]) -> np.ndarray:
    """The label of every sample of ``batch``, in the batch's sample order.

    Args:
        batch: A ``TensorBatch`` (only its ``sample_ids`` are read).
        labels: ``{sample_id: label}``; may hold more samples than the batch.

    Raises:
        InteropError: A sample of the batch has no label.
    """
    ids = list(getattr(batch, "sample_ids", ()))
    missing = [s for s in ids if s not in labels]
    if missing:
        raise InteropError(f"{len(missing)} sample(s) of the batch have no label "
                           f"(first: {missing[:3]}).")
    return np.asarray([labels[s] for s in ids])
