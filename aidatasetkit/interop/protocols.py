"""The interop protocols (G2-INT-01): what another library hands over, by shape.

``DatasetReference`` and ``TensorBatch`` are :class:`typing.Protocol` classes:
any object with the right attributes satisfies them, so a producing library
(an image, text or audio kit) needs no import of this library, and this library
needs no import of the producer. Two small frozen dataclasses,
:class:`DatasetRef` and :class:`ArrayBatch`, are ready-made implementations for
callers that hold plain NumPy arrays.

The ``check_*`` functions verify an object at run time, field by field, and
raise :class:`~aidatasetkit.core.exceptions.InteropError` with the reason:
``isinstance`` against a runtime-checkable protocol only looks for attribute
*names*, not for consistent values.

What it does not do: read files, decode images, sound or text, or convert
between frameworks. A ``TensorBatch`` is whatever ``numpy.asarray`` makes of it.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from aidatasetkit.core.exceptions import InteropError

__all__ = [
    "MODALITIES",
    "ArrayBatch",
    "DatasetRef",
    "DatasetReference",
    "TensorBatch",
    "check_dataset_reference",
    "check_sample_ids",
    "check_tensor_batch",
]

#: Modalities with a meaning here; any other lower-case identifier is accepted
#: and treated as opaque.
MODALITIES: tuple[str, ...] = ("image", "text", "audio", "tabular", "video", "other")

_IDENTIFIER = re.compile(r"^[a-z][a-z0-9_]{0,31}$")


@runtime_checkable
class DatasetReference(Protocol):
    """Which dataset, which version, which content, which modality, keyed by what.

    Attributes:
        id: A stable name of the dataset (for example ``"aiimagekit.records"``).
        version: The producer's version of the dataset or of its schema.
        fingerprint: A content hash (for example the SHA-256 of the records
            file). Two references with the same fingerprint name the same bytes.
        modality: ``"image"``, ``"text"``, ``"audio"``, ``"tabular"``, ... .
        sample_id_column: The column (or field) that identifies one sample;
            alignment across modalities is by this id.
    """

    @property
    def id(self) -> str: ...

    @property
    def version(self) -> str: ...

    @property
    def fingerprint(self) -> str: ...

    @property
    def modality(self) -> str: ...

    @property
    def sample_id_column(self) -> str: ...


@runtime_checkable
class TensorBatch(Protocol):
    """A batch of samples as one numeric array, first axis = samples.

    Attributes:
        shape: The array shape, ``(samples, *dims)``.
        dtype: The NumPy dtype (or anything ``numpy.dtype`` accepts).
        sample_ids: One id per sample, in the order of the first axis.

    ``__array__`` gives the values; ``numpy.asarray(batch)`` must have exactly
    ``shape`` and ``dtype``.
    """

    @property
    def shape(self) -> tuple[int, ...]: ...

    @property
    def dtype(self) -> Any: ...

    @property
    def sample_ids(self) -> Sequence[str]: ...

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray: ...


def check_sample_ids(ids: Sequence[Any], *, where: str = "sample_ids") -> tuple[str, ...]:
    """Return ``ids`` as a tuple of strings; refuse empty, non-text or repeated ids.

    Args:
        ids: The sample ids, in order.
        where: Name used in the error message.

    Raises:
        InteropError: An id is not a non-empty string, or an id repeats.
    """
    if isinstance(ids, (str, bytes)):
        raise InteropError(f"{where} must be a sequence of ids, not one string.")
    out = tuple(ids)
    bad = [i for i, value in enumerate(out) if not isinstance(value, str) or not value]
    if bad:
        raise InteropError(
            f"{where}: every sample id must be a non-empty string; position(s) {bad[:5]} "
            "are not.")
    if len(set(out)) != len(out):
        repeated = sorted(value for value, count in Counter(out).items() if count > 1)
        raise InteropError(
            f"{where}: {len(repeated)} sample id(s) repeat (first: {repeated[:3]}); one "
            "sample must have one id.")
    return out


def check_dataset_reference(reference: Any) -> None:
    """Refuse an object that does not satisfy :class:`DatasetReference` in value.

    Raises:
        InteropError: A field is missing, not a non-empty string, or the
            modality is not a lower-case identifier.
    """
    for name in ("id", "version", "fingerprint", "modality", "sample_id_column"):
        value = getattr(reference, name, None)
        if not isinstance(value, str) or not value:
            raise InteropError(
                f"A DatasetReference needs a non-empty string '{name}'; "
                f"{type(reference).__name__} has {value!r}.")
    modality = getattr(reference, "modality")
    if not _IDENTIFIER.match(modality):
        raise InteropError(
            f"modality must be a lower-case identifier such as {list(MODALITIES)}, got "
            f"{modality!r}.")


def check_tensor_batch(batch: Any) -> np.ndarray:
    """Verify ``batch`` against :class:`TensorBatch` and return its values.

    Returns:
        ``numpy.asarray(batch)`` (not copied when the producer allows it).

    Raises:
        InteropError: An attribute is missing, the array does not have the
            declared shape or dtype, it has no sample axis, or the sample ids
            do not match the first axis one to one.
    """
    for name in ("shape", "dtype", "sample_ids"):
        if not hasattr(batch, name):
            raise InteropError(f"A TensorBatch needs '{name}'; {type(batch).__name__} has none.")
    if not hasattr(batch, "__array__"):
        raise InteropError(f"A TensorBatch needs '__array__'; {type(batch).__name__} has none.")
    values = np.asarray(batch)
    declared_shape = tuple(int(n) for n in getattr(batch, "shape"))
    if values.shape != declared_shape:
        raise InteropError(
            f"The batch declares shape {declared_shape} but its array has {values.shape}.")
    try:
        declared_dtype = np.dtype(getattr(batch, "dtype"))
    except TypeError as error:
        raise InteropError(f"The batch dtype is not a NumPy dtype: {error}") from error
    if values.dtype != declared_dtype:
        raise InteropError(
            f"The batch declares dtype {declared_dtype} but its array has {values.dtype}.")
    if values.ndim < 1:
        raise InteropError("A TensorBatch needs a first (sample) axis; got a scalar.")
    ids = check_sample_ids(getattr(batch, "sample_ids"))
    if len(ids) != values.shape[0]:
        raise InteropError(
            f"The batch has {values.shape[0]} sample(s) on its first axis but "
            f"{len(ids)} sample id(s).")
    return values


@dataclass(frozen=True, slots=True)
class DatasetRef:
    """A ready-made :class:`DatasetReference` (frozen, JSON-safe)."""

    id: str
    version: str
    fingerprint: str
    modality: str
    sample_id_column: str

    def __post_init__(self) -> None:
        check_dataset_reference(self)

    def to_dict(self) -> dict[str, str]:
        """JSON-safe mapping."""
        return {"id": self.id, "version": self.version, "fingerprint": self.fingerprint,
                "modality": self.modality, "sample_id_column": self.sample_id_column}


@dataclass(frozen=True, slots=True)
class ArrayBatch:
    """A ready-made :class:`TensorBatch` over a NumPy array.

    The array is copied once and made read-only, so the batch cannot change
    after it was checked.

    Attributes:
        values: ``(samples, *dims)`` numeric array.
        sample_ids: One id per sample.
    """

    values: np.ndarray = field(repr=False)
    sample_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        array = np.array(self.values, copy=True)
        if array.ndim < 1:
            raise InteropError("An ArrayBatch needs a first (sample) axis; got a scalar.")
        if not (np.issubdtype(array.dtype, np.number) or array.dtype == np.bool_):
            raise InteropError(f"An ArrayBatch holds numbers; got dtype {array.dtype}.")
        array.setflags(write=False)
        ids = check_sample_ids(self.sample_ids)
        if len(ids) != array.shape[0]:
            raise InteropError(
                f"The array has {array.shape[0]} sample(s) but {len(ids)} sample id(s).")
        object.__setattr__(self, "values", array)
        object.__setattr__(self, "sample_ids", ids)

    @property
    def shape(self) -> tuple[int, ...]:
        """``(samples, *dims)``."""
        return tuple(int(n) for n in self.values.shape)

    @property
    def dtype(self) -> np.dtype[Any]:
        """The array dtype."""
        return self.values.dtype

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        if dtype is None or np.dtype(dtype) == self.values.dtype:
            return self.values
        return self.values.astype(dtype)

    def __len__(self) -> int:
        return int(self.values.shape[0])
