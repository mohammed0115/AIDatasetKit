"""Argument-shape checks shared by public functions (R3-B, ARCH-002).

Public functions take column labels, lists of labels, option strings and
mappings. Handed the wrong *kind* of object -- a list where a label belongs, a
number where a list belongs -- the first ``label in frame.columns`` or
``dict[key]`` inside pandas raised a bare ``TypeError`` naming nothing the
caller wrote. These helpers turn that into a
:class:`~aidatasetkit.core.exceptions.ValidationTypeError` naming the
parameter, chained to the original error. They check shape only; whether a
label exists or an option is supported stays with the caller's own checks.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Iterator, Mapping
from numbers import Real
from typing import Any, TypeVar

from aidatasetkit.core.exceptions import ValidationTypeError

T = TypeVar("T")

__all__ = [
    "is_option",
    "missing_labels",
    "require_instance",
    "require_int",
    "require_iterable",
    "require_iterator",
    "require_label",
    "require_label_list",
    "require_mapping",
    "require_real",
]


def require_label(value: Any, *, name: str) -> Hashable:
    """Return ``value`` if it can be a column label (hashable and not ``None``)."""
    if value is None:
        raise ValidationTypeError(f"{name} must be a column label, got None.")
    try:
        hash(value)
    except TypeError as error:
        raise ValidationTypeError(
            f"{name} must be a column label (a hashable value such as a str), "
            f"got {type(value).__name__}."
        ) from error
    return value


def require_iterable(value: Any, *, name: str) -> list[Any]:
    """Return ``list(value)``, refusing a value that is not iterable."""
    try:
        return list(value)
    except TypeError as error:
        raise ValidationTypeError(
            f"{name} must be an iterable, got {type(value).__name__}."
        ) from error


def require_iterator(value: Any, *, name: str) -> Iterator[Any]:
    """Return ``iter(value)`` without consuming it, refusing a non-iterable."""
    try:
        return iter(value)
    except TypeError as error:
        raise ValidationTypeError(
            f"{name} must be an iterable, got {type(value).__name__}."
        ) from error


def require_label_list(value: Any, *, name: str) -> list[Any]:
    """Return ``list(value)`` after checking every element is a column label."""
    items = require_iterable(value, name=name)
    for position, item in enumerate(items):
        require_label(item, name=f"{name}[{position}]")
    return items


def missing_labels(columns: Iterable[Hashable], labels: Iterable[Any], *, name: str) -> list[Any]:
    """The labels absent from ``columns``, after checking each is a label."""
    present = columns
    out = []
    for label in labels:
        require_label(label, name=name)
        if label not in present:
            out.append(label)
    return out


def require_mapping(value: Any, *, name: str) -> Mapping[Any, Any]:
    """Return ``value`` if it is a mapping."""
    if not isinstance(value, Mapping):
        raise ValidationTypeError(f"{name} must be a mapping, got {type(value).__name__}.")
    return value


def is_option(value: Any, options: Iterable[Any], *, name: str) -> bool:
    """``value in options``, refusing an unhashable ``value`` instead of raising TypeError."""
    if value is not None:
        try:
            hash(value)
        except TypeError as error:
            raise ValidationTypeError(
                f"{name} must be one of the documented option strings, "
                f"got {type(value).__name__}."
            ) from error
    return value in options


def require_instance(value: object, kind: type[T], *, name: str) -> T:
    """Return ``value`` if it is an instance of ``kind``."""
    if not isinstance(value, kind):
        raise ValidationTypeError(
            f"{name} must be a {kind.__name__}, got {type(value).__name__}."
        )
    return value


def require_int(value: Any, *, name: str) -> int:
    """Return ``value`` if it is an ``int`` (``bool`` refused)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationTypeError(f"{name} must be an integer, got {type(value).__name__}.")
    return value


def require_real(value: Any, *, name: str) -> float:
    """Return ``float(value)`` if it is a real number (``bool`` refused)."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValidationTypeError(f"{name} must be a number, got {type(value).__name__}.")
    return float(value)
