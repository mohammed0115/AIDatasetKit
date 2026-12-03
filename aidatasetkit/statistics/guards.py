"""Numerical preconditions shared by the statistics package.

NumPy and SciPy answer degenerate input with ``nan``, with a ``RuntimeWarning``,
or -- worst of all -- with a plausible number. Measured on the pinned stack:

===============================  ==========================================
Call                             Result
===============================  ==========================================
``hmean([1, 2, 0])``             ``0.0``, no warning at all
``gmean([1, 2, 0])``             ``0.0``, no warning at all
``skew([3, 3, 3, 3])``           ``nan`` with a ``RuntimeWarning``
``var([5], ddof=1)``             ``nan`` with a ``RuntimeWarning``
``pearsonr(constant, y)``        ``nan`` with a ``ConstantInputWarning``
``skew([1, 2], bias=False)``     ``0.0``, no warning
===============================  ==========================================

A library that passes those through produces a report full of ``nan`` whose cause
surfaces three steps later. Every statistic in this package therefore checks its
preconditions first and raises :class:`~aidatasetkit.core.exceptions.DomainError`
with the reason, and wraps the underlying call so that a warning cannot escape
silently either.
"""

from __future__ import annotations

import decimal
import numbers
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from aidatasetkit.core.exceptions import DomainError, ValidationError

__all__ = [
    "require_minimum_size",
    "require_positive_values",
    "require_variation",
    "is_effectively_constant",
    "to_numeric_strict",
    "require_defined_result",
    "validate_order",
    "strict_numerics",
]

#: SciPy warning categories that signal a mathematically degenerate input.
_DEGENERACY_WARNINGS: tuple[type[Warning], ...] = (
    RuntimeWarning,
    stats.ConstantInputWarning,
    stats.NearConstantInputWarning,
)


def require_minimum_size(values: np.ndarray, minimum: int, operation: str) -> None:
    """Reject a sample too small for ``operation`` to be defined.

    Raises:
        DomainError: If fewer than ``minimum`` observations are present.
    """
    if values.size < minimum:
        raise DomainError(
            f"{operation} requires at least {minimum} observation(s), got {values.size}."
        )


def require_positive_values(values: np.ndarray, operation: str) -> None:
    """Reject non-positive values for a strictly-positive-domain statistic.

    Raises:
        DomainError: If any value is zero or negative.
    """
    offending = values[values <= 0]
    if offending.size:
        raise DomainError(
            f"{operation} is defined only for strictly positive values, but the input "
            f"contains {offending.size} value(s) that are zero or negative "
            f"(for example {offending[0]!r})."
        )


def is_effectively_constant(values: Any) -> bool:
    """Return whether the finite values vary only at floating-point noise level.

    An exact ``ptp == 0`` test misses columns such as ``[0.3, 0.1 + 0.2]``, whose
    range of 5.6e-17 is rounding noise; dividing by it turns noise into
    ``+-1.22`` standard deviations (NUM-015). The test used here is the
    scale-relative bound of scikit-learn's ``_is_constant_feature``
    (``var <= n*eps*var + (n*mean*eps)**2``), applied to the values divided by
    their largest magnitude so that it cannot overflow. It has no absolute
    floor: ``[1e-20, 2e-20]`` is genuine variation and is not constant.

    Non-finite values are ignored. An empty input is not constant.
    """
    arr = np.asarray(values, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return False
    low = float(arr.min())
    high = float(arr.max())
    if low == high:
        return True
    scaled = arr / max(abs(low), abs(high))
    n = scaled.size
    eps = float(np.finfo(np.float64).eps)
    mean = float(scaled.mean())
    var = float(scaled.var())
    return var <= n * eps * var + (n * mean * eps) ** 2


def require_variation(values: np.ndarray, operation: str) -> None:
    """Reject a constant sample where ``operation`` would divide by zero.

    A sample whose spread is only floating-point noise (see
    :func:`is_effectively_constant`) is treated as constant too.

    Raises:
        DomainError: If every observation is identical, or identical up to
            rounding noise.
    """
    if values.size and is_effectively_constant(values):
        raise DomainError(
            f"{operation} is undefined for a constant input; every one of the "
            f"{values.size} observations equals {values.flat[0]!r} "
            "(up to floating-point rounding noise)."
        )


def to_numeric_strict(values: Any, name: str) -> pd.Series:
    """Return ``values`` as a float64 Series without ever coercing text.

    Missing values stay ``NaN``. A non-missing value that is not a real number
    (text such as ``"1,000"`` or ``"2"``, bytes, dates, booleans inside an
    object column) is refused rather than turned into ``NaN`` or a number,
    because a silently coerced value is a silently wrong total.

    Raises:
        ValidationError: If any non-missing value is not a real number.
    """
    series = values if isinstance(values, pd.Series) else pd.Series(values)
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        raise ValidationError(f"{name} is boolean; booleans are not numeric measures.")
    if pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_complex_dtype(dtype):
        # to_numpy(na_value=...) handles nullable Int64/Float64 on every
        # supported pandas; ``astype("float64")`` does not on older ones.
        return pd.Series(
            series.to_numpy(dtype="float64", na_value=np.nan),
            index=series.index,
            name=series.name,
        )
    if not (pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype)):
        raise ValidationError(
            f"{name} has non-numeric dtype {dtype!s}; it is not coerced to numbers."
        )

    def _is_real(item: Any) -> bool:
        if item is None or item is pd.NA or item is pd.NaT:
            return True
        if isinstance(item, (bool, np.bool_)):
            return False
        return isinstance(item, (numbers.Real, decimal.Decimal))

    bad = int((~series.map(_is_real).astype(bool)).sum())
    if bad:
        raise ValidationError(
            f"{name} contains {bad} non-numeric value(s); text is never coerced to "
            "a number or to missing."
        )
    return pd.to_numeric(series, errors="raise").astype("float64")


def require_defined_result(result: float, operation: str) -> float:
    """Reject a non-finite result rather than reporting it as a measurement.

    Raises:
        DomainError: If the computed value is ``nan``.
    """
    if np.isnan(result):
        raise DomainError(
            f"{operation} is mathematically undefined for this input; no value is "
            "reported rather than substituting a placeholder."
        )
    return float(result)


def validate_order(order: int, name: str = "order") -> int:
    """Validate a moment order.

    Args:
        order: The requested moment order.
        name: Parameter label used in error messages.

    Returns:
        The order as a plain ``int``.

    Raises:
        ValidationError: If the order is not a non-negative integer. Booleans are
            rejected explicitly, since ``True`` would otherwise pass as ``1``.
    """
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)):
        raise ValidationError(
            f"{name} must be a non-negative integer, got {type(order).__name__}."
        )
    if order < 0:
        raise ValidationError(f"{name} must be non-negative, got {order}.")
    return int(order)


@contextmanager
def strict_numerics(operation: str) -> Iterator[None]:
    """Turn numerical-degeneracy warnings from the reference libraries into errors.

    A second line of defence behind the explicit precondition checks: if SciPy or
    NumPy reports a degenerate input through a warning, it becomes a
    :class:`~aidatasetkit.core.exceptions.DomainError` instead of a number nobody
    inspects. Unrelated warning categories are left untouched.
    """
    with warnings.catch_warnings():
        for category in _DEGENERACY_WARNINGS:
            warnings.simplefilter("error", category)
        try:
            yield
        except _DEGENERACY_WARNINGS as error:
            raise DomainError(
                f"{operation} is not defined for this input: {error}"
            ) from error
