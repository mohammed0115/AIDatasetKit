"""One rule for ``decimal.Decimal`` values (ADK-6).

``Decimal`` reaches a frame from database drivers, accounting exports and
hand-built records, always as an ``object`` column. Before ADK-6 the layers
disagreed about it: the statistics guards and the aggregations treated it as a
number, while column-kind detection called it categorical (no numeric profile,
and a misleading "numeric stored as text" finding), and canonical JSON refused
it. The rule, in every layer:

1. **Kind.** A column whose present values are all real numbers, at least one
   of them a ``Decimal`` (none a boolean), is ``NUMERIC``.
2. **Measurements** -- profile summaries, statistics, quality checks,
   correlation, models -- are computed in float64, as for every numeric column.
   Values float64 cannot hold exactly (more significant digits than about 15-17)
   are counted by the ``decimal_precision_loss`` quality finding.
3. **Aggregations** keep exact arithmetic where pandas has it: ``sum``, ``min``
   and ``max`` of a ``Decimal`` column are ``Decimal``; ``mean``, ``median`` and
   ``std`` are float64 measurements; ``count`` is an integer.
4. **JSON.** In canonical JSON (audit artifacts, fingerprints) a ``Decimal``
   is a number when float64 holds it exactly (its shortest float text equals
   it: ``Decimal("1.20")`` -> ``1.2``), ``NaN`` is ``null``, an infinity is
   refused like a float infinity, and a value with more digits than float64
   holds is refused rather than rounded. Result-table cells (dashboards, agent
   contexts) keep a ``Decimal`` as its exact text, as they always have (R5-B):
   never rounded silently either way.
"""

from __future__ import annotations

import numbers
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "float_holds_exactly",
    "inexact_decimal_count",
    "is_decimal_column",
]


def float_holds_exactly(value: Decimal) -> bool:
    """Whether float64 represents ``value`` with no loss of its stated digits.

    The test is textual: the shortest repr of ``float(value)`` read back as a
    ``Decimal`` equals ``value`` (``Decimal("0.10")`` -> ``0.1`` -> equal). NaN
    and the infinities are held exactly.
    """
    if not value.is_finite():
        return True
    try:
        return Decimal(repr(float(value))) == value
    except (OverflowError, ValueError):
        return False


def _is_real(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return False
    return isinstance(value, (numbers.Real, Decimal))


def is_decimal_column(series: pd.Series) -> bool:
    """Whether ``series`` is an ``object`` column of real numbers holding a ``Decimal``."""
    if series.dtype != object:
        return False
    present = series.dropna()
    if present.empty:
        return False
    has_decimal = False
    for value in present:
        if isinstance(value, Decimal):
            has_decimal = True
        elif not _is_real(value):
            return False
    return has_decimal


def inexact_decimal_count(series: pd.Series) -> int:
    """How many ``Decimal`` values of ``series`` float64 cannot hold exactly."""
    return sum(
        1
        for value in series.dropna()
        if isinstance(value, Decimal) and not float_holds_exactly(value)
    )
