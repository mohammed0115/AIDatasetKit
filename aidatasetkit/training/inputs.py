"""What the training frame's feature columns looked like (Gen II, W4 signature source).

A saved model has to say what input it expects: each column's dtype, whether it
was ever missing, the numeric range it was trained on and the categories it
saw. Those facts exist only while the training frame does, so
:class:`~aidatasetkit.training.ModelTrainer` records them here at fit time and
:mod:`aidatasetkit.lifecycle` turns them into a model signature later.

What is recorded is a *description*, never a row: per column the pandas dtype,
the missing count, the minimum and maximum of a numeric column, and the
distinct values of a categorical column when there are at most
:data:`MAX_LISTED_CATEGORIES` of them (above that only the count is kept, so an
identifier-like column is not copied into a model file). Categories are
compared as text, the way :class:`~aidatasetkit.preprocessing.transformers.CategoricalCaster`
reads them.
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["InputColumn", "MAX_LISTED_CATEGORIES", "describe_inputs"]

#: Above this many distinct values a categorical column's categories are not
#: listed, only counted: a long list is usually an identifier or free text, and
#: copying it into a model file would copy training data.
MAX_LISTED_CATEGORIES = 200

#: The roles the preprocessing plan gives a column, as one word.
_NUMERIC = "numeric"
_CATEGORICAL = "categorical"
_UNUSED = "unused"


@dataclass(frozen=True, slots=True)
class InputColumn:
    """One feature column of the training frame, described without its rows.

    Attributes:
        name: The column label as it appeared in the training frame.
        dtype: ``str`` of the pandas dtype (``"float64"``, ``"object"``, ...).
        kind: ``"numeric"`` or ``"categorical"`` when the fitted preprocessor
            consumes the column, ``"unused"`` when the plan excluded it or held
            it for review.
        missing: How many training rows had no value.
        minimum, maximum: Range of a numeric column's present values (read
            with ``pandas.to_numeric``), ``None`` otherwise or when none parse.
        categories: The distinct present values of a categorical column, as
            text and sorted, or ``None`` when there are more than
            :data:`MAX_LISTED_CATEGORIES` or the column is not categorical.
        category_count: How many distinct present values a categorical column
            had, ``None`` otherwise.
    """

    name: Hashable
    dtype: str
    kind: str
    missing: int
    minimum: float | None = None
    maximum: float | None = None
    categories: tuple[str, ...] | None = None
    category_count: int | None = None


def describe_inputs(features: pd.DataFrame, plan: Any) -> tuple[InputColumn, ...]:
    """Describe every column of ``features`` with the role ``plan`` gave it.

    Args:
        features: The training frame without the target. Read, never modified.
        plan: The :class:`~aidatasetkit.preprocessing.types.PreprocessingPlan`
            the preprocessor executes.
    """
    numeric = set(plan.numeric_features)
    categorical = (
        set(plan.nominal_features) | set(plan.binary_features) | set(plan.ordinal_features)
    )
    return tuple(
        _describe(column, features[column], numeric, categorical)
        for column in features.columns
    )


def _describe(
    column: Hashable, series: pd.Series, numeric: set[Any], categorical: set[Any]
) -> InputColumn:
    missing = int(series.isna().sum())
    dtype = str(series.dtype)
    if column in numeric:
        values = pd.to_numeric(series, errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
        finite = values[np.isfinite(values)]
        if not finite.size:
            return InputColumn(column, dtype, _NUMERIC, missing)
        return InputColumn(
            column, dtype, _NUMERIC, missing,
            minimum=float(finite.min()), maximum=float(finite.max()),
        )
    if column in categorical:
        present = sorted({str(value) for value in series.dropna().unique()})
        listed = tuple(present) if len(present) <= MAX_LISTED_CATEGORIES else None
        return InputColumn(
            column, dtype, _CATEGORICAL, missing,
            categories=listed, category_count=len(present),
        )
    return InputColumn(column, dtype, _UNUSED, missing)
