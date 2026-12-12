"""The numeric matrix behind decompositions and anomaly scores (Gen II W13).

One preparation shared by :mod:`aidatasetkit.decomposition` and
:mod:`aidatasetkit.anomaly`: the numeric (non-boolean) columns of a frame, or
the ones named; ``+inf``/``-inf`` read as missing (Gate 8 W13, D3); columns
with no value or a single value left out; gaps filled with the column median; then, by default, standardised. The learned medians,
means and scales are kept, so new rows are prepared exactly as the fitted ones.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from aidatasetkit.core.exceptions import ValidationError

__all__ = ["NumericPreparation", "numeric_matrix"]


@dataclass(frozen=True, slots=True)
class NumericPreparation:
    """Median fill and standardisation learned on the rows given.

    Attributes:
        columns: The columns used, in matrix order.
        medians, means, scales: Learned per column.
        scale: Whether :meth:`apply` standardises.
        non_finite_columns: Columns that held ``+inf``/``-inf`` in the fitted
            rows; those values were treated as missing.
    """

    columns: tuple[Hashable, ...]
    medians: np.ndarray
    means: np.ndarray
    scales: np.ndarray
    scale: bool
    non_finite_columns: tuple[str, ...] = ()

    def apply(self, frame: pd.DataFrame) -> np.ndarray:
        """Prepare ``frame``'s rows with the learned statistics."""
        missing = [c for c in self.columns if c not in frame.columns]
        if missing:
            raise ValidationError(f"Columns missing from the frame: {missing}.")
        values = frame.loc[:, list(self.columns)].to_numpy(dtype="float64", copy=True)
        gaps = ~np.isfinite(values)
        if gaps.any():
            values[gaps] = np.take(self.medians, np.nonzero(gaps)[1])
        if self.scale:
            values = (values - self.means) / self.scales
        return values


def numeric_matrix(
    frame: pd.DataFrame, columns: Sequence[Hashable] | None, scale: bool
) -> tuple[NumericPreparation, np.ndarray, list[str]]:
    """Prepare ``frame``: returns the preparation, the matrix and the skipped columns.

    Raises:
        ValidationError: For an empty frame, a named column that is missing or
            not numeric, or fewer than two usable columns.
    """
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValidationError("This analysis needs a non-empty DataFrame.")
    chosen: list[Hashable]
    if columns is None:
        chosen = [
            c for c in frame.columns
            if pd.api.types.is_numeric_dtype(frame[c]) and not pd.api.types.is_bool_dtype(frame[c])
        ]
    else:
        chosen = list(columns)
        bad = [c for c in chosen if c not in frame.columns
               or not pd.api.types.is_numeric_dtype(frame[c])]
        if bad:
            raise ValidationError(f"These columns are missing or not numeric: {bad}.")
    finite = frame.loc[:, chosen].astype("float64").replace([np.inf, -np.inf], np.nan)
    non_finite = tuple(
        str(c) for c in chosen
        if bool(np.isinf(frame[c].to_numpy(dtype="float64", na_value=np.nan)).any())
    )
    usable = [c for c in chosen if finite[c].notna().any() and finite[c].nunique() > 1]
    skipped = [str(c) for c in frame.columns if c not in usable]
    if len(usable) < 2:
        raise ValidationError(
            "This analysis needs at least two numeric, non-constant columns; found "
            f"{[str(c) for c in usable]}. Convert numbers stored as text first."
        )
    values = finite.loc[:, usable].to_numpy(dtype="float64", copy=True)
    medians = np.nanmedian(values, axis=0)
    gaps = np.isnan(values)
    if gaps.any():
        values[gaps] = np.take(medians, np.nonzero(gaps)[1])
    means = values.mean(axis=0)
    scales = values.std(axis=0)
    scales[scales == 0] = 1.0
    prep = NumericPreparation(tuple(usable), medians, means, scales, scale, non_finite)
    if scale:
        values = (values - means) / scales
    return prep, values, skipped
