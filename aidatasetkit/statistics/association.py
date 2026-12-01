"""Categorical association measures (G4-07).

Contingency tables, chi-square tests of independence, and Cramér's V.
Results never claim causation. Insufficient samples yield ``status=undefined``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from aidatasetkit.core.exceptions import SchemaError, ValidationError

__all__ = [
    "CategoricalAssociationResult",
    "contingency_table",
    "chi_square_independence",
    "cramers_v",
    "categorical_association",
]

_MIN_CELLS = 1
_MAX_CATEGORIES = 200


@dataclass(frozen=True, slots=True)
class CategoricalAssociationResult:
    kind: str
    status: str
    contingency: tuple[tuple[Any, ...], ...]
    row_labels: tuple[Any, ...]
    column_labels: tuple[Any, ...]
    chi2: float | None
    degrees_of_freedom: int | None
    p_value: float | None
    cramers_v: float | None
    assumptions: tuple[str, ...]
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["contingency"] = [list(row) for row in self.contingency]
        payload["row_labels"] = list(self.row_labels)
        payload["column_labels"] = list(self.column_labels)
        return payload


def contingency_table(
    frame: pd.DataFrame, row: str, column: str
) -> tuple[np.ndarray, tuple[Any, ...], tuple[Any, ...]]:
    if not isinstance(frame, pd.DataFrame):
        raise ValidationError("contingency_table requires a DataFrame.")
    for name in (row, column):
        if name not in frame.columns:
            raise SchemaError(f"Column {name!r} is not present.")
    table = pd.crosstab(frame[row], frame[column], dropna=True)
    if table.shape[0] > _MAX_CATEGORIES or table.shape[1] > _MAX_CATEGORIES:
        raise ValidationError(
            f"Categorical association refuses tables larger than "
            f"{_MAX_CATEGORIES}x{_MAX_CATEGORIES} categories."
        )
    values = table.to_numpy(dtype="float64")
    return values, tuple(table.index.tolist()), tuple(table.columns.tolist())


def chi_square_independence(table: np.ndarray) -> tuple[float, int, float]:
    if table.size == 0 or table.min() < 0:
        raise ValidationError("chi-square requires a non-empty non-negative table.")
    chi2, p_value, dof, _expected = stats.chi2_contingency(table)
    return float(chi2), int(dof), float(p_value)


def cramers_v(table: np.ndarray) -> float:
    chi2, _p, _dof, _expected = stats.chi2_contingency(table)
    n = float(table.sum())
    if n <= 0:
        raise ValidationError("Cramér's V is undefined for an empty table.")
    r, k = table.shape
    denom = n * (min(r - 1, k - 1))
    if denom <= 0:
        raise ValidationError("Cramér's V is undefined for a degenerate table.")
    return float(np.sqrt(chi2 / denom))


def categorical_association(
    frame: pd.DataFrame, row: str, column: str
) -> CategoricalAssociationResult:
    """Compute contingency, chi-square, and Cramér's V with explicit limitations."""
    assumptions = (
        "Observations are treated as independent.",
        "Association is not causation.",
        "p-values are reported only as classical test outputs, not business proof.",
    )
    limitations: list[str] = []
    try:
        table, row_labels, col_labels = contingency_table(frame, row, column)
    except ValidationError as error:
        return CategoricalAssociationResult(
            kind="categorical_association",
            status="undefined",
            contingency=(),
            row_labels=(),
            column_labels=(),
            chi2=None,
            degrees_of_freedom=None,
            p_value=None,
            cramers_v=None,
            assumptions=assumptions,
            limitations=(str(error),),
        )
    if table.size < _MIN_CELLS or table.shape[0] < 2 or table.shape[1] < 2:
        return CategoricalAssociationResult(
            kind="categorical_association",
            status="undefined",
            contingency=tuple(tuple(float(v) for v in row) for row in table.tolist()),
            row_labels=row_labels,
            column_labels=col_labels,
            chi2=None,
            degrees_of_freedom=None,
            p_value=None,
            cramers_v=None,
            assumptions=assumptions,
            limitations=("Need at least a 2x2 contingency table.",),
        )
    if (table < 5).sum() > 0:
        limitations.append(
            "Some expected cell counts may be small; interpret chi-square cautiously."
        )
    chi2, dof, p_value = chi_square_independence(table)
    v = cramers_v(table)
    return CategoricalAssociationResult(
        kind="categorical_association",
        status="ok",
        contingency=tuple(tuple(float(v) for v in row) for row in table.tolist()),
        row_labels=row_labels,
        column_labels=col_labels,
        chi2=chi2,
        degrees_of_freedom=dof,
        p_value=p_value,
        cramers_v=v,
        assumptions=assumptions,
        limitations=tuple(limitations),
    )
