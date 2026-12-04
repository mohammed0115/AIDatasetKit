"""Categorical association measures (G4-07).

Contingency tables, chi-square tests of independence, and Cramér's V.
Results never claim causation. Insufficient samples yield ``status=undefined``.

Conventions (NUM-001), recorded in every result's ``assumptions``:

* Cramér's V is always computed from the **uncorrected** Pearson chi-square,
  ``V = sqrt(chi2 / (n * min(r - 1, k - 1)))``, as in
  ``scipy.stats.contingency.association(method="cramer")``. A perfect 2x2
  association is therefore exactly 1.0.
* The reported chi-square statistic and p-value apply the Yates continuity
  correction on a 2x2 table (one degree of freedom) by default, the convention
  of ``scipy.stats.chi2_contingency`` and R ``chisq.test``. Pass
  ``correction=False`` for the uncorrected Pearson test. Tables with more than
  one degree of freedom are never corrected.

The small-sample warning (``small_expected_counts``) tests the *expected*
counts under independence, not the observed ones (NUM-019). Rows whose row or
column category is missing are excluded from the table and counted in
``n_excluded_missing``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats.contingency import expected_freq

from aidatasetkit.core.arguments import require_label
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
    n_used: int | None = None
    n_excluded_missing: int | None = None
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["contingency"] = [list(row) for row in self.contingency]
        payload["row_labels"] = list(self.row_labels)
        payload["column_labels"] = list(self.column_labels)
        payload["warnings"] = list(self.warnings)
        return payload


def contingency_table(
    frame: pd.DataFrame, row: str, column: str
) -> tuple[np.ndarray, tuple[Any, ...], tuple[Any, ...]]:
    if not isinstance(frame, pd.DataFrame):
        raise ValidationError("contingency_table requires a DataFrame.")
    for name in (row, column):
        require_label(name, name="row/column")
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


def _validated_table(table: Any, operation: str) -> np.ndarray:
    values = np.asarray(table, dtype="float64")
    if values.ndim != 2 or values.size == 0:
        raise ValidationError(f"{operation} requires a non-empty two-dimensional table.")
    if not np.all(np.isfinite(values)) or values.min() < 0:
        raise ValidationError(f"{operation} requires finite non-negative counts.")
    if np.any(values.sum(axis=0) == 0) or np.any(values.sum(axis=1) == 0):
        raise ValidationError(
            f"{operation} is undefined for a table with an empty row or column "
            "(an expected count is zero)."
        )
    return values


def chi_square_independence(
    table: np.ndarray, *, correction: bool = True
) -> tuple[float, int, float]:
    """Pearson chi-square test of independence.

    Args:
        table: Contingency table of non-negative counts.
        correction: Apply the Yates continuity correction when the table has
            one degree of freedom (a 2x2 table). Defaults to ``True``, the
            convention of :func:`scipy.stats.chi2_contingency`. It has no
            effect on larger tables.

    Returns:
        ``(chi2, degrees_of_freedom, p_value)``.
    """
    values = _validated_table(table, "chi-square")
    chi2, p_value, dof, _expected = stats.chi2_contingency(values, correction=correction)
    return float(chi2), int(dof), float(p_value)


def cramers_v(table: np.ndarray) -> float:
    """Cramér's V from the uncorrected Pearson chi-square (no continuity correction).

    Equals ``scipy.stats.contingency.association(table, method="cramer")``;
    a perfect 2x2 association is 1.0.
    """
    values = _validated_table(table, "Cramér's V")
    r, k = values.shape
    if min(r - 1, k - 1) <= 0:
        raise ValidationError("Cramér's V is undefined for a degenerate table.")
    chi2 = float(stats.chi2_contingency(values, correction=False)[0])
    n = float(values.sum())
    return float(np.sqrt(chi2 / (n * min(r - 1, k - 1))))


def categorical_association(
    frame: pd.DataFrame, row: str, column: str, *, correction: bool = True
) -> CategoricalAssociationResult:
    """Compute contingency, chi-square, and Cramér's V with explicit limitations.

    ``correction`` controls the Yates continuity correction of the reported
    chi-square and p-value on a 2x2 table; Cramér's V is never corrected. The
    convention actually applied is recorded in ``assumptions``.
    """
    assumptions: tuple[str, ...] = (
        "Observations are treated as independent.",
        "Association is not causation.",
        "p-values are reported only as classical test outputs, not business proof.",
        "cramers_v_uncorrected_pearson_chi2: Cramér's V uses the Pearson "
        "chi-square without continuity correction.",
    )
    limitations: list[str] = []
    warnings: list[str] = []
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
            warnings=("contingency_table_refused",),
        )
    n_used = int(table.sum())
    n_excluded = int(len(frame)) - n_used
    if n_excluded:
        warnings.append(f"rows_with_missing_category_excluded:{n_excluded}")
        limitations.append(
            f"{n_excluded} row(s) with a missing {row!r} or {column!r} category were "
            "excluded from the contingency table."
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
            limitations=(*limitations, "Need at least a 2x2 contingency table."),
            n_used=n_used,
            n_excluded_missing=n_excluded,
            warnings=(*warnings, "insufficient_categories"),
        )
    min_expected = float(expected_freq(table).min())
    if min_expected < 5:
        warnings.append("small_expected_counts")
        limitations.append(
            f"The smallest expected cell count is {min_expected:.4g} (< 5); the "
            "chi-square approximation may be unreliable."
        )
    chi2, dof, p_value = chi_square_independence(table, correction=correction)
    v = cramers_v(table)
    if dof == 1:
        assumptions = assumptions + (
            (
                "yates_continuity_correction_applied: the chi-square statistic and "
                "p-value of this 2x2 table use the Yates continuity correction.",
            )
            if correction
            else (
                "no_continuity_correction: the chi-square statistic and p-value are "
                "the uncorrected Pearson test.",
            )
        )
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
        n_used=n_used,
        n_excluded_missing=n_excluded,
        warnings=tuple(warnings),
    )
