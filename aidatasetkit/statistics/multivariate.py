"""Multivariate summary API (G4-08).

Correlation matrix plus optional VIF summary. Reuses bivariate correlation;
does not invent causation.

A constant column (or one that varies only by floating-point rounding noise)
has no VIF: its R-squared is 0/0. Such a column is omitted from ``vif``, named
in ``limitations`` and flagged with the warning code
``vif_undefined_constant_column:<name>`` (NUM-014).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.arguments import require_label_list
from aidatasetkit.core.exceptions import SchemaError, ValidationError
from aidatasetkit.statistics.bivariate import CorrelationMethod, correlation
from aidatasetkit.statistics.guards import is_effectively_constant

__all__ = ["MultivariateSummary", "multivariate_summary"]

_MAX_COLUMNS = 50
_MAX_ROWS = 20_000
_MIN_UNEXPLAINED = 1e-10


@dataclass(frozen=True, slots=True)
class MultivariateSummary:
    kind: str
    status: str
    columns: tuple[str, ...]
    correlation_method: str
    correlation_matrix: tuple[tuple[float | None, ...], ...]
    vif: tuple[tuple[str, float], ...]
    assumptions: tuple[str, ...]
    limitations: tuple[str, ...]
    n_rows_used: int
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["columns"] = list(self.columns)
        payload["correlation_matrix"] = [list(row) for row in self.correlation_matrix]
        payload["vif"] = [{"column": name, "vif": value} for name, value in self.vif]
        payload["warnings"] = list(self.warnings)
        return payload


def multivariate_summary(
    frame: pd.DataFrame,
    columns: list[str] | tuple[str, ...] | None = None,
    *,
    method: CorrelationMethod = "pearson",
    include_vif: bool = True,
) -> MultivariateSummary:
    if not isinstance(frame, pd.DataFrame):
        raise ValidationError("multivariate_summary requires a DataFrame.")
    names = require_label_list(columns, name="columns") if columns is not None else [
        str(col)
        for col in frame.columns
        if pd.api.types.is_numeric_dtype(frame[col])
    ]
    for name in names:
        if name not in frame.columns:
            raise SchemaError(f"Column {name!r} is not present.")
    assumptions = (
        "Pairwise correlations measure linear/rank association, not causation.",
        "VIF summarises redundancy among numeric predictors; it is not a causal graph.",
    )
    limitations: list[str] = []
    warning_codes: list[str] = []
    if len(names) > _MAX_COLUMNS:
        raise ValidationError(
            f"multivariate_summary refuses more than {_MAX_COLUMNS} columns."
        )
    if not names:
        return MultivariateSummary(
            kind="multivariate_summary",
            status="undefined",
            columns=(),
            correlation_method=method,
            correlation_matrix=(),
            vif=(),
            assumptions=assumptions,
            limitations=("No numeric columns selected.",),
            n_rows_used=0,
        )

    working = frame.loc[:, names]
    if len(working) > _MAX_ROWS:
        idx = np.linspace(0, len(working) - 1, _MAX_ROWS).astype(int)
        working = working.iloc[idx]
        limitations.append(f"Used evenly spaced subset of {_MAX_ROWS} rows.")

    matrix: list[list[float | None]] = []
    for left in names:
        row: list[float | None] = []
        for right in names:
            if left == right:
                row.append(1.0)
                continue
            try:
                row.append(
                    float(
                        correlation(
                            working[left],
                            working[right],
                            method=method,
                            nan_policy="omit",
                        )
                    )
                )
            except Exception:
                row.append(None)
        matrix.append(row)

    vif_pairs: list[tuple[str, float]] = []
    if include_vif and len(names) >= 2:
        numeric = working.apply(pd.to_numeric, errors="coerce")
        for index, name in enumerate(names):
            y = numeric.iloc[:, index].to_numpy(dtype="float64")
            x = numeric.drop(columns=[name]).to_numpy(dtype="float64")
            mask = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
            if mask.sum() < x.shape[1] + 2:
                limitations.append(f"VIF undefined for {name}: insufficient rows.")
                warning_codes.append(f"vif_undefined_insufficient_rows:{name}")
                continue
            y_m = y[mask]
            x_m = x[mask]
            if is_effectively_constant(y_m):
                limitations.append(
                    f"VIF undefined for {name}: constant column (zero variance, "
                    "R-squared is 0/0)."
                )
                warning_codes.append(f"vif_undefined_constant_column:{name}")
                continue
            x_design = np.column_stack([np.ones(x_m.shape[0]), x_m])
            beta, *_ = np.linalg.lstsq(x_design, y_m, rcond=None)
            fitted = x_design @ beta
            ss_res = float(np.sum((y_m - fitted) ** 2))
            ss_tot = float(np.sum((y_m - y_m.mean()) ** 2))
            unexplained = max(ss_res / ss_tot, _MIN_UNEXPLAINED)
            vif_pairs.append((name, float(1.0 / unexplained)))

    return MultivariateSummary(
        kind="multivariate_summary",
        status="ok",
        columns=tuple(names),
        correlation_method=method,
        correlation_matrix=tuple(tuple(row) for row in matrix),
        vif=tuple(vif_pairs),
        assumptions=assumptions,
        limitations=tuple(limitations),
        n_rows_used=int(len(working)),
        warnings=tuple(warning_codes),
    )
