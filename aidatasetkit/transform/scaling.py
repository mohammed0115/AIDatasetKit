"""G3-05 general-purpose table scaling (not model preprocessing).

A column is *constant* when its finite values are identical or differ only by
floating-point rounding noise (``statistics.guards.is_effectively_constant``,
the scale-relative bound scikit-learn uses). Such a column goes to the
``constant`` policy (``error`` by default) instead of being divided by a noise
span, which would turn ``[0.3, 0.1 + 0.2]`` into ``+-1`` (NUM-015). A fitted
constant column records ``"constant": 1.0`` in its stats and transforms to 0.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.arguments import is_option
from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.statistics.guards import is_effectively_constant
from aidatasetkit.transform.output import HandlerOutput
from aidatasetkit.transform.types import SCALE_COLUMNS, TransformOperation, _unique_names

__all__ = [
    "SCALING_HANDLERS",
    "FittedTableScaler",
    "scale_columns_operation",
    "fit_table_scaler",
]

_METHODS = frozenset({"minmax", "standard", "robust"})
_MISSING_POLICIES = frozenset({"keep", "error"})
_CONSTANT_POLICIES = frozenset({"error", "zeros", "skip"})
_INF_POLICIES = frozenset({"error", "null"})


def scale_columns_operation(
    columns: Sequence[str],
    *,
    method: str,
    missing: str = "keep",
    constant: str = "error",
    infinite: str = "error",
) -> TransformOperation:
    """Fit and transform selected numeric columns on one frame.

    For train/test without leakage, use :func:`fit_table_scaler` on training
    rows and :meth:`FittedTableScaler.transform` on holdout rows.
    """
    if not is_option(method, _METHODS, name="method"):
        raise ValidationError(f"method must be one of {sorted(_METHODS)}, got {method!r}.")
    if not is_option(missing, _MISSING_POLICIES, name="missing"):
        raise ValidationError(f"missing must be one of {sorted(_MISSING_POLICIES)}.")
    if not is_option(constant, _CONSTANT_POLICIES, name="constant"):
        raise ValidationError(f"constant must be one of {sorted(_CONSTANT_POLICIES)}.")
    if not is_option(infinite, _INF_POLICIES, name="infinite"):
        raise ValidationError(f"infinite must be one of {sorted(_INF_POLICIES)}.")
    names = _unique_names(columns, field="columns", allow_empty=False)
    return TransformOperation(
        operation_id=SCALE_COLUMNS,
        parameters={
            "columns": names,
            "method": method,
            "missing": missing,
            "constant": constant,
            "infinite": infinite,
        },
    )


@dataclass(frozen=True, slots=True)
class FittedTableScaler:
    """Reusable scaling state fitted on one frame only."""

    method: str
    columns: tuple[str, ...]
    stats: Mapping[str, Mapping[str, float]]
    missing: str
    constant: str
    infinite: str
    skipped_columns: tuple[str, ...] = ()

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(frame, pd.DataFrame):
            raise ValidationError("FittedTableScaler.transform requires a DataFrame.")
        out = frame.copy()
        for column in self.columns:
            if column in self.skipped_columns:
                continue
            if column not in out.columns:
                raise ValidationError(f"scaled column {column!r} is missing.")
            out[column] = _apply_column(
                out[column],
                method=self.method,
                stats=dict(self.stats[column]),
                missing=self.missing,
                infinite=self.infinite,
            )
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "columns": list(self.columns),
            "skipped_columns": list(self.skipped_columns),
            "missing": self.missing,
            "constant": self.constant,
            "infinite": self.infinite,
            "stats": {
                name: {k: float(v) for k, v in mapping.items()}
                for name, mapping in self.stats.items()
            },
        }


def fit_table_scaler(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    method: str,
    missing: str = "keep",
    constant: str = "error",
    infinite: str = "error",
) -> FittedTableScaler:
    """Fit scaling statistics on ``frame`` without transforming it."""
    op = scale_columns_operation(
        columns, method=method, missing=missing, constant=constant, infinite=infinite
    )
    stats, skipped = _fit_stats(frame, op.parameters)
    return FittedTableScaler(
        method=str(op.parameters["method"]),
        columns=tuple(op.parameters["columns"]),
        stats=MappingProxyType(
            {name: MappingProxyType(values) for name, values in stats.items()}
        ),
        missing=str(op.parameters["missing"]),
        constant=str(op.parameters["constant"]),
        infinite=str(op.parameters["infinite"]),
        skipped_columns=tuple(skipped),
    )


def scale_columns(frame: pd.DataFrame, parameters: Mapping[str, Any]) -> HandlerOutput:
    stats, skipped = _fit_stats(frame, parameters)
    out = frame.copy()
    cells = 0
    for column in parameters["columns"]:
        if column in skipped:
            continue
        before = out[column]
        scaled = _apply_column(
            before,
            method=parameters["method"],
            stats=stats[column],
            missing=parameters["missing"],
            infinite=parameters["infinite"],
        )
        cells += int((before.notna() | scaled.notna()).sum())
        out[column] = scaled
    return HandlerOutput(
        frame=out,
        metrics=MappingProxyType(
            {
                "scaled_column_count": int(len(parameters["columns"]) - len(skipped)),
                "skipped_column_count": int(len(skipped)),
                "affected_cell_count": int(cells),
            }
        ),
        warnings=tuple(
            f"scale_columns skipped constant column {name!r}" for name in skipped
        ),
    )


def _fit_stats(
    frame: pd.DataFrame, parameters: Mapping[str, Any]
) -> tuple[dict[str, dict[str, float]], list[str]]:
    columns = list(parameters["columns"])
    method = parameters["method"]
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        raise ValidationError(f"scale_columns references missing column(s): {missing}.")
    stats: dict[str, dict[str, float]] = {}
    skipped: list[str] = []
    for column in columns:
        series = frame[column]
        if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            raise ValidationError(
                f"scale_columns requires a numeric (non-bool) column, got {column!r}."
            )
        values = pd.to_numeric(series, errors="coerce")
        if parameters["infinite"] == "error" and bool(np.isinf(values.to_numpy(dtype=float, na_value=np.nan)).any()):
            raise ValidationError(
                f"scale_columns found infinite values in column {column!r}."
            )
        if parameters["missing"] == "error" and bool(values.isna().any()):
            raise ValidationError(
                f"scale_columns found missing values in column {column!r}."
            )
        finite = values.replace([np.inf, -np.inf], np.nan).dropna()
        if finite.empty:
            raise ValidationError(
                f"scale_columns has no finite values to fit in column {column!r}."
            )
        col_stats = _compute_stats(finite.astype("float64"), method=method)
        span = _scale_span(col_stats, method=method)
        noise_only = is_effectively_constant(finite.to_numpy(dtype=np.float64))
        if span == 0.0 or not np.isfinite(span) or noise_only:
            policy = parameters["constant"]
            if policy == "error":
                raise ValidationError(
                    f"scale_columns refuses constant/zero-span column {column!r}."
                )
            if policy == "skip":
                skipped.append(column)
                continue
            # zeros: still record stats; apply will emit zeros for finite inputs
            col_stats["constant"] = 1.0
        stats[column] = col_stats
    return stats, skipped


def _compute_stats(finite: pd.Series, *, method: str) -> dict[str, float]:
    arr = finite.to_numpy(dtype=np.float64)
    if method == "minmax":
        return {"min": float(np.min(arr)), "max": float(np.max(arr))}
    if method == "standard":
        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=0))
        return {"mean": mean, "std": std}
    # robust
    q1 = float(np.quantile(arr, 0.25))
    q3 = float(np.quantile(arr, 0.75))
    median = float(np.median(arr))
    return {"median": median, "q1": q1, "q3": q3}


def _scale_span(stats: Mapping[str, float], *, method: str) -> float:
    if method == "minmax":
        return float(stats["max"] - stats["min"])
    if method == "standard":
        return float(stats["std"])
    return float(stats["q3"] - stats["q1"])


def _apply_column(
    series: pd.Series,
    *,
    method: str,
    stats: Mapping[str, float],
    missing: str,
    infinite: str,
) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").astype("float64")
    if infinite == "null":
        values = values.mask(np.isinf(values.to_numpy(dtype=float, na_value=np.nan)))
    elif bool(np.isinf(values.to_numpy(dtype=float, na_value=np.nan)).any()):
        raise ValidationError("scale_columns encountered infinite values at transform.")
    if missing == "error" and bool(values.isna().any()):
        raise ValidationError("scale_columns encountered missing values at transform.")

    out = values.copy()
    mask = values.notna()
    if stats.get("constant", 0.0):
        out.loc[mask] = 0.0
    elif method == "minmax":
        span = stats["max"] - stats["min"]
        if span == 0.0:
            out.loc[mask] = 0.0
        else:
            out.loc[mask] = (values.loc[mask] - stats["min"]) / span
    elif method == "standard":
        std = stats["std"]
        if std == 0.0:
            out.loc[mask] = 0.0
        else:
            out.loc[mask] = (values.loc[mask] - stats["mean"]) / std
    else:
        iqr = stats["q3"] - stats["q1"]
        if iqr == 0.0:
            out.loc[mask] = 0.0
        else:
            out.loc[mask] = (values.loc[mask] - stats["median"]) / iqr
    return out.astype("float64")


SCALING_HANDLERS = {SCALE_COLUMNS: scale_columns}
