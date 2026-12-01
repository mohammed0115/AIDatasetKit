"""Numeric segment A vs B comparison (G5-11).

Completes the PARTIAL visualization-only capability with deterministic numeric
segment metrics. Does not promote G6 segmentation APIs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import pandas as pd

from aidatasetkit.core.exceptions import (
    SchemaError,
    TrendsResourceLimitError,
    ValidationError,
)
from aidatasetkit.evidence.fingerprint import dataset_fingerprint
from aidatasetkit.statistics import StatisticsEngine
from aidatasetkit.trends.compare import absolute_change, percentage_change
from aidatasetkit.trends.types import TemporalLimits

__all__ = [
    "COMPARE_SEGMENTS",
    "SegmentComparisonResult",
    "compare_segments",
]

COMPARE_SEGMENTS = "compare_segments"


def _empty_metrics() -> Mapping[str, int]:
    return MappingProxyType({})


@dataclass(frozen=True, slots=True)
class SegmentComparisonResult:
    frame: pd.DataFrame
    operation_id: str
    parameters: Mapping[str, Any]
    input_fingerprint: str
    output_fingerprint: str
    warnings: tuple[str, ...] = ()
    metrics: Mapping[str, int] = field(default_factory=_empty_metrics)
    assumptions: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "parameters": dict(self.parameters),
            "input_fingerprint": self.input_fingerprint,
            "output_fingerprint": self.output_fingerprint,
            "warnings": list(self.warnings),
            "metrics": dict(self.metrics),
            "assumptions": list(self.assumptions),
            "kind": "calculated_statistic",
        }


def compare_segments(
    frame: pd.DataFrame,
    *,
    segment_column: str,
    segment_a: Any,
    segment_b: Any,
    value_columns: Sequence[str],
    statistic: str = "mean",
    weighted: bool = False,
    weight_column: str | None = None,
    limits: TemporalLimits | None = None,
) -> SegmentComparisonResult:
    """Compare numeric metrics between two explicit segment values (G5-11).

    ``weighted=True`` requires ``weight_column`` and computes weighted means only
    (``statistic`` must be ``mean``). Unweighted is the default.
    Visualization preparation alone is not sufficient for this capability.
    """
    if not isinstance(frame, pd.DataFrame):
        raise ValidationError("compare_segments requires a pandas DataFrame.")
    if statistic not in {"mean", "sum", "count"}:
        raise ValueError("statistic must be one of mean/sum/count.")
    if weighted:
        if weight_column is None:
            raise ValueError("weighted=True requires weight_column.")
        if statistic != "mean":
            raise ValueError("weighted comparison supports statistic='mean' only.")
    if segment_a == segment_b:
        raise ValueError("segment_a and segment_b must differ.")
    if not value_columns:
        raise ValueError("value_columns must not be empty.")

    policy = limits if limits is not None else TemporalLimits()
    _enforce(frame, policy)
    needed = [segment_column, *value_columns]
    if weight_column is not None:
        needed.append(weight_column)
    missing = [c for c in needed if c not in frame.columns]
    if missing:
        raise SchemaError(f"Missing required columns: {missing}.")

    input_fp = dataset_fingerprint(frame)
    warnings: list[str] = []
    a_mask = frame[segment_column] == segment_a
    b_mask = frame[segment_column] == segment_b
    seg_a = frame.loc[a_mask]
    seg_b = frame.loc[b_mask]
    if seg_a.empty:
        warnings.append("segment_a_missing")
    if seg_b.empty:
        warnings.append("segment_b_missing")

    rows: list[dict[str, Any]] = []
    # Population sizes (observed facts)
    size_pair = absolute_change(float(len(seg_a)), float(len(seg_b)))
    rows.append(
        {
            "metric": "__segment_size__",
            "statistic": "count",
            "segment_a": segment_a,
            "segment_b": segment_b,
            "a_value": float(len(seg_a)),
            "b_value": float(len(seg_b)),
            "absolute_change": size_pair.absolute_change,
            "percentage_change": percentage_change(
                float(len(seg_a)) if len(seg_a) else None,
                float(len(seg_b)) if len(seg_b) else None,
            ).percentage_change,
            "absolute_status": size_pair.absolute_status,
            "percentage_status": percentage_change(
                float(len(seg_a)) if len(seg_a) else None,
                float(len(seg_b)) if len(seg_b) else None,
            ).percentage_status,
            "weighted": False,
            "kind": "observed_fact",
        }
    )

    for col in value_columns:
        a_val = _segment_stat(
            seg_a, col, statistic=statistic, weighted=weighted, weight_column=weight_column
        )
        b_val = _segment_stat(
            seg_b, col, statistic=statistic, weighted=weighted, weight_column=weight_column
        )
        pair = percentage_change(a_val, b_val)
        abs_pair = absolute_change(a_val, b_val)
        rows.append(
            {
                "metric": col,
                "statistic": statistic,
                "segment_a": segment_a,
                "segment_b": segment_b,
                "a_value": a_val,
                "b_value": b_val,
                "absolute_change": abs_pair.absolute_change,
                "percentage_change": pair.percentage_change,
                "absolute_status": abs_pair.absolute_status,
                "percentage_status": pair.percentage_status,
                "weighted": bool(weighted),
                "kind": "calculated_statistic",
            }
        )

    out = pd.DataFrame(rows)
    return SegmentComparisonResult(
        frame=out,
        operation_id=COMPARE_SEGMENTS,
        parameters=MappingProxyType(
            {
                "segment_column": segment_column,
                "segment_a": _jsonable(segment_a),
                "segment_b": _jsonable(segment_b),
                "value_columns": list(value_columns),
                "statistic": statistic,
                "weighted": bool(weighted),
                "weight_column": weight_column,
            }
        ),
        input_fingerprint=input_fp,
        output_fingerprint=dataset_fingerprint(out),
        warnings=tuple(warnings),
        metrics=MappingProxyType(
            {
                "input_rows": int(len(frame)),
                "segment_a_rows": int(len(seg_a)),
                "segment_b_rows": int(len(seg_b)),
                "metric_rows": int(len(out)),
            }
        ),
        assumptions=(
            "numeric_segment_comparison_not_viz_only",
            "not_g6_segmentation_engine",
            "explicit_segment_values",
            "descriptive_not_causal",
            "missing_never_zero_coerced",
        ),
    )


def _segment_stat(
    segment: pd.DataFrame,
    column: str,
    *,
    statistic: str,
    weighted: bool,
    weight_column: str | None,
) -> float | None:
    if segment.empty:
        return None
    values = pd.to_numeric(segment[column], errors="coerce")
    if statistic == "count":
        return float(values.notna().sum())
    if weighted:
        weights = pd.to_numeric(segment[weight_column], errors="coerce")
        mask = values.notna() & weights.notna() & (weights > 0)
        if not mask.any():
            return None
        v = values.loc[mask].to_numpy(dtype=float)
        w = weights.loc[mask].to_numpy(dtype=float)
        return float((v * w).sum() / w.sum())
    clean = values.dropna()
    clean = clean[clean.apply(lambda x: float("-inf") < float(x) < float("inf"))]
    if clean.empty:
        return None
    if statistic == "sum":
        return float(clean.sum())
    return float(StatisticsEngine(clean.to_numpy(dtype=float), nan_policy="omit").mean())


def _jsonable(value: Any) -> Any:
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return str(value)
    return value


def _enforce(frame: pd.DataFrame, limits: TemporalLimits) -> None:
    rows = int(len(frame))
    cols = int(frame.shape[1])
    cells = rows * cols
    if limits.max_rows is not None and rows > limits.max_rows:
        raise TrendsResourceLimitError(
            f"Frame exceeds max_rows ({rows} > {limits.max_rows}).",
            limit_name="max_rows",
            configured_limit=limits.max_rows,
            observed_value=rows,
        )
    if limits.max_columns is not None and cols > limits.max_columns:
        raise TrendsResourceLimitError(
            f"Frame exceeds max_columns ({cols} > {limits.max_columns}).",
            limit_name="max_columns",
            configured_limit=limits.max_columns,
            observed_value=cols,
        )
    if limits.max_cells is not None and cells > limits.max_cells:
        raise TrendsResourceLimitError(
            f"Frame exceeds max_cells ({cells} > {limits.max_cells}).",
            limit_name="max_cells",
            configured_limit=limits.max_cells,
            observed_value=cells,
        )
