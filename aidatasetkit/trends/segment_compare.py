"""Numeric segment A vs B comparison (G5-11).

Completes the PARTIAL visualization-only capability with deterministic numeric
segment metrics. Does not promote G6 segmentation APIs.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.exceptions import (
    SchemaError,
    TrendsResourceLimitError,
    ValidationError,
    ValidationTypeError,
)
from aidatasetkit.core.arguments import (
    is_option,
    require_label,
    require_label_list,
)
from aidatasetkit.core.fingerprint import dataset_fingerprint
from aidatasetkit.core.limits import KitLimits, resolve_limits
from aidatasetkit.statistics import StatisticsEngine
from aidatasetkit.statistics.guards import to_numeric_strict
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
        """The comparison's evidence: parameters, fingerprints, warnings, counts.

        The compared values themselves (``a_value``, ``b_value``, the changes)
        live in :attr:`frame` and are not repeated here, because ``to_dict`` is
        what a context or artifact serialises by default and the frame can hold
        segment labels. ``values_location`` says so explicitly (DEF-G12-003): to
        give an AI context the numbers, pass
        ``aidatasetkit.evidence.result_payload(result)``, which exports the
        table under the default-deny privacy policy.
        """
        return {
            "values_location": "frame; export with evidence.result_payload()",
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
    limits: TemporalLimits | KitLimits | None = None,
) -> SegmentComparisonResult:
    """Compare numeric metrics between two explicit segment values (G5-11).

    ``weighted=True`` requires ``weight_column`` and computes weighted means only
    (``statistic`` must be ``mean``). Unweighted is the default.
    Visualization preparation alone is not sufficient for this capability.

    Values are never coerced from text: a non-numeric value column or weight
    column raises :class:`ValidationError` (NEW-NUMOTHER-002). Missing values
    are excluded. An infinite value (or weight) makes that segment's statistic
    undefined (``None``, so the change statuses are not ``valid``) and adds the
    warning ``non_finite_values:<column>:<a|b>=<n>``. Rows whose weight is zero
    or negative, or missing, are excluded from a weighted mean and counted in
    ``non_positive_weights_excluded:<column>:<a|b>=<n>`` /
    ``missing_weights_excluded:<column>:<a|b>=<n>`` (NUM-021).
    """
    if not isinstance(frame, pd.DataFrame):
        raise ValidationError("compare_segments requires a pandas DataFrame.")
    require_label(segment_column, name="segment_column")
    for name, segment in (("segment_a", segment_a), ("segment_b", segment_b)):
        if not pd.api.types.is_scalar(segment):
            raise ValidationTypeError(
                f"{name} must be a single segment value (a scalar), "
                f"got {type(segment).__name__}."
            )
    value_columns = require_label_list(value_columns, name="value_columns")
    if weight_column is not None:
        require_label(weight_column, name="weight_column")
    limits = resolve_limits(limits, TemporalLimits)
    if not is_option(statistic, ("mean", "sum", "count"), name="statistic"):
        raise ValidationError("statistic must be one of mean/sum/count.")
    if weighted:
        if weight_column is None:
            raise ValidationError("weighted=True requires weight_column.")
        if statistic != "mean":
            raise ValidationError("weighted comparison supports statistic='mean' only.")
    if segment_a == segment_b:
        raise ValidationError("segment_a and segment_b must differ.")
    if not value_columns:
        raise ValidationError("value_columns must not be empty.")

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
            seg_a, col, statistic=statistic, weighted=weighted,
            weight_column=weight_column, side="a", warnings=warnings,
        )
        b_val = _segment_stat(
            seg_b, col, statistic=statistic, weighted=weighted,
            weight_column=weight_column, side="b", warnings=warnings,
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
    side: str,
    warnings: list[str],
) -> float | None:
    if segment.empty:
        return None
    values = to_numeric_strict(segment[column], f"Column {column!r}")
    if statistic == "count":
        return float(values.notna().sum())
    non_finite = int(np.isinf(values.to_numpy(dtype=float)).sum())
    weights: pd.Series | None = None
    if weighted and weight_column is not None:
        weights = to_numeric_strict(segment[weight_column], f"Weight column {weight_column!r}")
        non_finite += int(np.isinf(weights.to_numpy(dtype=float)).sum())
    if non_finite:
        warnings.append(f"non_finite_values:{column}:{side}={non_finite}")
        return None
    if weights is not None:
        missing_weights = int((values.notna() & weights.isna()).sum())
        non_positive = int((weights <= 0).sum())
        if missing_weights:
            warnings.append(f"missing_weights_excluded:{column}:{side}={missing_weights}")
        if non_positive:
            warnings.append(f"non_positive_weights_excluded:{column}:{side}={non_positive}")
        mask = values.notna() & weights.notna() & (weights > 0)
        if not mask.any():
            return None
        v = values.loc[mask].to_numpy(dtype=float)
        w = weights.loc[mask].to_numpy(dtype=float)
        with np.errstate(over="ignore", invalid="ignore"):
            result = float((v * w).sum() / w.sum())
        if not math.isfinite(result):
            warnings.append(f"non_finite_result:{column}:{side}")
            return None
        return result
    clean = values.dropna()
    if clean.empty:
        return None
    if statistic == "sum":
        total = float(clean.sum())
        if not math.isfinite(total):
            warnings.append(f"non_finite_result:{column}:{side}")
            return None
        return total
    mean = float(StatisticsEngine(clean.to_numpy(dtype=float), nan_policy="omit").mean())
    if not math.isfinite(mean):
        warnings.append(f"non_finite_result:{column}:{side}")
        return None
    return mean


def _jsonable(value: Any) -> Any:
    """Unwrap any scalar exposing ``.item()``, falling back to ``str``.

    Deliberately not the same helper as ``transform.types._jsonable`` or
    ``trends.forecast._jsonable`` (ARCH-005, R4-C). Non-finite floats pass
    through unchanged.
    """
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
