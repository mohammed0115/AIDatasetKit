"""G6 segmentation, binning, profiling, scoring, and weighted metrics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from aidatasetkit.core.exceptions import SchemaError, ValidationError
from aidatasetkit.profiling.profiler import DataProfiler
from aidatasetkit.statistics.engine import StatisticsEngine
from aidatasetkit.trends.segment_compare import SegmentComparisonResult, compare_segments
from aidatasetkit.transform.scaling import FittedTableScaler, fit_table_scaler

__all__ = [
    "CompositeMetricSpec",
    "SegmentAssignment",
    "SegmentProfile",
    "WeightedMetricResult",
    "assign_categorical_segments",
    "assign_numeric_bins",
    "assign_rule_segments",
    "compare_assigned_segments",
    "composite_metric",
    "deterministic_score",
    "percentile_ranks",
    "profile_segments",
    "scale_frame",
    "weighted_metric",
]

_MAX_SEGMENTS = 500
_MAX_BINS = 100


@dataclass(frozen=True, slots=True)
class SegmentAssignment:
    kind: str
    status: str
    segment_column: str
    frame: pd.DataFrame
    segment_sizes: Mapping[str, int]
    assumptions: tuple[str, ...]
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "status": self.status,
            "segment_column": self.segment_column,
            "segment_sizes": dict(self.segment_sizes),
            "assumptions": list(self.assumptions),
            "limitations": list(self.limitations),
            "row_count": int(len(self.frame)),
        }


@dataclass(frozen=True, slots=True)
class SegmentProfile:
    kind: str
    status: str
    segment: str
    row_count: int
    metrics: Mapping[str, Any]
    assumptions: tuple[str, ...]
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "status": self.status,
            "segment": self.segment,
            "row_count": self.row_count,
            "metrics": dict(self.metrics),
            "assumptions": list(self.assumptions),
            "limitations": list(self.limitations),
        }


@dataclass(frozen=True, slots=True)
class WeightedMetricResult:
    kind: str
    status: str
    metric: str
    value: float | None
    n: int
    assumptions: tuple[str, ...]
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "status": self.status,
            "metric": self.metric,
            "value": self.value,
            "n": self.n,
            "assumptions": list(self.assumptions),
            "limitations": list(self.limitations),
        }


@dataclass(frozen=True, slots=True)
class CompositeMetricSpec:
    name: str
    components: Mapping[str, float]
    reduce: Literal["weighted_sum", "weighted_mean"] = "weighted_sum"


def assign_categorical_segments(
    frame: pd.DataFrame,
    column: str,
    *,
    segment_column: str = "segment",
) -> SegmentAssignment:
    """G6-01: group rows by an existing categorical column."""
    _require_frame(frame)
    _require_column(frame, column)
    if segment_column in frame.columns and segment_column != column:
        raise ValidationError(
            f"segment_column {segment_column!r} already exists on the frame."
        )
    out = frame.copy()
    labels = out[column].astype("string").fillna("<missing>")
    out[segment_column] = labels
    sizes = {str(k): int(v) for k, v in labels.value_counts(dropna=False).items()}
    if len(sizes) > _MAX_SEGMENTS:
        raise ValidationError(
            f"Categorical segmentation refuses more than {_MAX_SEGMENTS} segments."
        )
    return SegmentAssignment(
        kind="segment_assignment",
        status="ok",
        segment_column=segment_column,
        frame=out,
        segment_sizes=sizes,
        assumptions=("Segment labels are the observed category values.",),
        limitations=(),
    )


def assign_numeric_bins(
    frame: pd.DataFrame,
    column: str,
    *,
    bins: int | Sequence[float] = 5,
    labels: Sequence[str] | None = None,
    segment_column: str = "segment",
) -> SegmentAssignment:
    """G6-02: deterministic numeric binning API."""
    _require_frame(frame)
    _require_column(frame, column)
    out = frame.copy()
    series = pd.to_numeric(out[column], errors="coerce")
    if isinstance(bins, int):
        if bins < 1 or bins > _MAX_BINS:
            raise ValidationError(f"bins must be in 1..{_MAX_BINS}.")
        categorized = pd.cut(series, bins=bins, labels=labels, include_lowest=True)
    else:
        edges = list(bins)
        if len(edges) < 2 or len(edges) - 1 > _MAX_BINS:
            raise ValidationError("bins edges must define between 1 and 100 intervals.")
        categorized = pd.cut(series, bins=edges, labels=labels, include_lowest=True)
    out[segment_column] = categorized.astype("string").fillna("<empty>")
    sizes = {
        str(k): int(v)
        for k, v in out[segment_column].value_counts(dropna=False).items()
    }
    return SegmentAssignment(
        kind="segment_assignment",
        status="ok",
        segment_column=segment_column,
        frame=out,
        segment_sizes=sizes,
        assumptions=("Bin edges are deterministic for the supplied bins argument.",),
        limitations=("Rows with non-numeric values are assigned <empty>.",),
    )


def assign_rule_segments(
    frame: pd.DataFrame,
    rules: Sequence[Mapping[str, Any]],
    *,
    segment_column: str = "segment",
    default_segment: str = "other",
) -> SegmentAssignment:
    """G6-03: first-match rule-based segmentation.

    Each rule is ``{"name": str, "column": str, "op": op, "value": ...}`` where
    ``op`` is one of ``eq, ne, lt, le, gt, ge, in, not_in``.
    """
    _require_frame(frame)
    if not rules:
        raise ValidationError("rules must be a non-empty sequence.")
    out = frame.copy()
    assigned = pd.Series(default_segment, index=out.index, dtype="string")
    remaining = pd.Series(True, index=out.index)
    for index, rule in enumerate(rules):
        name = str(rule.get("name") or f"rule_{index}")
        column = rule.get("column")
        op = rule.get("op")
        value = rule.get("value")
        if column is None or op is None:
            raise ValidationError(f"rules[{index}] requires column and op.")
        _require_column(frame, str(column))
        series = out[str(column)]
        mask = _apply_op(series, str(op), value) & remaining
        assigned = assigned.mask(mask, name)
        remaining = remaining & ~mask
    out[segment_column] = assigned
    sizes = {str(k): int(v) for k, v in assigned.value_counts().items()}
    if len(sizes) > _MAX_SEGMENTS:
        raise ValidationError(
            f"Rule segmentation refuses more than {_MAX_SEGMENTS} segments."
        )
    return SegmentAssignment(
        kind="segment_assignment",
        status="ok",
        segment_column=segment_column,
        frame=out,
        segment_sizes=sizes,
        assumptions=("Rules are evaluated in order; first match wins.",),
        limitations=(),
    )


def profile_segments(
    assignment: SegmentAssignment,
    *,
    value_columns: Sequence[str] | None = None,
) -> tuple[SegmentProfile, ...]:
    """G6-05: per-segment profiling via DataProfiler + numeric means."""
    frame = assignment.frame
    column = assignment.segment_column
    profiles: list[SegmentProfile] = []
    for segment, group in frame.groupby(column, dropna=False, sort=True):
        profiler = DataProfiler()
        dataset_profile = profiler.profile(group.drop(columns=[column], errors="ignore"))
        metrics: dict[str, Any] = {
            "duplicate_row_count": dataset_profile.duplicate_row_count,
            "total_missing_count": dataset_profile.total_missing_count,
        }
        cols = list(value_columns) if value_columns is not None else [
            str(profile.name)
            for profile in dataset_profile.column_profiles
            if profile.numeric is not None
        ]
        for name in cols:
            if name not in group.columns:
                continue
            numeric = pd.to_numeric(group[name], errors="coerce").dropna()
            if numeric.empty:
                metrics[f"{name}.mean"] = None
                continue
            metrics[f"{name}.mean"] = StatisticsEngine(numeric, nan_policy="omit").mean()
        profiles.append(
            SegmentProfile(
                kind="segment_profile",
                status="ok" if len(group) else "empty",
                segment=str(segment),
                row_count=int(len(group)),
                metrics=metrics,
                assumptions=("Per-segment metrics are calculated in isolation.",),
                limitations=("Empty segments report status=empty.",),
            )
        )
    return tuple(profiles)


def compare_assigned_segments(
    assignment: SegmentAssignment,
    *,
    value_columns: Sequence[str],
    segment_a: str,
    segment_b: str,
) -> SegmentComparisonResult:
    """G6-06: reuse G5 compare_segments; do not rebuild a comparison engine."""
    return compare_segments(
        assignment.frame,
        segment_column=assignment.segment_column,
        segment_a=segment_a,
        segment_b=segment_b,
        value_columns=list(value_columns),
    )


def scale_frame(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    method: str = "standard",
) -> tuple[pd.DataFrame, FittedTableScaler]:
    """G6-08: expose table scaling as a standalone primitive."""
    scaler = fit_table_scaler(frame, columns=columns, method=method)
    return scaler.transform(frame), scaler


def percentile_ranks(
    values: Any,
    *,
    method: Literal["average", "min", "max", "dense", "ordinal"] = "average",
) -> np.ndarray:
    """G6-09: percentile ranks in ``[0, 100]``."""
    series = pd.Series(values, dtype="float64")
    ranks = series.rank(method=method, pct=True) * 100.0
    return ranks.to_numpy(dtype="float64")


def weighted_metric(
    values: Any,
    weights: Any,
    *,
    metric: Literal["mean", "sum"] = "mean",
) -> WeightedMetricResult:
    """G6-10: weighted mean/sum beyond frequency-table mean."""
    x = pd.to_numeric(pd.Series(values), errors="coerce")
    w = pd.to_numeric(pd.Series(weights), errors="coerce")
    if len(x) != len(w):
        raise ValidationError("values and weights must have the same length.")
    mask = x.notna() & w.notna()
    x_m = x[mask].to_numpy(dtype="float64")
    w_m = w[mask].to_numpy(dtype="float64")
    if x_m.size == 0 or float(w_m.sum()) == 0.0:
        return WeightedMetricResult(
            kind="weighted_metric",
            status="undefined",
            metric=f"weighted_{metric}",
            value=None,
            n=int(x_m.size),
            assumptions=("Weights must be finite and non-missing with values.",),
            limitations=("No usable weighted observations.",),
        )
    if metric == "sum":
        value = float(np.sum(x_m * w_m))
    else:
        value = float(np.sum(x_m * w_m) / np.sum(w_m))
    return WeightedMetricResult(
        kind="weighted_metric",
        status="ok",
        metric=f"weighted_{metric}",
        value=value,
        n=int(x_m.size),
        assumptions=("Weighted metrics use only jointly finite pairs.",),
        limitations=(),
    )


def composite_metric(
    components: Mapping[str, float],
    weights: Mapping[str, float],
    *,
    name: str = "composite",
    reduce: Literal["weighted_sum", "weighted_mean"] = "weighted_sum",
) -> WeightedMetricResult:
    """G6-11: explicit composite from named component values (no eval/exec)."""
    if not components or not weights:
        raise ValidationError("components and weights must be non-empty.")
    missing = [key for key in weights if key not in components]
    if missing:
        raise ValidationError(f"Missing component values for {missing!r}.")
    ordered = [(key, float(weights[key]), float(components[key])) for key in weights]
    total_weight = sum(weight for _key, weight, _value in ordered)
    if total_weight == 0:
        return WeightedMetricResult(
            kind="composite_metric",
            status="undefined",
            metric=name,
            value=None,
            n=len(ordered),
            assumptions=("Composite formulas are explicit weighted combinations.",),
            limitations=("Total weight was zero.",),
        )
    raw = sum(weight * value for _key, weight, value in ordered)
    value = raw if reduce == "weighted_sum" else raw / total_weight
    return WeightedMetricResult(
        kind="composite_metric",
        status="ok",
        metric=name,
        value=float(value),
        n=len(ordered),
        assumptions=("Composite formulas are explicit weighted combinations.",),
        limitations=(),
    )


def deterministic_score(
    frame: pd.DataFrame,
    weights: Mapping[str, float],
    *,
    score_column: str = "score",
) -> pd.DataFrame:
    """G6-12: deterministic linear scoring primitive."""
    _require_frame(frame)
    if not weights:
        raise ValidationError("weights must be non-empty.")
    out = frame.copy()
    score = np.zeros(len(out), dtype="float64")
    for column, weight in weights.items():
        _require_column(out, column)
        values = pd.to_numeric(out[column], errors="coerce").fillna(0.0).to_numpy(
            dtype="float64"
        )
        score = score + float(weight) * values
    out[score_column] = score
    return out


def _require_frame(frame: pd.DataFrame) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise ValidationError("A pandas DataFrame is required.")


def _require_column(frame: pd.DataFrame, column: str) -> None:
    if column not in frame.columns:
        raise SchemaError(f"Column {column!r} is not present.")


def _apply_op(series: pd.Series, op: str, value: Any) -> pd.Series:
    if op == "eq":
        return series == value
    if op == "ne":
        return series != value
    if op == "lt":
        return pd.to_numeric(series, errors="coerce") < value
    if op == "le":
        return pd.to_numeric(series, errors="coerce") <= value
    if op == "gt":
        return pd.to_numeric(series, errors="coerce") > value
    if op == "ge":
        return pd.to_numeric(series, errors="coerce") >= value
    if op == "in":
        return series.isin(list(value))
    if op == "not_in":
        return ~series.isin(list(value))
    raise ValidationError(f"Unsupported rule op {op!r}.")
