"""G6 segmentation, binning, profiling, scoring, and weighted metrics."""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from aidatasetkit.core.arguments import is_option, require_iterable, require_label, require_mapping
from aidatasetkit.core.exceptions import SchemaError, ValidationError, ValidationTypeError
from aidatasetkit.profiling.profiler import DataProfiler
from aidatasetkit.statistics.engine import StatisticsEngine
from aidatasetkit.statistics.guards import to_numeric_strict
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
_WEIGHTED_METRICS = frozenset({"mean", "sum"})
_COMPOSITE_REDUCERS = frozenset({"weighted_sum", "weighted_mean"})
_SCORE_MISSING_POLICIES = frozenset({"refuse", "zero"})
_RankMethod = Literal["average", "min", "max", "first", "dense"]
_RANK_METHODS: dict[str, _RankMethod] = {
    "average": "average",
    "min": "min",
    "max": "max",
    "dense": "dense",
    # scipy.stats.rankdata calls first-occurrence order "ordinal"; pandas calls
    # it "first" (TD-MYPY-006).
    "ordinal": "first",
}
#: Reserved labels of assign_numeric_bins for rows that fall in no interval.
MISSING_BIN = "<missing>"
NON_NUMERIC_BIN = "<non_numeric>"
OUT_OF_RANGE_BIN = "<out_of_range>"


@dataclass(frozen=True, slots=True)
class SegmentAssignment:
    kind: str
    status: str
    segment_column: str
    frame: pd.DataFrame
    segment_sizes: Mapping[str, int]
    assumptions: tuple[str, ...]
    limitations: tuple[str, ...]
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "status": self.status,
            "segment_column": self.segment_column,
            "segment_sizes": dict(self.segment_sizes),
            "assumptions": list(self.assumptions),
            "limitations": list(self.limitations),
            "warnings": list(self.warnings),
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
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "status": self.status,
            "metric": self.metric,
            "value": self.value,
            "n": self.n,
            "assumptions": list(self.assumptions),
            "limitations": list(self.limitations),
            "warnings": list(self.warnings),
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
    """G6-01: group rows by an existing categorical column.

    Segment labels are the text of the observed values. Two distinct values
    that read the same as text (``0`` and ``"0"``) would become one segment, so
    they are refused (NEW-R5B-002, R5-C) rather than merged. ``1`` and ``True``
    read differently and stay two segments.

    Raises:
        SchemaError: Two distinct values of ``column`` share a text form.
        ValidationError: For an invalid ``segment_column`` or too many segments.
    """
    _require_frame(frame)
    _require_column(frame, column)
    require_label(segment_column, name="segment_column")
    if segment_column in frame.columns and segment_column != column:
        raise ValidationError(
            f"segment_column {segment_column!r} already exists on the frame."
        )
    out = frame.copy()
    labels = out[column].astype("string").fillna("<missing>")
    _refuse_shared_text(out[column], labels, column)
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
    """G6-02: deterministic numeric binning API.

    Intervals follow :func:`pandas.cut` with ``include_lowest=True``. An integer
    ``bins`` spans the finite values of the column. Rows that fall in no
    interval keep their cause in a reserved label (NUM-018): ``<missing>`` for
    a missing value, ``<non_numeric>`` for text or another non-number, and
    ``<out_of_range>`` for a number (including an infinity) outside the edges.
    Each non-empty reserved label is counted in ``limitations`` and
    ``warnings``.

    Raises:
        ValidationError: For invalid ``bins`` or ``labels`` (not increasing,
            duplicated, non-finite inner edges, wrong label count), or when an
            integer ``bins`` has no finite value to span. ``pandas.cut`` errors
            never leak (NEW-CAP-001).
    """
    _require_frame(frame)
    _require_column(frame, column)
    require_label(segment_column, name="segment_column")
    out = frame.copy()
    raw = out[column]
    series = pd.to_numeric(raw, errors="coerce").astype("float64")
    missing_mask = raw.isna()
    non_numeric_mask = series.isna() & ~missing_mask
    finite_mask = pd.Series(np.isfinite(series.to_numpy()), index=series.index)
    if isinstance(bins, (bool, np.bool_)):
        raise ValidationError("bins must be an integer count or a sequence of edges.")
    if isinstance(bins, (int, np.integer)):
        if bins < 1 or bins > _MAX_BINS:
            raise ValidationError(f"bins must be in 1..{_MAX_BINS}.")
        if not bool(finite_mask.any()):
            raise ValidationError(
                f"Column {column!r} has no finite numeric value to bin."
            )
        cut_spec: int | list[float] = int(bins)
        n_intervals = int(bins)
    else:
        try:
            edges = [float(edge) for edge in bins]
        except (TypeError, ValueError) as error:
            raise ValidationError("bins edges must be numbers.") from error
        if len(edges) < 2 or len(edges) - 1 > _MAX_BINS:
            raise ValidationError("bins edges must define between 1 and 100 intervals.")
        if any(np.isnan(edge) for edge in edges) or any(
            np.isinf(edge) for edge in edges[1:-1]
        ):
            raise ValidationError("bins edges must be finite (only the outer edges may be infinite).")
        if any(right <= left for left, right in zip(edges, edges[1:])):
            raise ValidationError("bins edges must be strictly increasing.")
        cut_spec = edges
        n_intervals = len(edges) - 1
    if labels is not None:
        label_list = [str(label) for label in require_iterable(labels, name="labels")]
        if len(label_list) != n_intervals:
            raise ValidationError(
                f"labels must have one entry per interval ({n_intervals}), got {len(label_list)}."
            )
        if len(set(label_list)) != len(label_list):
            raise ValidationError("labels must be unique.")
        reserved = {MISSING_BIN, NON_NUMERIC_BIN, OUT_OF_RANGE_BIN}.intersection(label_list)
        if reserved:
            raise ValidationError(f"labels must not use reserved names {sorted(reserved)}.")
    try:
        # Cut the finite values only, then re-align. pandas 2.1 cannot cut a
        # float Series holding NaN with integer bins (TypeError in nanops);
        # missing, non-numeric and infinite rows are labelled below anyway.
        categorized = pd.cut(
            series[finite_mask],
            bins=cut_spec,
            labels=labels,
            include_lowest=True,
        ).reindex(series.index)
    except (TypeError, ValueError) as error:
        raise ValidationError(f"Numeric binning failed: {error}") from error
    assigned = categorized.astype("string")
    out_of_range_mask = ~missing_mask & ~non_numeric_mask & assigned.isna()
    assigned = assigned.mask(missing_mask, MISSING_BIN)
    assigned = assigned.mask(non_numeric_mask, NON_NUMERIC_BIN)
    assigned = assigned.mask(out_of_range_mask, OUT_OF_RANGE_BIN)
    out[segment_column] = assigned
    sizes = {
        str(k): int(v)
        for k, v in out[segment_column].value_counts(dropna=False).items()
    }
    limitations: list[str] = []
    warnings: list[str] = []
    for label, mask, reason in (
        (MISSING_BIN, missing_mask, "missing value"),
        (NON_NUMERIC_BIN, non_numeric_mask, "non-numeric value"),
        (OUT_OF_RANGE_BIN, out_of_range_mask, "value outside the bin edges"),
    ):
        count = int(mask.sum())
        if count:
            limitations.append(f"{count} row(s) with a {reason} are assigned {label}.")
            warnings.append(f"{label.strip('<>')}_rows:{count}")
    return SegmentAssignment(
        kind="segment_assignment",
        status="ok",
        segment_column=segment_column,
        frame=out,
        segment_sizes=sizes,
        assumptions=("Bin edges are deterministic for the supplied bins argument.",),
        limitations=tuple(limitations),
        warnings=tuple(warnings),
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
    require_label(segment_column, name="segment_column")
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
        # The real label, never str(label): 0 and "0" are different columns
        # (NEW-R4B-001 pattern, R4-C).
        _require_column(frame, column)
        series = out[column]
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
    assignment: SegmentAssignment | pd.DataFrame,
    labels: Any = None,
    *,
    value_columns: Sequence[str] | None = None,
) -> tuple[SegmentProfile, ...]:
    """G6-05: per-segment profiling via DataProfiler + numeric means.

    Two call forms: a :class:`SegmentAssignment`, or a frame with ``labels``,
    an array or Series of segment labels (cluster labels) aligned to its rows
    by position (10-K5, D-136). The second form goes through
    :func:`assign_categorical_segments` on a copy, so the same text rules apply.

    Raises:
        ValidationError: A frame without labels, labels of another length, or
            anything else in place of the assignment.
    """
    assignment = _as_assignment(assignment, labels)
    frame = assignment.frame
    column = assignment.segment_column
    profiles: list[SegmentProfile] = []
    # observed=True: identical on every supported pandas (NEW-CAP-003); an
    # unused category of a categorical key is not a segment.
    for segment, group in frame.groupby(column, dropna=False, sort=True, observed=True):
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


def _as_assignment(assignment: Any, labels: Any) -> SegmentAssignment:
    """A ``SegmentAssignment`` from either call form of :func:`profile_segments`."""
    if isinstance(assignment, SegmentAssignment):
        if labels is not None:
            raise ValidationError(
                "labels= is for the (frame, labels) form; a SegmentAssignment already "
                "carries its segments."
            )
        return assignment
    if not isinstance(assignment, pd.DataFrame):
        raise ValidationError(
            "profile_segments takes a SegmentAssignment, or a DataFrame and an array "
            f"of segment labels; got {type(assignment).__name__}."
        )
    if labels is None:
        raise ValidationError(
            "profile_segments(frame) needs labels: pass the cluster labels as the "
            "second argument (an array or Series, one per row), or a "
            "SegmentAssignment from assign_categorical_segments."
        )
    values = labels.to_numpy() if isinstance(labels, pd.Series) else np.asarray(labels)
    if values.ndim != 1 or len(values) != len(assignment):
        raise ValidationError(
            f"labels have shape {values.shape}; need one label per row "
            f"({len(assignment)} rows), aligned by position."
        )
    name = "segment"
    while name in assignment.columns:
        name = f"_{name}"
    with_labels = assignment.assign(**{name: values})
    return assign_categorical_segments(with_labels, name, segment_column=name)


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
    """G6-09: percentile ranks in ``(0, 100]``.

    The rank of a value divided by the number of non-missing values, times 100;
    with the default ``average`` ties this equals
    ``scipy.stats.percentileofscore(kind="rank")``. The smallest possible rank
    is ``100 / n``, never 0 (NUM-029). Missing values rank as ``NaN``.
    ``method`` follows :func:`scipy.stats.rankdata`; ``"ordinal"`` breaks ties
    by order of appearance.

    Raises:
        ValidationError: For an unknown ``method``.
    """
    pandas_method = _RANK_METHODS.get(method) if isinstance(method, str) else None
    if pandas_method is None:
        raise ValidationError(
            f"method must be one of {sorted(_RANK_METHODS)}, got {method!r}."
        )
    try:
        series = pd.Series(values, dtype="float64")
    except (TypeError, ValueError) as error:
        raise ValidationTypeError(
            f"values must be a sequence of numbers, got {type(values).__name__}."
        ) from error
    ranks = series.rank(method=pandas_method, pct=True) * 100.0
    return ranks.to_numpy(dtype="float64")


def weighted_metric(
    values: Any,
    weights: Any,
    *,
    metric: Literal["mean", "sum"] = "mean",
) -> WeightedMetricResult:
    """G6-10: weighted mean/sum beyond frequency-table mean.

    ``mean`` is ``sum(x * w) / sum(w)`` (equals :func:`numpy.average`); ``sum``
    is ``sum(x * w)``. Pairs where either side is missing are excluded and
    counted (warning ``missing_pairs_excluded:<n>``). An infinite value or
    weight, or a non-finite result, gives ``status="undefined"`` with warning
    ``non_finite_input`` / ``non_finite_result`` (NUM-016).

    Raises:
        ValidationError: For an unknown ``metric``, values and weights of
            different lengths, text or other non-numbers (never coerced), or a
            negative weight.
    """
    if not is_option(metric, _WEIGHTED_METRICS, name="metric"):
        raise ValidationError(
            f"metric must be one of {sorted(_WEIGHTED_METRICS)}, got {metric!r}."
        )
    x = to_numeric_strict(pd.Series(values), "values").reset_index(drop=True)
    w = to_numeric_strict(pd.Series(weights), "weights").reset_index(drop=True)
    if len(x) != len(w):
        raise ValidationError("values and weights must have the same length.")
    if bool((w < 0).any()):
        raise ValidationError(
            f"weights must be non-negative; {int((w < 0).sum())} negative weight(s) found."
        )
    label = f"weighted_{metric}"
    assumptions = ("Weighted metrics use only jointly non-missing, finite pairs.",)
    mask = x.notna() & w.notna()
    dropped = int(len(x) - int(mask.sum()))
    warnings: list[str] = []
    limitations: list[str] = []
    if dropped:
        warnings.append(f"missing_pairs_excluded:{dropped}")
        limitations.append(f"{dropped} pair(s) with a missing value or weight were excluded.")
    x_m = x[mask].to_numpy(dtype="float64")
    w_m = w[mask].to_numpy(dtype="float64")

    def _undefined(code: str, reason: str) -> WeightedMetricResult:
        return WeightedMetricResult(
            kind="weighted_metric",
            status="undefined",
            metric=label,
            value=None,
            n=int(x_m.size),
            assumptions=assumptions,
            limitations=(*limitations, reason),
            warnings=(*warnings, code),
        )

    if not (np.all(np.isfinite(x_m)) and np.all(np.isfinite(w_m))):
        return _undefined("non_finite_input", "An infinite value or weight was supplied.")
    if x_m.size == 0 or float(w_m.sum()) == 0.0:
        return _undefined("no_usable_observations", "No usable weighted observations.")
    with np.errstate(over="ignore", invalid="ignore"):
        if metric == "sum":
            value = float(np.sum(x_m * w_m))
        else:
            value = float(np.sum(x_m * w_m) / np.sum(w_m))
    if not np.isfinite(value):
        return _undefined("non_finite_result", "The weighted result overflowed.")
    return WeightedMetricResult(
        kind="weighted_metric",
        status="ok",
        metric=label,
        value=value,
        n=int(x_m.size),
        assumptions=assumptions,
        limitations=tuple(limitations),
        warnings=tuple(warnings),
    )


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or isinstance(value, (str, bytes)):
        raise ValidationError(f"{name} must be a number, got {type(value).__name__}.")
    try:
        return float(value)
    except (TypeError, ValueError) as error:
        raise ValidationError(f"{name} must be a number, got {value!r}.") from error


def composite_metric(
    components: Mapping[str, float],
    weights: Mapping[str, float],
    *,
    name: str = "composite",
    reduce: Literal["weighted_sum", "weighted_mean"] = "weighted_sum",
) -> WeightedMetricResult:
    """G6-11: explicit composite from named component values (no eval/exec).

    A missing or infinite component or weight, or a non-finite result, gives
    ``status="undefined"`` with a warning code (NUM-017).

    Raises:
        ValidationError: For an unknown ``reduce``, empty inputs, a weight
            naming no component, or a non-numeric component or weight.
    """
    if not is_option(reduce, _COMPOSITE_REDUCERS, name="reduce"):
        raise ValidationError(
            f"reduce must be one of {sorted(_COMPOSITE_REDUCERS)}, got {reduce!r}."
        )
    require_mapping(components, name="components")
    require_mapping(weights, name="weights")
    if not components or not weights:
        raise ValidationError("components and weights must be non-empty.")
    missing = [key for key in weights if key not in components]
    if missing:
        raise ValidationError(f"Missing component values for {missing!r}.")
    ordered = [
        (
            key,
            _finite_number(weights[key], f"weight {key!r}"),
            _finite_number(components[key], f"component {key!r}"),
        )
        for key in weights
    ]
    assumptions = ("Composite formulas are explicit weighted combinations.",)

    def _undefined(code: str, reason: str) -> WeightedMetricResult:
        return WeightedMetricResult(
            kind="composite_metric",
            status="undefined",
            metric=name,
            value=None,
            n=len(ordered),
            assumptions=assumptions,
            limitations=(reason,),
            warnings=(code,),
        )

    bad = [key for key, weight, value in ordered if not (np.isfinite(weight) and np.isfinite(value))]
    if bad:
        return _undefined(
            "non_finite_input",
            f"Missing or infinite component or weight for {bad!r}.",
        )
    total_weight = math.fsum(weight for _key, weight, _value in ordered)
    if total_weight == 0:
        return _undefined("zero_total_weight", "Total weight was zero.")
    try:
        raw = math.fsum(weight * value for _key, weight, value in ordered)
    except OverflowError:
        raw = math.inf
    value = raw if reduce == "weighted_sum" else raw / total_weight
    if not math.isfinite(value):
        return _undefined("non_finite_result", "The composite value overflowed.")
    return WeightedMetricResult(
        kind="composite_metric",
        status="ok",
        metric=name,
        value=float(value),
        n=len(ordered),
        assumptions=assumptions,
        limitations=(),
    )


def deterministic_score(
    frame: pd.DataFrame,
    weights: Mapping[str, float],
    *,
    score_column: str = "score",
    missing: Literal["refuse", "zero"] = "refuse",
) -> pd.DataFrame:
    """G6-12: deterministic linear scoring primitive.

    ``score = sum(weight * column)``. A missing value is never silently zero
    (DEF-G12-001): under the default ``missing="refuse"`` it raises. With the
    explicit ``missing="zero"`` it counts as 0 and the per-column count is
    recorded in ``result.attrs["missing_values_treated_as_zero"]``, keyed by
    the column label as given in ``weights`` (R5-C; was its text). Text and
    infinities are refused under both policies.

    Raises:
        ValidationError: For empty or non-finite weights, an unknown policy,
            text or infinite values, or a missing value under ``"refuse"``.
    """
    _require_frame(frame)
    require_mapping(weights, name="weights")
    require_label(score_column, name="score_column")
    if not weights:
        raise ValidationError("weights must be non-empty.")
    if not is_option(missing, _SCORE_MISSING_POLICIES, name="missing"):
        raise ValidationError(
            f"missing must be one of {sorted(_SCORE_MISSING_POLICIES)}, got {missing!r}."
        )
    out = frame.copy()
    score = np.zeros(len(out), dtype="float64")
    # Keyed by the real column label: columns 0 and "0" are two entries (NEW-R5B-002).
    zero_filled: dict[Any, int] = {}
    for column, weight in weights.items():
        _require_column(out, column)
        factor = _finite_number(weight, f"weight {column!r}")
        if not np.isfinite(factor):
            raise ValidationError(f"weight {column!r} must be finite, got {weight!r}.")
        series = to_numeric_strict(out[column], f"Column {column!r}")
        array = series.to_numpy(dtype="float64")
        if bool(np.isinf(array).any()):
            raise ValidationError(f"Column {column!r} contains infinite values.")
        n_missing = int(np.isnan(array).sum())
        if n_missing:
            if missing == "refuse":
                raise ValidationError(
                    f"Column {column!r} has {n_missing} missing value(s); a missing "
                    "value is never scored as 0. Pass missing='zero' to opt in, or "
                    "use prepare_scoring_inputs."
                )
            zero_filled[column] = n_missing
            array = np.where(np.isnan(array), 0.0, array)
        with np.errstate(over="ignore", invalid="ignore"):
            score = score + factor * array
    if not bool(np.all(np.isfinite(score))):
        raise ValidationError("deterministic_score overflowed to a non-finite score.")
    out[score_column] = score
    out.attrs["missing_values_treated_as_zero"] = zero_filled
    return out


def _refuse_shared_text(values: pd.Series, labels: pd.Series, column: Any) -> None:
    """Refuse distinct values of ``values`` whose segment ``labels`` (text) coincide.

    Only an object column can hold values of different types. Within one kind
    (bool, number, text, or one other type) equal text means an equal value --
    ``1`` and ``numpy.int64(1)`` are one number -- so two (kind, label) pairs
    with the same label are two values merged into one segment. Missing rows
    carry the reserved label and are not compared.
    """
    if values.dtype != object:
        return
    present = values.notna()
    pairs = pd.DataFrame(
        {
            "kind": [_value_kind(v) for v in values[present].tolist()],
            "label": labels[present].to_numpy(dtype=object),
        }
    ).drop_duplicates()
    shared = pairs.loc[pairs["label"].duplicated(keep=False), "label"]
    if len(shared):
        raise SchemaError(
            f"Column {column!r} holds distinct values that read the same as text "
            f"({shared.iloc[0]!r}), so they would merge into one segment. Convert "
            "the column to one type first."
        )


def _value_kind(value: Any) -> str:
    if isinstance(value, (bool, np.bool_)):
        return "bool"
    if isinstance(value, numbers.Number):
        return "number"
    if isinstance(value, str):
        return "str"
    return type(value).__qualname__


def _require_frame(frame: pd.DataFrame) -> None:
    # Same check as trends._validation.require_frame, but its message has
    # never named the received type; kept as is so segmentation errors do not
    # change (ARCH-005, R4-C).
    if not isinstance(frame, pd.DataFrame):
        raise ValidationError("A pandas DataFrame is required.")


def _require_column(frame: pd.DataFrame, column: str) -> None:
    require_label(column, name="column")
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
