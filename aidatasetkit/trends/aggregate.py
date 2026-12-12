"""Time aggregation / resample using certified G3 group_aggregate (G5-06)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType

import pandas as pd

from aidatasetkit.core.arguments import is_option
from aidatasetkit.core.exceptions import (
    SchemaError,
    TrendsResourceLimitError,
    ValidationError,
    ValidationTypeError,
)
from aidatasetkit.core.fingerprint import dataset_fingerprint
from aidatasetkit.core.limits import KitLimits, resolve_limits
from aidatasetkit.transform import (
    TransformLimits,
    apply_transform,
    group_aggregate_operation,
)
from aidatasetkit.trends.periods import (
    assign_period_labels,
    period_range_labels,
    validate_time_column,
)
from aidatasetkit.trends.types import (
    MISSING_PERIOD_COMPLETE,
    MISSING_PERIOD_OMIT,
    MISSING_PERIOD_POLICIES,
    PERIOD_FREQUENCIES,
    PeriodSpec,
    TemporalLimits,
    TemporalResult,
)
from aidatasetkit.trends._validation import unique_names as _unique_names

__all__ = [
    "TIME_AGGREGATE",
    "aggregate_by_period",
]

TIME_AGGREGATE = "time_aggregate"
_PERIOD_COLUMN_DEFAULT = "period"
MISSING_GROUPS_KEEP = "keep"
MISSING_GROUPS_REFUSE = "refuse"
MISSING_GROUPS_POLICIES = frozenset({MISSING_GROUPS_KEEP, MISSING_GROUPS_REFUSE})


def _check_arguments(
    frame: pd.DataFrame,
    missing_periods: object,
    missing_groups: object,
    time_column: object,
    period_column: object,
) -> None:
    """Argument checks of :func:`aggregate_by_period`, in their original order."""
    if not is_option(missing_periods, MISSING_PERIOD_POLICIES, name="missing_periods"):
        raise ValidationError(
            f"missing_periods must be one of {sorted(MISSING_PERIOD_POLICIES)}."
        )
    if not is_option(missing_groups, MISSING_GROUPS_POLICIES, name="missing_groups"):
        raise ValidationError(
            f"missing_groups must be one of {sorted(MISSING_GROUPS_POLICIES)}."
        )
    if not isinstance(time_column, str) or not time_column:
        raise ValidationError("time_column must be a non-empty string.")
    if time_column not in frame.columns:
        raise SchemaError(f"time_column {time_column!r} is not in the frame.")
    if not isinstance(period_column, str) or not period_column:
        raise ValidationError("period_column must be a non-empty string.")


def aggregate_by_period(
    frame: pd.DataFrame,
    *,
    time_column: str,
    frequency: str,
    aggregations: Sequence[Mapping[str, str]],
    group_by: Sequence[str] | None = None,
    missing_groups: str = MISSING_GROUPS_KEEP,
    missing_periods: str = MISSING_PERIOD_OMIT,
    timezone_policy: str = "require_naive",
    invalid_time: str = "raise",
    timezone: str | None = None,
    naive_timezone: str | None = None,
    week_anchor: str = "MON",
    period_column: str = _PERIOD_COLUMN_DEFAULT,
    closed_periods_only: bool = False,
    as_of: pd.Timestamp | None = None,
    limits: TemporalLimits | KitLimits | None = None,
) -> TemporalResult:
    """Aggregate values into calendar periods (G5-06).

    Reuses G3 ``group_aggregate`` for numeric reduction. Does not invent a
    second aggregation engine.

    ``missing_periods='omit'`` keeps observed periods only.
    ``missing_periods='complete'`` inserts calendar gaps with null metrics and a
    warning — never zero-fills missing periods. The one exception is a
    ``count`` aggregation, which is ``0`` for an inserted period (a count of no
    observed values).

    Aggregation semantics are those of the G3 engine
    (:func:`~aidatasetkit.transform.group_aggregate_operation`): numeric
    reductions refuse text and booleans, unused categories of a categorical
    ``group_by`` column never become groups, and a ``sum`` over a period with
    no observed value is null, not ``0`` (reported in the
    ``sum_no_observed_values:<name>:<n>`` warning and
    ``metrics['sum_groups_without_observed_values']``).

    ``missing_groups`` decides what happens to rows whose ``group_by`` key is
    missing (null in any group column). Such rows are never dropped silently:

    * ``'keep'`` (default): they form their own group whose key is null, so
      every observation stays in the totals; the row count is reported in
      ``metrics['missing_group_key_rows']`` and a
      ``missing_group_key_rows_kept:<n>`` warning.
    * ``'refuse'``: :class:`ValidationError` (counts only, no values).

    No exclusion policy is offered: callers who want to exclude those rows
    filter them explicitly before aggregating.

    ``closed_periods_only=True`` drops the open/current period relative to
    ``as_of`` (default: max observed timestamp) so incomplete periods are not
    treated as complete.

    Without it, an incomplete first or last period is warned about, never kept
    in silence (``partial_last_period:...``; see :func:`_partial_edge_periods`).

    With a ``sum`` aggregation, periods whose row count is under 90% of the
    median period, and timestamps repeated within a group, are warned about
    (``uneven_period_counts_for_sum:<n>``, ``duplicate_timestamps_for_sum:<n>``)
    and listed in ``details`` with their counts: a sum absorbs gaps and doubles
    (05-T3, D-140; see :func:`_sum_coverage`).

    ``timezone`` (``"Asia/Riyadh"``) buckets by that zone's wall clock (and reads
    ``as_of`` in it); naive values need ``naive_timezone``, never guessed (ADK-5;
    :func:`~aidatasetkit.trends.periods.validate_time_column`).
    """
    if not isinstance(frame, pd.DataFrame):
        raise ValidationError(
            f"A pandas DataFrame is required, got {type(frame).__name__}."
        )
    if not is_option(frequency, PERIOD_FREQUENCIES, name="frequency"):
        raise ValidationError(
            f"frequency must be one of {sorted(PERIOD_FREQUENCIES)}, got {frequency!r}."
        )
    if as_of is not None:
        try:
            as_of_stamp = pd.Timestamp(as_of)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValidationTypeError(
                f"as_of must be a timestamp or None, got {type(as_of).__name__}."
            ) from error
        if pd.isna(as_of_stamp):
            raise ValidationError("as_of must be a timestamp or None, got a missing value.")
    _check_arguments(frame, missing_periods, missing_groups, time_column, period_column)

    policy = resolve_limits(limits, TemporalLimits)
    _enforce_input_limits(frame, policy)

    extra_groups = _unique_names(group_by or (), field="group_by", allow_empty=True)
    for name in extra_groups:
        if name not in frame.columns:
            raise SchemaError(f"group_by column {name!r} is not in the frame.")
        if name == time_column:
            raise ValidationError("group_by must not include time_column.")
        if name == period_column:
            raise ValidationError("group_by must not include period_column.")
    if period_column in frame.columns and period_column != time_column:
        raise SchemaError(
            f"period_column {period_column!r} already exists on the frame."
        )

    input_fp = dataset_fingerprint(frame)
    input_rows = int(len(frame))
    warnings: list[str] = []
    assumptions = (
        "calendar_periods_not_rolling_windows",
        "missing_periods_never_zero_filled",
        "aggregation_via_g3_group_aggregate",
        "datetime64_required_no_format_guessing",
    )

    spec = PeriodSpec(frequency=frequency, week_anchor=week_anchor)
    time_series = frame[time_column]
    normalized, tz_warnings, dropped = validate_time_column(
        time_series,
        column=time_column,
        timezone_policy=timezone_policy,
        invalid_time=invalid_time,
        timezone=timezone,
        naive_timezone=naive_timezone,
    )
    warnings.extend(tz_warnings)

    working = frame.loc[normalized.index].copy()
    working[time_column] = normalized
    working[period_column] = assign_period_labels(normalized, spec)

    working, edge_warnings, partial = _period_edges(
        working, time_column, period_column, spec, timezone, closed_periods_only, as_of
    )
    warnings.extend(edge_warnings)

    missing_key_rows = (
        int(working[list(extra_groups)].isna().any(axis=1).sum()) if extra_groups else 0
    )
    if missing_key_rows:
        if missing_groups == MISSING_GROUPS_REFUSE:
            raise ValidationError(
                f"aggregate_by_period refused {missing_key_rows} row(s) with a missing "
                "group_by key (values omitted); use missing_groups='keep' or fill "
                "the keys explicitly."
            )
        warnings.append(f"missing_group_key_rows_kept:{missing_key_rows}")

    keys = [period_column, *extra_groups]
    transform_limits = TransformLimits(
        max_rows=policy.max_rows,
        max_columns=policy.max_columns,
        max_cells=policy.max_cells,
    )
    # The period key is never null here; null group keys were either refused
    # above or are kept as their own group, so no row leaves the totals.
    operation = group_aggregate_operation(
        keys,
        aggregations,
        missing_groups="keep",
        empty_groups="omit",
    )
    agg_result = apply_transform(working, operation, limits=transform_limits)
    # The engine repeats the missing-group-key count reported above.
    warnings.extend(w for w in agg_result.warnings if w not in warnings)

    observed = agg_result.frame.copy()
    # Chronological order by period label (pandas period strings sort correctly
    # for D/M/Q/Y and W-* codes).
    sort_cols = [period_column, *extra_groups]
    observed = observed.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    observed_periods = sorted(observed[period_column].astype(str).unique().tolist())
    observed_period_count = len(observed_periods)
    missing_period_count = 0
    out = observed

    if missing_periods == MISSING_PERIOD_COMPLETE:
        if not observed_periods:
            raise ValidationError("No observed periods to complete.")
        full_labels = period_range_labels(
            observed_periods[0],
            observed_periods[-1],
            spec,
            limits=policy,
        )
        missing = [label for label in full_labels if label not in set(observed_periods)]
        missing_period_count = len(missing)
        if missing:
            warnings.append(
                f"missing_periods_completed_with_nulls:{missing_period_count}"
            )
            out = _complete_periods(
                observed,
                period_column=period_column,
                group_columns=extra_groups,
                full_labels=full_labels,
                metric_columns=[
                    str(spec["name"])
                    for spec in operation.parameters["aggregations"]
                ],
                count_columns=[
                    str(spec["name"])
                    for spec in operation.parameters["aggregations"]
                    if spec["fn"] == "count"
                ],
                limits=policy,
            )
            out = out.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    output_period_count = int(out[period_column].nunique())
    if policy.max_periods is not None and output_period_count > policy.max_periods:
        raise TrendsResourceLimitError(
            f"Output period count exceeds max_periods "
            f"({output_period_count} > {policy.max_periods}).",
            limit_name="max_periods",
            configured_limit=policy.max_periods,
            observed_value=output_period_count,
        )
    group_cardinality = int(len(out))
    if policy.max_groups is not None and group_cardinality > policy.max_groups:
        raise TrendsResourceLimitError(
            f"Output group rows exceed max_groups "
            f"({group_cardinality} > {policy.max_groups}).",
            limit_name="max_groups",
            configured_limit=policy.max_groups,
            observed_value=group_cardinality,
        )

    details: dict[str, object] = {}
    if any(spec["fn"] == "sum" for spec in operation.parameters["aggregations"]):
        details, coverage_warnings = _sum_coverage(
            working, time_column, period_column, list(extra_groups),
            {label for _, label, _ in partial},
        )
        warnings.extend(coverage_warnings)

    parameters = MappingProxyType(
        {
            "time_column": time_column,
            "frequency": frequency,
            "week_anchor": week_anchor,
            "aggregations": list(operation.parameters["aggregations"]),
            "group_by": list(extra_groups),
            "missing_groups": missing_groups,
            "missing_periods": missing_periods,
            "timezone_policy": timezone_policy,
            "timezone": timezone,
            "naive_timezone": naive_timezone,
            "invalid_time": invalid_time,
            "period_column": period_column,
            "closed_periods_only": closed_periods_only,
            "as_of": None if as_of is None else str(pd.Timestamp(as_of)),
        }
    )
    metrics = {
        "input_rows": input_rows,
        "rows_after_time_filter": int(len(working)),
        "dropped_invalid_timestamps": int(dropped),
        "missing_group_key_rows": missing_key_rows,
        "sum_groups_without_observed_values": int(
            agg_result.metrics.get("sum_groups_without_observed_values", 0)
        ),
        "observed_period_count": observed_period_count,
        "missing_period_count": missing_period_count,
        "output_rows": int(len(out)),
        "partial_edge_periods": len(partial),
    }

    return TemporalResult(
        frame=out,
        operation_id=TIME_AGGREGATE,
        parameters=parameters,
        input_row_count=input_rows,
        output_row_count=int(len(out)),
        input_fingerprint=input_fp,
        output_fingerprint=dataset_fingerprint(out),
        period_column=period_column,
        frequency=frequency,
        missing_periods_policy=missing_periods,
        observed_period_count=observed_period_count,
        output_period_count=output_period_count,
        missing_period_count=missing_period_count,
        group_columns=extra_groups,
        warnings=tuple(warnings),
        metrics=MappingProxyType(metrics),
        assumptions=assumptions,
        details=MappingProxyType(details),
    )


#: A period with fewer rows than this share of the median period is uneven
#: for a sum (05-T3, D-140).
_UNEVEN_SHARE = 0.9

#: Most uneven periods listed by name in the details.
_UNEVEN_LISTED = 50


def _sum_coverage(
    working: pd.DataFrame,
    time_column: str,
    period_column: str,
    group_columns: list[str],
    partial_edges: set[str],
) -> tuple[dict[str, object], list[str]]:
    """Whether a ``sum`` compares like with like across periods (05-T3, D-140).

    A sum absorbs gaps and doubles: a month with 743 hourly rows instead of 744,
    or a repeated daylight-saving hour, changes the total without any change in
    the quantity. Rows per period are counted (over all groups); a period below
    90% of the median count is uneven, and so is a timestamp repeated within a
    group. Partial edge periods are already warned about and are left out.
    Counts only; nothing is changed.
    """
    labels = working[period_column].astype(str)
    counts = labels.value_counts(sort=False).sort_index()
    inner = counts[~counts.index.isin(partial_edges)]
    if inner.empty:
        return {}, []
    median = float(inner.median())
    uneven = inner[inner < _UNEVEN_SHARE * median]
    keys = [time_column, *group_columns]
    duplicates = int(working.duplicated(subset=keys).sum())
    warnings: list[str] = []
    if len(uneven):
        warnings.append(f"uneven_period_counts_for_sum:{len(uneven)}")
    if duplicates:
        warnings.append(f"duplicate_timestamps_for_sum:{duplicates}")
    if not warnings:
        return {}, []
    details: dict[str, object] = {
        "median_period_rows": median,
        "uneven_share_threshold": _UNEVEN_SHARE,
        "uneven_period_count": int(len(uneven)),
        "uneven_periods": {
            str(label): int(count) for label, count in uneven.head(_UNEVEN_LISTED).items()
        },
        "duplicate_timestamps": duplicates,
    }
    return details, warnings


def _period_edges(
    working: pd.DataFrame,
    time_column: str,
    period_column: str,
    spec: PeriodSpec,
    timezone: str | None,
    closed_periods_only: bool,
    as_of: pd.Timestamp | None,
) -> tuple[pd.DataFrame, list[str], tuple[tuple[str, str, float], ...]]:
    """Drop the open period (``closed_periods_only``) or warn about partial edges.

    Returns the rows to aggregate, the warnings, and the partial edge periods
    (D-117): ``(edge, label, coverage)`` for each first/last period the
    observations do not cover.
    """
    warnings: list[str] = []
    if not closed_periods_only:
        partial = _partial_edge_periods(
            working[time_column], working[period_column], spec, timezone
        )
        warnings.extend(
            f"partial_{edge}_period:{label}:coverage={coverage:.3f}"
            for edge, label, coverage in partial
        )
        return working, warnings, partial
    normalized = working[time_column]
    reference = as_of
    if reference is None:
        reference = pd.Timestamp(normalized.max())
    else:
        reference = pd.Timestamp(reference)
    if reference.tzinfo is not None:
        reference = reference.tz_convert(timezone or "UTC").tz_localize(None)
    open_period = str(pd.Timestamp(reference).to_period(spec.pandas_freq()))
    before = int(len(working))
    working = working.loc[working[period_column] != open_period].copy()
    removed = before - int(len(working))
    if removed:
        warnings.append(f"closed_periods_only_dropped_open_period:{open_period}")
    if working.empty:
        raise ValidationError(
            "No rows remain after closed_periods_only filtering."
        )
    return working, warnings, ()


def _partial_edge_periods(
    times: pd.Series, labels: pd.Series, spec: PeriodSpec, timezone: str | None
) -> tuple[tuple[str, str, float], ...]:
    """First/last periods the observations do not cover (05-T1, D-117).

    The data's own step is the median gap between distinct timestamps. The
    last period is partial when more than one step of it lies after the last
    timestamp (hourly data ending on 3 August leaves August open); the first,
    when more than one step of it lies before the first timestamp. One step is
    tolerated, so hour-ending stamps (01:00 for the first hour) are not partial.
    Coverage is the share of the period between its start (or the first
    timestamp) and one step past the last timestamp. Returns
    ``(edge, label, coverage)`` per partial edge period. A series that fits in
    one period has no other period for a short one to be compared with, so it is
    never reported partial.
    """
    if labels.astype(str).nunique() < 2:
        return ()
    stamps = pd.Series(pd.to_datetime(times)).dropna()
    if stamps.empty:
        return ()
    if getattr(stamps.dt, "tz", None) is not None:
        stamps = stamps.dt.tz_convert(timezone or "UTC").dt.tz_localize(None)
    distinct = stamps.drop_duplicates().sort_values()
    if len(distinct) < 3:
        return ()
    step = distinct.diff().dropna().median()
    if pd.isna(step) or step <= pd.Timedelta(0):
        return ()
    freq = spec.pandas_freq()
    ordered = sorted(labels.astype(str).unique())
    found: list[tuple[str, str, float]] = []
    edges = [("last", ordered[-1]), ("first", ordered[0])]
    for edge, label in edges:
        try:
            period = pd.Period(label, freq=freq)
        except (TypeError, ValueError):
            continue
        start, end = period.start_time, period.end_time + pd.Timedelta(1, "ns")
        length = (end - start) / pd.Timedelta(1, "ns")
        if edge == "last":
            last = distinct.iloc[-1]
            if last + 2 * step >= end:
                continue
            covered = (last + step - start) / pd.Timedelta(1, "ns")
        else:
            first = distinct.iloc[0]
            if first - step <= start:
                continue
            covered = (end - first) / pd.Timedelta(1, "ns")
        found.append((edge, label, float(max(0.0, min(1.0, covered / length)))))
    return tuple(found)


def _complete_periods(
    observed: pd.DataFrame,
    *,
    period_column: str,
    group_columns: tuple[str, ...],
    full_labels: Sequence[str],
    metric_columns: Sequence[str],
    count_columns: Sequence[str] = (),
    limits: TemporalLimits,
) -> pd.DataFrame:
    """Cartesian-complete period × group keys with null metrics (not zeros).

    A ``count`` over an inserted (empty) period is ``0`` by definition: it
    counts observed values, and there are none (NUM-025). Every other metric
    of an inserted period stays null, never zero.
    """
    if group_columns:
        groups = (
            observed[list(group_columns)]
            .drop_duplicates()
            .sort_values(list(group_columns), kind="mergesort")
            .reset_index(drop=True)
        )
    else:
        groups = pd.DataFrame({"_singleton": [0]})

    projected = len(full_labels) * int(len(groups))
    if limits.max_groups is not None and projected > limits.max_groups:
        raise TrendsResourceLimitError(
            f"Completing missing periods would exceed max_groups "
            f"({projected} > {limits.max_groups}).",
            limit_name="max_groups",
            configured_limit=limits.max_groups,
            observed_value=projected,
        )
    if limits.max_rows is not None and projected > limits.max_rows:
        raise TrendsResourceLimitError(
            f"Completing missing periods would exceed max_rows "
            f"({projected} > {limits.max_rows}).",
            limit_name="max_rows",
            configured_limit=limits.max_rows,
            observed_value=projected,
        )

    periods_df = pd.DataFrame({period_column: list(full_labels)})
    periods_df["_join_key"] = 1
    groups = groups.copy()
    groups["_join_key"] = 1
    grid = periods_df.merge(groups, on="_join_key", how="inner").drop(
        columns=["_join_key"]
    )
    if "_singleton" in grid.columns:
        grid = grid.drop(columns=["_singleton"])

    merge_keys = [period_column, *group_columns]
    merged = grid.merge(observed, on=merge_keys, how="left")
    # Ensure metric columns exist and remain null (not zero) where missing
    for col in metric_columns:
        if col not in merged.columns:
            merged[col] = pd.NA
    for col in count_columns:
        merged[col] = merged[col].fillna(0).astype("int64")
    return merged


def _enforce_input_limits(frame: pd.DataFrame, limits: TemporalLimits) -> None:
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
