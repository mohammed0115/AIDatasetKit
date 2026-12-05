"""Calendar period assignment and temporal column validation (G5-W1)."""

from __future__ import annotations

import zoneinfo

import pandas as pd

from aidatasetkit.core.arguments import is_option
from aidatasetkit.core.exceptions import (
    TrendsResourceLimitError,
    ValidationError,
)
from aidatasetkit.core.limits import KitLimits, resolve_limits
from aidatasetkit.trends.types import (
    INVALID_TIME_POLICIES,
    INVALID_TIME_RAISE,
    TIMEZONE_POLICIES,
    TIMEZONE_REQUIRE_NAIVE,
    TIMEZONE_UTC,
    PeriodSpec,
    TemporalLimits,
)

__all__ = [
    "validate_time_column",
    "resolve_timezone",
    "assign_period_labels",
    "period_range_labels",
]


def validate_time_column(
    series: pd.Series,
    *,
    column: str,
    timezone_policy: str = TIMEZONE_REQUIRE_NAIVE,
    invalid_time: str = INVALID_TIME_RAISE,
    timezone: str | None = None,
    naive_timezone: str | None = None,
) -> tuple[pd.Series, tuple[str, ...], int]:
    """Validate and normalize a temporal column.

    Requires datetime64 values (use G3 ``parse_dates`` with an explicit format
    beforehand). Does not guess string date formats.

    ``timezone`` (an IANA name such as ``"Asia/Riyadh"``) buckets by the wall
    clock of that zone (ADK-5): timezone-aware values are converted to it, then
    the zone is dropped so period labels are that zone's calendar periods.
    Naive values are never assumed to be in any zone: with ``timezone`` set
    they are refused unless ``naive_timezone`` names the zone they were
    recorded in (for example ``"UTC"``), in which case they are localized to it
    and converted. A naive local time that does not exist or is ambiguous in
    ``naive_timezone`` (a daylight-saving transition) is a ``ValidationError``.
    ``timezone`` cannot be combined with ``timezone_policy='utc'``; an unknown
    zone name is a ``ValidationError``.

    Returns ``(normalized_series, warnings, dropped_invalid_count)``.
    """
    if not is_option(timezone_policy, TIMEZONE_POLICIES, name="timezone_policy"):
        raise ValidationError(
            f"timezone_policy must be one of {sorted(TIMEZONE_POLICIES)}."
        )
    if not is_option(invalid_time, INVALID_TIME_POLICIES, name="invalid_time"):
        raise ValidationError(
            f"invalid_time must be one of {sorted(INVALID_TIME_POLICIES)}."
        )
    working = _as_series(series, column=column)

    if not pd.api.types.is_datetime64_any_dtype(working):
        raise ValidationError(
            f"Column {column!r} must be datetime64. "
            "Parse with transform.parse_dates using an explicit format first."
        )

    warn_list: list[str] = []

    # NaT handling
    nat_mask = working.isna()
    nat_count = int(nat_mask.sum())

    # Timezone
    tz = getattr(working.dt, "tz", None)
    if naive_timezone is not None and timezone is None:
        raise ValidationError("naive_timezone requires timezone.")
    if timezone is not None:
        target = resolve_timezone(timezone, name="timezone")
        if timezone_policy != TIMEZONE_REQUIRE_NAIVE:
            raise ValidationError(
                "timezone cannot be combined with timezone_policy="
                f"{timezone_policy!r}; pass one of them."
            )
        if tz is None:
            if naive_timezone is None:
                raise ValidationError(
                    f"Column {column!r} is timezone-naive and timezone={target!r} "
                    "was requested. The zone of naive timestamps is never guessed: "
                    "pass naive_timezone= (for example 'UTC') to say which zone "
                    "they were recorded in."
                )
            source = resolve_timezone(naive_timezone, name="naive_timezone")
            try:
                working = working.dt.tz_localize(
                    source, ambiguous="raise", nonexistent="raise"
                )
            except Exception as error:
                # pandas < 2.2 raises pytz's NonExistentTimeError /
                # AmbiguousTimeError, which are not ValueErrors.
                if not isinstance(error, (ValueError, TypeError)) and not type(
                    error
                ).__module__.startswith("pytz"):
                    raise
                raise ValidationError(
                    f"Column {column!r} holds local times that are ambiguous or do "
                    f"not exist in {source!r} (a daylight-saving transition)."
                ) from error
            warn_list.append(f"timezone_naive_localized:{source}")
        working = working.dt.tz_convert(target).dt.tz_localize(None)
        warn_list.append(f"timezone_converted:{target}")
    elif timezone_policy == TIMEZONE_REQUIRE_NAIVE:
        if tz is not None:
            raise ValidationError(
                f"Column {column!r} is timezone-aware; "
                "timezone_policy='require_naive' rejects aware timestamps. "
                "Pass timezone_policy='utc' to normalize to UTC then drop tz."
            )
    elif timezone_policy == TIMEZONE_UTC:
        if tz is None:
            # Treat naive as already wall-clock UTC for labeling only.
            warn_list.append("timezone_utc_assumed_naive_as_utc")
        else:
            working = working.dt.tz_convert("UTC").dt.tz_localize(None)
            warn_list.append("timezone_converted_to_utc_naive")

    dropped = 0
    if nat_count:
        if invalid_time == INVALID_TIME_RAISE:
            raise ValidationError(
                f"Column {column!r} contains {nat_count} missing/invalid "
                "timestamp(s). Use invalid_time='drop' to exclude them."
            )
        working = working.loc[~nat_mask]
        dropped = nat_count
        warn_list.append(f"dropped_invalid_timestamps:{dropped}")

    return working, tuple(warn_list), dropped


def resolve_timezone(value: object, *, name: str = "timezone") -> str:
    """Return ``value`` if it names an IANA time zone, else ``ValidationError``."""
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValidationError(f"{name} must be an IANA time-zone name, got {value!r}.")
    try:
        zoneinfo.ZoneInfo(value)
    except (zoneinfo.ZoneInfoNotFoundError, ValueError) as error:
        raise ValidationError(
            f"{name} {value!r} is not a known IANA time-zone name "
            "(for example 'Asia/Riyadh' or 'UTC')."
        ) from error
    return value


def assign_period_labels(
    timestamps: pd.Series,
    spec: PeriodSpec,
) -> pd.Series:
    """Map timestamps to canonical period label strings (chronological keys)."""
    series = _as_series(timestamps, column="timestamps")
    if series.empty:
        return pd.Series(dtype="object")
    periods = series.dt.to_period(spec.pandas_freq())
    return periods.astype(str)


def _as_series(values: pd.Series | pd.DatetimeIndex | pd.Index, *, column: str) -> pd.Series:
    if isinstance(values, pd.Series):
        return values.copy()
    if isinstance(values, (pd.DatetimeIndex, pd.Index)):
        return pd.Series(values)
    raise ValidationError(
        f"Column {column!r} must be a pandas Series or DatetimeIndex, "
        f"got {type(values).__name__}."
    )


def period_range_labels(
    start_label: str,
    end_label: str,
    spec: PeriodSpec,
    *,
    limits: TemporalLimits | KitLimits | None = None,
) -> list[str]:
    """Inclusive calendar period labels from ``start_label`` through ``end_label``.

    Labels must be pandas period string forms matching ``spec.pandas_freq()``.
    """
    policy = resolve_limits(limits, TemporalLimits)
    start = pd.Period(start_label, freq=spec.pandas_freq())
    end = pd.Period(end_label, freq=spec.pandas_freq())
    if end < start:
        raise ValidationError("period range end precedes start.")
    # Count periods without materializing an oversized Index first when possible
    count = (end - start).n + 1
    if policy.max_periods is not None and count > policy.max_periods:
        raise TrendsResourceLimitError(
            f"Calendar period span exceeds max_periods ({count} > {policy.max_periods}).",
            limit_name="max_periods",
            configured_limit=policy.max_periods,
            observed_value=int(count),
        )
    rng = pd.period_range(start=start, end=end, freq=spec.pandas_freq())
    return [str(p) for p in rng]
