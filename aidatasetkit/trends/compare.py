"""Temporal comparison operations (G5-W2).

Absolute and percentage change, period-over-period alignment, before/after,
and actual-vs-target. Alignment reuses G3 ``apply_join``. Missing values are
never coerced to zero; zero baselines yield structured undefined percentages.

Contracts (R2-B):

- inputs must be numbers: text, bytes and booleans raise ``ValidationError``
  (NUM-023), both in the scalar helpers and in value columns;
- a non-finite input or result (inf, NaN, overflow) is ``undefined_nonfinite``
  and carries no number (NUM-010);
- when rows are summed into a side (``compare_periods``, ``before_after``,
  grouped ``actual_vs_target``), a side with a missing value in any of its
  rows is unknown, not a partial sum: its change is undefined and the warning
  ``partial_coverage_missing_values:<k>`` counts the missing cells (NUM-008);
- ``period_over_period`` needs one row per (period, group) and refuses
  duplicates instead of cross-joining them (NUM-005).
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.arguments import is_option, missing_labels, require_instance, require_int
from aidatasetkit.core.exceptions import (
    SchemaError,
    TrendsResourceLimitError,
    ValidationError,
)
from aidatasetkit.evidence.fingerprint import dataset_fingerprint
from aidatasetkit.transform import TransformLimits, apply_join, join_tables_operation
from aidatasetkit.trends.types import PERIOD_FREQUENCIES, PeriodSpec, TemporalLimits

__all__ = [
    "PERIOD_OVER_PERIOD",
    "COMPARE_PERIODS",
    "BEFORE_AFTER",
    "ACTUAL_VS_TARGET",
    "STATUS_VALID",
    "STATUS_UNDEFINED_ZERO_BASELINE",
    "STATUS_UNDEFINED_MISSING_BASELINE",
    "STATUS_UNDEFINED_MISSING_COMPARISON",
    "STATUS_UNDEFINED_MISSING_BOTH",
    "STATUS_UNDEFINED_NONFINITE",
    "ChangeComputation",
    "ComparisonResult",
    "absolute_change",
    "percentage_change",
    "period_over_period",
    "compare_periods",
    "before_after",
    "actual_vs_target",
]

PERIOD_OVER_PERIOD = "period_over_period"
COMPARE_PERIODS = "compare_periods"
BEFORE_AFTER = "before_after"
ACTUAL_VS_TARGET = "actual_vs_target"

STATUS_VALID = "valid"
STATUS_UNDEFINED_ZERO_BASELINE = "undefined_zero_baseline"
STATUS_UNDEFINED_MISSING_BASELINE = "undefined_missing_baseline"
STATUS_UNDEFINED_MISSING_COMPARISON = "undefined_missing_comparison"
STATUS_UNDEFINED_MISSING_BOTH = "undefined_missing_both"
STATUS_UNDEFINED_NONFINITE = "undefined_nonfinite"

_NEG_BASELINE_WARNING = "negative_baseline_signed_relative_change"
_INCOMPLETE_WARNING = "incomplete_period_comparison_not_equivalent"
_PARTIAL_COVERAGE_WARNING = "partial_coverage_missing_values"


@dataclass(frozen=True, slots=True)
class ChangeComputation:
    """Single-pair absolute / percentage change with validity status."""

    baseline: float | None
    comparison: float | None
    absolute_change: float | None
    percentage_change: float | None
    absolute_status: str
    percentage_status: str
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline": self.baseline,
            "comparison": self.comparison,
            "absolute_change": self.absolute_change,
            "percentage_change": self.percentage_change,
            "absolute_status": self.absolute_status,
            "percentage_status": self.percentage_status,
            "warnings": list(self.warnings),
        }


def _empty_metrics() -> Mapping[str, int]:
    return MappingProxyType({})


@dataclass(frozen=True, slots=True)
class ComparisonResult:
    """Typed multi-row comparison with machine-readable evidence."""

    frame: pd.DataFrame
    operation_id: str
    parameters: Mapping[str, Any]
    input_fingerprint: str
    output_fingerprint: str
    input_row_count: int
    output_row_count: int
    valid_percentage_count: int
    undefined_percentage_count: int
    warnings: tuple[str, ...] = ()
    metrics: Mapping[str, int] = field(default_factory=_empty_metrics)
    assumptions: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "parameters": dict(self.parameters),
            "input_fingerprint": self.input_fingerprint,
            "output_fingerprint": self.output_fingerprint,
            "input_row_count": self.input_row_count,
            "output_row_count": self.output_row_count,
            "valid_percentage_count": self.valid_percentage_count,
            "undefined_percentage_count": self.undefined_percentage_count,
            "warnings": list(self.warnings),
            "metrics": dict(self.metrics),
            "assumptions": list(self.assumptions),
        }


def absolute_change(baseline: Any, comparison: Any) -> ChangeComputation:
    """Return comparison − baseline with structured missing handling (G5-02)."""
    return _compute_pair(baseline, comparison)


def percentage_change(baseline: Any, comparison: Any) -> ChangeComputation:
    """Return relative percentage change with zero-baseline undefined (G5-03/G5-14).

    Formula when baseline is finite and non-zero:
    ``100 * (comparison - baseline) / baseline``.

    Zero baseline → ``percentage_status=undefined_zero_baseline`` (not 0%).
    Negative baseline → same formula with warning ``negative_baseline_signed_relative_change``
    (signed relative change; not a causal claim).
    """
    return _compute_pair(baseline, comparison)


def period_over_period(
    frame: pd.DataFrame,
    *,
    value_column: str,
    frequency: str,
    period_column: str = "period",
    group_by: Sequence[str] | None = None,
    lag: int = 1,
    week_anchor: str = "MON",
    comparison_incomplete: bool = False,
    baseline_incomplete: bool = False,
    limits: TemporalLimits | None = None,
) -> ComparisonResult:
    """Compare each period to the calendar period ``lag`` steps earlier (G5-01)."""
    if require_int(lag, name="lag") < 1:
        raise ValidationError("lag must be a positive integer.")
    if not is_option(frequency, PERIOD_FREQUENCIES, name="frequency"):
        raise ValidationError(
            f"frequency must be one of {sorted(PERIOD_FREQUENCIES)}, got {frequency!r}."
        )
    _require_frame(frame)
    groups = _unique_names(group_by or (), field="group_by", allow_empty=True)
    _require_columns(frame, [period_column, value_column, *groups])
    policy = (
        TemporalLimits()
        if limits is None
        else require_instance(limits, TemporalLimits, name="limits")
    )
    _enforce_input_limits(frame, policy)

    _require_numeric_values(frame[value_column], value_column)
    spec = PeriodSpec(frequency=frequency, week_anchor=week_anchor)
    work = frame.copy()
    input_fp = dataset_fingerprint(frame)
    input_rows = int(len(work))

    # NUM-005: one row per (period, group). Labels are normalised to their
    # period first, so "2024-01" and "2024-01-15" count as the same month.
    work["_period_key"] = [
        _shift_period_label(label, spec, 0) for label in work[period_column].astype(str)
    ]
    duplicated = work.duplicated(["_period_key", *groups], keep=False)
    if bool(duplicated.any()):
        raise ValidationError(
            f"period_over_period found {int(duplicated.sum())} rows with a duplicate "
            f"(period, group) key on {[period_column, *groups]}; aggregate to one row "
            "per period first (aggregate_by_period) or pass the missing group_by."
        )
    work = work.drop(columns=["_period_key"])

    work["_baseline_period_key"] = [
        _shift_period_label(label, spec, -lag) for label in work[period_column].astype(str)
    ]

    left = work.rename(
        columns={
            period_column: "comparison_period",
            value_column: "comparison_value",
        }
    )
    # Right keyed by its own period label; join matches comparison's previous period.
    right = work[[period_column, value_column, *groups]].rename(
        columns={
            period_column: "_join_period",
            value_column: "baseline_value",
        }
    )
    left_keys = ["_baseline_period_key", *groups]
    right_keys = ["_join_period", *groups]

    joined = _align(
        left,
        right,
        left_on=left_keys,
        right_on=right_keys,
        limits=policy,
    )
    joined = joined.rename(columns={"_baseline_period_key": "baseline_period"})
    drop_cols = [c for c in ("_join_period",) if c in joined.columns]
    if drop_cols:
        joined = joined.drop(columns=drop_cols)

    return _finalize_comparison_frame(
        joined,
        operation_id=PERIOD_OVER_PERIOD,
        group_columns=groups,
        input_fingerprint=input_fp,
        input_row_count=input_rows,
        comparison_incomplete=comparison_incomplete,
        baseline_incomplete=baseline_incomplete,
        parameters={
            "value_column": value_column,
            "frequency": frequency,
            "period_column": period_column,
            "group_by": list(groups),
            "lag": lag,
            "week_anchor": week_anchor,
            "comparison_incomplete": comparison_incomplete,
            "baseline_incomplete": baseline_incomplete,
        },
        assumptions=(
            "calendar_lag_alignment",
            "missing_never_zero_coerced",
            "zero_baseline_percentage_undefined",
            "alignment_via_g3_apply_join",
        ),
        limits=policy,
        original=frame,
    )


def compare_periods(
    frame: pd.DataFrame,
    *,
    value_column: str,
    baseline_period: str,
    comparison_period: str,
    period_column: str = "period",
    group_by: Sequence[str] | None = None,
    comparison_incomplete: bool = False,
    baseline_incomplete: bool = False,
    limits: TemporalLimits | None = None,
) -> ComparisonResult:
    """Compare two explicit calendar period labels (G5-01 explicit baseline)."""
    _require_frame(frame)
    if not isinstance(baseline_period, str) or not baseline_period:
        raise ValidationError("baseline_period must be a non-empty string.")
    if not isinstance(comparison_period, str) or not comparison_period:
        raise ValidationError("comparison_period must be a non-empty string.")
    if baseline_period == comparison_period:
        raise ValidationError("baseline_period and comparison_period must differ.")
    groups = _unique_names(group_by or (), field="group_by", allow_empty=True)
    _require_columns(frame, [period_column, value_column, *groups])
    policy = (
        TemporalLimits()
        if limits is None
        else require_instance(limits, TemporalLimits, name="limits")
    )
    _enforce_input_limits(frame, policy)

    _require_numeric_values(frame[value_column], value_column)
    input_fp = dataset_fingerprint(frame)
    input_rows = int(len(frame))
    periods = frame[period_column].astype(str)
    baseline, baseline_missing = _side_totals(
        frame.loc[periods == baseline_period], [value_column], groups
    )
    comparison, comparison_missing = _side_totals(
        frame.loc[periods == comparison_period], [value_column], groups
    )

    baseline = baseline.rename(columns={value_column: "baseline_value"})
    comparison = comparison.rename(columns={value_column: "comparison_value"})
    baseline["baseline_period"] = baseline_period
    comparison["comparison_period"] = comparison_period

    if groups:
        joined = _align(
            comparison,
            baseline,
            left_on=list(groups),
            right_on=list(groups),
            limits=policy,
            how="outer",
        )
    else:
        joined = comparison.copy()
        joined["baseline_value"] = baseline["baseline_value"].iloc[0]
        joined["baseline_period"] = baseline_period

    if "baseline_period" not in joined.columns:
        joined["baseline_period"] = baseline_period
    if "comparison_period" not in joined.columns:
        joined["comparison_period"] = comparison_period
    joined["baseline_period"] = joined["baseline_period"].fillna(baseline_period)
    joined["comparison_period"] = joined["comparison_period"].fillna(comparison_period)

    return _finalize_comparison_frame(
        joined,
        operation_id=COMPARE_PERIODS,
        group_columns=groups,
        input_fingerprint=input_fp,
        input_row_count=input_rows,
        comparison_incomplete=comparison_incomplete,
        baseline_incomplete=baseline_incomplete,
        missing_value_cells=baseline_missing + comparison_missing,
        parameters={
            "value_column": value_column,
            "baseline_period": baseline_period,
            "comparison_period": comparison_period,
            "period_column": period_column,
            "group_by": list(groups),
            "comparison_incomplete": comparison_incomplete,
            "baseline_incomplete": baseline_incomplete,
        },
        assumptions=(
            "explicit_period_labels",
            "missing_never_zero_coerced",
            "zero_baseline_percentage_undefined",
            "alignment_via_g3_apply_join",
        ),
        limits=policy,
        original=frame,
    )


def before_after(
    frame: pd.DataFrame,
    *,
    value_column: str,
    before_period: str,
    after_period: str,
    period_column: str = "period",
    group_by: Sequence[str] | None = None,
    comparison_incomplete: bool = False,
    baseline_incomplete: bool = False,
    limits: TemporalLimits | None = None,
) -> ComparisonResult:
    """Before vs after using explicit period labels (G5-12)."""
    result = compare_periods(
        frame,
        value_column=value_column,
        baseline_period=before_period,
        comparison_period=after_period,
        period_column=period_column,
        group_by=group_by,
        comparison_incomplete=comparison_incomplete,
        baseline_incomplete=baseline_incomplete,
        limits=limits,
    )
    params = dict(result.parameters)
    params["before_period"] = before_period
    params["after_period"] = after_period
    return ComparisonResult(
        frame=result.frame,
        operation_id=BEFORE_AFTER,
        parameters=MappingProxyType(params),
        input_fingerprint=result.input_fingerprint,
        output_fingerprint=result.output_fingerprint,
        input_row_count=result.input_row_count,
        output_row_count=result.output_row_count,
        valid_percentage_count=result.valid_percentage_count,
        undefined_percentage_count=result.undefined_percentage_count,
        warnings=result.warnings,
        metrics=result.metrics,
        assumptions=result.assumptions + ("before_after_alias_of_compare_periods",),
    )


def actual_vs_target(
    frame: pd.DataFrame,
    *,
    actual_column: str,
    target_column: str,
    group_by: Sequence[str] | None = None,
    limits: TemporalLimits | None = None,
) -> ComparisonResult:
    """Compare actual versus target columns (G5-13). Target is the baseline."""
    _require_frame(frame)
    groups = _unique_names(group_by or (), field="group_by", allow_empty=True)
    _require_columns(frame, [actual_column, target_column, *groups])
    policy = (
        TemporalLimits()
        if limits is None
        else require_instance(limits, TemporalLimits, name="limits")
    )
    _enforce_input_limits(frame, policy)

    _require_numeric_values(frame[actual_column], actual_column)
    _require_numeric_values(frame[target_column], target_column)
    input_fp = dataset_fingerprint(frame)
    input_rows = int(len(frame))
    work = frame.copy()
    missing_cells = 0
    if groups:
        work, missing_cells = _side_totals(work, [actual_column, target_column], groups)
    out = work.rename(
        columns={
            actual_column: "comparison_value",
            target_column: "baseline_value",
        }
    )
    out["baseline_period"] = "target"
    out["comparison_period"] = "actual"

    return _finalize_comparison_frame(
        out,
        operation_id=ACTUAL_VS_TARGET,
        group_columns=groups,
        input_fingerprint=input_fp,
        input_row_count=input_rows,
        comparison_incomplete=False,
        baseline_incomplete=False,
        missing_value_cells=missing_cells,
        parameters={
            "actual_column": actual_column,
            "target_column": target_column,
            "group_by": list(groups),
        },
        assumptions=(
            "target_is_baseline",
            "actual_is_comparison",
            "missing_never_zero_coerced",
            "zero_baseline_percentage_undefined",
        ),
        limits=policy,
        original=frame,
    )


def _as_number(value: Any, side: str) -> float:
    """``float(value)`` for real numbers only (NUM-023): no text, bytes or booleans."""
    if isinstance(value, (bool, np.bool_, str, bytes, bytearray)) or not isinstance(
        value, (numbers.Real, Decimal)
    ):
        raise ValidationError(
            f"{side} must be numeric, got {type(value).__name__}; "
            "text, bytes and booleans are not numbers."
        )
    return float(value)


def _finite_or_none(value: float | None) -> float | None:
    return value if value is not None and math.isfinite(value) else None


def _nonfinite(base: float | None, comp: float | None) -> ChangeComputation:
    return ChangeComputation(
        _finite_or_none(base),
        _finite_or_none(comp),
        None,
        None,
        STATUS_UNDEFINED_NONFINITE,
        STATUS_UNDEFINED_NONFINITE,
    )


def _compute_pair(baseline: Any, comparison: Any) -> ChangeComputation:
    warnings: list[str] = []
    b_miss = _is_missing(baseline)
    c_miss = _is_missing(comparison)
    base = None if b_miss else _as_number(baseline, "baseline")
    comp = None if c_miss else _as_number(comparison, "comparison")
    if b_miss and c_miss:
        return ChangeComputation(
            None,
            None,
            None,
            None,
            STATUS_UNDEFINED_MISSING_BOTH,
            STATUS_UNDEFINED_MISSING_BOTH,
        )
    if b_miss:
        return ChangeComputation(
            None,
            _finite_or_none(comp),
            None,
            None,
            STATUS_UNDEFINED_MISSING_BASELINE,
            STATUS_UNDEFINED_MISSING_BASELINE,
        )
    if c_miss:
        return ChangeComputation(
            _finite_or_none(base),
            None,
            None,
            None,
            STATUS_UNDEFINED_MISSING_COMPARISON,
            STATUS_UNDEFINED_MISSING_COMPARISON,
        )
    assert base is not None and comp is not None  # both present past the checks above
    # NUM-010: inf/NaN inputs and overflowing results are never "valid".
    if not (math.isfinite(base) and math.isfinite(comp)):
        return _nonfinite(base, comp)
    abs_change = comp - base
    if not math.isfinite(abs_change):
        return _nonfinite(base, comp)
    abs_status = STATUS_VALID
    if base == 0.0:
        return ChangeComputation(
            base,
            comp,
            abs_change,
            None,
            abs_status,
            STATUS_UNDEFINED_ZERO_BASELINE,
            warnings=tuple(warnings),
        )
    if base < 0.0:
        warnings.append(_NEG_BASELINE_WARNING)
    pct = 100.0 * abs_change / base
    if not math.isfinite(pct):
        return ChangeComputation(
            base,
            comp,
            abs_change,
            None,
            abs_status,
            STATUS_UNDEFINED_NONFINITE,
            warnings=tuple(warnings),
        )
    return ChangeComputation(
        base,
        comp,
        abs_change,
        pct,
        abs_status,
        STATUS_VALID,
        warnings=tuple(warnings),
    )


def _finalize_comparison_frame(
    joined: pd.DataFrame,
    *,
    operation_id: str,
    group_columns: tuple[str, ...],
    input_fingerprint: str,
    input_row_count: int,
    comparison_incomplete: bool,
    baseline_incomplete: bool,
    parameters: Mapping[str, Any],
    assumptions: tuple[str, ...],
    limits: TemporalLimits,
    original: pd.DataFrame,
    missing_value_cells: int = 0,
) -> ComparisonResult:
    if joined is original:
        raise ValidationError("Comparison must not mutate the caller frame object.")

    warnings: list[str] = []
    if comparison_incomplete or baseline_incomplete:
        warnings.append(_INCOMPLETE_WARNING)
    if missing_value_cells:
        warnings.append(f"{_PARTIAL_COVERAGE_WARNING}:{missing_value_cells}")

    abs_vals: list[float | None] = []
    pct_vals: list[float | None] = []
    abs_status: list[str] = []
    pct_status: list[str] = []
    row_warnings: list[str] = []

    for _, row in joined.iterrows():
        pair = _compute_pair(row.get("baseline_value"), row.get("comparison_value"))
        abs_vals.append(pair.absolute_change)
        pct_vals.append(pair.percentage_change)
        abs_status.append(pair.absolute_status)
        pct_status.append(pair.percentage_status)
        if pair.warnings:
            row_warnings.extend(pair.warnings)

    out = joined.copy()
    out["absolute_change"] = abs_vals
    out["percentage_change"] = pct_vals
    out["absolute_status"] = abs_status
    out["percentage_status"] = pct_status
    out["comparison_fairness"] = (
        "incomplete"
        if (comparison_incomplete or baseline_incomplete)
        else "equivalent_periods"
    )

    sort_cols = [c for c in ("comparison_period", "baseline_period", *group_columns) if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    if limits.max_groups is not None and len(out) > limits.max_groups:
        raise TrendsResourceLimitError(
            f"Comparison output rows exceed max_groups ({len(out)} > {limits.max_groups}).",
            limit_name="max_groups",
            configured_limit=limits.max_groups,
            observed_value=int(len(out)),
        )

    valid_pct = sum(1 for s in pct_status if s == STATUS_VALID)
    undefined_pct = len(pct_status) - valid_pct
    if any(w == _NEG_BASELINE_WARNING for w in row_warnings):
        warnings.append(_NEG_BASELINE_WARNING)
    # groups appearing/disappearing
    if "baseline_value" in out.columns and out["baseline_value"].isna().any():
        warnings.append("groups_or_periods_missing_baseline")
    if "comparison_value" in out.columns and out["comparison_value"].isna().any():
        warnings.append("groups_or_periods_missing_comparison")

    metrics = MappingProxyType(
        {
            "input_rows": int(input_row_count),
            "output_rows": int(len(out)),
            "valid_percentage_count": int(valid_pct),
            "undefined_percentage_count": int(undefined_pct),
            "negative_baseline_rows": int(
                sum(1 for w in row_warnings if w == _NEG_BASELINE_WARNING)
            ),
            "missing_value_rows": int(missing_value_cells),
        }
    )
    # Drop internal join helpers if present
    for col in list(out.columns):
        if str(col).startswith("_"):
            out = out.drop(columns=[col])

    return ComparisonResult(
        frame=out,
        operation_id=operation_id,
        parameters=MappingProxyType(dict(parameters)),
        input_fingerprint=input_fingerprint,
        output_fingerprint=dataset_fingerprint(out),
        input_row_count=input_row_count,
        output_row_count=int(len(out)),
        valid_percentage_count=int(valid_pct),
        undefined_percentage_count=int(undefined_pct),
        warnings=tuple(dict.fromkeys(warnings)),
        metrics=metrics,
        assumptions=assumptions,
    )


def _align(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    left_on: Sequence[str],
    right_on: Sequence[str],
    limits: TemporalLimits,
    how: str = "left",
) -> pd.DataFrame:
    transform_limits = TransformLimits(
        max_rows=limits.max_rows,
        max_columns=limits.max_columns,
        max_cells=limits.max_cells,
    )
    operation = join_tables_operation(
        left_on=list(left_on),
        right_on=list(right_on),
        how=how,
        null_keys="drop",
        duplicate_keys="allow",
        collisions="suffix",
        suffixes=("_cmp", "_base"),
    )
    result = apply_join(left, right, operation, limits=transform_limits)
    return result.frame


def _require_numeric_values(series: pd.Series, column: str) -> None:
    """Refuse text, bytes and booleans in a value column (missing values are allowed)."""
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        raise ValidationError(f"Column {column!r} must be numeric; booleans are not summed.")
    if pd.api.types.is_numeric_dtype(dtype):
        return
    for value in series.tolist():
        if not _is_missing(value):
            _as_number(value, f"Column {column!r}")


def _side_totals(
    part: pd.DataFrame,
    columns: Sequence[str],
    groups: Sequence[str],
) -> tuple[pd.DataFrame, int]:
    """Sum ``columns`` per group; a total with any missing input is NaN, not a partial sum.

    Returns the totals frame and the number of missing cells (NUM-008). An
    empty ungrouped side gives one NA row, as before.
    """
    cols = list(columns)
    missing = part[cols].isna()
    missing_cells = int(missing.to_numpy().sum())
    if groups:
        keys = [part[name] for name in groups]
        grouped = part.groupby(keys, dropna=False, sort=False, observed=True)
        totals = grouped[cols].sum(min_count=1)
        incomplete = missing.groupby(keys, dropna=False, sort=False, observed=True).any()
        totals = totals.astype(float).mask(incomplete.reindex(totals.index).fillna(False))
        return totals.reset_index(), missing_cells
    row: dict[str, Any] = {}
    for name in cols:
        if len(part) == 0:
            row[name] = pd.NA
        elif bool(missing[name].any()):
            row[name] = float("nan")
        else:
            row[name] = float(part[name].sum(min_count=1))
    return pd.DataFrame({name: [value] for name, value in row.items()}), missing_cells


def _shift_period_label(label: str, spec: PeriodSpec, steps: int) -> str:
    period = pd.Period(label, freq=spec.pandas_freq())
    return str(period + steps)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _require_frame(frame: pd.DataFrame) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise ValidationError(
            f"A pandas DataFrame is required, got {type(frame).__name__}."
        )


def _require_columns(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = missing_labels(frame.columns, columns, name="column")
    if missing:
        raise SchemaError(f"Missing required columns: {missing}.")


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


def _unique_names(
    names: Sequence[str],
    *,
    field: str,
    allow_empty: bool,
) -> tuple[str, ...]:
    if not isinstance(names, Sequence) or isinstance(names, (str, bytes)):
        raise ValidationError(f"{field} must be a sequence of strings.")
    cleaned: list[str] = []
    seen: set[str] = set()
    for name in names:
        if not isinstance(name, str) or not name:
            raise ValidationError(f"{field} entries must be non-empty strings.")
        if name in seen:
            raise ValidationError(f"Duplicate {field} entry {name!r}.")
        seen.add(name)
        cleaned.append(name)
    if not cleaned and not allow_empty:
        raise ValidationError(f"{field} must not be empty.")
    return tuple(cleaned)
