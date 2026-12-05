"""Revenue, cost and margin over time (G12-06).

Built on :func:`aggregate_by_period` (G5), which reuses the G3 group-aggregate
engine; no second aggregation engine is introduced. This module adds only the
business definitions and the guards that a plain ``sum`` does not give:

* ``margin = revenue - cost`` and ``margin_ratio = margin / revenue``.
* A period whose revenue is zero has ``margin_ratio = None`` (zero denominator),
  never ``inf``; the period is listed in ``zero_revenue_periods``.
* A period whose total revenue is negative (net refunds) also has
  ``margin_ratio = None``: ``margin / revenue`` with a negative denominator
  flips the sign and reads as a large positive margin (revenue -100, cost 50
  would give 1.5). The margin itself is kept; the period is listed in
  ``negative_revenue_periods`` (NUM-022).
* A period total is ``None`` unless every row of the period carries that
  amount: pandas ``sum`` skips missing values (and returns ``0`` for none),
  which would overstate the margin. Such periods are flagged ``incomplete``
  and margin is ``None`` there.
* Negative amounts (refunds, credits) are kept and counted, not dropped.
* Rows whose ``group_by`` key is missing are never dropped silently: by
  default (``missing_groups='keep'``) they form their own group with a null
  key, so revenue and cost totals are conserved, and the row count is
  reported in ``missing_group_key_rows`` and ``warnings``;
  ``missing_groups='refuse'`` raises :class:`ValidationError` instead.
* With ``currency_column``, every row in scope must carry the same currency;
  mixed or missing currencies are refused. Grouping by the currency column
  makes each currency its own scope. No conversion is ever performed.

Amounts are summed in IEEE-754 float64 (NUM-028). Realistic currency amounts
(cents, totals well below 2**53) are exact to about 1e-15 relative error, but
integers above 2**53 lose units (2**53 + 1 becomes 2**53) and a small margin
between two very large amounts can cancel (1e15 + 0.01 - 1e15 gives 0.0).
Use integer minor units or exact arithmetic outside the library when that
matters; this is stated in every result's ``limitations``.

Results are historical description, not forecasts or causal claims.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.arguments import missing_labels, require_label_list
from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.core.limits import KitLimits
from aidatasetkit.trends.aggregate import aggregate_by_period
from aidatasetkit.trends.types import TemporalLimits, TemporalResult

__all__ = ["FinancialTrendResult", "financial_trend"]

_LIMITATIONS = (
    "Margin is revenue minus cost as recorded; no allocation, tax or accrual adjustments.",
    "Amounts are not converted between currencies.",
    "Historical description only: not a forecast and not evidence of causation.",
    "Amounts are summed in float64: integers above 2**53 lose units and a small "
    "margin between very large amounts can cancel; use integer minor units or "
    "exact arithmetic when that matters.",
)


@dataclass(frozen=True, slots=True)
class FinancialTrendResult:
    """Per-period revenue, cost and margin with explicit data-quality flags.

    ``table`` columns: optional group columns, ``period``, ``revenue``,
    ``cost``, ``margin``, ``margin_ratio``, ``rows``, ``revenue_observed``,
    ``cost_observed``, ``incomplete`` and ``missing_period`` (``True`` for a
    calendar gap inserted with ``missing_periods='complete'``).

    ``missing_group_key_rows`` counts input rows whose group key is missing;
    they are kept as a null-keyed group (never dropped). ``warnings`` repeats
    the aggregation warnings. ``negative_revenue_periods`` lists the periods
    whose total revenue is negative; their ``margin_ratio`` is ``None``.
    """

    table: pd.DataFrame
    frequency: str
    group_columns: tuple[str, ...]
    currency: str | None
    zero_revenue_periods: tuple[str, ...]
    incomplete_periods: tuple[str, ...]
    negative_revenue_rows: int
    negative_cost_rows: int
    aggregation: TemporalResult
    limitations: tuple[str, ...] = field(default_factory=lambda: _LIMITATIONS)
    missing_group_key_rows: int = 0
    warnings: tuple[str, ...] = ()
    negative_revenue_periods: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Aggregates only (no row-level values)."""
        return {
            "frequency": self.frequency,
            "group_columns": list(self.group_columns),
            "currency": self.currency,
            "periods": [
                {key: _plain(value) for key, value in row.items()}
                for row in self.table.to_dict(orient="records")
            ],
            "zero_revenue_periods": list(self.zero_revenue_periods),
            "negative_revenue_periods": list(self.negative_revenue_periods),
            "incomplete_periods": list(self.incomplete_periods),
            "negative_revenue_rows": self.negative_revenue_rows,
            "negative_cost_rows": self.negative_cost_rows,
            "missing_group_key_rows": self.missing_group_key_rows,
            "warnings": list(self.warnings),
            "limitations": list(self.limitations),
        }


def _plain(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def financial_trend(
    frame: pd.DataFrame,
    *,
    time_column: str,
    frequency: str,
    revenue_column: str,
    cost_column: str,
    currency_column: str | None = None,
    group_by: Sequence[str] | None = None,
    missing_groups: str = "keep",
    missing_periods: str = "omit",
    limits: TemporalLimits | KitLimits | None = None,
) -> FinancialTrendResult:
    """Aggregate revenue and cost per period and derive margin safely.

    ``missing_groups`` is passed to :func:`aggregate_by_period`: ``'keep'``
    (default) keeps rows with a missing group key as a null-keyed group,
    ``'refuse'`` raises.

    Raises:
        ValidationError: missing or non-numeric amount columns, mixed or
            missing currency, a missing group key under
            ``missing_groups='refuse'``, or invalid arguments passed to the G5
            engine.
    """
    if not isinstance(frame, pd.DataFrame):
        raise ValidationError("financial_trend requires a pandas DataFrame.")
    groups = tuple(require_label_list(group_by or (), name="group_by"))
    needed = [time_column, revenue_column, cost_column, *groups]
    if currency_column is not None:
        needed.append(currency_column)
    absent = missing_labels(frame.columns, needed, name="column")
    if absent:
        raise ValidationError(f"financial_trend references missing column(s): {absent}.")
    if revenue_column == cost_column:
        raise ValidationError("revenue_column and cost_column must differ.")
    for name in (revenue_column, cost_column):
        if not pd.api.types.is_numeric_dtype(frame[name]) or pd.api.types.is_bool_dtype(frame[name]):
            raise ValidationError(
                f"Column {name!r} must be numeric; cast it explicitly first."
            )
        values = frame[name].to_numpy(dtype="float64", na_value=np.nan)
        if np.isinf(values).any():
            raise ValidationError(f"Column {name!r} contains infinite amounts.")

    currency = _single_currency(
        frame, currency_column, per_group=currency_column is not None and currency_column in groups
    )

    work = frame[[*dict.fromkeys(needed)]].copy()
    work["__row__"] = 1
    aggregation = aggregate_by_period(
        work,
        time_column=time_column,
        frequency=frequency,
        group_by=list(groups) or None,
        missing_groups=missing_groups,
        missing_periods=missing_periods,
        aggregations=[
            {"column": revenue_column, "fn": "sum", "name": "revenue"},
            {"column": cost_column, "fn": "sum", "name": "cost"},
            {"column": revenue_column, "fn": "count", "name": "revenue_observed"},
            {"column": cost_column, "fn": "count", "name": "cost_observed"},
            {"column": "__row__", "fn": "count", "name": "rows"},
        ],
        limits=limits,
    )
    table = aggregation.frame.copy()
    period = aggregation.period_column
    for name in ("rows", "revenue_observed", "cost_observed"):
        table[name] = table[name].fillna(0).astype("int64")
    table["missing_period"] = table["rows"] == 0

    # A total is known only when every row of the period carries the amount.
    observed_all_revenue = (table["rows"] > 0) & (table["revenue_observed"] == table["rows"])
    observed_all_cost = (table["rows"] > 0) & (table["cost_observed"] == table["rows"])
    revenue = table["revenue"].astype("float64").where(observed_all_revenue)
    cost = table["cost"].astype("float64").where(observed_all_cost)
    margin = revenue - cost
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = margin / revenue
    zero_revenue = revenue.eq(0) & margin.notna()
    negative_revenue = revenue.lt(0) & margin.notna()
    ratio = ratio.where(~zero_revenue & ~negative_revenue & np.isfinite(ratio))
    table["revenue"] = revenue
    table["cost"] = cost
    table["margin"] = margin
    table["margin_ratio"] = ratio
    table["incomplete"] = ~table["missing_period"] & (
        (table["revenue_observed"] < table["rows"]) | (table["cost_observed"] < table["rows"])
    )
    columns = [
        *groups, period, "revenue", "cost", "margin", "margin_ratio", "rows",
        "revenue_observed", "cost_observed", "incomplete", "missing_period",
    ]
    table = table[columns].reset_index(drop=True)

    def labels(mask: pd.Series) -> tuple[str, ...]:
        picked = table.loc[mask, [*groups, period]]
        return tuple("|".join(str(v) for v in row) for row in picked.itertuples(index=False))

    return FinancialTrendResult(
        table=table,
        frequency=frequency,
        group_columns=groups,
        currency=currency,
        zero_revenue_periods=labels(zero_revenue),
        negative_revenue_periods=labels(negative_revenue),
        incomplete_periods=labels(table["incomplete"]),
        negative_revenue_rows=int((frame[revenue_column] < 0).sum()),
        negative_cost_rows=int((frame[cost_column] < 0).sum()),
        aggregation=aggregation,
        missing_group_key_rows=int(aggregation.metrics.get("missing_group_key_rows", 0)),
        warnings=tuple(aggregation.warnings),
    )


def _single_currency(frame: pd.DataFrame, column: str | None, *, per_group: bool) -> str | None:
    """One currency in scope; when grouping by currency, each group is its own scope."""
    if column is None:
        return None
    series = frame[column]
    missing = int(series.isna().sum())
    if missing:
        raise ValidationError(
            f"Currency column {column!r} has {missing} missing value(s); amounts "
            "without a currency cannot be aggregated."
        )
    distinct = sorted({str(value) for value in series})
    if per_group:
        return None
    if len(distinct) > 1:
        raise ValidationError(
            f"Currency column {column!r} holds {len(distinct)} currencies "
            f"({', '.join(distinct)}); convert explicitly before aggregating."
        )
    return distinct[0] if distinct else None
