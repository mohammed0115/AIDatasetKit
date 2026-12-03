"""Command-centre dashboard export (G12-09).

A dashboard here is a bounded, structured JSON document of panels -- line,
bar, table and KPI -- that an external front end can draw. It is not a web
application and renders nothing itself; charts as images remain the job of the
G8 renderer and ``save_chart``.

Panels consume results that were already computed by the analytical engines
(:class:`TemporalResult`, :class:`FinancialTrendResult`,
:class:`SegmentComparisonResult`, :class:`MultiValueFrequencies`). They copy
the declared columns of those results; they never recompute a statistic, so a
report and a dashboard built from the same result cannot disagree.

Defaults are conservative: only declared columns are exported, every panel
names its source operation and unit, missing values become ``null``,
non-finite numbers are refused, ordering is preserved exactly as the result
gives it, and point/panel/byte budgets are enforced before anything is written.

**Privacy contract (NEW-PRIV-002).** Values of a declared column are still
data. Group labels -- the ``series`` column of a grouped temporal or financial
result, and the categories and groups of a frequency table -- can identify
people (a series per e-mail address or phone number). They are exported as
``sha256:`` digests by default (``label_policy="digest"``); ``"clear"`` exports
them verbatim and is an explicit caller decision. Each panel records its
policy and label columns under ``privacy``. Digests of small or guessable
domains can be reversed by trying candidates; there is no minimum-group-size
suppression, so a group of one is still one record's aggregate. Dashboard
titles, notes and column names are exported as given.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.exceptions import InvalidVisualizationRequest, ValidationError
from aidatasetkit.visualization.exports import ExportResult

__all__ = [
    "DASHBOARD_SCHEMA_VERSION",
    "Dashboard",
    "DashboardLimits",
    "DashboardPanel",
    "LABEL_POLICIES",
    "build_dashboard",
    "export_dashboard_json",
    "panel_from_comparison",
    "panel_from_financial",
    "panel_from_frequencies",
    "panel_from_temporal",
]

DASHBOARD_SCHEMA_VERSION = "1.0"
_KINDS = frozenset({"line", "bar", "table", "kpi"})

#: How data-derived label values (series, categories) are exported.
LABEL_POLICIES: tuple[str, ...] = ("digest", "clear")


@dataclass(frozen=True, slots=True)
class DashboardLimits:
    max_panels: int = 50
    max_points_per_panel: int = 5_000
    max_bytes: int = 5 * 1024 * 1024

    def __post_init__(self) -> None:
        for name in ("max_panels", "max_points_per_panel", "max_bytes"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValidationError(f"DashboardLimits.{name} must be a positive integer.")


@dataclass(frozen=True, slots=True)
class DashboardPanel:
    """One panel: declared columns of an already computed result.

    ``x`` is the category/period column (``None`` for a KPI); ``y`` are the
    value columns. ``units`` maps each ``y`` column to its unit label.
    """

    panel_id: str
    title: str
    kind: str
    rows: tuple[dict[str, Any], ...]
    x: str | None
    y: tuple[str, ...]
    units: dict[str, str]
    source: dict[str, Any]
    series: str | None = None
    notes: tuple[str, ...] = ()
    privacy: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.panel_id,
            "title": self.title,
            "kind": self.kind,
            "x": self.x,
            "y": list(self.y),
            "series": self.series,
            "units": dict(self.units),
            "source": dict(self.source),
            "rows": [dict(row) for row in self.rows],
            "notes": list(self.notes),
            "privacy": dict(self.privacy),
        }


@dataclass(frozen=True, slots=True)
class Dashboard:
    title: str
    panels: tuple[DashboardPanel, ...]
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": DASHBOARD_SCHEMA_VERSION,
            "kind": "aidatasetkit_dashboard",
            "title": self.title,
            "panels": [panel.to_dict() for panel in self.panels],
            "notes": list(self.notes),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, allow_nan=False,
                          separators=(",", ":"))

    def digest(self) -> str:
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()


def _cell(value: Any, *, column: str) -> Any:
    if value is None:
        return None
    if isinstance(value, (pd.Timestamp, pd.Period)):
        return str(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if math.isnan(number):
            return None
        if math.isinf(number):
            raise ValidationError(f"Column {column!r} holds a non-finite value; it cannot be exported.")
        return number
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (int, str)):
        return value
    return str(value)


def _label_digest(value: Any) -> str:
    """Same digest form as the audit artifact (``sha256:`` + 32 hex characters)."""
    digest = hashlib.sha256(f"{type(value).__name__}:{value}".encode()).hexdigest()
    return f"sha256:{digest[:32]}"


def _check_label_policy(label_policy: str) -> None:
    if label_policy not in LABEL_POLICIES:
        raise ValidationError(f"label_policy must be one of {list(LABEL_POLICIES)}.")


def _panel(
    frame: pd.DataFrame,
    *,
    panel_id: str,
    title: str,
    kind: str,
    x: str | None,
    y: Sequence[str],
    units: dict[str, str] | None,
    source: dict[str, Any],
    series: str | None = None,
    notes: Sequence[str] = (),
    label_columns: Sequence[str] = (),
    label_policy: str = "digest",
    structural_columns: Sequence[str] = (),
) -> DashboardPanel:
    """Copy the declared columns of ``frame``.

    ``series``, every column in ``label_columns`` and every other non-numeric
    exported column hold data-derived labels and follow ``label_policy``.
    ``structural_columns`` are the producer's own vocabulary (periods, metric
    names) and are exported as they are.
    """
    _check_label_policy(label_policy)
    if kind not in _KINDS:
        raise InvalidVisualizationRequest(f"Panel kind must be one of {sorted(_KINDS)}.")
    if not isinstance(panel_id, str) or not panel_id:
        raise ValidationError("panel_id must be a non-empty string.")
    y = tuple(y)
    if not y:
        raise ValidationError("A panel needs at least one value column.")
    columns = [c for c in (series, x, *y) if c is not None]
    absent = [c for c in columns if c not in frame.columns]
    if absent:
        raise ValidationError(f"Panel {panel_id!r} references missing column(s): {absent}.")
    for column in y:
        if not pd.api.types.is_numeric_dtype(frame[column]) and kind != "table":
            raise ValidationError(f"Panel {panel_id!r} value column {column!r} must be numeric.")
    units = dict(units or {})
    unknown = [key for key in units if key not in y]
    if unknown:
        raise ValidationError(f"Units given for undeclared columns: {unknown}.")
    structural = set(structural_columns)
    text_columns = [
        c for c in columns
        if c not in structural and not pd.api.types.is_numeric_dtype(frame[c])
    ]
    labels = tuple(dict.fromkeys(
        c for c in (series, *label_columns, *text_columns) if c is not None and c not in structural
    ))
    unknown_labels = [c for c in labels if c not in columns]
    if unknown_labels:
        raise ValidationError(f"Label columns are not exported by the panel: {unknown_labels}.")
    digest = label_policy == "digest"

    def export(column: str, value: Any) -> Any:
        cell = _cell(value, column=column)
        if digest and cell is not None and column in labels:
            return _label_digest(cell)
        return cell

    rows = tuple(
        {column: export(column, value) for column, value in zip(columns, record)}
        for record in frame[columns].itertuples(index=False, name=None)
    )
    return DashboardPanel(
        panel_id=panel_id, title=title, kind=kind, rows=rows, x=x, y=y,
        units={column: units.get(column, "") for column in y}, source=source,
        series=series, notes=tuple(notes),
        privacy={"label_policy": label_policy, "label_columns": list(labels)},
    )


def panel_from_temporal(
    result: Any, *, panel_id: str, title: str, value_columns: Sequence[str],
    units: dict[str, str] | None = None, kind: str = "line", label_policy: str = "digest",
) -> DashboardPanel:
    """Line/bar panel from a G5 :class:`TemporalResult` (period on the x axis).

    A group column becomes the series; its labels follow ``label_policy``.
    """
    groups = tuple(getattr(result, "group_columns", ()))
    if len(groups) > 1:
        raise ValidationError("A temporal panel supports at most one group column as series.")
    return _panel(
        result.frame, panel_id=panel_id, title=title, kind=kind, x=result.period_column,
        y=value_columns, units=units, series=groups[0] if groups else None,
        source={"operation": result.operation_id, "output_fingerprint": result.output_fingerprint,
                "frequency": result.frequency},
        notes=tuple(result.warnings), label_policy=label_policy,
        structural_columns=(result.period_column,),
    )


def panel_from_financial(
    result: Any, *, panel_id: str, title: str,
    value_columns: Sequence[str] = ("revenue", "cost", "margin"),
    currency_unit: str | None = None,
    label_policy: str = "digest",
) -> DashboardPanel:
    """Line panel from a G12-06 :class:`FinancialTrendResult`.

    A group column becomes the series; its labels follow ``label_policy``.
    """
    unit = currency_unit or result.currency or ""
    units = {c: ("ratio" if c == "margin_ratio" else unit) for c in value_columns}
    groups = result.group_columns
    if len(groups) > 1:
        raise ValidationError("A financial panel supports at most one group column as series.")
    _check_label_policy(label_policy)
    digests: dict[str, str] = {}
    if groups and label_policy == "digest":
        # Grouped periods read "<label>|<period>": the label is data, digest it too.
        digests = {
            str(value): _label_digest(_cell(value, column=groups[0]))
            for value in result.table[groups[0]].dropna().unique()
        }

    def period_note(prefix: str, period: str) -> str:
        return f"{prefix}:" + "|".join(digests.get(part, part) for part in period.split("|"))

    period_notes = tuple(period_note("incomplete_period", p) for p in result.incomplete_periods)
    period_notes += tuple(
        period_note("zero_revenue_period", p) for p in result.zero_revenue_periods
    )
    period_notes += tuple(
        period_note("negative_revenue_period", p)
        for p in getattr(result, "negative_revenue_periods", ())
    )
    return _panel(
        result.table, panel_id=panel_id, title=title, kind="line",
        x=result.aggregation.period_column, y=value_columns, units=units,
        series=groups[0] if groups else None,
        source={"operation": "financial_trend",
                "output_fingerprint": result.aggregation.output_fingerprint,
                "frequency": result.frequency},
        # Aggregation warnings (e.g. missing_group_key_rows_kept:<n>) carry
        # counts and declared names only, as in panel_from_temporal.
        notes=tuple(result.limitations) + period_notes
        + tuple(getattr(result, "warnings", ())),
        label_policy=label_policy, structural_columns=(result.aggregation.period_column,),
    )


def panel_from_comparison(
    result: Any, *, panel_id: str, title: str, units: dict[str, str] | None = None,
) -> DashboardPanel:
    """Table panel from a G5 :class:`SegmentComparisonResult`."""
    frame = result.frame
    value_cols = ("a_value", "b_value", "absolute_change", "percentage_change")
    return _panel(
        frame, panel_id=panel_id, title=title, kind="table", x="metric", y=value_cols,
        units=units,
        source={"operation": result.operation_id, "output_fingerprint": result.output_fingerprint},
        notes=tuple(result.to_dict().get("assumptions", ())), structural_columns=("metric",),
    )


def panel_from_frequencies(
    result: Any, *, panel_id: str, title: str, measure: str = "rows",
    label_policy: str = "digest",
) -> DashboardPanel:
    """Bar panel from a G12-04 :class:`MultiValueFrequencies` table.

    The categories (x axis) and any group column are data values; both follow
    ``label_policy``. Pass ``label_policy="clear"`` to show category names.
    """
    if measure not in {"rows", "occurrences", "row_share"}:
        raise ValidationError("measure must be rows, occurrences or row_share.")
    unit = "share" if measure == "row_share" else "count"
    return _panel(
        result.table, panel_id=panel_id, title=title, kind="bar", x="value", y=(measure,),
        units={measure: unit}, series=result.group_column,
        source={"operation": "multi_value_frequencies", "column": result.split.column,
                "policy": result.split.policy.to_dict()},
        notes=tuple(result.split.limitations), label_columns=("value",),
        label_policy=label_policy,
    )


def build_dashboard(
    title: str,
    panels: Sequence[DashboardPanel],
    *,
    limits: DashboardLimits | None = None,
    notes: Sequence[str] = (),
) -> Dashboard:
    """Assemble panels in the given order and enforce the budgets."""
    limits = limits or DashboardLimits()
    if not isinstance(title, str) or not title:
        raise ValidationError("Dashboard title must be a non-empty string.")
    panels = tuple(panels)
    if not panels:
        raise ValidationError("A dashboard needs at least one panel.")
    if len(panels) > limits.max_panels:
        raise ValidationError(f"Dashboard exceeds max_panels ({len(panels)} > {limits.max_panels}).")
    ids = [panel.panel_id for panel in panels]
    if len(set(ids)) != len(ids):
        raise ValidationError("Panel ids must be unique.")
    for panel in panels:
        if len(panel.rows) > limits.max_points_per_panel:
            raise ValidationError(
                f"Panel {panel.panel_id!r} has {len(panel.rows)} rows, over "
                f"max_points_per_panel={limits.max_points_per_panel}; aggregate first."
            )
    dashboard = Dashboard(title=title, panels=panels, notes=tuple(notes))
    size = len(dashboard.to_json().encode("utf-8"))
    if size > limits.max_bytes:
        raise ValidationError(f"Dashboard is {size} bytes, over max_bytes={limits.max_bytes}.")
    return dashboard


def export_dashboard_json(dashboard: Dashboard, path: str | Path) -> ExportResult:
    """Write the dashboard as UTF-8 JSON; the result records its SHA-256."""
    if not isinstance(dashboard, Dashboard):
        raise ValidationError("export_dashboard_json requires a Dashboard.")
    target = Path(path)
    payload = dashboard.to_json()
    target.write_text(payload, encoding="utf-8")
    return ExportResult(
        kind="dashboard_json",
        status="ok",
        path=str(target),
        assumptions=(
            f"sha256={dashboard.digest()}",
            f"schema_version={DASHBOARD_SCHEMA_VERSION}",
            "Panels copy computed results; no statistic is recomputed.",
        ),
        limitations=("Structured export only; no front end is generated.",),
    )
