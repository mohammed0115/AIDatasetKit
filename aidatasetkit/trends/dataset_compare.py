"""Dataset A vs B numeric/schema comparison report (G5-10).

Goes beyond fingerprint equality: shared-column descriptive deltas with
structured undefined statuses. Does not implement G7 relationship discovery.
"""

from __future__ import annotations

import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from aidatasetkit.core.arguments import is_option, require_instance, require_label_list
from aidatasetkit.core.exceptions import (
    SchemaError,
    TrendsResourceLimitError,
    ValidationError,
)
from aidatasetkit.core.fingerprint import dataset_fingerprint, schema_fingerprint
from aidatasetkit.statistics import StatisticsEngine
from aidatasetkit.trends.compare import absolute_change, percentage_change
from aidatasetkit.trends.types import TemporalLimits

__all__ = [
    "COMPARE_DATASETS",
    "DatasetComparisonResult",
    "compare_datasets",
]

COMPARE_DATASETS = "compare_datasets"


def _empty_metrics() -> Mapping[str, int]:
    return MappingProxyType({})


@dataclass(frozen=True, slots=True)
class DatasetComparisonResult:
    frame: pd.DataFrame
    operation_id: str
    parameters: Mapping[str, Any]
    left_fingerprint: str
    right_fingerprint: str
    left_schema_fingerprint: str
    right_schema_fingerprint: str
    fingerprints_equal: bool
    schemas_equal: bool
    left_row_count: int
    right_row_count: int
    warnings: tuple[str, ...] = ()
    metrics: Mapping[str, int] = field(default_factory=_empty_metrics)
    assumptions: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "parameters": dict(self.parameters),
            "left_fingerprint": self.left_fingerprint,
            "right_fingerprint": self.right_fingerprint,
            "left_schema_fingerprint": self.left_schema_fingerprint,
            "right_schema_fingerprint": self.right_schema_fingerprint,
            "fingerprints_equal": self.fingerprints_equal,
            "schemas_equal": self.schemas_equal,
            "left_row_count": self.left_row_count,
            "right_row_count": self.right_row_count,
            "warnings": list(self.warnings),
            "metrics": dict(self.metrics),
            "assumptions": list(self.assumptions),
            "kind": "calculated_statistic",
        }


def compare_datasets(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    value_columns: Sequence[str] | None = None,
    statistic: str = "mean",
    left_label: str = "A",
    right_label: str = "B",
    limits: TemporalLimits | None = None,
) -> DatasetComparisonResult:
    """Compare two datasets: schema/fingerprint identity plus numeric deltas.

    ``statistic`` is one of mean/sum/count applied per shared numeric column.
    Missing columns on either side are reported; values are never zero-filled.
    Columns are matched by text; see :func:`_match_columns` (``SchemaError``).
    """
    if not isinstance(left, pd.DataFrame) or not isinstance(right, pd.DataFrame):
        raise ValidationError("compare_datasets requires two pandas DataFrames.")
    if not is_option(statistic, {"mean", "sum", "count"}, name="statistic"):
        raise ValidationError("statistic must be one of mean/sum/count.")
    policy = (
        TemporalLimits()
        if limits is None
        else require_instance(limits, TemporalLimits, name="limits")
    )
    _enforce(left, policy, "left")
    _enforce(right, policy, "right")

    left_fp = dataset_fingerprint(left)
    right_fp = dataset_fingerprint(right)
    left_schema = schema_fingerprint(left)
    right_schema = schema_fingerprint(right)

    shared, only_left, only_right, by_text = _match_columns(left, right)

    if value_columns is None:
        candidates = shared
    else:
        candidates = require_label_list(value_columns, name="value_columns")
        for name in candidates:
            if name not in left.columns or name not in right.columns:
                raise ValidationError(
                    f"value column {name!r} must exist on both datasets."
                )

    warnings: list[str] = []
    if only_left:
        warnings.append(f"columns_only_in_{left_label}:{len(only_left)}")
    if only_right:
        warnings.append(f"columns_only_in_{right_label}:{len(only_right)}")

    rows: list[dict[str, Any]] = []
    for col in candidates:
        label = by_text.get(col, col)  # a shared text name back to its real label
        if not (
            pd.api.types.is_numeric_dtype(left[label])
            and pd.api.types.is_numeric_dtype(right[label])
        ):
            continue
        left_stat = _stat(left[label], statistic)
        right_stat = _stat(right[label], statistic)
        pair = percentage_change(left_stat, right_stat)
        abs_pair = absolute_change(left_stat, right_stat)
        rows.append(
            {
                "column": col,
                "statistic": statistic,
                f"{left_label}_value": left_stat,
                f"{right_label}_value": right_stat,
                "absolute_change": abs_pair.absolute_change,
                "percentage_change": pair.percentage_change,
                "absolute_status": abs_pair.absolute_status,
                "percentage_status": pair.percentage_status,
                "kind": "calculated_statistic",
            }
        )

    # Always include a shape row for the comparison report
    shape_pair = absolute_change(float(len(left)), float(len(right)))
    rows.insert(
        0,
        {
            "column": "__row_count__",
            "statistic": "count",
            f"{left_label}_value": float(len(left)),
            f"{right_label}_value": float(len(right)),
            "absolute_change": shape_pair.absolute_change,
            "percentage_change": percentage_change(
                float(len(left)), float(len(right))
            ).percentage_change,
            "absolute_status": shape_pair.absolute_status,
            "percentage_status": percentage_change(
                float(len(left)), float(len(right))
            ).percentage_status,
            "kind": "observed_fact",
        },
    )

    out = pd.DataFrame(rows)
    return DatasetComparisonResult(
        frame=out,
        operation_id=COMPARE_DATASETS,
        parameters=MappingProxyType(
            {
                "statistic": statistic,
                "value_columns": None if value_columns is None else list(value_columns),
                "left_label": left_label,
                "right_label": right_label,
                "shared_column_count": len(shared),
                "only_left_columns": only_left,
                "only_right_columns": only_right,
            }
        ),
        left_fingerprint=left_fp,
        right_fingerprint=right_fp,
        left_schema_fingerprint=left_schema,
        right_schema_fingerprint=right_schema,
        fingerprints_equal=left_fp == right_fp,
        schemas_equal=left_schema == right_schema,
        left_row_count=int(len(left)),
        right_row_count=int(len(right)),
        warnings=tuple(warnings),
        metrics=MappingProxyType(
            {
                "left_rows": int(len(left)),
                "right_rows": int(len(right)),
                "compared_metric_rows": int(len(out)),
            }
        ),
        assumptions=(
            "not_g7_relationship_discovery",
            "numeric_stats_via_g4_statistics_engine",
            "missing_never_zero_coerced",
            "descriptive_not_causal",
        ),
    )


def _match_columns(
    left: pd.DataFrame, right: pd.DataFrame
) -> tuple[list[str], list[str], list[str], dict[str, Any]]:
    """Shared, left-only and right-only column texts, and each text's real label.

    Columns are matched by text. Two distinct labels that read the same
    (``0`` and ``"0"``, on one side or across the two) would be matched or
    reported as one column, so they are refused (NEW-R5B-003, R5-C). With no
    such pair, matching by text is matching by label, and a shared text is read
    back through the map (a column ``0`` on both sides is compared, not a
    ``KeyError``). A repeated label is not a collision here.

    Raises:
        SchemaError: Two distinct column labels share a text form.
    """
    by_text: dict[str, Any] = {}
    for side, frame in (("left", left), ("right", right)):
        for label in frame.columns:
            text = str(label)
            first = by_text.setdefault(text, label)
            if not _same_label(first, label):
                raise SchemaError(
                    f"compare_datasets matches columns by text, and labels {first!r} "
                    f"and {label!r} ({side}) both read {text!r}. Rename one so the "
                    "columns are not merged."
                )
    left_cols = {str(c) for c in left.columns}
    right_cols = {str(c) for c in right.columns}
    return (
        sorted(left_cols & right_cols),
        sorted(left_cols - right_cols),
        sorted(right_cols - left_cols),
        by_text,
    )


def _same_label(a: Any, b: Any) -> bool:
    """Whether two labels with the same text are one label (``0`` and ``numpy.int64(0)``)."""
    if type(a) is type(b) or (isinstance(a, str) and isinstance(b, str)):
        return True
    numeric = (
        isinstance(a, numbers.Number)
        and isinstance(b, numbers.Number)
        and not isinstance(a, (bool, np.bool_))
        and not isinstance(b, (bool, np.bool_))
    )
    return numeric


def _stat(series: pd.Series, statistic: str) -> float | None:
    values = pd.to_numeric(series, errors="coerce").dropna()
    values = values[values.apply(lambda v: float("-inf") < float(v) < float("inf"))]
    if statistic == "count":
        return float(len(values))
    if len(values) == 0:
        return None
    engine = StatisticsEngine(values.to_numpy(dtype=float), nan_policy="omit")
    if statistic == "mean":
        return float(engine.mean())
    return float(values.sum())


def _enforce(frame: pd.DataFrame, limits: TemporalLimits, role: str) -> None:
    rows = int(len(frame))
    cols = int(frame.shape[1])
    cells = rows * cols
    if limits.max_rows is not None and rows > limits.max_rows:
        raise TrendsResourceLimitError(
            f"{role} exceeds max_rows ({rows} > {limits.max_rows}).",
            limit_name="max_rows",
            configured_limit=limits.max_rows,
            observed_value=rows,
        )
    if limits.max_columns is not None and cols > limits.max_columns:
        raise TrendsResourceLimitError(
            f"{role} exceeds max_columns ({cols} > {limits.max_columns}).",
            limit_name="max_columns",
            configured_limit=limits.max_columns,
            observed_value=cols,
        )
    if limits.max_cells is not None and cells > limits.max_cells:
        raise TrendsResourceLimitError(
            f"{role} exceeds max_cells ({cells} > {limits.max_cells}).",
            limit_name="max_cells",
            configured_limit=limits.max_cells,
            observed_value=cells,
        )
