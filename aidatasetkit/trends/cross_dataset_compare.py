"""Cross-dataset comparison (G7-10) reusing G5 compare_datasets."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from aidatasetkit.contracts.relationship import (
    SchemaCompatibilityPolicy,
    check_dataset_schema_compatibility,
)
from aidatasetkit.core.arguments import require_label_list
from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.core.limits import KitLimits
from aidatasetkit.trends.dataset_compare import DatasetComparisonResult, compare_datasets
from aidatasetkit.trends.types import TemporalLimits

__all__ = [
    "CROSS_DATASET_COMPARE",
    "CrossDatasetCompareResult",
    "cross_dataset_compare",
]

CROSS_DATASET_COMPARE = "cross_dataset_compare"


@dataclass(frozen=True, slots=True)
class CrossDatasetCompareResult:
    comparison: DatasetComparisonResult
    schema_compatible: bool
    analytically_comparable: bool
    warnings: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()

    @property
    def frame(self) -> pd.DataFrame:
        return self.comparison.frame

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": CROSS_DATASET_COMPARE,
            "kind": "cross_dataset_comparison",
            "schema_compatible": self.schema_compatible,
            "analytically_comparable": self.analytically_comparable,
            "comparison": self.comparison.to_dict(),
            "warnings": list(self.warnings),
            "limitations": list(self.limitations),
            "assumptions": list(self.assumptions),
        }


def cross_dataset_compare(
    baseline: pd.DataFrame,
    comparison: pd.DataFrame,
    *,
    value_columns: Sequence[str] | None = None,
    statistic: str = "sum",
    baseline_label: str = "baseline",
    comparison_label: str = "comparison",
    require_schema_compatibility: bool = True,
    unit_columns: Sequence[str] | None = None,
    limits: TemporalLimits | KitLimits | None = None,
) -> CrossDatasetCompareResult:
    """Compare two datasets with explicit compatibility gates (G7-10).

    Reuses :func:`compare_datasets`. Schema compatibility is distinct from
    analytical comparability. Similarly named columns alone are insufficient.
    """
    if not isinstance(baseline, pd.DataFrame) or not isinstance(comparison, pd.DataFrame):
        raise ValidationError("cross_dataset_compare requires two pandas DataFrames.")

    warnings: list[str] = []
    # Schema gate on shared value columns when present.
    shared = sorted(set(map(str, baseline.columns)) & set(map(str, comparison.columns)))
    if not shared and require_schema_compatibility:
        raise ValidationError(
            "cross_dataset_compare: no shared columns; datasets are not schema-compatible."
        )

    key_probe = shared[:1] if shared else []
    schema_violations = (
        check_dataset_schema_compatibility(
            baseline,
            comparison,
            left_on=key_probe,
            right_on=key_probe,
            policy=SchemaCompatibilityPolicy.SHARED_COLUMNS,
        )
        if key_probe
        else ()
    )
    schema_compatible = len(schema_violations) == 0
    if require_schema_compatibility and not schema_compatible:
        raise ValidationError(
            "cross_dataset_compare refused schema-incompatible datasets "
            "(similar names alone are insufficient)."
        )

    if unit_columns:
        for col in require_label_list(unit_columns, name="unit_columns"):
            if col not in baseline.columns or col not in comparison.columns:
                raise ValidationError(
                    f"unit column {col!r} missing from baseline or comparison."
                )
            b_units = set(baseline[col].dropna().astype(str).unique())
            c_units = set(comparison[col].dropna().astype(str).unique())
            if b_units != c_units:
                raise ValidationError(
                    "cross_dataset_compare refused incompatible units "
                    "(no automatic currency/unit conversion)."
                )

    values = (
        require_label_list(value_columns, name="value_columns")
        if value_columns is not None
        else None
    )
    if values:
        missing_b = [c for c in values if c not in baseline.columns]
        missing_c = [c for c in values if c not in comparison.columns]
        if missing_b or missing_c:
            raise ValidationError(
                "cross_dataset_compare value_columns missing from one dataset; "
                "name similarity does not imply comparability."
            )

    result = compare_datasets(
        baseline,
        comparison,
        value_columns=values,
        statistic=statistic,
        left_label=baseline_label,
        right_label=comparison_label,
        limits=limits,
    )
    analytically_comparable = schema_compatible and (
        values is None or all(c in result.frame["column"].astype(str).tolist() for c in values)
        if values and "column" in result.frame.columns
        else True
    )
    if not analytically_comparable:
        warnings.append("partial_metric_coverage")

    assumptions = (
        "reuses_g5_compare_datasets",
        "schema_compatibility_distinct_from_analytical_comparability",
        "no_automatic_unit_conversion",
    )
    limitations = (
        "descriptive_comparison_not_causal",
        "caller_must_declare_comparable_metrics",
    )
    return CrossDatasetCompareResult(
        comparison=result,
        schema_compatible=schema_compatible,
        analytically_comparable=bool(analytically_comparable),
        warnings=tuple(warnings),
        limitations=limitations,
        assumptions=assumptions,
    )
