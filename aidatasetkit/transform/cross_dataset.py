"""Cross-dataset aggregation (G7-09) reusing apply_join + group_aggregate."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import pandas as pd

from aidatasetkit.contracts.relationship import (
    Cardinality,
    RelationshipContract,
    validate_relationship,
)
from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.evidence.fingerprint import dataset_fingerprint, schema_fingerprint
from aidatasetkit.transform.executor import apply_transform
from aidatasetkit.transform.reshape import group_aggregate_operation
from aidatasetkit.transform.types import TransformLimits
from aidatasetkit.transform.validated_join import apply_validated_join

__all__ = [
    "CROSS_DATASET_AGGREGATE",
    "CrossDatasetAggregateResult",
    "cross_dataset_aggregate",
]

CROSS_DATASET_AGGREGATE = "cross_dataset_aggregate"


def _empty_metrics() -> Mapping[str, int]:
    return MappingProxyType({})


@dataclass(frozen=True, slots=True)
class CrossDatasetAggregateResult:
    frame: pd.DataFrame
    operation_id: str
    relationship: Mapping[str, Any]
    left_fingerprint: str
    right_fingerprint: str
    output_fingerprint: str
    left_row_count: int
    right_row_count: int
    joined_row_count: int
    output_row_count: int
    analytical_grain: str
    warnings: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    metrics: Mapping[str, int] = field(default_factory=_empty_metrics)

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "kind": "cross_dataset_aggregation",
            "relationship": dict(self.relationship),
            "left_fingerprint": self.left_fingerprint,
            "right_fingerprint": self.right_fingerprint,
            "output_fingerprint": self.output_fingerprint,
            "left_row_count": self.left_row_count,
            "right_row_count": self.right_row_count,
            "joined_row_count": self.joined_row_count,
            "output_row_count": self.output_row_count,
            "analytical_grain": self.analytical_grain,
            "warnings": list(self.warnings),
            "limitations": list(self.limitations),
            "assumptions": list(self.assumptions),
            "metrics": dict(self.metrics),
        }


def cross_dataset_aggregate(
    left: pd.DataFrame,
    right: pd.DataFrame,
    contract: RelationshipContract,
    *,
    group_by: Sequence[str],
    aggregations: Sequence[Mapping[str, str]],
    fact_side: str = "right",
    limits: TransformLimits | None = None,
) -> CrossDatasetAggregateResult:
    """Join via validated relationship, then aggregate at the declared grain (G7-09).

    ``fact_side`` identifies which dataset holds the measures to aggregate.
    For one-to-many (left unique → right many), facts should be on ``right`` to
    avoid double-counting left attributes as if they were facts.
    Many-to-many relationships are refused for aggregation.
    """
    if fact_side not in {"left", "right"}:
        raise ValueError("fact_side must be 'left' or 'right'.")
    if not group_by:
        raise ValidationError("cross_dataset_aggregate requires group_by.")
    if not aggregations:
        raise ValidationError("cross_dataset_aggregate requires aggregations.")
    if contract.cardinality is Cardinality.MANY_TO_MANY:
        raise ValidationError(
            "cross_dataset_aggregate refuses many_to_many relationships "
            "(double-counting risk)."
        )

    report = validate_relationship(left, right, contract)
    if not report.is_valid:
        raise ValidationError(
            "cross_dataset_aggregate refused invalid relationship "
            "(key values omitted)."
        )

    # Grain check: facts must sit on the many side when cardinality is asymmetric.
    warnings: list[str] = []
    if (
        contract.cardinality is Cardinality.ONE_TO_MANY
        and fact_side != "right"
    ):
        raise ValidationError(
            "analytical_grain violation: one_to_many facts must use fact_side='right'."
        )
    if (
        contract.cardinality is Cardinality.MANY_TO_ONE
        and fact_side != "left"
    ):
        raise ValidationError(
            "analytical_grain violation: many_to_one facts must use fact_side='left'."
        )

    joined = apply_validated_join(left, right, contract, limits=limits)
    work = joined.frame
    # Drop duplicate fact-side identity columns when join suffixes create ambiguity.
    agg_specs = []
    for spec in aggregations:
        if "column" not in spec or "fn" not in spec or "name" not in spec:
            raise ValidationError(
                "aggregations entries require column, fn, and name."
            )
        col = spec["column"]
        if col not in work.columns:
            # Try fact-side suffix
            suffix = contract.suffixes[1] if fact_side == "right" else contract.suffixes[0]
            alt = f"{col}{suffix}"
            if alt in work.columns:
                col = alt
                warnings.append(f"aggregation_column_resolved_via_suffix:{spec['column']}")
            else:
                raise ValidationError(f"aggregation column {spec['column']!r} missing after join.")
        agg_specs.append({"column": col, "fn": spec["fn"], "name": spec["name"]})

    missing_group = [g for g in group_by if g not in work.columns]
    if missing_group:
        raise ValidationError(f"group_by columns missing after join: {missing_group}.")

    op = group_aggregate_operation(
        group_by=list(group_by),
        aggregations=agg_specs,
    )
    policy = limits if limits is not None else TransformLimits()
    result = apply_transform(work, op, limits=policy)
    out = result.frame.sort_values(list(group_by), kind="mergesort").reset_index(drop=True)

    assumptions = (
        "single_join_engine_apply_join",
        "aggregation_reuses_group_aggregate",
        "relationship_validated_before_aggregation",
        "many_to_many_refused_for_aggregation",
    )
    limitations = (
        "no_automatic_currency_or_unit_conversion",
        "caller_must_declare_fact_side_grain",
    )
    metrics = MappingProxyType(
        {
            "group_count": int(len(out)),
            "aggregation_count": len(agg_specs),
            "joined_row_count": int(len(work)),
        }
    )
    return CrossDatasetAggregateResult(
        frame=out,
        operation_id=CROSS_DATASET_AGGREGATE,
        relationship=report.to_dict(),
        left_fingerprint=dataset_fingerprint(left),
        right_fingerprint=dataset_fingerprint(right),
        output_fingerprint=dataset_fingerprint(out),
        left_row_count=int(len(left)),
        right_row_count=int(len(right)),
        joined_row_count=int(len(work)),
        output_row_count=int(len(out)),
        analytical_grain=f"fact_side={fact_side};cardinality={contract.cardinality}",
        warnings=tuple(warnings),
        limitations=limitations,
        assumptions=assumptions,
        metrics=metrics,
    )
