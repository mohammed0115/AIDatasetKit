"""Relationship-validated joins that reuse the certified apply_join engine (G7-W2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from aidatasetkit.contracts.relationship import (
    RelationshipContract,
    RelationshipStatus,
    RelationshipValidationReport,
    validate_relationship,
)
from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.transform.join import JoinResult, apply_join, join_tables_operation
from aidatasetkit.transform.types import TransformLimits

__all__ = [
    "ValidatedJoinResult",
    "apply_validated_join",
]


@dataclass(frozen=True, slots=True)
class ValidatedJoinResult:
    """Join result plus relationship validation evidence."""

    join: JoinResult
    relationship: RelationshipValidationReport

    @property
    def frame(self) -> pd.DataFrame:
        return self.join.frame

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "validated_join",
            "relationship": self.relationship.to_dict(),
            "join": self.join.to_dict(),
            "assumptions": [
                "single_join_engine_apply_join",
                "relationship_validated_before_execution",
            ],
            "limitations": list(self.relationship.limitations),
        }


def apply_validated_join(
    left: pd.DataFrame,
    right: pd.DataFrame,
    contract: RelationshipContract,
    *,
    limits: TransformLimits | None = None,
) -> ValidatedJoinResult:
    """Validate the declared relationship, then execute via :func:`apply_join`.

    Does not implement a second join engine. Empty-valid relationships return an
    empty output frame with the projected schema shape (keys + non-key columns)
    without fabricating metrics.
    """
    report = validate_relationship(left, right, contract)
    if not report.is_valid:
        codes = ", ".join(sorted({str(v.code) for v in report.violations})) or "invalid"
        raise ValidationError(
            f"Relationship validation failed ({codes}); join not executed "
            "(key values omitted)."
        )

    operation = join_tables_operation(
        left_on=contract.left_on,
        right_on=contract.right_on,
        how=contract.how,
        null_keys=contract.null_keys,
        duplicate_keys=contract.duplicate_keys,
        collisions=contract.collisions,
        suffixes=contract.suffixes,
    )

    if report.status is RelationshipStatus.EMPTY_VALID:
        # Build empty output schema without materializing a cartesian product.
        empty = _empty_join_frame(left, right, contract)
        from aidatasetkit.evidence.fingerprint import dataset_fingerprint, schema_fingerprint
        from types import MappingProxyType

        join = JoinResult(
            frame=empty,
            operation=operation,
            left_row_count=int(len(left)),
            right_row_count=int(len(right)),
            output_row_count=0,
            output_column_count=int(empty.shape[1]),
            left_fingerprint=dataset_fingerprint(left),
            right_fingerprint=dataset_fingerprint(right),
            output_fingerprint=dataset_fingerprint(empty),
            left_schema_fingerprint=schema_fingerprint(left),
            right_schema_fingerprint=schema_fingerprint(right),
            output_schema_fingerprint=schema_fingerprint(empty),
            matched_row_count=0,
            left_unmatched_row_count=0,
            right_unmatched_row_count=0,
            warnings=("empty_valid_join_result",),
            metrics=MappingProxyType(
                {
                    "projected_row_count": 0,
                    "key_count": len(contract.left_on),
                    "left_null_key_rows_dropped": 0,
                    "right_null_key_rows_dropped": 0,
                }
            ),
        )
        return ValidatedJoinResult(join=join, relationship=report)

    join = apply_join(left, right, operation, limits=limits)
    return ValidatedJoinResult(join=join, relationship=report)


def _empty_join_frame(
    left: pd.DataFrame, right: pd.DataFrame, contract: RelationshipContract
) -> pd.DataFrame:
    left_on = list(contract.left_on)
    right_on = list(contract.right_on)
    cols: list[str] = list(left_on)
    # Prefer left key names; include right-only key names when they differ.
    for lcol, rcol in zip(left_on, right_on, strict=True):
        if rcol != lcol and rcol not in cols:
            cols.append(rcol)
    for c in left.columns:
        name = str(c)
        if name not in left_on and name not in cols:
            cols.append(name)
    for c in right.columns:
        name = str(c)
        if name in right_on:
            continue
        if name in cols:
            if contract.collisions == "suffix":
                cols.append(f"{name}{contract.suffixes[1]}")
            # error collisions would have failed validation earlier if both non-empty;
            # for empty frames, skip duplicate name.
        else:
            cols.append(name)
    return pd.DataFrame({c: pd.Series(dtype="object") for c in cols})
