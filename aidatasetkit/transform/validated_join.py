"""Relationship-validated joins that reuse the certified apply_join engine (G7-W2)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import pandas as pd

from aidatasetkit.contracts.relationship import (
    RelationshipContract,
    RelationshipStatus,
    RelationshipValidationReport,
    validate_relationship,
)
from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.core.limits import KitLimits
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
    limits: TransformLimits | KitLimits | None = None,
) -> ValidatedJoinResult:
    """Validate the declared relationship, then execute via :func:`apply_join`.

    Does not implement a second join engine. An empty-valid relationship (one
    side empty, ``empty_input='allow'``) is executed by the same engine, so the
    result follows ``how``: ``inner`` gives no rows, and ``left``/``right``/
    ``outer`` keep every row of the non-empty side with null columns from the
    empty side. The result carries an ``empty_valid_join_result`` warning.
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

    join = apply_join(left, right, operation, limits=limits)
    if report.status is RelationshipStatus.EMPTY_VALID:
        # One side is empty. The join still follows ``how``: inner returns no
        # rows, while left/right/outer keep every row of the non-empty side
        # (NEW-R1C-001); the empty side contributes only its schema.
        join = replace(join, warnings=(*join.warnings, "empty_valid_join_result"))
    return ValidatedJoinResult(join=join, relationship=report)

