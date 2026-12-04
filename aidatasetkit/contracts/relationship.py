"""Declared multi-dataset relationships and validation (G7-W2).

Validates relationship contracts between two frames without mutating them and
without executing a join. Join execution remains :func:`aidatasetkit.transform.apply_join`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
import weakref
from types import MappingProxyType
from typing import Any

import pandas as pd

from aidatasetkit.core.arguments import require_label_list
from aidatasetkit.core.exceptions import ValidationError

__all__ = [
    "Cardinality",
    "EmptyInputPolicy",
    "KeyCompatibilityPolicy",
    "RelationshipContract",
    "RelationshipStatus",
    "RelationshipValidationReport",
    "RelationshipViolation",
    "RelationshipViolationCode",
    "SchemaCompatibilityPolicy",
    "check_dataset_schema_compatibility",
    "is_issued_report",
    "validate_relationship",
]


class Cardinality(StrEnum):
    """Declared relationship cardinality (not inferred trust)."""

    ONE_TO_ONE = "one_to_one"
    ONE_TO_MANY = "one_to_many"
    MANY_TO_ONE = "many_to_one"
    MANY_TO_MANY = "many_to_many"


class RelationshipStatus(StrEnum):
    """Machine-readable relationship validation outcome."""

    VERIFIED = "verified"
    INVALID = "invalid"
    EMPTY_VALID = "empty_valid"
    INSUFFICIENT = "insufficient"
    UNSUPPORTED = "unsupported"


class RelationshipViolationCode(StrEnum):
    MISSING_KEY_COLUMN = "missing_key_column"
    KEY_LENGTH_MISMATCH = "key_length_mismatch"
    KEY_DTYPE_INCOMPATIBLE = "key_dtype_incompatible"
    NULL_KEYS_PRESENT = "null_keys_present"
    DUPLICATE_KEYS_LEFT = "duplicate_keys_left"
    DUPLICATE_KEYS_RIGHT = "duplicate_keys_right"
    CARDINALITY_VIOLATION = "cardinality_violation"
    ORPHAN_LEFT = "orphan_left"
    ORPHAN_RIGHT = "orphan_right"
    SCHEMA_INCOMPATIBLE = "schema_incompatible"
    EMPTY_INPUT_INVALID = "empty_input_invalid"
    COMPOSITE_KEY_INCONSISTENT = "composite_key_inconsistent"


class EmptyInputPolicy(StrEnum):
    """How empty frames with otherwise valid schemas are treated."""

    ALLOW = "allow"
    REFUSE = "refuse"


class KeyCompatibilityPolicy(StrEnum):
    """Join-key dtype compatibility (no silent coercion)."""

    STRICT = "strict"


class SchemaCompatibilityPolicy(StrEnum):
    """Cross-dataset schema compatibility for shared non-key columns."""

    KEYS_ONLY = "keys_only"
    SHARED_COLUMNS = "shared_columns"


@dataclass(frozen=True, slots=True)
class RelationshipViolation:
    code: RelationshipViolationCode
    field_path: str
    message: str
    count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": str(self.code),
            "field_path": self.field_path,
            "message": self.message,
            "count": int(self.count),
        }


@dataclass(frozen=True, slots=True)
class RelationshipContract:
    """Declared relationship between two datasets (G7-W2).

    Declared cardinality is never treated as observed truth until validated.

    ``duplicate_keys`` defaults to ``"auto"``, resolved from the declared
    cardinality when the contract is built (NUM-024): ``"allow"`` for
    ``one_to_many`` and ``many_to_one``, whose "many" side is expected to
    repeat keys while the "one" side is still required to be unique by the
    cardinality check; ``"error"`` for ``one_to_one`` and ``many_to_many``
    (a many-to-many join stays an explicit opt-in). The attribute and
    :meth:`to_dict` hold the resolved policy. An explicit ``"allow"`` /
    ``"error"`` is kept as given.
    """

    left_on: tuple[str, ...]
    right_on: tuple[str, ...]
    cardinality: Cardinality
    how: str = "inner"
    null_keys: str = "error"
    duplicate_keys: str = "auto"
    collisions: str = "suffix"
    suffixes: tuple[str, str] = ("_x", "_y")
    empty_input: EmptyInputPolicy = EmptyInputPolicy.ALLOW
    key_compatibility: KeyCompatibilityPolicy = KeyCompatibilityPolicy.STRICT
    schema_compatibility: SchemaCompatibilityPolicy = SchemaCompatibilityPolicy.KEYS_ONLY
    require_referential_integrity: bool = False
    left_label: str = "left"
    right_label: str = "right"

    def __post_init__(self) -> None:
        if not self.left_on or not self.right_on:
            raise ValidationError("left_on and right_on must be non-empty.")
        if len(self.left_on) != len(self.right_on):
            raise ValidationError("left_on and right_on must have the same length.")
        if len(set(self.left_on)) != len(self.left_on):
            raise ValidationError("left_on must not contain duplicates.")
        if len(set(self.right_on)) != len(self.right_on):
            raise ValidationError("right_on must not contain duplicates.")
        if self.how not in {"inner", "left", "right", "outer"}:
            raise ValidationError("how must be one of inner/left/right/outer.")
        if self.null_keys not in {"drop", "error"}:
            raise ValidationError("null_keys must be 'drop' or 'error'.")
        if self.duplicate_keys == "auto":
            resolved = (
                "allow"
                if self.cardinality in {Cardinality.ONE_TO_MANY, Cardinality.MANY_TO_ONE}
                else "error"
            )
            object.__setattr__(self, "duplicate_keys", resolved)
        if self.duplicate_keys not in {"allow", "error"}:
            raise ValidationError("duplicate_keys must be 'auto', 'allow' or 'error'.")
        if self.collisions not in {"error", "suffix"}:
            raise ValidationError("collisions must be 'error' or 'suffix'.")
        if self.suffixes[0] == self.suffixes[1]:
            raise ValidationError("suffixes must differ.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "left_on": list(self.left_on),
            "right_on": list(self.right_on),
            "cardinality": str(self.cardinality),
            "how": self.how,
            "null_keys": self.null_keys,
            "duplicate_keys": self.duplicate_keys,
            "collisions": self.collisions,
            "suffixes": list(self.suffixes),
            "empty_input": str(self.empty_input),
            "key_compatibility": str(self.key_compatibility),
            "schema_compatibility": str(self.schema_compatibility),
            "require_referential_integrity": self.require_referential_integrity,
            "left_label": self.left_label,
            "right_label": self.right_label,
            "kind": "declared_relationship",
        }


def _empty_metrics() -> Mapping[str, int]:
    return MappingProxyType({})


@dataclass(frozen=True, slots=True, weakref_slot=True)
class RelationshipValidationReport:
    status: RelationshipStatus
    contract: RelationshipContract
    declared_cardinality: str
    observed_cardinality: str | None
    left_row_count: int
    right_row_count: int
    left_unique_keys: int
    right_unique_keys: int
    left_duplicate_key_rows: int
    right_duplicate_key_rows: int
    left_null_key_rows: int
    right_null_key_rows: int
    matched_key_count: int
    left_orphan_rows: int
    right_orphan_rows: int
    projected_join_rows: int | None
    violations: tuple[RelationshipViolation, ...] = ()
    warnings: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    metrics: Mapping[str, int] = field(default_factory=_empty_metrics)
    limitations: tuple[str, ...] = ()

    @property
    def is_valid(self) -> bool:
        return self.status in {
            RelationshipStatus.VERIFIED,
            RelationshipStatus.EMPTY_VALID,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": str(self.status),
            "kind": "relationship_validation",
            "contract": self.contract.to_dict(),
            "declared_cardinality": self.declared_cardinality,
            "observed_cardinality": self.observed_cardinality,
            "left_row_count": self.left_row_count,
            "right_row_count": self.right_row_count,
            "left_unique_keys": self.left_unique_keys,
            "right_unique_keys": self.right_unique_keys,
            "left_duplicate_key_rows": self.left_duplicate_key_rows,
            "right_duplicate_key_rows": self.right_duplicate_key_rows,
            "left_null_key_rows": self.left_null_key_rows,
            "right_null_key_rows": self.right_null_key_rows,
            "matched_key_count": self.matched_key_count,
            "left_orphan_rows": self.left_orphan_rows,
            "right_orphan_rows": self.right_orphan_rows,
            "projected_join_rows": self.projected_join_rows,
            "violations": [v.to_dict() for v in self.violations],
            "warnings": list(self.warnings),
            "assumptions": list(self.assumptions),
            "metrics": dict(self.metrics),
            "limitations": list(self.limitations),
        }


def check_dataset_schema_compatibility(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    left_on: Sequence[str],
    right_on: Sequence[str],
    policy: SchemaCompatibilityPolicy = SchemaCompatibilityPolicy.KEYS_ONLY,
) -> tuple[RelationshipViolation, ...]:
    """General multi-dataset schema compatibility (G7-04).

    Extends beyond train/predict column checks: join keys must exist with
    compatible dtypes; optional shared non-key columns must agree on dtype kind.
    Never silently coerces identifiers.
    """
    if not isinstance(left, pd.DataFrame) or not isinstance(right, pd.DataFrame):
        raise ValidationError("schema compatibility requires two pandas DataFrames.")
    violations: list[RelationshipViolation] = []
    left_keys = tuple(require_label_list(left_on, name="left_on"))
    right_keys = tuple(require_label_list(right_on, name="right_on"))
    if len(left_keys) != len(right_keys):
        violations.append(
            RelationshipViolation(
                code=RelationshipViolationCode.KEY_LENGTH_MISMATCH,
                field_path="keys",
                message="Paired key lists differ in length.",
            )
        )
        return tuple(violations)
    for lcol, rcol in zip(left_keys, right_keys, strict=True):
        if lcol not in left.columns:
            violations.append(
                RelationshipViolation(
                    code=RelationshipViolationCode.MISSING_KEY_COLUMN,
                    field_path=f"left.{lcol}",
                    message="Left key column is missing.",
                )
            )
        if rcol not in right.columns:
            violations.append(
                RelationshipViolation(
                    code=RelationshipViolationCode.MISSING_KEY_COLUMN,
                    field_path=f"right.{rcol}",
                    message="Right key column is missing.",
                )
            )
        if lcol in left.columns and rcol in right.columns:
            if not _dtype_kinds_compatible(left[lcol], right[rcol]):
                violations.append(
                    RelationshipViolation(
                        code=RelationshipViolationCode.KEY_DTYPE_INCOMPATIBLE,
                        field_path=f"keys.{lcol}->{rcol}",
                        message=(
                            "Paired key dtypes are incompatible; no silent coercion "
                            "(e.g. string '001' vs numeric 1)."
                        ),
                    )
                )
            if _timezone_incompatible(left[lcol], right[rcol]):
                violations.append(
                    RelationshipViolation(
                        code=RelationshipViolationCode.KEY_DTYPE_INCOMPATIBLE,
                        field_path=f"keys.{lcol}->{rcol}",
                        message="Paired datetime keys have incompatible timezone awareness.",
                    )
                )
    if policy is SchemaCompatibilityPolicy.SHARED_COLUMNS:
        shared = (set(map(str, left.columns)) & set(map(str, right.columns))) - set(
            left_keys
        ) - set(right_keys)
        for name in sorted(shared):
            if not _dtype_kinds_compatible(left[name], right[name]):
                violations.append(
                    RelationshipViolation(
                        code=RelationshipViolationCode.SCHEMA_INCOMPATIBLE,
                        field_path=f"shared.{name}",
                        message="Shared non-key column dtype kinds differ.",
                    )
                )
    return tuple(violations)


def validate_relationship(
    left: pd.DataFrame,
    right: pd.DataFrame,
    contract: RelationshipContract,
) -> RelationshipValidationReport:
    """Validate a declared relationship without joining (G7-01/03/04/12)."""
    if not isinstance(left, pd.DataFrame) or not isinstance(right, pd.DataFrame):
        raise ValidationError("validate_relationship requires two pandas DataFrames.")
    if not isinstance(contract, RelationshipContract):
        raise ValidationError("validate_relationship requires a RelationshipContract.")

    violations: list[RelationshipViolation] = []
    warnings: list[str] = []
    assumptions = (
        "declared_relationship_not_auto_trusted",
        "no_silent_identifier_coercion",
        "observed_cardinality_reported_separately",
        "raw_key_values_omitted_from_evidence",
    )
    limitations: tuple[str, ...] = (
        "validation_does_not_execute_join",
        "relationship_discovery_is_g7_w3",
    )

    left_n = int(len(left))
    right_n = int(len(right))

    # G7-12 empty multi-input policy
    if left_n == 0 or right_n == 0:
        schema_v = check_dataset_schema_compatibility(
            left,
            right,
            left_on=contract.left_on,
            right_on=contract.right_on,
            policy=contract.schema_compatibility,
        )
        if schema_v:
            return _report(
                status=RelationshipStatus.INVALID,
                contract=contract,
                observed=None,
                left=left,
                right=right,
                left_unique=0,
                right_unique=0,
                left_dup_rows=0,
                right_dup_rows=0,
                left_null=0,
                right_null=0,
                matched_keys=0,
                left_orphans=0,
                right_orphans=0,
                projected=0 if contract.empty_input is EmptyInputPolicy.ALLOW else None,
                violations=schema_v
                + (
                    RelationshipViolation(
                        code=RelationshipViolationCode.EMPTY_INPUT_INVALID,
                        field_path="input",
                        message="Empty input combined with incompatible schemas.",
                    ),
                ),
                warnings=(),
                assumptions=assumptions,
                limitations=limitations,
            )
        if contract.empty_input is EmptyInputPolicy.REFUSE:
            return _report(
                status=RelationshipStatus.INVALID,
                contract=contract,
                observed=None,
                left=left,
                right=right,
                left_unique=0,
                right_unique=0,
                left_dup_rows=0,
                right_dup_rows=0,
                left_null=0,
                right_null=0,
                matched_keys=0,
                left_orphans=0,
                right_orphans=0,
                projected=None,
                violations=(
                    RelationshipViolation(
                        code=RelationshipViolationCode.EMPTY_INPUT_INVALID,
                        field_path="input",
                        message="Empty dataset refused by empty_input policy.",
                        count=int(left_n == 0) + int(right_n == 0),
                    ),
                ),
                warnings=(),
                assumptions=assumptions,
                limitations=limitations,
            )
        # Null keys on the non-empty side follow the same policy as the
        # non-empty path: 'error' is a violation the join engine would raise
        # on anyway, 'drop' is a warning and the rows are not projected
        # (NEW-R3C-001).
        empty_left_null = int(left[list(contract.left_on)].isna().any(axis=1).sum())
        empty_right_null = int(right[list(contract.right_on)].isna().any(axis=1).sum())
        empty_nulls = empty_left_null + empty_right_null
        empty_violations: tuple[RelationshipViolation, ...] = ()
        empty_warnings: tuple[str, ...] = ("empty_valid_input",)
        if empty_nulls and contract.null_keys == "error":
            empty_violations = (
                RelationshipViolation(
                    code=RelationshipViolationCode.NULL_KEYS_PRESENT,
                    field_path="keys",
                    message="Nulls present in join keys under null_keys='error'.",
                    count=empty_nulls,
                ),
            )
        elif empty_nulls:
            empty_warnings = (*empty_warnings, f"null_key_rows_present:{empty_nulls}")
        return _report(
            status=(
                RelationshipStatus.INVALID
                if empty_violations
                else RelationshipStatus.EMPTY_VALID
            ),
            contract=contract,
            observed=_observed_cardinality(True, True),
            left=left,
            right=right,
            left_unique=0,
            right_unique=0,
            left_dup_rows=0,
            right_dup_rows=0,
            left_null=empty_left_null,
            right_null=empty_right_null,
            matched_keys=0,
            left_orphans=0,
            right_orphans=0,
            projected=_empty_valid_projected(left, right, contract),
            violations=empty_violations,
            warnings=empty_warnings,
            assumptions=assumptions,
            limitations=limitations + ("empty_result_not_execution_error",),
        )

    schema_v = check_dataset_schema_compatibility(
        left,
        right,
        left_on=contract.left_on,
        right_on=contract.right_on,
        policy=contract.schema_compatibility,
    )
    violations.extend(schema_v)
    if any(
        v.code
        in {
            RelationshipViolationCode.MISSING_KEY_COLUMN,
            RelationshipViolationCode.KEY_LENGTH_MISMATCH,
        }
        for v in schema_v
    ):
        return _report(
            status=RelationshipStatus.INVALID,
            contract=contract,
            observed=None,
            left=left,
            right=right,
            left_unique=0,
            right_unique=0,
            left_dup_rows=0,
            right_dup_rows=0,
            left_null=0,
            right_null=0,
            matched_keys=0,
            left_orphans=0,
            right_orphans=0,
            projected=None,
            violations=tuple(violations),
            warnings=(),
            assumptions=assumptions,
            limitations=limitations,
        )

    left_keys = list(contract.left_on)
    right_keys = list(contract.right_on)
    left_null = int(left[left_keys].isna().any(axis=1).sum())
    right_null = int(right[right_keys].isna().any(axis=1).sum())
    if left_null or right_null:
        if contract.null_keys == "error":
            violations.append(
                RelationshipViolation(
                    code=RelationshipViolationCode.NULL_KEYS_PRESENT,
                    field_path="keys",
                    message="Nulls present in join keys under null_keys='error'.",
                    count=left_null + right_null,
                )
            )
        else:
            warnings.append(f"null_key_rows_present:{left_null + right_null}")

    left_work = left.dropna(subset=left_keys) if contract.null_keys == "drop" else left
    right_work = right.dropna(subset=right_keys) if contract.null_keys == "drop" else right

    # Composite consistency: all key parts null together already handled; partial
    # nulls after dropna removal leave only complete composites.
    left_partial = int(
        left[left_keys].isna().any(axis=1).sum() - left[left_keys].isna().all(axis=1).sum()
    )
    right_partial = int(
        right[right_keys].isna().any(axis=1).sum()
        - right[right_keys].isna().all(axis=1).sum()
    )
    if left_partial or right_partial:
        violations.append(
            RelationshipViolation(
                code=RelationshipViolationCode.COMPOSITE_KEY_INCONSISTENT,
                field_path="keys",
                message="Composite keys have partially null components.",
                count=left_partial + right_partial,
            )
        )

    left_dup_mask = left_work.duplicated(subset=left_keys, keep=False)
    right_dup_mask = right_work.duplicated(subset=right_keys, keep=False)
    left_dup_rows = int(left_dup_mask.sum())
    right_dup_rows = int(right_dup_mask.sum())
    left_unique = int(left_work.drop_duplicates(subset=left_keys).shape[0])
    right_unique = int(right_work.drop_duplicates(subset=right_keys).shape[0])
    left_unique_flag = left_dup_rows == 0
    right_unique_flag = right_dup_rows == 0

    card = contract.cardinality
    if card is Cardinality.ONE_TO_ONE and (not left_unique_flag or not right_unique_flag):
        violations.append(
            RelationshipViolation(
                code=RelationshipViolationCode.CARDINALITY_VIOLATION,
                field_path="cardinality",
                message="Declared one_to_one but duplicate keys observed.",
                count=left_dup_rows + right_dup_rows,
            )
        )
    if card is Cardinality.ONE_TO_MANY and not left_unique_flag:
        violations.append(
            RelationshipViolation(
                code=RelationshipViolationCode.CARDINALITY_VIOLATION,
                field_path="cardinality.left",
                message="Declared one_to_many requires unique left keys.",
                count=left_dup_rows,
            )
        )
    if card is Cardinality.MANY_TO_ONE and not right_unique_flag:
        violations.append(
            RelationshipViolation(
                code=RelationshipViolationCode.CARDINALITY_VIOLATION,
                field_path="cardinality.right",
                message="Declared many_to_one requires unique right keys.",
                count=right_dup_rows,
            )
        )
    if card is Cardinality.MANY_TO_MANY:
        warnings.append("many_to_many_requires_resource_protection_at_join")

    if contract.duplicate_keys == "error":
        if left_dup_rows:
            violations.append(
                RelationshipViolation(
                    code=RelationshipViolationCode.DUPLICATE_KEYS_LEFT,
                    field_path="left.keys",
                    message="Duplicate left keys refused by duplicate_keys='error'.",
                    count=left_dup_rows,
                )
            )
        if right_dup_rows:
            violations.append(
                RelationshipViolation(
                    code=RelationshipViolationCode.DUPLICATE_KEYS_RIGHT,
                    field_path="right.keys",
                    message="Duplicate right keys refused by duplicate_keys='error'.",
                    count=right_dup_rows,
                )
            )

    left_counts = left_work.groupby(left_keys, dropna=False, sort=False, observed=True).size()
    right_counts = right_work.groupby(right_keys, dropna=False, sort=False, observed=True).size()
    common = left_counts.index.intersection(right_counts.index)
    matched_keys = int(len(common))
    left_orphans = int(left_counts.reindex(left_counts.index.difference(right_counts.index)).sum())
    right_orphans = int(
        right_counts.reindex(right_counts.index.difference(left_counts.index)).sum()
    )

    if contract.require_referential_integrity:
        # FK-side orphans are violations; parent-only rows are not.
        if contract.cardinality in {Cardinality.MANY_TO_ONE, Cardinality.ONE_TO_ONE}:
            if left_orphans:
                violations.append(
                    RelationshipViolation(
                        code=RelationshipViolationCode.ORPHAN_LEFT,
                        field_path="left.keys",
                        message="Unmatched left rows violate referential integrity.",
                        count=left_orphans,
                    )
                )
        if contract.cardinality in {Cardinality.ONE_TO_MANY, Cardinality.ONE_TO_ONE}:
            if right_orphans:
                violations.append(
                    RelationshipViolation(
                        code=RelationshipViolationCode.ORPHAN_RIGHT,
                        field_path="right.keys",
                        message="Unmatched right rows violate referential integrity.",
                        count=right_orphans,
                    )
                )

    projected = _estimate_projected(
        left_counts, right_counts, common, contract.how, left_orphans, right_orphans
    )
    observed = _observed_cardinality(left_unique_flag, right_unique_flag)
    status = (
        RelationshipStatus.INVALID if violations else RelationshipStatus.VERIFIED
    )
    if not violations and matched_keys == 0 and left_n and right_n:
        warnings.append("no_matching_keys")
        limitations = limitations + ("no_matching_records_not_schema_error",)

    return _report(
        status=status,
        contract=contract,
        observed=observed,
        left=left,
        right=right,
        left_unique=left_unique,
        right_unique=right_unique,
        left_dup_rows=left_dup_rows,
        right_dup_rows=right_dup_rows,
        left_null=left_null,
        right_null=right_null,
        matched_keys=matched_keys,
        left_orphans=left_orphans,
        right_orphans=right_orphans,
        projected=projected,
        violations=tuple(violations),
        warnings=tuple(warnings),
        assumptions=assumptions,
        limitations=limitations,
    )


def _empty_valid_projected(
    left: pd.DataFrame, right: pd.DataFrame, contract: RelationshipContract
) -> int:
    """Rows the join engine returns when one side is empty (NEW-R2A-002).

    No key can match, so the result is every row of the side(s) that ``how``
    keeps. Under ``null_keys='drop'`` the engine first removes rows with a null
    key part, exactly as on the non-empty path, so those rows are not counted.
    """
    left_keys = list(contract.left_on)
    right_keys = list(contract.right_on)
    if contract.null_keys == "drop":
        left_rows = int(left[left_keys].notna().all(axis=1).sum()) if len(left) else 0
        right_rows = int(right[right_keys].notna().all(axis=1).sum()) if len(right) else 0
    else:
        left_rows, right_rows = int(len(left)), int(len(right))
    if contract.how == "inner":
        return 0
    if contract.how == "left":
        return left_rows
    if contract.how == "right":
        return right_rows
    return left_rows + right_rows


def _estimate_projected(left_counts, right_counts, common, how, left_orphans, right_orphans) -> int:
    matched = int(
        (
            left_counts.reindex(common).fillna(0) * right_counts.reindex(common).fillna(0)
        ).sum()
    )
    if how == "inner":
        return matched
    if how == "left":
        return matched + left_orphans
    if how == "right":
        return matched + right_orphans
    return matched + left_orphans + right_orphans


def _observed_cardinality(left_unique: bool, right_unique: bool) -> str:
    if left_unique and right_unique:
        return str(Cardinality.ONE_TO_ONE)
    if left_unique and not right_unique:
        return str(Cardinality.ONE_TO_MANY)
    if not left_unique and right_unique:
        return str(Cardinality.MANY_TO_ONE)
    return str(Cardinality.MANY_TO_MANY)


def _dtype_kinds_compatible(left: pd.Series, right: pd.Series) -> bool:
    lnum = pd.api.types.is_numeric_dtype(left)
    rnum = pd.api.types.is_numeric_dtype(right)
    if lnum != rnum:
        return False
    lbool = pd.api.types.is_bool_dtype(left)
    rbool = pd.api.types.is_bool_dtype(right)
    if lbool != rbool and (lbool or rbool):
        return False
    ldt = pd.api.types.is_datetime64_any_dtype(left)
    rdt = pd.api.types.is_datetime64_any_dtype(right)
    if ldt != rdt:
        return False
    return True


def _timezone_incompatible(left: pd.Series, right: pd.Series) -> bool:
    if not (
        pd.api.types.is_datetime64_any_dtype(left)
        and pd.api.types.is_datetime64_any_dtype(right)
    ):
        return False
    left_tz = getattr(left.dtype, "tz", None)
    right_tz = getattr(right.dtype, "tz", None)
    return (left_tz is None) != (right_tz is None)


def _report(
    *,
    status: RelationshipStatus,
    contract: RelationshipContract,
    observed: str | None,
    left: pd.DataFrame,
    right: pd.DataFrame,
    left_unique: int,
    right_unique: int,
    left_dup_rows: int,
    right_dup_rows: int,
    left_null: int,
    right_null: int,
    matched_keys: int,
    left_orphans: int,
    right_orphans: int,
    projected: int | None,
    violations: tuple[RelationshipViolation, ...],
    warnings: tuple[str, ...],
    assumptions: tuple[str, ...],
    limitations: tuple[str, ...],
) -> RelationshipValidationReport:
    metrics = MappingProxyType(
        {
            "violation_count": len(violations),
            "warning_count": len(warnings),
            "key_count": len(contract.left_on),
        }
    )
    report = RelationshipValidationReport(
        status=status,
        contract=contract,
        declared_cardinality=str(contract.cardinality),
        observed_cardinality=observed,
        left_row_count=int(len(left)),
        right_row_count=int(len(right)),
        left_unique_keys=left_unique,
        right_unique_keys=right_unique,
        left_duplicate_key_rows=left_dup_rows,
        right_duplicate_key_rows=right_dup_rows,
        left_null_key_rows=left_null,
        right_null_key_rows=right_null,
        matched_key_count=matched_keys,
        left_orphan_rows=left_orphans,
        right_orphan_rows=right_orphans,
        projected_join_rows=projected,
        violations=violations,
        warnings=warnings,
        assumptions=assumptions,
        metrics=metrics,
        limitations=limitations,
    )
    _ISSUED_REPORTS[id(report)] = report
    return report


#: Every report :func:`validate_relationship` produced in this process and that is
#: still alive, by ``id``. A report is frozen, so an issued report cannot be edited
#: afterwards (short of ``object.__setattr__``, which is outside the trust model).
_ISSUED_REPORTS: weakref.WeakValueDictionary[int, RelationshipValidationReport] = (
    weakref.WeakValueDictionary()
)


def is_issued_report(value: object) -> bool:
    """Whether ``value`` is a report produced by :func:`validate_relationship` here.

    This is the in-process trust model of the analytical context (RV-002): a
    report object this process's validation produced is evidence that the
    validation ran. A report constructed by hand, a ``to_dict()`` mapping, or a
    report read back from JSON is not -- its shape can be reproduced by anyone.
    Not a cryptographic guarantee: code running in the same process can do
    anything the library can.
    """
    return (
        isinstance(value, RelationshipValidationReport)
        and _ISSUED_REPORTS.get(id(value)) is value
    )
