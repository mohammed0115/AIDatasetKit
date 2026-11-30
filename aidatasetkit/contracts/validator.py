"""Validate a DataFrame against a :class:`SchemaContract`.

The source frame is read and never modified. Violations are ordered by a fixed
key so identical inputs always produce identical reports. Cell values never
appear in messages or the report — only codes, paths, counts, and row numbers.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from pandas.api import types as pdt

from aidatasetkit.contracts.types import (
    ContractColumn,
    ContractVerdict,
    ContractViolation,
    ExpectedType,
    ExtraColumnsPolicy,
    SchemaContract,
    SchemaContractReport,
    ViolationCode,
)
from aidatasetkit.core.exceptions import SchemaError, ValidationError

__all__ = ["check_schema_contract"]

_SEVERITY_ERROR = "error"
_SEVERITY_WARNING = "warning"

_VIOLATION_ORDER = {
    ViolationCode.MISSING_REQUIRED_COLUMN: 0,
    ViolationCode.UNEXPECTED_COLUMN: 1,
    ViolationCode.WRONG_TYPE: 2,
    ViolationCode.MISSING_REQUIRED_VALUE: 3,
    ViolationCode.VALUE_NOT_ALLOWED: 4,
    ViolationCode.DUPLICATE_KEY: 5,
    ViolationCode.CONDITIONAL_REQUIRED_MISSING: 6,
}


def check_schema_contract(
    frame: pd.DataFrame,
    contract: SchemaContract,
) -> SchemaContractReport:
    """Compare ``frame`` to ``contract`` and return a structured report.

    Args:
        frame: The table to inspect. It is never modified.
        contract: The caller-declared expectations.

    Returns:
        A :class:`SchemaContractReport` with a single verdict and ordered
        violations. ``example_rows`` holds at most ``contract.max_example_rows``
        zero-based positional row numbers.
    """
    if not isinstance(frame, pd.DataFrame):
        raise ValidationError(
            f"A pandas DataFrame is required, got {type(frame).__name__}."
        )

    # Duplicate labels make frame[name] return a DataFrame, not a Series.
    # Align with core.schema: refuse before any per-column checks.
    labels = [str(label) for label in frame.columns]
    duplicates = sorted({label for label in labels if labels.count(label) > 1})
    if duplicates:
        raise SchemaError(
            f"Duplicate column labels are not supported: {duplicates}. "
            "Rename or drop them before checking a schema contract."
        )

    limit = contract.max_example_rows
    present = set(labels)
    # Preserve first-seen order for deterministic unexpected-column reporting.
    frame_columns = labels
    violations: list[ContractViolation] = []

    for column in contract.columns:
        if column.role.value == "required" and column.name not in present:
            violations.append(
                _violation(
                    ViolationCode.MISSING_REQUIRED_COLUMN,
                    column=column.name,
                    field_path=f"columns.{column.name}",
                    affected_row_count=0,
                    example_rows=(),
                    message=(
                        f"Required column {column.name!r} is missing from the table."
                    ),
                    severity=_SEVERITY_ERROR,
                )
            )

    declared = {column.name for column in contract.columns}
    unexpected = [name for name in frame_columns if name not in declared]
    if unexpected and contract.extra_columns is not ExtraColumnsPolicy.ALLOW:
        severity = (
            _SEVERITY_ERROR
            if contract.extra_columns is ExtraColumnsPolicy.REFUSE
            else _SEVERITY_WARNING
        )
        for name in unexpected:
            violations.append(
                _violation(
                    ViolationCode.UNEXPECTED_COLUMN,
                    column=name,
                    field_path=f"columns.{name}",
                    affected_row_count=0,
                    example_rows=(),
                    message=(
                        f"Column {name!r} is not declared in the schema contract "
                        f"(extra_columns={contract.extra_columns.value})."
                    ),
                    severity=severity,
                )
            )

    for column in contract.columns:
        if column.name not in present:
            continue
        series = frame[column.name]
        violations.extend(_type_violations(series, column, limit))
        if column.role.value == "required":
            violations.extend(_missing_value_violations(series, column, limit))
        if (
            column.expected_type is ExpectedType.CATEGORY
            and column.allowed_values is not None
        ):
            violations.extend(_allowed_value_violations(series, column, limit))

    declared_roles = {column.name: column.role.value for column in contract.columns}
    for part in contract.key:
        if part not in present:
            continue
        # Required columns already report missing values at columns.<name>.
        if declared_roles.get(part) == "required":
            continue
        series = frame[part]
        missing = _null_positions(series)
        if missing:
            violations.append(
                _violation(
                    ViolationCode.MISSING_REQUIRED_VALUE,
                    column=part,
                    field_path=f"key.{part}",
                    affected_row_count=len(missing),
                    example_rows=_examples(missing, limit),
                    message=(
                        f"Key column {part!r} has {len(missing)} missing value(s); "
                        "key columns must be non-null."
                    ),
                    severity=_SEVERITY_ERROR,
                )
            )

    if contract.key and all(part in present for part in contract.key):
        violations.extend(_duplicate_key_violations(frame, contract.key, limit))

    for index, rule in enumerate(contract.conditional_requirements):
        violations.extend(
            _conditional_violations(frame, present, rule, index, limit)
        )

    ordered = tuple(sorted(violations, key=_sort_key))
    verdict, reasons = _decide(ordered)
    return SchemaContractReport(
        verdict=verdict,
        verdict_reasons=reasons,
        violations=ordered,
        contract=contract.to_dict(),
        checked_row_count=int(len(frame)),
        checked_column_count=int(frame.shape[1]),
        max_example_rows=limit,
    )


def _violation(
    code: ViolationCode,
    *,
    column: str | None,
    field_path: str,
    affected_row_count: int,
    example_rows: Sequence[int],
    message: str,
    severity: str,
) -> ContractViolation:
    return ContractViolation(
        code=code,
        column=column,
        field_path=field_path,
        affected_row_count=int(affected_row_count),
        example_rows=tuple(int(row) for row in example_rows),
        message=message,
        severity=severity,
    )


def _sort_key(item: ContractViolation) -> tuple[int, str, str, str]:
    return (
        _VIOLATION_ORDER[item.code],
        item.field_path,
        item.column or "",
        item.message,
    )


def _examples(positions: Sequence[int], limit: int) -> tuple[int, ...]:
    return tuple(int(position) for position in positions[:limit])


def _null_positions(series: pd.Series) -> list[int]:
    mask = series.isna().to_numpy(dtype=bool, copy=False)
    return [int(index) for index in np.flatnonzero(mask)]


def _missing_value_violations(
    series: pd.Series, column: ContractColumn, limit: int
) -> list[ContractViolation]:
    missing = _null_positions(series)
    if not missing:
        return []
    return [
        _violation(
            ViolationCode.MISSING_REQUIRED_VALUE,
            column=column.name,
            field_path=f"columns.{column.name}",
            affected_row_count=len(missing),
            example_rows=_examples(missing, limit),
            message=(
                f"Required column {column.name!r} has {len(missing)} missing value(s)."
            ),
            severity=_SEVERITY_ERROR,
        )
    ]


def _type_violations(
    series: pd.Series, column: ContractColumn, limit: int
) -> list[ContractViolation]:
    expected = column.expected_type
    if _dtype_matches(series, expected):
        bad = _value_type_mismatches(series, expected)
        if not bad:
            return []
        return [
            _violation(
                ViolationCode.WRONG_TYPE,
                column=column.name,
                field_path=f"columns.{column.name}.type",
                affected_row_count=len(bad),
                example_rows=_examples(bad, limit),
                message=(
                    f"Column {column.name!r} has {len(bad)} value(s) that are not "
                    f"{expected.value}."
                ),
                severity=_SEVERITY_ERROR,
            )
        ]

    # Whole-column dtype mismatch: every non-null row is affected.
    non_null = _non_null_positions(series)
    return [
        _violation(
            ViolationCode.WRONG_TYPE,
            column=column.name,
            field_path=f"columns.{column.name}.type",
            affected_row_count=len(non_null),
            example_rows=_examples(non_null, limit),
            message=(
                f"Column {column.name!r} has dtype {series.dtype} but the contract "
                f"requires type {expected.value}."
            ),
            severity=_SEVERITY_ERROR,
        )
    ]


def _dtype_matches(series: pd.Series, expected: ExpectedType) -> bool:
    if expected is ExpectedType.BOOLEAN:
        return bool(pdt.is_bool_dtype(series))
    if expected is ExpectedType.DATE:
        return bool(pdt.is_datetime64_any_dtype(series))
    if expected is ExpectedType.INTEGER:
        return bool(pdt.is_integer_dtype(series))
    if expected is ExpectedType.NUMBER:
        return bool(pdt.is_numeric_dtype(series)) and not bool(pdt.is_bool_dtype(series))
    if expected is ExpectedType.TEXT:
        return bool(pdt.is_string_dtype(series) or series.dtype == object)
    if expected is ExpectedType.CATEGORY:
        return bool(
            isinstance(series.dtype, pd.CategoricalDtype)
            or pdt.is_string_dtype(series)
            or series.dtype == object
        )
    return False


def _non_null_positions(series: pd.Series) -> list[int]:
    mask = (~series.isna()).to_numpy(dtype=bool, copy=False)
    return [int(index) for index in np.flatnonzero(mask)]


def _value_type_mismatches(series: pd.Series, expected: ExpectedType) -> list[int]:
    """Per-cell checks for dtypes that can hold mixed Python objects."""
    if expected in {ExpectedType.INTEGER, ExpectedType.NUMBER, ExpectedType.BOOLEAN, ExpectedType.DATE}:
        # Homogeneous pandas dtypes already matched; residual mixed object cases
        # are handled when dtype did not match. Object text/category still need
        # per-cell checks only for category allowed values.
        if series.dtype == object or pdt.is_string_dtype(series):
            return _object_type_mismatches(series, expected)
        return []
    if expected is ExpectedType.TEXT:
        bad: list[int] = []
        for position, value in enumerate(series.tolist()):
            if value is None or (isinstance(value, float) and np.isnan(value)):
                continue
            if isinstance(value, (bytes, bytearray)):
                bad.append(position)
                continue
            if isinstance(value, (bool, int, float, complex, dict, list, tuple, set)):
                # bool is int subclass; reject non-text scalars.
                if not isinstance(value, str):
                    bad.append(position)
        return bad
    if expected is ExpectedType.CATEGORY:
        bad = []
        for position, value in enumerate(series.tolist()):
            if value is None or (isinstance(value, float) and np.isnan(value)):
                continue
            if isinstance(value, (dict, list, tuple, set, bytes, bytearray)):
                bad.append(position)
        return bad
    return []


def _object_type_mismatches(series: pd.Series, expected: ExpectedType) -> list[int]:
    bad: list[int] = []
    for position, value in enumerate(series.tolist()):
        if value is None or (isinstance(value, float) and np.isnan(value)):
            continue
        if expected is ExpectedType.INTEGER:
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                if isinstance(value, (float, np.floating)):
                    if not float(value).is_integer():
                        bad.append(position)
                else:
                    bad.append(position)
            continue
        if expected is ExpectedType.NUMBER:
            if isinstance(value, bool) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ):
                bad.append(position)
            continue
        if expected is ExpectedType.BOOLEAN:
            if not isinstance(value, (bool, np.bool_)):
                bad.append(position)
            continue
        if expected is ExpectedType.DATE:
            if not isinstance(value, (pd.Timestamp, np.datetime64)):
                bad.append(position)
            continue
    return bad


def _allowed_value_violations(
    series: pd.Series, column: ContractColumn, limit: int
) -> list[ContractViolation]:
    assert column.allowed_values is not None
    allowed = set(column.allowed_values)
    bad: list[int] = []
    for position, value in enumerate(series.tolist()):
        if value is None or (isinstance(value, float) and np.isnan(value)):
            continue
        if value not in allowed:
            bad.append(position)
    if not bad:
        return []
    return [
        _violation(
            ViolationCode.VALUE_NOT_ALLOWED,
            column=column.name,
            field_path=f"columns.{column.name}.allowed_values",
            affected_row_count=len(bad),
            example_rows=_examples(bad, limit),
            message=(
                f"Column {column.name!r} has {len(bad)} value(s) outside the "
                "closed allowed list."
            ),
            severity=_SEVERITY_ERROR,
        )
    ]


def _duplicate_key_violations(
    frame: pd.DataFrame, key: Sequence[str], limit: int
) -> list[ContractViolation]:
    subset = frame.loc[:, list(key)]
    # NaN keys already reported; exclude them from duplicate detection so one
    # row is not counted twice for the same structural failure.
    usable = subset.notna().all(axis=1).to_numpy(dtype=bool, copy=False)
    if not usable.any():
        return []
    duplicated = subset.duplicated(keep="first").to_numpy(dtype=bool, copy=False)
    bad = [int(index) for index in np.flatnonzero(duplicated & usable)]
    if not bad:
        return []
    key_path = "key." + "+".join(key)
    return [
        _violation(
            ViolationCode.DUPLICATE_KEY,
            column=key[0] if len(key) == 1 else None,
            field_path=key_path,
            affected_row_count=len(bad),
            example_rows=_examples(bad, limit),
            message=(
                f"Composite key ({', '.join(key)}) has {len(bad)} duplicate row(s)."
                if len(key) > 1
                else f"Key column {key[0]!r} has {len(bad)} duplicate value(s)."
            ),
            severity=_SEVERITY_ERROR,
        )
    ]


def _conditional_violations(
    frame: pd.DataFrame,
    present: set[str],
    rule: Any,
    index: int,
    limit: int,
) -> list[ContractViolation]:
    path = f"conditional_requirements[{index}]"
    if rule.when.column not in present:
        return [
            _violation(
                ViolationCode.MISSING_REQUIRED_COLUMN,
                column=rule.when.column,
                field_path=f"{path}.when.column",
                affected_row_count=0,
                example_rows=(),
                message=(
                    f"Conditional requirement references when-column "
                    f"{rule.when.column!r}, which is missing from the table."
                ),
                severity=_SEVERITY_ERROR,
            )
        ]
    if rule.column not in present:
        # The dependent column is absent entirely; every matching row fails.
        when_series = frame[rule.when.column]
        matching = [
            int(position)
            for position, value in enumerate(when_series.tolist())
            if value in rule.when.allowed_in
        ]
        if not matching:
            return []
        return [
            _violation(
                ViolationCode.CONDITIONAL_REQUIRED_MISSING,
                column=rule.column,
                field_path=f"{path}.column",
                affected_row_count=len(matching),
                example_rows=_examples(matching, limit),
                message=(
                    f"Column {rule.column!r} is required when "
                    f"{rule.when.column!r} is in the declared set, but the "
                    f"column is missing ({len(matching)} matching row(s))."
                ),
                severity=_SEVERITY_ERROR,
            )
        ]

    when_series = frame[rule.when.column]
    target = frame[rule.column]
    bad: list[int] = []
    when_values = when_series.tolist()
    target_values = target.tolist()
    allowed = set(rule.when.allowed_in)
    for position, value in enumerate(when_values):
        if value not in allowed:
            continue
        cell = target_values[position]
        if cell is None or (isinstance(cell, float) and np.isnan(cell)):
            bad.append(position)
            continue
        if isinstance(cell, str) and cell == "":
            bad.append(position)
    if not bad:
        return []
    return [
        _violation(
            ViolationCode.CONDITIONAL_REQUIRED_MISSING,
            column=rule.column,
            field_path=f"{path}.column",
            affected_row_count=len(bad),
            example_rows=_examples(bad, limit),
            message=(
                f"Column {rule.column!r} is required when {rule.when.column!r} "
                f"is in the declared set; {len(bad)} matching row(s) are missing."
            ),
            severity=_SEVERITY_ERROR,
        )
    ]


def _decide(
    violations: Sequence[ContractViolation],
) -> tuple[ContractVerdict, tuple[str, ...]]:
    if not violations:
        return ContractVerdict.READY, ("no schema-contract violations",)

    errors = [item for item in violations if item.severity == _SEVERITY_ERROR]
    if errors:
        reasons = tuple(
            f"error {item.code.value}"
            + (f" on {item.column}" if item.column else "")
            for item in errors
        )
        return ContractVerdict.BLOCKED, reasons

    warnings = [item for item in violations if item.severity == _SEVERITY_WARNING]
    if warnings:
        reasons = tuple(
            f"warning {item.code.value}"
            + (f" on {item.column}" if item.column else "")
            for item in warnings
        )
        return ContractVerdict.READY_WITH_WARNINGS, reasons

    return ContractVerdict.READY, ("no schema-contract violations above informational",)
