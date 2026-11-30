"""Schema contracts: declare what a table must look like, then check it.

This package sits beside ingestion. It validates a DataFrame against a caller
declaration and returns a structured report. It does not mutate data, plan
preprocessing, or train anything.
"""

from aidatasetkit.contracts.loader import load_schema_contract, schema_contract_from_mapping
from aidatasetkit.contracts.types import (
    DEFAULT_MAX_EXAMPLE_ROWS,
    ColumnRole,
    ConditionalRequirement,
    ContractColumn,
    ContractVerdict,
    ContractViolation,
    ExpectedType,
    ExtraColumnsPolicy,
    SchemaContract,
    SchemaContractReport,
    ViolationCode,
    WhenClause,
)
from aidatasetkit.contracts.validator import check_schema_contract

__all__ = [
    "DEFAULT_MAX_EXAMPLE_ROWS",
    "ColumnRole",
    "ConditionalRequirement",
    "ContractColumn",
    "ContractVerdict",
    "ContractViolation",
    "ExpectedType",
    "ExtraColumnsPolicy",
    "SchemaContract",
    "SchemaContractReport",
    "ViolationCode",
    "WhenClause",
    "check_schema_contract",
    "load_schema_contract",
    "schema_contract_from_mapping",
]
