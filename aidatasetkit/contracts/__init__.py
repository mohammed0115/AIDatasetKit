"""Schema contracts: declare what a table must look like, then check it.

This package sits beside ingestion. It validates a DataFrame against a caller
declaration and returns a structured report. It does not mutate data, plan
preprocessing, or train anything.
"""

from aidatasetkit.contracts.discovery import (
    DISCOVER_RELATIONSHIPS,
    DiscoveryLimits,
    DiscoveryReport,
    DiscoveryResourceLimitError,
    RelationshipCandidate,
    RelationshipKind,
    discover_relationships,
    promote_candidate_to_verified,
)
from aidatasetkit.contracts.loader import load_schema_contract, schema_contract_from_mapping
from aidatasetkit.contracts.relationship import (
    Cardinality,
    EmptyInputPolicy,
    KeyCompatibilityPolicy,
    RelationshipContract,
    RelationshipStatus,
    RelationshipValidationReport,
    RelationshipViolation,
    RelationshipViolationCode,
    SchemaCompatibilityPolicy,
    check_dataset_schema_compatibility,
    validate_relationship,
)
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
    "DISCOVER_RELATIONSHIPS",
    "Cardinality",
    "ColumnRole",
    "ConditionalRequirement",
    "ContractColumn",
    "ContractVerdict",
    "ContractViolation",
    "DiscoveryLimits",
    "DiscoveryReport",
    "DiscoveryResourceLimitError",
    "EmptyInputPolicy",
    "ExpectedType",
    "ExtraColumnsPolicy",
    "KeyCompatibilityPolicy",
    "RelationshipCandidate",
    "RelationshipContract",
    "RelationshipKind",
    "RelationshipStatus",
    "RelationshipValidationReport",
    "RelationshipViolation",
    "RelationshipViolationCode",
    "SchemaCompatibilityPolicy",
    "SchemaContract",
    "SchemaContractReport",
    "ViolationCode",
    "WhenClause",
    "check_dataset_schema_compatibility",
    "check_schema_contract",
    "discover_relationships",
    "load_schema_contract",
    "promote_candidate_to_verified",
    "schema_contract_from_mapping",
    "validate_relationship",
]
