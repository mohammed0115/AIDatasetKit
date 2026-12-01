"""G7-W2: relationship contracts, cardinality, schema compat, empty multi-input."""

from __future__ import annotations

import pandas as pd
import pytest

from aidatasetkit.contracts import (
    Cardinality,
    EmptyInputPolicy,
    RelationshipContract,
    RelationshipStatus,
    RelationshipViolationCode,
    SchemaCompatibilityPolicy,
    check_dataset_schema_compatibility,
    validate_relationship,
)
from aidatasetkit.core.exceptions import TransformResourceLimitError, ValidationError
from aidatasetkit.facade import AIDataFacade
from aidatasetkit.transform import TransformLimits, apply_validated_join


def _customers_sales():
    customers = pd.DataFrame(
        {
            "customer_id": [1, 2, 3],
            "name": ["A", "B", "C"],
            "ssn": ["111-11-1111", "222-22-2222", "333-33-3333"],
        }
    )
    sales = pd.DataFrame(
        {
            "sale_id": [10, 11, 12, 13],
            "customer_id": [1, 1, 2, 3],
            "amount": [100.0, 50.0, 20.0, 5.0],
        }
    )
    return customers, sales


class TestScenarioACustomersSales:
    def test_one_to_many_join(self):
        customers, sales = _customers_sales()
        original_c = customers.copy(deep=True)
        original_s = sales.copy(deep=True)
        contract = RelationshipContract(
            left_on=("customer_id",),
            right_on=("customer_id",),
            cardinality=Cardinality.ONE_TO_MANY,
            how="inner",
            null_keys="error",
            duplicate_keys="allow",
        )
        report = validate_relationship(customers, sales, contract)
        assert report.status is RelationshipStatus.VERIFIED
        assert report.declared_cardinality == "one_to_many"
        assert report.observed_cardinality == "one_to_many"
        result = apply_validated_join(customers, sales, contract)
        assert len(result.frame) == 4
        assert float(result.frame.loc[result.frame["sale_id"] == 10, "amount"].iloc[0]) == 100.0
        pd.testing.assert_frame_equal(customers, original_c)
        pd.testing.assert_frame_equal(sales, original_s)
        evidence = result.to_dict()
        assert "111-11-1111" not in str(evidence)
        assert evidence["kind"] == "validated_join"


class TestScenarioBMissingReferences:
    def test_unmatched_reported_without_key_values(self):
        products = pd.DataFrame({"product_id": [1, 2], "sku": ["P1", "P2"]})
        inventory = pd.DataFrame({"product_id": [1, 99], "qty": [5, 1]})
        contract = RelationshipContract(
            left_on=("product_id",),
            right_on=("product_id",),
            cardinality=Cardinality.ONE_TO_MANY,
            how="left",
            duplicate_keys="allow",
            require_referential_integrity=True,
        )
        # inventory as left referencing products as right → many_to_one
        contract = RelationshipContract(
            left_on=("product_id",),
            right_on=("product_id",),
            cardinality=Cardinality.MANY_TO_ONE,
            how="left",
            duplicate_keys="allow",
            require_referential_integrity=True,
        )
        report = validate_relationship(inventory, products, contract)
        assert report.status is RelationshipStatus.INVALID
        assert any(v.code is RelationshipViolationCode.ORPHAN_LEFT for v in report.violations)
        assert "99" not in str(report.to_dict())
        assert report.left_orphan_rows == 1


class TestScenarioCDuplicateKeys:
    def test_one_to_one_rejects_duplicates(self):
        left = pd.DataFrame({"id": [1, 1], "v": [1, 2]})
        right = pd.DataFrame({"id": [1], "w": [9]})
        contract = RelationshipContract(
            left_on=("id",),
            right_on=("id",),
            cardinality=Cardinality.ONE_TO_ONE,
            duplicate_keys="error",
        )
        report = validate_relationship(left, right, contract)
        assert report.status is RelationshipStatus.INVALID
        assert any(v.code is RelationshipViolationCode.CARDINALITY_VIOLATION for v in report.violations)
        with pytest.raises(ValidationError, match="Relationship validation failed"):
            apply_validated_join(left, right, contract)


class TestScenarioDCompositeKeys:
    def test_branch_product_isolation(self):
        left = pd.DataFrame(
            {
                "branch_id": ["N", "N", "S"],
                "product_id": [1, 2, 1],
                "sales": [10.0, 20.0, 30.0],
            }
        )
        right = pd.DataFrame(
            {
                "branch_id": ["N", "S"],
                "product_id": [1, 1],
                "stock": [100, 50],
            }
        )
        contract = RelationshipContract(
            left_on=("branch_id", "product_id"),
            right_on=("branch_id", "product_id"),
            cardinality=Cardinality.MANY_TO_ONE,
            how="inner",
            duplicate_keys="allow",
        )
        result = apply_validated_join(left, right, contract)
        assert len(result.frame) == 2
        # N/1 and S/1 only — N/2 has no stock row
        pairs = set(
            zip(result.frame["branch_id"], result.frame["product_id"], strict=False)
        )
        assert pairs == {("N", 1), ("S", 1)}


class TestScenarioEManyToManyResource:
    def test_projected_multiplication_rejected(self):
        left = pd.DataFrame({"k": [1, 1, 1], "a": [1, 2, 3]})
        right = pd.DataFrame({"k": [1, 1, 1], "b": [4, 5, 6]})
        contract = RelationshipContract(
            left_on=("k",),
            right_on=("k",),
            cardinality=Cardinality.MANY_TO_MANY,
            how="inner",
            duplicate_keys="allow",
        )
        report = validate_relationship(left, right, contract)
        assert report.projected_join_rows == 9
        with pytest.raises(TransformResourceLimitError) as exc:
            apply_validated_join(
                left,
                right,
                contract,
                limits=TransformLimits(max_rows=5),
            )
        assert exc.value.limit_name == "max_rows"
        assert "1" not in str(exc.value) or "max_rows" in str(exc.value)


class TestScenarioFIncompatibleSchemas:
    def test_string_vs_numeric_key_refused(self):
        left = pd.DataFrame({"id": ["001", "002"], "v": [1, 2]})
        right = pd.DataFrame({"id": [1, 2], "w": [3, 4]})
        violations = check_dataset_schema_compatibility(
            left, right, left_on=["id"], right_on=["id"]
        )
        assert any(v.code is RelationshipViolationCode.KEY_DTYPE_INCOMPATIBLE for v in violations)
        contract = RelationshipContract(
            left_on=("id",),
            right_on=("id",),
            cardinality=Cardinality.ONE_TO_ONE,
        )
        report = validate_relationship(left, right, contract)
        assert report.status is RelationshipStatus.INVALID


class TestScenarioGEmptyDatasets:
    def test_empty_left_valid_schema(self):
        left = pd.DataFrame({"id": pd.Series(dtype="int64"), "v": pd.Series(dtype="float64")})
        right = pd.DataFrame({"id": [1, 2], "w": [3, 4]})
        contract = RelationshipContract(
            left_on=("id",),
            right_on=("id",),
            cardinality=Cardinality.MANY_TO_ONE,
            empty_input=EmptyInputPolicy.ALLOW,
            duplicate_keys="allow",
        )
        report = validate_relationship(left, right, contract)
        assert report.status is RelationshipStatus.EMPTY_VALID
        result = apply_validated_join(left, right, contract)
        assert len(result.frame) == 0
        assert "id" in result.frame.columns

    def test_empty_refused(self):
        left = pd.DataFrame({"id": pd.Series(dtype="int64")})
        right = pd.DataFrame({"id": [1]})
        contract = RelationshipContract(
            left_on=("id",),
            right_on=("id",),
            cardinality=Cardinality.ONE_TO_ONE,
            empty_input=EmptyInputPolicy.REFUSE,
        )
        report = validate_relationship(left, right, contract)
        assert report.status is RelationshipStatus.INVALID

    def test_no_matching_keys_not_schema_error(self):
        left = pd.DataFrame({"id": [1], "v": [1]})
        right = pd.DataFrame({"id": [2], "w": [2]})
        contract = RelationshipContract(
            left_on=("id",),
            right_on=("id",),
            cardinality=Cardinality.ONE_TO_ONE,
            how="inner",
        )
        report = validate_relationship(left, right, contract)
        assert report.status is RelationshipStatus.VERIFIED
        assert "no_matching_keys" in report.warnings
        result = apply_validated_join(left, right, contract)
        assert len(result.frame) == 0


class TestScenarioHPrivacy:
    def test_evidence_omits_sensitive_keys(self):
        left = pd.DataFrame({"email": ["a@x.com", "b@x.com"], "id": [1, 2]})
        right = pd.DataFrame({"email": ["a@x.com"], "score": [9]})
        contract = RelationshipContract(
            left_on=("email",),
            right_on=("email",),
            cardinality=Cardinality.MANY_TO_ONE,
            duplicate_keys="allow",
        )
        report = validate_relationship(left, right, contract)
        blob = str(report.to_dict())
        assert "a@x.com" not in blob
        assert "b@x.com" not in blob


class TestScenarioIEndToEnd:
    def test_facade_validated_join_and_g5(self):
        facade = AIDataFacade(target="amount")
        customers, sales = _customers_sales()
        sales = sales.assign(
            sale_date=pd.to_datetime(
                ["2024-01-01", "2024-01-15", "2024-02-01", "2024-03-01"]
            )
        )
        contract = RelationshipContract(
            left_on=("customer_id",),
            right_on=("customer_id",),
            cardinality=Cardinality.ONE_TO_MANY,
            how="inner",
            duplicate_keys="allow",
        )
        joined = facade.apply_validated_join(customers, sales, contract)
        assert len(joined.frame) == 4
        rel = facade.validate_relationship(customers, sales, contract)
        assert rel.is_valid
        monthly = facade.aggregate_by_period(
            joined.frame,
            time_column="sale_date",
            frequency="month",
            aggregations=[{"column": "amount", "fn": "sum", "name": "amount_sum"}],
        )
        assert len(monthly.frame) >= 1


class TestSharedColumnsCompat:
    def test_shared_column_dtype_mismatch(self):
        left = pd.DataFrame({"id": [1], "flag": [True]})
        right = pd.DataFrame({"id": [1], "flag": [1]})
        violations = check_dataset_schema_compatibility(
            left,
            right,
            left_on=["id"],
            right_on=["id"],
            policy=SchemaCompatibilityPolicy.SHARED_COLUMNS,
        )
        assert any(v.code is RelationshipViolationCode.SCHEMA_INCOMPATIBLE for v in violations)
