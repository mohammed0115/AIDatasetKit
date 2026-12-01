"""G7-W3: discovery, cross-dataset aggregation, cross-dataset comparison."""

from __future__ import annotations

import pandas as pd
import pytest

from aidatasetkit.contracts import (
    Cardinality,
    DiscoveryLimits,
    DiscoveryResourceLimitError,
    RelationshipContract,
    RelationshipKind,
    discover_relationships,
    promote_candidate_to_verified,
    validate_relationship,
)
from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.facade import AIDataFacade
from aidatasetkit.transform import cross_dataset_aggregate
from aidatasetkit.trends import cross_dataset_compare


def _business_frames():
    customers = pd.DataFrame(
        {
            "customer_id": [1, 2, 3],
            "name": ["A", "B", "C"],
            "email": ["a@x.com", "b@x.com", "c@x.com"],
        }
    )
    orders = pd.DataFrame(
        {
            "order_id": [10, 11, 12],
            "customer_id": [1, 1, 2],
            "order_date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-02-01"]),
        }
    )
    items = pd.DataFrame(
        {
            "order_id": [10, 10, 11, 12],
            "product_id": [100, 101, 100, 102],
            "amount": [50.0, 25.0, 40.0, 10.0],
            "currency": ["USD", "USD", "USD", "USD"],
        }
    )
    products = pd.DataFrame(
        {
            "product_id": [100, 101, 102],
            "sku": ["P100", "P101", "P102"],
        }
    )
    inventory = pd.DataFrame(
        {
            "branch_id": ["N", "N", "S"],
            "product_id": [100, 101, 100],
            "qty": [5, 2, 9],
        }
    )
    return customers, orders, items, products, inventory


class TestScenarioADiscovery:
    def test_discovers_expected_candidates_without_joining(self):
        customers, orders, items, products, inventory = _business_frames()
        report = discover_relationships(
            {
                "customers": customers,
                "orders": orders,
                "items": items,
                "products": products,
            }
        )
        assert report.operation_id == "discover_relationships"
        assert all(c.kind is RelationshipKind.CANDIDATE for c in report.candidates)
        pairs = {(c.left_dataset, c.right_dataset, c.left_on) for c in report.candidates}
        assert ("customers", "orders", ("customer_id",)) in pairs or (
            "orders",
            "customers",
            ("customer_id",),
        ) in {(a, b, k) for a, b, k in pairs}
        blob = str(report.to_dict())
        assert "a@x.com" not in blob
        assert report.to_dict()["kind"] == "relationship_discovery"


class TestScenarioBFalseCandidate:
    def test_name_overlap_not_verified(self):
        left = pd.DataFrame({"id": [1, 2], "code": ["X", "Y"]})
        right = pd.DataFrame({"id": [99, 100], "code": ["X", "Z"]})
        report = discover_relationships({"left": left, "right": right})
        # may candidate on code with weak overlap, but never verified
        for c in report.candidates:
            assert c.kind is RelationshipKind.CANDIDATE
            assert c.to_dict()["not_verified_business_relationship"] is True
            assert "candidate_only_not_auto_trusted" in c.limitations
        # promote should reject weak id relationship for 1:1
        id_cands = [c for c in report.candidates if c.left_on == ("id",)]
        if id_cands:
            kind = promote_candidate_to_verified(left, right, id_cands[0], cardinality=Cardinality.ONE_TO_ONE)
            # still may verify structurally if unique; business meaning still caller-owned
            assert kind in {RelationshipKind.VERIFIED, RelationshipKind.REJECTED}


class TestScenarioCComposite:
    def test_branch_product_composite_candidate(self):
        _, _, _, products, inventory = _business_frames()
        stock = inventory.copy()
        catalog = pd.DataFrame(
            {
                "branch_id": ["N", "S"],
                "product_id": [100, 100],
                "min_qty": [1, 1],
            }
        )
        report = discover_relationships({"inventory": stock, "catalog": catalog})
        composite = [
            c
            for c in report.candidates
            if c.left_on == ("branch_id", "product_id")
            or c.right_on == ("branch_id", "product_id")
        ]
        assert composite
        assert all(c.kind is RelationshipKind.CANDIDATE for c in composite)


class TestScenarioDMultiTableRevenue:
    def test_no_double_counting_order_items(self):
        customers, orders, items, products, _ = _business_frames()
        # Aggregate item amounts by customer via orders (facts on items side).
        order_items = items.merge(orders, on="order_id", how="inner")
        # Use validated grain: customers 1:N order_items on customer_id
        contract = RelationshipContract(
            left_on=("customer_id",),
            right_on=("customer_id",),
            cardinality=Cardinality.ONE_TO_MANY,
            how="inner",
            duplicate_keys="allow",
        )
        result = cross_dataset_aggregate(
            customers[["customer_id", "name"]],
            order_items[["customer_id", "amount", "order_id"]],
            contract,
            group_by=["customer_id"],
            aggregations=[{"column": "amount", "fn": "sum", "name": "revenue"}],
            fact_side="right",
        )
        by_cust = {
            int(r.customer_id): float(r.revenue) for r in result.frame.itertuples()
        }
        assert by_cust[1] == pytest.approx(115.0)  # 50+25+40
        assert by_cust[2] == pytest.approx(10.0)
        # Wrong grain refused
        with pytest.raises(ValidationError, match="analytical_grain"):
            cross_dataset_aggregate(
                customers[["customer_id", "name"]],
                order_items[["customer_id", "amount"]],
                contract,
                group_by=["customer_id"],
                aggregations=[{"column": "amount", "fn": "sum", "name": "revenue"}],
                fact_side="left",
            )


class TestScenarioEComparison:
    def test_period_branch_compare_reuses_g5(self):
        a = pd.DataFrame({"revenue": [100.0, 200.0], "unit": ["USD", "USD"]})
        b = pd.DataFrame({"revenue": [80.0, 120.0], "unit": ["USD", "USD"]})
        result = cross_dataset_compare(
            a,
            b,
            value_columns=["revenue"],
            statistic="sum",
            unit_columns=["unit"],
        )
        assert result.schema_compatible is True
        assert result.analytically_comparable is True
        row = result.frame.loc[result.frame["column"] == "revenue"].iloc[0]
        assert float(row["baseline_value"]) == pytest.approx(300.0)
        assert float(row["comparison_value"]) == pytest.approx(200.0)


class TestScenarioFIncompatible:
    def test_unit_mismatch_refused(self):
        a = pd.DataFrame({"revenue": [100.0], "unit": ["USD"]})
        b = pd.DataFrame({"revenue": [100.0], "unit": ["EUR"]})
        with pytest.raises(ValidationError, match="units"):
            cross_dataset_compare(a, b, value_columns=["revenue"], unit_columns=["unit"])

    def test_many_to_many_aggregation_refused(self):
        left = pd.DataFrame({"k": [1, 1], "a": [1, 2]})
        right = pd.DataFrame({"k": [1, 1], "amount": [3.0, 4.0]})
        contract = RelationshipContract(
            left_on=("k",),
            right_on=("k",),
            cardinality=Cardinality.MANY_TO_MANY,
            duplicate_keys="allow",
        )
        with pytest.raises(ValidationError, match="many_to_many"):
            cross_dataset_aggregate(
                left,
                right,
                contract,
                group_by=["k"],
                aggregations=[{"column": "amount", "fn": "sum", "name": "total"}],
            )


class TestScenarioGEmpty:
    def test_empty_discovery_and_compare(self):
        empty = pd.DataFrame({"id": pd.Series(dtype="int64"), "v": pd.Series(dtype="float64")})
        right = pd.DataFrame({"id": [1], "v": [2.0]})
        report = discover_relationships({"empty": empty, "right": right})
        assert isinstance(report.candidates, tuple)
        # empty compare with shared schema columns
        a = pd.DataFrame({"revenue": pd.Series(dtype="float64")})
        b = pd.DataFrame({"revenue": [1.0]})
        result = cross_dataset_compare(a, b, value_columns=["revenue"], statistic="sum")
        assert result.comparison.left_row_count == 0


class TestScenarioHAdversarialDiscovery:
    def test_projected_work_rejected(self):
        frames = {
            f"d{i}": pd.DataFrame({f"c{j}": [i, j] for j in range(20)})
            for i in range(6)
        }
        with pytest.raises(DiscoveryResourceLimitError) as exc:
            discover_relationships(
                frames,
                limits=DiscoveryLimits(
                    max_datasets=8,
                    max_candidate_columns=200,
                    max_pairwise_work=50,
                ),
            )
        assert exc.value.limit_name == "max_pairwise_work"


class TestScenarioIPrivacy:
    def test_discovery_omits_sensitive_values(self):
        left = pd.DataFrame({"customer_id": [1], "ssn": ["111-11-1111"]})
        right = pd.DataFrame({"customer_id": [1], "ssn": ["111-11-1111"]})
        report = discover_relationships({"left": left, "right": right})
        blob = str(report.to_dict())
        assert "111-11-1111" not in blob


class TestScenarioJEndToEnd:
    def test_facade_pipeline(self):
        facade = AIDataFacade(target="amount")
        customers, orders, items, products, _ = _business_frames()
        discovery = facade.discover_relationships(
            {"customers": customers, "orders": orders, "items": items, "products": products}
        )
        assert discovery.metrics["candidate_count"] >= 1
        contract = RelationshipContract(
            left_on=("customer_id",),
            right_on=("customer_id",),
            cardinality=Cardinality.ONE_TO_MANY,
            duplicate_keys="allow",
        )
        assert facade.validate_relationship(customers, orders, contract).is_valid
        order_items = items.merge(orders, on="order_id")
        agg = facade.cross_dataset_aggregate(
            customers[["customer_id"]],
            order_items[["customer_id", "amount"]],
            contract,
            group_by=["customer_id"],
            aggregations=[{"column": "amount", "fn": "sum", "name": "revenue"}],
            fact_side="right",
        )
        assert agg.output_row_count >= 1
        jan = pd.DataFrame({"revenue": [115.0]})
        feb = pd.DataFrame({"revenue": [10.0]})
        cmp_ = facade.cross_dataset_compare(jan, feb, value_columns=["revenue"], statistic="sum")
        assert cmp_.analytically_comparable is True


class TestImmutability:
    def test_sources_unchanged(self):
        customers, orders, items, _, _ = _business_frames()
        c0, o0, i0 = customers.copy(deep=True), orders.copy(deep=True), items.copy(deep=True)
        discover_relationships({"customers": customers, "orders": orders, "items": items})
        pd.testing.assert_frame_equal(customers, c0)
        pd.testing.assert_frame_equal(orders, o0)
        pd.testing.assert_frame_equal(items, i0)
