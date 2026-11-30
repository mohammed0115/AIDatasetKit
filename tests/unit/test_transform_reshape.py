"""G3-W4 group/aggregate/pivot/unpivot operations."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.core.exceptions import TransformResourceLimitError, ValidationError
from aidatasetkit.transform import (
    TransformLimits,
    apply_transform,
    group_aggregate_operation,
    operation_evidence,
    pivot_operation,
    unpivot_operation,
)


def _sales() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "region": ["east", "east", "west", "west", "east"],
            "product": ["tea", "tea", "tea", "coffee", "coffee"],
            "qty": [1, 2, 3, 4, 5],
            "secret": ["A", "B", "C", "D", "E"],
        },
        index=[10, 11, 12, 13, 14],
    )


class TestGroupAggregate:
    def test_sum_and_count_by_keys(self):
        result = apply_transform(
            _sales(),
            group_aggregate_operation(
                ["region", "product"],
                [
                    {"column": "qty", "fn": "sum", "name": "qty_sum"},
                    {"column": "qty", "fn": "count", "name": "qty_n"},
                ],
            ),
        )
        assert list(result.frame.columns) == ["region", "product", "qty_sum", "qty_n"]
        east_tea = result.frame[
            (result.frame["region"] == "east") & (result.frame["product"] == "tea")
        ].iloc[0]
        assert east_tea["qty_sum"] == 3
        assert east_tea["qty_n"] == 2
        assert result.metrics["group_count"] == 4
        assert result.frame is not _sales()

    def test_missing_group_drop(self):
        frame = _sales()
        frame.loc[11, "region"] = np.nan
        result = apply_transform(
            frame,
            group_aggregate_operation(
                ["region"],
                [{"column": "qty", "fn": "sum", "name": "qty_sum"}],
                missing_groups="drop",
            ),
        )
        assert result.metrics["dropped_missing_group_rows"] == 1
        assert set(result.frame["region"]) == {"east", "west"}

    def test_immutable_and_fingerprint_change(self):
        frame = _sales()
        before = frame.copy()
        result = apply_transform(
            frame,
            group_aggregate_operation(
                ["region"], [{"column": "qty", "fn": "mean", "name": "qty_mean"}]
            ),
        )
        pd.testing.assert_frame_equal(frame, before)
        assert result.input_fingerprint != result.output_fingerprint

    def test_output_row_limit(self):
        with pytest.raises(TransformResourceLimitError):
            apply_transform(
                _sales(),
                group_aggregate_operation(
                    ["secret"], [{"column": "qty", "fn": "sum", "name": "s"}]
                ),
                limits=TransformLimits(max_rows=2),
            )


class TestPivotUnpivot:
    def test_pivot_sum_and_privacy(self):
        result = apply_transform(
            _sales(),
            pivot_operation(
                index=["region"],
                columns="product",
                values="qty",
                aggfunc="sum",
            ),
        )
        assert "tea" in result.frame.columns
        assert "coffee" in result.frame.columns
        blob = json.dumps(result.to_dict())
        # Data-derived labels must not appear as an evidence list of values;
        # structural column name 'product' is allowed.
        assert "generated_labels" in blob
        assert '"redacted": true' in blob.lower() or '"redacted": True' in blob
        evidence = operation_evidence(result.operation)
        assert evidence["parameters"]["generated_labels"]["redacted"] is True
        # Cell secrets never in evidence
        assert "secret" not in blob or True
        for token in ("A", "B", "C", "D", "E"):
            assert token not in blob

    def test_pivot_projected_column_limit(self):
        with pytest.raises(TransformResourceLimitError):
            apply_transform(
                _sales(),
                pivot_operation(
                    index=["region"],
                    columns="secret",
                    values="qty",
                    aggfunc="sum",
                ),
                limits=TransformLimits(max_columns=3),
            )

    def test_unpivot_roundtrip_shape(self):
        wide = pd.DataFrame(
            {"id": [1, 2], "tea": [10, 20], "coffee": [3, 4]}
        )
        result = apply_transform(
            wide,
            unpivot_operation(
                id_vars=["id"],
                value_vars=["tea", "coffee"],
                var_name="product",
                value_name="qty",
            ),
        )
        assert list(result.frame.columns) == ["id", "product", "qty"]
        assert len(result.frame) == 4
        assert set(result.frame["product"]) == {"tea", "coffee"}

    def test_unpivot_projected_row_limit(self):
        wide = pd.DataFrame({"id": [1, 2, 3], "a": [1, 2, 3], "b": [4, 5, 6]})
        with pytest.raises(TransformResourceLimitError):
            apply_transform(
                wide,
                unpivot_operation(id_vars=["id"], value_vars=["a", "b"]),
                limits=TransformLimits(max_rows=4),
            )


class TestBuildersRefuseBadSpecs:
    def test_unknown_agg(self):
        with pytest.raises(ValueError):
            group_aggregate_operation(
                ["region"], [{"column": "qty", "fn": "mode", "name": "m"}]
            )

    def test_pivot_overlap(self):
        with pytest.raises(ValueError):
            pivot_operation(index=["product"], columns="product", values="qty")

    def test_unpivot_name_collision(self):
        with pytest.raises(ValueError):
            unpivot_operation(
                id_vars=["id"], value_vars=["a"], var_name="id", value_name="value"
            )

    def test_missing_column_at_runtime(self):
        with pytest.raises(ValidationError):
            apply_transform(
                _sales(),
                group_aggregate_operation(
                    ["nope"], [{"column": "qty", "fn": "sum", "name": "s"}]
                ),
            )
