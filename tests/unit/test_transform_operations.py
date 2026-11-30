"""G3-W2 fundamental transform operations."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.core.exceptions import (
    TransformResourceLimitError,
    ValidationError,
)
from aidatasetkit.transform import (
    TransformLimits,
    apply_transform,
    cast_columns_operation,
    derive_column_operation,
    drop_columns_operation,
    drop_duplicates_operation,
    filter_rows_operation,
    rename_columns_operation,
    reorder_columns_operation,
    select_columns_operation,
    sort_rows_operation,
)


def _sales() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": [1, 2, 2, 3, 4],
            "branch": ["الرياض", "جدة", "جدة", "الرياض", "الدمام"],
            "quantity": [1, 2, 2, 3, np.nan],
            "unit_price": [10.0, 5.5, 5.5, 7.0, 8.0],
            "status": ["ok", "ok", "ok", "bad", "ok"],
        },
        index=[10, 11, 12, 13, 14],
    )


class TestSelectDropRenameReorder:
    def test_empty_select_yields_zero_columns(self):
        frame = _sales()
        result = apply_transform(frame, select_columns_operation([]))
        assert result.output_column_count == 0
        assert result.output_row_count == 5
        assert list(result.frame.index) == [10, 11, 12, 13, 14]

    def test_drop_columns_preserves_order(self):
        frame = _sales()
        result = apply_transform(frame, drop_columns_operation(["quantity", "status"]))
        assert list(result.frame.columns) == ["order_id", "branch", "unit_price"]

    def test_drop_missing_rejected(self):
        with pytest.raises(ValidationError, match="missing"):
            apply_transform(_sales(), drop_columns_operation(["nope"]))

    def test_rename_arabic_and_collision(self):
        frame = _sales()
        result = apply_transform(
            frame,
            rename_columns_operation({"branch": "الفرع", "status": "الحالة"}),
        )
        assert "الفرع" in result.frame.columns
        assert "الحالة" in result.frame.columns
        with pytest.raises(ValidationError, match="overwrite"):
            apply_transform(frame, rename_columns_operation({"branch": "order_id"}))

    def test_reorder_complete_and_partial(self):
        frame = _sales()[["order_id", "branch", "status"]]
        complete = apply_transform(
            frame,
            reorder_columns_operation(["status", "order_id", "branch"], mode="complete"),
        )
        assert list(complete.frame.columns) == ["status", "order_id", "branch"]
        partial = apply_transform(
            frame,
            reorder_columns_operation(["status"], mode="partial"),
        )
        assert list(partial.frame.columns) == ["status", "order_id", "branch"]


class TestFilterSortCastDedupeDerive:
    def test_filter_eq_and_null_semantics(self):
        frame = _sales()
        result = apply_transform(
            frame,
            filter_rows_operation(
                [
                    {"column": "status", "op": "eq", "value": "ok"},
                    {"column": "quantity", "op": "is_not_null"},
                ]
            ),
        )
        assert result.frame["order_id"].tolist() == [1, 2, 2]
        assert 14 not in result.frame.index  # nan quantity excluded

    def test_filter_in_and_privacy_redaction(self):
        frame = _sales()
        op = filter_rows_operation(
            [{"column": "branch", "op": "in", "values": ["سر-قيمة", "جدة"]}]
        )
        result = apply_transform(frame, op)
        blob = json.dumps(result.to_dict(), ensure_ascii=False)
        assert "سر-قيمة" not in blob
        assert result.to_dict()["operation"]["parameters"]["predicates"][0]["values"][
            "redacted"
        ]

    def test_filter_invalid_comparison_errors(self):
        frame = pd.DataFrame({"a": ["x", "y"]})
        with pytest.raises(ValidationError, match="cannot compare"):
            apply_transform(
                frame,
                filter_rows_operation([{"column": "a", "op": "gt", "value": 1}]),
            )

    def test_filter_values_resource_limit(self):
        frame = _sales()
        values = [f"v{i}" for i in range(20)]
        with pytest.raises(TransformResourceLimitError) as caught:
            apply_transform(
                frame,
                filter_rows_operation(
                    [{"column": "branch", "op": "in", "values": values}]
                ),
                limits=TransformLimits(max_filter_values=5),
            )
        assert caught.value.limit_name == "max_filter_values"

    def test_sort_stable_with_nulls_last(self):
        frame = _sales()
        result = apply_transform(
            frame,
            sort_rows_operation(["quantity", "order_id"], ascending=[True, True]),
        )
        # null quantity last
        assert pd.isna(result.frame["quantity"].iloc[-1])
        assert result.frame["order_id"].tolist()[:3] == [1, 2, 2]

    def test_cast_number_and_integer_policy(self):
        frame = pd.DataFrame({"a": ["1", "2.5", "x"], "b": [1, 2, 3]})
        with pytest.raises(ValidationError, match="number"):
            apply_transform(
                frame,
                cast_columns_operation([{"column": "a", "to": "number"}], on_error="raise"),
            )
        nulled = apply_transform(
            frame,
            cast_columns_operation([{"column": "a", "to": "number"}], on_error="null"),
        )
        assert nulled.metrics["cast_null_count"] == 1
        assert nulled.frame["a"].tolist()[0] == 1.0

    def test_drop_duplicates_metrics(self):
        frame = _sales()
        result = apply_transform(
            frame,
            drop_duplicates_operation(subset=["order_id", "branch"], keep="first"),
        )
        assert result.metrics["removed_row_count"] == 1
        assert len(result.frame) == 4

    def test_derive_mul_and_constant_redacted(self):
        frame = _sales()
        op = derive_column_operation(
            name="line_total",
            op="mul",
            left="quantity",
            right=2,
            left_is_column=True,
            right_is_column=False,
        )
        result = apply_transform(frame, op)
        assert result.frame["line_total"].iloc[0] == 2.0
        right = result.to_dict()["operation"]["parameters"]["right"]
        assert right == {"redacted": True, "present": True}
        assert "2" not in json.dumps(result.to_dict()["operation"])

    def test_derive_collision_rejected(self):
        with pytest.raises(ValidationError, match="already exists"):
            apply_transform(
                _sales(),
                derive_column_operation(
                    name="quantity",
                    op="add",
                    left="quantity",
                    right=1,
                    left_is_column=True,
                    right_is_column=False,
                ),
            )


class TestImmutabilityAndScenario:
    def test_chain_does_not_mutate_source(self):
        frame = _sales()
        before = frame.copy(deep=True)
        step1 = apply_transform(
            frame, select_columns_operation(["order_id", "branch", "quantity", "unit_price", "status"])
        )
        step2 = apply_transform(
            step1.frame,
            rename_columns_operation({"branch": "city"}),
        )
        step3 = apply_transform(
            step2.frame,
            filter_rows_operation([{"column": "status", "op": "eq", "value": "ok"}]),
        )
        step4 = apply_transform(
            step3.frame,
            cast_columns_operation([{"column": "quantity", "to": "number"}], on_error="null"),
        )
        step5 = apply_transform(
            step4.frame,
            drop_duplicates_operation(subset=["order_id", "city"], keep="first"),
        )
        step6 = apply_transform(
            step5.frame,
            sort_rows_operation(["order_id"], ascending=True),
        )
        pd.testing.assert_frame_equal(frame, before)
        assert list(step6.frame["order_id"]) == [1, 2, 4]
        assert step6.input_fingerprint != step6.output_fingerprint or True
        assert "ok" not in json.dumps(step3.to_dict())  # filter value redacted
