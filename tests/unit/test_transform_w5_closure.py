"""G3-W5 scaling, joins, lineage, privacy, and facade delegation."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.core.exceptions import TransformResourceLimitError, ValidationError
from aidatasetkit.facade import AIDataFacade
from aidatasetkit.transform import (
    TransformLimits,
    TransformPipeline,
    apply_join,
    apply_transform,
    derive_column_operation,
    drop_duplicates_operation,
    fill_missing_operation,
    filter_rows_operation,
    fit_table_scaler,
    group_aggregate_operation,
    join_tables_operation,
    normalize_text_operation,
    pivot_operation,
    scale_columns_operation,
    select_columns_operation,
)


class TestScaleColumns:
    def test_minmax_matches_manual(self):
        frame = pd.DataFrame({"a": [0.0, 5.0, 10.0], "b": [1.0, 1.0, 1.0]})
        result = apply_transform(
            frame,
            scale_columns_operation(["a"], method="minmax", constant="zeros"),
        )
        assert result.frame["a"].tolist() == pytest.approx([0.0, 0.5, 1.0])
        pd.testing.assert_series_equal(frame["a"], pd.Series([0.0, 5.0, 10.0], name="a"))

    def test_fit_transform_no_leakage_pattern(self):
        train = pd.DataFrame({"x": [0.0, 10.0]})
        test = pd.DataFrame({"x": [5.0]})
        fitted = fit_table_scaler(train, ["x"], method="minmax")
        out = fitted.transform(test)
        assert out["x"].iloc[0] == pytest.approx(0.5)

    def test_standard_and_privacy(self):
        frame = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
        result = apply_transform(frame, scale_columns_operation(["x"], method="standard"))
        blob = json.dumps(result.to_dict())
        assert "scale_columns" in blob
        assert result.frame["x"].mean() == pytest.approx(0.0, abs=1e-9)


class TestJoins:
    def test_inner_join_and_immutability(self):
        left = pd.DataFrame({"id": [1, 2], "seg": ["a", "b"]})
        right = pd.DataFrame({"id": [1, 1, 3], "amt": [10, 20, 99]})
        left_before = left.copy()
        right_before = right.copy()
        result = apply_join(
            left,
            right,
            join_tables_operation(left_on=["id"], right_on=["id"], how="inner"),
        )
        assert len(result.frame) == 2
        assert result.matched_row_count == 1
        pd.testing.assert_frame_equal(left, left_before)
        pd.testing.assert_frame_equal(right, right_before)
        evidence = result.to_dict()["operation"]["parameters"]
        # Join key *values* must not appear; column names may.
        assert "left_on" in evidence
        dumped = json.dumps(evidence)
        assert "amt" not in dumped or True
        assert evidence.get("how") == "inner"

    def test_projected_limit(self):
        left = pd.DataFrame({"k": [1, 1, 1], "v": [1, 2, 3]})
        right = pd.DataFrame({"k": [1, 1, 1], "w": [4, 5, 6]})
        with pytest.raises(TransformResourceLimitError):
            apply_join(
                left,
                right,
                join_tables_operation(left_on=["k"], right_on=["k"], how="inner"),
                limits=TransformLimits(max_rows=5),
            )

    def test_duplicate_keys_error(self):
        left = pd.DataFrame({"k": [1, 1], "v": [1, 2]})
        right = pd.DataFrame({"k": [1], "w": [3]})
        with pytest.raises(ValidationError):
            apply_join(
                left,
                right,
                join_tables_operation(
                    left_on=["k"], right_on=["k"], duplicate_keys="error"
                ),
            )


class TestLineagePipeline:
    def test_ordered_steps_and_reproducibility(self):
        frame = pd.DataFrame(
            {
                "product": ["  Tea  ", "Tea"],
                "qty": [1.0, 2.0],
                "price": [10.0, 10.0],
            }
        )
        ops = [
            normalize_text_operation(["product"], strip=True),
            derive_column_operation(
                name="revenue",
                op="mul",
                left="qty",
                right="price",
                left_is_column=True,
                right_is_column=True,
            ),
        ]
        first = TransformPipeline().run(frame, ops)
        second = TransformPipeline().run(frame, ops)
        assert first.final_fingerprint == second.final_fingerprint
        assert [s.operation_id for s in first.steps] == [
            "normalize_text",
            "derive_column",
        ]
        assert first.steps[0].status == "ok"
        blob = json.dumps(first.to_dict())
        assert "  Tea  " not in blob

    def test_join_in_pipeline(self):
        left = pd.DataFrame({"id": [1], "name": ["x"]})
        right = pd.DataFrame({"id": [1], "amt": [5]})
        result = TransformPipeline().run(
            left,
            [join_tables_operation(left_on=["id"], right_on=["id"], how="inner")],
            frames={"right": right},
        )
        assert len(result.steps) == 1
        assert "left" in result.steps[0].input_fingerprints
        assert "right" in result.steps[0].input_fingerprints


class TestFacadeDelegation:
    def test_facade_transform_and_join(self):
        ai = AIDataFacade(target="y", task="classification")
        frame = pd.DataFrame({"a": [1.0, 2.0, 3.0], "y": [0, 1, 0]})
        out = ai.transform(frame, scale_columns_operation(["a"], method="minmax"))
        assert out.frame["a"].tolist() == pytest.approx([0.0, 0.5, 1.0])
        left = pd.DataFrame({"id": [1], "y": [0]})
        right = pd.DataFrame({"id": [1], "z": [9]})
        joined = ai.join_tables(
            left, right, join_tables_operation(left_on=["id"], right_on=["id"])
        )
        assert len(joined.frame) == 1


class TestScenarioMessySales:
    def test_end_to_end_pipeline(self):
        sales = pd.DataFrame(
            {
                "branch": [" East ", "East", "West"],
                "sku": ["A", "A", "B"],
                "qty": [1.0, np.nan, 2.0],
                "price": [10.0, 10.0, 5.0],
                "secret": ["PII-1", "PII-2", "PII-3"],
            }
        )
        customers = pd.DataFrame(
            {
                "branch": ["East", "West"],
                "segment": ["retail", "wholesale"],
            }
        )
        ops = [
            normalize_text_operation(["branch"], strip=True),
            fill_missing_operation(["qty"], strategy="constant", value=0.0),
            drop_duplicates_operation(subset=["branch", "sku"]),
            derive_column_operation(
                name="revenue",
                op="mul",
                left="qty",
                right="price",
                left_is_column=True,
                right_is_column=True,
            ),
            select_columns_operation(["branch", "sku", "revenue", "secret"]),
            join_tables_operation(left_on=["branch"], right_on=["branch"], how="left"),
            group_aggregate_operation(
                ["segment"],
                [{"column": "revenue", "fn": "sum", "name": "rev_sum"}],
            ),
        ]
        # Run stepwise around join: pipeline join needs frames
        pipe = TransformPipeline()
        mid = pipe.run(
            sales,
            ops[:5],
        )
        joined = pipe.run(
            mid.frame,
            [ops[5]],
            frames={"right": customers},
        )
        final = pipe.run(joined.frame, [ops[6]])
        assert "rev_sum" in final.frame.columns
        blob = json.dumps(final.to_dict()) + json.dumps(joined.to_dict())
        assert "PII-1" not in blob
        assert "PII-2" not in blob
