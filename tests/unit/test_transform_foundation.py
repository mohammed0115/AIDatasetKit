"""G3-W1 transform foundation: contracts, select_columns slice, gates."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.core.exceptions import (
    ConfigurationError,
    SchemaError,
    TransformResourceLimitError,
    ValidationError,
)
from aidatasetkit.evidence.fingerprint import dataset_fingerprint
from aidatasetkit.transform import (
    SELECT_COLUMNS,
    TransformLimits,
    TransformOperation,
    apply_transform,
    select_columns_operation,
)


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [1, 2, 3],
            "name": ["أ", "ب", "ج"],
            "value": [1.5, np.nan, 3.0],
        }
    )


class TestOperationContract:
    def test_select_columns_operation_is_valid(self):
        op = select_columns_operation(["name", "id"])
        assert op.operation_id == SELECT_COLUMNS
        assert op.parameters["columns"] == ("name", "id")

    def test_parameters_are_immutable(self):
        op = select_columns_operation(["id"])
        with pytest.raises(TypeError):
            op.parameters["columns"] = ("other",)  # type: ignore[index]

    def test_rejects_callable_parameters(self):
        with pytest.raises(ValueError, match="callables"):
            TransformOperation(
                operation_id="select_columns",
                parameters={"fn": lambda frame: frame},
            )

    def test_rejects_empty_operation_id(self):
        with pytest.raises(ValueError, match="operation_id"):
            TransformOperation(operation_id="", parameters={"columns": ("a",)})

    def test_rejects_duplicate_column_names_in_op(self):
        with pytest.raises(ValueError, match="unique"):
            select_columns_operation(["a", "a"])


class TestSelectColumnsSlice:
    def test_selects_and_reorders_columns(self):
        frame = _frame()
        result = apply_transform(frame, select_columns_operation(["value", "id"]))
        assert list(result.frame.columns) == ["value", "id"]
        assert result.frame["id"].tolist() == [1, 2, 3]
        assert result.output_row_count == 3
        assert result.output_column_count == 2
        assert result.operation.operation_id == SELECT_COLUMNS

    def test_empty_dataset(self):
        frame = pd.DataFrame({"a": pd.Series(dtype="int64"), "b": pd.Series(dtype=object)})
        result = apply_transform(frame, select_columns_operation(["a"]))
        assert result.output_row_count == 0
        assert list(result.frame.columns) == ["a"]

    def test_empty_column_selection_is_allowed(self):
        frame = _frame()
        result = apply_transform(frame, select_columns_operation([]))
        assert result.output_column_count == 0
        assert result.output_row_count == 3

    def test_single_row(self):
        frame = pd.DataFrame({"a": [1], "b": ["x"]})
        result = apply_transform(frame, select_columns_operation(["b"]))
        assert result.frame.equals(pd.DataFrame({"b": ["x"]}))

    def test_missing_values_preserved(self):
        frame = _frame()
        result = apply_transform(frame, select_columns_operation(["value"]))
        assert pd.isna(result.frame.loc[1, "value"])

    def test_arabic_unicode_columns(self):
        frame = pd.DataFrame({"المعرف": [1, 2], "الاسم": ["نورة", "سارة"]})
        result = apply_transform(frame, select_columns_operation(["الاسم"]))
        assert list(result.frame.columns) == ["الاسم"]
        assert result.frame["الاسم"].tolist() == ["نورة", "سارة"]

    def test_missing_column_is_validation_error(self):
        with pytest.raises(ValidationError, match="missing column"):
            apply_transform(_frame(), select_columns_operation(["missing"]))


class TestValidationAndResources:
    def test_unknown_operation_id(self):
        op = TransformOperation(operation_id="drop_into_sun", parameters={})
        with pytest.raises(ConfigurationError, match="Unknown transform operation"):
            apply_transform(_frame(), op)

    def test_non_dataframe_rejected(self):
        with pytest.raises(ValidationError, match="DataFrame"):
            apply_transform([1, 2, 3], select_columns_operation(["a"]))  # type: ignore[arg-type]

    def test_duplicate_column_labels_refused(self):
        frame = pd.DataFrame([[1, 2]], columns=["a", "a"])
        with pytest.raises(SchemaError, match="Duplicate column labels"):
            apply_transform(frame, select_columns_operation(["a"]))

    def test_row_limit_enforced(self):
        frame = pd.DataFrame({"a": range(5)})
        limits = TransformLimits(max_rows=3, max_columns=10, max_cells=100)
        with pytest.raises(TransformResourceLimitError) as caught:
            apply_transform(frame, select_columns_operation(["a"]), limits=limits)
        assert caught.value.limit_name == "max_rows"
        assert caught.value.observed_value == 5


class TestImmutabilityDeterminismPrivacy:
    def test_source_frame_unchanged(self):
        frame = _frame()
        before = frame.copy(deep=True)
        apply_transform(frame, select_columns_operation(["id"]))
        pd.testing.assert_frame_equal(frame, before)

    def test_failure_path_does_not_mutate(self):
        frame = _frame()
        before = frame.copy(deep=True)
        with pytest.raises(ValidationError):
            apply_transform(frame, select_columns_operation(["nope"]))
        pd.testing.assert_frame_equal(frame, before)

    def test_fingerprints_before_after(self):
        frame = _frame()
        result = apply_transform(frame, select_columns_operation(["id", "name"]))
        assert result.input_fingerprint == dataset_fingerprint(frame)
        assert result.output_fingerprint == dataset_fingerprint(result.frame)
        assert result.input_fingerprint != result.output_fingerprint

    def test_deterministic_output_and_evidence(self):
        frame = _frame()
        op = select_columns_operation(["value", "name"])
        first = apply_transform(frame, op)
        second = apply_transform(frame, op)
        pd.testing.assert_frame_equal(first.frame, second.frame)
        assert first.to_dict() == second.to_dict()

    def test_evidence_excludes_cell_values(self):
        frame = pd.DataFrame({"secret": ["top-secret-value"], "ok": [1]})
        result = apply_transform(frame, select_columns_operation(["ok"]))
        blob = json.dumps(result.to_dict())
        assert "top-secret-value" not in blob

    def test_error_messages_do_not_embed_cell_values(self):
        frame = pd.DataFrame({"a": ["secret-cell"]})
        with pytest.raises(ValidationError) as caught:
            apply_transform(frame, select_columns_operation(["missing"]))
        assert "secret-cell" not in str(caught.value)


class TestNoArbitraryExecution:
    def test_serialized_callable_cannot_be_constructed(self):
        with pytest.raises(ValueError, match="callables"):
            TransformOperation(
                operation_id=SELECT_COLUMNS,
                parameters={"columns": ("a",), "hook": abs},
            )
