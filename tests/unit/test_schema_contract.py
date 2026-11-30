"""G7-W1 SchemaContract: unit coverage for every violation code and policy."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.contracts import (
    ColumnRole,
    ConditionalRequirement,
    ContractColumn,
    ContractVerdict,
    ExpectedType,
    ExtraColumnsPolicy,
    SchemaContract,
    ViolationCode,
    WhenClause,
    check_schema_contract,
    load_schema_contract,
    schema_contract_from_mapping,
)
from aidatasetkit.core.exceptions import SchemaError, ValidationError
from tests.golden import pandas_major


def _contract(**kwargs) -> SchemaContract:
    base = {
        "required_columns": ["sku", "category", "price"],
        "optional_columns": ["relief_mm", "notes"],
        "types": {
            "sku": "text",
            "category": "category",
            "price": "number",
            "relief_mm": "number",
            "notes": "text",
        },
        "key": ["sku"],
        "allowed_values": {"category": ["wood", "metal"]},
        "conditional_requirements": [
            {
                "column": "relief_mm",
                "when": {"column": "category", "in": ["wood"]},
            }
        ],
        "extra_columns": "allow",
        "max_example_rows": 3,
    }
    base.update(kwargs)
    return schema_contract_from_mapping(base)


def _frame(**overrides) -> pd.DataFrame:
    data = {
        "sku": ["A1", "A2", "A3"],
        "category": ["wood", "metal", "wood"],
        "price": [1.5, 2.0, 3.0],
        "relief_mm": [1.0, np.nan, 2.0],
        "notes": ["x", "y", "z"],
    }
    data.update(overrides)
    return pd.DataFrame(data)


class TestLoader:
    def test_loads_json_file(self, tmp_path: Path):
        path = tmp_path / "contract.json"
        path.write_text(
            json.dumps(
                {
                    "required_columns": ["sku"],
                    "optional_columns": [],
                    "types": {"sku": "text"},
                    "key": ["sku"],
                }
            ),
            encoding="utf-8",
        )
        contract = load_schema_contract(path)
        assert contract.columns[0].name == "sku"
        assert contract.key == ("sku",)

    def test_missing_file_is_schema_error(self, tmp_path: Path):
        with pytest.raises(SchemaError, match="not found"):
            load_schema_contract(tmp_path / "missing.json")

    def test_invalid_json_is_schema_error(self, tmp_path: Path):
        path = tmp_path / "bad.json"
        path.write_text("{not json", encoding="utf-8")
        with pytest.raises(SchemaError, match="not valid JSON"):
            load_schema_contract(path)

    def test_invalid_contract_shape_is_validation_error(self, tmp_path: Path):
        path = tmp_path / "shape.json"
        path.write_text(json.dumps({"required_columns": ["sku"]}), encoding="utf-8")
        with pytest.raises(ValidationError, match="types"):
            load_schema_contract(path)


class TestViolationCodes:
    def test_missing_required_column(self):
        frame = _frame()
        frame = frame.drop(columns=["price"])
        report = check_schema_contract(frame, _contract())
        codes = [item.code for item in report.violations]
        assert ViolationCode.MISSING_REQUIRED_COLUMN in codes
        assert report.verdict is ContractVerdict.BLOCKED

    def test_missing_required_value(self):
        frame = _frame(price=[1.0, np.nan, 3.0])
        report = check_schema_contract(frame, _contract())
        hit = next(
            item
            for item in report.violations
            if item.code is ViolationCode.MISSING_REQUIRED_VALUE
        )
        assert hit.column == "price"
        assert hit.affected_row_count == 1
        assert hit.example_rows == (1,)

    def test_wrong_type_integer(self):
        frame = pd.DataFrame({"id": [1, 2], "name": ["a", "b"]})
        contract = schema_contract_from_mapping(
            {
                "required_columns": ["id", "name"],
                "types": {"id": "integer", "name": "text"},
            }
        )
        # float64 is not integer
        frame["id"] = frame["id"].astype("float64")
        report = check_schema_contract(frame, contract)
        assert any(item.code is ViolationCode.WRONG_TYPE for item in report.violations)

    def test_wrong_type_each_expected_type(self):
        cases = [
            ("text", pd.Series([1, 2], dtype="int64")),
            ("integer", pd.Series([1.5, 2.5], dtype="float64")),
            ("number", pd.Series(["a", "b"], dtype=object)),
            ("boolean", pd.Series([1, 0], dtype="int64")),
            ("date", pd.Series(["2020-01-01", "2020-01-02"], dtype=object)),
            ("category", pd.Series([1.0, 2.0], dtype="float64")),
        ]
        for expected, series in cases:
            frame = pd.DataFrame({"col": series})
            contract = schema_contract_from_mapping(
                {
                    "required_columns": ["col"],
                    "types": {"col": expected},
                }
            )
            report = check_schema_contract(frame, contract)
            assert any(
                item.code is ViolationCode.WRONG_TYPE for item in report.violations
            ), expected

    def test_duplicate_key_single(self):
        frame = _frame(sku=["A1", "A1", "A3"])
        report = check_schema_contract(frame, _contract())
        hit = next(
            item for item in report.violations if item.code is ViolationCode.DUPLICATE_KEY
        )
        assert hit.affected_row_count == 1
        assert hit.example_rows == (1,)

    def test_duplicate_key_composite(self):
        frame = pd.DataFrame(
            {
                "a": [1, 1, 2],
                "b": ["x", "x", "y"],
                "c": [0.1, 0.2, 0.3],
            }
        )
        contract = schema_contract_from_mapping(
            {
                "required_columns": ["a", "b", "c"],
                "types": {"a": "integer", "b": "text", "c": "number"},
                "key": ["a", "b"],
            }
        )
        report = check_schema_contract(frame, contract)
        hit = next(
            item for item in report.violations if item.code is ViolationCode.DUPLICATE_KEY
        )
        assert hit.field_path == "key.a+b"
        assert hit.affected_row_count == 1

    def test_value_not_allowed(self):
        frame = _frame(category=["wood", "plastic", "wood"])
        report = check_schema_contract(frame, _contract())
        hit = next(
            item
            for item in report.violations
            if item.code is ViolationCode.VALUE_NOT_ALLOWED
        )
        assert hit.example_rows == (1,)

    def test_conditional_required_satisfied(self):
        frame = _frame(
            category=["wood", "metal", "wood"],
            relief_mm=[1.0, np.nan, 2.0],
        )
        report = check_schema_contract(frame, _contract())
        assert not any(
            item.code is ViolationCode.CONDITIONAL_REQUIRED_MISSING
            for item in report.violations
        )

    def test_conditional_required_missing(self):
        frame = _frame(
            category=["wood", "metal", "wood"],
            relief_mm=[np.nan, np.nan, 2.0],
        )
        report = check_schema_contract(frame, _contract())
        hit = next(
            item
            for item in report.violations
            if item.code is ViolationCode.CONDITIONAL_REQUIRED_MISSING
        )
        assert hit.example_rows == (0,)
        assert hit.affected_row_count == 1

    def test_conditional_when_column_missing(self):
        frame = _frame().drop(columns=["category"])
        # category is also required, so missing_required_column fires too.
        report = check_schema_contract(frame, _contract())
        paths = {item.field_path for item in report.violations}
        assert "columns.category" in paths
        assert any(
            item.field_path == "conditional_requirements[0].when.column"
            for item in report.violations
        )

    def test_unexpected_column_allow(self):
        frame = _frame()
        frame["extra"] = [1, 2, 3]
        report = check_schema_contract(
            frame, _contract(extra_columns="allow")
        )
        assert not any(
            item.code is ViolationCode.UNEXPECTED_COLUMN for item in report.violations
        )

    def test_unexpected_column_report(self):
        frame = _frame()
        frame["extra"] = [1, 2, 3]
        report = check_schema_contract(
            frame, _contract(extra_columns="report")
        )
        hit = next(
            item
            for item in report.violations
            if item.code is ViolationCode.UNEXPECTED_COLUMN
        )
        assert hit.severity == "warning"
        assert report.verdict is ContractVerdict.READY_WITH_WARNINGS

    def test_unexpected_column_refuse(self):
        frame = _frame()
        frame["extra"] = [1, 2, 3]
        report = check_schema_contract(
            frame, _contract(extra_columns="refuse")
        )
        hit = next(
            item
            for item in report.violations
            if item.code is ViolationCode.UNEXPECTED_COLUMN
        )
        assert hit.severity == "error"
        assert report.verdict is ContractVerdict.BLOCKED


class TestEdgeCases:
    def test_empty_frame_checks_columns_only(self):
        frame = pd.DataFrame(
            {
                "sku": pd.Series(dtype=object),
                "category": pd.Series(dtype=object),
                "price": pd.Series(dtype="float64"),
                "relief_mm": pd.Series(dtype="float64"),
                "notes": pd.Series(dtype=object),
            }
        )
        report = check_schema_contract(frame, _contract())
        assert report.checked_row_count == 0
        assert report.verdict is ContractVerdict.READY

    def test_nan_and_mixed_object_types(self):
        frame = pd.DataFrame({"col": [1, "x", np.nan]})
        contract = schema_contract_from_mapping(
            {
                "required_columns": ["col"],
                "types": {"col": "integer"},
            }
        )
        report = check_schema_contract(frame, contract)
        assert any(item.code is ViolationCode.WRONG_TYPE for item in report.violations)

    def test_source_frame_is_not_mutated(self):
        frame = _frame()
        before = frame.copy(deep=True)
        check_schema_contract(frame, _contract())
        pd.testing.assert_frame_equal(frame, before)

    def test_example_rows_respect_limit(self):
        frame = pd.DataFrame(
            {
                "sku": [f"A{i}" for i in range(10)],
                "category": ["plastic"] * 10,
                "price": [1.0] * 10,
                "relief_mm": [np.nan] * 10,
                "notes": ["n"] * 10,
            }
        )
        report = check_schema_contract(frame, _contract(max_example_rows=3))
        hit = next(
            item
            for item in report.violations
            if item.code is ViolationCode.VALUE_NOT_ALLOWED
        )
        assert len(hit.example_rows) == 3
        assert hit.affected_row_count == 10

    def test_report_is_deterministic(self):
        frame = _frame(sku=["A1", "A1", "A3"], category=["plastic", "wood", "wood"])
        first = check_schema_contract(frame, _contract()).to_dict()
        second = check_schema_contract(frame, _contract()).to_dict()
        assert first == second

    def test_messages_do_not_embed_cell_values(self):
        frame = _frame(category=["secret-value", "metal", "wood"])
        report = check_schema_contract(frame, _contract())
        blob = json.dumps(report.to_dict())
        assert "secret-value" not in blob

    def test_arabic_unicode_column_names_and_keys(self):
        """Arabic labels work as required columns, keys, and allowed-value fields."""
        frame = pd.DataFrame(
            {
                "المعرف": ["أ1", "أ1", "أ3"],
                "الفئة": ["خشب", "قيمة-سرية", "خشب"],
                "السعر": [1.5, 2.0, 3.0],
            }
        )
        contract = schema_contract_from_mapping(
            {
                "required_columns": ["المعرف", "الفئة", "السعر"],
                "types": {
                    "المعرف": "text",
                    "الفئة": "category",
                    "السعر": "number",
                },
                "key": ["المعرف"],
                "allowed_values": {"الفئة": ["خشب", "معدن"]},
                "extra_columns": "refuse",
                "max_example_rows": 2,
            }
        )
        report = check_schema_contract(frame, contract)
        hit = next(
            item for item in report.violations if item.code is ViolationCode.DUPLICATE_KEY
        )
        assert hit.column == "المعرف"
        assert hit.field_path == "key.المعرف"
        assert hit.affected_row_count == 1
        assert hit.example_rows == (1,)
        assert any(
            item.code is ViolationCode.VALUE_NOT_ALLOWED for item in report.violations
        )
        blob = json.dumps(report.to_dict(), ensure_ascii=False)
        # Raw cell values must not appear; declared allowed_values may.
        assert "أ1" not in blob
        assert "أ3" not in blob
        assert "قيمة-سرية" not in blob

    def test_unicode_column_in_contract_file(self, tmp_path: Path):
        path = tmp_path / "عقد.json"
        path.write_text(
            json.dumps(
                {
                    "required_columns": ["الاسم"],
                    "optional_columns": [],
                    "types": {"الاسم": "text"},
                    "key": ["الاسم"],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        contract = load_schema_contract(path)
        frame = pd.DataFrame({"الاسم": ["نورة", "نورة"]})
        report = check_schema_contract(frame, contract)
        assert any(item.code is ViolationCode.DUPLICATE_KEY for item in report.violations)
        assert "نورة" not in json.dumps(report.to_dict(), ensure_ascii=False)

    def test_duplicate_column_labels_are_refused(self):
        frame = pd.DataFrame([[1, 2], [3, 4]], columns=["id", "id"])
        contract = schema_contract_from_mapping(
            {
                "required_columns": ["id"],
                "types": {"id": "integer"},
            }
        )
        with pytest.raises(SchemaError, match="Duplicate column labels"):
            check_schema_contract(frame, contract)

    def test_composite_key_nulls_excluded_from_duplicate_count(self):
        """Null key rows report missing values; they are not also duplicate hits."""
        frame = pd.DataFrame(
            {
                "a": [1, 1, np.nan, 1],
                "b": ["x", "x", "x", "y"],
                "c": [0.1, 0.2, 0.3, 0.4],
            }
        )
        contract = schema_contract_from_mapping(
            {
                "required_columns": ["c"],
                "optional_columns": ["a", "b"],
                "types": {"a": "number", "b": "text", "c": "number"},
                "key": ["a", "b"],
                "extra_columns": "allow",
                "max_example_rows": 5,
            }
        )
        report = check_schema_contract(frame, contract)
        missing = [
            item
            for item in report.violations
            if item.code is ViolationCode.MISSING_REQUIRED_VALUE
        ]
        duplicates = [
            item
            for item in report.violations
            if item.code is ViolationCode.DUPLICATE_KEY
        ]
        assert len(missing) == 1
        assert missing[0].field_path == "key.a"
        assert missing[0].affected_row_count == 1
        assert missing[0].example_rows == (2,)
        assert len(duplicates) == 1
        assert duplicates[0].affected_row_count == 1
        assert duplicates[0].example_rows == (1,)
        assert duplicates[0].field_path == "key.a+b"

    def test_composite_key_all_null_usable_yields_no_duplicate(self):
        frame = pd.DataFrame(
            {
                "a": [np.nan, np.nan],
                "b": [np.nan, np.nan],
                "c": [1.0, 2.0],
            }
        )
        contract = schema_contract_from_mapping(
            {
                "required_columns": ["c"],
                "optional_columns": ["a", "b"],
                "types": {"a": "number", "b": "number", "c": "number"},
                "key": ["a", "b"],
            }
        )
        report = check_schema_contract(frame, contract)
        assert not any(
            item.code is ViolationCode.DUPLICATE_KEY for item in report.violations
        )
        missing_counts = {
            item.column: item.affected_row_count
            for item in report.violations
            if item.code is ViolationCode.MISSING_REQUIRED_VALUE
        }
        assert missing_counts == {"a": 2, "b": 2}


class TestResourceBound:
    def test_million_rows_within_declared_ingestion_limit(self):
        n = 1_000_000
        frame = pd.DataFrame(
            {
                "sku": np.arange(n),
                "category": np.full(n, "metal"),
                "price": np.ones(n),
            }
        )
        # Cast sku to text via string dtype to match contract.
        frame["sku"] = frame["sku"].astype(str)
        contract = schema_contract_from_mapping(
            {
                "required_columns": ["sku", "category", "price"],
                "optional_columns": [],
                "types": {
                    "sku": "text",
                    "category": "category",
                    "price": "number",
                },
                "key": ["sku"],
                "allowed_values": {"category": ["wood", "metal"]},
                "extra_columns": "allow",
                "max_example_rows": 5,
            }
        )
        report = check_schema_contract(frame, contract)
        assert report.checked_row_count == n
        assert report.verdict is ContractVerdict.READY


class TestPandasMajorFixture:
    def test_contract_check_stable_across_pandas_major(self):
        """Same logical frame yields the same codes on the installed pandas major."""
        frame = _frame(sku=["A1", "A1", "A3"])
        report = check_schema_contract(frame, _contract())
        codes = [item.code.value for item in report.violations]
        assert "duplicate_key" in codes
        # Pin the major so a silent environment swap is visible in failures.
        assert pandas_major() in {2, 3}
