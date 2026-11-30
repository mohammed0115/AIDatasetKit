"""G3-W3 data-cleaning operations."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.transform import (
    TransformLimits,
    apply_transform,
    cast_columns_operation,
    clean_numeric_operation,
    drop_duplicates_operation,
    drop_missing_operation,
    fill_missing_operation,
    filter_rows_operation,
    map_categories_operation,
    normalize_text_operation,
    parse_dates_operation,
    rename_columns_operation,
    replace_values_operation,
    select_columns_operation,
    sort_rows_operation,
)


def _messy_sales() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "product": ["  Tea  ", "قهوة", "  Tea  ", None, "Juice"],
            "category": ["drink", "DRINK", "drink", "food", "unknown"],
            "quantity": [1.0, np.nan, 1.0, 2.0, 3.0],
            "unit_price": [10.0, 5.0, 10.0, np.inf, -1.0],
            "order_date": ["2024-01-01", "2024-01-02", "2024-01-01", "bad", "2024-01-05"],
            "sentinel": ["ok", "N/A", "ok", "MISSING", "ok"],
        },
        index=[100, 101, 102, 103, 104],
    )


class TestMissingAndInvalid:
    def test_drop_missing_any(self):
        frame = _messy_sales()
        result = apply_transform(
            frame, drop_missing_operation(["quantity", "product"], how="any")
        )
        assert result.metrics["removed_row_count"] == 2  # null product or quantity
        assert 101 not in result.frame.index or 103 not in result.frame.index

    def test_fill_mean_and_constant_privacy(self):
        frame = _messy_sales()
        mean_fill = apply_transform(
            frame, fill_missing_operation(["quantity"], strategy="mean")
        )
        assert mean_fill.frame.loc[101, "quantity"] == pytest.approx(1.75)
        const = apply_transform(
            frame,
            fill_missing_operation(["product"], strategy="constant", value="SECRET"),
        )
        blob = json.dumps(const.to_dict())
        assert "SECRET" not in blob
        assert const.to_dict()["operation"]["parameters"]["value"]["redacted"] is True

    def test_mode_tie_break_deterministic(self):
        frame = pd.DataFrame({"a": ["b", "a", "a", "b", None]})
        first = apply_transform(frame, fill_missing_operation(["a"], strategy="mode"))
        second = apply_transform(frame, fill_missing_operation(["a"], strategy="mode"))
        assert first.frame["a"].tolist() == second.frame["a"].tolist()
        assert first.frame["a"].iloc[-1] in {"a", "b"}

    def test_ffill_respects_group_by(self):
        frame = pd.DataFrame(
            {
                "g": ["x", "x", "y", "y"],
                "v": [1.0, np.nan, 2.0, np.nan],
            }
        )
        result = apply_transform(
            frame,
            fill_missing_operation(["v"], strategy="ffill", group_by="g"),
        )
        assert result.frame["v"].tolist() == [1.0, 1.0, 2.0, 2.0]

    def test_replace_sentinels(self):
        frame = _messy_sales()
        result = apply_transform(
            frame,
            replace_values_operation(
                ["sentinel"], sentinels=["N/A", "MISSING"], replace_with_null=True
            ),
        )
        assert pd.isna(result.frame.loc[101, "sentinel"])
        assert pd.isna(result.frame.loc[103, "sentinel"])
        assert "N/A" not in json.dumps(result.to_dict())


class TestTextCategoryNumericDates:
    def test_normalize_text_arabic_and_null_preservation(self):
        frame = _messy_sales()
        result = apply_transform(
            frame,
            normalize_text_operation(
                ["product"],
                strip=True,
                collapse_whitespace=True,
                case="none",
                empty_to_null=True,
            ),
        )
        assert result.frame.loc[100, "product"] == "Tea"
        assert result.frame.loc[101, "product"] == "قهوة"
        assert pd.isna(result.frame.loc[103, "product"])
        assert "None" not in result.frame["product"].astype(str).tolist()

    def test_normalize_refuses_numeric_column(self):
        with pytest.raises(ValidationError, match="non-text"):
            apply_transform(
                _messy_sales(),
                normalize_text_operation(["quantity"]),
            )

    def test_map_categories_explicit(self):
        frame = _messy_sales()
        # normalize case first for demo independence — map exact keys only
        mapped = apply_transform(
            frame,
            map_categories_operation(
                ["category"],
                mapping={"drink": "مشروب", "DRINK": "مشروب", "food": "طعام"},
                unknown="null",
            ),
        )
        assert mapped.frame.loc[100, "category"] == "مشروب"
        assert pd.isna(mapped.frame.loc[104, "category"])
        assert "مشروب" not in json.dumps(mapped.to_dict()["operation"])  # mapping redacted
        assert mapped.to_dict()["operation"]["parameters"]["mapping"]["redacted"] is True

    def test_clean_numeric_infinite_to_null(self):
        frame = _messy_sales()
        result = apply_transform(
            frame,
            clean_numeric_operation(["unit_price"], infinite_to_null=True),
        )
        assert pd.isna(result.frame.loc[103, "unit_price"])
        assert result.frame.loc[104, "unit_price"] == -1.0

    def test_parse_dates_explicit_format(self):
        frame = _messy_sales()
        with pytest.raises(ValidationError, match="could not parse"):
            apply_transform(
                frame,
                parse_dates_operation(
                    ["order_date"], format="%Y-%m-%d", on_error="raise"
                ),
            )
        coerced = apply_transform(
            frame,
            parse_dates_operation(["order_date"], format="%Y-%m-%d", on_error="null"),
        )
        assert pd.isna(coerced.frame.loc[103, "order_date"])
        assert coerced.frame.loc[100, "order_date"] == pd.Timestamp("2024-01-01")


class TestScenarioComposition:
    def test_end_to_end_cleaning_chain(self):
        frame = _messy_sales()
        before = frame.copy(deep=True)
        fp0 = None
        step = apply_transform(
            frame,
            select_columns_operation(
                ["product", "category", "quantity", "unit_price", "order_date", "sentinel"]
            ),
        )
        fp0 = step.input_fingerprint
        step = apply_transform(
            step.frame,
            normalize_text_operation(["product"], strip=True, collapse_whitespace=True),
        )
        step = apply_transform(
            step.frame,
            map_categories_operation(
                ["category"],
                mapping={"drink": "drink", "DRINK": "drink", "food": "food"},
                unknown="null",
            ),
        )
        step = apply_transform(
            step.frame,
            replace_values_operation(
                ["sentinel"], sentinels=["N/A", "MISSING"], replace_with_null=True
            ),
        )
        step = apply_transform(
            step.frame,
            clean_numeric_operation(["unit_price"], infinite_to_null=True),
        )
        step = apply_transform(
            step.frame,
            cast_columns_operation([{"column": "quantity", "to": "number"}], on_error="null"),
        )
        step = apply_transform(
            step.frame,
            fill_missing_operation(["quantity"], strategy="median"),
        )
        step = apply_transform(
            step.frame,
            parse_dates_operation(["order_date"], format="%Y-%m-%d", on_error="null"),
        )
        step = apply_transform(
            step.frame,
            drop_duplicates_operation(subset=["product", "category"], keep="first"),
        )
        step = apply_transform(step.frame, sort_rows_operation(["product"]))
        pd.testing.assert_frame_equal(frame, before)
        assert fp0 == apply_transform(
            frame, select_columns_operation(list(frame.columns))
        ).input_fingerprint
        assert step.output_row_count >= 1
        assert step.input_fingerprint != step.output_fingerprint or step.output_row_count != len(
            frame
        )
