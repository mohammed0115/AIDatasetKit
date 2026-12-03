"""Clean and transform with declared operations; every step is recorded."""

from _data import customers

from aidatasetkit.transform import (
    TransformPipeline,
    derive_column_operation,
    fill_missing_operation,
    filter_rows_operation,
    normalize_text_operation,
)

frame = customers()
frame.loc[[0, 1], "monthly_spend"] = None
frame["region"] = frame["region"].str.upper() + "  "

result = TransformPipeline().run(
    frame,
    [
        normalize_text_operation(["region"], strip=True, case="lower"),
        fill_missing_operation(["monthly_spend"], strategy="median"),
        derive_column_operation(name="spend_x12", op="mul", left="monthly_spend", right=12,
                                left_is_column=True, right_is_column=False),
        filter_rows_operation([{"column": "tenure_months", "op": "ge", "value": 3}]),
    ],
)
print(result.frame.head(3))
print([step.operation_id for step in result.steps])
assert result.frame["monthly_spend"].isna().sum() == 0
assert set(result.frame["region"]) <= {"north", "south", "east"}
assert frame["monthly_spend"].isna().sum() == 2  # the input is never modified
