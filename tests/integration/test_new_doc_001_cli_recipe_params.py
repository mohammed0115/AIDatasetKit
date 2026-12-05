"""NEW-DOC-001: CLI ``transform`` recipe steps with omitted parameters.

A step that left out a parameter used to reach the handler and fail as
``InternalError (cause: KeyError)``. Now every step goes through its
``*_operation()`` builder: an omitted optional parameter takes the builder's
default, so the CLI output equals the Python API call with only the required
arguments; a missing required parameter is a ``ValidationError`` naming the
step index, the operation and the parameter, and the command exits 1.

Oracle for the defaults: the same input loaded with ``load_table``, run through
``TransformPipeline`` with the builder called on the required arguments only,
written with the CLI's own CSV writer, compared byte for byte.
"""

from __future__ import annotations

import inspect
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import aidatasetkit.transform.types as transform_types
from aidatasetkit.cli import EXIT_CODES, main
from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.ingestion import load_table
from aidatasetkit.transform import TransformPipeline
from aidatasetkit.transform.recipe import RECIPE_BUILDERS, operation_from_recipe_step
from aidatasetkit.visualization.exports import write_neutralized_csv

INPUT = (
    "id,a,n,d\n"
    "1, x ,1,2020-01-01\n"
    "1, x ,1,2020-01-01\n"
    "2,y,3,2020-01-03\n"
    "3,,4,2020-01-04\n"
)

#: Every recipe operation with its required parameters only (valid on INPUT).
REQUIRED_ONLY: dict[str, dict[str, Any]] = {
    "select_columns": {"columns": ["id", "n"]},
    "drop_columns": {"columns": ["d"]},
    "rename_columns": {"mapping": {"id": "key"}},
    "reorder_columns": {"columns": ["d", "n", "a", "id"]},
    "filter_rows": {"predicates": [{"column": "n", "op": "gt", "value": 1}]},
    "sort_rows": {"columns": ["n"]},
    "cast_columns": {"casts": [{"column": "n", "to": "number"}]},
    "drop_duplicates": {},
    "derive_column": {
        "name": "z",
        "op": "add",
        "left": "n",
        "right": 1,
        "left_is_column": True,
        "right_is_column": False,
    },
    "drop_missing": {"columns": ["a"]},
    "fill_missing": {"columns": ["a"], "strategy": "mode"},
    "replace_values": {"columns": ["n"], "sentinels": [4]},
    "normalize_text": {"columns": ["a"]},
    "map_categories": {
        "columns": ["d"],
        "mapping": {"2020-01-01": "q1", "2020-01-03": "q1", "2020-01-04": "q1"},
    },
    "clean_numeric": {"columns": ["n"]},
    "parse_dates": {"columns": ["d"], "format": "%Y-%m-%d"},
    "group_aggregate": {
        "group_by": ["id"],
        "aggregations": [{"column": "n", "fn": "sum", "name": "total"}],
    },
    "pivot": {"index": ["id"], "columns": "d", "values": "n"},
    "unpivot": {"id_vars": ["id"], "value_vars": ["n"]},
    "scale_columns": {"columns": ["n"], "method": "minmax"},
}

#: (operation, required parameter) for every required parameter of every builder.
REQUIRED_PARAMS = [
    (op_id, name)
    for op_id, builder in sorted(RECIPE_BUILDERS.items())
    for name, spec in inspect.signature(builder).parameters.items()
    if spec.default is inspect.Parameter.empty
]


@pytest.fixture()
def table(tmp_path: Path) -> Path:
    path = tmp_path / "in.csv"
    path.write_text(INPUT, encoding="utf-8")
    return path


def _write_recipe(path: Path, op_id: str, parameters: dict[str, Any]) -> Path:
    step = {"operation_id": op_id, "parameters": parameters}
    path.write_text(json.dumps({"operations": [step]}), encoding="utf-8")
    return path


def _run(table: Path, recipe: Path, out: Path) -> int:
    return main(["transform", str(table), "--recipe", str(recipe), "--output", str(out)])


def test_registry_covers_every_single_input_operation() -> None:
    declared = {
        getattr(transform_types, name)
        for name in transform_types.__all__
        if name.isupper() and isinstance(getattr(transform_types, name), str)
    }
    assert set(RECIPE_BUILDERS) == declared - {transform_types.JOIN_TABLES}
    assert set(REQUIRED_ONLY) == set(RECIPE_BUILDERS)


@pytest.mark.parametrize("op_id", sorted(REQUIRED_ONLY))
def test_omitted_optional_parameters_take_builder_defaults(
    tmp_path: Path, table: Path, op_id: str, capsys: pytest.CaptureFixture[str]
) -> None:
    params = REQUIRED_ONLY[op_id]
    builder = RECIPE_BUILDERS[op_id]
    expected_op = builder(**params)
    built = operation_from_recipe_step(0, op_id, params)
    assert built == expected_op

    out = tmp_path / "o.csv"
    rc = _run(table, _write_recipe(tmp_path / "r.json", op_id, params), out)
    err = capsys.readouterr().err
    assert rc == EXIT_CODES["ok"], err
    assert "InternalError" not in err

    result = TransformPipeline().run(load_table(table).frame, [expected_op])
    expected = tmp_path / "expected.csv"
    write_neutralized_csv(result.frame, expected, neutralize_formulas=True)
    assert out.read_bytes() == expected.read_bytes()


@pytest.mark.parametrize(("op_id", "missing"), REQUIRED_PARAMS)
def test_missing_required_parameter_is_a_named_validation_error(
    tmp_path: Path, table: Path, op_id: str, missing: str, capsys: pytest.CaptureFixture[str]
) -> None:
    params = {k: v for k, v in REQUIRED_ONLY[op_id].items() if k != missing}
    with pytest.raises(ValidationError) as caught:
        operation_from_recipe_step(3, op_id, params)
    assert str(caught.value) == (
        f"operations[3] ({op_id}): missing required parameter(s) {missing!r}."
    )

    out = tmp_path / "o.csv"
    rc = _run(table, _write_recipe(tmp_path / "r.json", op_id, params), out)
    lines = [line for line in capsys.readouterr().err.splitlines() if line.strip()]
    assert rc == EXIT_CODES["usage"] == 1
    assert lines == [
        f"error: ValidationError: operations[0] ({op_id}): "
        f"missing required parameter(s) {missing!r}."
    ]
    assert not out.exists()


def test_missing_required_parameter_subprocess_exit_code(tmp_path: Path, table: Path) -> None:
    recipe = tmp_path / "r.json"
    recipe.write_text(
        json.dumps(
            {
                "operations": [
                    {"operation_id": "drop_duplicates", "parameters": {}},
                    {"operation_id": "scale_columns", "parameters": {"columns": ["n"]}},
                ]
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "o.csv"
    proc = subprocess.run(
        [sys.executable, "-m", "aidatasetkit.cli", "transform", str(table),
         "--recipe", str(recipe), "--output", str(out)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == EXIT_CODES["usage"] == 1
    assert "Traceback" not in proc.stderr
    assert "InternalError" not in proc.stderr
    assert proc.stderr.strip() == (
        "error: ValidationError: operations[1] (scale_columns): "
        "missing required parameter(s) 'method'."
    )
    assert not out.exists()
    assert not out.with_suffix(".lineage.json").exists()


def test_unknown_parameter_is_a_named_validation_error(
    tmp_path: Path, table: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    params = {"columns": ["a"], "stirp": False}
    rc = _run(table, _write_recipe(tmp_path / "r.json", "normalize_text", params), tmp_path / "o.csv")
    err = capsys.readouterr().err
    assert rc == EXIT_CODES["usage"]
    assert "error: ValidationError: operations[0] (normalize_text): unknown parameter(s) 'stirp'" in err
    assert "InternalError" not in err


def test_builder_refusal_names_the_step(
    tmp_path: Path, table: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    params = {"columns": ["n"], "method": "zscore"}
    rc = _run(table, _write_recipe(tmp_path / "r.json", "scale_columns", params), tmp_path / "o.csv")
    err = capsys.readouterr().err
    assert rc == EXIT_CODES["usage"]
    assert "error: ValidationError: operations[0] (scale_columns): method must be one of" in err
