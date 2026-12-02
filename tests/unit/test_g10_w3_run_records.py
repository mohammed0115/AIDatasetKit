"""G10-W3: transform history + uniform run records (G10-04, G10-05)."""

from __future__ import annotations

import pandas as pd
import pytest

from aidatasetkit.core.exceptions import SchemaError
from aidatasetkit.evidence import RunRecord, operation_from_transform_result
from aidatasetkit.facade import AIDataFacade
from aidatasetkit.transform import select_columns_operation, apply_transform


def test_g10_04_transform_history_via_operation_evidence() -> None:
    frame = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    result = apply_transform(frame, select_columns_operation(["a"]))
    record = operation_from_transform_result(result)
    payload = record.to_dict()
    assert payload["status"] == "success"
    assert "a" in str(payload["result"]) or "select" in payload["operation"]
    assert "frame" not in payload["result"]


def test_g10_05_facade_uniform_run_record() -> None:
    facade = AIDataFacade(target="y", task="regression")
    frame = pd.DataFrame({"x": [1, 2, 3], "y": [0, 1, 0]})
    facade.transform(frame, select_columns_operation(["x", "y"]))
    records = facade.operation_records()
    assert len(records) == 1
    assert records[0].status == "success"
    run = facade.run_record()
    assert isinstance(run, RunRecord)
    blob = run.to_dict()
    assert blob["schema_kind"] == "run_record"
    assert blob["operation_count"] == 1
    assert "fabricate" in " ".join(blob["limitations"]).lower()


def test_g10_05_failed_operations_are_recorded() -> None:
    from aidatasetkit.transform import TransformOperation

    facade = AIDataFacade(target="y", task="regression")
    frame = pd.DataFrame({"x": [1], "y": [0]})
    with pytest.raises(Exception):
        facade.transform(
            frame,
            TransformOperation(
                operation_id="select_columns",
                parameters={"columns": ["missing"]},
            ),
        )
    assert any(item.status in {"failed", "refused"} for item in facade.operation_records())


def test_g10_05_no_fabricated_lineage() -> None:
    run = RunRecord(operations=())
    assert run.to_dict()["operation_count"] == 0
    assert not any("invented" in item.lower() for item in run.limitations)
