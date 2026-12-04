"""R4-C typing fixes (mypy B1/B3/B4): the runtime behaviour they touch.

Each typing change was meant to change no result. These tests pin the few
places where a typing fix sits next to observable behaviour.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.contracts.loader import schema_contract_from_mapping
from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.core.types import Estimator, Fittable
from aidatasetkit.ingestion import load_table
from aidatasetkit.ingestion import sqlite as sqlite_reader
from aidatasetkit.models import ModelFactory
from aidatasetkit.models.classification.forest import (
    ExtraTreesClassifierStrategy,
    RandomForestClassifierStrategy,
)
from aidatasetkit.models.regression.forest import (
    ExtraTreesRegressorStrategy,
    RandomForestRegressorStrategy,
)
from aidatasetkit.profiling.datetime import summarize_datetime
from aidatasetkit.transform.operations import filter_rows
from aidatasetkit.transform.types import TransformLimits

# --------------------------------------------------------------------------- #
# B1: SQLite hardening version gate (disclosed in docs/limitations.md).
# --------------------------------------------------------------------------- #


class _Recorder:
    def __init__(self) -> None:
        self.calls: list[tuple[int, int]] = []

    def setconfig(self, operation: int, value: int) -> bool:
        self.calls.append((operation, value))
        return bool(value)


def test_sqlite_hardening_runs_exactly_when_python_provides_it() -> None:
    recorder = _Recorder()
    sqlite_reader._harden(recorder)  # duck-typed: only setconfig is used
    if sys.version_info >= (3, 12) and hasattr(sqlite3, "SQLITE_DBCONFIG_DEFENSIVE"):
        assert (sqlite3.SQLITE_DBCONFIG_DEFENSIVE, 1) in recorder.calls
        assert (sqlite3.SQLITE_DBCONFIG_TRUSTED_SCHEMA, 0) in recorder.calls
    elif sys.version_info < (3, 12):
        # Python 3.11: no Connection.setconfig, so nothing is attempted.
        assert recorder.calls == []


def test_sqlite_stays_read_only_on_every_python(tmp_path: Path) -> None:
    path = tmp_path / "t.sqlite"
    connection = sqlite3.connect(path)
    try:
        connection.execute("CREATE TABLE people (id INTEGER, name TEXT)")
        connection.executemany("INSERT INTO people VALUES (?, ?)", [(1, "a"), (2, "b")])
        connection.commit()
    finally:
        connection.close()
    before = path.read_bytes()
    loaded = load_table(path)
    assert list(loaded.frame["id"]) == [1, 2]
    assert path.read_bytes() == before


# --------------------------------------------------------------------------- #
# models / training: typing only.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "strategy",
    [
        RandomForestRegressorStrategy,
        ExtraTreesRegressorStrategy,
        RandomForestClassifierStrategy,
        ExtraTreesClassifierStrategy,
    ],
)
def test_forest_capabilities_are_unchanged(strategy: type) -> None:
    caps = strategy.capabilities
    assert caps.supports_sparse_input is False
    assert caps.handles_missing_values is True
    assert caps.requires_scaling is False
    assert caps.is_baseline is False
    assert caps.interpretability_level.value == "medium"


def test_factory_create_returns_fittable_and_estimator_where_predict_exists() -> None:
    forest = ModelFactory.create("random_forest_regressor")
    dbscan = ModelFactory.create("dbscan")
    assert isinstance(forest, Fittable) and isinstance(forest, Estimator)
    assert isinstance(dbscan, Fittable)
    assert not isinstance(dbscan, Estimator)


# --------------------------------------------------------------------------- #
# profiling.datetime: view("i8") in place of asi8.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize("tz", [None, "Asia/Riyadh"])
def test_datetime_summary_reads_the_same_epoch_offsets(unit: str, tz: str | None) -> None:
    stamps = pd.to_datetime(
        ["2020-01-01", None, "2020-01-03", "2020-01-02", "2020-01-03"]
    ).as_unit(unit)
    series = pd.Series(stamps)
    if tz:
        series = series.dt.tz_localize(tz)
    summary = summarize_datetime(series, expected_cadence="1D")
    assert summary is not None
    assert summary.resolution == unit
    assert summary.valid_count == 4
    assert summary.distinct_valid_count == 3
    assert summary.duplicate_timestamp_count == 1
    assert summary.is_regular is True
    assert summary.observed_cadence == "P1DT0H0M0S"
    assert summary.missing_expected_observation_count == 0
    # Independent oracle: the int64 epoch offsets numpy itself reports.
    epoch = series.dropna().to_numpy(dtype="datetime64[ns]").astype("int64")
    assert len(np.unique(epoch)) == summary.distinct_valid_count


# --------------------------------------------------------------------------- #
# contracts.loader: a non-string type keeps its refusal and message.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("bad", [None, 5, ["text"], True])
def test_contract_type_must_be_a_string(bad: object) -> None:
    payload = {"columns": [{"name": "a", "type": bad}]}
    with pytest.raises(ValidationError) as caught:
        schema_contract_from_mapping(payload)
    assert str(caught.value) == (
        "columns[0].type must be one of "
        "['text', 'integer', 'number', 'boolean', 'date', 'category'], "
        f"got {bad!r}."
    )


# --------------------------------------------------------------------------- #
# transform.operations: duplicate labels never reach the mask.
# --------------------------------------------------------------------------- #


def test_filter_rows_refuses_a_label_that_selects_two_columns() -> None:
    frame = pd.DataFrame([[1, 2], [3, 4]], columns=["a", "a"])
    parameters = {"predicates": ({"column": "a", "op": "eq", "value": 1},)}
    with pytest.raises(ValidationError, match="selects more than one column"):
        filter_rows(frame, parameters, limits=TransformLimits())


def test_filter_rows_result_is_unchanged_on_unique_labels() -> None:
    frame = pd.DataFrame({"a": [1, 2, None, 4], "b": list("wxyz")})
    parameters = {
        "predicates": (
            {"column": "a", "op": "ge", "value": 2},
            {"column": "b", "op": "ne", "value": "z"},
        )
    }
    out = filter_rows(frame, parameters, limits=TransformLimits()).frame
    assert list(out["b"]) == ["x"]
