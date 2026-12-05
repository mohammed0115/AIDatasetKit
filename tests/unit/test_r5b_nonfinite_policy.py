"""ARCH-005 residual (R5-B): one deliberate non-finite policy for JSON outputs.

Policy (``aidatasetkit.core.serialization`` module docstring): NaN, ``pd.NA``
and ``pd.NaT`` are missing and become ``null`` everywhere; an infinity is never
silently written as ``null``. It is refused with a library error unless the
output declares a count of replaced cells:

* audit artifacts (``canonical``/``canonical_json``): ``SerializationError``;
* dashboard panel cells: ``ValidationError``;
* agent-context result tables (``json_cell``): ``null`` plus
  ``non_finite_cells``.

Each site is tested with ``+inf``, ``-inf`` and ``nan`` (Python and numpy
floats). The dashboard and agent-context cell converters now share
``json_scalar``; they are checked against verbatim copies of the pre-R5-B
converters (``7fdb45f``) on every value class they handle.
"""

from __future__ import annotations

import datetime as dt
import decimal
import json
import math
from typing import Any

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.core.exceptions import SerializationError, ValidationError
from aidatasetkit.core.serialization import canonical, canonical_json, json_scalar
from aidatasetkit.evidence import serialization as evidence_serialization
from aidatasetkit.evidence.agent_context import result_payload
from aidatasetkit.evidence.context_builder import json_cell
from aidatasetkit.visualization.dashboard import _cell, _panel, build_dashboard

INF, NINF, NAN = float("inf"), float("-inf"), float("nan")
NON_FINITE: list[Any] = [INF, NINF, NAN, np.float64(INF), np.float32(NINF), np.float64(NAN)]


# --------------------------------------------------------------------------- #
# Verbatim pre-R5-B converters (oracle).
# --------------------------------------------------------------------------- #


def _old_dashboard_cell(value: Any, *, column: str) -> Any:
    if value is None:
        return None
    if isinstance(value, (pd.Timestamp, pd.Period)):
        return str(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if math.isnan(number):
            return None
        if math.isinf(number):
            raise ValidationError(f"Column {column!r} holds a non-finite value; it cannot be exported.")
        return number
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (int, str)):
        return value
    return str(value)


def _old_json_cell(value: Any) -> Any:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (pd.Timestamp, pd.Period)):
        return str(value)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return None if math.isnan(number) or math.isinf(number) else number
    if isinstance(value, (int, str)):
        return value
    return str(value)


class _Weird:
    def __str__(self) -> str:
        return "weird"

    def __repr__(self) -> str:
        # A stable test ID: the default repr holds a memory address, which
        # differs between pytest-xdist workers (ADK-10).
        return "_Weird()"


_VALUES: list[Any] = [
    *NON_FINITE, None, pd.NA, pd.NaT, 0.0, -0.0, 1.5, np.float32(2.5), np.float16(1.0),
    True, False, np.bool_(True), 0, -7, 2**70, np.int8(-3), np.uint64(2**63), "x", "",
    pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-02", tz="UTC"), pd.Period("2024-01", "M"),
    dt.date(2024, 1, 2), dt.datetime(2024, 1, 2, 3), dt.timedelta(1), pd.Timedelta(1, "D"),
    decimal.Decimal("1.5"), decimal.Decimal("Infinity"), b"x", _Weird(), (1, 2),
]


def _outcome(function: Any, value: Any) -> tuple[str, str, str]:
    try:
        result = function(value)
    except Exception as error:  # noqa: BLE001 - errors are part of the contract
        return ("error", type(error).__name__, str(error))
    return ("value", type(result).__name__, repr(result))


@pytest.mark.parametrize("value", _VALUES, ids=repr)
def test_dashboard_cell_identical_to_pre_r5b(value: Any) -> None:
    assert _outcome(lambda v: _cell(v, column="c"), value) == _outcome(
        lambda v: _old_dashboard_cell(v, column="c"), value
    )


@pytest.mark.parametrize("value", _VALUES, ids=repr)
def test_agent_context_cell_identical_to_pre_r5b(value: Any) -> None:
    assert _outcome(json_cell, value) == _outcome(_old_json_cell, value)


def test_json_scalar_leaves_only_the_infinity_decision_to_callers() -> None:
    assert json_scalar(INF) == INF and type(json_scalar(np.float32(NINF))) is float
    assert json_scalar(NINF) == NINF
    for missing in (NAN, np.float64(NAN), None, pd.NA, pd.NaT):
        assert json_scalar(missing) is None
    assert evidence_serialization.json_scalar is json_scalar


# --------------------------------------------------------------------------- #
# Each site, through its public entry point.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("value", NON_FINITE, ids=repr)
def test_canonical_refuses_infinity_and_nulls_nan(value: Any) -> None:
    if math.isnan(float(value)):
        assert canonical({"a": value}) == {"a": None}
        assert json.loads(canonical_json({"a": value})) == {"a": None}
    else:
        sign = "+" if float(value) > 0 else "-"
        with pytest.raises(SerializationError, match=rf"\$\.a is \{sign}infinity"):
            canonical_json({"a": value})


@pytest.mark.parametrize("value", NON_FINITE, ids=repr)
def test_dashboard_refuses_infinity_and_nulls_nan(value: Any) -> None:
    frame = pd.DataFrame({"x": [1, 2], "y": np.array([1.0, value], dtype=float)})

    def panel() -> Any:
        return _panel(frame, panel_id="p", title="t", kind="line", x="x", y=["y"],
                      units=None, source={})

    if math.isnan(float(value)):
        board = build_dashboard("d", [panel()])
        assert [row["y"] for row in board.to_dict()["panels"][0]["rows"]] == [1.0, None]
        json.loads(board.to_json())  # strict JSON (allow_nan=False) succeeds
    else:
        with pytest.raises(ValidationError, match="'y' holds a non-finite value"):
            panel()


class _Result:
    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame

    def to_dict(self) -> dict[str, Any]:
        return {"operation": "synthetic"}


@pytest.mark.parametrize("value", NON_FINITE, ids=repr)
def test_agent_context_nulls_and_counts_every_non_finite_cell(value: Any) -> None:
    frame = pd.DataFrame({"x": [1, 2, 3], "y": np.array([1.0, value, value], dtype=float)})
    payload = result_payload(_Result(frame), allow_columns=("y",))
    assert [row["y"] for row in payload["results"]] == [1.0, None, None]
    assert payload["non_finite_cells"] == 2  # declared, not silent
    json.dumps(payload, allow_nan=False)  # strict JSON


def test_agent_context_counts_nothing_for_finite_tables() -> None:
    frame = pd.DataFrame({"x": [1, 2], "y": [1.0, 2.0]})
    payload = result_payload(_Result(frame), allow_columns=("y",))
    assert payload["non_finite_cells"] == 0
