"""R3-B: facade constructor, typed delegates and run-record coverage.

ARCH-004 (+P13-F01): a target-free analytics session; delegates typed with
their target's return type. ARCH-003: an explicit, tested declaration of which
public methods record an operation (G10-05 scope).

Oracles: the delegated function's own return annotation
(``typing.get_type_hints`` on the target), the facade source parsed with
:mod:`ast` (which methods call a ``_record_*`` helper), and record counts
observed before/after each call.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import json
import textwrap
import typing

import pandas as pd
import pytest

from aidatasetkit.core.exceptions import SchemaError, WorkflowStateError
from aidatasetkit.facade import RECORDED_OPERATIONS, AIDataFacade
from aidatasetkit.facade import facade as facade_module
from aidatasetkit.transform import join_tables_operation, select_columns_operation

FRAME = pd.DataFrame(
    {
        "d": pd.date_range("2024-01-01", periods=6, freq="MS"),
        "v": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "id": range(6),
    }
)


# --------------------------------------------------------------------------- #
# ARCH-004: target-free analytics session
# --------------------------------------------------------------------------- #


def test_an_analytics_session_needs_no_target() -> None:
    session = AIDataFacade.for_analytics()
    result = session.aggregate_by_period(
        FRAME, time_column="d", frequency="month",
        aggregations=[{"column": "v", "fn": "sum", "name": "t"}],
    )
    # Oracle: plain pandas month sums.
    expected = FRAME.groupby(FRAME["d"].dt.to_period("M"))["v"].sum().tolist()
    assert result.frame["t"].tolist() == expected
    assert session.status["target"] is None


def test_an_analytics_session_refuses_the_modelling_path() -> None:
    session = AIDataFacade.for_analytics()
    with pytest.raises(WorkflowStateError, match="for_analytics"):
        session.load(FRAME)
    with pytest.raises(WorkflowStateError):
        session.profile()


def test_the_default_constructor_still_requires_a_target_and_points_to_analytics() -> None:
    with pytest.raises(SchemaError, match="for_analytics"):
        AIDataFacade()


def _delegate_targets() -> dict[str, typing.Callable[..., typing.Any]]:
    targets = {}
    for name, member in inspect.getmembers(AIDataFacade, inspect.isfunction):
        if name.startswith("_"):
            continue
        tree = ast.parse(textwrap.dedent(inspect.getsource(member)))
        func = typing.cast(ast.FunctionDef, tree.body[0])
        imports = [n for n in func.body if isinstance(n, ast.ImportFrom)]
        returns = [
            n.value.func.id
            for n in ast.walk(func)
            if isinstance(n, ast.Return)
            and isinstance(n.value, ast.Call)
            and isinstance(n.value.func, ast.Name)
        ]
        for imp in imports:
            for alias in imp.names:
                if alias.name in returns:
                    targets[name] = getattr(importlib.import_module(imp.module), alias.name)
    return targets


def _facade_hints(method: typing.Callable[..., typing.Any]) -> typing.Any:
    namespace = dict(vars(facade_module))
    block = next(
        node for node in ast.parse(inspect.getsource(facade_module)).body
        if isinstance(node, ast.If) and ast.unparse(node.test) == "TYPE_CHECKING"
    )
    exec(compile(ast.Module(body=block.body, type_ignores=[]), "<type-checking>", "exec"), namespace)  # noqa: S102
    return typing.get_type_hints(method, globalns=namespace)["return"]


@pytest.mark.parametrize("method", sorted(_delegate_targets()))
def test_each_delegate_returns_its_target_type(method: str) -> None:
    target = _delegate_targets()[method]
    expected = target if inspect.isclass(target) else typing.get_type_hints(target)["return"]
    assert _facade_hints(getattr(AIDataFacade, method)) == expected


def test_no_public_delegate_is_typed_any() -> None:
    untyped = sorted(
        name for name in _delegate_targets()
        if inspect.signature(getattr(AIDataFacade, name)).return_annotation in ("Any", typing.Any)
    )
    assert not untyped, untyped


def test_most_delegates_are_covered() -> None:
    assert len(_delegate_targets()) >= 40


def test_the_recording_delegates_are_typed_too() -> None:
    from aidatasetkit.evidence.context_types import AnalyticalContext
    from aidatasetkit.transform import JoinResult, TransformPipelineResult, TransformResult

    expected = {
        "transform": TransformResult,
        "transform_pipeline": TransformPipelineResult,
        "join_tables": JoinResult,
        "build_analytical_context": AnalyticalContext,
    }
    for name, kind in expected.items():
        assert _facade_hints(getattr(AIDataFacade, name)) is kind, name


# --------------------------------------------------------------------------- #
# ARCH-003: declared run-record coverage
# --------------------------------------------------------------------------- #


def _methods_that_record() -> set[str]:
    tree = ast.parse(inspect.getsource(facade_module))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AIDataFacade")
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}

    def records(name: str, seen: set[str]) -> bool:
        if name in seen or name not in methods:
            return False
        seen.add(name)
        for node in ast.walk(methods[name]):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
                if node.attr.startswith("_record_"):
                    return True
        return False

    return {name for name in methods if not name.startswith("_") and records(name, set())}


def test_the_declaration_matches_the_source() -> None:
    assert set(RECORDED_OPERATIONS) == _methods_that_record()


def _count(session: AIDataFacade) -> int:
    return len(session.operation_records())


def test_each_declared_operation_records_success_and_failure() -> None:
    left = pd.DataFrame({"id": [1, 2], "y": [0, 1], "v": [1.0, 2.0]})
    right = pd.DataFrame({"id": [1, 2], "z": [3, 4]})
    session = AIDataFacade(target="y", task="classification")

    calls = {
        "load": (lambda: session.load(left), lambda: session.load(left.drop(columns=["y"]))),
        "profile": (lambda: session.profile(), None),
        "check_quality": (lambda: session.check_quality(), None),
        "transform": (
            lambda: session.transform(left, select_columns_operation(["id"])),
            lambda: session.transform(left, select_columns_operation(["nope"])),
        ),
        "transform_pipeline": (
            lambda: session.transform_pipeline(left, [select_columns_operation(["id"])]),
            lambda: session.transform_pipeline(left, [select_columns_operation(["nope"])]),
        ),
        "join_tables": (
            lambda: session.join_tables(left, right, join_tables_operation(left_on=["id"], right_on=["id"], how="inner")),
            lambda: session.join_tables(left, right, join_tables_operation(left_on=["nope"], right_on=["id"], how="inner")),
        ),
        "build_analytical_context": (
            lambda: session.build_analytical_context(statistics={"n": 2}),
            lambda: session.build_analytical_context(limits="bogus"),
        ),
    }
    assert set(calls) == set(RECORDED_OPERATIONS)
    for name, (ok, bad) in calls.items():
        before = _count(session)
        ok()
        assert _count(session) == before + 1, name
        record = session.operation_records()[-1]
        assert (record.operation, record.status) == (name, "success")
        if bad is None:
            continue
        before = _count(session)
        with pytest.raises(Exception):
            bad()
        assert _count(session) == before + 1, name
        record = session.operation_records()[-1]
        assert record.operation == name and record.status in {"failed", "refused"}


def test_undeclared_delegates_do_not_record() -> None:
    session = AIDataFacade.for_analytics()
    session.aggregate_by_period(
        FRAME, time_column="d", frequency="month",
        aggregations=[{"column": "v", "fn": "sum", "name": "t"}],
    )
    assert "aggregate_by_period" not in RECORDED_OPERATIONS
    assert _count(session) == 0


def test_the_log_survives_a_new_load() -> None:
    frame = pd.DataFrame({"y": [0, 1] * 10, "x": range(20)})
    session = AIDataFacade(target="y", task="classification")
    session.transform(frame, select_columns_operation(["x"]))
    session.load(frame)
    session.load(frame)
    assert [r.operation for r in session.operation_records()] == ["transform", "load", "load"]


def test_a_refused_load_is_recorded_without_data_values() -> None:
    frame = pd.DataFrame({"y": ["SECRET-LABEL-A", "SECRET-LABEL-B"] * 10, "x": range(20)})
    session = AIDataFacade(target="y", task="classification", positive_label="SECRET-NOT-THERE")
    with pytest.raises(Exception) as caught:
        session.load(frame)
    assert "SECRET" in str(caught.value)  # precondition: the message quotes values
    record = session.operation_records()[-1]
    assert (record.operation, record.status) == ("load", "failed")
    assert "SECRET" not in json.dumps(session.run_record().to_dict())
