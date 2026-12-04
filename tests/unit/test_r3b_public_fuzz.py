"""R3-B (ARCH-002 / NEW-TYPE-002): fuzz the facade delegates for raw builtin errors.

Acceptance (independent register, ARCH-002): bad parameter types, bad enum
values and empty frames passed through the public facade produce only
:class:`~aidatasetkit.core.exceptions.AIDatasetKitError` subclasses -- never a
bare ``ValueError``/``TypeError``/``KeyError`` from this library or from
pandas/numpy/scipy underneath.

Oracle: Python's own type system. Each call is classified by
``isinstance(error, AIDatasetKitError)``; the implementation's messages and
codes are not consulted. The valid call for every delegate is checked to
succeed first, so a mutation that fails is failing because of the mutation.

Entries in ``PENDING_OTHER_STREAM`` are leaks whose fix lives in a file
another R3 stream owns; they are listed (xfail, strict) so the integrator
sees them turn green and deletes them after merging.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import textwrap
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.core.exceptions import AIDatasetKitError
from aidatasetkit.facade import AIDataFacade
from aidatasetkit.transform import join_tables_operation, select_columns_operation

N = 24
FRAME = pd.DataFrame(
    {
        "d": pd.date_range("2022-01-01", periods=N, freq="MS"),
        "g": ["a", "b"] * (N // 2),
        "c": ["x", "y", "z"] * (N // 3),
        "v": np.arange(1.0, N + 1),
        "w": np.arange(float(N), 0.0, -1.0),
        "id": range(N),
        "m": ["p;q", "q", "p"] * (N // 3),
    }
)
PERIODS = pd.DataFrame({"period": ["2024-01", "2024-02", "2024-03"], "v": [1.0, 2.0, 3.0]})


class _Opaque:
    """An object no public parameter accepts."""

    def __repr__(self) -> str:
        return "<opaque>"


#: Values substituted, one at a time, for every keyword of a valid call.
BAD_VALUES: tuple[Any, ...] = (
    _Opaque(),
    "__bogus__",
    -1,
    0,
    2.5,
    float("nan"),
    None,
    [],
    {},
    True,
    ("__bogus__",),
    {"__bogus__": 1},
)

#: Replacements for frame arguments.
BAD_FRAMES: tuple[Any, ...] = (
    pd.DataFrame(),
    FRAME.iloc[0:0],
    "not a frame",
    None,
)


def _calls() -> dict[str, tuple[tuple[Any, ...], dict[str, Any]]]:
    return {
        "aggregate_by_period": (
            (FRAME,),
            {
                "time_column": "d",
                "frequency": "month",
                "aggregations": [{"column": "v", "fn": "sum", "name": "t"}],
            },
        ),
        "compare_periods": (
            (PERIODS,),
            {"value_column": "v", "baseline_period": "2024-01", "comparison_period": "2024-02"},
        ),
        "period_over_period": ((PERIODS,), {"value_column": "v", "frequency": "month"}),
        "rolling_metrics": ((FRAME,), {"value_column": "v", "window": 3, "order_by": "d"}),
        "detect_trend": ((FRAME,), {"value_column": "v", "order_by": "d"}),
        "temporal_anomaly_candidates": ((FRAME,), {"value_column": "v", "order_by": "d"}),
        "seasonality_indicators": (
            (FRAME,),
            {"value_column": "v", "order_by": "d", "seasonal_period": 4},
        ),
        "compare_datasets": ((FRAME, FRAME), {"value_columns": ["v"]}),
        "compare_segments": (
            (FRAME,),
            {"segment_column": "g", "segment_a": "a", "segment_b": "b", "value_columns": ["v"]},
        ),
        "forecast": (
            (FRAME,),
            {
                "value_column": "v",
                "order_by": "d",
                "method": "naive",
                "horizon": 2,
                "frequency": "month",
                "train_cutoff": pd.Timestamp("2023-06-01"),
            },
        ),
        "backtest_forecast": (
            (FRAME,),
            {"value_column": "v", "order_by": "d", "method": "naive", "frequency": "month"},
        ),
        "categorical_association": ((FRAME,), {"row": "g", "column": "c"}),
        "multivariate_summary": ((FRAME,), {"columns": ["v", "w"]}),
        "ttest_independent": (([1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 6.0]), {}),
        "mann_whitney_u": (([1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 6.0]), {}),
        "assign_categorical_segments": ((FRAME,), {"column": "g"}),
        "assign_numeric_bins": ((FRAME,), {"column": "v", "bins": 3}),
        "scale_frame": ((FRAME,), {"columns": ["v"]}),
        "percentile_ranks": (([1.0, 2.0, 3.0],), {}),
        "weighted_metric": (([1.0, 2.0], [1.0, 1.0]), {}),
        "composite_metric": (({"a": 1.0}, {"a": 1.0}), {}),
        "deterministic_score": ((FRAME,), {"weights": {"v": 1.0}}),
        "financial_trend": (
            (FRAME,),
            {"time_column": "d", "frequency": "month", "revenue_column": "v", "cost_column": "w"},
        ),
        "flatten_records": (([{"a": 1, "b": {"c": 2}}],), {}),
        "split_multi_value": ((FRAME,), {"column": "m"}),
        "multi_value_frequencies": ((FRAME,), {"column": "m"}),
        "discover_relationships": (({"x": FRAME[["id", "v"]], "y": FRAME[["id", "w"]]},), {}),
        "check_dataset_schema_compatibility": (
            (FRAME, FRAME),
            {"left_on": ["id"], "right_on": ["id"]},
        ),
        "cross_dataset_compare": ((FRAME, FRAME), {"value_columns": ["v"]}),
        "transform": ((FRAME, select_columns_operation(["id", "v"])), {}),
        "join_tables": (
            (
                FRAME[["id", "v"]],
                FRAME[["id", "w"]],
                join_tables_operation(left_on=["id"], right_on=["id"], how="inner"),
            ),
            {},
        ),
    }


#: (method, parameter) -> file and stream that own the fix. Temporary: these
#: raw errors come from files another R3 stream owns. ``"*"`` covers every
#: parameter of the method. The integrator empties this after merging; the
#: pending test below fails as soon as an entry stops leaking, so a stale
#: entry cannot hide a regression elsewhere.
PENDING_OTHER_STREAM: dict[tuple[str, str], str] = {
    ("compare_segments", "*"): "R3-C: aidatasetkit/trends/segment_compare.py",
    ("check_dataset_schema_compatibility", "left_on"): (
        "R3-C: aidatasetkit/contracts/relationship.py (tuple(left_on) on a non-iterable)"
    ),
    ("check_dataset_schema_compatibility", "right_on"): (
        "R3-C: aidatasetkit/contracts/relationship.py (tuple(right_on) on a non-iterable)"
    ),
}


def _pending(method: str, param: str) -> bool:
    return (method, param) in PENDING_OTHER_STREAM or (method, "*") in PENDING_OTHER_STREAM


def _invoke(method: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> BaseException | None:
    # A clustering session needs no target; the delegates ignore session state.
    session = AIDataFacade(task="clustering")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            getattr(session, method)(*args, **kwargs)
        except Exception as error:  # noqa: BLE001 - classified by the caller
            return error
    return None


def _target(method: str) -> Callable[..., Any]:
    """The library function a facade delegate forwards to, read from its source."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(getattr(AIDataFacade, method))))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                if alias.name == method or alias.name.startswith("apply_") or len(node.names) == 1:
                    return getattr(importlib.import_module(node.module), alias.name)
    raise AssertionError(f"no delegate target found for {method}")


def _optional_parameters(
    method: str, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> list[str]:
    """Keyword parameters of the target that the valid call leaves at their default."""
    facade_parameters = inspect.signature(getattr(AIDataFacade, method)).parameters
    forwards_everything = any(
        p.kind is p.VAR_KEYWORD for p in facade_parameters.values()
    )
    parameters = list(inspect.signature(_target(method)).parameters.values())
    out = []
    for position, parameter in enumerate(parameters):
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        if parameter.default is parameter.empty or parameter.name in kwargs:
            continue
        if parameter.kind is not parameter.KEYWORD_ONLY and position < len(args):
            continue
        if not forwards_everything and parameter.name not in facade_parameters:
            continue  # the facade does not expose it
        out.append(parameter.name)
    return out


def _mutations() -> list[tuple[str, str, str, Callable[[], BaseException | None]]]:
    cases: list[tuple[str, str, str, Callable[[], BaseException | None]]] = []
    for method, (args, kwargs) in _calls().items():
        for position, arg in enumerate(args):
            if isinstance(arg, pd.DataFrame):
                for bad in BAD_FRAMES:
                    mutated = args[:position] + (bad,) + args[position + 1 :]
                    cases.append(
                        (
                            method,
                            f"arg{position}",
                            "empty-frame" if isinstance(bad, pd.DataFrame) and bad.empty and not len(bad.columns)
                            else "zero-row-frame" if isinstance(bad, pd.DataFrame)
                            else repr(bad),
                            lambda m=method, a=mutated, k=kwargs: _invoke(m, a, k),
                        )
                    )
            else:
                for bad in BAD_VALUES:
                    mutated = args[:position] + (bad,) + args[position + 1 :]
                    cases.append(
                        (
                            method,
                            f"arg{position}",
                            repr(bad),
                            lambda m=method, a=mutated, k=kwargs: _invoke(m, a, k),
                        )
                    )
        for key in [*kwargs, *_optional_parameters(method, args, kwargs)]:
            for bad in BAD_VALUES:
                mutated_kwargs = {**kwargs, key: bad}
                cases.append(
                    (
                        method,
                        key,
                        repr(bad),
                        lambda m=method, a=args, k=mutated_kwargs: _invoke(m, a, k),
                    )
                )
    return cases


@pytest.mark.parametrize("method", sorted(_calls()))
def test_the_valid_call_succeeds(method: str) -> None:
    """Precondition for the fuzz: an unmutated call does not raise."""
    args, kwargs = _calls()[method]
    assert _invoke(method, args, kwargs) is None


def _leaks(*, pending: bool = False) -> list[str]:
    """Raw errors from the mutations; ``pending`` selects the other-stream ones."""
    found = []
    for method, param, value, call in _mutations():
        if _pending(method, param) is not pending:
            continue
        error = call()
        if error is None or isinstance(error, AIDatasetKitError):
            continue
        found.append(f"{method}({param}={value}) -> {type(error).__name__}: {str(error)[:90]}")
    return found


def test_no_builtin_error_escapes_the_facade_delegates() -> None:
    leaks = _leaks()
    assert not leaks, f"{len(leaks)} raw error(s) escaped:\n" + "\n".join(leaks)


def test_pending_other_stream_entries_still_leak() -> None:
    """Strict-xfail equivalent: fails once the owning stream has fixed its file."""
    leaks = _leaks(pending=True)
    for key in PENDING_OTHER_STREAM:
        method, param = key
        prefix = f"{method}(" if param == "*" else f"{method}({param}="
        assert any(line.startswith(prefix) for line in leaks), (
            f"{key} no longer leaks: delete it from PENDING_OTHER_STREAM"
        )
    pytest.xfail(f"{len(leaks)} raw error(s) pending in files other streams own")


if __name__ == "__main__":  # pragma: no cover - triage helper
    for line in _leaks():
        print(line)
    for line in _leaks(pending=True):
        print("PENDING", line)
