"""NEW-R4A-001 (R5-B): ``AIDataFacade.transform`` exposes ``timeout_seconds``.

Oracle: :func:`aidatasetkit.transform.apply_transform` itself -- the facade's
parameter has the same name, kind, default and type, every value reaches the
target unchanged, and an expired, invalid or absent deadline behaves exactly as
calling the target directly. ``transform`` stays in ``NOT_MIRRORED`` of
``test_r4a_facade_signatures.py`` because ``operation`` still accepts any object.
"""

from __future__ import annotations

import inspect
import types
import typing
from typing import Any

import pandas as pd
import pytest

from aidatasetkit.core.exceptions import LibraryResourceLimitError, ValidationError
from aidatasetkit.core import timeout as timeout_module
from aidatasetkit.core.timeout import OperationTimeoutError
from aidatasetkit.facade import AIDataFacade
from aidatasetkit.transform import apply_transform, drop_missing_operation, executor


def _frame() -> pd.DataFrame:
    return pd.DataFrame({"a": [1.0, None, 3.0], "b": ["x", "y", "z"]})


def _operation() -> Any:
    return drop_missing_operation(["a"])


def test_timeout_parameter_mirrors_apply_transform() -> None:
    facade = inspect.signature(AIDataFacade.transform).parameters["timeout_seconds"]
    target = inspect.signature(apply_transform).parameters["timeout_seconds"]
    assert (facade.kind, facade.default) == (target.kind, target.default)
    assert facade.kind is inspect.Parameter.KEYWORD_ONLY and facade.default is None
    # Both modules use postponed annotations: the declared text is the oracle.
    facade_hint = AIDataFacade.transform.__annotations__["timeout_seconds"]
    assert facade_hint == apply_transform.__annotations__["timeout_seconds"] == "float | None"
    assert typing.get_type_hints(apply_transform)["timeout_seconds"] == float | None


@pytest.mark.parametrize("timeout", [None, 30, 2.5])
def test_the_value_reaches_apply_transform_unchanged(
    timeout: float | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Any] = []
    real = executor.apply_transform

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("timeout_seconds", "absent"))
        return real(*args, **kwargs)

    monkeypatch.setattr("aidatasetkit.transform.apply_transform", spy)
    facade = AIDataFacade.for_analytics()
    if timeout is None:
        result = facade.transform(_frame(), _operation())
    else:
        result = facade.transform(_frame(), _operation(), timeout_seconds=timeout)
    assert seen == [timeout]
    assert result.frame.equals(apply_transform(_frame(), _operation()).frame)


def test_expired_deadline_behaves_as_the_target_and_is_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A deterministic clock that advances 1 s per reading: on Windows
    # time.monotonic ticks every ~15.6 ms, so a 1e-12 s deadline read at the
    # same tick has not passed yet. The deadline semantics are unchanged.
    ticks = iter(range(10**6))
    clock = types.SimpleNamespace(monotonic=lambda: float(next(ticks)))
    monkeypatch.setattr(timeout_module, "time", clock)
    with pytest.raises(OperationTimeoutError) as direct:
        apply_transform(_frame(), _operation(), timeout_seconds=1e-12)
    facade = AIDataFacade.for_analytics()
    with pytest.raises(OperationTimeoutError) as via_facade:
        facade.transform(_frame(), _operation(), timeout_seconds=1e-12)
    assert type(via_facade.value) is type(direct.value)
    record = facade.run_record().operations[-1]
    assert record.operation == "transform"
    # OperationTimeoutError is a LibraryResourceLimitError: recorded as refused.
    assert isinstance(direct.value, LibraryResourceLimitError)
    assert record.status == "refused"


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), True, "5"])
def test_invalid_timeout_refused_like_the_target(bad: Any) -> None:
    with pytest.raises(ValidationError) as direct:
        apply_transform(_frame(), _operation(), timeout_seconds=bad)
    with pytest.raises(ValidationError) as via_facade:
        AIDataFacade.for_analytics().transform(_frame(), _operation(), timeout_seconds=bad)
    assert str(via_facade.value) == str(direct.value)
