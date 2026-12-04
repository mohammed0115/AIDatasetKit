"""ARCH-005 (R4-C): duplicated private helpers consolidated without behaviour change.

The four trends copies of ``_require_frame`` and ``_unique_names`` were
byte-identical; they now come from ``aidatasetkit.trends._validation``. The
oracle below is the verbatim pre-R4-C implementation (as at a156ea4), and every
old call site is driven through the same edge cases: the outcome (return value,
or exception type and message) must be identical.

The helpers that differ (segmentation's ``_require_frame``, transform's
``_unique_names`` and the three ``_jsonable``) are kept apart deliberately; the
tests pin their documented differences so a later "merge" cannot silently
change them.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.core.exceptions import ValidationError

# ``aidatasetkit.trends`` re-exports functions named like its submodules
# (``rolling``, ``compare``...), so the modules are loaded by dotted path.
segmentation_api = importlib.import_module("aidatasetkit.segmentation.api")
transform_types = importlib.import_module("aidatasetkit.transform.types")
_validation = importlib.import_module("aidatasetkit.trends._validation")
aggregate = importlib.import_module("aidatasetkit.trends.aggregate")
compare = importlib.import_module("aidatasetkit.trends.compare")
forecast = importlib.import_module("aidatasetkit.trends.forecast")
rolling = importlib.import_module("aidatasetkit.trends.rolling")
segment_compare = importlib.import_module("aidatasetkit.trends.segment_compare")
signals = importlib.import_module("aidatasetkit.trends.signals")


# --------------------------------------------------------------------------- #
# Oracles: verbatim copies of the removed trends implementations.
# --------------------------------------------------------------------------- #


def _old_require_frame(frame: pd.DataFrame) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise ValidationError(
            f"A pandas DataFrame is required, got {type(frame).__name__}."
        )


def _old_unique_names(
    names: Sequence[str],
    *,
    field: str,
    allow_empty: bool,
) -> tuple[str, ...]:
    if not isinstance(names, Sequence) or isinstance(names, (str, bytes)):
        raise ValidationError(f"{field} must be a sequence of strings.")
    cleaned: list[str] = []
    seen: set[str] = set()
    for name in names:
        if not isinstance(name, str) or not name:
            raise ValidationError(f"{field} entries must be non-empty strings.")
        if name in seen:
            raise ValidationError(f"Duplicate {field} entry {name!r}.")
        seen.add(name)
        cleaned.append(name)
    if not cleaned and not allow_empty:
        raise ValidationError(f"{field} must not be empty.")
    return tuple(cleaned)


def _outcome(fn: Any, *args: Any, **kwargs: Any) -> tuple[str, Any]:
    try:
        return ("ok", fn(*args, **kwargs))
    except Exception as error:  # noqa: BLE001 - the outcome is the subject
        return (type(error).__name__, str(error))


class _FrameSubclass(pd.DataFrame):
    pass


FRAME_CASES = [
    pd.DataFrame({"a": [1]}),
    pd.DataFrame(),
    _FrameSubclass({"a": [1]}),
    pd.Series([1, 2]),
    None,
    {"a": [1]},
    [[1, 2]],
    np.zeros((2, 2)),
    "frame",
]

NAME_CASES = [
    ["a", "b"],
    ("a",),
    [],
    (),
    "ab",
    b"ab",
    {"a", "b"},
    iter(["a"]),
    pd.Index(["a"]),
    np.array(["a"]),
    ["a", "a"],
    ["a", ""],
    ["a", 1],
    [None],
    ["a", "b", "a", 3],
    None,
    42,
]

REQUIRE_FRAME_SITES = {
    "rolling": rolling._require_frame,
    "forecast": forecast._require_frame,
    "compare": compare._require_frame,
    "signals": signals._require_frame,
}
UNIQUE_NAMES_SITES = {
    "rolling": rolling._unique_names,
    "compare": compare._unique_names,
    "signals": signals._unique_names,
    "aggregate": aggregate._unique_names,
}


@pytest.mark.parametrize("site", sorted(REQUIRE_FRAME_SITES))
def test_every_trends_require_frame_site_is_the_shared_helper(site: str) -> None:
    assert REQUIRE_FRAME_SITES[site] is _validation.require_frame


@pytest.mark.parametrize("site", sorted(UNIQUE_NAMES_SITES))
def test_every_trends_unique_names_site_is_the_shared_helper(site: str) -> None:
    assert UNIQUE_NAMES_SITES[site] is _validation.unique_names


@pytest.mark.parametrize("site", sorted(REQUIRE_FRAME_SITES))
@pytest.mark.parametrize("index", range(len(FRAME_CASES)))
def test_require_frame_matches_the_removed_copy(site: str, index: int) -> None:
    case = FRAME_CASES[index]
    assert _outcome(REQUIRE_FRAME_SITES[site], case) == _outcome(_old_require_frame, case)


@pytest.mark.parametrize("site", sorted(UNIQUE_NAMES_SITES))
@pytest.mark.parametrize("allow_empty", [True, False])
@pytest.mark.parametrize("index", range(len(NAME_CASES)))
def test_unique_names_matches_the_removed_copy(site: str, allow_empty: bool, index: int) -> None:
    def fresh() -> Any:
        case = NAME_CASES[index]
        # An iterator is consumed by the first call; rebuild it for the second.
        return iter(["a"]) if isinstance(case, type(iter([]))) else case

    new = _outcome(UNIQUE_NAMES_SITES[site], fresh(), field="group_by", allow_empty=allow_empty)
    old = _outcome(_old_unique_names, fresh(), field="group_by", allow_empty=allow_empty)
    assert new == old


def test_unique_names_independent_expectations() -> None:
    # Hand-written expectations, independent of both implementations.
    assert _validation.unique_names(["x", "y"], field="f", allow_empty=False) == ("x", "y")
    assert _validation.unique_names([], field="f", allow_empty=True) == ()
    with pytest.raises(ValidationError, match=r"^f must not be empty\.$"):
        _validation.unique_names([], field="f", allow_empty=False)
    with pytest.raises(ValidationError, match=r"^Duplicate f entry 'x'\.$"):
        _validation.unique_names(["x", "x"], field="f", allow_empty=False)
    with pytest.raises(ValidationError, match=r"^f must be a sequence of strings\.$"):
        _validation.unique_names("xy", field="f", allow_empty=False)
    with pytest.raises(ValidationError, match=r"^f entries must be non-empty strings\.$"):
        _validation.unique_names(["x", 1], field="f", allow_empty=False)


def test_require_frame_independent_expectations() -> None:
    assert _validation.require_frame(pd.DataFrame()) is None
    with pytest.raises(ValidationError, match=r"^A pandas DataFrame is required, got Series\.$"):
        _validation.require_frame(pd.Series([1]))


# --------------------------------------------------------------------------- #
# The deliberate differences that were NOT merged.
# --------------------------------------------------------------------------- #


def test_segmentation_require_frame_keeps_its_own_message() -> None:
    assert segmentation_api._require_frame(pd.DataFrame()) is None
    with pytest.raises(ValidationError) as caught:
        segmentation_api._require_frame([1])
    assert str(caught.value) == "A pandas DataFrame is required."


def test_transform_unique_names_keeps_its_own_contract() -> None:
    unique = transform_types._unique_names
    assert unique(["a", "b"], field="columns", allow_empty=False) == ("a", "b")
    # Emptiness is refused before entries are inspected, with its own wording.
    with pytest.raises(ValidationError, match=r"^columns must contain at least one column name\.$"):
        unique([], field="columns", allow_empty=False)
    # The offending position is reported.
    with pytest.raises(ValidationError, match=r"^columns\[1\] must be a non-empty string\.$"):
        unique(["a", ""], field="columns", allow_empty=False)
    with pytest.raises(ValidationError, match=r"^columns must contain unique names\.$"):
        unique(["a", "a"], field="columns", allow_empty=False)
    with pytest.raises(ValidationError, match=r"^columns must be a sequence of column names\.$"):
        unique("ab", field="columns", allow_empty=False)


def test_the_three_jsonable_helpers_differ_as_documented() -> None:
    inf = float("inf")
    stamp = pd.Timestamp("2024-01-02")
    # transform.types: containers only; scalars untouched, inf passes through.
    assert transform_types._jsonable({"a": (1, inf)}) == {"a": [1, inf]}
    assert transform_types._jsonable(np.int64(3)) is not None
    assert type(transform_types._jsonable(np.int64(3))) is np.int64
    # trends.forecast: numpy/Timestamp scalars to Python; not recursive.
    assert forecast._jsonable(stamp) == "2024-01-02 00:00:00"
    assert type(forecast._jsonable(np.int64(3))) is int
    assert forecast._jsonable(np.float64(inf)) == inf
    assert forecast._jsonable((np.int64(1),)) == (np.int64(1),)
    # trends.segment_compare: any .item(); inf passes through.
    assert type(segment_compare._jsonable(np.int64(3))) is int
    assert segment_compare._jsonable(np.float64(inf)) == inf
    assert segment_compare._jsonable("x") == "x"
