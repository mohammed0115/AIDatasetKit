"""R1-C / NEW-TYPE-001: the join's preflight projection follows pd.merge key equality.

Independent oracles only:

* a pure-Python ``Counter`` product over keys normalised by hand
  (``_counter_oracle``), and
* ``pd.merge`` on tiny frames (``_merge_oracle``).

Refusals are proven to happen *before* the main ``pd.merge`` by replacing
``pandas.merge`` with a spy for the duration of the call. No large fixture is
materialised anywhere in this module.
"""

from __future__ import annotations

import itertools
import zlib
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.core.exceptions import TransformResourceLimitError, ValidationError
from aidatasetkit.transform import join as join_module
from aidatasetkit.transform.join import apply_join, join_tables_operation
from aidatasetkit.transform.types import TransformLimits

HOWS = ("inner", "left", "right", "outer")
_REAL_MERGE = pd.merge


class _MergeSpy:
    """Stand-in for ``pandas.merge`` that records calls and can refuse them."""

    def __init__(self, *, allow: bool) -> None:
        self.allow = allow
        self.calls = 0

    def __call__(self, *args: Any, **kwargs: Any) -> pd.DataFrame:
        self.calls += 1
        if not self.allow:
            raise AssertionError("pandas.merge executed although the join should be refused first")
        return _REAL_MERGE(*args, **kwargs)


@pytest.fixture
def merge_spy(monkeypatch: pytest.MonkeyPatch) -> _MergeSpy:
    spy = _MergeSpy(allow=False)
    monkeypatch.setattr(pd, "merge", spy)
    return spy


# --------------------------------------------------------------------------- #
# Independent oracles
# --------------------------------------------------------------------------- #

def _norm_scalar(value: Any, *, as_float: bool) -> Any:
    """Hand normalisation of one key value into an exactly comparable token."""
    if isinstance(value, (bool, np.bool_)):
        return ("bool", bool(value))
    if isinstance(value, (int, np.integer)):
        return ("num", float(value)) if as_float else ("num", int(value))
    if isinstance(value, (float, np.floating)):
        return ("num", float(value))
    if isinstance(value, pd.Timestamp):
        stamp = value.tz_convert("UTC").tz_localize(None) if value.tzinfo else value
        return ("ts", stamp.as_unit("ns").value)
    if isinstance(value, str):
        return ("str", value)
    raise AssertionError(f"oracle does not know how to normalise {type(value).__name__}")


def _is_floatish(series: pd.Series) -> bool:
    dtype = series.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        dtype = dtype.categories.dtype
    return pd.api.types.is_float_dtype(dtype)


def _key_tokens(frame: pd.DataFrame, cols: list[str], float_cols: set[int]) -> list[tuple]:
    rows = frame[cols].dropna().astype(object).itertuples(index=False, name=None)
    return [
        tuple(_norm_scalar(v, as_float=i in float_cols) for i, v in enumerate(row))
        for row in rows
    ]


def _counter_oracle(
    left: pd.DataFrame, right: pd.DataFrame, lk: list[str], rk: list[str], how: str
) -> int:
    float_cols = {
        i for i, (a, b) in enumerate(zip(lk, rk))
        if _is_floatish(left[a]) or _is_floatish(right[b])
    }
    lc = Counter(_key_tokens(left, lk, float_cols))
    rc = Counter(_key_tokens(right, rk, float_cols))
    matched = sum(n * rc[key] for key, n in lc.items() if key in rc)
    left_only = sum(n for key, n in lc.items() if key not in rc)
    right_only = sum(n for key, n in rc.items() if key not in lc)
    return matched + (left_only if how in {"left", "outer"} else 0) + (
        right_only if how in {"right", "outer"} else 0
    )


def _merge_oracle(
    left: pd.DataFrame, right: pd.DataFrame, lk: list[str], rk: list[str], how: str
) -> int:
    return len(
        _REAL_MERGE(left.dropna(subset=lk), right.dropna(subset=rk), how=how,
                    left_on=lk, right_on=rk)
    )


# --------------------------------------------------------------------------- #
# Fixtures (all tiny)
# --------------------------------------------------------------------------- #

_KEYS: dict[str, Any] = {
    "int64": lambda v: pd.Series(v, dtype="int64"),
    "int32": lambda v: pd.Series(v, dtype="int32"),
    "uint8": lambda v: pd.Series(v, dtype="uint8"),
    "Int64": lambda v: pd.Series(v, dtype="Int64"),
    "float64": lambda v: pd.Series(v, dtype="float64"),
    "Float64": lambda v: pd.Series(v, dtype="Float64"),
    "cat_int": lambda v: pd.Series(v, dtype="int64").astype("category"),
}
_STR_KEYS: dict[str, Any] = {
    "object_str": lambda v: pd.Series([str(x) for x in v], dtype=object),
    "string": lambda v: pd.Series([str(x) for x in v], dtype="string"),
    "category": lambda v: pd.Series([str(x) for x in v]).astype("category"),
    "category_unused": lambda v: pd.Series(
        pd.Categorical([str(x) for x in v], categories=["0", "1", "2", "3", "9"])
    ),
}
_BOOL_KEYS: dict[str, Any] = {
    "bool": lambda v: pd.Series([bool(x % 2) for x in v], dtype=bool),
    "boolean": lambda v: pd.Series([bool(x % 2) for x in v], dtype="boolean"),
}
_TIME_KEYS: dict[str, Any] = {
    "dt_ns": lambda v: pd.Series(pd.to_datetime([f"2024-01-0{x + 1}" for x in v])),
    "dt_s": lambda v: pd.Series(
        pd.to_datetime([f"2024-01-0{x + 1}" for x in v])
    ).astype("datetime64[s]"),
}
_LEFT_VALUES = [0, 1, 1, 2, 2, 2, 3]
_RIGHT_VALUES = [1, 1, 2, 3, 3, 0]


def _pair(lfac: Any, rfac: Any, lvals=_LEFT_VALUES, rvals=_RIGHT_VALUES):
    left = pd.DataFrame({"k": lfac(lvals), "a": range(len(lvals))})
    right = pd.DataFrame({"k": rfac(rvals), "b": range(len(rvals))})
    return left, right


def _compatible_pairs():
    for family in (_KEYS, _STR_KEYS, _BOOL_KEYS, _TIME_KEYS):
        for a, b in itertools.product(family, family):
            yield a, b, family[a], family[b]


@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize(
    ("lname", "rname", "lfac", "rfac"),
    list(_compatible_pairs()),
    ids=[f"{a}-{b}" for a, b, _, _ in _compatible_pairs()],
)
def test_projection_equals_independent_oracles(lname, rname, lfac, rfac, how):
    left, right = _pair(lfac, rfac)
    expected = _merge_oracle(left, right, ["k"], ["k"], how)
    if not any(n in (lname, rname) for n in ("dt_ns", "dt_s")):
        assert _counter_oracle(left, right, ["k"], ["k"], how) == expected
    result = apply_join(left, right, join_tables_operation(left_on=["k"], right_on=["k"], how=how))
    assert result.metrics["projected_row_count"] == expected
    assert result.output_row_count == expected


_BOOL_MIXES = [
    ("bool", "int64"), ("int64", "bool"), ("bool", "float64"), ("float64", "bool"),
    ("bool", "Int64"), ("Int64", "bool"), ("boolean", "int64"), ("int64", "boolean"),
    ("boolean", "Float64"), ("bool", "uint8"), ("bool", "cat_int"),
]


def _factory(name: str):
    for family in (_KEYS, _STR_KEYS, _BOOL_KEYS, _TIME_KEYS):
        if name in family:
            return family[name]
    raise KeyError(name)


@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize(("lname", "rname"), _BOOL_MIXES)
def test_bool_vs_non_bool_refused_before_merge(lname, rname, how, merge_spy):
    """The audit fixture shape: one extra key empties the old index intersection."""
    left, right = _pair(_factory(lname), _factory(rname), [1] * 40 + [2], [1] * 40)
    with pytest.raises(ValidationError, match="key dtype incompatib"):
        apply_join(left, right, join_tables_operation(left_on=["k"], right_on=["k"], how=how),
                   limits=TransformLimits(max_rows=1000))
    assert merge_spy.calls == 0


def test_audit_bypass_shape_no_longer_reaches_post_merge_guard(merge_spy):
    """probe_new_type_001_projection_bypass, scaled down: projection was 0, merge ran."""
    n = 60
    left = pd.DataFrame({"k": [1] * n + [2], "a": range(n + 1)})
    right = pd.DataFrame({"k": [True] * n, "b": range(n)})
    with pytest.raises(ValidationError):
        apply_join(left, right, join_tables_operation(left_on=["k"], right_on=["k"]),
                   limits=TransformLimits(max_rows=1000))
    assert merge_spy.calls == 0


def test_legitimate_small_bool_int_join_refused_explicitly_not_as_max_rows():
    left = pd.DataFrame({"k": [1, 1, 0, 2], "a": range(4)})
    right = pd.DataFrame({"k": [True, False, True], "b": range(3)})
    with pytest.raises(ValidationError) as info:
        apply_join(left, right, join_tables_operation(left_on=["k"], right_on=["k"]),
                   limits=TransformLimits(max_rows=1000))
    assert not isinstance(info.value, TransformResourceLimitError)
    assert "bool" in str(info.value)


@pytest.mark.parametrize(
    ("lseries", "rseries"),
    [
        (pd.Series(pd.to_datetime(["2024-01-01", "2024-01-02"])), pd.Series(["2024-01-01", "x"])),
        (pd.Series(pd.to_datetime(["2024-01-01"])),
         pd.Series(pd.to_datetime(["2024-01-01"])).dt.tz_localize("UTC")),
        (pd.Series(pd.to_timedelta([1], unit="s")), pd.Series([1])),
        (pd.Series(["1", "2"], dtype=object), pd.Series([1, 2])),
        (pd.Series([1, "1"], dtype=object), pd.Series([1, 2])),
    ],
    ids=["datetime-str", "naive-tz", "timedelta-int", "objstr-int", "objmixed-int"],
)
def test_non_projectable_pairs_refused_typed_before_merge(lseries, rseries, merge_spy):
    left = pd.DataFrame({"k": lseries, "a": range(len(lseries))})
    right = pd.DataFrame({"k": rseries, "b": range(len(rseries))})
    with pytest.raises(ValidationError):
        apply_join(left, right, join_tables_operation(left_on=["k"], right_on=["k"]))
    assert merge_spy.calls == 0


@pytest.mark.parametrize("how", HOWS)
def test_composite_keys_duplicates_and_nulls(how):
    left = pd.DataFrame({
        "k1": pd.Series([1, 1, 2, 2, 3, None], dtype="Int64"),
        "k2": ["a", "a", "b", "b", None, "c"],
        "a": range(6),
    })
    right = pd.DataFrame({
        "k1": [1.0, 1.0, 2.0, 4.0, np.nan],
        "k2": ["a", "a", "b", "d", "c"],
        "b": range(5),
    })
    expected = _merge_oracle(left, right, ["k1", "k2"], ["k1", "k2"], how)
    assert _counter_oracle(left, right, ["k1", "k2"], ["k1", "k2"], how) == expected
    result = apply_join(left, right, join_tables_operation(
        left_on=["k1", "k2"], right_on=["k1", "k2"], how=how, null_keys="drop"))
    assert result.metrics["projected_row_count"] == expected == result.output_row_count
    assert result.metrics["left_null_key_rows_dropped"] == 2
    assert result.metrics["right_null_key_rows_dropped"] == 1


def test_composite_key_with_one_bool_int_component_refused(merge_spy):
    left = pd.DataFrame({"k1": [1, 1, 2], "k2": [1, 0, 1], "a": range(3)})
    right = pd.DataFrame({"k1": [1, 2], "k2": [True, False], "b": range(2)})
    with pytest.raises(ValidationError):
        apply_join(left, right, join_tables_operation(left_on=["k1", "k2"], right_on=["k1", "k2"]))
    assert merge_spy.calls == 0


def test_null_keys_error_refused_before_merge(merge_spy):
    left = pd.DataFrame({"k": [1.0, np.nan], "a": [1, 2]})
    right = pd.DataFrame({"k": [1.0], "b": [3]})
    with pytest.raises(ValidationError, match="null"):
        apply_join(left, right, join_tables_operation(left_on=["k"], right_on=["k"], null_keys="error"))
    assert merge_spy.calls == 0


def test_large_integer_keys_follow_merge_casting():
    big = 2**53
    left = pd.DataFrame({"k": pd.Series([big, big + 1], dtype="int64"), "a": [1, 2]})
    for right_key in (pd.Series([float(big)]), pd.Series([big], dtype="uint64"),
                      pd.Series([big], dtype="int64")):
        right = pd.DataFrame({"k": right_key, "b": [1]})
        for how in HOWS:
            expected = _merge_oracle(left, right, ["k"], ["k"], how)
            result = apply_join(left, right, join_tables_operation(left_on=["k"], right_on=["k"], how=how))
            assert result.metrics["projected_row_count"] == expected == result.output_row_count


def test_oversized_projection_refused_before_merge(merge_spy):
    left = pd.DataFrame({"k": [True] * 200, "a": range(200)})
    right = pd.DataFrame({"k": pd.Series([True] * 200, dtype="boolean"), "b": range(200)})
    with pytest.raises(TransformResourceLimitError) as info:
        apply_join(left, right, join_tables_operation(left_on=["k"], right_on=["k"]),
                   limits=TransformLimits(max_rows=39_999))
    assert info.value.limit_name == "max_rows"
    assert info.value.observed_value == 40_000
    assert merge_spy.calls == 0


def test_post_merge_guard_has_int_configured_limit(monkeypatch):
    """Defence in depth: if the projection were ever wrong the guard reports an int limit."""
    monkeypatch.setattr(join_module, "_estimate_join_rows", lambda *a, **k: 0)
    left = pd.DataFrame({"k": [1, 1], "a": [1, 2]})
    right = pd.DataFrame({"k": [1, 1], "b": [1, 2]})
    with pytest.raises(TransformResourceLimitError) as info:
        apply_join(left, right, join_tables_operation(left_on=["k"], right_on=["k"]),
                   limits=TransformLimits(max_rows=None))
    assert type(info.value.configured_limit) is int
    assert info.value.configured_limit == 0
    assert info.value.observed_value == 4
    assert info.value.limit_name != "max_rows"


# --------------------------------------------------------------------------- #
# Fuzz (mirrors docs/audit/independent/evidence/typecheck/probe_join_guard_fuzz.py)
# --------------------------------------------------------------------------- #

_FUZZ = {
    "int": lambda n: pd.Series(np.random.randint(0, 4, n), dtype="int64"),
    "float": lambda n: pd.Series(np.random.randint(0, 4, n).astype(float)),
    "Int64": lambda n: pd.Series(np.random.randint(0, 4, n), dtype="Int64"),
    "str": lambda n: pd.Series(np.random.choice(list("abcd"), n)),
    "cat": lambda n: pd.Series(np.random.choice(list("abcd"), n)).astype("category"),
    "bool": lambda n: pd.Series(np.random.choice([True, False], n)),
    "dt": lambda n: pd.Series(pd.to_datetime(
        np.random.choice(["2024-01-01", "2024-01-02", "2024-01-03"], n))),
    "dt_tz": lambda n: pd.Series(pd.to_datetime(
        np.random.choice(["2024-01-01", "2024-01-02"], n)).tz_localize("UTC")),
    "obj_mixed": lambda n: pd.Series(np.random.choice([1, "1", 1.0, None], n), dtype=object),
}


def test_fuzz_guard_never_reached_and_projection_exact(monkeypatch):
    spy = _MergeSpy(allow=True)
    monkeypatch.setattr(pd, "merge", spy)
    outcomes: Counter[str] = Counter()
    for (lk, rk), how in itertools.product(itertools.product(_FUZZ, _FUZZ), HOWS):
        for nl, nr in ((6, 6), (12, 3)):
            np.random.seed(zlib.crc32(f"{lk}|{rk}|{nl}".encode()))
            left = pd.DataFrame({"k": _FUZZ[lk](nl), "a": range(nl)})
            right = pd.DataFrame({"k": _FUZZ[rk](nr), "b": range(nr)})
            op = join_tables_operation(left_on=["k"], right_on=["k"], how=how, null_keys="drop")
            before = spy.calls
            try:
                result = apply_join(left, right, op, limits=TransformLimits(max_rows=None))
            except TransformResourceLimitError:
                outcomes["guard_reached"] += 1
                continue
            except ValidationError:
                outcomes["refused"] += 1
                assert spy.calls == before, f"{lk}/{rk}/{how}: merge ran before refusal"
                continue
            outcomes["ok"] += 1
            assert result.metrics["projected_row_count"] == result.output_row_count
            assert result.output_row_count == _merge_oracle(left, right, ["k"], ["k"], how)
    assert outcomes["guard_reached"] == 0, outcomes
    assert outcomes["ok"] > 0
