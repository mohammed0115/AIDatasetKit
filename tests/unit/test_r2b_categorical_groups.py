"""R2-B regression tests for NEW-CAP-003 in the time-series modules.

On pandas 2.x, ``groupby`` on a categorical key without ``observed=True``
creates a group for every unused category (and emits a FutureWarning). The
result then depends on the installed pandas. Every ``groupby`` in the R2-B
modules passes ``observed=True`` explicitly; the behavioural checks below run
with warnings as errors so the minimum-stack CI cell sees any regression.
"""

from __future__ import annotations

import ast
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import aidatasetkit.trends as trends_pkg
from aidatasetkit.trends import (
    actual_vs_target,
    compare_periods,
    detect_trend,
    rolling_metrics,
    seasonality_indicators,
    temporal_anomaly_candidates,
)

_MODULES = ("signals.py", "compare.py", "rolling.py", "forecast.py", "types.py")


def _groupby_calls(path: Path) -> list[ast.Call]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "groupby"
    ]


@pytest.mark.parametrize("module", _MODULES)
def test_every_groupby_passes_observed_true(module):
    path = Path(trends_pkg.__file__).parent / module
    for call in _groupby_calls(path):
        observed = [kw for kw in call.keywords if kw.arg == "observed"]
        assert observed, f"{module}:{call.lineno} groupby without observed="
        assert isinstance(observed[0].value, ast.Constant) and observed[0].value.value is True


def _cat(values):
    return pd.Categorical(values, categories=["N", "S", "W"])


def _strict(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        return fn(*args, **kwargs)


def test_signals_have_no_phantom_category_rows():
    n = 12
    f = pd.DataFrame({"g": _cat(["N"] * n + ["S"] * n),
                      "t": list(range(n)) * 2,
                      "v": np.r_[np.arange(n, dtype=float), np.tile([1.0, 2.0, 3.0], 4)]})
    trend = _strict(detect_trend, f, value_column="v", order_by="t", group_by=["g"])
    assert sorted(map(str, trend.frame["g"])) == ["N", "S"]
    season = _strict(seasonality_indicators, f, value_column="v", order_by="t",
                     group_by=["g"], seasonal_period=3)
    assert sorted(map(str, season.frame["g"])) == ["N", "S"]
    anomalies = _strict(temporal_anomaly_candidates, f, value_column="v", order_by="t",
                        group_by=["g"])
    assert len(anomalies.frame) == 2 * n
    rolled = _strict(rolling_metrics, f, value_column="v", window=2, order_by="t",
                     group_by=["g"])
    assert len(rolled.frame) == 2 * n


def test_comparisons_have_no_phantom_category_rows():
    f = pd.DataFrame({"period": ["2024-01", "2024-01", "2024-02", "2024-02"],
                      "g": _cat(["N", "S", "N", "S"]), "v": [1.0, 2.0, 3.0, 4.0],
                      "target": [1.0, 1.0, 1.0, 1.0]})
    cmp_ = _strict(compare_periods, f, value_column="v", baseline_period="2024-01",
                   comparison_period="2024-02", group_by=["g"])
    assert sorted(map(str, cmp_.frame["g"])) == ["N", "S"]
    assert set(cmp_.frame["percentage_status"]) == {"valid"}
    avt = _strict(actual_vs_target, f, actual_column="v", target_column="target",
                  group_by=["g"])
    assert sorted(map(str, avt.frame["g"])) == ["N", "S"]
