"""ADK-12: one limits object for every layer.

``KitLimits`` states the row, column, cell and byte budgets once; every entry
point that takes a layer's limits object takes it too. Generated data only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import aidatasetkit
from aidatasetkit.contracts.discovery import DiscoveryLimits
from aidatasetkit.core import KitLimits
from aidatasetkit.core.exceptions import (
    CellLimitError,
    ConfigurationError,
    FileSizeLimitError,
    TransformResourceLimitError,
    TrendsResourceLimitError,
    ValidationTypeError,
)
from aidatasetkit.core.limits import resolve_limits
from aidatasetkit.ingestion import IngestionLimits, load_table
from aidatasetkit.ingestion.structured import FlattenLimits
from aidatasetkit.transform import TransformLimits, apply_transform, select_columns_operation
from aidatasetkit.transform.multivalue import MultiValueLimits
from aidatasetkit.trends import TemporalLimits


def test_it_is_public():
    assert aidatasetkit.KitLimits is KitLimits
    assert "KitLimits" in aidatasetkit.__all__


def test_the_defaults_change_nothing():
    limits = KitLimits()
    assert limits.to(IngestionLimits) == IngestionLimits()
    assert limits.to(TransformLimits) == TransformLimits()
    assert limits.to(TemporalLimits) == TemporalLimits()
    assert limits.to(DiscoveryLimits) == DiscoveryLimits()
    assert limits.to(MultiValueLimits) == MultiValueLimits()
    assert limits.to(FlattenLimits) == FlattenLimits()


def test_one_object_raises_every_layer():
    limits = KitLimits.for_shape(rows=2_000_000, columns=30)
    assert limits.max_rows == 2_000_000
    assert limits.max_cells == 60_000_000
    assert limits.max_source_bytes == 60_000_000 * 32
    for converted in (limits.to(IngestionLimits), limits.to(TransformLimits), limits.to(TemporalLimits)):
        assert converted.max_rows == 2_000_000
        assert converted.max_cells == 60_000_000
    assert limits.to(IngestionLimits).max_records == 2_000_000
    assert limits.to(DiscoveryLimits).max_rows == 2_000_000
    assert limits.to(MultiValueLimits).max_rows == 2_000_000
    assert limits.to(FlattenLimits).max_records == 2_000_000


def test_for_shape_never_lowers_a_default():
    small = KitLimits.for_shape(rows=10, columns=2)
    assert small == KitLimits()


def test_overrides_reach_the_layer_only_fields():
    assert KitLimits().to(TemporalLimits, max_horizon=7).max_horizon == 7
    assert KitLimits().to(IngestionLimits, max_field_length=10).max_field_length == 10


def test_none_disables_a_budget_everywhere():
    limits = KitLimits(max_cells=None)
    assert limits.to(IngestionLimits).max_cells is None
    assert limits.to(TransformLimits).max_cells is None
    assert limits.to(TemporalLimits).max_cells is None


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, "10"])
def test_invalid_budgets_are_refused(bad):
    with pytest.raises(ConfigurationError):
        KitLimits(max_rows=bad)
    with pytest.raises(ConfigurationError):
        KitLimits.for_shape(rows=bad, columns=3)


def test_resolve_limits():
    assert resolve_limits(None, TransformLimits) == TransformLimits()
    own = TransformLimits(max_rows=5)
    assert resolve_limits(own, TransformLimits) is own
    assert resolve_limits(KitLimits(max_rows=7), TransformLimits).max_rows == 7
    with pytest.raises(ValidationTypeError):
        resolve_limits(IngestionLimits(), TransformLimits)


def test_load_table_accepts_it(tmp_path):
    path = tmp_path / "wide.csv"
    pd.DataFrame(np.arange(60).reshape(20, 3), columns=["a", "b", "c"]).to_csv(path, index=False)
    with pytest.raises(CellLimitError):
        load_table(path, limits=KitLimits(max_cells=30))
    with pytest.raises(FileSizeLimitError):
        load_table(path, limits=KitLimits(max_source_bytes=20))
    assert load_table(path, limits=KitLimits(max_cells=60)).frame.shape == (20, 3)


def test_transform_accepts_it():
    frame = pd.DataFrame({"a": range(10), "b": range(10)})
    operation = select_columns_operation(["a"])
    with pytest.raises(TransformResourceLimitError):
        apply_transform(frame, operation, limits=KitLimits(max_rows=5))
    assert apply_transform(frame, operation, limits=KitLimits()).frame.shape == (10, 1)


def test_temporal_accepts_it():
    from aidatasetkit.trends import aggregate_by_period

    frame = pd.DataFrame(
        {"t": pd.date_range("2024-01-01", periods=40, freq="D"), "v": np.arange(40.0)}
    )

    def run(limits):
        return aggregate_by_period(
            frame,
            time_column="t",
            frequency="month",
            aggregations=[{"column": "v", "fn": "sum", "name": "v"}],
            limits=limits,
        )

    with pytest.raises(TrendsResourceLimitError):
        run(KitLimits(max_rows=10))
    assert len(run(KitLimits()).frame) == 2
