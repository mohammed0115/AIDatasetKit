"""G10-W1: resource-limit error + oversized inputs (G10-14, G10-23)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from aidatasetkit.core.exceptions import (
    ContextResourceLimitError,
    LibraryResourceLimitError,
    ResourceLimitError,
    RowLimitError,
)
from aidatasetkit.core.resource import is_resource_limit_error
from aidatasetkit.evidence import ContextLimits, build_analytical_context
from aidatasetkit.ingestion import load_table
from aidatasetkit.ingestion.types import IngestionLimits


def test_g10_14_resource_limit_errors_share_library_base() -> None:
    err = RowLimitError(
        "too many rows",
        limit_name="max_rows",
        configured_limit=1,
        observed_value=2,
        input_kind="csv",
    )
    assert isinstance(err, LibraryResourceLimitError)
    assert isinstance(err, ResourceLimitError)
    assert is_resource_limit_error(err)


def test_g10_23_oversized_ingestion_refused_before_success(tmp_path: Path) -> None:
    path = tmp_path / "big.csv"
    path.write_text("a,b\n1,2\n3,4\n5,6\n", encoding="utf-8")
    with pytest.raises(LibraryResourceLimitError) as caught:
        load_table(path, limits=IngestionLimits(max_rows=2))
    assert is_resource_limit_error(caught.value)
    assert caught.value.limit_name == "max_rows"


def test_g10_23_oversized_context_refused_or_omitted() -> None:
    huge = {"blob": "字" * 50_000}
    with pytest.raises(ContextResourceLimitError) as caught:
        build_analytical_context(
            audit={"schema_version": "1.6", "pad": huge["blob"]},
            limits=ContextLimits(max_serialized_bytes=1_500),
        )
    assert is_resource_limit_error(caught.value)
    assert isinstance(caught.value, LibraryResourceLimitError)


def test_g10_14_context_limit_is_library_resource_limit() -> None:
    assert issubclass(ContextResourceLimitError, LibraryResourceLimitError)
