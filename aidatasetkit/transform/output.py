"""Shared handler return type for transform operations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import pandas as pd

__all__ = ["HandlerOutput"]


def _empty_metrics() -> Mapping[str, int]:
    return MappingProxyType({})


@dataclass(frozen=True, slots=True)
class HandlerOutput:
    frame: pd.DataFrame
    warnings: tuple[str, ...] = ()
    metrics: Mapping[str, int] = field(default_factory=_empty_metrics)
