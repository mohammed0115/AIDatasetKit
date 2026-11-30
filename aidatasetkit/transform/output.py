"""Shared handler return type for transform operations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import pandas as pd

__all__ = ["HandlerOutput"]


@dataclass(frozen=True, slots=True)
class HandlerOutput:
    frame: pd.DataFrame
    warnings: tuple[str, ...] = ()
    metrics: Mapping[str, int] = MappingProxyType({})
