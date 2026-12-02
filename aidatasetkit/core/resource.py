"""Unified resource-limit helpers for G10-14 / G10-23.

Domain limit dataclasses remain authoritative. Callers catch
:class:`~aidatasetkit.core.exceptions.LibraryResourceLimitError` for every
budget refusal across ingestion, transform, trends, evidence context, and
discovery.
"""

from __future__ import annotations

from aidatasetkit.core.exceptions import LibraryResourceLimitError

__all__ = [
    "is_resource_limit_error",
]


def is_resource_limit_error(error: BaseException) -> bool:
    """Return True when ``error`` is any library resource-budget refusal."""
    return isinstance(error, LibraryResourceLimitError)
