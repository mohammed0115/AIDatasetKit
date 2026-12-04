"""Canonical JSON for audit artifacts -- the original import path.

The implementation is :mod:`aidatasetkit.core.serialization` (ARCH-007): the
fingerprint helpers that ``transform`` and ``trends`` use need it, and they sit
below the evidence layer. Every public name is re-exported here unchanged, so
``from aidatasetkit.evidence.serialization import canonical_json`` keeps working
and returns the same function.
"""

from __future__ import annotations

from aidatasetkit.core.serialization import (
    canonical,
    canonical_json,
    json_scalar,
    label_token,
    text_key,
    text_keyed,
    type_name,
)

__all__ = [
    "canonical",
    "canonical_json",
    "json_scalar",
    "label_token",
    "text_key",
    "text_keyed",
    "type_name",
]
