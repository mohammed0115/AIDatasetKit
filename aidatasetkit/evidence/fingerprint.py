"""Identity for a dataset, a configuration, and a run -- the original import path.

The implementation is :mod:`aidatasetkit.core.fingerprint` (ARCH-007), so that
``transform`` and ``trends`` can fingerprint a frame without importing the
evidence layer above them. This name is kept for compatibility.

It is the *same module object*, not a copy of its names: the last line below
registers the core module under this name, so
``aidatasetkit.evidence.fingerprint is aidatasetkit.core.fingerprint`` and a
module attribute set through either name (``_CHUNK_ROWS`` in the chunking test,
for instance) is the one the implementation reads.
"""

from __future__ import annotations

import sys

from aidatasetkit.core import fingerprint as _implementation
from aidatasetkit.core.fingerprint import (
    ALGORITHM,
    config_fingerprint,
    dataset_fingerprint,
    digest_of,
    schema_fingerprint,
)

__all__ = [
    "ALGORITHM",
    "config_fingerprint",
    "dataset_fingerprint",
    "digest_of",
    "schema_fingerprint",
]

# The names above are for type checkers and readers. At run time the import
# system hands out the implementation module itself, private names included.
sys.modules[__name__] = _implementation
