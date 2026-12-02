"""Library-level security and offline-contract helpers (G10-W4).

These are not an OS sandbox. They document and test library threat-model
controls: no unsafe deserialization in product code, no network/LLM client
dependencies, and privacy-safe default logging configuration.
"""

from aidatasetkit.security.offline import (
    FORBIDDEN_IMPORT_MODULES,
    FORBIDDEN_CALL_NAMES,
    assert_offline_and_safe_deserialization,
    scan_package_for_forbidden_patterns,
)

__all__ = [
    "FORBIDDEN_IMPORT_MODULES",
    "FORBIDDEN_CALL_NAMES",
    "assert_offline_and_safe_deserialization",
    "scan_package_for_forbidden_patterns",
]
