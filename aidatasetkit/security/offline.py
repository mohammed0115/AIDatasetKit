"""Static offline / unsafe-deserialization contract helpers (G10-18/28/29)."""

from __future__ import annotations

import ast
from pathlib import Path

__all__ = [
    "FORBIDDEN_IMPORT_MODULES",
    "FORBIDDEN_CALL_NAMES",
    "scan_package_for_forbidden_patterns",
    "assert_offline_and_safe_deserialization",
]

FORBIDDEN_IMPORT_MODULES: frozenset[str] = frozenset(
    {
        "pickle",
        "cPickle",
        "shelve",
        "urllib",
        "urllib.request",
        "urllib3",
        "requests",
        "httpx",
        "aiohttp",
        "openai",
        "anthropic",
        "google.generativeai",
        "socket",
        "httplib",
        "http.client",
    }
)

FORBIDDEN_CALL_NAMES: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "pickle.load",
        "pickle.loads",
        "yaml.load",
        "yaml.unsafe_load",
    }
)


def scan_package_for_forbidden_patterns(package_root: Path) -> list[str]:
    """Return human-readable violations found under ``package_root``."""
    violations: list[str] = []
    for path in sorted(package_root.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(source, filename=str(path))
        except SyntaxError as error:
            violations.append(f"{path}: syntax error ({error})")
            continue
        relative = path.as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if alias.name in FORBIDDEN_IMPORT_MODULES or root in {
                        "pickle",
                        "urllib",
                        "requests",
                        "httpx",
                        "openai",
                        "anthropic",
                        "socket",
                    }:
                        # Allow documented comments-only modules; imports are refused.
                        violations.append(f"{relative}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                root = module.split(".")[0]
                if module in FORBIDDEN_IMPORT_MODULES or root in {
                    "pickle",
                    "urllib",
                    "requests",
                    "httpx",
                    "openai",
                    "anthropic",
                    "socket",
                }:
                    violations.append(f"{relative}: from {module} import ...")
            elif isinstance(node, ast.Call):
                name = _call_name(node.func)
                if name in FORBIDDEN_CALL_NAMES or name in {"eval", "exec"}:
                    violations.append(f"{relative}: call {name}()")
    return violations


def assert_offline_and_safe_deserialization(package_root: Path) -> None:
    """Raise ``AssertionError`` when forbidden patterns are present."""
    hits = scan_package_for_forbidden_patterns(package_root)
    if hits:
        joined = "\n".join(hits[:20])
        raise AssertionError(
            "Library offline/deserialization contract violated:\n" + joined
        )


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _call_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""
