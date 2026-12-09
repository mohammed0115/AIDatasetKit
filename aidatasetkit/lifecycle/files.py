"""The files of a saved model directory, and the checks on their names (G2-LIF-02).

A file name read from ``manifest.json`` is untrusted input: only a plain name
inside the artifact directory is accepted (no ``..``, separator, absolute path
or NUL), and only a regular file (a symbolic link is refused).
"""

from __future__ import annotations

import json
import os
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from aidatasetkit.core.exceptions import ArtifactIntegrityError, ModelArtifactError
from aidatasetkit.lifecycle.types import ModelManifest

__all__ = [
    "ARTIFACT_FILES",
    "CARD_FILE",
    "MANIFEST_FILE",
    "MAX_MANIFEST_BYTES",
    "MODEL_FILE",
    "artifact_root",
    "plain_file",
    "read_manifest",
    "require_plain_name",
]

MODEL_FILE = "model.skops"
MANIFEST_FILE = "manifest.json"
CARD_FILE = "MODEL_CARD.md"
ARTIFACT_FILES = frozenset({MODEL_FILE, MANIFEST_FILE, CARD_FILE})

#: A manifest is a few kilobytes; anything near this is not one.
MAX_MANIFEST_BYTES = 16 * 1024 * 1024


def artifact_root(path: str | os.PathLike[str]) -> Path:
    if not isinstance(path, (str, os.PathLike)):
        raise ModelArtifactError(f"path must be a str or os.PathLike, got {type(path).__name__}.")
    root = Path(os.fspath(path))
    if not root.is_dir():
        raise ModelArtifactError(f"{str(root)!r} is not a saved model directory.")
    return root


def require_plain_name(name: Any) -> str:
    """Refuse a file name that is not a plain name (``..``, separators, absolute paths)."""
    if (
        not isinstance(name, str) or not name or name in (".", "..")
        or "/" in name or "\\" in name or "\x00" in name or os.path.isabs(name)
        or Path(name).name != name
    ):
        raise ArtifactIntegrityError(
            f"The manifest names the file {name!r}, which is not a plain file name inside "
            "the model directory (path traversal is refused)."
        )
    return name


def plain_file(root: Path, name: Any) -> Path:
    """``root / name`` if ``name`` is a plain file name naming a regular file inside ``root``."""
    require_plain_name(name)
    candidate = root / name
    try:
        info = os.lstat(candidate)
    except FileNotFoundError as error:
        raise ArtifactIntegrityError(f"{name} is missing from {str(root)!r}.") from error
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise ArtifactIntegrityError(
            f"{name} in {str(root)!r} is not a regular file (a symbolic link or other "
            "entry is refused)."
        )
    if candidate.resolve().parent != root.resolve():
        raise ArtifactIntegrityError(f"{name} resolves outside {str(root)!r}.")
    return candidate


def read_manifest(path: str | os.PathLike[str]) -> ModelManifest:
    """Read and validate ``manifest.json`` of a saved model directory (no hash check)."""
    root = artifact_root(path)
    location = plain_file(root, MANIFEST_FILE)
    if location.stat().st_size > MAX_MANIFEST_BYTES:
        raise ArtifactIntegrityError(f"{MANIFEST_FILE} is larger than {MAX_MANIFEST_BYTES} bytes.")
    try:
        data = json.loads(location.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise ModelArtifactError(f"{MANIFEST_FILE} is not valid JSON: {error}.") from error
    manifest = ModelManifest.from_dict(data)
    files = manifest.files
    if not isinstance(files, Mapping):
        raise ArtifactIntegrityError(f"The manifest's files entry is not a mapping: {files!r}.")
    for name in files:
        require_plain_name(name)
    if set(files) != {MODEL_FILE} or not isinstance(files[MODEL_FILE], Mapping):
        raise ArtifactIntegrityError(
            f"The manifest must list exactly one file, {MODEL_FILE!r}, with its sha256; "
            f"it lists {sorted(files)!r}."
        )
    return manifest
