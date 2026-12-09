"""Training checkpoints: written with ``torch.save``, read with ``weights_only=True``.

A checkpoint is one file holding only tensors and plain containers:

* the network, optimiser and learning-rate scheduler ``state_dict``\\ s;
* the global torch random state and the mini-batch shuffling generator's state;
* the early-stopping state (best weights, best loss and epoch, epochs without
  improvement) and the history so far;
* a format tag and a **fingerprint** (SHA-256) of the training data and of every
  parameter that changes what is learned (budgets excluded).

It is read with ``torch.load(path, weights_only=True, map_location="cpu")``,
PyTorch's restricted unpickler that accepts tensors and primitive containers
only, never arbitrary objects. That restriction is a defence, not a licence:
PyTorch advisories (GHSA-53q9-r3pm-6pq6, GHSA-63cw-57p8-fm3p) showed bypasses
of it before 2.10, which is why the ``deep`` extra requires ``torch>=2.13.0``.
**Load only checkpoints your own runs wrote.** A fitted model is saved with
:func:`aidatasetkit.lifecycle.save_model` (skops, NumPy weights), never with a
checkpoint.

Resuming refuses a file whose fingerprint does not match the data and
parameters of the new call, so a checkpoint cannot silently continue a
different run. Writes go to a temporary file in the same directory that is
then renamed over the target, so an interrupted write never leaves a truncated
checkpoint behind.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from aidatasetkit.core.exceptions import CheckpointError

__all__ = [
    "CHECKPOINT_FORMAT",
    "checkpoint_path",
    "fingerprint",
    "read_checkpoint",
    "write_checkpoint",
]

CHECKPOINT_FORMAT = "aidatasetkit.deep.checkpoint/1"


def fingerprint(
    task: str,
    parameters: dict[str, Any],
    arrays: tuple[np.ndarray | None, ...],
) -> str:
    """SHA-256 of the task, the learning parameters and the training arrays."""
    digest = hashlib.sha256()
    digest.update(CHECKPOINT_FORMAT.encode())
    digest.update(task.encode())
    digest.update(json.dumps(parameters, sort_keys=True, default=str).encode())
    for array in arrays:
        if array is None:
            digest.update(b"none")
            continue
        contiguous = np.ascontiguousarray(array)
        digest.update(str((contiguous.dtype.str, contiguous.shape)).encode())
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def checkpoint_path(path: Any) -> Path:
    """Check a caller's checkpoint path: a file name in an existing directory."""
    if not isinstance(path, str | os.PathLike):
        raise CheckpointError(f"checkpoint_path must be a path, got {path!r}.")
    resolved = Path(path)
    if resolved.is_dir():
        raise CheckpointError(f"checkpoint_path {str(resolved)!r} is a directory; name a file.")
    if not resolved.parent.is_dir():
        raise CheckpointError(
            f"The directory of checkpoint_path {str(resolved)!r} does not exist; create it first."
        )
    return resolved


def write_checkpoint(torch: ModuleType, path: Path, state: dict[str, Any]) -> None:
    """Save ``state`` (tensors and plain containers) atomically to ``path``."""
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        torch.save({"format": CHECKPOINT_FORMAT, **state}, temporary)
        os.replace(temporary, path)
    except OSError as error:
        raise CheckpointError(f"The checkpoint could not be written to {str(path)!r}: {error}") from error
    finally:
        if temporary.exists():
            temporary.unlink()


def read_checkpoint(torch: ModuleType, path: Path, expected_fingerprint: str) -> dict[str, Any]:
    """Load a checkpoint with ``weights_only=True`` and check format and fingerprint.

    Raises:
        CheckpointError: If the file is missing, unreadable under the restricted
            unpickler, not a checkpoint of this library, or written for other
            data or parameters.
    """
    if not path.is_file():
        raise CheckpointError(f"No checkpoint at {str(path)!r} to resume from.")
    try:
        state = torch.load(path, weights_only=True, map_location="cpu")
    except Exception as error:  # torch raises several types for a bad file
        raise CheckpointError(
            f"{str(path)!r} could not be read as a checkpoint with weights_only=True "
            f"({type(error).__name__}: {error}). Nothing was loaded."
        ) from error
    if not isinstance(state, dict) or state.get("format") != CHECKPOINT_FORMAT:
        raise CheckpointError(
            f"{str(path)!r} is not a checkpoint written by aidatasetkit.deep "
            f"(expected format {CHECKPOINT_FORMAT!r})."
        )
    if state.get("fingerprint") != expected_fingerprint:
        raise CheckpointError(
            f"The checkpoint {str(path)!r} was written for other training data or other "
            "parameters (its fingerprint does not match this call). Resume with exactly "
            "the same rows, target and parameters; only max_epochs, max_seconds and "
            "max_memory_mb may change."
        )
    return state
