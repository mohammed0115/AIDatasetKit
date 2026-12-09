"""The PyTorch boundary: lazy import, thread limits and seeded random state.

PyTorch is the optional extra ``deep``. It is imported only inside the
functions that train or predict, never when :mod:`aidatasetkit` or this package
is imported, and its absence raises
:class:`~aidatasetkit.core.exceptions.MissingDependencyError` naming the extra.

Two pieces of process-wide PyTorch state are touched while a network trains or
predicts, and both are restored afterwards:

* the number of intra-op CPU threads (``torch.set_num_threads``), set to the
  estimator's ``n_threads`` so a shared machine is not saturated and the
  floating-point reduction order -- hence the result -- does not depend on the
  machine's core count;
* the global random generator, forked with ``torch.random.fork_rng`` and seeded
  inside, so weight initialisation and dropout are reproducible from
  ``random_state`` without changing the caller's own torch random state.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from contextlib import contextmanager
from types import ModuleType

from aidatasetkit.core.exceptions import MissingDependencyError

__all__ = ["INSTALL_HINT", "require_torch", "torch_session"]

INSTALL_HINT = "pip install 'aidatasetkit[deep]'"


def require_torch() -> ModuleType:
    """Return the ``torch`` module, or raise naming the extra that provides it."""
    try:
        return importlib.import_module("torch")
    except ImportError as error:
        raise MissingDependencyError(
            "The tabular MLP needs PyTorch, which is not installed. Install it with: "
            f"{INSTALL_HINT} (for the CPU-only wheel, first run "
            "pip install torch --index-url https://download.pytorch.org/whl/cpu). "
            "The tree models in the registry need nothing extra."
        ) from error
    except OSError as error:
        raise MissingDependencyError(
            "PyTorch is installed but its native libraries failed to load "
            f"({error}). On Windows, 'WinError 1114' on c10.dll means a C++ "
            "runtime DLL the wheel needs is missing or too old: install the latest "
            "Microsoft Visual C++ Redistributable, or use a newer Python and torch "
            "(the combination Python 3.11.9 with torch 2.13.0+cpu fails this way)."
        ) from error


@contextmanager
def torch_session(n_threads: int, seed: int | None = None) -> Iterator[ModuleType]:
    """Run a block with ``n_threads`` CPU threads and, if given, a seeded generator.

    Yields:
        The ``torch`` module.
    """
    torch = require_torch()
    previous = torch.get_num_threads()
    torch.set_num_threads(int(n_threads))
    try:
        if seed is None:
            yield torch
            return
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            yield torch
    finally:
        torch.set_num_threads(previous)
