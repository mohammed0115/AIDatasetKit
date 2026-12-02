"""Cooperative operation deadlines (G11-09).

This module provides a **cooperative deadline**: call sites that check
:func:`check_deadline` can refuse further work. It does **not** hard-kill
threads, cancel OS work, or guarantee that a timed-out Future's underlying
computation has stopped.

Semantics
---------
- Unit: seconds (float), wall-clock via :func:`time.monotonic`.
- Default: no deadline (``None``).
- Invalid values (non-positive, non-finite) raise :class:`ValueError`.
- On expiry, :class:`OperationTimeoutError` is raised.
- No successful partial analytical result is returned after a timeout.
- Resource cleanup is the caller's responsibility for held resources; the
  deadline context itself holds no resources.
- Platform limitation: cooperative only; Windows/Linux/macOS behave the same
  for the check API. Signal-based interruption is intentionally not used.
"""

from __future__ import annotations

import math
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Iterator

from aidatasetkit.core.exceptions import AIDatasetKitError

__all__ = [
    "OperationTimeoutError",
    "TimeoutDeadline",
    "check_deadline",
    "operation_deadline",
    "remaining_seconds",
]


class OperationTimeoutError(AIDatasetKitError):
    """A cooperative operation deadline expired (G11-09).

    Distinguishes timeout refusals from resource-limit refusals and domain
    validation errors. Does not imply the underlying OS thread was killed.
    """

    def __init__(
        self,
        message: str = "The operation deadline expired before completion.",
        *,
        timeout_seconds: float | None = None,
    ) -> None:
        self.code = "OPERATION_TIMEOUT"
        self.timeout_seconds = timeout_seconds
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class TimeoutDeadline:
    """Absolute monotonic deadline for cooperative checks."""

    expires_at: float
    timeout_seconds: float


_CURRENT: ContextVar[TimeoutDeadline | None] = ContextVar(
    "aidatasetkit_timeout_deadline", default=None
)


def _validate_timeout(timeout_seconds: float) -> float:
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
        raise ValueError("timeout_seconds must be a positive finite number.")
    value = float(timeout_seconds)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("timeout_seconds must be a positive finite number.")
    return value


@contextmanager
def operation_deadline(timeout_seconds: float | None) -> Iterator[TimeoutDeadline | None]:
    """Install a cooperative deadline for the current context.

    ``timeout_seconds=None`` installs no deadline. Nested contexts restore the
    previous deadline on exit.
    """
    if timeout_seconds is None:
        # Inherit any outer deadline; do not clear or replace it.
        yield _CURRENT.get()
        return

    seconds = _validate_timeout(timeout_seconds)
    deadline = TimeoutDeadline(
        expires_at=time.monotonic() + seconds, timeout_seconds=seconds
    )
    token = _CURRENT.set(deadline)
    try:
        yield deadline
    finally:
        _CURRENT.reset(token)


def remaining_seconds() -> float | None:
    """Seconds remaining on the current deadline, or ``None`` if unset."""
    deadline = _CURRENT.get()
    if deadline is None:
        return None
    return deadline.expires_at - time.monotonic()


def check_deadline() -> None:
    """Raise :class:`OperationTimeoutError` if the cooperative deadline expired."""
    deadline = _CURRENT.get()
    if deadline is None:
        return
    if time.monotonic() >= deadline.expires_at:
        raise OperationTimeoutError(
            "The operation deadline expired before completion.",
            timeout_seconds=deadline.timeout_seconds,
        )
