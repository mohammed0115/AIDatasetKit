"""Cooperative operation deadlines (G11-09).

What this is
------------
A **cooperative deadline**. :func:`operation_deadline` records an absolute
expiry time for the current context; supported operations call
:func:`check_deadline` at safe points between units of work and stop with
:class:`OperationTimeoutError` once the deadline has passed.

What this is not
----------------
* Not a *caller wait timeout*: nothing here waits on a thread, a process or a
  :class:`concurrent.futures.Future`. A caller that runs an operation in a
  pool and stops waiting on the Future has not stopped the operation.
* Not *hard cancellation*: no thread is killed, no signal is sent, no process
  is terminated, nothing is monkeypatched. A single native call (one pandas or
  numpy operation) always runs to completion; the deadline is noticed at the
  next safe point. The overrun past the deadline is therefore bounded by the
  longest step between two safe points, not by zero.

Contract
--------
* Unit: seconds, measured with :func:`time.monotonic`.
* Default: no deadline. ``operation_deadline(None)`` keeps any outer deadline.
* Invalid values: ``bool``, non-numbers, NaN, infinities, zero and negative
  numbers raise :class:`~aidatasetkit.core.exceptions.ValidationError` (also a
  ``ValueError``) before any work starts.
* Nesting: an inner deadline can only shorten the effective deadline; it can
  never extend an outer one. Leaving a context restores the outer deadline.
* Expiry: :class:`OperationTimeoutError`, a
  :class:`~aidatasetkit.core.exceptions.LibraryResourceLimitError` with
  ``code="OPERATION_TIMEOUT"``, ``limit_name="timeout_seconds"``,
  ``configured_limit`` (the budget in seconds) and ``observed_value`` (seconds
  elapsed when the expiry was noticed).
* Partial results: none. A timed-out operation raises; it never returns a
  successful partial analytical result, and it does not modify its inputs.
* Cleanup: the deadline itself holds no resources. Supported operations hold
  only Python objects, which are released when the exception unwinds; the
  library is usable again immediately (tested).
* Threads: the deadline lives in a :class:`contextvars.ContextVar`. Work started
  in another thread does not see it unless that thread runs in a copied
  context (``contextvars.copy_context().run``). asyncio tasks created inside the
  context inherit it.
* Platforms: identical on Windows, Linux and macOS (no signals are used).

Supported operations (safe points)
----------------------------------
``apply_transform`` (before and after the handler), ``apply_transform_chunked``
(between chunks), ``backtest_forecast`` (between origins),
``discover_relationships`` (between candidate pairs), ``DataProfiler.profile``
(between columns), ``DataQualityInspector.inspect`` (between checks) and
``profile_delimited_chunks`` (between file chunks, in both passes). Other operations ignore
the deadline.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TypeVar

from aidatasetkit.core.exceptions import LibraryResourceLimitError, ValidationError

__all__ = [
    "OperationTimeoutError",
    "TimeoutDeadline",
    "check_deadline",
    "deadline_steps",
    "operation_deadline",
    "remaining_seconds",
]

T = TypeVar("T")


class OperationTimeoutError(LibraryResourceLimitError):
    """A cooperative operation deadline expired (G11-09).

    A resource-budget refusal like the other
    :class:`~aidatasetkit.core.exceptions.LibraryResourceLimitError` types. It
    says the operation stopped at a safe point; it does not say that work in
    another thread or process stopped.
    """

    code = "OPERATION_TIMEOUT"

    def __init__(
        self,
        message: str = "The operation deadline expired before completion.",
        *,
        timeout_seconds: float | None = None,
        elapsed_seconds: float | None = None,
    ) -> None:
        self.limit_name = "timeout_seconds"
        self.timeout_seconds = timeout_seconds
        self.configured_limit = timeout_seconds
        self.observed_value = elapsed_seconds
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class TimeoutDeadline:
    """The effective deadline of the current context."""

    expires_at: float
    timeout_seconds: float
    started_at: float = 0.0


_CURRENT: ContextVar[TimeoutDeadline | None] = ContextVar(
    "aidatasetkit_timeout_deadline", default=None
)


def _validate_timeout(timeout_seconds: object) -> float:
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
        raise ValidationError("timeout_seconds must be a positive finite number of seconds.")
    value = float(timeout_seconds)
    if not math.isfinite(value) or value <= 0:
        raise ValidationError("timeout_seconds must be a positive finite number of seconds.")
    return value


@contextmanager
def operation_deadline(timeout_seconds: float | None) -> Iterator[TimeoutDeadline | None]:
    """Install a cooperative deadline for the current context.

    ``None`` installs nothing and keeps any outer deadline. A nested deadline
    that would expire after the outer one leaves the outer one in force.
    """
    outer = _CURRENT.get()
    if timeout_seconds is None:
        yield outer
        return

    seconds = _validate_timeout(timeout_seconds)
    now = time.monotonic()
    deadline = TimeoutDeadline(expires_at=now + seconds, timeout_seconds=seconds, started_at=now)
    if outer is not None and outer.expires_at <= deadline.expires_at:
        deadline = outer
    token = _CURRENT.set(deadline)
    try:
        yield deadline
    finally:
        _CURRENT.reset(token)


def remaining_seconds() -> float | None:
    """Seconds left on the effective deadline (negative once expired), or ``None``."""
    deadline = _CURRENT.get()
    if deadline is None:
        return None
    return deadline.expires_at - time.monotonic()


def check_deadline() -> None:
    """Raise :class:`OperationTimeoutError` if the effective deadline has passed."""
    deadline = _CURRENT.get()
    if deadline is None:
        return
    now = time.monotonic()
    if now >= deadline.expires_at:
        raise OperationTimeoutError(
            f"The operation deadline of {deadline.timeout_seconds:g} s expired before "
            "completion; the operation stopped at a safe point and returned nothing.",
            timeout_seconds=deadline.timeout_seconds,
            elapsed_seconds=now - deadline.started_at,
        )


def deadline_steps(items: Iterable[T]) -> Iterator[T]:
    """Yield ``items``, checking the deadline before each one (a safe point per item)."""
    for item in items:
        check_deadline()
        yield item
