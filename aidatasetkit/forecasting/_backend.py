"""The statsmodels boundary: lazy import and deliberate handling of fit warnings.

statsmodels is the optional extra ``forecasting``. It is imported only inside
the functions that fit a model, never when :mod:`aidatasetkit` or this package
is imported, and its absence raises
:class:`~aidatasetkit.core.exceptions.MissingDependencyError` naming the extra.

statsmodels reports fitting problems as warnings (``ConvergenceWarning``,
"non-stationary starting parameters", "too few observations to estimate
starting parameters"). They are not silenced: each fit runs inside a local
:func:`warnings.catch_warnings` that records them, and the messages travel with
the result and its guidance. The process-wide warning filters are never
changed.
"""

from __future__ import annotations

import importlib
import inspect
import warnings
from collections.abc import Callable
from types import ModuleType
from typing import Any, TypeVar

from aidatasetkit.core.exceptions import MissingDependencyError

__all__ = ["INSTALL_HINT", "capture_warnings", "require_statsmodels", "seed_keyword"]

INSTALL_HINT = "pip install 'aidatasetkit[forecasting]'"

_T = TypeVar("_T")


def require_statsmodels(module: str) -> ModuleType:
    """Return ``statsmodels.<module>``, or raise naming the extra that provides it."""
    try:
        return importlib.import_module(f"statsmodels.{module}")
    except ImportError as error:
        raise MissingDependencyError(
            "ETS and ARIMA forecasts need statsmodels, which is not installed. "
            f"Install it with: {INSTALL_HINT}. The naive and seasonal-naive "
            "baselines (aidatasetkit.trends.forecast) need nothing extra."
        ) from error


def capture_warnings(call: Callable[[], _T]) -> tuple[_T, tuple[str, ...]]:
    """Run ``call`` and return its value with the warnings it raised, as text.

    The filter is set to ``"always"`` inside a local ``catch_warnings`` block
    only, so a warning is recorded even when the caller's filters would turn it
    into an error or hide it; the caller's filters are restored on exit.
    Duplicate messages are kept once, in first-seen order.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = call()
    messages = tuple(
        dict.fromkeys(f"{item.category.__name__}: {item.message}" for item in caught)
    )
    return value, messages


def seed_keyword(function: Callable[..., Any]) -> str:
    """The name ``function`` uses for its random seed: ``rng`` or ``random_state``.

    statsmodels 0.15 renamed ``random_state`` to ``rng`` in ``ETSResults.simulate``;
    the 0.14 floor only knows ``random_state``.
    """
    parameters = inspect.signature(function).parameters
    return "rng" if "rng" in parameters else "random_state"
