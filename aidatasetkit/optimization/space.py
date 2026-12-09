"""Typed hyper-parameter search spaces, and their hand-off to the samplers.

A space names each parameter and the values it may take:

* :class:`IntRange` -- integers ``low, low + step, ..., high``;
* :class:`FloatRange` -- a continuous interval, on a linear or a log scale;
* :class:`Categorical` -- an explicit list of plain JSON values.

What this module does: check a space before any trial runs (empty or reversed
ranges, non-JSON choices, parameters the model does not accept), and translate
it for the backends -- a list of values per parameter for
``sklearn.model_selection.ParameterGrid``, scipy distributions or lists for
``ParameterSampler``, ``optuna.distributions`` for Optuna.

What it does not do: draw a single value itself. Every candidate comes from
scikit-learn or Optuna.

A continuous :class:`FloatRange` has no finite grid. For ``method="grid"`` it is
turned into ``grid_points`` values spaced evenly (``numpy.linspace``) or evenly on
a log scale (``numpy.geomspace``), both ends included; this is recorded in the
range's ``to_dict()`` so a reader sees which values were really tried.
"""

from __future__ import annotations

import difflib
import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from aidatasetkit.core.exceptions import SearchSpaceError

__all__ = [
    "Categorical",
    "Dimension",
    "FloatRange",
    "IntRange",
    "SearchSpace",
    "SpaceLike",
    "coerce_space",
]

#: Grid points a :class:`FloatRange` contributes to a grid search by default.
DEFAULT_GRID_POINTS = 5


def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _is_number(value: Any) -> bool:
    return _is_int(value) or (
        isinstance(value, (float, np.floating)) and math.isfinite(float(value))
    )


@dataclass(frozen=True, slots=True)
class IntRange:
    """Integers from ``low`` to ``high`` inclusive, ``step`` apart.

    ``high - low`` must be a multiple of ``step``, so ``high`` itself is a
    candidate: a range whose upper end is never tried would hide the "best at
    the edge" signal.
    """

    low: int
    high: int
    step: int = 1

    def __post_init__(self) -> None:
        if not (_is_int(self.low) and _is_int(self.high) and _is_int(self.step)):
            raise SearchSpaceError(
                f"IntRange({self.low!r}, {self.high!r}, step={self.step!r}) needs whole "
                "numbers. For decimals use FloatRange."
            )
        if self.step < 1 or self.low > self.high:
            raise SearchSpaceError(
                f"IntRange({self.low}, {self.high}, step={self.step}): need low <= high "
                "and step >= 1."
            )
        if (self.high - self.low) % self.step:
            raise SearchSpaceError(
                f"IntRange({self.low}, {self.high}, step={self.step}): high - low is not a "
                f"multiple of step, so {self.high} would never be tried. Use high="
                f"{self.low + (self.high - self.low) // self.step * self.step}."
            )

    def values(self) -> tuple[int, ...]:
        """Every candidate, in order."""
        return tuple(range(int(self.low), int(self.high) + 1, int(self.step)))

    @property
    def size(self) -> int:
        """How many distinct values the range holds."""
        return (int(self.high) - int(self.low)) // int(self.step) + 1

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {"kind": "int", "low": int(self.low), "high": int(self.high), "step": int(self.step)}


@dataclass(frozen=True, slots=True)
class FloatRange:
    """A continuous interval ``[low, high]``; ``log=True`` samples it on a log scale.

    ``grid_points`` is used only by a grid search (see the module docstring).
    """

    low: float
    high: float
    log: bool = False
    grid_points: int = DEFAULT_GRID_POINTS

    def __post_init__(self) -> None:
        if not (_is_number(self.low) and _is_number(self.high)):
            raise SearchSpaceError(
                f"FloatRange({self.low!r}, {self.high!r}) needs finite numbers."
            )
        if not float(self.low) < float(self.high):
            raise SearchSpaceError(
                f"FloatRange({self.low}, {self.high}): need low < high. For one fixed "
                "value pass it in fixed_params instead."
            )
        if self.log and float(self.low) <= 0.0:
            raise SearchSpaceError(
                f"FloatRange({self.low}, {self.high}, log=True): a log scale needs "
                "low > 0."
            )
        if not _is_int(self.grid_points) or self.grid_points < 2:
            raise SearchSpaceError(
                f"FloatRange grid_points={self.grid_points!r}: need a whole number >= 2 "
                "so both ends are tried."
            )

    def values(self) -> tuple[float, ...]:
        """The grid values: ``grid_points`` evenly (or log-evenly) spaced, ends included."""
        spacing = np.geomspace if self.log else np.linspace
        points = spacing(float(self.low), float(self.high), int(self.grid_points))
        return tuple(float(value) for value in points)

    def position(self, value: float) -> float:
        """Where ``value`` sits in the range: 0 at ``low``, 1 at ``high`` (log-aware)."""
        low, high, value = float(self.low), float(self.high), float(value)
        if self.log:
            low, high, value = math.log(low), math.log(high), math.log(max(value, 1e-300))
        return (value - low) / (high - low)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {
            "kind": "float",
            "low": float(self.low),
            "high": float(self.high),
            "log": bool(self.log),
            "grid_points": int(self.grid_points),
        }


_PLAIN = (type(None), bool, int, float, str)


@dataclass(frozen=True, slots=True)
class Categorical:
    """An explicit list of candidate values: ``None``, booleans, numbers or strings.

    Plain values only, so that every trial can be written to JSON and handed to
    Optuna unchanged; an estimator object or a callable as a choice is refused.
    """

    choices: tuple[Any, ...]

    def __post_init__(self) -> None:
        choices = tuple(self.choices) if not isinstance(self.choices, str) else (self.choices,)
        object.__setattr__(self, "choices", tuple(_plain(value) for value in choices))
        if not self.choices:
            raise SearchSpaceError("Categorical() needs at least one choice.")
        bad = [value for value in self.choices if not isinstance(value, _PLAIN)]
        floats = [v for v in self.choices if isinstance(v, float) and not math.isfinite(v)]
        if bad or floats:
            raise SearchSpaceError(
                f"Categorical choices must be None, bool, int, finite float or str; got "
                f"{[repr(v) for v in bad + floats]}. Pass an estimator's options by name."
            )
        keys = [(type(value).__name__, value) for value in self.choices]
        if len(set(keys)) != len(keys):
            raise SearchSpaceError(f"Categorical choices repeat a value: {list(self.choices)!r}.")

    def values(self) -> tuple[Any, ...]:
        """Every candidate, in the order given."""
        return self.choices

    @property
    def size(self) -> int:
        """How many choices there are."""
        return len(self.choices)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {"kind": "categorical", "choices": list(self.choices)}


def _plain(value: Any) -> Any:
    """NumPy scalars become the matching Python value; anything else is unchanged."""
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


Dimension = IntRange | FloatRange | Categorical


@dataclass(frozen=True, slots=True)
class SearchSpace:
    """Named dimensions to search over, in the order given.

    Build one from a mapping: ``SearchSpace({"C": FloatRange(1e-3, 1e2, log=True)})``.
    A plain list or tuple stands for :class:`Categorical`.
    """

    dimensions: Mapping[str, Dimension] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.dimensions, Mapping):
            raise SearchSpaceError(
                f"A search space is a mapping of parameter name to range; got "
                f"{type(self.dimensions).__name__}."
            )
        converted: dict[str, Dimension] = {}
        for name, dimension in self.dimensions.items():
            if not isinstance(name, str) or not name:
                raise SearchSpaceError(f"Parameter names must be non-empty strings; got {name!r}.")
            converted[name] = _dimension(name, dimension)
        if not converted:
            raise SearchSpaceError("The search space is empty: name at least one parameter.")
        object.__setattr__(self, "dimensions", converted)

    def __iter__(self) -> Iterator[str]:
        return iter(self.dimensions)

    def __len__(self) -> int:
        return len(self.dimensions)

    @property
    def names(self) -> tuple[str, ...]:
        """Parameter names, in order."""
        return tuple(self.dimensions)

    @property
    def is_finite(self) -> bool:
        """Whether every dimension is a finite list (no :class:`FloatRange`)."""
        return not any(isinstance(d, FloatRange) for d in self.dimensions.values())

    @property
    def size(self) -> int | None:
        """Distinct configurations, or ``None`` when a dimension is continuous."""
        if not self.is_finite:
            return None
        return math.prod(len(d.values()) for d in self.dimensions.values())

    @property
    def grid_size(self) -> int:
        """Configurations a grid search tries (a FloatRange counts its grid points)."""
        return math.prod(len(d.values()) for d in self.dimensions.values())

    def grid(self) -> list[dict[str, Any]]:
        """Every grid configuration, from ``sklearn.model_selection.ParameterGrid``.

        ParameterGrid orders the parameter names alphabetically; the order of the
        configurations is therefore deterministic and documented by scikit-learn.
        """
        from sklearn.model_selection import ParameterGrid

        grid = ParameterGrid({name: list(d.values()) for name, d in self.dimensions.items()})
        return [_native(params) for params in grid]

    def sample(self, n_iter: int, seed: int) -> list[dict[str, Any]]:
        """``n_iter`` random configurations from ``sklearn.model_selection.ParameterSampler``.

        Integer and categorical dimensions are lists (sampled uniformly);
        a :class:`FloatRange` is ``scipy.stats.uniform`` or, with ``log=True``,
        ``scipy.stats.loguniform``. When every dimension is a list, scikit-learn
        samples without replacement, and ``n_iter`` is capped at :attr:`size` here
        (scikit-learn would otherwise warn and cap it itself).
        """
        from sklearn.model_selection import ParameterSampler

        size = self.size
        count = n_iter if size is None else min(n_iter, size)
        distributions = {name: _distribution(d) for name, d in self.dimensions.items()}
        sampler = ParameterSampler(distributions, n_iter=count, random_state=seed)
        return [_native(params) for params in sampler]

    def optuna_distributions(self) -> dict[str, Any]:
        """The same space as ``optuna.distributions`` objects (Optuna must be installed)."""
        from optuna.distributions import (
            CategoricalDistribution,
            FloatDistribution,
            IntDistribution,
        )

        result: dict[str, Any] = {}
        for name, d in self.dimensions.items():
            if isinstance(d, IntRange):
                result[name] = IntDistribution(int(d.low), int(d.high), step=int(d.step))
            elif isinstance(d, FloatRange):
                result[name] = FloatDistribution(float(d.low), float(d.high), log=bool(d.log))
            else:
                result[name] = CategoricalDistribution(d.choices)
        return result

    def check_names(self, accepted: Iterable[str], model: str) -> None:
        """Refuse a parameter the model does not accept, naming the close matches.

        Raises:
            SearchSpaceError: Listing every unknown name and what is accepted.
        """
        known = sorted(set(accepted))
        unknown = [name for name in self.dimensions if name not in known]
        if not unknown:
            return
        hints = {
            name: difflib.get_close_matches(name, known, n=1)[0]
            for name in unknown
            if difflib.get_close_matches(name, known, n=1)
        }
        hint = "".join(f" Did you mean {v!r} for {k!r}?" for k, v in hints.items())
        raise SearchSpaceError(
            f"{model!r} does not accept the parameter(s) {unknown}.{hint} It accepts: "
            f"{', '.join(known)}."
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping of every dimension."""
        return {name: d.to_dict() for name, d in self.dimensions.items()}


#: What :func:`tune` accepts as ``space``.
SpaceLike = SearchSpace | Mapping[str, Any]


def coerce_space(space: SpaceLike) -> SearchSpace:
    """Return ``space`` as a :class:`SearchSpace` (a mapping is converted)."""
    if isinstance(space, SearchSpace):
        return space
    return SearchSpace(space)


def _dimension(name: str, dimension: Any) -> Dimension:
    if isinstance(dimension, (IntRange, FloatRange, Categorical)):
        return dimension
    if isinstance(dimension, (list, tuple)):
        return Categorical(tuple(dimension))
    raise SearchSpaceError(
        f"Parameter {name!r}: {dimension!r} is not a range. Use IntRange, FloatRange, "
        "Categorical, or a list of choices."
    )


def _distribution(dimension: Dimension) -> Any:
    if isinstance(dimension, FloatRange):
        from scipy.stats import loguniform, uniform

        low, high = float(dimension.low), float(dimension.high)
        return loguniform(low, high) if dimension.log else uniform(loc=low, scale=high - low)
    return list(dimension.values())


def _native(params: Mapping[str, Any]) -> dict[str, Any]:
    return {str(name): _plain(value) for name, value in params.items()}
