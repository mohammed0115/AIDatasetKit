"""What model to fit: small, frozen, validated descriptions of ETS and ARIMA models.

A spec holds only the choices a person makes (components, orders). The
seasonal period is passed once to the forecasting functions, because the
baselines and the MASE scale use it too. Nothing here imports statsmodels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypeAlias

from aidatasetkit.core.exceptions import ForecastingError

__all__ = ["ARIMA", "ETS", "ModelSpec", "minimum_history"]

#: Below this many observations a non-seasonal model is refused: a rule of
#: thumb (there is too little to separate level, trend and noise), not a test.
MIN_NON_SEASONAL_HISTORY = 8

#: Full seasons of history required before a seasonal model is fitted; the same
#: rule the Gen I seasonal-naive baseline applies (``min_cycles=2``).
MIN_SEASONS = 2

_COMPONENTS = {None, "add", "mul"}


@dataclass(frozen=True, slots=True)
class ETS:
    """Exponential smoothing in state-space form (``statsmodels`` ``ETSModel``).

    Attributes:
        error: ``"add"`` or ``"mul"``.
        trend: ``None``, ``"add"`` or ``"mul"``.
        damped_trend: Damp the trend (needs a trend).
        seasonal: ``None``, ``"add"`` or ``"mul"``; a seasonal model needs
            ``seasonal_period=`` and at least two full seasons of history.
    """

    error: str = "add"
    trend: str | None = None
    damped_trend: bool = False
    seasonal: str | None = None

    def __post_init__(self) -> None:
        if self.error not in {"add", "mul"}:
            raise ForecastingError(f"ETS error must be 'add' or 'mul', got {self.error!r}.")
        for name in ("trend", "seasonal"):
            if getattr(self, name) not in _COMPONENTS:
                raise ForecastingError(
                    f"ETS {name} must be None, 'add' or 'mul', got {getattr(self, name)!r}."
                )
        if not isinstance(self.damped_trend, bool):
            raise ForecastingError("ETS damped_trend must be True or False.")
        if self.damped_trend and self.trend is None:
            raise ForecastingError("ETS damped_trend=True needs a trend ('add' or 'mul').")

    @property
    def kind(self) -> str:
        """``"ets"``."""
        return "ets"

    @property
    def is_seasonal(self) -> bool:
        """Whether the model has a seasonal component."""
        return self.seasonal is not None

    @property
    def multiplicative(self) -> bool:
        """Whether any component is multiplicative (needs positive values)."""
        return "mul" in (self.error, self.trend, self.seasonal)

    @property
    def label(self) -> str:
        """Short name in the usual ETS notation, for example ``ETS(A,Ad,M)``."""
        letter = {None: "N", "add": "A", "mul": "M"}
        trend = letter[self.trend] + ("d" if self.damped_trend else "")
        return f"ETS({letter[self.error]},{trend},{letter[self.seasonal]})"

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {"kind": "ets", "label": self.label, "error": self.error, "trend": self.trend,
                "damped_trend": self.damped_trend, "seasonal": self.seasonal}


@dataclass(frozen=True, slots=True)
class ARIMA:
    """ARIMA / seasonal ARIMA with given orders (``statsmodels`` ``ARIMA``).

    The orders are the caller's choice; no order search is made (D-103).

    Attributes:
        order: ``(p, d, q)``.
        seasonal_order: ``(P, D, Q)``; the period comes from ``seasonal_period=``.
        trend: statsmodels' trend argument (``"n"``, ``"c"``, ``"t"``, ``"ct"``)
            or ``None`` for statsmodels' default.
    """

    order: tuple[int, int, int] = (1, 0, 0)
    seasonal_order: tuple[int, int, int] = (0, 0, 0)
    trend: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "order", _orders(self.order, "order"))
        object.__setattr__(self, "seasonal_order", _orders(self.seasonal_order, "seasonal_order"))
        if self.trend not in {None, "n", "c", "t", "ct"}:
            raise ForecastingError(
                f"ARIMA trend must be None, 'n', 'c', 't' or 'ct', got {self.trend!r}."
            )

    @property
    def kind(self) -> str:
        """``"arima"``."""
        return "arima"

    @property
    def is_seasonal(self) -> bool:
        """Whether any seasonal order is non-zero."""
        return any(self.seasonal_order)

    @property
    def multiplicative(self) -> bool:
        """Always ``False``."""
        return False

    @property
    def label(self) -> str:
        """For example ``ARIMA(1,1,1)(0,1,1)``."""
        p, d, q = self.order
        text = f"ARIMA({p},{d},{q})"
        if self.is_seasonal:
            big_p, big_d, big_q = self.seasonal_order
            text += f"({big_p},{big_d},{big_q})"
        return text

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {"kind": "arima", "label": self.label, "order": list(self.order),
                "seasonal_order": list(self.seasonal_order), "trend": self.trend}


ModelSpec: TypeAlias = ETS | ARIMA


def _orders(value: Any, name: str) -> tuple[int, int, int]:
    if (
        not isinstance(value, (tuple, list))
        or len(value) != 3
        or not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in value)
    ):
        raise ForecastingError(
            f"ARIMA {name} must be three whole numbers >= 0, got {value!r}."
        )
    return (int(value[0]), int(value[1]), int(value[2]))


def minimum_history(spec: ModelSpec, seasonal_period: int | None) -> int:
    """The fewest training observations the spec is fitted on (a stated guard).

    Two full seasons for a seasonal model; otherwise
    :data:`MIN_NON_SEASONAL_HISTORY`, raised for ARIMA to cover differencing
    and the parameters (``p + d + q + 1`` plus a season per seasonal order).
    """
    period = seasonal_period or 1
    floor = MIN_SEASONS * period if spec.is_seasonal else MIN_NON_SEASONAL_HISTORY
    if isinstance(spec, ARIMA):
        big_p, big_d, big_q = spec.seasonal_order
        needed = sum(spec.order) + 1 + (big_p + big_d + big_q) * period
        floor = max(floor, needed)
    return max(floor, MIN_NON_SEASONAL_HISTORY)
