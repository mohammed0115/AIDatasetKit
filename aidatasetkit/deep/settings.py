"""The estimator parameters, checked once and frozen for one fit.

scikit-learn's convention is followed: ``__init__`` stores parameters as given
and ``fit`` checks them. :func:`settings_from` turns an estimator's
``get_params()`` into a frozen :class:`MLPSettings`, refusing any value outside
its documented range with :class:`~aidatasetkit.core.exceptions.DeepLearningError`
(a ``ValueError``) that names the parameter, the value and the allowed range.

The defaults are sized for tabular data (D-105): two hidden layers of 64 units,
AdamW at a learning rate of 1e-3 with a little weight decay, mini-batches of 64
rows, early stopping on 10% of the training rows after 10 epochs without
improvement, the learning rate halved after 5, gradients clipped at norm 1.0,
one CPU thread and a 1 GiB memory budget. They are starting points, not tuned
answers.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from aidatasetkit.core.exceptions import DeepLearningError

__all__ = ["ACTIVATIONS", "BUDGET_PARAMETERS", "DEFAULTS", "MLPSettings", "settings_from"]

#: Activation name -> ``torch.nn`` class name.
ACTIVATIONS: dict[str, str] = {"relu": "ReLU", "tanh": "Tanh", "gelu": "GELU"}

#: Parameters that only limit how long a run may go. They are left out of a
#: checkpoint's fingerprint, so a run stopped by a budget can be resumed with a
#: larger one.
BUDGET_PARAMETERS: frozenset[str] = frozenset({"max_epochs", "max_seconds", "max_memory_mb"})

#: The constructor defaults of both estimators.
DEFAULTS: dict[str, Any] = {
    "hidden_units": 64,
    "n_layers": 2,
    "activation": "relu",
    "dropout": 0.0,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 64,
    "max_epochs": 200,
    "validation_fraction": 0.1,
    "patience": 10,
    "min_delta": 1e-4,
    "lr_patience": 5,
    "lr_factor": 0.5,
    "clip_grad_norm": 1.0,
    "max_seconds": None,
    "max_memory_mb": 1024,
    "n_threads": 1,
    "scale_inputs": True,
    "random_state": 0,
}


@dataclass(frozen=True, slots=True)
class MLPSettings:
    """Checked training parameters of one fit (see the estimators for meanings)."""

    hidden_units: int
    n_layers: int
    activation: str
    dropout: float
    learning_rate: float
    weight_decay: float
    batch_size: int
    max_epochs: int
    validation_fraction: float
    patience: int
    min_delta: float
    lr_patience: int
    lr_factor: float
    clip_grad_norm: float | None
    max_seconds: float | None
    max_memory_mb: float | None
    n_threads: int
    scale_inputs: bool
    random_state: int | None

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping of every parameter."""
        return asdict(self)

    def fingerprint_items(self) -> dict[str, Any]:
        """The parameters that change what is learned (budgets left out)."""
        return {k: v for k, v in self.to_dict().items() if k not in BUDGET_PARAMETERS}


def _refuse(name: str, value: Any, allowed: str) -> DeepLearningError:
    return DeepLearningError(f"{name}={value!r} is not allowed: use {allowed}.")


def _integer(params: dict[str, Any], name: str, low: int, high: int) -> int:
    value = params[name]
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise _refuse(name, value, f"an integer from {low} to {high}")
    return int(value)


def _number(
    params: dict[str, Any], name: str, low: float, high: float, *,
    low_open: bool = False, high_open: bool = False, optional: bool = False,
) -> float | None:
    value = params[name]
    if value is None and optional:
        return None
    ok = (
        not isinstance(value, bool)
        and isinstance(value, int | float)
        and math.isfinite(float(value))
        and (float(value) > low if low_open else float(value) >= low)
        and (float(value) < high if high_open else float(value) <= high)
    )
    if not ok:
        left = "(" if low_open else "["
        right = ")" if high_open else "]"
        extra = " or None" if optional else ""
        raise _refuse(name, value, f"a number in {left}{low}, {high}{right}{extra}")
    return float(value)


def settings_from(params: dict[str, Any]) -> MLPSettings:
    """Check ``params`` (an estimator's ``get_params()``) and freeze them.

    Raises:
        DeepLearningError: Naming the first parameter outside its range.
    """
    activation = params["activation"]
    if activation not in ACTIVATIONS:
        raise _refuse("activation", activation, f"one of {sorted(ACTIVATIONS)}")
    if not isinstance(params["scale_inputs"], bool):
        raise _refuse("scale_inputs", params["scale_inputs"], "True or False")
    seed = params["random_state"]
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
        raise _refuse("random_state", seed, "a non-negative integer or None")
    return MLPSettings(
        hidden_units=_integer(params, "hidden_units", 1, 4096),
        n_layers=_integer(params, "n_layers", 1, 8),
        activation=str(activation),
        dropout=float(_number(params, "dropout", 0.0, 1.0, high_open=True) or 0.0),
        learning_rate=float(_number(params, "learning_rate", 0.0, 10.0, low_open=True) or 0.0),
        weight_decay=float(_number(params, "weight_decay", 0.0, 1.0) or 0.0),
        batch_size=_integer(params, "batch_size", 1, 1_000_000),
        max_epochs=_integer(params, "max_epochs", 1, 100_000),
        validation_fraction=float(
            _number(params, "validation_fraction", 0.0, 0.5, high_open=True) or 0.0
        ),
        patience=_integer(params, "patience", 1, 100_000),
        min_delta=float(_number(params, "min_delta", 0.0, math.inf, high_open=True) or 0.0),
        lr_patience=_integer(params, "lr_patience", 0, 100_000),
        lr_factor=float(
            _number(params, "lr_factor", 0.0, 1.0, low_open=True, high_open=True) or 0.0
        ),
        clip_grad_norm=_number(
            params, "clip_grad_norm", 0.0, math.inf, low_open=True, high_open=True, optional=True
        ),
        max_seconds=_number(
            params, "max_seconds", 0.0, math.inf, low_open=True, high_open=True, optional=True
        ),
        max_memory_mb=_number(
            params, "max_memory_mb", 0.0, math.inf, low_open=True, high_open=True, optional=True
        ),
        n_threads=_integer(params, "n_threads", 1, 256),
        scale_inputs=bool(params["scale_inputs"]),
        random_state=None if seed is None else int(seed),
    )
