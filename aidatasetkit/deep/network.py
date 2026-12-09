"""The network: a plain ``torch.nn.Sequential`` multi-layer perceptron.

``n_layers`` hidden blocks of ``Linear -> activation [-> Dropout]``, each
``hidden_units`` wide, then a ``Linear`` output layer: one unit per class for
classification (logits for ``CrossEntropyLoss``), one unit for regression.
Every layer is a PyTorch module with PyTorch's default initialisation; nothing
here is a layer of our own.
"""

from __future__ import annotations

from types import ModuleType
from typing import Any

import numpy as np

from aidatasetkit.deep.settings import ACTIVATIONS, MLPSettings

__all__ = ["build_network", "load_weights", "parameter_count", "weights_as_arrays"]


def build_network(torch: ModuleType, settings: MLPSettings, n_inputs: int, n_outputs: int) -> Any:
    """A new, randomly initialised network (draws from torch's global generator)."""
    nn = torch.nn
    layers: list[Any] = []
    width = n_inputs
    for _ in range(settings.n_layers):
        layers.append(nn.Linear(width, settings.hidden_units))
        layers.append(getattr(nn, ACTIVATIONS[settings.activation])())
        if settings.dropout > 0.0:
            layers.append(nn.Dropout(settings.dropout))
        width = settings.hidden_units
    layers.append(nn.Linear(width, n_outputs))
    return nn.Sequential(*layers)


def parameter_count(settings: MLPSettings, n_inputs: int, n_outputs: int) -> int:
    """Weights and biases of the network, counted without building it."""
    width, total = n_inputs, 0
    for _ in range(settings.n_layers):
        total += width * settings.hidden_units + settings.hidden_units
        width = settings.hidden_units
    return total + width * n_outputs + n_outputs


def weights_as_arrays(network: Any) -> dict[str, np.ndarray]:
    """The network's ``state_dict`` as NumPy copies (what a fitted estimator keeps)."""
    return {
        str(name): tensor.detach().cpu().numpy().copy()
        for name, tensor in network.state_dict().items()
    }


def load_weights(torch: ModuleType, network: Any, weights: dict[str, np.ndarray]) -> None:
    """Load NumPy weights into ``network`` (strict: every name must match)."""
    network.load_state_dict(
        {name: torch.from_numpy(np.ascontiguousarray(array)) for name, array in weights.items()},
        strict=True,
    )
