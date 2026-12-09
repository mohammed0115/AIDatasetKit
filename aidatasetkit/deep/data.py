"""Training rows for one fit: the internal validation split, scaling, memory budget.

**Internal validation (D-105).** Early stopping needs rows the network does not
learn from. They are carved from the rows passed to ``fit`` -- the caller's
training rows -- with ``sklearn.model_selection.train_test_split`` (seeded;
stratified by class when every class has at least two rows), so a caller's
holdout or a cross-validation fold's evaluation rows are never seen. With
``validation_fraction=0`` there is no split and no early stopping.

**Scaling.** With ``scale_inputs=True`` a ``sklearn.preprocessing.StandardScaler``
is fitted on the learning rows only (not the validation rows) and applied to
both. A regression target is standardised the same way (mean and standard
deviation of the learning rows) and predictions are mapped back.

**Memory budget.** :func:`estimate_megabytes` adds the float32 training
tensors, the parameters with their gradients, AdamW's two moment buffers and
the best-epoch copy, and one batch of activations; a fit whose estimate
exceeds ``max_memory_mb`` is refused before anything is allocated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from aidatasetkit.core.exceptions import DeepResourceLimitError
from aidatasetkit.deep.network import parameter_count
from aidatasetkit.deep.settings import MLPSettings

__all__ = ["PreparedData", "estimate_megabytes", "prepare_data", "require_memory"]


@dataclass(frozen=True, slots=True)
class PreparedData:
    """The arrays one fit trains and validates on."""

    x_train: np.ndarray
    y_train: np.ndarray
    w_train: np.ndarray | None
    x_val: np.ndarray | None
    y_val: np.ndarray | None
    w_val: np.ndarray | None
    scaler: Any
    note: str | None

    @property
    def validation_rows(self) -> int:
        """Rows held out for early stopping (0 without validation)."""
        return 0 if self.x_val is None else int(self.x_val.shape[0])


def _split(
    y: np.ndarray, classification: bool, fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray | None, str | None]:
    from sklearn.model_selection import train_test_split

    rows = int(y.shape[0])
    positions = np.arange(rows)
    if fraction == 0.0:
        return positions, None, (
            "validation_fraction=0: no internal validation rows, so no early stopping; "
            "the weights of the last epoch are kept."
        )
    held = math.ceil(fraction * rows)
    if held < 1 or rows - held < 1:
        return positions, None, (
            f"Too few rows ({rows}) to hold out a validation share; early stopping was "
            "off and the weights of the last epoch are kept."
        )
    stratify = None
    note = None
    if classification:
        counts = np.unique(y, return_counts=True)[1]
        if int(np.min(counts)) >= 2 and held >= len(counts) and rows - held >= len(counts):
            stratify = y
        else:
            note = (
                "The internal validation split could not be stratified (a class has fewer "
                "than two rows, or there are more classes than validation rows); it is a "
                "plain random split."
            )
    train, val = train_test_split(
        positions, test_size=held, random_state=seed, shuffle=True, stratify=stratify
    )
    return np.sort(train), np.sort(val), note


def prepare_data(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None,
    settings: MLPSettings,
    classification: bool,
    seed: int,
) -> PreparedData:
    """Split off the internal validation rows and scale with learning-row statistics."""
    train, val, note = _split(y, classification, settings.validation_fraction, seed)
    scaler = None
    x_train = x[train]
    x_val = None if val is None else x[val]
    if settings.scale_inputs:
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler().fit(x_train)
        x_train = scaler.transform(x_train).astype(np.float32)
        x_val = None if x_val is None else scaler.transform(x_val).astype(np.float32)
    return PreparedData(
        x_train=np.ascontiguousarray(x_train, dtype=np.float32),
        y_train=y[train],
        w_train=None if weights is None else weights[train],
        x_val=None if x_val is None else np.ascontiguousarray(x_val, dtype=np.float32),
        y_val=None if val is None else y[val],
        w_val=None if (weights is None or val is None) else weights[val],
        scaler=scaler,
        note=note,
    )


def estimate_megabytes(settings: MLPSettings, rows: int, n_inputs: int, n_outputs: int) -> float:
    """Approximate peak memory of one fit, in MiB (float32 throughout)."""
    parameters = parameter_count(settings, n_inputs, n_outputs)
    data = rows * (n_inputs + 2) * 4 * 2  # the input copy and its scaled float32 copy
    weights = parameters * 4 * 5  # weights, gradients, two AdamW moments, best copy
    batch = min(settings.batch_size, max(rows, 1))
    activations = batch * settings.hidden_units * settings.n_layers * 4 * 3
    return (data + weights + activations) / 2**20


def require_memory(settings: MLPSettings, rows: int, n_inputs: int, n_outputs: int) -> float:
    """Return the estimate, or refuse a fit whose estimate exceeds ``max_memory_mb``."""
    estimate = estimate_megabytes(settings, rows, n_inputs, n_outputs)
    limit = settings.max_memory_mb
    if limit is not None and estimate > limit:
        raise DeepResourceLimitError(
            f"Training would need about {estimate:.1f} MiB, above max_memory_mb={limit:g}. "
            "Use fewer rows or features, fewer hidden_units or n_layers, or raise "
            "max_memory_mb if the machine has the memory.",
            limit_name="max_memory_mb",
            configured_limit=limit,
            observed_value=round(estimate, 3),
        )
    return estimate
