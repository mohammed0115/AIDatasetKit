"""A tabular autoencoder on PyTorch: anomaly scores and an embedding (Gen II W13, D-151).

``input -> Linear(hidden) -> act -> Linear(encoding_dim)`` is the encoder and
``-> act -> Linear(hidden) -> act -> Linear(input)`` the decoder. It is trained
to reproduce its standardised input with the W7 runtime
(:func:`aidatasetkit.deep.runtime.train_network`): the same seeded session,
AdamW, ``ReduceLROnPlateau``, gradient clipping, early stopping on an internal
validation share of the rows, budgets, and resumable checkpoints.

* ``score_samples(X)``: mean squared reconstruction error per row, in
  standard deviations squared. A row unlike the training rows reconstructs
  badly, so a higher score is more anomalous.
* ``reconstruction_errors(X)``: the same error per feature, which says *which*
  columns a row fails to reproduce.
* ``transform(X)``: the ``encoding_dim``-wide code, an embedding.

It learns what is *typical* of the rows it is given. Rows that are anomalous
but frequent, or anomalies in the training rows themselves, shift what typical
means; that is the honest limit of reconstruction error as a detector.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator

from aidatasetkit.core.exceptions import DeepLearningError
from aidatasetkit.deep._backend import torch_session
from aidatasetkit.deep.checkpoint import checkpoint_path, fingerprint
from aidatasetkit.deep.data import prepare_data
from aidatasetkit.deep.history import TrainingHistory, history_from_record
from aidatasetkit.deep.network import load_weights, weights_as_arrays
from aidatasetkit.deep.runtime import CheckpointPlan, train_network
from aidatasetkit.deep.settings import ACTIVATIONS, settings_from

__all__ = ["TorchAutoencoder"]

_CHUNK = 8192


def _network(torch: Any, n_inputs: int, hidden: int, code: int, activation: str) -> Any:
    nn = torch.nn
    act = getattr(nn, ACTIVATIONS[activation])
    return nn.Sequential(
        nn.Linear(n_inputs, hidden), act(), nn.Linear(hidden, code),
        act(), nn.Linear(code, hidden), act(), nn.Linear(hidden, n_inputs),
    )


#: Modules of the encoder: the first three of the sequence.
_ENCODER_DEPTH = 3


class TorchAutoencoder(BaseEstimator):
    """Autoencoder for anomaly scores (reconstruction error) and embeddings.

    Args:
        hidden_units: Width of the two hidden layers (1-4096). Default 32.
        encoding_dim: Width of the code (the embedding). Default 4.
        activation: ``"relu"`` (default), ``"tanh"`` or ``"gelu"``.
        learning_rate, weight_decay, batch_size, max_epochs,
        validation_fraction, patience, min_delta, max_seconds, n_threads,
        random_state: As for :class:`~aidatasetkit.deep.TorchMLPRegressor`.
    """

    def __init__(
        self, hidden_units: int = 32, encoding_dim: int = 4, activation: str = "relu",
        learning_rate: float = 1e-3, weight_decay: float = 1e-5, batch_size: int = 64,
        max_epochs: int = 100, validation_fraction: float = 0.1, patience: int = 10,
        min_delta: float = 1e-4, max_seconds: float | None = None, n_threads: int = 1,
        random_state: int | None = 0,
    ) -> None:
        self.hidden_units = hidden_units
        self.encoding_dim = encoding_dim
        self.activation = activation
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.validation_fraction = validation_fraction
        self.patience = patience
        self.min_delta = min_delta
        self.max_seconds = max_seconds
        self.n_threads = n_threads
        self.random_state = random_state

    def _settings(self) -> Any:
        return settings_from({
            "hidden_units": self.hidden_units, "n_layers": 1, "activation": self.activation,
            "dropout": 0.0, "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay, "batch_size": self.batch_size,
            "max_epochs": self.max_epochs, "validation_fraction": self.validation_fraction,
            "patience": self.patience, "min_delta": self.min_delta, "lr_patience": 5,
            "lr_factor": 0.5, "clip_grad_norm": 1.0, "max_seconds": self.max_seconds,
            "max_memory_mb": None, "n_threads": self.n_threads, "scale_inputs": False,
            "random_state": self.random_state,
        })

    def fit(
        self, X: Any, y: Any = None, *, checkpoint_path: str | os.PathLike[str] | None = None,
        resume: bool = False, checkpoint_every: int = 1,
    ) -> TorchAutoencoder:
        """Train to reproduce ``X``; ``y`` is ignored.

        Raises:
            DeepLearningError: A parameter out of range or a diverged optimisation.
            MissingDependencyError: PyTorch is not installed.
        """
        from sklearn.preprocessing import StandardScaler
        from sklearn.utils.validation import validate_data

        if (isinstance(self.encoding_dim, bool) or not isinstance(self.encoding_dim, int)
                or self.encoding_dim < 1):
            raise DeepLearningError(
                f"encoding_dim={self.encoding_dim!r} is not allowed: use an integer >= 1.")
        settings = self._settings()
        X = validate_data(self, X, dtype=np.float32, ensure_all_finite=True, reset=True)
        scaler = StandardScaler().fit(X)
        scaled = scaler.transform(X).astype(np.float32)
        seed = settings.random_state if settings.random_state is not None else int(
            np.random.SeedSequence().generate_state(1)[0] % (2**31 - 1))
        plan = self._plan(settings, scaled, checkpoint_path, resume, checkpoint_every)
        data = prepare_data(scaled, scaled, None, settings, False, seed)
        width = int(X.shape[1])
        with torch_session(settings.n_threads, seed) as torch:
            network = _network(torch, width, settings.hidden_units, self.encoding_dim,
                               settings.activation)
            outcome = train_network(torch, settings, False, data, width, seed, plan,
                                    network=network)
            self.state_dict_ = weights_as_arrays(outcome.network)
            version = str(torch.__version__)
        self.scaler_ = scaler
        self._history_record = {
            **outcome.record, "task": "autoencoder", "validation_note": data.note,
            "device": "cpu", "threads": settings.n_threads, "torch_version": version,
            "seed": seed,
        }
        return self

    def _plan(self, settings: Any, X: np.ndarray, path: Any, resume: bool,
              every: Any) -> CheckpointPlan:
        if isinstance(every, bool) or not isinstance(every, int) or every < 1:
            raise DeepLearningError(f"checkpoint_every={every!r} is not allowed: use an integer >= 1.")
        if path is None:
            if resume:
                raise DeepLearningError("resume=True needs checkpoint_path= naming the checkpoint.")
            return CheckpointPlan(None)
        items = {**settings.fingerprint_items(), "encoding_dim": self.encoding_dim}
        return CheckpointPlan(checkpoint_path(path), every=every, resume=resume,
                              fingerprint=fingerprint("autoencoder", items, (X,)))

    @property
    def history_(self) -> TrainingHistory:
        """What the last ``fit`` did, epoch by epoch."""
        from sklearn.utils.validation import check_is_fitted

        check_is_fitted(self, "state_dict_")
        return history_from_record(self._history_record)

    def _run(self, X: Any, encoder_only: bool) -> tuple[np.ndarray, np.ndarray]:
        from sklearn.utils.validation import check_is_fitted, validate_data

        check_is_fitted(self, "state_dict_")
        X = validate_data(self, X, dtype=np.float32, ensure_all_finite=True, reset=False)
        scaled = self.scaler_.transform(X).astype(np.float32)
        width = int(scaled.shape[1])
        with torch_session(int(self.n_threads), seed=0) as torch:
            network = _network(torch, width, int(self.hidden_units), int(self.encoding_dim),
                               str(self.activation))
            load_weights(torch, network, self.state_dict_)
            network.eval()
            model = network[:_ENCODER_DEPTH] if encoder_only else network
            chunks = []
            with torch.no_grad():
                for start in range(0, scaled.shape[0], _CHUNK):
                    block = torch.from_numpy(np.ascontiguousarray(scaled[start:start + _CHUNK]))
                    chunks.append(model(block).numpy().astype(np.float64))
        out = width if not encoder_only else int(self.encoding_dim)
        result = np.concatenate(chunks, axis=0) if chunks else np.empty((0, out))
        return scaled.astype(np.float64), result

    def transform(self, X: Any) -> np.ndarray:
        """The code of each row: an ``encoding_dim``-wide embedding."""
        return self._run(X, encoder_only=True)[1]

    def reconstruction_errors(self, X: Any) -> np.ndarray:
        """Squared reconstruction error per row and feature (standardised units)."""
        scaled, rebuilt = self._run(X, encoder_only=False)
        return (scaled - rebuilt) ** 2

    def score_samples(self, X: Any) -> np.ndarray:
        """Mean squared reconstruction error per row: higher is more anomalous."""
        return self.reconstruction_errors(X).mean(axis=1)
