"""scikit-learn-compatible tabular MLP estimators over PyTorch (G2-DL-01, D-105).

:class:`TorchMLPClassifier` and :class:`TorchMLPRegressor` are ordinary
scikit-learn estimators (``BaseEstimator`` with ``ClassifierMixin`` /
``RegressorMixin``): ``__init__`` stores parameters and nothing else, so
``get_params``/``set_params``/``sklearn.base.clone`` work, and ``fit`` /
``predict`` / ``predict_proba`` / ``score`` behave as scikit-learn's do. That is
what lets :func:`aidatasetkit.validation.cross_validate`,
:func:`aidatasetkit.optimization.tune`, :mod:`aidatasetkit.explain` and
:mod:`aidatasetkit.diagnostics` use them unchanged, either by registry name
(``"mlp_torch"``) or as an estimator object.

A fitted estimator keeps NumPy copies of the network weights
(``state_dict_``), the input scaler, the architecture and a plain history
record -- no torch object -- so it can be saved with
:func:`aidatasetkit.lifecycle.save_model` (skops), and the network is rebuilt
from the weights for each prediction. PyTorch is imported only inside ``fit``
and the prediction methods.

Reproducibility: the same data, parameters and ``random_state`` give identical
predictions on the same machine and PyTorch version, because initialisation,
dropout, the internal validation split and the mini-batch order are all drawn
from generators seeded by ``random_state`` and the CPU thread count is fixed
(``n_threads``). Across PyTorch versions or CPU instruction sets the numbers
may differ in the last digits.
"""

from __future__ import annotations

import os
from dataclasses import replace
from typing import Any, ClassVar

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from aidatasetkit.core.exceptions import DeepLearningError
from aidatasetkit.deep._backend import torch_session
from aidatasetkit.deep.checkpoint import checkpoint_path, fingerprint
from aidatasetkit.deep.data import PreparedData, prepare_data, require_memory
from aidatasetkit.deep.history import TrainingHistory, history_from_record
from aidatasetkit.deep.network import build_network, load_weights, weights_as_arrays
from aidatasetkit.deep.runtime import CheckpointPlan, train_network
from aidatasetkit.deep.settings import MLPSettings, settings_from

__all__ = ["TorchMLPClassifier", "TorchMLPRegressor"]

#: Rows per forward pass at prediction time, to bound memory.
_PREDICT_CHUNK = 8192


class _TorchMLPBase(BaseEstimator):
    """Parameters and the fit/predict machinery shared by both estimators.

    Args:
        hidden_units: Width of every hidden layer (1-4096). Default 64.
        n_layers: Number of hidden layers (1-8). Default 2.
        activation: ``"relu"`` (default), ``"tanh"`` or ``"gelu"``.
        dropout: Dropout probability after each hidden activation, in [0, 1).
            Default 0.
        learning_rate: AdamW learning rate. Default 1e-3.
        weight_decay: AdamW decoupled weight decay. Default 1e-4.
        batch_size: Rows per mini-batch. Default 64.
        max_epochs: Epoch budget. Default 200.
        validation_fraction: Share of the rows passed to ``fit`` held out
            internally for early stopping, in [0, 0.5). 0 turns early stopping
            off. Default 0.1.
        patience: Epochs without an improvement larger than ``min_delta`` of
            the validation loss before stopping. Default 10.
        min_delta: Smallest decrease that counts as an improvement. Default 1e-4.
        lr_patience: Epochs on a plateau before ``ReduceLROnPlateau`` lowers the
            learning rate. Default 5.
        lr_factor: Factor applied to the learning rate on a plateau, in (0, 1).
            Default 0.5.
        clip_grad_norm: Maximum gradient norm per step (``clip_grad_norm_``), or
            ``None`` for no clipping. Default 1.0.
        max_seconds: Wall-clock budget of one ``fit`` call, checked after each
            epoch (the first epoch always runs), or ``None``. Default ``None``.
        max_memory_mb: Refuse a fit whose memory estimate exceeds this many MiB,
            or ``None``. Default 1024.
        n_threads: CPU threads PyTorch may use while fitting and predicting.
            Default 1 (shared machines; also keeps results independent of the
            core count).
        scale_inputs: Standardise the inputs with statistics of the learning
            rows. Default ``True``.
        random_state: Seed of initialisation, dropout, the internal split and
            the mini-batch order; ``None`` draws one (recorded in ``history_``).
            Default 0.
    """

    #: Read by the validation engine to add the tree-baseline advice (D-105).
    model_family: ClassVar[str] = "neural_network"
    _classification: ClassVar[bool] = False

    def __init__(
        self, hidden_units: int = 64, n_layers: int = 2, activation: str = "relu",
        dropout: float = 0.0, learning_rate: float = 1e-3, weight_decay: float = 1e-4,
        batch_size: int = 64, max_epochs: int = 200, validation_fraction: float = 0.1,
        patience: int = 10, min_delta: float = 1e-4, lr_patience: int = 5,
        lr_factor: float = 0.5, clip_grad_norm: float | None = 1.0,
        max_seconds: float | None = None, max_memory_mb: float | None = 1024,
        n_threads: int = 1, scale_inputs: bool = True, random_state: int | None = 0,
    ) -> None:
        self.hidden_units = hidden_units
        self.n_layers = n_layers
        self.activation = activation
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.validation_fraction = validation_fraction
        self.patience = patience
        self.min_delta = min_delta
        self.lr_patience = lr_patience
        self.lr_factor = lr_factor
        self.clip_grad_norm = clip_grad_norm
        self.max_seconds = max_seconds
        self.max_memory_mb = max_memory_mb
        self.n_threads = n_threads
        self.scale_inputs = scale_inputs
        self.random_state = random_state

    # ------------------------------------------------------------------ #
    # fit
    # ------------------------------------------------------------------ #

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: Any = None,
        *,
        checkpoint_path: str | os.PathLike[str] | None = None,
        resume: bool = False,
        checkpoint_every: int = 1,
    ) -> Any:
        """Train on ``X``/``y``; early stopping uses rows carved from them.

        Args:
            X: Numeric features, dense, finite (2-D).
            y: Class labels (classifier) or numbers (regressor).
            sample_weight: Optional non-negative weight per row, applied to the
                training and validation losses.
            checkpoint_path: File to write a checkpoint to after every
                ``checkpoint_every`` epochs and when training stops.
            resume: Continue from the checkpoint at ``checkpoint_path``. It must
                have been written for the same rows and parameters (only the
                budgets may differ); the result equals an uninterrupted run.
            checkpoint_every: Epochs between checkpoints.

        Returns:
            ``self``, fitted.

        Raises:
            DeepLearningError: A parameter out of range, a single class, or a
                diverged optimisation.
            DeepResourceLimitError: The memory estimate exceeds ``max_memory_mb``.
            CheckpointError: An unusable checkpoint or path.
            MissingDependencyError: PyTorch is not installed.
        """
        from sklearn.utils.validation import validate_data

        settings = settings_from(self.get_params(deep=False))
        X, y = validate_data(
            self, X, y, dtype=np.float32, ensure_all_finite=True,
            y_numeric=not self._classification, reset=True,
        )
        target, n_outputs = self._encode_target(np.asarray(y))
        weights = _sample_weights(sample_weight, X.shape[0])
        plan = self._checkpoint_plan(settings, X, target, weights, checkpoint_path, resume,
                                     checkpoint_every)
        seed = _seed(settings)
        data = self._scale_target(prepare_data(
            X, target, weights, settings, self._classification, seed))
        require_memory(settings, int(X.shape[0]), int(X.shape[1]), n_outputs)
        with torch_session(settings.n_threads, seed) as torch:
            outcome = train_network(
                torch, settings, self._classification, data, n_outputs, seed, plan)
            self.state_dict_ = weights_as_arrays(outcome.network)
            version = str(torch.__version__)
        self.scaler_ = data.scaler
        self.architecture_ = _architecture(settings, int(X.shape[1]), n_outputs)
        self._history_record = {
            **outcome.record,
            "task": "classification" if self._classification else "regression",
            "validation_note": data.note,
            "device": "cpu",
            "threads": settings.n_threads,
            "torch_version": version,
            "seed": seed,
        }
        return self

    def _checkpoint_plan(
        self, settings: MLPSettings, X: np.ndarray, target: np.ndarray,
        weights: np.ndarray | None, path: Any, resume: bool, every: Any,
    ) -> CheckpointPlan:
        if isinstance(every, bool) or not isinstance(every, int) or every < 1:
            raise DeepLearningError(f"checkpoint_every={every!r} is not allowed: use an integer >= 1.")
        if not isinstance(resume, bool):
            raise DeepLearningError(f"resume={resume!r} is not allowed: use True or False.")
        if path is None:
            if resume:
                raise DeepLearningError("resume=True needs checkpoint_path= naming the checkpoint.")
            return CheckpointPlan(None)
        task = "classification" if self._classification else "regression"
        return CheckpointPlan(
            checkpoint_path(path), every=every, resume=resume,
            fingerprint=fingerprint(task, settings.fingerprint_items(), (X, target, weights)),
        )

    def _encode_target(self, y: np.ndarray) -> tuple[np.ndarray, int]:
        raise NotImplementedError

    def _scale_target(self, data: PreparedData) -> PreparedData:
        return data

    # ------------------------------------------------------------------ #
    # prediction
    # ------------------------------------------------------------------ #

    @property
    def history_(self) -> TrainingHistory:
        """What the last ``fit`` did, epoch by epoch, with guidance."""
        from sklearn.utils.validation import check_is_fitted

        check_is_fitted(self, "state_dict_")
        return history_from_record(self._history_record)

    def _outputs(self, X: Any) -> np.ndarray:
        """The network's raw outputs for ``X`` (logits or standardised values)."""
        from sklearn.utils.validation import check_is_fitted, validate_data

        check_is_fitted(self, "state_dict_")
        X = validate_data(self, X, dtype=np.float32, ensure_all_finite=True, reset=False)
        if self.scaler_ is not None:
            X = self.scaler_.transform(X).astype(np.float32)
        spec = self.architecture_
        settings = settings_from({**self.get_params(deep=False), **{
            key: spec[key] for key in ("hidden_units", "n_layers", "activation", "dropout")}})
        with torch_session(settings.n_threads, seed=0) as torch:
            network = build_network(torch, settings, spec["n_inputs"], spec["n_outputs"])
            load_weights(torch, network, self.state_dict_)
            network.eval()
            chunks = []
            with torch.no_grad():
                for start in range(0, X.shape[0], _PREDICT_CHUNK):
                    block = torch.from_numpy(np.ascontiguousarray(X[start:start + _PREDICT_CHUNK]))
                    chunks.append(network(block).numpy().astype(np.float64))
        if not chunks:
            return np.empty((0, spec["n_outputs"]), dtype=np.float64)
        return np.concatenate(chunks, axis=0)


class TorchMLPClassifier(ClassifierMixin, _TorchMLPBase):
    """A tabular multi-layer perceptron classifier on PyTorch (CPU).

    One output per class trained with cross-entropy; ``predict_proba`` is the
    softmax of the outputs and ``predict`` the most probable class. Labels may
    be any sortable values (``classes_`` keeps them in sorted order). See
    :class:`_TorchMLPBase` for every parameter.

    On tabular data, gradient-boosted trees usually match or beat an MLP:
    compare with ``cross_validate`` before choosing it (the guidance says so).
    """

    _classification: ClassVar[bool] = True

    def _encode_target(self, y: np.ndarray) -> tuple[np.ndarray, int]:
        classes, codes = np.unique(y, return_inverse=True)
        if len(classes) < 2:
            raise DeepLearningError(
                f"The target has a single class ({classes.tolist()!r}); a classifier needs "
                "at least two."
            )
        self.classes_ = classes
        return codes.astype(np.int64), int(len(classes))

    def predict_proba(self, X: Any) -> np.ndarray:
        """Class probabilities, one column per entry of ``classes_``."""
        logits = self._outputs(X)
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        return exp / exp.sum(axis=1, keepdims=True)

    def predict(self, X: Any) -> np.ndarray:
        """The most probable class of each row."""
        return self.classes_[np.argmax(self._outputs(X), axis=1)]


class TorchMLPRegressor(RegressorMixin, _TorchMLPBase):
    """A tabular multi-layer perceptron regressor on PyTorch (CPU).

    One output trained with mean squared error on the target standardised with
    the learning rows' mean and standard deviation (``target_mean_``,
    ``target_scale_``); predictions are mapped back to the target's units. See
    :class:`_TorchMLPBase` for every parameter.

    On tabular data, gradient-boosted trees usually match or beat an MLP:
    compare with ``cross_validate`` before choosing it (the guidance says so).
    """

    def _encode_target(self, y: np.ndarray) -> tuple[np.ndarray, int]:
        return y.astype(np.float32), 1

    def _scale_target(self, data: PreparedData) -> PreparedData:
        mean = float(np.mean(data.y_train))
        scale = float(np.std(data.y_train))
        scale = scale if scale > 0.0 else 1.0
        self.target_mean_ = mean
        self.target_scale_ = scale

        def standardise(values: np.ndarray) -> np.ndarray:
            return ((values - mean) / scale).astype(np.float32)

        return replace(
            data,
            y_train=standardise(data.y_train),
            y_val=None if data.y_val is None else standardise(data.y_val),
        )

    def predict(self, X: Any) -> np.ndarray:
        """The predicted value of each row, in the target's units."""
        return self._outputs(X)[:, 0] * self.target_scale_ + self.target_mean_


def _seed(settings: MLPSettings) -> int:
    if settings.random_state is not None:
        return settings.random_state
    return int(np.random.SeedSequence().generate_state(1)[0] % (2**31 - 1))


def _architecture(settings: MLPSettings, n_inputs: int, n_outputs: int) -> dict[str, Any]:
    return {
        "hidden_units": settings.hidden_units,
        "n_layers": settings.n_layers,
        "activation": settings.activation,
        "dropout": settings.dropout,
        "n_inputs": n_inputs,
        "n_outputs": n_outputs,
    }


def _sample_weights(sample_weight: Any, rows: int) -> np.ndarray | None:
    if sample_weight is None:
        return None
    weights = np.asarray(sample_weight, dtype=np.float64)
    if weights.shape != (rows,):
        raise DeepLearningError(
            f"sample_weight has shape {weights.shape}; it needs one weight per row ({rows},)."
        )
    if not np.all(np.isfinite(weights)) or np.any(weights < 0) or weights.sum() <= 0:
        raise DeepLearningError(
            "sample_weight must be finite and non-negative, with a positive total."
        )
    return weights.astype(np.float32)
