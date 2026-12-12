"""The training runtime: mini-batches, validation, early stopping, schedule, budgets.

Every numerical step is PyTorch: ``torch.optim.AdamW``,
``torch.optim.lr_scheduler.ReduceLROnPlateau``,
``torch.nn.utils.clip_grad_norm_``, ``torch.nn.functional.cross_entropy`` /
squared error, ``torch.randperm`` with a seeded ``torch.Generator`` for the
mini-batch order. This module only orders the calls and decides when to stop
(D-105):

1. each epoch shuffles the learning rows, takes one optimiser step per
   mini-batch (gradients clipped to ``clip_grad_norm``) and records the mean
   training loss, the learning rate and the largest gradient norm;
2. with internal validation rows, it scores them in ``eval`` mode; the
   monitored loss is the validation loss, else the training loss;
3. a monitored loss lower than the best by more than ``min_delta`` becomes the
   best epoch and its weights are copied; ``patience`` epochs without such an
   improvement stop the run (early stopping);
4. the scheduler lowers the learning rate on a plateau of the monitored loss;
5. ``max_epochs`` and ``max_seconds`` stop the run after the epoch in which
   they are reached (the first epoch always runs); a non-finite loss stops it;
6. on stopping with validation rows, the best epoch's weights are restored.

A checkpoint is written after every ``checkpoint_every`` epochs and at the
stop, holding everything step 1-5 depend on, so a resumed run continues the
same sequence of random draws and updates as an uninterrupted one.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from aidatasetkit.core.exceptions import DeepLearningError
from aidatasetkit.deep.checkpoint import read_checkpoint, write_checkpoint
from aidatasetkit.deep.data import PreparedData
from aidatasetkit.deep.network import build_network
from aidatasetkit.deep.settings import MLPSettings

__all__ = ["CheckpointPlan", "RunOutcome", "train_network"]


@dataclass(frozen=True, slots=True)
class CheckpointPlan:
    """Where to write checkpoints, how often, and whether to resume first."""

    path: Path | None
    every: int = 1
    resume: bool = False
    fingerprint: str = ""


@dataclass
class _LoopState:
    epoch: int = 0
    best_loss: float = math.inf
    best_epoch: int = 0
    best_weights: dict[str, Any] | None = None
    wait: int = 0
    stop_reason: str | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    resumed_from: int | None = None


@dataclass(frozen=True, slots=True)
class RunOutcome:
    """The trained network and the plain record of the run."""

    network: Any
    record: dict[str, Any]


class _Loop:
    """One fit: the objects every epoch needs, built once."""

    def __init__(
        self, torch: ModuleType, settings: MLPSettings, classification: bool,
        data: PreparedData, n_outputs: int, seed: int, network: Any = None,
    ) -> None:
        self.torch = torch
        self.settings = settings
        self.classification = classification
        self.network = (
            network if network is not None
            else build_network(torch, settings, data.x_train.shape[1], n_outputs)
        )
        self.optimizer = torch.optim.AdamW(
            self.network.parameters(), lr=settings.learning_rate,
            weight_decay=settings.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=settings.lr_factor, patience=settings.lr_patience,
        )
        self.shuffle = torch.Generator().manual_seed(int(seed))
        target_type = torch.int64 if classification else torch.float32
        self.x = torch.from_numpy(data.x_train)
        self.y = torch.from_numpy(np.ascontiguousarray(data.y_train)).to(target_type)
        self.w = _tensor(torch, data.w_train)
        self.x_val = _tensor(torch, data.x_val)
        self.y_val = None if data.y_val is None else torch.from_numpy(
            np.ascontiguousarray(data.y_val)).to(target_type)
        self.w_val = _tensor(torch, data.w_val)

    def _loss(self, inputs: Any, targets: Any, weights: Any) -> Any:
        output = self.network(inputs)
        if self.classification:
            per_row = self.torch.nn.functional.cross_entropy(output, targets, reduction="none")
        else:
            per_row = (output.squeeze(1) - targets) ** 2
        if weights is None:
            return per_row.mean(), float(per_row.shape[0])
        return (per_row * weights).sum() / weights.sum(), float(weights.sum())

    def epoch(self, number: int) -> dict[str, Any]:
        """Run one epoch and return its record (validation loss included)."""
        torch, settings = self.torch, self.settings
        started = time.perf_counter()
        learning_rate = float(self.optimizer.param_groups[0]["lr"])
        self.network.train()
        order = torch.randperm(self.x.shape[0], generator=self.shuffle)
        total = weight_total = 0.0
        largest = 0.0
        clipped = batches = 0
        limit = settings.clip_grad_norm if settings.clip_grad_norm is not None else math.inf
        for start in range(0, int(self.x.shape[0]), settings.batch_size):
            rows = order[start:start + settings.batch_size]
            self.optimizer.zero_grad(set_to_none=True)
            loss, weight = self._loss(
                self.x[rows], self.y[rows], None if self.w is None else self.w[rows]
            )
            loss.backward()
            norm = float(torch.nn.utils.clip_grad_norm_(self.network.parameters(), limit))
            largest = max(largest, norm)
            clipped += int(norm > limit)
            self.optimizer.step()
            total += float(loss.detach()) * weight
            weight_total += weight
            batches += 1
        return {
            "epoch": number,
            "train_loss": total / weight_total,
            "validation_loss": self.validation_loss(),
            "learning_rate": learning_rate,
            "max_grad_norm": largest,
            "clipped_batches": clipped,
            "batches": batches,
            "seconds": time.perf_counter() - started,
        }

    def validation_loss(self) -> float | None:
        """The weighted mean loss on the internal validation rows, in eval mode."""
        if self.x_val is None:
            return None
        self.network.eval()
        with self.torch.no_grad():
            loss, _ = self._loss(self.x_val, self.y_val, self.w_val)
        return float(loss)

    def snapshot(self, state: _LoopState, fingerprint: str) -> dict[str, Any]:
        """Everything a resumed run needs, as tensors and plain containers."""
        return {
            "fingerprint": fingerprint,
            "epoch": state.epoch,
            "network": self.network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "torch_rng": self.torch.get_rng_state(),
            "shuffle_rng": self.shuffle.get_state(),
            "best_weights": state.best_weights,
            "best_loss": state.best_loss,
            "best_epoch": state.best_epoch,
            "wait": state.wait,
            "stop_reason": state.stop_reason,
            "history": state.history,
        }

    def restore(self, saved: dict[str, Any]) -> _LoopState:
        """Load a checkpoint written by :meth:`snapshot` into this loop."""
        self.network.load_state_dict(saved["network"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.scheduler.load_state_dict(saved["scheduler"])
        self.torch.set_rng_state(saved["torch_rng"])
        self.shuffle.set_state(saved["shuffle_rng"])
        return _LoopState(
            epoch=int(saved["epoch"]), best_loss=float(saved["best_loss"]),
            best_epoch=int(saved["best_epoch"]), best_weights=saved["best_weights"],
            wait=int(saved["wait"]), stop_reason=saved["stop_reason"],
            history=[dict(item) for item in saved["history"]], resumed_from=int(saved["epoch"]),
        )


def _tensor(torch: ModuleType, array: np.ndarray | None) -> Any:
    return None if array is None else torch.from_numpy(np.ascontiguousarray(array))


def _update_best(loop: _Loop, state: _LoopState, record: dict[str, Any]) -> None:
    monitored = record["validation_loss"]
    if monitored is None:
        monitored = record["train_loss"]
    if not (math.isfinite(record["train_loss"]) and math.isfinite(monitored)):
        state.stop_reason = "non_finite_loss"
        return
    if monitored < state.best_loss - loop.settings.min_delta or state.best_epoch == 0:
        state.best_loss = float(monitored)
        state.best_epoch = int(record["epoch"])
        state.wait = 0
        if loop.x_val is not None:
            state.best_weights = {
                name: tensor.detach().clone() for name, tensor in loop.network.state_dict().items()
            }
    else:
        state.wait += 1
    loop.scheduler.step(float(monitored))


def _stop_reason(loop: _Loop, state: _LoopState, started: float) -> str | None:
    settings = loop.settings
    if state.stop_reason is not None:
        return state.stop_reason
    if loop.x_val is not None and state.wait >= settings.patience:
        return "early_stopping"
    if state.epoch >= settings.max_epochs:
        return "max_epochs"
    if settings.max_seconds is not None and time.perf_counter() - started >= settings.max_seconds:
        return "time_budget"
    return None


def train_network(
    torch: ModuleType,
    settings: MLPSettings,
    classification: bool,
    data: PreparedData,
    n_outputs: int,
    seed: int,
    checkpoint: CheckpointPlan,
    network: Any = None,
) -> RunOutcome:
    """Train one network under the settings' budgets; see the module docstring.

    Must run inside :func:`aidatasetkit.deep._backend.torch_session` seeded with
    ``seed``, so initialisation and dropout draw from a seeded generator.

    ``network`` replaces the MLP of :func:`build_network` with a module built by
    the caller inside the same session (the W13 autoencoder, D-151). A
    regression target with several columns is trained on the mean squared error
    over every column.

    Raises:
        DeepLearningError: If the very first epoch already has a non-finite loss.
        CheckpointError: If resuming from an unusable checkpoint, or a write fails.
    """
    started = time.perf_counter()
    loop = _Loop(torch, settings, classification, data, n_outputs, seed, network)
    state = _LoopState()
    reason: str | None = None
    if checkpoint.resume and checkpoint.path is not None:
        state = loop.restore(read_checkpoint(torch, checkpoint.path, checkpoint.fingerprint))
        # A budget stop may continue under a larger budget; early stopping and a
        # diverged loss are final.
        if state.stop_reason == "non_finite_loss":
            reason = state.stop_reason
        elif loop.x_val is not None and state.wait >= settings.patience:
            reason = "early_stopping"
        state.stop_reason = reason
    while reason is None and state.epoch < settings.max_epochs:
        record = loop.epoch(state.epoch + 1)
        state.history.append(record)
        state.epoch += 1
        _update_best(loop, state, record)
        reason = _stop_reason(loop, state, started)
        state.stop_reason = reason
        due = reason is not None or state.epoch % checkpoint.every == 0
        if checkpoint.path is not None and due:
            write_checkpoint(torch, checkpoint.path, loop.snapshot(state, checkpoint.fingerprint))
    reason = reason or "max_epochs"
    return RunOutcome(loop.network, _finish(loop, state, reason, started))


def _finish(loop: _Loop, state: _LoopState, reason: str, started: float) -> dict[str, Any]:
    if state.best_epoch == 0:
        raise DeepLearningError(
            "The loss was not finite from the first epoch: the optimisation diverged. "
            "Lower learning_rate, keep clip_grad_norm set, and check the inputs for "
            "extreme values (scale_inputs=True standardises them)."
        )
    restored = loop.x_val is not None and state.best_weights is not None
    if restored:
        loop.network.load_state_dict(state.best_weights)
    elif reason == "non_finite_loss":
        raise DeepLearningError(
            "The loss became non-finite and there are no validation-epoch weights to "
            "fall back to. Lower learning_rate and keep clip_grad_norm set."
        )
    loop.network.eval()
    return {
        "epochs": [dict(item) for item in state.history],
        "stop_reason": reason,
        "monitored": "validation_loss" if loop.x_val is not None else "training_loss",
        "best_epoch": state.best_epoch,
        "best_loss": None if not math.isfinite(state.best_loss) else state.best_loss,
        "restored_best": restored,
        "max_epochs": loop.settings.max_epochs,
        "train_rows": int(loop.x.shape[0]),
        "validation_rows": 0 if loop.x_val is None else int(loop.x_val.shape[0]),
        "resumed_from_epoch": state.resumed_from,
        "seconds": time.perf_counter() - started,
        "time_budget": loop.settings.max_seconds,
    }
