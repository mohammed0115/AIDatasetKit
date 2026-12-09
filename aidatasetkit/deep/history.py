"""What one training run did, epoch by epoch, with plain-language guidance.

A fitted estimator keeps its history as a plain record (lists, numbers and
strings only), so it can be saved with the fitted model; ``estimator.history_``
turns that record into a :class:`TrainingHistory`, a frozen result with
``to_dict()`` and a guidance block like every Gen II result.

The losses are the training objective -- cross-entropy for classification,
mean squared error on the standardised target for regression -- measured on
the training rows and on the internal validation rows carved from them. They
are not a held-out score.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from aidatasetkit.core.guidance import Guidance, build_guidance

__all__ = [
    "HISTORY_SCHEMA",
    "MIN_VALIDATION_ROWS",
    "STOP_REASONS",
    "TREE_BASELINE_ADVICE",
    "EpochRecord",
    "TrainingHistory",
    "history_from_record",
]

HISTORY_SCHEMA = "aidatasetkit.deep.training_history/1"

#: Why a run stopped.
STOP_REASONS: dict[str, str] = {
    "early_stopping": "early stopping (no improvement for `patience` epochs)",
    "max_epochs": "the epoch budget (max_epochs)",
    "time_budget": "the time budget (max_seconds)",
    "non_finite_loss": "a non-finite loss (the optimisation diverged)",
}

#: Fewer internal validation rows than this make the early-stopping decision
#: noisy. 30 is the usual rule of thumb for a stable mean; a prompt to look.
MIN_VALIDATION_ROWS = 30

#: The standing advice for every MLP result (owner principle, D-105).
TREE_BASELINE_ADVICE = (
    "On tabular data, gradient-boosted trees usually match or beat an MLP at a "
    "fraction of the cost: compare this model with the registry's tree models (for "
    "example model='hist_gradient_boosting') using cross_validate with the same "
    "strategy, n_splits and random_state before choosing it."
)


@dataclass(frozen=True, slots=True)
class EpochRecord:
    """One epoch: losses, learning rate, gradient clipping and duration."""

    epoch: int
    train_loss: float
    validation_loss: float | None
    learning_rate: float
    max_grad_norm: float | None
    clipped_batches: int
    batches: int
    seconds: float

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping."""
        return {
            "epoch": self.epoch,
            "train_loss": self.train_loss,
            "validation_loss": self.validation_loss,
            "learning_rate": self.learning_rate,
            "max_grad_norm": self.max_grad_norm,
            "clipped_batches": self.clipped_batches,
            "batches": self.batches,
            "seconds": self.seconds,
        }


@dataclass(frozen=True, slots=True)
class TrainingHistory:
    """The record of one fit of a tabular MLP.

    Attributes:
        task: ``"classification"`` or ``"regression"``.
        epochs: One :class:`EpochRecord` per epoch run, resumed epochs included.
        stop_reason: A key of :data:`STOP_REASONS`.
        monitored: ``"validation_loss"`` (early stopping on the internal
            validation rows) or ``"training_loss"`` (no validation rows).
        best_epoch: The epoch with the lowest monitored loss.
        best_loss: That loss.
        restored_best: Whether the fitted weights are those of ``best_epoch``
            (true whenever internal validation was used).
        max_epochs: The epoch budget of the last call to ``fit``.
        train_rows: Rows the network learned from.
        validation_rows: Rows held out from them for early stopping (0: none).
        validation_note: Why validation was off or not stratified, if so.
        device: Always ``"cpu"`` in Generation II.
        threads: CPU threads used.
        torch_version: The installed PyTorch.
        seed: The random seed actually used.
        resumed_from_epoch: The checkpoint epoch the run resumed from, if any.
        seconds: Wall-clock seconds of the last call to ``fit``.
        time_budget: ``max_seconds``, if set.
        learning_rate_reductions: How often the plateau schedule lowered the rate.
        guidance: Summary, caveats and next steps.
    """

    task: str
    epochs: tuple[EpochRecord, ...]
    stop_reason: str
    monitored: str
    best_epoch: int
    best_loss: float | None
    restored_best: bool
    max_epochs: int
    train_rows: int
    validation_rows: int
    validation_note: str | None
    device: str
    threads: int
    torch_version: str
    seed: int
    resumed_from_epoch: int | None
    seconds: float
    time_budget: float | None
    learning_rate_reductions: int
    guidance: Guidance

    @property
    def epochs_run(self) -> int:
        """How many epochs were run in total."""
        return len(self.epochs)

    @property
    def train_losses(self) -> tuple[float, ...]:
        """The training loss of every epoch."""
        return tuple(record.train_loss for record in self.epochs)

    @property
    def validation_losses(self) -> tuple[float | None, ...]:
        """The internal validation loss of every epoch (``None`` without validation)."""
        return tuple(record.validation_loss for record in self.epochs)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe mapping with ``schema``."""
        return {
            "schema": HISTORY_SCHEMA,
            "task": self.task,
            "epochs": [record.to_dict() for record in self.epochs],
            "epochs_run": self.epochs_run,
            "stop_reason": self.stop_reason,
            "monitored": self.monitored,
            "best_epoch": self.best_epoch,
            "best_loss": self.best_loss,
            "restored_best": self.restored_best,
            "max_epochs": self.max_epochs,
            "train_rows": self.train_rows,
            "validation_rows": self.validation_rows,
            "validation_note": self.validation_note,
            "device": self.device,
            "threads": self.threads,
            "torch_version": self.torch_version,
            "seed": self.seed,
            "resumed_from_epoch": self.resumed_from_epoch,
            "seconds": self.seconds,
            "time_budget": self.time_budget,
            "learning_rate_reductions": self.learning_rate_reductions,
            "guidance": self.guidance.to_dict(),
        }


def history_from_record(record: Mapping[str, Any]) -> TrainingHistory:
    """Build the result, guidance included, from a fitted estimator's plain record."""
    epochs = tuple(EpochRecord(**dict(item)) for item in record["epochs"])
    rates = [item.learning_rate for item in epochs]
    reductions = sum(1 for before, after in zip(rates, rates[1:]) if after < before)
    fields = {key: record[key] for key in _RECORD_FIELDS}
    draft = TrainingHistory(
        epochs=epochs, learning_rate_reductions=reductions,
        guidance=Guidance(summary=""), **fields,
    )
    return TrainingHistory(
        epochs=epochs, learning_rate_reductions=reductions,
        guidance=_guidance(draft), **fields,
    )


_RECORD_FIELDS = (
    "task", "stop_reason", "monitored", "best_epoch", "best_loss", "restored_best",
    "max_epochs", "train_rows", "validation_rows", "validation_note", "device",
    "threads", "torch_version", "seed", "resumed_from_epoch", "seconds", "time_budget",
)


def _guidance(history: TrainingHistory) -> Guidance:
    loss_name = "validation loss" if history.monitored == "validation_loss" else "training loss"
    kept = (
        f"the weights of epoch {history.best_epoch} were restored"
        if history.restored_best
        else "the weights of the last epoch are kept"
    )
    best = "n/a" if history.best_loss is None else f"{history.best_loss:.4g}"
    summary = (
        f"The MLP trained for {history.epochs_run} epoch(s) on {history.train_rows} rows "
        f"({history.threads} CPU thread(s)) and stopped at "
        f"{STOP_REASONS[history.stop_reason]}. The best {loss_name} was {best} at "
        f"epoch {history.best_epoch}; {kept}."
    )
    caveats = (
        _budget_caveat(history),
        _still_improving_caveat(history),
        history.validation_note,
        _small_validation_caveat(history),
        _overfitting_caveat(history),
        _divergence_caveat(history),
        (
            "These losses are the training objective on rows carved from the training "
            "data, not a held-out score; estimate performance with cross_validate or "
            "on a holdout."
        ),
    )
    steps = [TREE_BASELINE_ADVICE]
    if history.stop_reason in ("time_budget", "max_epochs") and _still_improving(history):
        steps.append(
            "Training stopped on a budget while still improving: fit again with "
            "checkpoint_path= and resume=True and a larger max_epochs or max_seconds "
            "to continue from where it stopped."
        )
    if history.stop_reason == "non_finite_loss":
        steps.append("Lower learning_rate (for example by 10x) and keep clip_grad_norm set.")
    if _overfitting_caveat(history):
        steps.append("Add dropout or weight_decay, or use fewer hidden_units, and compare again.")
    return build_guidance(summary, caveats, steps)


def _still_improving(history: TrainingHistory) -> bool:
    return history.best_epoch == history.epochs_run and history.epochs_run > 1


def _budget_caveat(history: TrainingHistory) -> str | None:
    if history.stop_reason != "time_budget":
        return None
    return (
        f"Training stopped at the time budget (max_seconds={history.time_budget}) after "
        f"{history.epochs_run} epoch(s), before early stopping decided; the network may "
        "be undertrained."
    )


def _still_improving_caveat(history: TrainingHistory) -> str | None:
    if history.stop_reason != "max_epochs" or not _still_improving(history):
        return None
    return (
        f"The monitored loss was still falling at the last epoch ({history.epochs_run}); "
        "more epochs may help."
    )


def _small_validation_caveat(history: TrainingHistory) -> str | None:
    rows = history.validation_rows
    if rows == 0 or rows >= MIN_VALIDATION_ROWS:
        return None
    return (
        f"Early stopping was decided on only {rows} internal validation rows (fewer than "
        f"{MIN_VALIDATION_ROWS}); the chosen epoch is noisy."
    )


def _overfitting_caveat(history: TrainingHistory) -> str | None:
    if history.monitored != "validation_loss" or not history.epochs:
        return None
    record = history.epochs[history.best_epoch - 1]
    if record.validation_loss is None or record.train_loss <= 0.0:
        return None
    if record.validation_loss <= 2.0 * record.train_loss:
        return None
    return (
        f"At the best epoch the validation loss ({record.validation_loss:.4g}) is more than "
        f"twice the training loss ({record.train_loss:.4g}): the network may be overfitting."
    )


def _divergence_caveat(history: TrainingHistory) -> str | None:
    if history.stop_reason != "non_finite_loss":
        return None
    return (
        "The loss became non-finite (the optimisation diverged); the weights of the best "
        f"finite epoch ({history.best_epoch}) were kept."
    )
