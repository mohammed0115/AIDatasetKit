"""Gen II W7, G2-DL-02: the training runtime.

Oracles: the run's own sequence (a run stopped at the best epoch has exactly
the weights an early-stopped run restored), PyTorch's documented
``ReduceLROnPlateau`` arithmetic (rate x factor), ``clip_grad_norm_``'s returned
pre-clip norm, row counts of the internal split, and budgets that must stop a
run with a stated reason. Every test trains a tiny network for at most 60
epochs on one thread; the module skips where torch is not installed.
"""

from __future__ import annotations

import json
from importlib.util import find_spec

import numpy as np
import pytest
from aidatasetkit.core.exceptions import DeepResourceLimitError, LibraryResourceLimitError
from aidatasetkit.deep import (
    HISTORY_SCHEMA,
    TREE_BASELINE_ADVICE,
    TorchMLPClassifier,
    TorchMLPRegressor,
    estimate_megabytes,
)
from aidatasetkit.deep.settings import DEFAULTS, settings_from

pytestmark = [
    pytest.mark.deep,
    pytest.mark.skipif(find_spec("torch") is None, reason="needs the deep extra (torch)"),
]

SMALL = {"hidden_units": 8, "n_threads": 1}


def _noisy_regression(n: int = 160, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4))
    return x, x[:, 0] + rng.normal(scale=1.0, size=n)


def _classes(n: int = 160, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    y = (x[:, 0] + 0.8 * rng.normal(size=n) > 0).astype(int)
    return x, y


def test_early_stopping_restores_the_best_epoch() -> None:
    x, y = _noisy_regression()
    params = {"learning_rate": 0.05, "patience": 4, "max_epochs": 60, "random_state": 3, **SMALL}
    stopped = TorchMLPRegressor(**params).fit(x, y)
    history = stopped.history_
    assert history.stop_reason == "early_stopping"
    assert history.epochs_run == history.best_epoch + 4 < 60
    assert history.restored_best and history.monitored == "validation_loss"
    losses = history.validation_losses
    assert losses[history.best_epoch - 1] == min(losses) == history.best_loss
    # The same run cut at the best epoch holds exactly the weights that were restored.
    cut = TorchMLPRegressor(**{**params, "max_epochs": history.best_epoch}).fit(x, y)
    assert cut.history_.best_epoch == history.best_epoch
    for name, array in cut.state_dict_.items():
        assert np.array_equal(array, stopped.state_dict_[name]), name
    assert np.array_equal(cut.predict(x), stopped.predict(x))


def test_without_validation_rows_there_is_no_early_stopping() -> None:
    x, y = _noisy_regression()
    model = TorchMLPRegressor(validation_fraction=0.0, max_epochs=6, patience=1, **SMALL).fit(x, y)
    history = model.history_
    assert history.stop_reason == "max_epochs" and history.epochs_run == 6
    assert history.validation_rows == 0 and history.monitored == "training_loss"
    assert not history.restored_best and set(history.validation_losses) == {None}
    assert "validation_fraction=0" in " ".join(history.guidance.caveats)


def test_the_learning_rate_is_lowered_on_a_plateau_by_the_factor() -> None:
    x, y = _noisy_regression()
    model = TorchMLPRegressor(
        learning_rate=0.05, lr_patience=0, lr_factor=0.5, patience=30, max_epochs=25,
        random_state=1, **SMALL,
    ).fit(x, y)
    history = model.history_
    rates = [record.learning_rate for record in history.epochs]
    assert rates[0] == pytest.approx(0.05)
    assert history.learning_rate_reductions >= 1
    for before, after in zip(rates, rates[1:]):
        assert after == pytest.approx(before) or after == pytest.approx(before * 0.5)


def test_gradients_are_clipped_to_the_norm() -> None:
    x, y = _noisy_regression()
    clipped = TorchMLPRegressor(clip_grad_norm=1e-3, max_epochs=3, random_state=0, **SMALL).fit(x, y)
    free = TorchMLPRegressor(clip_grad_norm=None, max_epochs=3, random_state=0, **SMALL).fit(x, y)
    for record in clipped.history_.epochs:
        assert record.clipped_batches == record.batches and record.max_grad_norm > 1e-3
    assert all(record.clipped_batches == 0 for record in free.history_.epochs)
    assert clipped.history_.train_losses != free.history_.train_losses


def test_the_epoch_budget_stops_training() -> None:
    x, y = _classes()
    model = TorchMLPClassifier(max_epochs=3, patience=50, **SMALL).fit(x, y)
    assert model.history_.stop_reason == "max_epochs" and model.history_.epochs_run == 3


def test_the_time_budget_stops_training_after_the_first_epoch() -> None:
    x, y = _classes()
    model = TorchMLPClassifier(max_epochs=1000, max_seconds=1e-9, **SMALL).fit(x, y)
    history = model.history_
    assert history.stop_reason == "time_budget" and history.epochs_run == 1
    assert history.time_budget == 1e-9
    assert any("time budget" in caveat for caveat in history.guidance.caveats)


def test_the_memory_budget_refuses_before_training() -> None:
    x, y = _classes()
    settings = settings_from({**DEFAULTS, **SMALL})
    needed = estimate_megabytes(settings, 160, 3, 2)
    with pytest.raises(DeepResourceLimitError, match="max_memory_mb") as caught:
        TorchMLPClassifier(max_memory_mb=needed / 2, **SMALL).fit(x, y)
    error = caught.value
    assert isinstance(error, LibraryResourceLimitError) and error.code == "DEEP_RESOURCE_LIMIT"
    assert error.limit_name == "max_memory_mb" and error.observed_value > error.configured_limit


def test_the_estimate_grows_with_rows_and_width() -> None:
    settings = settings_from(DEFAULTS)
    wide = settings_from({**DEFAULTS, "hidden_units": 512})
    assert estimate_megabytes(settings, 10_000, 20, 2) > estimate_megabytes(settings, 100, 20, 2)
    assert estimate_megabytes(wide, 100, 20, 2) > estimate_megabytes(settings, 100, 20, 2)


def test_validation_rows_are_carved_from_the_rows_given_to_fit() -> None:
    x, y = _classes(150)
    model = TorchMLPClassifier(validation_fraction=0.2, max_epochs=2, **SMALL).fit(x, y)
    history = model.history_
    assert history.train_rows + history.validation_rows == 150
    assert history.validation_rows == 30
    assert history.validation_note is None  # stratified


def test_an_unstratifiable_split_is_reported() -> None:
    x, y = _classes(40)
    y[0] = 2  # a class with one row cannot be stratified
    model = TorchMLPClassifier(max_epochs=2, **SMALL).fit(x, y)
    assert "could not be stratified" in model.history_.validation_note


def test_the_history_is_json_with_schema_device_and_tree_advice() -> None:
    x, y = _classes()
    history = TorchMLPClassifier(max_epochs=4, **SMALL).fit(x, y).history_
    payload = json.loads(json.dumps(history.to_dict()))
    assert payload["schema"] == HISTORY_SCHEMA
    assert payload["device"] == "cpu" and payload["threads"] == 1
    assert payload["epochs_run"] == len(payload["epochs"]) == 4
    assert payload["torch_version"]
    assert history.guidance.next_steps[0] == TREE_BASELINE_ADVICE
    assert "4 epoch(s)" in history.guidance.summary


def test_a_diverging_run_is_refused_with_a_fix() -> None:
    from aidatasetkit.core.exceptions import DeepLearningError

    x, y = _noisy_regression()
    with pytest.raises(DeepLearningError, match="learning_rate"):
        TorchMLPRegressor(
            learning_rate=10.0, clip_grad_norm=None, scale_inputs=False, max_epochs=5, **SMALL
        ).fit(x * 1e12, y)
