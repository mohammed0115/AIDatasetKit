"""Gen II W7, G2-DL-03: checkpoints and resume.

Oracle: an uninterrupted run with the same seed on the CPU. A run cut by the
epoch or time budget and resumed from its checkpoint must end with exactly the
same weights, losses, learning rates and predictions (dropout, plateau
reductions and the internal split included). Checkpoints are read with
``torch.load(weights_only=True)`` only, and a checkpoint written for other data
or parameters is refused.
"""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
from aidatasetkit.core.exceptions import CheckpointError, DeepLearningError
from aidatasetkit.deep import CHECKPOINT_FORMAT, TorchMLPClassifier, TorchMLPRegressor

pytestmark = [
    pytest.mark.deep,
    pytest.mark.skipif(find_spec("torch") is None, reason="needs the deep extra (torch)"),
]

PARAMS = {
    "hidden_units": 8, "dropout": 0.1, "learning_rate": 0.05, "lr_patience": 0,
    "patience": 100, "n_threads": 1, "random_state": 6,
}


def _data(n: int = 140, seed: int = 2) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    return x, (x[:, 0] - x[:, 1] + rng.normal(scale=0.7, size=n) > 0).astype(int)


def _same_run(a, b, x) -> None:
    assert a.history_.train_losses == b.history_.train_losses
    assert a.history_.validation_losses == b.history_.validation_losses
    assert [r.learning_rate for r in a.history_.epochs] == [r.learning_rate for r in b.history_.epochs]
    for name, array in a.state_dict_.items():
        assert np.array_equal(array, b.state_dict_[name]), name
    assert np.array_equal(a.predict_proba(x), b.predict_proba(x))


def test_resuming_equals_an_uninterrupted_run(tmp_path: Path) -> None:
    x, y = _data()
    whole = TorchMLPClassifier(max_epochs=14, **PARAMS).fit(x, y)
    assert whole.history_.learning_rate_reductions >= 1  # the schedule state matters here
    path = tmp_path / "run.pt"
    TorchMLPClassifier(max_epochs=6, **PARAMS).fit(x, y, checkpoint_path=path)
    resumed = TorchMLPClassifier(max_epochs=14, **PARAMS).fit(
        x, y, checkpoint_path=path, resume=True)
    assert resumed.history_.resumed_from_epoch == 6
    assert resumed.history_.epochs_run == 14
    _same_run(whole, resumed, x)


def test_resuming_after_a_time_budget_equals_an_uninterrupted_run(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(120, 3))
    y = x @ np.array([1.0, -2.0, 0.5]) + rng.normal(scale=0.3, size=120)
    regression = {**PARAMS, "dropout": 0.0}
    whole = TorchMLPRegressor(max_epochs=8, **regression).fit(x, y)
    path = tmp_path / "run.pt"
    cut = TorchMLPRegressor(max_epochs=8, max_seconds=1e-9, **regression).fit(
        x, y, checkpoint_path=path)
    assert cut.history_.stop_reason == "time_budget" and cut.history_.epochs_run == 1
    resumed = TorchMLPRegressor(max_epochs=8, **regression).fit(
        x, y, checkpoint_path=path, resume=True)
    assert resumed.history_.train_losses == whole.history_.train_losses
    assert np.array_equal(resumed.predict(x), whole.predict(x))


def test_checkpoints_are_read_with_weights_only(tmp_path: Path, monkeypatch) -> None:
    import torch

    x, y = _data(80)
    path = tmp_path / "run.pt"
    TorchMLPClassifier(max_epochs=2, **PARAMS).fit(x, y, checkpoint_path=path)
    calls: list[dict] = []
    original = torch.load

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "load", spy)
    TorchMLPClassifier(max_epochs=3, **PARAMS).fit(x, y, checkpoint_path=path, resume=True)
    assert calls and all(call.get("weights_only") is True for call in calls)
    state = original(path, weights_only=True)
    assert state["format"] == CHECKPOINT_FORMAT and state["epoch"] == 3


def test_other_data_or_parameters_are_refused(tmp_path: Path) -> None:
    x, y = _data(80)
    path = tmp_path / "run.pt"
    TorchMLPClassifier(max_epochs=2, **PARAMS).fit(x, y, checkpoint_path=path)
    with pytest.raises(CheckpointError, match="fingerprint"):
        TorchMLPClassifier(max_epochs=3, **PARAMS).fit(
            x + 1.0, y, checkpoint_path=path, resume=True)
    with pytest.raises(CheckpointError, match="fingerprint"):
        TorchMLPClassifier(max_epochs=3, **{**PARAMS, "hidden_units": 9}).fit(
            x, y, checkpoint_path=path, resume=True)
    # Budgets may change.
    TorchMLPClassifier(max_epochs=3, max_seconds=60, max_memory_mb=512, **PARAMS).fit(
        x, y, checkpoint_path=path, resume=True)


def test_a_file_that_is_not_a_checkpoint_is_refused(tmp_path: Path) -> None:
    import torch

    x, y = _data(60)
    junk = tmp_path / "junk.pt"
    junk.write_bytes(b"not a checkpoint")
    with pytest.raises(CheckpointError, match="weights_only"):
        TorchMLPClassifier(max_epochs=2, **PARAMS).fit(x, y, checkpoint_path=junk, resume=True)
    foreign = tmp_path / "foreign.pt"
    torch.save({"epoch": 1}, foreign)
    with pytest.raises(CheckpointError, match="not a checkpoint written by"):
        TorchMLPClassifier(max_epochs=2, **PARAMS).fit(x, y, checkpoint_path=foreign, resume=True)
    with pytest.raises(CheckpointError, match="No checkpoint"):
        TorchMLPClassifier(max_epochs=2, **PARAMS).fit(
            x, y, checkpoint_path=tmp_path / "absent.pt", resume=True)


def test_resume_needs_a_path_and_paths_are_checked(tmp_path: Path) -> None:
    x, y = _data(60)
    with pytest.raises(DeepLearningError, match="checkpoint_path"):
        TorchMLPClassifier(max_epochs=1, **PARAMS).fit(x, y, resume=True)
    with pytest.raises(CheckpointError, match="does not exist"):
        TorchMLPClassifier(max_epochs=1, **PARAMS).fit(
            x, y, checkpoint_path=tmp_path / "missing" / "run.pt")
    with pytest.raises(CheckpointError, match="directory"):
        TorchMLPClassifier(max_epochs=1, **PARAMS).fit(x, y, checkpoint_path=tmp_path)
    with pytest.raises(DeepLearningError, match="checkpoint_every"):
        TorchMLPClassifier(max_epochs=1, **PARAMS).fit(
            x, y, checkpoint_path=tmp_path / "run.pt", checkpoint_every=0)


def test_an_early_stopped_run_does_not_train_further_on_resume(tmp_path: Path) -> None:
    x, y = _data()
    params = {**PARAMS, "patience": 2, "learning_rate": 0.2}
    path = tmp_path / "run.pt"
    first = TorchMLPClassifier(max_epochs=80, **params).fit(x, y, checkpoint_path=path)
    assert first.history_.stop_reason == "early_stopping"
    again = TorchMLPClassifier(max_epochs=80, **params).fit(
        x, y, checkpoint_path=path, resume=True)
    assert again.history_.epochs_run == first.history_.epochs_run
    _same_run(first, again, x)


def test_writes_are_atomic_and_every_n_epochs(tmp_path: Path) -> None:
    import torch

    x, y = _data(60)
    path = tmp_path / "run.pt"
    TorchMLPClassifier(max_epochs=5, **PARAMS).fit(
        x, y, checkpoint_path=path, checkpoint_every=2)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run.pt"]
    assert torch.load(path, weights_only=True)["epoch"] == 5  # the stop is always written
