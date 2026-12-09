"""Scenario I (GEN2_EXECUTION_PLAN §3) and G2-DL-04: a tabular MLP on a weak machine.

One CPU thread, a few hundred rows, budgets on epochs and seconds, the device
reported -- and the MLP used **unchanged** by the Gen II engines through the
scikit-learn contract: ``cross_validate`` by registry name and as an estimator
object (each fold's network learns only from that fold's training rows),
``tune`` with the default MLP space, ``permutation_importance`` and
``calibration_report`` on held-out rows, and ``save_model``/``load_model``
(skops; NumPy weights, no torch object, no checkpoint). Every result carries
the advice to compare with the registry's gradient-boosted trees.

The training steps skip where torch is not installed; the import-time checks
run everywhere.
"""

from __future__ import annotations

import json
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

needs_torch = pytest.mark.skipif(find_spec("torch") is None, reason="needs the deep extra (torch)")

FAST = {"hidden_units": 16, "max_epochs": 30, "learning_rate": 0.01, "n_threads": 1}


def _churn(n: int = 240, seed: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "tenure": rng.uniform(0, 60, n),
        "charges": rng.uniform(20, 120, n),
        "noise": rng.normal(size=n),
        "plan": rng.choice(["basic", "plus", "pro"], n),
    })
    logit = 2.5 - 0.12 * frame["tenure"] + 0.02 * frame["charges"]
    frame["churn"] = np.where(rng.uniform(size=n) < 1 / (1 + np.exp(-logit)), "yes", "no")
    return frame


@pytest.mark.deep
@needs_torch
class TestTheEnginesUseTheMLPUnchanged:
    def test_cross_validate_by_name_trains_each_fold_on_its_training_rows(self) -> None:
        from aidatasetkit.deep import TorchMLPClassifier
        from aidatasetkit.validation import cross_validate

        frame = _churn()
        result = cross_validate(frame, target="churn", model="mlp_torch", n_splits=3,
                                strategy="stratified", model_params=FAST)
        assert result.model_name == "mlp_torch_classifier" and not result.external_model
        for fold in result.folds:
            estimator = fold.training.estimator
            assert isinstance(estimator, TorchMLPClassifier)
            history = estimator.history_
            rows = len(fold.assignment.train_positions)
            assert history.train_rows + history.validation_rows == rows
        assert len({id(f.training.estimator) for f in result.folds}) == len(result.folds)
        assert any("hist_gradient_boosting" in step for step in result.guidance.next_steps)
        json.dumps(result.to_dict())

    def test_cross_validate_takes_an_estimator_object_and_never_fits_it(self) -> None:
        from aidatasetkit.deep import TorchMLPClassifier
        from aidatasetkit.validation import cross_validate

        frame = _churn()
        mine = TorchMLPClassifier(**FAST, random_state=42)
        result = cross_validate(frame, target="churn", model=mine, n_splits=3,
                                strategy="stratified")
        assert result.external_model and not hasattr(mine, "state_dict_")
        named = cross_validate(frame, target="churn", model="mlp_torch", n_splits=3,
                               strategy="stratified", model_params=FAST)
        # Same folds, the configuration's seed (42) on both, the same dense scaled
        # preprocessing: the object path and the registry path give the same scores.
        assert result.summaries[0].values == named.summaries[0].values

    def test_a_regression_mlp_is_compared_against_the_baseline(self) -> None:
        from aidatasetkit.validation import cross_validate

        rng = np.random.default_rng(0)
        frame = pd.DataFrame(rng.normal(size=(200, 3)), columns=["a", "b", "c"])
        frame["y"] = 2.0 * frame["a"] - frame["b"] + rng.normal(scale=0.1, size=200)
        result = cross_validate(frame, target="y", model="mlp_torch", n_splits=3,
                                strategy="kfold", model_params=FAST)
        rmse = result.summary_for("rmse")
        assert rmse.improvement is not None and rmse.improvement > 0

    def test_tune_searches_the_default_mlp_space(self) -> None:
        from aidatasetkit.optimization import Budget, default_space, tune

        frame = _churn(180)
        result = tune(frame, target="churn", model="mlp_torch", method="random",
                      budget=Budget(max_trials=3), n_splits=2,
                      fixed_params={"max_epochs": 10, "n_threads": 1},
                      compare_to_defaults=False)
        assert result.model_name == "mlp_torch_classifier"
        assert len(result.trials) == 3
        space = default_space("mlp_torch_classifier")
        assert set(result.best_params) == set(space.names)

    def test_permutation_importance_and_calibration_on_held_out_rows(self) -> None:
        from aidatasetkit.diagnostics import calibration_report
        from aidatasetkit.explain import permutation_importance
        from aidatasetkit.profiling import TaskDetector
        from aidatasetkit.training import ModelTrainer

        frame = _churn(320)
        train, held = frame.iloc[:220], frame.iloc[220:]
        profile = TaskDetector().detect(train["churn"], target_name="churn")
        fitted = ModelTrainer().train(train, target="churn", model="mlp_torch",
                                      target_profile=profile, model_params=FAST)
        explanation = permutation_importance(fitted, held, target="churn", n_repeats=3)
        assert explanation.features[0] == "tenure"
        report = calibration_report(fitted, held, target="churn", n_bins=5)
        assert 0.0 <= report.brier_score <= 1.0 and report.n_rows == 100

    def test_save_and_load_round_trip_without_torch_objects(self, tmp_path: Path) -> None:
        pytest.importorskip("skops")
        from aidatasetkit.lifecycle import load_model, predict_batch, save_model
        from aidatasetkit.profiling import TaskDetector
        from aidatasetkit.training import ModelTrainer

        frame = _churn()
        profile = TaskDetector().detect(frame["churn"], target_name="churn")
        fitted = ModelTrainer().train(frame, target="churn", model="mlp_torch",
                                      target_profile=profile, model_params=FAST)
        saved = save_model(fitted, tmp_path / "mlp")
        assert "aidatasetkit.deep.estimator.TorchMLPClassifier" in saved.manifest.trust[
            "untrusted_types"]
        loaded = load_model(tmp_path / "mlp")
        rows = frame.drop(columns="churn")
        batch = predict_batch(loaded, rows, with_probabilities=True)
        expected = fitted.estimator.predict_proba(fitted.preprocessor.transform(rows))
        assert np.array_equal(batch.probabilities.to_numpy(), expected)
        assert loaded.training.estimator.history_.epochs_run == fitted.estimator.history_.epochs_run


@pytest.mark.deep
@needs_torch
def test_scenario_i_budgets_are_respected_on_one_cpu_thread() -> None:
    from aidatasetkit.profiling import TaskDetector
    from aidatasetkit.training import ModelTrainer

    frame = _churn()
    profile = TaskDetector().detect(frame["churn"], target_name="churn")
    by_epochs = ModelTrainer().train(frame, target="churn", model="mlp_torch",
                                     target_profile=profile,
                                     model_params={**FAST, "max_epochs": 4, "patience": 100})
    history = by_epochs.estimator.history_
    assert history.stop_reason == "max_epochs" and history.epochs_run == 4
    assert history.device == "cpu" and history.threads == 1
    by_time = ModelTrainer().train(frame, target="churn", model="mlp_torch",
                                   target_profile=profile,
                                   model_params={**FAST, "max_epochs": 500, "max_seconds": 1e-9})
    assert by_time.estimator.history_.stop_reason == "time_budget"
    assert by_time.estimator.history_.epochs_run == 1


def test_comparisons_of_every_model_do_not_train_the_mlp() -> None:
    from aidatasetkit.models import ModelFactory

    for task in ("classification", "regression"):
        names = ModelFactory.available(task=task)
        assert not any(name.startswith("mlp_torch") for name in names)


def test_importing_the_package_or_the_engine_loads_no_torch() -> None:
    script = (
        "import sys, aidatasetkit;"
        "names = aidatasetkit.__all__;"
        "print(any(m.split('.')[0] in ('sklearn', 'scipy', 'optuna', 'shap', 'skops',"
        " 'statsmodels', 'torch') for m in sys.modules));"
        "print('aidatasetkit.deep' in sys.modules);"
        "import aidatasetkit.deep, aidatasetkit.models;"
        "print('torch' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         check=True).stdout.split()
    assert out == ["False", "False", "False"]


def test_the_lazy_root_names_resolve_to_the_engine() -> None:
    import aidatasetkit
    import aidatasetkit.deep as deep

    for name in ("TorchMLPClassifier", "TorchMLPRegressor", "TrainingHistory"):
        assert getattr(aidatasetkit, name) is getattr(deep, name)
        assert name in aidatasetkit.__all__
