"""Gen II W7, G2-DL-01: the tabular MLP estimators and their registration.

Oracles: analytic answers (XOR is learnable by a hidden layer and not by a
linear model; a noiseless linear target is recovered to a tolerance), exact
equality of two runs with the same seed, scikit-learn's own ``clone`` and
``get_params`` contract, and the registry's documented behaviour for an
optional backend. Tests that train a network skip where torch is not installed
(the floor stack); the parameter, registry and missing-dependency tests run
everywhere.
"""

from __future__ import annotations

import sys
from importlib.util import find_spec

import numpy as np
import pytest
from aidatasetkit.core.exceptions import (
    DeepLearningError,
    IncompatibleModelError,
    MissingDependencyError,
)
from aidatasetkit.core.types import Backend, TaskType
from aidatasetkit.deep import TorchMLPClassifier, TorchMLPRegressor
from aidatasetkit.deep.settings import DEFAULTS, settings_from
from aidatasetkit.models import ModelFactory, default_registry
from sklearn.base import clone, is_classifier, is_regressor

SMALL = {"hidden_units": 16, "learning_rate": 0.01, "n_threads": 1}


def _xor(n: int = 200, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, (n, 2))
    return x, ((x[:, 0] > 0) ^ (x[:, 1] > 0)).astype(int)


def _linear(n: int = 200, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    return x, 3.0 * x[:, 0] - 2.0 * x[:, 1] + 0.5 * x[:, 2] + 7.0


# --------------------------------------------------------------------------- #
# scikit-learn contract (no torch needed)
# --------------------------------------------------------------------------- #


def test_the_estimators_are_scikit_learn_classifier_and_regressor() -> None:
    assert is_classifier(TorchMLPClassifier()) and is_regressor(TorchMLPRegressor())
    assert TorchMLPClassifier().get_params() == DEFAULTS
    assert TorchMLPRegressor().get_params() == DEFAULTS


def test_clone_copies_parameters_and_set_params_changes_them() -> None:
    model = TorchMLPClassifier(hidden_units=8, max_epochs=3)
    twin = clone(model)
    assert twin is not model and twin.get_params() == model.get_params()
    assert twin.set_params(dropout=0.2).dropout == 0.2 and model.dropout == 0.0


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("hidden_units", 0), ("hidden_units", 2.5), ("n_layers", 9), ("activation", "sigmoid"),
        ("dropout", 1.0), ("learning_rate", 0.0), ("batch_size", 0), ("max_epochs", 0),
        ("validation_fraction", 0.5), ("patience", 0), ("lr_factor", 1.0),
        ("clip_grad_norm", 0.0), ("max_seconds", -1.0), ("max_memory_mb", 0),
        ("n_threads", 0), ("scale_inputs", "yes"), ("random_state", -1), ("random_state", True),
    ],
)
def test_out_of_range_parameters_are_refused_naming_the_parameter(name: str, value) -> None:
    with pytest.raises(DeepLearningError, match=name):
        settings_from({**DEFAULTS, name: value})


def test_refusals_are_value_errors_as_in_scikit_learn() -> None:
    with pytest.raises(ValueError, match="hidden_units"):
        TorchMLPClassifier(hidden_units=-1).fit(np.zeros((4, 2)), [0, 1, 0, 1])


def test_without_torch_fitting_names_the_extra(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    x, y = _xor(20)
    with pytest.raises(MissingDependencyError, match=r"aidatasetkit\[deep\]"):
        TorchMLPClassifier(max_epochs=1).fit(x, y)


def test_a_torch_that_fails_to_load_is_reported_with_the_remedy(monkeypatch) -> None:
    from aidatasetkit.deep import _backend

    def broken(name: str):
        raise OSError("[WinError 1114] Error loading c10.dll")

    monkeypatch.setattr(_backend.importlib, "import_module", broken)
    with pytest.raises(MissingDependencyError, match="Visual C\\+\\+ Redistributable"):
        _backend.require_torch()


# --------------------------------------------------------------------------- #
# Registry (no torch needed)
# --------------------------------------------------------------------------- #


def test_the_mlp_is_registered_for_both_tasks_under_one_alias() -> None:
    registry = default_registry()
    for task, name in ((TaskType.CLASSIFICATION, "mlp_torch_classifier"),
                       (TaskType.REGRESSION, "mlp_torch_regressor")):
        entry = registry.resolve("mlp_torch", task=task)
        assert entry.canonical_name == name
        assert entry.backend is Backend.PYTORCH
        assert entry.requires_package == "torch" and entry.opt_in
        assert entry.to_dict()["opt_in"] is True


def test_an_opt_in_model_is_left_out_of_every_default_listing() -> None:
    every = set(ModelFactory.available(include_unavailable=True))
    assert not {"mlp_torch_classifier", "mlp_torch_regressor"} & every
    listed = set(ModelFactory.available(include_unavailable=True, include_opt_in=True))
    assert {"mlp_torch_classifier", "mlp_torch_regressor"} <= listed
    names = {e["canonical_name"] for e in ModelFactory.catalog(include_opt_in=True)}
    assert "mlp_torch_regressor" in names


def test_the_registered_capabilities_describe_a_dense_scaled_complete_input() -> None:
    capabilities = default_registry().resolve("mlp_torch_classifier").capabilities
    assert capabilities.requires_scaling and capabilities.supports_predict_proba
    assert not capabilities.supports_sparse_input and not capabilities.handles_missing_values
    assert capabilities.supports_multiclass


def test_create_without_torch_names_the_deep_extra(monkeypatch) -> None:
    from aidatasetkit.models import registry as registry_module

    monkeypatch.setattr(registry_module, "_KNOWN_INSTALLED", set())
    monkeypatch.setattr(registry_module, "find_spec", lambda name: None)
    with pytest.raises(MissingDependencyError, match=r"pip install aidatasetkit\[deep\]"):
        ModelFactory.create("mlp_torch", task="classification")


def test_a_classifier_name_for_a_regression_task_is_refused() -> None:
    with pytest.raises(IncompatibleModelError):
        default_registry().resolve("mlp_torch_classifier", task="regression")


@pytest.mark.parametrize("name", ["mlp_torch_classifier", "mlp_torch_regressor"])
def test_the_strategy_seeds_the_estimator_from_the_configuration(name: str) -> None:
    from aidatasetkit.core.config import KitConfig

    strategy = default_registry().resolve(name).strategy_type(config=KitConfig(random_state=7))
    assert strategy.build().random_state == 7


# --------------------------------------------------------------------------- #
# Learning (torch)
# --------------------------------------------------------------------------- #




@pytest.mark.deep
@pytest.mark.skipif(find_spec("torch") is None, reason="needs the deep extra (torch)")
class TestLearning:
    def test_it_learns_xor_which_a_linear_model_cannot(self) -> None:
        from sklearn.linear_model import LogisticRegression

        x, y = _xor(240)
        model = TorchMLPClassifier(max_epochs=50, patience=50, random_state=1, **SMALL).fit(x, y)
        test_x, test_y = _xor(200, seed=9)
        assert (model.predict(test_x) == test_y).mean() >= 0.9
        assert LogisticRegression().fit(x, y).score(test_x, test_y) < 0.7

    def test_it_recovers_a_noiseless_linear_target(self) -> None:
        x, y = _linear(240)
        model = TorchMLPRegressor(max_epochs=50, patience=50, random_state=0, **SMALL).fit(x, y)
        test_x, test_y = _linear(200, seed=5)
        error = np.abs(model.predict(test_x) - test_y)
        assert error.mean() < 0.25 * test_y.std()
        assert model.score(test_x, test_y) > 0.98

    def test_the_same_seed_gives_identical_predictions(self) -> None:
        x, y = _xor(150)
        params = {"max_epochs": 15, "dropout": 0.2, "random_state": 4, **SMALL}
        first = TorchMLPClassifier(**params).fit(x, y)
        second = TorchMLPClassifier(**params).fit(x, y)
        assert np.array_equal(first.predict_proba(x), second.predict_proba(x))
        assert first.history_.train_losses == second.history_.train_losses
        other = TorchMLPClassifier(**{**params, "random_state": 5}).fit(x, y)
        assert not np.array_equal(first.predict_proba(x), other.predict_proba(x))

    def test_a_clone_of_a_fitted_model_is_unfitted_and_refits_identically(self) -> None:
        x, y = _linear(120)
        model = TorchMLPRegressor(max_epochs=8, random_state=2, **SMALL).fit(x, y)
        twin = clone(model)
        assert not hasattr(twin, "state_dict_")
        assert np.array_equal(twin.fit(x, y).predict(x), model.predict(x))

    def test_probabilities_are_a_distribution_over_sorted_labels(self) -> None:
        rng = np.random.default_rng(3)
        x = rng.normal(size=(150, 2))
        y = np.array(["c", "a", "b"])[np.argmax(np.c_[x, -x.sum(axis=1)], axis=1)]
        model = TorchMLPClassifier(max_epochs=10, random_state=0, **SMALL).fit(x, y)
        proba = model.predict_proba(x)
        assert model.classes_.tolist() == ["a", "b", "c"]
        assert proba.shape == (150, 3) and np.allclose(proba.sum(axis=1), 1.0)
        assert set(model.predict(x)) <= {"a", "b", "c"}

    def test_sparse_input_is_refused_with_type_error(self) -> None:
        from scipy.sparse import csr_matrix

        x, y = _xor(40)
        with pytest.raises(TypeError):
            TorchMLPClassifier(max_epochs=1).fit(csr_matrix(x), y)

    def test_missing_values_are_refused_with_value_error(self) -> None:
        x, y = _xor(40)
        x[3, 1] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            TorchMLPClassifier(max_epochs=1).fit(x, y)

    def test_a_single_class_is_refused(self) -> None:
        with pytest.raises(DeepLearningError, match="single class"):
            TorchMLPClassifier(max_epochs=1).fit(np.zeros((10, 2)), np.ones(10))

    def test_predicting_with_another_column_count_is_refused(self) -> None:
        x, y = _xor(60)
        model = TorchMLPClassifier(max_epochs=2, **SMALL).fit(x, y)
        with pytest.raises(ValueError, match="features"):
            model.predict(np.zeros((3, 3)))

    def test_the_caller_torch_state_is_left_as_it_was(self) -> None:
        import torch

        torch.manual_seed(123)
        expected = torch.rand(3)
        threads = torch.get_num_threads()
        torch.manual_seed(123)
        x, y = _xor(60)
        TorchMLPClassifier(max_epochs=2, **SMALL).fit(x, y)
        assert torch.equal(torch.rand(3), expected)
        assert torch.get_num_threads() == threads

    def test_sample_weights_change_what_is_learned(self) -> None:
        x, y = _linear(120)
        weights = np.where(x[:, 0] > 0, 1.0, 0.0)
        plain = TorchMLPRegressor(max_epochs=5, random_state=0, **SMALL).fit(x, y)
        weighted = TorchMLPRegressor(max_epochs=5, random_state=0, **SMALL).fit(
            x, y, sample_weight=weights)
        assert not np.allclose(plain.predict(x), weighted.predict(x))
        with pytest.raises(DeepLearningError, match="sample_weight"):
            plain.fit(x, y, sample_weight=-weights)

    def test_the_registry_builds_a_fresh_estimator_that_trains(self) -> None:
        first = ModelFactory.create("mlp_torch", task="regression", max_epochs=3)
        second = ModelFactory.create("mlp_torch", task="regression", max_epochs=3)
        assert first is not second and isinstance(first, TorchMLPRegressor)
        x, y = _linear(80)
        assert first.fit(x, y).predict(x).shape == (80,)
