"""Gen II W13: the supervised catalogue additions (D-144 .. D-147).

SVM (svc, linear_svc, svr), elastic net and lasso, the elastic-net logistic
regression, and the XGBoost / LightGBM / CatBoost adapters. Each one:

* runs through ``cross_validate`` (preprocessing fitted per fold);
* matches plain scikit-learn, or the upstream library, on the same folds;
* gives identical results twice with a fixed seed;
* without its optional package raises ``MissingDependencyError`` with the
  exact install command.

Synthetic data only.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aidatasetkit.core.exceptions import MissingDependencyError, TrainingError
from aidatasetkit.explain import selected_features
from aidatasetkit.models import ModelFactory, default_registry
from aidatasetkit.models import registry as registry_module
from aidatasetkit.models._boosting import (
    CatBoostClassifierAdapter,
    LightGBMClassifierAdapter,
    XGBoostClassifierAdapter,
    XGBoostRegressorAdapter,
)
from aidatasetkit.models._svm import CalibratedSVC, GuardedSVR
from aidatasetkit.models.classification.logistic_elastic import elastic_net_penalty
from aidatasetkit.preprocessing import PreprocessingConfig
from aidatasetkit.validation.runner import cross_validate

W13_SUPERVISED = (
    "svc_classifier", "linear_svc_classifier", "svr_regressor",
    "elastic_net_regressor", "lasso_regressor", "elastic_net_logistic_classifier",
    "xgboost_classifier", "xgboost_regressor", "lightgbm_classifier",
    "lightgbm_regressor", "catboost_classifier", "catboost_regressor",
)


def _classification_frame(rows: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    X = rng.randn(rows, 6)
    y = (X[:, 0] + 0.7 * X[:, 1] - 0.5 * X[:, 2] + rng.randn(rows) * 0.6 > 0).astype(int)
    frame = pd.DataFrame(X * [1, 10, 100, 1, 1, 1], columns=[f"x{i}" for i in range(6)])
    frame["label"] = np.where(y == 1, "yes", "no")
    return frame


def _regression_frame(rows: int = 300, seed: int = 1) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    X = rng.randn(rows, 6)
    frame = pd.DataFrame(X * [1, 10, 100, 1, 1, 1], columns=[f"x{i}" for i in range(6)])
    frame["amount"] = 3.0 * X[:, 0] + 2.0 * X[:, 1] - X[:, 2] + rng.randn(rows) * 0.3
    return frame


def _manual_folds(result, frame: pd.DataFrame, target: str, estimator, classification: bool):
    """Score ``impute(median) -> standard scale -> estimator`` on the result's own folds."""
    X = frame.drop(columns=[target]).to_numpy(dtype="float64")
    y = frame[target].to_numpy()
    scores = []
    for fold in result.folds:
        train, test = fold.assignment.train_positions, fold.assignment.evaluation_positions
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), clone(estimator))
        if classification:
            codes = (y == "yes").astype(int)
            pipe.fit(X[train], codes[train])
            scores.append(f1_score(codes[test], pipe.predict(X[test])))
        else:
            pipe.fit(X[train], y[train].astype(float))
            scores.append(float(np.sqrt(mean_squared_error(y[test], pipe.predict(X[test])))))
    return scores


def _scores(result) -> list[float]:
    return [float(fold.metrics[result.primary_metric]) for fold in result.folds]


class TestRegistration:
    @pytest.mark.parametrize("name", W13_SUPERVISED)
    def test_registered_opt_in_and_resolvable(self, name):
        entry = default_registry().resolve(name)
        assert entry.opt_in is True
        assert name in default_registry().available(include_opt_in=True, include_unavailable=True)
        assert name not in default_registry().available(include_unavailable=True)

    @pytest.mark.parametrize(
        "alias, task, expected",
        [
            ("svc", "classification", "svc_classifier"),
            ("linear_svc", "classification", "linear_svc_classifier"),
            ("svr", "regression", "svr_regressor"),
            ("svm", "regression", "svr_regressor"),
            ("lasso", "regression", "lasso_regressor"),
            ("elastic_net", "regression", "elastic_net_regressor"),
            ("elastic_net", "classification", "elastic_net_logistic_classifier"),
            ("xgboost", "classification", "xgboost_classifier"),
            ("lightgbm", "regression", "lightgbm_regressor"),
            ("catboost", "classification", "catboost_classifier"),
        ],
    )
    def test_aliases(self, alias, task, expected):
        assert default_registry().resolve(alias, task=task).canonical_name == expected

    def test_only_catboost_declares_native_categories(self):
        native = {
            entry.canonical_name
            for entry in default_registry().catalog(include_opt_in=True)
            if entry.capabilities.native_categorical
        }
        assert native == {"catboost_classifier", "catboost_regressor"}

    @pytest.mark.parametrize(
        "name, package",
        [
            ("xgboost_classifier", "xgboost"), ("lightgbm_regressor", "lightgbm"),
            ("catboost_classifier", "catboost"),
        ],
    )
    def test_a_missing_backend_names_the_install_command(self, name, package, monkeypatch):
        monkeypatch.setattr(registry_module, "_KNOWN_INSTALLED", set())
        monkeypatch.setattr(registry_module, "find_spec", lambda _: None)
        with pytest.raises(MissingDependencyError, match=r"pip install aidatasetkit\[boosting\]"):
            ModelFactory.create(name)


class TestSklearnReference:
    """Every fold score equals plain scikit-learn on the same rows."""

    @pytest.mark.parametrize(
        "model, estimator",
        [
            ("svc", "plain_svc"),
            ("linear_svc", "plain_linear_svc"),
            ("logistic_elastic_net", None),
        ],
    )
    def test_classifiers(self, model, estimator):
        from sklearn.linear_model import LogisticRegression

        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.svm import SVC, LinearSVC

        # Plain scikit-learn, not the library's wrapper: the reference is upstream.
        if estimator == "plain_svc":
            estimator = CalibratedClassifierCV(SVC(random_state=0), cv=3, method="sigmoid")
        elif estimator == "plain_linear_svc":
            estimator = CalibratedClassifierCV(
                LinearSVC(dual="auto", max_iter=5000, random_state=0), cv=3, method="sigmoid")
        if estimator is None:
            estimator = LogisticRegression(
                **elastic_net_penalty(), solver="saga", l1_ratio=0.5, C=1.0, max_iter=5000,
                random_state=0,
            )
        frame = _classification_frame()
        result = cross_validate(frame, target="label", model=model, strategy="stratified",
                                n_splits=3, positive_label="yes")
        assert result.primary_metric == "f1"
        np.testing.assert_allclose(
            _scores(result), _manual_folds(result, frame, "label", estimator, True), atol=1e-9
        )

    @pytest.mark.parametrize("model", ["svr", "elastic_net_regressor", "lasso"])
    def test_regressors(self, model):
        from sklearn.linear_model import ElasticNet, Lasso
        from sklearn.svm import SVR

        estimator = {
            "svr": SVR(),
            "elastic_net_regressor": ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=10_000,
                                                random_state=0),
            "lasso": Lasso(alpha=1.0, max_iter=10_000, random_state=0),
        }[model]
        frame = _regression_frame()
        result = cross_validate(frame, target="amount", model=model, strategy="kfold",
                                n_splits=3)
        np.testing.assert_allclose(
            _scores(result), _manual_folds(result, frame, "amount", estimator, False), atol=1e-9
        )

    @pytest.mark.parametrize("model", ["svc", "linear_svc", "elastic_net_logistic_classifier"])
    def test_deterministic(self, model):
        frame = _classification_frame()
        runs = [
            _scores(cross_validate(frame, target="label", model=model, strategy="stratified",
                                   n_splits=3, positive_label="yes"))
            for _ in range(2)
        ]
        assert runs[0] == runs[1]


class TestSVMGuards:
    def test_svc_refuses_above_the_row_limit_and_names_linear_svc(self):
        X = np.random.RandomState(0).randn(40, 3)
        y = np.arange(40) % 2
        with pytest.raises(TrainingError, match="linear_svc"):
            CalibratedSVC(max_rows=30).fit(X, y)

    def test_svr_refuses_above_the_row_limit(self):
        X = np.random.RandomState(0).randn(40, 3)
        with pytest.raises(TrainingError, match="max_rows"):
            GuardedSVR(max_rows=30).fit(X, X[:, 0])

    def test_the_default_limit_is_fifty_thousand(self):
        assert CalibratedSVC().max_rows == 50_000
        assert GuardedSVR().max_rows == 50_000

    def test_probabilities_come_from_calibration_not_probability_true(self):
        frame = _classification_frame()
        X = frame.drop(columns=["label"]).to_numpy()
        model = CalibratedSVC().fit(StandardScaler().fit_transform(X), frame["label"])
        inner = model.calibrated_.calibrated_classifiers_[0].estimator
        assert inner.probability in (False, "deprecated")  # never True
        proba = model.predict_proba(StandardScaler().fit_transform(X))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0)
        # predict is the arg-max of predict_proba, so the two never disagree.
        assert (model.classes_[proba.argmax(axis=1)] == model.predict(
            StandardScaler().fit_transform(X))).all()


class TestSelectedFeatures:
    def test_lasso_reports_the_non_zero_features(self):
        from aidatasetkit.training import ModelTrainer
        from aidatasetkit.core.config import KitConfig
        from aidatasetkit.profiling.task_detector import UNRESOLVED
        from aidatasetkit.validation.runner import resolve_target_profile

        frame = _regression_frame(rows=400)
        profile = resolve_target_profile(frame, "amount", None, UNRESOLVED, KitConfig())
        result = ModelTrainer().train(frame, target="amount", model="lasso",
                                      target_profile=profile, model_params={"alpha": 0.5})
        chosen = selected_features(result)
        assert set(chosen.selected) <= {f"x{i}" for i in range(6)}
        assert {"x0", "x1"} <= set(chosen.selected)
        assert set(chosen.dropped) >= {"x3", "x4", "x5"}
        assert chosen.to_dict()["selected_count"] == len(chosen.selected)

    def test_a_model_without_coefficients_is_refused(self):
        from aidatasetkit.core.exceptions import ExplanationError

        class _Result:
            estimator = object()
            model_name = "random_forest"

        with pytest.raises(ExplanationError, match="no coefficients"):
            selected_features(_Result())


# ---------------------------------------------------------------------- #
# Optional backends
# ---------------------------------------------------------------------- #


def _upstream_folds(result, frame, target, make, classification):
    """The upstream estimator on the result's folds, raw features (no imputation needed)."""
    X = frame.drop(columns=[target]).to_numpy(dtype="float64")
    y = frame[target].to_numpy()
    out = []
    for fold in result.folds:
        train, test = fold.assignment.train_positions, fold.assignment.evaluation_positions
        model = make()
        if classification:
            codes = (y == "yes").astype(int)
            model.fit(X[train], codes[train])
            out.append(f1_score(codes[test], np.asarray(model.predict(X[test])).ravel()))
        else:
            model.fit(X[train], y[train].astype(float))
            pred = np.asarray(model.predict(X[test])).ravel()
            out.append(float(np.sqrt(mean_squared_error(y[test], pred))))
    return out


@pytest.mark.optional_backend
class TestXGBoost:
    def test_matches_upstream_on_the_same_folds(self):
        xgboost = pytest.importorskip("xgboost")
        frame = _classification_frame()
        result = cross_validate(frame, target="label", model="xgboost_classifier",
                                strategy="stratified", n_splits=3, positive_label="yes")

        def make():
            return xgboost.XGBClassifier(n_estimators=100, learning_rate=0.1, n_jobs=1,
                                         random_state=0, tree_method="hist")

        np.testing.assert_allclose(
            _scores(result), _upstream_folds(result, frame, "label", make, True), atol=1e-9)

    def test_regressor_matches_upstream(self):
        xgboost = pytest.importorskip("xgboost")
        frame = _regression_frame()
        result = cross_validate(frame, target="amount", model="xgboost_regressor",
                                strategy="kfold", n_splits=3)

        def make():
            return xgboost.XGBRegressor(n_estimators=100, learning_rate=0.1, n_jobs=1,
                                        random_state=0, tree_method="hist")

        np.testing.assert_allclose(
            _scores(result), _upstream_folds(result, frame, "amount", make, False), rtol=1e-6)

    def test_early_stopping_uses_an_inner_split_of_the_training_rows_only(self):
        pytest.importorskip("xgboost")
        frame = _regression_frame(rows=200)
        X = frame.drop(columns=["amount"]).to_numpy()
        y = frame["amount"].to_numpy()
        model = XGBoostRegressorAdapter(n_estimators=500, early_stopping_rounds=5).fit(X, y)
        assert model.inner_validation_rows_ == 20
        assert model.best_iteration_ is not None and model.best_iteration_ < 499

    def test_native_categories_only_when_declared(self):
        pytest.importorskip("xgboost")
        rng = np.random.RandomState(0)
        codes = rng.randint(0, 4, 300).astype(float)
        X = np.column_stack([rng.randn(300), codes])
        y = (codes == 2).astype(int)
        plain = XGBoostClassifierAdapter(n_estimators=10).fit(X, y)
        native = XGBoostClassifierAdapter(n_estimators=10, categorical_feature_indices=(1,))
        native.fit(X, y)
        assert isinstance(plain._frame(X), np.ndarray)
        assert str(native._frame(X)["f1"].dtype) == "category"
        assert native.model_.get_params()["enable_categorical"] is True
        assert (native.predict(X) == y).mean() > 0.95

    def test_deterministic(self):
        pytest.importorskip("xgboost")
        frame = _classification_frame()
        runs = [_scores(cross_validate(frame, target="label", model="xgboost", task="classification",
                                       strategy="stratified", n_splits=3, positive_label="yes"))
                for _ in range(2)]
        assert runs[0] == runs[1]


@pytest.mark.optional_backend
# lightgbm 4.6 under scikit-learn 1.6 (the floor) warns about feature names it
# set itself; the adapter silences it, the bare upstream reference here cannot.
@pytest.mark.filterwarnings("ignore:X does not have valid feature names:UserWarning")
class TestLightGBM:
    def test_matches_upstream_on_the_same_folds(self):
        lightgbm = pytest.importorskip("lightgbm")
        frame = _classification_frame()
        result = cross_validate(frame, target="label", model="lightgbm_classifier",
                                strategy="stratified", n_splits=3, positive_label="yes")

        def make():
            return lightgbm.LGBMClassifier(n_estimators=100, learning_rate=0.1, n_jobs=1,
                                           random_state=0, deterministic=True, verbose=-1)

        np.testing.assert_allclose(
            _scores(result), _upstream_folds(result, frame, "label", make, True), atol=1e-9)

    def test_regressor_matches_upstream(self):
        lightgbm = pytest.importorskip("lightgbm")
        frame = _regression_frame()
        result = cross_validate(frame, target="amount", model="lightgbm_regressor",
                                strategy="kfold", n_splits=3)

        def make():
            return lightgbm.LGBMRegressor(n_estimators=100, learning_rate=0.1, n_jobs=1,
                                          random_state=0, deterministic=True, verbose=-1)

        np.testing.assert_allclose(
            _scores(result), _upstream_folds(result, frame, "amount", make, False), rtol=1e-6)

    def test_early_stopping_on_an_inner_split(self):
        pytest.importorskip("lightgbm")
        frame = _classification_frame()
        X = frame.drop(columns=["label"]).to_numpy()
        model = LightGBMClassifierAdapter(n_estimators=400, early_stopping_rounds=5)
        model.fit(X, frame["label"].to_numpy())
        assert model.inner_validation_rows_ == 30
        assert set(model.classes_) == {"no", "yes"}


@pytest.mark.optional_backend
class TestCatBoost:
    def test_matches_upstream_on_the_same_folds(self):
        catboost = pytest.importorskip("catboost")
        frame = _classification_frame()
        result = cross_validate(frame, target="label", model="catboost_classifier",
                                strategy="stratified", n_splits=3, positive_label="yes")

        def make():
            return catboost.CatBoostClassifier(iterations=100, learning_rate=0.1,
                                               thread_count=1, random_seed=42, verbose=False,
                                               allow_writing_files=False)

        np.testing.assert_allclose(
            _scores(result), _upstream_folds(result, frame, "label", make, True), atol=1e-9)

    def test_categorical_columns_are_passed_natively_and_nothing_is_written(
        self, tmp_path, monkeypatch
    ):
        pytest.importorskip("catboost")
        monkeypatch.chdir(tmp_path)
        rng = np.random.RandomState(0)
        frame = pd.DataFrame({
            "x": rng.randn(240),
            "city": rng.choice(["north", "south", "east", "west"], 240),
        })
        frame["label"] = np.where((frame["city"] == "east") | (frame["x"] > 1), "yes", "no")
        result = cross_validate(frame, target="label", model="catboost", task="classification",
                                strategy="stratified", n_splits=3, positive_label="yes")
        fitted = result.folds[0].training
        assert fitted.estimator.categorical_feature_indices == (1,)
        assert "native_cat=1" in fitted.preprocessing_profile.key
        assert fitted.transformed_feature_count == 2
        assert result.summary_for("f1").mean > 0.9
        assert not os.listdir(tmp_path), "CatBoost wrote files"

    def test_inner_early_stopping(self):
        pytest.importorskip("catboost")
        frame = _classification_frame()
        X = frame.drop(columns=["label"]).to_numpy()
        model = CatBoostClassifierAdapter(n_estimators=300, early_stopping_rounds=5)
        model.fit(X, frame["label"].to_numpy())
        assert model.inner_validation_rows_ == 30


class TestNativeCategoricalPlan:
    """The planner and builder side of native categories, without CatBoost installed."""

    def test_a_native_profile_codes_categories_and_reports_their_positions(self):
        from aidatasetkit.core.types import PreprocessingProfile
        from aidatasetkit.preprocessing import PreprocessorBuilder, PreprocessingPlanner
        from aidatasetkit.profiling import DataProfiler

        frame = pd.DataFrame({
            "x": np.random.RandomState(0).randn(60),
            "city": ["a", "b", "c"] * 20,
            "y": [0, 1] * 30,
        })
        profile = PreprocessingProfile(False, False, True, native_categorical=True)
        assert profile.key.endswith(",native_cat=1")
        plan = PreprocessingPlanner(PreprocessingConfig()).plan(
            frame, DataProfiler().profile(frame), profile, target="y")
        assert "native_categorical_codes" in plan.decision_for("city").steps
        fitted = PreprocessorBuilder().build(plan, frame.drop(columns=["y"]))
        matrix = fitted.fit_transform(frame.drop(columns=["y"]))
        assert matrix.shape == (60, 2)
        assert fitted.categorical_output_positions == (1,)
        unseen = fitted.transform(pd.DataFrame({"x": [1.0], "city": ["zzz"]}))
        assert unseen[0, 1] == -1

    def test_an_ordinary_profile_keeps_its_key(self):
        from aidatasetkit.core.types import PreprocessingProfile

        assert PreprocessingProfile(True, True, False).key == "scaling=1,sparse=1,native_nan=0"
        assert "native_categorical" not in PreprocessingProfile(True, True, False).to_dict()


_ADAPTERS = [
    ("xgboost", "XGBoostClassifierAdapter"),
    ("lightgbm", "LightGBMClassifierAdapter"),
    ("catboost", "CatBoostClassifierAdapter"),
]


@pytest.mark.optional_backend
@pytest.mark.filterwarnings("ignore:X does not have valid feature names:UserWarning")
class TestGate8BoostingEdges:
    """Gate 8 W13: D1 (a singleton class under early stopping) and N3b (XGBoost codes)."""

    @pytest.mark.parametrize("package, adapter", _ADAPTERS)
    def test_a_singleton_class_stays_in_the_inner_training_part(self, package, adapter):
        pytest.importorskip(package)
        from aidatasetkit.models import _boosting

        rng = np.random.RandomState(1)
        X = rng.normal(size=(60, 3))
        y = np.array(["a"] * 30 + ["b"] * 29 + ["c"])
        for seed in range(5):
            model = getattr(_boosting, adapter)(early_stopping_rounds=5, n_estimators=20,
                                                random_state=seed).fit(X, y)
            proba = model.predict_proba(X)
            assert proba.shape == (60, 3)
            np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-5)
            assert model.inner_validation_rows_ > 0

    def test_probabilities_are_reindexed_to_every_class(self):
        from aidatasetkit.models._boosting import XGBoostClassifierAdapter

        class TwoOfThree:
            classes_ = np.array([0, 2])

            def predict_proba(self, X):
                return np.tile([0.25, 0.75], (len(X), 1))

        adapter = XGBoostClassifierAdapter()
        adapter.classes_ = np.array(["a", "b", "c"])
        adapter.model_ = TwoOfThree()
        np.testing.assert_allclose(adapter.predict_proba(np.zeros((2, 1))),
                                   [[0.25, 0.0, 0.75]] * 2)

    def test_xgboost_codes_are_fixed_at_fit_and_unseen_codes_are_missing(self):
        pytest.importorskip("xgboost")
        from aidatasetkit.models._boosting import XGBoostClassifierAdapter

        rng = np.random.default_rng(1)
        code = rng.integers(0, 6, 2000).astype(float)
        X = np.c_[code, rng.normal(size=2000)]
        y = np.isin(code, [1, 4]).astype(int)
        model = XGBoostClassifierAdapter(categorical_feature_indices=(0,),
                                         n_estimators=30).fit(X, y)
        subset = np.isin(code, [4, 5])
        np.testing.assert_allclose(model.predict_proba(X[subset]),
                                   model.predict_proba(X)[subset])
        unseen = np.c_[[-1.0, 9.0], [0.0, 0.0]]
        assert model.predict_proba(unseen).shape == (2, 2)
