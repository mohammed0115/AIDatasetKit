"""Gen II W13: Gaussian mixture, PCA, ICA, t-SNE, UMAP (D-148, D-149). Synthetic data only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA, FastICA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aidatasetkit.core.exceptions import (
    ConfigurationError,
    MissingDependencyError,
    ValidationError,
)
from aidatasetkit.decomposition import ica, pca, plot_embedding, tsne_embedding, umap_embedding
from aidatasetkit.models import default_registry
from aidatasetkit.models.clustering.mixture import BICGaussianMixture
from aidatasetkit.preprocessing import PreprocessingConfig
from aidatasetkit.preprocessing import decomposition as decomposition_module
from aidatasetkit.validation.runner import cross_validate


def _blobs(seed: int = 0) -> np.ndarray:
    rng = np.random.RandomState(seed)
    centres = np.array([[0, 0], [6, 0], [0, 6]], dtype=float)
    return np.vstack([c + rng.randn(80, 2) for c in centres])


def _mixed(rows: int = 300, seed: int = 0) -> pd.DataFrame:
    """Three non-Gaussian sources mixed into eight columns, plus a text column."""
    rng = np.random.RandomState(seed)
    sources = rng.laplace(size=(rows, 3))
    mixing = rng.randn(3, 8)
    frame = pd.DataFrame(sources @ mixing + 0.01 * rng.randn(rows, 8),
                         columns=[f"c{i}" for i in range(8)])
    frame["note"] = "x"
    return frame


def _scaled(frame: pd.DataFrame) -> np.ndarray:
    values = frame.select_dtypes("number").to_numpy(dtype=float)
    return (values - values.mean(axis=0)) / values.std(axis=0)


class TestGaussianMixture:
    def test_registered_opt_in(self):
        entry = default_registry().resolve("gaussian_mixture")
        assert entry.canonical_name == "gaussian_mixture_clustering"
        assert entry.opt_in and entry.capabilities.supports_out_of_sample_assignment

    def test_bic_picks_three_components_on_three_blobs(self):
        model = BICGaussianMixture(random_state=0).fit(_blobs())
        assert model.n_components_ == 3
        assert set(model.bic_) == set(range(2, 9))
        assert min(model.bic_, key=model.bic_.get) == 3

    def test_matches_scikit_learn_at_the_chosen_count(self):
        X = _blobs()
        ours = BICGaussianMixture(n_components=3, random_state=0).fit(X)
        theirs = GaussianMixture(3, n_init=3, max_iter=200, random_state=0).fit(X)
        np.testing.assert_array_equal(ours.labels_, theirs.predict(X))
        np.testing.assert_allclose(ours.predict_proba(X), theirs.predict_proba(X))

    def test_soft_assignments_sum_to_one_and_new_rows_are_assigned(self):
        X = _blobs()
        model = BICGaussianMixture(random_state=0).fit(X)
        proba = model.predict_proba(X[:10])
        np.testing.assert_allclose(proba.sum(axis=1), 1.0)
        assert model.predict(np.array([[6.0, 0.1]])).shape == (1,)

    def test_deterministic_through_the_clustering_runner(self):
        from aidatasetkit.training.clustering import ClusteringRunner

        frame = pd.DataFrame(_blobs(), columns=["a", "b"])
        runs = [ClusteringRunner().run(frame, model="gaussian_mixture") for _ in range(2)]
        np.testing.assert_array_equal(runs[0].labels, runs[1].labels)
        assert runs[0].n_clusters == 3


class TestPCA:
    def test_matches_scikit_learn_and_reports_the_curve(self):
        frame = _mixed()
        result = pca(frame)
        reference = PCA(svd_solver="full").fit(_scaled(frame))
        np.testing.assert_allclose(result.explained_variance_ratio,
                                   reference.explained_variance_ratio_, atol=1e-10)
        curve = np.cumsum(reference.explained_variance_ratio_)
        assert result.n_components_90 == int(np.argmax(curve >= 0.9)) + 1
        assert result.n_components_95 == int(np.argmax(curve >= 0.95)) + 1
        assert result.n_components_95 <= 3
        assert result.fit_params["skipped_columns"] == ["note"]
        summary = result.to_dict()
        assert summary["n_components_95"] == result.n_components_95
        assert len(summary["cumulative_variance"]) == 8

    def test_transform_places_new_rows(self):
        frame = _mixed()
        result = pca(frame, n_components=3)
        np.testing.assert_allclose(result.transform(frame), result.embedding, atol=1e-10)

    def test_needs_two_numeric_columns(self):
        with pytest.raises(ValidationError, match="two numeric"):
            pca(pd.DataFrame({"a": [1.0, 2.0, 3.0], "t": ["x", "y", "z"]}))


class TestICA:
    def test_matches_fast_ica(self):
        frame = _mixed()
        result = ica(frame, n_components=3)
        reference = FastICA(3, whiten="unit-variance", max_iter=1000, tol=1e-3,
                            random_state=42).fit(_scaled(frame))
        np.testing.assert_allclose(result.embedding, reference.transform(_scaled(frame)),
                                   atol=1e-8)
        assert result.explained_variance is None


class TestTSNE:
    def test_two_dimensional_deterministic_and_never_a_feature(self):
        frame = _mixed(rows=120)
        first, second = tsne_embedding(frame), tsne_embedding(frame)
        assert first.embedding.shape == (120, 2)
        np.testing.assert_array_equal(first.embedding, second.embedding)
        assert first.transformable is False
        with pytest.raises(ValidationError, match="no transform"):
            first.transform(frame)

    def test_refused_as_a_preprocessing_step(self):
        with pytest.raises(ConfigurationError, match="t-SNE"):
            PreprocessingConfig(decomposition="tsne", n_components=2)

    def test_row_limit(self):
        with pytest.raises(ValidationError, match="sample"):
            tsne_embedding(_mixed(rows=50), max_rows=10)

    def test_plot(self):
        pytest.importorskip("matplotlib")
        import matplotlib

        matplotlib.use("Agg")
        result = tsne_embedding(_mixed(rows=80))
        figure = plot_embedding(result, labels=["a", "b"] * 40)
        assert figure is not None


class TestUMAP:
    def test_missing_package_names_the_extra(self, monkeypatch):
        def refuse(name, *args, **kwargs):
            raise ImportError(name)

        monkeypatch.setattr(decomposition_module.importlib, "import_module", refuse)
        with pytest.raises(MissingDependencyError, match=r"aidatasetkit\[embedding\]"):
            umap_embedding(_mixed())

    @pytest.mark.optional_backend
    def test_embedding_and_transform(self):
        pytest.importorskip("umap")
        frame = _mixed(rows=150)
        first, second = umap_embedding(frame), umap_embedding(frame)
        assert first.embedding.shape == (150, 2)
        np.testing.assert_allclose(first.embedding, second.embedding)
        assert first.transform(frame.head(5)).shape == (5, 2)

    @pytest.mark.optional_backend
    def test_as_a_preprocessing_step(self):
        pytest.importorskip("umap")
        frame = _classified()
        result = cross_validate(
            frame, target="label", model="logistic_regression", strategy="stratified",
            n_splits=3, positive_label="yes",
            preprocessing_config=PreprocessingConfig(decomposition="umap", n_components=3),
        )
        assert result.folds[0].training.feature_names == ("umap_0", "umap_1", "umap_2")


def _classified(rows: int = 240, seed: int = 3) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    X = rng.laplace(size=(rows, 6))
    frame = pd.DataFrame(X, columns=[f"x{i}" for i in range(6)])
    frame["label"] = np.where(X[:, 0] + X[:, 1] > 0, "yes", "no")
    return frame


class TestDecompositionInsideCrossValidation:
    @pytest.mark.parametrize("method, count", [("pca", 3), ("pca", 0.9), ("ica", 4)])
    def test_matches_a_scikit_learn_pipeline_fitted_per_fold(self, method, count):
        frame = _classified()
        result = cross_validate(
            frame, target="label", model="logistic_regression", strategy="stratified",
            n_splits=3, positive_label="yes",
            preprocessing_config=PreprocessingConfig(decomposition=method, n_components=count),
        )
        X = frame.drop(columns=["label"]).to_numpy()
        y = (frame["label"] == "yes").to_numpy().astype(int)
        expected = []
        for fold in result.folds:
            train = fold.assignment.train_positions
            test = fold.assignment.evaluation_positions
            reducer = (PCA(n_components=count, svd_solver="full", random_state=42)
                       if method == "pca" else
                       FastICA(n_components=count, whiten="unit-variance", max_iter=1000,
                               tol=1e-3, random_state=42))
            pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), reducer,
                                 LogisticRegression(max_iter=1000, random_state=42))
            pipe.fit(X[train], y[train])
            expected.append(f1_score(y[test], pipe.predict(X[test])))
        np.testing.assert_allclose([f.metrics["f1"] for f in result.folds], expected,
                                   atol=1e-9)
        names = result.folds[0].training.feature_names
        assert all(name.startswith(method) for name in names)

    def test_a_configuration_without_decomposition_records_nothing_new(self):
        recorded = PreprocessingConfig().to_dict()
        assert not {"decomposition", "n_components", "decomposition_seed"} & set(recorded)
        assert PreprocessingConfig(decomposition="pca").to_dict()["decomposition"] == "pca"

    def test_the_plan_fingerprint_moves_only_when_a_decomposition_is_set(self):
        from aidatasetkit.core.types import PreprocessingProfile
        from aidatasetkit.preprocessing import PreprocessingPlanner
        from aidatasetkit.profiling import DataProfiler

        frame = _classified()
        profile = DataProfiler().profile(frame)
        caps = PreprocessingProfile(True, True, False)

        def fingerprint(config):
            return PreprocessingPlanner(config).plan(frame, profile, caps,
                                                     target="label").fingerprint

        assert fingerprint(PreprocessingConfig()) == fingerprint(PreprocessingConfig())
        assert fingerprint(PreprocessingConfig()) != fingerprint(
            PreprocessingConfig(decomposition="pca", n_components=2))

    @pytest.mark.parametrize(
        "method, count, message",
        [("ica", None, "needs n_components"), ("umap", 0.5, "fractional"),
         (None, 3, "without a decomposition"), ("pca", 0, "at least 1")],
    )
    def test_bad_configurations_are_refused(self, method, count, message):
        with pytest.raises(ConfigurationError, match=message):
            PreprocessingConfig(decomposition=method, n_components=count)


def test_a_bic_choice_on_the_edge_of_the_range_is_noted():
    """Experiment 15: BIC picked 8 of 2..8 on heavy-tailed sales data."""
    rng = np.random.RandomState(0)
    heavy = rng.standard_cauchy(size=(600, 2))
    edge = BICGaussianMixture(n_components_range=(2, 3), random_state=0).fit(heavy)
    assert edge.n_components_ == 3 and "largest count searched" in edge.selection_note_
    assert BICGaussianMixture(random_state=0).fit(_blobs()).selection_note_ is None
