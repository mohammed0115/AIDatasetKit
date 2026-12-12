"""Gen II W13: anomaly detection, Isolation Forest and the autoencoder (D-150, D-151).

Synthetic data with planted anomalies only. The AUROC of both detectors on the
same planted set is computed here and asserted above a floor; the measured
values are recorded in docs/evidence/G2_W13_REPORT.md.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

from aidatasetkit.anomaly import anomaly_finding, detect_anomalies
from aidatasetkit.core.exceptions import ValidationError


def _planted(rows: int = 600, anomalies: int = 12, seed: int = 0):
    """Correlated normal rows; a few rows break the correlation in one column."""
    rng = np.random.RandomState(seed)
    base = rng.randn(rows, 3)
    frame = pd.DataFrame({
        "a": base[:, 0],
        "b": base[:, 0] * 0.9 + base[:, 1] * 0.3,
        "c": base[:, 1],
        "d": base[:, 1] * 0.8 + base[:, 2] * 0.2,
        "e": base[:, 2],
        "name": ["row"] * rows,
    })
    planted = rng.choice(rows, anomalies, replace=False)
    frame.loc[planted, "c"] += rng.choice([-8.0, 8.0], anomalies)
    truth = np.zeros(rows, dtype=int)
    truth[planted] = 1
    return frame, truth, planted


def _standardised(frame: pd.DataFrame) -> np.ndarray:
    values = frame.select_dtypes("number").to_numpy(dtype=float)
    return (values - values.mean(axis=0)) / values.std(axis=0)


class TestIsolationForest:
    def test_matches_scikit_learn(self):
        frame, _, _ = _planted()
        result = detect_anomalies(frame)
        forest = IsolationForest(n_estimators=200, random_state=42).fit(_standardised(frame))
        np.testing.assert_allclose(result.scores.to_numpy(),
                                   -forest.score_samples(_standardised(frame)))
        flagged = set(np.flatnonzero(forest.predict(_standardised(frame)) == -1))
        assert set(result.flagged) == flagged

    def test_the_contributing_column_is_the_planted_one(self):
        frame, _, planted = _planted()
        result = detect_anomalies(frame, contamination=0.03)
        found = set(result.flagged) & set(planted)
        assert len(found) >= 4, len(found)  # Isolation Forest is not sharp here; see the AUROC test
        for row in found:
            assert result.contributions[row][0][0] == "c"

    def test_deterministic_and_reads_numeric_columns_only(self):
        frame, _, _ = _planted()
        first, second = detect_anomalies(frame), detect_anomalies(frame)
        pd.testing.assert_series_equal(first.scores, second.scores)
        assert first.feature_names == ("a", "b", "c", "d", "e")
        assert first.fit_params["skipped_columns"] == ["name"]

    def test_the_frame_is_not_modified(self):
        frame, _, _ = _planted()
        before = frame.copy()
        detect_anomalies(frame)
        pd.testing.assert_frame_equal(frame, before)

    @pytest.mark.parametrize("bad", [0, 0.7, "most", True])
    def test_contamination_is_checked(self, bad):
        frame, _, _ = _planted()
        with pytest.raises(ValidationError, match="contamination"):
            detect_anomalies(frame, contamination=bad)

    def test_an_unknown_method_is_refused(self):
        frame, _, _ = _planted()
        with pytest.raises(ValidationError, match="method"):
            detect_anomalies(frame, method="lof")

    def test_the_finding_is_info_and_asks_for_review(self):
        frame, _, _ = _planted()
        result = detect_anomalies(frame, contamination=0.02)
        finding = anomaly_finding(result)
        assert finding.code == "possible_anomalous_rows"
        assert finding.severity.value == "info"
        assert finding.requires_review is True
        assert finding.affected_row_count == result.flagged_count
        json.dumps(finding.to_dict())
        json.dumps(result.to_dict())

    def test_flagged_frame(self):
        frame, _, _ = _planted()
        result = detect_anomalies(frame, contamination=0.02)
        rows = result.flagged_frame(frame)
        assert list(rows.columns[:2]) == ["anomaly_score", "top_columns"]
        assert rows["anomaly_score"].is_monotonic_decreasing


class TestFacadeOptIn:
    def _facade(self):
        from aidatasetkit import AIDataFacade

        frame, _, _ = _planted()
        frame["target"] = np.where(frame["a"] > 0, "yes", "no")
        facade = AIDataFacade(target="target")
        facade.load(frame.drop(columns=["name"]))
        return facade

    def test_off_by_default(self):
        report = self._facade().check_quality()
        assert "possible_anomalous_rows" not in {issue.code for issue in report.issues}

    def test_opt_in_adds_the_finding_once(self):
        facade = self._facade()
        before = facade.check_quality()
        report = facade.check_quality(anomaly_scan=True)
        codes = [issue.code for issue in report.issues]
        assert codes.count("possible_anomalous_rows") == 1
        assert len(report.issues) == len(before.issues) + 1
        again = facade.check_quality(anomaly_scan=True)
        assert [i.code for i in again.issues].count("possible_anomalous_rows") == 1


@pytest.mark.deep
class TestAutoencoder:
    def test_both_detectors_find_the_planted_rows(self):
        pytest.importorskip("torch")
        frame, truth, _ = _planted()
        forest = detect_anomalies(frame)
        encoder = detect_anomalies(frame, method="autoencoder", max_epochs=150)
        forest_auc = roc_auc_score(truth, forest.scores)
        encoder_auc = roc_auc_score(truth, encoder.scores)
        # Measured on this set (reported in G2_W13_REPORT.md): both well above
        # chance; the autoencoder sees the broken correlation directly.
        assert forest_auc > 0.85, forest_auc
        assert encoder_auc > 0.9, encoder_auc

    def test_deterministic_with_a_seed_and_the_column_is_named(self):
        pytest.importorskip("torch")
        frame, _, planted = _planted()
        first = detect_anomalies(frame, method="autoencoder", contamination=0.02, max_epochs=60)
        second = detect_anomalies(frame, method="autoencoder", contamination=0.02, max_epochs=60)
        np.testing.assert_array_equal(first.scores.to_numpy(), second.scores.to_numpy())
        hits = set(first.flagged) & set(planted)
        assert hits
        assert all(first.contributions[row][0][0] in {"c", "d"} for row in hits)

    def test_embedding_and_checkpoint_resume(self, tmp_path):
        pytest.importorskip("torch")
        from aidatasetkit.deep.autoencoder import TorchAutoencoder

        X = _standardised(_planted()[0])
        whole = TorchAutoencoder(max_epochs=8, encoding_dim=2).fit(X)
        assert whole.transform(X).shape == (X.shape[0], 2)
        path = tmp_path / "ae.ckpt"
        TorchAutoencoder(max_epochs=4, encoding_dim=2).fit(X, checkpoint_path=path)
        resumed = TorchAutoencoder(max_epochs=8, encoding_dim=2).fit(
            X, checkpoint_path=path, resume=True)
        np.testing.assert_allclose(resumed.score_samples(X), whole.score_samples(X))


class TestGate8Anomaly:
    """Gate 8 W13: D2 (facade columns), D3 (infinities), N1 (cache), N3a (NumPy shares)."""

    def _session(self):
        from aidatasetkit import AIDataFacade

        rng = np.random.default_rng(3)
        frame = pd.DataFrame({"customer_id": np.arange(1000, 1300), "a": rng.normal(size=300),
                              "b": rng.normal(size=300), "refund": rng.normal(size=300)})
        frame["y"] = rng.normal(size=300)
        frame.loc[50, "y"] = 40.0
        session = AIDataFacade(target="y", id_column="customer_id",
                               available_after_outcome=["refund"])
        session.load(frame)
        return session, frame

    def test_the_facade_leaves_out_target_id_and_post_outcome_columns(self):
        session, frame = self._session()
        result = session.detect_anomalies(frame)
        assert result.feature_names == ("a", "b")
        assert 50 not in result.flagged
        chosen = session.detect_anomalies(frame, columns=["a", "y"])
        assert chosen.feature_names == ("a", "y")

    def test_the_opt_in_scan_does_not_change_the_cached_report(self):
        session, _ = self._session()
        scanned = session.check_quality(anomaly_scan=True)
        assert any(i.code == "possible_anomalous_rows" for i in scanned.issues)
        assert not any(i.code == "possible_anomalous_rows"
                       for i in session.check_quality().issues)

    def test_infinities_are_missing_values_not_a_lost_column(self):
        frame, _, planted = _planted()
        frame.loc[3, "b"] = np.inf
        frame.loc[4, "d"] = -np.inf
        result = detect_anomalies(frame.drop(columns=["name"]))
        assert "b" in result.feature_names
        assert np.isfinite(result.scores).all()
        assert result.fit_params["non_finite_columns"] == ["b", "d"]
        from aidatasetkit.core.numeric_matrix import numeric_matrix

        _, matrix, _ = numeric_matrix(frame.drop(columns=["name"]), None, True)
        assert np.isfinite(matrix).all()

    @pytest.mark.parametrize("share", [np.float32(0.02), np.float64(0.02)])
    def test_numpy_shares_are_accepted(self, share):
        frame, _, _ = _planted()
        result = detect_anomalies(frame, contamination=share)
        assert result.contamination == pytest.approx(0.02)
