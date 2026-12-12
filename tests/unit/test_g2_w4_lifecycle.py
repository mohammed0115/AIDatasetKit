"""G2-LIF-01/02/05: save with skops and a manifest, verified load, model card.

Round trips are checked against the in-memory model (identical predictions and
probabilities on the same rows), the manifest against the objects it describes,
and every model card field against the manifest key it cites.
"""

from __future__ import annotations

import hashlib
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("skops")

from aidatasetkit.core.exceptions import (  # noqa: E402
    ArtifactIntegrityError,
    ModelArtifactError,
    ModelVersionError,
)
from aidatasetkit.diagnostics import calibrate_probabilities, select_threshold  # noqa: E402
from aidatasetkit.lifecycle import (  # noqa: E402
    CARD_FILE,
    DEFAULT_TRUSTED_TYPES,
    LOADED_MODEL_SCHEMA,
    MANIFEST_FILE,
    MANIFEST_SCHEMA,
    MODEL_CARD_SCHEMA,
    MODEL_FILE,
    SAVED_MODEL_SCHEMA,
    LoadedModel,
    ModelVersionWarning,
    load_model,
    manifest_value,
    model_card,
    predict_batch,
    save_model,
)
from aidatasetkit.models.registry import default_registry  # noqa: E402
from aidatasetkit.prediction import predict_frame  # noqa: E402
from aidatasetkit.profiling import TaskDetector  # noqa: E402
from aidatasetkit.training import ModelTrainer, TrainingResult  # noqa: E402
from aidatasetkit.validation import cross_validate  # noqa: E402


def _churn(n: int = 240, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "customer": [f"c{i:04d}" for i in range(n)],
        "tenure": rng.normal(30, 10, n),
        "spend": rng.normal(100, 20, n),
        "city": rng.choice(["riyadh", "jeddah", "dammam"], n),
        "visits": rng.integers(0, 9, n),
    })
    score = -(frame["tenure"] - 30) / 10 + (frame["city"] == "riyadh") + rng.normal(0, 0.5, n)
    frame["churn"] = np.where(score > 0.3, "yes", "no")
    frame["value"] = 2.5 * frame["tenure"] - 0.3 * frame["spend"] + rng.normal(0, 1, n)
    return frame


def _fit(frame: pd.DataFrame, target: str, model: str) -> TrainingResult:
    data = frame.drop(columns=["value" if target == "churn" else "churn"])
    options = {"positive_label": "yes"} if target == "churn" else {}
    profile = TaskDetector().detect(data[target], target_name=target, **options)
    return ModelTrainer().train(data, target=target, model=model, target_profile=profile)


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return _churn()


@pytest.fixture(scope="module")
def model(frame: pd.DataFrame) -> TrainingResult:
    return _fit(frame.iloc[:160], "churn", "logistic_regression")


@pytest.fixture
def saved(model: TrainingResult, tmp_path: Path) -> Path:
    save_model(model, tmp_path / "churn-model")
    return tmp_path / "churn-model"


def _supervised() -> list[str]:
    names = []
    for entry in default_registry():
        if entry.is_available and entry.task_type.value in ("classification", "regression"):
            names.append(entry.canonical_name)
    return sorted(names)


# --------------------------------------------------------------------------- #
# G2-LIF-01 round trip and manifest
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", _supervised())
def test_every_registered_model_round_trips_with_identical_outputs(
    frame: pd.DataFrame, name: str, tmp_path: Path
) -> None:
    from aidatasetkit.models.registry import default_registry as registry

    task = next(e for e in registry() if e.canonical_name == name).task_type.value
    target = "churn" if task == "classification" else "value"
    result = _fit(frame.iloc[:160], target, name)
    saved = save_model(result, tmp_path / name)
    needs_trust = saved.manifest.trust["requires_caller_trust"]
    if name.split("_")[0] in ("xgboost", "lightgbm", "catboost"):
        # W13 (D-146): the external boosters are third-party objects skops
        # cannot vouch for; loading them is the caller's explicit decision.
        assert needs_trust
        with pytest.raises(Exception, match="trust"):
            load_model(tmp_path / name)
        loaded = load_model(tmp_path / name, trusted=needs_trust)
    else:
        assert needs_trust == []
        assert set(saved.manifest.trust["untrusted_types"]) <= DEFAULT_TRUSTED_TYPES
        loaded = load_model(tmp_path / name)
    held = frame.iloc[160:]
    want = predict_frame(result, held, with_probabilities=True)
    got = predict_frame(loaded.training, held, with_probabilities=True)
    assert np.array_equal(got.predictions, want.predictions)
    if want.probabilities is not None:
        assert np.array_equal(got.probabilities.to_numpy(), want.probabilities.to_numpy())
    assert loaded.training.to_dict() == result.to_dict()


def test_the_manifest_records_what_the_model_is_and_never_a_row(
    model: TrainingResult, frame: pd.DataFrame, tmp_path: Path
) -> None:
    import platform

    import sklearn

    saved = save_model(model, tmp_path / "m", metadata={"owner": "analytics"})
    data = json.loads((tmp_path / "m" / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert data == saved.manifest.to_dict()
    assert data["schema"] == MANIFEST_SCHEMA
    assert data["environment"]["python"] == platform.python_version()
    assert data["environment"]["scikit-learn"] == sklearn.__version__
    assert data["environment"]["numpy"] == np.__version__
    assert data["environment"]["pandas"] == pd.__version__
    assert data["model"]["name"] == "logistic_regression"
    assert data["model"]["task_type"] == "classification"
    assert data["target"] == {
        "name": "churn", "classes": ["no", "yes"], "positive_label": "yes",
        "encoding": model.target_encoding.encoding.to_dict(),
    }
    columns = {c["name"]: c for c in data["signature"]["columns"]}
    assert columns["tenure"]["minimum"] == frame["tenure"].iloc[:160].min()
    assert columns["city"]["categories"] == ["dammam", "jeddah", "riyadh"]
    assert columns["customer"]["required"] is False
    assert data["preprocessing"]["plan_fingerprint"] == model.plan_fingerprint
    assert data["training"]["row_count"] == 160
    assert data["metadata"] == {"owner": "analytics"}
    model_bytes = (tmp_path / "m" / MODEL_FILE).read_bytes()
    assert data["files"][MODEL_FILE] == {
        "sha256": hashlib.sha256(model_bytes).hexdigest(), "bytes": len(model_bytes),
    }
    text = (tmp_path / "m" / MANIFEST_FILE).read_text(encoding="utf-8")
    # The two hex digests are checked above, so they are removed before the
    # row scan: the model file's sha256 changes with every save (the skops zip
    # stores entry times), and a fresh hex digest holds an id such as
    # "c0123" by chance about 1% of the time (Windows CI, W13). Every other
    # character of the manifest is still scanned for every training id.
    for digest in (data["files"][MODEL_FILE]["sha256"], data["preprocessing"]["plan_fingerprint"]):
        assert re.fullmatch(r"[0-9a-f]{32}|[0-9a-f]{64}", digest)
        text = text.replace(digest, "")
    assert not any(customer in text for customer in frame["customer"].iloc[:160])
    assert sorted(p.name for p in (tmp_path / "m").iterdir()) == sorted(
        [CARD_FILE, MANIFEST_FILE, MODEL_FILE]
    )
    assert json.loads(json.dumps(saved.to_dict()))["schema"] == SAVED_MODEL_SCHEMA
    assert saved.guidance.summary and any("evidence" in c for c in saved.guidance.caveats)


def test_validation_evidence_is_summarised_into_the_manifest(
    frame: pd.DataFrame, tmp_path: Path
) -> None:
    development = frame.iloc[:160].drop(columns=["value"])
    cv = cross_validate(development, target="churn", model="logistic_regression",
                        positive_label="yes", n_splits=4)
    calibrated = calibrate_probabilities(development, target="churn",
                                         model="logistic_regression", positive_label="yes")
    validation = frame.iloc[160:200].drop(columns=["value"])
    threshold = select_threshold(calibrated.training, validation, target="churn")
    saved = save_model(calibrated, tmp_path / "cal", evidence=[cv, threshold])
    first, second = saved.manifest.evidence
    summary = cv.summary_for(cv.primary_metric)
    assert first["schema"] == cv.to_dict()["schema"]
    assert first["mean"] == summary.mean and first["n_splits"] == 4
    assert second["threshold"] == threshold.threshold
    assert saved.manifest.calibration["method"] == calibrated.method
    assert saved.manifest.model["kind"] == "calibrated_model"
    loaded = load_model(tmp_path / "cal")
    held = frame.iloc[200:]
    want = predict_frame(calibrated.training, held, with_probabilities=True).probabilities
    got = predict_frame(loaded.training, held, with_probabilities=True).probabilities
    assert np.array_equal(got.to_numpy(), want.to_numpy())
    batch = predict_batch(loaded, held)
    assert any("cross-validation (4 folds" in c and "validated with" in c
               for c in batch.guidance.caveats)
    with pytest.raises(ModelArtifactError, match="evidence"):
        save_model(calibrated, tmp_path / "bad", evidence=[{"schema": "x"}])


@pytest.mark.parametrize(
    "metadata", [{"when": pd.Timestamp("2026-01-01")}, {1: "x"}, {"x": float("nan")}, ["x"]]
)
def test_metadata_must_be_plain_json(model: TrainingResult, tmp_path: Path, metadata) -> None:
    with pytest.raises(ModelArtifactError):
        save_model(model, tmp_path / "m", metadata=metadata)
    assert not (tmp_path / "m").exists()


def test_an_existing_path_is_replaced_only_when_asked_and_only_if_it_is_a_model(
    model: TrainingResult, saved: Path, tmp_path: Path
) -> None:
    with pytest.raises(ModelArtifactError, match="already exists"):
        save_model(model, saved)
    first = load_model(saved).manifest.created_at
    replaced = save_model(model, saved, overwrite=True)
    assert load_model(saved).manifest.model_sha256 == replaced.sha256 and first
    other = tmp_path / "notes"
    other.mkdir()
    (other / "keep.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(ModelArtifactError, match="never replaced"):
        save_model(model, other, overwrite=True)
    assert (other / "keep.txt").read_text(encoding="utf-8") == "mine"
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".")]


def test_only_fitted_models_are_saved(model: TrainingResult, tmp_path: Path) -> None:
    with pytest.raises(ModelArtifactError, match="TrainingResult or a CalibratedModel"):
        save_model(object(), tmp_path / "m")
    with pytest.raises(ModelArtifactError, match="parent directory"):
        save_model(model, tmp_path / "missing" / "m")
    with pytest.raises(ModelArtifactError, match="str or os.PathLike"):
        save_model(model, 42)


# --------------------------------------------------------------------------- #
# G2-LIF-02 verified load
# --------------------------------------------------------------------------- #


def test_load_returns_a_verified_handle(saved: Path, model: TrainingResult) -> None:
    loaded = load_model(saved, expected_sha256=load_model(saved).manifest.model_sha256.upper())
    assert isinstance(loaded, LoadedModel)
    assert loaded.model_name == "logistic_regression"
    assert loaded.trusted_by_caller == ()
    assert loaded.training.train_row_hashes is None
    payload = json.loads(json.dumps(loaded.to_dict()))
    assert payload["schema"] == LOADED_MODEL_SCHEMA and payload["guidance"]["summary"]
    with pytest.raises(ArtifactIntegrityError, match="not the expected"):
        load_model(saved, expected_sha256="0" * 64)


def _edit_manifest(path: Path, change) -> None:
    location = path / MANIFEST_FILE
    data = json.loads(location.read_text(encoding="utf-8"))
    change(data)
    location.write_text(json.dumps(data), encoding="utf-8")


def test_a_major_backend_difference_is_refused_unless_allowed(saved: Path) -> None:
    _edit_manifest(saved, lambda d: d["environment"].update({"scikit-learn": "0.24.2"}))
    with pytest.raises(ModelVersionError, match="scikit-learn 0.24.2"):
        load_model(saved)
    with pytest.warns(ModelVersionWarning, match="re-check|Re-check"):
        loaded = load_model(saved, allow_version_mismatch=True)
    assert any("scikit-learn 0.24.2" in note for note in loaded.version_notes)
    _edit_manifest(saved, lambda d: d["environment"].update({"numpy": "9.0.0"}))
    with pytest.raises(ModelVersionError, match="numpy"):
        load_model(saved, allow_version_mismatch=False)


def test_a_minor_scikit_learn_difference_warns_and_others_are_noted(saved: Path) -> None:
    import sklearn

    major = sklearn.__version__.split(".")[0]
    _edit_manifest(saved, lambda d: d["environment"].update({"scikit-learn": f"{major}.0.0"}))
    with pytest.warns(ModelVersionWarning):
        load_model(saved)
    _edit_manifest(saved, lambda d: d["environment"].update(
        {"scikit-learn": sklearn.__version__, "pandas": "1.0.0", "python": "3.0.0"}
    ))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loaded = load_model(saved)
    assert {n.split()[0] for n in loaded.version_notes} == {"pandas", "python"}
    assert any("Versions differ" in c for c in loaded.guidance.caveats)


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(schema="aidatasetkit.lifecycle.manifest/99"),
        lambda d: d.pop("signature"),
        lambda d: d["signature"].update(schema="other"),
        lambda d: d.update(model={**d["model"], "task_type": "clustering"}),
        lambda d: d["preprocessing"].update(plan_fingerprint="0" * 32),
        lambda d: d.update(environment=["scikit-learn"]),
        lambda d: d.update(evidence=[1]),
        lambda d: d["training"].pop("row_count"),
    ],
)
def test_a_manifest_that_is_not_ours_is_refused(saved: Path, change) -> None:
    _edit_manifest(saved, change)
    with pytest.raises(ModelArtifactError):
        load_model(saved)


def test_loading_something_that_is_not_a_model_directory_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ModelArtifactError, match="not a saved model"):
        load_model(tmp_path / "nothing")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ArtifactIntegrityError, match="missing"):
        load_model(tmp_path / "empty")
    (tmp_path / "text").mkdir()
    (tmp_path / "text" / MANIFEST_FILE).write_text("{not json", encoding="utf-8")
    with pytest.raises(ModelArtifactError, match="not valid JSON"):
        load_model(tmp_path / "text")
    with pytest.raises(ModelArtifactError):
        load_model(42)


# --------------------------------------------------------------------------- #
# G2-LIF-05 model card
# --------------------------------------------------------------------------- #


def test_every_card_field_is_the_manifest_value_at_the_key_it_cites(
    frame: pd.DataFrame, tmp_path: Path
) -> None:
    development = frame.iloc[:160].drop(columns=["value"])
    cv = cross_validate(development, target="churn", model="logistic_regression",
                        positive_label="yes", n_splits=3)
    result = _fit(frame.iloc[:160], "churn", "random_forest_classifier")
    save_model(result, tmp_path / "rf", evidence=[cv], metadata={"owner": "ops", "ticket": 7})
    loaded = load_model(tmp_path / "rf")
    card = model_card(loaded)
    manifest = loaded.manifest.to_dict()
    fields = card.fields()
    assert len(fields) > 30
    for item in fields:
        assert manifest_value(manifest, item.key) == item.value, item.key
        assert f"`{item.key}`" in card.markdown
    keys = {f.key for f in fields}
    for required in ("model/name", "model/task_type", "target/positive_label",
                     "training/row_count", "files/model.skops/sha256", "evidence/0",
                     "signature/columns/0", "metadata/owner", "environment/scikit-learn",
                     "calibration"):
        assert required in keys
    assert (tmp_path / "rf" / CARD_FILE).read_text(encoding="utf-8") == card.markdown
    assert model_card(tmp_path / "rf").to_dict() == card.to_dict()
    assert model_card(manifest).to_dict() == card.to_dict()
    payload = json.loads(json.dumps(card.to_dict()))
    assert payload["schema"] == MODEL_CARD_SCHEMA and payload["guidance"]["summary"]
    with pytest.raises(KeyError):
        manifest_value(manifest, "model/invented")
    with pytest.raises(ModelArtifactError):
        model_card(3.5)


def test_the_facade_delegates_return_what_the_engine_returns(
    model: TrainingResult, frame: pd.DataFrame, tmp_path: Path
) -> None:
    from aidatasetkit import AIDataFacade

    session = AIDataFacade.for_analytics()
    saved = session.save_model(model, tmp_path / "via-facade")
    loaded = session.load_model(tmp_path / "via-facade")
    direct = load_model(tmp_path / "via-facade")
    assert loaded.to_dict() == direct.to_dict() and saved.sha256 == direct.manifest.model_sha256
    held = frame.iloc[160:]
    assert np.array_equal(session.predict_batch(loaded, held, chunk_size=13).predictions,
                          predict_batch(direct, held, chunk_size=13).predictions)
    assert session.model_card(loaded).to_dict() == model_card(direct).to_dict()
