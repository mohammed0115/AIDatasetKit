"""Scenario B end to end (W1-W4): validate -> cross-validate -> tune on development rows ->
calibrate -> threshold -> holdout -> save -> load -> batch predict from a CSV file.

Every step returns a guidance block; the reloaded model predicts exactly what
the in-memory model predicts; the model card cites only manifest keys; and
importing the package loads neither skops nor the lifecycle engine.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.diagnostics import (
    apply_threshold,
    calibrate_probabilities,
    select_threshold,
)
from aidatasetkit.lifecycle import (
    load_model,
    manifest_value,
    model_card,
    predict_batch,
    save_model,
)
from aidatasetkit.optimization import select_then_evaluate
from aidatasetkit.prediction import predict_frame
from aidatasetkit.validation import cross_validate, recommend_validation


def _customers(n: int = 900, seed: int = 21) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(n)],
        "tenure_months": rng.integers(1, 72, n).astype(float),
        "monthly_spend": rng.normal(250, 60, n),
        "support_calls": rng.poisson(1.5, n).astype(float),
        "plan": rng.choice(["basic", "plus", "family"], n, p=[0.5, 0.3, 0.2]),
    })
    score = (
        -frame["tenure_months"] / 18 + frame["support_calls"] * 0.6
        + (frame["plan"] == "basic") * 0.5 + rng.normal(scale=0.8, size=n)
    )
    frame["churned"] = np.where(score > np.quantile(score, 0.75), "yes", "no")
    return frame


def test_scenario_b_runs_end_to_end_including_save_load_and_batch_predict(tmp_path: Path) -> None:
    pytest.importorskip("skops")
    frame = _customers()
    features = frame.drop(columns=["customer_id"])
    development, validation, holdout = (
        features.iloc[:500], features.iloc[500:700], frame.iloc[700:]
    )
    advice = recommend_validation(development, "churned", positive_label="yes")
    cv = cross_validate(development, target="churned", model="logistic_regression",
                        positive_label="yes")
    chosen = select_then_evaluate(development, validation, target="churned",
                                  model="logistic_regression", space={"C": [0.1, 1.0]},
                                  positive_label="yes", strategy="stratified")
    calibrated = calibrate_probabilities(development, target="churned",
                                         model="logistic_regression", positive_label="yes")
    selection = select_threshold(calibrated.training, validation, target="churned",
                                 costs={"false_positive": 1, "false_negative": 5})
    decision = apply_threshold(selection, calibrated.training, holdout.drop(columns=["customer_id"]),
                               target="churned")
    saved = save_model(calibrated, tmp_path / "churn", evidence=[cv, chosen, selection],
                       metadata={"purpose": "Scenario B"})
    loaded = load_model(tmp_path / "churn", expected_sha256=saved.sha256)
    unseen = holdout.drop(columns=["churned"])
    path = tmp_path / "unseen.csv"
    unseen.to_csv(path, index=False)
    batch = predict_batch(loaded, path, chunk_size=64, id_column="customer_id",
                          with_probabilities=True)
    card = model_card(loaded)

    for step in (advice, cv, chosen, calibrated, selection, decision, saved, loaded, batch, card):
        payload = json.loads(json.dumps(step.to_dict()))
        assert payload["guidance"]["summary"], type(step).__name__
    reference = predict_frame(calibrated.training, unseen, with_probabilities=True)
    from_file = predict_frame(loaded.training, pd.read_csv(path), with_probabilities=True)
    assert np.array_equal(from_file.predictions, reference.predictions)
    assert np.array_equal(batch.predictions, reference.predictions)
    np.testing.assert_allclose(batch.probabilities.to_numpy(),
                               reference.probabilities.to_numpy(), rtol=1e-12, atol=1e-14)
    assert list(batch.ids) == list(unseen["customer_id"])
    assert batch.chunk_count == -(-len(unseen) // 64)
    assert batch.signature.extra_columns == () and not batch.signature.target_present
    assert any("validated with" in c for c in batch.guidance.caveats)
    manifest = loaded.manifest.to_dict()
    for item in card.fields():
        assert manifest_value(manifest, item.key) == item.value
    assert [e["schema"].rsplit(".", 1)[-1] for e in manifest["evidence"]] == [
        "cross_validation/1", "holdout_selection/1", "threshold_selection/1",
    ]


def test_importing_the_package_loads_neither_skops_nor_the_lifecycle_engine() -> None:
    script = (
        "import sys, aidatasetkit;"
        "names = aidatasetkit.__all__;"
        "print(any(m.split('.')[0] in ('sklearn', 'scipy', 'optuna', 'shap', 'skops')"
        " for m in sys.modules));"
        "print('aidatasetkit.lifecycle' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         check=True).stdout.split()
    assert out == ["False", "False"]


def test_checking_and_predicting_in_memory_never_import_skops() -> None:
    script = (
        "import sys, numpy as np, pandas as pd;"
        "from aidatasetkit.lifecycle import predict_batch, check_frame, signature_from_training;"
        "from aidatasetkit.training import ModelTrainer;"
        "from aidatasetkit.profiling import TaskDetector;"
        "rng = np.random.default_rng(0);"
        "f = pd.DataFrame({'a': rng.normal(size=80), 'b': rng.normal(size=80)});"
        "f['y'] = np.where(f['a'] > 0, 'p', 'q');"
        "p = TaskDetector().detect(f['y'], target_name='y');"
        "r = ModelTrainer().train(f.iloc[:60], target='y', model='logistic_regression',"
        " target_profile=p);"
        "predict_batch(r, f.iloc[60:], chunk_size=7);"
        "check_frame(signature_from_training(r), f.iloc[60:]);"
        "print('skops' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         check=True).stdout.split()
    assert out == ["False"]


def test_the_lazy_root_names_resolve_to_the_lifecycle_engine() -> None:
    import aidatasetkit
    import aidatasetkit.lifecycle as engine

    for name in ("save_model", "load_model", "predict_batch", "model_card", "LoadedModel",
                 "SavedModel", "BatchPrediction", "ModelCard", "ModelManifest",
                 "ModelSignature"):
        assert getattr(aidatasetkit, name) is getattr(engine, name)
        assert name in aidatasetkit.__all__
