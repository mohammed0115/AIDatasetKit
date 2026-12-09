"""Scenario J (production monitoring), W5: train -> save -> load -> new rows arrive ->
drift report from reference vs current frames -> prediction drift -> labels arrive ->
performance check -> fairness on held-out rows -> data card; the report recommends,
and no automatic retraining path exists.

Also: the facade delegates, the lazy root names, and ``import aidatasetkit``
loading no backend and neither engine.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from aidatasetkit.facade import AIDataFacade
from aidatasetkit.governance import data_card, fairness_report
from aidatasetkit.monitoring import check_performance, detect_drift, prediction_drift
from aidatasetkit.optimization import select_then_evaluate
from aidatasetkit.profiling import TaskDetector
from aidatasetkit.training import ModelTrainer


def _customers(n: int, seed: int, *, tenure_shift: float = 0.0, flip: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "tenure_months": rng.integers(1, 72, n).astype(float) + tenure_shift,
        "monthly_spend": rng.normal(250, 60, n),
        "support_calls": rng.poisson(1.5, n).astype(float),
        "plan": rng.choice(["basic", "plus", "family"], n, p=[0.5, 0.3, 0.2]),
        "region": rng.choice(["north", "south"], n),
    })
    score = (-frame["tenure_months"] / 18 + frame["support_calls"] * 0.6
             + (frame["plan"] == "basic") * 0.5 + rng.normal(scale=0.8, size=n))
    churn = score > 0.0
    churn ^= rng.random(n) < flip
    frame["churned"] = np.where(churn, "yes", "no")
    return frame


def test_scenario_j_monitors_without_retraining(tmp_path: Path, monkeypatch) -> None:
    development, holdout = _customers(700, 1), _customers(300, 2)
    features = ["tenure_months", "monthly_spend", "support_calls", "plan", "churned"]
    chosen = select_then_evaluate(development[features], holdout[features], target="churned",
                                  model="logistic_regression", space={"C": [0.1, 1.0]},
                                  positive_label="yes", strategy="stratified")
    profile = TaskDetector().detect(development["churned"], target_name="churned",
                                    positive_label="yes")
    model = ModelTrainer().train(development[features], target="churned",
                                 model="logistic_regression", target_profile=profile,
                                 model_params=chosen.model_params)
    if _has_skops():
        from aidatasetkit.lifecycle import load_model, save_model

        model = load_model(save_model(model, tmp_path / "churn", evidence=[chosen]).path)

    def no_training(*args, **kwargs):
        raise AssertionError("monitoring must never train")

    monkeypatch.setattr(ModelTrainer, "train", no_training)

    # Month 1: same population. Month 2: tenure drops by 30 months and the
    # relationship is noisier.
    month_1 = _customers(400, 3)
    month_2 = _customers(400, 4, tenure_shift=-30.0, flip=0.3)
    calm = detect_drift(holdout, month_1.drop(columns=["churned"]),
                        exclude=["region", "churned"])
    assert calm.severity in ("none", "low") and not calm.drifted_features

    unlabelled = month_2.drop(columns=["churned"])
    outputs = prediction_drift(model, holdout, unlabelled)
    early = detect_drift(holdout, unlabelled, exclude=["region", "churned"], prediction=outputs)
    assert early.top_features[0] == "tenure_months"
    assert early.recommendation == "collect labels" and early.severity == "high"

    baseline = chosen if not hasattr(model, "manifest") else None
    labelled = check_performance(model, month_2, target="churned", baseline=baseline,
                                 n_resamples=300)
    assert labelled.decision == "degraded"
    final = detect_drift(holdout, month_2, exclude=["region", "churned"], prediction=outputs,
                         performance=labelled)
    assert final.recommendation == "consider retraining"
    assert "does not retrain" in final.recommendation_detail

    from_model_only = detect_drift(model, unlabelled)
    assert from_model_only.reference_source in ("training_profile", "model_signature")
    assert "tenure_months" in from_model_only.top_features

    fairness = fairness_report(model, month_1, target="churned", sensitive="region")
    card = data_card(month_2, name="month 2")
    for step in (calm, outputs, early, labelled, final, from_model_only, fairness, card):
        payload = json.loads(json.dumps(step.to_dict(), allow_nan=False))
        assert payload["schema"].startswith("aidatasetkit.") and payload["guidance"]["summary"]


def _has_skops() -> bool:
    try:
        import skops  # noqa: F401
    except ImportError:
        return False
    return True


def test_the_facade_delegates_to_both_engines() -> None:
    facade = AIDataFacade.for_analytics()
    reference, current = _customers(200, 5), _customers(200, 6, tenure_shift=-30.0)
    report = facade.detect_drift(reference, current, exclude=["churned"])
    assert report.feature("tenure_months").drifted
    card = facade.data_card(current, name="current")
    assert card.name == "current"


def test_importing_the_package_loads_no_backend_and_neither_engine() -> None:
    script = (
        "import sys, aidatasetkit;"
        "names = aidatasetkit.__all__;"
        "print(any(m.split('.')[0] in ('sklearn', 'scipy', 'optuna', 'shap', 'skops')"
        " for m in sys.modules));"
        "print('aidatasetkit.monitoring' in sys.modules, 'aidatasetkit.governance' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         check=True).stdout.split()
    assert out == ["False", "False", "False"]


def test_the_lazy_root_names_resolve_to_the_engines() -> None:
    import aidatasetkit
    import aidatasetkit.governance as governance
    import aidatasetkit.monitoring as monitoring

    for name in ("detect_drift", "prediction_drift", "check_performance", "DriftReport",
                 "FeatureDrift", "PredictionDrift", "PerformanceCheck"):
        assert getattr(aidatasetkit, name) is getattr(monitoring, name)
        assert name in aidatasetkit.__all__
    for name in ("fairness_report", "fairness_from_predictions", "data_card", "DataCard",
                 "FairnessReport"):
        assert getattr(aidatasetkit, name) is getattr(governance, name)
        assert name in aidatasetkit.__all__
