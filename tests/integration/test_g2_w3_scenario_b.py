"""Scenario B through W3: validate -> cross-validate -> tune -> holdout -> explain -> calibrate -> threshold -> subgroups.

Every step returns a guidance block; the explanation, calibration curve,
threshold and subgroup metrics are read on rows the model never trained on;
the facade returns what the engines return; and importing the package loads
no scientific backend.
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.diagnostics import (
    apply_threshold,
    calibrate_probabilities,
    calibration_report,
    evaluate_subgroups,
    select_threshold,
)
from aidatasetkit.explain import (
    explanation_stability,
    native_importance,
    partial_dependence,
    permutation_importance,
)
from aidatasetkit.optimization import select_then_evaluate
from aidatasetkit.validation import cross_validate, recommend_validation


def _customers(n: int = 900, seed: int = 21) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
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


def test_scenario_b_runs_end_to_end_with_guidance_at_every_step() -> None:
    frame = _customers()
    development, validation, holdout = frame.iloc[:500], frame.iloc[500:700], frame.iloc[700:]
    advice = recommend_validation(development, "churned", positive_label="yes")
    cv = cross_validate(development, target="churned", model="logistic_regression",
                        positive_label="yes", class_weight="balanced")
    chosen = select_then_evaluate(development, validation, target="churned",
                                  model="logistic_regression", space={"C": [0.1, 1.0]},
                                  positive_label="yes", strategy="stratified")
    model = chosen.training
    assert model is not None
    explained = permutation_importance(model, holdout, target="churned")
    curve = partial_dependence(model, holdout, feature="tenure_months")
    native = native_importance(model)
    stability = explanation_stability(development, target="churned",
                                      model="logistic_regression", positive_label="yes",
                                      strategy="stratified", n_splits=3)
    calibrated = calibrate_probabilities(development, target="churned",
                                         model="logistic_regression", positive_label="yes")
    reliability = calibration_report(calibrated.training, validation, target="churned")
    selection = select_threshold(calibrated.training, validation, target="churned",
                                 costs={"false_positive": 1, "false_negative": 5})
    decision = apply_threshold(selection, calibrated.training, holdout, target="churned")
    groups = evaluate_subgroups(calibrated.training, holdout, target="churned", by="plan")
    steps = (advice, cv, chosen, explained, curve, native, stability, calibrated,
             reliability, selection, decision, groups)
    for step in steps:
        payload = json.loads(json.dumps(step.to_dict()))
        assert payload["guidance"]["summary"]
    assert explained.features[0] == "tenure_months"
    assert curve.average[0] > curve.average[-1]
    assert not stability.unstable
    assert decision.threshold == selection.threshold
    assert sum(g.n_rows for g in groups.groups) == len(holdout)
    for step in (explained, curve, reliability, decision, groups):
        assert step.rows_also_in_training == 0


def _stable(payload):
    """Drop timing fields that differ between two otherwise identical runs."""
    if isinstance(payload, dict):
        return {k: _stable(v) for k, v in payload.items() if "seconds" not in k}
    if isinstance(payload, list):
        return [_stable(v) for v in payload]
    return payload


def test_the_facade_returns_what_the_engines_return() -> None:
    from aidatasetkit import AIDataFacade

    frame = _customers(600)
    train, held = frame.iloc[:400], frame.iloc[400:]
    session = AIDataFacade.for_analytics()
    calibrated = session.calibrate_probabilities(train, target="churned",
                                                 model="logistic_regression",
                                                 positive_label="yes")
    model = calibrated.training
    assert _stable(calibrated.to_dict()) == _stable(calibrate_probabilities(
        train, target="churned", model="logistic_regression", positive_label="yes"
    ).to_dict())
    pairs = (
        (session.permutation_importance(model, held, target="churned"),
         permutation_importance(model, held, target="churned")),
        (session.native_importance(calibrated.uncalibrated),
         native_importance(calibrated.uncalibrated)),
        (session.partial_dependence(model, held, feature="support_calls"),
         partial_dependence(model, held, feature="support_calls")),
        (session.calibration_report(model, held, target="churned"),
         calibration_report(model, held, target="churned")),
        (session.select_threshold(model, held, target="churned"),
         select_threshold(model, held, target="churned")),
        (session.evaluate_subgroups(model, held, target="churned", by="plan"),
         evaluate_subgroups(model, held, target="churned", by="plan")),
    )
    for from_facade, from_engine in pairs:
        assert from_facade.to_dict() == from_engine.to_dict()


def test_importing_the_package_loads_no_backend_and_no_w3_engine() -> None:
    script = (
        "import sys, aidatasetkit;"
        "names = aidatasetkit.__all__;"
        "print(any(m.split('.')[0] in ('sklearn', 'scipy', 'optuna', 'shap') for m in sys.modules));"
        "print('aidatasetkit.explain' in sys.modules or 'aidatasetkit.diagnostics' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         check=True).stdout.split()
    assert out == ["False", "False"]


def test_explanations_other_than_shap_never_import_shap() -> None:
    script = (
        "import sys, numpy as np, pandas as pd;"
        "from aidatasetkit.explain import permutation_importance, partial_dependence,"
        " native_importance;"
        "from aidatasetkit.training import ModelTrainer;"
        "from aidatasetkit.profiling import TaskDetector;"
        "rng = np.random.default_rng(0);"
        "f = pd.DataFrame({'a': rng.normal(size=80), 'b': rng.normal(size=80)});"
        "f['y'] = np.where(f['a'] > 0, 'p', 'q');"
        "p = TaskDetector().detect(f['y'], target_name='y');"
        "r = ModelTrainer().train(f.iloc[:60], target='y', model='logistic_regression',"
        " target_profile=p);"
        "permutation_importance(r, f.iloc[60:], target='y');"
        "partial_dependence(r, f.iloc[60:], feature='a');"
        "native_importance(r);"
        "print('shap' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         check=True).stdout.split()
    assert out == ["False"]


@pytest.mark.parametrize(
    ("module", "names"),
    [
        ("aidatasetkit.explain", ("permutation_importance", "partial_dependence",
                                  "native_importance", "shap_values", "explanation_stability",
                                  "Explanation", "ExplanationStability", "PartialDependence",
                                  "ShapExplanation")),
        ("aidatasetkit.diagnostics", ("calibration_report", "calibrate_probabilities",
                                      "select_threshold", "apply_threshold",
                                      "evaluate_subgroups", "CostMatrix", "CalibrationReport",
                                      "CalibratedModel", "ThresholdSelection",
                                      "ThresholdEvaluation", "SubgroupEvaluation")),
    ],
)
def test_the_lazy_root_names_resolve_to_the_engines(module: str, names: tuple[str, ...]) -> None:
    import importlib

    import aidatasetkit

    engine = importlib.import_module(module)
    for name in names:
        assert getattr(aidatasetkit, name) is getattr(engine, name)
        assert name in aidatasetkit.__all__
