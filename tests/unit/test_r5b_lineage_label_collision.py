"""NEW-R4B-002 (R5-B): lineage evidence cannot merge features ``0`` and ``"0"``.

``AuditBuilder`` matches lineage by text form. The planner already refuses
column labels that share a text form, so the real pipeline never produced the
collision; a plan or lineage handed to ``AuditBuilder.build`` directly could,
and the two features then shared one entry's outputs. Such input is now refused
with :class:`SchemaError`, the planner's error for the same condition.

Oracles: the preprocessor's own ``lineage()`` (authority for outputs) for the
real pipeline, and hand-written expectations for the hand-built plans.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.core.exceptions import SchemaError
from aidatasetkit.evidence import AuditBuilder
from aidatasetkit.models import ModelFactory
from aidatasetkit.preprocessing import (
    FeatureAction,
    FeatureDecision,
    FeatureRole,
    PreprocessingPlanner,
    PreprocessorBuilder,
)
from aidatasetkit.profiling import DataProfiler, DataQualityInspector, TaskDetector


def _decision(feature: Any) -> FeatureDecision:
    return FeatureDecision(
        feature=feature, role=FeatureRole.NUMERIC, action=FeatureAction.INCLUDE,
        reason_code="numeric", reason="numeric", steps=("impute_median",),
    )


@dataclass
class _Plan:
    """The two members ``_lineage_evidence`` reads from a plan."""

    decisions: tuple[FeatureDecision, ...]

    def spec_for(self, feature: Any) -> object:
        return object()


def _entries(plan: _Plan, lineage: dict[Any, tuple[str, ...]] | None) -> list[Any]:
    return list(AuditBuilder()._lineage_evidence(plan, lineage))


def test_features_sharing_a_text_form_are_refused() -> None:
    plan = _Plan((_decision(0), _decision("0")))
    with pytest.raises(SchemaError, match=r"int:0 and str:0 in the plan"):
        _entries(plan, {0: ("a",), "0": ("b",)})
    with pytest.raises(SchemaError, match="in the plan"):
        _entries(plan, None)


def test_lineage_keys_sharing_a_text_form_are_refused() -> None:
    plan = _Plan((_decision(0),))
    with pytest.raises(SchemaError, match=r"int:0 and str:0 in the lineage"):
        _entries(plan, {0: ("a",), "0": ("b",)})


def test_equal_labels_are_not_a_collision() -> None:
    plan = _Plan((_decision(0), _decision("x")))
    entries = _entries(plan, {np.int64(0): ("zero",), "x": ("x_a", "x_b")})
    assert [(e.outputs, e.observed) for e in entries] == [(("zero",), True), (("x_a", "x_b"), True)]
    # pd.NA has no boolean equality; it is still compared safely.
    assert _entries(_Plan((_decision(pd.NA),)), {pd.NA: ("na",)})[0].outputs == ("na",)


def test_distinct_text_forms_keep_text_matching() -> None:
    """Behaviour before R5-B, unchanged: a str key still serves an int feature."""
    entries = _entries(_Plan((_decision(0), _decision(1))), {"0": ("a",)})
    assert [(e.outputs, e.observed) for e in entries] == [(("a",), True), ((), False)]


def test_real_pipeline_with_non_string_labels_matches_the_preprocessor() -> None:
    rng = np.random.default_rng(3)
    rows = 60
    frame = pd.DataFrame({
        0: rng.normal(size=rows),
        1: rng.choice(["Riyadh", "Jeddah", "Mecca"], size=rows),
        "target": (np.arange(rows) % 3 == 0).astype("int64"),
    })
    profile = DataProfiler().profile(frame)
    quality = DataQualityInspector().inspect(frame, profile=profile, target="target")
    detected = TaskDetector().detect(frame["target"], target_name="target")
    model = ModelFactory.registration("logistic_regression")
    plan = PreprocessingPlanner().plan(
        frame, profile, model.capabilities.preprocessing_profile(),
        quality=quality, target="target",
    )
    features = frame.drop(columns=["target"])
    fitted = PreprocessorBuilder().build(plan, features)
    fitted.fit(features)
    lineage = fitted.lineage()
    artifact = AuditBuilder(dataset_name="t.csv").build(
        frame, profile=profile, quality=quality, target=detected, plan=plan,
        lineage=lineage, model=model,
    )
    by_feature = {entry.source.token: entry.outputs for entry in artifact.lineage}
    assert by_feature == {
        f"{type(label).__name__}:{label}": outputs for label, outputs in lineage.items()
    }
    assert set(by_feature["int:1"]) == {"1_Jeddah", "1_Mecca", "1_Riyadh"}
    assert all(entry.observed for entry in artifact.lineage)

    # The same artifact call with a caller lineage that adds a colliding key.
    with pytest.raises(SchemaError, match="in the lineage"):
        AuditBuilder(dataset_name="t.csv").build(
            frame, profile=profile, quality=quality, target=detected, plan=plan,
            lineage={**lineage, "0": ("forged",)}, model=model,
        )
