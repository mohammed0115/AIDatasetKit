"""W9 (D-111): weak leakage signals of dense descriptors become one grouped advisory.

A real image-records run flagged 91 of 188 colour/texture/edge/HOG descriptors
as ``possible_target_leakage``: on a small sample a sparse histogram bin that
is zero for one class and takes one-off values elsewhere "determines" the
target. These tests pin the split between weak signals (grouped) and strong
ones (always per column), the two grouping triggers (declared descriptor
blocks; many weak signals), the configuration, the step adapter and the
downstream effects.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.capabilities import check_leakage
from aidatasetkit.core.config import KitConfig
from aidatasetkit.core.exceptions import ConfigurationError, SchemaError
from aidatasetkit.core.types import Severity
from aidatasetkit.evidence import AuditBuilder, canonical_json
from aidatasetkit.profiling import DataProfiler, DataQualityInspector

CLASSES = ("a", "b", "c")


def _labels(n: int = 80) -> np.ndarray:
    return np.array(["a"] * 44 + ["b"] * 18 + ["c"] * 18)[:n]


def _weak_bin(rng: np.random.Generator, y: np.ndarray) -> np.ndarray:
    """Zero for every 'a' row, one-off values for the others (weak determinism)."""
    values = np.round(rng.uniform(0.01, 1.0, len(y)), 6)
    values[y == "a"] = 0.0
    return values


def _descriptors(n_weak: int, n_noise: int = 6, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = _labels()
    columns = {f"feat.color.h{j:02d}": _weak_bin(rng, y) for j in range(n_weak)}
    columns.update({f"noise{j}": rng.normal(size=len(y)) for j in range(n_noise)})
    columns["y"] = y
    return pd.DataFrame(columns)


def _issues(frame: pd.DataFrame, **kwargs: object) -> list:
    return list(DataQualityInspector(kwargs.pop("config", None)).inspect(  # type: ignore[arg-type]
        frame, target="y", **kwargs).issues)


def _leakage(issues: list) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for issue in issues:
        if issue.code in ("possible_target_leakage", "target_leakage_exact_duplicate",
                          "descriptor_block_association"):
            found.setdefault(issue.code, []).append(
                "*" if issue.column is None else str(issue.column))
    return found


def test_a_weak_signal_alone_stays_a_per_column_warning() -> None:
    """Below the thresholds and undeclared: Gen I behaviour, one finding per column."""
    found = _leakage(_issues(_descriptors(3)))
    assert sorted(found["possible_target_leakage"]) == [f"feat.color.h{j:02d}" for j in range(3)]
    assert "descriptor_block_association" not in found


def test_many_weak_signals_become_one_grouped_advisory() -> None:
    issues = _issues(_descriptors(30))
    found = _leakage(issues)
    assert "possible_target_leakage" not in found
    assert found["descriptor_block_association"] == ["*"]
    advisory = next(i for i in issues if i.code == "descriptor_block_association")
    assert advisory.severity is Severity.INFO and advisory.requires_review
    details = advisory.details
    assert details["flagged_count"] == 30 and details["feature_count"] == 36
    assert details["grouping_reason"] == "many_weak_signals"
    assert details["feature_groups"] == ["feat.color"]
    assert details["group_flagged_counts"] == [30] and details["group_feature_counts"] == [30]
    assert "30 of 36 feature(s)" in advisory.message and "feat.color 30/30" in advisory.message


def test_declared_blocks_are_grouped_at_any_count() -> None:
    frame = _descriptors(3)
    blocks = {"color": [c for c in frame if c.startswith("feat.")]}
    issues = _issues(frame, feature_groups=blocks)
    found = _leakage(issues)
    assert "possible_target_leakage" not in found
    advisory = next(i for i in issues if i.code == "descriptor_block_association")
    assert advisory.details["grouping_reason"] == "declared_blocks"
    assert advisory.details["feature_groups"] == ["color"]
    assert advisory.details["group_feature_counts"] == [3]


def test_the_thresholds_come_from_the_config() -> None:
    frame = _descriptors(4)
    assert "possible_target_leakage" in _leakage(_issues(frame))
    config = KitConfig(leakage_group_min_features=4, leakage_group_min_share=0.4)
    assert "descriptor_block_association" in _leakage(_issues(frame, config=config))
    stricter = KitConfig(leakage_group_min_features=4, leakage_group_min_share=0.9)
    assert "possible_target_leakage" in _leakage(_issues(frame, config=stricter))


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [({"leakage_group_min_features": 1}, "leakage_group_min_features"),
     ({"leakage_group_min_features": True}, "leakage_group_min_features"),
     ({"leakage_group_min_share": 1.5}, "leakage_group_min_share")],
)
def test_config_bounds(kwargs: dict[str, object], field: str) -> None:
    with pytest.raises(ConfigurationError, match=field):
        KitConfig(**kwargs)  # type: ignore[arg-type]


def _strong_columns(y: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """A relabelling of the target, a feature whose repeated values pin every class
    (a lookup separates them), and a post-outcome name."""
    pinned = np.zeros(len(y))
    pinned[y == "b"] = 0.5
    pinned[y == "c"] = rng.choice([0.7, 0.8, 0.9], int((y == "c").sum()))
    return {
        "relabel": np.array([{"a": 10.0, "b": 20.0, "c": 30.0}[v] for v in y]),
        "pinned_every_class": pinned,
        "cancellation_date": rng.normal(size=len(y)),
    }


def test_strong_signals_stay_per_column_inside_a_grouped_table() -> None:
    rng = np.random.default_rng(5)
    frame = _descriptors(30)
    for name, values in _strong_columns(frame["y"].to_numpy(), rng).items():
        frame.insert(0, name, values)
    frame.insert(0, "copy", frame["y"])
    blocks = {"color": [c for c in frame if c.startswith("feat.")] + ["relabel"]}
    issues = _issues(frame, feature_groups=blocks)
    found = _leakage(issues)
    assert found["target_leakage_exact_duplicate"] == ["copy"]
    assert sorted(found["possible_target_leakage"]) == [
        "cancellation_date", "pinned_every_class", "relabel"]
    advisory = next(i for i in issues if i.code == "descriptor_block_association")
    assert "relabel" not in advisory.details["grouped_columns"]
    assert advisory.details["flagged_count"] == 30


def test_a_regression_target_is_never_grouped() -> None:
    rng = np.random.default_rng(2)
    n = 60
    base = rng.normal(size=n // 3)
    target = np.repeat(base, 3)
    frame = pd.DataFrame({f"d{j}": np.repeat(rng.normal(size=n // 3), 3) for j in range(15)})
    frame["y"] = target
    found = _leakage(_issues(frame))
    assert "descriptor_block_association" not in found
    assert len(found["possible_target_leakage"]) == 15


def test_strong_correlation_stays_per_column() -> None:
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200)
    frame = pd.DataFrame({"near": y + rng.normal(0, 0.01, 200), "y": y})
    found = _leakage(_issues(frame, feature_groups={"block": ["near"]}))
    assert found == {"possible_target_leakage": ["near"]}


@pytest.mark.parametrize(
    ("groups", "error", "message"),
    [({"g": ["missing"]}, SchemaError, "not a column"),
     ({"g": ["y"]}, ConfigurationError, "names the target"),
     ({"g": ["noise0"], "h": ["noise0"]}, ConfigurationError, "in feature groups"),
     ({"g": "noise0"}, ConfigurationError, "sequence of column names"),
     (["noise0"], ConfigurationError, "map a group name")],
)
def test_feature_group_refusals(groups: object, error: type[Exception], message: str) -> None:
    with pytest.raises(error, match=message):
        DataQualityInspector().inspect(_descriptors(1), target="y",
                                       feature_groups=groups)  # type: ignore[arg-type]


def test_the_step_adapter_reports_the_advisory_and_does_not_block() -> None:
    frame = _descriptors(30)
    before = frame.copy()
    result = check_leakage(frame, target="y")
    pd.testing.assert_frame_equal(frame, before)
    assert not result.blocking and result.findings == ()
    assert result.grouped_advisory is not None
    assert result.grouped_advisory["flagged_count"] == 30
    assert result.guidance.summary.startswith("No column shows a strong leakage signal; 30")
    assert any("grouped advisory" in step for step in result.guidance.next_steps)
    payload = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert payload["grouped_advisory"]["grouping_reason"] == "many_weak_signals"
    plain = check_leakage(_descriptors(2), target="y")
    assert plain.grouped_advisory is None and len(plain.findings) == 2


def test_the_audit_artifact_keeps_the_group_names_readable() -> None:
    frame = _descriptors(30)
    profile = DataProfiler().profile(frame)
    quality = DataQualityInspector().inspect(frame, profile=profile, target="y")
    text = canonical_json(AuditBuilder().build(frame, profile=profile,
                                                quality=quality).to_dict())
    assert "descriptor_block_association" in text and "many_weak_signals" in text
    assert "feat.color.h00" in text


def test_grouped_columns_are_no_longer_held_back_from_training() -> None:
    from aidatasetkit.preprocessing import FeatureDetector

    frame = _descriptors(30)
    profile = DataProfiler().profile(frame)
    quality = DataQualityInspector().inspect(frame, profile=profile, target="y")
    specs = FeatureDetector().detect(frame, profile, quality, target="y")
    held = [s.name for s in specs if "possible_target_leakage" in s.review_codes]
    assert held == []
    weak = _descriptors(3)
    quality = DataQualityInspector().inspect(weak, target="y")
    specs = FeatureDetector().detect(weak, DataProfiler().profile(weak), quality, target="y")
    assert sum("possible_target_leakage" in s.review_codes for s in specs) == 3


def test_the_result_is_deterministic() -> None:
    first = [i.to_dict() for i in _issues(_descriptors(30))]
    second = [i.to_dict() for i in _issues(_descriptors(30))]
    assert first == second


def test_the_new_thresholds_keep_default_fingerprints() -> None:
    """Recorded only when changed (NEW-CF-004 rule), so default audits keep their identity."""
    assert "leakage_group_min_features" not in KitConfig().to_dict()
    changed = KitConfig(leakage_group_min_features=25, leakage_group_min_share=0.5)
    recorded = changed.to_dict()
    assert recorded["leakage_group_min_features"] == 25
    assert recorded["leakage_group_min_share"] == 0.5
    assert KitConfig(**recorded) == changed and KitConfig(**KitConfig().to_dict()) == KitConfig()
