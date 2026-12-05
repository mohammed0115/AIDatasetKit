"""NEW-CF-001: class imbalance is judged relative to balance (D-069).

The rarest class's row count divided by the largest class's row count is
compared with ``imbalance_threshold``. A balanced target is never reported,
whatever its number of classes. Generated data only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.core.config import KitConfig
from aidatasetkit.profiling.quality import DataQualityInspector


def _frame(counts: list[int]) -> pd.DataFrame:
    labels = np.repeat([f"class_{i:03d}" for i in range(len(counts))], counts)
    rng = np.random.default_rng(0)
    return pd.DataFrame({"x": rng.normal(size=len(labels)), "label": labels})


def _imbalance(frame: pd.DataFrame, config: KitConfig | None = None):
    report = DataQualityInspector(config).inspect(frame, target="label")
    return list(report.by_code("class_imbalance"))


@pytest.mark.parametrize("classes", [2, 3, 5, 6, 10, 50, 128])
@pytest.mark.parametrize("per_class", [10, 40])
def test_a_balanced_target_is_never_reported(classes, per_class):
    assert _imbalance(_frame([per_class] * classes)) == []


def test_the_reported_repro_ten_classes_of_ten_rows_is_not_reported():
    assert _imbalance(_frame([10] * 10)) == []


def test_a_balanced_target_is_not_reported_even_at_a_strict_threshold():
    strict = KitConfig(imbalance_threshold=0.99)
    assert _imbalance(_frame([10] * 128), strict) == []


@pytest.mark.parametrize(
    "counts",
    [
        [90, 10],  # binary, 9:1
        [50, 50, 50, 5],  # one rare class among balanced ones
        [100] * 9 + [10],  # ten classes, one at a tenth of the others
        [60] * 127 + [5],  # many classes, one rare
    ],
)
def test_a_genuinely_imbalanced_target_is_reported(counts):
    issues = _imbalance(_frame(counts))
    assert len(issues) == 1
    details = issues[0].details
    assert details["minority_to_majority_ratio"] == pytest.approx(min(counts) / max(counts))
    assert details["minority_to_majority_ratio"] < details["threshold"]
    assert details["majority_ratio"] == pytest.approx(max(counts) / sum(counts))
    assert "largest class" in issues[0].message


def test_the_boundary_is_the_minority_to_majority_ratio():
    # 20 / 100 == 0.2 exactly: at the threshold, not below it.
    assert _imbalance(_frame([100, 20])) == []
    assert len(_imbalance(_frame([100, 19]))) == 1


def test_binary_shares_between_one_sixth_and_one_fifth_are_no_longer_reported():
    """Documented behaviour change: 18% minority is a 0.22 ratio, above 0.2."""
    assert _imbalance(_frame([82, 18])) == []
    # The same data is reported when the caller asks for the old binary cut.
    assert len(_imbalance(_frame([82, 18]), KitConfig(imbalance_threshold=0.25))) == 1


def test_the_recommendation_quotes_the_largest_class_share():
    issue = _imbalance(_frame([70, 20, 5]))[0]
    assert "73.7%" in issue.recommendation
