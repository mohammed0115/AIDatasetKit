"""NEW-R4B-001 (R4-C): columns are addressed by position or real label, never str(label).

``multivariate_summary`` read the column ``"0"`` twice on a frame whose
columns are ``0`` and ``"0"``. numpy is the oracle. The same keying pattern was
found and fixed in ``assign_rule_segments``; ``FrequencyTable.to_dict`` keyed
distinct values by their text and silently merged ``1`` and ``"1"``, and now
refuses instead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.core.exceptions import SchemaError, ValidationError
from aidatasetkit.segmentation import assign_rule_segments
from aidatasetkit.statistics import FrequencyTable, multivariate_summary


def _frame() -> pd.DataFrame:
    n = np.arange(30)
    return pd.DataFrame({0: n % 5 * 1.0, "0": n % 7 * 1.0, "y": (n % 2) * 1.0})


def test_colliding_labels_match_the_numpy_oracle() -> None:
    frame = _frame()
    summary = multivariate_summary(frame)
    matrix = np.array(summary.correlation_matrix, dtype=float)
    oracle = np.corrcoef(frame.to_numpy(dtype=float), rowvar=False)
    np.testing.assert_allclose(matrix, oracle, rtol=0, atol=1e-12)
    assert matrix[0, 1] == pytest.approx(-0.11585688927269842, abs=1e-12)
    assert matrix[0, 2] == pytest.approx(0.0, abs=1e-12)
    assert summary.columns == ("0", "0", "y")
    assert "column_labels_share_text_form" in summary.warnings


def test_colliding_labels_give_the_same_numbers_as_distinct_labels() -> None:
    frame = _frame()
    renamed = frame.set_axis(["a", "b", "y"], axis=1)
    collided = multivariate_summary(frame)
    plain = multivariate_summary(renamed)
    assert collided.correlation_matrix == plain.correlation_matrix
    assert [v for _, v in collided.vif] == [v for _, v in plain.vif]
    assert "column_labels_share_text_form" not in plain.warnings


def test_explicit_real_labels_select_the_right_columns() -> None:
    frame = _frame()
    summary = multivariate_summary(frame, columns=[0, "y"], include_vif=False)
    oracle = np.corrcoef(frame[0].to_numpy(), frame["y"].to_numpy())[0, 1]
    assert summary.correlation_matrix[0][1] == pytest.approx(oracle, abs=1e-12)


def test_a_duplicated_real_label_is_refused() -> None:
    frame = pd.DataFrame([[1.0, 2.0, 3.0], [2.0, 1.0, 5.0], [3.0, 7.0, 1.0]], columns=["a", "a", "b"])
    with pytest.raises(SchemaError, match="occurs more than once"):
        multivariate_summary(frame, columns=["a", "b"])


def test_rule_segments_use_the_real_label() -> None:
    frame = pd.DataFrame({0: [1, 5, 9], "0": [9, 9, 9]})
    out = assign_rule_segments(frame, [{"name": "big", "column": 0, "op": "gt", "value": 4}])
    assert list(out.frame["segment"]) == ["other", "big", "big"]
    out_text = assign_rule_segments(
        frame, [{"name": "big", "column": "0", "op": "gt", "value": 4}]
    )
    assert list(out_text.frame["segment"]) == ["big", "big", "big"]
    with pytest.raises(SchemaError):
        assign_rule_segments(
            pd.DataFrame({0: [1, 2]}), [{"name": "x", "column": "0", "op": "eq", "value": 1}]
        )


def test_frequency_to_dict_refuses_merging_values_with_one_text_form() -> None:
    table = FrequencyTable([1, "1", "1", 2])
    frame = table.to_frame()
    assert int(frame["count"].sum()) == 4
    with pytest.raises(ValidationError, match="share the text form"):
        table.to_dict()
    assert FrequencyTable(["a", "b", "a"]).to_dict()["counts"] == {"a": 2, "b": 1}
