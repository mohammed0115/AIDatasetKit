"""NEW-CF-004: explicit opt-in to show numeric dominant values (D-072).

Default stays redacted. The opt-in shows a column's most frequent value only
when it is a plain number, and only in the column evidence and the constant and
near-constant findings. Generated data only.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from aidatasetkit.evidence import AuditBuilder
from aidatasetkit.profiling import DataProfiler, DataQualityInspector


def _frame() -> pd.DataFrame:
    rows = 200
    return pd.DataFrame(
        {
            "salary": [987654.0] * (rows - 1) + [12.5],  # near-constant number
            "fixed": [7] * rows,  # constant integer
            "email": ["someone@example.invalid"] * (rows - 1) + ["x@example.invalid"],
            "flag": [True] * (rows - 1) + [False],  # near-constant boolean
            "x": np.arange(rows, dtype="float64"),
        }
    )


def _artifact(**kwargs):
    frame = _frame()
    profile = DataProfiler().profile(frame)
    quality = DataQualityInspector().inspect(frame, profile=profile)
    return AuditBuilder(**kwargs).build(frame, profile=profile, quality=quality)


def _finding(artifact, code, column):
    (finding,) = [
        f for f in artifact.findings if f.code == code and f.column and f.column.name == column
    ]
    return finding


def _column(artifact, name):
    (column,) = [c for c in artifact.columns if c.name.name == name]
    return column


def test_the_default_keeps_numeric_dominant_values_redacted():
    artifact = _artifact()
    # The numeric summary (minimum, median, quartiles) is published by design
    # and already carries such numbers; the digest fields are what D-072 covers.
    near = _finding(artifact, "near_constant_column", "salary")
    assert str(near.details["dominant_value"]).startswith("sha256:")
    assert _column(artifact, "salary").dominant_value_digest.startswith("sha256:")
    assert "reveal_numeric_dominant_values" not in artifact.config.settings


def test_the_opt_in_shows_numbers_and_nothing_else():
    artifact = _artifact(reveal_numeric_dominant_values=True)
    near = _finding(artifact, "near_constant_column", "salary")
    assert near.details["dominant_value"] == pytest.approx(987654.0)
    assert "987654" in near.message
    constant = _finding(artifact, "constant_column", "fixed")
    assert constant.details["value"] == 7
    assert _column(artifact, "salary").dominant_value_digest == "987654.0"
    assert _column(artifact, "fixed").dominant_value_digest == "7"
    # Text and booleans stay digests.
    assert _column(artifact, "email").dominant_value_digest.startswith("sha256:")
    assert _column(artifact, "flag").dominant_value_digest.startswith("sha256:")
    near_email = _finding(artifact, "near_constant_column", "email")
    assert str(near_email.details["dominant_value"]).startswith("sha256:")
    assert "someone@example.invalid" not in json.dumps(artifact.to_dict())


def test_the_opt_in_changes_the_config_fingerprint():
    default = _artifact()
    revealed = _artifact(reveal_numeric_dominant_values=True)
    assert revealed.config.settings["reveal_numeric_dominant_values"] is True
    assert revealed.config.fingerprint != default.config.fingerprint


def test_the_opt_in_is_moot_without_redaction():
    plain = _artifact(redact_values=False)
    both = _artifact(redact_values=False, reveal_numeric_dominant_values=True)
    assert plain.config.fingerprint == both.config.fingerprint


def test_non_finite_numbers_are_never_treated_as_plain():
    from aidatasetkit.evidence.builder import _is_plain_number

    assert (
        _is_plain_number(1) and _is_plain_number(np.float64(2.5)) and _is_plain_number(np.int64(3))
    )
    assert not _is_plain_number(True) and not _is_plain_number(np.bool_(True))
    assert not _is_plain_number(float("nan")) and not _is_plain_number(float("inf"))
    assert not _is_plain_number("1") and not _is_plain_number(None)


def test_the_cli_flag_reaches_the_artifact(tmp_path):
    from aidatasetkit.cli.main import main
    from aidatasetkit.evidence import read_current

    csv = tmp_path / "t.csv"
    _frame().to_csv(csv, index=False)
    out = tmp_path / "out"
    assert (
        main(
            [
                "audit",
                str(csv),
                "--output",
                str(out),
                "--fail-on",
                "never",
                "--reveal-numeric-dominant",
            ]
        )
        == 0
    )
    artifact = json.loads(read_current(out).text("audit.json"))
    assert artifact["config"]["settings"]["reveal_numeric_dominant_values"] is True
    assert "987654" in json.dumps(artifact)
    assert "someone@example.invalid" not in json.dumps(artifact)
