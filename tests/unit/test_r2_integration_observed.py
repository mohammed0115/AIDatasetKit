"""NEW-R2A-001: the last groupby sites without ``observed=True`` (R2 integration).

R2-A, R2-B and R2-C fixed NEW-CAP-003 in their own modules. R2-A found three more
sites that the audit had missed:

* ``contracts/relationship.py``: validate_relationship key counts;
* ``contracts/discovery.py``: relationship discovery key overlap;
* ``transform/cleaning.py``: grouped ffill/bfill.

On pandas < 3, a categorical key with unused categories makes ``groupby`` emit a
row for every category, observed or not. The key counts then include keys that
never occur. pandas 3 changed the default and masks the defect, so these tests
only fail on the minimum stack (pandas 2.1.4), which is what CI's ``minimum``
jobs run.

The last test is a structural guard: every ``groupby`` call in the package passes
``observed=`` explicitly, so a new site cannot regress silently on pandas 3.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd

import aidatasetkit
from aidatasetkit.contracts.relationship import Cardinality, RelationshipContract, validate_relationship
from aidatasetkit.transform.cleaning import fill_missing

PACKAGE = Path(aidatasetkit.__file__).resolve().parent


def _categorical(values, categories):
    return pd.Series(pd.Categorical(values, categories=categories))


def test_relationship_key_counts_ignore_unused_categories():
    cats = ["a", "b", "c", "d"]  # c and d never occur
    left = pd.DataFrame({"k": _categorical(["a", "b"], cats), "x": [1, 2]})
    right = pd.DataFrame({"k": _categorical(["a", "b", "b"], cats), "y": [1, 2, 3]})
    contract = RelationshipContract(
        left_on=("k",), right_on=("k",), cardinality=Cardinality.ONE_TO_MANY
    )
    report = validate_relationship(left, right, contract)
    # Hand count: keys a and b occur on both sides; c and d occur nowhere.
    assert report.matched_key_count == 2, report
    assert report.left_unique_keys == 2, report
    assert report.right_unique_keys == 2, report
    assert report.left_orphan_rows == 0 and report.right_orphan_rows == 0, report


def test_grouped_fill_on_a_categorical_key_matches_the_object_key():
    cats = ["g1", "g2", "unused"]
    frame = pd.DataFrame(
        {"g": _categorical(["g1", "g1", "g2", "g2"], cats), "v": [1.0, None, 5.0, None]}
    )
    as_object = frame.assign(g=frame["g"].astype(object))
    parameters = {"columns": ["v"], "strategy": "ffill", "group_by": "g"}
    got = fill_missing(frame, parameters)
    want = fill_missing(as_object, parameters)
    # Hand check: g1 -> [1, 1], g2 -> [5, 5]; nothing filled across groups.
    assert got.frame["v"].tolist() == [1.0, 1.0, 5.0, 5.0]
    pd.testing.assert_series_equal(got.frame["v"], want.frame["v"])
    assert got.metrics == want.metrics


def test_every_groupby_in_the_package_states_observed():
    missing = []
    for path in PACKAGE.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "groupby"
                and not any(k.arg == "observed" for k in node.keywords)
            ):
                missing.append(f"{path.relative_to(PACKAGE)}:{node.lineno}")
    assert not missing, missing
